#include "cubulate/runtime/cuda_kv_cache.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "cubulate/cuda/attention.hpp"
#include "cubulate/cuda/timing.hpp"
#include "cubulate/gguf/reader.hpp"

namespace cubulate::runtime {
namespace {

std::size_t checked_size(std::uint64_t value, const std::string& context) {
  if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error(context + " is too large for this platform");
  }
  return static_cast<std::size_t>(value);
}

std::uint64_t checked_multiply(std::uint64_t left, std::uint64_t right,
                               const std::string& context) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::runtime_error(context + " overflow");
  }
  return left * right;
}

void check(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(status));
  }
}

class DeviceGuard {
 public:
  explicit DeviceGuard(int target_device) {
    check(cudaGetDevice(&previous_device_), "cudaGetDevice");
    if (previous_device_ != target_device) {
      check(cudaSetDevice(target_device), "cudaSetDevice");
      switched_ = true;
    }
  }

  ~DeviceGuard() {
    if (switched_) {
      (void)cudaSetDevice(previous_device_);
    }
  }

  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;

 private:
  int previous_device_{};
  bool switched_{};
};

double copy_device_to_device_timed(const cubulate::cuda::DeviceBuffer& source,
                                   cubulate::cuda::DeviceBuffer& destination,
                                   std::uint64_t destination_offset_bytes, std::uint64_t bytes,
                                   const char* context) {
  const auto copy_bytes = checked_size(bytes, std::string(context) + " bytes");
  const auto offset = checked_size(destination_offset_bytes, std::string(context) + " offset");
  if (source.device_index() < 0 || destination.device_index() < 0) {
    throw std::runtime_error(std::string(context) + " requires device buffers");
  }
  if (source.device_index() != destination.device_index()) {
    throw std::runtime_error(std::string(context) + " source/destination device mismatch");
  }
  if (source.size_bytes() < copy_bytes) {
    throw std::runtime_error(std::string(context) + " source buffer is too small");
  }
  if (offset > destination.size_bytes() || copy_bytes > destination.size_bytes() - offset) {
    throw std::runtime_error(std::string(context) + " destination buffer is too small");
  }

  DeviceGuard guard(source.device_index());
  const bool collect_timing = cubulate::cuda::kernel_timing_enabled();
  cudaEvent_t start_event{};
  cudaEvent_t stop_event{};
  if (collect_timing) {
    check(cudaEventCreate(&start_event), "cudaEventCreate KV write start");
    check(cudaEventCreate(&stop_event), "cudaEventCreate KV write stop");
  }
  auto* destination_ptr =
      static_cast<void*>(static_cast<unsigned char*>(destination.data()) + offset);
  if (collect_timing) {
    check(cudaEventRecord(start_event), "cudaEventRecord KV write start");
  }
  if (collect_timing) {
    check(cudaMemcpy(destination_ptr, source.data(), copy_bytes, cudaMemcpyDeviceToDevice), context);
  } else {
    check(cudaMemcpyAsync(destination_ptr, source.data(), copy_bytes, cudaMemcpyDeviceToDevice,
                          cudaStreamPerThread),
          context);
  }
  if (!collect_timing) {
    return 0.0;
  }
  check(cudaEventRecord(stop_event), "cudaEventRecord KV write stop");
  check(cudaEventSynchronize(stop_event), "cudaEventSynchronize KV write stop");
  float elapsed_ms = 0.0F;
  check(cudaEventElapsedTime(&elapsed_ms, start_event, stop_event),
        "cudaEventElapsedTime KV write");
  (void)cudaEventDestroy(start_event);
  (void)cudaEventDestroy(stop_event);
  return static_cast<double>(elapsed_ms);
}

}  // namespace

AllocatedCudaKvCache allocate_cuda_kv_cache(const CudaKvCacheOptions& options) {
  if (options.model_path.empty()) {
    throw std::runtime_error("CUDA KV cache allocation requires a non-empty model path");
  }

  cubulate::gguf::Reader reader;
  const auto info = reader.read(options.model_path);
  return allocate_cuda_kv_cache(options, build_kv_cache_plan(info, options.plan_options));
}

AllocatedCudaKvCache allocate_cuda_kv_cache(const CudaKvCacheOptions& options,
                                             const KvCachePlan& plan) {
  if (!plan.plan_ready) {
    throw std::runtime_error("CUDA KV cache allocation requires a ready KV plan");
  }
  const auto allocation_start = std::chrono::steady_clock::now();

  AllocatedCudaKvCache cache;
  cache.options = options;
  cache.plan = plan;
  cache.layers.reserve(cache.plan.layers.size());

  for (const auto& layer_plan : cache.plan.layers) {
    CudaKvCacheLayer layer;
    layer.plan = layer_plan;
    if (layer_plan.key_bytes > 0) {
      layer.key_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
          checked_size(layer_plan.key_bytes, "CUDA KV cache key buffer"), options.device_index);
    }
    if (layer_plan.value_bytes > 0) {
      layer.value_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
          checked_size(layer_plan.value_bytes, "CUDA KV cache value buffer"), options.device_index);
    }
    if (layer_plan.key_scale_bytes > 0) {
      layer.key_scale_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
          checked_size(layer_plan.key_scale_bytes, "CUDA KV cache key scale buffer"),
          options.device_index);
    }
    if (layer_plan.value_scale_bytes > 0) {
      layer.value_scale_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
          checked_size(layer_plan.value_scale_bytes, "CUDA KV cache value scale buffer"),
          options.device_index);
    }
    if (layer_plan.key_bytes > 0 && cache.plan.bytes_per_element == sizeof(std::int8_t)) {
      const auto query_elements = checked_multiply(cache.plan.head_count, layer_plan.head_dim,
                                                   "CUDA INT8 KV cache query workspace elements");
      layer.query_quant_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
          checked_size(query_elements, "CUDA INT8 KV cache query workspace"), options.device_index);
      layer.query_scale_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
          checked_size(checked_multiply(cache.plan.head_count, sizeof(float),
                                        "CUDA INT8 KV cache query scale workspace"),
                       "CUDA INT8 KV cache query scale workspace"),
          options.device_index);
    }
    cache.stats.key_bytes_total += layer_plan.key_bytes;
    cache.stats.value_bytes_total += layer_plan.value_bytes;
    cache.stats.key_scale_bytes_total += layer_plan.key_scale_bytes;
    cache.stats.value_scale_bytes_total += layer_plan.value_scale_bytes;
    cache.stats.kv_bytes_total += layer_plan.total_bytes;
    ++cache.stats.layer_count;
    cache.layers.push_back(std::move(layer));
  }

  const auto allocation_end = std::chrono::steady_clock::now();
  cache.stats.allocation_wall_ms =
      std::chrono::duration<double, std::milli>(allocation_end - allocation_start).count();
  return cache;
}

CudaKvCacheWriteResult write_cuda_kv_cache_token(AllocatedCudaKvCache& cache,
                                                 const CudaKvCacheWriteOptions& options,
                                                 const cubulate::cuda::DeviceBuffer& key,
                                                 const cubulate::cuda::DeviceBuffer& value) {
  if (!cache.plan.plan_ready || cache.layers.empty()) {
    throw std::runtime_error("CUDA KV cache write requires an allocated KV cache");
  }
  if (options.layer_index >= static_cast<std::uint64_t>(cache.layers.size())) {
    throw std::runtime_error("CUDA KV cache write layer index is out of range");
  }
  if (options.token_index >= cache.plan.context_length) {
    throw std::runtime_error("CUDA KV cache write token index is out of range");
  }
  if (cache.plan.bytes_per_element != sizeof(float) && cache.plan.bytes_per_element != 2 &&
      cache.plan.bytes_per_element != sizeof(std::int8_t)) {
    throw std::runtime_error(
        "CUDA KV cache write currently supports only bytes_per_element=1, 2, or 4");
  }

  auto& layer = cache.layers.at(checked_size(options.layer_index, "CUDA KV write layer index"));
  if (layer.plan.kv_head_count == 0 || layer.plan.head_dim == 0 || layer.plan.key_bytes == 0 ||
      layer.plan.value_bytes == 0) {
    throw std::runtime_error("CUDA KV cache write selected layer has no KV storage");
  }
  if (layer.key_buffer == nullptr || layer.value_buffer == nullptr) {
    throw std::runtime_error("CUDA KV cache write requires allocated layer buffers");
  }
  const auto elements = checked_multiply(layer.plan.kv_head_count, layer.plan.head_dim,
                                         "CUDA KV cache write element count");
  const auto bytes =
      checked_multiply(elements, cache.plan.bytes_per_element, "CUDA KV cache write byte count");
  const auto offset = checked_multiply(options.token_index, bytes, "CUDA KV cache write offset");
  if (layer.plan.key_bytes < offset || bytes > layer.plan.key_bytes - offset ||
      layer.plan.value_bytes < offset || bytes > layer.plan.value_bytes - offset) {
    throw std::runtime_error("CUDA KV cache write offset exceeds layer KV cache");
  }

  CudaKvCacheWriteResult result;
  result.device_index = layer.key_buffer->device_index();
  result.layer_index = options.layer_index;
  result.token_index = options.token_index;
  result.context_length = cache.plan.context_length;
  result.kv_head_count = layer.plan.kv_head_count;
  result.head_dim = layer.plan.head_dim;
  result.bytes_per_element = cache.plan.bytes_per_element;
  result.key_elements = elements;
  result.value_elements = elements;
  result.key_offset_bytes = offset;
  result.value_offset_bytes = offset;
  result.key_write_bytes = bytes;
  result.value_write_bytes = bytes;
  if (cache.plan.bytes_per_element == sizeof(float)) {
    result.key_copy_ms =
        copy_device_to_device_timed(key, *layer.key_buffer, offset, bytes, "CUDA KV key write");
    result.value_copy_ms = copy_device_to_device_timed(value, *layer.value_buffer, offset, bytes,
                                                       "CUDA KV value write");
  } else {
    if (cache.plan.bytes_per_element == sizeof(std::int8_t)) {
      if (layer.key_scale_buffer == nullptr || layer.value_scale_buffer == nullptr) {
        throw std::runtime_error("CUDA INT8 KV cache write requires layer scale buffers");
      }
      const auto groups = layer.plan.int8_key_scale_group_size == 0
                              ? 1U
                              : (layer.plan.head_dim + layer.plan.int8_key_scale_group_size - 1U) /
                                    layer.plan.int8_key_scale_group_size;
      const auto scale_offset_elements = checked_multiply(
          options.token_index, layer.plan.kv_head_count * groups, "CUDA INT8 KV cache scale offset");
      const auto scale_write_bytes = checked_multiply(layer.plan.kv_head_count * groups, sizeof(float),
                                                      "CUDA INT8 KV cache scale write bytes");
      const auto value_scale_write_bytes = checked_multiply(layer.plan.kv_head_count, sizeof(float),
                                                           "CUDA INT8 KV value scale write bytes");
      const auto value_scale_offset_bytes = checked_multiply(
          options.token_index * layer.plan.kv_head_count, sizeof(float),
          "CUDA INT8 KV value scale offset bytes");
      const auto scale_offset_bytes = checked_multiply(scale_offset_elements, sizeof(float),
                                                       "CUDA INT8 KV cache scale offset bytes");
      if (layer.plan.key_scale_bytes < scale_offset_bytes ||
          scale_write_bytes > layer.plan.key_scale_bytes - scale_offset_bytes ||
          layer.plan.value_scale_bytes < value_scale_offset_bytes ||
          value_scale_write_bytes > layer.plan.value_scale_bytes - value_scale_offset_bytes) {
        throw std::runtime_error("CUDA INT8 KV cache scale write offset exceeds layer cache");
      }

      const auto quant = cubulate::cuda::write_f32_to_int8_kv_cache_batched_device_into(
          key, value, *layer.key_buffer, *layer.value_buffer, *layer.key_scale_buffer,
          *layer.value_scale_buffer, options.token_index, 1, layer.plan.kv_head_count,
          layer.plan.head_dim, cache.plan.context_length, layer.plan.int8_key_scale_group_size);
      result.key_copy_ms = quant.kernel_elapsed_ms;
      result.value_copy_ms = quant.kernel_elapsed_ms;
      result.key_scale_offset_bytes = scale_offset_bytes;
      result.value_scale_offset_bytes = value_scale_offset_bytes;
      result.key_scale_write_bytes = scale_write_bytes;
      result.value_scale_write_bytes = value_scale_write_bytes;
      return result;
    }
    result.key_copy_ms =
        cubulate::cuda::convert_f32_to_f16_device_into(key, *layer.key_buffer, elements,
                                                   checked_size(offset, "CUDA KV key offset"))
            .kernel_elapsed_ms;
    result.value_copy_ms =
        cubulate::cuda::convert_f32_to_f16_device_into(value, *layer.value_buffer, elements,
                                                   checked_size(offset, "CUDA KV value offset"))
            .kernel_elapsed_ms;
  }
  return result;
}

}  // namespace cubulate::runtime
