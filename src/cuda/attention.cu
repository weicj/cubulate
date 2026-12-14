#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <mma.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cubulate/cuda/attention.hpp"
#include "cubulate/cuda/linear.hpp"
#include "cubulate/cuda/timing.hpp"

namespace cubulate::cuda {
namespace {

void check(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(status));
  }
}

bool current_device_supports_int8_wmma() {
  int device_index = 0;
  check(cudaGetDevice(&device_index), "cudaGetDevice for INT8 WMMA capability");
  cudaDeviceProp properties{};
  check(cudaGetDeviceProperties(&properties, device_index),
        "cudaGetDeviceProperties for INT8 WMMA capability");
  // The specialized kernel is compiled only for __CUDA_ARCH__ >= 750.
  // Guarding the launch at runtime is required for fat binaries that also
  // target Pascal; otherwise the compiled no-op fallback would be launched
  // on SM61 and leave the output buffer undefined.
  return properties.major > 7 || (properties.major == 7 && properties.minor >= 5);
}

void check_cublas(cublasStatus_t status, const char* context) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(context) + " failed with cuBLAS status " +
                             std::to_string(static_cast<int>(status)));
  }
}

cublasHandle_t flash_attention_cublas_handle() {
  static cublasHandle_t handle = [] {
    cublasHandle_t created = nullptr;
    check_cublas(cublasCreate(&created), "cublasCreate flash attention");
    return created;
  }();
  return handle;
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

class EventTimer {
 public:
  EventTimer() {
    if (!kernel_timing_enabled()) {
      return;
    }
    check(cudaEventCreate(&start_event_), "cudaEventCreate CUDA attention start");
    check(cudaEventCreate(&stop_event_), "cudaEventCreate CUDA attention stop");
  }

  ~EventTimer() {
    if (start_event_ != nullptr) {
      (void)cudaEventDestroy(start_event_);
    }
    if (stop_event_ != nullptr) {
      (void)cudaEventDestroy(stop_event_);
    }
  }

  void start() {
    if (start_event_ == nullptr) {
      return;
    }
    check(cudaEventRecord(start_event_), "cudaEventRecord CUDA attention start");
  }

  double stop() {
    if (stop_event_ == nullptr) {
      return 0.0;
    }
    check(cudaEventRecord(stop_event_), "cudaEventRecord CUDA attention stop");
    check(cudaEventSynchronize(stop_event_), "cudaEventSynchronize CUDA attention stop");
    float kernel_ms = 0.0F;
    check(cudaEventElapsedTime(&kernel_ms, start_event_, stop_event_), "cudaEventElapsedTime");
    return static_cast<double>(kernel_ms);
  }

 private:
  cudaEvent_t start_event_{};
  cudaEvent_t stop_event_{};
};

std::size_t checked_to_size(std::uint64_t value, const std::string& context) {
  if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error(context + " is too large for this platform");
  }
  return static_cast<std::size_t>(value);
}

std::size_t bytes_for_f32_count(std::uint64_t count, const std::string& context) {
  if (count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max() / sizeof(float))) {
    throw std::runtime_error(context + " byte count overflow");
  }
  return static_cast<std::size_t>(count) * sizeof(float);
}

std::size_t bytes_for_i8_count(std::uint64_t count, const std::string& context) {
  return checked_to_size(count, context);
}

std::size_t bytes_for_i32_count(std::uint64_t count, const std::string& context) {
  if (count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max() / sizeof(std::int32_t))) {
    throw std::runtime_error(context + " byte count overflow");
  }
  return static_cast<std::size_t>(count) * sizeof(std::int32_t);
}

void validate_cache_bytes_per_element(std::uint64_t bytes_per_element, const std::string& context) {
  if (bytes_per_element != sizeof(float) && bytes_per_element != sizeof(__half)) {
    throw std::runtime_error(context + " currently supports only bytes_per_element=2 or 4");
  }
}

std::size_t bytes_for_cache_count(std::uint64_t count, std::uint64_t bytes_per_element,
                                  const std::string& context) {
  validate_cache_bytes_per_element(bytes_per_element, context);
  if (count >
      static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max() / bytes_per_element)) {
    throw std::runtime_error(context + " byte count overflow");
  }
  return static_cast<std::size_t>(count) * static_cast<std::size_t>(bytes_per_element);
}

std::uint64_t checked_multiply(std::uint64_t left, std::uint64_t right,
                               const std::string& context) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::runtime_error(context + " overflow");
  }
  return left * right;
}

int reduction_block_size(std::uint64_t work_items) {
  if (work_items <= 32) {
    return 32;
  }
  if (work_items <= 64) {
    return 64;
  }
  if (work_items <= 128) {
    return 128;
  }
  return 256;
}

__global__ void attention_scores_f32_kernel(const float* query, const float* key, float* output,
                                            std::uint64_t head_size, std::uint64_t q_head_count,
                                            std::uint64_t kv_head_count, float scale) {
  extern __shared__ float partials[];

  const auto q_head = static_cast<std::uint64_t>(blockIdx.x);
  if (q_head >= q_head_count) {
    return;
  }

  const auto q_per_kv = q_head_count / kv_head_count;
  const auto kv_head = q_head / q_per_kv;
  const auto* q = query + q_head * head_size;
  const auto* k = key + kv_head * head_size;

  float sum = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < head_size; index += blockDim.x) {
    sum += q[index] * k[index];
  }
  partials[threadIdx.x] = sum;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partials[threadIdx.x] += partials[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    output[q_head] = partials[0] * scale;
  }
}

__global__ void attention_values_f32_kernel(const float* weights, const float* value_cache,
                                            float* output, std::uint64_t head_size,
                                            std::uint64_t q_head_count, std::uint64_t kv_head_count,
                                            std::uint64_t context_length) {
  const auto q_head = static_cast<std::uint64_t>(blockIdx.x);
  const auto head_index =
      static_cast<std::uint64_t>(blockIdx.y) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  if (q_head >= q_head_count || head_index >= head_size) {
    return;
  }

  const auto q_per_kv = q_head_count / kv_head_count;
  const auto kv_head = q_head / q_per_kv;
  float sum = 0.0F;
  for (std::uint64_t token = 0; token < context_length; ++token) {
    const auto weight = weights[q_head * context_length + token];
    const auto value_index = (token * kv_head_count + kv_head) * head_size + head_index;
    sum += weight * value_cache[value_index];
  }
  output[q_head * head_size + head_index] = sum;
}

__device__ float load_cache_element_device(const void* cache, std::uint64_t index,
                                           std::uint64_t bytes_per_element) {
  if (bytes_per_element == sizeof(float)) {
    return static_cast<const float*>(cache)[index];
  }
  return __half2float(static_cast<const __half*>(cache)[index]);
}

__device__ std::int8_t quantize_symmetric_to_i8_device(float value, float scale) {
  const auto scaled = value / scale;
  const auto rounded = scaled >= 0.0F ? floorf(scaled + 0.5F) : ceilf(scaled - 0.5F);
  const auto clamped = fminf(127.0F, fmaxf(-127.0F, rounded));
  return static_cast<std::int8_t>(clamped);
}

__global__ void quantize_f32_to_i8_per_head_kernel(const float* input, std::int8_t* output,
                                                   float* scales, std::uint64_t head_count,
                                                   std::uint64_t head_size) {
  extern __shared__ float partials[];
  const auto head = static_cast<std::uint64_t>(blockIdx.x);
  if (head >= head_count) {
    return;
  }

  const auto base = head * head_size;
  float local_max_abs = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < head_size; index += blockDim.x) {
    local_max_abs = fmaxf(local_max_abs, fabsf(input[base + index]));
  }
  partials[threadIdx.x] = local_max_abs;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partials[threadIdx.x] = fmaxf(partials[threadIdx.x], partials[threadIdx.x + stride]);
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    scales[head] = partials[0] == 0.0F ? 1.0F : partials[0] / 127.0F;
  }
  __syncthreads();

  for (std::uint64_t index = threadIdx.x; index < head_size; index += blockDim.x) {
    output[base + index] = quantize_symmetric_to_i8_device(input[base + index], scales[head]);
  }
}

__global__ void attention_kcache_scores_i8_kernel(
    const std::int8_t* query, const float* query_scales, const std::int8_t* key_cache,
    const float* key_scales, float* output, std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, std::uint64_t context_length, float attention_scale,
    std::uint64_t key_scale_group_size) {
  __shared__ int int_partials[256];
  const auto q_head = static_cast<std::uint64_t>(blockIdx.x);
  const auto token = static_cast<std::uint64_t>(blockIdx.y);
  if (q_head >= q_head_count || token >= context_length) {
    return;
  }

  const auto q_per_kv = q_head_count / kv_head_count;
  const auto kv_head = q_head / q_per_kv;
  const auto query_base = q_head * head_size;
  const auto key_base = (token * kv_head_count + kv_head) * head_size;
  int sum = 0;
  float scaled_sum = 0.0F;
  const auto groups = key_scale_group_size == 0 ? 1U : (head_size + key_scale_group_size - 1U) / key_scale_group_size;
  if (key_scale_group_size != 0) {
    for (std::uint64_t group = 0; group < groups; ++group) {
      const auto begin = group * key_scale_group_size;
      const auto end = min(head_size, begin + key_scale_group_size);
      int part = 0;
      for (std::uint64_t index = begin; index < end; ++index)
        part += static_cast<int>(query[query_base + index]) * static_cast<int>(key_cache[key_base + index]);
      scaled_sum += static_cast<float>(part) * key_scales[(token * kv_head_count + kv_head) * groups + group];
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  if (key_scale_group_size == 0 && (head_size % 4U) == 0U) {
    const auto* query_words = reinterpret_cast<const int*>(query + query_base);
    const auto* key_words = reinterpret_cast<const int*>(key_cache + key_base);
    const auto word_count = head_size / 4U;
    for (std::uint64_t word = threadIdx.x; word < word_count; word += blockDim.x) {
      sum = __dp4a(query_words[word], key_words[word], sum);
    }
  } else
#endif
  {
    for (std::uint64_t index = threadIdx.x; index < head_size; index += blockDim.x) {
      sum += static_cast<int>(query[query_base + index]) *
             static_cast<int>(key_cache[key_base + index]);
    }
  }
  int_partials[threadIdx.x] = sum;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      int_partials[threadIdx.x] += int_partials[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    const auto key_scale_index = token * kv_head_count + kv_head;
    const auto dot = key_scale_group_size == 0 ? static_cast<float>(int_partials[0]) * key_scales[key_scale_index] : scaled_sum;
    output[q_head * context_length + token] = dot * query_scales[q_head] * attention_scale;
  }
}

constexpr unsigned int kInt8ScoreWarpSize = 32U;
constexpr unsigned int kInt8ScoreWarpsPerBlock = 4U;
constexpr unsigned int kInt8ScoreThreadsPerBlock =
    kInt8ScoreWarpSize * kInt8ScoreWarpsPerBlock;

constexpr std::uint64_t kInt8FusedSoftmaxValuesMaxHeadSize = 256U;
constexpr std::uint64_t kInt8FusedSoftmaxValuesMaxContextLength = 4096U;

__global__ void attention_kcache_scores_i8_tiled_kernel(
    const std::int8_t* query, const float* query_scales, const std::int8_t* key_cache,
    const float* key_scales, float* output, std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, std::uint64_t context_length, float attention_scale,
    std::uint64_t key_scale_group_size) {
  const auto q_head = static_cast<std::uint64_t>(blockIdx.x);
  const auto warp = static_cast<unsigned int>(threadIdx.x) / kInt8ScoreWarpSize;
  const auto lane = static_cast<unsigned int>(threadIdx.x) % kInt8ScoreWarpSize;
  const auto token = static_cast<std::uint64_t>(blockIdx.y) * kInt8ScoreWarpsPerBlock + warp;
  if (q_head >= q_head_count || token >= context_length) {
    return;
  }

  const auto q_per_kv = q_head_count / kv_head_count;
  const auto kv_head = q_head / q_per_kv;
  const auto query_base = q_head * head_size;
  const auto key_base = (token * kv_head_count + kv_head) * head_size;
  int sum = 0;
  float scaled_sum = 0.0F;
  const auto groups = key_scale_group_size == 0 ? 1U : (head_size + key_scale_group_size - 1U) / key_scale_group_size;
  if (key_scale_group_size != 0) {
    for (std::uint64_t group = 0; group < groups; ++group) {
      const auto begin = group * key_scale_group_size;
      const auto end = min(head_size, begin + key_scale_group_size);
      int part = 0;
      for (std::uint64_t index = begin; index < end; ++index)
        part += static_cast<int>(query[query_base + index]) * static_cast<int>(key_cache[key_base + index]);
      scaled_sum += static_cast<float>(part) * key_scales[(token * kv_head_count + kv_head) * groups + group];
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  if (key_scale_group_size == 0 && (head_size % 4U) == 0U) {
    const auto* query_words = reinterpret_cast<const int*>(query + query_base);
    const auto* key_words = reinterpret_cast<const int*>(key_cache + key_base);
    const auto word_count = head_size / 4U;
    for (std::uint64_t word = lane; word < word_count; word += kInt8ScoreWarpSize) {
      sum = __dp4a(query_words[word], key_words[word], sum);
    }
  } else
#endif
  {
    for (std::uint64_t index = lane; index < head_size; index += kInt8ScoreWarpSize) {
      sum += static_cast<int>(query[query_base + index]) *
             static_cast<int>(key_cache[key_base + index]);
    }
  }

  for (unsigned int offset = kInt8ScoreWarpSize / 2U; offset > 0U; offset >>= 1U) {
    sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
  }
  if (lane == 0U) {
    const auto key_scale_index = token * kv_head_count + kv_head;
    const auto dot = key_scale_group_size == 0 ? static_cast<float>(sum) * key_scales[key_scale_index] : scaled_sum;
    output[q_head * context_length + token] = dot * query_scales[q_head] * attention_scale;
  }
}

__global__ void attention_kcache_scores_i8_visible_context_kernel(
    const std::int8_t* query, const float* query_scales, const std::int8_t* key_cache,
    const float* key_scales, const std::uint64_t* visible_context_length, float* output,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_capacity, float attention_scale, std::uint64_t key_scale_group_size) {
  __shared__ int int_partials[256];
  const auto q_head = static_cast<std::uint64_t>(blockIdx.x);
  const auto token = static_cast<std::uint64_t>(blockIdx.y);
  if (q_head >= q_head_count || token >= context_capacity) {
    return;
  }
  const auto visible = min(visible_context_length[0], context_capacity);
  if (token >= visible) {
    if (threadIdx.x == 0) {
      output[q_head * context_capacity + token] = -INFINITY;
    }
    return;
  }

  const auto q_per_kv = q_head_count / kv_head_count;
  const auto kv_head = q_head / q_per_kv;
  const auto query_base = q_head * head_size;
  const auto key_base = (token * kv_head_count + kv_head) * head_size;
  int sum = 0;
  float scaled_sum = 0.0F;
  const auto groups = key_scale_group_size == 0 ? 1U : (head_size + key_scale_group_size - 1U) / key_scale_group_size;
  if (key_scale_group_size != 0) {
    for (std::uint64_t group = 0; group < groups; ++group) {
      const auto begin = group * key_scale_group_size;
      const auto end = min(head_size, begin + key_scale_group_size);
      int part = 0;
      for (std::uint64_t index = begin; index < end; ++index)
        part += static_cast<int>(query[query_base + index]) * static_cast<int>(key_cache[key_base + index]);
      scaled_sum += static_cast<float>(part) * key_scales[(token * kv_head_count + kv_head) * groups + group];
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  if (key_scale_group_size == 0 && (head_size % 4U) == 0U) {
    const auto* query_words = reinterpret_cast<const int*>(query + query_base);
    const auto* key_words = reinterpret_cast<const int*>(key_cache + key_base);
    const auto word_count = head_size / 4U;
    for (std::uint64_t word = threadIdx.x; word < word_count; word += blockDim.x) {
      sum = __dp4a(query_words[word], key_words[word], sum);
    }
  } else
#endif
  {
    for (std::uint64_t index = threadIdx.x; index < head_size; index += blockDim.x) {
      sum += static_cast<int>(query[query_base + index]) *
             static_cast<int>(key_cache[key_base + index]);
    }
  }
  int_partials[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      int_partials[threadIdx.x] += int_partials[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const auto key_scale_index = token * kv_head_count + kv_head;
    const auto dot = key_scale_group_size == 0 ? static_cast<float>(int_partials[0]) * key_scales[key_scale_index] : scaled_sum;
    output[q_head * context_capacity + token] = dot * query_scales[q_head] * attention_scale;
  }
}

__global__ void attention_kcache_scores_i8_tiled_visible_context_kernel(
    const std::int8_t* query, const float* query_scales, const std::int8_t* key_cache,
    const float* key_scales, const std::uint64_t* visible_context_length, float* output,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_capacity, float attention_scale, std::uint64_t key_scale_group_size) {
  const auto q_head = static_cast<std::uint64_t>(blockIdx.x);
  const auto warp = static_cast<unsigned int>(threadIdx.x) / kInt8ScoreWarpSize;
  const auto lane = static_cast<unsigned int>(threadIdx.x) % kInt8ScoreWarpSize;
  const auto token = static_cast<std::uint64_t>(blockIdx.y) * kInt8ScoreWarpsPerBlock + warp;
  if (q_head >= q_head_count || token >= context_capacity) {
    return;
  }
  const auto visible = min(visible_context_length[0], context_capacity);
  if (token >= visible) {
    if (lane == 0U) {
      output[q_head * context_capacity + token] = -INFINITY;
    }
    return;
  }

  const auto q_per_kv = q_head_count / kv_head_count;
  const auto kv_head = q_head / q_per_kv;
  const auto query_base = q_head * head_size;
  const auto key_base = (token * kv_head_count + kv_head) * head_size;
  int sum = 0;
  float scaled_sum = 0.0F;
  const auto groups = key_scale_group_size == 0 ? 1U : (head_size + key_scale_group_size - 1U) / key_scale_group_size;
  if (key_scale_group_size != 0) {
    for (std::uint64_t group = 0; group < groups; ++group) {
      const auto begin = group * key_scale_group_size;
      const auto end = min(head_size, begin + key_scale_group_size);
      int part = 0;
      for (std::uint64_t index = begin; index < end; ++index)
        part += static_cast<int>(query[query_base + index]) * static_cast<int>(key_cache[key_base + index]);
      scaled_sum += static_cast<float>(part) * key_scales[(token * kv_head_count + kv_head) * groups + group];
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  if (key_scale_group_size == 0 && (head_size % 4U) == 0U) {
    const auto* query_words = reinterpret_cast<const int*>(query + query_base);
    const auto* key_words = reinterpret_cast<const int*>(key_cache + key_base);
    const auto word_count = head_size / 4U;
    for (std::uint64_t word = lane; word < word_count; word += kInt8ScoreWarpSize) {
      sum = __dp4a(query_words[word], key_words[word], sum);
    }
  } else
#endif
  {
    for (std::uint64_t index = lane; index < head_size; index += kInt8ScoreWarpSize) {
      sum += static_cast<int>(query[query_base + index]) *
             static_cast<int>(key_cache[key_base + index]);
    }
  }
  for (unsigned int offset = kInt8ScoreWarpSize / 2U; offset > 0U; offset >>= 1U) {
    sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
  }
  if (lane == 0U) {
    const auto key_scale_index = token * kv_head_count + kv_head;
    const auto dot = key_scale_group_size == 0 ? static_cast<float>(sum) * key_scales[key_scale_index] : scaled_sum;
    output[q_head * context_capacity + token] = dot * query_scales[q_head] * attention_scale;
  }
}

__global__ void attention_values_i8_kernel(const float* weights, const std::int8_t* value_cache,
                                           const float* value_scales, float* output,
                                           std::uint64_t head_size, std::uint64_t q_head_count,
                                           std::uint64_t kv_head_count,
                                           std::uint64_t context_length) {
  extern __shared__ float shared[];
  const auto q_head = static_cast<std::uint64_t>(blockIdx.x);
  const auto head_index =
      static_cast<std::uint64_t>(blockIdx.y) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  if (q_head >= q_head_count) {
    return;
  }

  const auto q_per_kv = q_head_count / kv_head_count;
  const auto kv_head = q_head / q_per_kv;
  const bool active = head_index < head_size;
  auto* weight_tile = shared;
  auto* scale_tile = shared + blockDim.x;
  float sum = 0.0F;
  for (std::uint64_t tile_start = 0; tile_start < context_length; tile_start += blockDim.x) {
    const auto tile_width = min(static_cast<std::uint64_t>(blockDim.x), context_length - tile_start);
    if (static_cast<std::uint64_t>(threadIdx.x) < tile_width) {
      const auto token = tile_start + threadIdx.x;
      weight_tile[threadIdx.x] = weights[q_head * context_length + token];
      scale_tile[threadIdx.x] = value_scales[token * kv_head_count + kv_head];
    }
    __syncthreads();

    if (active) {
      for (std::uint64_t tile_index = 0; tile_index < tile_width; ++tile_index) {
        const auto token = tile_start + tile_index;
        const auto value_index = (token * kv_head_count + kv_head) * head_size + head_index;
        sum += weight_tile[tile_index] * static_cast<float>(value_cache[value_index]) *
               scale_tile[tile_index];
      }
    }
    __syncthreads();
  }
  if (active) {
    output[q_head * head_size + head_index] = sum;
  }
}

__global__ void attention_values_i8_visible_context_kernel(
    const float* weights, const std::int8_t* value_cache, const float* value_scales,
    const std::uint64_t* visible_context_length, float* output, std::uint64_t head_size,
    std::uint64_t q_head_count, std::uint64_t kv_head_count, std::uint64_t context_capacity) {
  extern __shared__ float shared[];
  const auto q_head = static_cast<std::uint64_t>(blockIdx.x);
  const auto head_index =
      static_cast<std::uint64_t>(blockIdx.y) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  if (q_head >= q_head_count) {
    return;
  }

  const auto q_per_kv = q_head_count / kv_head_count;
  const auto kv_head = q_head / q_per_kv;
  const auto visible = min(visible_context_length[0], context_capacity);
  const bool active = head_index < head_size;
  auto* weight_tile = shared;
  auto* scale_tile = shared + blockDim.x;
  float sum = 0.0F;
  for (std::uint64_t tile_start = 0; tile_start < visible; tile_start += blockDim.x) {
    const auto tile_width = min(static_cast<std::uint64_t>(blockDim.x), visible - tile_start);
    if (static_cast<std::uint64_t>(threadIdx.x) < tile_width) {
      const auto token = tile_start + threadIdx.x;
      weight_tile[threadIdx.x] = weights[q_head * context_capacity + token];
      scale_tile[threadIdx.x] = value_scales[token * kv_head_count + kv_head];
    }
    __syncthreads();

    if (active) {
      for (std::uint64_t tile_index = 0; tile_index < tile_width; ++tile_index) {
        const auto token = tile_start + tile_index;
        const auto value_index = (token * kv_head_count + kv_head) * head_size + head_index;
        sum += weight_tile[tile_index] * static_cast<float>(value_cache[value_index]) *
               scale_tile[tile_index];
      }
    }
    __syncthreads();
  }
  if (active) {
    output[q_head * head_size + head_index] = sum;
  }
}

__global__ void attention_softmax_values_i8_fused_kernel(
    const float* scores, const std::int8_t* value_cache, const float* value_scales, float* output,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_length) {
  extern __shared__ float shared[];
  const auto q_head = static_cast<std::uint64_t>(blockIdx.x);
  if (q_head >= q_head_count) {
    return;
  }

  const auto q_per_kv = q_head_count / kv_head_count;
  const auto kv_head = q_head / q_per_kv;
  auto* weights = shared;
  auto* partials = weights + context_length;
  const auto score_base = q_head * context_length;

  float local_max = -FLT_MAX;
  for (std::uint64_t token = threadIdx.x; token < context_length; token += blockDim.x) {
    const auto score = scores[score_base + token];
    weights[token] = score;
    local_max = fmaxf(local_max, score);
  }
  partials[threadIdx.x] = local_max;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partials[threadIdx.x] = fmaxf(partials[threadIdx.x], partials[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const auto row_max = partials[0];

  float local_sum = 0.0F;
  for (std::uint64_t token = threadIdx.x; token < context_length; token += blockDim.x) {
    const auto weight = expf(weights[token] - row_max);
    weights[token] = weight;
    local_sum += weight;
  }
  partials[threadIdx.x] = local_sum;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partials[threadIdx.x] += partials[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const auto inverse_sum = 1.0F / partials[0];

  for (std::uint64_t token = threadIdx.x; token < context_length; token += blockDim.x) {
    weights[token] *= inverse_sum;
  }
  __syncthreads();

  for (std::uint64_t head_index = threadIdx.x; head_index < head_size;
       head_index += blockDim.x) {
    float sum = 0.0F;
    for (std::uint64_t token = 0; token < context_length; ++token) {
      const auto value_index = (token * kv_head_count + kv_head) * head_size + head_index;
      sum += weights[token] * static_cast<float>(value_cache[value_index]) *
             value_scales[token * kv_head_count + kv_head];
    }
    output[q_head * head_size + head_index] = sum;
  }
}

__global__ void attention_values_cache_flexible_f32_kernel(
    const float* weights, const void* value_cache, float* output, std::uint64_t head_size,
    std::uint64_t q_head_count, std::uint64_t kv_head_count, std::uint64_t context_length,
    std::uint64_t value_cache_bytes_per_element) {
  const auto q_head = static_cast<std::uint64_t>(blockIdx.x);
  const auto head_index =
      static_cast<std::uint64_t>(blockIdx.y) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  if (q_head >= q_head_count || head_index >= head_size) {
    return;
  }

  const auto q_per_kv = q_head_count / kv_head_count;
  const auto kv_head = q_head / q_per_kv;
  float sum = 0.0F;
  for (std::uint64_t token = 0; token < context_length; ++token) {
    const auto weight = weights[q_head * context_length + token];
    const auto value_index = (token * kv_head_count + kv_head) * head_size + head_index;
    sum +=
        weight * load_cache_element_device(value_cache, value_index, value_cache_bytes_per_element);
  }
  output[q_head * head_size + head_index] = sum;
}

__global__ void attention_kcache_scores_f32_kernel(const float* query, const float* key_cache,
                                                   float* output, std::uint64_t head_size,
                                                   std::uint64_t q_head_count,
                                                   std::uint64_t kv_head_count,
                                                   std::uint64_t context_length, float scale) {
  extern __shared__ float partials[];

  const auto q_head = static_cast<std::uint64_t>(blockIdx.x);
  const auto token = static_cast<std::uint64_t>(blockIdx.y);
  if (q_head >= q_head_count || token >= context_length) {
    return;
  }

  const auto q_per_kv = q_head_count / kv_head_count;
  const auto kv_head = q_head / q_per_kv;
  const auto* q = query + q_head * head_size;
  const auto* k = key_cache + (token * kv_head_count + kv_head) * head_size;

  float sum = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < head_size; index += blockDim.x) {
    sum += q[index] * k[index];
  }
  partials[threadIdx.x] = sum;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partials[threadIdx.x] += partials[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    output[q_head * context_length + token] = partials[0] * scale;
  }
}

__global__ void attention_kcache_scores_cache_flexible_f32_kernel(
    const float* query, const void* key_cache, float* output, std::uint64_t head_size,
    std::uint64_t q_head_count, std::uint64_t kv_head_count, std::uint64_t context_length,
    float scale, std::uint64_t key_cache_bytes_per_element) {
  extern __shared__ float partials[];

  const auto q_head = static_cast<std::uint64_t>(blockIdx.x);
  const auto token = static_cast<std::uint64_t>(blockIdx.y);
  if (q_head >= q_head_count || token >= context_length) {
    return;
  }

  const auto q_per_kv = q_head_count / kv_head_count;
  const auto kv_head = q_head / q_per_kv;
  const auto* q = query + q_head * head_size;
  const auto base_index = (token * kv_head_count + kv_head) * head_size;

  float sum = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < head_size; index += blockDim.x) {
    sum += q[index] *
           load_cache_element_device(key_cache, base_index + index, key_cache_bytes_per_element);
  }
  partials[threadIdx.x] = sum;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partials[threadIdx.x] += partials[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    output[q_head * context_length + token] = partials[0] * scale;
  }
}

__global__ void attention_kcache_scores_f16_visible_context_kernel(
    const float* query, const __half* key_cache, const std::uint64_t* visible_context_length,
    float* output, std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, std::uint64_t context_capacity, float scale) {
  extern __shared__ float partials[];

  const auto q_head = static_cast<std::uint64_t>(blockIdx.x);
  const auto token = static_cast<std::uint64_t>(blockIdx.y);
  if (q_head >= q_head_count || token >= context_capacity) {
    return;
  }
  const auto visible = min(visible_context_length[0], context_capacity);
  if (token >= visible) {
    if (threadIdx.x == 0) {
      output[q_head * context_capacity + token] = -INFINITY;
    }
    return;
  }

  const auto q_per_kv = q_head_count / kv_head_count;
  const auto kv_head = q_head / q_per_kv;
  const auto* q = query + q_head * head_size;
  const auto* k = key_cache + (token * kv_head_count + kv_head) * head_size;
  float sum = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < head_size; index += blockDim.x) {
    sum += q[index] * __half2float(k[index]);
  }
  partials[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partials[threadIdx.x] += partials[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    output[q_head * context_capacity + token] = partials[0] * scale;
  }
}

__global__ void attention_values_f16_visible_context_kernel(
    const float* weights, const __half* value_cache, const std::uint64_t* visible_context_length,
    float* output, std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, std::uint64_t context_capacity) {
  const auto q_head = static_cast<std::uint64_t>(blockIdx.x);
  const auto head_index =
      static_cast<std::uint64_t>(blockIdx.y) * static_cast<std::uint64_t>(blockDim.x) +
      static_cast<std::uint64_t>(threadIdx.x);
  if (q_head >= q_head_count || head_index >= head_size) {
    return;
  }
  const auto q_per_kv = q_head_count / kv_head_count;
  const auto kv_head = q_head / q_per_kv;
  const auto visible = min(visible_context_length[0], context_capacity);
  float sum = 0.0F;
  for (std::uint64_t token = 0; token < visible; ++token) {
    const auto value_index = (token * kv_head_count + kv_head) * head_size + head_index;
    sum += weights[q_head * context_capacity + token] * __half2float(value_cache[value_index]);
  }
  output[q_head * head_size + head_index] = sum;
}

__global__ void attention_causal_f32_batched_kernel(
    const float* query, const float* key, const float* value, float* output,
    std::uint64_t batch, std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, float scale) {
  extern __shared__ float scores[];
  const auto query_token = static_cast<std::uint64_t>(blockIdx.x);
  const auto q_head = static_cast<std::uint64_t>(blockIdx.y);
  if (query_token >= batch || q_head >= q_head_count) {
    return;
  }
  const auto q_per_kv = q_head_count / kv_head_count;
  const auto kv_head = q_head / q_per_kv;
  const auto q_base = (query_token * q_head_count + q_head) * head_size;
  const auto lane = static_cast<std::uint64_t>(threadIdx.x & 31U);
  const auto warp = static_cast<std::uint64_t>(threadIdx.x >> 5U);
  // Eight warps compute independent causal-key dot products. The previous
  // version used only warp zero here, leaving seven eighths of the CTA idle.
  for (std::uint64_t token = warp; token <= query_token; token += 8U) {
    float sum = 0.0F;
    const auto k_base = (token * kv_head_count + kv_head) * head_size;
    for (std::uint64_t index = lane; index < head_size; index += 32U) {
      sum += query[q_base + index] * key[k_base + index];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0) scores[token] = sum * scale;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float max_score = -INFINITY;
    for (std::uint64_t token = 0; token <= query_token; ++token) {
      max_score = fmaxf(max_score, scores[token]);
    }
    float sum = 0.0F;
    for (std::uint64_t token = 0; token <= query_token; ++token) {
      const auto weight = expf(scores[token] - max_score);
      scores[token] = weight;
      sum += weight;
    }
    const auto inv_sum = 1.0F / sum;
    for (std::uint64_t token = 0; token <= query_token; ++token) {
      scores[token] *= inv_sum;
    }
  }
  __syncthreads();
  const auto head_index = static_cast<std::uint64_t>(threadIdx.x);
  if (head_index < head_size) {
    float sum = 0.0F;
    for (std::uint64_t token = 0; token <= query_token; ++token) {
      const auto value_index = (token * kv_head_count + kv_head) * head_size + head_index;
      sum += scores[token] * value[value_index];
    }
    output[q_base + head_index] = sum;
  }
}

__global__ void attention_causal_f32_f16kv_batched_kernel(
    const float* query, const __half* key_cache, const __half* value_cache, float* output,
    std::uint64_t batch, std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, std::uint64_t context_capacity, float scale) {
  extern __shared__ float scores[];
  const auto query_token = static_cast<std::uint64_t>(blockIdx.x);
  const auto q_head = static_cast<std::uint64_t>(blockIdx.y);
  if (query_token >= batch || q_head >= q_head_count) return;
  const auto q_per_kv = q_head_count / kv_head_count;
  const auto kv_head = q_head / q_per_kv;
  const auto q_base = (query_token * q_head_count + q_head) * head_size;
  const auto lane = static_cast<std::uint64_t>(threadIdx.x & 31U);
  const auto warp = static_cast<std::uint64_t>(threadIdx.x >> 5U);
  for (std::uint64_t token = warp; token <= query_token; token += 8U) {
    float sum = 0.0F;
    const auto k_base = (token * kv_head_count + kv_head) * head_size;
    for (std::uint64_t index = lane; index < head_size; index += 32U) {
      sum += query[q_base + index] * __half2float(key_cache[k_base + index]);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    }
    if (lane == 0) scores[token] = sum * scale;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float max_score = -INFINITY;
    for (std::uint64_t token = 0; token <= query_token; ++token)
      max_score = fmaxf(max_score, scores[token]);
    float denom = 0.0F;
    for (std::uint64_t token = 0; token <= query_token; ++token) {
      const auto weight = expf(scores[token] - max_score);
      scores[token] = weight;
      denom += weight;
    }
    const auto inv_denom = 1.0F / denom;
    for (std::uint64_t token = 0; token <= query_token; ++token) scores[token] *= inv_denom;
  }
  __syncthreads();
  const auto head_index = static_cast<std::uint64_t>(threadIdx.x);
  if (head_index < head_size) {
    float sum = 0.0F;
    for (std::uint64_t token = 0; token <= query_token; ++token) {
      const auto value_index = (token * kv_head_count + kv_head) * head_size + head_index;
      sum += scores[token] * __half2float(value_cache[value_index]);
    }
    output[q_base + head_index] = sum;
  }
}

// Verification batches are deliberately small (the MTP draft window). One
// CTA owns a query/head and parallelizes both the head-dimension dot product
// and the P x V accumulation. The former implementation used one thread per
// query/head and recomputed QK once for every output dimension, which made a
// four-row verify window catastrophically slow at long prefixes.
__global__ void attention_causal_f32_f16kv_continuation_kernel(
    const float* query, const float* key, const float* value,
    const __half* key_cache, const __half* value_cache, float* output,
    std::uint64_t batch, std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, std::uint64_t prefix_length,
    std::uint64_t context_capacity, float scale) {
  const auto work = static_cast<std::uint64_t>(blockIdx.x);
  const auto row = work / q_head_count;
  const auto q_head = work - row * q_head_count;
  if (row >= batch || q_head >= q_head_count) return;
  const auto q_per_kv = q_head_count / kv_head_count;
  const auto kv_head = q_head / q_per_kv;
  const auto visible = prefix_length + row + 1U;
  if (visible > context_capacity) return;
  const auto* q = query + (row * q_head_count + q_head) * head_size;
  auto* out = output + (row * q_head_count + q_head) * head_size;
  extern __shared__ float scores[];

  // Match the full-prefill kernel's warp-per-token schedule.  The previous
  // continuation implementation made every token a separate grid-wide
  // synchronization point and each warp redundantly traversed head_dim;
  // that turned a chunked prompt into an order of magnitude slower path.
  const auto lane = static_cast<std::uint64_t>(threadIdx.x & 31U);
  const auto warp = static_cast<std::uint64_t>(threadIdx.x >> 5U);
  for (std::uint64_t token = warp; token < visible; token += 8U) {
    float score = 0.0F;
    const auto k_base = (token < prefix_length)
                            ? (token * kv_head_count + kv_head) * head_size
                            : ((token - prefix_length) * kv_head_count + kv_head) * head_size;
    for (std::uint64_t d = lane; d < head_size; d += 32U) {
      const float kval = token < prefix_length ? __half2float(key_cache[k_base + d])
                                               : key[k_base + d];
      score += q[d] * kval;
    }
    for (int offset = 16; offset > 0; offset >>= 1)
      score += __shfl_down_sync(0xFFFFFFFFU, score, offset);
    if (lane == 0U) scores[token] = score * scale;
  }
  __syncthreads();

  if (threadIdx.x == 0U) {
    float max_score = -INFINITY;
    for (std::uint64_t token = 0; token < visible; ++token)
      max_score = fmaxf(max_score, scores[token]);
    float denom = 0.0F;
    for (std::uint64_t token = 0; token < visible; ++token) {
      const float weight = expf(scores[token] - max_score);
      scores[token] = weight;
      denom += weight;
    }
    const float inv_denom = denom > 0.0F ? 1.0F / denom : 0.0F;
    for (std::uint64_t token = 0; token < visible; ++token) scores[token] *= inv_denom;
  }
  __syncthreads();

  // PV: each lane owns one output dimension. head_dim is normally equal to
  // blockDim.x, while the strided form keeps the kernel generic.
  for (std::uint64_t d = static_cast<std::uint64_t>(threadIdx.x); d < head_size;
       d += blockDim.x) {
    float acc = 0.0F;
    for (std::uint64_t token = 0; token < visible; ++token) {
      const float vval = token < prefix_length
                             ? __half2float(value_cache[(token * kv_head_count + kv_head) * head_size + d])
                             : value[((token - prefix_length) * kv_head_count + kv_head) * head_size + d];
      acc += scores[token] * vval;
    }
    out[d] = acc;
  }
}

__global__ void attention_causal_f32_i8kv_batched_kernel(
    const float* query, const std::int8_t* key_cache, const std::int8_t* value_cache,
    const float* key_scales, const float* value_scales, float* output, std::uint64_t batch,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    float scale, std::uint64_t key_scale_group_size) {
  extern __shared__ float scores[];
  const auto query_token = static_cast<std::uint64_t>(blockIdx.x);
  const auto q_head = static_cast<std::uint64_t>(blockIdx.y);
  if (query_token >= batch || q_head >= q_head_count) return;
  const auto q_per_kv = q_head_count / kv_head_count;
  const auto kv_head = q_head / q_per_kv;
  const auto q_base = (query_token * q_head_count + q_head) * head_size;
  const auto lane = static_cast<std::uint64_t>(threadIdx.x & 31U);
  const auto warp = static_cast<std::uint64_t>(threadIdx.x >> 5U);
  for (std::uint64_t token = warp; token <= query_token; token += 8U) {
    const auto k_base = (token * kv_head_count + kv_head) * head_size;
    const auto groups = key_scale_group_size == 0 ? 1U : (head_size + key_scale_group_size - 1U) / key_scale_group_size;
    float sum = 0.0F;
    for (std::uint64_t index = lane; index < head_size; index += 32U) {
      const auto group = key_scale_group_size == 0 ? 0U : index / key_scale_group_size;
      const auto k_scale = key_scales[(token * kv_head_count + kv_head) * groups + group];
      sum += query[q_base + index] * static_cast<float>(key_cache[k_base + index]) * k_scale;
    }
    for (int offset = 16; offset > 0; offset >>= 1)
      sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
    if (lane == 0) scores[token] = sum * scale;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float max_score = -INFINITY;
    for (std::uint64_t token = 0; token <= query_token; ++token)
      max_score = fmaxf(max_score, scores[token]);
    float denom = 0.0F;
    for (std::uint64_t token = 0; token <= query_token; ++token) {
      const auto weight = expf(scores[token] - max_score);
      scores[token] = weight;
      denom += weight;
    }
    const auto inv_denom = 1.0F / denom;
    for (std::uint64_t token = 0; token <= query_token; ++token) scores[token] *= inv_denom;
  }
  __syncthreads();
  const auto head_index = static_cast<std::uint64_t>(threadIdx.x);
  if (head_index < head_size) {
    float sum = 0.0F;
    for (std::uint64_t token = 0; token <= query_token; ++token) {
      const auto value_index = (token * kv_head_count + kv_head) * head_size + head_index;
      sum += scores[token] * static_cast<float>(value_cache[value_index]) *
             value_scales[token * kv_head_count + kv_head];
    }
    output[q_base + head_index] = sum;
  }
}

// Reference paged decode path. It deliberately keeps the score, softmax and
// value phases separate so the device block table is an explicit operand. The
// next optimization step can fuse these phases without changing the layout
// contract.
__global__ void attention_causal_f32_i8kv_paged_scores_kernel(
    const float* query, const std::int8_t* key_pages, const float* key_scale_pages,
    const std::uint32_t* block_table, float* scores, std::uint64_t page_size,
    std::uint64_t context_length, std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, float scale, std::uint64_t key_scale_group_size) {
  extern __shared__ float partials[];
  const auto token = static_cast<std::uint64_t>(blockIdx.x);
  const auto q_head = static_cast<std::uint64_t>(blockIdx.y);
  if (token >= context_length || q_head >= q_head_count) {
    return;
  }
  const auto q_per_kv = q_head_count / kv_head_count;
  const auto kv_head = q_head / q_per_kv;
  const auto physical_page = static_cast<std::uint64_t>(block_table[token / page_size]);
  const auto page_token = token % page_size;
  const auto groups = key_scale_group_size == 0
                          ? 1U
                          : (head_size + key_scale_group_size - 1U) / key_scale_group_size;
  const auto q_base = q_head * head_size;
  const auto k_base =
      ((physical_page * page_size + page_token) * kv_head_count + kv_head) * head_size;
  const auto key_scale_base =
      ((physical_page * page_size + page_token) * kv_head_count + kv_head) * groups;
  float local = 0.0F;
  for (std::uint64_t dim = threadIdx.x; dim < head_size; dim += blockDim.x) {
    const auto group = key_scale_group_size == 0 ? 0U : dim / key_scale_group_size;
    local += query[q_base + dim] * static_cast<float>(key_pages[k_base + dim]) *
             key_scale_pages[key_scale_base + group];
  }
  partials[threadIdx.x] = local;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partials[threadIdx.x] += partials[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    scores[q_head * context_length + token] = partials[0] * scale;
  }
}

__global__ void attention_causal_f32_i8kv_paged_softmax_kernel(
    float* scores, std::uint64_t context_length, std::uint64_t q_head_count) {
  const auto q_head = static_cast<std::uint64_t>(blockIdx.x);
  if (q_head >= q_head_count || threadIdx.x != 0) {
    return;
  }
  auto* row = scores + q_head * context_length;
  float maximum = -INFINITY;
  for (std::uint64_t token = 0; token < context_length; ++token) {
    maximum = fmaxf(maximum, row[token]);
  }
  float denominator = 0.0F;
  for (std::uint64_t token = 0; token < context_length; ++token) {
    row[token] = expf(row[token] - maximum);
    denominator += row[token];
  }
  const auto inverse = 1.0F / denominator;
  for (std::uint64_t token = 0; token < context_length; ++token) {
    row[token] *= inverse;
  }
}

__global__ void attention_causal_f32_i8kv_paged_values_kernel(
    const float* scores, const std::int8_t* value_pages, const float* value_scale_pages,
    const std::uint32_t* block_table, float* output, std::uint64_t page_size,
    std::uint64_t context_length, std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count) {
  const auto q_head = static_cast<std::uint64_t>(blockIdx.x);
  const auto dim = static_cast<std::uint64_t>(threadIdx.x) +
                   static_cast<std::uint64_t>(blockDim.x) * blockIdx.y;
  if (q_head >= q_head_count || dim >= head_size) {
    return;
  }
  const auto q_per_kv = q_head_count / kv_head_count;
  const auto kv_head = q_head / q_per_kv;
  const auto groups = 1U;
  float value = 0.0F;
  for (std::uint64_t token = 0; token < context_length; ++token) {
    const auto physical_page = static_cast<std::uint64_t>(block_table[token / page_size]);
    const auto page_token = token % page_size;
    const auto value_index =
        ((physical_page * page_size + page_token) * kv_head_count + kv_head) * head_size + dim;
    const auto scale_index =
        ((physical_page * page_size + page_token) * kv_head_count + kv_head) * groups;
    value += scores[q_head * context_length + token] *
             static_cast<float>(value_pages[value_index]) * value_scale_pages[scale_index];
  }
  output[q_head * head_size + dim] = value;
}

// Specialized INT8 FlashAttention for the Qwen3.5 GQA4 prefill shape.  One
// CTA owns a 16-token query tile for one Q head.  QK^T uses Tensor Core MMA,
// while causal online-softmax and V accumulation stay in the CTA, so no
// batch-by-batch score tensor or Q/K gather is materialized.
//
// Q: [batch, q_heads, 256], K/V: [batch, kv_heads, 256].  Q and K are
// symmetric INT8 with independent per-head scales; V has the same cache
// quantization.  MMA returns the unscaled INT32 product and the separable
// Q/K scales are applied before the online-softmax update. Each CTA handles
// a pair of adjacent Q heads sharing one KV head, so the K/V staging is reused.
template <std::uint64_t kQHeadsPerBlock, std::uint64_t kTileQueries = 16U>
__global__ void attention_causal_i8kv_flash_mma_gqa4_kernel(
    const std::int8_t* query, const float* query_scales, const std::int8_t* key_cache,
    const std::int8_t* value_cache, const float* key_scales, const float* value_scales,
    float* output, std::uint64_t batch, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, float attention_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  namespace wmma = nvcuda::wmma;
  constexpr std::uint64_t kTileKeys = 32U;
  constexpr std::uint64_t kHeadSize = 256U;
  static_assert(kQHeadsPerBlock == 2U || kQHeadsPerBlock == 4U);
  __shared__ union SharedQkPvStorage {
    struct {
      std::int8_t query[kQHeadsPerBlock * kTileQueries * kHeadSize];
      std::int8_t key[kTileKeys * kHeadSize];
    } qk;
    float value_product[kQHeadsPerBlock * 8U * kTileQueries * 16U];
  } shared_qk_pv;
  __shared__ std::int32_t shared_scores[kQHeadsPerBlock * kTileQueries * kTileKeys];
  __shared__ __half shared_weights_half[kQHeadsPerBlock * kTileQueries * kTileKeys];
  __shared__ __half shared_values_half[kTileKeys * kHeadSize];
  __shared__ float shared_key_scales[kTileKeys];
  __shared__ float shared_value_scales[kTileKeys];
  __shared__ float shared_max[kQHeadsPerBlock * kTileQueries];
  __shared__ float shared_sum[kQHeadsPerBlock * kTileQueries];
  __shared__ float shared_factor[kQHeadsPerBlock * kTileQueries];

  const auto thread = static_cast<std::uint64_t>(threadIdx.x);
  const auto query_tile = static_cast<std::uint64_t>(blockIdx.x);
  const auto q_head_block = static_cast<std::uint64_t>(blockIdx.y);
  const auto query_start = query_tile * kTileQueries;
  const auto kv_head = q_head_block / (4U / kQHeadsPerBlock);
  const auto q_head_base = kv_head * 4U + (q_head_block % (4U / kQHeadsPerBlock)) * kQHeadsPerBlock;
  const auto q_stride = q_head_count * kHeadSize;
  const auto kv_stride = kv_head_count * kHeadSize;

  if (thread < kQHeadsPerBlock * kTileQueries) {
    shared_max[thread] = -INFINITY;
    shared_sum[thread] = 0.0F;
  }
  __syncthreads();

  // Each thread owns one output dimension and accumulates all 16 query rows.
  float accumulator[kQHeadsPerBlock][kTileQueries]{};
  // Causal attention never consumes keys beyond the end of this query tile.
  // Avoid launching QK/PV MMA for future tiles that the mask would discard.
  const auto key_limit = min(batch, query_start + kTileQueries);
    constexpr std::uint64_t kPvWarpsPerHead = 8U;
  constexpr std::uint64_t kPvThreadsPerHead = kPvWarpsPerHead * 32U;
  const auto pv_head_group = thread / kPvThreadsPerHead;
  const auto pv_thread = thread & (kPvThreadsPerHead - 1U);
  for (std::uint64_t key_start = 0; key_start < key_limit; key_start += kTileKeys) {
    // The PV scratch aliases this allocation after each tile, so refresh Q
    // before every QK pass rather than retaining data overwritten by PV.
    for (std::uint64_t index = thread; index < kQHeadsPerBlock * kTileQueries * kHeadSize;
         index += blockDim.x) {
      const auto head_group = index / (kTileQueries * kHeadSize);
      const auto head_index = index % (kTileQueries * kHeadSize);
      const auto row = head_index / kHeadSize;
      const auto dim = head_index % kHeadSize;
      const auto query_token = query_start + row;
      const auto q_head = q_head_base + head_group;
      shared_qk_pv.qk.query[index] = query_token < batch
                                         ? query[query_token * q_stride + q_head * kHeadSize + dim]
                                         : static_cast<std::int8_t>(0);
    }
    if (key_start != 0U) {
      for (std::uint64_t index = thread;
           index < kHeads * kTileQueries * kHeadSize; index += blockDim.x) {
        const auto head = index / (kTileQueries * kHeadSize);
        const auto row_dim = index % (kTileQueries * kHeadSize);
        const auto row = row_dim / kHeadSize;
        const auto dim = row_dim % kHeadSize;
        const auto token = query_tile * kTileQueries + row;
        query_or_values.query[index] = token < batch
                                           ? query[token * q_stride +
                                                   (q_head_base + head) * kHeadSize + dim]
                                           : static_cast<std::int8_t>(0);
      }
      __syncthreads();
    }
    for (std::uint64_t index = thread; index < kTileKeys * kHeadSize; index += blockDim.x) {
      const auto column = index / kHeadSize;
      const auto dim = index % kHeadSize;
      const auto key_token = key_start + column;
      shared_qk_pv.qk.key[index] = key_token < batch
                              ? key_cache[key_token * kv_stride + kv_head * kHeadSize + dim]
                              : static_cast<std::int8_t>(0);
    }
    if (thread < kTileKeys) {
      const auto key_token = key_start + thread;
      const auto valid = key_token < batch;
      shared_key_scales[thread] = valid
                                      ? key_scales[key_token * kv_head_count + kv_head]
                                      : 0.0F;
      shared_value_scales[thread] = valid
                                        ? value_scales[key_token * kv_head_count + kv_head]
                                        : 0.0F;
    }
    __syncthreads();

    // V is independent of the Q head.  Stage it once and reuse it for both
    // Q heads assigned to this CTA.
    for (std::uint64_t index = thread; index < kTileKeys * kHeadSize; index += blockDim.x) {
      const auto column = index / kHeadSize;
      const auto dim = index % kHeadSize;
      const auto key_token = key_start + column;
      if (key_token < batch) {
        const auto cache_index = key_token * kv_stride + kv_head * kHeadSize + dim;
        shared_values_half[index] = __float2half(
            static_cast<float>(value_cache[cache_index]) *
            shared_value_scales[column]);
      } else {
        shared_values_half[index] = __float2half(0.0F);
      }
    }
    __syncthreads();

    // A is [16, 256] row-major and B is [256, 32] column-major.  WMMA still
    // consumes 16 key columns at a time; keeping both subtiles in one staged
    // tile halves key-load and synchronization boundaries for long prompts.
    // One warp owns the QK MMA for each Q head. The QK work is small compared
    // with the value product, so keep the score tile compact for occupancy.
    if ((thread >> 5U) < kQHeadsPerBlock) {
      const auto head_group = thread >> 5U;
      for (std::uint64_t key_fragment = 0; key_fragment < kTileKeys; key_fragment += 16U) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, std::int32_t> accumulator_fragment;
        wmma::fill_fragment(accumulator_fragment, 0);
        for (std::uint64_t offset = 0; offset < kHeadSize; offset += 16U) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, std::int8_t, wmma::row_major> a_fragment;
          wmma::fragment<wmma::matrix_b, 16, 16, 16, std::int8_t, wmma::col_major> b_fragment;
          wmma::load_matrix_sync(a_fragment,
                                 shared_qk_pv.qk.query + head_group * kTileQueries * kHeadSize + offset,
                                 kHeadSize);
          wmma::load_matrix_sync(b_fragment, shared_qk_pv.qk.key + key_fragment * kHeadSize + offset,
                                 kHeadSize);
          wmma::mma_sync(accumulator_fragment, a_fragment, b_fragment, accumulator_fragment);
        }
        wmma::store_matrix_sync(shared_scores +
                                    head_group * kTileQueries * kTileKeys + key_fragment,
                                accumulator_fragment, kTileKeys, wmma::mem_row_major);
      }
    }
    __syncthreads();

    // One lane computes the stable online softmax state for one query row.
    if (thread < kQHeadsPerBlock * kTileQueries) {
      const auto head_group = thread / kTileQueries;
      const auto row = thread % kTileQueries;
      const auto query_token = query_start + row;
      const auto state_index = head_group * kTileQueries + row;
      const auto score_offset = head_group * kTileQueries * kTileKeys;
      const auto weight_offset = score_offset;
      const auto q_head = q_head_base + head_group;
      const auto query_scale = query_token < batch
                                   ? query_scales[query_token * q_head_count + q_head]
                                   : 1.0F;
      float tile_max = -INFINITY;
      for (std::uint64_t column = 0; column < kTileKeys; ++column) {
        const auto key_token = key_start + column;
        if (query_token < batch && key_token <= query_token && key_token < batch) {
          const auto score = static_cast<float>(
                             shared_scores[score_offset + row * kTileKeys + column]) *
                             query_scale * shared_key_scales[column] *
                             attention_scale;
          shared_weights_half[weight_offset + row * kTileKeys + column] = __float2half(score);
          tile_max = fmaxf(tile_max, score);
        } else {
          shared_weights_half[weight_offset + row * kTileKeys + column] = __float2half(0.0F);
        }
      }
      const auto previous_max = shared_max[state_index];
      const auto next_max = fmaxf(previous_max, tile_max);
      const auto factor = isfinite(previous_max) ? __expf(previous_max - next_max) : 0.0F;
      float next_sum = factor * shared_sum[state_index];
      for (std::uint64_t column = 0; column < kTileKeys; ++column) {
        const auto key_token = key_start + column;
        const auto valid = query_token < batch && key_token <= query_token && key_token < batch;
        const auto score = __half2float(
            shared_weights_half[weight_offset + row * kTileKeys + column]);
        const auto weight = valid ? __expf(score - next_max) : 0.0F;
        shared_weights_half[weight_offset + row * kTileKeys + column] = __float2half(weight);
        next_sum += weight;
      }
      shared_max[state_index] = next_max;
      shared_sum[state_index] = next_sum;
      shared_factor[state_index] = factor;
    }
    __syncthreads();

    // The value product dominates long-context attention.  Use the FP16
    // online-softmax tile directly in Tensor Cores for P[16,16] x V[16,256].
    // All warps load the same weight tile for their P x V MMA. Each head
    // group owns eight warps and its own scratch region, so both GQA heads
    // progress in parallel.
    if (pv_head_group < kQHeadsPerBlock) {
      const auto warp = pv_thread >> 5U;
      constexpr std::uint64_t kPvRounds =
          kHeadSize / (16U * kPvWarpsPerHead);
      for (std::uint64_t round = 0; round < kPvRounds; ++round) {
        const auto output_tile = warp + round * kPvWarpsPerHead;
        const auto offset = output_tile * 16U;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> value_product_fragment;
        wmma::fill_fragment(value_product_fragment, 0.0F);
        for (std::uint64_t key_fragment = 0; key_fragment < kTileKeys; key_fragment += 16U) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> weight_fragment;
          wmma::load_matrix_sync(
              weight_fragment,
              shared_weights_half + pv_head_group * kTileQueries * kTileKeys + key_fragment,
              kTileKeys);
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> value_fragment;
          wmma::load_matrix_sync(value_fragment,
                                 shared_values_half + key_fragment * kHeadSize + offset,
                                 kHeadSize);
          wmma::mma_sync(value_product_fragment, weight_fragment, value_fragment,
                         value_product_fragment);
        }
        const auto scratch_offset =
            (pv_head_group * kPvWarpsPerHead + warp) * kTileQueries * 16U;
        const auto group_scratch_offset =
            pv_head_group * kPvWarpsPerHead * kTileQueries * 16U;
        wmma::store_matrix_sync(shared_qk_pv.value_product + scratch_offset,
                                value_product_fragment, 16U, wmma::mem_row_major);
        __syncthreads();
        if (pv_thread < kHeadSize) {
          const auto local_dim = pv_thread & 15U;
          const auto output_tile = pv_thread >> 4U;
          if (output_tile >= round * kPvWarpsPerHead &&
              output_tile < (round + 1U) * kPvWarpsPerHead) {
            const auto tile_slot = output_tile - round * kPvWarpsPerHead;
            for (std::uint64_t row = 0; row < kTileQueries; ++row) {
              const auto state_index = pv_head_group * kTileQueries + row;
              accumulator[pv_head_group][row] =
                  accumulator[pv_head_group][row] * shared_factor[state_index] +
                  shared_qk_pv.value_product[group_scratch_offset +
                                             tile_slot * kTileQueries * 16U + row * 16U +
                                             local_dim];
            }
          }
        }
        __syncthreads();
      }
    }

  }

  if (pv_head_group < kQHeadsPerBlock && pv_thread < kHeadSize) {
    const auto q_head = q_head_base + pv_head_group;
    for (std::uint64_t row = 0; row < kTileQueries; ++row) {
      const auto query_token = query_start + row;
      if (query_token < batch) {
        output[query_token * q_stride + q_head * kHeadSize + pv_thread] =
            accumulator[pv_head_group][row] /
            shared_sum[pv_head_group * kTileQueries + row];
      }
    }
  }
#else
  (void)query;
  (void)query_scales;
  (void)key_cache;
  (void)value_cache;
  (void)key_scales;
  (void)value_scales;
  (void)output;
  (void)batch;
  (void)q_head_count;
  (void)kv_head_count;
  (void)attention_scale;
#endif
}

// GQA4 variant using the native INT8/FP16 m8n32k16 WMMA shape with a 64-key
// streaming tile. The regular
// kernel above uses 16x16 fragments and therefore needs two Q heads per CTA
// to keep its 16-row query tile full.  This variant owns the complete GQA4
// group, with an 8-row query tile and four warps per head.  The m8n32 shape
// consumes the tile without padding, so K/V staging is shared by all four Q
// heads while the shared-memory footprint stays below the SM86 limit.
__global__ void attention_causal_i8kv_flash_mma_gqa4_m8n64_kernel(
    const std::int8_t* query, const float* query_scales, const std::int8_t* key_cache,
    const std::int8_t* value_cache, const float* key_scales, const float* value_scales,
    float* output, std::uint64_t batch, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, float attention_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  namespace wmma = nvcuda::wmma;
  constexpr std::uint64_t kHeads = 4U;
  constexpr std::uint64_t kTileQueries = 8U;
  constexpr std::uint64_t kTileKeys = 64U;
  constexpr std::uint64_t kKeyStageKeys = 32U;
  constexpr std::uint64_t kValueStageKeys = 16U;
  constexpr std::uint64_t kHeadSize = 256U;
  constexpr std::uint64_t kWarpsPerHead = 4U;
  constexpr std::uint64_t kThreadsPerHead = kWarpsPerHead * 32U;
  // Keep Q resident across the long key sweep. V is staged in 16-token halves
  // so the K allocation can remain available as the PV scratch tile.
  __shared__ alignas(16) std::int8_t query_staged[kHeads * kTileQueries * kHeadSize];
  __shared__ alignas(16) __half values_staged[kValueStageKeys * kHeadSize];
  __shared__ struct {
    alignas(16) std::int8_t key[kTileKeys * kHeadSize];
  } staged_key;
  __shared__ std::int32_t scores[kHeads * kTileQueries * kTileKeys];
  __shared__ float key_tile_scales[kTileKeys];
  __shared__ float value_tile_scales[kTileKeys];
  __shared__ float row_max[kHeads * kTileQueries];
  __shared__ float row_sum[kHeads * kTileQueries];
  __shared__ float row_factor[kHeads * kTileQueries];
  auto* weights = reinterpret_cast<__half*>(scores);
  // K staging is dead after QK. Reuse it for the PV WMMA scratch tile.
  auto* value_product = reinterpret_cast<float*>(staged_key.key);

  const auto thread = static_cast<std::uint64_t>(threadIdx.x);
  const auto query_tile = static_cast<std::uint64_t>(blockIdx.x);
  const auto kv_head = static_cast<std::uint64_t>(blockIdx.y);
  const auto query_start = query_tile * kTileQueries;
  const auto q_head_base = kv_head * kHeads;
  const auto q_stride = q_head_count * kHeadSize;
  const auto kv_stride = kv_head_count * kHeadSize;
  if (thread < kHeads * kTileQueries) {
    row_max[thread] = -INFINITY;
    row_sum[thread] = 0.0F;
  }
  float accumulator[2][kTileQueries]{};

  for (std::uint64_t index = thread;
       index < kHeads * kTileQueries * kHeadSize; index += blockDim.x) {
    const auto head = index / (kTileQueries * kHeadSize);
    const auto row_dim = index % (kTileQueries * kHeadSize);
    const auto row = row_dim / kHeadSize;
    const auto dim = row_dim % kHeadSize;
    const auto token = query_start + row;
    query_staged[index] = token < batch
                              ? query[token * q_stride + (q_head_base + head) * kHeadSize + dim]
                              : static_cast<std::int8_t>(0);
  }
  __syncthreads();
  const auto key_limit = min(batch, query_start + kTileQueries);
  for (std::uint64_t key_start = 0; key_start < key_limit; key_start += kTileKeys) {
    // Stage K in two 32-token halves while keeping the query tile resident.
    // This removes a full Q reload for every long-context key tile without
    // increasing the SM86 shared-memory footprint.
    for (std::uint64_t key_half = 0; key_half < kTileKeys;
         key_half += kKeyStageKeys) {
      for (std::uint64_t index = thread;
           index < kKeyStageKeys * kHeadSize; index += blockDim.x) {
        const auto column = index / kHeadSize;
        const auto dim = index % kHeadSize;
        const auto token = key_start + key_half + column;
        staged_key.key[index] = token < batch
                                   ? key_cache[token * kv_stride + kv_head * kHeadSize + dim]
                                   : static_cast<std::int8_t>(0);
      }
      __syncthreads();
      if ((thread >> 5U) < kHeads) {
        const auto head = thread >> 5U;
        for (std::uint64_t key_fragment = 0; key_fragment < kKeyStageKeys;
             key_fragment += 32U) {
          wmma::fragment<wmma::accumulator, 8, 32, 16, std::int32_t> score_fragment;
          wmma::fill_fragment(score_fragment, 0);
          for (std::uint64_t offset = 0; offset < kHeadSize; offset += 16U) {
            wmma::fragment<wmma::matrix_a, 8, 32, 16, std::int8_t, wmma::row_major> a_fragment;
            wmma::fragment<wmma::matrix_b, 8, 32, 16, std::int8_t, wmma::col_major> b_fragment;
            wmma::load_matrix_sync(a_fragment,
                                   query_staged + head * kTileQueries * kHeadSize + offset,
                                   kHeadSize);
            wmma::load_matrix_sync(b_fragment,
                                   staged_key.key + key_fragment * kHeadSize + offset,
                                   kHeadSize);
            wmma::mma_sync(score_fragment, a_fragment, b_fragment, score_fragment);
          }
          wmma::store_matrix_sync(
              scores + head * kTileQueries * kTileKeys + key_half + key_fragment,
              score_fragment, kTileKeys, wmma::mem_row_major);
        }
      }
      __syncthreads();
    }
    if (thread < kTileKeys) {
    const auto token = key_start + thread;
    key_tile_scales[thread] = token < batch ? key_scales[token * kv_head_count + kv_head] : 0.0F;
    value_tile_scales[thread] = token < batch ? value_scales[token * kv_head_count + kv_head] : 0.0F;
    }
    __syncthreads();

  // Sixteen lanes cooperate on each query row. The online softmax state stays
  // in shared memory so successive key tiles can be merged without
  // materializing all scores in global memory; using the full CTA here keeps
  // the normalization pass from leaving half the threads idle.
  constexpr std::uint64_t kSoftmaxLanesPerRow = 16U;
  const auto softmax_row = thread / kSoftmaxLanesPerRow;
  const auto softmax_lane = thread % kSoftmaxLanesPerRow;
  if (softmax_row < kHeads * kTileQueries) {
    const auto head = softmax_row / kTileQueries;
    const auto row = softmax_row % kTileQueries;
    const auto token = query_start + row;
    const auto query_scale = token < batch
                                 ? query_scales[token * q_head_count + q_head_base + head]
                                 : 1.0F;
    const auto score_base = head * kTileQueries * kTileKeys + row * kTileKeys;
    // Scores and FP16 weights share storage. Load the complete row before any
    // lane writes the compact weights, otherwise half writes can corrupt an
    // INT32 score belonging to another row.
    float score_local[kTileKeys / kSoftmaxLanesPerRow];
    bool valid_local[kTileKeys / kSoftmaxLanesPerRow];
    float tile_max = -INFINITY;
    for (std::uint64_t slot = 0; slot < kTileKeys / kSoftmaxLanesPerRow; ++slot) {
      const auto column = softmax_lane + slot * kSoftmaxLanesPerRow;
      const auto key_token = key_start + column;
      const bool valid = token < batch && key_token <= token && key_token < batch;
      const auto score = valid ? static_cast<float>(scores[score_base + column]) * query_scale *
                                      key_tile_scales[column] * attention_scale
                              : 0.0F;
      score_local[slot] = score;
      valid_local[slot] = valid;
      if (valid) tile_max = fmaxf(tile_max, score);
    }
    for (int offset = static_cast<int>(kSoftmaxLanesPerRow / 2U); offset > 0; offset >>= 1) {
      tile_max = fmaxf(tile_max,
                       __shfl_down_sync(0xFFFFFFFFU, tile_max, offset,
                                        static_cast<int>(kSoftmaxLanesPerRow)));
    }
    __syncthreads();
    const auto previous_max = row_max[softmax_row];
    const auto previous_sum = row_sum[softmax_row];
    const auto reduced_next_max = fmaxf(previous_max, tile_max);
    const auto next_max = __shfl_sync(0xFFFFFFFFU, reduced_next_max, 0,
                                      static_cast<int>(kSoftmaxLanesPerRow));
    const auto factor = isfinite(previous_max) ? __expf(previous_max - next_max) : 0.0F;
    float next_sum = 0.0F;
    for (std::uint64_t slot = 0; slot < kTileKeys / kSoftmaxLanesPerRow; ++slot) {
      const auto column = softmax_lane + slot * kSoftmaxLanesPerRow;
      const auto weight = valid_local[slot] ? __expf(score_local[slot] - next_max) : 0.0F;
      weights[score_base + column] = __float2half(weight);
      next_sum += weight;
    }
    for (int offset = static_cast<int>(kSoftmaxLanesPerRow / 2U); offset > 0; offset >>= 1) {
      next_sum += __shfl_down_sync(0xFFFFFFFFU, next_sum, offset,
                                   static_cast<int>(kSoftmaxLanesPerRow));
    }
    if (softmax_lane == 0U) {
      row_max[softmax_row] = next_max;
      row_sum[softmax_row] = factor * previous_sum + next_sum;
      row_factor[softmax_row] = factor;
    }
    __syncwarp();
  }
  __syncthreads();

  const auto head = thread / kThreadsPerHead;
  const auto local_thread = thread & (kThreadsPerHead - 1U);
  const auto warp = local_thread >> 5U;
  const auto local_dim = local_thread & 31U;
  float tile_product[2][kTileQueries]{};
  for (std::uint64_t key_half = 0; key_half < kTileKeys; key_half += kValueStageKeys) {
    // V is shared by all four GQA query heads. Stage/dequantize it once per
    // CTA instead of repeating the same global reads in each head branch.
    for (std::uint64_t index = thread;
         index < kValueStageKeys * kHeadSize; index += blockDim.x) {
      const auto column = index / kHeadSize;
      const auto dim = index % kHeadSize;
      const auto token = key_start + key_half + column;
      values_staged[index] = token < batch
                                          ? __float2half(static_cast<float>(value_cache[
                                                             token * kv_stride + kv_head * kHeadSize + dim]) *
                                                         value_tile_scales[key_half + column])
                                          : __float2half(0.0F);
    }
    __syncthreads();
    if (head < kHeads) {
      for (std::uint64_t round = 0; round < 2U; ++round) {
      const auto output_tile = warp + round * kWarpsPerHead;
      const auto offset = output_tile * 32U;
      wmma::fragment<wmma::accumulator, 8, 32, 16, float> product_fragment;
      wmma::fill_fragment(product_fragment, 0.0F);
      for (std::uint64_t key_fragment = 0; key_fragment < kValueStageKeys;
           key_fragment += 16U) {
        wmma::fragment<wmma::matrix_a, 8, 32, 16, __half, wmma::row_major> weight_fragment;
        wmma::fragment<wmma::matrix_b, 8, 32, 16, __half, wmma::row_major> value_fragment;
        wmma::load_matrix_sync(weight_fragment,
                               weights + head * kTileQueries * kTileKeys + key_half + key_fragment,
                               kTileKeys);
        wmma::load_matrix_sync(value_fragment,
                               values_staged + key_fragment * kHeadSize + offset,
                               kHeadSize);
        wmma::mma_sync(product_fragment, weight_fragment, value_fragment, product_fragment);
      }
      const auto scratch_base =
          (head * kWarpsPerHead + warp) * kTileQueries * 32U;
      wmma::store_matrix_sync(value_product + scratch_base, product_fragment, 32U,
                              wmma::mem_row_major);
      __syncwarp();
      for (std::uint64_t row = 0; row < kTileQueries; ++row) {
        tile_product[round][row] += value_product[scratch_base + row * 32U + local_dim];
      }
      __syncwarp();
    }
    }
    __syncthreads();
  }
  if (head < kHeads) {
    const auto state_base = head * kTileQueries;
    for (std::uint64_t round = 0; round < 2U; ++round) {
      for (std::uint64_t row = 0; row < kTileQueries; ++row) {
        accumulator[round][row] = accumulator[round][row] * row_factor[state_base + row] +
                                   tile_product[round][row];
      }
    }
    const auto q_head = q_head_base + head;
    for (std::uint64_t subdim = 0; subdim < 2U; ++subdim) {
      const auto dim = local_thread + subdim * kThreadsPerHead;
      for (std::uint64_t row = 0; row < kTileQueries; ++row) {
        const auto token = query_start + row;
        if (token < batch) {
          output[token * q_stride + q_head * kHeadSize + dim] =
              accumulator[subdim][row] / row_sum[head * kTileQueries + row];
        }
      }
    }
  }
  }
#else
  (void)query;
  (void)query_scales;
  (void)key_cache;
  (void)value_cache;
  (void)key_scales;
  (void)value_scales;
  (void)output;
  (void)batch;
  (void)q_head_count;
  (void)kv_head_count;
  (void)attention_scale;
#endif
}

__global__ void gather_i8_attention_head_kernel(
    const std::int8_t* source, std::int8_t* destination, std::uint64_t batch,
    std::uint64_t head_count, std::uint64_t head_size, std::uint64_t source_head) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto count = batch * head_size;
  if (index >= count) return;
  const auto token = index / head_size;
  const auto dim = index % head_size;
  destination[index] = source[(token * head_count + source_head) * head_size + dim];
}

__global__ void gather_i8_attention_heads4_kernel(
    const std::int8_t* source, std::int8_t* destination, std::uint64_t batch,
    std::uint64_t head_count, std::uint64_t head_size, std::uint64_t first_head) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto count = batch * 4U * head_size;
  if (index >= count) return;
  const auto row = index / head_size;
  const auto dim = index % head_size;
  const auto token = row / 4U;
  const auto group = row % 4U;
  destination[index] = source[(token * head_count + first_head + group) * head_size + dim];
}

__global__ void gather_f32_attention_scales4_kernel(
    const float* source, float* destination, std::uint64_t batch,
    std::uint64_t head_count, std::uint64_t first_head) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= batch * 4U) return;
  const auto token = index / 4U;
  const auto group = index % 4U;
  destination[index] = source[token * head_count + first_head + group];
}

__global__ void gather_f32_attention_scale_kernel(
    const float* source, float* destination, std::uint64_t batch,
    std::uint64_t head_count, std::uint64_t source_head) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= batch) return;
  destination[index] = source[index * head_count + source_head];
}

__global__ void attention_causal_i8kv_mma_post_kernel(
    const float* scores, const std::int8_t* value_cache, const float* value_scales,
    float* output, std::uint64_t batch, std::uint64_t head_size, std::uint64_t kv_head_count,
    std::uint64_t kv_head, std::uint64_t q_head_count, std::uint64_t group, float scale) {
  extern __shared__ float weights[];
  const auto query_token = static_cast<std::uint64_t>(blockIdx.x);
  if (query_token >= batch) return;
  const auto score_base = (query_token * 4U + group) * batch;
  if (threadIdx.x == 0) {
    float max_score = -INFINITY;
    for (std::uint64_t token = 0; token <= query_token; ++token)
      max_score = fmaxf(max_score, scores[score_base + token] * scale);
    float denom = 0.0F;
    for (std::uint64_t token = 0; token <= query_token; ++token) {
      const float weight = expf(scores[score_base + token] * scale - max_score);
      weights[token] = weight;
      denom += weight;
    }
    const float inv_denom = 1.0F / denom;
    for (std::uint64_t token = 0; token <= query_token; ++token) weights[token] *= inv_denom;
  }
  __syncthreads();
  for (std::uint64_t dim = threadIdx.x; dim < head_size; dim += blockDim.x) {
    float sum = 0.0F;
    for (std::uint64_t token = 0; token <= query_token; ++token) {
      const auto value_index = (token * kv_head_count + kv_head) * head_size + dim;
      sum += weights[token] * static_cast<float>(value_cache[value_index]) *
             value_scales[token * kv_head_count + kv_head];
    }
    const auto output_index = (query_token * q_head_count + kv_head * 4U + group) * head_size + dim;
    output[output_index] = sum;
  }
}

__global__ void dequantize_i8_value_head_f16_kernel(
    const std::int8_t* value_cache, const float* value_scales, __half* value_output,
    std::uint64_t batch, std::uint64_t kv_head_count, std::uint64_t kv_head) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto count = batch * 256U;
  if (index >= count) return;
  const auto token = index / 256U;
  const auto dim = index % 256U;
  const auto cache_index = (token * kv_head_count + kv_head) * 256U + dim;
  value_output[index] = __float2half(static_cast<float>(value_cache[cache_index]) *
                                     value_scales[token * kv_head_count + kv_head]);
}

// Materialize normalized P in FP16 so the complete P x V product can use a
// strided-batched Tensor Core GEMM. One CTA owns one query row/head and keeps
// the max/sum accumulation order deterministic.
__global__ void softmax_score_workspace_f16_kernel(
    const float* scores, __half* weights, std::uint64_t batch, float scale) {
  __shared__ float row_max;
  __shared__ float row_sum;
  const auto row = static_cast<std::uint64_t>(blockIdx.x);
  const auto group = static_cast<std::uint64_t>(blockIdx.y);
  if (row >= batch || group >= 4U) return;
  const auto score_base = (row * 4U + group) * batch;
  if (threadIdx.x == 0) {
    float maximum = -INFINITY;
    for (std::uint64_t key = 0; key <= row; ++key)
      maximum = fmaxf(maximum, scores[score_base + key] * scale);
    float denominator = 0.0F;
    for (std::uint64_t key = 0; key <= row; ++key)
      denominator += __expf(scores[score_base + key] * scale - maximum);
    row_max = maximum;
    row_sum = denominator;
  }
  __syncthreads();
  const auto weight_base = (group * batch + row) * batch;
  for (std::uint64_t key = threadIdx.x; key < batch; key += blockDim.x) {
    const auto valid = key <= row;
    const auto value = valid ? __expf(scores[score_base + key] * scale - row_max) / row_sum : 0.0F;
    weights[weight_base + key] = __float2half(value);
  }
}

__global__ void scatter_gqa4_f32_output_kernel(
    const float* source, float* output, std::uint64_t batch,
    std::uint64_t q_head_count, std::uint64_t kv_head, std::uint64_t head_size) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto count = batch * 4U * head_size;
  if (index >= count) return;
  const auto row = index / head_size;
  const auto dim = index % head_size;
  const auto token = row / 4U;
  const auto group = row % 4U;
  const auto q_head = kv_head * 4U + group;
  output[token * q_head_count * head_size + q_head * head_size + dim] = source[index];
}

// Flash-style P x V post-processing for the score-workspace MMA probe.  The
// QK product is already produced by cuBLAS in row-major [query, key] form;
// this kernel keeps the causal softmax online and uses FP16 WMMA for V rather
// than the scalar per-dimension loop in attention_causal_i8kv_mma_post_kernel.
template <std::uint64_t kTileQueries = 16U>
__global__ void attention_score_workspace_flash_pv_gqa4_kernel(
    const float* scores, const std::int8_t* value_cache, const float* value_scales,
    float* output, std::uint64_t batch, std::uint64_t head_size,
    std::uint64_t kv_head_count, std::uint64_t kv_head, std::uint64_t q_head_count,
    std::uint64_t group, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  namespace wmma = nvcuda::wmma;
  constexpr std::uint64_t kTileKeys = 16U;
  constexpr std::uint64_t kHeadSize = 256U;
  __shared__ __half shared_values[kTileKeys * kHeadSize];
  __shared__ __half shared_weights[kTileQueries * kTileKeys];
  __shared__ float shared_value_product[8U * kTileQueries * 16U];
  __shared__ float shared_max[kTileQueries];
  __shared__ float shared_sum[kTileQueries];
  __shared__ float shared_factor[kTileQueries];

  const auto thread = static_cast<std::uint64_t>(threadIdx.x);
  const auto query_start = static_cast<std::uint64_t>(blockIdx.x) * kTileQueries;
  const auto query_token_group = static_cast<std::uint64_t>(blockIdx.y);
  if (query_token_group >= 4U || head_size != kHeadSize) return;
  const auto kv_stride = kv_head_count * kHeadSize;
  if (thread < kTileQueries) {
    shared_max[thread] = -INFINITY;
    shared_sum[thread] = 0.0F;
  }
  float accumulator[kTileQueries]{};
  __syncthreads();
  const auto key_limit = min(batch, query_start + kTileQueries);
  for (std::uint64_t key_start = 0; key_start < key_limit; key_start += kTileKeys) {
    for (std::uint64_t index = thread; index < kTileKeys * kHeadSize; index += blockDim.x) {
      const auto column = index / kHeadSize;
      const auto dim = index % kHeadSize;
      const auto key_token = key_start + column;
      if (key_token < batch) {
        const auto cache_index = key_token * kv_stride + kv_head * kHeadSize + dim;
        shared_values[index] = __float2half(
            static_cast<float>(value_cache[cache_index]) *
            value_scales[key_token * kv_head_count + kv_head]);
      } else {
        shared_values[index] = __float2half(0.0F);
      }
    }
    __syncthreads();
    if (thread < kTileQueries) {
      const auto query_token = query_start + thread;
      const auto score_base = (query_token * 4U + query_token_group) * batch;
      float tile_max = -INFINITY;
      for (std::uint64_t column = 0; column < kTileKeys; ++column) {
        const auto key_token = key_start + column;
        const auto valid = query_token < batch && key_token <= query_token && key_token < batch;
        const auto score = valid ? scores[score_base + key_token] * scale : 0.0F;
        shared_weights[thread * kTileKeys + column] = __float2half(score);
        if (valid) tile_max = fmaxf(tile_max, score);
      }
      const auto previous_max = shared_max[thread];
      const auto next_max = fmaxf(previous_max, tile_max);
      const auto factor = isfinite(previous_max) ? __expf(previous_max - next_max) : 0.0F;
      float next_sum = factor * shared_sum[thread];
      for (std::uint64_t column = 0; column < kTileKeys; ++column) {
        const auto key_token = key_start + column;
        const auto valid = query_token < batch && key_token <= query_token && key_token < batch;
        const auto weight = valid ? __expf(__half2float(shared_weights[thread * kTileKeys + column]) -
                                           next_max) : 0.0F;
        shared_weights[thread * kTileKeys + column] = __float2half(weight);
        next_sum += weight;
      }
      shared_max[thread] = next_max;
      shared_sum[thread] = next_sum;
      shared_factor[thread] = factor;
    }
    __syncthreads();
    if (thread < 256U) {
      const auto warp = thread >> 5U;
      for (std::uint64_t query_row_tile = 0; query_row_tile < kTileQueries;
           query_row_tile += 16U) {
        for (std::uint64_t round = 0; round < 2U; ++round) {
          const auto output_tile = warp + round * 8U;
          const auto offset = output_tile * 16U;
          wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> weight_fragment;
          wmma::load_matrix_sync(weight_fragment, shared_weights + query_row_tile * kTileKeys,
                                 kTileKeys);
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> value_fragment;
          wmma::fragment<wmma::accumulator, 16, 16, 16, float> product_fragment;
          wmma::fill_fragment(product_fragment, 0.0F);
          wmma::load_matrix_sync(value_fragment, shared_values + offset, kHeadSize);
          wmma::mma_sync(product_fragment, weight_fragment, value_fragment, product_fragment);
          wmma::store_matrix_sync(shared_value_product + warp * kTileQueries * 16U,
                                  product_fragment, 16U, wmma::mem_row_major);
          __syncthreads();
          if (thread < kHeadSize) {
            const auto local_dim = thread & 15U;
            const auto output_tile = thread >> 4U;
            if (output_tile >= round * 8U && output_tile < (round + 1U) * 8U) {
              const auto tile_slot = output_tile - round * 8U;
              for (std::uint64_t row = 0; row < 16U; ++row) {
                const auto state_row = query_row_tile + row;
                accumulator[state_row] = accumulator[state_row] * shared_factor[state_row] +
                    shared_value_product[tile_slot * kTileQueries * 16U + row * 16U + local_dim];
              }
            }
          }
          __syncthreads();
        }
      }
    }
  }
  if (thread < kHeadSize) {
    const auto q_head = kv_head * 4U + query_token_group;
    for (std::uint64_t row = 0; row < kTileQueries; ++row) {
      const auto query_token = query_start + row;
      if (query_token < batch) {
        output[query_token * q_head_count * kHeadSize + q_head * kHeadSize + thread] =
            accumulator[row] / shared_sum[row];
      }
    }
  }
#else
  (void)scores;
  (void)value_cache;
  (void)value_scales;
  (void)output;
  (void)batch;
  (void)head_size;
  (void)kv_head_count;
  (void)kv_head;
  (void)q_head_count;
  (void)group;
  (void)scale;
#endif
}

// Qwen3.5 standard-attention geometry has four Q heads per KV head. Process
// that GQA group in one CTA: each pair of warps produces scores for one Q
// head, while the value-cache walk is shared by the CTA's four groups.
template <bool kF16Kv, bool kInt8Kv = false>
__global__ void attention_causal_f32_gqa4_batched_kernel(
    const float* query, const std::int8_t* query_int8, const float* query_scales,
    const void* key_source, const void* value_source, float* output,
    const float* key_scales, const float* value_scales,
    std::uint64_t batch, std::uint64_t head_size, std::uint64_t kv_head_count,
    float scale) {
  extern __shared__ float scores[];
  const auto query_token = static_cast<std::uint64_t>(blockIdx.x);
  const auto kv_head = static_cast<std::uint64_t>(blockIdx.y);
  if (query_token >= batch || kv_head >= kv_head_count) return;
  constexpr std::uint64_t kQPerKv = 4;
  const auto tx = static_cast<std::uint64_t>(threadIdx.x);
  const auto warp = tx >> 5U;
  const auto lane = tx & 31U;
  const auto group = warp >> 1U;
  const auto query_head = kv_head * kQPerKv + group;
  const auto q_base = (query_token * kv_head_count * kQPerKv + query_head) * head_size;
  auto key_at = [&](std::uint64_t index, std::uint64_t token) {
    if constexpr (kF16Kv) {
      return __half2float(static_cast<const __half*>(key_source)[index]);
    }
    if constexpr (kInt8Kv) {
      return static_cast<float>(static_cast<const std::int8_t*>(key_source)[index]) *
             key_scales[token * kv_head_count + kv_head];
    }
    return static_cast<const float*>(key_source)[index];
  };
  auto value_at = [&](std::uint64_t index, std::uint64_t token) {
    if constexpr (kF16Kv) {
      return __half2float(static_cast<const __half*>(value_source)[index]);
    }
    if constexpr (kInt8Kv) {
      return static_cast<float>(static_cast<const std::int8_t*>(value_source)[index]) *
             value_scales[token * kv_head_count + kv_head];
    }
    return static_cast<const float*>(value_source)[index];
  };
  for (std::uint64_t token = warp & 1U; token <= query_token; token += 2U) {
    float sum = 0.0F;
    const auto k_base = (token * kv_head_count + kv_head) * head_size;
    if constexpr (kInt8Kv) {
      if (query_int8 != nullptr && query_scales != nullptr) {
        int dot = 0;
        for (std::uint64_t index = lane * 4U; index < head_size; index += 32U * 4U) {
          const auto q_word = *reinterpret_cast<const int*>(query_int8 + q_base + index);
          const auto k_word = *reinterpret_cast<const int*>(static_cast<const std::int8_t*>(key_source) + k_base + index);
          dot = __dp4a(q_word, k_word, dot);
        }
        for (int offset = 16; offset > 0; offset >>= 1)
          dot += __shfl_down_sync(0xFFFFFFFFU, dot, offset);
        sum = static_cast<float>(dot) *
              query_scales[query_token * (kv_head_count * kQPerKv) + query_head] *
              key_scales[token * kv_head_count + kv_head];
      } else {
        for (std::uint64_t index = lane; index < head_size; index += 32U)
          sum += query[q_base + index] * key_at(k_base + index, token);
      }
    } else {
      for (std::uint64_t index = lane; index < head_size; index += 32U)
        sum += query[q_base + index] * key_at(k_base + index, token);
    }
    // The INT8 query path has already reduced its DP4A accumulator above.
    // Reducing the scaled value a second time overcounts every warp lane on
    // pre-WMMA devices (the SM61 fallback path).
    if constexpr (!kInt8Kv) {
      for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
      }
    } else if (query_int8 == nullptr || query_scales == nullptr) {
      for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
      }
    }
    if (lane == 0) scores[group * batch + token] = sum * scale;
  }
  __syncthreads();
  if (tx < kQPerKv) {
    const auto score_base = tx * batch;
    float max_score = -INFINITY;
    for (std::uint64_t token = 0; token <= query_token; ++token)
      max_score = fmaxf(max_score, scores[score_base + token]);
    float denom = 0.0F;
    for (std::uint64_t token = 0; token <= query_token; ++token) {
      const float value = expf(scores[score_base + token] - max_score);
      scores[score_base + token] = value;
      denom += value;
    }
    const float inv_denom = 1.0F / denom;
    for (std::uint64_t token = 0; token <= query_token; ++token)
      scores[score_base + token] *= inv_denom;
  }
  __syncthreads();
  const auto output_group = tx >> 6U;
  const auto output_lane = tx & 63U;
  const auto output_head = kv_head * kQPerKv + output_group;
  const auto output_base = (query_token * kv_head_count * kQPerKv + output_head) * head_size;
  const auto score_base = output_group * batch;
  for (std::uint64_t head_index = output_lane; head_index < head_size; head_index += 64U) {
    float sum = 0.0F;
    for (std::uint64_t token = 0; token <= query_token; ++token) {
      const auto value_index = (token * kv_head_count + kv_head) * head_size + head_index;
      sum += scores[score_base + token] * value_at(value_index, token);
    }
    output[output_base + head_index] = sum;
  }
}

// Pascal has DP4A but no INT8 WMMA. Keep its GQA fallback deliberately
// simple: one CTA owns one query head, avoiding the four-head shared-score
// packing used by the newer path. This is a correctness-first route for the
// legacy architecture and still uses DP4A for the QK dot products.
__global__ void attention_causal_i8kv_dp4a_gqa4_batched_kernel(
    const float* query, const std::int8_t* query_int8, const float* query_scales,
    const std::int8_t* key_cache, const std::int8_t* value_cache,
    const float* key_scales, const float* value_scales, float* output,
    std::uint64_t batch, std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, float scale) {
  extern __shared__ float shared[];
  float* scores = shared;
  const auto query_token = static_cast<std::uint64_t>(blockIdx.x);
  const auto q_head = static_cast<std::uint64_t>(blockIdx.y);
  if (query_token >= batch || q_head >= q_head_count) return;
  const auto q_per_kv = q_head_count / kv_head_count;
  const auto kv_head = q_head / q_per_kv;
  const auto q_base = (query_token * q_head_count + q_head) * head_size;
  const auto lane = static_cast<std::uint64_t>(threadIdx.x & 31U);
  const auto warp = static_cast<std::uint64_t>(threadIdx.x >> 5U);

  for (std::uint64_t token = warp; token <= query_token; token += 8U) {
    const auto k_base = (token * kv_head_count + kv_head) * head_size;
    float dot = 0.0F;
    if (query_int8 != nullptr && query_scales != nullptr) {
      int accumulator = 0;
      for (std::uint64_t index = lane * 4U; index < head_size; index += 32U * 4U) {
        const auto q_word = *reinterpret_cast<const int*>(query_int8 + q_base + index);
        const auto k_word = *reinterpret_cast<const int*>(key_cache + k_base + index);
        accumulator = __dp4a(q_word, k_word, accumulator);
      }
      for (int offset = 16; offset > 0; offset >>= 1) {
        accumulator += __shfl_down_sync(0xFFFFFFFFU, accumulator, offset);
      }
      if (lane == 0) {
        dot = static_cast<float>(accumulator) *
              query_scales[query_token * q_head_count + q_head] *
              key_scales[token * kv_head_count + kv_head];
      }
    } else {
      for (std::uint64_t index = lane; index < head_size; index += 32U) {
        dot += query[q_base + index] *
               static_cast<float>(key_cache[k_base + index]) *
               key_scales[token * kv_head_count + kv_head];
      }
      for (int offset = 16; offset > 0; offset >>= 1) {
        dot += __shfl_down_sync(0xFFFFFFFFU, dot, offset);
      }
    }
    if (lane == 0) scores[token] = dot * scale;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float maximum = -INFINITY;
    for (std::uint64_t token = 0; token <= query_token; ++token) {
      maximum = fmaxf(maximum, scores[token]);
    }
    float denominator = 0.0F;
    for (std::uint64_t token = 0; token <= query_token; ++token) {
      scores[token] = expf(scores[token] - maximum);
      denominator += scores[token];
    }
    const auto inverse = 1.0F / denominator;
    for (std::uint64_t token = 0; token <= query_token; ++token) {
      scores[token] *= inverse;
    }
  }
  __syncthreads();
  const auto head_index = static_cast<std::uint64_t>(threadIdx.x);
  if (head_index < head_size) {
    float value = 0.0F;
    for (std::uint64_t token = 0; token <= query_token; ++token) {
      const auto value_index = (token * kv_head_count + kv_head) * head_size + head_index;
      value += scores[token] * static_cast<float>(value_cache[value_index]) *
               value_scales[token * kv_head_count + kv_head];
    }
    output[q_base + head_index] = value;
  }
}

// Streaming GQA fallback for large prompt batches. The original GQA kernel
// stores four full score vectors per CTA in shared memory; that exceeds the
// SM86 limit once batch is large. This kernel processes eight causal keys at a
// time and carries an online softmax, keeping shared memory constant while
// preserving the same F32 attention and KV element conversion.
template <bool kF16Kv, bool kInt8Kv = false>
__global__ void attention_causal_f32_gqa4_streaming_batched_kernel(
    const float* query, const std::int8_t* query_int8, const float* query_scales,
    const void* key_source, const void* value_source, float* output,
    const float* key_scales, const float* value_scales,
    std::uint64_t batch, std::uint64_t head_size, std::uint64_t kv_head_count,
    float scale) {
  extern __shared__ float shared[];
  float* scores = shared;
  float* running_max = shared + 8;
  float* running_sum = shared + 9;
  float* chunk_factor = shared + 10;
  const auto query_token = static_cast<std::uint64_t>(blockIdx.x);
  const auto kv_head = static_cast<std::uint64_t>(blockIdx.y);
  if (query_token >= batch || kv_head >= kv_head_count) return;
  constexpr std::uint64_t kQPerKv = 4;
  const auto tx = static_cast<std::uint64_t>(threadIdx.x);
  const auto warp = tx >> 5U;
  const auto lane = tx & 31U;
  const auto group = warp >> 1U;
  const auto query_head = kv_head * kQPerKv + group;
  const auto q_base = (query_token * kv_head_count * kQPerKv + query_head) * head_size;
  auto key_at = [&](std::uint64_t index, std::uint64_t token) {
    if constexpr (kF16Kv) return __half2float(static_cast<const __half*>(key_source)[index]);
    if constexpr (kInt8Kv)
      return static_cast<float>(static_cast<const std::int8_t*>(key_source)[index]) *
             key_scales[token * kv_head_count + kv_head];
    return static_cast<const float*>(key_source)[index];
  };
  auto value_at = [&](std::uint64_t index, std::uint64_t token) {
    if constexpr (kF16Kv) return __half2float(static_cast<const __half*>(value_source)[index]);
    if constexpr (kInt8Kv)
      return static_cast<float>(static_cast<const std::int8_t*>(value_source)[index]) *
             value_scales[token * kv_head_count + kv_head];
    return static_cast<const float*>(value_source)[index];
  };
  const auto head_index = tx;
  float accumulator = 0.0F;
  if (tx == 0) {
    *running_max = -INFINITY;
    *running_sum = 0.0F;
  }
  __syncthreads();
  for (std::uint64_t token_base = 0; token_base <= query_token; token_base += 8U) {
    const auto token = token_base + warp;
    float dot = 0.0F;
    if (token <= query_token) {
      const auto k_base = (token * kv_head_count + kv_head) * head_size;
      if constexpr (kInt8Kv) {
        if (query_int8 != nullptr && query_scales != nullptr) {
          int dot_i8 = 0;
          for (std::uint64_t index = lane * 4U; index < head_size; index += 32U * 4U) {
            const auto q_word = *reinterpret_cast<const int*>(query_int8 + q_base + index);
            const auto k_word = *reinterpret_cast<const int*>(static_cast<const std::int8_t*>(key_source) + k_base + index);
            dot_i8 = __dp4a(q_word, k_word, dot_i8);
          }
          for (int offset = 16; offset > 0; offset >>= 1)
            dot_i8 += __shfl_down_sync(0xFFFFFFFFU, dot_i8, offset);
          dot = static_cast<float>(dot_i8) *
                query_scales[query_token * (kv_head_count * kQPerKv) + query_head] *
                key_scales[token * kv_head_count + kv_head];
        } else {
          for (std::uint64_t index = lane; index < head_size; index += 32U)
            dot += query[q_base + index] * key_at(k_base + index, token);
        }
      } else {
        for (std::uint64_t index = lane; index < head_size; index += 32U)
          dot += query[q_base + index] * key_at(k_base + index, token);
      }
      if constexpr (!kInt8Kv) {
        for (int offset = 16; offset > 0; offset >>= 1) {
          dot += __shfl_down_sync(0xFFFFFFFFU, dot, offset);
        }
      } else if (query_int8 == nullptr || query_scales == nullptr) {
        for (int offset = 16; offset > 0; offset >>= 1) {
          dot += __shfl_down_sync(0xFFFFFFFFU, dot, offset);
        }
      }
    }
    if (lane == 0) scores[warp] = token <= query_token ? dot * scale : -INFINITY;
    __syncthreads();
    if (tx == 0) {
      const float previous_max = *running_max;
      const float previous_sum = *running_sum;
      float next_max = previous_max;
      for (int index = 0; index < 8; ++index) next_max = fmaxf(next_max, scores[index]);
      const float factor = isfinite(previous_max) ? expf(previous_max - next_max) : 0.0F;
      float next_sum = factor * previous_sum;
      for (int index = 0; index < 8; ++index) {
        scores[index] = expf(scores[index] - next_max);
        next_sum += scores[index];
      }
      *running_max = next_max;
      *running_sum = next_sum;
      *chunk_factor = factor;
    }
    __syncthreads();
    accumulator *= *chunk_factor;
    for (int index = 0; index < 8; ++index) {
      const auto token_index = token_base + static_cast<std::uint64_t>(index);
      if (token_index <= query_token && head_index < head_size) {
        const auto value_base = (token_index * kv_head_count + kv_head) * head_size;
        accumulator += scores[index] * value_at(value_base + head_index, token_index);
      }
    }
    __syncthreads();
  }
  // The chunk loop above accumulated all values directly. running_sum is the
  // final softmax denominator; no score vector proportional to context lives
  // in shared memory.
  __syncthreads();
  if (head_index < head_size) {
    const auto output_base = (query_token * kv_head_count * kQPerKv + query_head) * head_size;
    output[output_base + head_index] = accumulator / *running_sum;
  }
}

__global__ void write_f32_to_f16_kv_cache_device_index_kernel(
    const float* key, const float* value, const std::uint64_t* visible_context_length,
    __half* key_cache, __half* value_cache, std::uint64_t element_count,
    std::uint64_t context_capacity) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= element_count) {
    return;
  }
  const auto visible = min(visible_context_length[0], context_capacity);
  if (visible == 0) {
    return;
  }
  const auto cache_index = (visible - 1U) * element_count + index;
  key_cache[cache_index] = __float2half(key[index]);
  value_cache[cache_index] = __float2half(value[index]);
}

__global__ void write_f32_to_f16_kv_cache_batched_kernel(
    const float* key, const float* value, __half* key_cache, __half* value_cache,
    std::uint64_t start_token, std::uint64_t batch, std::uint64_t element_count,
    std::uint64_t context_capacity) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto total = batch * element_count;
  if (index >= total) {
    return;
  }
  const auto token = index / element_count;
  const auto element = index % element_count;
  const auto cache_token = start_token + token;
  if (cache_token >= context_capacity) {
    return;
  }
  const auto cache_index = cache_token * element_count + element;
  key_cache[cache_index] = __float2half(key[index]);
  value_cache[cache_index] = __float2half(value[index]);
}

__global__ void write_f32_to_i8_kv_cache_batched_kernel(
    const float* key, const float* value, std::int8_t* key_cache, std::int8_t* value_cache,
    float* key_scales, float* value_scales, std::uint64_t start_token, std::uint64_t batch,
    std::uint64_t head_count, std::uint64_t head_size, std::uint64_t context_capacity,
    std::uint64_t key_scale_group_size) {
  extern __shared__ float partials[];
  const auto token_head = static_cast<std::uint64_t>(blockIdx.x);
  const auto use_value = blockIdx.y != 0U;
  const auto total = batch * head_count;
  if (token_head >= total) return;
  const auto token = token_head / head_count;
  const auto head = token_head % head_count;
  const auto cache_token = start_token + token;
  if (cache_token >= context_capacity) return;
  const auto* input = use_value ? value : key;
  auto* cache = use_value ? value_cache : key_cache;
  auto* scales = use_value ? value_scales : key_scales;
  const auto input_base = token_head * head_size;
  const auto groups = use_value || key_scale_group_size == 0
                          ? 1U
                          : (head_size + key_scale_group_size - 1U) / key_scale_group_size;
  for (std::uint64_t group = 0; group < groups; ++group) {
    const auto group_size = use_value || key_scale_group_size == 0 ? head_size : key_scale_group_size;
    const auto group_start = group * group_size;
    const auto group_end = min(head_size, group_start + group_size);
    float local_max_abs = 0.0F;
    for (std::uint64_t index = group_start + threadIdx.x; index < group_end;
         index += blockDim.x)
      local_max_abs = fmaxf(local_max_abs, fabsf(input[input_base + index]));
    partials[group * blockDim.x + threadIdx.x] = local_max_abs;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
      if (threadIdx.x < stride)
        partials[group * blockDim.x + threadIdx.x] =
            fmaxf(partials[group * blockDim.x + threadIdx.x],
                  partials[group * blockDim.x + threadIdx.x + stride]);
      __syncthreads();
    }
    const auto scale_index = use_value
                                 ? cache_token * head_count + head
                                 : (cache_token * head_count + head) * groups + group;
    if (threadIdx.x == 0)
      scales[scale_index] = partials[group * blockDim.x] == 0.0F
                                ? 1.0F
                                : partials[group * blockDim.x] / 127.0F;
    __syncthreads();
    for (std::uint64_t index = group_start + threadIdx.x; index < group_end;
         index += blockDim.x) {
      const auto cache_index = (cache_token * head_count + head) * head_size + index;
      cache[cache_index] = quantize_symmetric_to_i8_device(input[input_base + index], scales[scale_index]);
    }
    __syncthreads();
  }
}

__global__ void write_f32_to_i8_kv_cache_paged_kernel(
    const float* key, const float* value, const std::uint32_t* block_table,
    std::int8_t* key_pages, std::int8_t* value_pages, float* key_scale_pages,
    float* value_scale_pages, std::uint64_t start_token, std::uint64_t batch,
    std::uint64_t page_size, std::uint64_t head_count, std::uint64_t head_size,
    std::uint64_t key_scale_group_size) {
  extern __shared__ float partials[];
  const auto token_head = static_cast<std::uint64_t>(blockIdx.x);
  const auto use_value = blockIdx.y != 0U;
  if (token_head >= batch * head_count) {
    return;
  }
  const auto token = token_head / head_count;
  const auto head = token_head % head_count;
  const auto logical_token = start_token + token;
  const auto physical_page =
      static_cast<std::uint64_t>(block_table[logical_token / page_size]);
  const auto page_token = logical_token % page_size;
  const auto* input = use_value ? value : key;
  auto* pages = use_value ? value_pages : key_pages;
  auto* scale_pages = use_value ? value_scale_pages : key_scale_pages;
  const auto input_base = token_head * head_size;
  const auto groups = use_value || key_scale_group_size == 0
                          ? 1U
                          : (head_size + key_scale_group_size - 1U) / key_scale_group_size;
  for (std::uint64_t group = 0; group < groups; ++group) {
    const auto group_size = use_value || key_scale_group_size == 0
                                ? head_size
                                : key_scale_group_size;
    const auto begin = group * group_size;
    const auto end = min(head_size, begin + group_size);
    float local_max = 0.0F;
    for (std::uint64_t dim = begin + threadIdx.x; dim < end; dim += blockDim.x) {
      local_max = fmaxf(local_max, fabsf(input[input_base + dim]));
    }
    partials[threadIdx.x] = local_max;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
      if (threadIdx.x < stride) {
        partials[threadIdx.x] = fmaxf(partials[threadIdx.x],
                                      partials[threadIdx.x + stride]);
      }
      __syncthreads();
    }
    const auto physical_row =
        (physical_page * page_size + page_token) * head_count + head;
    const auto key_groups = key_scale_group_size == 0
                                ? 1U
                                : (head_size + key_scale_group_size - 1U) / key_scale_group_size;
    const auto scale_index = use_value ? physical_row : physical_row * key_groups + group;
    if (threadIdx.x == 0) {
      scale_pages[scale_index] =
          partials[0] == 0.0F ? 1.0F : partials[0] / 127.0F;
    }
    __syncthreads();
    for (std::uint64_t dim = begin + threadIdx.x; dim < end; dim += blockDim.x) {
      pages[physical_row * head_size + dim] =
          quantize_symmetric_to_i8_device(input[input_base + dim], scale_pages[scale_index]);
    }
    __syncthreads();
  }
}

__global__ void write_f32_to_i8_kv_cache_device_index_kernel(
    const float* key, const float* value, const std::uint64_t* visible_context_length,
    std::int8_t* key_cache, std::int8_t* value_cache, float* key_scales, float* value_scales,
    std::uint64_t head_count, std::uint64_t head_size, std::uint64_t context_capacity,
    std::uint64_t key_scale_group_size) {
  extern __shared__ float partials[];
  const auto head = static_cast<std::uint64_t>(blockIdx.x);
  const auto use_value = blockIdx.y != 0U;
  if (head >= head_count) {
    return;
  }
  const auto visible = min(visible_context_length[0], context_capacity);
  if (visible == 0) {
    return;
  }

  const auto* input = use_value ? value : key;
  auto* cache = use_value ? value_cache : key_cache;
  auto* scales = use_value ? value_scales : key_scales;
  const auto input_base = head * head_size;
  const auto groups = key_scale_group_size == 0 ? 1U : (head_size + key_scale_group_size - 1U) / key_scale_group_size;
  if (key_scale_group_size != 0) {
    for (std::uint64_t group = 0; group < groups; ++group) {
      const auto begin = group * key_scale_group_size;
      const auto end = min(head_size, begin + key_scale_group_size);
      float local_max_abs = 0.0F;
      for (std::uint64_t index = begin + threadIdx.x; index < end; index += blockDim.x)
        local_max_abs = fmaxf(local_max_abs, fabsf(input[input_base + index]));
      partials[threadIdx.x] = local_max_abs;
      __syncthreads();
      for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) partials[threadIdx.x] = fmaxf(partials[threadIdx.x], partials[threadIdx.x + stride]);
        __syncthreads();
      }
      const auto scale_index = ((visible - 1U) * head_count + head) * groups + group;
      if (threadIdx.x == 0) scales[scale_index] = partials[0] == 0.0F ? 1.0F : partials[0] / 127.0F;
      __syncthreads();
      for (std::uint64_t index = begin + threadIdx.x; index < end; index += blockDim.x)
        cache[(visible - 1U) * head_count * head_size + head * head_size + index] = quantize_symmetric_to_i8_device(input[input_base + index], scales[scale_index]);
      __syncthreads();
    }
    return;
  }
  float local_max_abs = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < head_size; index += blockDim.x) {
    local_max_abs = fmaxf(local_max_abs, fabsf(input[input_base + index]));
  }
  partials[threadIdx.x] = local_max_abs;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partials[threadIdx.x] = fmaxf(partials[threadIdx.x], partials[threadIdx.x + stride]);
    }
    __syncthreads();
  }

  const auto scale_index = (visible - 1U) * head_count + head;
  if (threadIdx.x == 0) {
    scales[scale_index] = partials[0] == 0.0F ? 1.0F : partials[0] / 127.0F;
  }
  __syncthreads();

  const auto cache_base = scale_index * head_size;
  for (std::uint64_t index = threadIdx.x; index < head_size; index += blockDim.x) {
    cache[cache_base + index] =
        quantize_symmetric_to_i8_device(input[input_base + index], scales[scale_index]);
  }
}

__global__ void convert_f32_to_f16_kernel(const float* input, __half* output, std::size_t count) {
  const auto index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) {
    return;
  }
  output[index] = __float2half(input[index]);
}

double launch_attention_scores_f32_kernel(const void* query_device_ptr, const void* key_device_ptr,
                                          void* output_device_ptr, std::uint64_t head_size,
                                          std::uint64_t q_head_count, std::uint64_t kv_head_count,
                                          float scale) {
  if (query_device_ptr == nullptr) {
    throw std::runtime_error("CUDA attention scores query device pointer cannot be null");
  }
  if (key_device_ptr == nullptr) {
    throw std::runtime_error("CUDA attention scores key device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA attention scores output device pointer cannot be null");
  }

  constexpr int kBlockSize = 256;

  const auto* query = static_cast<const float*>(query_device_ptr);
  const auto* key = static_cast<const float*>(key_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);
  const auto shared_bytes = static_cast<std::size_t>(kBlockSize) * sizeof(float);

  EventTimer timer;
  timer.start();
  attention_scores_f32_kernel<<<checked_to_size(q_head_count, "CUDA attention q heads"), kBlockSize,
                                shared_bytes>>>(query, key, output, head_size, q_head_count,
                                                kv_head_count, scale);
  check(cudaGetLastError(), "attention_scores_f32_kernel launch");
  return timer.stop();
}

double launch_attention_kcache_scores_f32_kernel(
    const void* query_device_ptr, const void* key_cache_device_ptr, void* output_device_ptr,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_length, float scale, std::uint64_t key_cache_bytes_per_element) {
  if (query_device_ptr == nullptr) {
    throw std::runtime_error("CUDA attention K-cache scores query device pointer cannot be null");
  }
  if (key_cache_device_ptr == nullptr) {
    throw std::runtime_error("CUDA attention K-cache scores cache device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA attention K-cache scores output device pointer cannot be null");
  }

  constexpr int kBlockSize = 256;

  const auto* query = static_cast<const float*>(query_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);
  const auto shared_bytes = static_cast<std::size_t>(kBlockSize) * sizeof(float);
  const dim3 grid(checked_to_size(q_head_count, "CUDA attention K-cache q heads"),
                  checked_to_size(context_length, "CUDA attention K-cache context length"));

  EventTimer timer;
  timer.start();
  if (key_cache_bytes_per_element == sizeof(float)) {
    attention_kcache_scores_f32_kernel<<<grid, kBlockSize, shared_bytes>>>(
        query, static_cast<const float*>(key_cache_device_ptr), output, head_size, q_head_count,
        kv_head_count, context_length, scale);
  } else {
    attention_kcache_scores_cache_flexible_f32_kernel<<<grid, kBlockSize, shared_bytes>>>(
        query, key_cache_device_ptr, output, head_size, q_head_count, kv_head_count, context_length,
        scale, key_cache_bytes_per_element);
  }
  check(cudaGetLastError(), "attention_kcache_scores_f32_kernel launch");
  return timer.stop();
}

double launch_attention_kcache_scores_f16_visible_context_kernel(
    const void* query_device_ptr, const void* key_cache_device_ptr,
    const void* visible_context_length_device_ptr, void* output_device_ptr,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_capacity, float scale) {
  constexpr int kBlockSize = 256;
  const dim3 grid(checked_to_size(q_head_count, "CUDA F16 visible attention q heads"),
                  checked_to_size(context_capacity, "CUDA F16 visible attention context"));
  const auto* query = static_cast<const float*>(query_device_ptr);
  const auto* key_cache = static_cast<const __half*>(key_cache_device_ptr);
  const auto* visible_context_length =
      static_cast<const std::uint64_t*>(visible_context_length_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);
  EventTimer timer;
  timer.start();
  attention_kcache_scores_f16_visible_context_kernel<<<
      grid, kBlockSize, static_cast<std::size_t>(kBlockSize) * sizeof(float)>>>(
      query, key_cache, visible_context_length, output, head_size, q_head_count, kv_head_count,
      context_capacity, scale);
  check(cudaGetLastError(), "attention_kcache_scores_f16_visible_context_kernel launch");
  return timer.stop();
}

double launch_quantize_f32_to_i8_per_head_kernel(const void* input_device_ptr,
                                                 void* output_device_ptr, void* scales_device_ptr,
                                                 std::uint64_t head_count,
                                                 std::uint64_t head_size) {
  if (input_device_ptr == nullptr) {
    throw std::runtime_error("CUDA per-head INT8 quantize input device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA per-head INT8 quantize output device pointer cannot be null");
  }
  if (scales_device_ptr == nullptr) {
    throw std::runtime_error("CUDA per-head INT8 quantize scales device pointer cannot be null");
  }

  const auto block_size = reduction_block_size(head_size);
  const auto* input = static_cast<const float*>(input_device_ptr);
  auto* output = static_cast<std::int8_t*>(output_device_ptr);
  auto* scales = static_cast<float*>(scales_device_ptr);

  EventTimer timer;
  timer.start();
  quantize_f32_to_i8_per_head_kernel<<<
      checked_to_size(head_count, "CUDA per-head INT8 quantize head count"), block_size,
      static_cast<std::size_t>(block_size) * sizeof(float)>>>(input, output, scales, head_count,
                                                              head_size);
  check(cudaGetLastError(), "quantize_f32_to_i8_per_head_kernel launch");
  return timer.stop();
}

double launch_attention_kcache_scores_i8_kernel(
    const void* query_device_ptr, const void* query_scales_device_ptr,
    const void* key_cache_device_ptr, const void* key_scales_device_ptr, void* output_device_ptr,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_length, float scale, std::uint64_t key_scale_group_size) {
  if (query_device_ptr == nullptr || query_scales_device_ptr == nullptr ||
      key_cache_device_ptr == nullptr || key_scales_device_ptr == nullptr ||
      output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA INT8 attention K-cache score device pointer cannot be null");
  }

  const bool tiled = context_length >= kInt8ScoreWarpsPerBlock;
  const auto dot_work_items = head_size % 4U == 0U ? head_size / 4U : head_size;
  const auto block_size = reduction_block_size(dot_work_items);
  const dim3 grid(
      checked_to_size(q_head_count, "CUDA INT8 attention K-cache q heads"),
      checked_to_size(tiled ? (context_length + kInt8ScoreWarpsPerBlock - 1U) /
                                kInt8ScoreWarpsPerBlock
                           : context_length,
                      "CUDA INT8 attention K-cache context tiles"));
  const auto* query = static_cast<const std::int8_t*>(query_device_ptr);
  const auto* query_scales = static_cast<const float*>(query_scales_device_ptr);
  const auto* key_cache = static_cast<const std::int8_t*>(key_cache_device_ptr);
  const auto* key_scales = static_cast<const float*>(key_scales_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);

  EventTimer timer;
  timer.start();
  if (tiled) {
    attention_kcache_scores_i8_tiled_kernel<<<grid, kInt8ScoreThreadsPerBlock>>>(
        query, query_scales, key_cache, key_scales, output, head_size, q_head_count, kv_head_count,
        context_length, scale, key_scale_group_size);
  } else {
    attention_kcache_scores_i8_kernel<<<grid, block_size>>>(
        query, query_scales, key_cache, key_scales, output, head_size, q_head_count, kv_head_count,
        context_length, scale, key_scale_group_size);
  }
  check(cudaGetLastError(), "attention_kcache_scores_i8_kernel launch");
  return timer.stop();
}

double launch_attention_kcache_scores_i8_visible_context_kernel(
    const void* query_device_ptr, const void* query_scales_device_ptr,
    const void* key_cache_device_ptr, const void* key_scales_device_ptr,
    const void* visible_context_length_device_ptr, void* output_device_ptr,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_capacity, float scale, std::uint64_t key_scale_group_size) {
  if (query_device_ptr == nullptr || query_scales_device_ptr == nullptr ||
      key_cache_device_ptr == nullptr || key_scales_device_ptr == nullptr ||
      visible_context_length_device_ptr == nullptr || output_device_ptr == nullptr) {
    throw std::runtime_error(
        "CUDA INT8 visible attention K-cache score device pointer cannot be null");
  }

  const bool tiled = context_capacity >= kInt8ScoreWarpsPerBlock;
  const auto dot_work_items = head_size % 4U == 0U ? head_size / 4U : head_size;
  const auto block_size = reduction_block_size(dot_work_items);
  const dim3 grid(
      checked_to_size(q_head_count, "CUDA INT8 visible attention q heads"),
      checked_to_size(tiled ? (context_capacity + kInt8ScoreWarpsPerBlock - 1U) /
                                kInt8ScoreWarpsPerBlock
                           : context_capacity,
                      "CUDA INT8 visible attention context tiles"));
  const auto* query = static_cast<const std::int8_t*>(query_device_ptr);
  const auto* query_scales = static_cast<const float*>(query_scales_device_ptr);
  const auto* key_cache = static_cast<const std::int8_t*>(key_cache_device_ptr);
  const auto* key_scales = static_cast<const float*>(key_scales_device_ptr);
  const auto* visible_context_length =
      static_cast<const std::uint64_t*>(visible_context_length_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);

  EventTimer timer;
  timer.start();
  if (tiled) {
    attention_kcache_scores_i8_tiled_visible_context_kernel<<<
        grid, kInt8ScoreThreadsPerBlock>>>(
        query, query_scales, key_cache, key_scales, visible_context_length, output, head_size,
        q_head_count, kv_head_count, context_capacity, scale, key_scale_group_size);
  } else {
    attention_kcache_scores_i8_visible_context_kernel<<<grid, block_size>>>(
        query, query_scales, key_cache, key_scales, visible_context_length, output, head_size,
        q_head_count, kv_head_count, context_capacity, scale, key_scale_group_size);
  }
  check(cudaGetLastError(), "attention_kcache_scores_i8_visible_context_kernel launch");
  return timer.stop();
}

double launch_attention_values_f32_kernel(const void* weights_device_ptr,
                                          const void* value_cache_device_ptr,
                                          void* output_device_ptr, std::uint64_t head_size,
                                          std::uint64_t q_head_count, std::uint64_t kv_head_count,
                                          std::uint64_t context_length,
                                          std::uint64_t value_cache_bytes_per_element) {
  if (weights_device_ptr == nullptr) {
    throw std::runtime_error("CUDA attention values weights device pointer cannot be null");
  }
  if (value_cache_device_ptr == nullptr) {
    throw std::runtime_error("CUDA attention values cache device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA attention values output device pointer cannot be null");
  }

  constexpr int kBlockSize = 128;

  const auto* weights = static_cast<const float*>(weights_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);
  const auto head_blocks = (head_size + static_cast<std::uint64_t>(kBlockSize) - 1U) /
                           static_cast<std::uint64_t>(kBlockSize);
  const dim3 grid(checked_to_size(q_head_count, "CUDA attention values q heads"),
                  checked_to_size(head_blocks, "CUDA attention values head blocks"));

  EventTimer timer;
  timer.start();
  if (value_cache_bytes_per_element == sizeof(float)) {
    attention_values_f32_kernel<<<grid, kBlockSize>>>(
        weights, static_cast<const float*>(value_cache_device_ptr), output, head_size, q_head_count,
        kv_head_count, context_length);
  } else {
    attention_values_cache_flexible_f32_kernel<<<grid, kBlockSize>>>(
        weights, value_cache_device_ptr, output, head_size, q_head_count, kv_head_count,
        context_length, value_cache_bytes_per_element);
  }
  check(cudaGetLastError(), "attention_values_f32_kernel launch");
  return timer.stop();
}

double launch_attention_values_f16_visible_context_kernel(
    const void* weights_device_ptr, const void* value_cache_device_ptr,
    const void* visible_context_length_device_ptr, void* output_device_ptr,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_capacity) {
  constexpr int kBlockSize = 128;
  const auto head_blocks = (head_size + static_cast<std::uint64_t>(kBlockSize) - 1U) /
                           static_cast<std::uint64_t>(kBlockSize);
  const dim3 grid(checked_to_size(q_head_count, "CUDA F16 visible attention q heads"),
                  checked_to_size(head_blocks, "CUDA F16 visible attention head blocks"));
  const auto* weights = static_cast<const float*>(weights_device_ptr);
  const auto* value_cache = static_cast<const __half*>(value_cache_device_ptr);
  const auto* visible_context_length =
      static_cast<const std::uint64_t*>(visible_context_length_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);
  EventTimer timer;
  timer.start();
  attention_values_f16_visible_context_kernel<<<grid, kBlockSize>>>(
      weights, value_cache, visible_context_length, output, head_size, q_head_count,
      kv_head_count, context_capacity);
  check(cudaGetLastError(), "attention_values_f16_visible_context_kernel launch");
  return timer.stop();
}

double launch_attention_causal_f32_batched_kernel(
    const void* query_device_ptr, const void* key_device_ptr, const void* value_device_ptr,
    void* output_device_ptr, std::uint64_t batch, std::uint64_t head_size,
    std::uint64_t q_head_count, std::uint64_t kv_head_count, float scale) {
  if (query_device_ptr == nullptr || key_device_ptr == nullptr || value_device_ptr == nullptr ||
      output_device_ptr == nullptr || batch == 0 || head_size == 0 || q_head_count == 0 ||
      kv_head_count == 0 || q_head_count % kv_head_count != 0) {
    throw std::runtime_error("CUDA causal batched attention arguments are invalid");
  }
  const dim3 grid(static_cast<unsigned int>(batch), static_cast<unsigned int>(q_head_count), 1);
  constexpr int block_size = 256;
  EventTimer timer;
  timer.start();
  if (head_size == 256 && q_head_count == kv_head_count * 4) {
    const dim3 gqa_grid(static_cast<unsigned int>(batch), static_cast<unsigned int>(kv_head_count), 1);
    if (batch <= 3000) {
      attention_causal_f32_gqa4_batched_kernel<false><<<gqa_grid, block_size, 4 * batch * sizeof(float)>>>(
          static_cast<const float*>(query_device_ptr), nullptr, nullptr, key_device_ptr, value_device_ptr,
          static_cast<float*>(output_device_ptr), nullptr, nullptr, batch, head_size,
          kv_head_count, scale);
    } else {
      attention_causal_f32_gqa4_streaming_batched_kernel<false><<<gqa_grid, block_size, 12 * sizeof(float)>>>(
          static_cast<const float*>(query_device_ptr), nullptr, nullptr, key_device_ptr, value_device_ptr,
          static_cast<float*>(output_device_ptr), nullptr, nullptr, batch, head_size,
          kv_head_count, scale);
    }
  } else {
    attention_causal_f32_batched_kernel<<<grid, block_size, batch * sizeof(float)>>>(
        static_cast<const float*>(query_device_ptr), static_cast<const float*>(key_device_ptr),
        static_cast<const float*>(value_device_ptr), static_cast<float*>(output_device_ptr), batch,
        head_size, q_head_count, kv_head_count, scale);
  }
  check(cudaGetLastError(), "attention_causal_f32_batched_kernel launch");
  return timer.stop();
}

double launch_attention_causal_f32_f16kv_batched_kernel(
    const void* query_device_ptr, const void* key_cache_device_ptr,
    const void* value_cache_device_ptr, void* output_device_ptr, std::uint64_t batch,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_capacity, float scale) {
  if (query_device_ptr == nullptr || key_cache_device_ptr == nullptr ||
      value_cache_device_ptr == nullptr || output_device_ptr == nullptr || batch == 0 ||
      head_size == 0 || q_head_count == 0 || kv_head_count == 0 ||
      q_head_count % kv_head_count != 0 || context_capacity < batch || !std::isfinite(scale)) {
    throw std::runtime_error("CUDA causal F16-KV batched attention arguments are invalid");
  }
  const dim3 grid(static_cast<unsigned int>(batch), static_cast<unsigned int>(q_head_count), 1);
  constexpr int block_size = 256;
  EventTimer timer;
  timer.start();
  if (head_size == 256 && q_head_count == kv_head_count * 4) {
    const dim3 gqa_grid(static_cast<unsigned int>(batch), static_cast<unsigned int>(kv_head_count), 1);
    if (batch <= 3000) {
      attention_causal_f32_gqa4_batched_kernel<true><<<gqa_grid, block_size, 4 * batch * sizeof(float)>>>(
          static_cast<const float*>(query_device_ptr), nullptr, nullptr, key_cache_device_ptr, value_cache_device_ptr,
          static_cast<float*>(output_device_ptr), nullptr, nullptr, batch, head_size,
          kv_head_count, scale);
    } else {
      attention_causal_f32_gqa4_streaming_batched_kernel<true><<<gqa_grid, block_size, 12 * sizeof(float)>>>(
          static_cast<const float*>(query_device_ptr), nullptr, nullptr, key_cache_device_ptr, value_cache_device_ptr,
          static_cast<float*>(output_device_ptr), nullptr, nullptr, batch, head_size,
          kv_head_count, scale);
    }
  } else {
    attention_causal_f32_f16kv_batched_kernel<<<grid, block_size, batch * sizeof(float)>>>(
        static_cast<const float*>(query_device_ptr), static_cast<const __half*>(key_cache_device_ptr),
        static_cast<const __half*>(value_cache_device_ptr), static_cast<float*>(output_device_ptr),
        batch, head_size, q_head_count, kv_head_count, context_capacity, scale);
  }
  check(cudaGetLastError(), "attention_causal_f32_f16kv_batched_kernel launch");
  return timer.stop();
}

double launch_attention_causal_f32_i8kv_batched_kernel(
    const void* query_device_ptr, const void* key_cache_device_ptr,
    const void* value_cache_device_ptr, const void* key_scales_device_ptr,
    const void* value_scales_device_ptr, const void* query_int8_device_ptr,
    const void* query_scales_device_ptr, void* output_device_ptr, std::uint64_t batch,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    float scale, bool use_flash_mma, std::uint64_t key_scale_group_size) {
  if (query_device_ptr == nullptr || key_cache_device_ptr == nullptr ||
      value_cache_device_ptr == nullptr || key_scales_device_ptr == nullptr ||
      value_scales_device_ptr == nullptr || output_device_ptr == nullptr || batch == 0 ||
      head_size == 0 || q_head_count == 0 || kv_head_count == 0 ||
      q_head_count % kv_head_count != 0 || !std::isfinite(scale))
    throw std::runtime_error("CUDA causal INT8-KV batched attention arguments are invalid");
  const dim3 grid(static_cast<unsigned int>(batch), static_cast<unsigned int>(q_head_count), 1);
  constexpr int block_size = 256;
  EventTimer timer;
  timer.start();
  const bool flash_mma_compatible = use_flash_mma && current_device_supports_int8_wmma() &&
                                    head_size == 256U &&
                                    q_head_count == kv_head_count * 4U &&
                                    query_int8_device_ptr != nullptr &&
                                    query_scales_device_ptr != nullptr;
  if (flash_mma_compatible) {
    // The m8n64 kernel owns the complete GQA4 group. Its 8-token query tile
    // streams a 64-token key tile while keeping shared memory below the SM86
    // static limit by staging V in two 32-token halves.
    constexpr std::uint64_t kFlashHeadsPerBlock = 4U;
    constexpr std::uint64_t kFlashQueryTile = 8U;
    const dim3 flash_grid(
        static_cast<unsigned int>((batch + kFlashQueryTile - 1U) / kFlashQueryTile),
        static_cast<unsigned int>(kv_head_count * (4U / kFlashHeadsPerBlock)), 1);
    constexpr int flash_block_size = 512;
    attention_causal_i8kv_flash_mma_gqa4_m8n64_kernel<<<flash_grid, flash_block_size>>>(
        static_cast<const std::int8_t*>(query_int8_device_ptr),
        static_cast<const float*>(query_scales_device_ptr),
        static_cast<const std::int8_t*>(key_cache_device_ptr),
        static_cast<const std::int8_t*>(value_cache_device_ptr),
        static_cast<const float*>(key_scales_device_ptr),
        static_cast<const float*>(value_scales_device_ptr), static_cast<float*>(output_device_ptr),
        batch, q_head_count, kv_head_count, scale);
  } else if (!current_device_supports_int8_wmma() && key_scale_group_size == 0 &&
             head_size == 256 && q_head_count == kv_head_count * 4 &&
             query_int8_device_ptr != nullptr && query_scales_device_ptr != nullptr) {
    const dim3 dp4a_grid(static_cast<unsigned int>(batch),
                         static_cast<unsigned int>(q_head_count), 1);
    attention_causal_i8kv_dp4a_gqa4_batched_kernel<<<dp4a_grid, block_size,
                                                     (batch + 8U) * sizeof(float)>>>(
        static_cast<const float*>(query_device_ptr),
        static_cast<const std::int8_t*>(query_int8_device_ptr),
        static_cast<const float*>(query_scales_device_ptr),
        static_cast<const std::int8_t*>(key_cache_device_ptr),
        static_cast<const std::int8_t*>(value_cache_device_ptr),
        static_cast<const float*>(key_scales_device_ptr),
        static_cast<const float*>(value_scales_device_ptr),
        static_cast<float*>(output_device_ptr), batch, head_size, q_head_count,
        kv_head_count, scale);
  } else if (key_scale_group_size == 0 && head_size == 256 && q_head_count == kv_head_count * 4) {
    const dim3 gqa_grid(static_cast<unsigned int>(batch), static_cast<unsigned int>(kv_head_count), 1);
    if (batch <= 3000) {
      attention_causal_f32_gqa4_batched_kernel<false, true>
          <<<gqa_grid, block_size, 4 * batch * sizeof(float)>>>(
              static_cast<const float*>(query_device_ptr), static_cast<const std::int8_t*>(query_int8_device_ptr),
              static_cast<const float*>(query_scales_device_ptr),
              key_cache_device_ptr, value_cache_device_ptr,
              static_cast<float*>(output_device_ptr), static_cast<const float*>(key_scales_device_ptr),
              static_cast<const float*>(value_scales_device_ptr), batch, head_size, kv_head_count, scale);
    } else {
      attention_causal_f32_gqa4_streaming_batched_kernel<false, true>
          <<<gqa_grid, block_size, 12 * sizeof(float)>>>(
              static_cast<const float*>(query_device_ptr), static_cast<const std::int8_t*>(query_int8_device_ptr),
              static_cast<const float*>(query_scales_device_ptr),
              key_cache_device_ptr, value_cache_device_ptr,
              static_cast<float*>(output_device_ptr), static_cast<const float*>(key_scales_device_ptr),
              static_cast<const float*>(value_scales_device_ptr), batch, head_size, kv_head_count, scale);
    }
  } else {
    attention_causal_f32_i8kv_batched_kernel<<<grid, block_size, batch * sizeof(float)>>>(
        static_cast<const float*>(query_device_ptr), static_cast<const std::int8_t*>(key_cache_device_ptr),
        static_cast<const std::int8_t*>(value_cache_device_ptr), static_cast<const float*>(key_scales_device_ptr),
        static_cast<const float*>(value_scales_device_ptr), static_cast<float*>(output_device_ptr),
        batch, head_size, q_head_count, kv_head_count, scale, key_scale_group_size);
  }
  check(cudaGetLastError(), "attention_causal_f32_i8kv_batched_kernel launch");
  return timer.stop();
}

double launch_write_f32_to_f16_kv_cache_batched_kernel(
    const void* key_device_ptr, const void* value_device_ptr, void* key_cache_device_ptr,
    void* value_cache_device_ptr, std::uint64_t start_token, std::uint64_t batch,
    std::uint64_t element_count, std::uint64_t context_capacity) {
  if (key_device_ptr == nullptr || value_device_ptr == nullptr || key_cache_device_ptr == nullptr ||
      value_cache_device_ptr == nullptr || batch == 0 || element_count == 0 ||
      context_capacity == 0) {
    throw std::runtime_error("CUDA batched KV write arguments are invalid");
  }
  constexpr int block_size = 256;
  const auto total = batch * element_count;
  const auto blocks = static_cast<unsigned int>((total + block_size - 1U) / block_size);
  EventTimer timer;
  timer.start();
  write_f32_to_f16_kv_cache_batched_kernel<<<blocks, block_size>>>(
      static_cast<const float*>(key_device_ptr), static_cast<const float*>(value_device_ptr),
      static_cast<__half*>(key_cache_device_ptr), static_cast<__half*>(value_cache_device_ptr),
      start_token, batch, element_count, context_capacity);
  check(cudaGetLastError(), "write_f32_to_f16_kv_cache_batched_kernel launch");
  return timer.stop();
}

double launch_write_f32_to_i8_kv_cache_batched_kernel(
    const void* key_device_ptr, const void* value_device_ptr, void* key_cache_device_ptr,
    void* value_cache_device_ptr, void* key_scales_device_ptr, void* value_scales_device_ptr,
    std::uint64_t start_token, std::uint64_t batch, std::uint64_t head_count,
    std::uint64_t head_size, std::uint64_t context_capacity, std::uint64_t key_scale_group_size) {
  if (key_device_ptr == nullptr || value_device_ptr == nullptr || key_cache_device_ptr == nullptr ||
      value_cache_device_ptr == nullptr || key_scales_device_ptr == nullptr ||
      value_scales_device_ptr == nullptr || batch == 0 || head_count == 0 || head_size == 0 ||
      context_capacity == 0 || start_token >= context_capacity || batch > context_capacity - start_token)
    throw std::runtime_error("CUDA batched INT8 KV write arguments are invalid");
  const auto block_size = reduction_block_size(head_size);
  const auto total = batch * head_count;
  const dim3 grid(checked_to_size(total, "CUDA batched INT8 KV write heads"), 2U);
  EventTimer timer;
  timer.start();
  const auto groups = key_scale_group_size == 0 ? 1U : (head_size + key_scale_group_size - 1U) / key_scale_group_size;
  write_f32_to_i8_kv_cache_batched_kernel<<<grid, block_size,
                                            static_cast<std::size_t>(groups) * block_size * sizeof(float)>>>(
      static_cast<const float*>(key_device_ptr), static_cast<const float*>(value_device_ptr),
      static_cast<std::int8_t*>(key_cache_device_ptr), static_cast<std::int8_t*>(value_cache_device_ptr),
      static_cast<float*>(key_scales_device_ptr), static_cast<float*>(value_scales_device_ptr),
      start_token, batch, head_count, head_size, context_capacity, key_scale_group_size);
  check(cudaGetLastError(), "write_f32_to_i8_kv_cache_batched_kernel launch");
  return timer.stop();
}

double launch_write_f32_to_f16_kv_cache_device_index_kernel(
    const void* key_device_ptr, const void* value_device_ptr,
    const void* visible_context_length_device_ptr, void* key_cache_device_ptr,
    void* value_cache_device_ptr, std::uint64_t element_count,
    std::uint64_t context_capacity) {
  constexpr int kBlockSize = 256;
  const auto grid_size = checked_to_size(
      (element_count + static_cast<std::uint64_t>(kBlockSize) - 1U) /
          static_cast<std::uint64_t>(kBlockSize),
      "CUDA F16 KV write grid size");
  EventTimer timer;
  timer.start();
  write_f32_to_f16_kv_cache_device_index_kernel<<<grid_size, kBlockSize>>>(
      static_cast<const float*>(key_device_ptr), static_cast<const float*>(value_device_ptr),
      static_cast<const std::uint64_t*>(visible_context_length_device_ptr),
      static_cast<__half*>(key_cache_device_ptr), static_cast<__half*>(value_cache_device_ptr),
      element_count, context_capacity);
  check(cudaGetLastError(), "write_f32_to_f16_kv_cache_device_index_kernel launch");
  return timer.stop();
}

double launch_write_f32_to_i8_kv_cache_device_index_kernel(
    const void* key_device_ptr, const void* value_device_ptr,
    const void* visible_context_length_device_ptr, void* key_cache_device_ptr,
    void* value_cache_device_ptr, void* key_scales_device_ptr, void* value_scales_device_ptr,
    std::uint64_t head_count, std::uint64_t head_size, std::uint64_t context_capacity,
    std::uint64_t key_scale_group_size) {
  const auto block_size = reduction_block_size(head_size);
  const auto groups = key_scale_group_size == 0 ? 1U : (head_size + key_scale_group_size - 1U) / key_scale_group_size;
  const dim3 grid(checked_to_size(head_count, "CUDA INT8 KV write head count"), 2U);
  EventTimer timer;
  timer.start();
  write_f32_to_i8_kv_cache_device_index_kernel<<<
      grid, block_size, static_cast<std::size_t>(groups) * block_size * sizeof(float)>>>(
      static_cast<const float*>(key_device_ptr), static_cast<const float*>(value_device_ptr),
      static_cast<const std::uint64_t*>(visible_context_length_device_ptr),
      static_cast<std::int8_t*>(key_cache_device_ptr),
      static_cast<std::int8_t*>(value_cache_device_ptr), static_cast<float*>(key_scales_device_ptr),
      static_cast<float*>(value_scales_device_ptr), head_count, head_size, context_capacity,
      0);
  check(cudaGetLastError(), "write_f32_to_i8_kv_cache_device_index_kernel launch");
  return timer.stop();
}

double launch_attention_values_i8_kernel(const void* weights_device_ptr,
                                         const void* value_cache_device_ptr,
                                         const void* value_scales_device_ptr,
                                         void* output_device_ptr, std::uint64_t head_size,
                                         std::uint64_t q_head_count, std::uint64_t kv_head_count,
                                         std::uint64_t context_length) {
  if (weights_device_ptr == nullptr || value_cache_device_ptr == nullptr ||
      value_scales_device_ptr == nullptr || output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA INT8 attention values device pointer cannot be null");
  }

  const auto block_size = reduction_block_size(head_size);
  const auto head_blocks = (head_size + static_cast<std::uint64_t>(block_size) - 1U) /
                           static_cast<std::uint64_t>(block_size);
  const dim3 grid(checked_to_size(q_head_count, "CUDA INT8 attention values q heads"),
                  checked_to_size(head_blocks, "CUDA INT8 attention values head blocks"));
  const auto* weights = static_cast<const float*>(weights_device_ptr);
  const auto* value_cache = static_cast<const std::int8_t*>(value_cache_device_ptr);
  const auto* value_scales = static_cast<const float*>(value_scales_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);

  EventTimer timer;
  timer.start();
  const auto shared_bytes = static_cast<std::size_t>(block_size) * 2U * sizeof(float);
  attention_values_i8_kernel<<<grid, block_size, shared_bytes>>>(
      weights, value_cache, value_scales, output, head_size, q_head_count, kv_head_count,
      context_length);
  check(cudaGetLastError(), "attention_values_i8_kernel launch");
  return timer.stop();
}

double launch_attention_values_i8_visible_context_kernel(
    const void* weights_device_ptr, const void* value_cache_device_ptr,
    const void* value_scales_device_ptr, const void* visible_context_length_device_ptr,
    void* output_device_ptr, std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, std::uint64_t context_capacity) {
  if (weights_device_ptr == nullptr || value_cache_device_ptr == nullptr ||
      value_scales_device_ptr == nullptr || visible_context_length_device_ptr == nullptr ||
      output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA INT8 visible attention values device pointer cannot be null");
  }
  const auto block_size = reduction_block_size(head_size);
  const auto head_blocks = (head_size + static_cast<std::uint64_t>(block_size) - 1U) /
                           static_cast<std::uint64_t>(block_size);
  const dim3 grid(checked_to_size(q_head_count, "CUDA INT8 visible attention values q heads"),
                  checked_to_size(head_blocks, "CUDA INT8 visible attention values head blocks"));
  EventTimer timer;
  timer.start();
  attention_values_i8_visible_context_kernel<<<
      grid, block_size, static_cast<std::size_t>(block_size) * 2U * sizeof(float)>>>(
      static_cast<const float*>(weights_device_ptr),
      static_cast<const std::int8_t*>(value_cache_device_ptr),
      static_cast<const float*>(value_scales_device_ptr),
      static_cast<const std::uint64_t*>(visible_context_length_device_ptr),
      static_cast<float*>(output_device_ptr), head_size, q_head_count, kv_head_count,
      context_capacity);
  check(cudaGetLastError(), "attention_values_i8_visible_context_kernel launch");
  return timer.stop();
}

double launch_attention_softmax_values_i8_fused_kernel(
    const void* scores_device_ptr, const void* value_cache_device_ptr,
    const void* value_scales_device_ptr, void* output_device_ptr, std::uint64_t head_size,
    std::uint64_t q_head_count, std::uint64_t kv_head_count, std::uint64_t context_length) {
  if (scores_device_ptr == nullptr || value_cache_device_ptr == nullptr ||
      value_scales_device_ptr == nullptr || output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA fused INT8 attention context device pointer cannot be null");
  }
  if (!attention_int8_softmax_values_fused_supported(head_size, q_head_count, kv_head_count,
                                                      context_length)) {
    throw std::runtime_error("CUDA fused INT8 attention context geometry is unsupported");
  }

  const auto shared_float_count =
      context_length + static_cast<std::uint64_t>(reduction_block_size(head_size));
  const auto shared_bytes = bytes_for_f32_count(shared_float_count,
                                                 "CUDA fused INT8 attention shared context");
  const auto* scores = static_cast<const float*>(scores_device_ptr);
  const auto* value_cache = static_cast<const std::int8_t*>(value_cache_device_ptr);
  const auto* value_scales = static_cast<const float*>(value_scales_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);
  const auto block_size = reduction_block_size(head_size);

  EventTimer timer;
  timer.start();
  attention_softmax_values_i8_fused_kernel<<<
      checked_to_size(q_head_count, "CUDA fused INT8 attention q heads"),
      block_size, shared_bytes>>>(
      scores, value_cache, value_scales, output, head_size, q_head_count, kv_head_count,
      context_length);
  check(cudaGetLastError(), "attention_softmax_values_i8_fused_kernel launch");
  return timer.stop();
}

double launch_convert_f32_to_f16_kernel(const void* input_device_ptr, void* output_device_ptr,
                                        std::size_t count) {
  if (input_device_ptr == nullptr) {
    throw std::runtime_error("CUDA F32->F16 conversion input device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA F32->F16 conversion output device pointer cannot be null");
  }

  constexpr int kBlockSize = 256;

  const auto* input = static_cast<const float*>(input_device_ptr);
  auto* output = static_cast<__half*>(output_device_ptr);
  const auto grid =
      checked_to_size((static_cast<std::uint64_t>(count) + kBlockSize - 1U) / kBlockSize,
                      "CUDA F32->F16 grid size");

  EventTimer timer;
  timer.start();
  convert_f32_to_f16_kernel<<<grid, kBlockSize>>>(input, output, count);
  check(cudaGetLastError(), "convert_f32_to_f16_kernel launch");
  return timer.stop();
}

void validate_attention_score_shape(const DeviceBuffer& query, const DeviceBuffer& key,
                                    const DeviceBuffer& output, std::uint64_t head_size,
                                    std::uint64_t q_head_count, std::uint64_t kv_head_count) {
  if (query.device_index() < 0 || key.device_index() < 0 || output.device_index() < 0) {
    throw std::runtime_error("CUDA attention scores buffers must be device buffers");
  }
  if (query.device_index() != key.device_index() || query.device_index() != output.device_index()) {
    throw std::runtime_error("CUDA attention scores buffers must be on the same device");
  }
  if (head_size == 0 || q_head_count == 0 || kv_head_count == 0) {
    throw std::runtime_error("CUDA attention scores head dimensions must be greater than zero");
  }
  if (q_head_count < kv_head_count || q_head_count % kv_head_count != 0) {
    throw std::runtime_error(
        "CUDA attention scores requires q_head_count to be a multiple of kv_head_count");
  }

  const auto query_count = checked_multiply(q_head_count, head_size, "CUDA attention query count");
  const auto key_count = checked_multiply(kv_head_count, head_size, "CUDA attention key count");
  const auto query_bytes = bytes_for_f32_count(query_count, "CUDA attention query");
  const auto key_bytes = bytes_for_f32_count(key_count, "CUDA attention key");
  const auto output_bytes = bytes_for_f32_count(q_head_count, "CUDA attention scores");
  if (query.size_bytes() < query_bytes) {
    throw std::runtime_error("CUDA attention scores query buffer is too small");
  }
  if (key.size_bytes() < key_bytes) {
    throw std::runtime_error("CUDA attention scores key buffer is too small");
  }
  if (output.size_bytes() < output_bytes) {
    throw std::runtime_error("CUDA attention scores output buffer is too small");
  }
}

void validate_attention_kcache_score_shape(const DeviceBuffer& query, const DeviceBuffer& key_cache,
                                           const DeviceBuffer& output, std::uint64_t head_size,
                                           std::uint64_t q_head_count, std::uint64_t kv_head_count,
                                           std::uint64_t context_length,
                                           std::uint64_t key_cache_bytes_per_element) {
  if (query.device_index() < 0 || key_cache.device_index() < 0 || output.device_index() < 0) {
    throw std::runtime_error("CUDA attention K-cache scores buffers must be device buffers");
  }
  if (query.device_index() != key_cache.device_index() ||
      query.device_index() != output.device_index()) {
    throw std::runtime_error("CUDA attention K-cache scores buffers must be on the same device");
  }
  if (head_size == 0 || q_head_count == 0 || kv_head_count == 0 || context_length == 0) {
    throw std::runtime_error("CUDA attention K-cache scores dimensions must be greater than zero");
  }
  if (q_head_count < kv_head_count || q_head_count % kv_head_count != 0) {
    throw std::runtime_error(
        "CUDA attention K-cache scores requires q_head_count to be a multiple of kv_head_count");
  }

  const auto query_count =
      checked_multiply(q_head_count, head_size, "CUDA attention K-cache query count");
  const auto token_keys =
      checked_multiply(kv_head_count, head_size, "CUDA attention K-cache token count");
  const auto key_count =
      checked_multiply(context_length, token_keys, "CUDA attention K-cache count");
  const auto output_count =
      checked_multiply(q_head_count, context_length, "CUDA attention K-cache score count");
  const auto query_bytes = bytes_for_f32_count(query_count, "CUDA attention K-cache query");
  const auto key_bytes =
      bytes_for_cache_count(key_count, key_cache_bytes_per_element, "CUDA attention K-cache key");
  const auto output_bytes = bytes_for_f32_count(output_count, "CUDA attention K-cache scores");
  if (query.size_bytes() < query_bytes) {
    throw std::runtime_error("CUDA attention K-cache scores query buffer is too small");
  }
  if (key_cache.size_bytes() < key_bytes) {
    throw std::runtime_error("CUDA attention K-cache scores key cache buffer is too small");
  }
  if (output.size_bytes() < output_bytes) {
    throw std::runtime_error("CUDA attention K-cache scores output buffer is too small");
  }
}

void validate_attention_values_shape(const DeviceBuffer& weights, const DeviceBuffer& value_cache,
                                     const DeviceBuffer& output, std::uint64_t head_size,
                                     std::uint64_t q_head_count, std::uint64_t kv_head_count,
                                     std::uint64_t context_length,
                                     std::uint64_t value_cache_bytes_per_element) {
  if (weights.device_index() < 0 || value_cache.device_index() < 0 || output.device_index() < 0) {
    throw std::runtime_error("CUDA attention values buffers must be device buffers");
  }
  if (weights.device_index() != value_cache.device_index() ||
      weights.device_index() != output.device_index()) {
    throw std::runtime_error("CUDA attention values buffers must be on the same device");
  }
  if (head_size == 0 || q_head_count == 0 || kv_head_count == 0 || context_length == 0) {
    throw std::runtime_error("CUDA attention values dimensions must be greater than zero");
  }
  if (q_head_count < kv_head_count || q_head_count % kv_head_count != 0) {
    throw std::runtime_error(
        "CUDA attention values requires q_head_count to be a multiple of kv_head_count");
  }

  const auto weights_count =
      checked_multiply(q_head_count, context_length, "CUDA attention values weights count");
  const auto token_values =
      checked_multiply(kv_head_count, head_size, "CUDA attention values token count");
  const auto value_count =
      checked_multiply(context_length, token_values, "CUDA attention values cache count");
  const auto output_count =
      checked_multiply(q_head_count, head_size, "CUDA attention values output count");
  const auto weights_bytes = bytes_for_f32_count(weights_count, "CUDA attention values weights");
  const auto value_bytes = bytes_for_cache_count(value_count, value_cache_bytes_per_element,
                                                 "CUDA attention values cache");
  const auto output_bytes = bytes_for_f32_count(output_count, "CUDA attention values output");
  if (weights.size_bytes() < weights_bytes) {
    throw std::runtime_error("CUDA attention values weights buffer is too small");
  }
  if (value_cache.size_bytes() < value_bytes) {
    throw std::runtime_error("CUDA attention values cache buffer is too small");
  }
  if (output.size_bytes() < output_bytes) {
    throw std::runtime_error("CUDA attention values output buffer is too small");
  }
}

void validate_per_head_int8_quantize_shape(const DeviceBuffer& input, const DeviceBuffer& output,
                                           const DeviceBuffer& scales, std::uint64_t head_count,
                                           std::uint64_t head_size, std::size_t output_offset_bytes,
                                           std::size_t scale_offset_elements) {
  if (input.device_index() < 0 || output.device_index() < 0 || scales.device_index() < 0) {
    throw std::runtime_error("CUDA per-head INT8 quantize buffers must be device buffers");
  }
  if (input.device_index() != output.device_index() ||
      input.device_index() != scales.device_index()) {
    throw std::runtime_error("CUDA per-head INT8 quantize buffers must be on the same device");
  }
  if (head_count == 0 || head_size == 0) {
    throw std::runtime_error("CUDA per-head INT8 quantize geometry must be greater than zero");
  }

  const auto element_count =
      checked_multiply(head_count, head_size, "CUDA per-head INT8 quantize element count");
  const auto input_bytes = bytes_for_f32_count(element_count, "CUDA per-head INT8 quantize input");
  const auto output_bytes = bytes_for_i8_count(element_count, "CUDA per-head INT8 quantize output");
  const auto scale_bytes = bytes_for_f32_count(head_count, "CUDA per-head INT8 quantize scales");
  if (input.size_bytes() < input_bytes) {
    throw std::runtime_error("CUDA per-head INT8 quantize input buffer is too small");
  }
  if (output_offset_bytes > output.size_bytes() ||
      output_bytes > output.size_bytes() - output_offset_bytes) {
    throw std::runtime_error("CUDA per-head INT8 quantize output buffer is too small");
  }
  if (scale_offset_elements > std::numeric_limits<std::size_t>::max() / sizeof(float) ||
      scale_offset_elements * sizeof(float) > scales.size_bytes() ||
      scale_bytes > scales.size_bytes() - scale_offset_elements * sizeof(float)) {
    throw std::runtime_error("CUDA per-head INT8 quantize scale buffer is too small");
  }
}

void validate_attention_kcache_i8_score_shape(
    const DeviceBuffer& query, const DeviceBuffer& key_cache, const DeviceBuffer& key_scales,
    const DeviceBuffer& output, std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, std::uint64_t context_length) {
  if (query.device_index() < 0 || key_cache.device_index() < 0 || key_scales.device_index() < 0 ||
      output.device_index() < 0) {
    throw std::runtime_error("CUDA INT8 attention K-cache score buffers must be device buffers");
  }
  if (query.device_index() != key_cache.device_index() ||
      query.device_index() != key_scales.device_index() ||
      query.device_index() != output.device_index()) {
    throw std::runtime_error(
        "CUDA INT8 attention K-cache score buffers must be on the same device");
  }
  if (head_size == 0 || q_head_count == 0 || kv_head_count == 0 || context_length == 0 ||
      q_head_count < kv_head_count || q_head_count % kv_head_count != 0) {
    throw std::runtime_error("CUDA INT8 attention K-cache score geometry is invalid");
  }

  const auto query_count =
      checked_multiply(q_head_count, head_size, "CUDA INT8 attention K-cache query count");
  const auto key_count = checked_multiply(
      context_length,
      checked_multiply(kv_head_count, head_size, "CUDA INT8 attention K-cache token count"),
      "CUDA INT8 attention K-cache count");
  const auto scale_count =
      checked_multiply(context_length, kv_head_count, "CUDA INT8 attention K-cache scale count");
  const auto score_count =
      checked_multiply(q_head_count, context_length, "CUDA INT8 attention K-cache score count");
  if (query.size_bytes() < bytes_for_f32_count(query_count, "CUDA INT8 attention K-cache query") ||
      key_cache.size_bytes() < bytes_for_i8_count(key_count, "CUDA INT8 attention K-cache key") ||
      key_scales.size_bytes() <
          bytes_for_f32_count(scale_count, "CUDA INT8 attention K-cache scales") ||
      output.size_bytes() <
          bytes_for_f32_count(score_count, "CUDA INT8 attention K-cache output")) {
    throw std::runtime_error("CUDA INT8 attention K-cache score buffer is too small");
  }
}

void validate_attention_values_i8_shape(const DeviceBuffer& weights,
                                        const DeviceBuffer& value_cache,
                                        const DeviceBuffer& value_scales,
                                        const DeviceBuffer& output, std::uint64_t head_size,
                                        std::uint64_t q_head_count, std::uint64_t kv_head_count,
                                        std::uint64_t context_length) {
  if (weights.device_index() < 0 || value_cache.device_index() < 0 ||
      value_scales.device_index() < 0 || output.device_index() < 0) {
    throw std::runtime_error("CUDA INT8 attention values buffers must be device buffers");
  }
  if (weights.device_index() != value_cache.device_index() ||
      weights.device_index() != value_scales.device_index() ||
      weights.device_index() != output.device_index()) {
    throw std::runtime_error("CUDA INT8 attention values buffers must be on the same device");
  }
  if (head_size == 0 || q_head_count == 0 || kv_head_count == 0 || context_length == 0 ||
      q_head_count < kv_head_count || q_head_count % kv_head_count != 0) {
    throw std::runtime_error("CUDA INT8 attention values geometry is invalid");
  }

  const auto weight_count =
      checked_multiply(q_head_count, context_length, "CUDA INT8 attention values weight count");
  const auto value_count = checked_multiply(
      context_length,
      checked_multiply(kv_head_count, head_size, "CUDA INT8 attention values token count"),
      "CUDA INT8 attention values cache count");
  const auto scale_count =
      checked_multiply(context_length, kv_head_count, "CUDA INT8 attention values scale count");
  const auto output_count =
      checked_multiply(q_head_count, head_size, "CUDA INT8 attention values output count");
  if (weights.size_bytes() < bytes_for_f32_count(weight_count, "CUDA INT8 attention weights") ||
      value_cache.size_bytes() < bytes_for_i8_count(value_count, "CUDA INT8 attention values") ||
      value_scales.size_bytes() <
          bytes_for_f32_count(scale_count, "CUDA INT8 attention value scales") ||
      output.size_bytes() < bytes_for_f32_count(output_count, "CUDA INT8 attention output")) {
    throw std::runtime_error("CUDA INT8 attention values buffer is too small");
  }
}

void validate_attention_softmax_values_i8_fused_shape(
    const DeviceBuffer& scores, const DeviceBuffer& value_cache, const DeviceBuffer& value_scales,
    const DeviceBuffer& output, std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, std::uint64_t context_length) {
  validate_attention_values_i8_shape(scores, value_cache, value_scales, output, head_size,
                                     q_head_count, kv_head_count, context_length);
  if (!attention_int8_softmax_values_fused_supported(head_size, q_head_count, kv_head_count,
                                                      context_length)) {
    throw std::runtime_error("CUDA fused INT8 attention context geometry is unsupported");
  }
}

}  // namespace

CudaAttentionScoresF32IntoResult attention_scores_f32_device_into(
    const DeviceBuffer& query, const DeviceBuffer& key, DeviceBuffer& output,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count, float scale) {
  validate_attention_score_shape(query, key, output, head_size, q_head_count, kv_head_count);
  if (!std::isfinite(scale) || scale <= 0.0F) {
    throw std::runtime_error("CUDA attention scores scale must be greater than zero");
  }

  CudaAttentionScoresF32IntoResult result;
  result.device_index = query.device_index();
  result.head_size = head_size;
  result.q_head_count = q_head_count;
  result.kv_head_count = kv_head_count;
  result.score_count = checked_to_size(q_head_count, "CUDA attention score count");
  result.scale = scale;
  result.query_bytes =
      bytes_for_f32_count(checked_multiply(q_head_count, head_size, "CUDA attention query count"),
                          "CUDA attention query");
  result.key_bytes = bytes_for_f32_count(
      checked_multiply(kv_head_count, head_size, "CUDA attention key count"), "CUDA attention key");
  result.output_bytes = bytes_for_f32_count(q_head_count, "CUDA attention scores");

  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_attention_scores_f32_kernel(
      query.data(), key.data(), output.data(), head_size, q_head_count, kv_head_count, scale);
  return result;
}

CudaAttentionKCacheScoresF32IntoResult attention_kcache_scores_f32_device_into(
    const DeviceBuffer& query, const DeviceBuffer& key_cache, DeviceBuffer& output,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_length, float scale, std::uint64_t key_cache_bytes_per_element) {
  validate_attention_kcache_score_shape(query, key_cache, output, head_size, q_head_count,
                                        kv_head_count, context_length, key_cache_bytes_per_element);
  if (!std::isfinite(scale) || scale <= 0.0F) {
    throw std::runtime_error("CUDA attention K-cache scores scale must be greater than zero");
  }
  validate_cache_bytes_per_element(key_cache_bytes_per_element, "CUDA attention K-cache scores");

  CudaAttentionKCacheScoresF32IntoResult result;
  result.device_index = query.device_index();
  result.head_size = head_size;
  result.q_head_count = q_head_count;
  result.kv_head_count = kv_head_count;
  result.context_length = context_length;
  result.key_cache_bytes_per_element = key_cache_bytes_per_element;
  result.score_count = checked_to_size(
      checked_multiply(q_head_count, context_length, "CUDA attention K-cache score count"),
      "CUDA attention K-cache score count");
  result.scale = scale;
  result.query_bytes = bytes_for_f32_count(
      checked_multiply(q_head_count, head_size, "CUDA attention K-cache query count"),
      "CUDA attention K-cache query");
  result.key_cache_bytes = bytes_for_cache_count(
      checked_multiply(
          context_length,
          checked_multiply(kv_head_count, head_size, "CUDA attention K-cache token count"),
          "CUDA attention K-cache count"),
      key_cache_bytes_per_element, "CUDA attention K-cache key");
  result.output_bytes = bytes_for_f32_count(
      checked_multiply(q_head_count, context_length, "CUDA attention K-cache score count"),
      "CUDA attention K-cache scores");

  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_attention_kcache_scores_f32_kernel(
      query.data(), key_cache.data(), output.data(), head_size, q_head_count, kv_head_count,
      context_length, scale, key_cache_bytes_per_element);
  return result;
}

CudaAttentionKCacheScoresF32IntoResult
attention_kcache_scores_f16_visible_context_device_into(
    const DeviceBuffer& query, const DeviceBuffer& key_cache,
    const DeviceBuffer& visible_context_length_device, DeviceBuffer& output,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_capacity, float scale) {
  validate_attention_kcache_score_shape(query, key_cache, output, head_size, q_head_count,
                                        kv_head_count, context_capacity, sizeof(__half));
  if (visible_context_length_device.device_index() != query.device_index() ||
      visible_context_length_device.size_bytes() < sizeof(std::uint64_t)) {
    throw std::runtime_error("CUDA F16 visible attention context length buffer is invalid");
  }
  if (!std::isfinite(scale) || scale <= 0.0F) {
    throw std::runtime_error("CUDA F16 visible attention score scale must be positive");
  }

  CudaAttentionKCacheScoresF32IntoResult result;
  result.device_index = query.device_index();
  result.head_size = head_size;
  result.q_head_count = q_head_count;
  result.kv_head_count = kv_head_count;
  result.context_length = context_capacity;
  result.key_cache_bytes_per_element = sizeof(__half);
  result.score_count = checked_to_size(
      checked_multiply(q_head_count, context_capacity, "CUDA F16 visible attention score count"),
      "CUDA F16 visible attention score count");
  result.scale = scale;
  result.query_bytes = bytes_for_f32_count(
      checked_multiply(q_head_count, head_size, "CUDA F16 visible attention query count"),
      "CUDA F16 visible attention query");
  result.key_cache_bytes = bytes_for_cache_count(
      checked_multiply(
          context_capacity,
          checked_multiply(kv_head_count, head_size, "CUDA F16 visible attention token count"),
          "CUDA F16 visible attention cache count"),
      sizeof(__half), "CUDA F16 visible attention key cache");
  result.output_bytes = bytes_for_f32_count(
      checked_multiply(q_head_count, context_capacity, "CUDA F16 visible attention score count"),
      "CUDA F16 visible attention scores");
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_attention_kcache_scores_f16_visible_context_kernel(
      query.data(), key_cache.data(), visible_context_length_device.data(), output.data(),
      head_size, q_head_count, kv_head_count, context_capacity, scale);
  return result;
}

CudaQuantizeF32ToInt8PerHeadIntoResult quantize_f32_to_int8_per_head_device_into(
    const DeviceBuffer& input, DeviceBuffer& output, DeviceBuffer& scales, std::uint64_t head_count,
    std::uint64_t head_size, std::size_t output_offset_bytes, std::size_t scale_offset_elements) {
  validate_per_head_int8_quantize_shape(input, output, scales, head_count, head_size,
                                        output_offset_bytes, scale_offset_elements);

  const auto element_count =
      checked_multiply(head_count, head_size, "CUDA per-head INT8 quantize element count");
  CudaQuantizeF32ToInt8PerHeadIntoResult result;
  result.device_index = input.device_index();
  result.head_count = head_count;
  result.head_size = head_size;
  result.input_bytes = bytes_for_f32_count(element_count, "CUDA per-head INT8 quantize input");
  result.output_bytes = bytes_for_i8_count(element_count, "CUDA per-head INT8 quantize output");
  result.scale_bytes = bytes_for_f32_count(head_count, "CUDA per-head INT8 quantize scales");
  result.output_offset_bytes = output_offset_bytes;
  result.scale_offset_elements = scale_offset_elements;

  DeviceGuard guard(result.device_index);
  auto* output_ptr =
      static_cast<void*>(static_cast<unsigned char*>(output.data()) + result.output_offset_bytes);
  auto* scale_ptr =
      static_cast<void*>(static_cast<float*>(scales.data()) + result.scale_offset_elements);
  result.kernel_elapsed_ms = launch_quantize_f32_to_i8_per_head_kernel(
      input.data(), output_ptr, scale_ptr, head_count, head_size);
  return result;
}

CudaAttentionKCacheScoresF32IntoResult attention_kcache_scores_int8_device_into(
    const DeviceBuffer& query, const DeviceBuffer& key_cache, const DeviceBuffer& key_scales,
    DeviceBuffer& query_quant, DeviceBuffer& query_scales, DeviceBuffer& output,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_length, float scale, std::uint64_t key_scale_group_size) {
  validate_attention_kcache_i8_score_shape(query, key_cache, key_scales, output, head_size,
                                           q_head_count, kv_head_count, context_length);
  validate_per_head_int8_quantize_shape(query, query_quant, query_scales, q_head_count, head_size,
                                        0, 0);
  if (!std::isfinite(scale) || scale <= 0.0F) {
    throw std::runtime_error("CUDA INT8 attention K-cache scores scale must be greater than zero");
  }

  const auto query_count =
      checked_multiply(q_head_count, head_size, "CUDA INT8 attention K-cache query count");
  const auto key_count = checked_multiply(
      context_length,
      checked_multiply(kv_head_count, head_size, "CUDA INT8 attention K-cache token count"),
      "CUDA INT8 attention K-cache key count");
  const auto key_scale_rows = checked_multiply(context_length, kv_head_count, "CUDA INT8 attention K-cache scale rows");
  const auto groups = key_scale_group_size == 0 ? 1U : (head_size + key_scale_group_size - 1U) / key_scale_group_size;
  const auto key_scale_count = checked_multiply(key_scale_rows, groups, "CUDA INT8 attention K-cache scale count");
  const auto score_count =
      checked_multiply(q_head_count, context_length, "CUDA INT8 attention K-cache score count");

  CudaAttentionKCacheScoresF32IntoResult result;
  result.device_index = query.device_index();
  result.head_size = head_size;
  result.q_head_count = q_head_count;
  result.kv_head_count = kv_head_count;
  result.context_length = context_length;
  result.key_cache_bytes_per_element = sizeof(std::int8_t);
  result.score_count = checked_to_size(score_count, "CUDA INT8 attention K-cache score count");
  result.scale = scale;
  result.query_bytes = bytes_for_f32_count(query_count, "CUDA INT8 attention K-cache query");
  result.query_quant_bytes = bytes_for_i8_count(query_count, "CUDA INT8 attention K-cache query");
  result.query_scale_bytes =
      bytes_for_f32_count(q_head_count, "CUDA INT8 attention K-cache query scales");
  result.key_cache_bytes = bytes_for_i8_count(key_count, "CUDA INT8 attention K-cache key");
  result.key_scale_bytes =
      bytes_for_f32_count(key_scale_count, "CUDA INT8 attention K-cache key scales");
  result.output_bytes = bytes_for_f32_count(score_count, "CUDA INT8 attention K-cache output");
  result.int8_score_path = true;
  result.int8_score_tiled_path = context_length >= kInt8ScoreWarpsPerBlock;
  result.int8_score_tokens_per_block =
      result.int8_score_tiled_path ? kInt8ScoreWarpsPerBlock : 1U;

  const auto query_quant_result = quantize_f32_to_int8_per_head_device_into(
      query, query_quant, query_scales, q_head_count, head_size);
  result.query_quantization_elapsed_ms = query_quant_result.kernel_elapsed_ms;
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_attention_kcache_scores_i8_kernel(
      query_quant.data(), query_scales.data(), key_cache.data(), key_scales.data(), output.data(),
      head_size, q_head_count, kv_head_count, context_length, scale, key_scale_group_size);
  return result;
}

CudaAttentionKCacheScoresF32IntoResult
attention_kcache_scores_int8_visible_context_device_into(
    const DeviceBuffer& query, const DeviceBuffer& key_cache, const DeviceBuffer& key_scales,
    DeviceBuffer& query_quant, DeviceBuffer& query_scales,
    const DeviceBuffer& visible_context_length_device, DeviceBuffer& output,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_capacity, float scale, std::uint64_t key_scale_group_size) {
  validate_attention_kcache_i8_score_shape(query, key_cache, key_scales, output, head_size,
                                           q_head_count, kv_head_count, context_capacity);
  validate_per_head_int8_quantize_shape(query, query_quant, query_scales, q_head_count, head_size,
                                        0, 0);
  if (visible_context_length_device.device_index() != query.device_index() ||
      visible_context_length_device.size_bytes() < sizeof(std::uint64_t)) {
    throw std::runtime_error("CUDA INT8 visible attention context length buffer is invalid");
  }
  if (!std::isfinite(scale) || scale <= 0.0F) {
    throw std::runtime_error("CUDA INT8 visible attention score scale must be greater than zero");
  }

  const auto query_count =
      checked_multiply(q_head_count, head_size, "CUDA INT8 visible attention query count");
  const auto key_count = checked_multiply(
      context_capacity,
      checked_multiply(kv_head_count, head_size, "CUDA INT8 visible attention K-cache token count"),
      "CUDA INT8 visible attention K-cache key count");
  const auto key_scale_rows = checked_multiply(context_capacity, kv_head_count,
                                                "CUDA INT8 visible attention K-cache scale rows");
  const auto groups = key_scale_group_size == 0 ? 1U : (head_size + key_scale_group_size - 1U) / key_scale_group_size;
  const auto key_scale_count = checked_multiply(key_scale_rows, groups,
                                                "CUDA INT8 visible attention K-cache scale count");
  const auto score_count = checked_multiply(q_head_count, context_capacity,
                                            "CUDA INT8 visible attention K-cache score count");

  CudaAttentionKCacheScoresF32IntoResult result;
  result.device_index = query.device_index();
  result.head_size = head_size;
  result.q_head_count = q_head_count;
  result.kv_head_count = kv_head_count;
  result.context_length = context_capacity;
  result.key_cache_bytes_per_element = sizeof(std::int8_t);
  result.score_count = checked_to_size(score_count, "CUDA INT8 visible attention score count");
  result.scale = scale;
  result.query_bytes = bytes_for_f32_count(query_count, "CUDA INT8 visible attention query");
  result.query_quant_bytes =
      bytes_for_i8_count(query_count, "CUDA INT8 visible attention query quant");
  result.query_scale_bytes =
      bytes_for_f32_count(q_head_count, "CUDA INT8 visible attention query scales");
  result.key_cache_bytes =
      bytes_for_i8_count(key_count, "CUDA INT8 visible attention K-cache key");
  result.key_scale_bytes =
      bytes_for_f32_count(key_scale_count, "CUDA INT8 visible attention K-cache scales");
  result.output_bytes = bytes_for_f32_count(score_count, "CUDA INT8 visible attention scores");
  result.int8_score_path = true;
  result.int8_score_tiled_path = context_capacity >= kInt8ScoreWarpsPerBlock;
  result.int8_score_tokens_per_block =
      result.int8_score_tiled_path ? kInt8ScoreWarpsPerBlock : 1U;

  const auto query_quant_result = quantize_f32_to_int8_per_head_device_into(
      query, query_quant, query_scales, q_head_count, head_size);
  result.query_quantization_elapsed_ms = query_quant_result.kernel_elapsed_ms;
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_attention_kcache_scores_i8_visible_context_kernel(
      query_quant.data(), query_scales.data(), key_cache.data(), key_scales.data(),
      visible_context_length_device.data(), output.data(), head_size, q_head_count, kv_head_count,
      context_capacity, scale, key_scale_group_size);
  return result;
}

CudaAttentionValuesF32IntoResult attention_values_f32_device_into(
    const DeviceBuffer& weights, const DeviceBuffer& value_cache, DeviceBuffer& output,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_length, std::uint64_t value_cache_bytes_per_element) {
  validate_attention_values_shape(weights, value_cache, output, head_size, q_head_count,
                                  kv_head_count, context_length, value_cache_bytes_per_element);
  validate_cache_bytes_per_element(value_cache_bytes_per_element, "CUDA attention values");

  CudaAttentionValuesF32IntoResult result;
  result.device_index = weights.device_index();
  result.head_size = head_size;
  result.q_head_count = q_head_count;
  result.kv_head_count = kv_head_count;
  result.context_length = context_length;
  result.value_cache_bytes_per_element = value_cache_bytes_per_element;
  result.output_count = checked_to_size(
      checked_multiply(q_head_count, head_size, "CUDA attention values output count"),
      "CUDA attention values output count");
  result.weights_bytes = bytes_for_f32_count(
      checked_multiply(q_head_count, context_length, "CUDA attention values weights count"),
      "CUDA attention values weights");
  const auto token_values =
      checked_multiply(kv_head_count, head_size, "CUDA attention values token count");
  result.value_bytes = bytes_for_cache_count(
      checked_multiply(context_length, token_values, "CUDA attention values cache count"),
      value_cache_bytes_per_element, "CUDA attention values cache");
  result.output_bytes = bytes_for_f32_count(
      checked_multiply(q_head_count, head_size, "CUDA attention values output count"),
      "CUDA attention values output");

  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_attention_values_f32_kernel(
      weights.data(), value_cache.data(), output.data(), head_size, q_head_count, kv_head_count,
      context_length, value_cache_bytes_per_element);
  return result;
}

CudaAttentionValuesF32IntoResult attention_values_f16_visible_context_device_into(
    const DeviceBuffer& weights, const DeviceBuffer& value_cache,
    const DeviceBuffer& visible_context_length_device, DeviceBuffer& output,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_capacity) {
  validate_attention_values_shape(weights, value_cache, output, head_size, q_head_count,
                                  kv_head_count, context_capacity, sizeof(__half));
  if (visible_context_length_device.device_index() != weights.device_index() ||
      visible_context_length_device.size_bytes() < sizeof(std::uint64_t)) {
    throw std::runtime_error("CUDA F16 visible attention context length buffer is invalid");
  }

  CudaAttentionValuesF32IntoResult result;
  result.device_index = weights.device_index();
  result.head_size = head_size;
  result.q_head_count = q_head_count;
  result.kv_head_count = kv_head_count;
  result.context_length = context_capacity;
  result.value_cache_bytes_per_element = sizeof(__half);
  result.output_count = checked_to_size(
      checked_multiply(q_head_count, head_size, "CUDA F16 visible attention output count"),
      "CUDA F16 visible attention output count");
  result.weights_bytes = bytes_for_f32_count(
      checked_multiply(q_head_count, context_capacity, "CUDA F16 visible attention weight count"),
      "CUDA F16 visible attention weights");
  result.value_bytes = bytes_for_cache_count(
      checked_multiply(
          context_capacity,
          checked_multiply(kv_head_count, head_size, "CUDA F16 visible attention token count"),
          "CUDA F16 visible attention cache count"),
      sizeof(__half), "CUDA F16 visible attention values");
  result.output_bytes = bytes_for_f32_count(
      checked_multiply(q_head_count, head_size, "CUDA F16 visible attention output count"),
      "CUDA F16 visible attention output");
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_attention_values_f16_visible_context_kernel(
      weights.data(), value_cache.data(), visible_context_length_device.data(), output.data(),
      head_size, q_head_count, kv_head_count, context_capacity);
  return result;
}

CudaF16KvCacheWriteDeviceIndexIntoResult write_f32_to_f16_kv_cache_device_index_into(
    const DeviceBuffer& key, const DeviceBuffer& value,
    const DeviceBuffer& visible_context_length_device, DeviceBuffer& key_cache,
    DeviceBuffer& value_cache, std::uint64_t element_count, std::uint64_t context_capacity) {
  if (element_count == 0 || context_capacity == 0 || key.device_index() < 0 ||
      key.device_index() != value.device_index() ||
      key.device_index() != visible_context_length_device.device_index() ||
      key.device_index() != key_cache.device_index() ||
      key.device_index() != value_cache.device_index()) {
    throw std::runtime_error("CUDA F16 KV device-index write buffers are invalid");
  }
  const auto input_bytes = bytes_for_f32_count(
      element_count, "CUDA F16 KV device-index write input");
  const auto cache_elements = checked_multiply(
      element_count, context_capacity, "CUDA F16 KV device-index write cache elements");
  const auto cache_bytes = bytes_for_cache_count(
      cache_elements, sizeof(__half), "CUDA F16 KV device-index write cache");
  if (key.size_bytes() < input_bytes || value.size_bytes() < input_bytes ||
      visible_context_length_device.size_bytes() < sizeof(std::uint64_t) ||
      key_cache.size_bytes() < cache_bytes || value_cache.size_bytes() < cache_bytes) {
    throw std::runtime_error("CUDA F16 KV device-index write workspace is too small");
  }
  CudaF16KvCacheWriteDeviceIndexIntoResult result;
  result.device_index = key.device_index();
  result.element_count = element_count;
  result.context_capacity = context_capacity;
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_write_f32_to_f16_kv_cache_device_index_kernel(
      key.data(), value.data(), visible_context_length_device.data(), key_cache.data(),
      value_cache.data(), element_count, context_capacity);
  return result;
}

CudaInt8KvCacheWriteDeviceIndexIntoResult write_f32_to_int8_kv_cache_device_index_into(
    const DeviceBuffer& key, const DeviceBuffer& value,
    const DeviceBuffer& visible_context_length_device, DeviceBuffer& key_cache,
    DeviceBuffer& value_cache, DeviceBuffer& key_scales, DeviceBuffer& value_scales,
    std::uint64_t head_count, std::uint64_t head_size, std::uint64_t context_capacity,
    std::uint64_t key_scale_group_size) {
  if (head_count == 0 || head_size == 0 || context_capacity == 0 || key.device_index() < 0 ||
      key.device_index() != value.device_index() ||
      key.device_index() != visible_context_length_device.device_index() ||
      key.device_index() != key_cache.device_index() || key.device_index() != value_cache.device_index() ||
      key.device_index() != key_scales.device_index() || key.device_index() != value_scales.device_index()) {
    throw std::runtime_error("CUDA INT8 KV device-index write buffers are invalid");
  }
  const auto element_count =
      checked_multiply(head_count, head_size, "CUDA INT8 KV device-index write element count");
  const auto input_bytes =
      bytes_for_f32_count(element_count, "CUDA INT8 KV device-index write input");
  const auto cache_elements = checked_multiply(
      element_count, context_capacity, "CUDA INT8 KV device-index write cache elements");
  const auto cache_bytes =
      bytes_for_i8_count(cache_elements, "CUDA INT8 KV device-index write cache");
  const auto scale_rows = checked_multiply(head_count, context_capacity, "CUDA INT8 KV device-index write scale rows");
  const auto groups = key_scale_group_size == 0 ? 1U : (head_size + key_scale_group_size - 1U) / key_scale_group_size;
  const auto scale_count = checked_multiply(scale_rows, groups, "CUDA INT8 KV device-index write scale count");
  const auto scale_bytes =
      bytes_for_f32_count(scale_count, "CUDA INT8 KV device-index write scales");
  if (key.size_bytes() < input_bytes || value.size_bytes() < input_bytes ||
      visible_context_length_device.size_bytes() < sizeof(std::uint64_t) ||
      key_cache.size_bytes() < cache_bytes || value_cache.size_bytes() < cache_bytes ||
      key_scales.size_bytes() < scale_bytes || value_scales.size_bytes() < scale_bytes) {
    throw std::runtime_error("CUDA INT8 KV device-index write workspace is too small");
  }

  CudaInt8KvCacheWriteDeviceIndexIntoResult result;
  result.device_index = key.device_index();
  result.head_count = head_count;
  result.head_size = head_size;
  result.context_capacity = context_capacity;
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_write_f32_to_i8_kv_cache_device_index_kernel(
      key.data(), value.data(), visible_context_length_device.data(), key_cache.data(),
      value_cache.data(), key_scales.data(), value_scales.data(), head_count, head_size,
      context_capacity, key_scale_group_size);
  return result;
}

CudaAttentionValuesF32IntoResult attention_values_int8_device_into(
    const DeviceBuffer& weights, const DeviceBuffer& value_cache, const DeviceBuffer& value_scales,
    DeviceBuffer& output, std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, std::uint64_t context_length) {
  validate_attention_values_i8_shape(weights, value_cache, value_scales, output, head_size,
                                     q_head_count, kv_head_count, context_length);

  const auto output_count =
      checked_multiply(q_head_count, head_size, "CUDA INT8 attention values output count");
  const auto value_count = checked_multiply(
      context_length,
      checked_multiply(kv_head_count, head_size, "CUDA INT8 attention values token count"),
      "CUDA INT8 attention values count");
  const auto value_scale_count =
      checked_multiply(context_length, kv_head_count, "CUDA INT8 attention values scale count");

  CudaAttentionValuesF32IntoResult result;
  result.device_index = weights.device_index();
  result.head_size = head_size;
  result.q_head_count = q_head_count;
  result.kv_head_count = kv_head_count;
  result.context_length = context_length;
  result.value_cache_bytes_per_element = sizeof(std::int8_t);
  result.output_count = checked_to_size(output_count, "CUDA INT8 attention values output count");
  result.weights_bytes = bytes_for_f32_count(
      checked_multiply(q_head_count, context_length, "CUDA INT8 attention values weight count"),
      "CUDA INT8 attention values weights");
  result.value_bytes = bytes_for_i8_count(value_count, "CUDA INT8 attention values cache");
  result.value_scale_bytes =
      bytes_for_f32_count(value_scale_count, "CUDA INT8 attention values scales");
  result.output_bytes = bytes_for_f32_count(output_count, "CUDA INT8 attention values output");
  result.int8_value_cache_path = true;

  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_attention_values_i8_kernel(
      weights.data(), value_cache.data(), value_scales.data(), output.data(), head_size,
      q_head_count, kv_head_count, context_length);
  return result;
}

CudaAttentionValuesF32IntoResult attention_values_int8_visible_context_device_into(
    const DeviceBuffer& weights, const DeviceBuffer& value_cache, const DeviceBuffer& value_scales,
    const DeviceBuffer& visible_context_length_device, DeviceBuffer& output,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_capacity) {
  validate_attention_values_i8_shape(weights, value_cache, value_scales, output, head_size,
                                     q_head_count, kv_head_count, context_capacity);
  if (visible_context_length_device.device_index() != weights.device_index() ||
      visible_context_length_device.size_bytes() < sizeof(std::uint64_t)) {
    throw std::runtime_error("CUDA INT8 visible attention context length buffer is invalid");
  }

  CudaAttentionValuesF32IntoResult result;
  result.device_index = weights.device_index();
  result.head_size = head_size;
  result.q_head_count = q_head_count;
  result.kv_head_count = kv_head_count;
  result.context_length = context_capacity;
  result.value_cache_bytes_per_element = sizeof(std::int8_t);
  result.output_count = checked_to_size(
      checked_multiply(q_head_count, head_size, "CUDA INT8 visible attention output count"),
      "CUDA INT8 visible attention output count");
  result.weights_bytes = bytes_for_f32_count(
      checked_multiply(q_head_count, context_capacity, "CUDA INT8 visible attention weights count"),
      "CUDA INT8 visible attention weights");
  const auto token_values =
      checked_multiply(kv_head_count, head_size, "CUDA INT8 visible attention token count");
  result.value_bytes = bytes_for_i8_count(
      checked_multiply(context_capacity, token_values, "CUDA INT8 visible attention value count"),
      "CUDA INT8 visible attention values");
  result.value_scale_bytes = bytes_for_f32_count(
      checked_multiply(context_capacity, kv_head_count,
                       "CUDA INT8 visible attention value scale count"),
      "CUDA INT8 visible attention value scales");
  result.output_bytes = bytes_for_f32_count(
      checked_multiply(q_head_count, head_size, "CUDA INT8 visible attention output count"),
      "CUDA INT8 visible attention output");
  result.int8_value_cache_path = true;
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_attention_values_i8_visible_context_kernel(
      weights.data(), value_cache.data(), value_scales.data(), visible_context_length_device.data(),
      output.data(), head_size, q_head_count, kv_head_count, context_capacity);
  return result;
}

bool attention_int8_softmax_values_fused_supported(std::uint64_t head_size,
                                                   std::uint64_t q_head_count,
                                                   std::uint64_t kv_head_count,
                                                   std::uint64_t context_length) noexcept {
  return head_size > 0 && head_size <= kInt8FusedSoftmaxValuesMaxHeadSize &&
         q_head_count > 0 && kv_head_count > 0 && q_head_count >= kv_head_count &&
         q_head_count % kv_head_count == 0 && context_length > 0 &&
         context_length <= kInt8FusedSoftmaxValuesMaxContextLength;
}

CudaAttentionSoftmaxValuesInt8FusedIntoResult attention_softmax_values_int8_fused_device_into(
    const DeviceBuffer& scores, const DeviceBuffer& value_cache, const DeviceBuffer& value_scales,
    DeviceBuffer& output, std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, std::uint64_t context_length) {
  validate_attention_softmax_values_i8_fused_shape(scores, value_cache, value_scales, output,
                                                    head_size, q_head_count, kv_head_count,
                                                    context_length);

  const auto score_count =
      checked_multiply(q_head_count, context_length, "CUDA fused INT8 attention score count");
  const auto value_count = checked_multiply(
      context_length,
      checked_multiply(kv_head_count, head_size, "CUDA fused INT8 attention token count"),
      "CUDA fused INT8 attention value count");
  const auto value_scale_count = checked_multiply(
      context_length, kv_head_count, "CUDA fused INT8 attention value scale count");
  const auto output_count =
      checked_multiply(q_head_count, head_size, "CUDA fused INT8 attention output count");

  CudaAttentionSoftmaxValuesInt8FusedIntoResult result;
  result.device_index = scores.device_index();
  result.head_size = head_size;
  result.q_head_count = q_head_count;
  result.kv_head_count = kv_head_count;
  result.context_length = context_length;
  result.score_bytes = bytes_for_f32_count(score_count, "CUDA fused INT8 attention scores");
  result.value_bytes = bytes_for_i8_count(value_count, "CUDA fused INT8 attention values");
  result.value_scale_bytes =
      bytes_for_f32_count(value_scale_count, "CUDA fused INT8 attention value scales");
  result.output_bytes = bytes_for_f32_count(output_count, "CUDA fused INT8 attention output");
  result.fused_softmax_values_path = true;

  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_attention_softmax_values_i8_fused_kernel(
      scores.data(), value_cache.data(), value_scales.data(), output.data(), head_size,
      q_head_count, kv_head_count, context_length);
  return result;
}

CudaAttentionScoresF32Result attention_scores_f32_device(const DeviceBuffer& query,
                                                         const DeviceBuffer& key,
                                                         std::uint64_t head_size,
                                                         std::uint64_t q_head_count,
                                                         std::uint64_t kv_head_count, float scale) {
  if (query.device_index() < 0) {
    throw std::runtime_error("CUDA attention scores query buffer has no device");
  }
  if (head_size == 0 || q_head_count == 0 || kv_head_count == 0) {
    throw std::runtime_error("CUDA attention scores head dimensions must be greater than zero");
  }
  const auto output_bytes = bytes_for_f32_count(q_head_count, "CUDA attention scores");

  CudaAttentionScoresF32Result result;
  result.output = std::make_unique<DeviceBuffer>(output_bytes, query.device_index());
  const auto into = attention_scores_f32_device_into(query, key, *result.output, head_size,
                                                     q_head_count, kv_head_count, scale);
  result.device_index = into.device_index;
  result.head_size = into.head_size;
  result.q_head_count = into.q_head_count;
  result.kv_head_count = into.kv_head_count;
  result.score_count = into.score_count;
  result.scale = into.scale;
  result.query_bytes = into.query_bytes;
  result.key_bytes = into.key_bytes;
  result.output_bytes = into.output_bytes;
  result.kernel_elapsed_ms = into.kernel_elapsed_ms;
  return result;
}

CudaAttentionKCacheScoresF32Result attention_kcache_scores_f32_device(
    const DeviceBuffer& query, const DeviceBuffer& key_cache, std::uint64_t head_size,
    std::uint64_t q_head_count, std::uint64_t kv_head_count, std::uint64_t context_length,
    float scale, std::uint64_t key_cache_bytes_per_element) {
  if (query.device_index() < 0) {
    throw std::runtime_error("CUDA attention K-cache scores query buffer has no device");
  }
  if (head_size == 0 || q_head_count == 0 || kv_head_count == 0 || context_length == 0) {
    throw std::runtime_error("CUDA attention K-cache scores dimensions must be greater than zero");
  }
  const auto output_count =
      checked_multiply(q_head_count, context_length, "CUDA attention K-cache score count");
  const auto output_bytes = bytes_for_f32_count(output_count, "CUDA attention K-cache scores");

  CudaAttentionKCacheScoresF32Result result;
  result.output = std::make_unique<DeviceBuffer>(output_bytes, query.device_index());
  const auto into = attention_kcache_scores_f32_device_into(
      query, key_cache, *result.output, head_size, q_head_count, kv_head_count, context_length,
      scale, key_cache_bytes_per_element);
  result.device_index = into.device_index;
  result.head_size = into.head_size;
  result.q_head_count = into.q_head_count;
  result.kv_head_count = into.kv_head_count;
  result.context_length = into.context_length;
  result.key_cache_bytes_per_element = into.key_cache_bytes_per_element;
  result.score_count = into.score_count;
  result.scale = into.scale;
  result.query_bytes = into.query_bytes;
  result.key_cache_bytes = into.key_cache_bytes;
  result.output_bytes = into.output_bytes;
  result.kernel_elapsed_ms = into.kernel_elapsed_ms;
  return result;
}

CudaAttentionValuesF32Result attention_values_f32_device(
    const DeviceBuffer& weights, const DeviceBuffer& value_cache, std::uint64_t head_size,
    std::uint64_t q_head_count, std::uint64_t kv_head_count, std::uint64_t context_length,
    std::uint64_t value_cache_bytes_per_element) {
  if (weights.device_index() < 0) {
    throw std::runtime_error("CUDA attention values weights buffer has no device");
  }
  if (head_size == 0 || q_head_count == 0 || kv_head_count == 0 || context_length == 0) {
    throw std::runtime_error("CUDA attention values dimensions must be greater than zero");
  }
  const auto output_count =
      checked_multiply(q_head_count, head_size, "CUDA attention values output count");
  const auto output_bytes = bytes_for_f32_count(output_count, "CUDA attention values output");

  CudaAttentionValuesF32Result result;
  result.output = std::make_unique<DeviceBuffer>(output_bytes, weights.device_index());
  const auto into = attention_values_f32_device_into(weights, value_cache, *result.output,
                                                     head_size, q_head_count, kv_head_count,
                                                     context_length, value_cache_bytes_per_element);
  result.device_index = into.device_index;
  result.head_size = into.head_size;
  result.q_head_count = into.q_head_count;
  result.kv_head_count = into.kv_head_count;
  result.context_length = into.context_length;
  result.value_cache_bytes_per_element = into.value_cache_bytes_per_element;
  result.output_count = into.output_count;
  result.weights_bytes = into.weights_bytes;
  result.value_bytes = into.value_bytes;
  result.output_bytes = into.output_bytes;
  result.kernel_elapsed_ms = into.kernel_elapsed_ms;
  return result;
}

CudaAttentionValuesF32Result attention_values_int8_device(
    const DeviceBuffer& weights, const DeviceBuffer& value_cache, const DeviceBuffer& value_scales,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_length) {
  if (weights.device_index() < 0) {
    throw std::runtime_error("CUDA INT8 attention values weights buffer has no device");
  }
  if (head_size == 0 || q_head_count == 0 || kv_head_count == 0 || context_length == 0) {
    throw std::runtime_error("CUDA INT8 attention values dimensions must be greater than zero");
  }
  const auto output_count =
      checked_multiply(q_head_count, head_size, "CUDA INT8 attention values output count");
  const auto output_bytes = bytes_for_f32_count(output_count, "CUDA INT8 attention values output");

  CudaAttentionValuesF32Result result;
  result.output = std::make_unique<DeviceBuffer>(output_bytes, weights.device_index());
  const auto into = attention_values_int8_device_into(weights, value_cache, value_scales,
                                                       *result.output, head_size, q_head_count,
                                                       kv_head_count, context_length);
  result.device_index = into.device_index;
  result.head_size = into.head_size;
  result.q_head_count = into.q_head_count;
  result.kv_head_count = into.kv_head_count;
  result.context_length = into.context_length;
  result.value_cache_bytes_per_element = into.value_cache_bytes_per_element;
  result.output_count = into.output_count;
  result.weights_bytes = into.weights_bytes;
  result.value_bytes = into.value_bytes;
  result.value_scale_bytes = into.value_scale_bytes;
  result.output_bytes = into.output_bytes;
  result.int8_value_cache_path = into.int8_value_cache_path;
  result.kernel_elapsed_ms = into.kernel_elapsed_ms;
  return result;
}

CudaCausalAttentionF32BatchedIntoResult attention_causal_f32_batched_device_into(
    const DeviceBuffer& query, const DeviceBuffer& key, const DeviceBuffer& value,
    DeviceBuffer& output, std::uint64_t batch, std::uint64_t head_size,
    std::uint64_t q_head_count, std::uint64_t kv_head_count, float scale) {
  const DeviceBuffer* buffers[] = {&query, &key, &value, &output};
  for (const auto* buffer : buffers) {
    if (buffer->device_index() < 0 || buffer->device_index() != query.device_index()) {
      throw std::runtime_error("CUDA causal batched attention buffers must share a device");
    }
  }
  if (batch == 0 || head_size == 0 || q_head_count == 0 || kv_head_count == 0 ||
      q_head_count % kv_head_count != 0 || !std::isfinite(scale)) {
    throw std::runtime_error("CUDA causal batched attention dimensions are invalid");
  }
  const auto q_bytes = bytes_for_f32_count(batch * q_head_count * head_size,
                                           "CUDA causal batched query");
  const auto kv_bytes = bytes_for_f32_count(batch * kv_head_count * head_size,
                                            "CUDA causal batched KV");
  if (query.size_bytes() < q_bytes || key.size_bytes() < kv_bytes || value.size_bytes() < kv_bytes ||
      output.size_bytes() < q_bytes) {
    throw std::runtime_error("CUDA causal batched attention workspace is too small");
  }
  CudaCausalAttentionF32BatchedIntoResult result;
  result.device_index = query.device_index();
  result.batch = batch;
  result.head_size = head_size;
  result.q_head_count = q_head_count;
  result.kv_head_count = kv_head_count;
  result.query_bytes = q_bytes;
  result.key_bytes = kv_bytes;
  result.value_bytes = kv_bytes;
  result.output_bytes = q_bytes;
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_attention_causal_f32_batched_kernel(
      query.data(), key.data(), value.data(), output.data(), batch, head_size, q_head_count,
      kv_head_count, scale);
  return result;
}

CudaCausalAttentionF32BatchedIntoResult attention_causal_f32_f16kv_batched_device_into(
    const DeviceBuffer& query, const DeviceBuffer& key_cache, const DeviceBuffer& value_cache,
    DeviceBuffer& output, std::uint64_t batch, std::uint64_t head_size,
    std::uint64_t q_head_count, std::uint64_t kv_head_count, std::uint64_t context_capacity,
    float scale) {
  const DeviceBuffer* buffers[] = {&query, &key_cache, &value_cache, &output};
  for (const auto* buffer : buffers) {
    if (buffer->device_index() < 0 || buffer->device_index() != query.device_index())
      throw std::runtime_error("CUDA causal F16-KV batched attention buffers must share a device");
  }
  if (batch == 0 || head_size == 0 || q_head_count == 0 || kv_head_count == 0 ||
      q_head_count % kv_head_count != 0 || context_capacity < batch || !std::isfinite(scale))
    throw std::runtime_error("CUDA causal F16-KV batched attention dimensions are invalid");
  const auto q_bytes = bytes_for_f32_count(batch * q_head_count * head_size,
                                           "CUDA causal F16-KV batched query");
  const auto cache_bytes = bytes_for_cache_count(
      context_capacity * kv_head_count * head_size, sizeof(__half),
      "CUDA causal F16-KV batched cache");
  if (query.size_bytes() < q_bytes || output.size_bytes() < q_bytes ||
      key_cache.size_bytes() < cache_bytes || value_cache.size_bytes() < cache_bytes)
    throw std::runtime_error("CUDA causal F16-KV batched attention workspace is too small");
  CudaCausalAttentionF32BatchedIntoResult result;
  result.device_index = query.device_index();
  result.batch = batch;
  result.head_size = head_size;
  result.q_head_count = q_head_count;
  result.kv_head_count = kv_head_count;
  result.query_bytes = q_bytes;
  result.key_bytes = cache_bytes;
  result.value_bytes = cache_bytes;
  result.output_bytes = q_bytes;
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_attention_causal_f32_f16kv_batched_kernel(
      query.data(), key_cache.data(), value_cache.data(), output.data(), batch, head_size,
      q_head_count, kv_head_count, context_capacity, scale);
  return result;
}

CudaCausalAttentionF32BatchedIntoResult
attention_causal_f32_f16kv_continuation_batched_device_into(
    const DeviceBuffer& query, const DeviceBuffer& key, const DeviceBuffer& value,
    const DeviceBuffer& key_cache, const DeviceBuffer& value_cache, DeviceBuffer& output,
    std::uint64_t batch, std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, std::uint64_t prefix_length,
    std::uint64_t context_capacity, float scale) {
  const DeviceBuffer* buffers[] = {&query, &key, &value, &key_cache, &value_cache, &output};
  for (const auto* buffer : buffers) {
    if (buffer->device_index() < 0 || buffer->device_index() != query.device_index()) {
      throw std::runtime_error(
          "CUDA continuation F16-KV attention buffers must share a device");
    }
  }
  if (batch == 0 || head_size == 0 || q_head_count == 0 || kv_head_count == 0 ||
      q_head_count % kv_head_count != 0 || prefix_length + batch > context_capacity ||
      !std::isfinite(scale)) {
    throw std::runtime_error("CUDA continuation F16-KV attention dimensions are invalid");
  }
  const auto q_bytes = bytes_for_f32_count(batch * q_head_count * head_size,
                                           "CUDA continuation F16-KV query");
  const auto kv_bytes = bytes_for_f32_count(batch * kv_head_count * head_size,
                                            "CUDA continuation F16-KV current KV");
  const auto cache_bytes = bytes_for_cache_count(
      context_capacity * kv_head_count * head_size, sizeof(__half),
      "CUDA continuation F16-KV cache");
  if (query.size_bytes() < q_bytes || output.size_bytes() < q_bytes ||
      key.size_bytes() < kv_bytes || value.size_bytes() < kv_bytes ||
      key_cache.size_bytes() < cache_bytes || value_cache.size_bytes() < cache_bytes) {
    throw std::runtime_error("CUDA continuation F16-KV attention workspace is too small");
  }
  CudaCausalAttentionF32BatchedIntoResult result;
  result.device_index = query.device_index();
  result.batch = batch;
  result.head_size = head_size;
  result.q_head_count = q_head_count;
  result.kv_head_count = kv_head_count;
  result.query_bytes = q_bytes;
  result.key_bytes = kv_bytes;
  result.value_bytes = kv_bytes;
  result.output_bytes = q_bytes;
  DeviceGuard guard(result.device_index);
  constexpr int kBlockSize = 256;
  EventTimer timer;
  timer.start();
  attention_causal_f32_f16kv_continuation_kernel<<<
      static_cast<unsigned int>(batch * q_head_count), kBlockSize,
      static_cast<std::size_t>(prefix_length + batch) * sizeof(float)>>>(
      static_cast<const float*>(query.data()), static_cast<const float*>(key.data()),
      static_cast<const float*>(value.data()), static_cast<const __half*>(key_cache.data()),
      static_cast<const __half*>(value_cache.data()), static_cast<float*>(output.data()), batch,
      head_size, q_head_count, kv_head_count, prefix_length, context_capacity, scale);
  check(cudaGetLastError(), "attention_causal_f32_f16kv_continuation_kernel launch");
  result.kernel_elapsed_ms = timer.stop();
  return result;
}

CudaCausalAttentionF32BatchedIntoResult attention_causal_f32_int8kv_batched_device_into(
    const DeviceBuffer& query, const DeviceBuffer& key_cache, const DeviceBuffer& value_cache,
    const DeviceBuffer& key_scales, const DeviceBuffer& value_scales, DeviceBuffer& output,
    std::uint64_t batch, std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, std::uint64_t context_capacity, float scale,
    const DeviceBuffer* query_quant, const DeviceBuffer* query_scales, bool use_flash_mma,
    std::uint64_t key_scale_group_size) {
  const DeviceBuffer* buffers[] = {&query, &key_cache, &value_cache, &key_scales, &value_scales, &output};
  for (const auto* buffer : buffers) {
    if (buffer->device_index() < 0 || buffer->device_index() != query.device_index())
      throw std::runtime_error("CUDA causal INT8-KV batched attention buffers must share a device");
  }
  if (batch == 0 || head_size == 0 || q_head_count == 0 || kv_head_count == 0 ||
      q_head_count % kv_head_count != 0 || context_capacity < batch || !std::isfinite(scale))
    throw std::runtime_error("CUDA causal INT8-KV batched attention dimensions are invalid");
  const auto q_bytes = bytes_for_f32_count(batch * q_head_count * head_size,
                                           "CUDA causal INT8-KV batched query");
  const auto cache_elements = context_capacity * kv_head_count * head_size;
  const auto cache_bytes = bytes_for_i8_count(cache_elements, "CUDA causal INT8-KV batched cache");
  const auto groups = key_scale_group_size == 0 ? 1U : (head_size + key_scale_group_size - 1U) / key_scale_group_size;
  const auto scale_bytes = bytes_for_f32_count(context_capacity * kv_head_count * groups,
                                               "CUDA causal INT8-KV batched scales");
  if (query.size_bytes() < q_bytes || output.size_bytes() < q_bytes ||
      key_cache.size_bytes() < cache_bytes || value_cache.size_bytes() < cache_bytes ||
      key_scales.size_bytes() < scale_bytes || value_scales.size_bytes() < scale_bytes)
    throw std::runtime_error("CUDA causal INT8-KV batched attention workspace is too small");
  CudaCausalAttentionF32BatchedIntoResult result;
  result.device_index = query.device_index();
  result.batch = batch;
  result.head_size = head_size;
  result.q_head_count = q_head_count;
  result.kv_head_count = kv_head_count;
  result.query_bytes = q_bytes;
  result.key_bytes = cache_bytes;
  result.value_bytes = cache_bytes;
  result.output_bytes = q_bytes;
  DeviceGuard guard(result.device_index);
  const auto* query_quant_data = query_quant == nullptr ? nullptr : query_quant->data();
  const auto* query_scales_data = query_scales == nullptr ? nullptr : query_scales->data();
  if ((query_quant == nullptr) != (query_scales == nullptr))
    throw std::runtime_error("CUDA causal INT8-KV query quantization buffers must be paired");
  if (query_quant != nullptr) {
    const auto query_quant_bytes = bytes_for_i8_count(batch * q_head_count * head_size,
                                                      "CUDA causal INT8-KV query quantized values");
    if (query_quant->device_index() != result.device_index || query_scales->device_index() != result.device_index ||
        query_quant->size_bytes() < query_quant_bytes ||
        query_scales->size_bytes() < bytes_for_f32_count(batch * q_head_count, "CUDA causal INT8-KV query scales"))
      throw std::runtime_error("CUDA causal INT8-KV query quantization workspace is too small");
  }
  result.kernel_elapsed_ms = launch_attention_causal_f32_i8kv_batched_kernel(
      query.data(), key_cache.data(), value_cache.data(), key_scales.data(), value_scales.data(),
      query_quant_data, query_scales_data, output.data(), batch, head_size, q_head_count,
      kv_head_count, scale, use_flash_mma, key_scale_group_size);
  return result;
}

CudaPagedAttentionF32IntoResult attention_causal_f32_int8kv_paged_device_into(
    const DeviceBuffer& query, const DeviceBuffer& key_pages, const DeviceBuffer& value_pages,
    const DeviceBuffer& key_scale_pages, const DeviceBuffer& value_scale_pages,
    const DeviceBuffer& block_table, DeviceBuffer& scores, DeviceBuffer& output,
    std::uint64_t page_size, std::uint64_t block_table_length, std::uint64_t context_length,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    float scale, std::uint64_t key_scale_group_size) {
  const DeviceBuffer* buffers[] = {&query,          &key_pages,       &value_pages,
                                   &key_scale_pages, &value_scale_pages, &block_table,
                                   &scores,          &output};
  for (const auto* buffer : buffers) {
    if (buffer->device_index() < 0 || buffer->device_index() != query.device_index()) {
      throw std::runtime_error("CUDA paged INT8-KV attention buffers must share a device");
    }
  }
  if (page_size == 0 || block_table_length == 0 || context_length == 0 || head_size == 0 ||
      q_head_count == 0 || kv_head_count == 0 || q_head_count % kv_head_count != 0 ||
      context_length > checked_multiply(page_size, block_table_length,
                                        "CUDA paged INT8-KV context capacity") ||
      key_scale_group_size > head_size || !std::isfinite(scale) || scale <= 0.0F) {
    throw std::runtime_error("CUDA paged INT8-KV attention dimensions are invalid");
  }
  const auto groups = key_scale_group_size == 0
                          ? 1U
                          : (head_size + key_scale_group_size - 1U) / key_scale_group_size;
  const auto page_elements = checked_multiply(
      checked_multiply(page_size, kv_head_count, "CUDA paged INT8-KV page heads"), head_size,
      "CUDA paged INT8-KV page elements");
  const auto key_page_bytes = bytes_for_i8_count(page_elements, "CUDA paged INT8-KV key page");
  const auto value_page_bytes = key_page_bytes;
  const auto key_scale_page_bytes = bytes_for_f32_count(
      checked_multiply(checked_multiply(page_size, kv_head_count,
                                        "CUDA paged INT8-KV key scale heads"),
                       groups, "CUDA paged INT8-KV key scale groups"),
      "CUDA paged INT8-KV key scale page");
  const auto value_scale_page_bytes = bytes_for_f32_count(
      checked_multiply(page_size, kv_head_count, "CUDA paged INT8-KV value scale heads"),
      "CUDA paged INT8-KV value scale page");
  if (key_pages.size_bytes() < key_page_bytes || value_pages.size_bytes() < value_page_bytes ||
      key_scale_pages.size_bytes() < key_scale_page_bytes ||
      value_scale_pages.size_bytes() < value_scale_page_bytes) {
    throw std::runtime_error("CUDA paged INT8-KV page buffer is too small");
  }
  const auto page_count = key_pages.size_bytes() / key_page_bytes;
  if (page_count == 0 || page_count > value_pages.size_bytes() / value_page_bytes ||
      page_count > key_scale_pages.size_bytes() / key_scale_page_bytes ||
      page_count > value_scale_pages.size_bytes() / value_scale_page_bytes) {
    throw std::runtime_error("CUDA paged INT8-KV page buffers have inconsistent capacity");
  }
  const auto table_bytes = bytes_for_i32_count(block_table_length,
                                                "CUDA paged INT8-KV block table");
  const auto query_bytes = bytes_for_f32_count(
      checked_multiply(q_head_count, head_size, "CUDA paged INT8-KV query elements"),
      "CUDA paged INT8-KV query");
  const auto score_bytes = bytes_for_f32_count(
      checked_multiply(q_head_count, context_length, "CUDA paged INT8-KV score elements"),
      "CUDA paged INT8-KV scores");
  const auto output_bytes = query_bytes;
  if (block_table.size_bytes() < table_bytes || query.size_bytes() < query_bytes ||
      scores.size_bytes() < score_bytes || output.size_bytes() < output_bytes) {
    throw std::runtime_error("CUDA paged INT8-KV attention workspace is too small");
  }
  std::vector<std::uint32_t> host_table(static_cast<std::size_t>(block_table_length));
  block_table.copy_to_host(host_table.data(), table_bytes);
  for (const auto physical_page : host_table) {
    if (static_cast<std::uint64_t>(physical_page) >= page_count) {
      throw std::runtime_error("CUDA paged INT8-KV block table contains an out-of-range page");
    }
  }

  CudaPagedAttentionF32IntoResult result;
  result.device_index = query.device_index();
  result.head_size = head_size;
  result.q_head_count = q_head_count;
  result.kv_head_count = kv_head_count;
  result.context_length = context_length;
  result.page_size = page_size;
  result.block_table_length = block_table_length;
  result.query_bytes = query_bytes;
  result.key_page_bytes = key_page_bytes;
  result.value_page_bytes = value_page_bytes;
  result.key_scale_page_bytes = key_scale_page_bytes;
  result.value_scale_page_bytes = value_scale_page_bytes;
  result.score_bytes = score_bytes;
  result.output_bytes = output_bytes;
  DeviceGuard guard(result.device_index);
  EventTimer timer;
  timer.start();
  constexpr int kScoreBlockSize = 128;
  attention_causal_f32_i8kv_paged_scores_kernel<<<
      dim3(checked_to_size(context_length, "CUDA paged INT8-KV context"),
           checked_to_size(q_head_count, "CUDA paged INT8-KV q heads"), 1),
      kScoreBlockSize, static_cast<std::size_t>(kScoreBlockSize) * sizeof(float)>>>(
      static_cast<const float*>(query.data()), static_cast<const std::int8_t*>(key_pages.data()),
      static_cast<const float*>(key_scale_pages.data()),
      static_cast<const std::uint32_t*>(block_table.data()), static_cast<float*>(scores.data()),
      page_size, context_length, head_size, q_head_count, kv_head_count, scale,
      key_scale_group_size);
  check(cudaGetLastError(), "attention_causal_f32_i8kv_paged_scores_kernel launch");
  attention_causal_f32_i8kv_paged_softmax_kernel<<<
      checked_to_size(q_head_count, "CUDA paged INT8-KV softmax heads"), kScoreBlockSize>>>(
      static_cast<float*>(scores.data()), context_length, q_head_count);
  check(cudaGetLastError(), "attention_causal_f32_i8kv_paged_softmax_kernel launch");
  constexpr int kValueBlockSize = 256;
  const auto value_blocks = (head_size + kValueBlockSize - 1U) / kValueBlockSize;
  attention_causal_f32_i8kv_paged_values_kernel<<<
      dim3(checked_to_size(q_head_count, "CUDA paged INT8-KV value heads"),
           checked_to_size(value_blocks, "CUDA paged INT8-KV value dimension blocks"), 1),
      kValueBlockSize>>>(
      static_cast<const float*>(scores.data()), static_cast<const std::int8_t*>(value_pages.data()),
      static_cast<const float*>(value_scale_pages.data()),
      static_cast<const std::uint32_t*>(block_table.data()), static_cast<float*>(output.data()),
      page_size, context_length, head_size, q_head_count, kv_head_count);
  check(cudaGetLastError(), "attention_causal_f32_i8kv_paged_values_kernel launch");
  result.kernel_elapsed_ms = timer.stop();
  return result;
}

CudaCausalAttentionF32BatchedIntoResult attention_causal_f32_int8kv_mma_batched_device_into(
    const DeviceBuffer& query_quant, const DeviceBuffer& query_scales,
    const DeviceBuffer& key_cache, const DeviceBuffer& value_cache,
    const DeviceBuffer& key_scales, const DeviceBuffer& value_scales, DeviceBuffer& output,
    DeviceBuffer& query_gather, DeviceBuffer& query_scale_gather, DeviceBuffer& key_gather,
    DeviceBuffer& key_scale_gather, DeviceBuffer& score_workspace,
    DeviceBuffer& accumulator_workspace, std::uint64_t batch, std::uint64_t head_size,
    std::uint64_t q_head_count, std::uint64_t kv_head_count, std::uint64_t context_capacity,
    float scale) {
  const DeviceBuffer* buffers[] = {&query_quant, &query_scales, &key_cache, &value_cache,
                                   &key_scales, &value_scales, &output, &query_gather,
                                   &query_scale_gather, &key_gather, &key_scale_gather,
                                   &score_workspace, &accumulator_workspace};
  for (const auto* buffer : buffers) {
    if (buffer->device_index() < 0 || buffer->device_index() != query_quant.device_index())
      throw std::runtime_error("CUDA INT8-KV MMA attention buffers must share a device");
  }
  if (batch == 0 || head_size == 0 || q_head_count == 0 || kv_head_count == 0 ||
      q_head_count != kv_head_count * 4 || head_size != 256 || context_capacity < batch ||
      !std::isfinite(scale))
    throw std::runtime_error("CUDA INT8-KV MMA attention dimensions are invalid");
  const auto q_count = batch * q_head_count * head_size;
  const auto kv_count = context_capacity * kv_head_count * head_size;
  const auto q_scale_count = batch * q_head_count;
  const auto kv_scale_count = context_capacity * kv_head_count;
  const auto active_kv_count = batch * head_size;
  const auto active_query_count = batch * 4U * head_size;
  const auto active_scale_count = batch * 4U;
  const auto active_key_scale_count = batch;
  const auto score_count = batch * batch * 4U;
  if (query_quant.size_bytes() < bytes_for_i8_count(q_count, "CUDA INT8-KV MMA query") ||
      query_scales.size_bytes() < bytes_for_f32_count(q_scale_count, "CUDA INT8-KV MMA query scales") ||
      key_cache.size_bytes() < bytes_for_i8_count(kv_count, "CUDA INT8-KV MMA key cache") ||
      value_cache.size_bytes() < bytes_for_i8_count(kv_count, "CUDA INT8-KV MMA value cache") ||
      key_scales.size_bytes() < bytes_for_f32_count(kv_scale_count, "CUDA INT8-KV MMA key scales") ||
      value_scales.size_bytes() < bytes_for_f32_count(kv_scale_count, "CUDA INT8-KV MMA value scales") ||
      output.size_bytes() < bytes_for_f32_count(q_count, "CUDA INT8-KV MMA output") ||
      query_gather.size_bytes() < bytes_for_i8_count(active_query_count, "CUDA INT8-KV MMA query gather") ||
      query_scale_gather.size_bytes() < bytes_for_f32_count(active_scale_count, "CUDA INT8-KV MMA query scale gather") ||
      key_gather.size_bytes() < bytes_for_i8_count(active_kv_count, "CUDA INT8-KV MMA key gather") ||
      key_scale_gather.size_bytes() < bytes_for_f32_count(active_key_scale_count, "CUDA INT8-KV MMA key scale gather") ||
      score_workspace.size_bytes() < bytes_for_f32_count(score_count, "CUDA INT8-KV MMA score workspace") ||
      accumulator_workspace.size_bytes() < bytes_for_i32_count(score_count, "CUDA INT8-KV MMA accumulator"))
    throw std::runtime_error("CUDA INT8-KV MMA attention workspace is too small");

  CudaCausalAttentionF32BatchedIntoResult result;
  result.device_index = query_quant.device_index();
  result.batch = batch;
  result.head_size = head_size;
  result.q_head_count = q_head_count;
  result.kv_head_count = kv_head_count;
  result.query_bytes = bytes_for_i8_count(q_count, "CUDA INT8-KV MMA query");
  result.key_bytes = bytes_for_i8_count(kv_count, "CUDA INT8-KV MMA key cache");
  result.value_bytes = result.key_bytes;
  result.output_bytes = bytes_for_f32_count(q_count, "CUDA INT8-KV MMA output");
  DeviceGuard guard(result.device_index);
  constexpr int block_size = 256;
  const auto copy_blocks = [&](std::uint64_t count) {
    return static_cast<unsigned int>((count + block_size - 1U) / block_size);
  };
  EventTimer timer;
  timer.start();
  for (std::uint64_t kv_head = 0; kv_head < kv_head_count; ++kv_head) {
    gather_i8_attention_head_kernel<<<copy_blocks(active_kv_count), block_size>>>(
        static_cast<const std::int8_t*>(key_cache.data()),
        static_cast<std::int8_t*>(key_gather.data()), batch, kv_head_count, head_size, kv_head);
    gather_f32_attention_scale_kernel<<<copy_blocks(active_scale_count), block_size>>>(
        static_cast<const float*>(key_scales.data()), static_cast<float*>(key_scale_gather.data()),
        batch, kv_head_count, kv_head);
    gather_i8_attention_heads4_kernel<<<copy_blocks(active_query_count), block_size>>>(
        static_cast<const std::int8_t*>(query_quant.data()),
        static_cast<std::int8_t*>(query_gather.data()), batch, q_head_count, head_size, kv_head * 4U);
    gather_f32_attention_scales4_kernel<<<copy_blocks(active_scale_count), block_size>>>(
        static_cast<const float*>(query_scales.data()),
        static_cast<float*>(query_scale_gather.data()), batch, q_head_count, kv_head * 4U);
    (void)int8_rowwise_batched_matmul_f32_device_scale_into(
        key_gather, key_scale_gather, batch, head_size, query_gather,
        query_scale_gather, batch * 4U, score_workspace, &accumulator_workspace);
    const auto value_blocks = static_cast<unsigned int>((batch * head_size + block_size - 1U) /
                                                        block_size);
    dequantize_i8_value_head_f16_kernel<<<value_blocks, block_size>>>(
        static_cast<const std::int8_t*>(value_cache.data()),
        static_cast<const float*>(value_scales.data()),
        static_cast<__half*>(query_gather.data()), batch, kv_head_count, kv_head);
    const dim3 softmax_grid(static_cast<unsigned int>(batch), 4U, 1);
    softmax_score_workspace_f16_kernel<<<softmax_grid, block_size>>>(
        static_cast<const float*>(score_workspace.data()),
        static_cast<__half*>(accumulator_workspace.data()), batch, scale);
    const auto handle = flash_attention_cublas_handle();
    check_cublas(cublasSetStream(handle, cudaStreamPerThread),
                 "cublasSetStream flash P x V");
    const float alpha = 1.0F;
    const float beta = 0.0F;
    const long long value_stride = 0;
    const long long weight_stride = static_cast<long long>(batch) * static_cast<long long>(batch);
    const long long output_stride = static_cast<long long>(batch) * static_cast<long long>(head_size);
    check_cublas(cublasGemmStridedBatchedEx(
                     handle, CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(head_size),
                     static_cast<int>(batch), static_cast<int>(batch), &alpha,
                     static_cast<const __half*>(query_gather.data()), CUDA_R_16F,
                     static_cast<int>(head_size), value_stride,
                     static_cast<const __half*>(accumulator_workspace.data()), CUDA_R_16F,
                     static_cast<int>(batch), weight_stride, &beta,
                     static_cast<float*>(score_workspace.data()), CUDA_R_32F,
                     static_cast<int>(head_size), output_stride, 4, CUDA_R_32F,
                     CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                 "cublasGemmStridedBatchedEx flash P x V");
    const auto output_blocks = static_cast<unsigned int>(
        (batch * 4U * head_size + block_size - 1U) / block_size);
    scatter_gqa4_f32_output_kernel<<<output_blocks, block_size>>>(
        static_cast<const float*>(score_workspace.data()), static_cast<float*>(output.data()), batch,
        q_head_count, kv_head, head_size);
  }
  check(cudaGetLastError(), "attention_causal_i8kv_mma_batched_kernel launch");
  result.kernel_elapsed_ms = timer.stop();
  return result;
}

CudaF16KvCacheWriteDeviceIndexIntoResult write_f32_to_f16_kv_cache_batched_device_into(
    const DeviceBuffer& key, const DeviceBuffer& value, DeviceBuffer& key_cache,
    DeviceBuffer& value_cache, std::uint64_t start_token, std::uint64_t batch,
    std::uint64_t element_count, std::uint64_t context_capacity) {
  const DeviceBuffer* buffers[] = {&key, &value, &key_cache, &value_cache};
  for (const auto* buffer : buffers) {
    if (buffer->device_index() < 0 || buffer->device_index() != key.device_index()) {
      throw std::runtime_error("CUDA batched KV write buffers must share a device");
    }
  }
  if (batch == 0 || element_count == 0 || context_capacity == 0 || start_token >= context_capacity ||
      batch > context_capacity - start_token) {
    throw std::runtime_error("CUDA batched KV write dimensions are invalid");
  }
  const auto source_bytes = bytes_for_f32_count(batch * element_count, "CUDA batched KV source");
  const auto cache_bytes = bytes_for_cache_count(
      context_capacity * element_count, sizeof(__half), "CUDA batched KV cache");
  if (key.size_bytes() < source_bytes || value.size_bytes() < source_bytes ||
      key_cache.size_bytes() < cache_bytes || value_cache.size_bytes() < cache_bytes) {
    throw std::runtime_error("CUDA batched KV write workspace is too small");
  }
  CudaF16KvCacheWriteDeviceIndexIntoResult result;
  result.device_index = key.device_index();
  result.element_count = element_count;
  result.context_capacity = context_capacity;
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_write_f32_to_f16_kv_cache_batched_kernel(
      key.data(), value.data(), key_cache.data(), value_cache.data(), start_token, batch,
      element_count, context_capacity);
  return result;
}

CudaInt8KvCacheWriteDeviceIndexIntoResult write_f32_to_int8_kv_cache_batched_device_into(
    const DeviceBuffer& key, const DeviceBuffer& value, DeviceBuffer& key_cache,
    DeviceBuffer& value_cache, DeviceBuffer& key_scales, DeviceBuffer& value_scales,
    std::uint64_t start_token, std::uint64_t batch, std::uint64_t head_count,
    std::uint64_t head_size, std::uint64_t context_capacity,
    std::uint64_t key_scale_group_size) {
  const DeviceBuffer* buffers[] = {&key, &value, &key_cache, &value_cache, &key_scales, &value_scales};
  for (const auto* buffer : buffers) {
    if (buffer->device_index() < 0 || buffer->device_index() != key.device_index())
      throw std::runtime_error("CUDA batched INT8 KV write buffers must share a device");
  }
  if (batch == 0 || head_count == 0 || head_size == 0 || context_capacity == 0 ||
      start_token >= context_capacity || batch > context_capacity - start_token)
    throw std::runtime_error("CUDA batched INT8 KV write dimensions are invalid");
  const auto source_bytes = bytes_for_f32_count(batch * head_count * head_size,
                                                "CUDA batched INT8 KV source");
  const auto cache_bytes = bytes_for_i8_count(context_capacity * head_count * head_size,
                                              "CUDA batched INT8 KV cache");
  const auto groups = key_scale_group_size == 0 ? 1U : (head_size + key_scale_group_size - 1U) / key_scale_group_size;
  const auto key_scale_bytes = bytes_for_f32_count(context_capacity * head_count * groups,
                                                   "CUDA batched INT8 KV key scales");
  const auto value_scale_bytes = bytes_for_f32_count(context_capacity * head_count,
                                                     "CUDA batched INT8 KV value scales");
  if (key.size_bytes() < source_bytes || value.size_bytes() < source_bytes ||
      key_cache.size_bytes() < cache_bytes || value_cache.size_bytes() < cache_bytes ||
      key_scales.size_bytes() < key_scale_bytes || value_scales.size_bytes() < value_scale_bytes)
    throw std::runtime_error("CUDA batched INT8 KV write workspace is too small");
  CudaInt8KvCacheWriteDeviceIndexIntoResult result;
  result.device_index = key.device_index();
  result.head_count = head_count;
  result.head_size = head_size;
  result.context_capacity = context_capacity;
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_write_f32_to_i8_kv_cache_batched_kernel(
      key.data(), value.data(), key_cache.data(), value_cache.data(), key_scales.data(),
      value_scales.data(), start_token, batch, head_count, head_size, context_capacity,
      key_scale_group_size);
  return result;
}

CudaInt8KvCacheWriteDeviceIndexIntoResult write_f32_to_int8_kv_cache_paged_device_into(
    const DeviceBuffer& key, const DeviceBuffer& value, const DeviceBuffer& block_table,
    DeviceBuffer& key_pages, DeviceBuffer& value_pages, DeviceBuffer& key_scale_pages,
    DeviceBuffer& value_scale_pages, std::uint64_t start_token, std::uint64_t batch,
    std::uint64_t page_size, std::uint64_t block_table_length,
    std::uint64_t head_count, std::uint64_t head_size,
    std::uint64_t key_scale_group_size) {
  const DeviceBuffer* buffers[] = {&key, &value, &block_table, &key_pages, &value_pages,
                                   &key_scale_pages, &value_scale_pages};
  for (const auto* buffer : buffers) {
    if (buffer->device_index() < 0 || buffer->device_index() != key.device_index()) {
      throw std::runtime_error("CUDA paged INT8 KV write buffers must share a device");
    }
  }
  const auto capacity = checked_multiply(page_size, block_table_length,
                                         "CUDA paged INT8 KV logical capacity");
  if (batch == 0 || page_size == 0 || block_table_length == 0 || head_count == 0 ||
      head_size == 0 || key_scale_group_size > head_size ||
      start_token >= capacity || batch > capacity - start_token) {
    throw std::runtime_error("CUDA paged INT8 KV write dimensions are invalid");
  }
  const auto source_elements = checked_multiply(
      checked_multiply(batch, head_count, "CUDA paged INT8 KV source rows"),
      head_size, "CUDA paged INT8 KV source elements");
  const auto source_bytes = bytes_for_f32_count(source_elements, "CUDA paged INT8 KV source");
  const auto page_elements = checked_multiply(
      checked_multiply(page_size, head_count, "CUDA paged INT8 KV page rows"),
      head_size, "CUDA paged INT8 KV page elements");
  const auto page_bytes = bytes_for_i8_count(page_elements, "CUDA paged INT8 KV page");
  const auto groups = key_scale_group_size == 0
                          ? 1U
                          : (head_size + key_scale_group_size - 1U) / key_scale_group_size;
  const auto key_scale_page_bytes = bytes_for_f32_count(
      checked_multiply(checked_multiply(page_size, head_count,
                                        "CUDA paged INT8 KV scale rows"),
                       groups, "CUDA paged INT8 KV key scale groups"),
      "CUDA paged INT8 KV key scale page");
  const auto value_scale_page_bytes = bytes_for_f32_count(
      checked_multiply(page_size, head_count, "CUDA paged INT8 KV value scale rows"),
      "CUDA paged INT8 KV value scale page");
  if (key.size_bytes() < source_bytes || value.size_bytes() < source_bytes ||
      key_pages.size_bytes() < page_bytes || value_pages.size_bytes() < page_bytes ||
      key_scale_pages.size_bytes() < key_scale_page_bytes ||
      value_scale_pages.size_bytes() < value_scale_page_bytes ||
      block_table.size_bytes() < bytes_for_i32_count(block_table_length,
                                                     "CUDA paged INT8 KV table")) {
    throw std::runtime_error("CUDA paged INT8 KV write workspace is too small");
  }
  const auto physical_page_count = key_pages.size_bytes() / page_bytes;
  if (physical_page_count > value_pages.size_bytes() / page_bytes ||
      physical_page_count > key_scale_pages.size_bytes() / key_scale_page_bytes ||
      physical_page_count > value_scale_pages.size_bytes() / value_scale_page_bytes) {
    throw std::runtime_error("CUDA paged INT8 KV page capacities differ");
  }
  std::vector<std::uint32_t> host_table(static_cast<std::size_t>(block_table_length));
  block_table.copy_to_host(host_table.data(),
                           host_table.size() * sizeof(std::uint32_t));
  const auto first_page = start_token / page_size;
  const auto last_page = (start_token + batch - 1U) / page_size;
  for (auto page = first_page; page <= last_page; ++page) {
    if (host_table[static_cast<std::size_t>(page)] >= physical_page_count) {
      throw std::runtime_error("CUDA paged INT8 KV write table contains an out-of-range page");
    }
  }
  CudaInt8KvCacheWriteDeviceIndexIntoResult result;
  result.device_index = key.device_index();
  result.head_count = head_count;
  result.head_size = head_size;
  result.context_capacity = capacity;
  DeviceGuard guard(result.device_index);
  const auto block_size = reduction_block_size(head_size);
  const auto total_rows = checked_multiply(batch, head_count, "CUDA paged INT8 KV write rows");
  const auto shared_bytes = bytes_for_f32_count(
      block_size, "CUDA paged INT8 KV write shared reduction");
  EventTimer timer;
  timer.start();
  write_f32_to_i8_kv_cache_paged_kernel<<<
      dim3(checked_to_size(total_rows, "CUDA paged INT8 KV write grid"), 2U),
      block_size, shared_bytes>>>(
      static_cast<const float*>(key.data()), static_cast<const float*>(value.data()),
      static_cast<const std::uint32_t*>(block_table.data()),
      static_cast<std::int8_t*>(key_pages.data()), static_cast<std::int8_t*>(value_pages.data()),
      static_cast<float*>(key_scale_pages.data()),
      static_cast<float*>(value_scale_pages.data()), start_token, batch, page_size,
      head_count, head_size, key_scale_group_size);
  check(cudaGetLastError(), "write_f32_to_i8_kv_cache_paged_kernel launch");
  result.kernel_elapsed_ms = timer.stop();
  return result;
}

CudaConvertF32ToF16IntoResult convert_f32_to_f16_device_into(const DeviceBuffer& input,
                                                             DeviceBuffer& output,
                                                             std::uint64_t element_count,
                                                             std::size_t output_offset_bytes) {
  if (input.device_index() < 0 || output.device_index() < 0) {
    throw std::runtime_error("CUDA F32->F16 conversion requires device buffers");
  }
  if (input.device_index() != output.device_index()) {
    throw std::runtime_error("CUDA F32->F16 conversion buffers must be on the same device");
  }
  const auto input_bytes = bytes_for_f32_count(element_count, "CUDA F32->F16 conversion input");
  const auto output_bytes =
      bytes_for_cache_count(element_count, sizeof(__half), "CUDA F32->F16 conversion output");
  if (input.size_bytes() < input_bytes) {
    throw std::runtime_error("CUDA F32->F16 conversion input buffer is too small");
  }
  if (output_offset_bytes > output.size_bytes() ||
      output_bytes > output.size_bytes() - output_offset_bytes) {
    throw std::runtime_error("CUDA F32->F16 conversion output buffer is too small");
  }
  if (output_offset_bytes % sizeof(__half) != 0) {
    throw std::runtime_error("CUDA F32->F16 conversion output offset must be 2-byte aligned");
  }

  CudaConvertF32ToF16IntoResult result;
  result.device_index = input.device_index();
  result.element_count = element_count;
  result.input_bytes = input_bytes;
  result.output_bytes = output_bytes;
  result.output_offset_bytes = output_offset_bytes;

  DeviceGuard guard(result.device_index);
  auto* output_ptr =
      static_cast<void*>(static_cast<unsigned char*>(output.data()) + output_offset_bytes);
  result.kernel_elapsed_ms = launch_convert_f32_to_f16_kernel(
      input.data(), output_ptr, checked_to_size(element_count, "CUDA F32->F16 conversion count"));
  return result;
}

}  // namespace cubulate::cuda
