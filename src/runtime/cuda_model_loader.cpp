#include "cubulate/runtime/cuda_model_loader.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cubulate/cuda/device.hpp"
#include "cubulate/gguf/reader.hpp"
#include "cubulate/model/gguf_source_adapter.hpp"
#include "cubulate/model/model_lowering.hpp"
#include "cubulate/runtime/int8_repack_cache.hpp"
#include "cubulate/runtime/model_plan.hpp"

namespace cubulate::runtime {
namespace {

double h2d_gib_per_sec(std::uint64_t bytes, double h2d_ms) {
  constexpr double kGib = 1024.0 * 1024.0 * 1024.0;
  if (h2d_ms <= 0.0) {
    return 0.0;
  }
  return (static_cast<double>(bytes) / kGib) / (h2d_ms / 1000.0);
}

}  // namespace

LoadedCudaModel load_model_to_cuda(const CudaModelLoadOptions& options) {
  if (options.model_path.empty()) {
    throw std::runtime_error("cuda model load requires a non-empty model path");
  }
  if (options.gpu_budget_bytes == 0) {
    throw std::runtime_error("cuda model load gpu budget must be greater than zero");
  }
  if (options.staging_bytes == 0) {
    throw std::runtime_error("cuda model load staging bytes must be greater than zero");
  }
  if (options.int8_weight_bits == 6) {
    validate_cuda_w6_precision_policy(options.w6_precision_policy,
                                      "cuda model load W6 precision policy");
  }
  if (options.int8_weight_bits != 6 && options.w6_precision_policy.source == "manifest") {
    throw std::runtime_error("cuda model load W6 precision policy requires int8_weight_bits 6");
  }

  const auto load_start = std::chrono::steady_clock::now();

  cubulate::gguf::Reader reader;
  auto info = reader.read(options.model_path);

  const auto source_view = cubulate::model::make_source_model_view(info);
  const auto model_spec = cubulate::model::lower_source_model(source_view);

  std::unordered_map<std::string, std::uint64_t> cache_backed_rank2_bytes;
  std::unordered_set<std::string> cache_backed_rank2_names;
  if (options.cache_backed_execution_weights) {
    const auto cache_catalog = inspect_int8_repack_cache_catalog(
        info, options.model_path, options.int8_repack_cache_path,
        options.int8_repack_cache_required);
    cache_backed_rank2_bytes.reserve(cache_catalog.tensors.size());
    cache_backed_rank2_names.reserve(cache_catalog.tensors.size());
    for (const auto& tensor : cache_catalog.tensors) {
      if (tensor.dimensions.size() == 2) {
        cache_backed_rank2_bytes.emplace(tensor.tensor_name, tensor.repacked_total_bytes);
        cache_backed_rank2_names.emplace(tensor.tensor_name);
      }
    }
  }
  const auto plan = cubulate::runtime::build_model_plan(
      info, options.gpu_budget_bytes, cache_backed_rank2_names);

  std::ifstream input(info.path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("failed to open GGUF file for CUDA load: " + info.path.string());
  }

  std::vector<char> pageable_staging;
  std::unique_ptr<cubulate::cuda::PinnedHostBuffer> pinned_staging;
  char* staging = nullptr;
  if (options.pinned_host) {
    pinned_staging = std::make_unique<cubulate::cuda::PinnedHostBuffer>(options.staging_bytes);
    staging = static_cast<char*>(pinned_staging->data());
  } else {
    pageable_staging.resize(options.staging_bytes);
    staging = pageable_staging.data();
  }

  cubulate::cuda::HostToDeviceCopyOptions copy_options;
  copy_options.device_index = options.device_index;
  copy_options.device_synchronize_after_copy = options.device_synchronize_after_copy;

  LoadedCudaModel loaded_model;
  loaded_model.options = options;
  loaded_model.model_info = info;
  loaded_model.plan = plan;
  loaded_model.model_spec = std::move(model_spec);
  if (loaded_model.model_spec.has_value()) {
    loaded_model.execution_contract = lower_model_execution_contract(
        *loaded_model.model_spec, options.execution_contract_options, info.path.string());
  }
  loaded_model.loaded_tensors.reserve(plan.planned_gpu_tensor_count);

  for (const auto& tensor : plan.tensors) {
    if (loaded_model.stats.considered_tensor_count >= options.tensor_limit) {
      break;
    }
    ++loaded_model.stats.considered_tensor_count;

    const auto upload_size = tensor.logical_size.value_or(tensor.physical_size);
    if (const auto cache_backed = cache_backed_rank2_bytes.find(tensor.name);
        cache_backed != cache_backed_rank2_bytes.end()) {
      ++loaded_model.stats.skipped_tensor_count;
      ++loaded_model.stats.cache_backed_execution_tensor_count;
      loaded_model.stats.cache_backed_execution_tensor_bytes += cache_backed->second;
      if (options.cache_only_int8_embedding && tensor.name == "token_embd.weight") {
        ++loaded_model.stats.cache_only_raw_tensor_skip_count;
        loaded_model.stats.cache_only_raw_tensor_skip_bytes += upload_size;
      }
      continue;
    }
    if (!tensor.gpu_resident || upload_size == 0) {
      ++loaded_model.stats.skipped_tensor_count;
      continue;
    }
    if (upload_size > tensor.physical_size) {
      throw std::runtime_error("CUDA load upload size exceeds GGUF physical span: " + tensor.name);
    }
    if (upload_size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
      throw std::runtime_error("resident tensor is too large for this platform: " + tensor.name);
    }

    LoadedCudaTensor loaded_tensor;
    loaded_tensor.plan = tensor;
    loaded_tensor.buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
        static_cast<std::size_t>(upload_size), options.device_index);

    while (loaded_tensor.stats.uploaded_bytes < upload_size) {
      const auto remaining = upload_size - loaded_tensor.stats.uploaded_bytes;
      const auto chunk_u64 =
          std::min<std::uint64_t>(remaining, static_cast<std::uint64_t>(options.staging_bytes));
      const auto chunk_bytes = static_cast<std::size_t>(chunk_u64);

      const auto read_start = std::chrono::steady_clock::now();
      input.clear();
      input.seekg(
          static_cast<std::streamoff>(tensor.absolute_offset + loaded_tensor.stats.uploaded_bytes));
      input.read(staging, static_cast<std::streamsize>(chunk_bytes));
      if (!input) {
        throw std::runtime_error("failed to read tensor bytes for CUDA load: " + tensor.name);
      }
      const auto read_end = std::chrono::steady_clock::now();
      loaded_tensor.stats.read_ms +=
          std::chrono::duration<double, std::milli>(read_end - read_start).count();

      const auto copy_result = cubulate::cuda::measure_host_to_device_copy_into(
          *loaded_tensor.buffer, staging, chunk_bytes,
          static_cast<std::size_t>(loaded_tensor.stats.uploaded_bytes), copy_options);
      loaded_tensor.stats.h2d_ms += copy_result.elapsed_ms;
      loaded_tensor.stats.uploaded_bytes += chunk_u64;
      ++loaded_tensor.stats.chunks;
    }

    loaded_model.stats.read_ms_total += loaded_tensor.stats.read_ms;
    loaded_model.stats.h2d_ms_total += loaded_tensor.stats.h2d_ms;
    loaded_model.stats.uploaded_bytes_total += loaded_tensor.stats.uploaded_bytes;
    loaded_model.stats.chunk_count += loaded_tensor.stats.chunks;
    ++loaded_model.stats.resident_tensor_count;
    loaded_model.loaded_tensors.push_back(std::move(loaded_tensor));
  }

  const auto load_end = std::chrono::steady_clock::now();
  std::vector<std::string> resident_names;
  resident_names.reserve(loaded_model.loaded_tensors.size());
  for (const auto& tensor : loaded_model.loaded_tensors) {
    resident_names.push_back(tensor.plan.name);
  }
  loaded_model.catalog = build_tensor_catalog(loaded_model.plan, resident_names);
  loaded_model.weight_bindings = build_weight_binding_table(loaded_model);
  loaded_model.stats.load_wall_ms =
      std::chrono::duration<double, std::milli>(load_end - load_start).count();
  loaded_model.stats.h2d_gib_per_sec =
      h2d_gib_per_sec(loaded_model.stats.uploaded_bytes_total, loaded_model.stats.h2d_ms_total);

  return loaded_model;
}

}  // namespace cubulate::runtime
