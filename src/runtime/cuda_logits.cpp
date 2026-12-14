#include "cubulate/runtime/cuda_logits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "cubulate/cuda/norm.hpp"
#include "cubulate/cuda/timing.hpp"
#include "cubulate/gguf/quantization.hpp"
#include "cubulate/runtime/cuda_int8_attention.hpp"
#include "cubulate/runtime/cuda_layer_block_runner.hpp"

namespace cubulate::runtime {
namespace {

void check_cuda(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(status));
  }
}

class DeviceGuard {
 public:
  explicit DeviceGuard(int target_device) {
    check_cuda(cudaGetDevice(&previous_device_), "cudaGetDevice");
    if (previous_device_ != target_device) {
      check_cuda(cudaSetDevice(target_device), "cudaSetDevice");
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

constexpr std::string_view kDefaultOutputTensorName = "output.weight";
constexpr std::string_view kEmbeddingTensorFallbackName = "token_embd.weight";
constexpr std::string_view kOutputNormTensorName = "output_norm.weight";
constexpr float kDefaultOutputNormEpsilon = 1e-5F;

float output_norm_epsilon(const LoadedCudaModel& model) {
  if (model.model_spec.has_value()) {
    // Adapter-lowered models own their numerical semantics.  In particular,
    // do not reopen qwen35.* metadata after source-to-IR lowering.
    if (model.model_spec->rms_norm_epsilon.has_value()) {
      return *model.model_spec->rms_norm_epsilon;
    }
    return kDefaultOutputNormEpsilon;
  }
  // Qwen3.5 publishes 1e-6 for all RMSNorms. Keep the generic fallback for
  // older GGUFs that do not carry an architecture-specific epsilon key.
  constexpr std::string_view keys[] = {
      "qwen35.attention.layer_norm_rms_epsilon",
      "qwen3next.attention.layer_norm_rms_epsilon",
      "qwen3.attention.layer_norm_rms_epsilon",
  };
  for (const auto& entry : model.model_info.metadata) {
    for (const auto key : keys) {
      if (entry.key == key) {
        if (entry.value_float.has_value()) return static_cast<float>(*entry.value_float);
        if (entry.value_uint.has_value()) return static_cast<float>(*entry.value_uint);
        if (entry.value_int.has_value()) return static_cast<float>(*entry.value_int);
      }
    }
  }
  return kDefaultOutputNormEpsilon;
}

const LoadedCudaTensor* find_loaded_tensor(const LoadedCudaModel& model,
                                           const std::string& tensor_name) {
  const auto found =
      std::find_if(model.loaded_tensors.begin(), model.loaded_tensors.end(),
                   [&](const auto& tensor) { return tensor.plan.name == tensor_name; });
  return found == model.loaded_tensors.end() ? nullptr : &*found;
}

const LoadedCudaTensor* find_loaded_tensor_or_throw(const LoadedCudaModel& model,
                                                    const std::string& tensor_name,
                                                    const std::string& context) {
  const auto* found = find_loaded_tensor(model, tensor_name);
  if (found == nullptr) {
    throw std::runtime_error(context + " tensor is not CUDA resident: " + tensor_name);
  }
  if (found->buffer == nullptr) {
    throw std::runtime_error(context + " tensor has no CUDA buffer: " + tensor_name);
  }
  return found;
}

const LoadedCudaTensor* find_loaded_output_tensor_or_throw(const LoadedCudaModel& model,
                                                           const std::string& tensor_name,
                                                           const std::string& context) {
  if (const auto* found = find_loaded_tensor(model, tensor_name); found != nullptr) {
    if (found->buffer == nullptr) {
      throw std::runtime_error(context + " tensor has no CUDA buffer: " + tensor_name);
    }
    return found;
  }
  if (tensor_name == kDefaultOutputTensorName) {
    return find_loaded_tensor_or_throw(model, std::string(kEmbeddingTensorFallbackName), context);
  }
  throw std::runtime_error(context + " tensor is not CUDA resident: " + tensor_name);
}

const gguf::TensorInfo* find_model_tensor_info_or_throw(const LoadedCudaModel& model,
                                                        const std::string& tensor_name,
                                                        const std::string& context) {
  const auto found = std::find_if(model.model_info.tensors.begin(), model.model_info.tensors.end(),
                                  [&](const auto& tensor) { return tensor.name == tensor_name; });
  if (found == model.model_info.tensors.end()) {
    throw std::runtime_error(context + " could not find tensor in model metadata: " + tensor_name);
  }
  return &*found;
}

const gguf::TensorInfo* find_model_output_tensor_info_or_throw(const LoadedCudaModel& model,
                                                               const std::string& tensor_name,
                                                               const std::string& context) {
  const auto found = std::find_if(model.model_info.tensors.begin(), model.model_info.tensors.end(),
                                  [&](const auto& tensor) { return tensor.name == tensor_name; });
  if (found != model.model_info.tensors.end()) {
    return &*found;
  }
  if (tensor_name == kDefaultOutputTensorName) {
    return find_model_tensor_info_or_throw(model, std::string(kEmbeddingTensorFallbackName), context);
  }
  throw std::runtime_error(context + " tensor is not present in model metadata: " + tensor_name);
}

const LoadedCudaTensor* find_output_norm_tensor(const LoadedCudaModel& model,
                                                const LoadedCudaTensor& output_tensor) {
  if (output_tensor.plan.name != kEmbeddingTensorFallbackName) {
    return nullptr;
  }
  const auto* norm = find_loaded_tensor(model, std::string(kOutputNormTensorName));
  if (norm == nullptr || norm->buffer == nullptr || norm->plan.type_name != "F32") {
    return nullptr;
  }
  if (norm->plan.dimensions.size() != 1 || output_tensor.plan.dimensions.size() != 2 ||
      norm->plan.dimensions[0] != output_tensor.plan.dimensions[0]) {
    return nullptr;
  }
  return norm;
}

const LoadedCudaTensor* find_output_norm_tensor(const LoadedCudaModel& model,
                                                const std::string& output_tensor_name,
                                                const std::vector<std::uint64_t>& output_dimensions) {
  if (output_tensor_name != kEmbeddingTensorFallbackName || output_dimensions.size() != 2) {
    return nullptr;
  }
  const auto* norm = find_loaded_tensor(model, std::string(kOutputNormTensorName));
  if (norm == nullptr || norm->buffer == nullptr || norm->plan.type_name != "F32" ||
      norm->plan.dimensions.size() != 1 ||
      norm->plan.dimensions[0] != output_dimensions[0]) {
    return nullptr;
  }
  return norm;
}

std::uint32_t kquant_type_from_name(const std::string& type_name, const std::string& context) {
  if (type_name == "Q4_K") {
    return 12;
  }
  if (type_name == "Q5_K") {
    return 13;
  }
  if (type_name == "Q6_K") {
    return 14;
  }
  throw std::runtime_error(context + " requires Q4_K, Q5_K, or Q6_K tensors");
}

bool is_f32_type(const std::string& type_name) { return type_name == "F32"; }

std::optional<std::uint32_t> ggml_type_from_name(const std::string& type_name) {
  constexpr std::uint32_t kKnownTypes[] = {
      0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 30,
  };
  for (const auto ggml_type : kKnownTypes) {
    const auto layout = cubulate::gguf::ggml_type_layout(ggml_type);
    if (layout.has_value() && layout->name == type_name) {
      return ggml_type;
    }
  }
  return std::nullopt;
}

bool resolve_int8_rowwise_runtime_supported_type(const std::string& type_name,
                                                 std::uint32_t& ggml_type) {
  const auto resolved = ggml_type_from_name(type_name);
  if (!resolved.has_value()) {
    return false;
  }
  const auto layout = cubulate::gguf::ggml_type_layout(*resolved);
  if (!layout.has_value() || !layout->dequantize_supported) {
    return false;
  }
  ggml_type = *resolved;
  return true;
}

std::uint64_t buffer_size_u64(const cubulate::cuda::DeviceBuffer& buffer) {
  return static_cast<std::uint64_t>(buffer.size_bytes());
}

std::string resolve_model_path_or_throw(const LoadedCudaModel& model, const std::string& context) {
  if (!model.plan.path.empty()) {
    return model.plan.path;
  }
  if (!model.options.model_path.empty()) {
    return model.options.model_path;
  }
  throw std::runtime_error(context + " requires a non-empty model path");
}

bool model_path_available(const LoadedCudaModel& model) {
  return !model.plan.path.empty() || !model.options.model_path.empty();
}

void copy_device_to_device_prefix(const cubulate::cuda::DeviceBuffer& source,
                                  cubulate::cuda::DeviceBuffer& destination, std::size_t bytes,
                                  const std::string& context) {
  if (source.device_index() < 0 || destination.device_index() < 0) {
    throw std::runtime_error(context + " requires device buffers");
  }
  if (source.device_index() != destination.device_index()) {
    throw std::runtime_error(context + " source/destination device mismatch");
  }
  if (source.size_bytes() < bytes || destination.size_bytes() < bytes) {
    throw std::runtime_error(context + " copy exceeds buffer size");
  }

  DeviceGuard guard(source.device_index());
  if (cubulate::cuda::kernel_timing_enabled()) {
    check_cuda(cudaMemcpy(destination.data(), source.data(), bytes, cudaMemcpyDeviceToDevice),
               context.c_str());
  } else {
    check_cuda(cudaMemcpyAsync(destination.data(), source.data(), bytes, cudaMemcpyDeviceToDevice,
                               cudaStreamPerThread),
               context.c_str());
  }
}

}  // namespace

CudaEmbeddingHiddenResult compute_cuda_embedding_hidden(const LoadedCudaModel& model,
                                                        const CudaEmbeddingHiddenOptions& options) {
  if (options.embedding_tensor_name.empty()) {
    throw std::runtime_error("CUDA embedding hidden requires a non-empty embedding tensor name");
  }

  const auto* embedding =
      find_loaded_tensor_or_throw(model, options.embedding_tensor_name, "CUDA embedding hidden");
  if (embedding->plan.dimensions.size() != 2) {
    throw std::runtime_error("CUDA embedding hidden requires a rank-2 tensor");
  }

  const auto hidden_size = embedding->plan.dimensions[0];
  const auto vocab_size = embedding->plan.dimensions[1];
  if (hidden_size == 0 || vocab_size == 0) {
    throw std::runtime_error("CUDA embedding hidden tensor dimensions must be greater than zero");
  }
  if (options.token_id >= vocab_size) {
    throw std::runtime_error("CUDA embedding hidden token_id is outside embedding rows");
  }

  CudaEmbeddingHiddenResult result;
  result.device_index = embedding->buffer->device_index();
  result.embedding_tensor_name = embedding->plan.name;
  result.embedding_type_name = embedding->plan.type_name;
  result.embedding_ggml_type =
      is_f32_type(embedding->plan.type_name)
          ? 0
          : kquant_type_from_name(embedding->plan.type_name, "CUDA embedding hidden embedding");
  result.embedding_dimensions = embedding->plan.dimensions;
  result.embedding_resident_buffer_bytes = buffer_size_u64(*embedding->buffer);
  result.token_id = options.token_id;
  result.hidden_size = hidden_size;
  result.vocab_size = vocab_size;
  if (is_f32_type(embedding->plan.type_name)) {
    result.hidden = cubulate::cuda::f32_extract_row_f32_device(
        *embedding->buffer, embedding->plan.dimensions, options.token_id);
  } else {
    const auto embedding_type =
        kquant_type_from_name(embedding->plan.type_name, "CUDA embedding hidden embedding");
    result.hidden = cubulate::cuda::kquant_extract_row_f32_device(
        *embedding->buffer, embedding_type, embedding->plan.dimensions, options.token_id);
  }
  return result;
}

CudaEmbeddingHiddenResult compute_cuda_embedding_hidden_int8(
    const LoadedCudaModel& model, const CudaEmbeddingHiddenOptions& options,
    CudaLayerBlockRunner& runner,
    std::unique_ptr<cubulate::cuda::DeviceBuffer>* reuse_output) {
  if (options.embedding_tensor_name.empty()) {
    throw std::runtime_error("CUDA INT8 embedding hidden requires a non-empty embedding tensor name");
  }
  if (!model_path_available(model)) {
    throw std::runtime_error("CUDA INT8 embedding hidden requires a model path");
  }

  const auto* embedding = find_model_tensor_info_or_throw(
      model, options.embedding_tensor_name, "CUDA INT8 embedding hidden");
  if (embedding->dimensions.size() != 2 || embedding->dimensions[0] == 0 ||
      embedding->dimensions[1] == 0) {
    throw std::runtime_error("CUDA INT8 embedding hidden requires a non-empty rank-2 tensor");
  }
  const auto hidden_size = embedding->dimensions[0];
  const auto vocab_size = embedding->dimensions[1];
  if (options.token_id >= vocab_size) {
    throw std::runtime_error("CUDA INT8 embedding hidden token_id is outside embedding rows");
  }

  const auto embedding_type_name = cubulate::gguf::ggml_type_name(embedding->ggml_type);
  const auto resolved_embedding_type = ggml_type_from_name(embedding_type_name);
  if (!resolved_embedding_type.has_value()) {
    throw std::runtime_error("CUDA INT8 embedding hidden requires a rowwise-supported source type");
  }
  auto embedding_ggml_type = *resolved_embedding_type;
  const bool embedding_source_supported =
      resolve_int8_rowwise_runtime_supported_type(embedding_type_name, embedding_ggml_type);
  if (!embedding_source_supported && model.options.int8_repack_cache_path.empty()) {
    throw std::runtime_error("CUDA INT8 embedding hidden requires a cache-backed rowwise source "
                             "for this GGML type");
  }

  CudaInt8AttentionOutputOptions int8_options;
  int8_options.model_path = resolve_model_path_or_throw(model, "CUDA INT8 embedding hidden");
  int8_options.device_index = model.options.device_index;
  int8_options.layer_index = 0;
  int8_options.attention_q_size = hidden_size;
  int8_options.output_tensor_name = embedding->name;
  int8_options.int8_repack_cache_path = model.options.int8_repack_cache_path;
  int8_options.int8_repack_cache_required = model.options.int8_repack_cache_required;
  int8_options.int8_weight_bits = model.options.int8_weight_bits;
  int8_options.w6_precision_policy = model.options.w6_precision_policy;
  auto& executor = runner.int8_attention_output_executor(int8_options);
  const auto& weight = executor.output_weight_state();
  if (weight.tensor_name != embedding->name || weight.rows != vocab_size || weight.cols != hidden_size ||
      weight.effective_weight_bits != 8 ||
      weight.execution_format != "ExecW8A8RowwiseSymmetric" || weight.weight_values == nullptr ||
      weight.row_scales == nullptr) {
    throw std::runtime_error("CUDA INT8 embedding hidden has an incompatible execution weight");
  }

  cubulate::cuda::CudaInt8RowwiseRowExtractResult extracted;
  if (reuse_output != nullptr) {
    const auto output_bytes = static_cast<std::size_t>(weight.cols) * sizeof(float);
    if (*reuse_output == nullptr || (*reuse_output)->device_index() != model.options.device_index ||
        (*reuse_output)->size_bytes() < output_bytes) {
      *reuse_output = std::make_unique<cubulate::cuda::DeviceBuffer>(
          output_bytes, model.options.device_index);
    }
    extracted = cubulate::cuda::int8_rowwise_extract_row_f32_device_into(
        *weight.weight_values, *weight.row_scales, weight.rows, weight.cols, options.token_id,
        **reuse_output);
  } else {
    extracted = cubulate::cuda::int8_rowwise_extract_row_f32_device(
        *weight.weight_values, *weight.row_scales, weight.rows, weight.cols, options.token_id);
  }
  cubulate::cuda::CudaKQuantRowExtractResult hidden;
  hidden.device_index = extracted.device_index;
  hidden.ggml_type = embedding_ggml_type;
  hidden.cols = extracted.cols;
  hidden.rows = extracted.rows;
  hidden.row_index = extracted.row_index;
  hidden.element_count = extracted.element_count;
  hidden.encoded_bytes = weight.required_encoded_bytes;
  hidden.output_count = extracted.output_count;
  hidden.output_bytes = extracted.output_bytes;
  hidden.kernel_elapsed_ms = extracted.kernel_elapsed_ms;
  if (reuse_output != nullptr) {
    hidden.output = std::move(*reuse_output);
  } else {
    hidden.output = std::move(extracted.output);
  }

  CudaEmbeddingHiddenResult result;
  result.device_index = hidden.device_index;
  result.embedding_tensor_name = embedding->name;
  result.embedding_type_name = embedding_type_name;
  result.embedding_ggml_type = embedding_ggml_type;
  result.embedding_dimensions = embedding->dimensions;
  result.embedding_resident_buffer_bytes =
      static_cast<std::uint64_t>(weight.weight_value_bytes + weight.row_scale_bytes);
  result.token_id = options.token_id;
  result.hidden_size = hidden_size;
  result.vocab_size = vocab_size;
  result.hidden = std::move(hidden);
  return result;
}

CudaHiddenLogitsResult compute_cuda_hidden_logits(const LoadedCudaModel& model,
                                                  const CudaHiddenLogitsOptions& options,
                                                  const cubulate::cuda::DeviceBuffer& hidden) {
  if (options.output_tensor_name.empty()) {
    throw std::runtime_error("CUDA hidden logits requires a non-empty output tensor name");
  }
  if (options.logits_limit == 0) {
    throw std::runtime_error("CUDA hidden logits logits_limit must be greater than zero");
  }
  if (hidden.device_index() < 0) {
    throw std::runtime_error("CUDA hidden logits input buffer has no device");
  }

  const auto* output =
      find_loaded_output_tensor_or_throw(model, options.output_tensor_name, "CUDA hidden logits");
  if (output->plan.dimensions.size() != 2) {
    throw std::runtime_error("CUDA hidden logits requires a rank-2 tensor");
  }

  const auto output_cols = output->plan.dimensions[0];
  const auto output_rows = output->plan.dimensions[1];
  if (output_cols == 0 || output_rows == 0) {
    throw std::runtime_error("CUDA hidden logits tensor dimensions must be greater than zero");
  }
  const auto hidden_bytes = static_cast<std::uint64_t>(hidden.size_bytes());
  const auto required_hidden_bytes = output_cols * static_cast<std::uint64_t>(sizeof(float));
  if (hidden_bytes < required_hidden_bytes) {
    throw std::runtime_error("CUDA hidden logits input buffer is smaller than output cols");
  }
  if (hidden.device_index() != output->buffer->device_index()) {
    throw std::runtime_error("CUDA hidden logits tensors must be on the same device");
  }

  const cubulate::cuda::DeviceBuffer* logits_input = &hidden;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> normalized_hidden;
  if (!options.skip_output_norm) {
  if (const auto* output_norm = find_output_norm_tensor(model, *output); output_norm != nullptr) {
    if (hidden.device_index() != output_norm->buffer->device_index()) {
      throw std::runtime_error("CUDA hidden logits output norm tensor is on the wrong device");
    }
    normalized_hidden = std::make_unique<cubulate::cuda::DeviceBuffer>(
        static_cast<std::size_t>(required_hidden_bytes), hidden.device_index());
    (void)cubulate::cuda::rms_norm_f32_device_into(hidden, *output_norm->buffer, *normalized_hidden,
                                               output_cols, output_norm_epsilon(model));
    logits_input = normalized_hidden.get();
  }
  }

  CudaHiddenLogitsResult result;
  result.device_index = hidden.device_index();
  result.output_tensor_name = output->plan.name;
  result.output_type_name = output->plan.type_name;
  result.output_ggml_type =
      is_f32_type(output->plan.type_name)
          ? 0
          : kquant_type_from_name(output->plan.type_name, "CUDA hidden logits output");
  result.output_dimensions = output->plan.dimensions;
  result.output_resident_buffer_bytes = buffer_size_u64(*output->buffer);
  result.hidden_size = output_cols;
  result.vocab_size = output_rows;
  result.logits_rows = output_rows;
  if (is_f32_type(output->plan.type_name)) {
    result.logits = cubulate::cuda::f32_matvec_f32_device(*output->buffer, output->plan.dimensions,
                                                      *logits_input, options.logits_limit);
  } else {
    const auto output_type =
        kquant_type_from_name(output->plan.type_name, "CUDA hidden logits output");
    result.logits = cubulate::cuda::kquant_matvec_f32_device(
        *output->buffer, output_type, output->plan.dimensions, *logits_input, options.logits_limit);
  }
  return result;
}

CudaHiddenLogitsResult compute_cuda_hidden_logits_int8_output(
    const LoadedCudaModel& model, const CudaHiddenLogitsOptions& options,
    const cubulate::cuda::DeviceBuffer& hidden, CudaLayerBlockRunner* runner) {
  if (options.output_tensor_name.empty()) {
    throw std::runtime_error("CUDA INT8 hidden logits requires a non-empty output tensor name");
  }
  if (options.logits_limit == 0) {
    throw std::runtime_error("CUDA INT8 hidden logits logits_limit must be greater than zero");
  }
  if (hidden.device_index() < 0) {
    throw std::runtime_error("CUDA INT8 hidden logits input buffer has no device");
  }

  std::string output_tensor_name;
  std::string output_type_name;
  std::vector<std::uint64_t> output_dimensions;
  std::uint32_t output_ggml_type = 0;
  if (!model.model_info.tensors.empty()) {
    const auto* output = find_model_output_tensor_info_or_throw(
        model, options.output_tensor_name, "CUDA INT8 hidden logits");
    output_tensor_name = output->name;
    output_type_name = cubulate::gguf::ggml_type_name(output->ggml_type);
    output_dimensions = output->dimensions;
    output_ggml_type = output->ggml_type;
  } else {
    // Unit fixtures can provide resident tensors plus a model path without
    // retaining full GGUF metadata. Derive the execution descriptor from the
    // existing raw tensor so their established INT8 path remains available.
    const auto* output = find_loaded_output_tensor_or_throw(
        model, options.output_tensor_name, "CUDA INT8 hidden logits");
    output_tensor_name = output->plan.name;
    output_type_name = output->plan.type_name;
    output_dimensions = output->plan.dimensions;
    if (!is_f32_type(output_type_name)) {
      const auto resolved_type = ggml_type_from_name(output_type_name);
      if (!resolved_type.has_value()) {
        return compute_cuda_hidden_logits(model, options, hidden);
      }
      output_ggml_type = *resolved_type;
    }
  }
  if (output_dimensions.size() != 2) {
    throw std::runtime_error("CUDA INT8 hidden logits requires a rank-2 tensor");
  }
  const bool output_source_supported =
      resolve_int8_rowwise_runtime_supported_type(output_type_name, output_ggml_type);
  if (!output_source_supported && model.options.int8_repack_cache_path.empty()) {
    return compute_cuda_hidden_logits(model, options, hidden);
  }
  if (!model_path_available(model)) {
    return compute_cuda_hidden_logits(model, options, hidden);
  }

  const auto output_cols = output_dimensions[0];
  const auto output_rows = output_dimensions[1];
  if (output_cols == 0 || output_rows == 0) {
    throw std::runtime_error("CUDA INT8 hidden logits tensor dimensions must be greater than zero");
  }
  const auto hidden_bytes = static_cast<std::uint64_t>(hidden.size_bytes());
  const auto required_hidden_bytes = output_cols * static_cast<std::uint64_t>(sizeof(float));
  if (hidden_bytes < required_hidden_bytes) {
    throw std::runtime_error("CUDA INT8 hidden logits input buffer is smaller than output cols");
  }
  if (hidden.device_index() != model.options.device_index) {
    throw std::runtime_error("CUDA INT8 hidden logits input is on the wrong device");
  }

  const auto* output_norm =
      find_output_norm_tensor(model, output_tensor_name, output_dimensions);
  const auto use_fused_output_norm = !options.skip_output_norm && options.fuse_input_rmsnorm_int8 && output_norm != nullptr &&
                                     !cubulate::cuda::kernel_timing_enabled();
  const cubulate::cuda::DeviceBuffer* logits_input = &hidden;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> normalized_hidden;
  if (!options.skip_output_norm && output_norm != nullptr && !use_fused_output_norm) {
    if (hidden.device_index() != output_norm->buffer->device_index()) {
      throw std::runtime_error("CUDA INT8 hidden logits output norm tensor is on the wrong device");
    }
    normalized_hidden = std::make_unique<cubulate::cuda::DeviceBuffer>(
        static_cast<std::size_t>(required_hidden_bytes), hidden.device_index());
    (void)cubulate::cuda::rms_norm_f32_device_into(hidden, *output_norm->buffer, *normalized_hidden,
                                               output_cols, output_norm_epsilon(model));
    logits_input = normalized_hidden.get();
  }

  CudaInt8AttentionOutputOptions int8_options;
  int8_options.model_path = resolve_model_path_or_throw(model, "CUDA INT8 hidden logits");
  int8_options.device_index = hidden.device_index();
  int8_options.layer_index = 0;
  int8_options.attention_q_size = output_cols;
  int8_options.output_tensor_name = output_tensor_name;
  int8_options.int8_repack_cache_path = model.options.int8_repack_cache_path;
  int8_options.int8_repack_cache_required = model.options.int8_repack_cache_required;
  int8_options.int8_weight_bits = model.options.int8_weight_bits;
  int8_options.w6_precision_policy = model.options.w6_precision_policy;

  std::unique_ptr<CudaInt8AttentionOutputExecutor> local_executor;
  CudaInt8AttentionOutputExecutor* executor = nullptr;
  if (runner != nullptr) {
    executor = &runner->int8_attention_output_executor(int8_options);
  } else {
    local_executor = std::make_unique<CudaInt8AttentionOutputExecutor>(int8_options);
    executor = local_executor.get();
  }
  const auto execution = use_fused_output_norm
                             ? executor->run_fused_rmsnorm_quantized(hidden, *output_norm->buffer,
                                                                     output_norm_epsilon(model))
                             : executor->run(*logits_input);

  const auto output_count = std::min(options.logits_limit, static_cast<std::size_t>(output_rows));
  const auto output_bytes = output_count * sizeof(float);

  CudaHiddenLogitsResult result;
  result.device_index = hidden.device_index();
  result.output_tensor_name = output_tensor_name;
  result.output_type_name = output_type_name;
  result.output_ggml_type = output_ggml_type;
  result.output_dimensions = output_dimensions;
  result.output_resident_buffer_bytes =
      execution.output_projection.weight_value_bytes + execution.output_projection.row_scale_bytes;
  result.output_weight_source = execution.source;
  result.output_weight_int8_runtime_ready = true;
  result.output_weight_int8_repack_cache_used = execution.int8_repack_cache_used;
  result.output_weight_int8_repack_cache_path = execution.int8_repack_cache_path;
  result.output_weight_execution_format = execution.execution_format;
  result.output_weight_input_rmsnorm_int8_fused = execution.input_rmsnorm_int8_fused;
  result.hidden_size = output_cols;
  result.vocab_size = output_rows;
  result.logits_rows = output_rows;
  result.logits.device_index = execution.device_index;
  result.logits.ggml_type = result.output_ggml_type;
  result.logits.cols = execution.output_projection.cols;
  result.logits.rows = execution.output_projection.rows;
  result.logits.element_count = execution.output_projection.element_count;
  result.logits.output_count = output_count;
  result.logits.encoded_bytes =
      execution.output_projection.weight_value_bytes + execution.output_projection.row_scale_bytes;
  result.logits.input_bytes = execution.output_projection.input_bytes;
  result.logits.output_bytes = output_bytes;
  result.logits.kernel_elapsed_ms = execution.output_projection.kernel_elapsed_ms;
  if (options.borrow_executor_output && runner != nullptr) {
    result.borrowed_logits_output = &executor->output_buffer();
  } else {
    result.logits.output =
        std::make_unique<cubulate::cuda::DeviceBuffer>(output_bytes, hidden.device_index());
    copy_device_to_device_prefix(executor->output_buffer(), *result.logits.output, output_bytes,
                                 "CUDA INT8 hidden logits output copy");
  }
  return result;
}

namespace {

const cubulate::cuda::DeviceBuffer* resolve_output_norm_buffer(
    const LoadedCudaModel& model, const std::string& output_tensor_name,
    std::uint64_t hidden_size) {
  // Qwen3.5 ties the output projection to token_embd.weight while retaining
  // output_norm.weight as a separate F32 vector.  The projection can be
  // cache-backed and therefore absent from loaded_tensors, so resolve the
  // norm independently instead of requiring the output matrix to be resident.
  if (output_tensor_name != kDefaultOutputTensorName &&
      output_tensor_name != kEmbeddingTensorFallbackName) {
    return nullptr;
  }
  const auto* norm = find_loaded_tensor(model, std::string(kOutputNormTensorName));
  if (norm == nullptr || norm->buffer == nullptr || norm->plan.type_name != "F32" ||
      norm->plan.dimensions.size() != 1 || norm->plan.dimensions[0] != hidden_size) {
    return nullptr;
  }
  return norm->buffer.get();
}

void validate_output_norm_destination(const cubulate::cuda::DeviceBuffer& hidden,
                                      const cubulate::cuda::DeviceBuffer& output,
                                      std::uint64_t elements, const char* context) {
  const auto bytes = elements * sizeof(float);
  if (hidden.device_index() < 0 || output.device_index() != hidden.device_index()) {
    throw std::runtime_error(std::string(context) + " requires matching CUDA devices");
  }
  if (hidden.size_bytes() < bytes || output.size_bytes() < bytes) {
    throw std::runtime_error(std::string(context) + " buffer is smaller than requested hidden");
  }
}

}  // namespace

void normalize_cuda_output_hidden(const LoadedCudaModel& model,
                                  const std::string& output_tensor_name,
                                  const cubulate::cuda::DeviceBuffer& hidden,
                                  cubulate::cuda::DeviceBuffer& normalized_hidden) {
  // The target hidden is always F32 in the CUDA session.  Derive its width
  // from the destination so this helper remains usable with tied-output
  // fixtures that omit complete GGUF metadata.
  const auto hidden_size = normalized_hidden.size_bytes() / sizeof(float);
  validate_output_norm_destination(hidden, normalized_hidden, hidden_size,
                                   "CUDA output hidden normalization");
  if (const auto* norm = resolve_output_norm_buffer(model, output_tensor_name, hidden_size);
      norm != nullptr) {
    (void)cubulate::cuda::rms_norm_f32_device_into(hidden, *norm, normalized_hidden, hidden_size,
                                               output_norm_epsilon(model));
    return;
  }
  if (hidden.data() != normalized_hidden.data()) {
    cudaMemcpyAsync(normalized_hidden.data(), hidden.data(), hidden_size * sizeof(float),
                    cudaMemcpyDeviceToDevice, cudaStreamPerThread);
  }
}

void normalize_cuda_output_hidden_batched(
    const LoadedCudaModel& model, const std::string& output_tensor_name,
    const cubulate::cuda::DeviceBuffer& hidden, std::uint64_t batch,
    cubulate::cuda::DeviceBuffer& normalized_hidden) {
  if (batch == 0) return;
  const auto bytes = normalized_hidden.size_bytes();
  if (bytes % (batch * sizeof(float)) != 0) {
    throw std::runtime_error("CUDA batched output hidden destination has invalid geometry");
  }
  const auto hidden_size = bytes / (batch * sizeof(float));
  validate_output_norm_destination(hidden, normalized_hidden, batch * hidden_size,
                                   "CUDA batched output hidden normalization");
  if (const auto* norm = resolve_output_norm_buffer(model, output_tensor_name, hidden_size);
      norm != nullptr) {
    (void)cubulate::cuda::rms_norm_f32_batched_device_into(
        hidden, *norm, normalized_hidden, batch, hidden_size, output_norm_epsilon(model));
    return;
  }
  if (hidden.data() != normalized_hidden.data()) {
    cudaMemcpyAsync(normalized_hidden.data(), hidden.data(), bytes, cudaMemcpyDeviceToDevice,
                    cudaStreamPerThread);
  }
}

CudaEmbeddingLogitsResult compute_cuda_embedding_logits(const LoadedCudaModel& model,
                                                        const CudaEmbeddingLogitsOptions& options) {
  CudaEmbeddingHiddenOptions hidden_options;
  hidden_options.embedding_tensor_name = options.embedding_tensor_name;
  hidden_options.token_id = options.token_id;
  auto hidden = compute_cuda_embedding_hidden(model, hidden_options);

  CudaHiddenLogitsOptions logits_options;
  logits_options.output_tensor_name = options.output_tensor_name;
  logits_options.logits_limit = options.logits_limit;
  auto logits = compute_cuda_hidden_logits(model, logits_options, *hidden.hidden.output);
  if (logits.hidden_size != hidden.hidden_size) {
    throw std::runtime_error("CUDA embedding logits output cols must match embedding hidden size");
  }

  CudaEmbeddingLogitsResult result;
  result.device_index = hidden.device_index;
  result.embedding_tensor_name = hidden.embedding_tensor_name;
  result.embedding_type_name = hidden.embedding_type_name;
  result.embedding_ggml_type = hidden.embedding_ggml_type;
  result.embedding_dimensions = hidden.embedding_dimensions;
  result.embedding_resident_buffer_bytes = hidden.embedding_resident_buffer_bytes;
  result.output_tensor_name = logits.output_tensor_name;
  result.output_type_name = logits.output_type_name;
  result.output_ggml_type = logits.output_ggml_type;
  result.output_dimensions = logits.output_dimensions;
  result.output_resident_buffer_bytes = logits.output_resident_buffer_bytes;
  result.token_id = options.token_id;
  result.hidden_size = hidden.hidden_size;
  result.vocab_size = hidden.vocab_size;
  result.logits_rows = logits.logits_rows;
  result.logits = std::move(logits.logits);
  result.hidden = std::move(hidden.hidden);
  return result;
}

CudaSessionLogitsResult compute_cuda_session_logits(const PreparedCudaSession& session,
                                                    const CudaSessionLogitsOptions& options) {
  if (session.encoded_prompt.token_ids.empty()) {
    throw std::runtime_error("CUDA session logits requires at least one encoded prompt token");
  }
  if (options.prompt_token_index >= session.encoded_prompt.token_ids.size()) {
    throw std::runtime_error("CUDA session logits prompt_token_index is out of range");
  }

  const auto prompt_token_id = session.encoded_prompt.token_ids[options.prompt_token_index];
  if (prompt_token_id < 0) {
    throw std::runtime_error("CUDA session logits prompt token id must be non-negative");
  }
  const auto token_id_u64 = static_cast<std::uint64_t>(prompt_token_id);

  auto logits_options = options.logits_options;
  logits_options.token_id = token_id_u64;

  CudaSessionLogitsResult result;
  result.prompt_token_index = options.prompt_token_index;
  result.prompt_token_id = prompt_token_id;
  result.logits = compute_cuda_embedding_logits(session.model, logits_options);
  return result;
}

}  // namespace cubulate::runtime
