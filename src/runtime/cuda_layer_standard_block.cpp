#include "cubulate/runtime/cuda_layer_standard_block.hpp"

#include <limits>
#include <stdexcept>
#include <string>

namespace cubulate::runtime {
namespace {

std::uint64_t checked_multiply_u64(std::uint64_t left, std::uint64_t right,
                                   const char* context) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::runtime_error(std::string(context) + " overflow");
  }
  return left * right;
}

std::size_t to_size(std::uint64_t value, const char* context) {
  if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error(std::string(context) + " is too large for this platform");
  }
  return static_cast<std::size_t>(value);
}

void validate_f32_vector_buffer(const cubulate::cuda::DeviceBuffer& buffer, int device_index,
                                std::uint64_t required_bytes, const char* context) {
  if (buffer.device_index() != device_index) {
    throw std::runtime_error(std::string(context) + " buffer is on the wrong device");
  }
  if (buffer.size_bytes() < to_size(required_bytes, context)) {
    throw std::runtime_error(std::string(context) + " buffer is too small");
  }
}

}  // namespace

CudaLayerStandardBlockResult compute_cuda_layer_standard_block(
    const LoadedCudaModel& model, AllocatedCudaKvCache& cache,
    const CudaLayerStandardBlockOptions& options,
    const cubulate::cuda::DeviceBuffer& residual_input, cubulate::cuda::DeviceBuffer& residual_output,
    CudaLayerBlockRunner* runner) {
  if (options.epsilon <= 0.0F) {
    throw std::runtime_error("CUDA layer standard block epsilon must be greater than zero");
  }
  if (model.options.device_index < 0) {
    throw std::runtime_error("CUDA layer standard block requires a non-negative device index");
  }
  if (cache.options.device_index != model.options.device_index) {
    throw std::runtime_error("CUDA layer standard block KV cache is on the wrong device");
  }

  CudaLayerAttentionBlockOptions attention_options;
  attention_options.layer_index = options.layer_index;
  attention_options.token_index = options.token_index;
  attention_options.norm_tensor_name = options.attention_norm_tensor_name;
  attention_options.epsilon = options.epsilon;
  attention_options.score_scale = options.score_scale;

  const auto plan = build_layer_execution_plan(model.weight_bindings, options.layer_index);
  const auto contract = build_layer_shape_contract(plan);
  if (!plan.ready || !contract.layer_shape_contract_ready || !contract.hidden_size_ready ||
      contract.hidden_size == 0 || !contract.has_norm || !contract.norm_shape_ready ||
      !contract.has_attention || !contract.attention_shape_ready || !contract.has_ffn ||
      !contract.ffn_shape_ready) {
    throw std::runtime_error(
        "CUDA layer standard block requires ready norm, attention, and FFN shape contracts");
  }

  const auto hidden_bytes =
      checked_multiply_u64(contract.hidden_size, sizeof(float),
                           "CUDA layer standard block hidden bytes");
  validate_f32_vector_buffer(residual_input, model.options.device_index, hidden_bytes,
                             "CUDA layer standard block residual input");
  validate_f32_vector_buffer(residual_output, model.options.device_index, hidden_bytes,
                             "CUDA layer standard block residual output");

  auto attention_residual =
      std::make_unique<cubulate::cuda::DeviceBuffer>(to_size(hidden_bytes, "hidden bytes"),
                                                 model.options.device_index);
  auto attention = compute_cuda_layer_attention_block(model, cache, attention_options,
                                                      residual_input, *attention_residual, runner);

  CudaLayerFfnBlockOptions ffn_options;
  ffn_options.layer_index = options.layer_index;
  ffn_options.norm_tensor_name = options.ffn_norm_tensor_name;
  ffn_options.epsilon = options.epsilon;
  auto ffn =
      compute_cuda_layer_ffn_block(model, ffn_options, *attention_residual, residual_output,
                                   runner);

  CudaLayerStandardBlockResult result;
  result.device_index = model.options.device_index;
  result.layer_index = options.layer_index;
  result.token_index = options.token_index;
  result.hidden_size = contract.hidden_size;
  result.attention_q_size = attention.attention_q_size;
  result.attention_kv_size = attention.attention_kv_size;
  result.ffn_intermediate_size = ffn.ffn_intermediate_size;
  result.context_length = attention.context_length;
  result.visible_context_length = attention.visible_context_length;
  result.head_count = attention.head_count;
  result.kv_head_count = attention.kv_head_count;
  result.head_dim = attention.head_dim;
  result.attention = std::move(attention);
  result.ffn = std::move(ffn);
  result.attention_residual = std::move(attention_residual);
  return result;
}

}  // namespace cubulate::runtime
