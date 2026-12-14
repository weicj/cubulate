#include "cubulate/runtime/cuda_session_layer_block.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "cubulate/cuda/timing.hpp"

namespace cubulate::runtime {
namespace {

std::uint64_t checked_add_u64(std::uint64_t left, std::uint64_t right,
                              const char* context) {
  if (right > std::numeric_limits<std::uint64_t>::max() - left) {
    throw std::runtime_error(std::string(context) + " overflow");
  }
  return left + right;
}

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

LayerWorkspaceBuffer& find_workspace_buffer_or_throw(LayerWorkspace& workspace,
                                                     const std::string& buffer_name,
                                                     const char* context) {
  for (auto& buffer : workspace.buffers) {
    if (buffer.name == buffer_name) {
      if (buffer.buffer == nullptr) {
        throw std::runtime_error(std::string(context) +
                                 " workspace buffer has no CUDA allocation: " + buffer_name);
      }
      return buffer;
    }
  }
  throw std::runtime_error(std::string(context) + " could not find workspace buffer: " +
                           buffer_name);
}

std::string session_model_path_or_throw(const PreparedCudaSession& session, const char* context) {
  if (!session.options.model_path.empty()) {
    return session.options.model_path;
  }
  if (!session.model.plan.path.empty()) {
    return session.model.plan.path;
  }
  throw std::runtime_error(std::string(context) + " requires a non-empty model path");
}

LayerExecutionPlan build_session_layer_execution_plan(const PreparedCudaSession& session,
                                                       std::uint64_t layer_index) {
  if (session.model.model_spec.has_value()) {
    return build_layer_execution_plan(session.model.weight_bindings, *session.model.model_spec,
                                      layer_index);
  }
  return build_layer_execution_plan(session.model.weight_bindings, layer_index);
}

void validate_ready_shortconv_ffn_contract(PreparedCudaSession& session, std::uint64_t layer_index,
                                           const char* context) {
  auto preview_plan = build_session_layer_execution_plan(session, layer_index);
  auto preview_contract = build_layer_shape_contract(preview_plan);
  if (!preview_contract.has_shortconv || !preview_contract.shortconv_shape_ready ||
      !preview_contract.has_ffn || !preview_contract.ffn_shape_ready ||
      !preview_contract.hidden_size_ready || preview_contract.hidden_size == 0) {
    throw std::runtime_error(
        std::string(context) + " requires ready shortconv and FFN contracts");
  }
}

void validate_prompt_token(const PreparedCudaSession& session, std::size_t prompt_token_index,
                           const char* context) {
  if (session.encoded_prompt.token_ids.empty()) {
    throw std::runtime_error(std::string(context) +
                             " requires at least one encoded prompt token");
  }
  if (prompt_token_index >= session.encoded_prompt.token_ids.size()) {
    throw std::runtime_error(std::string(context) + " prompt_token_index is out of range");
  }
  if (session.encoded_prompt.token_ids[prompt_token_index] < 0) {
    throw std::runtime_error(std::string(context) + " prompt token id must be non-negative");
  }
}

}  // namespace

CudaSessionFfnBlockResult compute_cuda_session_ffn_block(
    PreparedCudaSession& session, const CudaSessionFfnBlockOptions& options,
    const cubulate::cuda::DeviceBuffer& residual_input, cubulate::cuda::DeviceBuffer& residual_output) {
  if (session.encoded_prompt.token_ids.empty()) {
    throw std::runtime_error("CUDA session FFN block requires at least one encoded prompt token");
  }
  if (session.layer_block_runner == nullptr) {
    throw std::runtime_error("CUDA session FFN block requires a layer block runner");
  }

  CudaSessionFfnBlockResult result;
  auto& executor = session.layer_block_runner->ffn_block_executor(options.block_options);
  result.block = executor.run(residual_input, residual_output);
  result.executor = &executor;
  result.runner_stats = session.layer_block_runner->stats();
  return result;
}

CudaSessionShortconvResult compute_cuda_session_shortconv(
    PreparedCudaSession& session, const CudaSessionShortconvOptions& options,
    const cubulate::cuda::DeviceBuffer& hidden) {
  if (session.encoded_prompt.token_ids.empty()) {
    throw std::runtime_error("CUDA session shortconv requires at least one encoded prompt token");
  }
  if (session.layer_block_runner == nullptr) {
    throw std::runtime_error("CUDA session shortconv requires a layer block runner");
  }

  CudaSessionShortconvResult result;
  auto& executor = session.layer_block_runner->shortconv_executor(options.shortconv_options);
  result.shortconv = executor.run(hidden);
  result.executor = &executor;
  result.runner_stats = session.layer_block_runner->stats();
  return result;
}

CudaSessionTokenFfnBlockResult compute_cuda_session_token_ffn_block(
    PreparedCudaSession& session, const CudaSessionTokenFfnBlockOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output) {
  if (session.encoded_prompt.token_ids.empty()) {
    throw std::runtime_error(
        "CUDA session token FFN block requires at least one encoded prompt token");
  }
  if (options.prompt_token_index >= session.encoded_prompt.token_ids.size()) {
    throw std::runtime_error("CUDA session token FFN block prompt_token_index is out of range");
  }
  const auto prompt_token_id = session.encoded_prompt.token_ids[options.prompt_token_index];
  if (prompt_token_id < 0) {
    throw std::runtime_error("CUDA session token FFN block prompt token id must be non-negative");
  }

  CudaEmbeddingHiddenOptions hidden_options;
  hidden_options.embedding_tensor_name = options.embedding_tensor_name;
  hidden_options.token_id = static_cast<std::uint64_t>(prompt_token_id);
  auto hidden = compute_cuda_embedding_hidden(session.model, hidden_options);

  CudaSessionTokenFfnBlockResult result;
  result.prompt_token_index = options.prompt_token_index;
  result.prompt_token_id = prompt_token_id;
  result.ffn_block = compute_cuda_session_ffn_block(session, options.ffn_block_options,
                                                    *hidden.hidden.output, residual_output);
  result.hidden = std::move(hidden);
  return result;
}

CudaSessionTokenFfnLogitsResult compute_cuda_session_token_ffn_logits(
    PreparedCudaSession& session, const CudaSessionTokenFfnLogitsOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output) {
  auto preview_plan = build_session_layer_execution_plan(
      session, options.token_ffn_options.ffn_block_options.block_options.layer_index);
  auto preview_contract = build_layer_shape_contract(preview_plan);
  if (!preview_contract.has_ffn || !preview_contract.ffn_shape_ready ||
      !preview_contract.hidden_size_ready || preview_contract.hidden_size == 0) {
    throw std::runtime_error("CUDA session token FFN logits requires a ready FFN shape contract");
  }

  auto token_ffn =
      compute_cuda_session_token_ffn_block(session, options.token_ffn_options, residual_output);
  auto logits = compute_cuda_hidden_logits(session.model, options.logits_options, residual_output);
  if (logits.hidden_size != token_ffn.ffn_block.block.hidden_size) {
    throw std::runtime_error(
        "CUDA session token FFN logits output cols must match FFN block hidden size");
  }

  CudaSessionTokenFfnLogitsResult result;
  result.token_ffn = std::move(token_ffn);
  result.logits = std::move(logits);
  return result;
}

CudaSessionInt8FfnBlockResult compute_cuda_session_int8_ffn_block(
    const CudaSessionExecutionView& view, const CudaSessionInt8FfnBlockOptions& options,
    const cubulate::cuda::DeviceBuffer& residual_input, cubulate::cuda::DeviceBuffer& residual_output) {
  constexpr const char* kContext = "CUDA session INT8 FFN block";
  view.validate();
  auto& session = view.shared();
  auto& request = view.request();
  if (request.encoded_prompt.token_ids.empty()) {
    throw std::runtime_error("CUDA session INT8 FFN block requires at least one encoded prompt token");
  }

  const auto preview_plan = build_session_layer_execution_plan(session, options.layer_index);
  const auto preview_contract = build_layer_shape_contract(preview_plan);
  if (!preview_contract.has_norm || !preview_contract.norm_shape_ready ||
      !preview_contract.has_ffn || !preview_contract.ffn_shape_ready ||
      !preview_contract.hidden_size_ready || preview_contract.hidden_size == 0 ||
      preview_contract.ffn_intermediate_size == 0) {
    throw std::runtime_error(
        "CUDA session INT8 FFN block requires ready norm and FFN shape contracts");
  }

  CudaLayerRmsNormOptions norm_options;
  norm_options.layer_index = options.layer_index;
  norm_options.tensor_name =
      resolve_layer_ffn_norm_tensor_name(preview_plan, options.norm_tensor_name);
  norm_options.epsilon = options.epsilon;

  CudaInt8FfnOptions int8_options;
  int8_options.model_path = session_model_path_or_throw(session, kContext);
  int8_options.device_index = session.model.options.device_index;
  int8_options.layer_index = options.layer_index;
  int8_options.gate_tensor_name = options.gate_tensor_name;
  int8_options.up_tensor_name = options.up_tensor_name;
  int8_options.down_tensor_name = options.down_tensor_name;
  int8_options.int8_repack_cache_path = session.model.options.int8_repack_cache_path;
  int8_options.int8_repack_cache_required = session.model.options.int8_repack_cache_required;
  int8_options.int8_weight_bits = session.model.options.int8_weight_bits;
  int8_options.w6_precision_policy = session.model.options.w6_precision_policy;

  const auto hidden_bytes = to_size(
      checked_multiply_u64(preview_contract.hidden_size, sizeof(float), kContext), kContext);
  cubulate::cuda::DeviceBuffer ffn_output(hidden_bytes, session.model.options.device_index);
  std::unique_ptr<CudaInt8FfnExecutor> local_executor;
  CudaInt8FfnExecutor* executor = nullptr;
  if (session.layer_block_runner != nullptr) {
    executor = &session.layer_block_runner->int8_ffn_executor(int8_options);
  } else {
    local_executor = std::make_unique<CudaInt8FfnExecutor>(int8_options);
    executor = local_executor.get();
  }
  const auto fuse_rmsnorm_to_int8 = !cubulate::cuda::kernel_timing_enabled();
  CudaLayerRmsNormResult norm;
  CudaInt8FfnExecutionResult ffn;
  if (fuse_rmsnorm_to_int8) {
    const auto& norm_weight = resolve_cuda_layer_rmsnorm_weight(
        session.model, norm_options, preview_contract.hidden_size);
    ffn = executor->run_fused_rmsnorm_quantized(residual_input, norm_weight, options.epsilon,
                                                 ffn_output);
    norm.device_index = session.model.options.device_index;
    norm.layer_index = options.layer_index;
    norm.hidden_size = preview_contract.hidden_size;
    norm.f32_output_materialized = false;
    norm.fused_int8_activation = true;
    norm.plan = preview_plan;
    norm.contract = preview_contract;
    norm.tensor.tensor_name = norm_options.tensor_name;
    norm.norm.device_index = session.model.options.device_index;
    norm.norm.width = preview_contract.hidden_size;
    norm.norm.epsilon = options.epsilon;
    norm.norm.input_bytes = hidden_bytes;
    norm.norm.weight_bytes = hidden_bytes;
  } else {
    norm = compute_cuda_layer_rmsnorm(session.model, norm_options, residual_input);
    auto& norm_output =
        find_workspace_buffer_or_throw(norm.workspace, "norm_output", kContext);
    ffn = executor->run(*norm_output.buffer, ffn_output);
  }
  if (ffn.hidden_size != preview_contract.hidden_size ||
      ffn.ffn_intermediate_size != preview_contract.ffn_intermediate_size) {
    throw std::runtime_error(
        "CUDA session INT8 FFN block runtime shape does not match layer shape contract");
  }

  CudaLayerResidualAddOptions residual_options;
  residual_options.layer_index = options.layer_index;
  auto residual = compute_cuda_layer_residual_add(session.model, residual_options, residual_input,
                                                  ffn_output, residual_output);
  if (residual.hidden_size != ffn.hidden_size || residual.hidden_size != norm.hidden_size) {
    throw std::runtime_error(
        "CUDA session INT8 FFN block hidden sizes must match across norm, FFN, and residual");
  }

  CudaSessionInt8FfnBlockResult result;
  result.device_index = ffn.device_index;
  result.layer_index = options.layer_index;
  result.hidden_size = ffn.hidden_size;
  result.ffn_intermediate_size = ffn.ffn_intermediate_size;
  result.norm = std::move(norm);
  result.ffn = std::move(ffn);
  result.residual = std::move(residual);
  return result;
}

CudaSessionInt8FfnBlockResult compute_cuda_session_int8_ffn_block(
    PreparedCudaSession& session, const CudaSessionInt8FfnBlockOptions& options,
    const cubulate::cuda::DeviceBuffer& residual_input, cubulate::cuda::DeviceBuffer& residual_output) {
  return compute_cuda_session_int8_ffn_block(
      make_cuda_session_execution_view(session, session.request_context()), options,
      residual_input, residual_output);
}

CudaLayerAttentionBlockResult compute_cuda_session_attention_block_int8_qkv(
    const CudaSessionExecutionView& view, const CudaLayerAttentionBlockOptions& options,
    const cubulate::cuda::DeviceBuffer& residual_input,
    cubulate::cuda::DeviceBuffer& residual_output) {
  view.validate();
  auto& shared = view.shared();
  auto& request = view.request();
  return compute_cuda_layer_attention_block_int8_qkv(
      shared.model, request.kv_cache, options, residual_input, residual_output,
      shared.layer_block_runner.get());
}

CudaSessionTokenInt8FfnBlockResult compute_cuda_session_token_int8_ffn_block(
    PreparedCudaSession& session, const CudaSessionTokenInt8FfnBlockOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output) {
  constexpr const char* kContext = "CUDA session token INT8 FFN block";
  validate_prompt_token(session, options.prompt_token_index, kContext);

  const auto prompt_token_id = session.encoded_prompt.token_ids[options.prompt_token_index];
  CudaEmbeddingHiddenOptions hidden_options;
  hidden_options.embedding_tensor_name = options.embedding_tensor_name;
  hidden_options.token_id = static_cast<std::uint64_t>(prompt_token_id);
  auto hidden = compute_cuda_embedding_hidden(session.model, hidden_options);

  auto int8_ffn_block = compute_cuda_session_int8_ffn_block(
      session, options.int8_ffn_options, *hidden.hidden.output, residual_output);
  if (int8_ffn_block.hidden_size != hidden.hidden_size) {
    throw std::runtime_error(
        "CUDA session token INT8 FFN block output cols must match embedding hidden size");
  }

  CudaSessionTokenInt8FfnBlockResult result;
  result.prompt_token_index = options.prompt_token_index;
  result.prompt_token_id = prompt_token_id;
  result.hidden = std::move(hidden);
  result.int8_ffn_block = std::move(int8_ffn_block);
  return result;
}

CudaSessionTokenInt8FfnLogitsResult compute_cuda_session_token_int8_ffn_logits(
    PreparedCudaSession& session, const CudaSessionTokenInt8FfnLogitsOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output) {
  const auto preview_plan = build_session_layer_execution_plan(
      session, options.token_int8_ffn_options.int8_ffn_options.layer_index);
  const auto preview_contract = build_layer_shape_contract(preview_plan);
  if (!preview_contract.has_norm || !preview_contract.norm_shape_ready ||
      !preview_contract.has_ffn || !preview_contract.ffn_shape_ready ||
      !preview_contract.hidden_size_ready || preview_contract.hidden_size == 0) {
    throw std::runtime_error(
        "CUDA session token INT8 FFN logits requires ready norm and FFN shape contracts");
  }

  auto token_int8_ffn = compute_cuda_session_token_int8_ffn_block(
      session, options.token_int8_ffn_options, residual_output);
  auto logits = compute_cuda_hidden_logits_int8_output(
      session.model, options.logits_options, residual_output, session.layer_block_runner.get());
  if (logits.hidden_size != token_int8_ffn.int8_ffn_block.hidden_size) {
    throw std::runtime_error(
        "CUDA session token INT8 FFN logits output cols must match INT8 FFN hidden size");
  }

  CudaSessionTokenInt8FfnLogitsResult result;
  result.token_int8_ffn = std::move(token_int8_ffn);
  result.logits = std::move(logits);
  return result;
}

CudaSessionTokenStandardBlockInt8FfnResult compute_cuda_session_token_standard_block_int8_ffn(
    const CudaSessionExecutionView& view,
    const CudaSessionTokenStandardBlockInt8FfnOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output) {
  constexpr const char* kContext = "CUDA session token standard block INT8 FFN";
  view.validate();
  auto& session = view.shared();
  auto& request = view.request();
  if (request.encoded_prompt.token_ids.empty()) {
    throw std::runtime_error(std::string(kContext) +
                             " requires at least one encoded prompt token");
  }
  if (options.prompt_token_index >= request.encoded_prompt.token_ids.size()) {
    throw std::runtime_error(std::string(kContext) + " prompt_token_index is out of range");
  }
  if (request.encoded_prompt.token_ids[options.prompt_token_index] < 0) {
    throw std::runtime_error(std::string(kContext) + " prompt token id must be non-negative");
  }
  if (options.attention_block_options.layer_index != options.int8_ffn_options.layer_index) {
    throw std::runtime_error(
        "CUDA session token standard block INT8 FFN requires attention and INT8 FFN layer indices to match");
  }

  const auto preview_plan = build_session_layer_execution_plan(
      session, options.attention_block_options.layer_index);
  const auto preview_contract = build_layer_shape_contract(preview_plan);
  if (!preview_contract.has_norm || !preview_contract.norm_shape_ready ||
      !preview_contract.has_attention || !preview_contract.attention_shape_ready ||
      !preview_contract.has_ffn || !preview_contract.ffn_shape_ready ||
      !preview_contract.hidden_size_ready || preview_contract.hidden_size == 0) {
    throw std::runtime_error(
        "CUDA session token standard block INT8 FFN requires ready norm, attention, and FFN shape contracts");
  }

  const auto prompt_token_id = request.encoded_prompt.token_ids[options.prompt_token_index];
  CudaEmbeddingHiddenOptions hidden_options;
  hidden_options.embedding_tensor_name = options.embedding_tensor_name;
  hidden_options.token_id = static_cast<std::uint64_t>(prompt_token_id);
  auto hidden = compute_cuda_embedding_hidden(session.model, hidden_options);

  const auto hidden_bytes = to_size(
      checked_multiply_u64(preview_contract.hidden_size, sizeof(float), kContext), kContext);
  auto attention_residual = std::make_unique<cubulate::cuda::DeviceBuffer>(
      hidden_bytes, session.model.options.device_index);

  auto attention_options = options.attention_block_options;
  attention_options.token_index = static_cast<std::uint64_t>(options.prompt_token_index);
  auto attention_block = compute_cuda_session_attention_block_int8_qkv(
      view, attention_options, *hidden.hidden.output, *attention_residual);
  if (attention_block.hidden_size != hidden.hidden_size) {
    throw std::runtime_error(
        "CUDA session token standard block INT8 FFN attention output cols must match embedding hidden size");
  }

  auto int8_ffn_options = options.int8_ffn_options;
  int8_ffn_options.layer_index = attention_options.layer_index;
  auto int8_ffn_block = compute_cuda_session_int8_ffn_block(
      view, int8_ffn_options, *attention_residual, residual_output);
  if (int8_ffn_block.hidden_size != attention_block.hidden_size ||
      int8_ffn_block.hidden_size != hidden.hidden_size) {
    throw std::runtime_error(
        "CUDA session token standard block INT8 FFN hidden sizes must match");
  }

  CudaSessionTokenStandardBlockInt8FfnResult result;
  result.prompt_token_index = options.prompt_token_index;
  result.prompt_token_id = prompt_token_id;
  result.hidden = std::move(hidden);
  result.attention_block = std::move(attention_block);
  result.int8_ffn_block = std::move(int8_ffn_block);
  result.attention_residual = std::move(attention_residual);
  return result;
}

CudaSessionTokenStandardBlockInt8FfnResult compute_cuda_session_token_standard_block_int8_ffn(
    PreparedCudaSession& session, const CudaSessionTokenStandardBlockInt8FfnOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output) {
  return compute_cuda_session_token_standard_block_int8_ffn(
      make_cuda_session_execution_view(session, session.request_context()), options,
      residual_output);
}

CudaSessionTokenStandardBlockInt8FfnLogitsResult
compute_cuda_session_token_standard_block_int8_ffn_logits(
    PreparedCudaSession& session, const CudaSessionTokenStandardBlockInt8FfnLogitsOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output) {
  auto token_standard_int8_ffn = compute_cuda_session_token_standard_block_int8_ffn(
      session, options.token_standard_int8_ffn_options, residual_output);
  auto logits = compute_cuda_hidden_logits_int8_output(
      session.model, options.logits_options, residual_output, session.layer_block_runner.get());
  if (logits.hidden_size != token_standard_int8_ffn.int8_ffn_block.hidden_size) {
    throw std::runtime_error(
        "CUDA session token standard block INT8 FFN logits output cols must match block hidden size");
  }

  CudaSessionTokenStandardBlockInt8FfnLogitsResult result;
  result.token_standard_int8_ffn = std::move(token_standard_int8_ffn);
  result.logits = std::move(logits);
  return result;
}

CudaSessionPrefillStandardBlockInt8FfnLogitsResult
compute_cuda_session_prefill_standard_block_int8_ffn_logits(
    PreparedCudaSession& session, const CudaSessionPrefillStandardBlockInt8FfnLogitsOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output) {
  constexpr const char* kContext = "CUDA session prefill standard block INT8 FFN logits";
  if (session.encoded_prompt.token_ids.empty()) {
    throw std::runtime_error(std::string(kContext) +
                             " requires at least one encoded prompt token");
  }

  const auto prefill_token_count =
      options.prefill_token_count == 0 ? session.encoded_prompt.token_ids.size()
                                       : options.prefill_token_count;
  if (prefill_token_count == 0) {
    throw std::runtime_error(std::string(kContext) + " requires at least one prefill token");
  }
  if (prefill_token_count > session.encoded_prompt.token_ids.size()) {
    throw std::runtime_error(std::string(kContext) +
                             " prefill_token_count exceeds encoded prompt token count");
  }
  if (prefill_token_count > session.kv_cache.plan.context_length) {
    throw std::runtime_error(std::string(kContext) +
                             " prefill token count exceeds KV context length");
  }

  CudaSessionPrefillStandardBlockInt8FfnLogitsResult result;
  result.prefill_token_count = prefill_token_count;
  result.context_length = session.kv_cache.plan.context_length;
  result.visible_context_length = static_cast<std::uint64_t>(prefill_token_count);
  result.steps.reserve(prefill_token_count);

  for (std::size_t prompt_token_index = 0; prompt_token_index < prefill_token_count;
       ++prompt_token_index) {
    CudaSessionTokenStandardBlockInt8FfnLogitsOptions step_options;
    step_options.token_standard_int8_ffn_options.prompt_token_index = prompt_token_index;
    step_options.token_standard_int8_ffn_options.embedding_tensor_name =
        options.embedding_tensor_name;
    step_options.token_standard_int8_ffn_options.attention_block_options =
        options.attention_block_options;
    step_options.token_standard_int8_ffn_options.int8_ffn_options = options.int8_ffn_options;
    step_options.logits_options = options.logits_options;

    auto step =
        compute_cuda_session_token_standard_block_int8_ffn_logits(session, step_options,
                                                                  residual_output);
    const auto hidden_size = to_size(step.token_standard_int8_ffn.int8_ffn_block.hidden_size,
                                     "CUDA session prefill final hidden size");
    CudaSessionPrefillStandardBlockInt8FfnLogitsStepResult step_result;
    step_result.final_hidden_values.resize(hidden_size);
    residual_output.copy_to_host(
        step_result.final_hidden_values.data(),
        step.token_standard_int8_ffn.int8_ffn_block.residual.add.output_bytes);
    step_result.step = std::move(step);
    result.steps.push_back(std::move(step_result));
  }

  result.prefill_ready = result.steps.size() == prefill_token_count;
  return result;
}

CudaSessionTokenStandardBlockResult compute_cuda_session_token_standard_block(
    PreparedCudaSession& session, const CudaSessionTokenStandardBlockOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output) {
  constexpr const char* kContext = "CUDA session token standard block";
  validate_prompt_token(session, options.prompt_token_index, kContext);

  const auto prompt_token_id = session.encoded_prompt.token_ids[options.prompt_token_index];
  CudaEmbeddingHiddenOptions hidden_options;
  hidden_options.embedding_tensor_name = options.embedding_tensor_name;
  hidden_options.token_id = static_cast<std::uint64_t>(prompt_token_id);
  auto hidden = compute_cuda_embedding_hidden(session.model, hidden_options);

  auto block_options = options.block_options;
  block_options.token_index = static_cast<std::uint64_t>(options.prompt_token_index);
  auto standard_block = compute_cuda_layer_standard_block(
      session.model, session.kv_cache, block_options, *hidden.hidden.output, residual_output,
      session.layer_block_runner.get());
  if (standard_block.hidden_size != hidden.hidden_size) {
    throw std::runtime_error(
        "CUDA session token standard block output cols must match embedding hidden size");
  }

  CudaSessionTokenStandardBlockResult result;
  result.prompt_token_index = options.prompt_token_index;
  result.prompt_token_id = prompt_token_id;
  result.hidden = std::move(hidden);
  result.standard_block = std::move(standard_block);
  return result;
}

CudaSessionTokenStandardBlockLogitsResult compute_cuda_session_token_standard_block_logits(
    PreparedCudaSession& session, const CudaSessionTokenStandardBlockLogitsOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output) {
  const auto preview_plan = build_session_layer_execution_plan(
      session, options.token_standard_options.block_options.layer_index);
  const auto preview_contract = build_layer_shape_contract(preview_plan);
  if (!preview_contract.has_norm || !preview_contract.norm_shape_ready ||
      !preview_contract.has_attention || !preview_contract.attention_shape_ready ||
      !preview_contract.has_ffn || !preview_contract.ffn_shape_ready ||
      !preview_contract.hidden_size_ready || preview_contract.hidden_size == 0) {
    throw std::runtime_error(
        "CUDA session token standard block logits requires ready norm, attention, and FFN "
        "contracts");
  }

  auto token_standard = compute_cuda_session_token_standard_block(
      session, options.token_standard_options, residual_output);
  auto logits = compute_cuda_hidden_logits_int8_output(
      session.model, options.logits_options, residual_output, session.layer_block_runner.get());
  if (logits.hidden_size != token_standard.standard_block.hidden_size) {
    throw std::runtime_error(
        "CUDA session token standard block logits output cols must match block hidden size");
  }

  CudaSessionTokenStandardBlockLogitsResult result;
  result.token_standard = std::move(token_standard);
  result.logits = std::move(logits);
  return result;
}

CudaSessionTokenShortconvResult compute_cuda_session_token_shortconv(
    PreparedCudaSession& session, const CudaSessionTokenShortconvOptions& options) {
  if (session.encoded_prompt.token_ids.empty()) {
    throw std::runtime_error(
        "CUDA session token shortconv requires at least one encoded prompt token");
  }
  if (options.prompt_token_index >= session.encoded_prompt.token_ids.size()) {
    throw std::runtime_error("CUDA session token shortconv prompt_token_index is out of range");
  }
  if (session.layer_block_runner == nullptr) {
    throw std::runtime_error("CUDA session token shortconv requires a layer block runner");
  }

  const auto prompt_token_id = session.encoded_prompt.token_ids[options.prompt_token_index];
  if (prompt_token_id < 0) {
    throw std::runtime_error("CUDA session token shortconv prompt token id must be non-negative");
  }

  CudaEmbeddingHiddenOptions hidden_options;
  hidden_options.embedding_tensor_name = options.embedding_tensor_name;
  hidden_options.token_id = static_cast<std::uint64_t>(prompt_token_id);
  auto hidden = compute_cuda_embedding_hidden(session.model, hidden_options);

  auto& executor =
      session.layer_block_runner->shortconv_executor(options.shortconv_options.shortconv_options);
  if (options.reset_state_before_run) {
    executor.reset_state();
  }

  CudaSessionTokenShortconvResult result;
  result.prompt_token_index = options.prompt_token_index;
  result.prompt_token_id = prompt_token_id;
  result.shortconv.shortconv = executor.run(*hidden.hidden.output);
  result.shortconv.executor = &executor;
  result.shortconv.runner_stats = session.layer_block_runner->stats();
  result.hidden = std::move(hidden);
  return result;
}

CudaSessionTokenShortconvLogitsResult compute_cuda_session_token_shortconv_logits(
    PreparedCudaSession& session, const CudaSessionTokenShortconvLogitsOptions& options) {
  auto preview_plan = build_session_layer_execution_plan(
      session, options.token_shortconv_options.shortconv_options.shortconv_options.layer_index);
  auto preview_contract = build_layer_shape_contract(preview_plan);
  if (!preview_contract.has_shortconv || !preview_contract.shortconv_shape_ready ||
      !preview_contract.hidden_size_ready || preview_contract.hidden_size == 0) {
    throw std::runtime_error(
        "CUDA session token shortconv logits requires a ready shortconv shape contract");
  }

  auto token_shortconv =
      compute_cuda_session_token_shortconv(session, options.token_shortconv_options);
  if (token_shortconv.shortconv.executor == nullptr) {
    throw std::runtime_error("CUDA session token shortconv logits did not return an executor");
  }
  auto logits = compute_cuda_hidden_logits(session.model, options.logits_options,
                                          *token_shortconv.shortconv.executor->output().buffer);
  if (logits.hidden_size != token_shortconv.shortconv.shortconv.hidden_size) {
    throw std::runtime_error(
        "CUDA session token shortconv logits output cols must match shortconv hidden size");
  }

  CudaSessionTokenShortconvLogitsResult result;
  result.token_shortconv = std::move(token_shortconv);
  result.logits = std::move(logits);
  return result;
}

CudaSessionTokenShortconvFfnLogitsResult compute_cuda_session_token_shortconv_ffn_logits(
    PreparedCudaSession& session, const CudaSessionTokenShortconvFfnLogitsOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output) {
  const auto shortconv_layer =
      options.token_shortconv_options.shortconv_options.shortconv_options.layer_index;
  const auto ffn_layer = options.ffn_block_options.block_options.layer_index;
  if (shortconv_layer != ffn_layer) {
    throw std::runtime_error(
        "CUDA session token shortconv FFN logits requires shortconv and FFN layer indices to match");
  }

  auto preview_plan = build_session_layer_execution_plan(session, shortconv_layer);
  auto preview_contract = build_layer_shape_contract(preview_plan);
  if (!preview_contract.has_shortconv || !preview_contract.shortconv_shape_ready ||
      !preview_contract.has_ffn || !preview_contract.ffn_shape_ready ||
      !preview_contract.hidden_size_ready || preview_contract.hidden_size == 0) {
    throw std::runtime_error(
        "CUDA session token shortconv FFN logits requires ready shortconv and FFN contracts");
  }

  auto token_shortconv =
      compute_cuda_session_token_shortconv(session, options.token_shortconv_options);
  if (token_shortconv.shortconv.executor == nullptr) {
    throw std::runtime_error("CUDA session token shortconv FFN logits did not return an executor");
  }

  CudaSessionFfnBlockOptions ffn_options = options.ffn_block_options;
  auto ffn_block = compute_cuda_session_ffn_block(
      session, ffn_options, *token_shortconv.shortconv.executor->output().buffer, residual_output);
  auto logits = compute_cuda_hidden_logits(session.model, options.logits_options, residual_output);
  if (ffn_block.block.hidden_size != token_shortconv.shortconv.shortconv.hidden_size ||
      logits.hidden_size != ffn_block.block.hidden_size) {
    throw std::runtime_error(
        "CUDA session token shortconv FFN logits hidden sizes must match");
  }

  CudaSessionTokenShortconvFfnLogitsResult result;
  result.token_shortconv = std::move(token_shortconv);
  result.ffn_block = std::move(ffn_block);
  result.logits = std::move(logits);
  return result;
}

CudaSessionTokenLayerPipelineResult compute_cuda_session_token_layer_pipeline(
    PreparedCudaSession& session, const CudaSessionTokenLayerPipelineOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output) {
  const auto shortconv_layer = options.shortconv_ffn_logits_options.token_shortconv_options
                                   .shortconv_options.shortconv_options.layer_index;
  const auto ffn_layer =
      options.shortconv_ffn_logits_options.ffn_block_options.block_options.layer_index;
  if (shortconv_layer != ffn_layer) {
    throw std::runtime_error(
        "CUDA session token layer pipeline requires shortconv and FFN layer indices to match");
  }

  CudaSessionTokenLayerPipelineResult result;
  result.shortconv_ffn_logits = compute_cuda_session_token_shortconv_ffn_logits(
      session, options.shortconv_ffn_logits_options, residual_output);
  result.layer_index = shortconv_layer;
  result.stage_count = 4;
  result.layer_pipeline_ready = true;
  return result;
}

CudaSessionTokenLayerSequencePipelineResult compute_cuda_session_token_layer_sequence_pipeline(
    PreparedCudaSession& session, const CudaSessionTokenLayerSequencePipelineOptions& options) {
  constexpr const char* kContext = "CUDA session token layer sequence pipeline";
  if (session.layer_block_runner == nullptr) {
    throw std::runtime_error(
        "CUDA session token layer sequence pipeline requires a layer block runner");
  }
  if (options.layer_count == 0) {
    throw std::runtime_error("CUDA session token layer sequence pipeline layer_count must be > 0");
  }
  if (!session.model.plan.block_count_ready || session.model.plan.block_count == 0) {
    throw std::runtime_error(
        "CUDA session token layer sequence pipeline requires model block_count metadata");
  }

  const auto layer_count_u64 = static_cast<std::uint64_t>(options.layer_count);
  if (layer_count_u64 != options.layer_count) {
    throw std::runtime_error(
        "CUDA session token layer sequence pipeline layer_count is too large");
  }
  const auto layer_end_exclusive =
      checked_add_u64(options.layer_start, layer_count_u64, kContext);
  if (options.layer_start >= session.model.plan.block_count) {
    throw std::runtime_error(
        "CUDA session token layer sequence pipeline layer_start is outside model block range");
  }
  if (layer_end_exclusive > session.model.plan.block_count) {
    throw std::runtime_error(
        "CUDA session token layer sequence pipeline layer range exceeds model block_count");
  }

  const auto& template_options = options.layer_pipeline_options.shortconv_ffn_logits_options;
  validate_prompt_token(session, template_options.token_shortconv_options.prompt_token_index,
                        kContext);

  const auto prompt_token_id =
      session.encoded_prompt.token_ids[template_options.token_shortconv_options.prompt_token_index];
  CudaEmbeddingHiddenOptions hidden_options;
  hidden_options.embedding_tensor_name =
      template_options.token_shortconv_options.embedding_tensor_name;
  hidden_options.token_id = static_cast<std::uint64_t>(prompt_token_id);
  auto hidden = compute_cuda_embedding_hidden(session.model, hidden_options);

  const auto hidden_bytes_u64 =
      checked_multiply_u64(hidden.hidden_size, sizeof(float), kContext);
  const auto hidden_bytes = to_size(hidden_bytes_u64, kContext);
  cubulate::cuda::DeviceBuffer residual_a(hidden_bytes, session.options.load_options.device_index);
  cubulate::cuda::DeviceBuffer residual_b(hidden_bytes, session.options.load_options.device_index);

  const cubulate::cuda::DeviceBuffer* current = hidden.hidden.output.get();
  cubulate::cuda::DeviceBuffer* next = &residual_a;

  CudaSessionTokenLayerSequencePipelineResult result;
  result.layers.reserve(options.layer_count);
  for (std::uint64_t layer_index = options.layer_start; layer_index < layer_end_exclusive;
       ++layer_index) {
    validate_ready_shortconv_ffn_contract(session, layer_index, kContext);

    CudaSessionShortconvOptions shortconv_options =
        template_options.token_shortconv_options.shortconv_options;
    shortconv_options.shortconv_options.layer_index = layer_index;
    CudaSessionShortconvResult shortconv;
    auto& shortconv_executor =
        session.layer_block_runner->shortconv_executor(shortconv_options.shortconv_options);
    if (template_options.token_shortconv_options.reset_state_before_run) {
      shortconv_executor.reset_state();
    }
    shortconv.shortconv = shortconv_executor.run(*current);
    shortconv.executor = &shortconv_executor;
    shortconv.runner_stats = session.layer_block_runner->stats();

    CudaSessionFfnBlockOptions ffn_options = template_options.ffn_block_options;
    ffn_options.block_options.layer_index = layer_index;
    auto ffn_block = compute_cuda_session_ffn_block(
        session, ffn_options, *shortconv.executor->output().buffer, *next);
    if (ffn_block.block.hidden_size != shortconv.shortconv.hidden_size ||
        ffn_block.block.hidden_size != hidden.hidden_size) {
      throw std::runtime_error(
          "CUDA session token layer sequence pipeline hidden sizes must match");
    }

    CudaSessionTokenLayerSequencePipelineLayerResult layer_result;
    layer_result.layer_index = layer_index;
    layer_result.shortconv = std::move(shortconv);
    layer_result.ffn_block = std::move(ffn_block);
    layer_result.stage_count = 3;
    layer_result.layer_pipeline_ready = true;
    result.layers.push_back(std::move(layer_result));

    current = next;
    next = (next == &residual_a) ? &residual_b : &residual_a;
  }

  std::unique_ptr<cubulate::cuda::DeviceBuffer> final_hidden_output;
  if (current == &residual_a) {
    final_hidden_output = std::make_unique<cubulate::cuda::DeviceBuffer>(std::move(residual_a));
  } else if (current == &residual_b) {
    final_hidden_output = std::make_unique<cubulate::cuda::DeviceBuffer>(std::move(residual_b));
  } else {
    throw std::runtime_error(
        "CUDA session token layer sequence pipeline did not produce a residual output");
  }

  auto logits =
      compute_cuda_hidden_logits(session.model, template_options.logits_options,
                                 *final_hidden_output);
  if (logits.hidden_size != hidden.hidden_size) {
    throw std::runtime_error(
        "CUDA session token layer sequence pipeline logits hidden size must match");
  }

  result.logits = std::move(logits);
  result.hidden = std::move(hidden);
  result.final_hidden_output = std::move(final_hidden_output);
  result.prompt_token_index = template_options.token_shortconv_options.prompt_token_index;
  result.prompt_token_id = prompt_token_id;
  result.model_block_count = session.model.plan.block_count;
  result.layer_start = options.layer_start;
  result.layer_end_exclusive = layer_end_exclusive;
  result.layer_count = options.layer_count;
  result.per_layer_stage_count = 3;
  result.total_stage_count = result.per_layer_stage_count * result.layer_count + 1;
  result.layer_range_valid = true;
  result.layer_sequence_pipeline_ready = true;
  return result;
}

}  // namespace cubulate::runtime
