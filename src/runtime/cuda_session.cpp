#include "cubulate/runtime/cuda_session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "cubulate/gguf/reader.hpp"
#include "cubulate/runtime/cuda_session_decode.hpp"

namespace cubulate::runtime {

void CudaSessionRequestContext::invalidate_graph_captures() noexcept {
  for (auto& [layer_index, state] : qwen35_hybrid_layers) {
    (void)layer_index;
    state.ffn_executor = nullptr;
    state.decode_graph_exec.reset();
    state.decode_graph_input = nullptr;
    state.decode_graph_attention_residual = nullptr;
    state.decode_graph_output = nullptr;
    state.decode_graph_epsilon = 0.0F;
    state.decode_graph_fused_output_residual_add = false;
    state.decode_graph_fused_conv_prepare = false;
    state.decode_graph_fused_alpha_beta_warp = false;
    state.decode_graph_fused_projection_quad = false;
    state.decode_graph_fused_ffn_gate_up_silu = false;
  }
  for (auto& [layer_index, state] : standard_int8_ffn_layers) {
    (void)layer_index;
    state.ffn_executor = nullptr;
  }
  for (auto& [layer_index, state] : standard_int8_attention_layers) {
    (void)layer_index;
    state.initialized = false;
    state.qkv_executor = nullptr;
    state.output_executor = nullptr;
    state.decode_graph_exec.reset();
    state.decode_graph_input = nullptr;
    state.decode_graph_attention_residual = nullptr;
    state.decode_graph_output = nullptr;
    state.decode_graph_ffn_executor = nullptr;
    state.decode_graph_epsilon = 0.0F;
    state.decode_graph_score_scale = 0.0F;
  }
  prefill_layer_sequence_graph_exec.reset();
  prefill_graph_input = nullptr;
  prefill_graph_output = nullptr;
  prefill_graph_layer_start = 0;
  prefill_graph_layer_count = 0;
  prefill_graph_epsilon = 0.0F;
  prefill_graph_score_scale = 0.0F;
  prefill_graph_fused_output_residual_add = false;
  prefill_graph_fused_conv_prepare = false;
  prefill_graph_fused_alpha_beta_warp = false;
  prefill_graph_fused_projection_quad = false;
  prefill_graph_fused_ffn_gate_up_silu = false;
  prefill_graph_int8_kv_attention = false;
  prefill_graph_key = {};
  prefill_graph_manager_used = false;
  prefill_graph_failure_reason.clear();
  batch_prefill_layer_sequence_graph_exec.reset();
  batch_prefill_layer_sequence_graph_failed = false;
  batch_prefill_layer_sequence_graph_failure_reason.clear();
  batch_prefill_graph_input = nullptr;
  batch_prefill_graph_output = nullptr;
  batch_prefill_graph_batch = 0;
  batch_prefill_graph_layer_start = 0;
  batch_prefill_graph_layer_count = 0;
  batch_prefill_graph_epsilon = 0.0F;
  batch_prefill_graph_projection_pack = false;
  batch_prefill_graph_ffn_gate_up_pack = false;
  batch_prefill_graph_deltanet_chunk2 = false;
  batch_prefill_graph_fused_output_residual_add = false;
  batch_prefill_graph_fused_conv_prepare = false;
  batch_prefill_graph_fused_alpha_beta_warp = false;
  batch_prefill_graph_fused_projection_quad = false;
  batch_prefill_graph_fused_ffn_gate_up_silu = false;
  batch_prefill_graph_prepare_wall_ms = 0.0;
  batch_prefill_graph_replay_device_elapsed_ms = 0.0;
}

void CudaSessionRequestContext::bind_native_request_state(
    ExecutionContinuationState state, const std::uint64_t recurrent_identity,
    const std::uint64_t graph_identity, const std::uint64_t workspace_identity,
    const bool rollback_supported) {
  if (native_kv_identity == 0) {
    throw std::invalid_argument(
        "CUDA request context cannot bind native state before KV allocation");
  }
  if (continuation_state.has_value()) {
    throw std::invalid_argument("CUDA request context already has a bound continuation state");
  }
  if (native_context_identity == 0 || shared_binding_hash == 0) {
    throw std::invalid_argument("CUDA request context has no shared/native identity");
  }
  state.validate();
  if (request_id.empty() || sequence_id == 0 || state.request_id != request_id ||
      state.sequence_id != sequence_id) {
    throw std::invalid_argument(
        "CUDA request context identity does not match continuation frontier");
  }
  CudaSessionRequestState bound;
  bound.hydrate(std::move(state), native_kv_identity, recurrent_identity, graph_identity,
                workspace_identity, rollback_supported);
  continuation_state = std::move(bound);
}

bool CudaSessionRequestContext::is_bound_to(
    const CudaSessionSharedBinding& binding) const noexcept {
  return shared_binding_hash != 0 && shared_binding_hash == binding.hash();
}

namespace {

void rebind_layer_block_runner(PreparedCudaSession& session) {
  if (session.graph_manager != nullptr) {
    session.graph_manager->invalidate_all();
  }
  if (session.layer_block_runner == nullptr) {
    return;
  }
  session.request_context().invalidate_graph_captures();
  session.layer_block_runner->rebind(session.model, &session.model_info);
}

bool int8_execution_prewarm_enabled(std::uint8_t weight_bits) noexcept {
  return weight_bits == 4 || weight_bits == 6 || weight_bits == 8;
}

const cubulate::gguf::TensorInfo* find_tensor(const cubulate::gguf::ModelInfo& info,
                                          const std::string& name) {
  const auto found = std::find_if(info.tensors.begin(), info.tensors.end(),
                                  [&](const auto& tensor) { return tensor.name == name; });
  return found == info.tensors.end() ? nullptr : &*found;
}

bool has_tensor(const cubulate::gguf::ModelInfo& info, const std::string& name) {
  return find_tensor(info, name) != nullptr;
}

void prewarm_int8_ffn_executors(PreparedCudaSession& session) {
  const auto weight_bits = session.model.options.int8_weight_bits;
  session.stats.int8_ffn_prewarm_enabled =
      session.options.prewarm_int8_execution_weights && int8_execution_prewarm_enabled(weight_bits);
  if (!session.stats.int8_ffn_prewarm_enabled || session.layer_block_runner == nullptr ||
      !session.model.plan.block_count_ready) {
    return;
  }

  const auto model_block_count = session.model.plan.block_count;
  const auto layer_start = session.options.int8_ffn_prewarm_layer_start;
  if (layer_start >= model_block_count) {
    throw std::runtime_error("CUDA session INT8 FFN prewarm layer start is outside the model");
  }
  const auto available_layer_count = model_block_count - layer_start;
  const auto requested_layer_count = session.options.int8_ffn_prewarm_layer_count;
  const auto layer_count =
      requested_layer_count == 0 ? available_layer_count : requested_layer_count;
  if (layer_count > available_layer_count) {
    throw std::runtime_error("CUDA session INT8 FFN prewarm layer range exceeds the model");
  }

  session.stats.int8_ffn_prewarm_layer_start = layer_start;
  session.stats.int8_ffn_prewarm_layer_count = layer_count;
  const auto prewarm_start = std::chrono::steady_clock::now();
  const auto layer_end = layer_start + layer_count;
  for (std::uint64_t layer_index = layer_start; layer_index < layer_end; ++layer_index) {
    const auto prefix = "blk." + std::to_string(layer_index) + ".";
    const auto gate_tensor_name = prefix + "ffn_gate.weight";
    const auto up_tensor_name = prefix + "ffn_up.weight";
    const auto down_tensor_name = prefix + "ffn_down.weight";
    if (!has_tensor(session.model_info, gate_tensor_name) ||
        !has_tensor(session.model_info, up_tensor_name) ||
        !has_tensor(session.model_info, down_tensor_name)) {
      continue;
    }

    CudaInt8FfnOptions options;
    options.model_path = session.model.plan.path;
    options.device_index = session.model.options.device_index;
    options.layer_index = layer_index;
    options.gate_tensor_name = gate_tensor_name;
    options.up_tensor_name = up_tensor_name;
    options.down_tensor_name = down_tensor_name;
    options.int8_repack_cache_path = session.model.options.int8_repack_cache_path;
    options.int8_repack_cache_required = session.model.options.int8_repack_cache_required;
    options.int8_weight_bits = weight_bits;
    options.w6_precision_policy = session.model.options.w6_precision_policy;
    const auto& executor = session.layer_block_runner->int8_ffn_executor(options);

    ++session.stats.int8_ffn_prewarm_executor_count;
    session.stats.int8_ffn_prewarm_weight_count += 3;
    session.stats.int8_ffn_prewarm_weight_bytes +=
        executor.gate().weight_value_bytes + executor.gate().row_scale_bytes +
        executor.up().weight_value_bytes + executor.up().row_scale_bytes +
        executor.down().weight_value_bytes + executor.down().row_scale_bytes;
  }
  const auto prewarm_end = std::chrono::steady_clock::now();
  session.stats.int8_ffn_prewarm_wall_ms =
      std::chrono::duration<double, std::milli>(prewarm_end - prewarm_start).count();
}

void prewarm_int8_output_executor(PreparedCudaSession& session) {
  if (!session.options.prewarm_int8_execution_weights ||
      !int8_execution_prewarm_enabled(session.model.options.int8_weight_bits) ||
      session.layer_block_runner == nullptr) {
    return;
  }

  const auto& requested_output_tensor_name = session.options.int8_output_prewarm_tensor_name;
  auto output_tensor_name = requested_output_tensor_name;
  auto found = std::find_if(session.model_info.tensors.begin(), session.model_info.tensors.end(),
                            [&](const auto& tensor) { return tensor.name == output_tensor_name; });
  // Qwen-family GGUFs can tie logits to token embeddings instead of carrying
  // an explicit output.weight. Keep this lookup aligned with cuda_logits.
  if (found == session.model_info.tensors.end() &&
      requested_output_tensor_name == "output.weight") {
    output_tensor_name = "token_embd.weight";
    found = std::find_if(session.model_info.tensors.begin(), session.model_info.tensors.end(),
                         [&](const auto& tensor) { return tensor.name == output_tensor_name; });
  }
  if (found == session.model_info.tensors.end() || found->dimensions.size() != 2 ||
      found->dimensions[0] == 0 || found->dimensions[1] == 0) {
    return;
  }

  CudaInt8AttentionOutputOptions options;
  options.model_path = session.model.plan.path;
  options.device_index = session.model.options.device_index;
  options.layer_index = 0;
  options.attention_q_size = found->dimensions[0];
  options.output_tensor_name = output_tensor_name;
  options.int8_repack_cache_path = session.model.options.int8_repack_cache_path;
  options.int8_repack_cache_required = session.model.options.int8_repack_cache_required;
  options.int8_weight_bits = session.model.options.int8_weight_bits;
  options.w6_precision_policy = session.model.options.w6_precision_policy;

  session.stats.int8_output_prewarm_enabled = true;
  const auto prewarm_start = std::chrono::steady_clock::now();
  const auto& executor = session.layer_block_runner->int8_attention_output_executor(options);
  const auto prewarm_end = std::chrono::steady_clock::now();
  session.stats.int8_output_prewarm_weight_count = 1;
  session.stats.int8_output_prewarm_weight_bytes =
      executor.output().weight_value_bytes + executor.output().row_scale_bytes;
  session.stats.int8_output_prewarm_wall_ms =
      std::chrono::duration<double, std::milli>(prewarm_end - prewarm_start).count();
}

void prewarm_int8_attention_executors(PreparedCudaSession& session) {
  if (!session.stats.int8_ffn_prewarm_enabled || session.layer_block_runner == nullptr ||
      session.stats.int8_ffn_prewarm_layer_count == 0) {
    return;
  }

  const auto layer_start = session.stats.int8_ffn_prewarm_layer_start;
  const auto layer_end = layer_start + session.stats.int8_ffn_prewarm_layer_count;
  const auto prewarm_start = std::chrono::steady_clock::now();
  for (std::uint64_t layer_index = layer_start; layer_index < layer_end; ++layer_index) {
    const auto prefix = "blk." + std::to_string(layer_index) + ".";
    const auto q_tensor_name = prefix + "attn_q.weight";
    const auto k_tensor_name = prefix + "attn_k.weight";
    const auto v_tensor_name = prefix + "attn_v.weight";
    const auto output_tensor_name = prefix + "attn_output.weight";
    const auto* q_tensor = find_tensor(session.model_info, q_tensor_name);
    const auto* k_tensor = find_tensor(session.model_info, k_tensor_name);
    const auto* v_tensor = find_tensor(session.model_info, v_tensor_name);
    const auto* output_tensor = find_tensor(session.model_info, output_tensor_name);
    if (q_tensor == nullptr || k_tensor == nullptr || v_tensor == nullptr ||
        output_tensor == nullptr || q_tensor->dimensions.size() != 2 ||
        k_tensor->dimensions.size() != 2 || v_tensor->dimensions.size() != 2 ||
        output_tensor->dimensions.size() != 2 || q_tensor->dimensions[1] == 0 ||
        output_tensor->dimensions[0] == 0) {
      continue;
    }

    CudaInt8AttentionQkvOptions qkv_options;
    qkv_options.model_path = session.model.plan.path;
    qkv_options.device_index = session.model.options.device_index;
    qkv_options.layer_index = layer_index;
    qkv_options.q_projection_packed_gate =
        q_tensor->dimensions[1] % 2 == 0 &&
        q_tensor->dimensions[1] / 2 == output_tensor->dimensions[0];
    qkv_options.attention_q_effective_size = qkv_options.q_projection_packed_gate
                                                 ? q_tensor->dimensions[1] / 2
                                                 : q_tensor->dimensions[1];
    qkv_options.q_tensor_name = q_tensor_name;
    qkv_options.k_tensor_name = k_tensor_name;
    qkv_options.v_tensor_name = v_tensor_name;
    qkv_options.int8_repack_cache_path = session.model.options.int8_repack_cache_path;
    qkv_options.int8_repack_cache_required = session.model.options.int8_repack_cache_required;
    qkv_options.int8_weight_bits = session.model.options.int8_weight_bits;
    qkv_options.w6_precision_policy = session.model.options.w6_precision_policy;
    const auto& qkv_executor = session.layer_block_runner->int8_attention_qkv_executor(qkv_options);

    CudaInt8AttentionOutputOptions output_options;
    output_options.model_path = session.model.plan.path;
    output_options.device_index = session.model.options.device_index;
    output_options.layer_index = layer_index;
    output_options.attention_q_size = output_tensor->dimensions[0];
    output_options.output_tensor_name = output_tensor_name;
    output_options.int8_repack_cache_path = session.model.options.int8_repack_cache_path;
    output_options.int8_repack_cache_required = session.model.options.int8_repack_cache_required;
    output_options.int8_weight_bits = session.model.options.int8_weight_bits;
    output_options.w6_precision_policy = session.model.options.w6_precision_policy;
    const auto& output_executor =
        session.layer_block_runner->int8_attention_output_executor(output_options);

    ++session.stats.int8_attention_prewarm_layer_count;
    session.stats.int8_attention_prewarm_weight_count += 4;
    session.stats.int8_attention_prewarm_weight_bytes +=
        qkv_executor.q().weight_value_bytes + qkv_executor.q().row_scale_bytes +
        qkv_executor.k().weight_value_bytes + qkv_executor.k().row_scale_bytes +
        qkv_executor.v().weight_value_bytes + qkv_executor.v().row_scale_bytes +
        output_executor.output().weight_value_bytes + output_executor.output().row_scale_bytes;
  }
  const auto prewarm_end = std::chrono::steady_clock::now();
  session.stats.int8_attention_prewarm_wall_ms =
      std::chrono::duration<double, std::milli>(prewarm_end - prewarm_start).count();
}

}  // namespace

PreparedCudaSession::PreparedCudaSession() = default;

PreparedCudaSession::PreparedCudaSession(PreparedCudaSession&& other) {
  *this = std::move(other);
}

PreparedCudaSession& PreparedCudaSession::operator=(PreparedCudaSession&& other) {
  if (this != &other) {
    // The manager holds a non-owning pointer to the current backend. Tear down
    // the old graph/stream/backend tuple before replacing it with another
    // session's tuple.
    graph_manager.reset();
    execution_stream.reset();
    execution_backend.reset();
    CudaSessionRequestContext::operator=(std::move(other));
    options = std::move(other.options);
    model_info = std::move(other.model_info);
    model = std::move(other.model);
    shared_binding = std::move(other.shared_binding);
    execution_route = std::move(other.execution_route);
    execution_backend = std::move(other.execution_backend);
    execution_stream = std::move(other.execution_stream);
    graph_manager = std::move(other.graph_manager);
    layer_block_runner = std::move(other.layer_block_runner);
    rebind_layer_block_runner(*this);
  }
  return *this;
}

PreparedCudaSession::~PreparedCudaSession() = default;

void CudaSessionExecutionView::validate() const {
  if (shared_model == nullptr || request_context == nullptr) {
    throw std::invalid_argument("CUDA session execution view requires model and request context");
  }
  if (!shared_model->shared_binding.has_value()) {
    if (request_context != &shared_model->request_context()) {
      throw std::invalid_argument(
          "CUDA session execution view requires a prepared shared binding for independent requests");
    }
    return;
  }
  shared_model->shared_binding->validate();
  if (request_context->shared_binding_hash != shared_model->shared_binding->hash()) {
    throw std::invalid_argument(
        "CUDA session execution view request context belongs to another model binding");
  }
}

PreparedCudaSession& CudaSessionExecutionView::shared() const {
  validate();
  return *shared_model;
}

CudaSessionRequestContext& CudaSessionExecutionView::request() const {
  validate();
  return *request_context;
}

void CudaSessionExecutionView::validate_request_state(
    const CudaSessionRequestState& request_state) const {
  validate();
  request_state.validate();
  if (request_context->request_id.empty() || request_context->sequence_id == 0) {
    throw std::invalid_argument(
        "CUDA session execution view request context has no sequence owner");
  }
  if (request_context->native_context_identity == 0 ||
      request_context->native_kv_identity == 0) {
    throw std::invalid_argument(
        "CUDA session execution view request context has no native identity");
  }
  if (request_state.continuation.request_id != request_context->request_id ||
      request_state.continuation.sequence_id != request_context->sequence_id) {
    throw std::invalid_argument(
        "CUDA session execution view request state owner does not match request context");
  }
  if (request_state.native_kv_identity != request_context->native_kv_identity) {
    throw std::invalid_argument(
        "CUDA session execution view request state KV identity does not match request context");
  }
}

CudaSessionExecutionView make_cuda_session_execution_view(
    PreparedCudaSession& shared_model, CudaSessionRequestContext& request_context) {
  CudaSessionExecutionView view{&shared_model, &request_context};
  view.validate();
  return view;
}

PreparedCudaSession prepare_cuda_session(const CudaSessionPrepareOptions& options) {
  if (options.model_path.empty()) {
    throw std::runtime_error("CUDA session prepare requires a non-empty model path");
  }
  const bool synthetic_prompt_requested = options.synthetic_prompt_token_id.has_value() ||
                                          options.synthetic_prompt_token_count != 0;
  if (synthetic_prompt_requested && !options.prompt.empty()) {
    throw std::runtime_error(
        "CUDA session prepare cannot combine text prompt with synthetic token input");
  }
  if (!synthetic_prompt_requested && options.prompt.empty()) {
    throw std::runtime_error("CUDA session prepare requires a non-empty prompt");
  }
  if (synthetic_prompt_requested &&
      (!options.synthetic_prompt_token_id.has_value() ||
       options.synthetic_prompt_token_count == 0)) {
    throw std::runtime_error(
        "CUDA session synthetic token input requires both token id and positive token count");
  }

  const auto prepare_start = std::chrono::steady_clock::now();

  auto load_options = options.load_options;
  load_options.model_path = options.model_path;
  load_options.cache_backed_execution_weights =
      options.cache_backed_execution_weights && load_options.int8_repack_cache_required &&
      (load_options.int8_weight_bits == 6 || load_options.int8_weight_bits == 8);
  load_options.cache_only_int8_embedding =
      options.cache_only_int8_embedding && load_options.int8_repack_cache_required &&
      load_options.cache_backed_execution_weights;
  auto kv_options = options.kv_cache_options;
  kv_options.model_path = options.model_path;
  load_options.execution_contract_options.kv_cache_options = kv_options.plan_options;

  cubulate::gguf::Reader reader;
  const auto info = reader.read(options.model_path);
  tokenizer::EncodedPrompt encoded;
  if (synthetic_prompt_requested) {
    const auto token_id = *options.synthetic_prompt_token_id;
    if (token_id < 0 || static_cast<std::uint64_t>(token_id) >= info.tokenizer.tokens.size()) {
      throw std::runtime_error(
          "CUDA session synthetic prompt token id is outside tokenizer vocabulary");
    }
    if (options.synthetic_prompt_token_count >
        static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
      throw std::runtime_error("CUDA session synthetic prompt token count is too large");
    }
    encoded.token_ids.assign(static_cast<std::size_t>(options.synthetic_prompt_token_count),
                             token_id);
    encoded.encoding_kind = "synthetic_token_ids";
    encoded.preliminary = false;
  } else {
    encoded = tokenizer::preliminary_encode(info.tokenizer, options.prompt, options.encode_options);
  }

  PreparedCudaSession session;
  session.options = options;
  session.options.load_options = load_options;
  session.options.cache_only_int8_embedding = load_options.cache_only_int8_embedding;
  session.options.cache_backed_execution_weights = load_options.cache_backed_execution_weights;
  session.options.kv_cache_options = kv_options;
  session.model_info = info;
  session.encoded_prompt = std::move(encoded);
  session.execution_route = std::make_shared<const CudaExecutionRoute>(
      discover_cuda_execution_route(load_options.device_index));
  session.stats.execution_route_device_profile =
      session.execution_route->device.id.debug_string();
  session.stats.execution_route_int8_kv_kernel =
      session.execution_route->selected_int8_kv_kernel();
  session.stats.execution_route_graph_kernel = session.execution_route->selected_graph_kernel();
  session.stats.execution_route_flash_mma_available =
      session.execution_route->flash_mma_available();
  session.stats.execution_route_graph_capture_available =
      session.execution_route->graph_capture_available();
  session.stats.execution_route_hash = session.execution_route->stable_hash();
  // The legacy executor uses cudaStreamPerThread.  Bind the backend SPI to a
  // non-owning view of that stream so graph capture and replay share exactly
  // the same submission stream.  Setup is intentionally best-effort: older
  // drivers or incomplete backends retain the raw CUDA graph fallback.
  if (session.execution_route->graph_capture_available()) {
    try {
      session.execution_backend = compute::make_cuda_backend(session.execution_route->device);
      session.execution_stream = session.execution_backend->wrap_stream(
          reinterpret_cast<std::uintptr_t>(cudaStreamPerThread));
      session.graph_manager = std::make_unique<GraphManager>(*session.execution_backend);
    } catch (...) {
      session.graph_manager.reset();
      session.execution_stream.reset();
      session.execution_backend.reset();
    }
  }
  session.model = load_model_to_cuda(load_options);
  session.stats.execution_contract_hash = session.model.execution_contract.has_value()
                                             ? session.model.execution_contract->hash()
                                             : 0;
  CudaSessionSharedBinding shared_binding;
  shared_binding.model_path = options.model_path;
  shared_binding.device_index = load_options.device_index;
  shared_binding.execution_contract_hash = session.stats.execution_contract_hash;
  shared_binding.execution_route_hash = session.stats.execution_route_hash;
  shared_binding.validate();
  session.shared_binding = std::move(shared_binding);
  // The prepared-session compatibility context is also the request context for
  // legacy single-request entry points.  Keep its immutable binding identity
  // initialized so the migrated execution view can validate that alias just
  // like an independently-created request context.
  session.shared_binding_hash = session.shared_binding->hash();
  if (session.model.execution_contract.has_value()) {
    session.kv_cache = allocate_cuda_kv_cache(
        kv_options, session.model.execution_contract->kv_cache);
  } else {
    session.kv_cache = allocate_cuda_kv_cache(kv_options);
  }
  session.layer_block_runner =
      std::make_unique<CudaLayerBlockRunner>(session.model, &session.model_info);
  session.stats.prompt_bytes = session.encoded_prompt.prompt_bytes;
  session.stats.token_count = session.encoded_prompt.token_ids.size();
  prewarm_int8_output_executor(session);
  prewarm_int8_ffn_executors(session);
  prewarm_int8_attention_executors(session);
  prewarm_cuda_session_qwen35_hybrid_layers(session);
  if (!options.mtp_model_path.empty()) {
    load_cuda_mtp_head(session.mtp_head, options.mtp_model_path, load_options.device_index,
                       64, 10000000.0F);
  }

  const auto prepare_end = std::chrono::steady_clock::now();
  session.stats.prepare_wall_ms =
      std::chrono::duration<double, std::milli>(prepare_end - prepare_start).count();
  return session;
}

CudaSessionRequestContext make_cuda_session_request_context(
    const PreparedCudaSession& prepared,
    const CudaSessionRequestContextOptions& options) {
  if (!prepared.shared_binding.has_value()) {
    throw std::invalid_argument(
        "CUDA request context factory requires a prepared shared binding");
  }
  prepared.shared_binding->validate();
  if (options.request_id.empty()) {
    throw std::invalid_argument("CUDA request context request_id must not be empty");
  }
  if (options.sequence_id == 0) {
    throw std::invalid_argument("CUDA request context sequence_id must be non-zero");
  }

  CudaKvCacheOptions kv_options = prepared.options.kv_cache_options;
  kv_options.model_path = prepared.options.model_path;
  kv_options.device_index = prepared.model.options.device_index;
  if (options.context_length_override != 0) {
    kv_options.plan_options.context_length_override = options.context_length_override;
  }

  CudaSessionRequestContext context;
  context.request_id = options.request_id;
  context.sequence_id = options.sequence_id;
  if (prepared.model.execution_contract.has_value()) {
    context.kv_cache = allocate_cuda_kv_cache(
        kv_options, prepared.model.execution_contract->kv_cache);
  } else {
    context.kv_cache = allocate_cuda_kv_cache(kv_options);
  }
  if (!options.prompt.empty()) {
    context.encoded_prompt = tokenizer::preliminary_encode(
        prepared.model_info.tokenizer, options.prompt, options.encode_options);
  }

  context.shared_binding_hash = prepared.shared_binding->hash();
  std::uintptr_t kv_anchor = 0;
  for (const auto& layer : context.kv_cache.layers) {
    if (layer.key_buffer != nullptr) {
      kv_anchor = reinterpret_cast<std::uintptr_t>(layer.key_buffer->data());
      break;
    }
    if (layer.value_buffer != nullptr) {
      kv_anchor = reinterpret_cast<std::uintptr_t>(layer.value_buffer->data());
      break;
    }
  }
  if (kv_anchor == 0) {
    // Recurrent-only architectures legitimately have no K/V byte buffers.
    // Bind their request identity to the owned layer-plan allocation instead;
    // the recurrent adapter will add its native state identity before hydrate.
    kv_anchor = reinterpret_cast<std::uintptr_t>(context.kv_cache.layers.data());
  }
  if (kv_anchor == 0) {
    throw std::runtime_error("CUDA request context factory could not establish KV identity");
  }
  const auto identity_seed =
      std::string("cuda_request_context_v1:") + std::to_string(context.shared_binding_hash) +
      ":" + options.request_id + ":" + std::to_string(options.sequence_id) + ":kv=" +
      std::to_string(kv_anchor);
  context.native_context_identity = stable_hash64(identity_seed);
  if (context.native_context_identity == 0) {
    context.native_context_identity = 1;
  }
  context.native_kv_identity = stable_hash64(
      identity_seed + ":kv:" + std::to_string(context.kv_cache.stats.kv_bytes_total) + ":" +
      std::to_string(context.kv_cache.plan.context_length));
  if (context.native_kv_identity == 0) {
    context.native_kv_identity = 1;
  }
  context.stats.prompt_bytes = context.encoded_prompt.prompt_bytes;
  context.stats.token_count = context.encoded_prompt.token_ids.size();
  return context;
}

CudaSessionRequestRegistry::CudaSessionRequestRegistry(
    CudaSessionSharedBinding shared_binding)
    : shared_binding_(std::move(shared_binding)) {
  shared_binding_.validate();
}

void CudaSessionRequestRegistry::insert(CudaSessionRequestContext context) {
  if (context.request_id.empty() || context.sequence_id == 0) {
    throw std::invalid_argument("CUDA request registry requires request and sequence identity");
  }
  if (!context.is_bound_to(shared_binding_) || context.native_context_identity == 0 ||
      context.native_kv_identity == 0) {
    throw std::invalid_argument(
        "CUDA request registry context does not match its shared/native binding");
  }
  if (context.continuation_state.has_value()) {
    context.continuation_state->validate();
    const auto& state = context.continuation_state->continuation;
    if (state.request_id != context.request_id || state.sequence_id != context.sequence_id ||
        context.continuation_state->native_kv_identity != context.native_kv_identity) {
      throw std::invalid_argument(
          "CUDA request registry context does not match its hydrated frontier");
    }
  }
  const auto [entry, inserted] = contexts_.try_emplace(context.sequence_id, std::move(context));
  (void)entry;
  if (!inserted) {
    throw std::invalid_argument("CUDA request registry already contains this sequence id");
  }
}

CudaSessionRequestContext* CudaSessionRequestRegistry::find(
    const std::uint64_t sequence_id) noexcept {
  const auto found = contexts_.find(sequence_id);
  return found == contexts_.end() ? nullptr : &found->second;
}

const CudaSessionRequestContext* CudaSessionRequestRegistry::find(
    const std::uint64_t sequence_id) const noexcept {
  const auto found = contexts_.find(sequence_id);
  return found == contexts_.end() ? nullptr : &found->second;
}

CudaSessionRequestContext CudaSessionRequestRegistry::take(
    const std::uint64_t sequence_id) {
  const auto found = contexts_.find(sequence_id);
  if (found == contexts_.end()) {
    throw std::out_of_range("CUDA request registry does not contain this sequence id");
  }
  auto context = std::move(found->second);
  contexts_.erase(found);
  return context;
}

bool CudaSessionRequestRegistry::erase(const std::uint64_t sequence_id) noexcept {
  return contexts_.erase(sequence_id) != 0;
}

void CudaSessionRequestRegistry::clear() noexcept { contexts_.clear(); }

namespace {

void require_request_adapter(bool condition, const std::string& message) {
  if (!condition) {
    throw std::invalid_argument("invalid CUDA request-context dispatch: " + message);
  }
}

const CudaSessionRequestContext& require_context(
    const CudaSessionRequestRegistry& registry, const SequenceBatchPlan& sequence) {
  const auto* context = registry.find(sequence.sequence_id);
  require_request_adapter(context != nullptr,
                          "dispatch sequence has no resident CUDA request context");
  require_request_adapter(context->request_id == sequence.request_id,
                          "request id does not match the resident CUDA context");
  return *context;
}

CudaSessionRequestContext& require_context(CudaSessionRequestRegistry& registry,
                                           const SequenceBatchPlan& sequence) {
  auto* context = registry.find(sequence.sequence_id);
  require_request_adapter(context != nullptr,
                          "dispatch sequence has no resident CUDA request context");
  require_request_adapter(context->request_id == sequence.request_id,
                          "request id does not match the resident CUDA context");
  return *context;
}

void validate_context_frontier(const CudaSessionRequestContext& context,
                               const ExecutionContinuationState& dispatch_frontier,
                               const SequenceBatchPlan& sequence) {
  require_request_adapter(context.continuation_state.has_value(),
                          "request context has no hydrated continuation frontier");
  const auto& native = *context.continuation_state;
  native.validate();
  const auto& frontier = native.continuation;
  require_request_adapter(frontier.request_id == sequence.request_id &&
                              frontier.sequence_id == sequence.sequence_id,
                          "native continuation identity does not match the dispatch sequence");
  require_request_adapter(frontier.next_token_position == sequence.computed_token_count,
                          "native continuation token frontier is stale");
  require_request_adapter(frontier.kv_visible_length == sequence.computed_token_count,
                          "native continuation KV frontier is stale");
  require_request_adapter(frontier.graph_identity == dispatch_frontier.graph_identity,
                          "native graph identity does not match the dispatch");
  require_request_adapter(frontier.workspace_identity == dispatch_frontier.workspace_identity,
                          "native workspace identity does not match the dispatch");
}

}  // namespace

void CudaSessionRequestRegistry::validate_dispatch(
    const ExecutionBatchDispatch& dispatch) const {
  dispatch.validate();
  for (std::size_t index = 0; index < dispatch.batch.sequences.size(); ++index) {
    const auto& sequence = dispatch.batch.sequences[index];
    const auto& context = require_context(*this, sequence);
    validate_context_frontier(context, dispatch.continuations[index], sequence);
    require_request_adapter(context.native_kv_identity != 0,
                            "request context has no native KV identity");
  }
}

void CudaSessionRequestNativeBinding::validate() const {
  require_request_adapter(initialized, "native request binding must be initialized");
  require_request_adapter(recurrent_state_identity != 0,
                          "native recurrent state identity must be non-zero");
  require_request_adapter(workspace_identity != 0,
                          "native workspace identity must be non-zero");
  require_request_adapter(recurrent_state_epoch != 0,
                          "native recurrent state epoch must be non-zero");
}

void CudaSessionRequestBindingReceipt::validate(
    const ExecutionBatchDispatch& dispatch) const {
  dispatch.validate();
  require_request_adapter(schema_version == kCurrentSchemaVersion,
                          "unsupported binding receipt schema version");
  require_request_adapter(dispatch_id == dispatch.dispatch_id,
                          "binding receipt dispatch id does not match dispatch");
  require_request_adapter(dispatch_hash == dispatch.hash(),
                          "binding receipt dispatch hash does not match dispatch");
  require_request_adapter(sequence_ids.size() == dispatch.batch.sequences.size(),
                          "binding receipt sequence count does not match dispatch");
  require_request_adapter(newly_bound.size() == sequence_ids.size(),
                          "binding receipt ownership count does not match dispatch");
  for (std::size_t index = 0; index < sequence_ids.size(); ++index) {
    require_request_adapter(sequence_ids[index] == dispatch.batch.sequences[index].sequence_id,
                            "binding receipt sequence order does not match dispatch");
  }
}

CudaSessionRequestBindingReceipt CudaSessionRequestDispatchAdapter::bind_dispatch(
    const ExecutionBatchDispatch& dispatch,
    const std::vector<CudaSessionRequestNativeBinding>& native_bindings) {
  dispatch.validate();
  require_request_adapter(native_bindings.size() == dispatch.batch.sequences.size(),
                          "native binding count does not match dispatch");
  for (const auto& sequence : dispatch.batch.sequences) {
    (void)require_context(registry_, sequence);
  }

  CudaSessionRequestBindingReceipt receipt;
  receipt.dispatch_id = dispatch.dispatch_id;
  receipt.dispatch_hash = dispatch.hash();
  receipt.sequence_ids.reserve(dispatch.batch.sequences.size());
  receipt.newly_bound.reserve(dispatch.batch.sequences.size());

  // Validate all native bindings and existing frontiers before mutating any
  // context. This keeps a mixed batch from being half-hydrated on failure.
  for (std::size_t index = 0; index < dispatch.batch.sequences.size(); ++index) {
    native_bindings[index].validate();
    const auto& sequence = dispatch.batch.sequences[index];
    auto& context = require_context(registry_, sequence);
    const auto& dispatch_frontier = dispatch.continuations[index];
    require_request_adapter(native_bindings[index].graph_identity ==
                                dispatch_frontier.graph_identity,
                            "native graph identity does not match dispatch graph identity");
    require_request_adapter(native_bindings[index].workspace_identity ==
                                dispatch_frontier.workspace_identity,
                            "native workspace identity does not match dispatch workspace");
    require_request_adapter(native_bindings[index].rollback_supported ==
                                dispatch.kv_ownership[index].allow_rollback,
                            "native rollback capability does not match KV ownership");
    if (context.continuation_state.has_value()) {
      validate_context_frontier(context, dispatch_frontier, sequence);
      require_request_adapter(
          context.continuation_state->native_recurrent_identity ==
              native_bindings[index].recurrent_state_identity,
          "native recurrent state identity changed for an existing context");
      require_request_adapter(
          context.continuation_state->continuation.recurrent_state_epoch ==
              native_bindings[index].recurrent_state_epoch,
          "native recurrent state epoch changed for an existing context");
    }
  }

  for (std::size_t index = 0; index < dispatch.batch.sequences.size(); ++index) {
    const auto& sequence = dispatch.batch.sequences[index];
    auto& context = require_context(registry_, sequence);
    const bool already_bound = context.continuation_state.has_value();
    if (!already_bound) {
      auto frontier = dispatch.continuations[index];
      frontier.initialized = native_bindings[index].initialized;
      frontier.recurrent_state_identity = native_bindings[index].recurrent_state_identity;
      frontier.recurrent_state_epoch = native_bindings[index].recurrent_state_epoch;
      frontier.rollback_supported = native_bindings[index].rollback_supported;
      frontier.validate();
      context.bind_native_request_state(
          std::move(frontier), native_bindings[index].recurrent_state_identity,
          native_bindings[index].graph_identity, native_bindings[index].workspace_identity,
          native_bindings[index].rollback_supported);
    }
    receipt.sequence_ids.push_back(sequence.sequence_id);
    receipt.newly_bound.push_back(!already_bound);
  }
  receipt.validate(dispatch);
  // The newly published frontiers are now required to satisfy the registry
  // contract. This also catches a backend adapter that mutated a context
  // while the batch was being hydrated.
  registry_.validate_dispatch(dispatch);
  return receipt;
}

void CudaSessionRequestDispatchAdapter::validate_dispatch(
    const ExecutionBatchDispatch& dispatch) const {
  registry_.validate_dispatch(dispatch);
}

void CudaSessionRequestDispatchAdapter::commit_dispatch(
    const ExecutionBatchDispatch& dispatch, const ExecutionBatchResult& result) {
  dispatch.validate();
  result.validate(dispatch);
  require_request_adapter(result.all_committed(),
                          "a non-committed execution result cannot publish native state");
  registry_.validate_dispatch(dispatch);

  std::vector<ExecutionContinuationState> next_states;
  next_states.reserve(dispatch.batch.sequences.size());
  for (std::size_t index = 0; index < dispatch.batch.sequences.size(); ++index) {
    const auto& sequence = dispatch.batch.sequences[index];
    const auto& sequence_result = result.sequences[index];
    require_request_adapter(sequence_result.write_token_count == sequence.num_new_tokens,
                            "execution result write count does not match dispatch");
    auto& context = require_context(registry_, sequence);
    validate_context_frontier(context, dispatch.continuations[index], sequence);
    auto next = context.continuation_state->snapshot();
    require_request_adapter(
        next.next_token_position <=
            std::numeric_limits<std::uint64_t>::max() - sequence_result.committed_token_count,
        "native continuation token frontier overflow");
    require_request_adapter(
        next.kv_visible_length <=
            std::numeric_limits<std::uint64_t>::max() - sequence_result.committed_token_count,
        "native continuation KV frontier overflow");
    next.rollback_token_position = next.next_token_position;
    next.rollback_kv_visible_length = next.kv_visible_length;
    next.next_token_position += sequence_result.committed_token_count;
    next.kv_visible_length += sequence_result.committed_token_count;
    if (next.initialized) {
      require_request_adapter(next.recurrent_state_epoch !=
                                  std::numeric_limits<std::uint64_t>::max(),
                              "native recurrent state epoch overflow");
      next.recurrent_state_epoch =
          next.recurrent_state_epoch == 0 ? 1 : next.recurrent_state_epoch + 1;
    }
    next.validate();
    next_states.push_back(std::move(next));
  }

  // All next frontiers are validated before publishing any of them.
  for (std::size_t index = 0; index < next_states.size(); ++index) {
    auto& context = require_context(registry_, dispatch.batch.sequences[index]);
    context.continuation_state->commit(next_states[index]);
  }
}

void CudaSessionRequestDispatchAdapter::rollback_dispatch(
    const ExecutionBatchDispatch& dispatch,
    const CudaSessionRequestBindingReceipt& receipt) {
  receipt.validate(dispatch);
  for (std::size_t index = 0; index < receipt.sequence_ids.size(); ++index) {
    if (!receipt.newly_bound[index]) {
      continue;
    }
    const auto& sequence = dispatch.batch.sequences[index];
    auto& context = require_context(registry_, sequence);
    require_request_adapter(context.continuation_state.has_value(),
                            "newly bound context lost its continuation before rollback");
    validate_context_frontier(context, dispatch.continuations[index], sequence);
    context.continuation_state.reset();
  }
}

}  // namespace cubulate::runtime
