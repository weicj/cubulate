#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "cubulate/cuda/buffer.hpp"
#include "cubulate/compute/backend_runtime.hpp"
#include "cubulate/gguf/types.hpp"
#include "cubulate/runtime/cuda_int8_rowwise_weight.hpp"
#include "cubulate/runtime/cuda_kv_cache.hpp"
#include "cubulate/runtime/cuda_layer_block_runner.hpp"
#include "cubulate/runtime/cuda_model_loader.hpp"
#include "cubulate/runtime/cuda_session_request_state.hpp"
#include "cubulate/runtime/cuda_mtp.hpp"
#include "cubulate/runtime/cuda_execution_route.hpp"
#include "cubulate/runtime/execution_result.hpp"
#include "cubulate/runtime/graph_manager.hpp"
#include "cubulate/tokenizer/encoder.hpp"

namespace cubulate::runtime {

struct CudaSessionPrepareOptions {
  std::string model_path;
  std::string prompt;
  // Benchmark-only input path that bypasses text tokenization while retaining
  // the same model execution and KV-cache contract as a normal prompt.
  std::optional<std::int64_t> synthetic_prompt_token_id;
  std::uint64_t synthetic_prompt_token_count{};
  CudaModelLoadOptions load_options;
  CudaKvCacheOptions kv_cache_options;
  tokenizer::EncodeOptions encode_options;
  // Zero means through the final model block. Decode callers set this range so
  // eager weight materialization never requires weights outside their cache
  // selection.
  std::uint64_t int8_ffn_prewarm_layer_start{};
  std::uint64_t int8_ffn_prewarm_layer_count{};
  std::string int8_output_prewarm_tensor_name{"output.weight"};
  // Decode and serving callers opt in so diagnostics that only need model/KV
  // setup do not allocate execution-format device buffers.
  bool prewarm_int8_execution_weights{};
  // The INT8 decode path can source token embeddings directly from its W8
  // execution cache.
  bool cache_only_int8_embedding{};
  // Enable cache-backed binding and raw-residency planning for all rank-2
  // execution weights.  F32 auxiliaries remain raw CUDA-resident.
  bool cache_backed_execution_weights{};
  std::string mtp_model_path;
};

struct CudaSessionStats {
  std::size_t prompt_bytes{};
  std::size_t token_count{};
  bool int8_ffn_prewarm_enabled{};
  std::uint64_t int8_ffn_prewarm_layer_start{};
  std::uint64_t int8_ffn_prewarm_layer_count{};
  std::size_t int8_ffn_prewarm_executor_count{};
  std::size_t int8_ffn_prewarm_weight_count{};
  std::size_t int8_ffn_prewarm_weight_bytes{};
  double int8_ffn_prewarm_wall_ms{};
  bool int8_output_prewarm_enabled{};
  std::size_t int8_output_prewarm_weight_count{};
  std::size_t int8_output_prewarm_weight_bytes{};
  double int8_output_prewarm_wall_ms{};
  std::size_t int8_attention_prewarm_layer_count{};
  std::size_t int8_attention_prewarm_weight_count{};
  std::size_t int8_attention_prewarm_weight_bytes{};
  double int8_attention_prewarm_wall_ms{};
  std::size_t int8_hybrid_prewarm_layer_count{};
  std::size_t int8_hybrid_prewarm_weight_count{};
  std::size_t int8_hybrid_prewarm_weight_bytes{};
  double int8_hybrid_prewarm_wall_ms{};
  std::string execution_route_device_profile;
  std::string execution_route_int8_kv_kernel;
  std::string execution_route_graph_kernel;
  bool execution_route_flash_mma_available{};
  bool execution_route_graph_capture_available{};
  // Stable identity of the loader-derived model execution contract.  This is
  // emitted with route telemetry so graph/cache decisions are auditable.
  std::uint64_t execution_contract_hash{};
  std::uint64_t execution_route_hash{};
  double prepare_wall_ms{};
};

struct Qwen35HybridLayerRuntimeState {
  bool initialized{};
  std::uint64_t layer_index{};
  std::uint64_t hidden_size{};
  std::uint64_t conv_kernel{};
  std::uint64_t state_size{};
  std::uint64_t group_count{};
  std::uint64_t time_step_rank{};
  std::uint64_t inner_size{};
  std::uint64_t qk_rows{};
  std::uint64_t conv_channel_count{};
  std::string attention_norm_tensor_name;
  std::string ffn_norm_tensor_name;
  std::string attention_norm_weight_tensor_name;
  std::string ffn_norm_weight_tensor_name;
  const cubulate::cuda::DeviceBuffer* attention_norm_weight{};
  const cubulate::cuda::DeviceBuffer* ffn_norm_weight{};
  CudaInt8FfnExecutor* ffn_executor{};
  std::unique_ptr<cubulate::cuda::DeviceBuffer> ffn_output_buffer;
  CudaInt8RowwiseWeightDeviceState qkv;
  CudaInt8RowwiseWeightDeviceState attn_gate;
  CudaInt8RowwiseWeightDeviceState ssm_alpha;
  CudaInt8RowwiseWeightDeviceState ssm_beta;
  CudaInt8RowwiseWeightDeviceState ssm_out;
  // Prefill-only concatenation of qkv/gate/alpha/beta W8 rows. It duplicates
  // decode weights to trade VRAM for a larger Tensor Core GEMM.
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_projection_weight_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_projection_scale_buffer;
  std::uint64_t prefill_projection_rows{};
  // Prefill-only concatenation of the FFN gate/up W8 rows. This is held per
  // hybrid layer so decode retains its original low-memory projections.
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_ffn_gate_up_weight_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_ffn_gate_up_scale_buffer;
  std::uint64_t prefill_ffn_gate_up_rows{};
  std::unique_ptr<cubulate::cuda::DeviceBuffer> input_quant_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> input_quant_scale_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> qkv_output_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> conv_output_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> attn_gate_output_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> ssm_alpha_output_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> ssm_beta_output_buffer;
  const cubulate::cuda::DeviceBuffer* ssm_a_buffer{};
  const cubulate::cuda::DeviceBuffer* ssm_dt_bias_buffer{};
  const cubulate::cuda::DeviceBuffer* ssm_norm_buffer{};
  const cubulate::cuda::DeviceBuffer* ssm_conv1d_buffer{};
  // Only used for legacy sessions where the source F32 auxiliaries were not
  // resident. Cache-backed decode requires the original auxiliary buffers.
  std::unique_ptr<cubulate::cuda::DeviceBuffer> owned_ssm_a_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> owned_ssm_dt_bias_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> owned_ssm_norm_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> owned_ssm_conv1d_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> conv_state_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> q_values_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> k_values_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> v_values_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> g_values_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> beta_values_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> ssm_state_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> delta_output_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> ssm_out_input_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> ssm_out_quant_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> ssm_out_quant_partials_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> ssm_out_quant_scale_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> ssm_out_output_buffer;
  // Reusable token-major workspaces for batched prompt projections. Decode
  // continues to use the scalar buffers above; these are allocated lazily.
  std::size_t prefill_batch_capacity{};
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_input_quant_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_input_scale_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_qkv_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_gate_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_alpha_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_beta_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_token_input_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_token_output_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_attention_residual_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_q_values_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_k_values_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_v_values_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_g_values_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_beta_values_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_delta_output_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_delta_net_workspace_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_ssm_out_input_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_ssm_out_quant_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_ssm_out_scale_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_ssm_out_output_buffer;
  // Kept distinct from ffn_output_buffer, which is the scalar decode workspace.
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_ffn_output_buffer;
  std::shared_ptr<void> decode_graph_exec;
  const void* decode_graph_input{};
  void* decode_graph_attention_residual{};
  void* decode_graph_output{};
  float decode_graph_epsilon{};
  bool decode_graph_fused_output_residual_add{};
  bool decode_graph_fused_conv_prepare{};
  bool decode_graph_fused_alpha_beta_warp{};
  bool decode_graph_fused_projection_quad{};
  bool decode_graph_fused_ffn_gate_up_silu{};
};

struct StandardInt8FfnLayerRuntimeState {
  std::uint64_t hidden_size{};
  std::string norm_weight_tensor_name;
  const cubulate::cuda::DeviceBuffer* norm_weight{};
  CudaInt8FfnExecutor* ffn_executor{};
  std::unique_ptr<cubulate::cuda::DeviceBuffer> output_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_gate_up_weight_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_gate_up_scale_buffer;
  std::uint64_t prefill_gate_up_rows{};
};

struct StandardInt8AttentionLayerRuntimeState {
  bool initialized{};
  std::uint64_t hidden_size{};
  std::uint64_t attention_q_size{};
  std::uint64_t attention_kv_size{};
  std::uint64_t head_count{};
  std::uint64_t kv_head_count{};
  std::uint64_t head_dim{};
  bool q_projection_packed_gate{};
  std::string norm_weight_tensor_name;
  const cubulate::cuda::DeviceBuffer* norm_weight{};
  std::string q_norm_weight_tensor_name;
  std::string k_norm_weight_tensor_name;
  const cubulate::cuda::DeviceBuffer* q_norm_weight{};
  const cubulate::cuda::DeviceBuffer* k_norm_weight{};
  std::unique_ptr<cubulate::cuda::DeviceBuffer> q_norm_weight_owned_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> k_norm_weight_owned_buffer;
  std::uint64_t rope_dimension{};
  float rope_frequency_base{};
  std::uint32_t rope_sections[4]{};
  CudaInt8AttentionQkvExecutor* qkv_executor{};
  CudaInt8AttentionOutputExecutor* output_executor{};
  std::unique_ptr<cubulate::cuda::DeviceBuffer> scores_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> weights_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> context_buffer;
  std::size_t prefill_batch_capacity{};
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_input_quant_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_input_scale_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_q_projection_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_q_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_q_scale_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_q_gate_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_k_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_v_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_context_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_context_quant_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_context_scale_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_attention_residual_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_output_buffer;
  // Prefill-only concatenation of standard-attention Q/K/V W8 rows.
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_qkv_weight_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_qkv_scale_buffer;
  std::uint64_t prefill_qkv_rows{};
  std::unique_ptr<cubulate::cuda::DeviceBuffer> visible_context_length_buffer;
  std::unique_ptr<cubulate::cuda::PinnedHostBuffer> visible_context_length_host_buffer;
  std::shared_ptr<void> decode_graph_exec;
  const void* decode_graph_input{};
  void* decode_graph_attention_residual{};
  void* decode_graph_output{};
  const void* decode_graph_ffn_executor{};
  const void* decode_graph_key_cache{};
  const void* decode_graph_value_cache{};
  const void* decode_graph_key_scales{};
  const void* decode_graph_value_scales{};
  std::uint64_t decode_graph_kv_bytes_per_element{};
  std::uint64_t decode_graph_attention_context_capacity{};
  float decode_graph_epsilon{};
  float decode_graph_score_scale{};
};

// Gradual ownership boundary for request-scoped state. Legacy code can keep
// using session.kv_cache/session.encoded_prompt through the compatibility base,
// while new scheduler integrations can own this context independently.
struct CudaSessionRequestContext {
  CudaSessionRequestContext() = default;
  CudaSessionRequestContext(CudaSessionRequestContext&&) = default;
  CudaSessionRequestContext& operator=(CudaSessionRequestContext&&) = default;
  CudaSessionRequestContext(const CudaSessionRequestContext&) = delete;
  CudaSessionRequestContext& operator=(const CudaSessionRequestContext&) = delete;
  ~CudaSessionRequestContext() = default;

  // Invalidate graph captures and raw executor pointers tied to session-owned
  // buffers. Reusable workspace and KV state remain intact.
  void invalidate_graph_captures() noexcept;

  // Bind the scheduler frontier to this context's native request resources.
  // The factory creates the physical KV allocation; recurrent/workspace/graph
  // identities are supplied by the architecture adapter once those resources
  // have been materialized. No scheduler state is published by this call.
  void bind_native_request_state(ExecutionContinuationState state,
                                 std::uint64_t recurrent_identity,
                                 std::uint64_t graph_identity,
                                 std::uint64_t workspace_identity,
                                 bool rollback_supported);

  [[nodiscard]] bool is_bound_to(const CudaSessionSharedBinding& binding) const noexcept;

  // Stable scheduler identity for this context. These fields are populated by
  // the request-context factory and remain valid before native hydration.
  std::string request_id;
  std::uint64_t sequence_id{};
  AllocatedCudaKvCache kv_cache;
  tokenizer::EncodedPrompt encoded_prompt;
  std::optional<CudaSessionRequestState> continuation_state;
  std::unordered_map<std::uint64_t, Qwen35HybridLayerRuntimeState> qwen35_hybrid_layers;
  std::unordered_map<std::uint64_t, StandardInt8FfnLayerRuntimeState> standard_int8_ffn_layers;
  std::unordered_map<std::uint64_t, StandardInt8AttentionLayerRuntimeState>
      standard_int8_attention_layers;
  std::unordered_set<std::uint64_t> validated_standard_layers;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> decode_hidden_input_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> decode_embedding_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> decode_attention_residual_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> decode_residual_a_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> decode_residual_b_buffer;
  std::size_t prefill_batch_capacity{};
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_hidden_input_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_residual_a_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_residual_b_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_final_hidden_buffer;
  std::shared_ptr<void> batch_prefill_layer_sequence_graph_exec;
  bool batch_prefill_layer_sequence_graph_failed{};
  std::string batch_prefill_layer_sequence_graph_failure_reason;
  const void* batch_prefill_graph_input{};
  void* batch_prefill_graph_output{};
  std::uint64_t batch_prefill_graph_batch{};
  std::uint64_t batch_prefill_graph_layer_start{};
  std::uint64_t batch_prefill_graph_layer_count{};
  float batch_prefill_graph_epsilon{};
  bool batch_prefill_graph_projection_pack{};
  bool batch_prefill_graph_ffn_gate_up_pack{};
  bool batch_prefill_graph_deltanet_chunk2{};
  bool batch_prefill_graph_fused_output_residual_add{};
  bool batch_prefill_graph_fused_conv_prepare{};
  bool batch_prefill_graph_fused_alpha_beta_warp{};
  bool batch_prefill_graph_fused_projection_quad{};
  bool batch_prefill_graph_fused_ffn_gate_up_silu{};
  double batch_prefill_graph_prepare_wall_ms{};
  double batch_prefill_graph_replay_device_elapsed_ms{};
  double batch_prefill_hybrid_device_elapsed_ms{};
  double batch_prefill_standard_device_elapsed_ms{};
  double batch_prefill_hybrid_projection_device_elapsed_ms{};
  double batch_prefill_hybrid_conv_prepare_device_elapsed_ms{};
  double batch_prefill_hybrid_delta_net_device_elapsed_ms{};
  double batch_prefill_hybrid_output_ffn_device_elapsed_ms{};
  double batch_prefill_standard_projection_device_elapsed_ms{};
  double batch_prefill_standard_qk_postprocess_device_elapsed_ms{};
  double batch_prefill_standard_kv_write_device_elapsed_ms{};
  double batch_prefill_standard_attention_device_elapsed_ms{};
  double batch_prefill_standard_output_ffn_device_elapsed_ms{};
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_gemm_accumulator_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_attention_query_gather_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_attention_query_scale_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_attention_key_gather_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_attention_key_scale_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_attention_score_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefill_attention_accumulator_buffer;
  CudaInt8FfnBatchedWorkspace prefill_ffn_workspace;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> greedy_argmax_workspace;
  CudaMtpHeadRuntimeState mtp_head;
  std::shared_ptr<void> prefill_layer_sequence_graph_exec;
  const void* prefill_graph_input{};
  void* prefill_graph_output{};
  std::uint64_t prefill_graph_layer_start{};
  std::uint64_t prefill_graph_layer_count{};
  float prefill_graph_epsilon{};
  float prefill_graph_score_scale{};
  bool prefill_graph_fused_output_residual_add{};
  bool prefill_graph_fused_conv_prepare{};
  bool prefill_graph_fused_alpha_beta_warp{};
  bool prefill_graph_fused_projection_quad{};
  bool prefill_graph_fused_ffn_gate_up_silu{};
  bool prefill_graph_int8_kv_attention{};
  GraphKey prefill_graph_key;
  bool prefill_graph_manager_used{};
  std::string prefill_graph_failure_reason;
  CudaSessionStats stats;
  // Only the immutable identity is copied into a request context. Model
  // weights and route objects remain owned by PreparedCudaSession.
  std::uint64_t shared_binding_hash{};
  std::uint64_t native_context_identity{};
  std::uint64_t native_kv_identity{};
};

struct PreparedCudaSession : CudaSessionRequestContext {
  PreparedCudaSession();
  PreparedCudaSession(PreparedCudaSession&& other);
  PreparedCudaSession& operator=(PreparedCudaSession&& other);
  PreparedCudaSession(const PreparedCudaSession&) = delete;
  PreparedCudaSession& operator=(const PreparedCudaSession&) = delete;
  ~PreparedCudaSession();

  [[nodiscard]] CudaSessionRequestContext& request_context() noexcept { return *this; }
  [[nodiscard]] const CudaSessionRequestContext& request_context() const noexcept {
    return *this;
  }

  CudaSessionPrepareOptions options;
  cubulate::gguf::ModelInfo model_info;
  LoadedCudaModel model;
  // Shared model/device identity. Request-scoped state remains in the
  // compatibility base above and can be instantiated independently later.
  std::optional<CudaSessionSharedBinding> shared_binding;
  std::shared_ptr<const CudaExecutionRoute> execution_route;
  // The backend/stream/graph manager own the new graph lifecycle.  They are
  // optional so sessions can retain the legacy raw CUDA graph path when a
  // backend capability or device setup is unavailable.
  std::unique_ptr<compute::Backend> execution_backend;
  std::unique_ptr<compute::Stream> execution_stream;
  std::unique_ptr<GraphManager> graph_manager;
  std::unique_ptr<CudaLayerBlockRunner> layer_block_runner;
};

// Explicitly names the two ownership domains consumed by a native execution
// step. The accessors below are the migration seam for layer helpers: shared()
// exposes immutable-model ownership through PreparedCudaSession, while request()
// exposes request-owned KV/state/workspace. Migrated continuation helpers consume
// this view directly; remaining legacy entry points are tracked as follow-up
// migration work and must not infer request ownership from the shared session.
struct CudaSessionExecutionView {
  PreparedCudaSession* shared_model{};
  CudaSessionRequestContext* request_context{};

  void validate() const;
  [[nodiscard]] PreparedCudaSession& shared() const;
  [[nodiscard]] CudaSessionRequestContext& request() const;
  // Validate the request-owned native identities against this view before a
  // backend stages any work. This contract is reusable by migrated kernels;
  // it does not require the legacy session alias.
  void validate_request_state(const CudaSessionRequestState& request_state) const;
  [[nodiscard]] bool is_legacy_session_alias() const noexcept {
    return shared_model != nullptr && request_context != nullptr &&
           request_context == &shared_model->request_context();
  }
};

[[nodiscard]] CudaSessionExecutionView make_cuda_session_execution_view(
    PreparedCudaSession& shared_model, CudaSessionRequestContext& request_context);

PreparedCudaSession prepare_cuda_session(const CudaSessionPrepareOptions& options);

// Options for creating an independent request context from a prepared model.
// This is the first native ownership boundary: every invocation allocates its
// own KV storage and receives a distinct context identity while sharing model
// weights, route and executors through PreparedCudaSession.
struct CudaSessionRequestContextOptions {
  std::string request_id;
  std::uint64_t sequence_id{};
  std::uint64_t context_length_override{};
  std::string prompt;
  tokenizer::EncodeOptions encode_options;
};

[[nodiscard]] CudaSessionRequestContext make_cuda_session_request_context(
    const PreparedCudaSession& prepared,
    const CudaSessionRequestContextOptions& options);

// Owns request contexts for one prepared model binding. The scheduler is
// expected to serialize registry access; contexts themselves are not
// concurrently mutable. This is an ownership/indexing boundary, not a batch
// executor.
class CudaSessionRequestRegistry {
 public:
  explicit CudaSessionRequestRegistry(CudaSessionSharedBinding shared_binding);
  CudaSessionRequestRegistry(CudaSessionRequestRegistry&&) noexcept = default;
  CudaSessionRequestRegistry& operator=(CudaSessionRequestRegistry&&) noexcept = default;
  CudaSessionRequestRegistry(const CudaSessionRequestRegistry&) = delete;
  CudaSessionRequestRegistry& operator=(const CudaSessionRequestRegistry&) = delete;

  void insert(CudaSessionRequestContext context);
  [[nodiscard]] CudaSessionRequestContext* find(std::uint64_t sequence_id) noexcept;
  [[nodiscard]] const CudaSessionRequestContext* find(std::uint64_t sequence_id) const noexcept;
  [[nodiscard]] CudaSessionRequestContext take(std::uint64_t sequence_id);
  [[nodiscard]] bool erase(std::uint64_t sequence_id) noexcept;
  void clear() noexcept;
  [[nodiscard]] std::size_t size() const noexcept { return contexts_.size(); }
  [[nodiscard]] bool empty() const noexcept { return contexts_.empty(); }
  [[nodiscard]] const CudaSessionSharedBinding& shared_binding() const noexcept {
    return shared_binding_;
  }

  // Validate that every sequence in a scheduler dispatch has a resident
  // request context. This does not mutate a context or touch CUDA state.
  void validate_dispatch(const ExecutionBatchDispatch& dispatch) const;

 private:
  CudaSessionSharedBinding shared_binding_;
  std::unordered_map<std::uint64_t, CudaSessionRequestContext> contexts_;
};

// Native identities are supplied by an architecture/backend adapter. They
// deliberately contain no CUDA handles so the request-context transaction can
// be tested without a driver and can later be implemented for HIP or another
// backend with the same scheduler contract.
struct CudaSessionRequestNativeBinding {
  std::uint64_t recurrent_state_identity{};
  std::uint64_t graph_identity{};
  std::uint64_t workspace_identity{};
  std::uint64_t recurrent_state_epoch{};
  bool initialized{true};
  bool rollback_supported{};

  void validate() const;
};

struct CudaSessionRequestBindingReceipt {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::uint64_t dispatch_id{};
  std::uint64_t dispatch_hash{};
  std::vector<std::uint64_t> sequence_ids;
  // A true entry means bind_dispatch created the initial continuation and a
  // rollback may safely remove it. Existing frontiers are never erased.
  std::vector<bool> newly_bound;

  void validate(const ExecutionBatchDispatch& dispatch) const;
};

// Bridges one immutable scheduler dispatch to request-owned native state. It
// is intentionally separate from ExecutionBatchCoordinator: the coordinator
// owns KV/scheduler transaction ordering, while this adapter owns the CUDA
// request-context frontier and its rollback/commit publication.
class CudaSessionRequestDispatchAdapter {
 public:
  explicit CudaSessionRequestDispatchAdapter(CudaSessionRequestRegistry& registry)
      : registry_(registry) {}

  [[nodiscard]] CudaSessionRequestBindingReceipt bind_dispatch(
      const ExecutionBatchDispatch& dispatch,
      const std::vector<CudaSessionRequestNativeBinding>& native_bindings);
  void validate_dispatch(const ExecutionBatchDispatch& dispatch) const;
  void commit_dispatch(const ExecutionBatchDispatch& dispatch,
                       const ExecutionBatchResult& result);
  void rollback_dispatch(const ExecutionBatchDispatch& dispatch,
                         const CudaSessionRequestBindingReceipt& receipt);

 private:
  CudaSessionRequestRegistry& registry_;
};

}  // namespace cubulate::runtime
