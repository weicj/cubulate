#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "cubulate/runtime/cuda_session.hpp"
#include "cubulate/runtime/cuda_session_request_state.hpp"
#include "cubulate/runtime/execution_continuation_executor.hpp"

namespace cubulate::runtime {

inline constexpr std::size_t kCudaSessionDecodeLastPromptToken = static_cast<std::size_t>(-1);

enum class CudaKernelTimingMode {
  kOff,
  kHybridLayerV1,
  // Collects only the outer decode-stage CUDA-event timeline while retaining
  // the normal asynchronous fused execution path.
  kFastDecodeV1,
  // Extends the fast outer timing with asynchronous per-layer category events.
  // The v1 schema remains unchanged for existing diagnostics.
  kFastDecodeV2,
};

inline const char* cuda_kernel_timing_mode_name(CudaKernelTimingMode mode) noexcept {
  switch (mode) {
    case CudaKernelTimingMode::kHybridLayerV1:
      return "hybrid-layer-v1";
    case CudaKernelTimingMode::kFastDecodeV1:
      return "fast-decode-v1";
    case CudaKernelTimingMode::kFastDecodeV2:
      return "fast-decode-v2";
    case CudaKernelTimingMode::kOff:
      return "off";
  }
  return "off";
}

inline const char* cuda_kernel_timing_schema_name(CudaKernelTimingMode mode) noexcept {
  switch (mode) {
    case CudaKernelTimingMode::kHybridLayerV1:
      return "hybrid_layer_v1";
    case CudaKernelTimingMode::kFastDecodeV1:
      return "fast_decode_v1";
    case CudaKernelTimingMode::kFastDecodeV2:
      return "fast_decode_v2";
    case CudaKernelTimingMode::kOff:
      return nullptr;
  }
  return nullptr;
}

inline bool cuda_kernel_timing_mode_active(CudaKernelTimingMode mode) noexcept {
  return mode != CudaKernelTimingMode::kOff;
}

inline bool cuda_kernel_timing_includes_hybrid_layer_timing(CudaKernelTimingMode mode) noexcept {
  return mode == CudaKernelTimingMode::kHybridLayerV1;
}

inline bool cuda_kernel_timing_includes_fast_decode_timing(CudaKernelTimingMode mode) noexcept {
  return mode == CudaKernelTimingMode::kFastDecodeV1 ||
         mode == CudaKernelTimingMode::kFastDecodeV2;
}

inline bool cuda_kernel_timing_includes_fast_decode_layer_timing(
    CudaKernelTimingMode mode) noexcept {
  return mode == CudaKernelTimingMode::kFastDecodeV2;
}

struct CudaSessionGreedyDecodeOptions {
  std::uint64_t layer_start{};
  std::size_t layer_count{};
  std::size_t max_new_tokens{1};
  std::size_t prompt_token_index{kCudaSessionDecodeLastPromptToken};
  std::string embedding_tensor_name = "token_embd.weight";
  std::string output_tensor_name = "output.weight";
  std::string attention_norm_tensor_name;
  std::string ffn_norm_tensor_name;
  std::vector<std::int64_t> stop_token_ids;
  std::vector<std::vector<std::int64_t>> stop_token_sequences;
  float epsilon{1e-5F};
  float score_scale{};
  bool sampling_enabled{};
  float temperature{};
  float top_p{1.0F};
  std::optional<std::uint64_t> seed;
  bool timeout_ms_available{};
  std::uint64_t timeout_ms{};
  bool cancellation_requested{};
  // Both default-on paths are independently switchable for controlled
  // same-binary performance comparisons.
  bool fuse_logits_input_rmsnorm_int8{true};
  bool reuse_logits_output_buffer{true};
  bool fuse_int8_attention_context{true};
  // Qwen3.5 hybrid W8 FFNs can fold their final residual add into the down
  // projection. Keep this independently switchable for same-binary A/B runs.
  bool fuse_qwen35_hybrid_output_residual_add{true};
  // The production state-size-128 Qwen3.5 hybrid path can fuse short
  // convolution with q/k/v/g/beta preparation. Keep this independently
  // switchable so a benchmark control can use the exact general path.
  bool fuse_qwen35_hybrid_conv_prepare{true};
  // Narrow Qwen3.5 hybrid alpha/beta projections can use one warp per row on
  // wide W8 activations. Keep the route switchable for same-binary A/B work.
  bool fuse_qwen35_hybrid_alpha_beta_warp{true};
  // Production Qwen3.5 hybrid W8 layers can fuse qkv, gate, alpha, and beta
  // projections into one prefix launch. Keep this independently switchable
  // for same-binary A/B measurements and mixed-format fallback.
  bool fuse_qwen35_hybrid_projection_quad{true};
  // Experimental W8 FFN candidate: fuse gate/up projection output with SiLU
  // before the activation quantization stage. Disabled until 90HX A/B proves
  // a stable end-to-end gain.
  bool fuse_int8_ffn_gate_up_silu{};
  // Prompt tokens can reuse one graph containing the complete layer sequence.
  // Keep it switchable for same-binary prefill A/B measurements.
  bool fuse_prefill_layer_sequence_graph{true};
  // Batch prefill is enabled by default for eligible W8A8 FP16/INT8-KV sessions.
  // Keep an explicit control for scalar-vs-batch quality and performance A/B.
  bool use_batch_prefill{true};
  // Maximum token-major activation window used by streamed batch prefill. A
  // zero value selects the backend default. Keeping this separate from the
  // prompt length prevents long contexts from turning one request into a
  // single oversized temporary allocation.
  std::size_t prefill_chunk_size{1024};
  // Capture the complete fixed-shape batch-prefill layer sequence after all
  // per-layer workspaces have been materialized. This is the normal serving
  // path; callers can disable it for controlled streamed A/B runs.
  bool fuse_batch_prefill_layer_sequence_graph{true};
  // Chunk2 is the validated production DeltaNet prefill path for Qwen3.5
  // state-size-128 layers. Decode never uses it; retain an explicit control
  // for same-binary A/B measurements.
  bool use_qwen35_deltanet_chunk2_prefill{true};
  bool use_qwen35_prefill_projection_pack{};
  // The packed W8 gate/up projection is the default prefill route after
  // full-model parity and 90HX memory validation; retain an explicit opt-out
  // for controlled A/B measurements.
  bool use_qwen35_prefill_ffn_gate_up_pack{true};
  // Diagnostic only: serially collect CUDA-event timing per batch-prefill
  // layer. This changes host submission behavior and is never a benchmark.
  bool profile_batch_prefill_phases{};
  // After the first token has initialized persistent state, decode tokens can
  // reuse the same complete FP16-KV layer-sequence graph. This experimental
  // path is opt-in until it has a positive full-model serving result.
  bool fuse_decode_layer_sequence_graph{};
  // Long-context INT8-KV graphs remain opt-in until full-model A/B evidence
  // shows an end-to-end win beyond their reduced host submission overhead.
  bool use_int8_kv_attention_graph{};
  bool use_mtp{};
  // Number of recursively generated candidates from the one-head Qwen3.5
  // MTP sidecar before target verification. Kept small for batch=1 serving.
  std::size_t mtp_draft_length{4};
  // Opt-in dedicated causal Flash-style INT8-KV prefill attention. The route
  // uses tiled WMMA QK/PV with online softmax and retains DP4A as fallback.
  bool use_int8_kv_mma_attention{};
  CudaKernelTimingMode cuda_kernel_timing{CudaKernelTimingMode::kOff};
};

struct CudaSessionGreedyDecodeLayerStep {
  std::uint64_t layer_index{};
  std::uint64_t token_index{};
  std::uint64_t hidden_size{};
  std::uint64_t attention_q_size{};
  std::uint64_t attention_kv_size{};
  std::uint64_t ffn_intermediate_size{};
  std::uint64_t context_length{};
  std::uint64_t visible_context_length{};
  std::uint64_t head_count{};
  std::uint64_t kv_head_count{};
  std::uint64_t head_dim{};
  double layer_wall_elapsed_ms{};
  bool hybrid_state_update_ready{};
  bool standard_block_ready{};
  bool attention_block_ready{};
  bool ffn_block_ready{};
  bool attention_projected_q_reused{};
  std::string attention_qkv_source;
  bool attention_qkv_int8_runtime_ready{};
  bool attention_qkv_input_rmsnorm_int8_fused{};
  bool attention_qkv_int8_repack_cache_used{};
  std::string attention_qkv_int8_repack_cache_path;
  std::string attention_qkv_execution_format;
  std::string attention_output_source;
  bool attention_output_int8_runtime_ready{};
  bool attention_output_int8_repack_cache_used{};
  std::string attention_output_int8_repack_cache_path;
  std::string attention_output_execution_format;
  bool kv_cache_int8{};
  bool attention_score_int8{};
  bool attention_value_cache_int8{};
  bool attention_softmax_values_int8_fused{};
  bool int8_kv_attention_graph_used{};
  std::uint64_t int8_kv_attention_graph_context_capacity{};
  std::string int8_ffn_source;
  bool int8_ffn_input_rmsnorm_int8_fused{};
  bool int8_ffn_int8_repack_cache_used{};
  bool int8_ffn_gate_up_silu_fusion_used{};
  std::string int8_ffn_int8_repack_cache_path;
  std::string int8_ffn_execution_format;
  std::size_t q_projection_execution_count{};
  std::size_t k_projection_execution_count{};
  std::size_t v_projection_execution_count{};
  double attention_q_projection_kernel_elapsed_ms{};
  double attention_k_projection_kernel_elapsed_ms{};
  double attention_v_projection_kernel_elapsed_ms{};
  double attention_output_projection_kernel_elapsed_ms{};
  double ffn_gate_projection_kernel_elapsed_ms{};
  double ffn_up_projection_kernel_elapsed_ms{};
  double ffn_down_projection_kernel_elapsed_ms{};
  double hybrid_input_quant_reduction_elapsed_ms{};
  double hybrid_input_quant_kernel_elapsed_ms{};
  double hybrid_qkv_projection_kernel_elapsed_ms{};
  double hybrid_attn_gate_projection_kernel_elapsed_ms{};
  double hybrid_ssm_alpha_projection_kernel_elapsed_ms{};
  double hybrid_ssm_beta_projection_kernel_elapsed_ms{};
  double hybrid_conv_kernel_elapsed_ms{};
  double hybrid_prepare_kernel_elapsed_ms{};
  double hybrid_delta_net_kernel_elapsed_ms{};
  double hybrid_headwise_rms_kernel_elapsed_ms{};
  double hybrid_final_gate_kernel_elapsed_ms{};
  double hybrid_ssm_out_quant_reduction_elapsed_ms{};
  double hybrid_ssm_out_quant_kernel_elapsed_ms{};
  double hybrid_ssm_out_projection_kernel_elapsed_ms{};
  double hybrid_kernel_elapsed_ms_total{};
  std::vector<std::string> execution_weight_tensor_names;
  std::vector<std::string> execution_cache_backed_tensor_names;
  std::vector<std::string> execution_gguf_fallback_tensor_names;
  bool mtp_enabled{};
  std::size_t mtp_draft_token_count{};
  std::size_t mtp_accepted_token_count{};
  double mtp_acceptance_rate{};
  double mtp_draft_wall_ms{};
  double mtp_verify_wall_ms{};
  std::vector<std::int64_t> mtp_draft_token_ids;
};

struct CudaSessionGreedyDecodeStep {
  std::size_t step_index{};
  std::uint64_t token_index{};
  std::int64_t input_token_id{};
  std::int64_t next_token_id{};
  std::uint64_t top_logit_index{};
  float top_logit{};
  bool sampled{};
  std::uint64_t sampled_token_index{};
  float sampled_token_logit{};
  std::uint64_t hidden_size{};
  std::uint64_t vocab_size{};
  std::uint64_t logits_rows{};
  std::size_t logits_output_count{};
  std::size_t logits_output_bytes{};
  double wall_elapsed_ms{};
  double layer_sequence_enqueue_elapsed_ms{};
  double logits_and_sampling_elapsed_ms{};
  double logits_projection_kernel_elapsed_ms{};
  bool fast_decode_device_timing_available{};
  double layer_sequence_device_elapsed_ms{};
  bool fast_decode_layer_breakdown_available{};
  double hybrid_layer_sequence_device_elapsed_ms{};
  double standard_layer_sequence_device_elapsed_ms{};
  double logits_projection_device_elapsed_ms{};
  bool greedy_argmax_device_timed{};
  double greedy_argmax_device_elapsed_ms{};
  bool logits_output_buffer_reused{};
  std::string output_weight_source;
  bool output_weight_int8_runtime_ready{};
  bool output_weight_input_rmsnorm_int8_fused{};
  bool output_weight_int8_repack_cache_used{};
  std::string output_weight_int8_repack_cache_path;
  std::string output_weight_execution_format;
  std::uint64_t context_length{};
  std::uint64_t visible_context_length{};
  bool standard_block_ready{};
  bool runtime_logits_ready{};
  bool stop_triggered{};
  std::vector<CudaSessionGreedyDecodeLayerStep> layers;
};

struct CudaSessionGreedyDecodeResult {
  std::vector<std::int64_t> prompt_token_ids;
  std::vector<std::int64_t> generated_token_ids;
  std::vector<CudaSessionGreedyDecodeStep> steps;
  std::size_t prompt_token_index{};
  std::int64_t initial_token_id{};
  std::uint64_t layer_start{};
  std::uint64_t layer_end_exclusive{};
  std::size_t layer_count{};
  std::size_t max_new_tokens{};
  std::size_t prefill_token_count{};
  std::uint64_t hidden_size{};
  std::uint64_t vocab_size{};
  std::uint64_t logits_rows{};
  std::uint64_t context_length{};
  std::vector<std::int64_t> stop_token_ids;
  std::vector<std::vector<std::int64_t>> stop_token_sequences;
  bool sampling_enabled{};
  float temperature{};
  float top_p{1.0F};
  bool seed_present{};
  std::uint64_t seed{};
  std::optional<std::int64_t> stop_token_id;
  std::vector<std::int64_t> stop_token_sequence;
  std::optional<std::size_t> stop_step_index;
  std::string stop_reason;
  double decode_wall_ms{};
  double prefill_wall_ms{};
  // Full prompt evaluation includes the final input token forward and logits.
  // Batch prefill intentionally replays all preceding token states first.
  double prompt_evaluation_wall_ms{};
  bool prompt_evaluation_completed{};
  bool decode_ready{};
  bool stopped_early{};
  bool timeout_requested{};
  bool timeout_exceeded{};
  bool cancellation_requested{};
  bool cancellation_observed{};
  bool interrupted_decode_on_deadline{};
  bool interrupted_decode_on_cancel_signal{};
  bool logits_input_rmsnorm_int8_fusion_requested{true};
  bool logits_output_buffer_reuse_requested{true};
  bool int8_attention_context_fusion_requested{true};
  bool qwen35_hybrid_output_residual_add_fusion_requested{true};
  bool qwen35_hybrid_conv_prepare_fusion_requested{true};
  bool qwen35_hybrid_alpha_beta_warp_requested{true};
  bool qwen35_hybrid_projection_quad_fusion_requested{true};
  bool int8_ffn_gate_up_silu_fusion_requested{};
  bool prefill_layer_sequence_graph_requested{true};
  bool prefill_layer_sequence_graph_available{};
  bool prefill_layer_sequence_graph_used{};
  std::string prefill_layer_sequence_graph_backend;
  std::string prefill_layer_sequence_graph_failure_reason;
  bool prefill_batch_requested{};
  bool prefill_batch_used{};
  std::size_t prefill_chunk_size{};
  std::size_t prefill_chunk_count{};
  bool batch_prefill_layer_sequence_graph_requested{};
  bool batch_prefill_layer_sequence_graph_available{};
  bool batch_prefill_layer_sequence_graph_used{};
  double batch_prefill_layer_sequence_graph_prepare_wall_ms{};
  double batch_prefill_layer_sequence_graph_replay_device_elapsed_ms{};
  std::string batch_prefill_layer_sequence_graph_failure_reason;
  bool qwen35_deltanet_chunk2_prefill_requested{};
  bool qwen35_prefill_projection_pack_requested{};
  bool qwen35_prefill_ffn_gate_up_pack_requested{};
  bool batch_prefill_phase_timing_requested{};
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
  bool decode_layer_sequence_graph_requested{};
  bool decode_layer_sequence_graph_available{};
  bool decode_layer_sequence_graph_used{};
  bool int8_kv_attention_graph_requested{true};
  std::string execution_route_device_profile;
  std::string execution_route_int8_kv_kernel;
  std::string execution_route_graph_kernel;
  bool execution_route_flash_mma_available{};
  bool execution_route_graph_capture_available{};
  std::uint64_t execution_contract_hash{};
  std::uint64_t execution_route_hash{};
  CudaKernelTimingMode cuda_kernel_timing_requested{CudaKernelTimingMode::kOff};
  bool cuda_kernel_timing_active{};
  bool execution_weights_fully_cache_backed{};
  std::size_t execution_weight_tensor_count{};
  std::size_t execution_cache_backed_tensor_count{};
  std::size_t execution_gguf_fallback_tensor_count{};
  double execution_cache_coverage_ratio{1.0};
  std::vector<std::string> execution_weight_tensor_names;
  std::vector<std::string> execution_cache_backed_tensor_names;
  std::vector<std::string> execution_gguf_fallback_tensor_names;
  bool mtp_enabled{};
  std::size_t mtp_draft_token_count{};
  std::size_t mtp_accepted_token_count{};
  double mtp_acceptance_rate{};
  double mtp_draft_wall_ms{};
  double mtp_verify_wall_ms{};
  std::vector<std::int64_t> mtp_draft_token_ids;
};

// One continuation token over an already prepared CUDA session. Unlike the
// greedy prompt API below, this entrypoint never tokenizes or replays a
// prompt; the caller owns the persistent frontier and rollback checkpoint.
struct CudaSessionContinuationStepResult {
  std::uint64_t token_index{};
  std::int64_t input_token_id{};
  std::int64_t next_token_id{};
  std::uint64_t hidden_size{};
  std::uint64_t vocab_size{};
  double wall_elapsed_ms{};
};

CudaSessionContinuationStepResult compute_cuda_session_continuation_step(
    const CudaSessionExecutionView& view, const CudaSessionGreedyDecodeOptions& options,
    std::uint64_t token_index, std::int64_t token_id);

CudaSessionContinuationStepResult compute_cuda_session_continuation_step(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options,
    std::uint64_t token_index, std::int64_t token_id);

// Prefill one independent request context through the same native layer path
// used by continuation decode. This is the ownership seam for serving code:
// model weights/executors stay in PreparedCudaSession while KV, recurrent state
// and decode workspaces are materialized in view.request().
void prefill_cuda_session_request(
    const CudaSessionExecutionView& view, const CudaSessionGreedyDecodeOptions& options,
    const std::vector<std::int64_t>& prompt_token_ids);

// Builds a transaction-aware single-request callback executor. The native
// rollback callback must restore both recurrent and native KV state. This
// adapter remains experimental until a session-owned checkpoint is integrated.
ContinuationBatchExecutor make_cuda_session_continuation_executor(
    PreparedCudaSession& session, CudaSessionGreedyDecodeOptions options,
    ExecutionContinuationRollbackFn native_rollback = {});

// Explicit request-state overload. The request state is the ownership
// boundary for the scheduler frontier and native resource identities; the
// legacy overload above remains for source compatibility and does not provide
// that stronger binding contract.
ContinuationBatchExecutor make_cuda_session_continuation_executor(
    PreparedCudaSession& session, CudaSessionGreedyDecodeOptions options,
    CudaSessionRequestState& request_state,
    ExecutionContinuationRollbackFn native_rollback = {});

// Qwen3.5 hybrid layers own direct rowwise states outside the generic runner.
// Materialize them during session preparation so the first decode token does
// not perform the rowwise repack/upload work.
void prewarm_cuda_session_qwen35_hybrid_layers(PreparedCudaSession& session);

CudaSessionGreedyDecodeResult compute_cuda_session_greedy_decode(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options);

CudaSessionGreedyDecodeResult compute_cuda_session_greedy_decode(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options,
    const std::vector<std::int64_t>& prompt_token_ids);

CudaSessionGreedyDecodeResult compute_cuda_session_greedy_decode_attention_qkv_int8_ffn(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options);

CudaSessionGreedyDecodeResult compute_cuda_session_greedy_decode_attention_qkv_int8_ffn(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options,
    const std::vector<std::int64_t>& prompt_token_ids);

CudaSessionGreedyDecodeResult compute_cuda_session_greedy_decode_attention_f32_int8_ffn(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options);

CudaSessionGreedyDecodeResult compute_cuda_session_greedy_decode_attention_f32_int8_ffn(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options,
    const std::vector<std::int64_t>& prompt_token_ids);

}  // namespace cubulate::runtime
