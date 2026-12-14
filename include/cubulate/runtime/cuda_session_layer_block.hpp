#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "cubulate/runtime/cuda_int8_ffn.hpp"
#include "cubulate/runtime/cuda_layer_block_runner.hpp"
#include "cubulate/runtime/cuda_layer_norm.hpp"
#include "cubulate/runtime/cuda_layer_residual.hpp"
#include "cubulate/runtime/cuda_layer_standard_block.hpp"
#include "cubulate/runtime/cuda_logits.hpp"
#include "cubulate/runtime/cuda_session.hpp"

namespace cubulate::runtime {

struct CudaSessionFfnBlockOptions {
  CudaLayerFfnBlockOptions block_options;
};

struct CudaSessionFfnBlockResult {
  CudaLayerFfnBlockExecutionResult block;
  const CudaLayerFfnBlockExecutor* executor{nullptr};
  CudaLayerBlockRunnerStats runner_stats;
};

struct CudaSessionTokenFfnBlockOptions {
  CudaSessionFfnBlockOptions ffn_block_options;
  std::string embedding_tensor_name = "token_embd.weight";
  std::size_t prompt_token_index{};
};

struct CudaSessionTokenFfnBlockResult {
  std::size_t prompt_token_index{};
  std::int64_t prompt_token_id{};
  CudaEmbeddingHiddenResult hidden;
  CudaSessionFfnBlockResult ffn_block;
};

struct CudaSessionTokenFfnLogitsOptions {
  CudaSessionTokenFfnBlockOptions token_ffn_options;
  CudaHiddenLogitsOptions logits_options;
};

struct CudaSessionTokenFfnLogitsResult {
  CudaSessionTokenFfnBlockResult token_ffn;
  CudaHiddenLogitsResult logits;
};

struct CudaSessionInt8FfnBlockOptions {
  std::uint64_t layer_index{};
  std::string norm_tensor_name;
  std::string gate_tensor_name;
  std::string up_tensor_name;
  std::string down_tensor_name;
  float epsilon{1e-5F};
};

struct CudaSessionInt8FfnBlockResult {
  int device_index{-1};
  std::uint64_t layer_index{};
  std::uint64_t hidden_size{};
  std::uint64_t ffn_intermediate_size{};
  CudaLayerRmsNormResult norm;
  CudaInt8FfnExecutionResult ffn;
  CudaLayerResidualAddResult residual;
};

struct CudaSessionTokenInt8FfnBlockOptions {
  CudaSessionInt8FfnBlockOptions int8_ffn_options;
  std::string embedding_tensor_name = "token_embd.weight";
  std::size_t prompt_token_index{};
};

struct CudaSessionTokenInt8FfnBlockResult {
  std::size_t prompt_token_index{};
  std::int64_t prompt_token_id{};
  CudaEmbeddingHiddenResult hidden;
  CudaSessionInt8FfnBlockResult int8_ffn_block;
};

struct CudaSessionTokenInt8FfnLogitsOptions {
  CudaSessionTokenInt8FfnBlockOptions token_int8_ffn_options;
  CudaHiddenLogitsOptions logits_options;
};

struct CudaSessionTokenInt8FfnLogitsResult {
  CudaSessionTokenInt8FfnBlockResult token_int8_ffn;
  CudaHiddenLogitsResult logits;
};

struct CudaSessionTokenStandardBlockInt8FfnOptions {
  CudaLayerAttentionBlockOptions attention_block_options;
  CudaSessionInt8FfnBlockOptions int8_ffn_options;
  std::string embedding_tensor_name = "token_embd.weight";
  std::size_t prompt_token_index{};
};

struct CudaSessionTokenStandardBlockInt8FfnResult {
  std::size_t prompt_token_index{};
  std::int64_t prompt_token_id{};
  CudaEmbeddingHiddenResult hidden;
  CudaLayerAttentionBlockResult attention_block;
  CudaSessionInt8FfnBlockResult int8_ffn_block;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> attention_residual;
};

struct CudaSessionTokenStandardBlockInt8FfnLogitsOptions {
  CudaSessionTokenStandardBlockInt8FfnOptions token_standard_int8_ffn_options;
  CudaHiddenLogitsOptions logits_options;
};

struct CudaSessionTokenStandardBlockInt8FfnLogitsResult {
  CudaSessionTokenStandardBlockInt8FfnResult token_standard_int8_ffn;
  CudaHiddenLogitsResult logits;
};

struct CudaSessionPrefillStandardBlockInt8FfnLogitsOptions {
  CudaLayerAttentionBlockOptions attention_block_options;
  CudaSessionInt8FfnBlockOptions int8_ffn_options;
  CudaHiddenLogitsOptions logits_options;
  std::string embedding_tensor_name = "token_embd.weight";
  std::size_t prefill_token_count{};
};

struct CudaSessionPrefillStandardBlockInt8FfnLogitsStepResult {
  CudaSessionTokenStandardBlockInt8FfnLogitsResult step;
  std::vector<float> final_hidden_values;
};

struct CudaSessionPrefillStandardBlockInt8FfnLogitsResult {
  std::vector<CudaSessionPrefillStandardBlockInt8FfnLogitsStepResult> steps;
  std::size_t prefill_token_count{};
  std::uint64_t context_length{};
  std::uint64_t visible_context_length{};
  bool prefill_ready{};
};

struct CudaSessionTokenStandardBlockOptions {
  CudaLayerStandardBlockOptions block_options;
  std::string embedding_tensor_name = "token_embd.weight";
  std::size_t prompt_token_index{};
};

struct CudaSessionTokenStandardBlockResult {
  std::size_t prompt_token_index{};
  std::int64_t prompt_token_id{};
  CudaEmbeddingHiddenResult hidden;
  CudaLayerStandardBlockResult standard_block;
};

struct CudaSessionTokenStandardBlockLogitsOptions {
  CudaSessionTokenStandardBlockOptions token_standard_options;
  CudaHiddenLogitsOptions logits_options;
};

struct CudaSessionTokenStandardBlockLogitsResult {
  CudaSessionTokenStandardBlockResult token_standard;
  CudaHiddenLogitsResult logits;
};

struct CudaSessionShortconvOptions {
  CudaLayerShortconvOptions shortconv_options;
};

struct CudaSessionShortconvResult {
  CudaLayerShortconvExecutionResult shortconv;
  const CudaLayerShortconvExecutor* executor{nullptr};
  CudaLayerBlockRunnerStats runner_stats;
};

struct CudaSessionTokenShortconvOptions {
  CudaSessionShortconvOptions shortconv_options;
  std::string embedding_tensor_name = "token_embd.weight";
  std::size_t prompt_token_index{};
  bool reset_state_before_run{};
};

struct CudaSessionTokenShortconvResult {
  std::size_t prompt_token_index{};
  std::int64_t prompt_token_id{};
  CudaEmbeddingHiddenResult hidden;
  CudaSessionShortconvResult shortconv;
};

struct CudaSessionTokenShortconvLogitsOptions {
  CudaSessionTokenShortconvOptions token_shortconv_options;
  CudaHiddenLogitsOptions logits_options;
};

struct CudaSessionTokenShortconvLogitsResult {
  CudaSessionTokenShortconvResult token_shortconv;
  CudaHiddenLogitsResult logits;
};

struct CudaSessionTokenShortconvFfnLogitsOptions {
  CudaSessionTokenShortconvOptions token_shortconv_options;
  CudaSessionFfnBlockOptions ffn_block_options;
  CudaHiddenLogitsOptions logits_options;
};

struct CudaSessionTokenShortconvFfnLogitsResult {
  CudaSessionTokenShortconvResult token_shortconv;
  CudaSessionFfnBlockResult ffn_block;
  CudaHiddenLogitsResult logits;
};

struct CudaSessionTokenLayerPipelineOptions {
  CudaSessionTokenShortconvFfnLogitsOptions shortconv_ffn_logits_options;
};

struct CudaSessionTokenLayerPipelineResult {
  CudaSessionTokenShortconvFfnLogitsResult shortconv_ffn_logits;
  std::uint64_t layer_index{};
  std::size_t stage_count{};
  bool layer_pipeline_ready{};
};

struct CudaSessionTokenLayerSequencePipelineOptions {
  CudaSessionTokenLayerPipelineOptions layer_pipeline_options;
  std::uint64_t layer_start{};
  std::size_t layer_count{1};
};

struct CudaSessionTokenLayerSequencePipelineLayerResult {
  std::uint64_t layer_index{};
  CudaSessionShortconvResult shortconv;
  CudaSessionFfnBlockResult ffn_block;
  std::size_t stage_count{};
  bool layer_pipeline_ready{};
};

struct CudaSessionTokenLayerSequencePipelineResult {
  std::vector<CudaSessionTokenLayerSequencePipelineLayerResult> layers;
  CudaHiddenLogitsResult logits;
  CudaEmbeddingHiddenResult hidden;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> final_hidden_output;
  std::size_t prompt_token_index{};
  std::int64_t prompt_token_id{};
  std::uint64_t model_block_count{};
  std::uint64_t layer_start{};
  std::uint64_t layer_end_exclusive{};
  std::size_t layer_count{};
  std::size_t per_layer_stage_count{};
  std::size_t total_stage_count{};
  bool layer_range_valid{};
  bool layer_sequence_pipeline_ready{};
};

CudaSessionFfnBlockResult compute_cuda_session_ffn_block(
    PreparedCudaSession& session, const CudaSessionFfnBlockOptions& options,
    const cubulate::cuda::DeviceBuffer& residual_input, cubulate::cuda::DeviceBuffer& residual_output);

CudaSessionShortconvResult compute_cuda_session_shortconv(
    PreparedCudaSession& session, const CudaSessionShortconvOptions& options,
    const cubulate::cuda::DeviceBuffer& hidden);

CudaSessionTokenFfnBlockResult compute_cuda_session_token_ffn_block(
    PreparedCudaSession& session, const CudaSessionTokenFfnBlockOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output);

CudaSessionTokenFfnLogitsResult compute_cuda_session_token_ffn_logits(
    PreparedCudaSession& session, const CudaSessionTokenFfnLogitsOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output);

CudaSessionInt8FfnBlockResult compute_cuda_session_int8_ffn_block(
    const CudaSessionExecutionView& view, const CudaSessionInt8FfnBlockOptions& options,
    const cubulate::cuda::DeviceBuffer& residual_input, cubulate::cuda::DeviceBuffer& residual_output);

CudaSessionInt8FfnBlockResult compute_cuda_session_int8_ffn_block(
    PreparedCudaSession& session, const CudaSessionInt8FfnBlockOptions& options,
    const cubulate::cuda::DeviceBuffer& residual_input, cubulate::cuda::DeviceBuffer& residual_output);

// View-aware attention entry point. Model weights and reusable executors are
// borrowed from shared(), while the KV cache is owned by request().
CudaLayerAttentionBlockResult compute_cuda_session_attention_block_int8_qkv(
    const CudaSessionExecutionView& view, const CudaLayerAttentionBlockOptions& options,
    const cubulate::cuda::DeviceBuffer& residual_input,
    cubulate::cuda::DeviceBuffer& residual_output);

CudaSessionTokenInt8FfnBlockResult compute_cuda_session_token_int8_ffn_block(
    PreparedCudaSession& session, const CudaSessionTokenInt8FfnBlockOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output);

CudaSessionTokenInt8FfnLogitsResult compute_cuda_session_token_int8_ffn_logits(
    PreparedCudaSession& session, const CudaSessionTokenInt8FfnLogitsOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output);

CudaSessionTokenStandardBlockInt8FfnResult compute_cuda_session_token_standard_block_int8_ffn(
    const CudaSessionExecutionView& view,
    const CudaSessionTokenStandardBlockInt8FfnOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output);

CudaSessionTokenStandardBlockInt8FfnResult compute_cuda_session_token_standard_block_int8_ffn(
    PreparedCudaSession& session, const CudaSessionTokenStandardBlockInt8FfnOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output);

CudaSessionTokenStandardBlockInt8FfnLogitsResult
compute_cuda_session_token_standard_block_int8_ffn_logits(
    PreparedCudaSession& session, const CudaSessionTokenStandardBlockInt8FfnLogitsOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output);

CudaSessionPrefillStandardBlockInt8FfnLogitsResult
compute_cuda_session_prefill_standard_block_int8_ffn_logits(
    PreparedCudaSession& session, const CudaSessionPrefillStandardBlockInt8FfnLogitsOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output);

CudaSessionTokenStandardBlockResult compute_cuda_session_token_standard_block(
    PreparedCudaSession& session, const CudaSessionTokenStandardBlockOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output);

CudaSessionTokenStandardBlockLogitsResult compute_cuda_session_token_standard_block_logits(
    PreparedCudaSession& session, const CudaSessionTokenStandardBlockLogitsOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output);

CudaSessionTokenShortconvResult compute_cuda_session_token_shortconv(
    PreparedCudaSession& session, const CudaSessionTokenShortconvOptions& options);

CudaSessionTokenShortconvLogitsResult compute_cuda_session_token_shortconv_logits(
    PreparedCudaSession& session, const CudaSessionTokenShortconvLogitsOptions& options);

CudaSessionTokenShortconvFfnLogitsResult compute_cuda_session_token_shortconv_ffn_logits(
    PreparedCudaSession& session, const CudaSessionTokenShortconvFfnLogitsOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output);

CudaSessionTokenLayerPipelineResult compute_cuda_session_token_layer_pipeline(
    PreparedCudaSession& session, const CudaSessionTokenLayerPipelineOptions& options,
    cubulate::cuda::DeviceBuffer& residual_output);

CudaSessionTokenLayerSequencePipelineResult compute_cuda_session_token_layer_sequence_pipeline(
    PreparedCudaSession& session, const CudaSessionTokenLayerSequencePipelineOptions& options);

}  // namespace cubulate::runtime
