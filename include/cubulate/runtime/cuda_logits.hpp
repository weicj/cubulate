#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "cubulate/cuda/linear.hpp"
#include "cubulate/runtime/cuda_model_loader.hpp"
#include "cubulate/runtime/cuda_session.hpp"

namespace cubulate::runtime {

class CudaLayerBlockRunner;

struct CudaEmbeddingHiddenOptions {
  std::string embedding_tensor_name = "token_embd.weight";
  std::uint64_t token_id{};
};

struct CudaEmbeddingHiddenResult {
  int device_index{};
  std::string embedding_tensor_name;
  std::string embedding_type_name;
  std::uint32_t embedding_ggml_type{};
  std::vector<std::uint64_t> embedding_dimensions;
  std::uint64_t embedding_resident_buffer_bytes{};
  std::uint64_t token_id{};
  std::uint64_t hidden_size{};
  std::uint64_t vocab_size{};
  cubulate::cuda::CudaKQuantRowExtractResult hidden;
};

struct CudaEmbeddingLogitsOptions {
  std::string embedding_tensor_name = "token_embd.weight";
  std::string output_tensor_name = "output.weight";
  std::uint64_t token_id{};
  std::size_t logits_limit{8};
};

struct CudaHiddenLogitsOptions {
  std::string output_tensor_name = "output.weight";
  std::size_t logits_limit{8};
  // Keep this enabled for normal decode. The opt-out exists for controlled
  // same-binary benchmark comparisons against the materialized RMSNorm path.
  bool fuse_input_rmsnorm_int8{true};
  // Allows a session decode caller to consume the runner-owned projection
  // workspace immediately instead of allocating and copying a duplicate.
  bool borrow_executor_output{};
  bool skip_output_norm{};
};

struct CudaHiddenLogitsResult {
  int device_index{};
  std::string output_tensor_name;
  std::string output_type_name;
  std::uint32_t output_ggml_type{};
  std::vector<std::uint64_t> output_dimensions;
  std::uint64_t output_resident_buffer_bytes{};
  std::string output_weight_source;
  bool output_weight_int8_runtime_ready{};
  bool output_weight_int8_repack_cache_used{};
  std::string output_weight_int8_repack_cache_path;
  std::string output_weight_execution_format;
  bool output_weight_input_rmsnorm_int8_fused{};
  // Valid only while the owning CudaLayerBlockRunner remains alive and before
  // that executor performs another output projection.
  const cubulate::cuda::DeviceBuffer* borrowed_logits_output{};
  std::uint64_t hidden_size{};
  std::uint64_t vocab_size{};
  std::uint64_t logits_rows{};
  cubulate::cuda::CudaKQuantMatvecResult logits;
};

struct CudaEmbeddingLogitsResult {
  int device_index{};
  std::string embedding_tensor_name;
  std::string embedding_type_name;
  std::uint32_t embedding_ggml_type{};
  std::vector<std::uint64_t> embedding_dimensions;
  std::uint64_t embedding_resident_buffer_bytes{};
  std::string output_tensor_name;
  std::string output_type_name;
  std::uint32_t output_ggml_type{};
  std::vector<std::uint64_t> output_dimensions;
  std::uint64_t output_resident_buffer_bytes{};
  std::uint64_t token_id{};
  std::uint64_t hidden_size{};
  std::uint64_t vocab_size{};
  std::uint64_t logits_rows{};
  cubulate::cuda::CudaKQuantRowExtractResult hidden;
  cubulate::cuda::CudaKQuantMatvecResult logits;
};

struct CudaSessionLogitsOptions {
  CudaEmbeddingLogitsOptions logits_options;
  std::size_t prompt_token_index{};
};

struct CudaSessionLogitsResult {
  std::size_t prompt_token_index{};
  std::int64_t prompt_token_id{};
  CudaEmbeddingLogitsResult logits;
};

CudaEmbeddingHiddenResult compute_cuda_embedding_hidden(const LoadedCudaModel& model,
                                                        const CudaEmbeddingHiddenOptions& options);

// Uses the runner-owned rowwise W8 execution weight. This lets a cache-backed
// decode session omit the duplicate source-GGUF token embedding residency.
CudaEmbeddingHiddenResult compute_cuda_embedding_hidden_int8(
    const LoadedCudaModel& model, const CudaEmbeddingHiddenOptions& options,
    CudaLayerBlockRunner& runner,
    std::unique_ptr<cubulate::cuda::DeviceBuffer>* reuse_output = nullptr);

CudaHiddenLogitsResult compute_cuda_hidden_logits(const LoadedCudaModel& model,
                                                  const CudaHiddenLogitsOptions& options,
                                                  const cubulate::cuda::DeviceBuffer& hidden);

CudaHiddenLogitsResult compute_cuda_hidden_logits_int8_output(
    const LoadedCudaModel& model, const CudaHiddenLogitsOptions& options,
    const cubulate::cuda::DeviceBuffer& hidden, CudaLayerBlockRunner* runner = nullptr);

// Materialize the target model's h_nextn representation (the final output
// RMSNorm, before the shared LM head) without running a vocabulary projection.
// Qwen3.5 MTP consumes this normalized hidden rather than the final residual.
void normalize_cuda_output_hidden(const LoadedCudaModel& model,
                                  const std::string& output_tensor_name,
                                  const cubulate::cuda::DeviceBuffer& hidden,
                                  cubulate::cuda::DeviceBuffer& normalized_hidden);

void normalize_cuda_output_hidden_batched(
    const LoadedCudaModel& model, const std::string& output_tensor_name,
    const cubulate::cuda::DeviceBuffer& hidden, std::uint64_t batch,
    cubulate::cuda::DeviceBuffer& normalized_hidden);

CudaEmbeddingLogitsResult compute_cuda_embedding_logits(const LoadedCudaModel& model,
                                                        const CudaEmbeddingLogitsOptions& options);

CudaSessionLogitsResult compute_cuda_session_logits(const PreparedCudaSession& session,
                                                    const CudaSessionLogitsOptions& options);

}  // namespace cubulate::runtime
