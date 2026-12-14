#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include "cubulate/cuda/buffer.hpp"
namespace cubulate::runtime {
struct CudaMtpQuantizedWeight {
  std::unique_ptr<cubulate::cuda::DeviceBuffer> values;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> row_scales;
  std::uint64_t rows{};
  std::uint64_t cols{};

  [[nodiscard]] bool ready() const noexcept {
    return values != nullptr && row_scales != nullptr && rows != 0 && cols != 0;
  }
};

struct CudaMtpHeadRuntimeState {
  bool loaded{}; std::string model_path; std::uint64_t hidden_size{2560};
  std::uint64_t head_count{16}; std::uint64_t kv_head_count{4}; std::uint64_t head_dim{256};
  std::uint64_t rope_dimension{64}; float rope_frequency_base{10000000.0F};
  std::uint32_t rope_sections[4]{11, 11, 10, 0};
  std::uint64_t context_capacity{};
  std::unique_ptr<cubulate::cuda::DeviceBuffer> fc;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> pre_fc_norm_embedding;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> pre_fc_norm_hidden;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> input_layernorm;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> q_proj, k_proj, v_proj, q_norm, k_norm, o_proj;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> post_attention_layernorm;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> gate_proj, up_proj, down_proj, norm;
  // MTP is a batch-1, bandwidth-bound sidecar.  Keep a resident W8 copy of
  // each BF16 checkpoint matrix so recurrent steps can use the SM86 DP4A
  // matvec path instead of rereading F32 weights.
  CudaMtpQuantizedWeight fc_int8, q_proj_int8, k_proj_int8, v_proj_int8, o_proj_int8;
  CudaMtpQuantizedWeight gate_proj_int8, up_proj_int8, down_proj_int8;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> key_cache, value_cache;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> embedding_norm, hidden_norm, concat, fc_output,
      residual, input_norm, qkv_q, qkv_k, qkv_v, query, q_gate, scores, weights, context,
      projected, post_norm, gate, up, silu, down, output;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> argmax_workspace;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> activation_quant;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> activation_partials;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> activation_scale;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> hidden_buffer;
  // Carries the normalized target h_nextn across the one-row catch-up needed
  // after prompt prefill. It is distinct from hidden_buffer, which is both an
  // MTP output and the recursive hidden input for later draft rows.
  std::unique_ptr<cubulate::cuda::DeviceBuffer> target_hidden_buffer;
  // Prompt-prefix inputs copied out of the target prefill workspace before
  // that workspace is released to make room for MTP verification.
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefix_embeddings;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> prefix_target_hidden;
  std::size_t cache_tokens{};
};
void load_cuda_mtp_head(CudaMtpHeadRuntimeState&, const std::string&, int, std::uint64_t, float);
void reset_cuda_mtp_head(CudaMtpHeadRuntimeState&);
void truncate_cuda_mtp_head(CudaMtpHeadRuntimeState&, std::size_t token_count);
void run_cuda_mtp_head(CudaMtpHeadRuntimeState&, const cubulate::cuda::DeviceBuffer& embedding,
                       const cubulate::cuda::DeviceBuffer& target_hidden, std::uint64_t position,
                       int device_index, bool reuse_cache = false);

// Builds the MTP private KV prefix from token-major target hidden/embedding
// rows.  This is intentionally a correctness-first path; the rows remain on
// CUDA and are replayed through the same device-resident head as decode.
void prefill_cuda_mtp_head(CudaMtpHeadRuntimeState&, const cubulate::cuda::DeviceBuffer& embeddings,
                           const cubulate::cuda::DeviceBuffer& target_hidden, std::uint64_t batch,
                           std::uint64_t position_start, int device_index);
}
