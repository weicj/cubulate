#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "cubulate/cuda/buffer.hpp"
#include "cubulate/runtime/cuda_kv_cache.hpp"
#include "cubulate/runtime/cuda_layer_attention_block.hpp"
#include "cubulate/runtime/cuda_layer_ffn_block.hpp"
#include "cubulate/runtime/cuda_model_loader.hpp"

namespace cubulate::runtime {

class CudaLayerBlockRunner;

struct CudaLayerStandardBlockOptions {
  std::uint64_t layer_index{};
  std::uint64_t token_index{};
  std::string attention_norm_tensor_name;
  std::string ffn_norm_tensor_name;
  float epsilon{1e-5F};
  float score_scale{};
};

struct CudaLayerStandardBlockResult {
  int device_index{-1};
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
  CudaLayerAttentionBlockResult attention;
  CudaLayerFfnBlockResult ffn;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> attention_residual;
};

CudaLayerStandardBlockResult compute_cuda_layer_standard_block(
    const LoadedCudaModel& model, AllocatedCudaKvCache& cache,
    const CudaLayerStandardBlockOptions& options,
    const cubulate::cuda::DeviceBuffer& residual_input, cubulate::cuda::DeviceBuffer& residual_output,
    CudaLayerBlockRunner* runner = nullptr);

}  // namespace cubulate::runtime
