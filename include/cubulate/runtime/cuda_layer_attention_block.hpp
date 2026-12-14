#pragma once

#include <cstdint>
#include <string>

#include "cubulate/runtime/cuda_kv_cache.hpp"
#include "cubulate/runtime/cuda_layer_attention.hpp"
#include "cubulate/runtime/cuda_layer_norm.hpp"
#include "cubulate/runtime/cuda_layer_residual.hpp"
#include "cubulate/runtime/cuda_model_loader.hpp"

namespace cubulate::runtime {

class CudaLayerBlockRunner;

struct CudaLayerAttentionBlockOptions {
  std::uint64_t layer_index{};
  std::uint64_t token_index{};
  std::string norm_tensor_name;
  float epsilon{1e-5F};
  float score_scale{};
};

struct CudaLayerAttentionQkvExecutionState {
  std::string source{"cuda_resident_kquant_f32"};
  bool int8_runtime_ready{};
  bool input_rmsnorm_int8_fused{};
  std::string int8_repack_cache_path;
  bool int8_repack_cache_used{};
  std::string execution_format;
};

struct CudaLayerAttentionBlockResult {
  int device_index{-1};
  std::uint64_t layer_index{};
  std::uint64_t token_index{};
  std::uint64_t hidden_size{};
  std::uint64_t attention_q_size{};
  std::uint64_t attention_kv_size{};
  std::uint64_t context_length{};
  std::uint64_t visible_context_length{};
  std::uint64_t head_count{};
  std::uint64_t kv_head_count{};
  std::uint64_t head_dim{};
  CudaLayerRmsNormResult norm;
  CudaLayerAttentionQkvResult qkv;
  CudaLayerAttentionQkvExecutionState qkv_execution;
  CudaKvCacheWriteResult kv_write;
  CudaLayerAttentionOutputProjectionResult attention;
  CudaLayerResidualAddResult residual;
  bool kv_cache_int8{};
  bool attention_score_int8{};
  bool attention_value_cache_int8{};
  bool projected_q_reused{};
  std::uint64_t q_projection_execution_count{};
  std::uint64_t k_projection_execution_count{};
  std::uint64_t v_projection_execution_count{};
};

CudaLayerAttentionBlockResult compute_cuda_layer_attention_block(
    const LoadedCudaModel& model, AllocatedCudaKvCache& cache,
    const CudaLayerAttentionBlockOptions& options, const cubulate::cuda::DeviceBuffer& residual_input,
    cubulate::cuda::DeviceBuffer& residual_output, CudaLayerBlockRunner* runner = nullptr);

CudaLayerAttentionBlockResult compute_cuda_layer_attention_block_int8_qkv(
    const LoadedCudaModel& model, AllocatedCudaKvCache& cache,
    const CudaLayerAttentionBlockOptions& options, const cubulate::cuda::DeviceBuffer& residual_input,
    cubulate::cuda::DeviceBuffer& residual_output, CudaLayerBlockRunner* runner = nullptr);

}  // namespace cubulate::runtime
