#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "nexa/cuda/attention.hpp"
#include "nexa/cuda/linear.hpp"
#include "nexa/cuda/softmax.hpp"
#include "nexa/runtime/cuda_model_loader.hpp"
#include "nexa/runtime/layer_execution_plan.hpp"
#include "nexa/runtime/layer_shape_contract.hpp"
#include "nexa/runtime/layer_workspace.hpp"

namespace nexa::runtime {

class CudaLayerBlockRunner;

struct CudaLayerAttentionOptions {
  std::uint64_t layer_index{};
};

struct CudaLayerAttentionScoresOptions {
  std::uint64_t layer_index{};
  std::uint64_t head_size{};
  std::uint64_t q_head_count{};
  std::uint64_t kv_head_count{};
  float scale{};
};

struct CudaLayerAttentionKCacheScoresOptions {
  std::uint64_t layer_index{};
  std::uint64_t head_size{};
  std::uint64_t q_head_count{};
  std::uint64_t kv_head_count{};
  std::uint64_t context_length{};
  std::uint64_t bytes_per_element{sizeof(float)};
  float scale{};
  nexa::cuda::DeviceBuffer* int8_query_quant_workspace{};
  nexa::cuda::DeviceBuffer* int8_query_scale_workspace{};
};

struct CudaLayerAttentionTensorState {
  std::string tensor_name;
  std::string role;
  std::string type_name;
  std::uint32_t ggml_type{};
  std::vector<std::uint64_t> dimensions;
  std::optional<std::size_t> loaded_tensor_index;
  std::uint64_t resident_buffer_bytes{};
  std::size_t required_encoded_bytes{};
  std::string source{"cuda_resident_kquant_f32"};
  std::string int8_repack_cache_path;
  bool int8_repack_cache_used{};
};

struct CudaLayerAttentionWorkspaceState {
  std::string name;
  std::uint64_t allocated_bytes{};
};

struct CudaLayerAttentionQkvResult {
  int device_index{-1};
  std::uint64_t layer_index{};
  std::uint64_t hidden_size{};
  std::uint64_t attention_q_projection_size{};
  std::uint64_t attention_q_size{};
  bool attention_q_packed_gate{};
  std::uint64_t attention_kv_size{};
  LayerExecutionPlan plan;
  LayerShapeContract contract;
  LayerWorkspace workspace;
  CudaLayerAttentionTensorState q;
  CudaLayerAttentionTensorState k;
  CudaLayerAttentionTensorState v;
  CudaLayerAttentionWorkspaceState q_projection_workspace;
  CudaLayerAttentionWorkspaceState q_workspace;
  CudaLayerAttentionWorkspaceState q_gate_workspace;
  CudaLayerAttentionWorkspaceState k_workspace;
  CudaLayerAttentionWorkspaceState v_workspace;
  nexa::cuda::CudaKQuantMatvecIntoResult q_projection;
  nexa::cuda::CudaKQuantMatvecIntoResult k_projection;
  nexa::cuda::CudaKQuantMatvecIntoResult v_projection;
};

struct CudaLayerAttentionQkResult {
  int device_index{-1};
  std::uint64_t layer_index{};
  std::uint64_t hidden_size{};
  std::uint64_t attention_q_projection_size{};
  std::uint64_t attention_q_size{};
  bool attention_q_packed_gate{};
  std::uint64_t attention_kv_size{};
  LayerExecutionPlan plan;
  LayerShapeContract contract;
  LayerWorkspace workspace;
  CudaLayerAttentionTensorState q;
  CudaLayerAttentionTensorState k;
  CudaLayerAttentionWorkspaceState q_projection_workspace;
  CudaLayerAttentionWorkspaceState q_workspace;
  CudaLayerAttentionWorkspaceState q_gate_workspace;
  CudaLayerAttentionWorkspaceState k_workspace;
  nexa::cuda::CudaKQuantMatvecIntoResult q_projection;
  nexa::cuda::CudaKQuantMatvecIntoResult k_projection;
};

struct CudaLayerAttentionScoresResult {
  CudaLayerAttentionQkResult qk;
  std::uint64_t head_size{};
  std::uint64_t q_head_count{};
  std::uint64_t kv_head_count{};
  std::uint64_t q_heads_per_kv_head{};
  std::unique_ptr<nexa::cuda::DeviceBuffer> scores;
  CudaLayerAttentionWorkspaceState scores_buffer;
  nexa::cuda::CudaAttentionScoresF32IntoResult scores_step;
};

struct CudaLayerAttentionKCacheScoresResult {
  CudaLayerAttentionQkResult qk;
  std::uint64_t head_size{};
  std::uint64_t q_head_count{};
  std::uint64_t kv_head_count{};
  std::uint64_t q_heads_per_kv_head{};
  std::uint64_t context_length{};
  std::unique_ptr<nexa::cuda::DeviceBuffer> scores;
  CudaLayerAttentionWorkspaceState scores_buffer;
  nexa::cuda::CudaAttentionKCacheScoresF32IntoResult scores_step;
};

struct CudaLayerAttentionContextResult {
  CudaLayerAttentionKCacheScoresResult scores;
  std::uint64_t head_size{};
  std::uint64_t q_head_count{};
  std::uint64_t kv_head_count{};
  std::uint64_t q_heads_per_kv_head{};
  std::uint64_t context_length{};
  std::unique_ptr<nexa::cuda::DeviceBuffer> weights;
  CudaLayerAttentionWorkspaceState weights_buffer;
  nexa::cuda::CudaRowSoftmaxF32IntoResult softmax_step;
  std::unique_ptr<nexa::cuda::DeviceBuffer> context;
  CudaLayerAttentionWorkspaceState context_buffer;
  nexa::cuda::CudaAttentionValuesF32IntoResult values_step;
};

struct CudaLayerAttentionOutputProjectionResult {
  CudaLayerAttentionContextResult context;
  int device_index{-1};
  std::uint64_t layer_index{};
  std::uint64_t hidden_size{};
  std::uint64_t attention_q_size{};
  std::string output_source{"cuda_resident_kquant_f32"};
  bool output_int8_runtime_ready{};
  std::string output_int8_repack_cache_path;
  bool output_int8_repack_cache_used{};
  std::string output_execution_format;
  CudaLayerAttentionTensorState output;
  CudaLayerAttentionWorkspaceState output_workspace;
  nexa::cuda::CudaKQuantMatvecIntoResult output_projection;
};

CudaLayerAttentionQkResult compute_cuda_layer_attention_qk(const LoadedCudaModel& model,
                                                           const CudaLayerAttentionOptions& options,
                                                           const nexa::cuda::DeviceBuffer& hidden);

CudaLayerAttentionQkvResult compute_cuda_layer_attention_qkv(
    const LoadedCudaModel& model, const CudaLayerAttentionOptions& options,
    const nexa::cuda::DeviceBuffer& hidden);

CudaLayerAttentionScoresResult compute_cuda_layer_attention_scores(
    const LoadedCudaModel& model, const CudaLayerAttentionScoresOptions& options,
    const nexa::cuda::DeviceBuffer& hidden);

CudaLayerAttentionKCacheScoresResult compute_cuda_layer_attention_kcache_scores(
    const LoadedCudaModel& model, const CudaLayerAttentionKCacheScoresOptions& options,
    const nexa::cuda::DeviceBuffer& hidden, const nexa::cuda::DeviceBuffer& key_cache,
    const nexa::cuda::DeviceBuffer* key_scale_cache = nullptr);

CudaLayerAttentionKCacheScoresResult compute_cuda_layer_attention_kcache_scores_from_qk(
    const LoadedCudaModel& model, const CudaLayerAttentionKCacheScoresOptions& options,
    CudaLayerAttentionQkResult qk, const nexa::cuda::DeviceBuffer& key_cache,
    const nexa::cuda::DeviceBuffer* key_scale_cache = nullptr);

CudaLayerAttentionContextResult compute_cuda_layer_attention_context(
    const LoadedCudaModel& model, const CudaLayerAttentionKCacheScoresOptions& options,
    const nexa::cuda::DeviceBuffer& hidden, const nexa::cuda::DeviceBuffer& key_cache,
    const nexa::cuda::DeviceBuffer& value_cache,
    const nexa::cuda::DeviceBuffer* key_scale_cache = nullptr,
    const nexa::cuda::DeviceBuffer* value_scale_cache = nullptr);

CudaLayerAttentionContextResult compute_cuda_layer_attention_context_from_qk(
    const LoadedCudaModel& model, const CudaLayerAttentionKCacheScoresOptions& options,
    CudaLayerAttentionQkResult qk, const nexa::cuda::DeviceBuffer& key_cache,
    const nexa::cuda::DeviceBuffer& value_cache,
    const nexa::cuda::DeviceBuffer* key_scale_cache = nullptr,
    const nexa::cuda::DeviceBuffer* value_scale_cache = nullptr);

CudaLayerAttentionOutputProjectionResult compute_cuda_layer_attention_output_projection(
    const LoadedCudaModel& model, const CudaLayerAttentionKCacheScoresOptions& options,
    const nexa::cuda::DeviceBuffer& hidden, const nexa::cuda::DeviceBuffer& key_cache,
    const nexa::cuda::DeviceBuffer& value_cache,
    const nexa::cuda::DeviceBuffer* key_scale_cache = nullptr,
    const nexa::cuda::DeviceBuffer* value_scale_cache = nullptr);

CudaLayerAttentionOutputProjectionResult compute_cuda_layer_attention_output_projection_from_qk(
    const LoadedCudaModel& model, const CudaLayerAttentionKCacheScoresOptions& options,
    CudaLayerAttentionQkResult qk, const nexa::cuda::DeviceBuffer& key_cache,
    const nexa::cuda::DeviceBuffer& value_cache,
    const nexa::cuda::DeviceBuffer* key_scale_cache = nullptr,
    const nexa::cuda::DeviceBuffer* value_scale_cache = nullptr);

CudaLayerAttentionOutputProjectionResult
compute_cuda_layer_attention_output_projection_int8_from_qk(
    const LoadedCudaModel& model, const CudaLayerAttentionKCacheScoresOptions& options,
    CudaLayerAttentionQkResult qk, const nexa::cuda::DeviceBuffer& key_cache,
    const nexa::cuda::DeviceBuffer& value_cache,
    const nexa::cuda::DeviceBuffer* key_scale_cache = nullptr,
    const nexa::cuda::DeviceBuffer* value_scale_cache = nullptr,
    CudaLayerBlockRunner* runner = nullptr);

}  // namespace nexa::runtime
