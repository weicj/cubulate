#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cubulate/cuda/norm.hpp"
#include "cubulate/runtime/cuda_model_loader.hpp"
#include "cubulate/runtime/layer_execution_plan.hpp"
#include "cubulate/runtime/layer_shape_contract.hpp"
#include "cubulate/runtime/layer_workspace.hpp"

namespace cubulate::runtime {

struct CudaLayerRmsNormOptions {
  std::uint64_t layer_index{};
  std::string tensor_name;
  float epsilon{1e-5F};
};

struct CudaLayerRmsNormTensorState {
  std::string tensor_name;
  std::string role;
  std::string type_name;
  std::uint32_t ggml_type{};
  std::vector<std::uint64_t> dimensions;
  std::size_t loaded_tensor_index{};
  std::uint64_t resident_buffer_bytes{};
};

struct CudaLayerRmsNormWorkspaceState {
  std::string name;
  std::uint64_t element_count{};
  std::uint64_t allocated_bytes{};
};

struct CudaLayerRmsNormResult {
  int device_index{-1};
  std::uint64_t layer_index{};
  std::uint64_t hidden_size{};
  bool f32_output_materialized{true};
  bool fused_int8_activation{};
  std::size_t selected_norm_candidate_count{};
  LayerExecutionPlan plan;
  LayerShapeContract contract;
  LayerWorkspace workspace;
  CudaLayerRmsNormTensorState tensor;
  CudaLayerRmsNormWorkspaceState output_workspace;
  cubulate::cuda::CudaRmsNormIntoResult norm;
};

CudaLayerRmsNormResult compute_cuda_layer_rmsnorm(const LoadedCudaModel& model,
                                                  const CudaLayerRmsNormOptions& options,
                                                  const cubulate::cuda::DeviceBuffer& hidden);

const cubulate::cuda::DeviceBuffer& resolve_cuda_layer_rmsnorm_weight(
    const LoadedCudaModel& model, const CudaLayerRmsNormOptions& options,
    std::uint64_t expected_hidden_size);

}  // namespace cubulate::runtime
