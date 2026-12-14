#pragma once

#include <cstdint>
#include <string>

#include "cubulate/runtime/cuda_layer_ffn.hpp"
#include "cubulate/runtime/cuda_layer_norm.hpp"
#include "cubulate/runtime/cuda_layer_residual.hpp"
#include "cubulate/runtime/cuda_model_loader.hpp"
#include "cubulate/runtime/layer_workspace.hpp"

namespace cubulate::runtime {

class CudaLayerBlockRunner;

struct CudaLayerFfnBlockOptions {
  std::uint64_t layer_index{};
  std::string norm_tensor_name;
  float epsilon{1e-5F};
};

struct CudaLayerFfnBlockResult {
  int device_index{-1};
  std::uint64_t layer_index{};
  std::uint64_t hidden_size{};
  std::uint64_t ffn_intermediate_size{};
  CudaLayerRmsNormResult norm;
  CudaLayerFfnResult ffn;
  CudaLayerResidualAddResult residual;
};

struct CudaLayerFfnBlockWorkspaceState {
  std::size_t buffer_count{};
  std::uint64_t planned_bytes_total{};
  std::uint64_t allocated_bytes_total{};
  std::uint64_t max_buffer_bytes{};
  double allocation_wall_ms{};
};

struct CudaLayerFfnBlockExecutionResult {
  int device_index{-1};
  std::uint64_t layer_index{};
  std::uint64_t hidden_size{};
  std::uint64_t ffn_intermediate_size{};
  std::size_t selected_norm_candidate_count{};
  std::size_t workspace_allocation_count{};
  LayerExecutionPlan plan;
  LayerShapeContract contract;
  CudaLayerFfnBlockWorkspaceState workspace;
  CudaLayerRmsNormTensorState norm_tensor;
  CudaLayerRmsNormWorkspaceState norm_output_workspace;
  CudaLayerFfnTensorState gate;
  CudaLayerFfnTensorState up;
  CudaLayerFfnTensorState down;
  CudaLayerFfnWorkspaceState gate_workspace;
  CudaLayerFfnWorkspaceState up_workspace;
  CudaLayerFfnWorkspaceState fused_workspace;
  CudaLayerFfnWorkspaceState output_workspace;
  cubulate::cuda::CudaRmsNormIntoResult norm;
  cubulate::cuda::CudaKQuantMatvecIntoResult gate_projection;
  cubulate::cuda::CudaKQuantMatvecIntoResult up_projection;
  cubulate::cuda::CudaSiluGateIntoResult fuse;
  cubulate::cuda::CudaKQuantMatvecIntoResult down_projection;
  cubulate::cuda::CudaAddF32IntoResult residual;
};

class CudaLayerFfnBlockExecutor {
 public:
  CudaLayerFfnBlockExecutor(const LoadedCudaModel& model, const CudaLayerFfnBlockOptions& options);

  [[nodiscard]] const LayerExecutionPlan& plan() const noexcept;
  [[nodiscard]] const LayerShapeContract& contract() const noexcept;
  [[nodiscard]] const LayerWorkspace& workspace() const noexcept;
  [[nodiscard]] LayerWorkspace& workspace() noexcept;
  [[nodiscard]] std::size_t workspace_allocation_count() const noexcept;

  [[nodiscard]] const LayerWorkspaceBuffer& norm_output() const;
  [[nodiscard]] const LayerWorkspaceBuffer& ffn_output() const;

  CudaLayerFfnBlockExecutionResult run(const cubulate::cuda::DeviceBuffer& residual_input,
                                       cubulate::cuda::DeviceBuffer& residual_output);

 private:
  const LoadedCudaModel* model_{nullptr};
  CudaLayerFfnBlockOptions options_;
  LayerExecutionPlan plan_;
  LayerShapeContract contract_;
  LayerWorkspace workspace_;
  std::size_t workspace_allocation_count_{};
};

CudaLayerFfnBlockResult compute_cuda_layer_ffn_block(const LoadedCudaModel& model,
                                                     const CudaLayerFfnBlockOptions& options,
                                                     const cubulate::cuda::DeviceBuffer& residual_input,
                                                     cubulate::cuda::DeviceBuffer& residual_output,
                                                     CudaLayerBlockRunner* runner = nullptr);

}  // namespace cubulate::runtime
