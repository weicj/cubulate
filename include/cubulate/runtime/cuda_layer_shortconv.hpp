#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cubulate/cuda/linear.hpp"
#include "cubulate/cuda/shortconv.hpp"
#include "cubulate/runtime/cuda_layer_ffn.hpp"
#include "cubulate/runtime/cuda_model_loader.hpp"
#include "cubulate/runtime/layer_execution_plan.hpp"
#include "cubulate/runtime/layer_shape_contract.hpp"
#include "cubulate/runtime/layer_workspace.hpp"

namespace cubulate::runtime {

struct CudaLayerShortconvOptions {
  std::uint64_t layer_index{};
};

using CudaLayerShortconvTensorState = CudaLayerFfnTensorState;
using CudaLayerShortconvWorkspaceState = CudaLayerFfnWorkspaceState;

struct CudaLayerShortconvF32TensorState {
  std::string tensor_name;
  std::string role;
  std::string type_name;
  std::uint32_t ggml_type{};
  std::vector<std::uint64_t> dimensions;
  std::size_t loaded_tensor_index{};
  std::uint64_t resident_buffer_bytes{};
  std::size_t required_bytes{};
};

struct CudaLayerShortconvResult {
  int device_index{-1};
  std::uint64_t layer_index{};
  std::uint64_t hidden_size{};
  std::uint64_t shortconv_projection_size{};
  std::uint64_t shortconv_kernel_size{};
  std::uint64_t shortconv_channel_size{};
  LayerExecutionPlan plan;
  LayerShapeContract contract;
  LayerWorkspace workspace;
  CudaLayerShortconvTensorState in_proj;
  CudaLayerShortconvF32TensorState conv;
  CudaLayerShortconvTensorState out_proj;
  CudaLayerShortconvWorkspaceState projection_workspace;
  CudaLayerShortconvWorkspaceState state_workspace;
  CudaLayerShortconvWorkspaceState conv_output_workspace;
  CudaLayerShortconvWorkspaceState output_workspace;
  cubulate::cuda::CudaKQuantMatvecIntoResult in_projection;
  cubulate::cuda::CudaLfm2ShortconvStepIntoResult conv_step;
  cubulate::cuda::CudaKQuantMatvecIntoResult out_projection;
};

struct CudaLayerShortconvExecutionResult {
  int device_index{-1};
  std::uint64_t layer_index{};
  std::uint64_t hidden_size{};
  std::uint64_t shortconv_projection_size{};
  std::uint64_t shortconv_kernel_size{};
  std::uint64_t shortconv_channel_size{};
  std::size_t workspace_allocation_count{};
  std::size_t state_reset_count{};
  LayerExecutionPlan plan;
  LayerShapeContract contract;
  CudaLayerShortconvTensorState in_proj;
  CudaLayerShortconvF32TensorState conv;
  CudaLayerShortconvTensorState out_proj;
  CudaLayerShortconvWorkspaceState projection_workspace;
  CudaLayerShortconvWorkspaceState state_workspace;
  CudaLayerShortconvWorkspaceState conv_output_workspace;
  CudaLayerShortconvWorkspaceState output_workspace;
  cubulate::cuda::CudaKQuantMatvecIntoResult in_projection;
  cubulate::cuda::CudaLfm2ShortconvStepIntoResult conv_step;
  cubulate::cuda::CudaKQuantMatvecIntoResult out_projection;
};

class CudaLayerShortconvExecutor {
 public:
  CudaLayerShortconvExecutor(const LoadedCudaModel& model,
                             const CudaLayerShortconvOptions& options);

  [[nodiscard]] const LayerExecutionPlan& plan() const noexcept;
  [[nodiscard]] const LayerShapeContract& contract() const noexcept;
  [[nodiscard]] const LayerWorkspace& workspace() const noexcept;
  [[nodiscard]] LayerWorkspace& workspace() noexcept;
  [[nodiscard]] std::size_t workspace_allocation_count() const noexcept;
  [[nodiscard]] std::size_t state_reset_count() const noexcept;

  [[nodiscard]] const LayerWorkspaceBuffer& state() const;
  [[nodiscard]] const LayerWorkspaceBuffer& output() const;

  void reset_state();
  CudaLayerShortconvExecutionResult run(const cubulate::cuda::DeviceBuffer& hidden);

 private:
  const LoadedCudaModel* model_{nullptr};
  CudaLayerShortconvOptions options_;
  LayerExecutionPlan plan_;
  LayerShapeContract contract_;
  LayerWorkspace workspace_;
  std::size_t workspace_allocation_count_{};
  std::size_t state_reset_count_{};
};

CudaLayerShortconvResult compute_cuda_layer_shortconv(const LoadedCudaModel& model,
                                                      const CudaLayerShortconvOptions& options,
                                                      const cubulate::cuda::DeviceBuffer& hidden);

}  // namespace cubulate::runtime
