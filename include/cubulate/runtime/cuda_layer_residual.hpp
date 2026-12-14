#pragma once

#include <cstddef>
#include <cstdint>

#include "cubulate/cuda/activation.hpp"
#include "cubulate/runtime/cuda_model_loader.hpp"
#include "cubulate/runtime/layer_execution_plan.hpp"
#include "cubulate/runtime/layer_shape_contract.hpp"

namespace cubulate::runtime {

struct CudaLayerResidualAddOptions {
  std::uint64_t layer_index{};
};

struct CudaLayerResidualAddResult {
  int device_index{-1};
  std::uint64_t layer_index{};
  std::uint64_t hidden_size{};
  LayerExecutionPlan plan;
  LayerShapeContract contract;
  cubulate::cuda::CudaAddF32IntoResult add;
};

CudaLayerResidualAddResult compute_cuda_layer_residual_add(
    const LoadedCudaModel& model, const CudaLayerResidualAddOptions& options,
    const cubulate::cuda::DeviceBuffer& residual, const cubulate::cuda::DeviceBuffer& update,
    cubulate::cuda::DeviceBuffer& output);

}  // namespace cubulate::runtime
