#pragma once

#include <cstddef>
#include <cstdint>

#include "nexa/cuda/activation.hpp"
#include "nexa/runtime/cuda_model_loader.hpp"
#include "nexa/runtime/layer_execution_plan.hpp"
#include "nexa/runtime/layer_shape_contract.hpp"

namespace nexa::runtime {

struct CudaLayerResidualAddOptions {
  std::uint64_t layer_index{};
};

struct CudaLayerResidualAddResult {
  int device_index{-1};
  std::uint64_t layer_index{};
  std::uint64_t hidden_size{};
  LayerExecutionPlan plan;
  LayerShapeContract contract;
  nexa::cuda::CudaAddF32IntoResult add;
};

CudaLayerResidualAddResult compute_cuda_layer_residual_add(
    const LoadedCudaModel& model, const CudaLayerResidualAddOptions& options,
    const nexa::cuda::DeviceBuffer& residual, const nexa::cuda::DeviceBuffer& update,
    nexa::cuda::DeviceBuffer& output);

}  // namespace nexa::runtime
