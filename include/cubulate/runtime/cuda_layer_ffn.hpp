#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cubulate/cuda/activation.hpp"
#include "cubulate/cuda/linear.hpp"
#include "cubulate/runtime/cuda_model_loader.hpp"
#include "cubulate/runtime/layer_execution_plan.hpp"
#include "cubulate/runtime/layer_shape_contract.hpp"
#include "cubulate/runtime/layer_workspace.hpp"

namespace cubulate::runtime {

struct CudaLayerFfnOptions {
  std::uint64_t layer_index{};
};

struct CudaLayerFfnTensorState {
  std::string tensor_name;
  std::string role;
  std::string type_name;
  std::uint32_t ggml_type{};
  std::vector<std::uint64_t> dimensions;
  std::size_t loaded_tensor_index{};
  std::uint64_t resident_buffer_bytes{};
  std::size_t required_encoded_bytes{};
  std::string source{"cuda_resident_kquant_f32"};
  std::string int8_repack_cache_path;
  bool int8_repack_cache_used{};
};

struct CudaLayerFfnWorkspaceState {
  std::string name;
  std::uint64_t allocated_bytes{};
};

struct CudaLayerFfnResult {
  int device_index{-1};
  std::uint64_t layer_index{};
  std::uint64_t hidden_size{};
  std::uint64_t ffn_intermediate_size{};
  std::string source{"cuda_resident_kquant_f32"};
  bool int8_runtime_ready{};
  bool input_rmsnorm_int8_fused{};
  std::string int8_repack_cache_path;
  bool int8_repack_cache_used{};
  std::string execution_format;
  LayerExecutionPlan plan;
  LayerShapeContract contract;
  LayerWorkspace workspace;
  CudaLayerFfnTensorState gate;
  CudaLayerFfnTensorState up;
  CudaLayerFfnTensorState down;
  CudaLayerFfnWorkspaceState gate_workspace;
  CudaLayerFfnWorkspaceState up_workspace;
  CudaLayerFfnWorkspaceState fused_workspace;
  CudaLayerFfnWorkspaceState output_workspace;
  cubulate::cuda::CudaKQuantMatvecIntoResult gate_projection;
  cubulate::cuda::CudaKQuantMatvecIntoResult up_projection;
  cubulate::cuda::CudaSiluGateIntoResult fuse;
  cubulate::cuda::CudaKQuantMatvecIntoResult down_projection;
};

CudaLayerFfnResult compute_cuda_layer_ffn(const LoadedCudaModel& model,
                                          const CudaLayerFfnOptions& options,
                                          const cubulate::cuda::DeviceBuffer& hidden);

}  // namespace cubulate::runtime
