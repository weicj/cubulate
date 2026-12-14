#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "cubulate/cuda/buffer.hpp"
#include "cubulate/runtime/layer_shape_contract.hpp"

namespace cubulate::runtime {

struct LayerWorkspaceBuffer {
  std::string name;
  std::string purpose;
  std::string element_type;
  std::vector<std::uint64_t> dimensions;
  std::uint64_t element_count{};
  std::uint64_t planned_bytes{};
  std::uint64_t allocated_bytes{};
  int device_index{-1};
  std::unique_ptr<cubulate::cuda::DeviceBuffer> buffer;
};

struct LayerWorkspaceStats {
  std::size_t buffer_count{};
  std::uint64_t planned_bytes_total{};
  std::uint64_t allocated_bytes_total{};
  std::uint64_t max_buffer_bytes{};
  double allocation_wall_ms{};
};

struct LayerWorkspace {
  LayerShapeContract contract;
  int device_index{-1};
  bool requested{};
  bool allocated{};
  bool workspace_ready{};
  LayerWorkspaceStats stats;
  std::vector<LayerWorkspaceBuffer> buffers;
};

LayerWorkspace allocate_layer_workspace(const LayerShapeContract& contract, int device_index);

}  // namespace cubulate::runtime
