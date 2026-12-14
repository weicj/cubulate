#include "cubulate/runtime/layer_workspace.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <utility>

namespace cubulate::runtime {
namespace {

void add_bytes(std::uint64_t& target, std::uint64_t value, const std::string& context) {
  if (value > std::numeric_limits<std::uint64_t>::max() - target) {
    throw std::runtime_error(context + " overflow");
  }
  target += value;
}

}  // namespace

LayerWorkspace allocate_layer_workspace(const LayerShapeContract& contract, int device_index) {
  LayerWorkspace workspace;
  workspace.contract = contract;
  workspace.device_index = device_index;
  workspace.requested = true;

  if (device_index < 0) {
    throw std::runtime_error("layer workspace device index must be non-negative");
  }

  const auto start = std::chrono::steady_clock::now();
  workspace.buffers.reserve(contract.temp_buffers.size());

  for (const auto& planned : contract.temp_buffers) {
    if (planned.bytes == 0) {
      throw std::runtime_error("layer workspace buffer size must be greater than zero: " +
                               planned.name);
    }
    if (planned.bytes > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
      throw std::runtime_error("layer workspace buffer is too large for this platform: " +
                               planned.name);
    }

    LayerWorkspaceBuffer buffer;
    buffer.name = planned.name;
    buffer.purpose = planned.purpose;
    buffer.element_type = planned.element_type;
    buffer.dimensions = planned.dimensions;
    buffer.element_count = planned.element_count;
    buffer.planned_bytes = planned.bytes;
    buffer.buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
        static_cast<std::size_t>(planned.bytes), device_index);
    buffer.device_index = buffer.buffer->device_index();
    buffer.allocated_bytes = static_cast<std::uint64_t>(buffer.buffer->size_bytes());

    ++workspace.stats.buffer_count;
    add_bytes(workspace.stats.planned_bytes_total, buffer.planned_bytes,
              "layer workspace planned bytes");
    add_bytes(workspace.stats.allocated_bytes_total, buffer.allocated_bytes,
              "layer workspace allocated bytes");
    workspace.stats.max_buffer_bytes =
        std::max(workspace.stats.max_buffer_bytes, buffer.allocated_bytes);
    workspace.buffers.push_back(std::move(buffer));
  }

  const auto end = std::chrono::steady_clock::now();
  workspace.stats.allocation_wall_ms =
      std::chrono::duration<double, std::milli>(end - start).count();
  workspace.allocated = workspace.stats.buffer_count == contract.temp_buffers.size() &&
                        workspace.stats.allocated_bytes_total ==
                            workspace.stats.planned_bytes_total;
  workspace.workspace_ready = workspace.allocated && contract.layer_shape_contract_ready;
  return workspace;
}

}  // namespace cubulate::runtime
