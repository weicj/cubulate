#pragma once

#include <cstdint>
#include <string>

#include "cubulate/compute/backend_runtime.hpp"
#include "cubulate/compute/kernel_registry.hpp"

namespace cubulate::runtime {

// The route is selected once for a prepared CUDA session.  It owns no native
// CUDA handles; it is a capability/ABI decision that the executor can safely
// consume without re-reading device properties in every kernel launch.
struct CudaExecutionRoute {
  compute::PhysicalDevice device;
  compute::KernelRegistry kernels;
  compute::KernelSelectionResult int8_kv_attention;
  compute::KernelSelectionResult graph_capture;

  [[nodiscard]] bool valid() const noexcept;
  [[nodiscard]] bool flash_mma_available() const noexcept;
  [[nodiscard]] bool graph_capture_available() const noexcept;
  [[nodiscard]] std::string selected_int8_kv_kernel() const;
  [[nodiscard]] std::string selected_graph_kernel() const;
  [[nodiscard]] std::uint64_t stable_hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
};

// Discover the requested CUDA device and select backend variants through the
// backend-neutral KernelRegistry.  The registry deliberately contains both a
// Flash-MMA candidate and a DP4A fallback so SM86 and SM61 produce an
// auditable, deterministic decision instead of a scattered capability branch.
[[nodiscard]] CudaExecutionRoute discover_cuda_execution_route(int device_index);

}  // namespace cubulate::runtime
