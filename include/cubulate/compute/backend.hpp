#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cubulate::compute {

enum class BackendKind : std::uint8_t {
  unknown = 0,
  cpu,
  cuda,
  hip,
  vulkan,
  metal,
  sycl,
  other,
};

enum class MemoryKind : std::uint8_t {
  device_local = 0,
  host_pageable,
  host_pinned,
  unified,
  managed,
  peer,
};

enum class LinkKind : std::uint8_t {
  unknown = 0,
  host,
  pcie,
  nvlink,
  xgmi,
  same_device,
};

[[nodiscard]] std::string_view backend_kind_name(BackendKind kind) noexcept;
[[nodiscard]] std::string_view memory_kind_name(MemoryKind kind) noexcept;
[[nodiscard]] std::string_view link_kind_name(LinkKind kind) noexcept;

struct DeviceId {
  BackendKind backend{BackendKind::unknown};
  std::uint32_t ordinal{};
  std::string uuid;
  std::string architecture;

  [[nodiscard]] bool valid() const noexcept;
  [[nodiscard]] std::string debug_string() const;

  friend bool operator==(const DeviceId& left, const DeviceId& right) noexcept;
  friend bool operator!=(const DeviceId& left, const DeviceId& right) noexcept {
    return !(left == right);
  }
};

struct DeviceIdHash {
  [[nodiscard]] std::size_t operator()(const DeviceId& id) const noexcept;
};

struct ValidationReport {
  std::vector<std::string> errors;
  std::vector<std::string> warnings;

  [[nodiscard]] bool ok() const noexcept { return errors.empty(); }
  [[nodiscard]] std::string debug_string() const;
};

struct HardwareCapabilities {
  // A zero limit means that the backend did not report the limit.
  std::uint64_t global_memory_bytes{};
  std::uint64_t max_allocation_bytes{};
  std::uint64_t max_shared_memory_bytes{};
  std::uint64_t memory_alignment_bytes{1};
  std::uint32_t subgroup_size{};
  std::uint32_t max_workgroup_threads{};

  bool fp16{};
  bool bf16{};
  bool tf32{};
  bool int8_dot{};
  bool int4_dot{};
  bool tensor_cores{};
  bool matrix_cores{};
  bool async_alloc{};
  bool graph_capture{};
  bool concurrent_kernels{};
  bool unified_addressing{};
  bool managed_memory{};
  bool peer_access{};

  [[nodiscard]] ValidationReport validate() const;
  [[nodiscard]] std::uint64_t stable_hash() const noexcept;
  [[nodiscard]] std::string debug_dump() const;
};

// Backend-neutral capability contract name.  HardwareCapabilities remains a
// source-compatible alias while callers migrate to the architecture-neutral
// vocabulary used by planners and KernelRegistry.
using CapabilitySet = HardwareCapabilities;

struct BufferDesc {
  std::uint64_t bytes{};
  std::uint64_t alignment_bytes{1};
  MemoryKind memory_kind{MemoryKind::device_local};
  DeviceId device;
  bool zero_initialized{};
  std::string debug_name;

  [[nodiscard]] ValidationReport validate() const;
  [[nodiscard]] std::uint64_t stable_hash() const noexcept;
  [[nodiscard]] std::string debug_dump() const;
};

struct PhysicalDevice {
  DeviceId id;
  std::string name;
  std::string driver_version;
  std::string runtime_version;
  HardwareCapabilities capabilities;
  std::uint64_t free_memory_bytes{};
  std::uint32_t compute_units{};

  [[nodiscard]] ValidationReport validate() const;
  [[nodiscard]] std::uint64_t stable_hash() const noexcept;
  [[nodiscard]] std::string debug_dump() const;
};

class DeviceRegistry final {
 public:
  DeviceRegistry() = default;

  void register_device(PhysicalDevice device);
  void clear() noexcept;

  [[nodiscard]] std::size_t size() const noexcept { return devices_.size(); }
  [[nodiscard]] bool empty() const noexcept { return devices_.empty(); }
  [[nodiscard]] bool contains(const DeviceId& id) const noexcept;
  [[nodiscard]] const PhysicalDevice* find(const DeviceId& id) const noexcept;
  [[nodiscard]] const std::vector<PhysicalDevice>& devices() const noexcept { return devices_; }

  [[nodiscard]] ValidationReport validate() const;
  [[nodiscard]] std::uint64_t stable_hash() const noexcept;
  [[nodiscard]] std::string debug_dump() const;

 private:
  std::vector<PhysicalDevice> devices_;
};

struct TopologyLink {
  DeviceId source;
  DeviceId destination;
  LinkKind kind{LinkKind::unknown};
  std::uint64_t bandwidth_bytes_per_second{};
  std::uint64_t latency_nanoseconds{};
  bool peer_access{};

  [[nodiscard]] ValidationReport validate() const;
  [[nodiscard]] std::uint64_t stable_hash() const noexcept;
  [[nodiscard]] std::string debug_dump() const;
};

class TopologyGraph final {
 public:
  void add_device(DeviceId id);
  void add_link(TopologyLink link);
  void clear() noexcept;

  [[nodiscard]] const std::vector<DeviceId>& devices() const noexcept { return devices_; }
  [[nodiscard]] const std::vector<TopologyLink>& links() const noexcept { return links_; }

  [[nodiscard]] ValidationReport validate() const;
  [[nodiscard]] std::uint64_t stable_hash() const noexcept;
  [[nodiscard]] std::string debug_dump() const;

 private:
  std::vector<DeviceId> devices_;
  std::vector<TopologyLink> links_;
};

// A topology is a graph of physical devices and transport links.  Keep the
// historical TopologyGraph name available while the planner adopts the
// backend-neutral DeviceTopology vocabulary.
using DeviceTopology = TopologyGraph;

struct ExecutionContextOptions {
  bool enable_async_submission{true};
  bool enable_graph_capture{};
  bool enable_async_alloc{};
  std::uint64_t memory_budget_bytes{};
  std::uint32_t max_inflight_submissions{1};
  MemoryKind default_memory_kind{MemoryKind::device_local};
  std::string debug_name;

  [[nodiscard]] ValidationReport validate(const PhysicalDevice& device) const;
  [[nodiscard]] std::uint64_t stable_hash() const noexcept;
  [[nodiscard]] std::string debug_dump() const;
};

// Phase 1 is deliberately a host-only descriptor.  Backend implementations
// can attach native streams, allocators, and handles in a later phase without
// exposing CUDA/HIP/Vulkan headers to model planning or scheduling code.
class ExecutionContext final {
 public:
  ExecutionContext(PhysicalDevice device, ExecutionContextOptions options = {});

  [[nodiscard]] const PhysicalDevice& device() const noexcept { return device_; }
  [[nodiscard]] const ExecutionContextOptions& options() const noexcept { return options_; }
  [[nodiscard]] ValidationReport validate() const;
  [[nodiscard]] std::uint64_t stable_hash() const noexcept;
  [[nodiscard]] std::string debug_dump() const;

 private:
  PhysicalDevice device_;
  ExecutionContextOptions options_;
};

[[nodiscard]] std::uint64_t stable_hash(const DeviceId& id) noexcept;
[[nodiscard]] std::uint64_t stable_hash(const HardwareCapabilities& capabilities) noexcept;
[[nodiscard]] std::uint64_t stable_hash(const BufferDesc& buffer) noexcept;
[[nodiscard]] std::uint64_t stable_hash(const PhysicalDevice& device) noexcept;
[[nodiscard]] std::uint64_t stable_hash(const TopologyGraph& topology) noexcept;
[[nodiscard]] std::uint64_t stable_hash(const ExecutionContextOptions& options) noexcept;

}  // namespace cubulate::compute
