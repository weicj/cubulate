#include "cubulate/compute/backend.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace cubulate::compute {
namespace {

constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

class StableHasher final {
 public:
  void add_byte(std::uint8_t value) noexcept {
    value_ ^= value;
    value_ *= kFnvPrime;
  }

  void add_bool(bool value) noexcept { add_byte(value ? 1U : 0U); }

  void add_u32(std::uint32_t value) noexcept {
    for (int shift = 0; shift < 32; shift += 8) {
      add_byte(static_cast<std::uint8_t>((value >> shift) & 0xffU));
    }
  }

  void add_u64(std::uint64_t value) noexcept {
    for (int shift = 0; shift < 64; shift += 8) {
      add_byte(static_cast<std::uint8_t>((value >> shift) & 0xffU));
    }
  }

  void add_string(std::string_view value) noexcept {
    add_u64(static_cast<std::uint64_t>(value.size()));
    for (const auto character : value) {
      add_byte(static_cast<std::uint8_t>(character));
    }
  }

  [[nodiscard]] std::uint64_t finish() const noexcept { return value_; }

 private:
  std::uint64_t value_{kFnvOffset};
};

bool is_power_of_two(std::uint64_t value) noexcept {
  return value != 0 && (value & (value - 1)) == 0;
}

bool device_id_less(const DeviceId& left, const DeviceId& right) noexcept {
  return std::tie(left.backend, left.ordinal, left.uuid, left.architecture) <
         std::tie(right.backend, right.ordinal, right.uuid, right.architecture);
}

bool topology_link_less(const TopologyLink& left, const TopologyLink& right) noexcept {
  if (device_id_less(left.source, right.source)) {
    return true;
  }
  if (device_id_less(right.source, left.source)) {
    return false;
  }
  if (device_id_less(left.destination, right.destination)) {
    return true;
  }
  if (device_id_less(right.destination, left.destination)) {
    return false;
  }
  return std::tie(left.kind, left.bandwidth_bytes_per_second, left.latency_nanoseconds,
                  left.peer_access) <
         std::tie(right.kind, right.bandwidth_bytes_per_second, right.latency_nanoseconds,
                  right.peer_access);
}

bool same_link(const TopologyLink& left, const TopologyLink& right) noexcept {
  return left.source == right.source && left.destination == right.destination &&
         left.kind == right.kind &&
         left.bandwidth_bytes_per_second == right.bandwidth_bytes_per_second &&
         left.latency_nanoseconds == right.latency_nanoseconds &&
         left.peer_access == right.peer_access;
}

void append_report(ValidationReport& destination, const std::string& prefix,
                   const ValidationReport& source) {
  for (const auto& error : source.errors) {
    destination.errors.push_back(prefix + error);
  }
  for (const auto& warning : source.warnings) {
    destination.warnings.push_back(prefix + warning);
  }
}

void add_device_id_to_hash(StableHasher& hasher, const DeviceId& id) noexcept {
  hasher.add_byte(static_cast<std::uint8_t>(id.backend));
  hasher.add_u32(id.ordinal);
  hasher.add_string(id.uuid);
  hasher.add_string(id.architecture);
}

void add_capabilities_to_hash(StableHasher& hasher,
                              const HardwareCapabilities& capabilities) noexcept {
  hasher.add_u64(capabilities.global_memory_bytes);
  hasher.add_u64(capabilities.max_allocation_bytes);
  hasher.add_u64(capabilities.max_shared_memory_bytes);
  hasher.add_u64(capabilities.memory_alignment_bytes);
  hasher.add_u32(capabilities.subgroup_size);
  hasher.add_u32(capabilities.max_workgroup_threads);
  hasher.add_bool(capabilities.fp16);
  hasher.add_bool(capabilities.bf16);
  hasher.add_bool(capabilities.tf32);
  hasher.add_bool(capabilities.int8_dot);
  hasher.add_bool(capabilities.int4_dot);
  hasher.add_bool(capabilities.tensor_cores);
  hasher.add_bool(capabilities.matrix_cores);
  hasher.add_bool(capabilities.async_alloc);
  hasher.add_bool(capabilities.graph_capture);
  hasher.add_bool(capabilities.concurrent_kernels);
  hasher.add_bool(capabilities.unified_addressing);
  hasher.add_bool(capabilities.managed_memory);
  hasher.add_bool(capabilities.peer_access);
}

void add_buffer_to_hash(StableHasher& hasher, const BufferDesc& buffer) noexcept {
  hasher.add_u64(buffer.bytes);
  hasher.add_u64(buffer.alignment_bytes);
  hasher.add_byte(static_cast<std::uint8_t>(buffer.memory_kind));
  add_device_id_to_hash(hasher, buffer.device);
  hasher.add_bool(buffer.zero_initialized);
  hasher.add_string(buffer.debug_name);
}

void add_device_to_hash(StableHasher& hasher, const PhysicalDevice& device) noexcept {
  add_device_id_to_hash(hasher, device.id);
  hasher.add_string(device.name);
  hasher.add_string(device.driver_version);
  hasher.add_string(device.runtime_version);
  add_capabilities_to_hash(hasher, device.capabilities);
  hasher.add_u64(device.free_memory_bytes);
  hasher.add_u32(device.compute_units);
}

void add_link_to_hash(StableHasher& hasher, const TopologyLink& link) noexcept {
  add_device_id_to_hash(hasher, link.source);
  add_device_id_to_hash(hasher, link.destination);
  hasher.add_byte(static_cast<std::uint8_t>(link.kind));
  hasher.add_u64(link.bandwidth_bytes_per_second);
  hasher.add_u64(link.latency_nanoseconds);
  hasher.add_bool(link.peer_access);
}

std::string bool_string(bool value) { return value ? "true" : "false"; }

void append_report_lines(std::ostringstream& output, const ValidationReport& report) {
  if (report.errors.empty() && report.warnings.empty()) {
    output << "ok\n";
    return;
  }
  for (const auto& error : report.errors) {
    output << "error: " << error << '\n';
  }
  for (const auto& warning : report.warnings) {
    output << "warning: " << warning << '\n';
  }
}

}  // namespace

std::string_view backend_kind_name(BackendKind kind) noexcept {
  switch (kind) {
    case BackendKind::cpu:
      return "cpu";
    case BackendKind::cuda:
      return "cuda";
    case BackendKind::hip:
      return "hip";
    case BackendKind::vulkan:
      return "vulkan";
    case BackendKind::metal:
      return "metal";
    case BackendKind::sycl:
      return "sycl";
    case BackendKind::other:
      return "other";
    case BackendKind::unknown:
      return "unknown";
  }
  return "unknown";
}

std::string_view memory_kind_name(MemoryKind kind) noexcept {
  switch (kind) {
    case MemoryKind::device_local:
      return "device_local";
    case MemoryKind::host_pageable:
      return "host_pageable";
    case MemoryKind::host_pinned:
      return "host_pinned";
    case MemoryKind::unified:
      return "unified";
    case MemoryKind::managed:
      return "managed";
    case MemoryKind::peer:
      return "peer";
  }
  return "unknown";
}

std::string_view link_kind_name(LinkKind kind) noexcept {
  switch (kind) {
    case LinkKind::host:
      return "host";
    case LinkKind::pcie:
      return "pcie";
    case LinkKind::nvlink:
      return "nvlink";
    case LinkKind::xgmi:
      return "xgmi";
    case LinkKind::same_device:
      return "same_device";
    case LinkKind::unknown:
      return "unknown";
  }
  return "unknown";
}

bool DeviceId::valid() const noexcept { return backend != BackendKind::unknown; }

std::string DeviceId::debug_string() const {
  std::ostringstream output;
  output << backend_kind_name(backend) << ':' << ordinal;
  if (!uuid.empty()) {
    output << " uuid=" << uuid;
  }
  if (!architecture.empty()) {
    output << " arch=" << architecture;
  }
  return output.str();
}

bool operator==(const DeviceId& left, const DeviceId& right) noexcept {
  return left.backend == right.backend && left.ordinal == right.ordinal && left.uuid == right.uuid &&
         left.architecture == right.architecture;
}

std::size_t DeviceIdHash::operator()(const DeviceId& id) const noexcept {
  return static_cast<std::size_t>(stable_hash(id));
}

std::string ValidationReport::debug_string() const {
  std::ostringstream output;
  append_report_lines(output, *this);
  return output.str();
}

ValidationReport HardwareCapabilities::validate() const {
  ValidationReport report;
  if (memory_alignment_bytes == 0 || !is_power_of_two(memory_alignment_bytes)) {
    report.errors.emplace_back("memory_alignment_bytes must be a non-zero power of two");
  }
  if (max_allocation_bytes != 0 && global_memory_bytes != 0 &&
      max_allocation_bytes > global_memory_bytes) {
    report.errors.emplace_back("max_allocation_bytes exceeds global_memory_bytes");
  }
  if (max_shared_memory_bytes != 0 && global_memory_bytes != 0 &&
      max_shared_memory_bytes > global_memory_bytes) {
    report.errors.emplace_back("max_shared_memory_bytes exceeds global_memory_bytes");
  }
  if (subgroup_size != 0 && max_workgroup_threads != 0 &&
      subgroup_size > max_workgroup_threads) {
    report.errors.emplace_back("subgroup_size exceeds max_workgroup_threads");
  }
  if (global_memory_bytes == 0) {
    report.warnings.emplace_back("global_memory_bytes was not reported");
  }
  if (subgroup_size == 0) {
    report.warnings.emplace_back("subgroup_size was not reported");
  }
  if (int4_dot && !int8_dot) {
    report.warnings.emplace_back("int4_dot is enabled while int8_dot is disabled");
  }
  return report;
}

std::uint64_t HardwareCapabilities::stable_hash() const noexcept {
  return cubulate::compute::stable_hash(*this);
}

std::string HardwareCapabilities::debug_dump() const {
  std::ostringstream output;
  output << "global_memory_bytes=" << global_memory_bytes << '\n'
         << "max_allocation_bytes=" << max_allocation_bytes << '\n'
         << "max_shared_memory_bytes=" << max_shared_memory_bytes << '\n'
         << "memory_alignment_bytes=" << memory_alignment_bytes << '\n'
         << "subgroup_size=" << subgroup_size << '\n'
         << "max_workgroup_threads=" << max_workgroup_threads << '\n'
         << "fp16=" << bool_string(fp16) << " bf16=" << bool_string(bf16)
         << " tf32=" << bool_string(tf32) << '\n'
         << "int8_dot=" << bool_string(int8_dot) << " int4_dot=" << bool_string(int4_dot)
         << " tensor_cores=" << bool_string(tensor_cores)
         << " matrix_cores=" << bool_string(matrix_cores) << '\n'
         << "async_alloc=" << bool_string(async_alloc)
         << " graph_capture=" << bool_string(graph_capture)
         << " concurrent_kernels=" << bool_string(concurrent_kernels) << '\n'
         << "unified_addressing=" << bool_string(unified_addressing)
         << " managed_memory=" << bool_string(managed_memory)
         << " peer_access=" << bool_string(peer_access) << '\n'
         << "stable_hash=" << stable_hash() << '\n'
         << "validation:\n";
  append_report_lines(output, validate());
  return output.str();
}

ValidationReport BufferDesc::validate() const {
  ValidationReport report;
  if (bytes == 0) {
    report.errors.emplace_back("bytes must be greater than zero");
  }
  if (alignment_bytes == 0 || !is_power_of_two(alignment_bytes)) {
    report.errors.emplace_back("alignment_bytes must be a non-zero power of two");
  }
  if ((memory_kind == MemoryKind::device_local || memory_kind == MemoryKind::peer ||
       memory_kind == MemoryKind::unified || memory_kind == MemoryKind::managed) &&
      !device.valid()) {
    report.errors.emplace_back("device_local, peer, unified, and managed buffers require a device");
  }
  if (debug_name.empty()) {
    report.warnings.emplace_back("debug_name was not provided");
  }
  return report;
}

std::uint64_t BufferDesc::stable_hash() const noexcept {
  return cubulate::compute::stable_hash(*this);
}

std::string BufferDesc::debug_dump() const {
  std::ostringstream output;
  output << "bytes=" << bytes << " alignment_bytes=" << alignment_bytes
         << " memory_kind=" << memory_kind_name(memory_kind)
         << " device=" << device.debug_string()
         << " zero_initialized=" << bool_string(zero_initialized) << '\n'
         << "debug_name=" << debug_name << '\n'
         << "stable_hash=" << stable_hash() << '\n'
         << "validation:\n";
  append_report_lines(output, validate());
  return output.str();
}

ValidationReport PhysicalDevice::validate() const {
  ValidationReport report = capabilities.validate();
  if (!id.valid()) {
    report.errors.emplace_back("device id has an unknown backend");
  }
  if (free_memory_bytes != 0 && capabilities.global_memory_bytes != 0 &&
      free_memory_bytes > capabilities.global_memory_bytes) {
    report.errors.emplace_back("free_memory_bytes exceeds global_memory_bytes");
  }
  if (name.empty()) {
    report.warnings.emplace_back("device name was not provided");
  }
  return report;
}

std::uint64_t PhysicalDevice::stable_hash() const noexcept {
  return cubulate::compute::stable_hash(*this);
}

std::string PhysicalDevice::debug_dump() const {
  std::ostringstream output;
  output << "id=" << id.debug_string() << '\n'
         << "name=" << name << '\n'
         << "driver_version=" << driver_version << '\n'
         << "runtime_version=" << runtime_version << '\n'
         << "free_memory_bytes=" << free_memory_bytes << '\n'
         << "compute_units=" << compute_units << '\n'
         << "stable_hash=" << stable_hash() << '\n'
         << "capabilities:\n"
         << capabilities.debug_dump()
         << "validation:\n";
  append_report_lines(output, validate());
  return output.str();
}

void DeviceRegistry::register_device(PhysicalDevice device) {
  const auto report = device.validate();
  if (!report.ok()) {
    throw std::invalid_argument("cannot register invalid physical device: " +
                                report.debug_string());
  }
  if (contains(device.id)) {
    throw std::invalid_argument("physical device is already registered: " +
                                device.id.debug_string());
  }
  devices_.push_back(std::move(device));
}

void DeviceRegistry::clear() noexcept { devices_.clear(); }

bool DeviceRegistry::contains(const DeviceId& id) const noexcept { return find(id) != nullptr; }

const PhysicalDevice* DeviceRegistry::find(const DeviceId& id) const noexcept {
  const auto found = std::find_if(devices_.begin(), devices_.end(),
                                  [&](const PhysicalDevice& device) { return device.id == id; });
  return found == devices_.end() ? nullptr : &*found;
}

ValidationReport DeviceRegistry::validate() const {
  ValidationReport report;
  for (std::size_t index = 0; index < devices_.size(); ++index) {
    append_report(report, "device[" + std::to_string(index) + "]: ", devices_[index].validate());
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (devices_[previous].id == devices_[index].id) {
        report.errors.push_back("device[" + std::to_string(index) +
                               "]: duplicate device id");
      }
    }
  }
  if (devices_.empty()) {
    report.warnings.emplace_back("device registry is empty");
  }
  return report;
}

std::uint64_t DeviceRegistry::stable_hash() const noexcept {
  std::vector<const PhysicalDevice*> sorted;
  sorted.reserve(devices_.size());
  for (const auto& device : devices_) {
    sorted.push_back(&device);
  }
  std::sort(sorted.begin(), sorted.end(),
            [](const PhysicalDevice* left, const PhysicalDevice* right) {
              return device_id_less(left->id, right->id);
            });

  StableHasher hasher;
  hasher.add_u64(static_cast<std::uint64_t>(sorted.size()));
  for (const auto* device : sorted) {
    add_device_to_hash(hasher, *device);
  }
  return hasher.finish();
}

std::string DeviceRegistry::debug_dump() const {
  std::vector<const PhysicalDevice*> sorted;
  sorted.reserve(devices_.size());
  for (const auto& device : devices_) {
    sorted.push_back(&device);
  }
  std::sort(sorted.begin(), sorted.end(),
            [](const PhysicalDevice* left, const PhysicalDevice* right) {
              return device_id_less(left->id, right->id);
            });

  std::ostringstream output;
  output << "devices=" << sorted.size() << " stable_hash=" << stable_hash() << '\n';
  for (const auto* device : sorted) {
    output << "- " << device->debug_dump();
  }
  output << "validation:\n";
  append_report_lines(output, validate());
  return output.str();
}

ValidationReport TopologyLink::validate() const {
  ValidationReport report;
  if (!source.valid() || !destination.valid()) {
    report.errors.emplace_back("topology link endpoints must have known backends");
  }
  if (source == destination) {
    report.errors.emplace_back("topology link cannot connect a device to itself");
  }
  if (kind == LinkKind::unknown) {
    report.warnings.emplace_back("topology link kind was not reported");
  }
  if (bandwidth_bytes_per_second == 0) {
    report.warnings.emplace_back("topology link bandwidth was not reported");
  }
  if (latency_nanoseconds == 0) {
    report.warnings.emplace_back("topology link latency was not reported");
  }
  return report;
}

std::uint64_t TopologyLink::stable_hash() const noexcept {
  StableHasher hasher;
  add_link_to_hash(hasher, *this);
  return hasher.finish();
}

std::string TopologyLink::debug_dump() const {
  std::ostringstream output;
  output << source.debug_string() << " -> " << destination.debug_string()
         << " kind=" << link_kind_name(kind)
         << " bandwidth_bytes_per_second=" << bandwidth_bytes_per_second
         << " latency_nanoseconds=" << latency_nanoseconds
         << " peer_access=" << bool_string(peer_access)
         << " stable_hash=" << stable_hash() << '\n';
  return output.str();
}

void TopologyGraph::add_device(DeviceId id) {
  if (!id.valid()) {
    throw std::invalid_argument("cannot add an invalid topology device");
  }
  if (std::find(devices_.begin(), devices_.end(), id) == devices_.end()) {
    devices_.push_back(std::move(id));
  }
}

void TopologyGraph::add_link(TopologyLink link) {
  const auto report = link.validate();
  if (!report.ok()) {
    throw std::invalid_argument("cannot add invalid topology link: " + report.debug_string());
  }
  if (std::find(devices_.begin(), devices_.end(), link.source) == devices_.end() ||
      std::find(devices_.begin(), devices_.end(), link.destination) == devices_.end()) {
    throw std::invalid_argument("topology link endpoints must be added before the link");
  }
  if (std::find_if(links_.begin(), links_.end(),
                   [&](const TopologyLink& current) { return same_link(current, link); }) !=
      links_.end()) {
    throw std::invalid_argument("topology link is already registered");
  }
  links_.push_back(std::move(link));
}

void TopologyGraph::clear() noexcept {
  devices_.clear();
  links_.clear();
}

ValidationReport TopologyGraph::validate() const {
  ValidationReport report;
  for (std::size_t index = 0; index < devices_.size(); ++index) {
    if (!devices_[index].valid()) {
      report.errors.push_back("device[" + std::to_string(index) + "]: invalid device id");
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (devices_[previous] == devices_[index]) {
        report.errors.push_back("device[" + std::to_string(index) + "]: duplicate device id");
      }
    }
  }
  for (std::size_t index = 0; index < links_.size(); ++index) {
    append_report(report, "link[" + std::to_string(index) + "]: ", links_[index].validate());
    if (std::find(devices_.begin(), devices_.end(), links_[index].source) == devices_.end() ||
        std::find(devices_.begin(), devices_.end(), links_[index].destination) == devices_.end()) {
      report.errors.push_back("link[" + std::to_string(index) +
                             "]: endpoint is absent from topology device set");
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (same_link(links_[previous], links_[index])) {
        report.errors.push_back("link[" + std::to_string(index) + "]: duplicate link");
      }
    }
  }
  return report;
}

std::uint64_t TopologyGraph::stable_hash() const noexcept {
  std::vector<DeviceId> sorted_devices = devices_;
  std::sort(sorted_devices.begin(), sorted_devices.end(), device_id_less);
  std::vector<TopologyLink> sorted_links = links_;
  std::sort(sorted_links.begin(), sorted_links.end(), topology_link_less);

  StableHasher hasher;
  hasher.add_u64(static_cast<std::uint64_t>(sorted_devices.size()));
  for (const auto& device : sorted_devices) {
    add_device_id_to_hash(hasher, device);
  }
  hasher.add_u64(static_cast<std::uint64_t>(sorted_links.size()));
  for (const auto& link : sorted_links) {
    add_link_to_hash(hasher, link);
  }
  return hasher.finish();
}

std::string TopologyGraph::debug_dump() const {
  std::vector<DeviceId> sorted_devices = devices_;
  std::sort(sorted_devices.begin(), sorted_devices.end(), device_id_less);
  std::vector<TopologyLink> sorted_links = links_;
  std::sort(sorted_links.begin(), sorted_links.end(), topology_link_less);

  std::ostringstream output;
  output << "devices=" << sorted_devices.size() << " links=" << sorted_links.size()
         << " stable_hash=" << stable_hash() << '\n';
  for (const auto& device : sorted_devices) {
    output << "device: " << device.debug_string() << '\n';
  }
  for (const auto& link : sorted_links) {
    output << "link: " << link.debug_dump();
  }
  output << "validation:\n";
  append_report_lines(output, validate());
  return output.str();
}

ValidationReport ExecutionContextOptions::validate(const PhysicalDevice& device) const {
  ValidationReport report;
  if (max_inflight_submissions == 0) {
    report.errors.emplace_back("max_inflight_submissions must be greater than zero");
  }
  if (enable_graph_capture && !device.capabilities.graph_capture) {
    report.errors.emplace_back("graph capture was requested but the device does not support it");
  }
  if (enable_async_alloc && !device.capabilities.async_alloc) {
    report.errors.emplace_back("async allocation was requested but the device does not support it");
  }
  if (memory_budget_bytes != 0 && device.capabilities.global_memory_bytes != 0 &&
      memory_budget_bytes > device.capabilities.global_memory_bytes) {
    report.errors.emplace_back("memory_budget_bytes exceeds device global memory");
  }
  if (default_memory_kind == MemoryKind::peer) {
    report.errors.emplace_back("peer memory cannot be the default context allocation kind");
  }
  if (debug_name.empty()) {
    report.warnings.emplace_back("debug_name was not provided");
  }
  return report;
}

std::uint64_t ExecutionContextOptions::stable_hash() const noexcept {
  return cubulate::compute::stable_hash(*this);
}

std::string ExecutionContextOptions::debug_dump() const {
  std::ostringstream output;
  output << "enable_async_submission=" << bool_string(enable_async_submission)
         << " enable_graph_capture=" << bool_string(enable_graph_capture)
         << " enable_async_alloc=" << bool_string(enable_async_alloc) << '\n'
         << "memory_budget_bytes=" << memory_budget_bytes
         << " max_inflight_submissions=" << max_inflight_submissions
         << " default_memory_kind=" << memory_kind_name(default_memory_kind) << '\n'
         << "debug_name=" << debug_name << " stable_hash=" << stable_hash() << '\n';
  return output.str();
}

ExecutionContext::ExecutionContext(PhysicalDevice device, ExecutionContextOptions options)
    : device_(std::move(device)), options_(std::move(options)) {
  const auto report = validate();
  if (!report.ok()) {
    throw std::invalid_argument("cannot create invalid execution context: " +
                                report.debug_string());
  }
}

ValidationReport ExecutionContext::validate() const {
  ValidationReport report = device_.validate();
  append_report(report, "options: ", options_.validate(device_));
  return report;
}

std::uint64_t ExecutionContext::stable_hash() const noexcept {
  StableHasher hasher;
  add_device_to_hash(hasher, device_);
  hasher.add_u64(options_.stable_hash());
  return hasher.finish();
}

std::string ExecutionContext::debug_dump() const {
  std::ostringstream output;
  output << "execution_context stable_hash=" << stable_hash() << '\n'
         << "device:\n"
         << device_.debug_dump()
         << "options:\n"
         << options_.debug_dump()
         << "validation:\n";
  append_report_lines(output, validate());
  return output.str();
}

std::uint64_t stable_hash(const DeviceId& id) noexcept {
  StableHasher hasher;
  add_device_id_to_hash(hasher, id);
  return hasher.finish();
}

std::uint64_t stable_hash(const HardwareCapabilities& capabilities) noexcept {
  StableHasher hasher;
  add_capabilities_to_hash(hasher, capabilities);
  return hasher.finish();
}

std::uint64_t stable_hash(const BufferDesc& buffer) noexcept {
  StableHasher hasher;
  add_buffer_to_hash(hasher, buffer);
  return hasher.finish();
}

std::uint64_t stable_hash(const PhysicalDevice& device) noexcept {
  StableHasher hasher;
  add_device_to_hash(hasher, device);
  return hasher.finish();
}

std::uint64_t stable_hash(const TopologyGraph& topology) noexcept {
  return topology.stable_hash();
}

std::uint64_t stable_hash(const ExecutionContextOptions& options) noexcept {
  StableHasher hasher;
  hasher.add_bool(options.enable_async_submission);
  hasher.add_bool(options.enable_graph_capture);
  hasher.add_bool(options.enable_async_alloc);
  hasher.add_u64(options.memory_budget_bytes);
  hasher.add_u32(options.max_inflight_submissions);
  hasher.add_byte(static_cast<std::uint8_t>(options.default_memory_kind));
  hasher.add_string(options.debug_name);
  return hasher.finish();
}

}  // namespace cubulate::compute
