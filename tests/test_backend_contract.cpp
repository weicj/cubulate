#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

#include "cubulate/compute/backend.hpp"

namespace {

using cubulate::compute::BackendKind;
using cubulate::compute::BufferDesc;
using cubulate::compute::DeviceId;
using cubulate::compute::DeviceRegistry;
using cubulate::compute::ExecutionContext;
using cubulate::compute::ExecutionContextOptions;
using cubulate::compute::HardwareCapabilities;
using cubulate::compute::LinkKind;
using cubulate::compute::MemoryKind;
using cubulate::compute::PhysicalDevice;
using cubulate::compute::TopologyGraph;
using cubulate::compute::TopologyLink;

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

HardwareCapabilities cuda_capabilities(bool graph_capture = true) {
  HardwareCapabilities capabilities;
  capabilities.global_memory_bytes = 10ULL * 1024ULL * 1024ULL * 1024ULL;
  capabilities.max_allocation_bytes = capabilities.global_memory_bytes;
  capabilities.max_shared_memory_bytes = 100ULL * 1024ULL;
  capabilities.memory_alignment_bytes = 256;
  capabilities.subgroup_size = 32;
  capabilities.max_workgroup_threads = 1024;
  capabilities.fp16 = true;
  capabilities.bf16 = true;
  capabilities.tf32 = true;
  capabilities.int8_dot = true;
  capabilities.int4_dot = true;
  capabilities.tensor_cores = true;
  capabilities.matrix_cores = true;
  capabilities.async_alloc = true;
  capabilities.graph_capture = graph_capture;
  capabilities.concurrent_kernels = true;
  capabilities.unified_addressing = true;
  capabilities.managed_memory = true;
  capabilities.peer_access = true;
  return capabilities;
}

PhysicalDevice cuda_device(std::uint32_t ordinal, const std::string& uuid,
                           bool graph_capture = true) {
  PhysicalDevice device;
  device.id = DeviceId{BackendKind::cuda, ordinal, uuid, "sm86"};
  device.name = "test CUDA device";
  device.driver_version = "test-driver";
  device.runtime_version = "test-runtime";
  device.capabilities = cuda_capabilities(graph_capture);
  device.free_memory_bytes = device.capabilities.global_memory_bytes - 1024;
  device.compute_units = 38;
  return device;
}

void test_enum_names_and_device_id() {
  const DeviceId id{BackendKind::hip, 2, "gpu-uuid", "gfx906"};
  expect(id.valid(), "known backend device id should be valid");
  expect(id.debug_string() == "hip:2 uuid=gpu-uuid arch=gfx906",
         "device id debug string changed unexpectedly");
  expect(cubulate::compute::backend_kind_name(BackendKind::hip) == "hip",
         "backend enum name is incorrect");
  expect(cubulate::compute::memory_kind_name(MemoryKind::host_pinned) == "host_pinned",
         "memory enum name is incorrect");
  expect(cubulate::compute::link_kind_name(LinkKind::xgmi) == "xgmi",
         "link enum name is incorrect");
}

void test_capability_validation_and_hash() {
  const auto capabilities = cuda_capabilities();
  expect(capabilities.validate().ok(), "valid capability descriptor was rejected");
  expect(capabilities.stable_hash() != 0, "capability hash should not be zero");

  auto changed = capabilities;
  changed.subgroup_size = 64;
  expect(changed.stable_hash() != capabilities.stable_hash(),
         "capability hash did not change after a field changed");

  changed.memory_alignment_bytes = 3;
  expect(!changed.validate().ok(), "invalid memory alignment was accepted");
  changed = capabilities;
  changed.max_shared_memory_bytes = changed.global_memory_bytes + 1;
  expect(!changed.validate().ok(), "oversized shared memory limit was accepted");
}

void test_buffer_and_registry_contracts() {
  const auto device = cuda_device(0, "cuda-a");
  BufferDesc buffer;
  buffer.bytes = 4096;
  buffer.alignment_bytes = 256;
  buffer.memory_kind = MemoryKind::device_local;
  buffer.device = device.id;
  buffer.debug_name = "weights";
  expect(buffer.validate().ok(), "valid device buffer descriptor was rejected");
  expect(buffer.stable_hash() != 0, "buffer hash should not be zero");

  auto invalid_buffer = buffer;
  invalid_buffer.bytes = 0;
  expect(!invalid_buffer.validate().ok(), "zero-sized buffer was accepted");
  invalid_buffer = buffer;
  invalid_buffer.device = {};
  expect(!invalid_buffer.validate().ok(), "device buffer without device was accepted");

  DeviceRegistry registry;
  registry.register_device(device);
  expect(registry.size() == 1 && registry.contains(device.id),
         "registered device was not discoverable");
  expect(registry.find(device.id) != nullptr, "registry lookup failed");
  expect(registry.validate().ok(), "valid registry was rejected");
  expect(registry.debug_dump().find("cuda:0") != std::string::npos,
         "registry debug dump omitted device id");

  bool duplicate_rejected = false;
  try {
    registry.register_device(device);
  } catch (const std::invalid_argument&) {
    duplicate_rejected = true;
  }
  expect(duplicate_rejected, "duplicate device registration was accepted");
}

void test_topology_hash_is_order_independent() {
  const auto first = cuda_device(0, "cuda-a");
  const auto second = cuda_device(1, "cuda-b");
  TopologyLink link;
  link.source = first.id;
  link.destination = second.id;
  link.kind = LinkKind::pcie;
  link.bandwidth_bytes_per_second = 24ULL * 1024ULL * 1024ULL * 1024ULL;
  link.latency_nanoseconds = 1000;
  link.peer_access = true;

  TopologyGraph left;
  left.add_device(first.id);
  left.add_device(second.id);
  left.add_link(link);

  TopologyGraph right;
  right.add_device(second.id);
  right.add_device(first.id);
  right.add_link(link);
  expect(left.validate().ok() && right.validate().ok(), "valid topology was rejected");
  expect(left.stable_hash() == right.stable_hash(),
         "topology hash depends on insertion order");
  expect(left.debug_dump().find("pcie") != std::string::npos,
         "topology debug dump omitted link kind");

  bool endpoint_rejected = false;
  try {
    TopologyLink invalid = link;
    invalid.destination = DeviceId{BackendKind::cuda, 9, "missing", "sm86"};
    left.add_link(invalid);
  } catch (const std::invalid_argument&) {
    endpoint_rejected = true;
  }
  expect(endpoint_rejected, "topology link with an unknown endpoint was accepted");
}

void test_execution_context_capability_gate() {
  const auto device = cuda_device(0, "cuda-a");
  ExecutionContextOptions options;
  options.enable_graph_capture = true;
  options.enable_async_alloc = true;
  options.memory_budget_bytes = 1024 * 1024;
  options.max_inflight_submissions = 2;
  options.debug_name = "test-context";

  const ExecutionContext context(device, options);
  expect(context.validate().ok(), "valid execution context was rejected");
  expect(context.stable_hash() != 0, "execution context hash should not be zero");
  expect(context.debug_dump().find("test-context") != std::string::npos,
         "execution context debug dump omitted context name");

  bool graph_rejected = false;
  try {
    (void)ExecutionContext(cuda_device(0, "cuda-no-graph", false), options);
  } catch (const std::invalid_argument&) {
    graph_rejected = true;
  }
  expect(graph_rejected, "graph capture request bypassed capability validation");

  auto invalid_options = options;
  invalid_options.max_inflight_submissions = 0;
  expect(!invalid_options.validate(device).ok(),
         "zero in-flight submission limit was accepted");
}

}  // namespace

int main() {
  try {
    test_enum_names_and_device_id();
    test_capability_validation_and_hash();
    test_buffer_and_registry_contracts();
    test_topology_hash_is_order_independent();
    test_execution_context_capability_gate();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "backend contract test failed: " << error.what() << '\n';
    return 1;
  }
}
