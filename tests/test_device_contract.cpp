#include "cubulate/compute/backend.hpp"
#include "cubulate/compute/kernel_registry.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <type_traits>

namespace {

using cubulate::compute::BackendKind;
using cubulate::compute::CapabilitySet;
using cubulate::compute::DeviceId;
using cubulate::compute::DeviceTopology;
using cubulate::compute::KernelCapabilityPredicate;
using cubulate::compute::KernelRegistry;
using cubulate::compute::OpContract;
using cubulate::compute::PhysicalDevice;
using cubulate::compute::TopologyLink;
using cubulate::compute::LinkKind;

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

PhysicalDevice make_cpu_device() {
  PhysicalDevice device;
  device.id = DeviceId{BackendKind::cpu, 0, "cpu-contract", "x86_64"};
  device.name = "contract CPU";
  device.capabilities.global_memory_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
  device.capabilities.max_allocation_bytes = device.capabilities.global_memory_bytes;
  device.capabilities.max_shared_memory_bytes = 64ULL * 1024ULL;
  device.capabilities.memory_alignment_bytes = 64;
  device.capabilities.subgroup_size = 1;
  device.capabilities.max_workgroup_threads = 1;
  device.capabilities.fp16 = true;
  device.capabilities.bf16 = true;
  device.compute_units = 8;
  device.free_memory_bytes = device.capabilities.global_memory_bytes;
  return device;
}

void test_named_contracts_are_source_compatible() {
  static_assert(std::is_same_v<CapabilitySet, cubulate::compute::HardwareCapabilities>);
  static_assert(std::is_same_v<DeviceTopology, cubulate::compute::TopologyGraph>);

  CapabilitySet capabilities;
  capabilities.memory_alignment_bytes = 64;
  expect(capabilities.validate().ok(), "capability set alias failed validation");

  const auto device = make_cpu_device();
  expect(device.validate().ok(), "physical device contract failed validation");
  expect(device.stable_hash() != 0, "physical device contract hash was zero");
}

void test_device_topology_is_backend_neutral_and_order_stable() {
  const auto cpu = make_cpu_device();
  const DeviceId accelerator{BackendKind::cuda, 0, "cuda-contract", "sm86"};
  TopologyLink link;
  link.source = cpu.id;
  link.destination = accelerator;
  link.kind = LinkKind::pcie;
  link.bandwidth_bytes_per_second = 16ULL * 1024ULL * 1024ULL * 1024ULL;
  link.latency_nanoseconds = 1000;
  link.peer_access = false;

  DeviceTopology first;
  first.add_device(cpu.id);
  first.add_device(accelerator);
  first.add_link(link);

  DeviceTopology second;
  second.add_device(accelerator);
  second.add_device(cpu.id);
  second.add_link(link);

  expect(first.validate().ok(), "valid device topology was rejected");
  expect(first.stable_hash() == second.stable_hash(),
         "device topology hash depends on insertion order");
  expect(first.debug_dump().find("pcie") != std::string::npos,
         "device topology dump omitted transport link");
}

void test_kernel_registry_dispatch_consumes_capability_set() {
  const auto device = make_cpu_device();
  KernelRegistry registry;

  OpContract generic;
  generic.name = "silu.cpu.generic";
  generic.operation = "activation.silu";
  generic.capability.backend = BackendKind::cpu;
  generic.capability.architecture = "x86_64";
  generic.determinism = cubulate::compute::KernelDeterminism::deterministic;
  generic.estimated_cost = 2.0;
  generic.abi = "compute-v1";
  registry.register_kernel(generic);

  OpContract fp16;
  fp16.name = "silu.cpu.fp16";
  fp16.operation = "activation.silu";
  fp16.capability.backend = BackendKind::cpu;
  fp16.capability.architecture = "x86_64";
  fp16.capability.require_fp16 = true;
  fp16.determinism = cubulate::compute::KernelDeterminism::deterministic;
  fp16.estimated_cost = 1.0;
  fp16.priority = 5;
  fp16.abi = "compute-v1";
  registry.register_kernel(fp16);

  const auto result = registry.select("activation.silu", device);
  expect(result.found(), "kernel registry did not select a capability match");
  expect(result.selected->name == "silu.cpu.fp16",
         "kernel registry ignored CapabilitySet feature predicate");
  expect(result.candidates.size() == 2,
         "kernel dispatch diagnostics omitted a registered variant");
}

}  // namespace

int main() {
  try {
    test_named_contracts_are_source_compatible();
    test_device_topology_is_backend_neutral_and_order_stable();
    test_kernel_registry_dispatch_consumes_capability_set();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "device contract test failed: " << error.what() << '\n';
    return 1;
  }
}
