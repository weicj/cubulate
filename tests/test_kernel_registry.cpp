#include "cubulate/compute/kernel_registry.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using cubulate::compute::BackendKind;
using cubulate::compute::DeviceId;
using cubulate::compute::HardwareCapabilities;
using cubulate::compute::KernelCapabilityPredicate;
using cubulate::compute::KernelDeterminism;
using cubulate::compute::KernelRegistry;
using cubulate::compute::KernelSelectionOptions;
using cubulate::compute::OpContract;
using cubulate::compute::PhysicalDevice;

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

PhysicalDevice cpu_device() {
  PhysicalDevice device;
  device.id = DeviceId{BackendKind::cpu, 0, "host-0", "x86_64"};
  device.name = "contract CPU";
  device.capabilities.global_memory_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
  device.capabilities.max_allocation_bytes = device.capabilities.global_memory_bytes;
  device.capabilities.max_shared_memory_bytes = 64ULL * 1024ULL;
  device.capabilities.memory_alignment_bytes = 64;
  device.capabilities.subgroup_size = 1;
  device.capabilities.max_workgroup_threads = 1;
  device.capabilities.fp16 = true;
  device.capabilities.bf16 = true;
  device.compute_units = 16;
  device.free_memory_bytes = device.capabilities.global_memory_bytes;
  return device;
}

KernelCapabilityPredicate cpu_predicate() {
  KernelCapabilityPredicate predicate;
  predicate.backend = BackendKind::cpu;
  predicate.architecture = "x86_64";
  predicate.min_global_memory_bytes = 1024;
  return predicate;
}

OpContract make_kernel(std::string name, double cost, std::uint32_t priority) {
  OpContract contract;
  contract.name = std::move(name);
  contract.operation = "matmul";
  contract.capability = cpu_predicate();
  contract.determinism = KernelDeterminism::deterministic;
  contract.estimated_cost = cost;
  contract.priority = priority;
  contract.abi = "cpu-v1";
  return contract;
}

void test_multiple_variants_select_by_priority_then_cost() {
  const auto device = cpu_device();
  KernelRegistry registry;
  registry.register_kernel(make_kernel("matmul-generic", 10.0, 1));
  registry.register_kernel(make_kernel("matmul-fast", 2.0, 2));

  expect(registry.validate().ok(), "valid kernel registry was rejected");
  const auto result = registry.select("matmul", device);
  expect(result.found(), "registry did not select a matching kernel");
  expect(result.selected->name == "matmul-fast", "kernel priority/cost ranking is incorrect");
  expect(result.candidates.size() == 2, "selection diagnostics omitted a variant");
  expect(result.debug_dump().find("selected=matmul-fast") != std::string::npos,
         "selection debug dump omitted selected kernel");

  auto changed = registry;
  expect(changed.stable_hash() == registry.stable_hash(), "equal registries hash differently");
  changed.clear();
  expect(changed.stable_hash() != registry.stable_hash(), "registry hash ignored registrations");
}

void test_capability_determinism_and_abi_filters_are_diagnostic() {
  const auto device = cpu_device();
  KernelRegistry registry;
  auto nondeterministic = make_kernel("matmul-nondeterministic", 0.1, 10);
  nondeterministic.determinism = KernelDeterminism::nondeterministic;
  nondeterministic.abi = "cpu-v2";
  registry.register_kernel(nondeterministic);

  auto requires_gpu = make_kernel("matmul-gpu", 0.1, 20);
  requires_gpu.capability.backend = BackendKind::cuda;
  registry.register_kernel(requires_gpu);

  KernelSelectionOptions options;
  options.require_deterministic = true;
  options.required_abi = "cpu-v2";
  const auto result = registry.select("matmul", device, options);
  expect(!result.found(), "ineligible kernel was selected");
  expect(result.candidates.size() == 2, "filter diagnostics omitted a variant");
  expect(result.debug_dump().find("nondeterministic") != std::string::npos,
         "determinism rejection was not diagnosed");

  KernelSelectionOptions generic;
  const auto no_operation = registry.select("unknown", device, generic);
  expect(!no_operation.found(), "unknown operation unexpectedly selected a kernel");
  expect(no_operation.candidates.empty(), "unknown operation produced unrelated candidates");
}

void test_contract_validation_and_duplicate_names() {
  KernelRegistry registry;
  auto invalid = make_kernel("invalid", 1.0, 0);
  invalid.operation.clear();
  expect(!invalid.validate().ok(), "contract without operation was accepted");

  invalid = make_kernel("invalid-cost", -1.0, 0);
  expect(!invalid.validate().ok(), "negative kernel cost was accepted");

  invalid = make_kernel("invalid-predicate", 1.0, 0);
  invalid.capability.min_subgroup_size = 64;
  invalid.capability.max_subgroup_size = 32;
  expect(!invalid.validate().ok(), "inverted subgroup predicate was accepted");

  registry.register_kernel(make_kernel("duplicate", 1.0, 0));
  bool duplicate_rejected = false;
  try {
    registry.register_kernel(make_kernel("duplicate", 2.0, 0));
  } catch (const std::invalid_argument&) {
    duplicate_rejected = true;
  }
  expect(duplicate_rejected, "duplicate kernel variant name was accepted");

  expect(registry.debug_dump().find("operation=matmul") != std::string::npos,
         "registry debug dump omitted operation name");
}

}  // namespace

int main() {
  try {
    test_multiple_variants_select_by_priority_then_cost();
    test_capability_determinism_and_abi_filters_are_diagnostic();
    test_contract_validation_and_duplicate_names();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "kernel registry test failed: " << error.what() << '\n';
    return 1;
  }
}
