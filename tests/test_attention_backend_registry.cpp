#include <iostream>
#include <stdexcept>

#include "cubulate/runtime/attention_backend_registry.hpp"

namespace {

using cubulate::compute::BackendKind;
using cubulate::compute::DeviceId;
using cubulate::compute::PhysicalDevice;
using cubulate::runtime::AttentionBackendCapability;
using cubulate::runtime::AttentionBackendFamily;
using cubulate::runtime::AttentionBackendPhase;
using cubulate::runtime::AttentionBackendQuery;
using cubulate::runtime::AttentionBackendRegistry;

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

PhysicalDevice cpu_device() {
  PhysicalDevice device;
  device.id = DeviceId{BackendKind::cpu, 0, "test-cpu", "x86_64"};
  device.name = "attention-contract-cpu";
  device.capabilities.global_memory_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
  device.capabilities.max_allocation_bytes = device.capabilities.global_memory_bytes;
  device.capabilities.memory_alignment_bytes = 64;
  device.capabilities.subgroup_size = 1;
  device.capabilities.max_workgroup_threads = 1;
  device.capabilities.fp16 = true;
  device.capabilities.bf16 = true;
  device.compute_units = 8;
  device.free_memory_bytes = device.capabilities.global_memory_bytes;
  return device;
}

AttentionBackendQuery query() {
  AttentionBackendQuery value;
  value.family = AttentionBackendFamily::kFull;
  value.phase = AttentionBackendPhase::kPrefill;
  value.architecture = "qwen3.5";
  value.activation_dtype = "bf16";
  value.kv_dtype = "int8";
  value.page_size = 16;
  value.head_dim = 128;
  value.kv_head_count = 8;
  value.device = cpu_device();
  return value;
}

AttentionBackendCapability generic_full() {
  AttentionBackendCapability value;
  value.name = "full-generic";
  value.abi = "attention.cpu.v1";
  value.family = AttentionBackendFamily::kFull;
  value.phases = {AttentionBackendPhase::kPrefill, AttentionBackendPhase::kDecode};
  value.activation_dtypes = {"bf16"};
  value.kv_dtypes = {"int8"};
  value.min_page_size = 16;
  value.max_page_size = 128;
  value.min_head_dim = 64;
  value.max_head_dim = 256;
  value.supports_graph = false;
  value.supports_speculative = false;
  value.device.backend = BackendKind::cpu;
  value.device.architecture = "x86_64";
  value.priority = 1;
  value.estimated_cost = 10.0;
  return value;
}

void test_selection_and_diagnostics() {
  AttentionBackendRegistry registry;
  auto generic = generic_full();
  registry.register_backend(generic);
  auto fast = generic_full();
  fast.name = "full-fast";
  fast.abi = "attention.cpu.v2";
  fast.priority = 2;
  fast.estimated_cost = 2.0;
  registry.register_backend(fast);

  const auto result = registry.select(query());
  expect(result.found(), "registry did not select a compatible backend");
  expect(result.selected->name == "full-fast", "selection ignored priority/cost");
  expect(result.candidates.size() == 2, "selection lost candidate diagnostics");
  expect(result.candidates.front().name == "full-fast",
         "candidate diagnostics are not in stable selection order");
  expect(result.debug_json().find("full-fast") != std::string::npos,
         "selection JSON omitted selected backend");
  expect(registry.hash() != 0, "registry hash is empty");

  AttentionBackendRegistry reverse_registry;
  reverse_registry.register_backend(fast);
  reverse_registry.register_backend(generic);
  const auto reverse_result = reverse_registry.select(query());
  expect(reverse_registry.hash() == registry.hash(),
         "registry hash depends on registration order");
  expect(reverse_result.debug_json() == result.debug_json(),
         "selection diagnostics depend on registration order");
  expect(reverse_registry.debug_json() == registry.debug_json(),
         "registry JSON depends on registration order");

  auto later = generic_full();
  later.name = "later-backend";
  later.abi = "attention.cpu.v3";
  registry.register_backend(later);
  expect(result.selected->name == "full-fast",
         "selection capability snapshot was invalidated by registry mutation");
}

void test_family_phase_and_graph_fail_closed() {
  AttentionBackendRegistry registry;
  auto linear = generic_full();
  linear.name = "linear-decode";
  linear.abi = "linear.cpu.v1";
  linear.family = AttentionBackendFamily::kLinear;
  linear.phases = {AttentionBackendPhase::kDecode};
  linear.kv_dtypes = {"f16"};
  registry.register_backend(linear);

  auto decode = query();
  decode.family = AttentionBackendFamily::kLinear;
  decode.phase = AttentionBackendPhase::kDecode;
  decode.kv_dtype = "int8";
  auto result = registry.select(decode);
  expect(!result.found(), "unsupported linear KV dtype selected a backend");
  expect(result.candidates.front().reason == "KV dtype is unsupported",
         "linear rejection reason was not preserved");

  decode.kv_dtype = "f16";
  decode.graph_required = true;
  result = registry.select(decode);
  expect(!result.found(), "graph requirement silently fell back");
  expect(result.candidates.front().reason == "graph capture is required but unsupported",
         "graph rejection reason was not preserved");
}

void test_invalid_contracts_are_rejected() {
  AttentionBackendRegistry registry;
  auto invalid = generic_full();
  invalid.min_page_size = 128;
  invalid.max_page_size = 16;
  bool rejected = false;
  try {
    registry.register_backend(invalid);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  expect(rejected, "inverted backend page range was accepted");

  auto duplicate = generic_full();
  registry.register_backend(duplicate);
  rejected = false;
  try {
    registry.register_backend(duplicate);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  expect(rejected, "duplicate attention backend was accepted");
}

}  // namespace

int main() {
  try {
    test_selection_and_diagnostics();
    test_family_phase_and_graph_fail_closed();
    test_invalid_contracts_are_rejected();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "attention backend registry test failed: " << error.what() << '\n';
    return 1;
  }
}
