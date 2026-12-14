#include "cubulate/runtime/execution_compiler.hpp"

#include <cstdlib>
#include <iostream>

namespace {

void expect(const bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

cubulate::compute::PhysicalDevice make_device() {
  cubulate::compute::PhysicalDevice device;
  device.id.backend = cubulate::compute::BackendKind::cpu;
  device.id.ordinal = 0;
  device.id.uuid = "cpu-test";
  device.id.architecture = "x86_64";
  device.name = "contract-cpu";
  device.capabilities.global_memory_bytes = 1ULL << 30U;
  device.capabilities.fp16 = true;
  device.capabilities.int8_dot = true;
  device.capabilities.memory_alignment_bytes = 16;
  return device;
}

cubulate::model::ModelSpec make_model() {
  cubulate::model::ModelSpec model;
  model.architecture = "contract";
  model.family = "contract";
  model.revision = "v1";
  model.vocabulary_size = 32;
  model.hidden_size = 16;
  model.layer_count = 1;
  model.attention_head_count = 1;
  model.key_value_head_count = 1;
  model.head_dim = 16;
  model.context_length = 4096;
  cubulate::model::BlockSpec block;
  block.index = 0;
  block.kind = cubulate::model::BlockKind::Standard;
  block.nodes.push_back({cubulate::model::NodeKind::Norm, "norm", {}, {}, {}, false});
  block.nodes.push_back({cubulate::model::NodeKind::Linear, "linear", {}, {}, {}, false});
  model.blocks.push_back(std::move(block));
  return model;
}

cubulate::compute::OpContract kernel(std::string name, std::string operation, std::uint32_t priority) {
  cubulate::compute::OpContract contract;
  contract.name = std::move(name);
  contract.operation = std::move(operation);
  contract.priority = priority;
  contract.abi = "test-abi-v1";
  contract.capability.backend = cubulate::compute::BackendKind::cpu;
  contract.estimated_cost = 1.0;
  return contract;
}

void test_quantization_lowering_is_part_of_plan_identity(
    const cubulate::model::ModelSpec& base_model, const cubulate::compute::PhysicalDevice& device,
    const cubulate::compute::KernelRegistry& kernels) {
  auto model = base_model;
  model.quantization = cubulate::model::QuantSpec{};
  model.quantization->scheme = "w8a8";
  model.quantization->weight_bits = 8;
  model.quantization->activation_bits = 8;
  model.quantization->kv_cache_bits = 8;

  const auto plan = cubulate::runtime::compile_execution_plan(model, device, kernels);
  expect(plan.quantization_lowering_supported,
         "explicit W8A8 quantization should lower in the compiler");
  expect(plan.execution_quantization_identity.find("ExecW8A8") != std::string::npos,
         "compiled plan must expose the lowered execution quantization identity");
  expect(plan.debug_json().find("quantization_lowering_supported") != std::string::npos,
         "compiled plan diagnostics must expose quantization lowering state");

  model.quantization->scheme = "source-native";
  const auto compatibility_plan =
      cubulate::runtime::compile_execution_plan(model, device, kernels);
  expect(!compatibility_plan.quantization_lowering_supported,
         "source-native quantization must remain unresolved at the execution boundary");
  expect(!compatibility_plan.fully_resolved(),
         "unsupported quantization must prevent a fully resolved execution plan");
  expect(!compatibility_plan.quantization_diagnostic.empty(),
         "unsupported quantization must carry a diagnostic");

  auto strict_options = cubulate::runtime::ExecutionCompilerOptions{};
  strict_options.require_supported_quantization = true;
  bool rejected = false;
  try {
    (void)cubulate::runtime::compile_execution_plan(model, device, kernels, strict_options);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  expect(rejected, "strict compiler must reject source-native quantization");
}

}  // namespace

int main() {
  auto model = make_model();
  auto device = make_device();
  cubulate::compute::KernelRegistry kernels;
  kernels.register_kernel(kernel("cpu.norm", "norm", 1));
  kernels.register_kernel(kernel("cpu.linear", "linear", 1));

  const auto plan = cubulate::runtime::compile_execution_plan(model, device, kernels);
  expect(plan.fully_resolved(), "all semantic nodes should resolve");
  expect(plan.nodes.size() == 2, "compiled node count is incorrect");
  expect(plan.execution_contract_hash != 0,
         "compiled plan must carry the derived execution contract identity");
  expect(plan.stable_hash() != 0, "compiled plan hash should be stable");
  expect(plan.debug_json().find("cpu.linear") != std::string::npos,
         "compiled plan diagnostics should expose selected kernel");

  cubulate::runtime::ExecutionPlacement placement;
  placement.backend = "cpu";
  placement.device_profile = "x86_64";
  placement.device_index = 0;
  const auto identity = plan.dispatch_identity(placement, "test-abi-v1", "cpu_eager");
  expect(identity.bound() && identity.model_hash == plan.model_hash,
         "compiled plan did not produce a bound dispatch identity");
  expect(identity.compiled_plan_hash == plan.stable_hash(),
         "dispatch identity did not retain compiled plan hash");
  expect(identity.execution_contract_hash == plan.execution_contract_hash,
         "dispatch identity did not retain execution contract hash");

  auto stale_placement = placement;
  stale_placement.device_profile = "other-cpu";
  bool stale_identity_rejected = false;
  try {
    identity.validate_against(stale_placement, "test-abi-v1", "cpu_eager");
  } catch (const std::invalid_argument&) {
    stale_identity_rejected = true;
  }
  expect(stale_identity_rejected,
         "dispatch identity accepted a placement for another device profile");

  cubulate::compute::KernelRegistry missing;
  auto options = cubulate::runtime::ExecutionCompilerOptions{};
  options.allow_unresolved_nodes = true;
  const auto unresolved = cubulate::runtime::compile_execution_plan(model, device, missing, options);
  expect(!unresolved.fully_resolved(), "missing kernel must remain observable");
  expect(!unresolved.diagnostics.empty(), "unresolved kernel must carry diagnostics");

  bool rejected = false;
  try {
    (void)cubulate::runtime::compile_execution_plan(model, device, missing);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  expect(rejected, "unresolved kernels must fail closed by default");

  auto int8_kv_options = cubulate::runtime::ExecutionCompilerOptions{};
  int8_kv_options.execution_contract_options.kv_cache_options.bytes_per_element = 1;
  const auto int8_kv_plan =
      cubulate::runtime::compile_execution_plan(model, device, kernels, int8_kv_options);
  expect(int8_kv_plan.execution_contract_hash != plan.execution_contract_hash,
         "changing KV policy must change the compiled execution contract identity");
  expect(int8_kv_plan.stable_hash() != plan.stable_hash(),
         "changing KV policy must change the compiled plan identity");
  expect(int8_kv_plan.debug_json().find("execution_contract_hash") != std::string::npos,
         "compiled plan diagnostics must expose the execution contract identity");
  cubulate::runtime::ModelExecutionContractOptions contract_options;
  contract_options.kv_cache_options.bytes_per_element = 1;
  const auto contract = cubulate::runtime::lower_model_execution_contract(model, contract_options);
  const auto reused_contract_plan =
      cubulate::runtime::compile_execution_plan(model, contract, device, kernels);
  expect(reused_contract_plan.execution_contract_hash == contract.hash(),
         "compiler must consume the loader-derived execution contract unchanged");
  expect(reused_contract_plan.execution_contract_hash == int8_kv_plan.execution_contract_hash,
         "explicit and compiler-derived contracts must agree for the same KV policy");
  auto mismatched = contract;
  mismatched.model_hash += 1;
  bool stale_contract_rejected = false;
  try {
    (void)cubulate::runtime::compile_execution_plan(model, mismatched, device, kernels);
  } catch (const std::invalid_argument&) {
    stale_contract_rejected = true;
  }
  expect(stale_contract_rejected, "compiler must reject a stale ModelExecutionContract");
  test_quantization_lowering_is_part_of_plan_identity(model, device, kernels);
  return 0;
}
