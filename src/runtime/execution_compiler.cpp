#include "cubulate/runtime/execution_compiler.hpp"

#include <charconv>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace cubulate::runtime {
namespace {

constexpr std::uint64_t kFnvOffset = 1469598103934665603ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

std::uint64_t hash_string(std::string_view value) noexcept {
  std::uint64_t result = kFnvOffset;
  for (const unsigned char byte : value) {
    result ^= byte;
    result *= kFnvPrime;
  }
  return result;
}

template <typename T>
void hash_value(std::uint64_t& hash, const T value) noexcept {
  for (std::size_t index = 0; index < sizeof(T); ++index) {
    hash ^= static_cast<std::uint8_t>((static_cast<std::uint64_t>(value) >> (index * 8U)) & 0xffU);
    hash *= kFnvPrime;
  }
}

std::string quote(std::string_view value) {
  std::string result{"\""};
  for (const unsigned char character : value) {
    if (character == '"' || character == '\\') {
      result.push_back('\\');
    }
    result.push_back(static_cast<char>(character));
  }
  result.push_back('"');
  return result;
}

std::string json_string(std::string_view value) { return quote(value); }

std::string json_uint(const std::uint64_t value) {
  char buffer[32]{};
  const auto converted = std::to_chars(std::begin(buffer), std::end(buffer), value);
  if (converted.ec != std::errc{}) {
    throw std::runtime_error("failed to serialize execution compiler integer");
  }
  return std::string(buffer, converted.ptr);
}

std::string json_bool(const bool value) { return value ? "true" : "false"; }

void append(std::string& output, bool& first, std::string_view key, std::string value) {
  if (!first) {
    output.push_back(',');
  }
  first = false;
  output += quote(key);
  output.push_back(':');
  output += std::move(value);
}

}  // namespace

std::uint64_t ExecutionCompilerOptions::stable_hash() const noexcept {
  std::uint64_t result = hash_string("execution_compiler_options_v1");
  hash_value(result, require_deterministic ? 1U : 0U);
  hash_value(result, allow_unresolved_nodes ? 1U : 0U);
  hash_value(result, require_supported_quantization ? 1U : 0U);
  result ^= hash_string(required_kernel_abi);
  result *= kFnvPrime;
  result ^= execution_contract_options.hash();
  result *= kFnvPrime;
  return result;
}

std::string ExecutionCompilerOptions::debug_json() const {
  std::string result{"{"};
  bool first = true;
  append(result, first, "require_deterministic", json_bool(require_deterministic));
  append(result, first, "allow_unresolved_nodes", json_bool(allow_unresolved_nodes));
  append(result, first, "require_supported_quantization",
         json_bool(require_supported_quantization));
  append(result, first, "required_kernel_abi", json_string(required_kernel_abi));
  append(result, first, "execution_contract_options", execution_contract_options.debug_json());
  result.push_back('}');
  return result;
}

std::uint64_t ExecutionNodePlan::stable_hash() const noexcept {
  std::uint64_t result = hash_string("execution_node_plan_v1");
  hash_value(result, layer_index);
  hash_value(result, static_cast<std::uint8_t>(node_kind));
  for (const std::string_view value : {std::string_view(node_name), std::string_view(operation),
                                       std::string_view(kernel_name), std::string_view(kernel_abi),
                                       std::string_view(unresolved_reason)}) {
    result ^= hash_string(value);
    result *= kFnvPrime;
  }
  hash_value(result, workspace_bytes);
  return result;
}

std::string ExecutionNodePlan::debug_json() const {
  std::string result{"{"};
  bool first = true;
  append(result, first, "layer_index", json_uint(layer_index));
  append(result, first, "node_name", json_string(node_name));
  append(result, first, "node_kind", json_string(cubulate::model::node_kind_name(node_kind)));
  append(result, first, "operation", json_string(operation));
  append(result, first, "kernel_name", json_string(kernel_name));
  append(result, first, "kernel_abi", json_string(kernel_abi));
  append(result, first, "unresolved_reason", json_string(unresolved_reason));
  append(result, first, "workspace_bytes", json_uint(workspace_bytes));
  result.push_back('}');
  return result;
}

void CompiledExecutionPlan::validate() const {
  if (schema_version != kCurrentSchemaVersion) {
    throw std::invalid_argument("compiled execution plan schema version is unsupported");
  }
  if (model_hash == 0 || device_hash == 0 || kernel_registry_hash == 0 ||
      execution_contract_hash == 0) {
    throw std::invalid_argument("compiled execution plan identity is incomplete");
  }
  if (!quantization_lowering_supported && quantization_diagnostic.empty()) {
    throw std::invalid_argument(
        "unsupported quantization lowering must carry a diagnostic reason");
  }
  for (const auto& node : nodes) {
    if (node.operation.empty() || node.node_name.empty()) {
      throw std::invalid_argument("compiled execution node is missing semantic identity");
    }
    if (!node.resolved() && node.unresolved_reason.empty()) {
      throw std::invalid_argument("unresolved execution node must carry a diagnostic reason");
    }
  }
}

bool CompiledExecutionPlan::fully_resolved() const noexcept {
  if (!quantization_lowering_supported) {
    return false;
  }
  for (const auto& node : nodes) {
    if (!node.resolved()) {
      return false;
    }
  }
  return true;
}

std::uint64_t CompiledExecutionPlan::stable_hash() const noexcept {
  try {
    std::uint64_t result = hash_string("compiled_execution_plan_v1");
    hash_value(result, schema_version);
    hash_value(result, model_hash);
    hash_value(result, device_hash);
    hash_value(result, kernel_registry_hash);
    hash_value(result, compiler_options_hash);
    hash_value(result, execution_contract_hash);
    for (const auto& node : nodes) {
      hash_value(result, node.stable_hash());
    }
    for (const auto& diagnostic : diagnostics) {
      result ^= hash_string(diagnostic);
      result *= kFnvPrime;
    }
    hash_value(result, quantization_lowering_supported ? 1U : 0U);
    for (const std::string_view value : {std::string_view(execution_quantization_identity),
                                         std::string_view(quantization_diagnostic)}) {
      result ^= hash_string(value);
      result *= kFnvPrime;
    }
    return result;
  } catch (...) {
    return 0;
  }
}

std::string CompiledExecutionPlan::debug_json() const {
  std::string result{"{"};
  bool first = true;
  append(result, first, "schema_version", json_uint(schema_version));
  append(result, first, "model_hash", json_uint(model_hash));
  append(result, first, "device_hash", json_uint(device_hash));
  append(result, first, "kernel_registry_hash", json_uint(kernel_registry_hash));
  append(result, first, "compiler_options_hash", json_uint(compiler_options_hash));
  append(result, first, "execution_contract_hash", json_uint(execution_contract_hash));
  append(result, first, "quantization_lowering_supported",
         json_bool(quantization_lowering_supported));
  append(result, first, "execution_quantization_identity",
         json_string(execution_quantization_identity));
  append(result, first, "quantization_diagnostic", json_string(quantization_diagnostic));
  std::string node_json{"["};
  for (std::size_t index = 0; index < nodes.size(); ++index) {
    if (index != 0) {
      node_json.push_back(',');
    }
    node_json += nodes[index].debug_json();
  }
  node_json.push_back(']');
  append(result, first, "nodes", std::move(node_json));
  std::string diagnostic_json{"["};
  for (std::size_t index = 0; index < diagnostics.size(); ++index) {
    if (index != 0) {
      diagnostic_json.push_back(',');
    }
    diagnostic_json += quote(diagnostics[index]);
  }
  diagnostic_json.push_back(']');
  append(result, first, "diagnostics", std::move(diagnostic_json));
  result.push_back('}');
  return result;
}

ExecutionPlanIdentity CompiledExecutionPlan::dispatch_identity(
    const ExecutionPlacement& placement, std::string kernel_abi,
    std::string route) const {
  validate();
  return ExecutionPlanIdentity::from_compiled_plan(
      model_hash, stable_hash(), execution_contract_hash,
      execution_quantization_identity.empty() ? "none" : execution_quantization_identity,
      placement, std::move(kernel_abi), std::move(route));
}

std::string_view execution_operation_name(const cubulate::model::NodeKind kind) noexcept {
  using cubulate::model::NodeKind;
  switch (kind) {
    case NodeKind::Embedding:
      return "embedding";
    case NodeKind::Norm:
      return "norm";
    case NodeKind::Linear:
      return "linear";
    case NodeKind::QkvProjection:
      return "qkv_projection";
    case NodeKind::RotaryEmbedding:
      return "rotary_embedding";
    case NodeKind::Attention:
      return "attention";
    case NodeKind::Ffn:
      return "ffn";
    case NodeKind::MoE:
      return "moe";
    case NodeKind::Conv1d:
      return "conv1d";
    case NodeKind::Ssm:
      return "ssm";
    case NodeKind::ResidualAdd:
      return "residual_add";
    case NodeKind::OutputNorm:
      return "output_norm";
    case NodeKind::Logits:
      return "logits";
    case NodeKind::MtpHead:
      return "mtp_head";
  }
  return "unknown";
}

CompiledExecutionPlan compile_execution_plan(
    const cubulate::model::ModelSpec& model, const cubulate::compute::PhysicalDevice& device,
    const cubulate::compute::KernelRegistry& kernels, const ExecutionCompilerOptions& options) {
  auto contract_options = options.execution_contract_options;
  contract_options.require_supported_quantization =
      contract_options.require_supported_quantization || options.require_supported_quantization;
  const auto execution_contract = lower_model_execution_contract(model, contract_options);
  return compile_execution_plan(model, execution_contract, device, kernels, options);
}

CompiledExecutionPlan compile_execution_plan(
    const cubulate::model::ModelSpec& model, const ModelExecutionContract& execution_contract,
    const cubulate::compute::PhysicalDevice& device, const cubulate::compute::KernelRegistry& kernels,
    const ExecutionCompilerOptions& options) {
  const auto model_validation = model.validate();
  if (!model_validation.ok()) {
    throw std::invalid_argument("cannot compile invalid ModelSpec");
  }
  const auto device_validation = device.validate();
  if (!device_validation.ok()) {
    throw std::invalid_argument("cannot compile for invalid PhysicalDevice");
  }
  const auto kernel_validation = kernels.validate();
  if (!kernel_validation.ok()) {
    throw std::invalid_argument("cannot compile with invalid KernelRegistry");
  }
  execution_contract.validate();
  if (execution_contract.model_hash != model.stable_hash() ||
      execution_contract.architecture != model.architecture ||
      execution_contract.quantization_declared != model.quantization.has_value()) {
    throw std::invalid_argument("execution contract does not match ModelSpec");
  }
  if ((options.require_supported_quantization ||
       options.execution_contract_options.require_supported_quantization) &&
      !execution_contract.quantization_lowering_supported) {
    throw std::invalid_argument(execution_contract.quantization_diagnostic);
  }
  CompiledExecutionPlan plan;
  plan.model_hash = model.stable_hash();
  plan.device_hash = device.stable_hash();
  plan.kernel_registry_hash = kernels.stable_hash();
  plan.compiler_options_hash = options.stable_hash();

  plan.execution_contract_hash = execution_contract.hash();
  plan.quantization_lowering_supported = execution_contract.quantization_lowering_supported;
  plan.execution_quantization_identity = execution_contract.quantization_identity;
  plan.quantization_diagnostic = execution_contract.quantization_diagnostic;
  if (!execution_contract.quantization_diagnostic.empty()) {
    plan.diagnostics.push_back(execution_contract.quantization_diagnostic);
  }

  for (const auto& block : model.blocks) {
    for (const auto& node : block.nodes) {
      ExecutionNodePlan node_plan;
      node_plan.layer_index = block.index;
      node_plan.node_name = node.name;
      node_plan.node_kind = node.kind;
      node_plan.operation = std::string(execution_operation_name(node.kind));
      const auto selection = kernels.select(node_plan.operation, device,
                                            {.require_deterministic = options.require_deterministic,
                                             .required_abi = options.required_kernel_abi});
      if (selection.found()) {
        node_plan.kernel_name = selection.selected->name;
        node_plan.kernel_abi = selection.selected->abi;
      } else {
        node_plan.unresolved_reason = "no eligible kernel for operation=" + node_plan.operation;
        if (!selection.candidates.empty()) {
          node_plan.unresolved_reason += "; candidates=" + std::to_string(selection.candidates.size());
        }
        plan.diagnostics.push_back(node_plan.unresolved_reason + ":" + node_plan.node_name);
        if (!options.allow_unresolved_nodes) {
          throw std::invalid_argument("execution plan has unresolved node " + node_plan.node_name);
        }
      }
      plan.nodes.push_back(std::move(node_plan));
    }
  }
  plan.validate();
  return plan;
}

}  // namespace cubulate::runtime
