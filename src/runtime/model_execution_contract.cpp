#include "cubulate/runtime/model_execution_contract.hpp"

#include <stdexcept>
#include <string_view>
#include <utility>

#include "cubulate/runtime/execution_plan.hpp"

namespace cubulate::runtime {
namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::invalid_argument("invalid model execution contract: " + message);
  }
}

void require_schema(std::uint32_t schema, std::uint32_t expected, std::string_view name) {
  require(schema == expected,
          std::string(name) + " schema version is unsupported (expected " +
              std::to_string(expected) + ")");
}

std::string json_quote(std::string_view value) {
  std::string result{"\""};
  for (const auto character : value) {
    if (character == '\"' || character == '\\') {
      result.push_back('\\');
    }
    result.push_back(character);
  }
  result.push_back('\"');
  return result;
}

void append(std::string& output, bool& first, std::string_view key, std::string value) {
  if (!first) {
    output.push_back(',');
  }
  first = false;
  output += json_quote(key);
  output.push_back(':');
  output += std::move(value);
}

std::string kv_json(const KvCachePlan& plan) {
  std::string output{"{"};
  bool first = true;
  append(output, first, "architecture", json_quote(plan.architecture));
  append(output, first, "context_length", std::to_string(plan.context_length));
  append(output, first, "model_context_length", std::to_string(plan.model_context_length));
  append(output, first, "layer_count", std::to_string(plan.layer_count));
  append(output, first, "embedding_length", std::to_string(plan.embedding_length));
  append(output, first, "head_count", std::to_string(plan.head_count));
  append(output, first, "head_dim", std::to_string(plan.head_dim));
  append(output, first, "bytes_per_element", std::to_string(plan.bytes_per_element));
  append(output, first, "int8_key_scale_group_size",
         std::to_string(plan.int8_key_scale_group_size));
  append(output, first, "kv_head_count_total", std::to_string(plan.kv_head_count_total));
  append(output, first, "key_bytes_total", std::to_string(plan.key_bytes_total));
  append(output, first, "value_bytes_total", std::to_string(plan.value_bytes_total));
  append(output, first, "kv_bytes_total", std::to_string(plan.kv_bytes_total));
  append(output, first, "key_scale_bytes_total", std::to_string(plan.key_scale_bytes_total));
  append(output, first, "value_scale_bytes_total",
         std::to_string(plan.value_scale_bytes_total));
  append(output, first, "plan_ready", plan.plan_ready ? "true" : "false");
  std::string layers{"["};
  for (const auto& layer : plan.layers) {
    if (layers.size() != 1) {
      layers.push_back(',');
    }
    layers += "{";
    bool layer_first = true;
    append(layers, layer_first, "layer_index", std::to_string(layer.layer_index));
    append(layers, layer_first, "kv_head_count", std::to_string(layer.kv_head_count));
    append(layers, layer_first, "head_dim", std::to_string(layer.head_dim));
    append(layers, layer_first, "key_bytes", std::to_string(layer.key_bytes));
    append(layers, layer_first, "value_bytes", std::to_string(layer.value_bytes));
    append(layers, layer_first, "key_scale_bytes", std::to_string(layer.key_scale_bytes));
    append(layers, layer_first, "value_scale_bytes", std::to_string(layer.value_scale_bytes));
    append(layers, layer_first, "int8_key_scale_group_size",
           std::to_string(layer.int8_key_scale_group_size));
    append(layers, layer_first, "total_bytes", std::to_string(layer.total_bytes));
    layers.push_back('}');
  }
  layers.push_back(']');
  append(output, first, "layers", std::move(layers));
  output.push_back('}');
  return output;
}

}  // namespace

void ModelExecutionContractOptions::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "ModelExecutionContractOptions");
  if (kv_cache_options.bytes_per_element == 0) {
    throw std::invalid_argument(
        "invalid model execution contract: KV bytes_per_element must be non-zero");
  }
}

std::uint64_t ModelExecutionContractOptions::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string ModelExecutionContractOptions::debug_json() const {
  std::string output{"{"};
  bool first = true;
  append(output, first, "schema_version", std::to_string(schema_version));
  append(output, first, "context_length_override",
         std::to_string(kv_cache_options.context_length_override));
  append(output, first, "bytes_per_element",
         std::to_string(kv_cache_options.bytes_per_element));
  append(output, first, "int8_key_scale_group_size",
         std::to_string(kv_cache_options.int8_key_scale_group_size));
  append(output, first, "use_model_quantization",
         kv_cache_options.use_model_quantization ? "true" : "false");
  append(output, first, "require_supported_quantization",
         require_supported_quantization ? "true" : "false");
  output.push_back('}');
  return output;
}

void ModelExecutionContract::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "ModelExecutionContract");
  require(!architecture.empty(), "architecture must be non-empty");
  require(model_hash != 0, "model_hash must be non-zero");
  require(kv_cache.plan_ready, "KV cache plan must be ready");
  require(kv_cache.architecture == architecture,
          "KV cache architecture must match the model architecture");
  require(kv_cache.layers.size() == kv_cache.layer_count,
          "KV cache layer count does not match the plan");
  if (!quantization_declared) {
    require(!execution_quantization.has_value() && quantization_identity.empty() &&
                quantization_diagnostic.empty(),
            "unquantized model must not carry an execution quantizer");
  }
  if (quantization_declared && !quantization_lowering_supported) {
    require(!quantization_diagnostic.empty(),
            "unsupported quantization must carry a diagnostic");
    require(!execution_quantization.has_value(),
            "unsupported quantization must not expose an execution profile");
    require(quantization_identity.empty(),
            "unsupported quantization must not expose an execution identity");
  }
  if (quantization_lowering_supported && quantization_declared) {
    require(execution_quantization.has_value(),
            "supported quantization must expose an execution profile");
    validate_execution_quant_spec(*execution_quantization, "model execution contract");
    require(!quantization_identity.empty(),
            "supported quantization must expose a stable identity");
    require(quantization_identity ==
                execution_quant_spec_identity(*execution_quantization),
            "quantization identity must match the execution profile");
  }
}

std::uint64_t ModelExecutionContract::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string ModelExecutionContract::debug_json() const {
  std::string output{"{"};
  bool first = true;
  append(output, first, "schema_version", std::to_string(schema_version));
  append(output, first, "architecture", json_quote(architecture));
  append(output, first, "model_hash", std::to_string(model_hash));
  append(output, first, "quantization_declared",
         quantization_declared ? "true" : "false");
  append(output, first, "quantization_lowering_supported",
         quantization_lowering_supported ? "true" : "false");
  append(output, first, "quantization_identity", json_quote(quantization_identity));
  append(output, first, "quantization_diagnostic", json_quote(quantization_diagnostic));
  append(output, first, "kv_cache", kv_json(kv_cache));
  output.push_back('}');
  return output;
}

ModelExecutionContract lower_model_execution_contract(
    const cubulate::model::ModelSpec& model, ModelExecutionContractOptions options,
    std::string path) {
  options.validate();
  const auto validation = model.validate();
  if (!validation.ok()) {
    throw std::invalid_argument("cannot lower invalid ModelSpec into execution contract: " +
                                validation.issues.front().message);
  }

  ModelExecutionContract contract;
  contract.architecture = model.architecture;
  contract.model_hash = model.stable_hash();
  contract.quantization_declared = model.quantization.has_value();
  if (model.quantization.has_value()) {
    const auto lowering = lower_model_quant_spec(*model.quantization,
                                                  "model execution contract");
    contract.quantization_lowering_supported = lowering.supported;
    if (lowering.supported) {
      contract.execution_quantization = lowering.execution;
      contract.quantization_identity = execution_quant_spec_identity(lowering.execution);
    } else {
      contract.quantization_diagnostic = lowering.diagnostic;
      if (options.require_supported_quantization) {
        throw std::invalid_argument(lowering.diagnostic);
      }
    }
  }
  contract.kv_cache = build_kv_cache_plan(model, options.kv_cache_options, std::move(path));
  contract.validate();
  return contract;
}

}  // namespace cubulate::runtime
