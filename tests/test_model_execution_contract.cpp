#include "cubulate/runtime/model_execution_contract.hpp"
#include "cubulate/runtime/execution_plan.hpp"

#include <iostream>
#include <stdexcept>
#include <utility>

namespace {

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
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
  block.kind = cubulate::model::BlockKind::Attention;
  block.attention_head_count = 1;
  block.key_value_head_count = 1;
  block.key_head_dim = 16;
  block.value_head_dim = 16;
  block.has_key_value_state = true;
  block.nodes.push_back({cubulate::model::NodeKind::Attention, "attention", {}, {}, {}, false});
  model.blocks.push_back(std::move(block));
  return model;
}

}  // namespace

int main() {
  try {
    const auto base = make_model();
    const auto plain = cubulate::runtime::lower_model_execution_contract(base);
    plain.validate();
    expect(!plain.quantization_declared, "plain model was marked quantized");
    expect(!plain.execution_quantization.has_value(),
           "plain model was assigned an implicit execution quantizer");
    expect(plain.kv_cache.bytes_per_element == 2,
           "plain model did not retain the default FP16 KV layout");

    auto w8 = base;
    w8.quantization = cubulate::model::QuantSpec{};
    w8.quantization->scheme = "w8a8";
    w8.quantization->weight_bits = 8;
    w8.quantization->activation_bits = 8;
    w8.quantization->kv_cache_bits = 8;
    const auto w8_contract = cubulate::runtime::lower_model_execution_contract(w8);
    expect(w8_contract.quantization_lowering_supported,
           "W8A8 execution contract did not lower");
    expect(w8_contract.execution_quantization.has_value(),
           "W8A8 execution profile is missing");
    expect(w8_contract.execution_quantization->kv_key_bits == 8,
           "W8A8 INT8-KV profile was not preserved");
    expect(w8_contract.kv_cache.bytes_per_element == 1,
           "ModelSpec INT8-KV did not lower into the KV plan");
    expect(w8_contract.hash() != plain.hash(),
           "quantization change did not alter the execution contract identity");
    auto grouped_options = cubulate::runtime::ModelExecutionContractOptions{};
    grouped_options.kv_cache_options.int8_key_scale_group_size = 4;
    const auto grouped = cubulate::runtime::lower_model_execution_contract(w8, grouped_options);
    expect(grouped.hash() != w8_contract.hash(),
           "KV scale grouping did not alter the execution contract identity");
    expect(cubulate::runtime::graph_execution_identity(grouped.hash(), 7) !=
               cubulate::runtime::graph_execution_identity(w8_contract.hash(), 7),
           "KV policy change must alter graph execution identity");
    expect(cubulate::runtime::graph_execution_identity(w8_contract.hash(), 8) !=
               cubulate::runtime::graph_execution_identity(w8_contract.hash(), 7),
           "backend route change must alter graph execution identity");
    auto wrong_layer_geometry = w8_contract;
    wrong_layer_geometry.kv_cache.layers[0].head_dim = 8;
    expect(wrong_layer_geometry.hash() != w8_contract.hash(),
           "per-layer KV geometry did not alter the execution contract identity");
    expect(w8_contract.debug_json().find("quantization_identity") != std::string::npos,
           "execution contract diagnostics omitted quantization identity");

    auto source_native = base;
    source_native.quantization = cubulate::model::QuantSpec{};
    source_native.quantization->scheme = "source-native";
    source_native.quantization->weight_bits = 8;
    source_native.quantization->activation_bits = 8;
    const auto compatibility =
        cubulate::runtime::lower_model_execution_contract(source_native);
    expect(!compatibility.quantization_lowering_supported,
           "source-native quantization was incorrectly accepted");
    expect(!compatibility.quantization_diagnostic.empty(),
           "unsupported quantization lost its diagnostic");

    auto strict = cubulate::runtime::ModelExecutionContractOptions{};
    strict.require_supported_quantization = true;
    bool rejected = false;
    try {
      (void)cubulate::runtime::lower_model_execution_contract(source_native, strict);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    expect(rejected, "strict execution contract accepted source-native quantization");

    std::cout << "model execution contract tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Model execution contract test failed: " << error.what() << '\n';
    return 1;
  }
}
