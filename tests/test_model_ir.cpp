#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

#include "cubulate/model/architecture_adapter.hpp"
#include "cubulate/model/model_lowering.hpp"
#include "cubulate/model/model_ir.hpp"

namespace {

using cubulate::model::BlockKind;
using cubulate::model::BlockSpec;
using cubulate::model::DataType;
using cubulate::model::ModelSpec;
using cubulate::model::NodeKind;
using cubulate::model::NodeSpec;
using cubulate::model::Shape;
using cubulate::model::ShapeDim;
using cubulate::model::StateSlotKind;
using cubulate::model::StateSlotSpec;
using cubulate::model::TensorBinding;
using cubulate::model::TensorRole;

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

Shape shape(std::initializer_list<std::uint64_t> dimensions) {
  Shape result;
  for (const auto dimension : dimensions) {
    result.dimensions.push_back(ShapeDim::constant(dimension));
  }
  return result;
}

ModelSpec make_valid_spec() {
  ModelSpec spec;
  spec.architecture = "test_decoder";
  spec.family = "test";
  spec.revision = "1";
  spec.vocabulary_size = 32000;
  spec.hidden_size = 8;
  spec.layer_count = 1;
  spec.attention_head_count = 2;
  spec.key_value_head_count = 1;
  spec.head_dim = 4;
  spec.context_length = 1024;
  spec.activation_dtype = DataType::F16;
  spec.weight_dtype = DataType::I8;
  spec.tie_word_embeddings = true;
  spec.rms_norm_epsilon = 1e-5F;
  spec.rope = cubulate::model::RopeSpec{4, 10000000.0, {1, 1, 0, 0}};
  spec.quantization = cubulate::model::QuantSpec{
      "w8a8", 8, 8, 8, cubulate::model::QuantizationGranularity::PerGroup, 32, true, {}};
  spec.artifact = cubulate::model::ArtifactIdentity{
      "nxi8", 3, "test-producer", "fnv1a64", "fnv1a64:0123456789abcdef"};

  spec.tensors.push_back(
      TensorBinding{TensorRole::TokenEmbedding, "token_embd.weight", shape({32000, 8}),
                    DataType::F16, std::nullopt, false});

  BlockSpec block;
  block.index = 0;
  block.kind = BlockKind::Attention;
  block.nodes.push_back(NodeSpec{NodeKind::Attention, "attention", {
                                                            TensorRole::AttentionQ,
                                                            TensorRole::AttentionK,
                                                            TensorRole::AttentionV,
                                                        },
                                 {}, {"kv"}, false});
  block.nodes.push_back(NodeSpec{NodeKind::Ffn, "ffn",
                                 {TensorRole::FfnGate, TensorRole::FfnUp, TensorRole::FfnDown},
                                 {}, {}, false});
  block.tensors.push_back(TensorBinding{TensorRole::AttentionQ, "blk.0.attn_q.weight",
                                        shape({8, 8}), DataType::I8, 0, false});
  spec.blocks.push_back(std::move(block));

  StateSlotSpec kv;
  kv.name = "kv";
  kv.kind = StateSlotKind::KeyValue;
  kv.shape = { {ShapeDim::named("batch"), ShapeDim::named("kv_heads"),
                ShapeDim::named("position"), ShapeDim::constant(4)} };
  kv.dtype = DataType::F16;
  kv.supports_prefix_cache = true;
  kv.supports_rollback = true;
  spec.state.slots.push_back(std::move(kv));
  return spec;
}

void test_valid_model_contract_and_stable_debug_output() {
  const auto spec = make_valid_spec();
  const auto validation = spec.validate();
  expect(validation.ok(), "valid model IR was rejected");
  const auto json = spec.debug_json();
  expect(json.find("\"architecture\":\"test_decoder\"") != std::string::npos,
         "debug JSON omitted architecture");
  expect(json.find("\"attention\"") != std::string::npos, "debug JSON omitted node kind");
  expect(json.find("\"rope\":{\"dimension_count\":4") != std::string::npos,
         "debug JSON omitted RoPE semantics");
  expect(json.find("\"quantization\":{\"scheme\":\"w8a8\"") != std::string::npos,
         "debug JSON omitted quantization semantics");
  expect(json.find("\"artifact\":{\"format\":\"nxi8\"") != std::string::npos,
         "debug JSON omitted artifact identity");
  expect(json.find("\"rms_norm_epsilon\":") != std::string::npos,
         "debug JSON omitted RMSNorm epsilon");
  expect(spec.stable_hash() == spec.stable_hash(), "model hash is not deterministic");

  auto changed = spec;
  changed.blocks[0].kind = BlockKind::Hybrid;
  expect(changed.stable_hash() != spec.stable_hash(), "model hash ignored topology changes");

  auto changed_rope = spec;
  changed_rope.rope->dimension_sections[0] = 2;
  expect(changed_rope.stable_hash() != spec.stable_hash(),
         "model hash ignored RoPE semantic changes");

  auto changed_quantization = spec;
  changed_quantization.quantization->weight_bits = 4;
  expect(changed_quantization.stable_hash() != spec.stable_hash(),
         "model hash ignored quantization semantic changes");

  auto changed_artifact = spec;
  changed_artifact.artifact->source_contract_fingerprint = "fnv1a64:fedcba9876543210";
  expect(changed_artifact.stable_hash() != spec.stable_hash(),
         "model hash ignored artifact identity changes");

  auto changed_epsilon = spec;
  changed_epsilon.rms_norm_epsilon = 1e-7F;
  expect(changed_epsilon.stable_hash() != spec.stable_hash(),
         "model hash ignored RMSNorm epsilon semantics");

  auto renamed_source = spec;
  renamed_source.tensors[0].source_name = "alias.token_embedding.weight";
  renamed_source.blocks[0].tensors[0].source_name = "alias.block0.q.weight";
  expect(renamed_source.stable_hash() == spec.stable_hash(),
         "model hash leaked compatibility source tensor names");
}

void test_invalid_rope_contract_is_diagnostic() {
  auto spec = make_valid_spec();
  spec.rope = cubulate::model::RopeSpec{5, 1.0, {1, 1, 1, 0}};
  const auto validation = spec.validate();
  expect(!validation.ok(), "invalid RoPE contract was accepted");
  bool saw_rope_issue = false;
  for (const auto& issue : validation.issues) {
    saw_rope_issue = saw_rope_issue || issue.code.rfind("invalid_rope", 0) == 0 ||
                     issue.code == "rope_dimension_exceeds_head";
  }
  expect(saw_rope_issue, "invalid RoPE contract produced no RoPE diagnostic");
}

void test_invalid_quantization_and_artifact_contracts_are_diagnostic() {
  auto quantized = make_valid_spec();
  quantized.quantization = cubulate::model::QuantSpec{"w8a8", 8, 8, 8,
                                                   cubulate::model::QuantizationGranularity::PerGroup,
                                                   0, true, {}};
  auto validation = quantized.validate();
  expect(!validation.ok(), "invalid quantization contract was accepted");

  auto artifact = make_valid_spec();
  artifact.artifact->format.clear();
  artifact.artifact->source_contract_fingerprint = "fp";
  artifact.artifact->source_contract_fingerprint_algorithm.clear();
  validation = artifact.validate();
  expect(!validation.ok(), "invalid artifact identity was accepted");
  bool saw_artifact_issue = false;
  for (const auto& issue : validation.issues) {
    saw_artifact_issue = saw_artifact_issue || issue.code.rfind("missing_artifact", 0) == 0;
  }
  expect(saw_artifact_issue, "invalid artifact identity produced no diagnostic");
}

void test_invalid_model_contract_is_diagnostic() {
  auto spec = make_valid_spec();
  spec.key_value_head_count = 3;
  spec.blocks[0].index = 2;
  spec.blocks[0].nodes[0].name.clear();
  spec.blocks[0].tensors[0].role = TensorRole::Unknown;
  spec.state.slots[0].quantized = true;
  spec.state.slots[0].quantization_group_size = 0;
  spec.blocks[0].nodes[0].state_reads = {"missing_state"};
  spec.blocks[0].tensors[0].block_index = 4;
  const auto validation = spec.validate();
  expect(!validation.ok(), "invalid model IR was accepted");
  expect(validation.issues.size() >= 6, "invalid model IR produced too few diagnostics");
}

class TestAdapter final : public cubulate::model::ArchitectureAdapter {
 public:
  explicit TestAdapter(std::uint32_t confidence) : confidence_(confidence) {}

  cubulate::model::AdapterMatch probe(const cubulate::model::SourceModelView&) const override {
    return {"test", "1", confidence_, {"test adapter"}};
  }

  ModelSpec build_model_spec(const cubulate::model::SourceModelView&) const override {
    return make_valid_spec();
  }

 private:
  std::uint32_t confidence_;
};

void test_adapter_registry_selects_highest_confidence() {
  cubulate::model::ArchitectureAdapterRegistry registry;
  registry.register_adapter(std::make_shared<TestAdapter>(10));
  registry.register_adapter(std::make_shared<TestAdapter>(90));
  const auto result = registry.probe({"test", "fixture", {}, {}});
  expect(result.matched(), "adapter registry did not find a match");
  expect(result.match.confidence == 90, "adapter registry ignored confidence");
  expect(registry.size() == 2, "adapter registry size is incorrect");
}

void test_adapter_registry_rejects_ambiguous_winner() {
  cubulate::model::ArchitectureAdapterRegistry registry;
  registry.register_adapter(std::make_shared<TestAdapter>(90));
  registry.register_adapter(std::make_shared<TestAdapter>(90));
  const auto result = registry.probe({"test", "fixture", {}, {}});
  expect(result.ambiguous, "adapter registry hid an ambiguous winner");
  expect(!result.matched(), "ambiguous adapter selection was reported as matched");
  expect(result.tied_matches.size() == 2, "adapter registry lost tied candidates");
}

void test_shape_contract_rejects_zero_and_empty_symbol() {
  expect(!ShapeDim::constant(0).valid(), "zero shape dimension was accepted");
  expect(!ShapeDim::named("").valid(), "empty symbolic shape dimension was accepted");
  expect(ShapeDim::named("batch").valid(), "valid symbolic shape dimension was rejected");
}

void test_shared_lowering_returns_no_match_for_unknown_source() {
  cubulate::model::SourceModelView source;
  source.format = "gguf";
  source.identifier = "unknown-fixture.gguf";
  source.metadata.push_back(
      cubulate::model::SourceMetadataView{"general.architecture", "unknown_decoder", {}, {}});
  const auto lowered = cubulate::model::lower_source_model(source);
  expect(!lowered.has_value(), "shared lowering claimed an unknown architecture");
}

}  // namespace

int main() {
  try {
    test_valid_model_contract_and_stable_debug_output();
    test_invalid_model_contract_is_diagnostic();
    test_invalid_rope_contract_is_diagnostic();
    test_invalid_quantization_and_artifact_contracts_are_diagnostic();
    test_adapter_registry_selects_highest_confidence();
    test_adapter_registry_rejects_ambiguous_winner();
    test_shape_contract_rejects_zero_and_empty_symbol();
    test_shared_lowering_returns_no_match_for_unknown_source();
    return 0;
  } catch (const std::exception& error) {
    return (std::cerr << "Model IR test failed: " << error.what() << "\n", 1);
  }
}
