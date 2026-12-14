#include "cubulate/model/qwen35_adapter.hpp"
#include "cubulate/model/gguf_source_adapter.hpp"
#include "cubulate/gguf/types.hpp"
#include "cubulate/runtime/kv_cache_plan.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using cubulate::model::BlockKind;
using cubulate::model::DataType;
using cubulate::model::Qwen35ArchitectureAdapter;
using cubulate::model::SourceMetadataView;
using cubulate::model::SourceModelView;
using cubulate::model::SourceTensorView;
using cubulate::model::StateSlotKind;
using cubulate::model::TensorRole;

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void add_scalar(SourceModelView& source, std::string key, std::uint64_t value) {
  source.metadata.push_back(SourceMetadataView{std::move(key), std::to_string(value), {}, {}});
}

void add_float(SourceModelView& source, std::string key, std::string value) {
  source.metadata.push_back(SourceMetadataView{std::move(key), std::move(value), {}, {}});
}

void add_string(SourceModelView& source, std::string key, std::string value) {
  source.metadata.push_back(SourceMetadataView{std::move(key), std::move(value), {}, {}});
}

void add_array(SourceModelView& source, std::string key, std::vector<std::int64_t> values) {
  SourceMetadataView metadata;
  metadata.key = std::move(key);
  metadata.integer_values = std::move(values);
  source.metadata.push_back(std::move(metadata));
}

void add_tensor(SourceModelView& source, std::string name, std::vector<std::uint64_t> dimensions,
                std::string dtype = "F16") {
  source.tensors.push_back(
      SourceTensorView{std::move(name), std::move(dimensions), std::move(dtype)});
}

SourceModelView make_source() {
  SourceModelView source;
  source.format = "gguf";
  source.identifier = "qwen35-fixture.gguf";
  add_string(source, "general.architecture", "qwen35");
  add_scalar(source, "qwen35.block_count", 2);
  add_scalar(source, "qwen35.embedding_length", 8);
  add_scalar(source, "qwen35.attention.head_count", 2);
  add_array(source, "qwen35.attention.head_count_kv", {0, 1});
  add_scalar(source, "qwen35.context_length", 128);
  add_float(source, "qwen35.attention.layer_norm_rms_epsilon", "0.000001");
  add_scalar(source, "qwen35.rope.dimension_count", 4);
  add_float(source, "qwen35.rope.freq_base", "10000000.0");
  add_array(source, "qwen35.rope.dimension_sections", {1, 1, 0, 0});
  add_scalar(source, "qwen35.full_attention_interval", 2);
  add_scalar(source, "qwen35.mtp.draft_head_count", 1);
  add_scalar(source, "qwen35.mtp.proposal_length", 4);
  add_scalar(source, "tokenizer.ggml.tokens", 32);

  add_tensor(source, "token_embd.weight", {8, 32});
  add_tensor(source, "output.weight", {8, 32});
  add_tensor(source, "output_norm.weight", {8});

  // Layer 0 is hybrid: QKV is fused and no separate K/V projections exist.
  add_tensor(source, "blk.0.attn_norm.weight", {8});
  add_tensor(source, "blk.0.attn_qkv.weight", {24, 8}, "Q8_0");
  add_tensor(source, "blk.0.attn_gate.weight", {8, 8}, "Q8_0");
  add_tensor(source, "blk.0.ssm_alpha.weight", {2, 8}, "Q8_0");
  add_tensor(source, "blk.0.ssm_beta.weight", {2, 8}, "Q8_0");
  add_tensor(source, "blk.0.ssm_out.weight", {8, 8}, "Q8_0");
  add_tensor(source, "blk.0.ssm_conv1d.weight", {8, 3});
  add_tensor(source, "blk.0.ffn_norm.weight", {8});
  add_tensor(source, "blk.0.ffn_gate.weight", {16, 8}, "Q8_0");
  add_tensor(source, "blk.0.ffn_up.weight", {16, 8}, "Q8_0");
  add_tensor(source, "blk.0.ffn_down.weight", {8, 16}, "Q8_0");

  // Layer 1 is full attention because the interval divides layer index + 1.
  add_tensor(source, "blk.1.attn_norm.weight", {8});
  add_tensor(source, "blk.1.attn_q.weight", {8, 8}, "Q8_0");
  add_tensor(source, "blk.1.attn_k.weight", {4, 8}, "Q8_0");
  add_tensor(source, "blk.1.attn_v.weight", {4, 8}, "Q8_0");
  add_tensor(source, "blk.1.attn_output.weight", {8, 8}, "Q8_0");
  add_tensor(source, "blk.1.ffn_norm.weight", {8});
  add_tensor(source, "blk.1.ffn_gate.weight", {16, 8}, "Q8_0");
  add_tensor(source, "blk.1.ffn_up.weight", {16, 8}, "Q8_0");
  add_tensor(source, "blk.1.ffn_down.weight", {8, 16}, "Q8_0");
  return source;
}

void test_probe_and_lowering() {
  const auto source = make_source();
  Qwen35ArchitectureAdapter adapter;
  const auto match = adapter.probe(source);
  expect(match.matched(), "qwen35 adapter did not match qwen35 source");
  expect(match.confidence == 100, "qwen35 adapter confidence changed");

  const auto spec = adapter.build_model_spec(source);
  expect(spec.validate().ok(), "lowered qwen35 ModelSpec failed validation");
  expect(spec.layer_count == 2, "wrong qwen35 layer count");
  expect(spec.vocabulary_size == 32, "wrong qwen35 vocabulary size");
  expect(spec.rope.has_value(), "Qwen35 RoPE metadata was not lowered");
  expect(spec.rope->dimension_count == 4, "wrong Qwen35 RoPE dimension count");
  expect(spec.rope->frequency_base == 10000000.0, "wrong Qwen35 RoPE frequency base");
  expect(spec.rope->dimension_sections == std::vector<std::uint64_t>({1, 1, 0, 0}),
         "wrong Qwen35 RoPE dimension sections");
  expect(spec.quantization.has_value(), "Qwen35 source quantization was not lowered");
  if (spec.quantization->scheme != "source-native" || spec.quantization->weight_bits != 8) {
    throw std::runtime_error("Qwen35 source quantization precision was not lowered: scheme=" +
                             spec.quantization->scheme +
                             " bits=" + std::to_string(spec.quantization->weight_bits) +
                             " options=" + std::to_string(spec.quantization->weight_bit_options.size()));
  }
  expect(spec.rms_norm_epsilon.has_value() && *spec.rms_norm_epsilon == 0.000001F,
         "Qwen35 RMSNorm epsilon was not lowered");
  expect(spec.blocks[0].kind == BlockKind::Hybrid, "layer 0 should be hybrid");
  expect(spec.blocks[1].kind == BlockKind::Attention, "layer 1 should be full attention");
  expect(!spec.blocks[0].has_key_value_state, "hybrid block should not declare KV state");
  expect(spec.blocks[1].has_key_value_state, "full-attention block should declare KV state");
  expect(spec.blocks[1].key_value_head_count == 1,
         "adapter did not preserve the per-layer KV head count");
  expect(spec.blocks[1].key_head_dim == 8 && spec.blocks[1].value_head_dim == 8,
         "adapter did not lower per-layer KV head dimensions");
  expect(!spec.blocks[0].tensors.empty(), "layer tensor bindings were not assigned to block 0");
  expect(spec.blocks[1].tensors.size() > 1, "layer tensor bindings were not assigned to block 1");
  expect(spec.tensors.size() == 3, "global tensor bindings were not separated from blocks");
  expect(spec.tensors[0].role == TensorRole::TokenEmbedding, "embedding role was not resolved");
  expect(spec.mtp.has_value() && spec.mtp->enabled, "MTP metadata was not lowered");
  expect(spec.mtp->proposal_length == 4, "wrong MTP proposal length");
  expect(spec.state.slots.size() == 4, "unexpected hybrid/full/MTP state slots");
  expect(spec.state.slots[0].kind == StateSlotKind::Recurrent,
         "hybrid recurrent state was not described");
}

void test_model_spec_drives_kv_plan() {
  const auto source = make_source();
  Qwen35ArchitectureAdapter adapter;
  const auto spec = adapter.build_model_spec(source);
  cubulate::runtime::KvCachePlanOptions options;
  options.context_length_override = 128;
  options.bytes_per_element = 2;
  const auto plan = cubulate::runtime::build_kv_cache_plan(spec, options, source.identifier);
  expect(plan.plan_ready, "ModelSpec KV plan should be ready");
  expect(plan.architecture == "qwen35", "ModelSpec KV plan lost architecture");
  expect(plan.layers.size() == 2, "ModelSpec KV plan has wrong layer count");
  expect(plan.layers[0].total_bytes == 0, "hybrid ModelSpec block allocated KV storage");
  expect(plan.layers[1].kv_head_count == 1, "ModelSpec KV plan lost KV head count");
  expect(plan.layers[1].head_dim == 8, "ModelSpec KV plan lost KV head dimension");
  expect(plan.layers[1].key_bytes == 2048 && plan.layers[1].value_bytes == 2048,
         "ModelSpec KV plan calculated unexpected layer bytes");

  auto int8_spec = spec;
  int8_spec.quantization->kv_cache_bits = 8;
  const auto int8_plan = cubulate::runtime::build_kv_cache_plan(int8_spec, options, source.identifier);
  expect(int8_plan.bytes_per_element == 1,
         "ModelSpec KV precision was not lowered into the cache plan");
  expect(int8_plan.layers[1].key_bytes == 1024 && int8_plan.layers[1].value_bytes == 1024,
         "ModelSpec INT8 KV precision produced the wrong byte count");

  auto compatibility_options = options;
  compatibility_options.use_model_quantization = false;
  const auto compatibility_plan = cubulate::runtime::build_kv_cache_plan(
      int8_spec, compatibility_options, source.identifier);
  expect(compatibility_plan.bytes_per_element == 2,
         "explicit legacy KV planner override was ignored");
}

void test_mixed_source_precision_is_explicit() {
  auto source = make_source();
  source.tensors.back().data_type = "Q4_K";
  Qwen35ArchitectureAdapter adapter;
  const auto spec = adapter.build_model_spec(source);
  expect(spec.quantization.has_value(), "mixed source quantization was not lowered");
  expect(spec.quantization->scheme == "source-mixed" && spec.quantization->weight_bits == 0,
         "mixed source quantization was presented as uniform precision");
  expect(spec.quantization->weight_bit_options == std::vector<std::uint8_t>({4, 8}),
         "mixed source quantization options were not canonicalized");
}

void test_non_qwen_source_is_not_claimed() {
  SourceModelView source;
  add_string(source, "general.architecture", "llama");
  Qwen35ArchitectureAdapter adapter;
  expect(!adapter.probe(source).matched(), "qwen35 adapter claimed a llama source");
}

void test_gguf_source_view_preserves_typed_headers() {
  cubulate::gguf::ModelInfo info;
  info.path = "fixture.gguf";
  cubulate::gguf::MetadataEntry metadata;
  metadata.key = "qwen35.attention.head_count_kv";
  metadata.value_int_array = {0, 2};
  info.metadata.push_back(metadata);
  cubulate::gguf::TensorInfo tensor;
  tensor.name = "blk.0.attn_qkv.weight";
  tensor.dimensions = {24, 8};
  tensor.ggml_type = 8;
  info.tensors.push_back(tensor);

  const auto source = cubulate::model::make_source_model_view(info);
  expect(source.format == "gguf", "GGUF source view lost its format");
  expect(source.identifier == "fixture.gguf", "GGUF source view lost its identifier");
  expect(source.metadata.size() == 1 && source.metadata[0].integer_values.size() == 2,
         "GGUF typed metadata array was not preserved");
  expect(source.tensors.size() == 1 && source.tensors[0].data_type == "Q8_0",
         "GGUF tensor type was not normalized into source view");
}

}  // namespace

int main() {
  try {
    test_probe_and_lowering();
    test_model_spec_drives_kv_plan();
    test_mixed_source_precision_is_explicit();
    test_non_qwen_source_is_not_claimed();
    test_gguf_source_view_preserves_typed_headers();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Qwen35 adapter test failed: " << error.what() << "\n";
    return 1;
  }
}
