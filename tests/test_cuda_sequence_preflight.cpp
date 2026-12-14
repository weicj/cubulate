#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "cubulate/model/model_ir.hpp"
#include "cubulate/runtime/cuda_sequence_preflight.hpp"

namespace {

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void expect_throws(const char* label, const auto& callable) {
  try {
    callable();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error(std::string("expected failure: ") + label);
}

void add_binding(cubulate::runtime::LoadedCudaModel& model, std::uint64_t layer_index,
                 const std::string& role, const std::vector<std::uint64_t>& dimensions,
                 bool bound = true, bool cuda_resident = true) {
  cubulate::runtime::WeightBindingEntry binding;
  binding.catalog_index = model.weight_bindings.entries.size();
  binding.name = "blk." + std::to_string(layer_index) + "." + role;
  binding.type_name = role == "shortconv.conv.weight" ? "F32" : "Q5_K";
  binding.dimensions = dimensions;
  binding.layer_index = layer_index;
  binding.role = role;
  binding.planned_bytes = 1;
  binding.cuda_resident = cuda_resident;
  binding.bound = bound;
  if (bound) {
    binding.loaded_tensor_index = binding.catalog_index;
  }
  binding.device_index = 0;
  binding.buffer_bytes = bound ? 1 : 0;
  binding.uploaded_bytes = bound ? 1 : 0;
  model.weight_bindings.name_to_binding.emplace(binding.name, binding.catalog_index);
  model.weight_bindings.entries.push_back(std::move(binding));
  if (bound) {
    ++model.weight_bindings.bound_weight_count;
  }
}

void add_executable_layer(cubulate::runtime::LoadedCudaModel& model, std::uint64_t layer_index) {
  add_binding(model, layer_index, "ffn_norm.weight", {64});
  add_binding(model, layer_index, "ffn_gate.weight", {64, 8});
  add_binding(model, layer_index, "ffn_up.weight", {64, 8});
  add_binding(model, layer_index, "ffn_down.weight", {8, 64});
  add_binding(model, layer_index, "shortconv.in_proj.weight", {64, 192});
  add_binding(model, layer_index, "shortconv.conv.weight", {3, 64});
  add_binding(model, layer_index, "shortconv.out_proj.weight", {64, 64});
}

void add_standard_block_layer(cubulate::runtime::LoadedCudaModel& model, std::uint64_t layer_index) {
  add_binding(model, layer_index, "attn_norm.weight", {64});
  add_binding(model, layer_index, "ffn_norm.weight", {64});
  add_binding(model, layer_index, "attn_q.weight", {64, 16});
  add_binding(model, layer_index, "attn_k.weight", {64, 8});
  add_binding(model, layer_index, "attn_v.weight", {64, 8});
  add_binding(model, layer_index, "attn_output.weight", {16, 64});
  add_binding(model, layer_index, "ffn_gate.weight", {64, 8});
  add_binding(model, layer_index, "ffn_up.weight", {64, 8});
  add_binding(model, layer_index, "ffn_down.weight", {8, 64});
}

void add_qwen35_metadata(cubulate::runtime::LoadedCudaModel& model, std::uint64_t block_count) {
  model.plan.architecture = "qwen35";
  model.plan.block_count_key = "qwen35.block_count";
  model.weight_bindings.architecture = model.plan.architecture;
  model.model_info.path = "fixture.gguf";
  model.model_info.metadata.clear();
  model.model_info.tensors.clear();
  const auto add_metadata_uint = [&](const std::string& key, std::uint64_t value) {
    cubulate::gguf::MetadataEntry entry;
    entry.key = key;
    entry.type = cubulate::gguf::MetadataType::UInt32;
    entry.type_name = "u32";
    entry.value_uint = value;
    entry.summary = std::to_string(value);
    model.model_info.metadata.push_back(std::move(entry));
  };
  add_metadata_uint("qwen35.block_count", block_count);
  add_metadata_uint("qwen35.ssm.conv_kernel", 4);
  add_metadata_uint("qwen35.ssm.state_size", 4);
  add_metadata_uint("qwen35.ssm.group_count", 4);
  add_metadata_uint("qwen35.ssm.time_step_rank", 8);
  add_metadata_uint("qwen35.ssm.inner_size", 32);
  model.model_info.metadata_count = model.model_info.metadata.size();
}

void add_tensor_info(cubulate::runtime::LoadedCudaModel& model, const std::string& name,
                     const std::vector<std::uint64_t>& dimensions) {
  std::uint64_t element_count = 1;
  for (const auto dimension : dimensions) {
    element_count *= dimension;
  }
  cubulate::gguf::TensorInfo tensor;
  tensor.name = name;
  tensor.dimensions = dimensions;
  tensor.ggml_type = 0;
  tensor.physical_size = element_count * 4;
  tensor.logical_size = element_count * 4;
  model.model_info.tensors.push_back(std::move(tensor));
  model.model_info.tensor_count = model.model_info.tensors.size();
}

void add_qwen35_hybrid_layer(cubulate::runtime::LoadedCudaModel& model, std::uint64_t layer_index,
                             bool bind_hybrid_attention) {
  add_binding(model, layer_index, "attn_norm.weight", {64});
  add_binding(model, layer_index, "post_attention_norm.weight", {64});
  add_binding(model, layer_index, "attn_qkv.weight", {64, 64}, bind_hybrid_attention);
  add_binding(model, layer_index, "attn_gate.weight", {64, 32}, bind_hybrid_attention);
  add_binding(model, layer_index, "ssm_alpha.weight", {64, 8}, bind_hybrid_attention);
  add_binding(model, layer_index, "ssm_beta.weight", {64, 8}, bind_hybrid_attention);
  add_binding(model, layer_index, "ssm_out.weight", {32, 64}, bind_hybrid_attention);
  add_binding(model, layer_index, "ffn_gate.weight", {64, 8});
  add_binding(model, layer_index, "ffn_up.weight", {64, 8});
  add_binding(model, layer_index, "ffn_down.weight", {8, 64});

  const auto prefix = "blk." + std::to_string(layer_index) + ".";
  add_tensor_info(model, prefix + "attn_qkv.weight", {64, 64});
  add_tensor_info(model, prefix + "attn_gate.weight", {64, 32});
  add_tensor_info(model, prefix + "ssm_alpha.weight", {64, 8});
  add_tensor_info(model, prefix + "ssm_beta.weight", {64, 8});
  add_tensor_info(model, prefix + "ssm_out.weight", {32, 64});
  add_tensor_info(model, prefix + "ssm_a", {8});
  add_tensor_info(model, prefix + "ssm_dt.bias", {8});
  add_tensor_info(model, prefix + "ssm_norm.weight", {4});
  add_tensor_info(model, prefix + "ssm_conv1d.weight", {4, 64});
}

cubulate::model::ModelSpec make_hybrid_model_spec(bool include_state_contract) {
  cubulate::model::ModelSpec spec;
  spec.architecture = "qwen35";
  spec.family = "qwen";
  spec.layer_count = 1;
  spec.hidden_size = 64;
  spec.attention_head_count = 8;
  spec.key_value_head_count = 8;
  spec.head_dim = 8;
  spec.activation_dtype = cubulate::model::DataType::F16;
  spec.weight_dtype = cubulate::model::DataType::I8;

  cubulate::model::BlockSpec block;
  block.index = 0;
  block.kind = cubulate::model::BlockKind::Hybrid;
  block.attention_head_count = 8;
  block.key_value_head_count = 8;
  block.has_key_value_state = false;
  const auto add_tensor = [&](cubulate::model::TensorRole role, const std::string& suffix,
                              const std::vector<std::uint64_t>& dimensions) {
    cubulate::model::TensorBinding binding;
    binding.role = role;
    binding.source_name = "blk.0." + suffix;
    binding.dtype = cubulate::model::DataType::I8;
    binding.block_index = 0;
    for (const auto dimension : dimensions) {
      binding.shape.dimensions.push_back(cubulate::model::ShapeDim::constant(dimension));
    }
    block.tensors.push_back(std::move(binding));
  };
  add_tensor(cubulate::model::TensorRole::AttentionNorm, "attn_norm.weight", {64});
  add_tensor(cubulate::model::TensorRole::AttentionQkv, "attn_qkv.weight", {64, 64});
  add_tensor(cubulate::model::TensorRole::SsmOutput, "attn_gate.weight", {64, 32});
  add_tensor(cubulate::model::TensorRole::SsmAlpha, "ssm_alpha.weight", {64, 8});
  add_tensor(cubulate::model::TensorRole::SsmBeta, "ssm_beta.weight", {64, 8});
  add_tensor(cubulate::model::TensorRole::SsmOutput, "ssm_out.weight", {32, 64});
  add_tensor(cubulate::model::TensorRole::Auxiliary, "ssm_a", {8});
  add_tensor(cubulate::model::TensorRole::Auxiliary, "ssm_dt.bias", {8});
  add_tensor(cubulate::model::TensorRole::SsmOutput, "ssm_norm.weight", {4});
  add_tensor(cubulate::model::TensorRole::ShortconvKernel, "ssm_conv1d.weight", {4, 64});
  add_tensor(cubulate::model::TensorRole::FfnNorm, "post_attention_norm.weight", {64});
  add_tensor(cubulate::model::TensorRole::FfnGate, "ffn_gate.weight", {64, 8});
  add_tensor(cubulate::model::TensorRole::FfnUp, "ffn_up.weight", {64, 8});
  add_tensor(cubulate::model::TensorRole::FfnDown, "ffn_down.weight", {8, 64});
  block.nodes.push_back({cubulate::model::NodeKind::Conv1d, "shortconv", {},
                         {"layer.0.conv"}, {"layer.0.conv"}, false});
  block.nodes.push_back({cubulate::model::NodeKind::Ssm, "ssm", {},
                         {"layer.0.recurrent", "layer.0.conv"},
                         {"layer.0.recurrent", "layer.0.conv"}, false});
  spec.blocks.push_back(std::move(block));

  if (include_state_contract) {
    cubulate::model::StateSlotSpec recurrent;
    recurrent.name = "layer.0.recurrent";
    recurrent.kind = cubulate::model::StateSlotKind::Recurrent;
    recurrent.dtype = cubulate::model::DataType::F16;
    recurrent.shape.dimensions = {cubulate::model::ShapeDim::named("batch"),
                                  cubulate::model::ShapeDim::constant(4),
                                  cubulate::model::ShapeDim::constant(4),
                                  cubulate::model::ShapeDim::constant(32)};
    recurrent.supports_rollback = true;
    spec.state.slots.push_back(std::move(recurrent));
    cubulate::model::StateSlotSpec convolution;
    convolution.name = "layer.0.conv";
    convolution.kind = cubulate::model::StateSlotKind::Convolution;
    convolution.dtype = cubulate::model::DataType::F16;
    convolution.shape.dimensions = {cubulate::model::ShapeDim::named("batch"),
                                    cubulate::model::ShapeDim::constant(64),
                                    cubulate::model::ShapeDim::constant(4)};
    convolution.supports_rollback = true;
    spec.state.slots.push_back(std::move(convolution));
  }
  return spec;
}

cubulate::runtime::LoadedCudaModel make_model(std::uint64_t block_count) {
  cubulate::runtime::LoadedCudaModel model;
  model.plan.path = "fixture.gguf";
  model.plan.architecture = "lfm2";
  model.plan.block_count_key = "lfm2.block_count";
  model.plan.block_count = block_count;
  model.plan.block_count_ready = block_count != 0;
  model.weight_bindings.path = model.plan.path;
  model.weight_bindings.architecture = model.plan.architecture;
  model.weight_bindings.ready = true;
  return model;
}

void test_executable_range_scans_prefix_and_blocked_layer() {
  auto model = make_model(3);
  add_executable_layer(model, 0);
  add_executable_layer(model, 1);

  const auto plan = cubulate::runtime::plan_cuda_sequence_executable_range(model, 0, 3, "test");
  expect(plan.model_block_count == 3, "bad block count");
  expect(plan.layer_start == 0, "bad layer start");
  expect(plan.requested_layer_count == 3, "bad requested count");
  expect(plan.requested_layer_end_exclusive == 3, "bad requested end");
  expect(plan.executable_layer_count == 2, "bad executable prefix");
  expect(plan.executable_layer_end_exclusive == 2, "bad executable end");
  expect(plan.first_unexecutable_layer_index.has_value(), "expected blocked layer");
  expect(*plan.first_unexecutable_layer_index == 2, "bad blocked index");
  expect(plan.first_unexecutable_layer_reason == "missing_shortconv", "bad blocked reason");
  expect(plan.layer_range_valid, "expected valid range");
  expect(!plan.all_requested_layers_executable, "scan should not be fully executable");
  expect(plan.layer_contracts.size() == 3, "bad contract count");
  expect(plan.layer_contracts[0].executable, "layer 0 should be executable");
  expect(plan.layer_contracts[1].executable, "layer 1 should be executable");
  expect(!plan.layer_contracts[2].executable, "layer 2 should be blocked");
  expect(plan.layer_contracts[2].reason == "missing_shortconv", "bad layer reason");
}

void test_standard_block_executable_range_scans_prefix_and_blocked_layer() {
  auto model = make_model(3);
  add_standard_block_layer(model, 0);
  add_standard_block_layer(model, 1);

  const auto plan = cubulate::runtime::plan_cuda_sequence_executable_range(
      model, 0, 3, "test",
      cubulate::runtime::CudaSequenceExecutionContractKind::SessionDecodeStandardBlock);
  expect(plan.execution_contract_kind ==
             cubulate::runtime::CudaSequenceExecutionContractKind::SessionDecodeStandardBlock,
         "bad execution contract kind");
  expect(plan.executable_layer_count == 2, "bad standard-block executable prefix");
  expect(plan.first_unexecutable_layer_index.has_value(), "expected blocked standard-block layer");
  expect(*plan.first_unexecutable_layer_index == 2, "bad standard-block blocked index");
  expect(plan.first_unexecutable_layer_reason == "missing_norm",
         "bad standard-block blocked reason");
  expect(plan.layer_contracts.size() == 3, "bad standard-block contract count");
  expect(plan.layer_contracts[0].execution_contract_kind ==
             cubulate::runtime::CudaSequenceExecutionContractKind::SessionDecodeStandardBlock,
         "bad per-layer execution contract kind");
  expect(plan.layer_contracts[0].has_norm, "standard-block layer should have norm");
  expect(plan.layer_contracts[0].norm_shape_ready, "standard-block norm should be ready");
  expect(plan.layer_contracts[0].has_attention, "standard-block layer should have attention");
  expect(plan.layer_contracts[0].attention_shape_ready,
         "standard-block attention should be ready");
  expect(!plan.layer_contracts[0].has_shortconv, "standard-block layer should not have shortconv");
  expect(plan.layer_contracts[0].has_ffn, "standard-block layer should have FFN");
}

void test_layer_count_resolution_modes() {
  auto model = make_model(3);
  add_executable_layer(model, 0);
  add_executable_layer(model, 1);

  const auto explicit_range =
      cubulate::runtime::resolve_cuda_sequence_layer_count(model, 0, "2", "test");
  expect(explicit_range.layer_count_source == "cli", "bad explicit source");
  expect(explicit_range.resolved_layer_count == 2, "bad explicit resolved count");
  expect(explicit_range.executable_range.all_requested_layers_executable,
         "explicit two-layer range should be ready");
  expect(explicit_range.layer_contract_range.layer_contracts.size() == 2,
         "explicit scan should cover two layers");

  const auto ready = cubulate::runtime::resolve_cuda_sequence_layer_count(model, 0, "ready", "test");
  expect(ready.layer_count_source == "runtime_contract", "bad ready source");
  expect(ready.resolved_layer_count == 2, "bad ready resolved count");
  expect(ready.executable_range.all_requested_layers_executable,
         "ready executable range should be executable");
  expect(ready.layer_contract_range.layer_contracts.size() == 3, "ready scan should cover model");
  expect(!ready.layer_contract_range.all_requested_layers_executable,
         "ready scan should preserve blocked layer");
  expect(ready.layer_contract_range.first_unexecutable_layer_index.has_value(),
         "ready scan should record blocked layer");
  expect(*ready.layer_contract_range.first_unexecutable_layer_index == 2,
         "bad ready blocked layer");

  const auto auto_range =
      cubulate::runtime::resolve_cuda_sequence_layer_count(model, 0, "auto", "test");
  expect(auto_range.layer_count_source == "model_metadata", "bad auto source");
  expect(auto_range.resolved_layer_count == 3, "bad auto resolved count");
  expect(!auto_range.executable_range.all_requested_layers_executable,
         "auto full-model range should not be executable");
  expect(auto_range.executable_range.executable_layer_count == 2, "bad auto executable count");
  expect(auto_range.layer_contract_range.layer_contracts.size() == 3,
         "auto scan should cover model");
}

void test_standard_block_layer_count_resolution_modes() {
  auto model = make_model(3);
  add_standard_block_layer(model, 0);
  add_standard_block_layer(model, 1);

  const auto ready = cubulate::runtime::resolve_cuda_sequence_layer_count(
      model, 0, "ready", "test",
      cubulate::runtime::CudaSequenceExecutionContractKind::SessionDecodeStandardBlock);
  expect(ready.execution_contract_kind ==
             cubulate::runtime::CudaSequenceExecutionContractKind::SessionDecodeStandardBlock,
         "bad standard-block resolution contract kind");
  expect(ready.layer_count_source == "runtime_contract", "bad standard-block ready source");
  expect(ready.resolved_layer_count == 2, "bad standard-block ready resolved count");
  expect(ready.executable_range.all_requested_layers_executable,
         "standard-block ready executable range should pass");
  expect(ready.layer_contract_range.layer_contracts.size() == 3,
         "standard-block ready scan should cover model");
  expect(ready.layer_contract_range.first_unexecutable_layer_index.has_value(),
         "standard-block ready scan should record blocked layer");
  expect(*ready.layer_contract_range.first_unexecutable_layer_index == 2,
         "bad standard-block ready blocked layer");
  expect(ready.layer_contract_range.first_unexecutable_layer_reason == "missing_norm",
         "bad standard-block ready blocked reason");
}

void test_autoroute_mixed_range_uses_hybrid_and_standard_contracts() {
  auto model = make_model(2);
  add_qwen35_metadata(model, 2);
  add_qwen35_hybrid_layer(model, 0, false);
  add_standard_block_layer(model, 1);

  const auto plan = cubulate::runtime::plan_cuda_sequence_executable_range(
      model, 0, 2, "test",
      cubulate::runtime::CudaSequenceExecutionContractKind::SessionDecodeAutoRoute);
  expect(plan.execution_contract_kind ==
             cubulate::runtime::CudaSequenceExecutionContractKind::SessionDecodeAutoRoute,
         "bad autoroute execution contract kind");
  expect(plan.all_requested_layers_executable, "autoroute mixed range should be executable");
  expect(plan.executable_layer_count == 2, "autoroute mixed executable count mismatch");
  expect(plan.layer_contracts.size() == 2, "bad autoroute mixed contract count");
  expect(plan.layer_contracts[0].execution_contract_kind ==
             cubulate::runtime::CudaSequenceExecutionContractKind::SessionDecodeQwen35Hybrid,
         "layer 0 should use qwen35 hybrid contract");
  expect(plan.layer_contracts[0].executable, "hybrid layer should be executable");
  expect(plan.layer_contracts[0].binding_ready,
         "hybrid layer should only require bound norm and FFN roles");
  expect(plan.layer_contracts[0].has_attention, "hybrid layer should expose hybrid attention");
  expect(plan.layer_contracts[0].attention_shape_ready,
         "hybrid layer attention contract should be ready");
  expect(plan.layer_contracts[0].reason.empty(), "hybrid layer should not be blocked");
  expect(plan.layer_contracts[1].execution_contract_kind ==
             cubulate::runtime::CudaSequenceExecutionContractKind::SessionDecodeStandardBlock,
         "layer 1 should use standard-block contract");
  expect(plan.layer_contracts[1].executable, "standard layer should be executable");

  const auto ready = cubulate::runtime::resolve_cuda_sequence_layer_count(
      model, 0, "ready", "test",
      cubulate::runtime::CudaSequenceExecutionContractKind::SessionDecodeAutoRoute);
  expect(ready.execution_contract_kind ==
             cubulate::runtime::CudaSequenceExecutionContractKind::SessionDecodeAutoRoute,
         "bad autoroute ready contract kind");
  expect(ready.resolved_layer_count == 2, "autoroute ready should keep both layers");
  expect(ready.executable_range.all_requested_layers_executable,
         "autoroute ready executable range should pass");
}

void test_adapter_model_spec_owns_hybrid_contract() {
  auto model = make_model(1);
  add_qwen35_hybrid_layer(model, 0, true);
  model.model_info.metadata.clear();
  model.model_info.metadata_count = 0;
  model.model_spec = make_hybrid_model_spec(true);

  const auto plan = cubulate::runtime::plan_cuda_sequence_executable_range(
      model, 0, 1, "test",
      cubulate::runtime::CudaSequenceExecutionContractKind::SessionDecodeAutoRoute);
  expect(plan.all_requested_layers_executable,
         "adapter-backed hybrid contract should not need qwen35 metadata");
  expect(plan.layer_contracts[0].execution_contract_kind ==
             cubulate::runtime::CudaSequenceExecutionContractKind::SessionDecodeQwen35Hybrid,
         "adapter-backed layer should use hybrid contract");

  auto incomplete = make_model(1);
  add_qwen35_metadata(incomplete, 1);
  add_qwen35_hybrid_layer(incomplete, 0, true);
  incomplete.model_spec = make_hybrid_model_spec(false);
  const auto blocked = cubulate::runtime::plan_cuda_sequence_executable_range(
      incomplete, 0, 1, "test",
      cubulate::runtime::CudaSequenceExecutionContractKind::SessionDecodeAutoRoute);
  expect(!blocked.all_requested_layers_executable,
         "incomplete adapter state must not fall back to qwen35 metadata");
  expect(blocked.first_unexecutable_layer_reason == "model_spec_hybrid_state_not_ready",
         "unexpected incomplete ModelSpec reason");
}

void test_tail_ready_resolution() {
  auto model = make_model(3);
  add_executable_layer(model, 0);
  add_executable_layer(model, 1);

  const auto ready_tail =
      cubulate::runtime::resolve_cuda_sequence_layer_count(model, 1, "ready", "test");
  expect(ready_tail.layer_count_source == "runtime_contract", "bad tail source");
  expect(ready_tail.resolved_layer_count == 1, "bad tail resolved count");
  expect(ready_tail.executable_range.all_requested_layers_executable,
         "tail ready executable range should pass");
  expect(ready_tail.layer_contract_range.layer_contracts.size() == 2,
         "tail ready scan should cover remaining model");
  expect(ready_tail.layer_contract_range.first_unexecutable_layer_index.has_value(),
         "tail ready should preserve blocked layer");
  expect(*ready_tail.layer_contract_range.first_unexecutable_layer_index == 2,
         "bad tail blocked layer");
}

void test_failures() {
  auto model = make_model(2);
  add_executable_layer(model, 0);
  add_executable_layer(model, 1);

  expect_throws("zero layer count", [&] {
    (void)cubulate::runtime::resolve_cuda_sequence_layer_count(model, 0, "0", "test");
  });
  expect_throws("bad layer count parse", [&] {
    (void)cubulate::runtime::resolve_cuda_sequence_layer_count(model, 0, "bad", "test");
  });
  expect_throws("range exceeds block count", [&] {
    (void)cubulate::runtime::plan_cuda_sequence_executable_range(model, 0, 3, "test");
  });
  expect_throws("start outside block count", [&] {
    (void)cubulate::runtime::resolve_cuda_sequence_layer_count(model, 2, "auto", "test");
  });

  auto no_blocks = make_model(0);
  expect_throws("missing block metadata", [&] {
    (void)cubulate::runtime::resolve_cuda_sequence_layer_count(no_blocks, 0, "ready", "test");
  });

  auto no_ready = make_model(1);
  expect_throws("ready without executable prefix", [&] {
    (void)cubulate::runtime::resolve_cuda_sequence_layer_count(no_ready, 0, "ready", "test");
  });
}

}  // namespace

int main() {
  try {
    test_executable_range_scans_prefix_and_blocked_layer();
    test_standard_block_executable_range_scans_prefix_and_blocked_layer();
    test_layer_count_resolution_modes();
    test_standard_block_layer_count_resolution_modes();
    test_autoroute_mixed_range_uses_hybrid_and_standard_contracts();
    test_adapter_model_spec_owns_hybrid_contract();
    test_tail_ready_resolution();
    test_failures();
  } catch (const std::exception& error) {
    std::cerr << "cuda sequence preflight tests failed: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
