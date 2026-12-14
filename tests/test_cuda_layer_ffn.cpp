#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cubulate/runtime/cuda_layer_ffn.hpp"

namespace {

void write_le_u16(std::vector<std::uint8_t>& bytes, std::size_t offset, std::uint16_t value) {
  bytes.at(offset) = static_cast<std::uint8_t>(value & 0xFFU);
  bytes.at(offset + 1) = static_cast<std::uint8_t>((value >> 8U) & 0xFFU);
}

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

std::vector<std::uint8_t> repeat_block(const std::vector<std::uint8_t>& block, std::size_t repeat) {
  std::vector<std::uint8_t> bytes(block.size() * repeat);
  for (std::size_t i = 0; i < repeat; ++i) {
    std::copy(block.begin(), block.end(),
              bytes.begin() + static_cast<std::ptrdiff_t>(i * block.size()));
  }
  return bytes;
}

std::vector<std::uint8_t> q4_k_sample_block() {
  std::vector<std::uint8_t> bytes(144);
  write_le_u16(bytes, 0, 0x3C00);
  write_le_u16(bytes, 2, 0x0000);
  bytes[4] = 1;
  bytes[16] = 0x01;
  bytes[17] = 0x02;
  bytes[18] = 0x03;
  bytes[19] = 0x04;
  return bytes;
}

std::vector<std::uint8_t> q5_k_sample_block() {
  std::vector<std::uint8_t> bytes(176);
  write_le_u16(bytes, 0, 0x3C00);
  write_le_u16(bytes, 2, 0x0000);
  bytes[4] = 1;
  bytes[16] = 0x01;
  bytes[48] = 0x01;
  bytes[49] = 0x02;
  bytes[50] = 0x03;
  bytes[51] = 0x04;
  return bytes;
}

std::vector<std::uint8_t> q6_k_sample_block() {
  std::vector<std::uint8_t> bytes(210);
  bytes[0] = 0x10;
  bytes[1] = 0x2F;
  bytes[32] = 0x13;
  bytes[64] = 0x52;
  bytes[96] = 0x80;
  bytes[128] = 0x4B;
  bytes[192] = 2;
  bytes[194] = 3;
  bytes[196] = static_cast<std::uint8_t>(-1);
  bytes[198] = 4;
  write_le_u16(bytes, 208, 0x3C00);
  return bytes;
}

cubulate::runtime::LoadedCudaTensor make_tensor(const std::string& name, const std::string& type_name,
                                            const std::vector<std::uint64_t>& dimensions,
                                            const std::vector<std::uint8_t>& encoded) {
  cubulate::runtime::LoadedCudaTensor tensor;
  tensor.plan.name = name;
  tensor.plan.type_name = type_name;
  tensor.plan.dimensions = dimensions;
  tensor.plan.planned_size = encoded.size();
  tensor.plan.physical_size = encoded.size();
  tensor.plan.logical_size = encoded.size();
  tensor.plan.gpu_resident = true;
  tensor.stats.uploaded_bytes = encoded.size();
  tensor.buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(encoded.size(), 0);
  tensor.buffer->copy_from_host(encoded.data(), encoded.size());
  return tensor;
}

void add_binding(cubulate::runtime::LoadedCudaModel& model, std::size_t loaded_index,
                 std::size_t catalog_index, std::uint64_t layer_index, const std::string& role) {
  const auto& tensor = model.loaded_tensors.at(loaded_index);
  cubulate::runtime::WeightBindingEntry binding;
  binding.catalog_index = catalog_index;
  binding.name = tensor.plan.name;
  binding.type_name = tensor.plan.type_name;
  binding.dimensions = tensor.plan.dimensions;
  binding.layer_index = layer_index;
  binding.role = role;
  binding.planned_bytes = tensor.plan.planned_size;
  binding.cuda_resident = true;
  binding.bound = true;
  binding.loaded_tensor_index = loaded_index;
  binding.device_index = 0;
  binding.buffer_bytes = tensor.buffer->size_bytes();
  binding.uploaded_bytes = tensor.stats.uploaded_bytes;
  model.weight_bindings.entries.push_back(binding);
  model.weight_bindings.name_to_binding.emplace(binding.name,
                                                model.weight_bindings.entries.size() - 1);
  ++model.weight_bindings.bound_weight_count;
}

cubulate::runtime::LoadedCudaModel make_loaded_model(std::vector<std::uint64_t> gate_dimensions,
                                                 std::vector<std::uint64_t> up_dimensions,
                                                 std::vector<std::uint64_t> down_dimensions,
                                                 const std::string& gate_type = "Q5_K",
                                                 const std::string& up_type = "Q6_K",
                                                 const std::string& down_type = "Q4_K") {
  cubulate::runtime::LoadedCudaModel model;
  model.options.device_index = 0;
  model.loaded_tensors.push_back(make_tensor("blk.0.ffn_gate.weight", gate_type, gate_dimensions,
                                             repeat_block(q5_k_sample_block(), 2)));
  model.loaded_tensors.push_back(make_tensor("blk.0.ffn_up.weight", up_type, up_dimensions,
                                             repeat_block(q6_k_sample_block(), 2)));
  model.loaded_tensors.push_back(make_tensor("blk.0.ffn_down.weight", down_type, down_dimensions,
                                             repeat_block(q4_k_sample_block(), 2)));
  add_binding(model, 0, 0, 0, "ffn_gate.weight");
  add_binding(model, 1, 1, 0, "ffn_up.weight");
  add_binding(model, 2, 2, 0, "ffn_down.weight");
  return model;
}

cubulate::cuda::DeviceBuffer make_hidden(std::size_t hidden_size) {
  std::vector<float> input(hidden_size);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>((i % 17) + 1) / 17.0F;
  }
  cubulate::cuda::DeviceBuffer buffer(input.size() * sizeof(float), 0);
  buffer.copy_from_host(input.data(), input.size() * sizeof(float));
  return buffer;
}

void test_runtime_success() {
  auto model = make_loaded_model({64, 8}, {64, 8}, {8, 64});
  auto hidden = make_hidden(64);
  cubulate::runtime::CudaLayerFfnOptions options;
  options.layer_index = 0;
  auto result = cubulate::runtime::compute_cuda_layer_ffn(model, options, hidden);

  expect(result.device_index == 0, "unexpected device index");
  expect(result.layer_index == 0, "unexpected layer index");
  expect(result.plan.ready, "expected ready plan");
  expect(result.contract.layer_shape_contract_ready, "expected ready contract");
  expect(result.workspace.workspace_ready, "expected ready workspace");
  expect(result.hidden_size == 64, "unexpected hidden size");
  expect(result.ffn_intermediate_size == 8, "unexpected intermediate size");
  expect(result.gate.tensor_name == "blk.0.ffn_gate.weight", "unexpected gate tensor");
  expect(result.gate.ggml_type == 13, "unexpected gate type");
  expect(result.gate.required_encoded_bytes == 352, "unexpected gate bytes");
  expect(result.up.tensor_name == "blk.0.ffn_up.weight", "unexpected up tensor");
  expect(result.up.ggml_type == 14, "unexpected up type");
  expect(result.up.required_encoded_bytes == 420, "unexpected up bytes");
  expect(result.down.tensor_name == "blk.0.ffn_down.weight", "unexpected down tensor");
  expect(result.down.ggml_type == 12, "unexpected down type");
  expect(result.down.required_encoded_bytes == 288, "unexpected down bytes");
  expect(result.gate_workspace.name == "ffn_gate", "unexpected gate workspace");
  expect(result.gate_workspace.allocated_bytes == 32, "unexpected gate workspace bytes");
  expect(result.up_workspace.allocated_bytes == 32, "unexpected up workspace bytes");
  expect(result.fused_workspace.allocated_bytes == 32, "unexpected fused workspace bytes");
  expect(result.output_workspace.name == "ffn_output", "unexpected output workspace");
  expect(result.output_workspace.allocated_bytes == 256, "unexpected output workspace bytes");
  expect(result.gate_projection.output_bytes == 32, "unexpected gate output bytes");
  expect(result.up_projection.output_bytes == 32, "unexpected up output bytes");
  expect(result.fuse.output_bytes == 32, "unexpected fused output bytes");
  expect(result.down_projection.output_bytes == 256, "unexpected output bytes");
}

void test_runtime_validation_errors() {
  {
    auto model = make_loaded_model({64, 8}, {64, 8}, {8, 64});
    auto hidden = make_hidden(63);
    expect_throws("small hidden input",
                  [&]() { (void)cubulate::runtime::compute_cuda_layer_ffn(model, {}, hidden); });
  }
  {
    auto model = make_loaded_model({64, 8}, {64, 8}, {64, 8});
    auto hidden = make_hidden(64);
    expect_throws("bad down shape",
                  [&]() { (void)cubulate::runtime::compute_cuda_layer_ffn(model, {}, hidden); });
  }
  {
    auto model = make_loaded_model({64, 8}, {64, 8}, {8, 64}, "F32", "Q6_K", "Q4_K");
    auto hidden = make_hidden(64);
    expect_throws("bad gate type",
                  [&]() { (void)cubulate::runtime::compute_cuda_layer_ffn(model, {}, hidden); });
  }
  {
    auto model = make_loaded_model({64, 8}, {64, 8}, {8, 64});
    model.weight_bindings.entries.pop_back();
    auto hidden = make_hidden(64);
    expect_throws("missing down role",
                  [&]() { (void)cubulate::runtime::compute_cuda_layer_ffn(model, {}, hidden); });
  }
}

}  // namespace

int main() {
  try {
    test_runtime_success();
    test_runtime_validation_errors();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA layer FFN runtime test failed: " << error.what() << "\n";
    return 1;
  }
}
