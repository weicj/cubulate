#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cubulate/runtime/cuda_layer_ffn_block.hpp"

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

cubulate::runtime::LoadedCudaTensor make_f32_tensor(const std::string& name,
                                                const std::vector<float>& values) {
  cubulate::runtime::LoadedCudaTensor tensor;
  tensor.plan.name = name;
  tensor.plan.type_name = "F32";
  tensor.plan.dimensions = {static_cast<std::uint64_t>(values.size())};
  tensor.plan.planned_size = values.size() * sizeof(float);
  tensor.plan.physical_size = tensor.plan.planned_size;
  tensor.plan.logical_size = tensor.plan.planned_size;
  tensor.plan.gpu_resident = true;
  tensor.stats.uploaded_bytes = tensor.plan.planned_size;
  tensor.buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(tensor.plan.planned_size, 0);
  tensor.buffer->copy_from_host(values.data(), tensor.plan.planned_size);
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

cubulate::runtime::LoadedCudaModel make_loaded_model(bool include_ffn_norm = true,
                                                 bool include_post_attention_norm = false) {
  cubulate::runtime::LoadedCudaModel model;
  model.options.device_index = 0;
  std::vector<float> attn_norm(64);
  std::vector<float> ffn_norm(64);
  std::vector<float> post_attention_norm(64);
  for (std::size_t i = 0; i < attn_norm.size(); ++i) {
    attn_norm[i] = 0.75F + static_cast<float>(i % 11) * 0.03125F;
    ffn_norm[i] = 1.25F - static_cast<float>(i % 9) * 0.03125F;
    post_attention_norm[i] = 1.0F + static_cast<float>((i + 3) % 7) * 0.046875F;
  }
  model.loaded_tensors.push_back(make_f32_tensor("blk.0.attn_norm.weight", attn_norm));
  if (include_ffn_norm) {
    model.loaded_tensors.push_back(make_f32_tensor("blk.0.ffn_norm.weight", ffn_norm));
  }
  if (include_post_attention_norm) {
    model.loaded_tensors.push_back(
        make_f32_tensor("blk.0.post_attention_norm.weight", post_attention_norm));
  }
  model.loaded_tensors.push_back(
      make_tensor("blk.0.ffn_gate.weight", "Q5_K", {64, 8}, repeat_block(q5_k_sample_block(), 2)));
  model.loaded_tensors.push_back(
      make_tensor("blk.0.ffn_up.weight", "Q6_K", {64, 8}, repeat_block(q6_k_sample_block(), 2)));
  model.loaded_tensors.push_back(
      make_tensor("blk.0.ffn_down.weight", "Q4_K", {8, 64}, repeat_block(q4_k_sample_block(), 2)));
  std::size_t catalog_index = 0;
  std::size_t loaded_index = 0;
  add_binding(model, loaded_index++, catalog_index++, 0, "attn_norm.weight");
  if (include_ffn_norm) {
    add_binding(model, loaded_index++, catalog_index++, 0, "ffn_norm.weight");
  }
  if (include_post_attention_norm) {
    add_binding(model, loaded_index++, catalog_index++, 0, "post_attention_norm.weight");
  }
  add_binding(model, loaded_index++, catalog_index++, 0, "ffn_gate.weight");
  add_binding(model, loaded_index++, catalog_index++, 0, "ffn_up.weight");
  add_binding(model, loaded_index++, catalog_index++, 0, "ffn_down.weight");
  return model;
}

cubulate::cuda::DeviceBuffer make_residual(std::size_t hidden_size) {
  std::vector<float> input(hidden_size);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>((i % 17) + 1) / 17.0F;
  }
  cubulate::cuda::DeviceBuffer buffer(input.size() * sizeof(float), 0);
  buffer.copy_from_host(input.data(), input.size() * sizeof(float));
  return buffer;
}

void test_block_success() {
  auto model = make_loaded_model();
  auto residual = make_residual(64);
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);

  cubulate::runtime::CudaLayerFfnBlockOptions options;
  options.layer_index = 0;
  const auto result = cubulate::runtime::compute_cuda_layer_ffn_block(model, options, residual, output);

  expect(result.device_index == 0, "unexpected device index");
  expect(result.layer_index == 0, "unexpected layer index");
  expect(result.hidden_size == 64, "unexpected hidden size");
  expect(result.ffn_intermediate_size == 8, "unexpected intermediate size");
  expect(result.norm.tensor.tensor_name == "blk.0.ffn_norm.weight", "unexpected norm tensor");
  expect(result.norm.workspace.workspace_ready, "expected norm workspace");
  expect(result.ffn.workspace.workspace_ready, "expected ffn workspace");
  expect(result.ffn.output_workspace.name == "ffn_output", "unexpected ffn output");
  expect(result.residual.add.output_bytes == 256, "unexpected residual output bytes");
}

void test_block_inplace_success() {
  auto model = make_loaded_model();
  auto residual = make_residual(64);
  cubulate::runtime::CudaLayerFfnBlockOptions options;
  options.layer_index = 0;
  const auto result =
      cubulate::runtime::compute_cuda_layer_ffn_block(model, options, residual, residual);
  expect(result.residual.add.output_bytes == 256, "unexpected in-place output bytes");
}

void test_block_uses_post_attention_norm_fallback() {
  auto model = make_loaded_model(false, true);
  auto residual = make_residual(64);
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);

  cubulate::runtime::CudaLayerFfnBlockOptions options;
  options.layer_index = 0;
  const auto fallback =
      cubulate::runtime::compute_cuda_layer_ffn_block(model, options, residual, output);
  expect(fallback.norm.tensor.tensor_name == "blk.0.post_attention_norm.weight",
         "unexpected fallback norm tensor");
  expect(fallback.norm.tensor.role == "post_attention_norm.weight",
         "unexpected fallback norm role");

  options.norm_tensor_name = "blk.0.ffn_norm.weight";
  const auto explicit_default =
      cubulate::runtime::compute_cuda_layer_ffn_block(model, options, residual, output);
  expect(explicit_default.norm.tensor.tensor_name == "blk.0.post_attention_norm.weight",
         "unexpected explicit default fallback norm tensor");
}

void test_block_executor_reuses_workspace() {
  auto model = make_loaded_model();
  auto residual = make_residual(64);
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);

  cubulate::runtime::CudaLayerFfnBlockOptions options;
  options.layer_index = 0;
  cubulate::runtime::CudaLayerFfnBlockExecutor executor(model, options);
  const auto* norm_address = executor.norm_output().buffer->data();
  const auto* ffn_address = executor.ffn_output().buffer->data();

  const auto first = executor.run(residual, output);
  const auto second = executor.run(residual, output);

  expect(first.workspace_allocation_count == 1, "unexpected first allocation count");
  expect(second.workspace_allocation_count == 1, "unexpected second allocation count");
  expect(executor.workspace_allocation_count() == 1, "executor should allocate workspace once");
  expect(executor.norm_output().buffer->data() == norm_address, "norm workspace was reallocated");
  expect(executor.ffn_output().buffer->data() == ffn_address, "ffn workspace was reallocated");
  expect(first.workspace.buffer_count == executor.workspace().stats.buffer_count,
         "unexpected workspace buffer count");
  expect(second.norm_tensor.tensor_name == "blk.0.ffn_norm.weight",
         "unexpected executor norm tensor");
  expect(second.residual.output_bytes == 256, "unexpected executor output bytes");
}

void test_block_validation_errors() {
  {
    auto model = make_loaded_model();
    auto residual = make_residual(64);
    cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);
    cubulate::runtime::CudaLayerFfnBlockOptions options;
    options.epsilon = 0.0F;
    expect_throws("bad epsilon", [&]() {
      (void)cubulate::runtime::compute_cuda_layer_ffn_block(model, options, residual, output);
    });
  }
  {
    auto model = make_loaded_model();
    auto residual = make_residual(63);
    cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);
    expect_throws("small residual", [&]() {
      (void)cubulate::runtime::compute_cuda_layer_ffn_block(model, {}, residual, output);
    });
  }
  {
    auto model = make_loaded_model(false);
    auto residual = make_residual(64);
    cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);
    cubulate::runtime::CudaLayerFfnBlockOptions options;
    options.norm_tensor_name = "blk.0.ffn_norm.weight";
    expect_throws("missing explicit ffn norm", [&]() {
      (void)cubulate::runtime::compute_cuda_layer_ffn_block(model, options, residual, output);
    });
  }
}

}  // namespace

int main() {
  try {
    test_block_success();
    test_block_inplace_success();
    test_block_uses_post_attention_norm_fallback();
    test_block_executor_reuses_workspace();
    test_block_validation_errors();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA layer FFN block runtime test failed: " << error.what() << "\n";
    return 1;
  }
}
