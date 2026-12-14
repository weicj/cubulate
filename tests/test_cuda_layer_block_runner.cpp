#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cubulate/runtime/cuda_layer_block_runner.hpp"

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

std::vector<float> make_conv_weight(std::size_t hidden_size, std::size_t kernel_size) {
  std::vector<float> weight(hidden_size * kernel_size);
  for (std::size_t channel = 0; channel < hidden_size; ++channel) {
    for (std::size_t k = 0; k < kernel_size; ++k) {
      weight[channel * kernel_size + k] = static_cast<float>((channel + 1) * (k + 1)) * 0.03125F;
    }
  }
  return weight;
}

std::vector<std::uint8_t> float_bytes(const std::vector<float>& values) {
  std::vector<std::uint8_t> bytes(values.size() * sizeof(float));
  const auto* raw = reinterpret_cast<const std::uint8_t*>(values.data());
  std::copy(raw, raw + bytes.size(), bytes.begin());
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
  std::vector<float> ffn_norm(64);
  std::vector<float> post_attention_norm(64);
  for (std::size_t i = 0; i < ffn_norm.size(); ++i) {
    ffn_norm[i] = 1.25F - static_cast<float>(i % 9) * 0.03125F;
    post_attention_norm[i] = 1.0F + static_cast<float>((i + 5) % 7) * 0.046875F;
  }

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
  model.loaded_tensors.push_back(make_tensor("blk.0.shortconv.in_proj.weight", "Q5_K", {64, 192},
                                             repeat_block(q5_k_sample_block(), 48)));
  model.loaded_tensors.push_back(make_tensor("blk.0.shortconv.conv.weight", "F32", {3, 64},
                                             float_bytes(make_conv_weight(64, 3))));
  model.loaded_tensors.push_back(make_tensor("blk.0.shortconv.out_proj.weight", "Q5_K", {64, 64},
                                             repeat_block(q5_k_sample_block(), 16)));

  std::size_t catalog_index = 0;
  std::size_t loaded_index = 0;
  if (include_ffn_norm) {
    add_binding(model, loaded_index++, catalog_index++, 0, "ffn_norm.weight");
  }
  if (include_post_attention_norm) {
    add_binding(model, loaded_index++, catalog_index++, 0, "post_attention_norm.weight");
  }
  add_binding(model, loaded_index++, catalog_index++, 0, "ffn_gate.weight");
  add_binding(model, loaded_index++, catalog_index++, 0, "ffn_up.weight");
  add_binding(model, loaded_index++, catalog_index++, 0, "ffn_down.weight");
  add_binding(model, loaded_index++, catalog_index++, 0, "shortconv.in_proj.weight");
  add_binding(model, loaded_index++, catalog_index++, 0, "shortconv.conv.weight");
  add_binding(model, loaded_index++, catalog_index++, 0, "shortconv.out_proj.weight");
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

void test_runner_caches_ffn_block_executor() {
  auto model = make_loaded_model();
  // Exercise the adapter-backed plan path used by production model loads.
  // Synthetic fixtures retain the same binding table, but provide an immutable
  // ModelSpec so the executor must consume the ModelSpec overload.
  model.model_spec = cubulate::model::ModelSpec{};
  model.model_spec->architecture = "synthetic";
  model.model_spec->layer_count = 1;
  model.model_spec->blocks.resize(1);
  auto residual = make_residual(64);
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);

  cubulate::runtime::CudaLayerBlockRunner runner(model);
  cubulate::runtime::CudaLayerFfnBlockOptions options;
  options.layer_index = 0;

  auto& first_executor = runner.ffn_block_executor(options);
  expect(first_executor.plan().model_spec_bound,
         "FFN executor did not consume the adapter-backed ModelSpec plan");
  const auto* norm_address = first_executor.norm_output().buffer->data();
  const auto first = first_executor.run(residual, output);
  const auto stats_after_create = runner.stats();
  expect(stats_after_create.cached_executor_count == 1, "expected one cached executor");
  expect(stats_after_create.executor_create_count == 1, "expected one executor create");
  expect(stats_after_create.executor_hit_count == 0, "unexpected early cache hit");
  expect(first.workspace_allocation_count == 1, "expected first executor allocation count");

  const auto second = runner.run_ffn_block(options, residual, output);
  const auto stats_after_hit = runner.stats();
  expect(stats_after_hit.cached_executor_count == 1, "cache size should remain one");
  expect(stats_after_hit.executor_create_count == 1, "runner should not create another executor");
  expect(stats_after_hit.executor_hit_count == 1, "expected one cache hit");
  expect(second.workspace_allocation_count == 1, "cached executor should keep one allocation");

  auto& second_executor = runner.ffn_block_executor(options);
  expect(&first_executor == &second_executor, "expected the same cached executor");
  expect(second_executor.norm_output().buffer->data() == norm_address,
         "cached executor workspace should not be reallocated");
}

void test_runner_caches_shortconv_executor() {
  auto model = make_loaded_model();
  auto hidden = make_residual(64);

  cubulate::runtime::CudaLayerBlockRunner runner(model);
  cubulate::runtime::CudaLayerShortconvOptions options;
  options.layer_index = 0;

  auto& first_executor = runner.shortconv_executor(options);
  const auto* state_address = first_executor.state().buffer->data();
  const auto first = first_executor.run(hidden);
  std::vector<float> first_state(64 * 3);
  first_executor.state().buffer->copy_to_host(first_state.data(), first.conv_step.state_bytes);
  const auto stats_after_create = runner.stats();
  expect(stats_after_create.cached_executor_count == 1, "expected one cached shortconv executor");
  expect(stats_after_create.executor_create_count == 1, "expected one shortconv executor create");
  expect(stats_after_create.executor_hit_count == 0, "unexpected early shortconv cache hit");
  expect(first.workspace_allocation_count == 1, "expected shortconv workspace allocation count");
  expect(first.state_reset_count == 1, "expected shortconv initial state reset");

  const auto second = runner.run_shortconv(options, hidden);
  const auto stats_after_hit = runner.stats();
  expect(stats_after_hit.cached_executor_count == 1, "shortconv cache size should remain one");
  expect(stats_after_hit.executor_create_count == 1,
         "runner should not create another shortconv executor");
  expect(stats_after_hit.executor_hit_count == 1, "expected one shortconv cache hit");
  expect(second.workspace_allocation_count == 1,
         "cached shortconv executor should keep one allocation");
  expect(second.state_reset_count == 1, "rolling shortconv run should not reset state");

  auto& second_executor = runner.shortconv_executor(options);
  expect(&first_executor == &second_executor, "expected the same cached shortconv executor");
  expect(second_executor.state().buffer->data() == state_address,
         "cached shortconv state should not be reallocated");
  std::vector<float> second_state(64 * 3);
  second_executor.state().buffer->copy_to_host(second_state.data(), second.conv_step.state_bytes);
  for (std::size_t channel = 0; channel < 64; ++channel) {
    const auto base = channel * 3;
    expect(second_state[base] == first_state[base + 1], "bad cached shortconv rolling state");
  }
}

void test_runner_normalizes_post_attention_norm_fallback() {
  auto model = make_loaded_model(false, true);
  auto residual = make_residual(64);
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);

  cubulate::runtime::CudaLayerBlockRunner runner(model);
  cubulate::runtime::CudaLayerFfnBlockOptions options;
  options.layer_index = 0;

  auto& first_executor = runner.ffn_block_executor(options);
  const auto first = first_executor.run(residual, output);
  expect(first.norm_tensor.tensor_name == "blk.0.post_attention_norm.weight",
         "unexpected fallback norm tensor");
  const auto stats_after_first = runner.stats();
  expect(stats_after_first.cached_executor_count == 1, "expected one cached fallback executor");
  expect(stats_after_first.executor_create_count == 1, "expected one fallback executor create");

  options.norm_tensor_name = "blk.0.ffn_norm.weight";
  auto& second_executor = runner.ffn_block_executor(options);
  const auto second = second_executor.run(residual, output);
  expect(&first_executor == &second_executor, "expected fallback executor cache normalization");
  expect(second.norm_tensor.tensor_name == "blk.0.post_attention_norm.weight",
         "unexpected normalized fallback norm tensor");
  const auto stats_after_second = runner.stats();
  expect(stats_after_second.cached_executor_count == 1,
         "fallback cache should not create a second executor");
  expect(stats_after_second.executor_create_count == 1,
         "fallback cache should keep executor create count stable");
  expect(stats_after_second.executor_hit_count == 1, "expected one fallback cache hit");
}

}  // namespace

int main() {
  try {
    test_runner_caches_ffn_block_executor();
    test_runner_caches_shortconv_executor();
    test_runner_normalizes_post_attention_norm_fallback();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA layer block runner test failed: " << error.what() << "\n";
    return 1;
  }
}
