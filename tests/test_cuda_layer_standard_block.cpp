#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cubulate/runtime/cuda_layer_standard_block.hpp"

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

std::vector<std::uint8_t> repeat_block(const std::vector<std::uint8_t>& block,
                                       std::size_t repeat) {
  std::vector<std::uint8_t> bytes(block.size() * repeat);
  for (std::size_t i = 0; i < repeat; ++i) {
    std::copy(block.begin(), block.end(),
              bytes.begin() + static_cast<std::ptrdiff_t>(i * block.size()));
  }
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

cubulate::runtime::LoadedCudaTensor make_tensor(const std::string& name,
                                            const std::string& type_name,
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
  std::vector<std::uint8_t> encoded(values.size() * sizeof(float));
  std::memcpy(encoded.data(), values.data(), encoded.size());
  return make_tensor(name, "F32", {static_cast<std::uint64_t>(values.size())}, encoded);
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

cubulate::runtime::LoadedCudaModel make_loaded_model() {
  const auto q5 = q5_k_sample_block();
  cubulate::runtime::LoadedCudaModel model;
  model.options.device_index = 0;
  model.loaded_tensors.push_back(make_f32_tensor("blk.0.attn_norm.weight",
                                                 std::vector<float>(64, 1.0F)));
  model.loaded_tensors.push_back(make_f32_tensor("blk.0.ffn_norm.weight",
                                                 std::vector<float>(64, 1.0F)));
  model.loaded_tensors.push_back(
      make_tensor("blk.0.attn_q.weight", "Q5_K", {64, 16}, repeat_block(q5, 4)));
  model.loaded_tensors.push_back(
      make_tensor("blk.0.attn_k.weight", "Q5_K", {64, 8}, repeat_block(q5, 2)));
  model.loaded_tensors.push_back(
      make_tensor("blk.0.attn_v.weight", "Q5_K", {64, 8}, repeat_block(q5, 2)));
  model.loaded_tensors.push_back(
      make_tensor("blk.0.attn_output.weight", "Q5_K", {16, 64}, repeat_block(q5, 4)));
  model.loaded_tensors.push_back(
      make_tensor("blk.0.ffn_gate.weight", "Q5_K", {64, 8}, repeat_block(q5, 2)));
  model.loaded_tensors.push_back(
      make_tensor("blk.0.ffn_up.weight", "Q5_K", {64, 8}, repeat_block(q5, 2)));
  model.loaded_tensors.push_back(
      make_tensor("blk.0.ffn_down.weight", "Q5_K", {8, 64}, repeat_block(q5, 2)));
  add_binding(model, 0, 0, 0, "attn_norm.weight");
  add_binding(model, 1, 1, 0, "ffn_norm.weight");
  add_binding(model, 2, 2, 0, "attn_q.weight");
  add_binding(model, 3, 3, 0, "attn_k.weight");
  add_binding(model, 4, 4, 0, "attn_v.weight");
  add_binding(model, 5, 5, 0, "attn_output.weight");
  add_binding(model, 6, 6, 0, "ffn_gate.weight");
  add_binding(model, 7, 7, 0, "ffn_up.weight");
  add_binding(model, 8, 8, 0, "ffn_down.weight");
  return model;
}

cubulate::runtime::AllocatedCudaKvCache make_cache(
    std::uint64_t bytes_per_element = sizeof(float)) {
  cubulate::runtime::AllocatedCudaKvCache cache;
  cache.options.device_index = 0;
  cache.plan.plan_ready = true;
  cache.plan.layer_count = 1;
  cache.plan.context_length = 4;
  cache.plan.model_context_length = 4;
  cache.plan.embedding_length = 16;
  cache.plan.head_count = 4;
  cache.plan.head_dim = 4;
  cache.plan.bytes_per_element = bytes_per_element;

  cubulate::runtime::CudaKvCacheLayer layer;
  layer.plan.layer_index = 0;
  layer.plan.kv_head_count = 2;
  layer.plan.head_dim = cache.plan.head_dim;
  layer.plan.key_bytes = 4 * 8 * bytes_per_element;
  layer.plan.value_bytes = 4 * 8 * bytes_per_element;
  layer.plan.total_bytes = layer.plan.key_bytes + layer.plan.value_bytes;
  layer.key_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      static_cast<std::size_t>(layer.plan.key_bytes), 0);
  layer.value_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      static_cast<std::size_t>(layer.plan.value_bytes), 0);
  layer.key_buffer->fill_zero();
  layer.value_buffer->fill_zero();

  cache.plan.layers.push_back(layer.plan);
  cache.plan.kv_head_count_total = layer.plan.kv_head_count;
  cache.plan.key_bytes_total = layer.plan.key_bytes;
  cache.plan.value_bytes_total = layer.plan.value_bytes;
  cache.plan.kv_bytes_total = layer.plan.total_bytes;
  cache.stats.layer_count = 1;
  cache.stats.key_bytes_total = layer.plan.key_bytes;
  cache.stats.value_bytes_total = layer.plan.value_bytes;
  cache.stats.kv_bytes_total = layer.plan.total_bytes;
  cache.layers.push_back(std::move(layer));
  return cache;
}

std::vector<float> make_hidden_values(std::size_t hidden_size) {
  std::vector<float> input(hidden_size);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>((i % 17) + 1) / 17.0F;
  }
  return input;
}

cubulate::cuda::DeviceBuffer make_hidden(const std::vector<float>& input) {
  cubulate::cuda::DeviceBuffer buffer(input.size() * sizeof(float), 0);
  buffer.copy_from_host(input.data(), input.size() * sizeof(float));
  return buffer;
}

void test_standard_block_success() {
  auto model = make_loaded_model();
  auto cache = make_cache();
  const auto input = make_hidden_values(64);
  auto input_buffer = make_hidden(input);
  cubulate::cuda::DeviceBuffer output_buffer(input.size() * sizeof(float), 0);

  cubulate::runtime::CudaLayerStandardBlockOptions options;
  options.layer_index = 0;
  options.token_index = 2;
  options.epsilon = 1e-5F;
  options.score_scale = 0.5F;
  auto result = cubulate::runtime::compute_cuda_layer_standard_block(model, cache, options,
                                                                 input_buffer, output_buffer);

  expect(result.device_index == 0, "unexpected standard block device");
  expect(result.layer_index == 0, "unexpected standard block layer");
  expect(result.token_index == 2, "unexpected standard block token");
  expect(result.hidden_size == 64, "unexpected hidden size");
  expect(result.attention_q_size == 16, "unexpected Q size");
  expect(result.attention_kv_size == 8, "unexpected KV size");
  expect(result.ffn_intermediate_size == 8, "unexpected FFN size");
  expect(result.context_length == 4, "unexpected context length");
  expect(result.visible_context_length == 3, "unexpected visible context length");
  expect(result.attention_residual != nullptr, "missing attention residual");
  expect(result.attention.projected_q_reused, "expected projected Q reuse");
  expect(result.attention.qkv_execution.source == "cuda_resident_kquant_f32",
         "unexpected legacy standard block attention QKV source");
  expect(!result.attention.qkv_execution.int8_runtime_ready,
         "legacy standard block must not claim INT8 QKV runtime readiness");
  expect(result.attention.q_projection_execution_count == 1, "unexpected Q projection count");
  expect(result.attention.k_projection_execution_count == 1, "unexpected K projection count");
  expect(result.attention.v_projection_execution_count == 1, "unexpected V projection count");
  expect(result.attention.residual.add.output_bytes == 256, "unexpected attention residual bytes");
  expect(result.ffn.residual.add.output_bytes == 256, "unexpected FFN residual bytes");
}

void test_standard_block_f16_success() {
  auto model = make_loaded_model();
  auto cache = make_cache(2);
  const auto input = make_hidden_values(64);
  auto input_buffer = make_hidden(input);
  cubulate::cuda::DeviceBuffer output_buffer(input.size() * sizeof(float), 0);

  cubulate::runtime::CudaLayerStandardBlockOptions options;
  options.layer_index = 0;
  options.token_index = 2;
  options.epsilon = 1e-5F;
  options.score_scale = 0.5F;
  auto result = cubulate::runtime::compute_cuda_layer_standard_block(model, cache, options,
                                                                 input_buffer, output_buffer);

  expect(result.attention.kv_write.bytes_per_element == 2,
         "unexpected FP16 standard block bytes_per_element");
  expect(result.attention.qkv_execution.source == "cuda_resident_kquant_f32",
         "unexpected FP16 legacy standard block attention QKV source");
  expect(!result.attention.qkv_execution.int8_runtime_ready,
         "FP16 legacy standard block must not claim INT8 QKV runtime readiness");
  expect(result.attention.kv_write.key_write_bytes == 16,
         "unexpected FP16 standard block key write bytes");
  expect(result.attention.kv_write.value_write_bytes == 16,
         "unexpected FP16 standard block value write bytes");
  expect(result.attention.attention.context.scores.scores_step.key_cache_bytes_per_element == 2,
         "unexpected FP16 standard block score cache bytes_per_element");
  expect(result.attention.attention.context.values_step.value_cache_bytes_per_element == 2,
         "unexpected FP16 standard block value cache bytes_per_element");
  expect(result.attention.residual.add.output_bytes == 256,
         "unexpected FP16 attention residual bytes");
  expect(result.ffn.residual.add.output_bytes == 256, "unexpected FP16 FFN residual bytes");
}

void test_standard_block_validation_errors() {
  auto model = make_loaded_model();
  auto cache = make_cache();
  const auto input = make_hidden_values(64);
  auto input_buffer = make_hidden(input);
  cubulate::cuda::DeviceBuffer output_buffer(input.size() * sizeof(float), 0);
  cubulate::runtime::CudaLayerStandardBlockOptions options;
  options.layer_index = 0;
  options.token_index = 4;
  options.epsilon = 1e-5F;
  expect_throws("bad token index", [&]() {
    (void)cubulate::runtime::compute_cuda_layer_standard_block(model, cache, options, input_buffer,
                                                           output_buffer);
  });
}

}  // namespace

int main() {
  try {
    test_standard_block_success();
    test_standard_block_f16_success();
    test_standard_block_validation_errors();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA layer standard block test failed: " << error.what() << "\n";
    return 1;
  }
}
