#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cubulate/runtime/cuda_layer_shortconv.hpp"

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

void expect_close(float actual, float expected, const char* message) {
  if (std::fabs(actual - expected) > 0.0001F) {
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

void add_binding(cubulate::runtime::LoadedCudaModel& model, std::size_t loaded_index,
                 std::size_t catalog_index, const std::string& role) {
  const auto& tensor = model.loaded_tensors.at(loaded_index);
  cubulate::runtime::WeightBindingEntry binding;
  binding.catalog_index = catalog_index;
  binding.name = tensor.plan.name;
  binding.type_name = tensor.plan.type_name;
  binding.dimensions = tensor.plan.dimensions;
  binding.layer_index = 0;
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

cubulate::runtime::LoadedCudaModel make_loaded_model(std::vector<std::uint64_t> in_proj_dimensions,
                                                 std::vector<std::uint64_t> conv_dimensions,
                                                 std::vector<std::uint64_t> out_proj_dimensions,
                                                 const std::string& in_proj_type = "Q5_K",
                                                 const std::string& conv_type = "F32",
                                                 const std::string& out_proj_type = "Q5_K") {
  constexpr std::size_t kHidden = 64;
  constexpr std::size_t kKernel = 3;
  cubulate::runtime::LoadedCudaModel model;
  model.options.device_index = 0;
  model.loaded_tensors.push_back(make_tensor("blk.0.shortconv.in_proj.weight", in_proj_type,
                                             in_proj_dimensions,
                                             repeat_block(q5_k_sample_block(), 48)));
  model.loaded_tensors.push_back(make_tensor("blk.0.shortconv.conv.weight", conv_type,
                                             conv_dimensions,
                                             float_bytes(make_conv_weight(kHidden, kKernel))));
  model.loaded_tensors.push_back(make_tensor("blk.0.shortconv.out_proj.weight", out_proj_type,
                                             out_proj_dimensions,
                                             repeat_block(q5_k_sample_block(), 16)));
  add_binding(model, 0, 0, "shortconv.in_proj.weight");
  add_binding(model, 1, 1, "shortconv.conv.weight");
  add_binding(model, 2, 2, "shortconv.out_proj.weight");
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
  auto model = make_loaded_model({64, 192}, {3, 64}, {64, 64});
  auto hidden = make_hidden(64);
  cubulate::runtime::CudaLayerShortconvOptions options;
  options.layer_index = 0;
  auto result = cubulate::runtime::compute_cuda_layer_shortconv(model, options, hidden);

  expect(result.device_index == 0, "unexpected device index");
  expect(result.layer_index == 0, "unexpected layer index");
  expect(result.plan.ready, "expected ready plan");
  expect(result.contract.layer_shape_contract_ready, "expected ready contract");
  expect(result.workspace.workspace_ready, "expected ready workspace");
  expect(result.hidden_size == 64, "unexpected hidden size");
  expect(result.shortconv_projection_size == 192, "unexpected projection size");
  expect(result.shortconv_kernel_size == 3, "unexpected kernel size");
  expect(result.shortconv_channel_size == 64, "unexpected channel size");
  expect(result.contract.shortconv_state_size == 192, "unexpected state size");
  expect(result.in_proj.tensor_name == "blk.0.shortconv.in_proj.weight",
         "unexpected in_proj tensor");
  expect(result.in_proj.role == "shortconv.in_proj.weight", "unexpected in_proj role");
  expect(result.in_proj.ggml_type == 13, "unexpected in_proj type");
  expect(result.in_proj.required_encoded_bytes == 8448, "unexpected in_proj bytes");
  expect(result.conv.tensor_name == "blk.0.shortconv.conv.weight", "unexpected conv tensor");
  expect(result.conv.role == "shortconv.conv.weight", "unexpected conv role");
  expect(result.conv.ggml_type == 0, "unexpected conv type");
  expect(result.conv.required_bytes == 768, "unexpected conv bytes");
  expect(result.out_proj.tensor_name == "blk.0.shortconv.out_proj.weight",
         "unexpected out_proj tensor");
  expect(result.out_proj.role == "shortconv.out_proj.weight", "unexpected out_proj role");
  expect(result.out_proj.ggml_type == 13, "unexpected out_proj type");
  expect(result.out_proj.required_encoded_bytes == 2816, "unexpected out_proj bytes");
  expect(result.projection_workspace.name == "shortconv_projection",
         "unexpected projection workspace");
  expect(result.projection_workspace.allocated_bytes == 768, "unexpected projection bytes");
  expect(result.state_workspace.name == "shortconv_state", "unexpected state workspace");
  expect(result.state_workspace.allocated_bytes == 768, "unexpected state bytes");
  expect(result.conv_output_workspace.name == "shortconv_output",
         "unexpected conv output workspace");
  expect(result.conv_output_workspace.allocated_bytes == 256, "unexpected conv output bytes");
  expect(result.output_workspace.name == "residual", "unexpected output workspace");
  expect(result.output_workspace.allocated_bytes == 256, "unexpected output bytes");
  expect(result.in_projection.input_bytes == 256, "unexpected projection input bytes");
  expect(result.in_projection.output_bytes == 768, "unexpected in projection output bytes");
  expect(result.conv_step.state_bytes == 768, "unexpected conv state bytes");
  expect(result.conv_step.output_bytes == 256, "unexpected conv output bytes");
  expect(result.out_projection.output_bytes == 256, "unexpected out projection bytes");
}

void test_executor_reuses_workspace_and_rolls_state() {
  auto model = make_loaded_model({64, 192}, {3, 64}, {64, 64});
  auto hidden = make_hidden(64);
  cubulate::runtime::CudaLayerShortconvOptions options;
  options.layer_index = 0;
  cubulate::runtime::CudaLayerShortconvExecutor executor(model, options);

  const auto* state_address = executor.state().buffer->data();
  const auto first = executor.run(hidden);
  std::vector<float> first_state(64 * 3);
  executor.state().buffer->copy_to_host(first_state.data(), first.conv_step.state_bytes);
  expect(first.workspace_allocation_count == 1, "expected one shortconv workspace allocation");
  expect(first.state_reset_count == 1, "expected initial shortconv state reset");

  const auto second = executor.run(hidden);
  std::vector<float> second_state(64 * 3);
  executor.state().buffer->copy_to_host(second_state.data(), second.conv_step.state_bytes);
  expect(second.workspace_allocation_count == 1, "shortconv workspace should be reused");
  expect(second.state_reset_count == 1, "rolling run should not reset state");
  expect(executor.state().buffer->data() == state_address, "shortconv state buffer moved");

  for (std::size_t channel = 0; channel < 64; ++channel) {
    const auto base = channel * 3;
    expect_close(second_state[base], first_state[base + 1], "bad rolling state slot 0");
    expect_close(second_state[base + 1], first_state[base + 2], "bad rolling state slot 1");
  }

  executor.reset_state();
  const auto after_reset = executor.run(hidden);
  std::vector<float> reset_state(64 * 3);
  executor.state().buffer->copy_to_host(reset_state.data(), after_reset.conv_step.state_bytes);
  expect(after_reset.workspace_allocation_count == 1, "reset should not allocate workspace");
  expect(after_reset.state_reset_count == 2, "expected explicit shortconv state reset");
  for (std::size_t i = 0; i < first_state.size(); ++i) {
    expect_close(reset_state[i], first_state[i], "reset state did not match first step");
  }
}

void test_runtime_validation_errors() {
  {
    auto model = make_loaded_model({64, 191}, {3, 64}, {64, 64});
    auto hidden = make_hidden(64);
    expect_throws("bad projection width",
                  [&]() { (void)cubulate::runtime::compute_cuda_layer_shortconv(model, {}, hidden); });
  }
  {
    auto model = make_loaded_model({64, 192}, {3, 63}, {64, 64});
    auto hidden = make_hidden(64);
    expect_throws("bad conv channels",
                  [&]() { (void)cubulate::runtime::compute_cuda_layer_shortconv(model, {}, hidden); });
  }
  {
    auto model = make_loaded_model({64, 192}, {3, 64}, {64, 64}, "F32", "F32", "Q5_K");
    auto hidden = make_hidden(64);
    expect_throws("bad in proj type",
                  [&]() { (void)cubulate::runtime::compute_cuda_layer_shortconv(model, {}, hidden); });
  }
  {
    auto model = make_loaded_model({64, 192}, {3, 64}, {64, 64}, "Q5_K", "Q5_K", "Q5_K");
    auto hidden = make_hidden(64);
    expect_throws("bad conv type",
                  [&]() { (void)cubulate::runtime::compute_cuda_layer_shortconv(model, {}, hidden); });
  }
}

}  // namespace

int main() {
  try {
    test_runtime_success();
    test_executor_reuses_workspace_and_rolls_state();
    test_runtime_validation_errors();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA layer shortconv runtime test failed: " << error.what() << "\n";
    return 1;
  }
}
