#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cubulate/runtime/cuda_layer_residual.hpp"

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

void add_binding(cubulate::runtime::LoadedCudaModel& model, std::size_t catalog_index,
                 std::uint64_t layer_index, const std::string& name, const std::string& role,
                 const std::vector<std::uint64_t>& dimensions) {
  cubulate::runtime::WeightBindingEntry binding;
  binding.catalog_index = catalog_index;
  binding.name = name;
  binding.type_name = "F32";
  binding.dimensions = dimensions;
  binding.layer_index = layer_index;
  binding.role = role;
  binding.planned_bytes = dimensions.empty() ? 0 : dimensions[0] * sizeof(float);
  binding.cuda_resident = true;
  binding.bound = true;
  binding.loaded_tensor_index = catalog_index;
  binding.device_index = 0;
  binding.buffer_bytes = binding.planned_bytes;
  binding.uploaded_bytes = binding.planned_bytes;
  model.weight_bindings.entries.push_back(binding);
  model.weight_bindings.name_to_binding.emplace(binding.name,
                                                model.weight_bindings.entries.size() - 1);
  ++model.weight_bindings.bound_weight_count;
}

cubulate::runtime::LoadedCudaModel make_loaded_model(std::vector<std::uint64_t> norm_dims = {8}) {
  cubulate::runtime::LoadedCudaModel model;
  model.options.device_index = 0;
  add_binding(model, 0, 0, "blk.0.ffn_norm.weight", "ffn_norm.weight", norm_dims);
  return model;
}

std::vector<float> make_values(std::size_t count, float scale) {
  std::vector<float> values(count);
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<float>((static_cast<int>(i % 17) - 8)) * scale;
  }
  return values;
}

cubulate::cuda::DeviceBuffer make_buffer(const std::vector<float>& values) {
  cubulate::cuda::DeviceBuffer buffer(values.size() * sizeof(float), 0);
  buffer.copy_from_host(values.data(), values.size() * sizeof(float));
  return buffer;
}

void expect_values(const cubulate::cuda::DeviceBuffer& buffer, const std::vector<float>& expected) {
  std::vector<float> actual(expected.size());
  buffer.copy_to_host(actual.data(), actual.size() * sizeof(float));
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (std::abs(actual[i] - expected[i]) > 0.00001F) {
      std::cerr << "CUDA layer residual add mismatch at " << i << ": expected=" << expected[i]
                << " actual=" << actual[i] << "\n";
      throw std::runtime_error("CUDA layer residual add mismatch");
    }
  }
}

void test_runtime_success() {
  auto model = make_loaded_model();
  auto residual_values = make_values(8, 0.125F);
  auto update_values = make_values(8, -0.0625F);
  std::vector<float> expected(8);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    expected[i] = residual_values[i] + update_values[i];
  }

  auto residual = make_buffer(residual_values);
  auto update = make_buffer(update_values);
  cubulate::cuda::DeviceBuffer output(expected.size() * sizeof(float), 0);

  cubulate::runtime::CudaLayerResidualAddOptions options;
  options.layer_index = 0;
  const auto result =
      cubulate::runtime::compute_cuda_layer_residual_add(model, options, residual, update, output);

  expect(result.device_index == 0, "unexpected device index");
  expect(result.layer_index == 0, "unexpected layer index");
  expect(result.hidden_size == 8, "unexpected hidden size");
  expect(result.plan.ready, "expected ready plan");
  expect(result.contract.layer_shape_contract_ready, "expected ready contract");
  expect(result.contract.has_norm, "expected norm shape source");
  expect(result.add.width == 8, "unexpected add width");
  expect(result.add.left_bytes == 32, "unexpected residual bytes");
  expect(result.add.right_bytes == 32, "unexpected update bytes");
  expect(result.add.output_bytes == 32, "unexpected output bytes");
  expect_values(output, expected);
}

void test_runtime_inplace_success() {
  auto model = make_loaded_model();
  auto residual_values = make_values(8, 0.25F);
  auto update_values = make_values(8, 0.03125F);
  std::vector<float> expected(8);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    expected[i] = residual_values[i] + update_values[i];
  }

  auto residual = make_buffer(residual_values);
  auto update = make_buffer(update_values);
  (void)cubulate::runtime::compute_cuda_layer_residual_add(model, {}, residual, update, residual);
  expect_values(residual, expected);
}

void test_runtime_validation_errors() {
  {
    auto model = make_loaded_model();
    auto residual = make_buffer(make_values(7, 0.125F));
    auto update = make_buffer(make_values(8, 0.0625F));
    cubulate::cuda::DeviceBuffer output(8 * sizeof(float), 0);
    expect_throws("small residual", [&]() {
      (void)cubulate::runtime::compute_cuda_layer_residual_add(model, {}, residual, update, output);
    });
  }
  {
    auto model = make_loaded_model({0});
    auto residual = make_buffer(make_values(8, 0.125F));
    auto update = make_buffer(make_values(8, 0.0625F));
    cubulate::cuda::DeviceBuffer output(8 * sizeof(float), 0);
    expect_throws("bad hidden contract", [&]() {
      (void)cubulate::runtime::compute_cuda_layer_residual_add(model, {}, residual, update, output);
    });
  }
  {
    auto model = make_loaded_model();
    auto residual = make_buffer(make_values(8, 0.125F));
    auto update = make_buffer(make_values(8, 0.0625F));
    cubulate::cuda::DeviceBuffer output(sizeof(float), 0);
    expect_throws("small output", [&]() {
      (void)cubulate::runtime::compute_cuda_layer_residual_add(model, {}, residual, update, output);
    });
  }
}

}  // namespace

int main() {
  try {
    test_runtime_success();
    test_runtime_inplace_success();
    test_runtime_validation_errors();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA layer residual runtime test failed: " << error.what() << "\n";
    return 1;
  }
}
