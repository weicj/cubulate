#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cubulate/runtime/cuda_layer_norm.hpp"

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

cubulate::runtime::LoadedCudaTensor make_tensor(const std::string& name,
                                            const std::vector<std::uint64_t>& dimensions,
                                            const std::vector<float>& values) {
  cubulate::runtime::LoadedCudaTensor tensor;
  tensor.plan.name = name;
  tensor.plan.type_name = "F32";
  tensor.plan.dimensions = dimensions;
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

cubulate::runtime::LoadedCudaModel make_loaded_model(std::vector<std::uint64_t> attn_dims = {8},
                                                 std::vector<std::uint64_t> ffn_dims = {8}) {
  cubulate::runtime::LoadedCudaModel model;
  model.options.device_index = 0;
  model.loaded_tensors.push_back(
      make_tensor("blk.0.attn_norm.weight", attn_dims,
                  {0.75F, 0.8125F, 0.875F, 0.9375F, 1.0F, 1.0625F, 1.125F, 1.1875F}));
  model.loaded_tensors.push_back(
      make_tensor("blk.0.ffn_norm.weight", ffn_dims,
                  {1.25F, 1.1875F, 1.125F, 1.0625F, 1.0F, 0.9375F, 0.875F, 0.8125F}));
  add_binding(model, 0, 0, 0, "attn_norm.weight");
  add_binding(model, 1, 1, 0, "ffn_norm.weight");
  return model;
}

cubulate::cuda::DeviceBuffer make_hidden(std::size_t hidden_size) {
  std::vector<float> input(hidden_size);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>((static_cast<int>(i % 23) - 11)) * 0.0625F;
  }
  cubulate::cuda::DeviceBuffer buffer(input.size() * sizeof(float), 0);
  buffer.copy_from_host(input.data(), input.size() * sizeof(float));
  return buffer;
}

void test_default_and_explicit_norms() {
  auto model = make_loaded_model();
  auto hidden = make_hidden(8);
  cubulate::runtime::CudaLayerRmsNormOptions options;
  options.layer_index = 0;
  options.epsilon = 1e-5F;
  auto result = cubulate::runtime::compute_cuda_layer_rmsnorm(model, options, hidden);

  expect(result.device_index == 0, "unexpected device index");
  expect(result.layer_index == 0, "unexpected layer index");
  expect(result.plan.ready, "expected ready plan");
  expect(result.contract.layer_shape_contract_ready, "expected ready contract");
  expect(result.workspace.workspace_ready, "expected ready workspace");
  expect(result.hidden_size == 8, "unexpected hidden size");
  expect(result.selected_norm_candidate_count == 2, "unexpected candidate count");
  expect(result.tensor.tensor_name == "blk.0.attn_norm.weight", "unexpected default norm");
  expect(result.tensor.role == "attn_norm.weight", "unexpected default role");
  expect(result.tensor.ggml_type == 0, "unexpected ggml type");
  expect(result.tensor.resident_buffer_bytes == 32, "unexpected resident bytes");
  expect(result.output_workspace.name == "norm_output", "unexpected workspace");
  expect(result.output_workspace.element_count == 8, "unexpected workspace elements");
  expect(result.output_workspace.allocated_bytes == 32, "unexpected workspace bytes");
  expect(result.norm.output_bytes == 32, "unexpected output bytes");

  const auto& default_weight = cubulate::runtime::resolve_cuda_layer_rmsnorm_weight(model, options, 8);
  expect(default_weight.data() == model.loaded_tensors.at(0).buffer->data(),
         "unexpected default resolved norm weight");

  options.tensor_name = "blk.0.ffn_norm.weight";
  auto explicit_result = cubulate::runtime::compute_cuda_layer_rmsnorm(model, options, hidden);
  expect(explicit_result.tensor.tensor_name == "blk.0.ffn_norm.weight", "unexpected explicit norm");
  expect(explicit_result.tensor.role == "ffn_norm.weight", "unexpected explicit role");

  const auto& explicit_weight = cubulate::runtime::resolve_cuda_layer_rmsnorm_weight(model, options, 8);
  expect(explicit_weight.data() == model.loaded_tensors.at(1).buffer->data(),
         "unexpected explicit resolved norm weight");
}

void test_runtime_validation_errors() {
  {
    auto model = make_loaded_model();
    auto hidden = make_hidden(7);
    expect_throws("small hidden input",
                  [&]() { (void)cubulate::runtime::compute_cuda_layer_rmsnorm(model, {}, hidden); });
  }
  {
    auto model = make_loaded_model();
    auto hidden = make_hidden(8);
    cubulate::runtime::CudaLayerRmsNormOptions options;
    options.epsilon = 0.0F;
    expect_throws("bad epsilon", [&]() {
      (void)cubulate::runtime::compute_cuda_layer_rmsnorm(model, options, hidden);
    });
  }
  {
    auto model = make_loaded_model({8}, {4});
    auto hidden = make_hidden(8);
    cubulate::runtime::CudaLayerRmsNormOptions options;
    options.tensor_name = "blk.0.ffn_norm.weight";
    expect_throws("bad explicit norm shape", [&]() {
      (void)cubulate::runtime::compute_cuda_layer_rmsnorm(model, options, hidden);
    });
    expect_throws("bad explicit resolved norm shape", [&]() {
      (void)cubulate::runtime::resolve_cuda_layer_rmsnorm_weight(model, options, 8);
    });
  }
  {
    auto model = make_loaded_model();
    auto hidden = make_hidden(8);
    cubulate::runtime::CudaLayerRmsNormOptions options;
    options.tensor_name = "missing.weight";
    expect_throws("missing explicit norm", [&]() {
      (void)cubulate::runtime::compute_cuda_layer_rmsnorm(model, options, hidden);
    });
    expect_throws("missing explicit resolved norm", [&]() {
      (void)cubulate::runtime::resolve_cuda_layer_rmsnorm_weight(model, options, 8);
    });
  }
}

}  // namespace

int main() {
  try {
    test_default_and_explicit_norms();
    test_runtime_validation_errors();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA layer RMSNorm runtime test failed: " << error.what() << "\n";
    return 1;
  }
}
