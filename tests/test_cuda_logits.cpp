#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cubulate/runtime/cuda_logits.hpp"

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
  write_le_u16(bytes, 0, 0x3C00);  // fp16 1.0
  write_le_u16(bytes, 2, 0x0000);  // fp16 0.0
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
  write_le_u16(bytes, 208, 0x3C00);  // fp16 1.0
  return bytes;
}

std::vector<std::uint8_t> repeat_f32_value(float value, std::size_t count) {
  const auto* encoded = reinterpret_cast<const std::uint8_t*>(&value);
  std::vector<std::uint8_t> bytes(count * sizeof(float));
  for (std::size_t i = 0; i < count; ++i) {
    std::copy(encoded, encoded + sizeof(float),
              bytes.begin() + static_cast<std::ptrdiff_t>(i * sizeof(float)));
  }
  return bytes;
}

std::vector<float> dense_f32_matrix_values(std::uint64_t rows, std::uint64_t cols) {
  std::vector<float> values(static_cast<std::size_t>(rows * cols));
  for (std::uint64_t row = 0; row < rows; ++row) {
    for (std::uint64_t col = 0; col < cols; ++col) {
      values[static_cast<std::size_t>(row * cols + col)] =
          static_cast<float>((static_cast<int>((row * 5 + col * 3) % 23) - 11)) * 0.03125F;
    }
  }
  return values;
}

std::vector<std::uint8_t> encode_f32_values(const std::vector<float>& values) {
  std::vector<std::uint8_t> bytes(values.size() * sizeof(float));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return bytes;
}

std::vector<std::uint8_t> tensor_payload(const std::string& type_name,
                                         const std::vector<std::uint64_t>& dimensions) {
  if (type_name == "F32") {
    if (dimensions.size() != 2) {
      throw std::runtime_error("F32 test tensor payload requires rank-2 dimensions");
    }
    return encode_f32_values(dense_f32_matrix_values(dimensions[1], dimensions[0]));
  }
  if (type_name == "Q5_K") {
    return repeat_block(q5_k_sample_block(), 2);
  }
  if (type_name == "Q6_K") {
    return repeat_block(q6_k_sample_block(), 2);
  }
  throw std::runtime_error("unsupported test tensor type");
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

cubulate::runtime::LoadedCudaModel make_loaded_model(std::vector<std::uint64_t> embedding_dimensions,
                                                 std::vector<std::uint64_t> output_dimensions,
                                                 const std::string& embedding_type = "Q5_K",
                                                 const std::string& output_type = "Q6_K",
                                                 bool include_output_tensor = true,
                                                 bool include_output_norm = false) {
  cubulate::runtime::LoadedCudaModel model;
  model.loaded_tensors.push_back(
      make_tensor("token_embd.weight", embedding_type, embedding_dimensions,
                  tensor_payload(embedding_type, embedding_dimensions)));
  if (include_output_tensor) {
    model.loaded_tensors.push_back(
        make_tensor("output.weight", output_type, output_dimensions,
                    tensor_payload(output_type, output_dimensions)));
  }
  if (include_output_norm) {
    const auto hidden_size = embedding_dimensions.empty() ? 0 : embedding_dimensions.front();
    model.loaded_tensors.push_back(make_tensor("output_norm.weight", "F32", {hidden_size},
                                               repeat_f32_value(1.0F, hidden_size)));
  }
  return model;
}

void test_runtime_success_and_limit_clamp() {
  auto model = make_loaded_model({64, 8}, {64, 8});
  cubulate::runtime::CudaEmbeddingLogitsOptions options;
  options.token_id = 7;
  options.logits_limit = 99;

  const auto result = cubulate::runtime::compute_cuda_embedding_logits(model, options);
  expect(result.device_index == 0, "unexpected logits device index");
  expect(result.embedding_tensor_name == "token_embd.weight", "unexpected embedding tensor");
  expect(result.output_tensor_name == "output.weight", "unexpected output tensor");
  expect(result.embedding_ggml_type == 13, "unexpected embedding ggml type");
  expect(result.output_ggml_type == 14, "unexpected output ggml type");
  expect(result.token_id == 7, "unexpected token id");
  expect(result.hidden_size == 64, "unexpected hidden size");
  expect(result.vocab_size == 8, "unexpected vocab size");
  expect(result.logits_rows == 8, "unexpected logits rows");
  expect(result.hidden.output_count == 64, "unexpected hidden output count");
  expect(result.hidden.output_bytes == 64 * sizeof(float), "unexpected hidden output bytes");
  expect(result.logits.output_count == 8, "logits_limit should clamp to output rows");
  expect(result.logits.output_bytes == 8 * sizeof(float), "unexpected logits output bytes");
  expect(result.hidden.output != nullptr, "missing hidden buffer");
  expect(result.logits.output != nullptr, "missing logits buffer");
}

void test_runtime_f32_success() {
  auto model = make_loaded_model({64, 8}, {64, 8}, "F32", "F32");
  cubulate::runtime::CudaEmbeddingLogitsOptions options;
  options.token_id = 7;
  options.logits_limit = 5;

  const auto result = cubulate::runtime::compute_cuda_embedding_logits(model, options);
  expect(result.embedding_ggml_type == 0, "unexpected F32 embedding ggml type");
  expect(result.output_ggml_type == 0, "unexpected F32 output ggml type");
  expect(result.hidden.output_count == 64, "unexpected F32 hidden output count");
  expect(result.logits.output_count == 5, "unexpected F32 logits output count");
  expect(result.hidden.output != nullptr, "missing F32 hidden buffer");
  expect(result.logits.output != nullptr, "missing F32 logits buffer");
}

void test_runtime_int8_logits_falls_back_without_model_metadata() {
  auto model = make_loaded_model({64, 8}, {64, 8});
  cubulate::runtime::CudaEmbeddingHiddenOptions embedding_options;
  embedding_options.token_id = 3;
  const auto hidden = cubulate::runtime::compute_cuda_embedding_hidden(model, embedding_options);

  cubulate::runtime::CudaHiddenLogitsOptions logits_options;
  logits_options.logits_limit = 5;
  const auto logits = cubulate::runtime::compute_cuda_hidden_logits_int8_output(
      model, logits_options, *hidden.hidden.output);
  expect(logits.output_tensor_name == "output.weight", "unexpected fallback logits tensor");
  expect(logits.logits.output_count == 5, "unexpected fallback logits count");
  expect(logits.logits.output != nullptr, "missing fallback logits output");
}

void test_runtime_falls_back_to_embedding_output_when_default_output_missing() {
  auto model = make_loaded_model({64, 8}, {64, 8}, "Q5_K", "Q6_K", false, true);
  cubulate::runtime::CudaEmbeddingLogitsOptions options;
  options.token_id = 7;

  const auto result = cubulate::runtime::compute_cuda_embedding_logits(model, options);
  expect(result.output_tensor_name == "token_embd.weight",
         "expected token embedding fallback output");
  expect(result.hidden_size == 64, "unexpected fallback hidden size");
  expect(result.logits_rows == 8, "unexpected fallback logits rows");
  expect(result.logits.output != nullptr, "missing fallback logits buffer");
}

void test_runtime_validation_errors() {
  {
    auto model = make_loaded_model({64, 8}, {64, 8});
    cubulate::runtime::CudaEmbeddingLogitsOptions options;
    options.token_id = 8;
    expect_throws("token id out of range", [&]() {
      (void)cubulate::runtime::compute_cuda_embedding_logits(model, options);
    });
  }
  {
    auto model = make_loaded_model({64, 8}, {32, 8});
    expect_throws("hidden size mismatch", [&]() {
      (void)cubulate::runtime::compute_cuda_embedding_logits(
          model, cubulate::runtime::CudaEmbeddingLogitsOptions{});
    });
  }
  {
    auto model = make_loaded_model({64}, {64, 8});
    expect_throws("rank mismatch", [&]() {
      (void)cubulate::runtime::compute_cuda_embedding_logits(
          model, cubulate::runtime::CudaEmbeddingLogitsOptions{});
    });
  }
  {
    auto model = make_loaded_model({64, 8}, {64, 8});
    cubulate::runtime::CudaEmbeddingLogitsOptions options;
    options.logits_limit = 0;
    expect_throws("zero logits limit", [&]() {
      (void)cubulate::runtime::compute_cuda_embedding_logits(model, options);
    });
  }
  {
    auto model = make_loaded_model({64, 8}, {64, 8});
    cubulate::runtime::CudaEmbeddingLogitsOptions options;
    options.embedding_tensor_name = "missing.weight";
    expect_throws("missing embedding tensor", [&]() {
      (void)cubulate::runtime::compute_cuda_embedding_logits(model, options);
    });
  }
  {
    auto model = make_loaded_model({64, 8}, {64, 8}, "Q5_K", "Q6_K", false, true);
    cubulate::runtime::CudaEmbeddingLogitsOptions options;
    options.output_tensor_name = "missing.weight";
    expect_throws("missing explicit output tensor", [&]() {
      (void)cubulate::runtime::compute_cuda_embedding_logits(model, options);
    });
  }
}

}  // namespace

int main() {
  try {
    test_runtime_success_and_limit_clamp();
    test_runtime_f32_success();
    test_runtime_int8_logits_falls_back_without_model_metadata();
    test_runtime_falls_back_to_embedding_output_when_default_output_missing();
    test_runtime_validation_errors();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA logits runtime test failed: " << error.what() << "\n";
    return 1;
  }
}
