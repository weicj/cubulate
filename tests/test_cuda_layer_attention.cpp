#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cubulate/gguf/quantization.hpp"
#include "cubulate/runtime/cuda_layer_attention.hpp"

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

std::vector<std::uint8_t> encode_fp16_values(const std::vector<float>& values) {
  std::vector<std::uint8_t> bytes(values.size() * 2U);
  for (std::size_t i = 0; i < values.size(); ++i) {
    const float value = values[i];
    std::uint32_t raw = 0;
    std::memcpy(&raw, &value, sizeof(raw));
    const std::uint32_t sign = (raw >> 16U) & 0x8000U;
    std::int32_t exponent = static_cast<std::int32_t>((raw >> 23U) & 0xFFU) - 127 + 15;
    const std::uint32_t mantissa = raw & 0x007FFFFFU;

    std::uint16_t half = 0;
    if (((raw >> 23U) & 0xFFU) == 0xFFU) {
      half = static_cast<std::uint16_t>(sign | 0x7C00U | (mantissa ? 0x0200U : 0U));
    } else if (exponent >= 31) {
      half = static_cast<std::uint16_t>(sign | 0x7C00U);
    } else if (exponent <= 0) {
      if (exponent < -10) {
        half = static_cast<std::uint16_t>(sign);
      } else {
        const std::uint32_t shifted = (mantissa | 0x00800000U) >> (1 - exponent);
        half = static_cast<std::uint16_t>(sign | ((shifted + 0x00001000U) >> 13U));
      }
    } else {
      half = static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exponent) << 10U) |
                                        ((mantissa + 0x00001000U) >> 13U));
    }

    bytes[i * 2U] = static_cast<std::uint8_t>(half & 0xFFU);
    bytes[i * 2U + 1] = static_cast<std::uint8_t>((half >> 8U) & 0xFFU);
  }
  return bytes;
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

std::vector<float> dense_f32_matrix_values(std::uint64_t rows, std::uint64_t cols) {
  std::vector<float> values(static_cast<std::size_t>(rows * cols));
  for (std::uint64_t row = 0; row < rows; ++row) {
    for (std::uint64_t col = 0; col < cols; ++col) {
      values[static_cast<std::size_t>(row * cols + col)] =
          static_cast<float>((static_cast<int>((row * 7 + col * 5) % 29) - 14)) * 0.015625F;
    }
  }
  return values;
}

std::vector<std::uint8_t> encode_f32_matrix(std::uint64_t rows, std::uint64_t cols) {
  const auto values = dense_f32_matrix_values(rows, cols);
  std::vector<std::uint8_t> bytes(values.size() * sizeof(float));
  std::memcpy(bytes.data(), values.data(), bytes.size());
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

std::vector<std::uint8_t> tensor_payload(const std::string& type_name,
                                         const std::vector<std::uint64_t>& dimensions,
                                         std::size_t repeat_q5_blocks) {
  if (type_name == "F32") {
    if (dimensions.size() != 2) {
      throw std::runtime_error("F32 test tensor payload requires rank-2 dimensions");
    }
    return encode_f32_matrix(dimensions[1], dimensions[0]);
  }
  if (type_name == "Q5_K") {
    return repeat_block(q5_k_sample_block(), repeat_q5_blocks);
  }
  throw std::runtime_error("unsupported test tensor type");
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

cubulate::runtime::LoadedCudaModel make_loaded_model(
    std::vector<std::uint64_t> q_dimensions, std::vector<std::uint64_t> k_dimensions,
    std::vector<std::uint64_t> v_dimensions, std::vector<std::uint64_t> out_dimensions,
    const std::string& q_type = "Q5_K", const std::string& k_type = "Q5_K",
    const std::string& v_type = "Q5_K", const std::string& out_type = "Q5_K") {
  cubulate::runtime::LoadedCudaModel model;
  model.options.device_index = 0;
  model.loaded_tensors.push_back(make_tensor("blk.0.attn_q.weight", q_type, q_dimensions,
                                             tensor_payload(q_type, q_dimensions, 4)));
  model.loaded_tensors.push_back(make_tensor("blk.0.attn_k.weight", k_type, k_dimensions,
                                             tensor_payload(k_type, k_dimensions, 2)));
  model.loaded_tensors.push_back(make_tensor("blk.0.attn_v.weight", v_type, v_dimensions,
                                             tensor_payload(v_type, v_dimensions, 2)));
  model.loaded_tensors.push_back(make_tensor("blk.0.attn_output.weight", out_type, out_dimensions,
                                             tensor_payload(out_type, out_dimensions, 16)));
  add_binding(model, 0, 0, 0, "attn_q.weight");
  add_binding(model, 1, 1, 0, "attn_k.weight");
  add_binding(model, 2, 2, 0, "attn_v.weight");
  add_binding(model, 3, 3, 0, "attn_output.weight");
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

std::vector<float> cpu_scores(const std::vector<float>& query, const std::vector<float>& key,
                              std::uint64_t head_size, std::uint64_t q_head_count,
                              std::uint64_t kv_head_count, float scale) {
  const auto q_per_kv = q_head_count / kv_head_count;
  std::vector<float> scores(static_cast<std::size_t>(q_head_count));
  for (std::uint64_t q_head = 0; q_head < q_head_count; ++q_head) {
    const auto kv_head = q_head / q_per_kv;
    float sum = 0.0F;
    for (std::uint64_t index = 0; index < head_size; ++index) {
      sum += query[static_cast<std::size_t>(q_head * head_size + index)] *
             key[static_cast<std::size_t>(kv_head * head_size + index)];
    }
    scores[static_cast<std::size_t>(q_head)] = sum * scale;
  }
  return scores;
}

std::vector<float> cpu_kcache_scores(const std::vector<float>& query,
                                     const std::vector<float>& key_cache,
                                     std::uint64_t head_size, std::uint64_t q_head_count,
                                     std::uint64_t kv_head_count,
                                     std::uint64_t context_length, float scale) {
  const auto q_per_kv = q_head_count / kv_head_count;
  std::vector<float> scores(static_cast<std::size_t>(q_head_count * context_length));
  for (std::uint64_t q_head = 0; q_head < q_head_count; ++q_head) {
    const auto kv_head = q_head / q_per_kv;
    for (std::uint64_t token = 0; token < context_length; ++token) {
      float sum = 0.0F;
      for (std::uint64_t index = 0; index < head_size; ++index) {
        const auto query_index = q_head * head_size + index;
        const auto key_index = (token * kv_head_count + kv_head) * head_size + index;
        sum += query[static_cast<std::size_t>(query_index)] *
               key_cache[static_cast<std::size_t>(key_index)];
      }
      scores[static_cast<std::size_t>(q_head * context_length + token)] = sum * scale;
    }
  }
  return scores;
}

std::vector<float> cpu_row_softmax(const std::vector<float>& input, std::uint64_t row_count,
                                   std::uint64_t width) {
  std::vector<float> output(input.size());
  for (std::uint64_t row = 0; row < row_count; ++row) {
    const auto row_offset = static_cast<std::size_t>(row * width);
    float max_value = input[row_offset];
    for (std::uint64_t col = 1; col < width; ++col) {
      max_value = std::max(max_value, input[row_offset + static_cast<std::size_t>(col)]);
    }
    float sum = 0.0F;
    for (std::uint64_t col = 0; col < width; ++col) {
      const auto index = row_offset + static_cast<std::size_t>(col);
      output[index] = std::exp(input[index] - max_value);
      sum += output[index];
    }
    for (std::uint64_t col = 0; col < width; ++col) {
      output[row_offset + static_cast<std::size_t>(col)] /= sum;
    }
  }
  return output;
}

std::vector<float> cpu_values(const std::vector<float>& weights,
                              const std::vector<float>& value_cache, std::uint64_t head_size,
                              std::uint64_t q_head_count, std::uint64_t kv_head_count,
                              std::uint64_t context_length) {
  const auto q_per_kv = q_head_count / kv_head_count;
  std::vector<float> output(static_cast<std::size_t>(q_head_count * head_size));
  for (std::uint64_t q_head = 0; q_head < q_head_count; ++q_head) {
    const auto kv_head = q_head / q_per_kv;
    for (std::uint64_t index = 0; index < head_size; ++index) {
      float sum = 0.0F;
      for (std::uint64_t token = 0; token < context_length; ++token) {
        const auto weight = weights[static_cast<std::size_t>(q_head * context_length + token)];
        const auto value_index = (token * kv_head_count + kv_head) * head_size + index;
        sum += weight * value_cache[static_cast<std::size_t>(value_index)];
      }
      output[static_cast<std::size_t>(q_head * head_size + index)] = sum;
    }
  }
  return output;
}

std::vector<float> cpu_matvec(const std::vector<float>& weights, std::uint64_t rows,
                              std::uint64_t cols, const std::vector<float>& input) {
  std::vector<float> output(static_cast<std::size_t>(rows));
  for (std::uint64_t row = 0; row < rows; ++row) {
    float sum = 0.0F;
    for (std::uint64_t col = 0; col < cols; ++col) {
      sum += weights[static_cast<std::size_t>(row * cols + col)] *
             input[static_cast<std::size_t>(col)];
    }
    output[static_cast<std::size_t>(row)] = sum;
  }
  return output;
}

void test_runtime_success() {
  auto model = make_loaded_model({64, 16}, {64, 8}, {64, 8}, {16, 64});
  auto hidden = make_hidden(64);
  cubulate::runtime::CudaLayerAttentionOptions options;
  options.layer_index = 0;
  auto result = cubulate::runtime::compute_cuda_layer_attention_qkv(model, options, hidden);

  expect(result.device_index == 0, "unexpected device index");
  expect(result.layer_index == 0, "unexpected layer index");
  expect(result.plan.ready, "expected ready plan");
  expect(result.contract.layer_shape_contract_ready, "expected ready contract");
  expect(result.workspace.workspace_ready, "expected ready workspace");
  expect(result.hidden_size == 64, "unexpected hidden size");
  expect(result.attention_q_size == 16, "unexpected Q size");
  expect(result.attention_kv_size == 8, "unexpected KV size");
  expect(result.q.tensor_name == "blk.0.attn_q.weight", "unexpected Q tensor");
  expect(result.q.ggml_type == 13, "unexpected Q type");
  expect(result.q.required_encoded_bytes == 704, "unexpected Q bytes");
  expect(result.k.tensor_name == "blk.0.attn_k.weight", "unexpected K tensor");
  expect(result.k.ggml_type == 13, "unexpected K type");
  expect(result.k.required_encoded_bytes == 352, "unexpected K bytes");
  expect(result.v.tensor_name == "blk.0.attn_v.weight", "unexpected V tensor");
  expect(result.v.ggml_type == 13, "unexpected V type");
  expect(result.v.required_encoded_bytes == 352, "unexpected V bytes");
  expect(result.q_workspace.name == "attention_q", "unexpected Q workspace");
  expect(result.q_workspace.allocated_bytes == 64, "unexpected Q workspace bytes");
  expect(result.k_workspace.name == "attention_k", "unexpected K workspace");
  expect(result.k_workspace.allocated_bytes == 32, "unexpected K workspace bytes");
  expect(result.v_workspace.name == "attention_v", "unexpected V workspace");
  expect(result.v_workspace.allocated_bytes == 32, "unexpected V workspace bytes");
  expect(result.q_projection.input_bytes == 256, "unexpected Q input bytes");
  expect(result.q_projection.output_bytes == 64, "unexpected Q output bytes");
  expect(result.k_projection.output_bytes == 32, "unexpected K output bytes");
  expect(result.v_projection.output_bytes == 32, "unexpected V output bytes");
}

void test_scores_success() {
  auto model = make_loaded_model({64, 16}, {64, 8}, {64, 8}, {16, 64});
  auto hidden = make_hidden(64);
  cubulate::runtime::CudaLayerAttentionScoresOptions options;
  options.layer_index = 0;
  options.head_size = 4;
  options.q_head_count = 4;
  options.kv_head_count = 2;
  options.scale = 0.5F;
  auto result = cubulate::runtime::compute_cuda_layer_attention_scores(model, options, hidden);

  expect(result.qk.device_index == 0, "unexpected scores device");
  expect(result.qk.layer_index == 0, "unexpected scores layer");
  expect(result.qk.contract.layer_shape_contract_ready, "expected ready scores contract");
  expect(result.head_size == 4, "unexpected score head size");
  expect(result.q_head_count == 4, "unexpected score q heads");
  expect(result.kv_head_count == 2, "unexpected score kv heads");
  expect(result.q_heads_per_kv_head == 2, "unexpected q heads per kv head");
  expect(result.scores != nullptr, "missing score buffer");
  expect(result.scores_buffer.name == "attention_scores", "unexpected score buffer name");
  expect(result.scores_buffer.allocated_bytes == 16, "unexpected score bytes");
  expect(result.scores_step.score_count == 4, "unexpected score count");
  expect(result.scores_step.query_bytes == 64, "unexpected score query bytes");
  expect(result.scores_step.key_bytes == 32, "unexpected score key bytes");
  expect(result.scores_step.output_bytes == 16, "unexpected score output bytes");

  std::vector<float> query(16);
  std::vector<float> key(8);
  std::vector<float> scores(4);
  cubulate::cuda::DeviceBuffer* q_workspace = nullptr;
  cubulate::cuda::DeviceBuffer* k_workspace = nullptr;
  for (auto& buffer : result.qk.workspace.buffers) {
    if (buffer.name == "attention_q") {
      q_workspace = buffer.buffer.get();
    } else if (buffer.name == "attention_k") {
      k_workspace = buffer.buffer.get();
    }
  }
  expect(q_workspace != nullptr, "missing Q workspace");
  expect(k_workspace != nullptr, "missing K workspace");
  q_workspace->copy_to_host(query.data(), query.size() * sizeof(float));
  k_workspace->copy_to_host(key.data(), key.size() * sizeof(float));
  result.scores->copy_to_host(scores.data(), result.scores_step.output_bytes);
  const auto expected = cpu_scores(query, key, 4, 4, 2, 0.5F);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (std::fabs(scores[i] - expected[i]) > 0.00001F) {
      throw std::runtime_error("attention score mismatch");
    }
  }
}

void test_kcache_scores_success() {
  auto model = make_loaded_model({64, 16}, {64, 8}, {64, 8}, {16, 64});
  auto hidden = make_hidden(64);
  std::vector<float> key_cache(3 * 8);
  for (std::size_t i = 0; i < key_cache.size(); ++i) {
    key_cache[i] = static_cast<float>((static_cast<int>(i % 11) - 5)) * 0.125F;
  }
  cubulate::cuda::DeviceBuffer key_cache_buffer(key_cache.size() * sizeof(float), 0);
  key_cache_buffer.copy_from_host(key_cache.data(), key_cache.size() * sizeof(float));

  cubulate::runtime::CudaLayerAttentionKCacheScoresOptions options;
  options.layer_index = 0;
  options.head_size = 4;
  options.q_head_count = 4;
  options.kv_head_count = 2;
  options.context_length = 3;
  options.scale = 0.5F;
  auto result =
      cubulate::runtime::compute_cuda_layer_attention_kcache_scores(model, options, hidden,
                                                                key_cache_buffer);

  expect(result.qk.device_index == 0, "unexpected K-cache scores device");
  expect(result.qk.layer_index == 0, "unexpected K-cache scores layer");
  expect(result.qk.contract.layer_shape_contract_ready, "expected ready K-cache contract");
  expect(result.head_size == 4, "unexpected K-cache score head size");
  expect(result.q_head_count == 4, "unexpected K-cache score q heads");
  expect(result.kv_head_count == 2, "unexpected K-cache score kv heads");
  expect(result.context_length == 3, "unexpected K-cache score context");
  expect(result.q_heads_per_kv_head == 2, "unexpected K-cache q heads per kv head");
  expect(result.scores != nullptr, "missing K-cache score buffer");
  expect(result.scores_buffer.name == "attention_kcache_scores",
         "unexpected K-cache score buffer name");
  expect(result.scores_buffer.allocated_bytes == 48, "unexpected K-cache score bytes");
  expect(result.scores_step.score_count == 12, "unexpected K-cache score count");
  expect(result.scores_step.query_bytes == 64, "unexpected K-cache query bytes");
  expect(result.scores_step.key_cache_bytes == 96, "unexpected K-cache key bytes");
  expect(result.scores_step.output_bytes == 48, "unexpected K-cache output bytes");

  std::vector<float> query(16);
  std::vector<float> scores(12);
  cubulate::cuda::DeviceBuffer* q_workspace = nullptr;
  for (auto& buffer : result.qk.workspace.buffers) {
    if (buffer.name == "attention_q") {
      q_workspace = buffer.buffer.get();
    }
  }
  expect(q_workspace != nullptr, "missing K-cache Q workspace");
  q_workspace->copy_to_host(query.data(), query.size() * sizeof(float));
  result.scores->copy_to_host(scores.data(), result.scores_step.output_bytes);
  const auto expected = cpu_kcache_scores(query, key_cache, 4, 4, 2, 3, 0.5F);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (std::fabs(scores[i] - expected[i]) > 0.00001F) {
      throw std::runtime_error("attention K-cache score mismatch");
    }
  }
}

void test_kcache_scores_f16_success() {
  auto model = make_loaded_model({64, 16}, {64, 8}, {64, 8}, {16, 64});
  auto hidden = make_hidden(64);
  std::vector<float> key_cache(3 * 8);
  for (std::size_t i = 0; i < key_cache.size(); ++i) {
    key_cache[i] = static_cast<float>((static_cast<int>(i % 11) - 5)) * 0.125F;
  }
  auto key_cache_f16 = encode_fp16_values(key_cache);
  cubulate::cuda::DeviceBuffer key_cache_buffer(key_cache_f16.size(), 0);
  key_cache_buffer.copy_from_host(key_cache_f16.data(), key_cache_f16.size());

  cubulate::runtime::CudaLayerAttentionKCacheScoresOptions options;
  options.layer_index = 0;
  options.head_size = 4;
  options.q_head_count = 4;
  options.kv_head_count = 2;
  options.context_length = 3;
  options.bytes_per_element = 2;
  options.scale = 0.5F;
  auto result =
      cubulate::runtime::compute_cuda_layer_attention_kcache_scores(model, options, hidden,
                                                                key_cache_buffer);

  expect(result.scores_step.key_cache_bytes_per_element == 2,
         "unexpected FP16 K-cache element bytes");
  expect(result.scores_step.key_cache_bytes == key_cache_f16.size(),
         "unexpected FP16 K-cache key bytes");

  std::vector<float> query(16);
  std::vector<float> scores(12);
  cubulate::cuda::DeviceBuffer* q_workspace = nullptr;
  for (auto& buffer : result.qk.workspace.buffers) {
    if (buffer.name == "attention_q") {
      q_workspace = buffer.buffer.get();
    }
  }
  expect(q_workspace != nullptr, "missing FP16 K-cache Q workspace");
  q_workspace->copy_to_host(query.data(), query.size() * sizeof(float));
  result.scores->copy_to_host(scores.data(), result.scores_step.output_bytes);
  const auto expected = cpu_kcache_scores(query, key_cache, 4, 4, 2, 3, 0.5F);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (std::fabs(scores[i] - expected[i]) > 0.0015F) {
      throw std::runtime_error("attention FP16 K-cache score mismatch");
    }
  }
}

void test_context_success() {
  auto model = make_loaded_model({64, 16}, {64, 8}, {64, 8}, {16, 64});
  auto hidden = make_hidden(64);
  std::vector<float> key_cache(3 * 8);
  std::vector<float> value_cache(3 * 8);
  for (std::size_t i = 0; i < key_cache.size(); ++i) {
    key_cache[i] = static_cast<float>((static_cast<int>(i % 11) - 5)) * 0.125F;
    value_cache[i] = static_cast<float>((static_cast<int>(i % 13) - 6)) * 0.2F;
  }
  cubulate::cuda::DeviceBuffer key_cache_buffer(key_cache.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer value_cache_buffer(value_cache.size() * sizeof(float), 0);
  key_cache_buffer.copy_from_host(key_cache.data(), key_cache.size() * sizeof(float));
  value_cache_buffer.copy_from_host(value_cache.data(), value_cache.size() * sizeof(float));

  cubulate::runtime::CudaLayerAttentionKCacheScoresOptions options;
  options.layer_index = 0;
  options.head_size = 4;
  options.q_head_count = 4;
  options.kv_head_count = 2;
  options.context_length = 3;
  options.scale = 0.5F;
  auto result = cubulate::runtime::compute_cuda_layer_attention_context(
      model, options, hidden, key_cache_buffer, value_cache_buffer);

  expect(result.scores.qk.device_index == 0, "unexpected context scores device");
  expect(result.head_size == 4, "unexpected context head size");
  expect(result.q_head_count == 4, "unexpected context q heads");
  expect(result.kv_head_count == 2, "unexpected context kv heads");
  expect(result.context_length == 3, "unexpected context length");
  expect(result.q_heads_per_kv_head == 2, "unexpected context GQA grouping");
  expect(result.scores.scores != nullptr, "missing context scores");
  expect(result.weights != nullptr, "missing context weights");
  expect(result.context != nullptr, "missing context output");
  expect(result.weights_buffer.name == "attention_weights", "unexpected weight buffer name");
  expect(result.weights_buffer.allocated_bytes == 48, "unexpected weight bytes");
  expect(result.context_buffer.name == "attention_context", "unexpected context buffer name");
  expect(result.context_buffer.allocated_bytes == 64, "unexpected context bytes");
  expect(result.softmax_step.row_count == 4, "unexpected softmax row count");
  expect(result.softmax_step.width == 3, "unexpected softmax width");
  expect(result.softmax_step.output_bytes == 48, "unexpected softmax bytes");
  expect(result.values_step.output_count == 16, "unexpected context output count");
  expect(result.values_step.output_bytes == 64, "unexpected context output bytes");

  std::vector<float> query(16);
  cubulate::cuda::DeviceBuffer* q_workspace = nullptr;
  for (auto& buffer : result.scores.qk.workspace.buffers) {
    if (buffer.name == "attention_q") {
      q_workspace = buffer.buffer.get();
    }
  }
  expect(q_workspace != nullptr, "missing context Q workspace");
  q_workspace->copy_to_host(query.data(), query.size() * sizeof(float));

  std::vector<float> weights(12);
  std::vector<float> context(16);
  result.weights->copy_to_host(weights.data(), result.softmax_step.output_bytes);
  result.context->copy_to_host(context.data(), result.values_step.output_bytes);

  const auto expected_scores = cpu_kcache_scores(query, key_cache, 4, 4, 2, 3, 0.5F);
  const auto expected_weights = cpu_row_softmax(expected_scores, 4, 3);
  const auto expected_context = cpu_values(expected_weights, value_cache, 4, 4, 2, 3);
  for (std::size_t i = 0; i < expected_weights.size(); ++i) {
    if (std::fabs(weights[i] - expected_weights[i]) > 0.00002F) {
      throw std::runtime_error("attention context softmax mismatch");
    }
  }
  for (std::uint64_t row = 0; row < 4; ++row) {
    float sum = 0.0F;
    for (std::uint64_t col = 0; col < 3; ++col) {
      sum += weights[static_cast<std::size_t>(row * 3 + col)];
    }
    if (std::fabs(sum - 1.0F) > 0.0001F) {
      throw std::runtime_error("attention context softmax row sum mismatch");
    }
  }
  for (std::size_t i = 0; i < expected_context.size(); ++i) {
    if (std::fabs(context[i] - expected_context[i]) > 0.00002F) {
      throw std::runtime_error("attention context output mismatch");
    }
  }
}

void test_context_f16_success() {
  auto model = make_loaded_model({64, 16}, {64, 8}, {64, 8}, {16, 64});
  auto hidden = make_hidden(64);
  std::vector<float> key_cache(3 * 8);
  std::vector<float> value_cache(3 * 8);
  for (std::size_t i = 0; i < key_cache.size(); ++i) {
    key_cache[i] = static_cast<float>((static_cast<int>(i % 11) - 5)) * 0.125F;
    value_cache[i] = static_cast<float>((static_cast<int>(i % 13) - 6)) * 0.2F;
  }
  auto key_cache_f16 = encode_fp16_values(key_cache);
  auto value_cache_f16 = encode_fp16_values(value_cache);
  cubulate::cuda::DeviceBuffer key_cache_buffer(key_cache_f16.size(), 0);
  cubulate::cuda::DeviceBuffer value_cache_buffer(value_cache_f16.size(), 0);
  key_cache_buffer.copy_from_host(key_cache_f16.data(), key_cache_f16.size());
  value_cache_buffer.copy_from_host(value_cache_f16.data(), value_cache_f16.size());

  cubulate::runtime::CudaLayerAttentionKCacheScoresOptions options;
  options.layer_index = 0;
  options.head_size = 4;
  options.q_head_count = 4;
  options.kv_head_count = 2;
  options.context_length = 3;
  options.bytes_per_element = 2;
  options.scale = 0.5F;
  auto result = cubulate::runtime::compute_cuda_layer_attention_context(
      model, options, hidden, key_cache_buffer, value_cache_buffer);

  expect(result.scores.scores_step.key_cache_bytes_per_element == 2,
         "unexpected FP16 context key bytes_per_element");
  expect(result.values_step.value_cache_bytes_per_element == 2,
         "unexpected FP16 context value bytes_per_element");

  std::vector<float> query(16);
  cubulate::cuda::DeviceBuffer* q_workspace = nullptr;
  for (auto& buffer : result.scores.qk.workspace.buffers) {
    if (buffer.name == "attention_q") {
      q_workspace = buffer.buffer.get();
    }
  }
  expect(q_workspace != nullptr, "missing FP16 context Q workspace");
  q_workspace->copy_to_host(query.data(), query.size() * sizeof(float));

  std::vector<float> weights(12);
  std::vector<float> context(16);
  result.weights->copy_to_host(weights.data(), result.softmax_step.output_bytes);
  result.context->copy_to_host(context.data(), result.values_step.output_bytes);

  const auto expected_scores = cpu_kcache_scores(query, key_cache, 4, 4, 2, 3, 0.5F);
  const auto expected_weights = cpu_row_softmax(expected_scores, 4, 3);
  const auto expected_context = cpu_values(expected_weights, value_cache, 4, 4, 2, 3);
  for (std::size_t i = 0; i < expected_weights.size(); ++i) {
    if (std::fabs(weights[i] - expected_weights[i]) > 0.0015F) {
      throw std::runtime_error("attention FP16 context softmax mismatch");
    }
  }
  for (std::size_t i = 0; i < expected_context.size(); ++i) {
    if (std::fabs(context[i] - expected_context[i]) > 0.0015F) {
      throw std::runtime_error("attention FP16 context output mismatch");
    }
  }
}

void test_output_projection_success() {
  auto model = make_loaded_model({64, 16}, {64, 8}, {64, 8}, {16, 64});
  auto hidden = make_hidden(64);
  std::vector<float> key_cache(3 * 8);
  std::vector<float> value_cache(3 * 8);
  for (std::size_t i = 0; i < key_cache.size(); ++i) {
    key_cache[i] = static_cast<float>((static_cast<int>(i % 11) - 5)) * 0.125F;
    value_cache[i] = static_cast<float>((static_cast<int>(i % 13) - 6)) * 0.2F;
  }
  cubulate::cuda::DeviceBuffer key_cache_buffer(key_cache.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer value_cache_buffer(value_cache.size() * sizeof(float), 0);
  key_cache_buffer.copy_from_host(key_cache.data(), key_cache.size() * sizeof(float));
  value_cache_buffer.copy_from_host(value_cache.data(), value_cache.size() * sizeof(float));

  cubulate::runtime::CudaLayerAttentionKCacheScoresOptions options;
  options.layer_index = 0;
  options.head_size = 4;
  options.q_head_count = 4;
  options.kv_head_count = 2;
  options.context_length = 3;
  options.scale = 0.5F;
  auto result = cubulate::runtime::compute_cuda_layer_attention_output_projection(
      model, options, hidden, key_cache_buffer, value_cache_buffer);

  expect(result.device_index == 0, "unexpected output projection device");
  expect(result.layer_index == 0, "unexpected output projection layer");
  expect(result.hidden_size == 64, "unexpected output projection hidden size");
  expect(result.attention_q_size == 16, "unexpected output projection input size");
  expect(result.output.tensor_name == "blk.0.attn_output.weight",
         "unexpected output projection tensor");
  expect(result.output.dimensions == std::vector<std::uint64_t>({16, 64}),
         "unexpected output projection dims");
  expect(result.output.required_encoded_bytes == 704,
         "unexpected output projection encoded bytes");
  expect(result.output_workspace.name == "attention_output",
         "unexpected output projection workspace");
  expect(result.output_workspace.allocated_bytes == 256,
         "unexpected output projection workspace bytes");
  expect(result.output_projection.cols == 16, "unexpected output projection cols");
  expect(result.output_projection.rows == 64, "unexpected output projection rows");
  expect(result.output_projection.input_bytes == 64, "unexpected output projection input bytes");
  expect(result.output_projection.output_bytes == 256, "unexpected output projection bytes");

  cubulate::cuda::DeviceBuffer* q_workspace = nullptr;
  cubulate::cuda::DeviceBuffer* output_workspace = nullptr;
  for (auto& buffer : result.context.scores.qk.workspace.buffers) {
    if (buffer.name == "attention_q") {
      q_workspace = buffer.buffer.get();
    } else if (buffer.name == "attention_output") {
      output_workspace = buffer.buffer.get();
    }
  }
  expect(q_workspace != nullptr, "missing output projection Q workspace");
  expect(output_workspace != nullptr, "missing output projection workspace buffer");

  std::vector<float> query(16);
  std::vector<float> context(16);
  std::vector<float> output(64);
  q_workspace->copy_to_host(query.data(), query.size() * sizeof(float));
  result.context.context->copy_to_host(context.data(), result.context.values_step.output_bytes);
  output_workspace->copy_to_host(output.data(), result.output_projection.output_bytes);

  const auto expected_scores = cpu_kcache_scores(query, key_cache, 4, 4, 2, 3, 0.5F);
  const auto expected_weights = cpu_row_softmax(expected_scores, 4, 3);
  const auto expected_context = cpu_values(expected_weights, value_cache, 4, 4, 2, 3);
  const auto output_encoded = repeat_block(q5_k_sample_block(), 4);
  const auto output_weight =
      cubulate::gguf::dequantize_to_f32(13, output_encoded, 16 * 64, 16 * 64);
  expect(output_weight.ok, "output projection CPU dequant failed");
  const auto expected_output = cpu_matvec(output_weight.values, 64, 16, expected_context);

  for (std::size_t i = 0; i < expected_context.size(); ++i) {
    if (std::fabs(context[i] - expected_context[i]) > 0.00002F) {
      throw std::runtime_error("attention output projection context mismatch");
    }
  }
  for (std::size_t i = 0; i < expected_output.size(); ++i) {
    if (std::fabs(output[i] - expected_output[i]) > 0.0002F) {
      throw std::runtime_error("attention output projection mismatch");
    }
  }
}

void test_output_projection_f32_output_success() {
  auto model = make_loaded_model({64, 16}, {64, 8}, {64, 8}, {16, 64}, "Q5_K", "Q5_K", "Q5_K",
                                 "F32");
  auto hidden = make_hidden(64);
  std::vector<float> key_cache(3 * 8);
  std::vector<float> value_cache(3 * 8);
  for (std::size_t i = 0; i < key_cache.size(); ++i) {
    key_cache[i] = static_cast<float>((static_cast<int>(i % 11) - 5)) * 0.125F;
    value_cache[i] = static_cast<float>((static_cast<int>(i % 13) - 6)) * 0.2F;
  }
  cubulate::cuda::DeviceBuffer key_cache_buffer(key_cache.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer value_cache_buffer(value_cache.size() * sizeof(float), 0);
  key_cache_buffer.copy_from_host(key_cache.data(), key_cache.size() * sizeof(float));
  value_cache_buffer.copy_from_host(value_cache.data(), value_cache.size() * sizeof(float));

  cubulate::runtime::CudaLayerAttentionKCacheScoresOptions options;
  options.layer_index = 0;
  options.head_size = 4;
  options.q_head_count = 4;
  options.kv_head_count = 2;
  options.context_length = 3;
  options.scale = 0.5F;
  auto result = cubulate::runtime::compute_cuda_layer_attention_output_projection(
      model, options, hidden, key_cache_buffer, value_cache_buffer);

  expect(result.output.ggml_type == 0, "unexpected F32 output projection type");
  expect(result.output.required_encoded_bytes == 16U * 64U * sizeof(float),
         "unexpected F32 output projection bytes");

  cubulate::cuda::DeviceBuffer* q_workspace = nullptr;
  cubulate::cuda::DeviceBuffer* output_workspace = nullptr;
  for (auto& buffer : result.context.scores.qk.workspace.buffers) {
    if (buffer.name == "attention_q") {
      q_workspace = buffer.buffer.get();
    } else if (buffer.name == "attention_output") {
      output_workspace = buffer.buffer.get();
    }
  }
  expect(q_workspace != nullptr, "missing F32 output projection Q workspace");
  expect(output_workspace != nullptr, "missing F32 output projection workspace buffer");

  std::vector<float> query(16);
  std::vector<float> context_values(16);
  std::vector<float> output(64);
  q_workspace->copy_to_host(query.data(), query.size() * sizeof(float));
  result.context.context->copy_to_host(context_values.data(), result.context.values_step.output_bytes);
  output_workspace->copy_to_host(output.data(), result.output_projection.output_bytes);

  const auto expected_scores = cpu_kcache_scores(query, key_cache, 4, 4, 2, 3, 0.5F);
  const auto expected_weights = cpu_row_softmax(expected_scores, 4, 3);
  const auto expected_context = cpu_values(expected_weights, value_cache, 4, 4, 2, 3);
  const auto output_weight = dense_f32_matrix_values(64, 16);
  const auto expected_output = cpu_matvec(output_weight, 64, 16, expected_context);

  for (std::size_t i = 0; i < expected_output.size(); ++i) {
    if (std::fabs(output[i] - expected_output[i]) > 0.00002F) {
      throw std::runtime_error("attention F32 output projection mismatch");
    }
  }
}

void test_runtime_validation_errors() {
  {
    auto model = make_loaded_model({64, 16}, {64, 8}, {64, 8}, {16, 64});
    auto hidden = make_hidden(63);
    expect_throws("small hidden input", [&]() {
      (void)cubulate::runtime::compute_cuda_layer_attention_qkv(model, {}, hidden);
    });
  }
  {
    auto model = make_loaded_model({64, 16}, {64, 8}, {64, 9}, {16, 64});
    auto hidden = make_hidden(64);
    expect_throws("bad V shape", [&]() {
      (void)cubulate::runtime::compute_cuda_layer_attention_qkv(model, {}, hidden);
    });
  }
  {
    auto model = make_loaded_model({64, 16}, {64, 8}, {64, 8}, {16, 64}, "F32");
    auto hidden = make_hidden(64);
    expect_throws("bad Q type", [&]() {
      (void)cubulate::runtime::compute_cuda_layer_attention_qkv(model, {}, hidden);
    });
  }
  {
    auto model = make_loaded_model({64, 16}, {64, 8}, {64, 8}, {16, 64});
    model.weight_bindings.entries.erase(model.weight_bindings.entries.begin() + 2);
    auto hidden = make_hidden(64);
    expect_throws("missing V role", [&]() {
      (void)cubulate::runtime::compute_cuda_layer_attention_qkv(model, {}, hidden);
    });
  }
  {
    auto model = make_loaded_model({64, 16}, {64, 8}, {64, 8}, {16, 64});
    auto hidden = make_hidden(64);
    cubulate::runtime::CudaLayerAttentionScoresOptions options;
    options.layer_index = 0;
    options.head_size = 5;
    options.q_head_count = 4;
    options.kv_head_count = 2;
    options.scale = 1.0F;
    expect_throws("bad score geometry", [&]() {
      (void)cubulate::runtime::compute_cuda_layer_attention_scores(model, options, hidden);
    });
  }
  {
    auto model = make_loaded_model({64, 16}, {64, 8}, {64, 8}, {16, 64});
    auto hidden = make_hidden(64);
    cubulate::cuda::DeviceBuffer key_cache(3 * 8 * sizeof(float), 0);
    cubulate::runtime::CudaLayerAttentionKCacheScoresOptions options;
    options.layer_index = 0;
    options.head_size = 4;
    options.q_head_count = 4;
    options.kv_head_count = 2;
    options.context_length = 0;
    options.scale = 1.0F;
    expect_throws("bad K-cache score geometry", [&]() {
      (void)cubulate::runtime::compute_cuda_layer_attention_kcache_scores(model, options, hidden,
                                                                      key_cache);
    });
  }
  {
    auto model = make_loaded_model({64, 16}, {64, 8}, {64, 8}, {16, 64});
    auto hidden = make_hidden(64);
    cubulate::cuda::DeviceBuffer key_cache(3 * 8 * sizeof(float), 0);
    cubulate::cuda::DeviceBuffer small_value_cache(sizeof(float), 0);
    cubulate::runtime::CudaLayerAttentionKCacheScoresOptions options;
    options.layer_index = 0;
    options.head_size = 4;
    options.q_head_count = 4;
    options.kv_head_count = 2;
    options.context_length = 3;
    options.scale = 1.0F;
    expect_throws("small context value cache", [&]() {
      (void)cubulate::runtime::compute_cuda_layer_attention_context(model, options, hidden, key_cache,
                                                                small_value_cache);
    });
  }
  {
    auto model = make_loaded_model({64, 16}, {64, 8}, {64, 8}, {17, 64});
    auto hidden = make_hidden(64);
    cubulate::cuda::DeviceBuffer key_cache(3 * 8 * sizeof(float), 0);
    cubulate::cuda::DeviceBuffer value_cache(3 * 8 * sizeof(float), 0);
    cubulate::runtime::CudaLayerAttentionKCacheScoresOptions options;
    options.layer_index = 0;
    options.head_size = 4;
    options.q_head_count = 4;
    options.kv_head_count = 2;
    options.context_length = 3;
    options.scale = 1.0F;
    expect_throws("bad output projection shape", [&]() {
      (void)cubulate::runtime::compute_cuda_layer_attention_output_projection(
          model, options, hidden, key_cache, value_cache);
    });
  }
}

}  // namespace

int main() {
  try {
    test_runtime_success();
    test_scores_success();
    test_kcache_scores_success();
    test_kcache_scores_f16_success();
    test_context_success();
    test_context_f16_success();
    test_output_projection_success();
    test_output_projection_f32_output_success();
    test_runtime_validation_errors();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA layer attention runtime test failed: " << error.what() << "\n";
    return 1;
  }
}
