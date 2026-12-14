#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cubulate/gguf/quantization.hpp"
#include "cubulate/runtime/cuda_layer_attention_block.hpp"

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

std::uint16_t load_le_u16(const std::uint8_t* data) {
  return static_cast<std::uint16_t>(data[0]) |
         static_cast<std::uint16_t>(static_cast<std::uint16_t>(data[1]) << 8U);
}

float fp16_to_f32(std::uint16_t half) {
  const std::uint32_t sign = (static_cast<std::uint32_t>(half & 0x8000U)) << 16U;
  std::uint32_t exponent = (half >> 10U) & 0x1FU;
  std::uint32_t mantissa = half & 0x03FFU;

  std::uint32_t raw = 0;
  if (exponent == 0) {
    if (mantissa == 0) {
      raw = sign;
    } else {
      exponent = 1;
      while ((mantissa & 0x0400U) == 0) {
        mantissa <<= 1U;
        --exponent;
      }
      mantissa &= 0x03FFU;
      raw = sign | ((exponent + (127U - 15U)) << 23U) | (mantissa << 13U);
    }
  } else if (exponent == 0x1FU) {
    raw = sign | 0x7F800000U | (mantissa << 13U);
  } else {
    raw = sign | ((exponent + (127U - 15U)) << 23U) | (mantissa << 13U);
  }

  float value = 0.0F;
  std::memcpy(&value, &raw, sizeof(value));
  return value;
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

std::vector<float> read_cache_floats(const cubulate::cuda::DeviceBuffer& buffer, std::size_t count,
                                     std::uint64_t bytes_per_element) {
  if (bytes_per_element == sizeof(float)) {
    std::vector<float> values(count);
    buffer.copy_to_host(values.data(), values.size() * sizeof(float));
    return values;
  }
  if (bytes_per_element == 2) {
    std::vector<std::uint8_t> raw(count * 2U);
    buffer.copy_to_host(raw.data(), raw.size());
    std::vector<float> values(count);
    for (std::size_t i = 0; i < count; ++i) {
      values[i] = fp16_to_f32(load_le_u16(raw.data() + i * 2U));
    }
    return values;
  }
  throw std::runtime_error("unsupported cache bytes_per_element");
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
  cubulate::runtime::LoadedCudaModel model;
  model.options.device_index = 0;
  model.loaded_tensors.push_back(make_f32_tensor("blk.0.attn_norm.weight",
                                                 std::vector<float>(64, 1.0F)));
  model.loaded_tensors.push_back(make_tensor("blk.0.attn_q.weight", "Q5_K", {64, 16},
                                             repeat_block(q5_k_sample_block(), 4)));
  model.loaded_tensors.push_back(make_tensor("blk.0.attn_k.weight", "Q5_K", {64, 8},
                                             repeat_block(q5_k_sample_block(), 2)));
  model.loaded_tensors.push_back(make_tensor("blk.0.attn_v.weight", "Q5_K", {64, 8},
                                             repeat_block(q5_k_sample_block(), 2)));
  model.loaded_tensors.push_back(make_tensor("blk.0.attn_output.weight", "Q5_K", {16, 64},
                                             repeat_block(q5_k_sample_block(), 4)));
  add_binding(model, 0, 0, 0, "attn_norm.weight");
  add_binding(model, 1, 1, 0, "attn_q.weight");
  add_binding(model, 2, 2, 0, "attn_k.weight");
  add_binding(model, 3, 3, 0, "attn_v.weight");
  add_binding(model, 4, 4, 0, "attn_output.weight");
  return model;
}

cubulate::runtime::AllocatedCudaKvCache make_cache(std::uint64_t bytes_per_element = sizeof(float)) {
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
  layer.plan.key_bytes = 4 * layer.plan.kv_head_count * layer.plan.head_dim * bytes_per_element;
  layer.plan.value_bytes = 4 * layer.plan.kv_head_count * layer.plan.head_dim * bytes_per_element;
  layer.plan.total_bytes = layer.plan.key_bytes + layer.plan.value_bytes;
  layer.key_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      static_cast<std::size_t>(layer.plan.key_bytes), 0);
  layer.value_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      static_cast<std::size_t>(layer.plan.value_bytes), 0);
  std::vector<float> key_cache(4 * 8, 0.0F);
  std::vector<float> value_cache(4 * 8, 0.0F);
  for (std::size_t i = 3 * 8; i < 4 * 8; ++i) {
    key_cache[i] = 7.0F + static_cast<float>(i);
    value_cache[i] = -5.0F - static_cast<float>(i);
  }
  if (bytes_per_element == sizeof(float)) {
    layer.key_buffer->copy_from_host(key_cache.data(), layer.plan.key_bytes);
    layer.value_buffer->copy_from_host(value_cache.data(), layer.plan.value_bytes);
  } else {
    const auto key_cache_f16 = encode_fp16_values(key_cache);
    const auto value_cache_f16 = encode_fp16_values(value_cache);
    layer.key_buffer->copy_from_host(key_cache_f16.data(), key_cache_f16.size());
    layer.value_buffer->copy_from_host(value_cache_f16.data(), value_cache_f16.size());
  }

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

std::vector<float> cpu_rms_norm(const std::vector<float>& input, float epsilon) {
  float sum = 0.0F;
  for (const auto value : input) {
    sum += value * value;
  }
  const auto inv_rms = 1.0F / std::sqrt(sum / static_cast<float>(input.size()) + epsilon);
  std::vector<float> output(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    output[i] = input[i] * inv_rms;
  }
  return output;
}

void expect_close(float actual, float expected, float tolerance, const char* label) {
  if (std::fabs(actual - expected) > tolerance) {
    throw std::runtime_error(label);
  }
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

void test_attention_block_success() {
  auto model = make_loaded_model();
  auto cache = make_cache();
  const auto input = make_hidden_values(64);
  auto input_buffer = make_hidden(input);
  cubulate::cuda::DeviceBuffer output_buffer(input.size() * sizeof(float), 0);

  cubulate::runtime::CudaLayerAttentionBlockOptions options;
  options.layer_index = 0;
  options.token_index = 2;
  options.epsilon = 1e-5F;
  options.score_scale = 0.5F;
  auto result = cubulate::runtime::compute_cuda_layer_attention_block(model, cache, options,
                                                                  input_buffer, output_buffer);

  expect(result.device_index == 0, "unexpected attention block device");
  expect(result.layer_index == 0, "unexpected attention block layer");
  expect(result.token_index == 2, "unexpected attention block token");
  expect(result.hidden_size == 64, "unexpected hidden size");
  expect(result.attention_q_size == 16, "unexpected Q size");
  expect(result.attention_kv_size == 8, "unexpected KV size");
  expect(result.context_length == 4, "unexpected context length");
  expect(result.visible_context_length == 3, "unexpected visible context length");
  expect(result.head_count == 4, "unexpected head count");
  expect(result.kv_head_count == 2, "unexpected KV head count");
  expect(result.head_dim == 4, "unexpected head dim");
  expect(result.norm.tensor.tensor_name == "blk.0.attn_norm.weight", "unexpected norm tensor");
  expect(result.qkv_execution.source == "cuda_resident_kquant_f32",
         "unexpected legacy attention block QKV source");
  expect(!result.qkv_execution.int8_runtime_ready,
         "legacy attention block must not claim INT8 QKV runtime readiness");
  expect(result.kv_write.key_write_bytes == 32, "unexpected key write bytes");
  expect(result.kv_write.value_write_bytes == 32, "unexpected value write bytes");
  expect(result.attention.output.tensor_name == "blk.0.attn_output.weight",
         "unexpected attention output tensor");
  expect(result.attention.output_projection.output_bytes == 256,
         "unexpected attention output bytes");
  expect(result.residual.add.output_bytes == 256, "unexpected residual bytes");

  cubulate::cuda::DeviceBuffer* q_workspace = nullptr;
  cubulate::cuda::DeviceBuffer* attention_output_workspace = nullptr;
  for (auto& buffer : result.attention.context.scores.qk.workspace.buffers) {
    if (buffer.name == "attention_q") {
      q_workspace = buffer.buffer.get();
    } else if (buffer.name == "attention_output") {
      attention_output_workspace = buffer.buffer.get();
    }
  }
  expect(q_workspace != nullptr, "missing block Q workspace");
  expect(attention_output_workspace != nullptr, "missing block attention output workspace");

  std::vector<float> norm_cuda(64);
  std::vector<float> query_cuda(16);
  std::vector<float> key_cache(4 * 8);
  std::vector<float> value_cache(4 * 8);
  std::vector<float> attention_output_cuda(64);
  std::vector<float> output_cuda(64);
  cubulate::cuda::DeviceBuffer* norm_output = nullptr;
  for (auto& buffer : result.norm.workspace.buffers) {
    if (buffer.name == "norm_output") {
      norm_output = buffer.buffer.get();
    }
  }
  expect(norm_output != nullptr, "missing norm output workspace");
  norm_output->copy_to_host(norm_cuda.data(), result.norm.norm.output_bytes);
  q_workspace->copy_to_host(query_cuda.data(),
                            result.attention.context.scores.qk.q_projection.output_bytes);
  key_cache = read_cache_floats(*cache.layers.at(0).key_buffer, key_cache.size(),
                                cache.plan.bytes_per_element);
  value_cache = read_cache_floats(*cache.layers.at(0).value_buffer, value_cache.size(),
                                  cache.plan.bytes_per_element);
  attention_output_workspace->copy_to_host(attention_output_cuda.data(),
                                           result.attention.output_projection.output_bytes);
  output_buffer.copy_to_host(output_cuda.data(), result.residual.add.output_bytes);

  const auto norm_cpu = cpu_rms_norm(input, 1e-5F);
  for (std::size_t i = 0; i < norm_cpu.size(); ++i) {
    if (std::fabs(norm_cuda[i] - norm_cpu[i]) > 0.00001F) {
      throw std::runtime_error("attention block norm mismatch");
    }
  }

  const auto scores_cpu =
      cpu_kcache_scores(query_cuda, key_cache, 4, 4, 2, result.visible_context_length, 0.5F);
  const auto weights_cpu = cpu_row_softmax(scores_cpu, 4, result.visible_context_length);
  const auto context_cpu =
      cpu_values(weights_cpu, value_cache, 4, 4, 2, result.visible_context_length);
  const auto output_encoded = repeat_block(q5_k_sample_block(), 4);
  const auto output_weight =
      cubulate::gguf::dequantize_to_f32(13, output_encoded, 16 * 64, 16 * 64);
  expect(output_weight.ok, "attention block output dequant failed");
  const auto attention_output_cpu = cpu_matvec(output_weight.values, 64, 16, context_cpu);
  for (std::size_t i = 0; i < attention_output_cpu.size(); ++i) {
    if (std::fabs(attention_output_cuda[i] - attention_output_cpu[i]) > 0.0002F) {
      throw std::runtime_error("attention block output projection mismatch");
    }
    const auto expected_residual = input[i] + attention_output_cpu[i];
    if (std::fabs(output_cuda[i] - expected_residual) > 0.0002F) {
      throw std::runtime_error("attention block residual mismatch");
    }
  }
}

void test_attention_block_f16_success() {
  auto model = make_loaded_model();
  auto cache = make_cache(2);
  const auto input = make_hidden_values(64);
  auto input_buffer = make_hidden(input);
  cubulate::cuda::DeviceBuffer output_buffer(input.size() * sizeof(float), 0);

  cubulate::runtime::CudaLayerAttentionBlockOptions options;
  options.layer_index = 0;
  options.token_index = 2;
  options.epsilon = 1e-5F;
  options.score_scale = 0.5F;
  auto result = cubulate::runtime::compute_cuda_layer_attention_block(model, cache, options,
                                                                  input_buffer, output_buffer);

  expect(result.kv_write.bytes_per_element == 2, "unexpected FP16 block bytes_per_element");
  expect(result.qkv_execution.source == "cuda_resident_kquant_f32",
         "unexpected FP16 legacy attention block QKV source");
  expect(!result.qkv_execution.int8_runtime_ready,
         "FP16 legacy attention block must not claim INT8 QKV runtime readiness");
  expect(result.kv_write.key_write_bytes == 16, "unexpected FP16 block key write bytes");
  expect(result.kv_write.value_write_bytes == 16, "unexpected FP16 block value write bytes");
  expect(result.attention.context.scores.scores_step.key_cache_bytes_per_element == 2,
         "unexpected FP16 block score cache bytes_per_element");
  expect(result.attention.context.values_step.value_cache_bytes_per_element == 2,
         "unexpected FP16 block value cache bytes_per_element");

  cubulate::cuda::DeviceBuffer* q_workspace = nullptr;
  cubulate::cuda::DeviceBuffer* attention_output_workspace = nullptr;
  for (auto& buffer : result.attention.context.scores.qk.workspace.buffers) {
    if (buffer.name == "attention_q") {
      q_workspace = buffer.buffer.get();
    } else if (buffer.name == "attention_output") {
      attention_output_workspace = buffer.buffer.get();
    }
  }
  expect(q_workspace != nullptr, "missing FP16 block Q workspace");
  expect(attention_output_workspace != nullptr, "missing FP16 block attention output workspace");

  std::vector<float> query_cuda(16);
  std::vector<float> key_cache(4 * 8);
  std::vector<float> value_cache(4 * 8);
  std::vector<float> attention_output_cuda(64);
  std::vector<float> output_cuda(64);
  q_workspace->copy_to_host(query_cuda.data(),
                            result.attention.context.scores.qk.q_projection.output_bytes);
  key_cache = read_cache_floats(*cache.layers.at(0).key_buffer, key_cache.size(), 2);
  value_cache = read_cache_floats(*cache.layers.at(0).value_buffer, value_cache.size(), 2);
  attention_output_workspace->copy_to_host(attention_output_cuda.data(),
                                           result.attention.output_projection.output_bytes);
  output_buffer.copy_to_host(output_cuda.data(), result.residual.add.output_bytes);

  const auto scores_cpu =
      cpu_kcache_scores(query_cuda, key_cache, 4, 4, 2, result.visible_context_length, 0.5F);
  const auto weights_cpu = cpu_row_softmax(scores_cpu, 4, result.visible_context_length);
  const auto context_cpu =
      cpu_values(weights_cpu, value_cache, 4, 4, 2, result.visible_context_length);
  const auto output_encoded = repeat_block(q5_k_sample_block(), 4);
  const auto output_weight =
      cubulate::gguf::dequantize_to_f32(13, output_encoded, 16 * 64, 16 * 64);
  expect(output_weight.ok, "FP16 attention block output dequant failed");
  const auto attention_output_cpu = cpu_matvec(output_weight.values, 64, 16, context_cpu);
  for (std::size_t i = 0; i < attention_output_cpu.size(); ++i) {
    expect_close(attention_output_cuda[i], attention_output_cpu[i], 0.0015F,
                 "FP16 attention block output projection mismatch");
    expect_close(output_cuda[i], input[i] + attention_output_cpu[i], 0.0015F,
                 "FP16 attention block residual mismatch");
  }
}

void test_attention_block_validation_errors() {
  {
    auto model = make_loaded_model();
    auto cache = make_cache();
    const auto input = make_hidden_values(64);
    auto input_buffer = make_hidden(input);
    cubulate::cuda::DeviceBuffer output_buffer(input.size() * sizeof(float), 0);
    cubulate::runtime::CudaLayerAttentionBlockOptions options;
    options.layer_index = 0;
    options.token_index = 4;
    options.epsilon = 1e-5F;
    expect_throws("bad token index", [&]() {
      (void)cubulate::runtime::compute_cuda_layer_attention_block(model, cache, options, input_buffer,
                                                              output_buffer);
    });
  }
  {
    auto model = make_loaded_model();
    auto cache = make_cache();
    cache.plan.bytes_per_element = 1;
    const auto input = make_hidden_values(64);
    auto input_buffer = make_hidden(input);
    cubulate::cuda::DeviceBuffer output_buffer(input.size() * sizeof(float), 0);
    cubulate::runtime::CudaLayerAttentionBlockOptions options;
    options.layer_index = 0;
    options.token_index = 0;
    options.epsilon = 1e-5F;
    expect_throws("invalid KV cache bytes", [&]() {
      (void)cubulate::runtime::compute_cuda_layer_attention_block(model, cache, options, input_buffer,
                                                              output_buffer);
    });
  }
}

}  // namespace

int main() {
  try {
    test_attention_block_success();
    test_attention_block_f16_success();
    test_attention_block_validation_errors();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA layer attention block test failed: " << error.what() << "\n";
    return 1;
  }
}
