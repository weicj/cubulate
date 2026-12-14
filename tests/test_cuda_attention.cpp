#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "cubulate/cuda/attention.hpp"
#include "cubulate/cuda/buffer.hpp"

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

float decode_fp16(std::uint16_t half) {
  const std::uint32_t sign = (static_cast<std::uint32_t>(half) & 0x8000U) << 16U;
  const std::uint32_t exponent = (half >> 10U) & 0x1FU;
  const std::uint32_t mantissa = half & 0x03FFU;
  std::uint32_t raw = sign;
  if (exponent == 0) {
    if (mantissa != 0) {
      float value = std::ldexp(static_cast<float>(mantissa), -24);
      return sign != 0 ? -value : value;
    }
  } else if (exponent == 0x1FU) {
    raw |= 0x7F800000U | (mantissa << 13U);
  } else {
    raw |= ((exponent + 112U) << 23U) | (mantissa << 13U);
  }
  float value = 0.0F;
  std::memcpy(&value, &raw, sizeof(value));
  return value;
}

std::vector<float> decode_fp16_values(const std::vector<std::uint8_t>& bytes) {
  std::vector<float> values(bytes.size() / 2U);
  for (std::size_t i = 0; i < values.size(); ++i) {
    const auto half = static_cast<std::uint16_t>(bytes[i * 2U]) |
                      (static_cast<std::uint16_t>(bytes[i * 2U + 1U]) << 8U);
    values[i] = decode_fp16(half);
  }
  return values;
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

std::vector<float> cpu_kcache_scores(const std::vector<float>& query,
                                     const std::vector<float>& key_cache, std::uint64_t head_size,
                                     std::uint64_t q_head_count, std::uint64_t kv_head_count,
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

struct CpuPerHeadInt8 {
  std::vector<std::int8_t> values;
  std::vector<float> scales;
};

CpuPerHeadInt8 cpu_quantize_per_head(const std::vector<float>& input, std::uint64_t head_count,
                                     std::uint64_t head_size) {
  CpuPerHeadInt8 result;
  result.values.resize(input.size());
  result.scales.resize(static_cast<std::size_t>(head_count));
  for (std::uint64_t head = 0; head < head_count; ++head) {
    const auto base = static_cast<std::size_t>(head * head_size);
    float max_abs = 0.0F;
    for (std::uint64_t index = 0; index < head_size; ++index) {
      max_abs = std::fmax(max_abs, std::fabs(input[base + static_cast<std::size_t>(index)]));
    }
    const auto quant_scale = max_abs == 0.0F ? 1.0F : max_abs / 127.0F;
    result.scales[static_cast<std::size_t>(head)] = quant_scale;
    for (std::uint64_t index = 0; index < head_size; ++index) {
      const auto scaled = input[base + static_cast<std::size_t>(index)] / quant_scale;
      const auto rounded = scaled >= 0.0F ? std::floor(scaled + 0.5F) : std::ceil(scaled - 0.5F);
      const auto clamped = std::fmin(127.0F, std::fmax(-127.0F, rounded));
      result.values[base + static_cast<std::size_t>(index)] = static_cast<std::int8_t>(clamped);
    }
  }
  return result;
}

std::vector<float> cpu_i8_kcache_scores(const CpuPerHeadInt8& query,
                                        const CpuPerHeadInt8& key_cache, std::uint64_t head_size,
                                        std::uint64_t q_head_count, std::uint64_t kv_head_count,
                                        std::uint64_t context_length, float attention_scale) {
  const auto q_per_kv = q_head_count / kv_head_count;
  std::vector<float> scores(static_cast<std::size_t>(q_head_count * context_length));
  for (std::uint64_t q_head = 0; q_head < q_head_count; ++q_head) {
    const auto kv_head = q_head / q_per_kv;
    for (std::uint64_t token = 0; token < context_length; ++token) {
      int sum = 0;
      const auto query_base = static_cast<std::size_t>(q_head * head_size);
      const auto key_head = token * kv_head_count + kv_head;
      const auto key_base = static_cast<std::size_t>(key_head * head_size);
      for (std::uint64_t index = 0; index < head_size; ++index) {
        sum += static_cast<int>(query.values[query_base + static_cast<std::size_t>(index)]) *
               static_cast<int>(key_cache.values[key_base + static_cast<std::size_t>(index)]);
      }
      scores[static_cast<std::size_t>(q_head * context_length + token)] =
          static_cast<float>(sum) * query.scales[static_cast<std::size_t>(q_head)] *
          key_cache.scales[static_cast<std::size_t>(key_head)] * attention_scale;
    }
  }
  return scores;
}

std::vector<float> cpu_i8_values(const std::vector<float>& weights,
                                 const CpuPerHeadInt8& value_cache, std::uint64_t head_size,
                                 std::uint64_t q_head_count, std::uint64_t kv_head_count,
                                 std::uint64_t context_length) {
  const auto q_per_kv = q_head_count / kv_head_count;
  std::vector<float> output(static_cast<std::size_t>(q_head_count * head_size));
  for (std::uint64_t q_head = 0; q_head < q_head_count; ++q_head) {
    const auto kv_head = q_head / q_per_kv;
    for (std::uint64_t index = 0; index < head_size; ++index) {
      float sum = 0.0F;
      for (std::uint64_t token = 0; token < context_length; ++token) {
        const auto cache_head = token * kv_head_count + kv_head;
        const auto cache_index = static_cast<std::size_t>(cache_head * head_size + index);
        sum += weights[static_cast<std::size_t>(q_head * context_length + token)] *
               static_cast<float>(value_cache.values[cache_index]) *
               value_cache.scales[static_cast<std::size_t>(cache_head)];
      }
      output[static_cast<std::size_t>(q_head * head_size + index)] = sum;
    }
  }
  return output;
}

std::vector<float> cpu_row_softmax(const std::vector<float>& scores, std::uint64_t row_count,
                                   std::uint64_t width) {
  std::vector<float> weights(scores.size());
  for (std::uint64_t row = 0; row < row_count; ++row) {
    const auto offset = static_cast<std::size_t>(row * width);
    float max_score = scores[offset];
    for (std::uint64_t column = 1; column < width; ++column) {
      max_score = std::fmax(max_score, scores[offset + static_cast<std::size_t>(column)]);
    }
    float sum = 0.0F;
    for (std::uint64_t column = 0; column < width; ++column) {
      const auto index = offset + static_cast<std::size_t>(column);
      weights[index] = std::exp(scores[index] - max_score);
      sum += weights[index];
    }
    for (std::uint64_t column = 0; column < width; ++column) {
      weights[offset + static_cast<std::size_t>(column)] /= sum;
    }
  }
  return weights;
}

float max_abs_error(const std::vector<float>& actual, const std::vector<float>& expected) {
  expect(actual.size() == expected.size(), "unexpected quality vector size");
  float result = 0.0F;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    result = std::fmax(result, std::fabs(actual[i] - expected[i]));
  }
  return result;
}

float mean_abs_error(const std::vector<float>& actual, const std::vector<float>& expected) {
  expect(actual.size() == expected.size(), "unexpected quality vector size");
  float sum = 0.0F;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    sum += std::fabs(actual[i] - expected[i]);
  }
  return sum / static_cast<float>(actual.size());
}

void expect_close(const std::vector<float>& actual, const std::vector<float>& expected,
                  const char* label) {
  expect(actual.size() == expected.size(), "unexpected output count");
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (std::fabs(actual[i] - expected[i]) > 0.00001F) {
      std::cerr << label << " mismatch at " << i << ": cpu=" << expected[i] << " cuda=" << actual[i]
                << "\n";
      throw std::runtime_error(label);
    }
  }
}

void test_scores_success() {
  constexpr std::uint64_t kHeadSize = 4;
  constexpr std::uint64_t kQHeads = 4;
  constexpr std::uint64_t kKvHeads = 2;
  constexpr float kScale = 0.5F;

  std::vector<float> query(static_cast<std::size_t>(kHeadSize * kQHeads));
  std::vector<float> key(static_cast<std::size_t>(kHeadSize * kKvHeads));
  for (std::size_t i = 0; i < query.size(); ++i) {
    query[i] = static_cast<float>((static_cast<int>(i % 9) - 4)) * 0.125F;
  }
  for (std::size_t i = 0; i < key.size(); ++i) {
    key[i] = static_cast<float>((static_cast<int>(i % 7) - 3)) * 0.25F;
  }
  const auto expected = cpu_scores(query, key, kHeadSize, kQHeads, kKvHeads, kScale);

  cubulate::cuda::DeviceBuffer query_buffer(query.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer key_buffer(key.size() * sizeof(float), 0);
  query_buffer.copy_from_host(query.data(), query.size() * sizeof(float));
  key_buffer.copy_from_host(key.data(), key.size() * sizeof(float));

  const auto result = cubulate::cuda::attention_scores_f32_device(query_buffer, key_buffer, kHeadSize,
                                                              kQHeads, kKvHeads, kScale);
  expect(result.device_index == 0, "unexpected scores device");
  expect(result.head_size == kHeadSize, "unexpected head size");
  expect(result.q_head_count == kQHeads, "unexpected q head count");
  expect(result.kv_head_count == kKvHeads, "unexpected kv head count");
  expect(result.score_count == kQHeads, "unexpected score count");
  expect(result.query_bytes == query.size() * sizeof(float), "unexpected query bytes");
  expect(result.key_bytes == key.size() * sizeof(float), "unexpected key bytes");
  expect(result.output_bytes == expected.size() * sizeof(float), "unexpected output bytes");
  expect(result.output != nullptr, "missing scores output");

  std::vector<float> actual(result.score_count);
  result.output->copy_to_host(actual.data(), result.output_bytes);
  expect_close(actual, expected, "CUDA attention scores");

  cubulate::cuda::DeviceBuffer output_buffer(expected.size() * sizeof(float), 0);
  const auto into = cubulate::cuda::attention_scores_f32_device_into(
      query_buffer, key_buffer, output_buffer, kHeadSize, kQHeads, kKvHeads, kScale);
  expect(into.output_bytes == expected.size() * sizeof(float), "unexpected into output bytes");
  std::vector<float> actual_into(into.score_count);
  output_buffer.copy_to_host(actual_into.data(), into.output_bytes);
  expect_close(actual_into, expected, "CUDA attention scores into");
}

void test_scores_validation() {
  std::vector<float> query(16, 1.0F);
  std::vector<float> key(8, 1.0F);
  cubulate::cuda::DeviceBuffer query_buffer(query.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer key_buffer(key.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer output_buffer(4 * sizeof(float), 0);
  query_buffer.copy_from_host(query.data(), query.size() * sizeof(float));
  key_buffer.copy_from_host(key.data(), key.size() * sizeof(float));

  expect_throws("zero head size", [&]() {
    (void)cubulate::cuda::attention_scores_f32_device_into(query_buffer, key_buffer, output_buffer, 0,
                                                       4, 2, 1.0F);
  });
  expect_throws("bad grouped query shape", [&]() {
    (void)cubulate::cuda::attention_scores_f32_device_into(query_buffer, key_buffer, output_buffer, 4,
                                                       3, 2, 1.0F);
  });
  expect_throws("bad scale", [&]() {
    (void)cubulate::cuda::attention_scores_f32_device_into(query_buffer, key_buffer, output_buffer, 4,
                                                       4, 2, 0.0F);
  });
  cubulate::cuda::DeviceBuffer small_output(sizeof(float), 0);
  expect_throws("small output", [&]() {
    (void)cubulate::cuda::attention_scores_f32_device_into(query_buffer, key_buffer, small_output, 4, 4,
                                                       2, 1.0F);
  });
}

void test_kcache_scores_success() {
  constexpr std::uint64_t kHeadSize = 4;
  constexpr std::uint64_t kQHeads = 4;
  constexpr std::uint64_t kKvHeads = 2;
  constexpr std::uint64_t kContext = 3;
  constexpr float kScale = 0.25F;

  std::vector<float> query(static_cast<std::size_t>(kHeadSize * kQHeads));
  std::vector<float> key_cache(static_cast<std::size_t>(kContext * kKvHeads * kHeadSize));
  for (std::size_t i = 0; i < query.size(); ++i) {
    query[i] = static_cast<float>((static_cast<int>(i % 9) - 4)) * 0.125F;
  }
  for (std::size_t i = 0; i < key_cache.size(); ++i) {
    key_cache[i] = static_cast<float>((static_cast<int>(i % 13) - 6)) * 0.2F;
  }
  const auto expected =
      cpu_kcache_scores(query, key_cache, kHeadSize, kQHeads, kKvHeads, kContext, kScale);

  cubulate::cuda::DeviceBuffer query_buffer(query.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer key_buffer(key_cache.size() * sizeof(float), 0);
  query_buffer.copy_from_host(query.data(), query.size() * sizeof(float));
  key_buffer.copy_from_host(key_cache.data(), key_cache.size() * sizeof(float));

  const auto result = cubulate::cuda::attention_kcache_scores_f32_device(
      query_buffer, key_buffer, kHeadSize, kQHeads, kKvHeads, kContext, kScale);
  expect(result.device_index == 0, "unexpected K-cache scores device");
  expect(result.head_size == kHeadSize, "unexpected K-cache head size");
  expect(result.q_head_count == kQHeads, "unexpected K-cache q head count");
  expect(result.kv_head_count == kKvHeads, "unexpected K-cache kv head count");
  expect(result.context_length == kContext, "unexpected K-cache context length");
  expect(result.score_count == expected.size(), "unexpected K-cache score count");
  expect(result.query_bytes == query.size() * sizeof(float), "unexpected K-cache query bytes");
  expect(result.key_cache_bytes == key_cache.size() * sizeof(float),
         "unexpected K-cache key bytes");
  expect(result.output_bytes == expected.size() * sizeof(float), "unexpected K-cache output bytes");
  expect(result.output != nullptr, "missing K-cache output");

  std::vector<float> actual(result.score_count);
  result.output->copy_to_host(actual.data(), result.output_bytes);
  expect_close(actual, expected, "CUDA attention K-cache scores");

  cubulate::cuda::DeviceBuffer output_buffer(expected.size() * sizeof(float), 0);
  const auto into = cubulate::cuda::attention_kcache_scores_f32_device_into(
      query_buffer, key_buffer, output_buffer, kHeadSize, kQHeads, kKvHeads, kContext, kScale);
  expect(into.output_bytes == expected.size() * sizeof(float),
         "unexpected K-cache into output bytes");
  std::vector<float> actual_into(into.score_count);
  output_buffer.copy_to_host(actual_into.data(), into.output_bytes);
  expect_close(actual_into, expected, "CUDA attention K-cache scores into");
}

void test_kcache_scores_f16_success() {
  constexpr std::uint64_t kHeadSize = 4;
  constexpr std::uint64_t kQHeads = 4;
  constexpr std::uint64_t kKvHeads = 2;
  constexpr std::uint64_t kContext = 3;
  constexpr float kScale = 0.25F;

  std::vector<float> query(static_cast<std::size_t>(kHeadSize * kQHeads));
  std::vector<float> key_cache(static_cast<std::size_t>(kContext * kKvHeads * kHeadSize));
  for (std::size_t i = 0; i < query.size(); ++i) {
    query[i] = static_cast<float>((static_cast<int>(i % 9) - 4)) * 0.125F;
  }
  for (std::size_t i = 0; i < key_cache.size(); ++i) {
    key_cache[i] = static_cast<float>((static_cast<int>(i % 13) - 6)) * 0.2F;
  }
  const auto expected =
      cpu_kcache_scores(query, key_cache, kHeadSize, kQHeads, kKvHeads, kContext, kScale);

  cubulate::cuda::DeviceBuffer query_buffer(query.size() * sizeof(float), 0);
  auto key_cache_f16 = encode_fp16_values(key_cache);
  cubulate::cuda::DeviceBuffer key_buffer(key_cache_f16.size(), 0);
  query_buffer.copy_from_host(query.data(), query.size() * sizeof(float));
  key_buffer.copy_from_host(key_cache_f16.data(), key_cache_f16.size());

  const auto result = cubulate::cuda::attention_kcache_scores_f32_device(
      query_buffer, key_buffer, kHeadSize, kQHeads, kKvHeads, kContext, kScale, 2);
  expect(result.key_cache_bytes_per_element == 2, "unexpected FP16 K-cache element bytes");
  expect(result.key_cache_bytes == key_cache_f16.size(), "unexpected FP16 K-cache byte size");

  std::vector<float> actual(result.score_count);
  result.output->copy_to_host(actual.data(), result.output_bytes);
  expect(actual.size() == expected.size(), "unexpected FP16 K-cache output size");
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (std::fabs(actual[i] - expected[i]) > 0.0015F) {
      throw std::runtime_error("CUDA attention FP16 K-cache scores");
    }
  }

  cubulate::cuda::DeviceBuffer output_buffer(expected.size() * sizeof(float), 0);
  const auto into = cubulate::cuda::attention_kcache_scores_f32_device_into(
      query_buffer, key_buffer, output_buffer, kHeadSize, kQHeads, kKvHeads, kContext, kScale, 2);
  expect(into.key_cache_bytes_per_element == 2, "unexpected FP16 K-cache into element bytes");
  std::vector<float> actual_into(into.score_count);
  output_buffer.copy_to_host(actual_into.data(), into.output_bytes);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (std::fabs(actual_into[i] - expected[i]) > 0.0015F) {
      throw std::runtime_error("CUDA attention FP16 K-cache scores into");
    }
  }
}

void test_kcache_scores_validation() {
  std::vector<float> query(16, 1.0F);
  std::vector<float> key_cache(24, 1.0F);
  cubulate::cuda::DeviceBuffer query_buffer(query.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer key_buffer(key_cache.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer output_buffer(12 * sizeof(float), 0);
  query_buffer.copy_from_host(query.data(), query.size() * sizeof(float));
  key_buffer.copy_from_host(key_cache.data(), key_cache.size() * sizeof(float));

  expect_throws("zero K-cache context", [&]() {
    (void)cubulate::cuda::attention_kcache_scores_f32_device_into(query_buffer, key_buffer,
                                                              output_buffer, 4, 4, 2, 0, 1.0F);
  });
  expect_throws("bad K-cache grouped query shape", [&]() {
    (void)cubulate::cuda::attention_kcache_scores_f32_device_into(query_buffer, key_buffer,
                                                              output_buffer, 4, 3, 2, 3, 1.0F);
  });
  expect_throws("bad K-cache scale", [&]() {
    (void)cubulate::cuda::attention_kcache_scores_f32_device_into(query_buffer, key_buffer,
                                                              output_buffer, 4, 4, 2, 3, 0.0F);
  });
  cubulate::cuda::DeviceBuffer small_key(sizeof(float), 0);
  expect_throws("small K-cache key", [&]() {
    (void)cubulate::cuda::attention_kcache_scores_f32_device_into(query_buffer, small_key,
                                                              output_buffer, 4, 4, 2, 3, 1.0F);
  });
  cubulate::cuda::DeviceBuffer small_output(sizeof(float), 0);
  expect_throws("small K-cache output", [&]() {
    (void)cubulate::cuda::attention_kcache_scores_f32_device_into(query_buffer, key_buffer,
                                                              small_output, 4, 4, 2, 3, 1.0F);
  });
}

void test_values_success() {
  constexpr std::uint64_t kHeadSize = 4;
  constexpr std::uint64_t kQHeads = 4;
  constexpr std::uint64_t kKvHeads = 2;
  constexpr std::uint64_t kContext = 3;

  std::vector<float> weights(static_cast<std::size_t>(kQHeads * kContext));
  std::vector<float> value_cache(static_cast<std::size_t>(kContext * kKvHeads * kHeadSize));
  for (std::size_t i = 0; i < weights.size(); ++i) {
    weights[i] = static_cast<float>((i % 5) + 1) * 0.1F;
  }
  for (std::size_t i = 0; i < value_cache.size(); ++i) {
    value_cache[i] = static_cast<float>((static_cast<int>(i % 11) - 5)) * 0.25F;
  }
  const auto expected = cpu_values(weights, value_cache, kHeadSize, kQHeads, kKvHeads, kContext);

  cubulate::cuda::DeviceBuffer weights_buffer(weights.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer value_buffer(value_cache.size() * sizeof(float), 0);
  weights_buffer.copy_from_host(weights.data(), weights.size() * sizeof(float));
  value_buffer.copy_from_host(value_cache.data(), value_cache.size() * sizeof(float));

  const auto result = cubulate::cuda::attention_values_f32_device(
      weights_buffer, value_buffer, kHeadSize, kQHeads, kKvHeads, kContext);
  expect(result.device_index == 0, "unexpected values device");
  expect(result.head_size == kHeadSize, "unexpected values head size");
  expect(result.q_head_count == kQHeads, "unexpected values q head count");
  expect(result.kv_head_count == kKvHeads, "unexpected values kv head count");
  expect(result.context_length == kContext, "unexpected values context length");
  expect(result.output_count == expected.size(), "unexpected values output count");
  expect(result.weights_bytes == weights.size() * sizeof(float), "unexpected weights bytes");
  expect(result.value_bytes == value_cache.size() * sizeof(float), "unexpected value bytes");
  expect(result.output_bytes == expected.size() * sizeof(float), "unexpected values output bytes");
  expect(result.output != nullptr, "missing values output");

  std::vector<float> actual(result.output_count);
  result.output->copy_to_host(actual.data(), result.output_bytes);
  expect_close(actual, expected, "CUDA attention values");

  cubulate::cuda::DeviceBuffer output_buffer(expected.size() * sizeof(float), 0);
  const auto into = cubulate::cuda::attention_values_f32_device_into(
      weights_buffer, value_buffer, output_buffer, kHeadSize, kQHeads, kKvHeads, kContext);
  expect(into.output_bytes == expected.size() * sizeof(float), "unexpected values into bytes");
  std::vector<float> actual_into(into.output_count);
  output_buffer.copy_to_host(actual_into.data(), into.output_bytes);
  expect_close(actual_into, expected, "CUDA attention values into");
}

void test_values_f16_success() {
  constexpr std::uint64_t kHeadSize = 4;
  constexpr std::uint64_t kQHeads = 4;
  constexpr std::uint64_t kKvHeads = 2;
  constexpr std::uint64_t kContext = 3;

  std::vector<float> weights(static_cast<std::size_t>(kQHeads * kContext));
  std::vector<float> value_cache(static_cast<std::size_t>(kContext * kKvHeads * kHeadSize));
  for (std::size_t i = 0; i < weights.size(); ++i) {
    weights[i] = static_cast<float>((i % 5) + 1) * 0.1F;
  }
  for (std::size_t i = 0; i < value_cache.size(); ++i) {
    value_cache[i] = static_cast<float>((static_cast<int>(i % 11) - 5)) * 0.25F;
  }
  const auto expected = cpu_values(weights, value_cache, kHeadSize, kQHeads, kKvHeads, kContext);

  cubulate::cuda::DeviceBuffer weights_buffer(weights.size() * sizeof(float), 0);
  auto value_cache_f16 = encode_fp16_values(value_cache);
  cubulate::cuda::DeviceBuffer value_buffer(value_cache_f16.size(), 0);
  weights_buffer.copy_from_host(weights.data(), weights.size() * sizeof(float));
  value_buffer.copy_from_host(value_cache_f16.data(), value_cache_f16.size());

  const auto result = cubulate::cuda::attention_values_f32_device(
      weights_buffer, value_buffer, kHeadSize, kQHeads, kKvHeads, kContext, 2);
  expect(result.value_cache_bytes_per_element == 2, "unexpected FP16 value element bytes");
  expect(result.value_bytes == value_cache_f16.size(), "unexpected FP16 value byte size");

  std::vector<float> actual(result.output_count);
  result.output->copy_to_host(actual.data(), result.output_bytes);
  expect(actual.size() == expected.size(), "unexpected FP16 values output size");
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (std::fabs(actual[i] - expected[i]) > 0.0015F) {
      throw std::runtime_error("CUDA attention FP16 values");
    }
  }

  cubulate::cuda::DeviceBuffer output_buffer(expected.size() * sizeof(float), 0);
  const auto into = cubulate::cuda::attention_values_f32_device_into(
      weights_buffer, value_buffer, output_buffer, kHeadSize, kQHeads, kKvHeads, kContext, 2);
  expect(into.value_cache_bytes_per_element == 2, "unexpected FP16 values into element bytes");
  std::vector<float> actual_into(into.output_count);
  output_buffer.copy_to_host(actual_into.data(), into.output_bytes);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (std::fabs(actual_into[i] - expected[i]) > 0.0015F) {
      throw std::runtime_error("CUDA attention FP16 values into");
    }
  }
}

void test_values_partial_head_block() {
  constexpr std::uint64_t kHeadSize = 129;
  constexpr std::uint64_t kQHeads = 4;
  constexpr std::uint64_t kKvHeads = 2;
  constexpr std::uint64_t kContext = 257;

  std::vector<float> weights(static_cast<std::size_t>(kQHeads * kContext));
  std::vector<float> value_cache(static_cast<std::size_t>(kContext * kKvHeads * kHeadSize));
  for (std::size_t i = 0; i < weights.size(); ++i) {
    weights[i] = static_cast<float>((static_cast<int>(i % 17) - 8)) * 0.015625F;
  }
  for (std::size_t i = 0; i < value_cache.size(); ++i) {
    value_cache[i] = static_cast<float>((static_cast<int>(i % 29) - 14)) * 0.03125F;
  }
  const auto expected_f32 =
      cpu_values(weights, value_cache, kHeadSize, kQHeads, kKvHeads, kContext);
  const auto expected_i8 =
      cpu_i8_values(weights, cpu_quantize_per_head(value_cache, kContext * kKvHeads, kHeadSize),
                    kHeadSize, kQHeads, kKvHeads, kContext);

  cubulate::cuda::DeviceBuffer weights_buffer(weights.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer value_input_buffer(value_cache.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer value_quant_buffer(value_cache.size(), 0);
  cubulate::cuda::DeviceBuffer value_scales_buffer(kContext * kKvHeads * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer f32_output_buffer(expected_f32.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer i8_output_buffer(expected_i8.size() * sizeof(float), 0);
  weights_buffer.copy_from_host(weights.data(), weights.size() * sizeof(float));
  value_input_buffer.copy_from_host(value_cache.data(), value_cache.size() * sizeof(float));

  const auto f32_result = cubulate::cuda::attention_values_f32_device_into(
      weights_buffer, value_input_buffer, f32_output_buffer, kHeadSize, kQHeads, kKvHeads, kContext);
  std::vector<float> actual_f32(expected_f32.size());
  f32_output_buffer.copy_to_host(actual_f32.data(), f32_result.output_bytes);
  expect_close(actual_f32, expected_f32, "CUDA attention partial F32 values");

  (void)cubulate::cuda::quantize_f32_to_int8_per_head_device_into(
      value_input_buffer, value_quant_buffer, value_scales_buffer, kContext * kKvHeads, kHeadSize);
  const auto i8_result = cubulate::cuda::attention_values_int8_device_into(
      weights_buffer, value_quant_buffer, value_scales_buffer, i8_output_buffer, kHeadSize, kQHeads,
      kKvHeads, kContext);
  expect(i8_result.int8_value_cache_path, "expected partial INT8 value-cache path");
  std::vector<float> actual_i8(expected_i8.size());
  i8_output_buffer.copy_to_host(actual_i8.data(), i8_result.output_bytes);
  expect_close(actual_i8, expected_i8, "CUDA attention partial INT8 values");
}

void test_int8_kcache_score_and_values_success() {
  constexpr std::uint64_t kHeadSize = 16;
  constexpr std::uint64_t kQHeads = 4;
  constexpr std::uint64_t kKvHeads = 2;
  constexpr std::uint64_t kContext = 3;
  constexpr float kAttentionScale = 0.25F;

  std::vector<float> query(static_cast<std::size_t>(kQHeads * kHeadSize));
  std::vector<float> key_cache(static_cast<std::size_t>(kContext * kKvHeads * kHeadSize));
  std::vector<float> value_cache(static_cast<std::size_t>(kContext * kKvHeads * kHeadSize));
  std::vector<float> weights(static_cast<std::size_t>(kQHeads * kContext));
  for (std::size_t i = 0; i < query.size(); ++i) {
    query[i] = static_cast<float>((static_cast<int>(i % 29) - 14)) * 0.0625F;
  }
  for (std::size_t i = 0; i < key_cache.size(); ++i) {
    key_cache[i] = static_cast<float>((static_cast<int>(i % 23) - 11)) * 0.09375F;
    value_cache[i] = static_cast<float>((static_cast<int>(i % 19) - 9)) * 0.125F;
  }
  for (std::size_t i = 0; i < weights.size(); ++i) {
    weights[i] = static_cast<float>((i % 5) + 1) * 0.1F;
  }

  const auto expected_query = cpu_quantize_per_head(query, kQHeads, kHeadSize);
  const auto expected_key = cpu_quantize_per_head(key_cache, kContext * kKvHeads, kHeadSize);
  const auto expected_value = cpu_quantize_per_head(value_cache, kContext * kKvHeads, kHeadSize);
  const auto expected_scores = cpu_i8_kcache_scores(expected_query, expected_key, kHeadSize,
                                                    kQHeads, kKvHeads, kContext, kAttentionScale);
  const auto expected_values =
      cpu_i8_values(weights, expected_value, kHeadSize, kQHeads, kKvHeads, kContext);

  cubulate::cuda::DeviceBuffer query_buffer(query.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer key_input_buffer(key_cache.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer value_input_buffer(value_cache.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer key_quant_buffer(key_cache.size(), 0);
  cubulate::cuda::DeviceBuffer value_quant_buffer(value_cache.size(), 0);
  cubulate::cuda::DeviceBuffer key_scales_buffer(kContext * kKvHeads * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer value_scales_buffer(kContext * kKvHeads * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer query_quant_buffer(query.size(), 0);
  cubulate::cuda::DeviceBuffer query_scales_buffer(kQHeads * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer scores_buffer(expected_scores.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer values_buffer(expected_values.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer weights_buffer(weights.size() * sizeof(float), 0);
  query_buffer.copy_from_host(query.data(), query.size() * sizeof(float));
  key_input_buffer.copy_from_host(key_cache.data(), key_cache.size() * sizeof(float));
  value_input_buffer.copy_from_host(value_cache.data(), value_cache.size() * sizeof(float));
  weights_buffer.copy_from_host(weights.data(), weights.size() * sizeof(float));

  const auto key_quant = cubulate::cuda::quantize_f32_to_int8_per_head_device_into(
      key_input_buffer, key_quant_buffer, key_scales_buffer, kContext * kKvHeads, kHeadSize);
  const auto value_quant = cubulate::cuda::quantize_f32_to_int8_per_head_device_into(
      value_input_buffer, value_quant_buffer, value_scales_buffer, kContext * kKvHeads, kHeadSize);
  expect(key_quant.output_bytes == key_cache.size(), "unexpected INT8 K-cache bytes");
  expect(key_quant.scale_bytes == kContext * kKvHeads * sizeof(float),
         "unexpected INT8 K-cache scale bytes");
  expect(value_quant.output_bytes == value_cache.size(), "unexpected INT8 V-cache bytes");

  std::vector<std::int8_t> actual_key(key_cache.size());
  std::vector<float> actual_key_scales(expected_key.scales.size());
  key_quant_buffer.copy_to_host(actual_key.data(), actual_key.size());
  key_scales_buffer.copy_to_host(actual_key_scales.data(),
                                 actual_key_scales.size() * sizeof(float));
  expect(actual_key == expected_key.values, "unexpected per-head INT8 K-cache values");
  expect_close(actual_key_scales, expected_key.scales, "unexpected per-head INT8 K-cache scales");

  const auto scores = cubulate::cuda::attention_kcache_scores_int8_device_into(
      query_buffer, key_quant_buffer, key_scales_buffer, query_quant_buffer, query_scales_buffer,
      scores_buffer, kHeadSize, kQHeads, kKvHeads, kContext, kAttentionScale);
  expect(scores.int8_score_path, "expected INT8 K-cache score path");
  expect(!scores.int8_score_tiled_path, "short context should use legacy INT8 score path");
  expect(scores.int8_score_tokens_per_block == 1,
         "short context should use one INT8 score token per block");
  expect(scores.query_quant_bytes == query.size(), "unexpected INT8 query bytes");
  expect(scores.key_scale_bytes == kContext * kKvHeads * sizeof(float),
         "unexpected INT8 key scale bytes");
  std::vector<float> actual_scores(expected_scores.size());
  scores_buffer.copy_to_host(actual_scores.data(), scores.output_bytes);
  expect_close(actual_scores, expected_scores, "CUDA INT8 attention K-cache scores");

  const auto values = cubulate::cuda::attention_values_int8_device_into(
      weights_buffer, value_quant_buffer, value_scales_buffer, values_buffer, kHeadSize, kQHeads,
      kKvHeads, kContext);
  expect(values.int8_value_cache_path, "expected INT8 value-cache path");
  expect(values.value_scale_bytes == kContext * kKvHeads * sizeof(float),
         "unexpected INT8 value scale bytes");
  std::vector<float> actual_values(expected_values.size());
  values_buffer.copy_to_host(actual_values.data(), values.output_bytes);
  expect_close(actual_values, expected_values, "CUDA INT8 attention values");
}

void test_int8_visible_context_graph_primitives() {
  constexpr std::uint64_t kHeadSize = 16;
  constexpr std::uint64_t kQHeads = 4;
  constexpr std::uint64_t kKvHeads = 2;
  constexpr std::uint64_t kContextCapacity = 8;
  constexpr std::uint64_t kVisibleContext = 5;
  constexpr float kAttentionScale = 0.25F;

  std::vector<float> query(static_cast<std::size_t>(kQHeads * kHeadSize));
  std::vector<float> key_cache(
      static_cast<std::size_t>(kContextCapacity * kKvHeads * kHeadSize));
  std::vector<float> value_cache(
      static_cast<std::size_t>(kContextCapacity * kKvHeads * kHeadSize));
  for (std::size_t index = 0; index < query.size(); ++index) {
    query[index] = static_cast<float>((static_cast<int>(index % 17) - 8)) * 0.0625F;
  }
  for (std::size_t index = 0; index < key_cache.size(); ++index) {
    key_cache[index] = static_cast<float>((static_cast<int>(index % 23) - 11)) * 0.09375F;
    value_cache[index] = static_cast<float>((static_cast<int>(index % 19) - 9)) * 0.125F;
  }

  const auto expected_query = cpu_quantize_per_head(query, kQHeads, kHeadSize);
  const auto expected_key =
      cpu_quantize_per_head(key_cache, kContextCapacity * kKvHeads, kHeadSize);
  const auto expected_value =
      cpu_quantize_per_head(value_cache, kContextCapacity * kKvHeads, kHeadSize);
  const auto expected_active_scores = cpu_i8_kcache_scores(
      expected_query, expected_key, kHeadSize, kQHeads, kKvHeads, kVisibleContext,
      kAttentionScale);

  std::vector<float> weights(static_cast<std::size_t>(kQHeads * kContextCapacity), 0.0F);
  std::vector<float> active_weights(static_cast<std::size_t>(kQHeads * kVisibleContext));
  for (std::uint64_t head = 0; head < kQHeads; ++head) {
    for (std::uint64_t token = 0; token < kVisibleContext; ++token) {
      const auto weight = static_cast<float>((head + token) % 5U + 1U) * 0.05F;
      weights[static_cast<std::size_t>(head * kContextCapacity + token)] = weight;
      active_weights[static_cast<std::size_t>(head * kVisibleContext + token)] = weight;
    }
  }
  const auto expected_context = cpu_i8_values(
      active_weights, expected_value, kHeadSize, kQHeads, kKvHeads, kVisibleContext);

  cubulate::cuda::DeviceBuffer query_buffer(query.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer key_input_buffer(key_cache.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer value_input_buffer(value_cache.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer key_quant_buffer(key_cache.size(), 0);
  cubulate::cuda::DeviceBuffer value_quant_buffer(value_cache.size(), 0);
  cubulate::cuda::DeviceBuffer key_scales_buffer(
      kContextCapacity * kKvHeads * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer value_scales_buffer(
      kContextCapacity * kKvHeads * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer query_quant_buffer(query.size(), 0);
  cubulate::cuda::DeviceBuffer query_scales_buffer(kQHeads * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer visible_context_buffer(sizeof(std::uint64_t), 0);
  cubulate::cuda::DeviceBuffer scores_buffer(
      kQHeads * kContextCapacity * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer weights_buffer(weights.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer context_buffer(expected_context.size() * sizeof(float), 0);
  query_buffer.copy_from_host(query.data(), query.size() * sizeof(float));
  key_input_buffer.copy_from_host(key_cache.data(), key_cache.size() * sizeof(float));
  value_input_buffer.copy_from_host(value_cache.data(), value_cache.size() * sizeof(float));
  weights_buffer.copy_from_host(weights.data(), weights.size() * sizeof(float));
  visible_context_buffer.copy_from_host(&kVisibleContext, sizeof(kVisibleContext));

  (void)cubulate::cuda::quantize_f32_to_int8_per_head_device_into(
      key_input_buffer, key_quant_buffer, key_scales_buffer,
      kContextCapacity * kKvHeads, kHeadSize);
  (void)cubulate::cuda::quantize_f32_to_int8_per_head_device_into(
      value_input_buffer, value_quant_buffer, value_scales_buffer,
      kContextCapacity * kKvHeads, kHeadSize);
  const auto scores = cubulate::cuda::attention_kcache_scores_int8_visible_context_device_into(
      query_buffer, key_quant_buffer, key_scales_buffer, query_quant_buffer,
      query_scales_buffer, visible_context_buffer, scores_buffer, kHeadSize, kQHeads,
      kKvHeads, kContextCapacity, kAttentionScale);
  expect(scores.context_length == kContextCapacity,
         "unexpected visible INT8 score context capacity");
  expect(scores.int8_score_path, "expected visible INT8 score path");

  std::vector<float> actual_scores(static_cast<std::size_t>(kQHeads * kContextCapacity));
  scores_buffer.copy_to_host(actual_scores.data(), scores.output_bytes);
  for (std::uint64_t head = 0; head < kQHeads; ++head) {
    for (std::uint64_t token = 0; token < kVisibleContext; ++token) {
      const auto actual_index = static_cast<std::size_t>(head * kContextCapacity + token);
      const auto expected_index = static_cast<std::size_t>(head * kVisibleContext + token);
      expect(std::fabs(actual_scores[actual_index] - expected_active_scores[expected_index]) <=
                 0.00001F,
             "visible INT8 score mismatch");
    }
    for (std::uint64_t token = kVisibleContext; token < kContextCapacity; ++token) {
      const auto score = actual_scores[static_cast<std::size_t>(head * kContextCapacity + token)];
      expect(std::isinf(score) && score < 0.0F,
             "inactive visible INT8 score must be negative infinity");
    }
  }

  const auto values = cubulate::cuda::attention_values_int8_visible_context_device_into(
      weights_buffer, value_quant_buffer, value_scales_buffer, visible_context_buffer,
      context_buffer, kHeadSize, kQHeads, kKvHeads, kContextCapacity);
  expect(values.context_length == kContextCapacity,
         "unexpected visible INT8 values context capacity");
  std::vector<float> actual_context(expected_context.size());
  context_buffer.copy_to_host(actual_context.data(), values.output_bytes);
  expect_close(actual_context, expected_context, "visible INT8 attention values");

  std::vector<float> key_token(static_cast<std::size_t>(kKvHeads * kHeadSize));
  std::vector<float> value_token(static_cast<std::size_t>(kKvHeads * kHeadSize));
  for (std::size_t index = 0; index < key_token.size(); ++index) {
    key_token[index] = static_cast<float>((static_cast<int>(index % 13) - 6)) * 0.15625F;
    value_token[index] = static_cast<float>((static_cast<int>(index % 11) - 5)) * 0.1875F;
  }
  const auto expected_key_token = cpu_quantize_per_head(key_token, kKvHeads, kHeadSize);
  const auto expected_value_token = cpu_quantize_per_head(value_token, kKvHeads, kHeadSize);
  cubulate::cuda::DeviceBuffer key_token_buffer(key_token.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer value_token_buffer(value_token.size() * sizeof(float), 0);
  key_token_buffer.copy_from_host(key_token.data(), key_token.size() * sizeof(float));
  value_token_buffer.copy_from_host(value_token.data(), value_token.size() * sizeof(float));
  const auto write = cubulate::cuda::write_f32_to_int8_kv_cache_device_index_into(
      key_token_buffer, value_token_buffer, visible_context_buffer, key_quant_buffer,
      value_quant_buffer, key_scales_buffer, value_scales_buffer, kKvHeads, kHeadSize,
      kContextCapacity);
  expect(write.context_capacity == kContextCapacity,
         "unexpected device-index INT8 KV write capacity");

  std::vector<std::int8_t> actual_key_cache(key_cache.size());
  std::vector<std::int8_t> actual_value_cache(value_cache.size());
  std::vector<float> actual_key_scales(kContextCapacity * kKvHeads);
  std::vector<float> actual_value_scales(kContextCapacity * kKvHeads);
  key_quant_buffer.copy_to_host(actual_key_cache.data(), actual_key_cache.size());
  value_quant_buffer.copy_to_host(actual_value_cache.data(), actual_value_cache.size());
  key_scales_buffer.copy_to_host(actual_key_scales.data(),
                                 actual_key_scales.size() * sizeof(float));
  value_scales_buffer.copy_to_host(actual_value_scales.data(),
                                   actual_value_scales.size() * sizeof(float));
  const auto token_offset =
      static_cast<std::size_t>((kVisibleContext - 1U) * kKvHeads * kHeadSize);
  const auto scale_offset = static_cast<std::size_t>((kVisibleContext - 1U) * kKvHeads);
  for (std::size_t index = 0; index < key_token.size(); ++index) {
    expect(actual_key_cache[token_offset + index] == expected_key_token.values[index],
           "device-index INT8 KV key write mismatch");
    expect(actual_value_cache[token_offset + index] == expected_value_token.values[index],
           "device-index INT8 KV value write mismatch");
  }
  for (std::size_t head = 0; head < kKvHeads; ++head) {
    expect(std::fabs(actual_key_scales[scale_offset + head] - expected_key_token.scales[head]) <=
               0.00001F,
           "device-index INT8 KV key scale mismatch");
    expect(std::fabs(actual_value_scales[scale_offset + head] -
                     expected_value_token.scales[head]) <= 0.00001F,
           "device-index INT8 KV value scale mismatch");
  }
}

void test_int8_kcache_quality_against_f32_attention() {
  constexpr std::uint64_t kHeadSize = 64;
  constexpr std::uint64_t kQHeads = 8;
  constexpr std::uint64_t kKvHeads = 2;
  constexpr std::uint64_t kContext = 17;
  constexpr float kAttentionScale = 0.125F;

  std::vector<float> query(static_cast<std::size_t>(kQHeads * kHeadSize));
  std::vector<float> key_cache(static_cast<std::size_t>(kContext * kKvHeads * kHeadSize));
  std::vector<float> value_cache(static_cast<std::size_t>(kContext * kKvHeads * kHeadSize));
  for (std::size_t i = 0; i < query.size(); ++i) {
    const auto x = static_cast<float>(i);
    query[i] = 0.73F * std::sin(0.097F * x) + 0.21F * std::cos(0.031F * x);
  }
  for (std::size_t i = 0; i < key_cache.size(); ++i) {
    const auto x = static_cast<float>(i);
    key_cache[i] = 0.67F * std::sin(0.071F * x + 0.17F) - 0.19F * std::cos(0.023F * x);
    value_cache[i] = 0.59F * std::cos(0.053F * x - 0.11F) + 0.27F * std::sin(0.019F * x);
  }

  const auto f32_scores = cpu_kcache_scores(query, key_cache, kHeadSize, kQHeads, kKvHeads,
                                             kContext, kAttentionScale);
  const auto f32_weights = cpu_row_softmax(f32_scores, kQHeads, kContext);
  const auto f32_context =
      cpu_values(f32_weights, value_cache, kHeadSize, kQHeads, kKvHeads, kContext);
  const auto quantized_key = cpu_quantize_per_head(key_cache, kContext * kKvHeads, kHeadSize);
  const auto quantized_value = cpu_quantize_per_head(value_cache, kContext * kKvHeads, kHeadSize);
  const auto quantized_query = cpu_quantize_per_head(query, kQHeads, kHeadSize);
  const auto int8_scores = cpu_i8_kcache_scores(quantized_query, quantized_key, kHeadSize, kQHeads,
                                                 kKvHeads, kContext, kAttentionScale);
  const auto int8_weights = cpu_row_softmax(int8_scores, kQHeads, kContext);
  const auto int8_context =
      cpu_i8_values(int8_weights, quantized_value, kHeadSize, kQHeads, kKvHeads, kContext);

  cubulate::cuda::DeviceBuffer query_buffer(query.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer key_input_buffer(key_cache.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer value_input_buffer(value_cache.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer key_quant_buffer(key_cache.size(), 0);
  cubulate::cuda::DeviceBuffer value_quant_buffer(value_cache.size(), 0);
  cubulate::cuda::DeviceBuffer key_scales_buffer(kContext * kKvHeads * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer value_scales_buffer(kContext * kKvHeads * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer query_quant_buffer(query.size(), 0);
  cubulate::cuda::DeviceBuffer query_scales_buffer(kQHeads * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer scores_buffer(int8_scores.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer weights_buffer(int8_weights.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer context_buffer(int8_context.size() * sizeof(float), 0);
  query_buffer.copy_from_host(query.data(), query.size() * sizeof(float));
  key_input_buffer.copy_from_host(key_cache.data(), key_cache.size() * sizeof(float));
  value_input_buffer.copy_from_host(value_cache.data(), value_cache.size() * sizeof(float));
  weights_buffer.copy_from_host(int8_weights.data(), int8_weights.size() * sizeof(float));

  (void)cubulate::cuda::quantize_f32_to_int8_per_head_device_into(
      key_input_buffer, key_quant_buffer, key_scales_buffer, kContext * kKvHeads, kHeadSize);
  (void)cubulate::cuda::quantize_f32_to_int8_per_head_device_into(
      value_input_buffer, value_quant_buffer, value_scales_buffer, kContext * kKvHeads, kHeadSize);
  const auto score_result = cubulate::cuda::attention_kcache_scores_int8_device_into(
      query_buffer, key_quant_buffer, key_scales_buffer, query_quant_buffer, query_scales_buffer,
      scores_buffer, kHeadSize, kQHeads, kKvHeads, kContext, kAttentionScale);
  const auto value_result = cubulate::cuda::attention_values_int8_device_into(
      weights_buffer, value_quant_buffer, value_scales_buffer, context_buffer, kHeadSize, kQHeads,
      kKvHeads, kContext);
  expect(score_result.int8_score_path, "expected INT8 quality score path");
  expect(score_result.int8_score_tiled_path, "expected tiled INT8 score path for long context");
  expect(score_result.int8_score_tokens_per_block == 4,
         "expected four INT8 score tokens per tiled block");
  expect(value_result.int8_value_cache_path, "expected INT8 quality value path");

  std::vector<float> actual_scores(int8_scores.size());
  std::vector<float> actual_context(int8_context.size());
  scores_buffer.copy_to_host(actual_scores.data(), score_result.output_bytes);
  context_buffer.copy_to_host(actual_context.data(), value_result.output_bytes);
  expect_close(actual_scores, int8_scores, "CUDA INT8 attention quality scores");
  expect_close(actual_context, int8_context, "CUDA INT8 attention quality context");

  expect(max_abs_error(actual_scores, f32_scores) <= 0.04F,
         "INT8 attention score quality gate exceeded");
  expect(max_abs_error(int8_weights, f32_weights) <= 0.006F,
         "INT8 attention softmax quality gate exceeded");
  expect(max_abs_error(actual_context, f32_context) <= 0.03F,
         "INT8 attention context quality gate exceeded");
  expect(mean_abs_error(actual_context, f32_context) <= 0.006F,
         "INT8 attention context mean quality gate exceeded");
}

void test_int8_softmax_values_fused_context() {
  struct Geometry {
    std::uint64_t head_size;
    std::uint64_t context_length;
  };
  constexpr Geometry kGeometries[] = {{64, 17}, {128, 257}, {256, 1025}};
  constexpr std::uint64_t kQHeads = 4;
  constexpr std::uint64_t kKvHeads = 2;

  for (const auto geometry : kGeometries) {
    const auto score_count = static_cast<std::size_t>(kQHeads * geometry.context_length);
    const auto value_count = static_cast<std::size_t>(geometry.context_length * kKvHeads *
                                                      geometry.head_size);
    std::vector<float> scores(score_count);
    std::vector<float> values(value_count);
    for (std::size_t index = 0; index < scores.size(); ++index) {
      const auto x = static_cast<float>(index);
      scores[index] = 0.59F * std::sin(0.037F * x) - 0.31F * std::cos(0.011F * x);
    }
    for (std::size_t index = 0; index < values.size(); ++index) {
      const auto x = static_cast<float>(index);
      values[index] = 0.71F * std::cos(0.019F * x) + 0.13F * std::sin(0.047F * x);
    }

    const auto zero_token = geometry.context_length / 2U;
    const auto zero_head_base = static_cast<std::size_t>(
        (zero_token * kKvHeads) * geometry.head_size);
    std::fill(values.begin() + static_cast<std::ptrdiff_t>(zero_head_base),
              values.begin() + static_cast<std::ptrdiff_t>(zero_head_base + geometry.head_size),
              0.0F);

    const auto expected_values =
        cpu_quantize_per_head(values, geometry.context_length * kKvHeads, geometry.head_size);
    const auto expected_weights =
        cpu_row_softmax(scores, kQHeads, geometry.context_length);
    const auto expected_context = cpu_i8_values(expected_weights, expected_values,
                                                geometry.head_size, kQHeads, kKvHeads,
                                                geometry.context_length);

    cubulate::cuda::DeviceBuffer scores_buffer(scores.size() * sizeof(float), 0);
    cubulate::cuda::DeviceBuffer values_input_buffer(values.size() * sizeof(float), 0);
    cubulate::cuda::DeviceBuffer values_quant_buffer(values.size(), 0);
    cubulate::cuda::DeviceBuffer value_scales_buffer(
        geometry.context_length * kKvHeads * sizeof(float), 0);
    cubulate::cuda::DeviceBuffer context_buffer(expected_context.size() * sizeof(float), 0);
    scores_buffer.copy_from_host(scores.data(), scores.size() * sizeof(float));
    values_input_buffer.copy_from_host(values.data(), values.size() * sizeof(float));
    (void)cubulate::cuda::quantize_f32_to_int8_per_head_device_into(
        values_input_buffer, values_quant_buffer, value_scales_buffer,
        geometry.context_length * kKvHeads, geometry.head_size);

    const auto fused = cubulate::cuda::attention_softmax_values_int8_fused_device_into(
        scores_buffer, values_quant_buffer, value_scales_buffer, context_buffer, geometry.head_size,
        kQHeads, kKvHeads, geometry.context_length);
    expect(fused.fused_softmax_values_path, "expected fused INT8 softmax-values path");
    expect(fused.score_bytes == scores.size() * sizeof(float),
           "unexpected fused INT8 score bytes");
    expect(fused.output_bytes == expected_context.size() * sizeof(float),
           "unexpected fused INT8 context bytes");

    std::vector<float> actual_context(expected_context.size());
    context_buffer.copy_to_host(actual_context.data(), fused.output_bytes);
    expect_close(actual_context, expected_context, "CUDA fused INT8 attention context");

    std::vector<float> actual_scales(expected_values.scales.size());
    value_scales_buffer.copy_to_host(actual_scales.data(),
                                     actual_scales.size() * sizeof(float));
    const auto zero_scale_index = static_cast<std::size_t>(zero_token * kKvHeads);
    expect(actual_scales[zero_scale_index] == 1.0F,
           "zero INT8 value row must retain the stable unit scale");
  }

  expect(cubulate::cuda::attention_int8_softmax_values_fused_supported(256, 4, 2, 4096),
         "maximum fused INT8 attention geometry should be supported");
  expect(!cubulate::cuda::attention_int8_softmax_values_fused_supported(257, 4, 2, 17),
         "oversized fused INT8 attention head should require fallback");
  expect(!cubulate::cuda::attention_int8_softmax_values_fused_supported(256, 4, 2, 4097),
         "oversized fused INT8 attention context should require fallback");
  expect(!cubulate::cuda::attention_int8_softmax_values_fused_supported(64, 3, 2, 17),
         "invalid GQA fused INT8 attention geometry should require fallback");
}

void test_values_validation() {
  std::vector<float> weights(12, 0.25F);
  std::vector<float> value_cache(24, 1.0F);
  cubulate::cuda::DeviceBuffer weights_buffer(weights.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer value_buffer(value_cache.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer output_buffer(16 * sizeof(float), 0);
  weights_buffer.copy_from_host(weights.data(), weights.size() * sizeof(float));
  value_buffer.copy_from_host(value_cache.data(), value_cache.size() * sizeof(float));

  expect_throws("zero context", [&]() {
    (void)cubulate::cuda::attention_values_f32_device_into(weights_buffer, value_buffer, output_buffer,
                                                       4, 4, 2, 0);
  });
  expect_throws("bad grouped query shape", [&]() {
    (void)cubulate::cuda::attention_values_f32_device_into(weights_buffer, value_buffer, output_buffer,
                                                       4, 3, 2, 3);
  });
  cubulate::cuda::DeviceBuffer small_weights(sizeof(float), 0);
  expect_throws("small weights", [&]() {
    (void)cubulate::cuda::attention_values_f32_device_into(small_weights, value_buffer, output_buffer,
                                                       4, 4, 2, 3);
  });
  cubulate::cuda::DeviceBuffer small_value(sizeof(float), 0);
  expect_throws("small value", [&]() {
    (void)cubulate::cuda::attention_values_f32_device_into(weights_buffer, small_value, output_buffer,
                                                       4, 4, 2, 3);
  });
  cubulate::cuda::DeviceBuffer small_output(sizeof(float), 0);
  expect_throws("small output", [&]() {
    (void)cubulate::cuda::attention_values_f32_device_into(weights_buffer, value_buffer, small_output,
                                                       4, 4, 2, 3);
  });
}

void test_causal_batched_attention() {
  constexpr std::uint64_t batch = 3, head_size = 4, q_heads = 4, kv_heads = 2;
  const std::size_t q_count = batch * q_heads * head_size;
  const std::size_t kv_count = batch * kv_heads * head_size;
  std::vector<float> q(q_count), k(kv_count), v(kv_count), expected(q_count);
  for (std::size_t i = 0; i < q.size(); ++i) q[i] = (int(i % 11) - 5) * 0.1F;
  for (std::size_t i = 0; i < k.size(); ++i) k[i] = (int(i % 7) - 3) * 0.08F;
  for (std::size_t i = 0; i < v.size(); ++i) v[i] = (int(i % 13) - 6) * 0.06F;
  const float scale = 0.5F;
  const auto q_per_kv = q_heads / kv_heads;
  for (std::uint64_t t = 0; t < batch; ++t) {
    for (std::uint64_t h = 0; h < q_heads; ++h) {
      const auto kvh = h / q_per_kv;
      std::vector<float> scores(t + 1);
      for (std::uint64_t u = 0; u <= t; ++u) {
        float dot = 0.0F;
        for (std::uint64_t d = 0; d < head_size; ++d)
          dot += q[(t * q_heads + h) * head_size + d] * k[(u * kv_heads + kvh) * head_size + d];
        scores[u] = dot * scale;
      }
      float mx = *std::max_element(scores.begin(), scores.end()), denom = 0.0F;
      for (auto& x : scores) { x = std::exp(x - mx); denom += x; }
      for (auto& x : scores) x /= denom;
      for (std::uint64_t d = 0; d < head_size; ++d) {
        float out = 0.0F;
        for (std::uint64_t u = 0; u <= t; ++u) out += scores[u] * v[(u * kv_heads + kvh) * head_size + d];
        expected[(t * q_heads + h) * head_size + d] = out;
      }
    }
  }
  cubulate::cuda::DeviceBuffer qb(q.size()*sizeof(float),0), kb(k.size()*sizeof(float),0), vb(v.size()*sizeof(float),0), ob(expected.size()*sizeof(float),0);
  qb.copy_from_host(q.data(), qb.size_bytes()); kb.copy_from_host(k.data(), kb.size_bytes()); vb.copy_from_host(v.data(), vb.size_bytes());
  const auto result = cubulate::cuda::attention_causal_f32_batched_device_into(qb, kb, vb, ob, batch, head_size, q_heads, kv_heads, scale);
  expect(result.output_bytes == ob.size_bytes(), "unexpected causal batched output bytes");
  std::vector<float> actual(expected.size()); ob.copy_to_host(actual.data(), ob.size_bytes());
  expect_close(actual, expected, "CUDA causal batched attention");

  // The session path writes K/V to FP16 before attention. Verify the batched
  // variant reads that same representation rather than the pre-conversion F32
  // projections.
  cubulate::cuda::DeviceBuffer key_cache(k.size() * sizeof(std::uint16_t), 0);
  cubulate::cuda::DeviceBuffer value_cache(v.size() * sizeof(std::uint16_t), 0);
  const auto k_half = encode_fp16_values(k);
  const auto v_half = encode_fp16_values(v);
  const auto k_f16 = decode_fp16_values(k_half);
  const auto v_f16 = decode_fp16_values(v_half);
  key_cache.copy_from_host(k_half.data(), k_half.size());
  value_cache.copy_from_host(v_half.data(), v_half.size());
  cubulate::cuda::DeviceBuffer f16_output(expected.size() * sizeof(float), 0);
  const auto f16_result = cubulate::cuda::attention_causal_f32_f16kv_batched_device_into(
      qb, key_cache, value_cache, f16_output, batch, head_size, q_heads, kv_heads, batch, scale);
  expect(f16_result.output_bytes == f16_output.size_bytes(),
         "unexpected causal F16-KV batched output bytes");
  std::vector<float> f16_actual(expected.size());
  f16_output.copy_to_host(f16_actual.data(), f16_output.size_bytes());
  std::vector<float> expected_f16(expected.size());
  for (std::uint64_t t = 0; t < batch; ++t) {
    for (std::uint64_t h = 0; h < q_heads; ++h) {
      const auto kvh = h / q_per_kv;
      std::vector<float> scores(t + 1);
      for (std::uint64_t u = 0; u <= t; ++u) {
        float dot = 0.0F;
        for (std::uint64_t d = 0; d < head_size; ++d)
          dot += q[(t * q_heads + h) * head_size + d] *
                 k_f16[(u * kv_heads + kvh) * head_size + d];
        scores[u] = dot * scale;
      }
      float mx = *std::max_element(scores.begin(), scores.end()), denom = 0.0F;
      for (auto& x : scores) { x = std::exp(x - mx); denom += x; }
      for (auto& x : scores) x /= denom;
      for (std::uint64_t d = 0; d < head_size; ++d) {
        float out = 0.0F;
        for (std::uint64_t u = 0; u <= t; ++u)
          out += scores[u] * v_f16[(u * kv_heads + kvh) * head_size + d];
        expected_f16[(t * q_heads + h) * head_size + d] = out;
      }
    }
  }
  expect_close(f16_actual, expected_f16, "CUDA causal F16-KV batched attention");

  // INT8 KV path: the batch writer stores one symmetric scale per token/KV
  // head, and the causal kernel must apply those scales independently to K/V.
  const auto quantized_key = cpu_quantize_per_head(k, batch * kv_heads, head_size);
  const auto quantized_value = cpu_quantize_per_head(v, batch * kv_heads, head_size);
  std::vector<float> expected_i8(q_count);
  for (std::uint64_t t = 0; t < batch; ++t) {
    for (std::uint64_t h = 0; h < q_heads; ++h) {
      const auto kvh = h / q_per_kv;
      std::vector<float> scores(t + 1);
      for (std::uint64_t u = 0; u <= t; ++u) {
        const auto kv_index = u * kv_heads + kvh;
        float dot = 0.0F;
        for (std::uint64_t d = 0; d < head_size; ++d) {
          const auto index = kv_index * head_size + d;
          dot += q[(t * q_heads + h) * head_size + d] *
                 static_cast<float>(quantized_key.values[index]) *
                 quantized_key.scales[kv_index];
        }
        scores[u] = dot * scale;
      }
      float mx = *std::max_element(scores.begin(), scores.end()), denom = 0.0F;
      for (auto& x : scores) { x = std::exp(x - mx); denom += x; }
      for (auto& x : scores) x /= denom;
      for (std::uint64_t d = 0; d < head_size; ++d) {
        float out = 0.0F;
        for (std::uint64_t u = 0; u <= t; ++u) {
          const auto kv_index = u * kv_heads + kvh;
          const auto index = kv_index * head_size + d;
          out += scores[u] * static_cast<float>(quantized_value.values[index]) *
                 quantized_value.scales[kv_index];
        }
        expected_i8[(t * q_heads + h) * head_size + d] = out;
      }
    }
  }
  cubulate::cuda::DeviceBuffer int8_key_cache(kv_count, 0);
  cubulate::cuda::DeviceBuffer int8_value_cache(kv_count, 0);
  cubulate::cuda::DeviceBuffer int8_key_scales(batch * kv_heads * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer int8_value_scales(batch * kv_heads * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer int8_output(expected_i8.size() * sizeof(float), 0);
  const auto write_i8 = cubulate::cuda::write_f32_to_int8_kv_cache_batched_device_into(
      kb, vb, int8_key_cache, int8_value_cache, int8_key_scales, int8_value_scales, 0, batch,
      kv_heads, head_size, batch);
  expect(write_i8.head_count == kv_heads && write_i8.head_size == head_size,
         "unexpected batched INT8 KV write geometry");
  std::vector<std::int8_t> actual_i8_key(kv_count), actual_i8_value(kv_count);
  std::vector<float> actual_i8_key_scales(batch * kv_heads), actual_i8_value_scales(batch * kv_heads);
  int8_key_cache.copy_to_host(actual_i8_key.data(), actual_i8_key.size());
  int8_value_cache.copy_to_host(actual_i8_value.data(), actual_i8_value.size());
  int8_key_scales.copy_to_host(actual_i8_key_scales.data(), actual_i8_key_scales.size() * sizeof(float));
  int8_value_scales.copy_to_host(actual_i8_value_scales.data(), actual_i8_value_scales.size() * sizeof(float));
  expect(actual_i8_key == quantized_key.values && actual_i8_value == quantized_value.values,
         "batched INT8 KV cache values mismatch");
  expect_close(actual_i8_key_scales, quantized_key.scales, "batched INT8 K scales");
  expect_close(actual_i8_value_scales, quantized_value.scales, "batched INT8 V scales");
  const auto int8_result = cubulate::cuda::attention_causal_f32_int8kv_batched_device_into(
      qb, int8_key_cache, int8_value_cache, int8_key_scales, int8_value_scales, int8_output, batch,
      head_size, q_heads, kv_heads, batch, scale);
  expect(int8_result.output_bytes == int8_output.size_bytes(),
         "unexpected causal INT8-KV batched output bytes");
  std::vector<float> actual_i8(expected_i8.size());
  int8_output.copy_to_host(actual_i8.data(), int8_output.size_bytes());
  expect(max_abs_error(actual_i8, expected_i8) <= 0.00002F,
         "CUDA causal INT8-KV batched attention");
}

void test_int8_flash_attention_gqa4() {
  // Covers the specialized path's two query tiles and three key tiles.  The
  // reference deliberately consumes the quantized Q/K/V representation, not
  // the pre-quantization F32 values.
  constexpr std::uint64_t batch = 33;
  constexpr std::uint64_t head_size = 256;
  constexpr std::uint64_t q_heads = 4;
  constexpr std::uint64_t kv_heads = 1;
  constexpr float attention_scale = 0.0625F;
  const std::size_t q_count = batch * q_heads * head_size;
  const std::size_t kv_count = batch * kv_heads * head_size;
  std::vector<float> q(q_count), k(kv_count), v(kv_count);
  for (std::size_t index = 0; index < q.size(); ++index) {
    q[index] = static_cast<float>(static_cast<int>(index % 37U) - 18) * 0.031F;
  }
  for (std::size_t index = 0; index < k.size(); ++index) {
    k[index] = static_cast<float>(static_cast<int>(index % 31U) - 15) * 0.027F;
    v[index] = static_cast<float>(static_cast<int>(index % 29U) - 14) * 0.035F;
  }
  const auto q_i8 = cpu_quantize_per_head(q, batch * q_heads, head_size);
  const auto k_i8 = cpu_quantize_per_head(k, batch * kv_heads, head_size);
  const auto v_i8 = cpu_quantize_per_head(v, batch * kv_heads, head_size);
  std::vector<float> expected(q_count);
  for (std::uint64_t query_token = 0; query_token < batch; ++query_token) {
    for (std::uint64_t q_head = 0; q_head < q_heads; ++q_head) {
      std::vector<float> weights(query_token + 1U);
      for (std::uint64_t key_token = 0; key_token <= query_token; ++key_token) {
        int dot = 0;
        const auto q_base = (query_token * q_heads + q_head) * head_size;
        const auto k_base = key_token * head_size;
        for (std::uint64_t dim = 0; dim < head_size; ++dim) {
          dot += static_cast<int>(q_i8.values[q_base + dim]) *
                 static_cast<int>(k_i8.values[k_base + dim]);
        }
        weights[key_token] = static_cast<float>(dot) *
                             q_i8.scales[query_token * q_heads + q_head] *
                             k_i8.scales[key_token] * attention_scale;
      }
      const auto maximum = *std::max_element(weights.begin(), weights.end());
      float denominator = 0.0F;
      for (auto& weight : weights) {
        weight = std::exp(weight - maximum);
        denominator += weight;
      }
      for (std::uint64_t dim = 0; dim < head_size; ++dim) {
        float value = 0.0F;
        for (std::uint64_t key_token = 0; key_token <= query_token; ++key_token) {
          value += weights[key_token] * static_cast<float>(v_i8.values[key_token * head_size + dim]) *
                   v_i8.scales[key_token];
        }
        expected[(query_token * q_heads + q_head) * head_size + dim] = value / denominator;
      }
    }
  }

  cubulate::cuda::DeviceBuffer query(q.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer query_i8(q_i8.values.size(), 0);
  cubulate::cuda::DeviceBuffer query_scales(q_i8.scales.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer key(k_i8.values.size(), 0);
  cubulate::cuda::DeviceBuffer value(v_i8.values.size(), 0);
  cubulate::cuda::DeviceBuffer key_scales(k_i8.scales.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer value_scales(v_i8.scales.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer output(expected.size() * sizeof(float), 0);
  query.copy_from_host(q.data(), query.size_bytes());
  query_i8.copy_from_host(q_i8.values.data(), query_i8.size_bytes());
  query_scales.copy_from_host(q_i8.scales.data(), query_scales.size_bytes());
  key.copy_from_host(k_i8.values.data(), key.size_bytes());
  value.copy_from_host(v_i8.values.data(), value.size_bytes());
  key_scales.copy_from_host(k_i8.scales.data(), key_scales.size_bytes());
  value_scales.copy_from_host(v_i8.scales.data(), value_scales.size_bytes());
  (void)cubulate::cuda::attention_causal_f32_int8kv_batched_device_into(
      query, key, value, key_scales, value_scales, output, batch, head_size, q_heads, kv_heads,
      batch, attention_scale, &query_i8, &query_scales, true);
  std::vector<float> actual(expected.size());
  output.copy_to_host(actual.data(), output.size_bytes());
  const auto error = max_abs_error(actual, expected);
  if (error > 0.0002F) {
    auto mismatch = std::size_t{};
    for (; mismatch < actual.size(); ++mismatch) {
      if (std::fabs(actual[mismatch] - expected[mismatch]) > 0.0002F) {
        break;
      }
    }
    std::cerr << "CUDA INT8 FlashAttention GQA4 max_abs_error=" << error
              << " first_mismatch=" << mismatch
              << " expected=" << (mismatch < expected.size() ? expected[mismatch] : 0.0F)
              << " actual=" << (mismatch < actual.size() ? actual[mismatch] : 0.0F) << "\n";
  }
  expect(error <= 0.0002F, "CUDA INT8 FlashAttention GQA4 output mismatch");
}

}  // namespace

int main() {
  try {
    test_scores_success();
    test_scores_validation();
    test_kcache_scores_success();
    test_kcache_scores_f16_success();
    test_kcache_scores_validation();
    test_values_success();
    test_values_f16_success();
    test_values_partial_head_block();
    test_int8_kcache_score_and_values_success();
    test_int8_visible_context_graph_primitives();
    test_int8_kcache_quality_against_f32_attention();
    test_int8_softmax_values_fused_context();
    test_values_validation();
    test_causal_batched_attention();
    test_int8_flash_attention_gqa4();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA attention test failed: " << error.what() << "\n";
    return 1;
  }
}
