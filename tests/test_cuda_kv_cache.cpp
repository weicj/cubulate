#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

#include "cubulate/runtime/cuda_kv_cache.hpp"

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

void expect_close(float actual, float expected, float tolerance, const char* message) {
  if (std::fabs(actual - expected) > tolerance) {
    throw std::runtime_error(message);
  }
}

std::vector<float> read_cache_floats(const cubulate::cuda::DeviceBuffer& buffer,
                                     std::size_t element_count, std::uint64_t bytes_per_element) {
  if (bytes_per_element == sizeof(float)) {
    std::vector<float> values(element_count);
    buffer.copy_to_host(values.data(), values.size() * sizeof(float));
    return values;
  }
  if (bytes_per_element == 2) {
    std::vector<std::uint8_t> raw(element_count * 2U);
    buffer.copy_to_host(raw.data(), raw.size());
    std::vector<float> values(element_count);
    for (std::size_t i = 0; i < element_count; ++i) {
      values[i] = fp16_to_f32(load_le_u16(raw.data() + i * 2U));
    }
    return values;
  }
  throw std::runtime_error("unsupported cache bytes_per_element");
}

cubulate::runtime::AllocatedCudaKvCache make_cache(std::uint64_t context_length = 4,
                                               std::uint64_t bytes_per_element = 4) {
  cubulate::runtime::AllocatedCudaKvCache cache;
  cache.options.device_index = 0;
  cache.plan.plan_ready = true;
  cache.plan.layer_count = 1;
  cache.plan.context_length = context_length;
  cache.plan.model_context_length = context_length;
  cache.plan.embedding_length = 4;
  cache.plan.head_count = 2;
  cache.plan.head_dim = 2;
  cache.plan.bytes_per_element = bytes_per_element;

  cubulate::runtime::CudaKvCacheLayer layer;
  layer.plan.layer_index = 0;
  layer.plan.kv_head_count = 2;
  layer.plan.head_dim = cache.plan.head_dim;
  layer.plan.key_bytes = context_length * layer.plan.kv_head_count * cache.plan.head_dim *
                         cache.plan.bytes_per_element;
  layer.plan.value_bytes = layer.plan.key_bytes;
  if (cache.plan.bytes_per_element == 1) {
    layer.plan.key_scale_bytes = context_length * layer.plan.kv_head_count * sizeof(float);
    layer.plan.value_scale_bytes = layer.plan.key_scale_bytes;
  }
  layer.plan.total_bytes = layer.plan.key_bytes + layer.plan.value_bytes +
                           layer.plan.key_scale_bytes + layer.plan.value_scale_bytes;
  layer.key_buffer =
      std::make_unique<cubulate::cuda::DeviceBuffer>(static_cast<std::size_t>(layer.plan.key_bytes), 0);
  layer.value_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      static_cast<std::size_t>(layer.plan.value_bytes), 0);
  if (layer.plan.key_scale_bytes > 0) {
    layer.key_scale_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
        static_cast<std::size_t>(layer.plan.key_scale_bytes), 0);
    layer.value_scale_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
        static_cast<std::size_t>(layer.plan.value_scale_bytes), 0);
  }
  layer.key_buffer->fill_zero();
  layer.value_buffer->fill_zero();
  cache.plan.layers.push_back(layer.plan);
  cache.plan.kv_head_count_total = layer.plan.kv_head_count;
  cache.plan.key_bytes_total = layer.plan.key_bytes;
  cache.plan.value_bytes_total = layer.plan.value_bytes;
  cache.plan.key_scale_bytes_total = layer.plan.key_scale_bytes;
  cache.plan.value_scale_bytes_total = layer.plan.value_scale_bytes;
  cache.plan.kv_bytes_total = layer.plan.total_bytes;
  cache.stats.layer_count = 1;
  cache.stats.key_bytes_total = layer.plan.key_bytes;
  cache.stats.value_bytes_total = layer.plan.value_bytes;
  cache.stats.key_scale_bytes_total = layer.plan.key_scale_bytes;
  cache.stats.value_scale_bytes_total = layer.plan.value_scale_bytes;
  cache.stats.kv_bytes_total = layer.plan.total_bytes;
  cache.layers.push_back(std::move(layer));
  return cache;
}

cubulate::cuda::DeviceBuffer make_device_floats(const std::vector<float>& values) {
  cubulate::cuda::DeviceBuffer buffer(values.size() * sizeof(float), 0);
  buffer.copy_from_host(values.data(), values.size() * sizeof(float));
  return buffer;
}

void test_write_f32_success() {
  auto cache = make_cache();
  const std::vector<float> key = {1.0F, 2.0F, 3.0F, 4.0F};
  const std::vector<float> value = {5.0F, 6.0F, 7.0F, 8.0F};
  auto key_buffer = make_device_floats(key);
  auto value_buffer = make_device_floats(value);

  cubulate::runtime::CudaKvCacheWriteOptions options;
  options.layer_index = 0;
  options.token_index = 2;
  const auto result =
      cubulate::runtime::write_cuda_kv_cache_token(cache, options, key_buffer, value_buffer);
  expect(result.device_index == 0, "unexpected write device");
  expect(result.layer_index == 0, "unexpected write layer");
  expect(result.token_index == 2, "unexpected write token");
  expect(result.context_length == 4, "unexpected context length");
  expect(result.kv_head_count == 2, "unexpected kv head count");
  expect(result.head_dim == 2, "unexpected head dim");
  expect(result.bytes_per_element == 4, "unexpected bytes per element");
  expect(result.key_elements == 4, "unexpected key elements");
  expect(result.value_elements == 4, "unexpected value elements");
  expect(result.key_offset_bytes == 32, "unexpected key offset");
  expect(result.value_offset_bytes == 32, "unexpected value offset");
  expect(result.key_write_bytes == 16, "unexpected key write bytes");
  expect(result.value_write_bytes == 16, "unexpected value write bytes");

  const auto key_cache = read_cache_floats(*cache.layers.at(0).key_buffer, 16, sizeof(float));
  const auto value_cache = read_cache_floats(*cache.layers.at(0).value_buffer, 16, sizeof(float));
  for (std::size_t i = 0; i < key_cache.size(); ++i) {
    const bool in_written_slice = i >= 8 && i < 12;
    if (in_written_slice) {
      expect(key_cache[i] == key[i - 8], "key cache write mismatch");
      expect(value_cache[i] == value[i - 8], "value cache write mismatch");
    } else {
      expect(key_cache[i] == 0.0F, "unexpected key cache write outside token slice");
      expect(value_cache[i] == 0.0F, "unexpected value cache write outside token slice");
    }
  }
}

void test_write_f16_success() {
  auto cache = make_cache(4, 2);
  const std::vector<float> key = {1.0F, 2.0F, 3.0F, 4.0F};
  const std::vector<float> value = {5.0F, 6.0F, 7.0F, 8.0F};
  auto key_buffer = make_device_floats(key);
  auto value_buffer = make_device_floats(value);

  cubulate::runtime::CudaKvCacheWriteOptions options;
  options.layer_index = 0;
  options.token_index = 2;
  const auto result =
      cubulate::runtime::write_cuda_kv_cache_token(cache, options, key_buffer, value_buffer);
  expect(result.device_index == 0, "unexpected FP16 write device");
  expect(result.layer_index == 0, "unexpected FP16 write layer");
  expect(result.token_index == 2, "unexpected FP16 write token");
  expect(result.context_length == 4, "unexpected FP16 context length");
  expect(result.kv_head_count == 2, "unexpected FP16 kv head count");
  expect(result.head_dim == 2, "unexpected FP16 head dim");
  expect(result.bytes_per_element == 2, "unexpected FP16 bytes per element");
  expect(result.key_elements == 4, "unexpected FP16 key elements");
  expect(result.value_elements == 4, "unexpected FP16 value elements");
  expect(result.key_offset_bytes == 16, "unexpected FP16 key offset");
  expect(result.value_offset_bytes == 16, "unexpected FP16 value offset");
  expect(result.key_write_bytes == 8, "unexpected FP16 key write bytes");
  expect(result.value_write_bytes == 8, "unexpected FP16 value write bytes");

  const auto key_cache = read_cache_floats(*cache.layers.at(0).key_buffer, 16, 2);
  const auto value_cache = read_cache_floats(*cache.layers.at(0).value_buffer, 16, 2);
  for (std::size_t i = 0; i < key_cache.size(); ++i) {
    const bool in_written_slice = i >= 8 && i < 12;
    if (in_written_slice) {
      expect_close(key_cache[i], key[i - 8], 0.001F, "FP16 key cache write mismatch");
      expect_close(value_cache[i], value[i - 8], 0.001F, "FP16 value cache write mismatch");
    } else {
      expect(key_cache[i] == 0.0F, "unexpected FP16 key cache write outside token slice");
      expect(value_cache[i] == 0.0F, "unexpected FP16 value cache write outside token slice");
    }
  }
}

void test_write_int8_success() {
  auto cache = make_cache(4, 1);
  const std::vector<float> key = {1.0F, 2.0F, -3.0F, 4.0F};
  const std::vector<float> value = {-2.0F, 1.0F, 3.0F, -4.0F};
  auto key_buffer = make_device_floats(key);
  auto value_buffer = make_device_floats(value);

  cubulate::runtime::CudaKvCacheWriteOptions options;
  options.layer_index = 0;
  options.token_index = 2;
  const auto result =
      cubulate::runtime::write_cuda_kv_cache_token(cache, options, key_buffer, value_buffer);
  expect(result.bytes_per_element == 1, "unexpected INT8 bytes per element");
  expect(result.key_offset_bytes == 8, "unexpected INT8 key offset");
  expect(result.value_offset_bytes == 8, "unexpected INT8 value offset");
  expect(result.key_write_bytes == 4, "unexpected INT8 key write bytes");
  expect(result.value_write_bytes == 4, "unexpected INT8 value write bytes");
  expect(result.key_scale_offset_bytes == 16, "unexpected INT8 key scale offset");
  expect(result.value_scale_offset_bytes == 16, "unexpected INT8 value scale offset");
  expect(result.key_scale_write_bytes == 8, "unexpected INT8 key scale write bytes");
  expect(result.value_scale_write_bytes == 8, "unexpected INT8 value scale write bytes");

  std::vector<std::int8_t> key_values(16);
  std::vector<std::int8_t> value_values(16);
  std::vector<float> key_scales(8);
  std::vector<float> value_scales(8);
  cache.layers.at(0).key_buffer->copy_to_host(key_values.data(), key_values.size());
  cache.layers.at(0).value_buffer->copy_to_host(value_values.data(), value_values.size());
  cache.layers.at(0).key_scale_buffer->copy_to_host(key_scales.data(),
                                                    key_scales.size() * sizeof(float));
  cache.layers.at(0).value_scale_buffer->copy_to_host(value_scales.data(),
                                                      value_scales.size() * sizeof(float));
  expect(key_values.at(8) == 64 && key_values.at(9) == 127 && key_values.at(10) == -95 &&
             key_values.at(11) == 127,
         "unexpected INT8 key cache values");
  expect(value_values.at(8) == -127 && value_values.at(9) == 64 && value_values.at(10) == 95 &&
             value_values.at(11) == -127,
         "unexpected INT8 value cache values");
  expect_close(key_scales.at(4), 2.0F / 127.0F, 0.000001F, "unexpected INT8 first key scale");
  expect_close(key_scales.at(5), 4.0F / 127.0F, 0.000001F, "unexpected INT8 second key scale");
  expect_close(value_scales.at(4), 2.0F / 127.0F, 0.000001F, "unexpected INT8 first value scale");
  expect_close(value_scales.at(5), 4.0F / 127.0F, 0.000001F, "unexpected INT8 second value scale");
}

void test_write_validation() {
  auto cache = make_cache();
  auto key_buffer = make_device_floats({1.0F, 2.0F, 3.0F, 4.0F});
  auto value_buffer = make_device_floats({5.0F, 6.0F, 7.0F, 8.0F});

  expect_throws("layer out of range", [&]() {
    cubulate::runtime::CudaKvCacheWriteOptions options;
    options.layer_index = 1;
    options.token_index = 0;
    (void)cubulate::runtime::write_cuda_kv_cache_token(cache, options, key_buffer, value_buffer);
  });
  expect_throws("token out of range", [&]() {
    cubulate::runtime::CudaKvCacheWriteOptions options;
    options.layer_index = 0;
    options.token_index = 4;
    (void)cubulate::runtime::write_cuda_kv_cache_token(cache, options, key_buffer, value_buffer);
  });
  expect_throws("bytes per element", [&]() {
    auto invalid_cache = make_cache();
    invalid_cache.plan.bytes_per_element = 1;
    cubulate::runtime::CudaKvCacheWriteOptions options;
    (void)cubulate::runtime::write_cuda_kv_cache_token(invalid_cache, options, key_buffer,
                                                   value_buffer);
  });
  expect_throws("small key", [&]() {
    auto small_key = make_device_floats({1.0F});
    cubulate::runtime::CudaKvCacheWriteOptions options;
    (void)cubulate::runtime::write_cuda_kv_cache_token(cache, options, small_key, value_buffer);
  });
}

}  // namespace

int main() {
  try {
    test_write_f32_success();
    test_write_f16_success();
    test_write_int8_success();
    test_write_validation();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA KV cache test failed: " << error.what() << "\n";
    return 1;
  }
}
