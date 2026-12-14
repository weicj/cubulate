#include <cmath>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "cubulate/cuda/buffer.hpp"
#include "cubulate/cuda/norm.hpp"
#include "cubulate/cuda/timing.hpp"

namespace {

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::vector<float> cpu_rms_norm(const std::vector<float>& input, const std::vector<float>& weight,
                                float epsilon) {
  float sum = 0.0F;
  for (const auto value : input) {
    sum += value * value;
  }
  const auto mean_square = sum / static_cast<float>(input.size());
  const auto inv_rms = 1.0F / std::sqrt(mean_square + epsilon);

  std::vector<float> output(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    output[i] = input[i] * inv_rms * weight[i];
  }
  return output;
}

struct CpuQuantizedVector {
  float scale{};
  std::vector<std::int8_t> values;
};

CpuQuantizedVector cpu_quantize_symmetric(const std::vector<float>& input) {
  float max_abs = 0.0F;
  for (const auto value : input) {
    max_abs = std::fmax(max_abs, std::fabs(value));
  }

  CpuQuantizedVector result;
  result.scale = max_abs == 0.0F ? 1.0F : max_abs / 127.0F;
  result.values.resize(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    const auto scaled = input[i] / result.scale;
    const auto rounded = scaled >= 0.0F ? std::floor(scaled + 0.5F) : std::ceil(scaled - 0.5F);
    const auto clamped = std::fmin(127.0F, std::fmax(-127.0F, rounded));
    result.values[i] = static_cast<std::int8_t>(clamped);
  }
  return result;
}

void compare_rms_norm(std::size_t width, float epsilon) {
  std::vector<float> input(width);
  std::vector<float> weight(width);
  for (std::size_t i = 0; i < width; ++i) {
    input[i] = static_cast<float>((static_cast<int>(i % 19) - 9)) * 0.125F;
    weight[i] = 0.5F + static_cast<float>(i % 7) * 0.125F;
  }
  const auto expected = cpu_rms_norm(input, weight, epsilon);

  cubulate::cuda::DeviceBuffer input_buffer(input.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer weight_buffer(weight.size() * sizeof(float), 0);
  input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));
  weight_buffer.copy_from_host(weight.data(), weight.size() * sizeof(float));

  const auto result = cubulate::cuda::rms_norm_f32_device(input_buffer, weight_buffer,
                                                      static_cast<std::uint64_t>(width), epsilon);
  expect(result.device_index == 0, "unexpected RMSNorm device");
  expect(result.width == width, "unexpected RMSNorm width");
  expect(result.input_bytes == width * sizeof(float), "unexpected RMSNorm input bytes");
  expect(result.weight_bytes == width * sizeof(float), "unexpected RMSNorm weight bytes");
  expect(result.output_bytes == width * sizeof(float), "unexpected RMSNorm output bytes");
  expect(result.output != nullptr, "missing RMSNorm output buffer");

  std::vector<float> actual(width);
  result.output->copy_to_host(actual.data(), result.output_bytes);
  for (std::size_t i = 0; i < width; ++i) {
    if (std::fabs(actual[i] - expected[i]) > 0.00001F) {
      std::cerr << "CUDA RMSNorm mismatch at " << i << ": cpu=" << expected[i]
                << " cuda=" << actual[i] << "\n";
      throw std::runtime_error("CUDA RMSNorm mismatch");
    }
  }

  cubulate::cuda::DeviceBuffer output_buffer(width * sizeof(float), 0);
  const auto into_result = cubulate::cuda::rms_norm_f32_device_into(
      input_buffer, weight_buffer, output_buffer, static_cast<std::uint64_t>(width), epsilon);
  expect(into_result.device_index == 0, "unexpected RMSNorm into device");
  expect(into_result.width == width, "unexpected RMSNorm into width");
  expect(into_result.input_bytes == width * sizeof(float), "unexpected RMSNorm into input bytes");
  expect(into_result.weight_bytes == width * sizeof(float), "unexpected RMSNorm into weight bytes");
  expect(into_result.output_bytes == width * sizeof(float), "unexpected RMSNorm into output bytes");

  std::vector<float> actual_into(width);
  output_buffer.copy_to_host(actual_into.data(), into_result.output_bytes);
  for (std::size_t i = 0; i < width; ++i) {
    if (std::fabs(actual_into[i] - expected[i]) > 0.00001F) {
      std::cerr << "CUDA RMSNorm into mismatch at " << i << ": cpu=" << expected[i]
                << " cuda=" << actual_into[i] << "\n";
      throw std::runtime_error("CUDA RMSNorm into mismatch");
    }
  }
}

void compare_rms_norm_quantize(std::size_t width, float epsilon) {
  std::vector<float> input(width);
  std::vector<float> weight(width);
  for (std::size_t i = 0; i < width; ++i) {
    input[i] = static_cast<float>((static_cast<int>(i % 31) - 15)) * 0.0625F;
    weight[i] = 0.5F + static_cast<float>(i % 11) * 0.0625F;
  }
  const auto expected = cpu_quantize_symmetric(cpu_rms_norm(input, weight, epsilon));

  cubulate::cuda::DeviceBuffer input_buffer(input.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer weight_buffer(weight.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer quantized_buffer(width, 0);
  cubulate::cuda::DeviceBuffer scale_buffer(sizeof(float) + sizeof(std::int32_t), 0);
  input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));
  weight_buffer.copy_from_host(weight.data(), weight.size() * sizeof(float));

  cubulate::cuda::CudaRmsNormQuantizeInt8DeviceScaleIntoResult result;
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    result = cubulate::cuda::rms_norm_f32_quantize_int8_symmetric_device_scale_into(
        input_buffer, weight_buffer, quantized_buffer, scale_buffer,
        static_cast<std::uint64_t>(width), epsilon);
  }
  expect(result.device_index == 0, "unexpected RMSNorm INT8 device");
  expect(result.width == width, "unexpected RMSNorm INT8 width");
  expect(result.input_bytes == width * sizeof(float), "unexpected RMSNorm INT8 input bytes");
  expect(result.weight_bytes == width * sizeof(float), "unexpected RMSNorm INT8 weight bytes");
  expect(result.output_bytes == width, "unexpected RMSNorm INT8 output bytes");
  expect(result.scale_device_resident, "RMSNorm INT8 scale should remain device resident");
  expect(result.scale == 0.0F, "RMSNorm INT8 should not expose a host scale");

  float actual_scale = 0.0F;
  scale_buffer.copy_to_host(&actual_scale, sizeof(actual_scale));
  expect(std::fabs(actual_scale - expected.scale) <= 0.00001F,
         "unexpected RMSNorm INT8 device scale");
  std::vector<std::int8_t> actual(width);
  quantized_buffer.copy_to_host(actual.data(), actual.size());
  for (std::size_t i = 0; i < width; ++i) {
    if (actual[i] != expected.values[i]) {
      std::cerr << "CUDA RMSNorm INT8 mismatch at " << i
                << ": cpu=" << static_cast<int>(expected.values[i])
                << " cuda=" << static_cast<int>(actual[i]) << "\n";
      throw std::runtime_error("CUDA RMSNorm INT8 mismatch");
    }
  }
}

void compare_rms_norm_quantize_zero() {
  constexpr std::size_t kWidth = 4096;
  const std::vector<float> input(kWidth, 0.0F);
  const std::vector<float> weight(kWidth, 1.0F);
  cubulate::cuda::DeviceBuffer input_buffer(input.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer weight_buffer(weight.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer quantized_buffer(kWidth, 0);
  cubulate::cuda::DeviceBuffer scale_buffer(sizeof(float) + sizeof(std::int32_t), 0);
  input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));
  weight_buffer.copy_from_host(weight.data(), weight.size() * sizeof(float));

  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    (void)cubulate::cuda::rms_norm_f32_quantize_int8_symmetric_device_scale_into(
        input_buffer, weight_buffer, quantized_buffer, scale_buffer, kWidth, 1e-5F);
  }
  float actual_scale = 0.0F;
  scale_buffer.copy_to_host(&actual_scale, sizeof(actual_scale));
  expect(actual_scale == 1.0F, "zero RMSNorm INT8 scale must be one");
  std::vector<std::int8_t> actual(kWidth);
  quantized_buffer.copy_to_host(actual.data(), actual.size());
  for (const auto value : actual) {
    expect(value == 0, "zero RMSNorm INT8 output must be zero");
  }
}

void compare_rms_norm_quantize_batched() {
  constexpr std::uint64_t kBatch = 6;
  constexpr std::uint64_t kWidth = 257;
  constexpr float kEpsilon = 1e-5F;
  std::vector<float> input(static_cast<std::size_t>(kBatch * kWidth));
  std::vector<float> weight(static_cast<std::size_t>(kWidth));
  for (std::uint64_t col = 0; col < kWidth; ++col) {
    weight[static_cast<std::size_t>(col)] = 0.5F + static_cast<float>(col % 9) * 0.0625F;
  }
  for (std::uint64_t token = 0; token < kBatch; ++token) {
    for (std::uint64_t col = 0; col < kWidth; ++col) {
      input[static_cast<std::size_t>(token * kWidth + col)] =
          static_cast<float>(static_cast<int>((token * 13 + col * 3) % 37) - 18) * 0.03125F;
    }
  }

  cubulate::cuda::DeviceBuffer input_buffer(input.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer weight_buffer(weight.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer output_buffer(input.size(), 0);
  cubulate::cuda::DeviceBuffer scale_buffer(kBatch * sizeof(float), 0);
  input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));
  weight_buffer.copy_from_host(weight.data(), weight.size() * sizeof(float));
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    const auto result = cubulate::cuda::rms_norm_f32_quantize_int8_symmetric_batched_device_scale_into(
        input_buffer, weight_buffer, output_buffer, scale_buffer, kBatch, kWidth, kEpsilon);
    expect(result.batch == kBatch && result.width == kWidth,
           "unexpected batched RMSNorm shape");
    expect(result.output_bytes == input.size(), "unexpected batched RMSNorm output bytes");
    expect(result.scale_bytes == kBatch * sizeof(float),
           "unexpected batched RMSNorm scale bytes");
  }

  std::vector<std::int8_t> actual(input.size());
  std::vector<float> actual_scales(kBatch);
  output_buffer.copy_to_host(actual.data(), actual.size());
  scale_buffer.copy_to_host(actual_scales.data(), actual_scales.size() * sizeof(float));
  for (std::uint64_t token = 0; token < kBatch; ++token) {
    std::vector<float> row(static_cast<std::size_t>(kWidth));
    std::copy_n(input.begin() + static_cast<std::ptrdiff_t>(token * kWidth),
                static_cast<std::ptrdiff_t>(kWidth), row.begin());
    const auto expected = cpu_quantize_symmetric(cpu_rms_norm(row, weight, kEpsilon));
    expect(std::fabs(actual_scales[static_cast<std::size_t>(token)] - expected.scale) <= 0.0001F,
           "batched RMSNorm scale mismatch");
    for (std::uint64_t col = 0; col < kWidth; ++col) {
      const auto index = static_cast<std::size_t>(token * kWidth + col);
      if (std::abs(static_cast<int>(actual[index]) -
                   static_cast<int>(expected.values[static_cast<std::size_t>(col)])) > 1) {
        throw std::runtime_error("batched RMSNorm INT8 output mismatch");
      }
    }
  }
}

void compare_qwen_mrope_half_split() {
  constexpr std::uint64_t kBatch = 2;
  constexpr std::uint64_t kHeads = 1;
  constexpr std::uint64_t kHeadDim = 8;
  constexpr std::uint64_t kRotaryDim = 8;
  constexpr float kFrequencyBase = 10000.0F;
  std::vector<float> input(static_cast<std::size_t>(kBatch * kHeads * kHeadDim));
  for (std::size_t i = 0; i < input.size(); ++i) input[i] = static_cast<float>(i + 1);
  auto expected = input;
  for (std::uint64_t token = 0; token < kBatch; ++token) {
    const auto offset = static_cast<std::size_t>(token * kHeadDim);
    for (std::uint64_t pair = 0; pair < kRotaryDim / 2U; ++pair) {
      const auto theta = static_cast<float>(token) *
                         std::pow(kFrequencyBase,
                                  -2.0F * static_cast<float>(pair) /
                                      static_cast<float>(kRotaryDim));
      const auto cosine = std::cos(theta);
      const auto sine = std::sin(theta);
      const auto first = input[offset + static_cast<std::size_t>(pair)];
      const auto second = input[offset + static_cast<std::size_t>(pair + kRotaryDim / 2U)];
      expected[offset + static_cast<std::size_t>(pair)] = first * cosine - second * sine;
      expected[offset + static_cast<std::size_t>(pair + kRotaryDim / 2U)] =
          first * sine + second * cosine;
    }
  }
  cubulate::cuda::DeviceBuffer values(input.size() * sizeof(float), 0);
  values.copy_from_host(input.data(), values.size_bytes());
  (void)cubulate::cuda::rotary_embedding_f32_inplace_device_into(
      values, kBatch, kHeads, kHeadDim, kRotaryDim, 0, kFrequencyBase);
  std::vector<float> actual(input.size());
  values.copy_to_host(actual.data(), values.size_bytes());
  for (std::size_t index = 0; index < actual.size(); ++index) {
    expect(std::fabs(actual[index] - expected[index]) <= 0.00001F,
           "Qwen half-split RoPE mismatch");
  }

  constexpr std::uint64_t kVisibleContextLength = 3;
  values.copy_from_host(input.data(), values.size_bytes());
  cubulate::cuda::DeviceBuffer visible_context(sizeof(kVisibleContextLength), 0);
  visible_context.copy_from_host(&kVisibleContextLength, sizeof(kVisibleContextLength));
  (void)cubulate::cuda::rotary_embedding_f32_inplace_visible_context_device_into(
      values, visible_context, kHeads, kHeadDim, kRotaryDim, kFrequencyBase);
  values.copy_to_host(actual.data(), values.size_bytes());
  for (std::uint64_t pair = 0; pair < kRotaryDim / 2U; ++pair) {
    const auto theta = static_cast<float>(kVisibleContextLength - 1U) *
                       std::pow(kFrequencyBase,
                                -2.0F * static_cast<float>(pair) /
                                    static_cast<float>(kRotaryDim));
    const auto cosine = std::cos(theta);
    const auto sine = std::sin(theta);
    const auto first = input[static_cast<std::size_t>(pair)];
    const auto second = input[static_cast<std::size_t>(pair + kRotaryDim / 2U)];
    expect(std::fabs(actual[static_cast<std::size_t>(pair)] -
                         (first * cosine - second * sine)) <= 0.00001F,
           "visible-context Qwen half-split RoPE first-half mismatch");
    expect(std::fabs(actual[static_cast<std::size_t>(pair + kRotaryDim / 2U)] -
                         (first * sine + second * cosine)) <= 0.00001F,
           "visible-context Qwen half-split RoPE second-half mismatch");
  }
}

void compare_qwen_q_gate_deinterleave() {
  constexpr std::uint64_t kBatch = 2;
  constexpr std::uint64_t kHeads = 2;
  constexpr std::uint64_t kHeadDim = 3;
  std::vector<float> packed(static_cast<std::size_t>(kBatch * kHeads * kHeadDim * 2U));
  for (std::uint64_t token = 0; token < kBatch; ++token) {
    for (std::uint64_t head = 0; head < kHeads; ++head) {
      for (std::uint64_t dim = 0; dim < kHeadDim; ++dim) {
        const auto source = static_cast<std::size_t>(
            token * kHeads * kHeadDim * 2U + head * kHeadDim * 2U + dim);
        packed[source] = static_cast<float>(100 * token + 10 * head + dim);
        packed[source + kHeadDim] = static_cast<float>(1000 + 100 * token + 10 * head + dim);
      }
    }
  }
  const auto values = static_cast<std::size_t>(kBatch * kHeads * kHeadDim);
  cubulate::cuda::DeviceBuffer packed_buffer(packed.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer query_buffer(values * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer gate_buffer(values * sizeof(float), 0);
  packed_buffer.copy_from_host(packed.data(), packed_buffer.size_bytes());
  cubulate::cuda::deinterleave_q_gate_f32_device_into(packed_buffer, query_buffer, gate_buffer,
                                                   kBatch, kHeads, kHeadDim);
  std::vector<float> query(values);
  std::vector<float> gate(values);
  query_buffer.copy_to_host(query.data(), query_buffer.size_bytes());
  gate_buffer.copy_to_host(gate.data(), gate_buffer.size_bytes());
  for (std::uint64_t token = 0; token < kBatch; ++token) {
    for (std::uint64_t head = 0; head < kHeads; ++head) {
      for (std::uint64_t dim = 0; dim < kHeadDim; ++dim) {
        const auto index = static_cast<std::size_t>(token * kHeads * kHeadDim + head * kHeadDim + dim);
        expect(query[index] == static_cast<float>(100 * token + 10 * head + dim),
               "Qwen Q deinterleave mismatch");
        expect(gate[index] == static_cast<float>(1000 + 100 * token + 10 * head + dim),
               "Qwen gate deinterleave mismatch");
      }
    }
  }
}

void compare_validation() {
  std::vector<float> input(8, 1.0F);
  std::vector<float> weight(8, 1.0F);
  cubulate::cuda::DeviceBuffer input_buffer(input.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer weight_buffer(weight.size() * sizeof(float), 0);
  input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));
  weight_buffer.copy_from_host(weight.data(), weight.size() * sizeof(float));

  bool rejected_width = false;
  try {
    (void)cubulate::cuda::rms_norm_f32_device(input_buffer, weight_buffer, 0, 1e-5F);
  } catch (const std::exception&) {
    rejected_width = true;
  }
  expect(rejected_width, "RMSNorm should reject zero width");

  bool rejected_epsilon = false;
  try {
    (void)cubulate::cuda::rms_norm_f32_device(input_buffer, weight_buffer, 8, 0.0F);
  } catch (const std::exception&) {
    rejected_epsilon = true;
  }
  expect(rejected_epsilon, "RMSNorm should reject non-positive epsilon");

  cubulate::cuda::DeviceBuffer small_output(sizeof(float), 0);
  bool rejected_output = false;
  try {
    (void)cubulate::cuda::rms_norm_f32_device_into(input_buffer, weight_buffer, small_output, 8, 1e-5F);
  } catch (const std::exception&) {
    rejected_output = true;
  }
  expect(rejected_output, "RMSNorm into should reject too-small output");

  cubulate::cuda::DeviceBuffer quantized_output(8, 0);
  cubulate::cuda::DeviceBuffer small_scale_workspace(sizeof(float) - 1U, 0);
  bool rejected_small_scale_workspace = false;
  try {
    (void)cubulate::cuda::rms_norm_f32_quantize_int8_symmetric_device_scale_into(
        input_buffer, weight_buffer, quantized_output, small_scale_workspace, 8, 1e-5F);
  } catch (const std::exception&) {
    rejected_small_scale_workspace = true;
  }
  expect(rejected_small_scale_workspace, "RMSNorm INT8 should reject too-small scale workspace");
}

}  // namespace

int main() {
  try {
    compare_rms_norm(1, 1e-5F);
    compare_rms_norm(17, 1e-5F);
    compare_rms_norm(1024, 1e-5F);
    compare_rms_norm_quantize(1, 1e-5F);
    compare_rms_norm_quantize(17, 1e-5F);
    compare_rms_norm_quantize(4096, 1e-5F);
    compare_rms_norm_quantize_zero();
    compare_rms_norm_quantize_batched();
    compare_qwen_mrope_half_split();
    compare_qwen_q_gate_deinterleave();
    compare_validation();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA RMSNorm test failed: " << error.what() << "\n";
    return 1;
  }
}
