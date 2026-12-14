#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "cubulate/cuda/activation.hpp"
#include "cubulate/cuda/buffer.hpp"
#include "cubulate/cuda/timing.hpp"
#include "cubulate/runtime/int8_execution.hpp"

namespace {

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::vector<float> cpu_silu_gate(const std::vector<float>& gate, const std::vector<float>& up) {
  std::vector<float> output(gate.size());
  for (std::size_t i = 0; i < gate.size(); ++i) {
    const auto silu = gate[i] / (1.0F + std::exp(-gate[i]));
    output[i] = silu * up[i];
  }
  return output;
}

std::vector<float> cpu_add(const std::vector<float>& left, const std::vector<float>& right) {
  std::vector<float> output(left.size());
  for (std::size_t i = 0; i < left.size(); ++i) {
    output[i] = left[i] + right[i];
  }
  return output;
}

cubulate::runtime::Int8ActivationVector cpu_silu_gate_quantize(const std::vector<float>& gate,
                                                           const std::vector<float>& input) {
  return cubulate::runtime::quantize_activation_to_int8(cpu_silu_gate(gate, input));
}

void expect_close(const std::vector<float>& actual, const std::vector<float>& expected,
                  const char* label) {
  expect(actual.size() == expected.size(), "unexpected output size");
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (std::fabs(actual[i] - expected[i]) > 0.00001F) {
      std::cerr << label << " mismatch at " << i << ": cpu=" << expected[i] << " cuda=" << actual[i]
                << "\n";
      throw std::runtime_error(label);
    }
  }
}

void compare_silu_gate(std::size_t width) {
  std::vector<float> gate(width);
  std::vector<float> up(width);
  for (std::size_t i = 0; i < width; ++i) {
    gate[i] = static_cast<float>((static_cast<int>(i % 29) - 14)) * 0.125F;
    up[i] = static_cast<float>((i % 17) + 1) * 0.0625F;
  }
  const auto expected = cpu_silu_gate(gate, up);

  cubulate::cuda::DeviceBuffer gate_buffer(gate.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer up_buffer(up.size() * sizeof(float), 0);
  gate_buffer.copy_from_host(gate.data(), gate.size() * sizeof(float));
  up_buffer.copy_from_host(up.data(), up.size() * sizeof(float));

  const auto result =
      cubulate::cuda::silu_gate_f32_device(gate_buffer, up_buffer, static_cast<std::uint64_t>(width));
  expect(result.device_index == 0, "unexpected SiLU gate device");
  expect(result.width == width, "unexpected SiLU gate width");
  expect(result.gate_bytes == width * sizeof(float), "unexpected SiLU gate input bytes");
  expect(result.up_bytes == width * sizeof(float), "unexpected SiLU up input bytes");
  expect(result.output_bytes == width * sizeof(float), "unexpected SiLU output bytes");
  expect(result.output != nullptr, "missing SiLU gate output buffer");

  std::vector<float> actual(width);
  result.output->copy_to_host(actual.data(), result.output_bytes);
  expect_close(actual, expected, "CUDA SiLU gate mismatch");

  cubulate::cuda::DeviceBuffer output_buffer(width * sizeof(float), 0);
  const auto into_result = cubulate::cuda::silu_gate_f32_device_into(
      gate_buffer, up_buffer, output_buffer, static_cast<std::uint64_t>(width));
  expect(into_result.device_index == 0, "unexpected SiLU gate into device");
  expect(into_result.width == width, "unexpected SiLU gate into width");
  expect(into_result.gate_bytes == width * sizeof(float), "unexpected SiLU into gate bytes");
  expect(into_result.up_bytes == width * sizeof(float), "unexpected SiLU into up bytes");
  expect(into_result.output_bytes == width * sizeof(float), "unexpected SiLU into output bytes");

  std::vector<float> actual_into(width);
  output_buffer.copy_to_host(actual_into.data(), into_result.output_bytes);
  expect_close(actual_into, expected, "CUDA SiLU gate into mismatch");
}

void compare_add(std::size_t width) {
  std::vector<float> left(width);
  std::vector<float> right(width);
  for (std::size_t i = 0; i < width; ++i) {
    left[i] = static_cast<float>((static_cast<int>(i % 31) - 15)) * 0.03125F;
    right[i] = static_cast<float>((static_cast<int>(i % 19) - 9)) * 0.0625F;
  }
  const auto expected = cpu_add(left, right);

  cubulate::cuda::DeviceBuffer left_buffer(left.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer right_buffer(right.size() * sizeof(float), 0);
  left_buffer.copy_from_host(left.data(), left.size() * sizeof(float));
  right_buffer.copy_from_host(right.data(), right.size() * sizeof(float));

  const auto result =
      cubulate::cuda::add_f32_device(left_buffer, right_buffer, static_cast<std::uint64_t>(width));
  expect(result.device_index == 0, "unexpected add device");
  expect(result.width == width, "unexpected add width");
  expect(result.left_bytes == width * sizeof(float), "unexpected add left bytes");
  expect(result.right_bytes == width * sizeof(float), "unexpected add right bytes");
  expect(result.output_bytes == width * sizeof(float), "unexpected add output bytes");
  expect(result.output != nullptr, "missing add output buffer");

  std::vector<float> actual(width);
  result.output->copy_to_host(actual.data(), result.output_bytes);
  expect_close(actual, expected, "CUDA add mismatch");

  cubulate::cuda::DeviceBuffer output_buffer(width * sizeof(float), 0);
  const auto into_result = cubulate::cuda::add_f32_device_into(left_buffer, right_buffer, output_buffer,
                                                           static_cast<std::uint64_t>(width));
  expect(into_result.device_index == 0, "unexpected add into device");
  expect(into_result.width == width, "unexpected add into width");
  expect(into_result.left_bytes == width * sizeof(float), "unexpected add into left bytes");
  expect(into_result.right_bytes == width * sizeof(float), "unexpected add into right bytes");
  expect(into_result.output_bytes == width * sizeof(float), "unexpected add into output bytes");

  std::vector<float> actual_into(width);
  output_buffer.copy_to_host(actual_into.data(), into_result.output_bytes);
  expect_close(actual_into, expected, "CUDA add into mismatch");

  left_buffer.copy_from_host(left.data(), left.size() * sizeof(float));
  const auto inplace_left_result = cubulate::cuda::add_f32_device_into(
      left_buffer, right_buffer, left_buffer, static_cast<std::uint64_t>(width));
  expect(inplace_left_result.output_bytes == width * sizeof(float),
         "unexpected add inplace output bytes");
  std::vector<float> actual_inplace_left(width);
  left_buffer.copy_to_host(actual_inplace_left.data(), inplace_left_result.output_bytes);
  expect_close(actual_inplace_left, expected, "CUDA add inplace-left mismatch");

  left_buffer.copy_from_host(left.data(), left.size() * sizeof(float));
  right_buffer.copy_from_host(right.data(), right.size() * sizeof(float));
  const auto inplace_right_result = cubulate::cuda::add_f32_device_into(
      left_buffer, right_buffer, right_buffer, static_cast<std::uint64_t>(width));
  expect(inplace_right_result.output_bytes == width * sizeof(float),
         "unexpected add inplace-right output bytes");
  std::vector<float> actual_inplace_right(width);
  right_buffer.copy_to_host(actual_inplace_right.data(), inplace_right_result.output_bytes);
  expect_close(actual_inplace_right, expected, "CUDA add inplace-right mismatch");
}

void compare_validation() {
  std::vector<float> values(8, 1.0F);
  cubulate::cuda::DeviceBuffer gate_buffer(values.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer up_buffer(values.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer output_buffer(values.size() * sizeof(float), 0);
  gate_buffer.copy_from_host(values.data(), values.size() * sizeof(float));
  up_buffer.copy_from_host(values.data(), values.size() * sizeof(float));

  bool rejected_width = false;
  try {
    (void)cubulate::cuda::silu_gate_f32_device(gate_buffer, up_buffer, 0);
  } catch (const std::exception&) {
    rejected_width = true;
  }
  expect(rejected_width, "SiLU gate should reject zero width");

  cubulate::cuda::DeviceBuffer small_output(sizeof(float), 0);
  bool rejected_output = false;
  try {
    (void)cubulate::cuda::silu_gate_f32_device_into(gate_buffer, up_buffer, small_output, 8);
  } catch (const std::exception&) {
    rejected_output = true;
  }
  expect(rejected_output, "SiLU gate into should reject too-small output");

  bool rejected_add_width = false;
  try {
    (void)cubulate::cuda::add_f32_device(gate_buffer, up_buffer, 0);
  } catch (const std::exception&) {
    rejected_add_width = true;
  }
  expect(rejected_add_width, "F32 add should reject zero width");

  bool rejected_add_output = false;
  try {
    (void)cubulate::cuda::add_f32_device_into(gate_buffer, up_buffer, small_output, 8);
  } catch (const std::exception&) {
    rejected_add_output = true;
  }
  expect(rejected_add_output, "F32 add into should reject too-small output");
}

void compare_quantize(std::size_t count) {
  std::vector<float> input(count);
  for (std::size_t i = 0; i < count; ++i) {
    input[i] = static_cast<float>((static_cast<int>(i % 23) - 11)) * 0.125F;
  }
  const auto expected = cubulate::runtime::quantize_activation_to_int8(input);

  cubulate::cuda::DeviceBuffer input_buffer(input.size() * sizeof(float), 0);
  input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));

  const auto result = cubulate::cuda::quantize_f32_to_int8_symmetric_device(
      input_buffer, static_cast<std::uint64_t>(count));
  expect(result.device_index == 0, "unexpected quantize device");
  expect(result.element_count == count, "unexpected quantize count");
  expect(result.input_bytes == count * sizeof(float), "unexpected quantize input bytes");
  expect(result.output_bytes == count, "unexpected quantize output bytes");
  expect(std::fabs(result.scale - expected.scale) <= 0.000001F, "unexpected quantize scale");
  expect(std::fabs(result.max_abs - expected.max_abs) <= 0.000001F, "unexpected quantize max abs");
  expect(result.output != nullptr, "missing quantize output buffer");

  std::vector<std::int8_t> actual(count);
  result.output->copy_to_host(actual.data(), result.output_bytes);
  for (std::size_t i = 0; i < count; ++i) {
    if (actual[i] != expected.values[i]) {
      std::cerr << "CUDA quantize mismatch at " << i << ": cpu="
                << static_cast<int>(expected.values[i]) << " cuda=" << static_cast<int>(actual[i])
                << "\n";
      throw std::runtime_error("CUDA quantize mismatch");
    }
  }

  cubulate::cuda::DeviceBuffer output_buffer(count, 0);
  const auto into_result = cubulate::cuda::quantize_f32_to_int8_symmetric_device_into(
      input_buffer, output_buffer, static_cast<std::uint64_t>(count));
  expect(into_result.device_index == 0, "unexpected quantize into device");
  expect(into_result.element_count == count, "unexpected quantize into count");
  expect(into_result.input_bytes == count * sizeof(float), "unexpected quantize into input bytes");
  expect(into_result.output_bytes == count, "unexpected quantize into output bytes");
  expect(std::fabs(into_result.scale - expected.scale) <= 0.000001F,
         "unexpected quantize into scale");
  expect(std::fabs(into_result.max_abs - expected.max_abs) <= 0.000001F,
         "unexpected quantize into max abs");

  std::vector<std::int8_t> actual_into(count);
  output_buffer.copy_to_host(actual_into.data(), into_result.output_bytes);
  for (std::size_t i = 0; i < count; ++i) {
    if (actual_into[i] != expected.values[i]) {
      std::cerr << "CUDA quantize into mismatch at " << i << ": cpu="
                << static_cast<int>(expected.values[i]) << " cuda="
                << static_cast<int>(actual_into[i]) << "\n";
      throw std::runtime_error("CUDA quantize into mismatch");
    }
  }

  const auto partial_count =
      cubulate::cuda::symmetric_int8_quantize_partial_count(static_cast<std::uint64_t>(count));
  cubulate::cuda::DeviceBuffer device_scale_output(count, 0);
  cubulate::cuda::DeviceBuffer device_partials(partial_count * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer device_scale(sizeof(float) + sizeof(std::int32_t), 0);
  cubulate::cuda::CudaQuantizeF32ToInt8IntoResult device_scale_result;
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    device_scale_result = cubulate::cuda::quantize_f32_to_int8_symmetric_device_scale_into(
        input_buffer, device_scale_output, device_partials, device_scale,
        static_cast<std::uint64_t>(count));
  }
  expect(device_scale_result.scale_device_resident,
         "device-scale quantize should mark scale as device resident");
  expect(device_scale_result.scale == 0.0F,
         "device-scale quantize should not expose a host scale");
  float device_scale_value = 0.0F;
  device_scale.copy_to_host(&device_scale_value, sizeof(device_scale_value));
  expect(std::fabs(device_scale_value - expected.scale) <= 0.000001F,
         "unexpected device-scale quantize scale");
  std::vector<std::int8_t> device_scale_actual(count);
  device_scale_output.copy_to_host(device_scale_actual.data(), device_scale_actual.size());
  for (std::size_t i = 0; i < count; ++i) {
    if (device_scale_actual[i] != expected.values[i]) {
      throw std::runtime_error("CUDA device-scale quantize mismatch");
    }
  }

}

void compare_silu_gate_quantize(std::size_t width) {
  std::vector<float> gate(width);
  std::vector<float> input(width);
  for (std::size_t i = 0; i < width; ++i) {
    gate[i] = static_cast<float>((static_cast<int>(i % 29) - 14)) * 0.125F;
    input[i] = static_cast<float>((static_cast<int>(i % 17) - 8)) * 0.0625F;
  }
  const auto expected = cpu_silu_gate_quantize(gate, input);

  cubulate::cuda::DeviceBuffer gate_buffer(gate.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer input_buffer(input.size() * sizeof(float), 0);
  gate_buffer.copy_from_host(gate.data(), gate.size() * sizeof(float));
  input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));

  const auto result = cubulate::cuda::silu_gate_quantize_f32_to_int8_symmetric_device(
      gate_buffer, input_buffer, static_cast<std::uint64_t>(width));
  expect(result.device_index == 0, "unexpected SiLU-gate quantize device");
  expect(result.width == width, "unexpected SiLU-gate quantize width");
  expect(result.gate_bytes == width * sizeof(float), "unexpected SiLU-gate quantize gate bytes");
  expect(result.input_bytes == width * sizeof(float),
         "unexpected SiLU-gate quantize input bytes");
  expect(result.output_bytes == width, "unexpected SiLU-gate quantize output bytes");
  expect(std::fabs(result.scale - expected.scale) <= 0.000001F,
         "unexpected SiLU-gate quantize scale");
  expect(std::fabs(result.max_abs - expected.max_abs) <= 0.000001F,
         "unexpected SiLU-gate quantize max abs");
  expect(result.output != nullptr, "missing SiLU-gate quantize output buffer");

  std::vector<std::int8_t> actual(width);
  result.output->copy_to_host(actual.data(), result.output_bytes);
  for (std::size_t i = 0; i < width; ++i) {
    if (actual[i] != expected.values[i]) {
      std::cerr << "CUDA SiLU-gate quantize mismatch at " << i << ": cpu="
                << static_cast<int>(expected.values[i]) << " cuda=" << static_cast<int>(actual[i])
                << "\n";
      throw std::runtime_error("CUDA SiLU-gate quantize mismatch");
    }
  }

  cubulate::cuda::DeviceBuffer output_buffer(width, 0);
  const auto into_result = cubulate::cuda::silu_gate_quantize_f32_to_int8_symmetric_device_into(
      gate_buffer, input_buffer, output_buffer, static_cast<std::uint64_t>(width));
  expect(into_result.device_index == 0, "unexpected SiLU-gate quantize into device");
  expect(into_result.width == width, "unexpected SiLU-gate quantize into width");
  expect(into_result.gate_bytes == width * sizeof(float),
         "unexpected SiLU-gate quantize into gate bytes");
  expect(into_result.input_bytes == width * sizeof(float),
         "unexpected SiLU-gate quantize into input bytes");
  expect(into_result.output_bytes == width, "unexpected SiLU-gate quantize into output bytes");
  expect(std::fabs(into_result.scale - expected.scale) <= 0.000001F,
         "unexpected SiLU-gate quantize into scale");
  expect(std::fabs(into_result.max_abs - expected.max_abs) <= 0.000001F,
         "unexpected SiLU-gate quantize into max abs");

  std::vector<std::int8_t> actual_into(width);
  output_buffer.copy_to_host(actual_into.data(), into_result.output_bytes);
  for (std::size_t i = 0; i < width; ++i) {
    if (actual_into[i] != expected.values[i]) {
      std::cerr << "CUDA SiLU-gate quantize into mismatch at " << i << ": cpu="
                << static_cast<int>(expected.values[i]) << " cuda="
                << static_cast<int>(actual_into[i]) << "\n";
      throw std::runtime_error("CUDA SiLU-gate quantize into mismatch");
    }
  }

  const auto partial_count =
      cubulate::cuda::symmetric_int8_quantize_partial_count(static_cast<std::uint64_t>(width));
  cubulate::cuda::DeviceBuffer device_scale_output(width, 0);
  cubulate::cuda::DeviceBuffer device_partials(partial_count * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer device_scale(sizeof(float) + sizeof(std::int32_t), 0);
  cubulate::cuda::CudaSiluGateQuantizeF32ToInt8IntoResult device_scale_result;
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    device_scale_result = cubulate::cuda::silu_gate_quantize_f32_to_int8_symmetric_device_scale_into(
        gate_buffer, input_buffer, device_scale_output, device_partials, device_scale,
        static_cast<std::uint64_t>(width));
  }
  expect(device_scale_result.scale_device_resident,
         "device-scale SiLU-gate quantize should mark scale as device resident");
  expect(device_scale_result.scale == 0.0F,
         "device-scale SiLU-gate quantize should not expose a host scale");
  float device_scale_value = 0.0F;
  device_scale.copy_to_host(&device_scale_value, sizeof(device_scale_value));
  expect(std::fabs(device_scale_value - expected.scale) <= 0.000001F,
         "unexpected device-scale SiLU-gate quantize scale");
  std::vector<std::int8_t> device_scale_actual(width);
  device_scale_output.copy_to_host(device_scale_actual.data(), device_scale_actual.size());
  for (std::size_t i = 0; i < width; ++i) {
    if (device_scale_actual[i] != expected.values[i]) {
      throw std::runtime_error("CUDA device-scale SiLU-gate quantize mismatch");
    }
  }

}

void compare_silu_gate_quantize_batched() {
  constexpr std::uint64_t kBatch = 5;
  constexpr std::uint64_t kWidth = 257;
  std::vector<float> gate(static_cast<std::size_t>(kBatch * kWidth));
  std::vector<float> up(gate.size());
  for (std::uint64_t token = 0; token < kBatch; ++token) {
    for (std::uint64_t col = 0; col < kWidth; ++col) {
      const auto index = static_cast<std::size_t>(token * kWidth + col);
      gate[index] = static_cast<float>(static_cast<int>((token * 5 + col * 3) % 29) - 14) * 0.125F;
      up[index] = static_cast<float>((token + col) % 17 + 1) * 0.0625F;
    }
  }
  cubulate::cuda::DeviceBuffer gate_buffer(gate.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer up_buffer(up.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer output_buffer(gate.size(), 0);
  cubulate::cuda::DeviceBuffer scale_buffer(kBatch * sizeof(float), 0);
  gate_buffer.copy_from_host(gate.data(), gate.size() * sizeof(float));
  up_buffer.copy_from_host(up.data(), up.size() * sizeof(float));
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    const auto result =
        cubulate::cuda::silu_gate_quantize_f32_to_int8_symmetric_batched_device_scale_into(
            gate_buffer, up_buffer, output_buffer, scale_buffer, kBatch, kWidth);
    expect(result.batch == kBatch && result.width == kWidth,
           "unexpected batched SiLU quantize shape");
    expect(result.output_bytes == gate.size(), "unexpected batched SiLU output bytes");
    expect(result.scale_bytes == kBatch * sizeof(float),
           "unexpected batched SiLU scale bytes");
  }
  std::vector<std::int8_t> actual(gate.size());
  std::vector<float> scales(kBatch);
  output_buffer.copy_to_host(actual.data(), actual.size());
  scale_buffer.copy_to_host(scales.data(), scales.size() * sizeof(float));
  for (std::uint64_t token = 0; token < kBatch; ++token) {
    std::vector<float> gate_row(static_cast<std::size_t>(kWidth));
    std::vector<float> up_row(static_cast<std::size_t>(kWidth));
    for (std::uint64_t col = 0; col < kWidth; ++col) {
      const auto index = static_cast<std::size_t>(token * kWidth + col);
      gate_row[static_cast<std::size_t>(col)] = gate[index];
      up_row[static_cast<std::size_t>(col)] = up[index];
    }
    const auto expected = cpu_silu_gate_quantize(gate_row, up_row);
    expect(std::fabs(scales[static_cast<std::size_t>(token)] - expected.scale) <= 0.0001F,
           "batched SiLU scale mismatch");
    for (std::uint64_t col = 0; col < kWidth; ++col) {
      const auto index = static_cast<std::size_t>(token * kWidth + col);
      if (std::abs(static_cast<int>(actual[index]) -
                   static_cast<int>(expected.values[static_cast<std::size_t>(col)])) > 1) {
        throw std::runtime_error("batched SiLU quantize output mismatch");
      }
    }
  }
}

void compare_device_scale_zero_quantize() {
  constexpr std::size_t kCount = 257;
  const std::vector<float> zeros(kCount, 0.0F);
  cubulate::cuda::DeviceBuffer input_buffer(zeros.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer output_buffer(zeros.size(), 0);
  const auto partial_count = cubulate::cuda::symmetric_int8_quantize_partial_count(kCount);
  cubulate::cuda::DeviceBuffer partials(partial_count * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer scale(sizeof(float) + sizeof(std::int32_t), 0);
  input_buffer.copy_from_host(zeros.data(), zeros.size() * sizeof(float));

  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    (void)cubulate::cuda::quantize_f32_to_int8_symmetric_device_scale_into(
        input_buffer, output_buffer, partials, scale, kCount);
  }
  float device_scale = 0.0F;
  scale.copy_to_host(&device_scale, sizeof(device_scale));
  expect(device_scale == 1.0F, "zero activation device scale must be one");
  std::vector<std::int8_t> output(kCount);
  output_buffer.copy_to_host(output.data(), output.size());
  for (const auto value : output) {
    expect(value == 0, "zero activation device quantize must produce zero");
  }
}

void compare_quantize_validation() {
  std::vector<float> input(8, 1.0F);
  cubulate::cuda::DeviceBuffer input_buffer(input.size() * sizeof(float), 0);
  input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));
  cubulate::cuda::DeviceBuffer output_buffer(input.size(), 0);

  bool rejected_zero = false;
  try {
    (void)cubulate::cuda::quantize_f32_to_int8_symmetric_device(input_buffer, 0);
  } catch (const std::exception&) {
    rejected_zero = true;
  }
  expect(rejected_zero, "quantize should reject zero element count");

  cubulate::cuda::DeviceBuffer small_output(4, 0);
  bool rejected_small_output = false;
  try {
    (void)cubulate::cuda::quantize_f32_to_int8_symmetric_device_into(input_buffer, small_output, 8);
  } catch (const std::exception&) {
    rejected_small_output = true;
  }
  expect(rejected_small_output, "quantize into should reject too-small output");

  bool rejected_silu_gate_quantize_zero = false;
  try {
    (void)cubulate::cuda::silu_gate_quantize_f32_to_int8_symmetric_device(input_buffer, input_buffer,
                                                                      0);
  } catch (const std::exception&) {
    rejected_silu_gate_quantize_zero = true;
  }
  expect(rejected_silu_gate_quantize_zero, "SiLU-gate quantize should reject zero width");

  bool rejected_silu_gate_quantize_small_output = false;
  try {
    (void)cubulate::cuda::silu_gate_quantize_f32_to_int8_symmetric_device_into(
        input_buffer, input_buffer, small_output, 8);
  } catch (const std::exception&) {
    rejected_silu_gate_quantize_small_output = true;
  }
  expect(rejected_silu_gate_quantize_small_output,
         "SiLU-gate quantize into should reject too-small output");

  cubulate::cuda::DeviceBuffer small_workspace(3, 0);
  cubulate::cuda::DeviceBuffer device_scale(sizeof(float) + sizeof(std::int32_t), 0);
  bool rejected_small_partials = false;
  try {
    (void)cubulate::cuda::quantize_f32_to_int8_symmetric_device_scale_into(
        input_buffer, output_buffer, small_workspace, device_scale, 8);
  } catch (const std::exception&) {
    rejected_small_partials = true;
  }
  expect(rejected_small_partials, "device-scale quantize should reject too-small partials");

  cubulate::cuda::DeviceBuffer partials(sizeof(float), 0);
  bool rejected_small_scale = false;
  try {
    (void)cubulate::cuda::silu_gate_quantize_f32_to_int8_symmetric_device_scale_into(
        input_buffer, input_buffer, output_buffer, partials, small_workspace, 8);
  } catch (const std::exception&) {
    rejected_small_scale = true;
  }
  expect(rejected_small_scale, "device-scale SiLU-gate quantize should reject too-small scale");
}

}  // namespace

int main() {
  try {
    compare_silu_gate(1);
    compare_silu_gate(17);
    compare_silu_gate(4608);
    compare_add(1);
    compare_add(17);
    compare_add(1024);
    compare_add(4608);
    compare_validation();
    compare_quantize(1);
    compare_quantize(17);
    compare_quantize(257);
    compare_quantize(4608);
    compare_device_scale_zero_quantize();
    compare_silu_gate_quantize(1);
    compare_silu_gate_quantize(17);
    compare_silu_gate_quantize(4608);
    compare_silu_gate_quantize_batched();
    compare_quantize_validation();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA activation test failed: " << error.what() << "\n";
    return 1;
  }
}
