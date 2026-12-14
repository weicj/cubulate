#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "cubulate/cuda/activation.hpp"
#include "cubulate/cuda/linear.hpp"
#include "cubulate/cuda/timing.hpp"
#include "cubulate/gguf/quantization.hpp"
#include "cubulate/runtime/int8_execution.hpp"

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

std::vector<std::uint8_t> repeat_block(const std::vector<std::uint8_t>& block, std::size_t repeat) {
  std::vector<std::uint8_t> bytes(block.size() * repeat);
  for (std::size_t i = 0; i < repeat; ++i) {
    std::copy(block.begin(), block.end(),
              bytes.begin() + static_cast<std::ptrdiff_t>(i * block.size()));
  }
  return bytes;
}

std::vector<std::uint8_t> q4_k_sample_block() {
  std::vector<std::uint8_t> bytes(144);
  write_le_u16(bytes, 0, 0x3C00);  // fp16 1.0
  write_le_u16(bytes, 2, 0x0000);  // fp16 0.0
  bytes[4] = 1;
  bytes[16] = 0x01;
  bytes[17] = 0x02;
  bytes[18] = 0x03;
  bytes[19] = 0x04;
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

std::vector<float> dense_f32_values(std::uint64_t rows, std::uint64_t cols) {
  std::vector<float> values(static_cast<std::size_t>(rows * cols));
  for (std::uint64_t row = 0; row < rows; ++row) {
    for (std::uint64_t col = 0; col < cols; ++col) {
      values[static_cast<std::size_t>(row * cols + col)] =
          static_cast<float>((static_cast<int>((row * 3 + col * 5) % 19) - 9)) * 0.0625F;
    }
  }
  return values;
}

void compare_cuda_matvec(std::uint32_t ggml_type, const char* type_name,
                         const std::vector<std::uint8_t>& block) {
  constexpr std::uint64_t kCols = 64;
  constexpr std::uint64_t kRows = 8;
  constexpr std::uint64_t kElements = kCols * kRows;
  const auto encoded = repeat_block(block, 2);
  const auto cpu_weights = cubulate::gguf::dequantize_to_f32(ggml_type, encoded, kElements, kElements);
  expect(cpu_weights.ok, "CPU reference dequant failed");
  expect(cpu_weights.values.size() == kElements, "unexpected CPU dequant output count");

  std::vector<float> input(static_cast<std::size_t>(kCols));
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>((i % 7) + 1) * 0.25F;
  }

  const auto cpu = cpu_matvec(cpu_weights.values, kRows, kCols, input);

  cubulate::cuda::DeviceBuffer encoded_buffer(encoded.size(), 0);
  encoded_buffer.copy_from_host(encoded.data(), encoded.size());
  cubulate::cuda::DeviceBuffer input_buffer(input.size() * sizeof(float), 0);
  input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));

  const auto cuda = cubulate::cuda::kquant_matvec_f32_device(
      encoded_buffer, ggml_type, std::vector<std::uint64_t>{kCols, kRows}, input_buffer, kRows);
  expect(cuda.cols == kCols, "unexpected CUDA matvec cols");
  expect(cuda.rows == kRows, "unexpected CUDA matvec rows");
  expect(cuda.output_count == kRows, "unexpected CUDA matvec output count");
  expect(cuda.output_bytes == kRows * sizeof(float), "unexpected CUDA matvec output bytes");

  std::vector<float> cuda_output(cuda.output_count);
  cuda.output->copy_to_host(cuda_output.data(), cuda.output_bytes);
  for (std::size_t i = 0; i < cpu.size(); ++i) {
    if (std::fabs(cuda_output[i] - cpu[i]) > 0.0001F) {
      std::cerr << "CUDA " << type_name << " matvec mismatch at row " << i << ": cpu=" << cpu[i]
                << " cuda=" << cuda_output[i] << "\n";
      throw std::runtime_error("CUDA kquant matvec mismatch");
    }
  }

  cubulate::cuda::DeviceBuffer output_buffer(static_cast<std::size_t>(kRows) * sizeof(float), 0);
  const auto cuda_into = cubulate::cuda::kquant_matvec_f32_device_into(
      encoded_buffer, ggml_type, std::vector<std::uint64_t>{kCols, kRows}, input_buffer,
      output_buffer, kRows);
  expect(cuda_into.cols == kCols, "unexpected CUDA matvec into cols");
  expect(cuda_into.rows == kRows, "unexpected CUDA matvec into rows");
  expect(cuda_into.output_count == kRows, "unexpected CUDA matvec into output count");
  expect(cuda_into.output_bytes == kRows * sizeof(float), "unexpected CUDA matvec into bytes");

  std::vector<float> cuda_into_output(cuda_into.output_count);
  output_buffer.copy_to_host(cuda_into_output.data(), cuda_into.output_bytes);
  for (std::size_t i = 0; i < cpu.size(); ++i) {
    if (std::fabs(cuda_into_output[i] - cpu[i]) > 0.0001F) {
      std::cerr << "CUDA " << type_name << " matvec into mismatch at row " << i
                << ": cpu=" << cpu[i] << " cuda=" << cuda_into_output[i] << "\n";
      throw std::runtime_error("CUDA kquant matvec into mismatch");
    }
  }

  std::cout << "cuda_" << type_name << "_matvec_kernel_ms=" << cuda.kernel_elapsed_ms << "\n";
}

void compare_f32_resident_linear() {
  constexpr std::uint64_t kCols = 7;
  constexpr std::uint64_t kRows = 5;
  constexpr std::uint64_t kRowIndex = 2;
  const auto weights = dense_f32_values(kRows, kCols);
  const std::vector<float> input = {0.25F, -0.5F, 0.75F, -1.0F, 1.25F, -1.5F, 1.75F};
  const auto cpu = cpu_matvec(weights, kRows, kCols, input);

  std::vector<std::uint8_t> weight_bytes(weights.size() * sizeof(float));
  std::memcpy(weight_bytes.data(), weights.data(), weight_bytes.size());
  cubulate::cuda::DeviceBuffer weight_buffer(weight_bytes.size(), 0);
  weight_buffer.copy_from_host(weight_bytes.data(), weight_bytes.size());
  cubulate::cuda::DeviceBuffer input_buffer(input.size() * sizeof(float), 0);
  input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));

  const auto cuda = cubulate::cuda::f32_matvec_f32_device(
      weight_buffer, std::vector<std::uint64_t>{kCols, kRows}, input_buffer, kRows);
  expect(cuda.ggml_type == 0, "unexpected CUDA F32 matvec ggml type");
  expect(cuda.cols == kCols, "unexpected CUDA F32 matvec cols");
  expect(cuda.rows == kRows, "unexpected CUDA F32 matvec rows");
  expect(cuda.output_count == kRows, "unexpected CUDA F32 matvec output count");
  expect(cuda.encoded_bytes == weight_bytes.size(), "unexpected CUDA F32 matvec weight bytes");

  std::vector<float> cuda_output(cuda.output_count);
  cuda.output->copy_to_host(cuda_output.data(), cuda.output_bytes);
  for (std::size_t i = 0; i < cpu.size(); ++i) {
    if (std::fabs(cuda_output[i] - cpu[i]) > 0.000001F) {
      std::cerr << "CUDA F32 matvec mismatch at row " << i << ": cpu=" << cpu[i]
                << " cuda=" << cuda_output[i] << "\n";
      throw std::runtime_error("CUDA F32 matvec mismatch");
    }
  }

  cubulate::cuda::DeviceBuffer output_buffer(static_cast<std::size_t>(kRows) * sizeof(float), 0);
  const auto cuda_into = cubulate::cuda::f32_matvec_f32_device_into(
      weight_buffer, std::vector<std::uint64_t>{kCols, kRows}, input_buffer, output_buffer, kRows);
  expect(cuda_into.ggml_type == 0, "unexpected CUDA F32 matvec-into ggml type");
  expect(cuda_into.output_count == kRows, "unexpected CUDA F32 matvec-into output count");

  std::vector<float> cuda_into_output(cuda_into.output_count);
  output_buffer.copy_to_host(cuda_into_output.data(), cuda_into.output_bytes);
  for (std::size_t i = 0; i < cpu.size(); ++i) {
    if (std::fabs(cuda_into_output[i] - cpu[i]) > 0.000001F) {
      std::cerr << "CUDA F32 matvec into mismatch at row " << i << ": cpu=" << cpu[i]
                << " cuda=" << cuda_into_output[i] << "\n";
      throw std::runtime_error("CUDA F32 matvec into mismatch");
    }
  }

  const auto row = cubulate::cuda::f32_extract_row_f32_device(
      weight_buffer, std::vector<std::uint64_t>{kCols, kRows}, kRowIndex);
  expect(row.ggml_type == 0, "unexpected CUDA F32 row extract ggml type");
  expect(row.cols == kCols, "unexpected CUDA F32 row extract cols");
  expect(row.rows == kRows, "unexpected CUDA F32 row extract rows");
  expect(row.row_index == kRowIndex, "unexpected CUDA F32 row index");

  std::vector<float> row_values(row.output_count);
  row.output->copy_to_host(row_values.data(), row.output_bytes);
  for (std::uint64_t col = 0; col < kCols; ++col) {
    const auto expected = weights[static_cast<std::size_t>(kRowIndex * kCols + col)];
    if (std::fabs(row_values[static_cast<std::size_t>(col)] - expected) > 0.000001F) {
      std::cerr << "CUDA F32 row extract mismatch at col " << col << ": cpu=" << expected
                << " cuda=" << row_values[static_cast<std::size_t>(col)] << "\n";
      throw std::runtime_error("CUDA F32 row extract mismatch");
    }
  }
}

void compare_output_limit() {
  constexpr std::uint64_t kCols = 64;
  constexpr std::uint64_t kRows = 8;
  const auto encoded = repeat_block(q4_k_sample_block(), 2);
  std::vector<float> input(static_cast<std::size_t>(kCols), 1.0F);

  cubulate::cuda::DeviceBuffer encoded_buffer(encoded.size(), 0);
  encoded_buffer.copy_from_host(encoded.data(), encoded.size());
  cubulate::cuda::DeviceBuffer input_buffer(input.size() * sizeof(float), 0);
  input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));

  const auto cuda = cubulate::cuda::kquant_matvec_f32_device(
      encoded_buffer, 12, std::vector<std::uint64_t>{kCols, kRows}, input_buffer, 3);
  expect(cuda.output_count == 3, "CUDA matvec output_limit was not honored");
  expect(cuda.output_bytes == 3 * sizeof(float), "unexpected limited output bytes");
}

void compare_row_extract() {
  constexpr std::uint64_t kCols = 64;
  constexpr std::uint64_t kRows = 8;
  constexpr std::uint64_t kElements = kCols * kRows;
  constexpr std::uint64_t kRowIndex = 3;
  const auto encoded = repeat_block(q5_k_sample_block(), 2);
  const auto cpu_weights = cubulate::gguf::dequantize_to_f32(13, encoded, kElements, kElements);
  expect(cpu_weights.ok, "CPU reference dequant failed for row extract");

  cubulate::cuda::DeviceBuffer encoded_buffer(encoded.size(), 0);
  encoded_buffer.copy_from_host(encoded.data(), encoded.size());

  const auto row = cubulate::cuda::kquant_extract_row_f32_device(
      encoded_buffer, 13, std::vector<std::uint64_t>{kCols, kRows}, kRowIndex);
  expect(row.cols == kCols, "unexpected row extract cols");
  expect(row.rows == kRows, "unexpected row extract rows");
  expect(row.row_index == kRowIndex, "unexpected row extract row index");
  expect(row.output_count == kCols, "unexpected row extract output count");
  expect(row.output_bytes == kCols * sizeof(float), "unexpected row extract output bytes");

  std::vector<float> row_values(row.output_count);
  row.output->copy_to_host(row_values.data(), row.output_bytes);
  for (std::uint64_t col = 0; col < kCols; ++col) {
    const auto expected = cpu_weights.values[static_cast<std::size_t>(kRowIndex * kCols + col)];
    const auto actual = row_values[static_cast<std::size_t>(col)];
    if (std::fabs(actual - expected) > 0.0001F) {
      std::cerr << "CUDA row extract mismatch at col " << col << ": cpu=" << expected
                << " cuda=" << actual << "\n";
      throw std::runtime_error("CUDA kquant row extract mismatch");
    }
  }

  const auto logits = cubulate::cuda::kquant_matvec_f32_device(
      encoded_buffer, 13, std::vector<std::uint64_t>{kCols, kRows}, *row.output, 5);
  const auto cpu_logits = cpu_matvec(cpu_weights.values, kRows, kCols, row_values);
  std::vector<float> cuda_logits(logits.output_count);
  logits.output->copy_to_host(cuda_logits.data(), logits.output_bytes);
  for (std::size_t i = 0; i < cuda_logits.size(); ++i) {
    if (std::fabs(cuda_logits[i] - cpu_logits[i]) > 0.0001F) {
      std::cerr << "CUDA row-to-matvec mismatch at row " << i << ": cpu=" << cpu_logits[i]
                << " cuda=" << cuda_logits[i] << "\n";
      throw std::runtime_error("CUDA row-to-matvec mismatch");
    }
  }
}

void compare_cuda_int8_rowwise_row_extract() {
  constexpr std::uint64_t kRows = 5;
  constexpr std::uint64_t kCols = 17;
  constexpr std::uint64_t kRowIndex = 3;
  std::vector<std::int8_t> weights(static_cast<std::size_t>(kRows * kCols));
  std::vector<float> scales(static_cast<std::size_t>(kRows));
  std::vector<float> expected(static_cast<std::size_t>(kCols));
  for (std::uint64_t row = 0; row < kRows; ++row) {
    scales[static_cast<std::size_t>(row)] = 0.003125F * static_cast<float>(row + 1);
    for (std::uint64_t col = 0; col < kCols; ++col) {
      const auto value = static_cast<std::int8_t>(
          static_cast<int>((row * 29U + col * 11U) % 127U) - 63);
      weights[static_cast<std::size_t>(row * kCols + col)] = value;
      if (row == kRowIndex) {
        expected[static_cast<std::size_t>(col)] = static_cast<float>(value) * scales[row];
      }
    }
  }

  cubulate::cuda::DeviceBuffer weight_buffer(weights.size(), 0);
  cubulate::cuda::DeviceBuffer scale_buffer(scales.size() * sizeof(float), 0);
  weight_buffer.copy_from_host(weights.data(), weights.size());
  scale_buffer.copy_from_host(scales.data(), scales.size() * sizeof(float));

  cubulate::cuda::CudaInt8RowwiseRowExtractResult extracted;
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    extracted = cubulate::cuda::int8_rowwise_extract_row_f32_device(
        weight_buffer, scale_buffer, kRows, kCols, kRowIndex);
  }
  expect(extracted.device_index == 0, "unexpected CUDA INT8 row extract device");
  expect(extracted.rows == kRows && extracted.cols == kCols,
         "unexpected CUDA INT8 row extract shape");
  expect(extracted.row_index == kRowIndex, "unexpected CUDA INT8 row extract index");
  expect(extracted.output_count == kCols, "unexpected CUDA INT8 row extract output count");
  expect(extracted.output_bytes == kCols * sizeof(float),
         "unexpected CUDA INT8 row extract output bytes");
  expect(extracted.output != nullptr, "missing CUDA INT8 row extract output");

  std::vector<float> actual(expected.size());
  extracted.output->copy_to_host(actual.data(), extracted.output_bytes);
  for (std::size_t col = 0; col < actual.size(); ++col) {
    if (std::fabs(actual[col] - expected[col]) > 0.000001F) {
      throw std::runtime_error("CUDA INT8 row extract mismatch");
    }
  }
}

void compare_cuda_int8_rowwise_matvec() {
  constexpr std::uint64_t kRows = 3;
  constexpr std::uint64_t kCols = 7;
  const std::vector<float> weights = {
      0.5F, -1.0F, 1.5F,  -2.0F, 0.75F, -0.25F, 1.25F, 4.0F,  -3.0F, 2.0F,   -1.0F,
      0.5F, -0.5F, 0.25F, -1.5F, 0.0F,  0.25F,  2.0F,  -2.5F, 1.0F,  -0.75F,
  };
  const std::vector<float> input = {0.25F, -0.5F, 0.75F, -1.25F, 0.5F, -0.25F, 1.0F};

  const auto packed = cubulate::runtime::repack_weights_to_int8_rowwise(weights, kRows, kCols);
  const auto activation = cubulate::runtime::quantize_activation_to_int8(input);
  const auto cpu = cubulate::runtime::matvec_int8_rowwise(packed, activation, kRows);

  cubulate::cuda::DeviceBuffer weight_buffer(packed.values.size(), 0);
  weight_buffer.copy_from_host(packed.values.data(), packed.values.size());
  cubulate::cuda::DeviceBuffer row_scale_buffer(packed.row_scales.size() * sizeof(float), 0);
  row_scale_buffer.copy_from_host(packed.row_scales.data(),
                                  packed.row_scales.size() * sizeof(float));
  cubulate::cuda::DeviceBuffer input_buffer(activation.values.size(), 0);
  input_buffer.copy_from_host(activation.values.data(), activation.values.size());

  const auto cuda = cubulate::cuda::int8_rowwise_matvec_f32_device(
      weight_buffer, row_scale_buffer, kRows, kCols, input_buffer, activation.scale, kRows);
  expect(cuda.rows == kRows, "unexpected CUDA INT8 matvec rows");
  expect(cuda.cols == kCols, "unexpected CUDA INT8 matvec cols");
  expect(cuda.output_count == static_cast<std::size_t>(kRows),
         "unexpected CUDA INT8 matvec output count");
  expect(cuda.weight_value_bytes == packed.values.size(),
         "unexpected CUDA INT8 matvec weight bytes");
  expect(cuda.row_scale_bytes == packed.row_scales.size() * sizeof(float),
         "unexpected CUDA INT8 matvec row scale bytes");
  expect(cuda.input_bytes == activation.values.size(), "unexpected CUDA INT8 matvec input bytes");
  expect(cuda.output_bytes == static_cast<std::size_t>(kRows) * sizeof(float),
         "unexpected CUDA INT8 matvec output bytes");

  std::vector<float> cuda_output(cuda.output_count);
  cuda.output->copy_to_host(cuda_output.data(), cuda.output_bytes);
  for (std::size_t i = 0; i < cpu.output.size(); ++i) {
    if (std::fabs(cuda_output[i] - cpu.output[i]) > 0.000001F) {
      std::cerr << "CUDA INT8 rowwise matvec mismatch at row " << i << ": cpu=" << cpu.output[i]
                << " cuda=" << cuda_output[i] << "\n";
      throw std::runtime_error("CUDA INT8 rowwise matvec mismatch");
    }
  }

  cubulate::cuda::DeviceBuffer output_buffer(2U * sizeof(float), 0);
  const auto cuda_into = cubulate::cuda::int8_rowwise_matvec_f32_device_into(
      weight_buffer, row_scale_buffer, kRows, kCols, input_buffer, activation.scale, output_buffer,
      2);
  expect(cuda_into.output_count == 2, "unexpected CUDA INT8 matvec into output count");
  expect(cuda_into.output_bytes == 2U * sizeof(float), "unexpected CUDA INT8 matvec into bytes");

  std::vector<float> cuda_into_output(cuda_into.output_count);
  output_buffer.copy_to_host(cuda_into_output.data(), cuda_into.output_bytes);
  for (std::size_t i = 0; i < cuda_into_output.size(); ++i) {
    if (std::fabs(cuda_into_output[i] - cpu.output[i]) > 0.000001F) {
      std::cerr << "CUDA INT8 rowwise matvec into mismatch at row " << i
                << ": cpu=" << cpu.output[i] << " cuda=" << cuda_into_output[i] << "\n";
      throw std::runtime_error("CUDA INT8 rowwise matvec into mismatch");
    }
  }

  cubulate::cuda::DeviceBuffer f32_input_buffer(input.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer device_quant_input_buffer(input.size(), 0);
  const auto partial_count =
      cubulate::cuda::symmetric_int8_quantize_partial_count(static_cast<std::uint64_t>(input.size()));
  cubulate::cuda::DeviceBuffer device_partials(partial_count * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer device_scale_buffer(sizeof(float) + sizeof(std::int32_t), 0);
  cubulate::cuda::DeviceBuffer device_scale_output_buffer(
      static_cast<std::size_t>(kRows) * sizeof(float), 0);
  f32_input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));
  cubulate::cuda::CudaQuantizeF32ToInt8IntoResult device_quant;
  cubulate::cuda::CudaInt8RowwiseMatvecIntoResult device_projection;
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    device_quant = cubulate::cuda::quantize_f32_to_int8_symmetric_device_scale_into(
        f32_input_buffer, device_quant_input_buffer, device_partials, device_scale_buffer,
        static_cast<std::uint64_t>(input.size()));
    device_projection = cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
        weight_buffer, row_scale_buffer, kRows, kCols, device_quant_input_buffer,
        device_scale_buffer, device_scale_output_buffer, kRows);
  }
  expect(device_quant.scale_device_resident,
         "device-scale activation quantization should retain the scale on device");
  expect(device_projection.input_scale_device_resident,
         "device-scale matvec should consume the scale on device");
  float device_scale = 0.0F;
  device_scale_buffer.copy_to_host(&device_scale, sizeof(device_scale));
  expect(std::fabs(device_scale - activation.scale) <= 0.000001F,
         "unexpected device-scale matvec activation scale");
  std::vector<float> device_scale_output(kRows);
  device_scale_output_buffer.copy_to_host(device_scale_output.data(),
                                          device_scale_output.size() * sizeof(float));
  for (std::size_t i = 0; i < device_scale_output.size(); ++i) {
    if (std::fabs(device_scale_output[i] - cpu.output[i]) > 0.00001F) {
      throw std::runtime_error("CUDA device-scale rowwise matvec mismatch");
    }
  }

  cubulate::cuda::DeviceBuffer too_small_scale(3, 0);
  bool rejected_small_scale = false;
  try {
    (void)cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
        weight_buffer, row_scale_buffer, kRows, kCols, input_buffer, too_small_scale,
        device_scale_output_buffer, kRows);
  } catch (const std::exception&) {
    rejected_small_scale = true;
  }
  expect(rejected_small_scale, "device-scale rowwise matvec should reject too-small scale");

  std::cout << "cuda_int8_rowwise_matvec_kernel_ms=" << cuda.kernel_elapsed_ms << "\n";
}

void compare_cuda_int8_rowwise_batched_matmul() {
  constexpr std::uint64_t kBatch = 5;
  constexpr std::uint64_t kRows = 7;
  constexpr std::uint64_t kCols = 64;
  const auto weights = dense_f32_values(kRows, kCols);
  const auto packed = cubulate::runtime::repack_weights_to_int8_rowwise(weights, kRows, kCols);

  std::vector<std::int8_t> input_values;
  std::vector<float> input_scales;
  input_values.reserve(static_cast<std::size_t>(kBatch * kCols));
  input_scales.reserve(static_cast<std::size_t>(kBatch));
  std::vector<std::vector<float>> input_rows;
  input_rows.reserve(static_cast<std::size_t>(kBatch));
  for (std::uint64_t token = 0; token < kBatch; ++token) {
    std::vector<float> row(static_cast<std::size_t>(kCols));
    for (std::uint64_t col = 0; col < kCols; ++col) {
      row[static_cast<std::size_t>(col)] =
          static_cast<float>(static_cast<int>((token * 11 + col * 7) % 31) - 15) * 0.125F;
    }
    const auto quantized = cubulate::runtime::quantize_activation_to_int8(row);
    input_rows.push_back(row);
    input_values.insert(input_values.end(), quantized.values.begin(), quantized.values.end());
    input_scales.push_back(quantized.scale);
  }

  cubulate::cuda::DeviceBuffer weight_buffer(packed.values.size(), 0);
  cubulate::cuda::DeviceBuffer row_scale_buffer(packed.row_scales.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer input_buffer(input_values.size(), 0);
  cubulate::cuda::DeviceBuffer input_scale_buffer(input_scales.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer output_buffer(static_cast<std::size_t>(kBatch * kRows) * sizeof(float), 0);
  weight_buffer.copy_from_host(packed.values.data(), packed.values.size());
  row_scale_buffer.copy_from_host(packed.row_scales.data(),
                                  packed.row_scales.size() * sizeof(float));
  input_buffer.copy_from_host(input_values.data(), input_values.size());
  input_scale_buffer.copy_from_host(input_scales.data(), input_scales.size() * sizeof(float));

  const auto result = cubulate::cuda::int8_rowwise_batched_matmul_f32_device_scale_into(
      weight_buffer, row_scale_buffer, kRows, kCols, input_buffer, input_scale_buffer, kBatch,
      output_buffer);
  expect(result.batch == kBatch && result.rows == kRows && result.cols == kCols,
         "unexpected CUDA batched matmul shape");
  expect(result.input_bytes == input_values.size(), "unexpected CUDA batched matmul input bytes");
  expect(result.output_bytes == kBatch * kRows * sizeof(float),
         "unexpected CUDA batched matmul output bytes");

  std::vector<float> actual(static_cast<std::size_t>(kBatch * kRows));
  output_buffer.copy_to_host(actual.data(), actual.size() * sizeof(float));
  for (std::uint64_t token = 0; token < kBatch; ++token) {
    const auto quantized = cubulate::runtime::quantize_activation_to_int8(input_rows[token]);
    const auto expected = cubulate::runtime::matvec_int8_rowwise(packed, quantized, kRows);
    for (std::uint64_t row = 0; row < kRows; ++row) {
      const auto index = static_cast<std::size_t>(token * kRows + row);
      if (std::fabs(actual[index] - expected.output[static_cast<std::size_t>(row)]) > 0.00001F) {
        throw std::runtime_error("CUDA INT8 batched rowwise matmul mismatch");
      }
    }
  }

  constexpr std::uint64_t kFirstRows = 3;
  constexpr std::uint64_t kSecondRows = kRows - kFirstRows;
  cubulate::cuda::DeviceBuffer first_output_buffer(
      static_cast<std::size_t>(kBatch * kFirstRows) * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer second_output_buffer(
      static_cast<std::size_t>(kBatch * kSecondRows) * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer accumulator_buffer(
      static_cast<std::size_t>(kBatch * kRows) * sizeof(std::int32_t), 0);
  (void)cubulate::cuda::int8_rowwise_batched_matmul_f32_device_scale_scatter2_into(
      weight_buffer, row_scale_buffer, kRows, kCols, input_buffer, input_scale_buffer, kBatch,
      kFirstRows, kSecondRows, first_output_buffer, second_output_buffer, accumulator_buffer);
  std::vector<float> first_actual(static_cast<std::size_t>(kBatch * kFirstRows));
  std::vector<float> second_actual(static_cast<std::size_t>(kBatch * kSecondRows));
  first_output_buffer.copy_to_host(first_actual.data(), first_actual.size() * sizeof(float));
  second_output_buffer.copy_to_host(second_actual.data(), second_actual.size() * sizeof(float));
  for (std::uint64_t token = 0; token < kBatch; ++token) {
    for (std::uint64_t row = 0; row < kRows; ++row) {
      const auto expected = actual[static_cast<std::size_t>(token * kRows + row)];
      const auto observed = row < kFirstRows
                                ? first_actual[static_cast<std::size_t>(token * kFirstRows + row)]
                                : second_actual[static_cast<std::size_t>(
                                      token * kSecondRows + row - kFirstRows)];
      if (std::fabs(observed - expected) > 0.00001F) {
        throw std::runtime_error("CUDA INT8 batched scatter2 matmul mismatch");
      }
    }
  }
  std::cout << "cuda_int8_rowwise_batched_matmul_kernel_ms=" << result.kernel_elapsed_ms << "\n";
}

void benchmark_cuda_int8_rowwise_batched_matmul_qwen_geometry() {
  constexpr std::uint64_t kBatch = 246;
  constexpr std::uint64_t kRows = 2048;
  constexpr std::uint64_t kCols = 2560;
  std::vector<std::int8_t> weights(static_cast<std::size_t>(kRows * kCols));
  std::vector<float> row_scales(static_cast<std::size_t>(kRows), 0.0078125F);
  std::vector<std::int8_t> input(static_cast<std::size_t>(kBatch * kCols));
  std::vector<float> input_scales(static_cast<std::size_t>(kBatch), 0.015625F);
  for (std::size_t i = 0; i < weights.size(); ++i) {
    weights[i] = static_cast<std::int8_t>(static_cast<int>(i % 17U) - 8);
  }
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<std::int8_t>(static_cast<int>(i % 13U) - 6);
  }
  cubulate::cuda::DeviceBuffer weight_buffer(weights.size(), 0);
  cubulate::cuda::DeviceBuffer row_scale_buffer(row_scales.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer input_buffer(input.size(), 0);
  cubulate::cuda::DeviceBuffer input_scale_buffer(input_scales.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer output_buffer(static_cast<std::size_t>(kBatch * kRows) * sizeof(float), 0);
  weight_buffer.copy_from_host(weights.data(), weights.size());
  row_scale_buffer.copy_from_host(row_scales.data(), row_scales.size() * sizeof(float));
  input_buffer.copy_from_host(input.data(), input.size());
  input_scale_buffer.copy_from_host(input_scales.data(), input_scales.size() * sizeof(float));
  cubulate::cuda::CudaInt8RowwiseBatchedMatmulIntoResult result;
  {
    cubulate::cuda::ScopedKernelTiming timing(true);
    result = cubulate::cuda::int8_rowwise_batched_matmul_f32_device_scale_into(
        weight_buffer, row_scale_buffer, kRows, kCols, input_buffer, input_scale_buffer, kBatch,
        output_buffer);
  }
  std::cout << "cuda_int8_rowwise_batched_qwen_geometry_kernel_ms=" << result.kernel_elapsed_ms
            << "\n";
}

void compare_cuda_int4_rowwise_matvec() {
  constexpr std::uint64_t kRows = 4;
  constexpr std::uint64_t kCols = 8;
  constexpr float kInputScale = 0.03125F;
  cubulate::runtime::Int8WeightMatrix source;
  source.format = "ExecW8A8RowwiseSymmetric";
  source.rows = kRows;
  source.cols = kCols;
  source.values = {
      -127, -96, -64, -32, -1, 0, 31, 63, 127, 96, 64, 32,  1,  -1,  -31, -63,
      -17,  -9,  -8,  -7,  7,  8, 9,  17, 3,   -3, 12, -12, 27, -27, 55,  -55,
  };
  source.row_scales = {0.015F, 0.02F, 0.03F, 0.04F};
  const std::vector<std::int8_t> input = {11, -9, 7, -5, 3, -1, 13, -15};
  const auto packed = cubulate::runtime::repack_int8_rowwise_weights_to_int4(source);
  expect(packed.format == "ExecW4A8RowwiseSymmetric", "unexpected packed INT4 format");
  expect(packed.values.size() == static_cast<std::size_t>(kRows * kCols / 2U),
         "unexpected packed INT4 byte count");

  std::vector<float> expected(static_cast<std::size_t>(kRows));
  for (std::uint64_t row = 0; row < kRows; ++row) {
    std::int32_t accumulator = 0;
    for (std::uint64_t col = 0; col < kCols; ++col) {
      const auto packed_col = 2U * (col / 4U) + (col & 1U);
      const auto packed_byte = static_cast<std::uint8_t>(
          packed.values[static_cast<std::size_t>(row * (kCols / 2U) + packed_col)]);
      const auto nibble = static_cast<std::int32_t>((packed_byte >> ((col & 2U) * 2U)) & 0x0FU);
      const auto weight = (nibble ^ 0x8) - 0x8;
      accumulator += weight * static_cast<std::int32_t>(input[static_cast<std::size_t>(col)]);
    }
    expected[static_cast<std::size_t>(row)] = static_cast<float>(accumulator) *
                                              packed.row_scales[static_cast<std::size_t>(row)] *
                                              kInputScale;
  }

  cubulate::cuda::DeviceBuffer weight_buffer(packed.values.size(), 0);
  cubulate::cuda::DeviceBuffer row_scale_buffer(packed.row_scales.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer input_buffer(input.size(), 0);
  cubulate::cuda::DeviceBuffer output_buffer(expected.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer device_scale_buffer(sizeof(float) + sizeof(std::int32_t), 0);
  weight_buffer.copy_from_host(packed.values.data(), packed.values.size());
  row_scale_buffer.copy_from_host(packed.row_scales.data(),
                                  packed.row_scales.size() * sizeof(float));
  input_buffer.copy_from_host(input.data(), input.size());
  const std::int32_t input_sum = std::accumulate(input.begin(), input.end(), std::int32_t{0});
  struct DeviceScaleAndSum {
    float scale;
    std::int32_t sum;
  };
  const DeviceScaleAndSum scale_and_sum{kInputScale, input_sum};
  device_scale_buffer.copy_from_host(&scale_and_sum, sizeof(scale_and_sum));

  const auto host_scale = cubulate::cuda::int8_rowwise_matvec_f32_device_into(
      weight_buffer, row_scale_buffer, kRows, kCols, input_buffer, kInputScale, output_buffer,
      expected.size());
  expect(host_scale.weight_value_bytes == packed.values.size(),
         "unexpected CUDA INT4 weight bytes");
  std::vector<float> output(expected.size());
  output_buffer.copy_to_host(output.data(), output.size() * sizeof(float));
  for (std::size_t row = 0; row < output.size(); ++row) {
    if (std::fabs(output[row] - expected[row]) > 0.000001F) {
      throw std::runtime_error("CUDA INT4 host-scale rowwise matvec mismatch");
    }
  }

  const auto device_scale = cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
      weight_buffer, row_scale_buffer, kRows, kCols, input_buffer, device_scale_buffer,
      output_buffer, expected.size());
  expect(device_scale.input_scale_device_resident,
         "CUDA INT4 device-scale matvec should retain the scale on device");
  output_buffer.copy_to_host(output.data(), output.size() * sizeof(float));
  for (std::size_t row = 0; row < output.size(); ++row) {
    if (std::fabs(output[row] - expected[row]) > 0.000001F) {
      throw std::runtime_error("CUDA INT4 device-scale rowwise matvec mismatch");
    }
  }
}

void compare_cuda_int4_rowwise_non_vector_width() {
  constexpr std::uint64_t kRows = 3;
  constexpr std::uint64_t kCols = 6;
  constexpr float kInputScale = 0.0625F;
  cubulate::runtime::Int8WeightMatrix source;
  source.format = "ExecW8A8RowwiseSymmetric";
  source.rows = kRows;
  source.cols = kCols;
  source.values = {
      -127, -63, -31, -1, 17, 63, 127, 95, 31, 7, -9, -55, -91, -7, 13, 39, 71, 101,
  };
  source.row_scales = {0.015F, 0.025F, 0.035F};
  const std::vector<std::int8_t> input = {11, -9, 7, -5, 3, -1};
  const auto packed = cubulate::runtime::repack_int8_rowwise_weights_to_int4(source);
  const auto packed_row_bytes = ((kCols + 3U) / 4U) * 2U;
  expect(packed.values.size() == static_cast<std::size_t>(kRows * packed_row_bytes),
         "unexpected CUDA non-vector INT4 byte count");

  std::vector<float> expected(static_cast<std::size_t>(kRows));
  for (std::uint64_t row = 0; row < kRows; ++row) {
    std::int32_t accumulator = 0;
    for (std::uint64_t col = 0; col < kCols; ++col) {
      const auto packed_col = 2U * (col / 4U) + (col & 1U);
      const auto packed_byte = static_cast<std::uint8_t>(
          packed.values[static_cast<std::size_t>(row * packed_row_bytes + packed_col)]);
      const auto nibble = static_cast<std::int32_t>((packed_byte >> ((col & 2U) * 2U)) & 0x0FU);
      accumulator +=
          ((nibble ^ 0x8) - 0x8) * static_cast<std::int32_t>(input[static_cast<std::size_t>(col)]);
    }
    expected[static_cast<std::size_t>(row)] = static_cast<float>(accumulator) *
                                              packed.row_scales[static_cast<std::size_t>(row)] *
                                              kInputScale;
  }

  cubulate::cuda::DeviceBuffer weight_buffer(packed.values.size(), 0);
  cubulate::cuda::DeviceBuffer row_scale_buffer(packed.row_scales.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer input_buffer(input.size(), 0);
  cubulate::cuda::DeviceBuffer output_buffer(expected.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer device_scale_buffer(sizeof(float) + sizeof(std::int32_t), 0);
  weight_buffer.copy_from_host(packed.values.data(), packed.values.size());
  row_scale_buffer.copy_from_host(packed.row_scales.data(),
                                  packed.row_scales.size() * sizeof(float));
  input_buffer.copy_from_host(input.data(), input.size());
  struct DeviceScaleAndSum {
    float scale;
    std::int32_t sum;
  };
  const DeviceScaleAndSum scale_and_sum{
      kInputScale, std::accumulate(input.begin(), input.end(), std::int32_t{0})};
  device_scale_buffer.copy_from_host(&scale_and_sum, sizeof(scale_and_sum));

  (void)cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
      weight_buffer, row_scale_buffer, kRows, kCols, input_buffer, device_scale_buffer,
      output_buffer, expected.size());
  std::vector<float> output(expected.size());
  output_buffer.copy_to_host(output.data(), output.size() * sizeof(float));
  for (std::size_t row = 0; row < output.size(); ++row) {
    if (std::fabs(output[row] - expected[row]) > 0.000001F) {
      throw std::runtime_error("CUDA non-vector INT4 device-scale rowwise matvec mismatch");
    }
  }
}

void compare_cuda_int8_rowwise_repack_to_int4() {
  constexpr std::uint64_t kRows = 5;
  constexpr std::uint64_t kCols = 1027;
  cubulate::runtime::Int8WeightMatrix source;
  source.format = "ExecW8A8RowwiseSymmetric";
  source.rows = kRows;
  source.cols = kCols;
  source.values.resize(static_cast<std::size_t>(kRows * kCols));
  source.row_scales = {0.015F, 0.03125F, 0.0078125F, 0.125F, 0.5F};
  for (std::uint64_t row = 0; row < kRows; ++row) {
    for (std::uint64_t col = 0; col < kCols; ++col) {
      source.values[static_cast<std::size_t>(row * kCols + col)] =
          static_cast<std::int8_t>(static_cast<int>((row * 29U + col * 17U) % 255U) - 127);
    }
  }
  for (std::uint64_t col = 0; col < kCols; ++col) {
    source.values[static_cast<std::size_t>((kRows - 1U) * kCols + col)] = 0;
  }
  const auto expected = cubulate::runtime::repack_int8_rowwise_weights_to_int4(source);

  cubulate::cuda::DeviceBuffer source_values(source.values.size(), 0);
  cubulate::cuda::DeviceBuffer source_row_scales(source.row_scales.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer packed_values(expected.values.size(), 0);
  cubulate::cuda::DeviceBuffer packed_row_scales(expected.row_scales.size() * sizeof(float), 0);
  source_values.copy_from_host(source.values.data(), source.values.size());
  source_row_scales.copy_from_host(source.row_scales.data(),
                                   source.row_scales.size() * sizeof(float));

  cubulate::cuda::CudaInt8RowwiseRepackToInt4IntoResult conversion;
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    conversion = cubulate::cuda::int8_rowwise_repack_to_int4_device_into(
        source_values, source_row_scales, kRows, kCols, packed_values, packed_row_scales);
  }
  expect(conversion.rows == kRows && conversion.cols == kCols,
         "unexpected CUDA INT8-to-INT4 repack dimensions");
  expect(conversion.source_weight_value_bytes == source.values.size(),
         "unexpected CUDA INT8-to-INT4 source weight bytes");
  expect(conversion.packed_weight_value_bytes == expected.values.size(),
         "unexpected CUDA INT8-to-INT4 packed weight bytes");
  expect(conversion.packed_row_scale_bytes == expected.row_scales.size() * sizeof(float),
         "unexpected CUDA INT8-to-INT4 packed scale bytes");

  std::vector<std::int8_t> actual_values(expected.values.size());
  std::vector<float> actual_scales(expected.row_scales.size());
  packed_values.copy_to_host(actual_values.data(), actual_values.size());
  packed_row_scales.copy_to_host(actual_scales.data(), actual_scales.size() * sizeof(float));
  if (!std::equal(actual_values.begin(), actual_values.end(), expected.values.begin())) {
    throw std::runtime_error("CUDA INT8-to-INT4 packed values mismatch");
  }
  for (std::size_t row = 0; row < actual_scales.size(); ++row) {
    if (std::fabs(actual_scales[row] - expected.row_scales[row]) > 0.0000001F) {
      throw std::runtime_error("CUDA INT8-to-INT4 packed row scales mismatch");
    }
  }
}

void compare_cuda_int8_rowwise_warp_per_row_matvec() {
  constexpr std::uint64_t kRows = 2048;
  constexpr std::uint64_t kCols = 1024;
  constexpr float kInputScale = 0.03125F;

  std::vector<std::int8_t> weights(static_cast<std::size_t>(kRows * kCols));
  std::vector<std::int8_t> input(static_cast<std::size_t>(kCols));
  std::vector<float> row_scales(static_cast<std::size_t>(kRows));
  std::vector<float> expected(static_cast<std::size_t>(kRows));
  for (std::uint64_t col = 0; col < kCols; ++col) {
    input[static_cast<std::size_t>(col)] =
        static_cast<std::int8_t>(static_cast<int>((col * 7U) % 23U) - 11);
  }
  for (std::uint64_t row = 0; row < kRows; ++row) {
    row_scales[static_cast<std::size_t>(row)] = 0.001F + static_cast<float>(row % 7U) * 0.00025F;
    std::int32_t accumulator = 0;
    for (std::uint64_t col = 0; col < kCols; ++col) {
      const auto value =
          static_cast<std::int8_t>(static_cast<int>((row * 11U + col * 5U) % 127U) - 63);
      weights[static_cast<std::size_t>(row * kCols + col)] = value;
      accumulator += static_cast<std::int32_t>(value) *
                     static_cast<std::int32_t>(input[static_cast<std::size_t>(col)]);
    }
    expected[static_cast<std::size_t>(row)] =
        static_cast<float>(accumulator) * row_scales[static_cast<std::size_t>(row)] * kInputScale;
  }

  cubulate::cuda::DeviceBuffer weight_buffer(weights.size(), 0);
  cubulate::cuda::DeviceBuffer row_scale_buffer(row_scales.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer input_buffer(input.size(), 0);
  cubulate::cuda::DeviceBuffer output_buffer(expected.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer device_scale_buffer(sizeof(float) + sizeof(std::int32_t), 0);
  weight_buffer.copy_from_host(weights.data(), weights.size());
  row_scale_buffer.copy_from_host(row_scales.data(), row_scales.size() * sizeof(float));
  input_buffer.copy_from_host(input.data(), input.size());
  device_scale_buffer.copy_from_host(&kInputScale, sizeof(kInputScale));

  const auto host_scale = cubulate::cuda::int8_rowwise_matvec_f32_device_into(
      weight_buffer, row_scale_buffer, kRows, kCols, input_buffer, kInputScale, output_buffer,
      expected.size());
  expect(host_scale.output_count == expected.size(),
         "unexpected warp-per-row host-scale matvec output count");
  std::vector<float> output(expected.size());
  output_buffer.copy_to_host(output.data(), output.size() * sizeof(float));
  for (std::size_t row = 0; row < output.size(); ++row) {
    if (std::fabs(output[row] - expected[row]) > 0.0001F) {
      throw std::runtime_error("CUDA warp-per-row host-scale matvec mismatch");
    }
  }

  const auto device_scale = cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
      weight_buffer, row_scale_buffer, kRows, kCols, input_buffer, device_scale_buffer,
      output_buffer, expected.size());
  expect(device_scale.input_scale_device_resident,
         "warp-per-row device-scale matvec should retain the input scale on device");
  output_buffer.copy_to_host(output.data(), output.size() * sizeof(float));
  for (std::size_t row = 0; row < output.size(); ++row) {
    if (std::fabs(output[row] - expected[row]) > 0.0001F) {
      throw std::runtime_error("CUDA warp-per-row device-scale matvec mismatch");
    }
  }

  std::vector<float> addend(expected.size());
  std::vector<float> expected_with_addend(expected.size());
  for (std::size_t row = 0; row < addend.size(); ++row) {
    addend[row] = static_cast<float>(static_cast<int>(row % 19U) - 9) * 0.03125F;
    expected_with_addend[row] = expected[row] + addend[row];
  }
  cubulate::cuda::DeviceBuffer addend_buffer(addend.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer add_output_buffer(expected.size() * sizeof(float), 0);
  addend_buffer.copy_from_host(addend.data(), addend.size() * sizeof(float));
  const auto fused_add = cubulate::cuda::int8_rowwise_matvec_f32_device_scale_add_into(
      weight_buffer, row_scale_buffer, kRows, kCols, input_buffer, device_scale_buffer,
      addend_buffer, add_output_buffer, expected.size());
  expect(fused_add.input_scale_device_resident,
         "warp-per-row fused add matvec should retain the input scale on device");
  add_output_buffer.copy_to_host(output.data(), output.size() * sizeof(float));
  for (std::size_t row = 0; row < output.size(); ++row) {
    if (std::fabs(output[row] - expected_with_addend[row]) > 0.0001F) {
      throw std::runtime_error("CUDA warp-per-row fused add matvec mismatch");
    }
  }

  std::cout << "cuda_int8_rowwise_warp_per_row_kernel_ms=" << host_scale.kernel_elapsed_ms << "\n";
}

void compare_cuda_int8_rowwise_dual_matvec() {
  constexpr std::uint64_t kRows = 3;
  constexpr std::uint64_t kCols = 8;
  const std::vector<float> first_weights = {
      0.5F, -1.0F, 1.5F,  -2.0F, 0.75F, -0.25F, 1.25F, -1.5F, 4.0F,  -3.0F, 2.0F,   -1.0F,
      0.5F, -0.5F, 0.25F, 1.0F,  -1.5F, 0.0F,   0.25F, 2.0F,  -2.5F, 1.0F,  -0.75F, 0.5F,
  };
  const std::vector<float> second_weights = {
      -0.25F, 0.5F,  -0.75F, 1.0F,   -1.25F, 1.5F, -1.75F, 2.0F, 1.5F,  -1.0F, 0.5F,  -0.25F,
      0.125F, -0.5F, 0.75F,  -1.25F, 0.25F,  1.0F, -1.5F,  2.0F, -0.5F, 0.75F, -1.0F, 1.25F,
  };
  const std::vector<float> input = {0.25F, -0.5F, 0.75F, -1.25F, 0.5F, -0.25F, 1.0F, -0.75F};

  const auto first_packed =
      cubulate::runtime::repack_weights_to_int8_rowwise(first_weights, kRows, kCols);
  const auto second_packed =
      cubulate::runtime::repack_weights_to_int8_rowwise(second_weights, kRows, kCols);
  const auto activation = cubulate::runtime::quantize_activation_to_int8(input);
  const auto first_cpu = cubulate::runtime::matvec_int8_rowwise(first_packed, activation, kRows);
  const auto second_cpu = cubulate::runtime::matvec_int8_rowwise(second_packed, activation, kRows);

  cubulate::cuda::DeviceBuffer first_weight_buffer(first_packed.values.size(), 0);
  first_weight_buffer.copy_from_host(first_packed.values.data(), first_packed.values.size());
  cubulate::cuda::DeviceBuffer first_row_scale_buffer(first_packed.row_scales.size() * sizeof(float),
                                                  0);
  first_row_scale_buffer.copy_from_host(first_packed.row_scales.data(),
                                        first_packed.row_scales.size() * sizeof(float));
  cubulate::cuda::DeviceBuffer second_weight_buffer(second_packed.values.size(), 0);
  second_weight_buffer.copy_from_host(second_packed.values.data(), second_packed.values.size());
  cubulate::cuda::DeviceBuffer second_row_scale_buffer(second_packed.row_scales.size() * sizeof(float),
                                                   0);
  second_row_scale_buffer.copy_from_host(second_packed.row_scales.data(),
                                         second_packed.row_scales.size() * sizeof(float));
  cubulate::cuda::DeviceBuffer input_buffer(activation.values.size(), 0);
  input_buffer.copy_from_host(activation.values.data(), activation.values.size());

  cubulate::cuda::DeviceBuffer first_output_buffer(static_cast<std::size_t>(kRows) * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer second_output_buffer(static_cast<std::size_t>(kRows) * sizeof(float), 0);
  const auto cuda = cubulate::cuda::int8_rowwise_dual_matvec_f32_device_into(
      first_weight_buffer, first_row_scale_buffer, second_weight_buffer, second_row_scale_buffer,
      kRows, kCols, input_buffer, activation.scale, first_output_buffer, second_output_buffer,
      kRows);
  expect(cuda.rows == kRows, "unexpected CUDA INT8 dual matvec rows");
  expect(cuda.cols == kCols, "unexpected CUDA INT8 dual matvec cols");
  expect(cuda.output_count == static_cast<std::size_t>(kRows),
         "unexpected CUDA INT8 dual matvec output count");
  expect(cuda.first_weight_value_bytes == first_packed.values.size(),
         "unexpected CUDA INT8 dual first weight bytes");
  expect(cuda.second_weight_value_bytes == second_packed.values.size(),
         "unexpected CUDA INT8 dual second weight bytes");
  expect(cuda.first_row_scale_bytes == first_packed.row_scales.size() * sizeof(float),
         "unexpected CUDA INT8 dual first row scale bytes");
  expect(cuda.second_row_scale_bytes == second_packed.row_scales.size() * sizeof(float),
         "unexpected CUDA INT8 dual second row scale bytes");
  expect(cuda.input_bytes == activation.values.size(), "unexpected CUDA INT8 dual input bytes");
  expect(cuda.first_output_bytes == static_cast<std::size_t>(kRows) * sizeof(float),
         "unexpected CUDA INT8 dual first output bytes");
  expect(cuda.second_output_bytes == static_cast<std::size_t>(kRows) * sizeof(float),
         "unexpected CUDA INT8 dual second output bytes");

  std::vector<float> first_cuda(cuda.output_count);
  std::vector<float> second_cuda(cuda.output_count);
  first_output_buffer.copy_to_host(first_cuda.data(), cuda.first_output_bytes);
  second_output_buffer.copy_to_host(second_cuda.data(), cuda.second_output_bytes);
  for (std::size_t i = 0; i < first_cpu.output.size(); ++i) {
    if (std::fabs(first_cuda[i] - first_cpu.output[i]) > 0.000001F) {
      std::cerr << "CUDA INT8 dual first matvec mismatch at row " << i
                << ": cpu=" << first_cpu.output[i] << " cuda=" << first_cuda[i] << "\n";
      throw std::runtime_error("CUDA INT8 dual first matvec mismatch");
    }
    if (std::fabs(second_cuda[i] - second_cpu.output[i]) > 0.000001F) {
      std::cerr << "CUDA INT8 dual second matvec mismatch at row " << i
                << ": cpu=" << second_cpu.output[i] << " cuda=" << second_cuda[i] << "\n";
      throw std::runtime_error("CUDA INT8 dual second matvec mismatch");
    }
  }

  cubulate::cuda::DeviceBuffer first_limited_output_buffer(2U * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer second_limited_output_buffer(2U * sizeof(float), 0);
  const auto cuda_limited = cubulate::cuda::int8_rowwise_dual_matvec_f32_device_into(
      first_weight_buffer, first_row_scale_buffer, second_weight_buffer, second_row_scale_buffer,
      kRows, kCols, input_buffer, activation.scale, first_limited_output_buffer,
      second_limited_output_buffer, 2);
  expect(cuda_limited.output_count == 2, "unexpected CUDA INT8 dual limited output count");
  expect(cuda_limited.first_output_bytes == 2U * sizeof(float),
         "unexpected CUDA INT8 dual limited first output bytes");
  expect(cuda_limited.second_output_bytes == 2U * sizeof(float),
         "unexpected CUDA INT8 dual limited second output bytes");

  std::vector<float> first_limited(cuda_limited.output_count);
  std::vector<float> second_limited(cuda_limited.output_count);
  first_limited_output_buffer.copy_to_host(first_limited.data(), cuda_limited.first_output_bytes);
  second_limited_output_buffer.copy_to_host(second_limited.data(),
                                            cuda_limited.second_output_bytes);
  for (std::size_t i = 0; i < first_limited.size(); ++i) {
    if (std::fabs(first_limited[i] - first_cpu.output[i]) > 0.000001F) {
      std::cerr << "CUDA INT8 dual limited first matvec mismatch at row " << i
                << ": cpu=" << first_cpu.output[i] << " cuda=" << first_limited[i] << "\n";
      throw std::runtime_error("CUDA INT8 dual limited first matvec mismatch");
    }
    if (std::fabs(second_limited[i] - second_cpu.output[i]) > 0.000001F) {
      std::cerr << "CUDA INT8 dual limited second matvec mismatch at row " << i
                << ": cpu=" << second_cpu.output[i] << " cuda=" << second_limited[i] << "\n";
      throw std::runtime_error("CUDA INT8 dual limited second matvec mismatch");
    }
  }

  cubulate::cuda::DeviceBuffer f32_input_buffer(input.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer device_quant_input_buffer(input.size(), 0);
  const auto partial_count =
      cubulate::cuda::symmetric_int8_quantize_partial_count(static_cast<std::uint64_t>(input.size()));
  cubulate::cuda::DeviceBuffer device_partials(partial_count * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer device_scale_buffer(sizeof(float) + sizeof(std::int32_t), 0);
  cubulate::cuda::DeviceBuffer device_first_output_buffer(
      static_cast<std::size_t>(kRows) * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer device_second_output_buffer(
      static_cast<std::size_t>(kRows) * sizeof(float), 0);
  f32_input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));
  cubulate::cuda::CudaInt8RowwiseDualMatvecIntoResult device_dual;
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    (void)cubulate::cuda::quantize_f32_to_int8_symmetric_device_scale_into(
        f32_input_buffer, device_quant_input_buffer, device_partials, device_scale_buffer,
        static_cast<std::uint64_t>(input.size()));
    device_dual = cubulate::cuda::int8_rowwise_dual_matvec_f32_device_scale_into(
        first_weight_buffer, first_row_scale_buffer, second_weight_buffer, second_row_scale_buffer,
        kRows, kCols, device_quant_input_buffer, device_scale_buffer, device_first_output_buffer,
        device_second_output_buffer, kRows);
  }
  expect(device_dual.input_scale_device_resident,
         "device-scale dual matvec should consume the scale on device");
  std::vector<float> device_first_output(kRows);
  std::vector<float> device_second_output(kRows);
  device_first_output_buffer.copy_to_host(device_first_output.data(),
                                          device_first_output.size() * sizeof(float));
  device_second_output_buffer.copy_to_host(device_second_output.data(),
                                           device_second_output.size() * sizeof(float));
  for (std::size_t i = 0; i < device_first_output.size(); ++i) {
    if (std::fabs(device_first_output[i] - first_cpu.output[i]) > 0.00001F ||
        std::fabs(device_second_output[i] - second_cpu.output[i]) > 0.00001F) {
      throw std::runtime_error("CUDA device-scale dual matvec mismatch");
    }
  }

  constexpr std::uint64_t kPrefixSecondRows = kRows - 1;
  cubulate::cuda::DeviceBuffer prefix_first_output_buffer(
      static_cast<std::size_t>(kRows) * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer prefix_second_output_buffer(
      static_cast<std::size_t>(kPrefixSecondRows) * sizeof(float), 0);
  const auto prefix_dual = cubulate::cuda::int8_rowwise_prefix_dual_matvec_f32_device_scale_into(
      first_weight_buffer, first_row_scale_buffer, kRows, second_weight_buffer,
      second_row_scale_buffer, kPrefixSecondRows, kCols, input_buffer, device_scale_buffer,
      prefix_first_output_buffer, prefix_second_output_buffer);
  expect(prefix_dual.first_output_count == static_cast<std::size_t>(kRows),
         "unexpected CUDA prefix dual first output count");
  expect(prefix_dual.second_output_count == static_cast<std::size_t>(kPrefixSecondRows),
         "unexpected CUDA prefix dual second output count");
  std::vector<float> prefix_first_output(kRows);
  std::vector<float> prefix_second_output(kPrefixSecondRows);
  prefix_first_output_buffer.copy_to_host(prefix_first_output.data(),
                                          prefix_first_output.size() * sizeof(float));
  prefix_second_output_buffer.copy_to_host(prefix_second_output.data(),
                                           prefix_second_output.size() * sizeof(float));
  for (std::size_t i = 0; i < prefix_first_output.size(); ++i) {
    if (std::fabs(prefix_first_output[i] - first_cpu.output[i]) > 0.00001F) {
      throw std::runtime_error("CUDA prefix dual first matvec mismatch");
    }
  }
  for (std::size_t i = 0; i < prefix_second_output.size(); ++i) {
    if (std::fabs(prefix_second_output[i] - second_cpu.output[i]) > 0.00001F) {
      throw std::runtime_error("CUDA prefix dual second matvec mismatch");
    }
  }

  std::cout << "cuda_int8_rowwise_dual_matvec_kernel_ms=" << cuda.kernel_elapsed_ms << "\n";
}

void compare_cuda_int8_rowwise_small_warp_dual_matvec() {
  // Match the production Qwen3.5 alpha/beta shape. The generic dual route
  // deliberately keeps this narrow, wide shape on one thread per row, while
  // the forced API below assigns one warp to each row.
  constexpr std::uint64_t kRows = 32;
  constexpr std::uint64_t kCols = 2560;
  constexpr float kInputScale = 0.03125F;
  std::vector<std::int8_t> first_weights(static_cast<std::size_t>(kRows * kCols));
  std::vector<std::int8_t> second_weights(static_cast<std::size_t>(kRows * kCols));
  std::vector<std::int8_t> input(static_cast<std::size_t>(kCols));
  std::vector<float> first_scales(static_cast<std::size_t>(kRows));
  std::vector<float> second_scales(static_cast<std::size_t>(kRows));
  std::vector<float> expected_first(static_cast<std::size_t>(kRows));
  std::vector<float> expected_second(static_cast<std::size_t>(kRows));
  for (std::uint64_t col = 0; col < kCols; ++col) {
    input[static_cast<std::size_t>(col)] =
        static_cast<std::int8_t>(static_cast<int>((col * 7U) % 23U) - 11);
  }
  for (std::uint64_t row = 0; row < kRows; ++row) {
    first_scales[static_cast<std::size_t>(row)] = 0.001F + static_cast<float>(row % 5U) * 0.00025F;
    second_scales[static_cast<std::size_t>(row)] =
        0.00125F + static_cast<float>(row % 7U) * 0.00025F;
    std::int32_t first_accumulator = 0;
    std::int32_t second_accumulator = 0;
    for (std::uint64_t col = 0; col < kCols; ++col) {
      const auto first_value =
          static_cast<std::int8_t>(static_cast<int>((row * 11U + col * 5U) % 127U) - 63);
      const auto second_value =
          static_cast<std::int8_t>(static_cast<int>((row * 13U + col * 3U) % 127U) - 63);
      first_weights[static_cast<std::size_t>(row * kCols + col)] = first_value;
      second_weights[static_cast<std::size_t>(row * kCols + col)] = second_value;
      const auto input_value = static_cast<std::int32_t>(input[static_cast<std::size_t>(col)]);
      first_accumulator += static_cast<std::int32_t>(first_value) * input_value;
      second_accumulator += static_cast<std::int32_t>(second_value) * input_value;
    }
    expected_first[static_cast<std::size_t>(row)] = static_cast<float>(first_accumulator) *
                                                    first_scales[static_cast<std::size_t>(row)] *
                                                    kInputScale;
    expected_second[static_cast<std::size_t>(row)] = static_cast<float>(second_accumulator) *
                                                     second_scales[static_cast<std::size_t>(row)] *
                                                     kInputScale;
  }

  cubulate::cuda::DeviceBuffer first_weight_buffer(first_weights.size(), 0);
  cubulate::cuda::DeviceBuffer second_weight_buffer(second_weights.size(), 0);
  cubulate::cuda::DeviceBuffer first_scale_buffer(first_scales.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer second_scale_buffer(second_scales.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer input_buffer(input.size(), 0);
  cubulate::cuda::DeviceBuffer input_scale_buffer(sizeof(float), 0);
  cubulate::cuda::DeviceBuffer first_output_buffer(expected_first.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer second_output_buffer(expected_second.size() * sizeof(float), 0);
  first_weight_buffer.copy_from_host(first_weights.data(), first_weights.size());
  second_weight_buffer.copy_from_host(second_weights.data(), second_weights.size());
  first_scale_buffer.copy_from_host(first_scales.data(), first_scales.size() * sizeof(float));
  second_scale_buffer.copy_from_host(second_scales.data(), second_scales.size() * sizeof(float));
  input_buffer.copy_from_host(input.data(), input.size());
  input_scale_buffer.copy_from_host(&kInputScale, sizeof(kInputScale));

  cubulate::cuda::CudaInt8RowwiseDualMatvecIntoResult result;
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    result = cubulate::cuda::int8_rowwise_dual_matvec_f32_device_scale_into(
        first_weight_buffer, first_scale_buffer, second_weight_buffer, second_scale_buffer, kRows,
        kCols, input_buffer, input_scale_buffer, first_output_buffer, second_output_buffer,
        static_cast<std::size_t>(kRows));
  }
  expect(result.input_scale_device_resident, "small warp dual matvec should consume device scale");
  std::vector<float> actual_first(expected_first.size());
  std::vector<float> actual_second(expected_second.size());
  first_output_buffer.copy_to_host(actual_first.data(), actual_first.size() * sizeof(float));
  second_output_buffer.copy_to_host(actual_second.data(), actual_second.size() * sizeof(float));
  for (std::size_t row = 0; row < actual_first.size(); ++row) {
    if (std::fabs(actual_first[row] - expected_first[row]) > 0.0001F ||
        std::fabs(actual_second[row] - expected_second[row]) > 0.0001F) {
      throw std::runtime_error("CUDA small warp dual matvec mismatch");
    }
  }

  cubulate::cuda::DeviceBuffer forced_first_output_buffer(expected_first.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer forced_second_output_buffer(expected_second.size() * sizeof(float), 0);
  cubulate::cuda::CudaInt8RowwiseDualMatvecIntoResult forced_result;
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    forced_result = cubulate::cuda::int8_rowwise_dual_matvec_f32_device_scale_warp_per_row_into(
        first_weight_buffer, first_scale_buffer, second_weight_buffer, second_scale_buffer, kRows,
        kCols, input_buffer, input_scale_buffer, forced_first_output_buffer,
        forced_second_output_buffer, static_cast<std::size_t>(kRows));
  }
  expect(forced_result.input_scale_device_resident,
         "forced small warp dual matvec should consume device scale");
  std::vector<float> forced_first(expected_first.size());
  std::vector<float> forced_second(expected_second.size());
  forced_first_output_buffer.copy_to_host(forced_first.data(), forced_first.size() * sizeof(float));
  forced_second_output_buffer.copy_to_host(forced_second.data(),
                                           forced_second.size() * sizeof(float));
  for (std::size_t row = 0; row < forced_first.size(); ++row) {
    if (std::fabs(forced_first[row] - expected_first[row]) > 0.0001F ||
        std::fabs(forced_second[row] - expected_second[row]) > 0.0001F ||
        std::fabs(forced_first[row] - actual_first[row]) > 0.000001F ||
        std::fabs(forced_second[row] - actual_second[row]) > 0.000001F) {
      throw std::runtime_error("CUDA forced small warp dual matvec mismatch");
    }
  }
}

void compare_cuda_int8_rowwise_dual_silu_matvec() {
  constexpr std::uint64_t kRows = 1024;
  constexpr std::uint64_t kCols = 256;
  constexpr float kInputScale = 0.03125F;
  std::vector<std::int8_t> first_weights(static_cast<std::size_t>(kRows * kCols));
  std::vector<std::int8_t> second_weights(static_cast<std::size_t>(kRows * kCols));
  std::vector<std::int8_t> input(static_cast<std::size_t>(kCols));
  std::vector<float> first_scales(static_cast<std::size_t>(kRows));
  std::vector<float> second_scales(static_cast<std::size_t>(kRows));
  std::vector<float> expected_fused(static_cast<std::size_t>(kRows));
  for (std::uint64_t col = 0; col < kCols; ++col) {
    input[static_cast<std::size_t>(col)] =
        static_cast<std::int8_t>(static_cast<int>((col * 7U) % 23U) - 11);
  }
  for (std::uint64_t row = 0; row < kRows; ++row) {
    first_scales[static_cast<std::size_t>(row)] =
        0.001F + static_cast<float>(row % 5U) * 0.00025F;
    second_scales[static_cast<std::size_t>(row)] =
        0.00125F + static_cast<float>(row % 7U) * 0.00025F;
    std::int32_t first_accumulator = 0;
    std::int32_t second_accumulator = 0;
    for (std::uint64_t col = 0; col < kCols; ++col) {
      const auto first_value =
          static_cast<std::int8_t>(static_cast<int>((row * 11U + col * 5U) % 127U) - 63);
      const auto second_value =
          static_cast<std::int8_t>(static_cast<int>((row * 13U + col * 3U) % 127U) - 63);
      first_weights[static_cast<std::size_t>(row * kCols + col)] = first_value;
      second_weights[static_cast<std::size_t>(row * kCols + col)] = second_value;
      const auto input_value = static_cast<std::int32_t>(input[static_cast<std::size_t>(col)]);
      first_accumulator += static_cast<std::int32_t>(first_value) * input_value;
      second_accumulator += static_cast<std::int32_t>(second_value) * input_value;
    }
    const auto gate = static_cast<float>(first_accumulator) *
                      first_scales[static_cast<std::size_t>(row)] * kInputScale;
    const auto up = static_cast<float>(second_accumulator) *
                    second_scales[static_cast<std::size_t>(row)] * kInputScale;
    expected_fused[static_cast<std::size_t>(row)] = gate / (1.0F + std::exp(-gate)) * up;
  }

  cubulate::cuda::DeviceBuffer first_weight_buffer(first_weights.size(), 0);
  cubulate::cuda::DeviceBuffer second_weight_buffer(second_weights.size(), 0);
  cubulate::cuda::DeviceBuffer first_scale_buffer(first_scales.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer second_scale_buffer(second_scales.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer input_buffer(input.size(), 0);
  cubulate::cuda::DeviceBuffer input_scale_buffer(sizeof(float), 0);
  cubulate::cuda::DeviceBuffer fused_output_buffer(expected_fused.size() * sizeof(float), 0);
  constexpr std::size_t kRowsPerBlock = 4;
  const auto partial_count = static_cast<std::size_t>((kRows + kRowsPerBlock - 1) / kRowsPerBlock);
  cubulate::cuda::DeviceBuffer partials(partial_count * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer scale_buffer(sizeof(float) + sizeof(std::int32_t), 0);
  first_weight_buffer.copy_from_host(first_weights.data(), first_weights.size());
  second_weight_buffer.copy_from_host(second_weights.data(), second_weights.size());
  first_scale_buffer.copy_from_host(first_scales.data(), first_scales.size() * sizeof(float));
  second_scale_buffer.copy_from_host(second_scales.data(), second_scales.size() * sizeof(float));
  input_buffer.copy_from_host(input.data(), input.size());
  input_scale_buffer.copy_from_host(&kInputScale, sizeof(kInputScale));

  cubulate::cuda::CudaInt8RowwiseDualMatvecSiluIntoResult projection;
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    projection = cubulate::cuda::int8_rowwise_dual_matvec_silu_f32_device_scale_into(
        first_weight_buffer, first_scale_buffer, second_weight_buffer, second_scale_buffer,
        kRows, kCols, input_buffer, input_scale_buffer, fused_output_buffer, partials,
        static_cast<std::size_t>(kRows));
  }
  expect(projection.input_scale_device_resident,
         "fused gate/up SiLU projection should consume a device scale");
  expect(projection.partial_count == partial_count,
         "fused gate/up SiLU projection returned an unexpected partial count");
  std::vector<float> actual_fused(expected_fused.size());
  fused_output_buffer.copy_to_host(actual_fused.data(), actual_fused.size() * sizeof(float));
  for (std::size_t row = 0; row < actual_fused.size(); ++row) {
    if (std::fabs(actual_fused[row] - expected_fused[row]) > 0.0001F) {
      throw std::runtime_error("CUDA fused gate/up SiLU projection mismatch");
    }
  }

  float expected_max_abs = 0.0F;
  for (const auto value : expected_fused) {
    expected_max_abs = std::max(expected_max_abs, std::fabs(value));
  }
  const auto expected_scale = expected_max_abs == 0.0F ? 1.0F : expected_max_abs / 127.0F;
  cubulate::cuda::DeviceBuffer quantized_output(kRows, 0);
  cubulate::cuda::CudaQuantizeF32ToInt8IntoResult quantized;
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    quantized = cubulate::cuda::quantize_f32_to_int8_symmetric_device_scale_from_partials_into(
        fused_output_buffer, quantized_output, partials, scale_buffer, projection.partial_count,
        kRows);
  }
  expect(quantized.scale_device_resident,
         "partial-based fused quantizer should keep scale device resident");
  float actual_scale = 0.0F;
  scale_buffer.copy_to_host(&actual_scale, sizeof(actual_scale));
  expect(std::fabs(actual_scale - expected_scale) <= 0.000001F,
         "partial-based fused quantizer returned an unexpected scale");
  std::vector<std::int8_t> actual_quantized(kRows);
  quantized_output.copy_to_host(actual_quantized.data(), actual_quantized.size());
  for (std::size_t index = 0; index < actual_quantized.size(); ++index) {
    const auto scaled = expected_fused[index] / expected_scale;
    const auto rounded = scaled >= 0.0F ? std::floor(scaled + 0.5F) : std::ceil(scaled - 0.5F);
    const auto expected = static_cast<std::int8_t>(std::clamp(rounded, -127.0F, 127.0F));
    if (actual_quantized[index] != expected) {
      throw std::runtime_error("CUDA fused gate/up SiLU quantization mismatch");
    }
  }

  cubulate::cuda::DeviceBuffer direct_fused_output_buffer(expected_fused.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer direct_max_abs_buffer(sizeof(float), 0);
  cubulate::cuda::DeviceBuffer direct_scale_buffer(sizeof(float) + sizeof(std::int32_t), 0);
  cubulate::cuda::DeviceBuffer direct_quantized_output(kRows, 0);
  cubulate::cuda::CudaInt8RowwiseDualMatvecSiluIntoResult direct_projection;
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    direct_projection = cubulate::cuda::int8_rowwise_dual_matvec_silu_f32_device_scale_max_abs_into(
        first_weight_buffer, first_scale_buffer, second_weight_buffer, second_scale_buffer,
        kRows, kCols, input_buffer, input_scale_buffer, direct_fused_output_buffer,
        direct_max_abs_buffer, static_cast<std::size_t>(kRows));
  }
  expect(direct_projection.input_scale_device_resident,
         "direct-max fused gate/up SiLU projection should consume a device scale");
  std::vector<float> direct_fused(expected_fused.size());
  direct_fused_output_buffer.copy_to_host(direct_fused.data(),
                                          direct_fused.size() * sizeof(float));
  for (std::size_t row = 0; row < direct_fused.size(); ++row) {
    if (std::fabs(direct_fused[row] - expected_fused[row]) > 0.0001F) {
      throw std::runtime_error("CUDA direct-max fused gate/up SiLU projection mismatch");
    }
  }
  float direct_max_abs = 0.0F;
  direct_max_abs_buffer.copy_to_host(&direct_max_abs, sizeof(direct_max_abs));
  expect(std::fabs(direct_max_abs - expected_max_abs) <= 0.000001F,
         "direct-max fused gate/up SiLU returned an unexpected max abs");
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    (void)cubulate::cuda::quantize_f32_to_int8_symmetric_device_scale_from_max_abs_into(
        direct_fused_output_buffer, direct_quantized_output, direct_max_abs_buffer,
        direct_scale_buffer, kRows);
  }
  float direct_scale = 0.0F;
  direct_scale_buffer.copy_to_host(&direct_scale, sizeof(direct_scale));
  expect(std::fabs(direct_scale - expected_scale) <= 0.000001F,
         "direct-max fused gate/up SiLU returned an unexpected scale");
  std::vector<std::int8_t> direct_quantized(kRows);
  direct_quantized_output.copy_to_host(direct_quantized.data(), direct_quantized.size());
  expect(direct_quantized == actual_quantized,
         "direct-max fused gate/up SiLU quantization mismatch");

  std::vector<std::int8_t> zero_input(input.size(), 0);
  cubulate::cuda::DeviceBuffer zero_input_buffer(zero_input.size(), 0);
  zero_input_buffer.copy_from_host(zero_input.data(), zero_input.size());
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    (void)cubulate::cuda::int8_rowwise_dual_matvec_silu_f32_device_scale_max_abs_into(
        first_weight_buffer, first_scale_buffer, second_weight_buffer, second_scale_buffer,
        kRows, kCols, zero_input_buffer, input_scale_buffer, direct_fused_output_buffer,
        direct_max_abs_buffer, static_cast<std::size_t>(kRows));
    (void)cubulate::cuda::quantize_f32_to_int8_symmetric_device_scale_from_max_abs_into(
        direct_fused_output_buffer, direct_quantized_output, direct_max_abs_buffer,
        direct_scale_buffer, kRows);
  }
  direct_scale_buffer.copy_to_host(&direct_scale, sizeof(direct_scale));
  expect(direct_scale == 1.0F, "direct-max zero activation must retain unit scale");
  direct_quantized_output.copy_to_host(direct_quantized.data(), direct_quantized.size());
  expect(std::all_of(direct_quantized.begin(), direct_quantized.end(),
                     [](std::int8_t value) { return value == 0; }),
         "direct-max zero activation must quantize to zeros");
}

void compare_cuda_int8_rowwise_qkv_matvec() {
  constexpr std::uint64_t kQRows = 5;
  constexpr std::uint64_t kKvRows = 3;
  constexpr std::uint64_t kCols = 8;
  constexpr float kInputScale = 0.03125F;
  std::vector<std::int8_t> q_weights(static_cast<std::size_t>(kQRows * kCols));
  std::vector<std::int8_t> k_weights(static_cast<std::size_t>(kKvRows * kCols));
  std::vector<std::int8_t> v_weights(static_cast<std::size_t>(kKvRows * kCols));
  std::vector<std::int8_t> input(static_cast<std::size_t>(kCols));
  std::vector<float> q_scales(static_cast<std::size_t>(kQRows));
  std::vector<float> k_scales(static_cast<std::size_t>(kKvRows));
  std::vector<float> v_scales(static_cast<std::size_t>(kKvRows));
  std::vector<float> expected_q(static_cast<std::size_t>(kQRows));
  std::vector<float> expected_k(static_cast<std::size_t>(kKvRows));
  std::vector<float> expected_v(static_cast<std::size_t>(kKvRows));
  for (std::uint64_t col = 0; col < kCols; ++col) {
    input[static_cast<std::size_t>(col)] =
        static_cast<std::int8_t>(static_cast<int>((col * 5U) % 19U) - 9);
  }
  const auto fill_projection = [&](std::vector<std::int8_t>& weights, std::vector<float>& scales,
                                   std::vector<float>& expected, int salt) {
    for (std::uint64_t row = 0; row < scales.size(); ++row) {
      scales[static_cast<std::size_t>(row)] = 0.001F + static_cast<float>(row + salt) * 0.00025F;
      std::int32_t accumulator = 0;
      for (std::uint64_t col = 0; col < kCols; ++col) {
        const auto value = static_cast<std::int8_t>(
            static_cast<int>((row * 13U + col * 7U + static_cast<std::uint64_t>(salt)) % 127U) -
            63);
        weights[static_cast<std::size_t>(row * kCols + col)] = value;
        accumulator += static_cast<std::int32_t>(value) *
                       static_cast<std::int32_t>(input[static_cast<std::size_t>(col)]);
      }
      expected[static_cast<std::size_t>(row)] =
          static_cast<float>(accumulator) * scales[static_cast<std::size_t>(row)] * kInputScale;
    }
  };
  fill_projection(q_weights, q_scales, expected_q, 1);
  fill_projection(k_weights, k_scales, expected_k, 3);
  fill_projection(v_weights, v_scales, expected_v, 5);

  cubulate::cuda::DeviceBuffer q_weight_buffer(q_weights.size(), 0);
  cubulate::cuda::DeviceBuffer k_weight_buffer(k_weights.size(), 0);
  cubulate::cuda::DeviceBuffer v_weight_buffer(v_weights.size(), 0);
  cubulate::cuda::DeviceBuffer q_scale_buffer(q_scales.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer k_scale_buffer(k_scales.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer v_scale_buffer(v_scales.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer input_buffer(input.size(), 0);
  cubulate::cuda::DeviceBuffer input_scale_buffer(sizeof(float), 0);
  cubulate::cuda::DeviceBuffer q_output_buffer(expected_q.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer k_output_buffer(expected_k.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer v_output_buffer(expected_v.size() * sizeof(float), 0);
  q_weight_buffer.copy_from_host(q_weights.data(), q_weights.size());
  k_weight_buffer.copy_from_host(k_weights.data(), k_weights.size());
  v_weight_buffer.copy_from_host(v_weights.data(), v_weights.size());
  q_scale_buffer.copy_from_host(q_scales.data(), q_scales.size() * sizeof(float));
  k_scale_buffer.copy_from_host(k_scales.data(), k_scales.size() * sizeof(float));
  v_scale_buffer.copy_from_host(v_scales.data(), v_scales.size() * sizeof(float));
  input_buffer.copy_from_host(input.data(), input.size());
  input_scale_buffer.copy_from_host(&kInputScale, sizeof(kInputScale));

  cubulate::cuda::CudaInt8RowwiseQkvMatvecIntoResult qkv;
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    qkv = cubulate::cuda::int8_rowwise_qkv_matvec_f32_device_scale_into(
        q_weight_buffer, q_scale_buffer, kQRows, k_weight_buffer, k_scale_buffer, v_weight_buffer,
        v_scale_buffer, kKvRows, kCols, input_buffer, input_scale_buffer, q_output_buffer,
        k_output_buffer, v_output_buffer);
  }
  expect(qkv.q_output_count == expected_q.size() && qkv.kv_output_count == expected_k.size(),
         "unexpected CUDA INT8 QKV output counts");
  expect(qkv.input_scale_device_resident, "CUDA INT8 QKV matvec must consume device scale");
  std::vector<float> actual_q(expected_q.size());
  std::vector<float> actual_k(expected_k.size());
  std::vector<float> actual_v(expected_v.size());
  q_output_buffer.copy_to_host(actual_q.data(), actual_q.size() * sizeof(float));
  k_output_buffer.copy_to_host(actual_k.data(), actual_k.size() * sizeof(float));
  v_output_buffer.copy_to_host(actual_v.data(), actual_v.size() * sizeof(float));
  for (std::size_t row = 0; row < actual_q.size(); ++row) {
    if (std::fabs(actual_q[row] - expected_q[row]) > 0.0001F) {
      throw std::runtime_error("CUDA INT8 QKV Q matvec mismatch");
    }
  }
  for (std::size_t row = 0; row < actual_k.size(); ++row) {
    if (std::fabs(actual_k[row] - expected_k[row]) > 0.0001F ||
        std::fabs(actual_v[row] - expected_v[row]) > 0.0001F) {
      throw std::runtime_error("CUDA INT8 QKV KV matvec mismatch");
    }
  }
}

void compare_cuda_int8_rowwise_quad_prefix_matvec() {
  // Use production-like row counts so the test exercises the warp-per-row
  // launch while keeping the fixture small enough for a unit test.
  constexpr std::uint64_t kFirstRows = 1024;
  constexpr std::uint64_t kSecondRows = 512;
  constexpr std::uint64_t kThirdRows = 32;
  constexpr std::uint64_t kFourthRows = 16;
  constexpr std::uint64_t kCols = 256;
  constexpr float kInputScale = 0.03125F;

  const auto make_weights = [](std::uint64_t rows, int salt) {
    std::vector<std::int8_t> values(static_cast<std::size_t>(rows * kCols));
    std::vector<float> scales(static_cast<std::size_t>(rows));
    for (std::uint64_t row = 0; row < rows; ++row) {
      scales[static_cast<std::size_t>(row)] =
          0.001F + static_cast<float>((row + static_cast<std::uint64_t>(salt)) % 17U) * 0.0005F;
      for (std::uint64_t col = 0; col < kCols; ++col) {
        values[static_cast<std::size_t>(row * kCols + col)] = static_cast<std::int8_t>(
            static_cast<int>((row * 17U + col * 13U + static_cast<std::uint64_t>(salt)) % 127U) -
            63);
      }
    }
    return std::pair{std::move(values), std::move(scales)};
  };
  const auto first = make_weights(kFirstRows, 1);
  const auto second = make_weights(kSecondRows, 3);
  const auto third = make_weights(kThirdRows, 5);
  const auto fourth = make_weights(kFourthRows, 7);
  std::vector<std::int8_t> input(static_cast<std::size_t>(kCols));
  for (std::uint64_t col = 0; col < kCols; ++col) {
    input[static_cast<std::size_t>(col)] =
        static_cast<std::int8_t>(static_cast<int>((col * 9U) % 31U) - 15);
  }

  cubulate::cuda::DeviceBuffer first_weight(first.first.size(), 0);
  cubulate::cuda::DeviceBuffer second_weight(second.first.size(), 0);
  cubulate::cuda::DeviceBuffer third_weight(third.first.size(), 0);
  cubulate::cuda::DeviceBuffer fourth_weight(fourth.first.size(), 0);
  cubulate::cuda::DeviceBuffer first_scale(first.second.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer second_scale(second.second.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer third_scale(third.second.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer fourth_scale(fourth.second.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer input_buffer(input.size(), 0);
  cubulate::cuda::DeviceBuffer input_scale(sizeof(float), 0);
  cubulate::cuda::DeviceBuffer first_output(kFirstRows * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer second_output(kSecondRows * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer third_output(kThirdRows * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer fourth_output(kFourthRows * sizeof(float), 0);
  first_weight.copy_from_host(first.first.data(), first.first.size());
  second_weight.copy_from_host(second.first.data(), second.first.size());
  third_weight.copy_from_host(third.first.data(), third.first.size());
  fourth_weight.copy_from_host(fourth.first.data(), fourth.first.size());
  first_scale.copy_from_host(first.second.data(), first.second.size() * sizeof(float));
  second_scale.copy_from_host(second.second.data(), second.second.size() * sizeof(float));
  third_scale.copy_from_host(third.second.data(), third.second.size() * sizeof(float));
  fourth_scale.copy_from_host(fourth.second.data(), fourth.second.size() * sizeof(float));
  input_buffer.copy_from_host(input.data(), input.size());
  input_scale.copy_from_host(&kInputScale, sizeof(kInputScale));

  const auto result = cubulate::cuda::int8_rowwise_quad_prefix_matvec_f32_device_scale_into(
      first_weight, first_scale, kFirstRows, second_weight, second_scale, kSecondRows,
      third_weight, third_scale, kThirdRows, fourth_weight, fourth_scale, kFourthRows, kCols,
      input_buffer, input_scale, first_output, second_output, third_output, fourth_output);
  expect(result.first_rows == kFirstRows && result.second_rows == kSecondRows &&
             result.third_rows == kThirdRows && result.fourth_rows == kFourthRows,
         "unexpected CUDA INT8 quad prefix row counts");
  expect(result.input_scale_device_resident,
         "CUDA INT8 quad prefix matvec must consume device scale");

  const auto check_output = [&](const std::vector<std::int8_t>& weights,
                                const std::vector<float>& scales, std::uint64_t rows,
                                cubulate::cuda::DeviceBuffer& output) {
    std::vector<float> actual(static_cast<std::size_t>(rows));
    output.copy_to_host(actual.data(), actual.size() * sizeof(float));
    for (std::uint64_t row = 0; row < rows; ++row) {
      std::int32_t accumulator = 0;
      for (std::uint64_t col = 0; col < kCols; ++col) {
        accumulator += static_cast<std::int32_t>(weights[static_cast<std::size_t>(row * kCols + col)]) *
                       static_cast<std::int32_t>(input[static_cast<std::size_t>(col)]);
      }
      const auto expected = static_cast<float>(accumulator) * scales[static_cast<std::size_t>(row)] *
                            kInputScale;
      if (std::fabs(actual[static_cast<std::size_t>(row)] - expected) > 0.0001F) {
        throw std::runtime_error("CUDA INT8 quad prefix matvec mismatch");
      }
    }
  };
  check_output(first.first, first.second, kFirstRows, first_output);
  check_output(second.first, second.second, kSecondRows, second_output);
  check_output(third.first, third.second, kThirdRows, third_output);
  check_output(fourth.first, fourth.second, kFourthRows, fourth_output);
}

}  // namespace

int main() {
  try {
    compare_f32_resident_linear();
    compare_cuda_matvec(12, "Q4_K", q4_k_sample_block());
    compare_cuda_matvec(13, "Q5_K", q5_k_sample_block());
    compare_cuda_matvec(14, "Q6_K", q6_k_sample_block());
    compare_output_limit();
    compare_row_extract();
    compare_cuda_int8_rowwise_row_extract();
    compare_cuda_int8_rowwise_matvec();
    compare_cuda_int8_rowwise_batched_matmul();
    benchmark_cuda_int8_rowwise_batched_matmul_qwen_geometry();
    compare_cuda_int4_rowwise_matvec();
    compare_cuda_int4_rowwise_non_vector_width();
    compare_cuda_int8_rowwise_repack_to_int4();
    compare_cuda_int8_rowwise_warp_per_row_matvec();
    compare_cuda_int8_rowwise_dual_matvec();
    compare_cuda_int8_rowwise_small_warp_dual_matvec();
    compare_cuda_int8_rowwise_dual_silu_matvec();
    compare_cuda_int8_rowwise_qkv_matvec();
    compare_cuda_int8_rowwise_quad_prefix_matvec();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA linear test failed: " << error.what() << "\n";
    return 1;
  }
}
