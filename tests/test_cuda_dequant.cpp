#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "cubulate/cuda/dequant.hpp"
#include "cubulate/gguf/quantization.hpp"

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

void compare_cuda_dequant(std::uint32_t ggml_type,
                          const char* type_name,
                          const std::vector<std::uint8_t>& encoded) {
  const auto cpu = cubulate::gguf::dequantize_to_f32(ggml_type, encoded, 256, 256);
  expect(cpu.ok, "CPU reference dequant failed");
  expect(cpu.values.size() == 256, "unexpected CPU output count");

  const auto cuda =
      cubulate::cuda::dequantize_to_f32(0, ggml_type, encoded.data(), encoded.size(), 256, 256);
  expect(cuda.values.size() == cpu.values.size(), "unexpected CUDA output count");
  expect(cuda.output_count == cpu.values.size(), "unexpected CUDA result metadata");

  cubulate::cuda::DeviceBuffer encoded_buffer(encoded.size(), 0);
  encoded_buffer.copy_from_host(encoded.data(), encoded.size());
  const auto device_dequant = cubulate::cuda::dequantize_to_f32_device(encoded_buffer, ggml_type, 256, 256);
  expect(device_dequant.output_count == cpu.values.size(), "unexpected CUDA device output count");
  expect(device_dequant.output_bytes == cpu.values.size() * sizeof(float),
         "unexpected CUDA device output bytes");
  std::vector<float> device_values(device_dequant.output_count);
  device_dequant.output->copy_to_host(device_values.data(), device_dequant.output_bytes);

  for (std::size_t i = 0; i < cpu.values.size(); ++i) {
    if (std::fabs(cuda.values[i] - cpu.values[i]) > 0.0001F) {
      std::cerr << "CUDA " << type_name << " dequant mismatch at " << i << ": cpu="
                << cpu.values[i] << " cuda=" << cuda.values[i] << "\n";
      throw std::runtime_error("CUDA dequant mismatch");
    }
    if (std::fabs(device_values[i] - cpu.values[i]) > 0.0001F) {
      std::cerr << "CUDA resident " << type_name << " dequant mismatch at " << i << ": cpu="
                << cpu.values[i] << " cuda=" << device_values[i] << "\n";
      throw std::runtime_error("CUDA resident dequant mismatch");
    }
  }

  std::cout << "cuda_" << type_name << "_dequant_kernel_ms=" << cuda.kernel_elapsed_ms
            << " resident_kernel_ms=" << device_dequant.kernel_elapsed_ms << "\n";
}

}  // namespace

int main() {
  try {
    compare_cuda_dequant(12, "Q4_K", q4_k_sample_block());
    compare_cuda_dequant(13, "Q5_K", q5_k_sample_block());
    compare_cuda_dequant(14, "Q6_K", q6_k_sample_block());
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA dequant test failed: " << error.what() << "\n";
    return 1;
  }
}
