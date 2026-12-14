#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "cubulate/cuda/buffer.hpp"

namespace cubulate::cuda {

struct CudaDequantizeResult {
  int device_index{};
  std::uint32_t ggml_type{};
  std::uint64_t element_count{};
  std::size_t output_count{};
  std::size_t encoded_bytes{};
  double kernel_elapsed_ms{};
  std::vector<float> values;
};

struct CudaDeviceDequantizeResult {
  int device_index{};
  std::uint32_t ggml_type{};
  std::uint64_t element_count{};
  std::size_t output_count{};
  std::size_t encoded_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
  std::unique_ptr<DeviceBuffer> output;
};

CudaDeviceDequantizeResult dequantize_to_f32_device(const DeviceBuffer& encoded,
                                                    std::uint32_t ggml_type,
                                                    std::uint64_t element_count,
                                                    std::size_t output_limit);

CudaDequantizeResult dequantize_to_f32(int device_index,
                                       std::uint32_t ggml_type,
                                       const void* encoded,
                                       std::size_t encoded_bytes,
                                       std::uint64_t element_count,
                                       std::size_t output_limit);

}  // namespace cubulate::cuda
