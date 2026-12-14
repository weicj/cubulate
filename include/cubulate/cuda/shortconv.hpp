#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "cubulate/cuda/buffer.hpp"

namespace cubulate::cuda {

struct CudaLfm2ShortconvStepIntoResult {
  int device_index{};
  std::uint64_t hidden_size{};
  std::uint64_t kernel_size{};
  std::uint64_t projection_size{};
  std::size_t projection_bytes{};
  std::size_t conv_weight_bytes{};
  std::size_t state_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
};

struct CudaLfm2ShortconvStepResult {
  int device_index{};
  std::uint64_t hidden_size{};
  std::uint64_t kernel_size{};
  std::uint64_t projection_size{};
  std::size_t projection_bytes{};
  std::size_t conv_weight_bytes{};
  std::size_t state_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
  std::unique_ptr<DeviceBuffer> output;
};

CudaLfm2ShortconvStepIntoResult lfm2_shortconv_step_f32_device_into(
    const DeviceBuffer& projection, const DeviceBuffer& conv_weight, DeviceBuffer& conv_state,
    DeviceBuffer& output, std::uint64_t hidden_size, std::uint64_t kernel_size);

CudaLfm2ShortconvStepResult lfm2_shortconv_step_f32_device(const DeviceBuffer& projection,
                                                           const DeviceBuffer& conv_weight,
                                                           DeviceBuffer& conv_state,
                                                           std::uint64_t hidden_size,
                                                           std::uint64_t kernel_size);

}  // namespace cubulate::cuda
