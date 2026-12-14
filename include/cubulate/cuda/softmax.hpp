#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "cubulate/cuda/buffer.hpp"

namespace cubulate::cuda {

struct CudaSoftmaxF32Result {
  int device_index{};
  std::uint64_t width{};
  std::size_t input_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
  std::unique_ptr<DeviceBuffer> output;
};

struct CudaSoftmaxF32IntoResult {
  int device_index{};
  std::uint64_t width{};
  std::size_t input_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
};

struct CudaRowSoftmaxF32Result {
  int device_index{};
  std::uint64_t row_count{};
  std::uint64_t width{};
  std::size_t input_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
  std::unique_ptr<DeviceBuffer> output;
};

struct CudaRowSoftmaxF32IntoResult {
  int device_index{};
  std::uint64_t row_count{};
  std::uint64_t width{};
  std::size_t input_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
};

struct CudaArgmaxF32Value {
  float value{};
  std::uint64_t index{};
};

struct CudaArgmaxF32IntoResult {
  int device_index{};
  std::uint64_t width{};
  std::size_t input_bytes{};
  std::size_t workspace_bytes{};
  std::size_t partial_count{};
  double kernel_elapsed_ms{};
};

CudaSoftmaxF32Result softmax_f32_device(const DeviceBuffer& input, std::uint64_t width);

CudaSoftmaxF32IntoResult softmax_f32_device_into(const DeviceBuffer& input, DeviceBuffer& output,
                                                 std::uint64_t width);

CudaRowSoftmaxF32Result softmax_rows_f32_device(const DeviceBuffer& input,
                                                std::uint64_t row_count, std::uint64_t width);

CudaRowSoftmaxF32IntoResult softmax_rows_f32_device_into(const DeviceBuffer& input,
                                                         DeviceBuffer& output,
                                                         std::uint64_t row_count,
                                                         std::uint64_t width);

std::size_t argmax_f32_workspace_bytes(std::uint64_t width);

CudaArgmaxF32IntoResult argmax_f32_device_into(const DeviceBuffer& input,
                                                DeviceBuffer& workspace,
                                                std::uint64_t width);

// Row-wise device argmax for token-major [batch, width] logits. The caller
// supplies one partial-reduction workspace per row and receives only one
// value/index pair per row, avoiding a full vocabulary D2H copy.
CudaArgmaxF32IntoResult argmax_f32_batched_device_into(
    const DeviceBuffer& input, DeviceBuffer& workspace, DeviceBuffer& output,
    std::uint64_t batch, std::uint64_t width);

}  // namespace cubulate::cuda
