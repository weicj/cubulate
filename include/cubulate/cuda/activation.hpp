#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "cubulate/cuda/buffer.hpp"

namespace cubulate::cuda {

struct CudaSiluGateResult {
  int device_index{};
  std::uint64_t width{};
  std::size_t gate_bytes{};
  std::size_t up_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
  std::unique_ptr<DeviceBuffer> output;
};

struct CudaSiluGateIntoResult {
  int device_index{};
  std::uint64_t width{};
  std::size_t gate_bytes{};
  std::size_t up_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
};

struct CudaSiluGateQuantizeF32ToInt8Result {
  int device_index{};
  std::uint64_t width{};
  std::size_t gate_bytes{};
  std::size_t input_bytes{};
  std::size_t output_bytes{};
  float scale{1.0F};
  float max_abs{};
  double reduction_elapsed_ms{};
  double kernel_elapsed_ms{};
  std::unique_ptr<DeviceBuffer> output;
};

struct CudaSiluGateQuantizeF32ToInt8IntoResult {
  int device_index{};
  std::uint64_t width{};
  std::size_t gate_bytes{};
  std::size_t input_bytes{};
  std::size_t output_bytes{};
  float scale{1.0F};
  float max_abs{};
  bool scale_device_resident{};
  double reduction_elapsed_ms{};
  double kernel_elapsed_ms{};
};

struct CudaSigmoidMultiplyResult {
  int device_index{};
  std::uint64_t width{};
  std::size_t gate_bytes{};
  std::size_t input_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
  std::unique_ptr<DeviceBuffer> output;
};

struct CudaSigmoidMultiplyIntoResult {
  int device_index{};
  std::uint64_t width{};
  std::size_t gate_bytes{};
  std::size_t input_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
};

struct CudaAddF32Result {
  int device_index{};
  std::uint64_t width{};
  std::size_t left_bytes{};
  std::size_t right_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
  std::unique_ptr<DeviceBuffer> output;
};

struct CudaAddF32IntoResult {
  int device_index{};
  std::uint64_t width{};
  std::size_t left_bytes{};
  std::size_t right_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
};

struct CudaQuantizeF32ToInt8Result {
  int device_index{};
  std::uint64_t element_count{};
  std::size_t input_bytes{};
  std::size_t output_bytes{};
  float scale{1.0F};
  float max_abs{};
  double reduction_elapsed_ms{};
  double kernel_elapsed_ms{};
  std::unique_ptr<DeviceBuffer> output;
};

struct CudaQuantizeF32ToInt8IntoResult {
  int device_index{};
  std::uint64_t element_count{};
  std::size_t input_bytes{};
  std::size_t output_bytes{};
  float scale{1.0F};
  float max_abs{};
  bool scale_device_resident{};
  double reduction_elapsed_ms{};
  double kernel_elapsed_ms{};
};

struct CudaSiluGateQuantizeF32ToInt8BatchedIntoResult {
  int device_index{};
  std::uint64_t batch{};
  std::uint64_t width{};
  std::size_t gate_bytes{};
  std::size_t input_bytes{};
  std::size_t output_bytes{};
  std::size_t scale_bytes{};
  bool scales_device_resident{};
  double kernel_elapsed_ms{};
};

struct CudaAddF32BatchedIntoResult {
  int device_index{};
  std::uint64_t batch{};
  std::uint64_t width{};
  std::size_t left_bytes{};
  std::size_t right_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
};

struct CudaSigmoidMultiplyF32BatchedIntoResult {
  int device_index{};
  std::uint64_t batch{};
  std::uint64_t width{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
};

CudaSiluGateResult silu_gate_f32_device(const DeviceBuffer& gate, const DeviceBuffer& up,
                                        std::uint64_t width);

CudaSiluGateIntoResult silu_gate_f32_device_into(const DeviceBuffer& gate, const DeviceBuffer& up,
                                                 DeviceBuffer& output, std::uint64_t width);

// Token-major [batch, width] SiLU(gate) * up.
CudaSiluGateIntoResult silu_gate_f32_batched_device_into(
    const DeviceBuffer& gate, const DeviceBuffer& up, DeviceBuffer& output,
    std::uint64_t batch, std::uint64_t width);

CudaSiluGateQuantizeF32ToInt8Result silu_gate_quantize_f32_to_int8_symmetric_device(
    const DeviceBuffer& gate, const DeviceBuffer& input, std::uint64_t width);

CudaSiluGateQuantizeF32ToInt8IntoResult silu_gate_quantize_f32_to_int8_symmetric_device_into(
    const DeviceBuffer& gate, const DeviceBuffer& input, DeviceBuffer& output,
    std::uint64_t width);

// Number of F32 partial maxima required by the device-resident symmetric INT8 quantizer.
std::size_t symmetric_int8_quantize_partial_count(std::uint64_t element_count);

// Produces the activation scale in device_scale[0] and never copies reduction data to the host.
// The caller owns reusable device_partials and device_scale workspaces.
CudaSiluGateQuantizeF32ToInt8IntoResult
silu_gate_quantize_f32_to_int8_symmetric_device_scale_into(
    const DeviceBuffer& gate, const DeviceBuffer& input, DeviceBuffer& output,
    DeviceBuffer& device_partials, DeviceBuffer& device_scale, std::uint64_t width);

CudaSigmoidMultiplyResult sigmoid_multiply_f32_device(const DeviceBuffer& gate,
                                                      const DeviceBuffer& input,
                                                      std::uint64_t width);

CudaSigmoidMultiplyIntoResult sigmoid_multiply_f32_device_into(const DeviceBuffer& gate,
                                                               const DeviceBuffer& input,
                                                               DeviceBuffer& output,
                                                               std::uint64_t width);

CudaAddF32Result add_f32_device(const DeviceBuffer& left, const DeviceBuffer& right,
                                std::uint64_t width);

CudaAddF32IntoResult add_f32_device_into(const DeviceBuffer& left, const DeviceBuffer& right,
                                         DeviceBuffer& output, std::uint64_t width);

CudaQuantizeF32ToInt8Result quantize_f32_to_int8_symmetric_device(const DeviceBuffer& input,
                                                                   std::uint64_t element_count);

CudaQuantizeF32ToInt8IntoResult quantize_f32_to_int8_symmetric_device_into(
    const DeviceBuffer& input, DeviceBuffer& output, std::uint64_t element_count);

// Produces the activation scale in device_scale[0] and never copies reduction data to the host.
// The caller owns reusable device_partials and device_scale workspaces.
CudaQuantizeF32ToInt8IntoResult quantize_f32_to_int8_symmetric_device_scale_into(
    const DeviceBuffer& input, DeviceBuffer& output, DeviceBuffer& device_partials,
    DeviceBuffer& device_scale, std::uint64_t element_count);

// Completes the device-resident symmetric INT8 quantization from partial
// maxima produced by an upstream fused kernel. This avoids recomputing the
// activation reduction when a projection kernel already generated the fused
// F32 values and partial maxima.
CudaQuantizeF32ToInt8IntoResult quantize_f32_to_int8_symmetric_device_scale_from_partials_into(
    const DeviceBuffer& input, DeviceBuffer& output, const DeviceBuffer& device_partials,
    DeviceBuffer& device_scale, std::size_t partial_count, std::uint64_t element_count);

// Consumes a non-negative device-resident max-abs scalar and writes the
// corresponding symmetric INT8 scale before quantizing the input. This is used
// by fused FFN projections that publish their max directly during projection.
CudaQuantizeF32ToInt8IntoResult quantize_f32_to_int8_symmetric_device_scale_from_max_abs_into(
    const DeviceBuffer& input, DeviceBuffer& output, const DeviceBuffer& max_abs,
    DeviceBuffer& device_scale, std::uint64_t element_count);

// Batched token-major SiLU gate/up product followed by per-token symmetric
// INT8 quantization. This is the activation bridge between batched FFN
// projections and the batched W8 down projection.
CudaSiluGateQuantizeF32ToInt8BatchedIntoResult
silu_gate_quantize_f32_to_int8_symmetric_batched_device_scale_into(
    const DeviceBuffer& gate, const DeviceBuffer& input, DeviceBuffer& output,
    DeviceBuffer& device_scales, std::uint64_t batch, std::uint64_t width);

// Per-token symmetric activation quantization for token-major batch tensors.
CudaQuantizeF32ToInt8IntoResult quantize_f32_to_int8_symmetric_batched_device_scale_into(
    const DeviceBuffer& input, DeviceBuffer& output, DeviceBuffer& device_scales,
    std::uint64_t batch, std::uint64_t width);

CudaAddF32BatchedIntoResult add_f32_batched_device_into(
    const DeviceBuffer& left, const DeviceBuffer& right, DeviceBuffer& output,
    std::uint64_t batch, std::uint64_t width);

CudaSigmoidMultiplyF32BatchedIntoResult sigmoid_multiply_f32_batched_device_into(
    const DeviceBuffer& gate, const DeviceBuffer& input, DeviceBuffer& output,
    std::uint64_t batch, std::uint64_t width);

}  // namespace cubulate::cuda
