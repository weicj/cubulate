#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "cubulate/cuda/buffer.hpp"

namespace cubulate::cuda {

struct CudaRmsNormResult {
  int device_index{};
  std::uint64_t width{};
  float epsilon{};
  std::size_t input_bytes{};
  std::size_t weight_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
  std::unique_ptr<DeviceBuffer> output;
};

struct CudaRmsNormIntoResult {
  int device_index{};
  std::uint64_t width{};
  float epsilon{};
  std::size_t input_bytes{};
  std::size_t weight_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
};

// Fuses RMSNorm with symmetric activation quantization. The scale remains on the
// device so a following rowwise INT8 projection can consume it without a host round-trip.
struct CudaRmsNormQuantizeInt8DeviceScaleIntoResult {
  int device_index{};
  std::uint64_t width{};
  float epsilon{};
  std::size_t input_bytes{};
  std::size_t weight_bytes{};
  std::size_t output_bytes{};
  float scale{};
  float max_abs{};
  bool scale_device_resident{};
  double reduction_elapsed_ms{};
  double kernel_elapsed_ms{};
};

struct CudaRmsNormQuantizeInt8BatchedIntoResult {
  int device_index{};
  std::uint64_t batch{};
  std::uint64_t width{};
  float epsilon{};
  std::size_t input_bytes{};
  std::size_t weight_bytes{};
  std::size_t output_bytes{};
  std::size_t scale_bytes{};
  bool scales_device_resident{};
  double kernel_elapsed_ms{};
};

struct CudaHeadwiseRmsNormIntoResult {
  int device_index{};
  std::uint64_t batch{};
  std::uint64_t head_count{};
  std::uint64_t head_dim{};
  float epsilon{};
  std::size_t input_bytes{};
  std::size_t weight_bytes{};
  double kernel_elapsed_ms{};
};

struct CudaRotaryEmbeddingIntoResult {
  int device_index{};
  std::uint64_t batch{};
  std::uint64_t head_count{};
  std::uint64_t head_dim{};
  std::uint64_t rotary_dim{};
  std::uint64_t position_offset{};
  float frequency_base{};
  double kernel_elapsed_ms{};
};

CudaRmsNormResult rms_norm_f32_device(const DeviceBuffer& input, const DeviceBuffer& weight,
                                      std::uint64_t width, float epsilon);

CudaRmsNormIntoResult rms_norm_f32_device_into(const DeviceBuffer& input,
                                               const DeviceBuffer& weight, DeviceBuffer& output,
                                               std::uint64_t width, float epsilon);

// Token-major [batch, width] F32 RMSNorm with a shared weight vector.
CudaRmsNormIntoResult rms_norm_f32_batched_device_into(
    const DeviceBuffer& input, const DeviceBuffer& weight, DeviceBuffer& output,
    std::uint64_t batch, std::uint64_t width, float epsilon);

CudaRmsNormQuantizeInt8DeviceScaleIntoResult rms_norm_f32_quantize_int8_symmetric_device_scale_into(
    const DeviceBuffer& input, const DeviceBuffer& weight, DeviceBuffer& output,
    DeviceBuffer& device_scale, std::uint64_t width, float epsilon);

// Materializes residual + update while producing the quantized RMSNorm activation
// consumed by the following rowwise INT8 projection.
CudaRmsNormQuantizeInt8DeviceScaleIntoResult
add_rms_norm_f32_quantize_int8_symmetric_device_scale_into(
    const DeviceBuffer& residual, const DeviceBuffer& update, const DeviceBuffer& norm_weight,
    DeviceBuffer& residual_output, DeviceBuffer& quantized_output, DeviceBuffer& device_scale,
    std::uint64_t width, float epsilon);

// Batched prefill variant. Input and output are token-major [batch, width],
// while norm_weight is shared across tokens and device_scale contains one
// positive activation scale per token.
CudaRmsNormQuantizeInt8BatchedIntoResult
rms_norm_f32_quantize_int8_symmetric_batched_device_scale_into(
    const DeviceBuffer& input, const DeviceBuffer& norm_weight, DeviceBuffer& output,
    DeviceBuffer& device_scales, std::uint64_t batch, std::uint64_t width, float epsilon);

// Batched residual + RMSNorm + INT8 quantization. The residual output is
// materialized for the later residual add while the quantized output and one
// device-resident scale per token feed the following rowwise INT8 GEMM.
CudaRmsNormQuantizeInt8BatchedIntoResult
add_rms_norm_f32_quantize_int8_symmetric_batched_device_scale_into(
    const DeviceBuffer& residual, const DeviceBuffer& update,
    const DeviceBuffer& norm_weight, DeviceBuffer& residual_output,
    DeviceBuffer& quantized_output, DeviceBuffer& device_scales,
    std::uint64_t batch, std::uint64_t width, float epsilon);

// Applies RMSNorm independently to every [token, head] vector in-place.
// The weight is shared by all heads, matching Qwen's q_norm/k_norm contract.
CudaHeadwiseRmsNormIntoResult rms_norm_f32_headwise_inplace_device_into(
    DeviceBuffer& values, const DeviceBuffer& weight, std::uint64_t batch,
    std::uint64_t head_count, std::uint64_t head_dim, float epsilon);

// Qwen3.5 full-attention Q projections store [Q_head, gate_head] for each
// head. Materialize the two token-major [batch, heads, head_dim] tensors.
void deinterleave_q_gate_f32_device_into(const DeviceBuffer& packed, DeviceBuffer& query,
                                         DeviceBuffer& gate, std::uint64_t batch,
                                         std::uint64_t head_count, std::uint64_t head_dim);

// Applies Qwen M-RoPE's half-split (NeoX) pairing to token-major
// [batch, heads, head_dim] values. Text-only Qwen M-RoPE uses the same token
// position on its first three axes, reducing to this rotary prefix transform.
CudaRotaryEmbeddingIntoResult rotary_embedding_f32_inplace_device_into(
    DeviceBuffer& values, std::uint64_t batch, std::uint64_t head_count,
    std::uint64_t head_dim, std::uint64_t rotary_dim, std::uint64_t position_offset,
    float frequency_base);

// Qwen3.5 text uses interleaved M-RoPE. Sections are expressed in rotary
// pairs, e.g. [11, 11, 10, 0], and each section's frequency progression is
// reset independently.
CudaRotaryEmbeddingIntoResult rotary_embedding_f32_inplace_imrope_device_into(
    DeviceBuffer& values, std::uint64_t batch, std::uint64_t head_count,
    std::uint64_t head_dim, std::uint64_t rotary_dim, std::uint64_t position_offset,
    float frequency_base, const std::uint32_t sections[4]);

CudaRotaryEmbeddingIntoResult rotary_embedding_f32_inplace_visible_context_device_into(
    DeviceBuffer& values, const DeviceBuffer& visible_context_length, std::uint64_t head_count,
    std::uint64_t head_dim, std::uint64_t rotary_dim, float frequency_base);

}  // namespace cubulate::cuda
