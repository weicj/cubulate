#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "cubulate/cuda/buffer.hpp"

namespace cubulate::cuda {

struct CudaQwen35ConvStepResult {
  int device_index{};
  std::uint64_t conv_kernel{};
  std::uint64_t channel_count{};
  std::size_t current_bytes{};
  std::size_t weight_bytes{};
  std::size_t state_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
  std::unique_ptr<DeviceBuffer> output;
};

struct CudaQwen35ConvStepIntoResult {
  int device_index{};
  std::uint64_t conv_kernel{};
  std::uint64_t channel_count{};
  std::size_t current_bytes{};
  std::size_t weight_bytes{};
  std::size_t state_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
};

struct CudaQwen35BatchedResult {
  int device_index{};
  std::uint64_t batch{};
  std::uint64_t state_size{};
  std::uint64_t head_count{};
  std::size_t input_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
};

struct CudaQwen35GatedDeltaNetResult {
  int device_index{};
  std::uint64_t state_size{};
  std::uint64_t head_count{};
  std::size_t q_bytes{};
  std::size_t k_bytes{};
  std::size_t v_bytes{};
  std::size_t g_bytes{};
  std::size_t beta_bytes{};
  std::size_t state_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
  std::unique_ptr<DeviceBuffer> output;
};

struct CudaQwen35GatedDeltaNetIntoResult {
  int device_index{};
  std::uint64_t state_size{};
  std::uint64_t head_count{};
  std::size_t q_bytes{};
  std::size_t k_bytes{};
  std::size_t v_bytes{};
  std::size_t g_bytes{};
  std::size_t beta_bytes{};
  std::size_t state_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
};

struct CudaQwen35PrepareIntoResult {
  int device_index{};
  std::uint64_t state_size{};
  std::uint64_t source_head_count{};
  std::uint64_t head_count{};
  float epsilon{};
  std::size_t conv_output_bytes{};
  std::size_t alpha_bytes{};
  std::size_t beta_bytes{};
  std::size_t dt_bias_bytes{};
  std::size_t ssm_a_bytes{};
  std::size_t q_bytes{};
  std::size_t k_bytes{};
  std::size_t v_bytes{};
  std::size_t g_bytes{};
  std::size_t beta_output_bytes{};
  double kernel_elapsed_ms{};
};

// Production Qwen3.5 state-size-128 layers can compute the short convolution
// and the following q/k/v/g/beta preparation in one launch. The fused form
// keeps the existing output/state contract while avoiding the intermediate
// conv-output global-memory round trip.
struct CudaQwen35ConvPrepareIntoResult {
  int device_index{};
  std::uint64_t conv_kernel{};
  std::uint64_t state_size{};
  std::uint64_t source_head_count{};
  std::uint64_t head_count{};
  float epsilon{};
  std::size_t current_bytes{};
  std::size_t weight_bytes{};
  std::size_t state_bytes{};
  std::size_t alpha_bytes{};
  std::size_t beta_bytes{};
  std::size_t dt_bias_bytes{};
  std::size_t ssm_a_bytes{};
  std::size_t q_bytes{};
  std::size_t k_bytes{};
  std::size_t v_bytes{};
  std::size_t g_bytes{};
  std::size_t beta_output_bytes{};
  double kernel_elapsed_ms{};
};

struct CudaQwen35HeadwiseRmsNormIntoResult {
  int device_index{};
  std::uint64_t state_size{};
  std::uint64_t head_count{};
  float epsilon{};
  std::size_t input_bytes{};
  std::size_t weight_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
};

CudaQwen35ConvStepResult qwen35_conv_step_f32_device(const DeviceBuffer& current,
                                                     const DeviceBuffer& weight,
                                                     DeviceBuffer& state,
                                                     std::uint64_t conv_kernel,
                                                     std::uint64_t channel_count);

CudaQwen35ConvStepIntoResult qwen35_conv_step_f32_device_into(
    const DeviceBuffer& current, const DeviceBuffer& weight, DeviceBuffer& state,
    DeviceBuffer& output, std::uint64_t conv_kernel, std::uint64_t channel_count);

CudaQwen35ConvStepIntoResult qwen35_conv_step_f32_batched_device_into(
    const DeviceBuffer& current, const DeviceBuffer& weight, DeviceBuffer& state,
    DeviceBuffer& output, std::uint64_t batch, std::uint64_t conv_kernel,
    std::uint64_t channel_count);

CudaQwen35GatedDeltaNetResult qwen35_gated_delta_net_f32_device(
    const DeviceBuffer& q_values, const DeviceBuffer& k_values, const DeviceBuffer& v_values,
    const DeviceBuffer& g_values, const DeviceBuffer& beta_values, DeviceBuffer& state,
    std::uint64_t state_size, std::uint64_t head_count);

CudaQwen35GatedDeltaNetIntoResult qwen35_gated_delta_net_f32_device_into(
    const DeviceBuffer& q_values, const DeviceBuffer& k_values, const DeviceBuffer& v_values,
    const DeviceBuffer& g_values, const DeviceBuffer& beta_values, DeviceBuffer& state,
    DeviceBuffer& output, std::uint64_t state_size, std::uint64_t head_count);

// Fuses the production state-size-128 DeltaNet output with the following
// headwise RMSNorm, avoiding an intermediate global-memory round trip.
CudaQwen35GatedDeltaNetIntoResult
qwen35_gated_delta_net_state128_headwise_rms_f32_device_into(
    const DeviceBuffer& q_values, const DeviceBuffer& k_values, const DeviceBuffer& v_values,
    const DeviceBuffer& g_values, const DeviceBuffer& beta_values, const DeviceBuffer& norm_weight,
    DeviceBuffer& state, DeviceBuffer& output, std::uint64_t head_count, float epsilon);

CudaQwen35BatchedResult qwen35_gated_delta_net_state128_headwise_rms_f32_batched_device_into(
    const DeviceBuffer& q_values, const DeviceBuffer& k_values, const DeviceBuffer& v_values,
    const DeviceBuffer& g_values, const DeviceBuffer& beta_values, const DeviceBuffer& norm_weight,
    DeviceBuffer& state, DeviceBuffer& output, std::uint64_t batch,
    std::uint64_t head_count, float epsilon);

// Batch-prefill candidate for the production state-size-128 Gated DeltaNet.
// It reformulates two recurrent steps at a time and keeps each state column in
// registers. The caller applies the following headwise RMSNorm separately.
// Decode deliberately remains on the one-token fused implementation above.
CudaQwen35BatchedResult qwen35_gated_delta_net_state128_chunk2_f32_batched_device_into(
    const DeviceBuffer& q_values, const DeviceBuffer& k_values, const DeviceBuffer& v_values,
    const DeviceBuffer& g_values, const DeviceBuffer& beta_values, DeviceBuffer& state,
    DeviceBuffer& output, DeviceBuffer& workspace, std::uint64_t batch, std::uint64_t head_count);


CudaQwen35BatchedResult qwen35_headwise_rms_norm_f32_batched_device_into(
    const DeviceBuffer& input, const DeviceBuffer& weight, DeviceBuffer& output,
    std::uint64_t batch, std::uint64_t state_size, std::uint64_t head_count, float epsilon);

// Fuses the state128 headwise RMSNorm with the following gated SiLU and
// per-token INT8 quantization used by the hybrid SSM output projection.
CudaQwen35BatchedResult qwen35_headwise_rms_silu_quantize_f32_batched_device_into(
    const DeviceBuffer& input, const DeviceBuffer& gate, const DeviceBuffer& norm_weight,
    DeviceBuffer& output, DeviceBuffer& scales, std::uint64_t batch,
    std::uint64_t state_size, std::uint64_t head_count, float epsilon);

CudaQwen35PrepareIntoResult qwen35_prepare_f32_device_into(
    const DeviceBuffer& conv_output, const DeviceBuffer& alpha_pre, const DeviceBuffer& beta_pre,
    const DeviceBuffer& dt_bias, const DeviceBuffer& ssm_a, DeviceBuffer& q_values,
    DeviceBuffer& k_values, DeviceBuffer& v_values, DeviceBuffer& g_values,
    DeviceBuffer& beta_values, std::uint64_t state_size, std::uint64_t source_head_count,
    std::uint64_t head_count, float epsilon);

CudaQwen35BatchedResult qwen35_prepare_f32_batched_device_into(
    const DeviceBuffer& conv_output, const DeviceBuffer& alpha_pre,
    const DeviceBuffer& beta_pre, const DeviceBuffer& dt_bias, const DeviceBuffer& ssm_a,
    DeviceBuffer& q_values, DeviceBuffer& k_values, DeviceBuffer& v_values,
    DeviceBuffer& g_values, DeviceBuffer& beta_values, std::uint64_t batch,
    std::uint64_t state_size, std::uint64_t source_head_count, std::uint64_t head_count,
    float epsilon);

CudaQwen35ConvPrepareIntoResult qwen35_conv_prepare_f32_device_into(
    const DeviceBuffer& current, const DeviceBuffer& weight, DeviceBuffer& state,
    std::uint64_t conv_kernel, const DeviceBuffer& alpha_pre, const DeviceBuffer& beta_pre,
    const DeviceBuffer& dt_bias, const DeviceBuffer& ssm_a, DeviceBuffer& q_values,
    DeviceBuffer& k_values, DeviceBuffer& v_values, DeviceBuffer& g_values,
    DeviceBuffer& beta_values, std::uint64_t state_size, std::uint64_t source_head_count,
    std::uint64_t head_count, float epsilon);

// Fused batch-prefill conv/prepare path for the production state-size-128,
// two-target-head geometry.  Each source-head CTA walks the prompt in order
// and writes q/k/v/g/beta directly, avoiding a global conv-output tensor.
CudaQwen35ConvPrepareIntoResult qwen35_conv_prepare_f32_batched_state128_device_into(
    const DeviceBuffer& current, const DeviceBuffer& weight, DeviceBuffer& state,
    std::uint64_t conv_kernel, const DeviceBuffer& alpha_pre, const DeviceBuffer& beta_pre,
    const DeviceBuffer& dt_bias, const DeviceBuffer& ssm_a, DeviceBuffer& q_values,
    DeviceBuffer& k_values, DeviceBuffer& v_values, DeviceBuffer& g_values,
    DeviceBuffer& beta_values, std::uint64_t batch, std::uint64_t state_size,
    std::uint64_t source_head_count, std::uint64_t head_count, float epsilon);

CudaQwen35HeadwiseRmsNormIntoResult qwen35_headwise_rms_norm_f32_device_into(
    const DeviceBuffer& input, const DeviceBuffer& weight, DeviceBuffer& output,
    std::uint64_t state_size, std::uint64_t head_count, float epsilon);

}  // namespace cubulate::cuda
