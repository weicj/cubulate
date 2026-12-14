#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include "cubulate/cuda/norm.hpp"
#include "cubulate/cuda/timing.hpp"

namespace cubulate::cuda {
namespace {

void check(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(status));
  }
}

class DeviceGuard {
 public:
  explicit DeviceGuard(int target_device) {
    check(cudaGetDevice(&previous_device_), "cudaGetDevice");
    if (previous_device_ != target_device) {
      check(cudaSetDevice(target_device), "cudaSetDevice");
      switched_ = true;
    }
  }

  ~DeviceGuard() {
    if (switched_) {
      (void)cudaSetDevice(previous_device_);
    }
  }

  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;

 private:
  int previous_device_{};
  bool switched_{};
};

class EventTimer {
 public:
  EventTimer() {
    if (!kernel_timing_enabled()) {
      return;
    }
    check(cudaEventCreate(&start_event_), "cudaEventCreate CUDA RMSNorm start");
    check(cudaEventCreate(&stop_event_), "cudaEventCreate CUDA RMSNorm stop");
  }

  ~EventTimer() {
    if (start_event_ != nullptr) {
      (void)cudaEventDestroy(start_event_);
    }
    if (stop_event_ != nullptr) {
      (void)cudaEventDestroy(stop_event_);
    }
  }

  void start() {
    if (start_event_ == nullptr) {
      return;
    }
    check(cudaEventRecord(start_event_), "cudaEventRecord CUDA RMSNorm start");
  }

  double stop() {
    if (stop_event_ == nullptr) {
      return 0.0;
    }
    check(cudaEventRecord(stop_event_), "cudaEventRecord CUDA RMSNorm stop");
    check(cudaEventSynchronize(stop_event_), "cudaEventSynchronize CUDA RMSNorm stop");
    float kernel_ms = 0.0F;
    check(cudaEventElapsedTime(&kernel_ms, start_event_, stop_event_), "cudaEventElapsedTime");
    return static_cast<double>(kernel_ms);
  }

 private:
  cudaEvent_t start_event_{};
  cudaEvent_t stop_event_{};
};

std::size_t checked_to_size(std::uint64_t value, const std::string& context) {
  if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error(context + " is too large for this platform");
  }
  return static_cast<std::size_t>(value);
}

std::size_t bytes_for_f32_count(std::uint64_t count, const std::string& context) {
  if (count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max() / sizeof(float))) {
    throw std::runtime_error(context + " byte count overflow");
  }
  return static_cast<std::size_t>(count) * sizeof(float);
}

std::size_t bytes_for_i8_count(std::uint64_t count, const std::string& context) {
  return checked_to_size(count, context);
}

constexpr std::size_t kDeviceScaleBytes = sizeof(float);
constexpr std::size_t kDeviceScaleAndSumBytes = sizeof(float) + sizeof(std::int32_t);

__device__ std::int8_t quantize_symmetric_to_i8_device(float value, float scale) {
  const auto scaled = value / scale;
  const auto rounded = scaled >= 0.0F ? floorf(scaled + 0.5F) : ceilf(scaled - 0.5F);
  const auto clamped = fminf(127.0F, fmaxf(-127.0F, rounded));
  return static_cast<std::int8_t>(clamped);
}

__global__ void rms_norm_f32_kernel(const float* input, const float* weight, float* output,
                                    std::uint64_t width, float epsilon) {
  extern __shared__ float partial_sums[];

  float sum = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    const float value = input[index];
    sum += value * value;
  }
  partial_sums[threadIdx.x] = sum;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partial_sums[threadIdx.x] += partial_sums[threadIdx.x + stride];
    }
    __syncthreads();
  }

  const float mean_square = partial_sums[0] / static_cast<float>(width);
  const float inv_rms = rsqrtf(mean_square + epsilon);
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    output[index] = input[index] * inv_rms * weight[index];
  }
}

__global__ void rms_norm_f32_batched_kernel(const float* input, const float* weight,
                                            float* output, std::uint64_t batch,
                                            std::uint64_t width, float epsilon) {
  const auto token = static_cast<std::uint64_t>(blockIdx.x);
  if (token >= batch) return;
  extern __shared__ float partial_sums[];
  const auto* row = input + token * width;
  auto* out = output + token * width;
  float sum = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    const float value = row[index];
    sum += value * value;
  }
  partial_sums[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) partial_sums[threadIdx.x] += partial_sums[threadIdx.x + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(partial_sums[0] / static_cast<float>(width) + epsilon);
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x)
    out[index] = row[index] * scale * weight[index];
}

__global__ void rms_norm_f32_quantize_int8_symmetric_device_scale_kernel(
    const float* input, const float* weight, std::int8_t* output, float* scale, std::uint64_t width,
    float epsilon) {
  extern __shared__ float partial_values[];

  float sum = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    const float value = input[index];
    sum += value * value;
  }
  partial_values[threadIdx.x] = sum;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partial_values[threadIdx.x] += partial_values[threadIdx.x + stride];
    }
    __syncthreads();
  }

  const float inv_rms = rsqrtf(partial_values[0] / static_cast<float>(width) + epsilon);
  float local_max_abs = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    local_max_abs = fmaxf(local_max_abs, fabsf(input[index] * inv_rms * weight[index]));
  }
  partial_values[threadIdx.x] = local_max_abs;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partial_values[threadIdx.x] =
          fmaxf(partial_values[threadIdx.x], partial_values[threadIdx.x + stride]);
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    scale[0] = partial_values[0] == 0.0F ? 1.0F : partial_values[0] / 127.0F;
  }
  __syncthreads();

  std::int32_t local_sum = 0;
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    const auto value = quantize_symmetric_to_i8_device(input[index] * inv_rms * weight[index],
                                                        scale[0]);
    output[index] = value;
    local_sum += static_cast<std::int32_t>(value);
  }
  reinterpret_cast<std::int32_t*>(partial_values)[threadIdx.x] = local_sum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      reinterpret_cast<std::int32_t*>(partial_values)[threadIdx.x] +=
          reinterpret_cast<std::int32_t*>(partial_values)[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    *reinterpret_cast<std::int32_t*>(reinterpret_cast<std::uint8_t*>(scale) +
                                     kDeviceScaleBytes) =
        reinterpret_cast<std::int32_t*>(partial_values)[0];
  }
}

__global__ void rms_norm_f32_quantize_int8_symmetric_batched_device_scale_kernel(
    const float* input, const float* weight, std::int8_t* output, float* scales,
    std::uint64_t batch, std::uint64_t width, float epsilon) {
  extern __shared__ float partial_values[];
  const auto token = static_cast<std::uint64_t>(blockIdx.x);
  if (token >= batch) {
    return;
  }
  const auto input_base = token * width;
  float sum = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    const float value = input[input_base + index];
    sum += value * value;
  }
  partial_values[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partial_values[threadIdx.x] += partial_values[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float inv_rms = rsqrtf(partial_values[0] / static_cast<float>(width) + epsilon);
  float local_max_abs = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    local_max_abs = fmaxf(local_max_abs, fabsf(input[input_base + index] * inv_rms * weight[index]));
  }
  partial_values[threadIdx.x] = local_max_abs;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partial_values[threadIdx.x] =
          fmaxf(partial_values[threadIdx.x], partial_values[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    scales[token] = partial_values[0] == 0.0F ? 1.0F : partial_values[0] / 127.0F;
  }
  __syncthreads();
  const float scale = scales[token];
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    output[input_base + index] = quantize_symmetric_to_i8_device(
        input[input_base + index] * inv_rms * weight[index], scale);
  }
}

__global__ void add_rms_norm_f32_quantize_int8_symmetric_batched_device_scale_kernel(
    const float* residual, const float* update, const float* weight,
    float* residual_output, std::int8_t* quantized_output, float* scales,
    std::uint64_t batch, std::uint64_t width, float epsilon) {
  extern __shared__ float partial_values[];
  const auto token = static_cast<std::uint64_t>(blockIdx.x);
  if (token >= batch) return;
  const auto base = token * width;
  float sum = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    const float value = residual[base + index] + update[base + index];
    residual_output[base + index] = value;
    sum += value * value;
  }
  partial_values[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride)
      partial_values[threadIdx.x] += partial_values[threadIdx.x + stride];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(partial_values[0] / static_cast<float>(width) + epsilon);
  float local_max_abs = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    const float normalized = (residual[base + index] + update[base + index]) * inv_rms *
                             weight[index];
    local_max_abs = fmaxf(local_max_abs, fabsf(normalized));
  }
  partial_values[threadIdx.x] = local_max_abs;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride)
      partial_values[threadIdx.x] = fmaxf(partial_values[threadIdx.x],
                                           partial_values[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0)
    scales[token] = partial_values[0] == 0.0F ? 1.0F : partial_values[0] / 127.0F;
  __syncthreads();
  const float scale = scales[token];
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    const float normalized = (residual[base + index] + update[base + index]) * inv_rms *
                             weight[index];
    quantized_output[base + index] = quantize_symmetric_to_i8_device(normalized, scale);
  }
}

__global__ void add_rms_norm_f32_quantize_int8_symmetric_device_scale_kernel(
    const float* residual, const float* update, const float* weight, float* residual_output,
    std::int8_t* quantized_output, float* scale, std::uint64_t width, float epsilon) {
  extern __shared__ float partial_values[];

  float sum = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    const float value = residual[index] + update[index];
    residual_output[index] = value;
    sum += value * value;
  }
  partial_values[threadIdx.x] = sum;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partial_values[threadIdx.x] += partial_values[threadIdx.x + stride];
    }
    __syncthreads();
  }

  const float inv_rms = rsqrtf(partial_values[0] / static_cast<float>(width) + epsilon);
  float local_max_abs = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    const float normalized = (residual[index] + update[index]) * inv_rms * weight[index];
    local_max_abs = fmaxf(local_max_abs, fabsf(normalized));
  }
  partial_values[threadIdx.x] = local_max_abs;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partial_values[threadIdx.x] =
          fmaxf(partial_values[threadIdx.x], partial_values[threadIdx.x + stride]);
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    scale[0] = partial_values[0] == 0.0F ? 1.0F : partial_values[0] / 127.0F;
  }
  __syncthreads();

  std::int32_t local_sum = 0;
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    const float normalized = (residual[index] + update[index]) * inv_rms * weight[index];
    const auto value = quantize_symmetric_to_i8_device(normalized, scale[0]);
    quantized_output[index] = value;
    local_sum += static_cast<std::int32_t>(value);
  }
  reinterpret_cast<std::int32_t*>(partial_values)[threadIdx.x] = local_sum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      reinterpret_cast<std::int32_t*>(partial_values)[threadIdx.x] +=
          reinterpret_cast<std::int32_t*>(partial_values)[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    *reinterpret_cast<std::int32_t*>(reinterpret_cast<std::uint8_t*>(scale) +
                                     kDeviceScaleBytes) =
        reinterpret_cast<std::int32_t*>(partial_values)[0];
  }
}

double launch_rms_norm_f32_kernel(const void* input_device_ptr, const void* weight_device_ptr,
                                  void* output_device_ptr, std::uint64_t width, float epsilon) {
  if (input_device_ptr == nullptr) {
    throw std::runtime_error("CUDA RMSNorm input device pointer cannot be null");
  }
  if (weight_device_ptr == nullptr) {
    throw std::runtime_error("CUDA RMSNorm weight device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA RMSNorm output device pointer cannot be null");
  }

  constexpr int kBlockSize = 256;

  const auto* input = static_cast<const float*>(input_device_ptr);
  const auto* weight = static_cast<const float*>(weight_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);
  const auto shared_bytes = static_cast<std::size_t>(kBlockSize) * sizeof(float);

  EventTimer timer;
  timer.start();
  rms_norm_f32_kernel<<<1, kBlockSize, shared_bytes>>>(input, weight, output, width, epsilon);
  check(cudaGetLastError(), "rms_norm_f32_kernel launch");
  return timer.stop();
}

double launch_rms_norm_f32_quantize_int8_symmetric_device_scale_kernel(
    const void* input_device_ptr, const void* weight_device_ptr, void* output_device_ptr,
    void* scale_device_ptr, std::uint64_t width, float epsilon) {
  if (input_device_ptr == nullptr) {
    throw std::runtime_error("CUDA RMSNorm INT8 input device pointer cannot be null");
  }
  if (weight_device_ptr == nullptr) {
    throw std::runtime_error("CUDA RMSNorm INT8 weight device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA RMSNorm INT8 output device pointer cannot be null");
  }
  if (scale_device_ptr == nullptr) {
    throw std::runtime_error("CUDA RMSNorm INT8 scale device pointer cannot be null");
  }

  constexpr int kBlockSize = 256;
  const auto* input = static_cast<const float*>(input_device_ptr);
  const auto* weight = static_cast<const float*>(weight_device_ptr);
  auto* output = static_cast<std::int8_t*>(output_device_ptr);
  auto* scale = static_cast<float*>(scale_device_ptr);
  const auto shared_bytes = static_cast<std::size_t>(kBlockSize) * sizeof(float);

  EventTimer timer;
  timer.start();
  rms_norm_f32_quantize_int8_symmetric_device_scale_kernel<<<1, kBlockSize, shared_bytes>>>(
      input, weight, output, scale, width, epsilon);
  check(cudaGetLastError(), "rms_norm_f32_quantize_int8_symmetric_device_scale_kernel launch");
  return timer.stop();
}

double launch_add_rms_norm_f32_quantize_int8_symmetric_device_scale_kernel(
    const void* residual_device_ptr, const void* update_device_ptr, const void* weight_device_ptr,
    void* residual_output_device_ptr, void* quantized_output_device_ptr, void* scale_device_ptr,
    std::uint64_t width, float epsilon) {
  if (residual_device_ptr == nullptr || update_device_ptr == nullptr || weight_device_ptr == nullptr ||
      residual_output_device_ptr == nullptr || quantized_output_device_ptr == nullptr ||
      scale_device_ptr == nullptr) {
    throw std::runtime_error("CUDA residual RMSNorm INT8 device pointer cannot be null");
  }

  constexpr int kBlockSize = 256;
  const auto shared_bytes = static_cast<std::size_t>(kBlockSize) * sizeof(float);
  EventTimer timer;
  timer.start();
  add_rms_norm_f32_quantize_int8_symmetric_device_scale_kernel<<<1, kBlockSize, shared_bytes>>>(
      static_cast<const float*>(residual_device_ptr), static_cast<const float*>(update_device_ptr),
      static_cast<const float*>(weight_device_ptr), static_cast<float*>(residual_output_device_ptr),
      static_cast<std::int8_t*>(quantized_output_device_ptr), static_cast<float*>(scale_device_ptr),
      width, epsilon);
  check(cudaGetLastError(), "add_rms_norm_f32_quantize_int8_symmetric_device_scale_kernel launch");
  return timer.stop();
}

__global__ void rms_norm_f32_headwise_inplace_kernel(float* values, const float* weight,
                                                     std::uint64_t head_dim, float epsilon) {
  extern __shared__ float partials[];
  const auto vector = static_cast<std::uint64_t>(blockIdx.x);
  auto* value = values + vector * head_dim;
  float sum = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < head_dim; index += blockDim.x) {
    sum += value[index] * value[index];
  }
  partials[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) partials[threadIdx.x] += partials[threadIdx.x + stride];
    __syncthreads();
  }
  const auto inv_rms = rsqrtf(partials[0] / static_cast<float>(head_dim) + epsilon);
  for (std::uint64_t index = threadIdx.x; index < head_dim; index += blockDim.x) {
    value[index] = value[index] * inv_rms * weight[index];
  }
}

__global__ void rotary_embedding_f32_inplace_kernel(float* values, std::uint64_t head_count,
                                                     std::uint64_t head_dim,
                                                     std::uint64_t rotary_dim,
                                                     std::uint64_t position_offset,
                                                     float frequency_base) {
  const auto vector = static_cast<std::uint64_t>(blockIdx.x);
  const auto token = vector / head_count;
  auto* value = values + vector * head_dim;
  const auto pair_count = rotary_dim / 2U;
  for (std::uint64_t pair = threadIdx.x; pair < pair_count; pair += blockDim.x) {
    const auto exponent = static_cast<float>(pair * 2U) / static_cast<float>(rotary_dim);
    const auto theta = static_cast<float>(position_offset + token) * powf(frequency_base, -exponent);
    const auto cosine = cosf(theta);
    const auto sine = sinf(theta);
    const auto first = value[pair];
    const auto second = value[pair + pair_count];
    value[pair] = first * cosine - second * sine;
    value[pair + pair_count] = first * sine + second * cosine;
  }
}

__global__ void rotary_embedding_f32_inplace_imrope_kernel(
    float* values, std::uint64_t head_count, std::uint64_t head_dim,
    std::uint64_t rotary_dim, std::uint64_t position_offset, float frequency_base,
    const std::uint32_t* sections) {
  const auto vector = static_cast<std::uint64_t>(blockIdx.x);
  const auto token = vector / head_count;
  auto* value = values + vector * head_dim;
  const auto pair_count = rotary_dim / 2U;
  const auto section_period = sections[0] + sections[1] + sections[2] + sections[3];
  if (section_period == 0) return;
  for (std::uint64_t pair = threadIdx.x; pair < pair_count; pair += blockDim.x) {
    // IMRoPE changes which position axis supplies theta; for text-only
    // Qwen3.5 all four axes carry the same scalar position. The frequency
    // exponent nevertheless remains the global rotary pair index.
    const auto exponent = static_cast<float>(pair * 2U) / static_cast<float>(rotary_dim);
    const auto theta = static_cast<float>(position_offset + token) *
                       powf(frequency_base, -exponent);
    const auto cosine = cosf(theta);
    const auto sine = sinf(theta);
    const auto first = value[pair];
    const auto second = value[pair + pair_count];
    value[pair] = first * cosine - second * sine;
    value[pair + pair_count] = first * sine + second * cosine;
  }
}

__global__ void rotary_embedding_f32_inplace_visible_context_kernel(
    float* values, const std::uint64_t* visible_context_length, std::uint64_t head_count,
    std::uint64_t head_dim, std::uint64_t rotary_dim, float frequency_base) {
  const auto vector = static_cast<std::uint64_t>(blockIdx.x);
  const auto position = visible_context_length[0] - 1U;
  auto* value = values + vector * head_dim;
  const auto pair_count = rotary_dim / 2U;
  for (std::uint64_t pair = threadIdx.x; pair < pair_count; pair += blockDim.x) {
    const auto exponent = static_cast<float>(pair * 2U) / static_cast<float>(rotary_dim);
    const auto theta = static_cast<float>(position) * powf(frequency_base, -exponent);
    const auto cosine = cosf(theta);
    const auto sine = sinf(theta);
    const auto first = value[pair];
    const auto second = value[pair + pair_count];
    value[pair] = first * cosine - second * sine;
    value[pair + pair_count] = first * sine + second * cosine;
  }
}

__global__ void deinterleave_q_gate_f32_kernel(const float* packed, float* query, float* gate,
                                                std::uint64_t head_count,
                                                std::uint64_t head_dim,
                                                std::uint64_t value_count) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= value_count) return;
  const auto values_per_token = head_count * head_dim;
  const auto token = index / values_per_token;
  const auto feature = index - token * values_per_token;
  const auto head = feature / head_dim;
  const auto dim = feature - head * head_dim;
  const auto packed_offset = token * values_per_token * 2U + head * head_dim * 2U + dim;
  query[index] = packed[packed_offset];
  gate[index] = packed[packed_offset + head_dim];
}

double launch_rms_norm_f32_headwise_inplace_kernel(void* values_device_ptr,
                                                    const void* weight_device_ptr,
                                                    std::uint64_t vector_count,
                                                    std::uint64_t head_dim, float epsilon) {
  constexpr int kBlockSize = 256;
  EventTimer timer;
  timer.start();
  rms_norm_f32_headwise_inplace_kernel<<<static_cast<unsigned int>(vector_count), kBlockSize,
                                          kBlockSize * sizeof(float)>>>(
      static_cast<float*>(values_device_ptr), static_cast<const float*>(weight_device_ptr),
      head_dim, epsilon);
  check(cudaGetLastError(), "rms_norm_f32_headwise_inplace_kernel launch");
  return timer.stop();
}

double launch_rotary_embedding_f32_inplace_kernel(void* values_device_ptr,
                                                   std::uint64_t batch,
                                                   std::uint64_t head_count,
                                                   std::uint64_t head_dim,
                                                   std::uint64_t rotary_dim,
                                                   std::uint64_t position_offset,
                                                   float frequency_base) {
  constexpr int kBlockSize = 128;
  EventTimer timer;
  timer.start();
  rotary_embedding_f32_inplace_kernel<<<static_cast<unsigned int>(batch * head_count), kBlockSize>>>(
      static_cast<float*>(values_device_ptr), head_count, head_dim, rotary_dim,
      position_offset, frequency_base);
  check(cudaGetLastError(), "rotary_embedding_f32_inplace_kernel launch");
  return timer.stop();
}

double launch_rotary_embedding_f32_inplace_visible_context_kernel(
    void* values_device_ptr, const void* visible_context_length_device_ptr,
    std::uint64_t head_count, std::uint64_t head_dim, std::uint64_t rotary_dim,
    float frequency_base) {
  constexpr int kBlockSize = 128;
  EventTimer timer;
  timer.start();
  rotary_embedding_f32_inplace_visible_context_kernel<<<static_cast<unsigned int>(head_count),
                                                         kBlockSize>>>(
      static_cast<float*>(values_device_ptr),
      static_cast<const std::uint64_t*>(visible_context_length_device_ptr), head_count, head_dim,
      rotary_dim, frequency_base);
  check(cudaGetLastError(), "rotary_embedding_f32_inplace_visible_context_kernel launch");
  return timer.stop();
}

void launch_deinterleave_q_gate_f32_kernel(const void* packed_device_ptr, void* query_device_ptr,
                                           void* gate_device_ptr, std::uint64_t head_count,
                                           std::uint64_t head_dim, std::uint64_t value_count) {
  constexpr int kBlockSize = 256;
  const auto blocks = static_cast<unsigned int>((value_count + kBlockSize - 1U) / kBlockSize);
  deinterleave_q_gate_f32_kernel<<<blocks, kBlockSize>>>(
      static_cast<const float*>(packed_device_ptr), static_cast<float*>(query_device_ptr),
      static_cast<float*>(gate_device_ptr), head_count, head_dim, value_count);
  check(cudaGetLastError(), "deinterleave_q_gate_f32_kernel launch");
}

}  // namespace

CudaRmsNormIntoResult rms_norm_f32_device_into(const DeviceBuffer& input,
                                               const DeviceBuffer& weight, DeviceBuffer& output,
                                               std::uint64_t width, float epsilon) {
  if (input.device_index() < 0) {
    throw std::runtime_error("CUDA RMSNorm input buffer has no device");
  }
  if (weight.device_index() < 0) {
    throw std::runtime_error("CUDA RMSNorm weight buffer has no device");
  }
  if (output.device_index() < 0) {
    throw std::runtime_error("CUDA RMSNorm output buffer has no device");
  }
  if (input.device_index() != weight.device_index() ||
      input.device_index() != output.device_index()) {
    throw std::runtime_error("CUDA RMSNorm buffers must be on the same device");
  }
  if (width == 0) {
    throw std::runtime_error("CUDA RMSNorm width must be greater than zero");
  }
  if (epsilon <= 0.0F) {
    throw std::runtime_error("CUDA RMSNorm epsilon must be greater than zero");
  }

  (void)checked_to_size(width, "CUDA RMSNorm width");
  const auto required_bytes = bytes_for_f32_count(width, "CUDA RMSNorm");
  if (input.size_bytes() < required_bytes) {
    throw std::runtime_error("CUDA RMSNorm input buffer is smaller than width*sizeof(float)");
  }
  if (weight.size_bytes() < required_bytes) {
    throw std::runtime_error("CUDA RMSNorm weight buffer is smaller than width*sizeof(float)");
  }
  if (output.size_bytes() < required_bytes) {
    throw std::runtime_error("CUDA RMSNorm output buffer is smaller than width*sizeof(float)");
  }

  CudaRmsNormIntoResult result;
  result.device_index = input.device_index();
  result.width = width;
  result.epsilon = epsilon;
  result.input_bytes = required_bytes;
  result.weight_bytes = required_bytes;
  result.output_bytes = required_bytes;

  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms =
      launch_rms_norm_f32_kernel(input.data(), weight.data(), output.data(), width, epsilon);
  return result;
}

CudaRmsNormIntoResult rms_norm_f32_batched_device_into(
    const DeviceBuffer& input, const DeviceBuffer& weight, DeviceBuffer& output,
    std::uint64_t batch, std::uint64_t width, float epsilon) {
  if (batch == 0 || width == 0 || epsilon <= 0.0F || input.device_index() < 0 ||
      weight.device_index() != input.device_index() || output.device_index() != input.device_index()) {
    throw std::runtime_error("CUDA batched RMSNorm has invalid geometry or device buffers");
  }
  const auto elements = batch * width;
  const auto input_bytes = bytes_for_f32_count(elements, "CUDA batched RMSNorm input");
  const auto weight_bytes = bytes_for_f32_count(width, "CUDA batched RMSNorm weight");
  if (input.size_bytes() < input_bytes || weight.size_bytes() < weight_bytes ||
      output.size_bytes() < input_bytes) {
    throw std::runtime_error("CUDA batched RMSNorm buffer is smaller than required");
  }
  CudaRmsNormIntoResult result;
  result.device_index = input.device_index(); result.width = width; result.epsilon = epsilon;
  result.input_bytes = input_bytes; result.weight_bytes = weight_bytes; result.output_bytes = input_bytes;
  DeviceGuard guard(result.device_index);
  constexpr int kBlockSize = 256;
  EventTimer timer; timer.start();
  rms_norm_f32_batched_kernel<<<static_cast<unsigned int>(batch), kBlockSize,
                                kBlockSize * sizeof(float)>>>(
      static_cast<const float*>(input.data()), static_cast<const float*>(weight.data()),
      static_cast<float*>(output.data()), batch, width, epsilon);
  check(cudaGetLastError(), "rms_norm_f32_batched_kernel launch");
  result.kernel_elapsed_ms = timer.stop();
  return result;
}

CudaRmsNormQuantizeInt8DeviceScaleIntoResult rms_norm_f32_quantize_int8_symmetric_device_scale_into(
    const DeviceBuffer& input, const DeviceBuffer& weight, DeviceBuffer& output,
    DeviceBuffer& device_scale, std::uint64_t width, float epsilon) {
  if (input.device_index() < 0 || weight.device_index() < 0 || output.device_index() < 0 ||
      device_scale.device_index() < 0) {
    throw std::runtime_error("CUDA RMSNorm INT8 buffers must have a device");
  }
  const auto device_index = input.device_index();
  if (device_index != weight.device_index() || device_index != output.device_index() ||
      device_index != device_scale.device_index()) {
    throw std::runtime_error("CUDA RMSNorm INT8 buffers must be on the same device");
  }
  if (width == 0) {
    throw std::runtime_error("CUDA RMSNorm INT8 width must be greater than zero");
  }
  if (epsilon <= 0.0F) {
    throw std::runtime_error("CUDA RMSNorm INT8 epsilon must be greater than zero");
  }

  const auto f32_bytes = bytes_for_f32_count(width, "CUDA RMSNorm INT8");
  const auto i8_bytes = bytes_for_i8_count(width, "CUDA RMSNorm INT8 output");
  if (input.size_bytes() < f32_bytes) {
    throw std::runtime_error("CUDA RMSNorm INT8 input buffer is smaller than width*sizeof(float)");
  }
  if (weight.size_bytes() < f32_bytes) {
    throw std::runtime_error("CUDA RMSNorm INT8 weight buffer is smaller than width*sizeof(float)");
  }
  if (output.size_bytes() < i8_bytes) {
    throw std::runtime_error("CUDA RMSNorm INT8 output buffer is smaller than width*sizeof(int8)");
  }
  if (device_scale.size_bytes() < kDeviceScaleAndSumBytes) {
    throw std::runtime_error("CUDA RMSNorm INT8 scale workspace is too small");
  }

  CudaRmsNormQuantizeInt8DeviceScaleIntoResult result;
  result.device_index = device_index;
  result.width = width;
  result.epsilon = epsilon;
  result.input_bytes = f32_bytes;
  result.weight_bytes = f32_bytes;
  result.output_bytes = i8_bytes;
  result.scale_device_resident = true;

  DeviceGuard guard(device_index);
  result.kernel_elapsed_ms = launch_rms_norm_f32_quantize_int8_symmetric_device_scale_kernel(
      input.data(), weight.data(), output.data(), device_scale.data(), width, epsilon);
  return result;
}

CudaRmsNormQuantizeInt8DeviceScaleIntoResult
add_rms_norm_f32_quantize_int8_symmetric_device_scale_into(
    const DeviceBuffer& residual, const DeviceBuffer& update, const DeviceBuffer& norm_weight,
    DeviceBuffer& residual_output, DeviceBuffer& quantized_output, DeviceBuffer& device_scale,
    std::uint64_t width, float epsilon) {
  if (residual.device_index() < 0 || update.device_index() < 0 || norm_weight.device_index() < 0 ||
      residual_output.device_index() < 0 || quantized_output.device_index() < 0 ||
      device_scale.device_index() < 0) {
    throw std::runtime_error("CUDA residual RMSNorm INT8 buffers must have a device");
  }
  const auto device_index = residual.device_index();
  if (update.device_index() != device_index || norm_weight.device_index() != device_index ||
      residual_output.device_index() != device_index || quantized_output.device_index() != device_index ||
      device_scale.device_index() != device_index) {
    throw std::runtime_error("CUDA residual RMSNorm INT8 buffers must be on the same device");
  }
  if (width == 0 || epsilon <= 0.0F) {
    throw std::runtime_error("CUDA residual RMSNorm INT8 requires positive width and epsilon");
  }

  const auto f32_bytes = bytes_for_f32_count(width, "CUDA residual RMSNorm INT8");
  const auto i8_bytes = bytes_for_i8_count(width, "CUDA residual RMSNorm INT8 output");
  if (residual.size_bytes() < f32_bytes || update.size_bytes() < f32_bytes ||
      norm_weight.size_bytes() < f32_bytes || residual_output.size_bytes() < f32_bytes ||
      quantized_output.size_bytes() < i8_bytes ||
      device_scale.size_bytes() < kDeviceScaleAndSumBytes) {
    throw std::runtime_error("CUDA residual RMSNorm INT8 buffer is too small");
  }

  CudaRmsNormQuantizeInt8DeviceScaleIntoResult result;
  result.device_index = device_index;
  result.width = width;
  result.epsilon = epsilon;
  result.input_bytes = f32_bytes;
  result.weight_bytes = f32_bytes;
  result.output_bytes = i8_bytes;
  result.scale_device_resident = true;
  DeviceGuard guard(device_index);
  result.kernel_elapsed_ms = launch_add_rms_norm_f32_quantize_int8_symmetric_device_scale_kernel(
      residual.data(), update.data(), norm_weight.data(), residual_output.data(),
      quantized_output.data(), device_scale.data(), width, epsilon);
  return result;
}

CudaRmsNormQuantizeInt8BatchedIntoResult
rms_norm_f32_quantize_int8_symmetric_batched_device_scale_into(
    const DeviceBuffer& input, const DeviceBuffer& norm_weight, DeviceBuffer& output,
    DeviceBuffer& device_scales, std::uint64_t batch, std::uint64_t width, float epsilon) {
  if (input.device_index() < 0 || norm_weight.device_index() < 0 || output.device_index() < 0 ||
      device_scales.device_index() < 0) {
    throw std::runtime_error("CUDA batched RMSNorm INT8 buffers must have a device");
  }
  const auto device_index = input.device_index();
  if (norm_weight.device_index() != device_index || output.device_index() != device_index ||
      device_scales.device_index() != device_index) {
    throw std::runtime_error("CUDA batched RMSNorm INT8 buffers must share one device");
  }
  if (batch == 0 || width == 0 || epsilon <= 0.0F) {
    throw std::runtime_error("CUDA batched RMSNorm INT8 dimensions must be positive");
  }
  const auto width_u = checked_to_size(width, "CUDA batched RMSNorm width");
  const auto batch_u = checked_to_size(batch, "CUDA batched RMSNorm batch");
  if (batch_u > std::numeric_limits<std::size_t>::max() / width_u) {
    throw std::runtime_error("CUDA batched RMSNorm element count overflow");
  }
  const auto elements = static_cast<std::uint64_t>(batch_u * width_u);
  const auto input_bytes = bytes_for_f32_count(elements, "CUDA batched RMSNorm input");
  const auto weight_bytes = bytes_for_f32_count(width, "CUDA batched RMSNorm weight");
  const auto output_bytes = bytes_for_i8_count(elements, "CUDA batched RMSNorm output");
  const auto scale_bytes = bytes_for_f32_count(batch, "CUDA batched RMSNorm scales");
  if (input.size_bytes() < input_bytes || norm_weight.size_bytes() < weight_bytes ||
      output.size_bytes() < output_bytes || device_scales.size_bytes() < scale_bytes) {
    throw std::runtime_error("CUDA batched RMSNorm INT8 workspace is too small");
  }

  CudaRmsNormQuantizeInt8BatchedIntoResult result;
  result.device_index = device_index;
  result.batch = batch;
  result.width = width;
  result.epsilon = epsilon;
  result.input_bytes = input_bytes;
  result.weight_bytes = weight_bytes;
  result.output_bytes = output_bytes;
  result.scale_bytes = scale_bytes;
  result.scales_device_resident = true;

  DeviceGuard guard(device_index);
  constexpr int kBlockSize = 256;
  EventTimer timer;
  timer.start();
  rms_norm_f32_quantize_int8_symmetric_batched_device_scale_kernel<<<
      static_cast<unsigned int>(batch), kBlockSize,
      static_cast<std::size_t>(kBlockSize) * sizeof(float)>>>(
      static_cast<const float*>(input.data()), static_cast<const float*>(norm_weight.data()),
      static_cast<std::int8_t*>(output.data()), static_cast<float*>(device_scales.data()), batch,
      width, epsilon);
  check(cudaGetLastError(),
        "rms_norm_f32_quantize_int8_symmetric_batched_device_scale_kernel launch");
  result.kernel_elapsed_ms = timer.stop();
  return result;
}

CudaRmsNormQuantizeInt8BatchedIntoResult
add_rms_norm_f32_quantize_int8_symmetric_batched_device_scale_into(
    const DeviceBuffer& residual, const DeviceBuffer& update,
    const DeviceBuffer& norm_weight, DeviceBuffer& residual_output,
    DeviceBuffer& quantized_output, DeviceBuffer& device_scales,
    std::uint64_t batch, std::uint64_t width, float epsilon) {
  const DeviceBuffer* buffers[] = {&residual, &update, &norm_weight, &residual_output,
                                   &quantized_output, &device_scales};
  const auto device_index = residual.device_index();
  for (const auto* buffer : buffers) {
    if (device_index < 0 || buffer->device_index() != device_index)
      throw std::runtime_error("CUDA batched residual RMSNorm buffers must share one device");
  }
  if (batch == 0 || width == 0 || epsilon <= 0.0F)
    throw std::runtime_error("CUDA batched residual RMSNorm dimensions must be positive");
  const auto elements = batch * width;
  const auto input_bytes = bytes_for_f32_count(elements, "CUDA batched residual RMSNorm input");
  const auto weight_bytes = bytes_for_f32_count(width, "CUDA batched residual RMSNorm weight");
  const auto output_bytes = bytes_for_i8_count(elements, "CUDA batched residual RMSNorm output");
  const auto residual_bytes = bytes_for_f32_count(elements, "CUDA batched residual output");
  const auto scale_bytes = bytes_for_f32_count(batch, "CUDA batched residual RMSNorm scales");
  if (residual.size_bytes() < input_bytes || update.size_bytes() < input_bytes ||
      norm_weight.size_bytes() < weight_bytes || residual_output.size_bytes() < residual_bytes ||
      quantized_output.size_bytes() < output_bytes || device_scales.size_bytes() < scale_bytes)
    throw std::runtime_error("CUDA batched residual RMSNorm workspace is too small");
  CudaRmsNormQuantizeInt8BatchedIntoResult result;
  result.device_index = device_index;
  result.batch = batch;
  result.width = width;
  result.epsilon = epsilon;
  result.input_bytes = input_bytes * 2U;
  result.weight_bytes = weight_bytes;
  result.output_bytes = output_bytes;
  result.scale_bytes = scale_bytes;
  result.scales_device_resident = true;
  DeviceGuard guard(device_index);
  constexpr int kBlockSize = 256;
  EventTimer timer;
  timer.start();
  add_rms_norm_f32_quantize_int8_symmetric_batched_device_scale_kernel<<<
      static_cast<unsigned int>(batch), kBlockSize,
      static_cast<std::size_t>(kBlockSize) * sizeof(float)>>>(
      static_cast<const float*>(residual.data()), static_cast<const float*>(update.data()),
      static_cast<const float*>(norm_weight.data()), static_cast<float*>(residual_output.data()),
      static_cast<std::int8_t*>(quantized_output.data()), static_cast<float*>(device_scales.data()),
      batch, width, epsilon);
  check(cudaGetLastError(),
        "add_rms_norm_f32_quantize_int8_symmetric_batched_device_scale_kernel launch");
  result.kernel_elapsed_ms = timer.stop();
  return result;
}

CudaHeadwiseRmsNormIntoResult rms_norm_f32_headwise_inplace_device_into(
    DeviceBuffer& values, const DeviceBuffer& weight, std::uint64_t batch,
    std::uint64_t head_count, std::uint64_t head_dim, float epsilon) {
  if (values.device_index() < 0 || weight.device_index() < 0 ||
      values.device_index() != weight.device_index()) {
    throw std::runtime_error("CUDA headwise RMSNorm buffers must share one device");
  }
  if (batch == 0 || head_count == 0 || head_dim == 0 || !std::isfinite(epsilon) || epsilon <= 0.0F) {
    throw std::runtime_error("CUDA headwise RMSNorm dimensions are invalid");
  }
  const auto value_count = batch * head_count * head_dim;
  const auto input_bytes = bytes_for_f32_count(value_count, "CUDA headwise RMSNorm input");
  const auto weight_bytes = bytes_for_f32_count(head_dim, "CUDA headwise RMSNorm weight");
  if (values.size_bytes() < input_bytes || weight.size_bytes() < weight_bytes) {
    throw std::runtime_error("CUDA headwise RMSNorm workspace is too small");
  }
  CudaHeadwiseRmsNormIntoResult result;
  result.device_index = values.device_index();
  result.batch = batch;
  result.head_count = head_count;
  result.head_dim = head_dim;
  result.epsilon = epsilon;
  result.input_bytes = input_bytes;
  result.weight_bytes = weight_bytes;
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_rms_norm_f32_headwise_inplace_kernel(
      values.data(), weight.data(), batch * head_count, head_dim, epsilon);
  return result;
}

void deinterleave_q_gate_f32_device_into(const DeviceBuffer& packed, DeviceBuffer& query,
                                         DeviceBuffer& gate, std::uint64_t batch,
                                         std::uint64_t head_count, std::uint64_t head_dim) {
  if (packed.device_index() < 0 || query.device_index() != packed.device_index() ||
      gate.device_index() != packed.device_index() || batch == 0 || head_count == 0 ||
      head_dim == 0) {
    throw std::runtime_error("CUDA Q/gate deinterleave arguments are invalid");
  }
  const auto values = batch * head_count * head_dim;
  const auto packed_bytes = bytes_for_f32_count(values * 2U, "CUDA packed Q/gate values");
  const auto output_bytes = bytes_for_f32_count(values, "CUDA Q/gate values");
  if (packed.size_bytes() < packed_bytes || query.size_bytes() < output_bytes ||
      gate.size_bytes() < output_bytes) {
    throw std::runtime_error("CUDA Q/gate deinterleave workspace is too small");
  }
  DeviceGuard guard(packed.device_index());
  launch_deinterleave_q_gate_f32_kernel(packed.data(), query.data(), gate.data(), head_count,
                                        head_dim, values);
}

CudaRotaryEmbeddingIntoResult rotary_embedding_f32_inplace_device_into(
    DeviceBuffer& values, std::uint64_t batch, std::uint64_t head_count,
    std::uint64_t head_dim, std::uint64_t rotary_dim, std::uint64_t position_offset,
    float frequency_base) {
  if (values.device_index() < 0 || batch == 0 || head_count == 0 || head_dim == 0 ||
      rotary_dim == 0 || rotary_dim > head_dim || (rotary_dim & 1U) != 0U ||
      !std::isfinite(frequency_base) || frequency_base <= 1.0F) {
    throw std::runtime_error("CUDA rotary embedding dimensions are invalid");
  }
  const auto bytes = bytes_for_f32_count(batch * head_count * head_dim,
                                          "CUDA rotary embedding values");
  if (values.size_bytes() < bytes) {
    throw std::runtime_error("CUDA rotary embedding workspace is too small");
  }
  CudaRotaryEmbeddingIntoResult result;
  result.device_index = values.device_index();
  result.batch = batch;
  result.head_count = head_count;
  result.head_dim = head_dim;
  result.rotary_dim = rotary_dim;
  result.position_offset = position_offset;
  result.frequency_base = frequency_base;
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_rotary_embedding_f32_inplace_kernel(
      values.data(), batch, head_count, head_dim, rotary_dim, position_offset, frequency_base);
  return result;
}

CudaRotaryEmbeddingIntoResult rotary_embedding_f32_inplace_imrope_device_into(
    DeviceBuffer& values, std::uint64_t batch, std::uint64_t head_count,
    std::uint64_t head_dim, std::uint64_t rotary_dim, std::uint64_t position_offset,
    float frequency_base, const std::uint32_t sections[4]) {
  if (sections == nullptr || sections[0] + sections[1] + sections[2] + sections[3] == 0) {
    throw std::runtime_error("CUDA IMRoPE sections are invalid");
  }
  if (values.device_index() < 0 || batch == 0 || head_count == 0 || head_dim == 0 ||
      rotary_dim == 0 || rotary_dim > head_dim || (rotary_dim & 1U) != 0U ||
      !std::isfinite(frequency_base) || frequency_base <= 1.0F) {
    throw std::runtime_error("CUDA IMRoPE dimensions are invalid");
  }
  const auto bytes = bytes_for_f32_count(batch * head_count * head_dim,
                                          "CUDA IMRoPE values");
  if (values.size_bytes() < bytes) throw std::runtime_error("CUDA IMRoPE workspace is too small");
  DeviceBuffer section_buffer(4 * sizeof(std::uint32_t), values.device_index());
  section_buffer.copy_from_host(sections, 4 * sizeof(std::uint32_t));
  DeviceGuard guard(values.device_index());
  constexpr int kBlockSize = 128;
  rotary_embedding_f32_inplace_imrope_kernel<<<static_cast<unsigned int>(batch * head_count),
                                                kBlockSize>>>(
      static_cast<float*>(values.data()), head_count, head_dim, rotary_dim, position_offset,
      frequency_base, static_cast<const std::uint32_t*>(section_buffer.data()));
  check(cudaGetLastError(), "rotary_embedding_f32_inplace_imrope_kernel launch");
  CudaRotaryEmbeddingIntoResult result;
  result.device_index = values.device_index(); result.batch = batch;
  result.head_count = head_count; result.head_dim = head_dim; result.rotary_dim = rotary_dim;
  result.position_offset = position_offset; result.frequency_base = frequency_base;
  return result;
}

CudaRotaryEmbeddingIntoResult rotary_embedding_f32_inplace_visible_context_device_into(
    DeviceBuffer& values, const DeviceBuffer& visible_context_length, std::uint64_t head_count,
    std::uint64_t head_dim, std::uint64_t rotary_dim, float frequency_base) {
  if (visible_context_length.device_index() != values.device_index() ||
      visible_context_length.size_bytes() < sizeof(std::uint64_t)) {
    throw std::runtime_error("CUDA visible-context rotary position is invalid");
  }
  if (values.device_index() < 0 || head_count == 0 || head_dim == 0 || rotary_dim == 0 ||
      rotary_dim > head_dim || (rotary_dim & 1U) != 0U || !std::isfinite(frequency_base) ||
      frequency_base <= 1.0F) {
    throw std::runtime_error("CUDA visible-context rotary dimensions are invalid");
  }
  const auto bytes = bytes_for_f32_count(head_count * head_dim,
                                          "CUDA visible-context rotary values");
  if (values.size_bytes() < bytes) {
    throw std::runtime_error("CUDA visible-context rotary workspace is too small");
  }
  CudaRotaryEmbeddingIntoResult result;
  result.device_index = values.device_index();
  result.batch = 1;
  result.head_count = head_count;
  result.head_dim = head_dim;
  result.rotary_dim = rotary_dim;
  result.position_offset = 0;
  result.frequency_base = frequency_base;
  DeviceGuard guard(values.device_index());
  result.kernel_elapsed_ms = launch_rotary_embedding_f32_inplace_visible_context_kernel(
      values.data(), visible_context_length.data(), head_count, head_dim, rotary_dim,
      frequency_base);
  return result;
}

CudaRmsNormResult rms_norm_f32_device(const DeviceBuffer& input, const DeviceBuffer& weight,
                                      std::uint64_t width, float epsilon) {
  if (input.device_index() < 0) {
    throw std::runtime_error("CUDA RMSNorm input buffer has no device");
  }
  if (width == 0) {
    throw std::runtime_error("CUDA RMSNorm width must be greater than zero");
  }
  if (epsilon <= 0.0F) {
    throw std::runtime_error("CUDA RMSNorm epsilon must be greater than zero");
  }
  const auto required_bytes = bytes_for_f32_count(width, "CUDA RMSNorm");

  CudaRmsNormResult result;
  result.output = std::make_unique<DeviceBuffer>(required_bytes, input.device_index());
  const auto into = rms_norm_f32_device_into(input, weight, *result.output, width, epsilon);
  result.device_index = into.device_index;
  result.width = into.width;
  result.epsilon = into.epsilon;
  result.input_bytes = into.input_bytes;
  result.weight_bytes = into.weight_bytes;
  result.output_bytes = into.output_bytes;
  result.kernel_elapsed_ms = into.kernel_elapsed_ms;
  return result;
}

}  // namespace cubulate::cuda
