#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cubulate/cuda/activation.hpp"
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
    check(cudaEventCreate(&start_event_), "cudaEventCreate CUDA activation start");
    check(cudaEventCreate(&stop_event_), "cudaEventCreate CUDA activation stop");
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
    check(cudaEventRecord(start_event_), "cudaEventRecord CUDA activation start");
  }

  double stop() {
    if (stop_event_ == nullptr) {
      return 0.0;
    }
    check(cudaEventRecord(stop_event_), "cudaEventRecord CUDA activation stop");
    check(cudaEventSynchronize(stop_event_), "cudaEventSynchronize CUDA activation stop");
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

__global__ void silu_gate_f32_kernel(const float* gate, const float* up, float* output,
                                     std::uint64_t width) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= width) {
    return;
  }
  const float gate_value = gate[index];
  const float silu = gate_value / (1.0F + expf(-gate_value));
  output[index] = silu * up[index];
}

__global__ void silu_gate_f32_batched_kernel(const float* gate, const float* up, float* output,
                                             std::uint64_t element_count) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= element_count) return;
  const float value = gate[index];
  output[index] = (value / (1.0F + expf(-value))) * up[index];
}

__device__ float silu_gate_value_device(float gate_value, float input_value) {
  const float silu = gate_value / (1.0F + expf(-gate_value));
  return silu * input_value;
}

__global__ void sigmoid_multiply_f32_kernel(const float* gate, const float* input, float* output,
                                            std::uint64_t width) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= width) {
    return;
  }
  const float gate_value = gate[index];
  const float sigmoid = 1.0F / (1.0F + expf(-gate_value));
  output[index] = sigmoid * input[index];
}

__device__ std::int8_t quantize_symmetric_to_i8_device(float value, float scale);

__global__ void sigmoid_multiply_f32_batched_kernel(const float* gate, const float* input,
                                                    float* output, std::uint64_t batch,
                                                    std::uint64_t width) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= batch * width) return;
  const float gate_value = gate[index];
  output[index] = (1.0F / (1.0F + expf(-gate_value))) * input[index];
}

__global__ void quantize_f32_to_i8_symmetric_batched_kernel(
    const float* input, std::int8_t* output, float* scales, std::uint64_t batch,
    std::uint64_t width) {
  const auto token = static_cast<std::uint64_t>(blockIdx.x);
  if (token >= batch) return;
  extern __shared__ float partial[];
  float maximum = 0.0F;
  const auto base = token * width;
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x)
    maximum = fmaxf(maximum, fabsf(input[base + index]));
  partial[threadIdx.x] = maximum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) partial[threadIdx.x] = fmaxf(partial[threadIdx.x], partial[threadIdx.x + stride]);
    __syncthreads();
  }
  const float scale = partial[0] == 0.0F ? 1.0F : partial[0] / 127.0F;
  if (threadIdx.x == 0) scales[token] = scale;
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x)
    output[base + index] = quantize_symmetric_to_i8_device(input[base + index], scale);
}

__global__ void add_f32_kernel(const float* left, const float* right, float* output,
                               std::uint64_t width) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= width) {
    return;
  }
  output[index] = left[index] + right[index];
}

__global__ void add_f32_batched_kernel(const float* left, const float* right, float* output,
                                       std::uint64_t batch, std::uint64_t width) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto count = batch * width;
  if (index < count) {
    output[index] = left[index] + right[index];
  }
}

__global__ void max_abs_partial_f32_kernel(const float* input, float* partials,
                                           std::uint64_t element_count) {
  extern __shared__ float shared[];
  const auto lane = threadIdx.x;
  const auto start = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + lane;
  const auto stride = static_cast<std::uint64_t>(blockDim.x) * gridDim.x;

  float local_max = 0.0F;
  for (std::uint64_t index = start; index < element_count; index += stride) {
    local_max = fmaxf(local_max, fabsf(input[index]));
  }
  shared[lane] = local_max;
  __syncthreads();

  for (unsigned int offset = blockDim.x / 2; offset > 0; offset >>= 1U) {
    if (lane < offset) {
      shared[lane] = fmaxf(shared[lane], shared[lane + offset]);
    }
    __syncthreads();
  }

  if (lane == 0) {
    partials[blockIdx.x] = shared[0];
  }
}

__global__ void silu_gate_max_abs_partial_f32_kernel(const float* gate, const float* input,
                                                     float* partials, std::uint64_t width) {
  extern __shared__ float shared[];
  const auto lane = threadIdx.x;
  const auto start = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + lane;
  const auto stride = static_cast<std::uint64_t>(blockDim.x) * gridDim.x;

  float local_max = 0.0F;
  for (std::uint64_t index = start; index < width; index += stride) {
    local_max = fmaxf(local_max, fabsf(silu_gate_value_device(gate[index], input[index])));
  }
  shared[lane] = local_max;
  __syncthreads();

  for (unsigned int offset = blockDim.x / 2; offset > 0; offset >>= 1U) {
    if (lane < offset) {
      shared[lane] = fmaxf(shared[lane], shared[lane + offset]);
    }
    __syncthreads();
  }

  if (lane == 0) {
    partials[blockIdx.x] = shared[0];
  }
}

__device__ std::int8_t quantize_symmetric_to_i8_device(float value, float scale) {
  const auto scaled = value / scale;
  const auto rounded = scaled >= 0.0F ? floorf(scaled + 0.5F) : ceilf(scaled - 0.5F);
  const auto clamped = fminf(127.0F, fmaxf(-127.0F, rounded));
  return static_cast<std::int8_t>(clamped);
}

__global__ void quantize_f32_to_i8_symmetric_kernel(const float* input, std::int8_t* output,
                                                    float scale, std::uint64_t element_count) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= element_count) {
    return;
  }
  output[index] = quantize_symmetric_to_i8_device(input[index], scale);
}

__global__ void max_abs_partials_to_scale_kernel(const float* partials, float* scale,
                                                  std::uint64_t partial_count) {
  extern __shared__ float shared[];
  const auto lane = threadIdx.x;

  float local_max = 0.0F;
  for (std::uint64_t index = lane; index < partial_count; index += blockDim.x) {
    local_max = fmaxf(local_max, partials[index]);
  }
  shared[lane] = local_max;
  __syncthreads();

  for (unsigned int offset = blockDim.x / 2; offset > 0; offset >>= 1U) {
    if (lane < offset) {
      shared[lane] = fmaxf(shared[lane], shared[lane + offset]);
    }
    __syncthreads();
  }

  if (lane == 0) {
    scale[0] = shared[0] == 0.0F ? 1.0F : (shared[0] / 127.0F);
  }
}

__global__ void quantize_f32_to_i8_symmetric_device_scale_kernel(
    const float* input, std::int8_t* output, const float* device_scale, std::int32_t* device_sum,
    std::uint64_t element_count) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= element_count) {
    return;
  }
  const auto value = quantize_symmetric_to_i8_device(input[index], device_scale[0]);
  output[index] = value;
  if (device_sum != nullptr) {
    atomicAdd(device_sum, static_cast<std::int32_t>(value));
  }
}

// max_abs is immutable for this launch. Every block derives the same scale
// locally, avoiding a global synchronization between range publication and
// quantization. device_scale is only consumed by subsequent stream-ordered
// work, so one thread can publish it after the local calculation.
__global__ void quantize_f32_to_i8_symmetric_device_max_abs_kernel(
    const float* input, std::int8_t* output, const float* max_abs, float* device_scale,
    std::uint64_t element_count) {
  const float scale = max_abs[0] == 0.0F ? 1.0F : (max_abs[0] / 127.0F);
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    device_scale[0] = scale;
  }
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= element_count) {
    return;
  }
  output[index] = quantize_symmetric_to_i8_device(input[index], scale);
}

constexpr int kSmallDeviceScaleQuantBlockSize = 1024;
// A single 1024-thread CTA can reduce and quantize these vectors in one
// launch. Raising the cutoff covers Qwen3.5 MTP projections (up to 9216
// elements) and avoids two extra reduction launches per recurrent matvec.
constexpr std::uint64_t kSmallDeviceScaleQuantMaxElements = 16384;

__global__ void quantize_f32_to_i8_symmetric_small_device_scale_kernel(
    const float* input, std::int8_t* output, float* device_scale, std::uint64_t element_count) {
  __shared__ float partials[kSmallDeviceScaleQuantBlockSize];
  __shared__ std::int32_t sums[kSmallDeviceScaleQuantBlockSize];
  float local_max = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < element_count; index += blockDim.x) {
    local_max = fmaxf(local_max, fabsf(input[index]));
  }
  partials[threadIdx.x] = local_max;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partials[threadIdx.x] = fmaxf(partials[threadIdx.x], partials[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const float scale = partials[0] == 0.0F ? 1.0F : partials[0] / 127.0F;
  if (threadIdx.x == 0) {
    device_scale[0] = scale;
  }
  __syncthreads();
  std::int32_t local_sum = 0;
  for (std::uint64_t index = threadIdx.x; index < element_count; index += blockDim.x) {
    const auto value = quantize_symmetric_to_i8_device(input[index], scale);
    output[index] = value;
    local_sum += static_cast<std::int32_t>(value);
  }
  sums[threadIdx.x] = local_sum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      sums[threadIdx.x] += sums[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    *reinterpret_cast<std::int32_t*>(reinterpret_cast<std::uint8_t*>(device_scale) +
                                     kDeviceScaleBytes) = sums[0];
  }
}

__global__ void silu_gate_quantize_f32_to_i8_symmetric_kernel(const float* gate,
                                                              const float* input,
                                                              std::int8_t* output, float scale,
                                                              std::uint64_t width) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= width) {
    return;
  }
  output[index] = quantize_symmetric_to_i8_device(
      silu_gate_value_device(gate[index], input[index]), scale);
}

__global__ void silu_gate_quantize_f32_to_i8_symmetric_batched_kernel(
    const float* gate, const float* input, std::int8_t* output, float* scales,
    std::uint64_t batch, std::uint64_t width) {
  extern __shared__ float partial_values[];
  const auto token = static_cast<std::uint64_t>(blockIdx.x);
  if (token >= batch) {
    return;
  }
  const auto base = token * width;
  float local_max = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    local_max = fmaxf(local_max, fabsf(silu_gate_value_device(gate[base + index], input[base + index])));
  }
  partial_values[threadIdx.x] = local_max;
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
    output[base + index] = quantize_symmetric_to_i8_device(
        silu_gate_value_device(gate[base + index], input[base + index]), scale);
  }
}

__global__ void silu_gate_quantize_f32_to_i8_symmetric_device_scale_kernel(
    const float* gate, const float* input, std::int8_t* output, const float* device_scale,
    std::int32_t* device_sum, std::uint64_t width) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= width) {
    return;
  }
  const auto value = quantize_symmetric_to_i8_device(
      silu_gate_value_device(gate[index], input[index]), device_scale[0]);
  output[index] = value;
  if (device_sum != nullptr) {
    atomicAdd(device_sum, static_cast<std::int32_t>(value));
  }
}

__global__ void silu_gate_quantize_f32_to_i8_symmetric_small_device_scale_kernel(
    const float* gate, const float* input, std::int8_t* output, float* device_scale,
    std::uint64_t width) {
  __shared__ float partials[kSmallDeviceScaleQuantBlockSize];
  __shared__ std::int32_t sums[kSmallDeviceScaleQuantBlockSize];
  float local_max = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    local_max = fmaxf(local_max, fabsf(silu_gate_value_device(gate[index], input[index])));
  }
  partials[threadIdx.x] = local_max;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partials[threadIdx.x] = fmaxf(partials[threadIdx.x], partials[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const float scale = partials[0] == 0.0F ? 1.0F : partials[0] / 127.0F;
  if (threadIdx.x == 0) {
    device_scale[0] = scale;
  }
  __syncthreads();
  std::int32_t local_sum = 0;
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    const auto value = quantize_symmetric_to_i8_device(
        silu_gate_value_device(gate[index], input[index]), scale);
    output[index] = value;
    local_sum += static_cast<std::int32_t>(value);
  }
  sums[threadIdx.x] = local_sum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      sums[threadIdx.x] += sums[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    *reinterpret_cast<std::int32_t*>(reinterpret_cast<std::uint8_t*>(device_scale) +
                                     kDeviceScaleBytes) = sums[0];
  }
}

double launch_silu_gate_f32_kernel(const void* gate_device_ptr, const void* up_device_ptr,
                                   void* output_device_ptr, std::uint64_t width) {
  if (gate_device_ptr == nullptr) {
    throw std::runtime_error("CUDA SiLU gate input device pointer cannot be null");
  }
  if (up_device_ptr == nullptr) {
    throw std::runtime_error("CUDA SiLU up input device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA SiLU gate output device pointer cannot be null");
  }

  constexpr int kBlockSize = 256;
  const auto blocks = static_cast<unsigned int>((width + kBlockSize - 1U) / kBlockSize);

  const auto* gate = static_cast<const float*>(gate_device_ptr);
  const auto* up = static_cast<const float*>(up_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);

  EventTimer timer;
  timer.start();
  silu_gate_f32_kernel<<<blocks, kBlockSize>>>(gate, up, output, width);
  check(cudaGetLastError(), "silu_gate_f32_kernel launch");
  return timer.stop();
}

double launch_sigmoid_multiply_f32_kernel(const void* gate_device_ptr, const void* input_device_ptr,
                                          void* output_device_ptr, std::uint64_t width) {
  if (gate_device_ptr == nullptr) {
    throw std::runtime_error("CUDA sigmoid-multiply gate device pointer cannot be null");
  }
  if (input_device_ptr == nullptr) {
    throw std::runtime_error("CUDA sigmoid-multiply input device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA sigmoid-multiply output device pointer cannot be null");
  }

  constexpr int kBlockSize = 256;
  const auto blocks = static_cast<unsigned int>((width + kBlockSize - 1U) / kBlockSize);

  const auto* gate = static_cast<const float*>(gate_device_ptr);
  const auto* input = static_cast<const float*>(input_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);

  EventTimer timer;
  timer.start();
  sigmoid_multiply_f32_kernel<<<blocks, kBlockSize>>>(gate, input, output, width);
  check(cudaGetLastError(), "sigmoid_multiply_f32_kernel launch");
  return timer.stop();
}

double launch_add_f32_kernel(const void* left_device_ptr, const void* right_device_ptr,
                             void* output_device_ptr, std::uint64_t width) {
  if (left_device_ptr == nullptr) {
    throw std::runtime_error("CUDA F32 add left input device pointer cannot be null");
  }
  if (right_device_ptr == nullptr) {
    throw std::runtime_error("CUDA F32 add right input device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA F32 add output device pointer cannot be null");
  }

  constexpr int kBlockSize = 256;
  const auto blocks = static_cast<unsigned int>((width + kBlockSize - 1U) / kBlockSize);

  const auto* left = static_cast<const float*>(left_device_ptr);
  const auto* right = static_cast<const float*>(right_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);

  EventTimer timer;
  timer.start();
  add_f32_kernel<<<blocks, kBlockSize>>>(left, right, output, width);
  check(cudaGetLastError(), "add_f32_kernel launch");
  return timer.stop();
}

double launch_max_abs_partial_f32_kernel(const void* input_device_ptr, void* partials_device_ptr,
                                         std::uint64_t element_count, std::size_t block_count) {
  if (input_device_ptr == nullptr) {
    throw std::runtime_error("CUDA F32 max-abs input device pointer cannot be null");
  }
  if (partials_device_ptr == nullptr) {
    throw std::runtime_error("CUDA F32 max-abs partials device pointer cannot be null");
  }
  if (element_count == 0) {
    return 0.0;
  }
  if (block_count == 0) {
    throw std::runtime_error("CUDA F32 max-abs block count must be greater than zero");
  }

  constexpr int kBlockSize = 256;

  const auto* input = static_cast<const float*>(input_device_ptr);
  auto* partials = static_cast<float*>(partials_device_ptr);

  EventTimer timer;
  timer.start();
  max_abs_partial_f32_kernel<<<static_cast<unsigned int>(block_count), kBlockSize,
                               kBlockSize * sizeof(float)>>>(input, partials, element_count);
  check(cudaGetLastError(), "max_abs_partial_f32_kernel launch");
  return timer.stop();
}

double launch_silu_gate_max_abs_partial_f32_kernel(const void* gate_device_ptr,
                                                   const void* input_device_ptr,
                                                   void* partials_device_ptr, std::uint64_t width,
                                                   std::size_t block_count) {
  if (gate_device_ptr == nullptr) {
    throw std::runtime_error("CUDA SiLU-gate quantize gate device pointer cannot be null");
  }
  if (input_device_ptr == nullptr) {
    throw std::runtime_error("CUDA SiLU-gate quantize input device pointer cannot be null");
  }
  if (partials_device_ptr == nullptr) {
    throw std::runtime_error("CUDA SiLU-gate quantize partials device pointer cannot be null");
  }
  if (width == 0) {
    return 0.0;
  }
  if (block_count == 0) {
    throw std::runtime_error("CUDA SiLU-gate quantize block count must be greater than zero");
  }

  constexpr int kBlockSize = 256;

  const auto* gate = static_cast<const float*>(gate_device_ptr);
  const auto* input = static_cast<const float*>(input_device_ptr);
  auto* partials = static_cast<float*>(partials_device_ptr);

  EventTimer timer;
  timer.start();
  silu_gate_max_abs_partial_f32_kernel<<<static_cast<unsigned int>(block_count), kBlockSize,
                                         kBlockSize * sizeof(float)>>>(gate, input, partials,
                                                                      width);
  check(cudaGetLastError(), "silu_gate_max_abs_partial_f32_kernel launch");
  return timer.stop();
}

double launch_max_abs_partials_to_scale_kernel(const void* partials_device_ptr,
                                               void* scale_device_ptr,
                                               std::size_t partial_count) {
  if (partials_device_ptr == nullptr) {
    throw std::runtime_error("CUDA F32 max-abs partials device pointer cannot be null");
  }
  if (scale_device_ptr == nullptr) {
    throw std::runtime_error("CUDA F32 max-abs scale device pointer cannot be null");
  }
  if (partial_count == 0) {
    throw std::runtime_error("CUDA F32 max-abs partial count must be greater than zero");
  }

  constexpr int kBlockSize = 256;
  const auto* partials = static_cast<const float*>(partials_device_ptr);
  auto* scale = static_cast<float*>(scale_device_ptr);

  EventTimer timer;
  timer.start();
  max_abs_partials_to_scale_kernel<<<1, kBlockSize, kBlockSize * sizeof(float)>>>(
      partials, scale, static_cast<std::uint64_t>(partial_count));
  check(cudaGetLastError(), "max_abs_partials_to_scale_kernel launch");
  return timer.stop();
}

double launch_quantize_f32_to_i8_symmetric_kernel(const void* input_device_ptr,
                                                  void* output_device_ptr, float scale,
                                                  std::uint64_t element_count) {
  if (input_device_ptr == nullptr) {
    throw std::runtime_error("CUDA F32->INT8 quantize input device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA F32->INT8 quantize output device pointer cannot be null");
  }
  if (!std::isfinite(scale) || scale <= 0.0F) {
    throw std::runtime_error("CUDA F32->INT8 quantize scale must be finite and positive");
  }
  if (element_count == 0) {
    return 0.0;
  }

  constexpr int kBlockSize = 256;

  const auto* input = static_cast<const float*>(input_device_ptr);
  auto* output = static_cast<std::int8_t*>(output_device_ptr);
  const auto blocks = static_cast<unsigned int>((element_count + kBlockSize - 1U) / kBlockSize);

  EventTimer timer;
  timer.start();
  quantize_f32_to_i8_symmetric_kernel<<<blocks, kBlockSize>>>(input, output, scale, element_count);
  check(cudaGetLastError(), "quantize_f32_to_i8_symmetric_kernel launch");
  return timer.stop();
}

double launch_quantize_f32_to_i8_symmetric_device_scale_kernel(
    const void* input_device_ptr, void* output_device_ptr, const void* scale_device_ptr,
    std::uint64_t element_count) {
  if (input_device_ptr == nullptr) {
    throw std::runtime_error("CUDA F32->INT8 quantize input device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA F32->INT8 quantize output device pointer cannot be null");
  }
  if (scale_device_ptr == nullptr) {
    throw std::runtime_error("CUDA F32->INT8 quantize scale device pointer cannot be null");
  }
  if (element_count == 0) {
    return 0.0;
  }

  constexpr int kBlockSize = 256;
  const auto* input = static_cast<const float*>(input_device_ptr);
  auto* output = static_cast<std::int8_t*>(output_device_ptr);
  const auto* scale = static_cast<const float*>(scale_device_ptr);
  auto* sum = reinterpret_cast<std::int32_t*>(
      static_cast<std::uint8_t*>(const_cast<void*>(scale_device_ptr)) + kDeviceScaleBytes);
  const auto blocks = static_cast<unsigned int>((element_count + kBlockSize - 1U) / kBlockSize);

  EventTimer timer;
  timer.start();
  check(cudaMemsetAsync(sum, 0, sizeof(*sum), cudaStreamPerThread),
        "cudaMemsetAsync CUDA F32->INT8 activation sum");
  quantize_f32_to_i8_symmetric_device_scale_kernel<<<blocks, kBlockSize>>>(
      input, output, scale, sum, element_count);
  check(cudaGetLastError(), "quantize_f32_to_i8_symmetric_device_scale_kernel launch");
  return timer.stop();
}

double launch_quantize_f32_to_i8_symmetric_device_max_abs_kernel(
    const void* input_device_ptr, void* output_device_ptr, const void* max_abs_device_ptr,
    void* scale_device_ptr, std::uint64_t element_count) {
  if (input_device_ptr == nullptr || output_device_ptr == nullptr || max_abs_device_ptr == nullptr ||
      scale_device_ptr == nullptr) {
    throw std::runtime_error("CUDA F32->INT8 direct-max quantize device pointer cannot be null");
  }
  if (element_count == 0) {
    return 0.0;
  }

  constexpr int kBlockSize = 256;
  const auto* input = static_cast<const float*>(input_device_ptr);
  auto* output = static_cast<std::int8_t*>(output_device_ptr);
  const auto* max_abs = static_cast<const float*>(max_abs_device_ptr);
  auto* scale = static_cast<float*>(scale_device_ptr);
  const auto blocks = static_cast<unsigned int>((element_count + kBlockSize - 1U) / kBlockSize);

  EventTimer timer;
  timer.start();
  quantize_f32_to_i8_symmetric_device_max_abs_kernel<<<blocks, kBlockSize>>>(
      input, output, max_abs, scale, element_count);
  check(cudaGetLastError(), "quantize_f32_to_i8_symmetric_device_max_abs_kernel launch");
  return timer.stop();
}

double launch_quantize_f32_to_i8_symmetric_small_device_scale_kernel(
    const void* input_device_ptr, void* output_device_ptr, void* scale_device_ptr,
    std::uint64_t element_count) {
  const auto* input = static_cast<const float*>(input_device_ptr);
  auto* output = static_cast<std::int8_t*>(output_device_ptr);
  auto* scale = static_cast<float*>(scale_device_ptr);
  EventTimer timer;
  timer.start();
  quantize_f32_to_i8_symmetric_small_device_scale_kernel<<<1, kSmallDeviceScaleQuantBlockSize>>>(
      input, output, scale, element_count);
  check(cudaGetLastError(), "quantize_f32_to_i8_symmetric_small_device_scale_kernel launch");
  return timer.stop();
}

double launch_silu_gate_quantize_f32_to_i8_symmetric_kernel(const void* gate_device_ptr,
                                                            const void* input_device_ptr,
                                                            void* output_device_ptr, float scale,
                                                            std::uint64_t width) {
  if (gate_device_ptr == nullptr) {
    throw std::runtime_error("CUDA SiLU-gate quantize gate device pointer cannot be null");
  }
  if (input_device_ptr == nullptr) {
    throw std::runtime_error("CUDA SiLU-gate quantize input device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA SiLU-gate quantize output device pointer cannot be null");
  }
  if (!std::isfinite(scale) || scale <= 0.0F) {
    throw std::runtime_error("CUDA SiLU-gate quantize scale must be finite and positive");
  }
  if (width == 0) {
    return 0.0;
  }

  constexpr int kBlockSize = 256;

  const auto* gate = static_cast<const float*>(gate_device_ptr);
  const auto* input = static_cast<const float*>(input_device_ptr);
  auto* output = static_cast<std::int8_t*>(output_device_ptr);
  const auto blocks = static_cast<unsigned int>((width + kBlockSize - 1U) / kBlockSize);

  EventTimer timer;
  timer.start();
  silu_gate_quantize_f32_to_i8_symmetric_kernel<<<blocks, kBlockSize>>>(gate, input, output,
                                                                         scale, width);
  check(cudaGetLastError(), "silu_gate_quantize_f32_to_i8_symmetric_kernel launch");
  return timer.stop();
}

double launch_silu_gate_quantize_f32_to_i8_symmetric_device_scale_kernel(
    const void* gate_device_ptr, const void* input_device_ptr, void* output_device_ptr,
    const void* scale_device_ptr, std::uint64_t width) {
  if (gate_device_ptr == nullptr) {
    throw std::runtime_error("CUDA SiLU-gate quantize gate device pointer cannot be null");
  }
  if (input_device_ptr == nullptr) {
    throw std::runtime_error("CUDA SiLU-gate quantize input device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA SiLU-gate quantize output device pointer cannot be null");
  }
  if (scale_device_ptr == nullptr) {
    throw std::runtime_error("CUDA SiLU-gate quantize scale device pointer cannot be null");
  }
  if (width == 0) {
    return 0.0;
  }

  constexpr int kBlockSize = 256;
  const auto* gate = static_cast<const float*>(gate_device_ptr);
  const auto* input = static_cast<const float*>(input_device_ptr);
  auto* output = static_cast<std::int8_t*>(output_device_ptr);
  const auto* scale = static_cast<const float*>(scale_device_ptr);
  auto* sum = reinterpret_cast<std::int32_t*>(
      static_cast<std::uint8_t*>(const_cast<void*>(scale_device_ptr)) + kDeviceScaleBytes);
  const auto blocks = static_cast<unsigned int>((width + kBlockSize - 1U) / kBlockSize);

  EventTimer timer;
  timer.start();
  check(cudaMemsetAsync(sum, 0, sizeof(*sum), cudaStreamPerThread),
        "cudaMemsetAsync CUDA SiLU-gate activation sum");
  silu_gate_quantize_f32_to_i8_symmetric_device_scale_kernel<<<blocks, kBlockSize>>>(
      gate, input, output, scale, sum, width);
  check(cudaGetLastError(), "silu_gate_quantize_f32_to_i8_symmetric_device_scale_kernel launch");
  return timer.stop();
}

double launch_silu_gate_quantize_f32_to_i8_symmetric_small_device_scale_kernel(
    const void* gate_device_ptr, const void* input_device_ptr, void* output_device_ptr,
    void* scale_device_ptr, std::uint64_t width) {
  const auto* gate = static_cast<const float*>(gate_device_ptr);
  const auto* input = static_cast<const float*>(input_device_ptr);
  auto* output = static_cast<std::int8_t*>(output_device_ptr);
  auto* scale = static_cast<float*>(scale_device_ptr);
  EventTimer timer;
  timer.start();
  silu_gate_quantize_f32_to_i8_symmetric_small_device_scale_kernel<<<
      1, kSmallDeviceScaleQuantBlockSize>>>(gate, input, output, scale, width);
  check(cudaGetLastError(),
        "silu_gate_quantize_f32_to_i8_symmetric_small_device_scale_kernel launch");
  return timer.stop();
}

}  // namespace

std::size_t symmetric_int8_quantize_partial_count(std::uint64_t element_count) {
  if (element_count == 0) {
    throw std::runtime_error("CUDA symmetric INT8 quantize element count must be greater than zero");
  }
  constexpr std::size_t kBlockSize = 256;
  const auto count = checked_to_size(element_count, "CUDA symmetric INT8 quantize count");
  return std::max<std::size_t>(1, (count + kBlockSize - 1U) / kBlockSize);
}

CudaSiluGateIntoResult silu_gate_f32_device_into(const DeviceBuffer& gate, const DeviceBuffer& up,
                                                 DeviceBuffer& output, std::uint64_t width) {
  if (gate.device_index() < 0) {
    throw std::runtime_error("CUDA SiLU gate input buffer has no device");
  }
  if (up.device_index() < 0) {
    throw std::runtime_error("CUDA SiLU up input buffer has no device");
  }
  if (output.device_index() < 0) {
    throw std::runtime_error("CUDA SiLU gate output buffer has no device");
  }
  if (gate.device_index() != up.device_index() || gate.device_index() != output.device_index()) {
    throw std::runtime_error("CUDA SiLU gate buffers must be on the same device");
  }
  if (width == 0) {
    throw std::runtime_error("CUDA SiLU gate width must be greater than zero");
  }

  (void)checked_to_size(width, "CUDA SiLU gate width");
  const auto required_bytes = bytes_for_f32_count(width, "CUDA SiLU gate");
  if (gate.size_bytes() < required_bytes) {
    throw std::runtime_error("CUDA SiLU gate input buffer is smaller than width*sizeof(float)");
  }
  if (up.size_bytes() < required_bytes) {
    throw std::runtime_error("CUDA SiLU up input buffer is smaller than width*sizeof(float)");
  }
  if (output.size_bytes() < required_bytes) {
    throw std::runtime_error("CUDA SiLU gate output buffer is smaller than width*sizeof(float)");
  }

  CudaSiluGateIntoResult result;
  result.device_index = gate.device_index();
  result.width = width;
  result.gate_bytes = required_bytes;
  result.up_bytes = required_bytes;
  result.output_bytes = required_bytes;

  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms =
      launch_silu_gate_f32_kernel(gate.data(), up.data(), output.data(), width);
  return result;
}

CudaSiluGateIntoResult silu_gate_f32_batched_device_into(
    const DeviceBuffer& gate, const DeviceBuffer& up, DeviceBuffer& output,
    std::uint64_t batch, std::uint64_t width) {
  if (batch == 0 || width == 0 || gate.device_index() < 0 ||
      up.device_index() != gate.device_index() || output.device_index() != gate.device_index()) {
    throw std::runtime_error("CUDA batched SiLU gate has invalid geometry or device buffers");
  }
  const auto elements = batch * width;
  const auto bytes = bytes_for_f32_count(elements, "CUDA batched SiLU gate");
  if (gate.size_bytes() < bytes || up.size_bytes() < bytes || output.size_bytes() < bytes) {
    throw std::runtime_error("CUDA batched SiLU gate buffer is smaller than required");
  }
  CudaSiluGateIntoResult result;
  result.device_index = gate.device_index(); result.width = width;
  result.gate_bytes = bytes; result.up_bytes = bytes; result.output_bytes = bytes;
  DeviceGuard guard(result.device_index);
  constexpr int kBlockSize = 256;
  const auto blocks = static_cast<unsigned int>((elements + kBlockSize - 1U) / kBlockSize);
  EventTimer timer; timer.start();
  silu_gate_f32_batched_kernel<<<blocks, kBlockSize>>>(
      static_cast<const float*>(gate.data()), static_cast<const float*>(up.data()),
      static_cast<float*>(output.data()), elements);
  check(cudaGetLastError(), "silu_gate_f32_batched_kernel launch");
  result.kernel_elapsed_ms = timer.stop();
  return result;
}

CudaSiluGateResult silu_gate_f32_device(const DeviceBuffer& gate, const DeviceBuffer& up,
                                        std::uint64_t width) {
  if (gate.device_index() < 0) {
    throw std::runtime_error("CUDA SiLU gate input buffer has no device");
  }
  if (width == 0) {
    throw std::runtime_error("CUDA SiLU gate width must be greater than zero");
  }
  const auto required_bytes = bytes_for_f32_count(width, "CUDA SiLU gate");

  CudaSiluGateResult result;
  result.output = std::make_unique<DeviceBuffer>(required_bytes, gate.device_index());
  const auto into = silu_gate_f32_device_into(gate, up, *result.output, width);
  result.device_index = into.device_index;
  result.width = into.width;
  result.gate_bytes = into.gate_bytes;
  result.up_bytes = into.up_bytes;
  result.output_bytes = into.output_bytes;
  result.kernel_elapsed_ms = into.kernel_elapsed_ms;
  return result;
}

CudaSiluGateQuantizeF32ToInt8IntoResult silu_gate_quantize_f32_to_int8_symmetric_device_into(
    const DeviceBuffer& gate, const DeviceBuffer& input, DeviceBuffer& output,
    std::uint64_t width) {
  if (gate.device_index() < 0) {
    throw std::runtime_error("CUDA SiLU-gate quantize gate input buffer has no device");
  }
  if (input.device_index() < 0) {
    throw std::runtime_error("CUDA SiLU-gate quantize input buffer has no device");
  }
  if (output.device_index() < 0) {
    throw std::runtime_error("CUDA SiLU-gate quantize output buffer has no device");
  }
  if (gate.device_index() != input.device_index() ||
      gate.device_index() != output.device_index()) {
    throw std::runtime_error("CUDA SiLU-gate quantize buffers must be on the same device");
  }
  if (width == 0) {
    throw std::runtime_error("CUDA SiLU-gate quantize width must be greater than zero");
  }

  (void)checked_to_size(width, "CUDA SiLU-gate quantize width");
  const auto input_bytes = bytes_for_f32_count(width, "CUDA SiLU-gate quantize input");
  const auto output_bytes = bytes_for_i8_count(width, "CUDA SiLU-gate quantize output");
  if (gate.size_bytes() < input_bytes) {
    throw std::runtime_error(
        "CUDA SiLU-gate quantize gate buffer is smaller than width*sizeof(float)");
  }
  if (input.size_bytes() < input_bytes) {
    throw std::runtime_error(
        "CUDA SiLU-gate quantize input buffer is smaller than width*sizeof(float)");
  }
  if (output.size_bytes() < output_bytes) {
    throw std::runtime_error(
        "CUDA SiLU-gate quantize output buffer is smaller than width*sizeof(int8)");
  }

  CudaSiluGateQuantizeF32ToInt8IntoResult result;
  result.device_index = gate.device_index();
  result.width = width;
  result.gate_bytes = input_bytes;
  result.input_bytes = input_bytes;
  result.output_bytes = output_bytes;

  constexpr std::size_t kBlockSize = 256;
  const auto block_count =
      std::max<std::size_t>(1, (checked_to_size(width, "CUDA SiLU-gate quantize width") +
                                kBlockSize - 1U) /
                                   kBlockSize);
  DeviceGuard guard(result.device_index);
  DeviceBuffer partials(block_count * sizeof(float), result.device_index);
  result.reduction_elapsed_ms = launch_silu_gate_max_abs_partial_f32_kernel(
      gate.data(), input.data(), partials.data(), width, block_count);

  std::vector<float> host_partials(block_count);
  partials.copy_to_host(host_partials.data(), host_partials.size() * sizeof(float));
  result.max_abs = 0.0F;
  for (const auto value : host_partials) {
    result.max_abs = std::max(result.max_abs, value);
  }
  result.scale = result.max_abs == 0.0F ? 1.0F : (result.max_abs / 127.0F);
  result.kernel_elapsed_ms = launch_silu_gate_quantize_f32_to_i8_symmetric_kernel(
      gate.data(), input.data(), output.data(), result.scale, width);
  return result;
}

CudaSiluGateQuantizeF32ToInt8Result silu_gate_quantize_f32_to_int8_symmetric_device(
    const DeviceBuffer& gate, const DeviceBuffer& input, std::uint64_t width) {
  if (gate.device_index() < 0) {
    throw std::runtime_error("CUDA SiLU-gate quantize gate input buffer has no device");
  }
  const auto output_bytes =
      bytes_for_i8_count(width, "CUDA SiLU-gate quantize output allocation");

  CudaSiluGateQuantizeF32ToInt8Result result;
  result.output = std::make_unique<DeviceBuffer>(output_bytes, gate.device_index());
  const auto into = silu_gate_quantize_f32_to_int8_symmetric_device_into(
      gate, input, *result.output, width);
  result.device_index = into.device_index;
  result.width = into.width;
  result.gate_bytes = into.gate_bytes;
  result.input_bytes = into.input_bytes;
  result.output_bytes = into.output_bytes;
  result.scale = into.scale;
  result.max_abs = into.max_abs;
  result.reduction_elapsed_ms = into.reduction_elapsed_ms;
  result.kernel_elapsed_ms = into.kernel_elapsed_ms;
  return result;
}

CudaSiluGateQuantizeF32ToInt8IntoResult
silu_gate_quantize_f32_to_int8_symmetric_device_scale_into(
    const DeviceBuffer& gate, const DeviceBuffer& input, DeviceBuffer& output,
    DeviceBuffer& device_partials, DeviceBuffer& device_scale, std::uint64_t width) {
  if (gate.device_index() < 0 || input.device_index() < 0 || output.device_index() < 0 ||
      device_partials.device_index() < 0 || device_scale.device_index() < 0) {
    throw std::runtime_error("CUDA SiLU-gate device-scale quantize buffer has no device");
  }
  const auto device_index = gate.device_index();
  if (device_index != input.device_index() || device_index != output.device_index() ||
      device_index != device_partials.device_index() || device_index != device_scale.device_index()) {
    throw std::runtime_error(
        "CUDA SiLU-gate device-scale quantize buffers must be on the same device");
  }
  if (width == 0) {
    throw std::runtime_error("CUDA SiLU-gate device-scale quantize width must be greater than zero");
  }

  const auto input_bytes = bytes_for_f32_count(width, "CUDA SiLU-gate device-scale quantize input");
  const auto output_bytes = bytes_for_i8_count(width, "CUDA SiLU-gate device-scale quantize output");
  const auto partial_count = symmetric_int8_quantize_partial_count(width);
  const auto partial_bytes = partial_count * sizeof(float);
  if (gate.size_bytes() < input_bytes || input.size_bytes() < input_bytes) {
    throw std::runtime_error(
        "CUDA SiLU-gate device-scale quantize input buffer is smaller than width*sizeof(float)");
  }
  if (output.size_bytes() < output_bytes) {
    throw std::runtime_error(
        "CUDA SiLU-gate device-scale quantize output buffer is smaller than width*sizeof(int8)");
  }
  if (device_partials.size_bytes() < partial_bytes) {
    throw std::runtime_error(
        "CUDA SiLU-gate device-scale quantize partial workspace is too small");
  }
  if (device_scale.size_bytes() < kDeviceScaleAndSumBytes) {
    throw std::runtime_error("CUDA SiLU-gate device-scale quantize scale workspace is too small");
  }

  CudaSiluGateQuantizeF32ToInt8IntoResult result;
  result.device_index = device_index;
  result.width = width;
  result.gate_bytes = input_bytes;
  result.input_bytes = input_bytes;
  result.output_bytes = output_bytes;
  result.scale = 0.0F;
  result.max_abs = 0.0F;
  result.scale_device_resident = true;

  DeviceGuard guard(device_index);
  if (!kernel_timing_enabled() && width <= kSmallDeviceScaleQuantMaxElements) {
    result.kernel_elapsed_ms =
        launch_silu_gate_quantize_f32_to_i8_symmetric_small_device_scale_kernel(
            gate.data(), input.data(), output.data(), device_scale.data(), width);
    return result;
  }
  result.reduction_elapsed_ms = launch_silu_gate_max_abs_partial_f32_kernel(
      gate.data(), input.data(), device_partials.data(), width, partial_count);
  result.reduction_elapsed_ms += launch_max_abs_partials_to_scale_kernel(
      device_partials.data(), device_scale.data(), partial_count);
  result.kernel_elapsed_ms = launch_silu_gate_quantize_f32_to_i8_symmetric_device_scale_kernel(
      gate.data(), input.data(), output.data(), device_scale.data(), width);
  return result;
}

CudaSigmoidMultiplyIntoResult sigmoid_multiply_f32_device_into(
    const DeviceBuffer& gate, const DeviceBuffer& input, DeviceBuffer& output,
    std::uint64_t width) {
  if (gate.device_index() < 0) {
    throw std::runtime_error("CUDA sigmoid-multiply gate input buffer has no device");
  }
  if (input.device_index() < 0) {
    throw std::runtime_error("CUDA sigmoid-multiply input buffer has no device");
  }
  if (output.device_index() < 0) {
    throw std::runtime_error("CUDA sigmoid-multiply output buffer has no device");
  }
  if (gate.device_index() != input.device_index() || gate.device_index() != output.device_index()) {
    throw std::runtime_error("CUDA sigmoid-multiply buffers must be on the same device");
  }
  if (width == 0) {
    throw std::runtime_error("CUDA sigmoid-multiply width must be greater than zero");
  }

  (void)checked_to_size(width, "CUDA sigmoid-multiply width");
  const auto required_bytes = bytes_for_f32_count(width, "CUDA sigmoid-multiply");
  if (gate.size_bytes() < required_bytes) {
    throw std::runtime_error(
        "CUDA sigmoid-multiply gate input buffer is smaller than width*sizeof(float)");
  }
  if (input.size_bytes() < required_bytes) {
    throw std::runtime_error(
        "CUDA sigmoid-multiply input buffer is smaller than width*sizeof(float)");
  }
  if (output.size_bytes() < required_bytes) {
    throw std::runtime_error(
        "CUDA sigmoid-multiply output buffer is smaller than width*sizeof(float)");
  }

  CudaSigmoidMultiplyIntoResult result;
  result.device_index = gate.device_index();
  result.width = width;
  result.gate_bytes = required_bytes;
  result.input_bytes = required_bytes;
  result.output_bytes = required_bytes;

  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms =
      launch_sigmoid_multiply_f32_kernel(gate.data(), input.data(), output.data(), width);
  return result;
}

CudaSigmoidMultiplyResult sigmoid_multiply_f32_device(const DeviceBuffer& gate,
                                                      const DeviceBuffer& input,
                                                      std::uint64_t width) {
  if (gate.device_index() < 0) {
    throw std::runtime_error("CUDA sigmoid-multiply gate input buffer has no device");
  }
  if (width == 0) {
    throw std::runtime_error("CUDA sigmoid-multiply width must be greater than zero");
  }
  const auto required_bytes = bytes_for_f32_count(width, "CUDA sigmoid-multiply");

  CudaSigmoidMultiplyResult result;
  result.output = std::make_unique<DeviceBuffer>(required_bytes, gate.device_index());
  const auto into = sigmoid_multiply_f32_device_into(gate, input, *result.output, width);
  result.device_index = into.device_index;
  result.width = into.width;
  result.gate_bytes = into.gate_bytes;
  result.input_bytes = into.input_bytes;
  result.output_bytes = into.output_bytes;
  result.kernel_elapsed_ms = into.kernel_elapsed_ms;
  return result;
}

CudaAddF32IntoResult add_f32_device_into(const DeviceBuffer& left, const DeviceBuffer& right,
                                         DeviceBuffer& output, std::uint64_t width) {
  if (left.device_index() < 0) {
    throw std::runtime_error("CUDA F32 add left input buffer has no device");
  }
  if (right.device_index() < 0) {
    throw std::runtime_error("CUDA F32 add right input buffer has no device");
  }
  if (output.device_index() < 0) {
    throw std::runtime_error("CUDA F32 add output buffer has no device");
  }
  if (left.device_index() != right.device_index() || left.device_index() != output.device_index()) {
    throw std::runtime_error("CUDA F32 add buffers must be on the same device");
  }
  if (width == 0) {
    throw std::runtime_error("CUDA F32 add width must be greater than zero");
  }

  (void)checked_to_size(width, "CUDA F32 add width");
  const auto required_bytes = bytes_for_f32_count(width, "CUDA F32 add");
  if (left.size_bytes() < required_bytes) {
    throw std::runtime_error("CUDA F32 add left input buffer is smaller than width*sizeof(float)");
  }
  if (right.size_bytes() < required_bytes) {
    throw std::runtime_error("CUDA F32 add right input buffer is smaller than width*sizeof(float)");
  }
  if (output.size_bytes() < required_bytes) {
    throw std::runtime_error("CUDA F32 add output buffer is smaller than width*sizeof(float)");
  }

  CudaAddF32IntoResult result;
  result.device_index = left.device_index();
  result.width = width;
  result.left_bytes = required_bytes;
  result.right_bytes = required_bytes;
  result.output_bytes = required_bytes;

  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_add_f32_kernel(left.data(), right.data(), output.data(), width);
  return result;
}

CudaAddF32Result add_f32_device(const DeviceBuffer& left, const DeviceBuffer& right,
                                std::uint64_t width) {
  if (left.device_index() < 0) {
    throw std::runtime_error("CUDA F32 add left input buffer has no device");
  }
  if (width == 0) {
    throw std::runtime_error("CUDA F32 add width must be greater than zero");
  }
  const auto required_bytes = bytes_for_f32_count(width, "CUDA F32 add");

  CudaAddF32Result result;
  result.output = std::make_unique<DeviceBuffer>(required_bytes, left.device_index());
  const auto into = add_f32_device_into(left, right, *result.output, width);
  result.device_index = into.device_index;
  result.width = into.width;
  result.left_bytes = into.left_bytes;
  result.right_bytes = into.right_bytes;
  result.output_bytes = into.output_bytes;
  result.kernel_elapsed_ms = into.kernel_elapsed_ms;
  return result;
}

CudaQuantizeF32ToInt8IntoResult quantize_f32_to_int8_symmetric_device_into(
    const DeviceBuffer& input, DeviceBuffer& output, std::uint64_t element_count) {
  if (input.device_index() < 0) {
    throw std::runtime_error("CUDA F32->INT8 quantize input buffer has no device");
  }
  if (output.device_index() < 0) {
    throw std::runtime_error("CUDA F32->INT8 quantize output buffer has no device");
  }
  if (input.device_index() != output.device_index()) {
    throw std::runtime_error("CUDA F32->INT8 quantize buffers must be on the same device");
  }
  if (element_count == 0) {
    throw std::runtime_error("CUDA F32->INT8 quantize element count must be greater than zero");
  }

  const auto input_bytes = bytes_for_f32_count(element_count, "CUDA F32->INT8 quantize input");
  const auto output_bytes = bytes_for_i8_count(element_count, "CUDA F32->INT8 quantize output");
  if (input.size_bytes() < input_bytes) {
    throw std::runtime_error(
        "CUDA F32->INT8 quantize input buffer is smaller than element_count*sizeof(float)");
  }
  if (output.size_bytes() < output_bytes) {
    throw std::runtime_error(
        "CUDA F32->INT8 quantize output buffer is smaller than element_count*sizeof(int8)");
  }

  CudaQuantizeF32ToInt8IntoResult result;
  result.device_index = input.device_index();
  result.element_count = element_count;
  result.input_bytes = input_bytes;
  result.output_bytes = output_bytes;

  constexpr std::size_t kBlockSize = 256;
  const auto block_count =
      std::max<std::size_t>(1, (checked_to_size(element_count, "CUDA F32->INT8 quantize count") +
                                kBlockSize - 1U) /
                                   kBlockSize);
  DeviceGuard guard(result.device_index);
  DeviceBuffer partials(block_count * sizeof(float), result.device_index);
  result.reduction_elapsed_ms =
      launch_max_abs_partial_f32_kernel(input.data(), partials.data(), element_count, block_count);

  std::vector<float> host_partials(block_count);
  partials.copy_to_host(host_partials.data(), host_partials.size() * sizeof(float));
  result.max_abs = 0.0F;
  for (const auto value : host_partials) {
    result.max_abs = std::max(result.max_abs, value);
  }
  result.scale = result.max_abs == 0.0F ? 1.0F : (result.max_abs / 127.0F);
  result.kernel_elapsed_ms = launch_quantize_f32_to_i8_symmetric_kernel(
      input.data(), output.data(), result.scale, element_count);
  return result;
}

CudaQuantizeF32ToInt8Result quantize_f32_to_int8_symmetric_device(const DeviceBuffer& input,
                                                                   std::uint64_t element_count) {
  if (input.device_index() < 0) {
    throw std::runtime_error("CUDA F32->INT8 quantize input buffer has no device");
  }
  const auto output_bytes =
      bytes_for_i8_count(element_count, "CUDA F32->INT8 quantize output allocation");

  CudaQuantizeF32ToInt8Result result;
  result.output = std::make_unique<DeviceBuffer>(output_bytes, input.device_index());
  const auto into = quantize_f32_to_int8_symmetric_device_into(input, *result.output, element_count);
  result.device_index = into.device_index;
  result.element_count = into.element_count;
  result.input_bytes = into.input_bytes;
  result.output_bytes = into.output_bytes;
  result.scale = into.scale;
  result.max_abs = into.max_abs;
  result.reduction_elapsed_ms = into.reduction_elapsed_ms;
  result.kernel_elapsed_ms = into.kernel_elapsed_ms;
  return result;
}

CudaQuantizeF32ToInt8IntoResult quantize_f32_to_int8_symmetric_device_scale_into(
    const DeviceBuffer& input, DeviceBuffer& output, DeviceBuffer& device_partials,
    DeviceBuffer& device_scale, std::uint64_t element_count) {
  if (input.device_index() < 0 || output.device_index() < 0 ||
      device_partials.device_index() < 0 || device_scale.device_index() < 0) {
    throw std::runtime_error("CUDA F32->INT8 device-scale quantize buffer has no device");
  }
  const auto device_index = input.device_index();
  if (device_index != output.device_index() || device_index != device_partials.device_index() ||
      device_index != device_scale.device_index()) {
    throw std::runtime_error(
        "CUDA F32->INT8 device-scale quantize buffers must be on the same device");
  }
  if (element_count == 0) {
    throw std::runtime_error(
        "CUDA F32->INT8 device-scale quantize element count must be greater than zero");
  }

  const auto input_bytes =
      bytes_for_f32_count(element_count, "CUDA F32->INT8 device-scale quantize input");
  const auto output_bytes =
      bytes_for_i8_count(element_count, "CUDA F32->INT8 device-scale quantize output");
  const auto partial_count = symmetric_int8_quantize_partial_count(element_count);
  const auto partial_bytes = partial_count * sizeof(float);
  if (input.size_bytes() < input_bytes) {
    throw std::runtime_error(
        "CUDA F32->INT8 device-scale quantize input buffer is smaller than element_count*sizeof(float)");
  }
  if (output.size_bytes() < output_bytes) {
    throw std::runtime_error(
        "CUDA F32->INT8 device-scale quantize output buffer is smaller than element_count*sizeof(int8)");
  }
  if (device_partials.size_bytes() < partial_bytes) {
    throw std::runtime_error("CUDA F32->INT8 device-scale quantize partial workspace is too small");
  }
  if (device_scale.size_bytes() < kDeviceScaleAndSumBytes) {
    throw std::runtime_error("CUDA F32->INT8 device-scale quantize scale workspace is too small");
  }

  CudaQuantizeF32ToInt8IntoResult result;
  result.device_index = device_index;
  result.element_count = element_count;
  result.input_bytes = input_bytes;
  result.output_bytes = output_bytes;
  result.scale = 0.0F;
  result.max_abs = 0.0F;
  result.scale_device_resident = true;

  DeviceGuard guard(device_index);
  if (!kernel_timing_enabled() && element_count <= kSmallDeviceScaleQuantMaxElements) {
    result.kernel_elapsed_ms = launch_quantize_f32_to_i8_symmetric_small_device_scale_kernel(
        input.data(), output.data(), device_scale.data(), element_count);
    return result;
  }
  result.reduction_elapsed_ms = launch_max_abs_partial_f32_kernel(
      input.data(), device_partials.data(), element_count, partial_count);
  result.reduction_elapsed_ms += launch_max_abs_partials_to_scale_kernel(
      device_partials.data(), device_scale.data(), partial_count);
  result.kernel_elapsed_ms = launch_quantize_f32_to_i8_symmetric_device_scale_kernel(
      input.data(), output.data(), device_scale.data(), element_count);
  return result;
}

CudaQuantizeF32ToInt8IntoResult
quantize_f32_to_int8_symmetric_device_scale_from_partials_into(
    const DeviceBuffer& input, DeviceBuffer& output, const DeviceBuffer& device_partials,
    DeviceBuffer& device_scale, std::size_t partial_count, std::uint64_t element_count) {
  if (input.device_index() < 0 || output.device_index() < 0 ||
      device_partials.device_index() < 0 || device_scale.device_index() < 0) {
    throw std::runtime_error(
        "CUDA F32->INT8 partial-based device-scale quantize buffer has no device");
  }
  const auto device_index = input.device_index();
  if (device_index != output.device_index() || device_index != device_partials.device_index() ||
      device_index != device_scale.device_index()) {
    throw std::runtime_error(
        "CUDA F32->INT8 partial-based device-scale quantize buffers must be on the same device");
  }
  if (element_count == 0 || partial_count == 0) {
    throw std::runtime_error(
        "CUDA F32->INT8 partial-based device-scale quantize counts must be greater than zero");
  }

  const auto input_bytes =
      bytes_for_f32_count(element_count, "CUDA F32->INT8 partial-based quantize input");
  const auto output_bytes =
      bytes_for_i8_count(element_count, "CUDA F32->INT8 partial-based quantize output");
  const auto partial_bytes = partial_count * sizeof(float);
  if (input.size_bytes() < input_bytes || output.size_bytes() < output_bytes) {
    throw std::runtime_error(
        "CUDA F32->INT8 partial-based quantize input/output workspace is too small");
  }
  if (device_partials.size_bytes() < partial_bytes) {
    throw std::runtime_error(
        "CUDA F32->INT8 partial-based quantize partial workspace is too small");
  }
  if (device_scale.size_bytes() < kDeviceScaleAndSumBytes) {
    throw std::runtime_error(
        "CUDA F32->INT8 partial-based quantize scale workspace is too small");
  }

  CudaQuantizeF32ToInt8IntoResult result;
  result.device_index = device_index;
  result.element_count = element_count;
  result.input_bytes = input_bytes;
  result.output_bytes = output_bytes;
  result.scale = 0.0F;
  result.max_abs = 0.0F;
  result.scale_device_resident = true;

  DeviceGuard guard(device_index);
  result.reduction_elapsed_ms = launch_max_abs_partials_to_scale_kernel(
      device_partials.data(), device_scale.data(), partial_count);
  result.kernel_elapsed_ms = launch_quantize_f32_to_i8_symmetric_device_scale_kernel(
      input.data(), output.data(), device_scale.data(), element_count);
  return result;
}

CudaQuantizeF32ToInt8IntoResult
quantize_f32_to_int8_symmetric_device_scale_from_max_abs_into(
    const DeviceBuffer& input, DeviceBuffer& output, const DeviceBuffer& max_abs,
    DeviceBuffer& device_scale, std::uint64_t element_count) {
  if (input.device_index() < 0 || output.device_index() < 0 || max_abs.device_index() < 0 ||
      device_scale.device_index() < 0) {
    throw std::runtime_error("CUDA F32->INT8 direct-max quantize buffer has no device");
  }
  const auto device_index = input.device_index();
  if (device_index != output.device_index() || device_index != max_abs.device_index() ||
      device_index != device_scale.device_index()) {
    throw std::runtime_error(
        "CUDA F32->INT8 direct-max quantize buffers must be on the same device");
  }
  if (element_count == 0) {
    throw std::runtime_error(
        "CUDA F32->INT8 direct-max quantize element count must be greater than zero");
  }

  const auto input_bytes =
      bytes_for_f32_count(element_count, "CUDA F32->INT8 direct-max quantize input");
  const auto output_bytes =
      bytes_for_i8_count(element_count, "CUDA F32->INT8 direct-max quantize output");
  if (input.size_bytes() < input_bytes || output.size_bytes() < output_bytes ||
      max_abs.size_bytes() < sizeof(float)) {
    throw std::runtime_error("CUDA F32->INT8 direct-max quantize workspace is too small");
  }
  if (device_scale.size_bytes() < kDeviceScaleBytes) {
    throw std::runtime_error("CUDA F32->INT8 direct-max quantize scale workspace is too small");
  }

  CudaQuantizeF32ToInt8IntoResult result;
  result.device_index = device_index;
  result.element_count = element_count;
  result.input_bytes = input_bytes;
  result.output_bytes = output_bytes;
  result.scale = 0.0F;
  result.max_abs = 0.0F;
  result.scale_device_resident = true;

  DeviceGuard guard(device_index);
  result.kernel_elapsed_ms = launch_quantize_f32_to_i8_symmetric_device_max_abs_kernel(
      input.data(), output.data(), max_abs.data(), device_scale.data(), element_count);
  return result;
}

CudaSiluGateQuantizeF32ToInt8BatchedIntoResult
silu_gate_quantize_f32_to_int8_symmetric_batched_device_scale_into(
    const DeviceBuffer& gate, const DeviceBuffer& input, DeviceBuffer& output,
    DeviceBuffer& device_scales, std::uint64_t batch, std::uint64_t width) {
  if (gate.device_index() < 0 || input.device_index() < 0 || output.device_index() < 0 ||
      device_scales.device_index() < 0) {
    throw std::runtime_error("CUDA batched SiLU quantize buffers must have a device");
  }
  const auto device_index = gate.device_index();
  if (input.device_index() != device_index || output.device_index() != device_index ||
      device_scales.device_index() != device_index) {
    throw std::runtime_error("CUDA batched SiLU quantize buffers must share one device");
  }
  if (batch == 0 || width == 0) {
    throw std::runtime_error("CUDA batched SiLU quantize dimensions must be positive");
  }
  if (batch > std::numeric_limits<std::uint64_t>::max() / width) {
    throw std::runtime_error("CUDA batched SiLU quantize element count overflow");
  }
  const auto elements = batch * width;
  const auto f32_bytes = bytes_for_f32_count(elements, "CUDA batched SiLU quantize input");
  const auto i8_bytes = bytes_for_i8_count(elements, "CUDA batched SiLU quantize output");
  const auto scale_bytes = bytes_for_f32_count(batch, "CUDA batched SiLU quantize scales");
  if (gate.size_bytes() < f32_bytes || input.size_bytes() < f32_bytes ||
      output.size_bytes() < i8_bytes || device_scales.size_bytes() < scale_bytes) {
    throw std::runtime_error("CUDA batched SiLU quantize workspace is too small");
  }

  CudaSiluGateQuantizeF32ToInt8BatchedIntoResult result;
  result.device_index = device_index;
  result.batch = batch;
  result.width = width;
  result.gate_bytes = f32_bytes;
  result.input_bytes = f32_bytes;
  result.output_bytes = i8_bytes;
  result.scale_bytes = scale_bytes;
  result.scales_device_resident = true;
  DeviceGuard guard(device_index);
  constexpr int kBlockSize = 256;
  EventTimer timer;
  timer.start();
  silu_gate_quantize_f32_to_i8_symmetric_batched_kernel<<<
      static_cast<unsigned int>(batch), kBlockSize,
      static_cast<std::size_t>(kBlockSize) * sizeof(float)>>>(
      static_cast<const float*>(gate.data()), static_cast<const float*>(input.data()),
      static_cast<std::int8_t*>(output.data()), static_cast<float*>(device_scales.data()), batch,
      width);
  check(cudaGetLastError(),
        "silu_gate_quantize_f32_to_i8_symmetric_batched_kernel launch");
  result.kernel_elapsed_ms = timer.stop();
  return result;
}

CudaQuantizeF32ToInt8IntoResult quantize_f32_to_int8_symmetric_batched_device_scale_into(
    const DeviceBuffer& input, DeviceBuffer& output, DeviceBuffer& device_scales,
    std::uint64_t batch, std::uint64_t width) {
  if (input.device_index() < 0 || output.device_index() < 0 || device_scales.device_index() < 0 ||
      input.device_index() != output.device_index() || input.device_index() != device_scales.device_index() ||
      batch == 0 || width == 0) throw std::runtime_error("CUDA batched quantize arguments are invalid");
  const auto f32 = bytes_for_f32_count(batch * width, "CUDA batched quantize input");
  if (input.size_bytes() < f32 || output.size_bytes() < batch * width ||
      device_scales.size_bytes() < batch * sizeof(float))
    throw std::runtime_error("CUDA batched quantize workspace is too small");
  CudaQuantizeF32ToInt8IntoResult result;
  result.device_index = input.device_index(); result.element_count = batch * width;
  result.input_bytes = f32; result.output_bytes = batch * width; result.scale_device_resident = true;
  DeviceGuard guard(result.device_index);
  constexpr int block_size = 256;
  EventTimer timer; timer.start();
  quantize_f32_to_i8_symmetric_batched_kernel<<<static_cast<unsigned int>(batch), block_size,
      block_size * sizeof(float)>>>(static_cast<const float*>(input.data()),
                                     static_cast<std::int8_t*>(output.data()),
                                     static_cast<float*>(device_scales.data()), batch, width);
  check(cudaGetLastError(), "quantize_f32_to_i8_symmetric_batched_kernel launch");
  result.kernel_elapsed_ms = timer.stop();
  return result;
}

CudaAddF32BatchedIntoResult add_f32_batched_device_into(
    const DeviceBuffer& left, const DeviceBuffer& right, DeviceBuffer& output,
    std::uint64_t batch, std::uint64_t width) {
  if (left.device_index() < 0 || right.device_index() < 0 || output.device_index() < 0) {
    throw std::runtime_error("CUDA batched add buffers must have a device");
  }
  const auto device_index = left.device_index();
  if (right.device_index() != device_index || output.device_index() != device_index) {
    throw std::runtime_error("CUDA batched add buffers must share one device");
  }
  if (batch == 0 || width == 0 || batch > std::numeric_limits<std::uint64_t>::max() / width) {
    throw std::runtime_error("CUDA batched add dimensions are invalid");
  }
  const auto elements = batch * width;
  const auto bytes = bytes_for_f32_count(elements, "CUDA batched add");
  if (left.size_bytes() < bytes || right.size_bytes() < bytes || output.size_bytes() < bytes) {
    throw std::runtime_error("CUDA batched add workspace is too small");
  }
  CudaAddF32BatchedIntoResult result;
  result.device_index = device_index;
  result.batch = batch;
  result.width = width;
  result.left_bytes = bytes;
  result.right_bytes = bytes;
  result.output_bytes = bytes;
  DeviceGuard guard(device_index);
  constexpr int kBlockSize = 256;
  EventTimer timer;
  timer.start();
  const auto blocks = static_cast<unsigned int>((elements + kBlockSize - 1U) / kBlockSize);
  add_f32_batched_kernel<<<blocks, kBlockSize>>>(static_cast<const float*>(left.data()),
                                                  static_cast<const float*>(right.data()),
                                                  static_cast<float*>(output.data()), batch, width);
  check(cudaGetLastError(), "add_f32_batched_kernel launch");
  result.kernel_elapsed_ms = timer.stop();
  return result;
}

CudaSigmoidMultiplyF32BatchedIntoResult sigmoid_multiply_f32_batched_device_into(
    const DeviceBuffer& gate, const DeviceBuffer& input, DeviceBuffer& output,
    std::uint64_t batch, std::uint64_t width) {
  if (gate.device_index() < 0 || input.device_index() < 0 || output.device_index() < 0 ||
      gate.device_index() != input.device_index() || gate.device_index() != output.device_index() ||
      batch == 0 || width == 0) {
    throw std::runtime_error("CUDA batched sigmoid-multiply arguments are invalid");
  }
  const auto bytes = bytes_for_f32_count(batch * width, "CUDA batched sigmoid-multiply");
  if (gate.size_bytes() < bytes || input.size_bytes() < bytes || output.size_bytes() < bytes) {
    throw std::runtime_error("CUDA batched sigmoid-multiply workspace is too small");
  }
  CudaSigmoidMultiplyF32BatchedIntoResult result;
  result.device_index = gate.device_index();
  result.batch = batch;
  result.width = width;
  result.output_bytes = bytes;
  DeviceGuard guard(result.device_index);
  constexpr int block_size = 256;
  const auto blocks = static_cast<unsigned int>((batch * width + block_size - 1U) / block_size);
  EventTimer timer;
  timer.start();
  sigmoid_multiply_f32_batched_kernel<<<blocks, block_size>>>(
      static_cast<const float*>(gate.data()), static_cast<const float*>(input.data()),
      static_cast<float*>(output.data()), batch, width);
  check(cudaGetLastError(), "sigmoid_multiply_f32_batched_kernel launch");
  result.kernel_elapsed_ms = timer.stop();
  return result;
}

}  // namespace cubulate::cuda
