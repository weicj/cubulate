#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include "cubulate/cuda/qwen35_hybrid.hpp"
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
    check(cudaEventCreate(&start_event_), "cudaEventCreate CUDA qwen35 start");
    check(cudaEventCreate(&stop_event_), "cudaEventCreate CUDA qwen35 stop");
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
    check(cudaEventRecord(start_event_), "cudaEventRecord CUDA qwen35 start");
  }

  double stop() {
    if (stop_event_ == nullptr) {
      return 0.0;
    }
    check(cudaEventRecord(stop_event_), "cudaEventRecord CUDA qwen35 stop");
    check(cudaEventSynchronize(stop_event_), "cudaEventSynchronize CUDA qwen35 stop");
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

int choose_qwen35_block_size(std::uint64_t width) {
  if (width <= 32) {
    return 32;
  }
  if (width <= 64) {
    return 64;
  }
  if (width <= 128) {
    return 128;
  }
  return 256;
}

__global__ void qwen35_conv_step_f32_kernel(const float* current, const float* weight, float* state,
                                            float* output, std::uint64_t conv_kernel,
                                            std::uint64_t channel_count) {
  const auto channel = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (channel >= channel_count) {
    return;
  }

  const auto state_stride = conv_kernel > 0 ? conv_kernel - 1 : 0;
  const auto state_base = channel * state_stride;
  float sum = 0.0F;
  for (std::uint64_t tap = 0; tap < conv_kernel; ++tap) {
    const auto weight_index = channel * conv_kernel + tap;
    const float value = tap + 1 == conv_kernel ? current[channel] : state[state_base + tap];
    sum += value * weight[weight_index];
  }

  output[channel] = sum / (1.0F + expf(-sum));

  if (conv_kernel > 1) {
    for (std::uint64_t tap = 0; tap + 1 < state_stride; ++tap) {
      state[state_base + tap] = state[state_base + tap + 1];
    }
    state[state_base + state_stride - 1] = current[channel];
  }
}

// Prompt tokens are independent in the projection stage but share the
// convolution state. Each channel therefore scans the token block in order;
// all channels run in parallel in one launch.
__global__ void qwen35_conv_step_f32_batched_kernel(
    const float* current, const float* weight, float* state, float* output,
    std::uint64_t batch, std::uint64_t conv_kernel, std::uint64_t channel_count) {
  const auto channel = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (channel >= channel_count) {
    return;
  }
  const auto state_stride = conv_kernel > 0 ? conv_kernel - 1 : 0;
  const auto state_base = channel * state_stride;
  for (std::uint64_t token = 0; token < batch; ++token) {
    const auto current_base = token * channel_count;
    const auto output_base = token * channel_count;
    float sum = 0.0F;
    for (std::uint64_t tap = 0; tap < conv_kernel; ++tap) {
      const auto weight_index = channel * conv_kernel + tap;
      const float value = tap + 1 == conv_kernel
                              ? current[current_base + channel]
                              : state[state_base + tap];
      sum += value * weight[weight_index];
    }
    output[output_base + channel] = sum / (1.0F + expf(-sum));
    if (conv_kernel > 1) {
      for (std::uint64_t tap = 0; tap + 1 < state_stride; ++tap) {
        state[state_base + tap] = state[state_base + tap + 1];
      }
      state[state_base + state_stride - 1] = current[current_base + channel];
    }
  }
}

// Qwen3.5 production convolution uses four taps. Keep the three recurrent
// history values in registers while scanning the prompt; the generic kernel
// reads, shifts, and writes this state from global memory for every token.
__global__ void qwen35_conv_step_f32_batched_conv4_register_kernel(
    const float* current, const float* weight, float* state, float* output,
    std::uint64_t batch, std::uint64_t channel_count) {
  const auto channel = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (channel >= channel_count) return;
  const auto weight_base = channel * 4U;
  const auto state_base = channel * 3U;
  float history0 = state[state_base];
  float history1 = state[state_base + 1U];
  float history2 = state[state_base + 2U];
  for (std::uint64_t token = 0; token < batch; ++token) {
    const float value = current[token * channel_count + channel];
    const float sum = history0 * weight[weight_base] + history1 * weight[weight_base + 1U] +
                      history2 * weight[weight_base + 2U] + value * weight[weight_base + 3U];
    output[token * channel_count + channel] = sum / (1.0F + expf(-sum));
    history0 = history1;
    history1 = history2;
    history2 = value;
  }
  state[state_base] = history0;
  state[state_base + 1U] = history1;
  state[state_base + 2U] = history2;
}

__global__ void qwen35_gated_delta_net_f32_kernel(const float* q_values, const float* k_values,
                                                  const float* v_values, const float* g_values,
                                                  const float* beta_values, float* state,
                                                  float* output, std::uint64_t state_size,
                                                  std::uint64_t head_count) {
  const auto head = static_cast<std::uint64_t>(blockIdx.x);
  if (head >= head_count) {
    return;
  }

  const auto output_scale = rsqrtf(static_cast<float>(state_size));
  const auto state_area = state_size * state_size;
  const auto head_offset = head * state_size;
  const auto state_offset = head * state_area;
  const auto decay = expf(g_values[head]);
  const auto beta = beta_values[head];

  for (std::uint64_t index = threadIdx.x; index < state_area; index += blockDim.x) {
    state[state_offset + index] *= decay;
  }
  __syncthreads();

  // Each state row is independent after decay. Update it and form its output
  // while the row remains in the same thread, avoiding a second state read.
  for (std::uint64_t row = threadIdx.x; row < state_size; row += blockDim.x) {
    const auto row_offset = state_offset + row * state_size;
    float old_projection = 0.0F;
    for (std::uint64_t col = 0; col < state_size; ++col) {
      old_projection += state[row_offset + col] * k_values[head_offset + col];
    }
    const auto delta_value = (v_values[head_offset + row] - old_projection) * beta;
    float updated_projection = 0.0F;
    for (std::uint64_t col = 0; col < state_size; ++col) {
      const auto updated = state[row_offset + col] + k_values[head_offset + col] * delta_value;
      state[row_offset + col] = updated;
      updated_projection += updated * q_values[head_offset + col];
    }
    output[head_offset + row] = updated_projection * output_scale;
  }
}

// The production Qwen3.5 state uses 128 columns. Four lanes cooperate on a
// row so each inner-product pass reads adjacent state elements instead of the
// strided row-per-thread pattern used by the general kernel.
__global__ void qwen35_gated_delta_net_state128_f32_kernel(
    const float* q_values, const float* k_values, const float* v_values, const float* g_values,
    const float* beta_values, float* state, float* output, std::uint64_t head_count) {
  constexpr std::uint64_t kStateSize = 128;
  constexpr int kThreadsPerRow = 4;
  const auto head = static_cast<std::uint64_t>(blockIdx.x);
  if (head >= head_count) {
    return;
  }

  const auto state_area = kStateSize * kStateSize;
  const auto state_offset = head * state_area;
  const auto head_offset = head * kStateSize;
  const auto decay = expf(g_values[head]);
  const auto beta = beta_values[head];

  const auto row = static_cast<std::uint64_t>(threadIdx.x / kThreadsPerRow);
  const auto lane = threadIdx.x % kThreadsPerRow;
  if (row >= kStateSize) {
    return;
  }
  const auto row_offset = state_offset + row * kStateSize;
  float decayed_state[kStateSize / kThreadsPerRow];
  float old_projection = 0.0F;
  int local_index = 0;
#pragma unroll
  for (std::uint64_t col = lane; col < kStateSize; col += kThreadsPerRow, ++local_index) {
    const auto value = state[row_offset + col] * decay;
    decayed_state[local_index] = value;
    old_projection += value * k_values[head_offset + col];
  }
  for (int offset = kThreadsPerRow / 2; offset > 0; offset /= 2) {
    old_projection += __shfl_down_sync(0xFFFFFFFFU, old_projection, offset, kThreadsPerRow);
  }
  const auto row_lane = static_cast<int>(threadIdx.x & (kThreadsPerRow - 1));
  const auto row_lane_zero = static_cast<int>(threadIdx.x - row_lane);
  const auto delta = (v_values[head_offset + row] - old_projection) * beta;
  const auto delta_value = __shfl_sync(0xFFFFFFFFU, delta, row_lane_zero);

  float updated_projection = 0.0F;
  local_index = 0;
#pragma unroll
  for (std::uint64_t col = lane; col < kStateSize; col += kThreadsPerRow, ++local_index) {
    const auto updated = decayed_state[local_index] +
                         k_values[head_offset + col] * delta_value;
    state[row_offset + col] = updated;
    updated_projection += updated * q_values[head_offset + col];
  }
  for (int offset = kThreadsPerRow / 2; offset > 0; offset /= 2) {
    updated_projection +=
        __shfl_down_sync(0xFFFFFFFFU, updated_projection, offset, kThreadsPerRow);
  }
  if (lane == 0) {
    output[head_offset + row] = updated_projection * rsqrtf(static_cast<float>(kStateSize));
  }
}

__global__ void qwen35_gated_delta_net_state128_headwise_rms_f32_kernel(
    const float* q_values, const float* k_values, const float* v_values, const float* g_values,
    const float* beta_values, const float* norm_weight, float* state, float* output,
    std::uint64_t head_count, float epsilon) {
  constexpr std::uint64_t kStateSize = 128;
  constexpr int kThreadsPerRow = 4;
  __shared__ float head_output[kStateSize];
  __shared__ float inv_rms;
  const auto head = static_cast<std::uint64_t>(blockIdx.x);
  if (head >= head_count) {
    return;
  }

  const auto state_area = kStateSize * kStateSize;
  const auto state_offset = head * state_area;
  const auto head_offset = head * kStateSize;
  const auto decay = expf(g_values[head]);
  const auto beta = beta_values[head];

  const auto row = static_cast<std::uint64_t>(threadIdx.x / kThreadsPerRow);
  const auto lane = threadIdx.x % kThreadsPerRow;
  if (row < kStateSize) {
    const auto row_offset = state_offset + row * kStateSize;
    // Retain this lane's 32 state elements between the old and updated
    // projections, eliminating the intermediate decay write/read round trip.
    float decayed_state[kStateSize / kThreadsPerRow];
    float old_projection = 0.0F;
    int local_index = 0;
#pragma unroll
    for (std::uint64_t col = lane; col < kStateSize; col += kThreadsPerRow, ++local_index) {
      const auto value = state[row_offset + col] * decay;
      decayed_state[local_index] = value;
      old_projection += value * k_values[head_offset + col];
    }
    for (int offset = kThreadsPerRow / 2; offset > 0; offset /= 2) {
      old_projection += __shfl_down_sync(0xFFFFFFFFU, old_projection, offset, kThreadsPerRow);
    }
    const auto row_lane = static_cast<int>(threadIdx.x & (kThreadsPerRow - 1));
    const auto row_lane_zero = static_cast<int>(threadIdx.x - row_lane);
    const auto delta = (v_values[head_offset + row] - old_projection) * beta;
    const auto delta_value = __shfl_sync(0xFFFFFFFFU, delta, row_lane_zero);

    float updated_projection = 0.0F;
    local_index = 0;
#pragma unroll
    for (std::uint64_t col = lane; col < kStateSize; col += kThreadsPerRow, ++local_index) {
      const auto updated = decayed_state[local_index] +
                           k_values[head_offset + col] * delta_value;
      state[row_offset + col] = updated;
      updated_projection += updated * q_values[head_offset + col];
    }
    for (int offset = kThreadsPerRow / 2; offset > 0; offset /= 2) {
      updated_projection +=
          __shfl_down_sync(0xFFFFFFFFU, updated_projection, offset, kThreadsPerRow);
    }
    if (lane == 0) {
      head_output[row] = updated_projection * rsqrtf(static_cast<float>(kStateSize));
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    float sum_squares = 0.0F;
    for (std::uint64_t index = 0; index < kStateSize; ++index) {
      sum_squares += head_output[index] * head_output[index];
    }
    inv_rms = rsqrtf(sum_squares / static_cast<float>(kStateSize) + epsilon);
  }
  __syncthreads();
  if (row < kStateSize && lane == 0) {
    output[head_offset + row] = head_output[row] * inv_rms * norm_weight[row];
  }
}

__global__ void qwen35_gated_delta_net_state128_headwise_rms_f32_batched_kernel(
    const float* q_values, const float* k_values, const float* v_values,
    const float* g_values, const float* beta_values, const float* norm_weight,
    float* state, float* output, std::uint64_t batch, std::uint64_t head_count,
    float epsilon) {
  constexpr std::uint64_t kStateSize = 128;
  constexpr int kThreadsPerRow = 4;
  __shared__ float head_output[kStateSize];
  __shared__ float inv_rms;
  const auto head = static_cast<std::uint64_t>(blockIdx.x);
  if (head >= head_count) {
    return;
  }
  const auto state_area = kStateSize * kStateSize;
  const auto state_offset = head * state_area;
  const auto row = static_cast<std::uint64_t>(threadIdx.x / kThreadsPerRow);
  const auto lane = threadIdx.x % kThreadsPerRow;
  for (std::uint64_t token = 0; token < batch; ++token) {
    const auto token_head_offset = token * head_count * kStateSize + head * kStateSize;
    const auto decay = expf(g_values[token * head_count + head]);
    const auto beta = beta_values[token * head_count + head];
    if (row < kStateSize) {
      const auto row_offset = state_offset + row * kStateSize;
      float decayed_state[kStateSize / kThreadsPerRow];
      float old_projection = 0.0F;
      int local_index = 0;
#pragma unroll
      for (std::uint64_t col = lane; col < kStateSize; col += kThreadsPerRow, ++local_index) {
        const auto value = state[row_offset + col] * decay;
        decayed_state[local_index] = value;
        old_projection += value * k_values[token_head_offset + col];
      }
      for (int offset = kThreadsPerRow / 2; offset > 0; offset /= 2) {
        old_projection += __shfl_down_sync(0xFFFFFFFFU, old_projection, offset, kThreadsPerRow);
      }
      const auto row_lane = static_cast<int>(threadIdx.x & (kThreadsPerRow - 1));
      const auto row_lane_zero = static_cast<int>(threadIdx.x - row_lane);
      const auto delta = (v_values[token_head_offset + row] - old_projection) * beta;
      const auto delta_value = __shfl_sync(0xFFFFFFFFU, delta, row_lane_zero);
      float updated_projection = 0.0F;
      local_index = 0;
#pragma unroll
      for (std::uint64_t col = lane; col < kStateSize; col += kThreadsPerRow, ++local_index) {
        const auto updated = decayed_state[local_index] +
                             k_values[token_head_offset + col] * delta_value;
        state[row_offset + col] = updated;
        updated_projection += updated * q_values[token_head_offset + col];
      }
      for (int offset = kThreadsPerRow / 2; offset > 0; offset /= 2) {
        updated_projection +=
            __shfl_down_sync(0xFFFFFFFFU, updated_projection, offset, kThreadsPerRow);
      }
      if (lane == 0) {
        head_output[row] = updated_projection * rsqrtf(static_cast<float>(kStateSize));
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float sum_squares = 0.0F;
      for (std::uint64_t index = 0; index < kStateSize; ++index) {
        sum_squares += head_output[index] * head_output[index];
      }
      inv_rms = rsqrtf(sum_squares / static_cast<float>(kStateSize) + epsilon);
    }
    __syncthreads();
    if (row < kStateSize && lane == 0) {
      output[token_head_offset + row] = head_output[row] * inv_rms * norm_weight[row];
    }
    __syncthreads();
  }
}

// Chunk two recurrent tokens so state columns remain in registers for the
// entire prompt. The separate dot/scalar pass avoids repeating the same
// q/k reductions and exponentials in every column CTA.
__global__ void qwen35_gated_delta_net_state128_chunk2_precompute_kernel(
    const float* q_values, const float* k_values, const float* g_values,
    const float* beta_values, float* workspace, std::uint64_t batch,
    std::uint64_t head_count, std::uint64_t chunks) {
  constexpr std::uint64_t kStateSize = 128;
  const auto slot = static_cast<std::uint64_t>(threadIdx.y);
  const auto lane = static_cast<std::uint64_t>(threadIdx.x);
  const auto chunk = static_cast<std::uint64_t>(blockIdx.x);
  const auto head = static_cast<std::uint64_t>(blockIdx.y);
  const auto token0 = chunk * 2;
  if (head >= head_count || slot >= 2 || token0 >= batch) return;

  const auto dot_offset = (head * chunks + chunk) * 2;
  const auto scalar_offset = head_count * chunks * 2 + (head * chunks + chunk) * 4;
  if (slot == 0 && lane == 0) {
    const auto g0_index = token0 * head_count + head;
    workspace[scalar_offset] = __expf(g_values[g0_index]);
    workspace[scalar_offset + 1] = beta_values[g0_index];
    if (token0 + 1 < batch) {
      const auto g1_index = (token0 + 1) * head_count + head;
      workspace[scalar_offset + 2] = __expf(g_values[g1_index]);
      workspace[scalar_offset + 3] = beta_values[g1_index];
    }
  }
  if (slot == 1 && token0 + 1 >= batch) return;

  float partial = 0.0F;
#pragma unroll
  for (std::uint64_t offset = 0; offset < kStateSize; offset += 32) {
    const auto element = offset + lane;
    const auto k0 = k_values[(token0 * head_count + head) * kStateSize + element];
    if (slot == 0) {
      partial += k0 * q_values[(token0 * head_count + head) * kStateSize + element];
    } else {
      partial += k0 * k_values[((token0 + 1) * head_count + head) * kStateSize + element];
    }
  }
  for (int stride = 16; stride > 0; stride >>= 1) {
    partial += __shfl_down_sync(0xFFFFFFFFU, partial, stride);
  }
  if (lane == 0) workspace[dot_offset + slot] = partial;
}

template <bool kEvenBatch, int kLanesPerGroup = 16, int kColumnsPerGroup = 2>
__global__ void qwen35_gated_delta_net_state128_chunk2_kernel(
    const float* q_values, const float* k_values, const float* v_values,
    const float* workspace, float* state, float* output, std::uint64_t batch,
    std::uint64_t head_count, std::uint64_t chunks) {
  constexpr std::uint64_t kStateSize = 128;
  constexpr int kRowsPerLane = 128 / kLanesPerGroup;
  static_assert(kLanesPerGroup == 16 || kLanesPerGroup == 32);
  static_assert(kColumnsPerGroup * kLanesPerGroup * (128 / kColumnsPerGroup) ==
                128 * kLanesPerGroup);
  const auto head = static_cast<std::uint64_t>(blockIdx.x);
  const auto subgroup = static_cast<int>(threadIdx.x) / kLanesPerGroup;
  const auto lane = static_cast<std::uint64_t>(threadIdx.x) % kLanesPerGroup;
  const auto subgroups_per_block = static_cast<std::uint64_t>(blockDim.x / kLanesPerGroup);
  const auto group = (static_cast<std::uint64_t>(blockIdx.z) * blockDim.y + threadIdx.y) *
                         subgroups_per_block + subgroup;
  const auto column = group * kColumnsPerGroup;
  if (head >= head_count || column >= kStateSize) return;

  float state_shard[kColumnsPerGroup][kRowsPerLane];
#pragma unroll
  for (int c = 0; c < kColumnsPerGroup; ++c) {
#pragma unroll
    for (int r = 0; r < kRowsPerLane; ++r) {
      const auto row = static_cast<std::uint64_t>(r * kLanesPerGroup) + lane;
      state_shard[c][r] = state[(head * kStateSize + column + c) * kStateSize + row];
    }
  }

  for (std::uint64_t token0 = 0; token0 < batch; token0 += 2) {
    const auto chunk = token0 / 2;
    const auto dot_offset = (head * chunks + chunk) * 2;
    const auto scalar_offset = head_count * chunks * 2 + (head * chunks + chunk) * 4;
    const float g0 = workspace[scalar_offset];
    const float beta0 = workspace[scalar_offset + 1];
    const float kq00 = workspace[dot_offset];
    const bool has_second = kEvenBatch || token0 + 1 < batch;

    float k0[kRowsPerLane];
    float k1[kRowsPerLane];
    float q0[kRowsPerLane];
    float s0k0_partial[kColumnsPerGroup] = {};
    float s0q0_partial[kColumnsPerGroup] = {};
    float s0k1_partial[kColumnsPerGroup] = {};
#pragma unroll
    for (int r = 0; r < kRowsPerLane; ++r) {
      const auto row = static_cast<std::uint64_t>(r * kLanesPerGroup) + lane;
      const auto token0_offset = (token0 * head_count + head) * kStateSize + row;
      k0[r] = k_values[token0_offset];
      q0[r] = q_values[token0_offset];
      k1[r] = has_second
                  ? k_values[((token0 + 1) * head_count + head) * kStateSize + row]
                  : 0.0F;
#pragma unroll
      for (int c = 0; c < kColumnsPerGroup; ++c) {
        s0k0_partial[c] += state_shard[c][r] * k0[r];
        s0q0_partial[c] += state_shard[c][r] * q0[r];
        s0k1_partial[c] += state_shard[c][r] * k1[r];
      }
    }

    float delta0[kColumnsPerGroup];
    float s0q0[kColumnsPerGroup];
#pragma unroll
    for (int c = 0; c < kColumnsPerGroup; ++c) {
      for (int stride = kLanesPerGroup / 2; stride > 0; stride >>= 1) {
        s0k0_partial[c] += __shfl_down_sync(0xFFFFFFFFU, s0k0_partial[c], stride,
                                             kLanesPerGroup);
        s0q0_partial[c] += __shfl_down_sync(0xFFFFFFFFU, s0q0_partial[c], stride,
                                             kLanesPerGroup);
      }
      const auto out_column = column + c;
      const float delta = lane == 0
                              ? (v_values[(token0 * head_count + head) * kStateSize + out_column] -
                                 g0 * s0k0_partial[c]) * beta0
                              : 0.0F;
      delta0[c] = __shfl_sync(0xFFFFFFFFU, delta,
                               static_cast<int>(threadIdx.x) - static_cast<int>(lane));
      s0q0[c] = s0q0_partial[c];
      if (lane == 0) {
        output[(token0 * head_count + head) * kStateSize + out_column] =
            (g0 * s0q0[c] + delta0[c] * kq00) * rsqrtf(static_cast<float>(kStateSize));
      }
    }

    if (has_second) {
      const float g1 = workspace[scalar_offset + 2];
      const float beta1 = workspace[scalar_offset + 3];
      const float kk01 = workspace[dot_offset + 1];
      const float p1 = g0 * g1;
      float delta1[kColumnsPerGroup];
#pragma unroll
      for (int c = 0; c < kColumnsPerGroup; ++c) {
        for (int stride = kLanesPerGroup / 2; stride > 0; stride >>= 1) {
          s0k1_partial[c] += __shfl_down_sync(0xFFFFFFFFU, s0k1_partial[c], stride,
                                               kLanesPerGroup);
        }
        const auto out_column = column + c;
        const float delta = lane == 0
                                ? (v_values[((token0 + 1) * head_count + head) * kStateSize +
                                            out_column] -
                                   p1 * s0k1_partial[c] - g1 * delta0[c] * kk01) * beta1
                                : 0.0F;
        delta1[c] = __shfl_sync(0xFFFFFFFFU, delta,
                                 static_cast<int>(threadIdx.x) - static_cast<int>(lane));
      }
      float out1_partial[kColumnsPerGroup] = {};
#pragma unroll
      for (int r = 0; r < kRowsPerLane; ++r) {
        const auto row = static_cast<std::uint64_t>(r * kLanesPerGroup) + lane;
        const auto q1 = q_values[((token0 + 1) * head_count + head) * kStateSize + row];
#pragma unroll
        for (int c = 0; c < kColumnsPerGroup; ++c) {
          const float updated = fmaf(k1[r], delta1[c],
                                     fmaf(g1 * k0[r], delta0[c], p1 * state_shard[c][r]));
          state_shard[c][r] = updated;
          out1_partial[c] += updated * q1;
        }
      }
#pragma unroll
      for (int c = 0; c < kColumnsPerGroup; ++c) {
        for (int stride = kLanesPerGroup / 2; stride > 0; stride >>= 1) {
          out1_partial[c] += __shfl_down_sync(0xFFFFFFFFU, out1_partial[c], stride,
                                               kLanesPerGroup);
        }
        if (lane == 0) {
          output[((token0 + 1) * head_count + head) * kStateSize + column + c] =
              out1_partial[c] * rsqrtf(static_cast<float>(kStateSize));
        }
      }
    } else {
#pragma unroll
      for (int r = 0; r < kRowsPerLane; ++r) {
#pragma unroll
        for (int c = 0; c < kColumnsPerGroup; ++c) {
          state_shard[c][r] = fmaf(k0[r], delta0[c], g0 * state_shard[c][r]);
        }
      }
    }
  }

#pragma unroll
  for (int c = 0; c < kColumnsPerGroup; ++c) {
#pragma unroll
    for (int r = 0; r < kRowsPerLane; ++r) {
      const auto row = static_cast<std::uint64_t>(r * kLanesPerGroup) + lane;
      state[(head * kStateSize + column + c) * kStateSize + row] = state_shard[c][r];
    }
  }
}

// Four-token variant for SM86 experiments. Each 16-lane subgroup owns four
// state columns and keeps them resident while applying four recurrent updates.
// Unlike chunk2 it reads the scalar gates directly, so no precompute buffer or
// second launch is needed.
template <bool kEvenBatch, int kLanesPerGroup = 16, int kColumnsPerGroup = 4>
[[maybe_unused]]
__global__ void qwen35_gated_delta_net_state128_chunk4_kernel(
    const float* q_values, const float* k_values, const float* v_values,
    const float* g_values, const float* beta_values, float* state, float* output,
    std::uint64_t batch, std::uint64_t head_count) {
  constexpr std::uint64_t kStateSize = 128;
  constexpr int kSubgroupsPerWarp = 32 / kLanesPerGroup;
  constexpr int kRowsPerLane = 128 / kLanesPerGroup;
  static_assert(kLanesPerGroup == 16);
  static_assert(kColumnsPerGroup == 4);
  const auto head = static_cast<std::uint64_t>(blockIdx.x);
  const auto subgroup = static_cast<int>(threadIdx.x) / kLanesPerGroup;
  const auto lane = static_cast<std::uint64_t>(threadIdx.x) % kLanesPerGroup;
  const auto group = (static_cast<std::uint64_t>(blockIdx.z) * blockDim.y + threadIdx.y) *
                         kSubgroupsPerWarp + subgroup;
  const auto column = group * kColumnsPerGroup;
  if (head >= head_count || column >= kStateSize) return;

  float state_shard[kColumnsPerGroup][kRowsPerLane];
#pragma unroll
  for (int c = 0; c < kColumnsPerGroup; ++c) {
#pragma unroll
    for (int r = 0; r < kRowsPerLane; ++r) {
      const auto row = static_cast<std::uint64_t>(r * kLanesPerGroup) + lane;
      state_shard[c][r] = state[(head * kStateSize + column + c) * kStateSize + row];
    }
  }

  for (std::uint64_t token0 = 0; token0 < batch; token0 += 4) {
#pragma unroll
    for (int token_offset = 0; token_offset < 4; ++token_offset) {
      const auto token = token0 + static_cast<std::uint64_t>(token_offset);
      const bool valid = token < batch;
      const auto token_head = (token * head_count + head) * kStateSize;
      const float decay = valid ? expf(g_values[token * head_count + head]) : 1.0F;
      const float beta = valid ? beta_values[token * head_count + head] : 0.0F;
      float k_values_local[kRowsPerLane];
      float q_values_local[kRowsPerLane];
      float state_k_partial[kColumnsPerGroup] = {};
      float state_q_partial[kColumnsPerGroup] = {};
#pragma unroll
      for (int r = 0; r < kRowsPerLane; ++r) {
        const auto row = static_cast<std::uint64_t>(r * kLanesPerGroup) + lane;
        k_values_local[r] = valid ? k_values[token_head + row] : 0.0F;
        q_values_local[r] = valid ? q_values[token_head + row] : 0.0F;
#pragma unroll
        for (int c = 0; c < kColumnsPerGroup; ++c) {
          state_k_partial[c] += state_shard[c][r] * k_values_local[r];
          state_q_partial[c] += state_shard[c][r] * q_values_local[r];
        }
      }
#pragma unroll
      for (int c = 0; c < kColumnsPerGroup; ++c) {
        for (int stride = kLanesPerGroup / 2; stride > 0; stride >>= 1) {
          state_k_partial[c] += __shfl_down_sync(0xFFFFFFFFU, state_k_partial[c], stride,
                                                  kLanesPerGroup);
          state_q_partial[c] += __shfl_down_sync(0xFFFFFFFFU, state_q_partial[c], stride,
                                                  kLanesPerGroup);
        }
        const auto out_column = column + c;
        const float delta = lane == 0
                                ? (valid ? (v_values[token_head + out_column] -
                                            decay * state_k_partial[c]) * beta
                                         : 0.0F)
                                : 0.0F;
        const float delta_value = __shfl_sync(
            0xFFFFFFFFU, delta, static_cast<int>(threadIdx.x) - static_cast<int>(lane));
        float output_partial = 0.0F;
#pragma unroll
        for (int r = 0; r < kRowsPerLane; ++r) {
          const float updated = fmaf(k_values_local[r], delta_value, decay * state_shard[c][r]);
          state_shard[c][r] = updated;
          output_partial += updated * q_values_local[r];
        }
        for (int stride = kLanesPerGroup / 2; stride > 0; stride >>= 1)
          output_partial += __shfl_down_sync(0xFFFFFFFFU, output_partial, stride,
                                             kLanesPerGroup);
        if (lane == 0 && valid)
          output[token_head + out_column] = output_partial * rsqrtf(static_cast<float>(kStateSize));
      }
    }
  }

#pragma unroll
  for (int c = 0; c < kColumnsPerGroup; ++c) {
#pragma unroll
    for (int r = 0; r < kRowsPerLane; ++r) {
      const auto row = static_cast<std::uint64_t>(r * kLanesPerGroup) + lane;
      state[(head * kStateSize + column + c) * kStateSize + row] = state_shard[c][r];
    }
  }
}

__global__ void qwen35_headwise_rms_norm_f32_batched_kernel(
    const float* input, const float* weight, float* output, std::uint64_t batch,
    std::uint64_t state_size, std::uint64_t head_count, float epsilon) {
  const auto packed_head = static_cast<std::uint64_t>(blockIdx.x);
  const auto head = packed_head % head_count;
  const auto token = packed_head / head_count;
  if (token >= batch) return;
  __shared__ float partial[128];
  __shared__ float inv_rms;
  const auto base = (token * head_count + head) * state_size;
  float sum = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < state_size; index += blockDim.x) {
    const auto value = input[base + index];
    sum += value * value;
  }
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) inv_rms = rsqrtf(partial[0] / static_cast<float>(state_size) + epsilon);
  __syncthreads();
  for (std::uint64_t index = threadIdx.x; index < state_size; index += blockDim.x) {
    output[base + index] = input[base + index] * inv_rms * weight[index];
  }
}

__global__ void qwen35_prepare_f32_kernel(const float* conv_output, const float* alpha_pre,
                                          const float* beta_pre, const float* dt_bias,
                                          const float* ssm_a, float* q_values, float* k_values,
                                          float* v_values, float* g_values, float* beta_values,
                                          std::uint64_t state_size,
                                          std::uint64_t source_head_count,
                                          std::uint64_t head_count, float epsilon) {
  const auto source_head = static_cast<std::uint64_t>(blockIdx.x);
  if (source_head >= source_head_count) {
    return;
  }

  __shared__ float q_partial_sums[256];
  __shared__ float k_partial_sums[256];
  __shared__ float q_scale;
  __shared__ float k_scale;

  const auto qk_rows = source_head_count * state_size;
  const auto source_offset = source_head * state_size;
  const auto repeat_factor = head_count / source_head_count;
  const auto k_source_offset = qk_rows + source_offset;
  const auto v_offset = qk_rows * 2;

  float q_sum = 0.0F;
  float k_sum = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < state_size; index += blockDim.x) {
    const float q_value = conv_output[source_offset + index];
    const float k_value = conv_output[k_source_offset + index];
    q_sum += q_value * q_value;
    k_sum += k_value * k_value;
  }
  q_partial_sums[threadIdx.x] = q_sum;
  k_partial_sums[threadIdx.x] = k_sum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      q_partial_sums[threadIdx.x] += q_partial_sums[threadIdx.x + stride];
      k_partial_sums[threadIdx.x] += k_partial_sums[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    q_scale = 1.0F / fmaxf(sqrtf(q_partial_sums[0]), epsilon);
    k_scale = 1.0F / fmaxf(sqrtf(k_partial_sums[0]), epsilon);
  }
  __syncthreads();

  for (std::uint64_t index = threadIdx.x; index < state_size; index += blockDim.x) {
    const float q_value = conv_output[source_offset + index] * q_scale;
    const float k_value = conv_output[k_source_offset + index] * k_scale;
    for (std::uint64_t repeat = 0; repeat < repeat_factor; ++repeat) {
      const auto target_head = source_head + repeat * source_head_count;
      const auto target_offset = target_head * state_size + index;
      q_values[target_offset] = q_value;
      k_values[target_offset] = k_value;
      v_values[target_offset] = conv_output[v_offset + target_offset];
    }
  }
  for (std::uint64_t repeat = threadIdx.x; repeat < repeat_factor; repeat += blockDim.x) {
    const auto target_head = source_head + repeat * source_head_count;
    const float alpha_input = alpha_pre[target_head] + dt_bias[target_head];
    const float alpha =
        log1pf(expf(-fabsf(alpha_input))) + fmaxf(alpha_input, 0.0F);
    g_values[target_head] = alpha * ssm_a[target_head];
    beta_values[target_head] = 1.0F / (1.0F + expf(-beta_pre[target_head]));
  }
}

// State128 batch prepare specialization.  One token CTA contains one warp per
// source head, reducing the generic one-CTA-per-(token,head) launch count from
// batch*source_head_count to batch while retaining independent token work.
__global__ void qwen35_prepare_state128_f32_batched_token_kernel(
    const float* conv_output, const float* alpha_pre, const float* beta_pre,
    const float* dt_bias, const float* ssm_a, float* q_values, float* k_values,
    float* v_values, float* g_values, float* beta_values, std::uint64_t batch,
    std::uint64_t source_head_count, std::uint64_t head_count, float epsilon) {
  constexpr std::uint64_t kStateSize = 128;
  constexpr unsigned int kWarpSize = 32U;
  const auto token = static_cast<std::uint64_t>(blockIdx.x);
  const auto warp = static_cast<std::uint64_t>(threadIdx.x / kWarpSize);
  const auto lane = static_cast<std::uint64_t>(threadIdx.x % kWarpSize);
  if (token >= batch || warp >= source_head_count) return;
  const auto qk_rows = source_head_count * kStateSize;
  const auto conv_stride = qk_rows * 2U + kStateSize * head_count;
  const auto source_offset = token * conv_stride + warp * kStateSize;
  const auto q_source_offset = source_offset;
  const auto k_source_offset = source_offset + qk_rows;
  const auto output_base = token * head_count * kStateSize;
  const auto repeat_factor = head_count / source_head_count;
  float q_sum = 0.0F;
  float k_sum = 0.0F;
  for (std::uint64_t index = lane; index < kStateSize; index += kWarpSize) {
    const float q = conv_output[q_source_offset + index];
    const float k = conv_output[k_source_offset + index];
    q_sum += q * q;
    k_sum += k * k;
  }
  for (unsigned int offset = kWarpSize / 2U; offset > 0U; offset >>= 1U) {
    q_sum += __shfl_down_sync(0xFFFFFFFFU, q_sum, offset);
    k_sum += __shfl_down_sync(0xFFFFFFFFU, k_sum, offset);
  }
  const float q_scale = 1.0F / fmaxf(sqrtf(__shfl_sync(0xFFFFFFFFU, q_sum, 0)), epsilon);
  const float k_scale = 1.0F / fmaxf(sqrtf(__shfl_sync(0xFFFFFFFFU, k_sum, 0)), epsilon);
  for (std::uint64_t index = lane; index < kStateSize; index += kWarpSize) {
    const float q = conv_output[q_source_offset + index] * q_scale;
    const float k = conv_output[k_source_offset + index] * k_scale;
    for (std::uint64_t repeat = 0; repeat < repeat_factor; ++repeat) {
      const auto target = warp + repeat * source_head_count;
      q_values[output_base + target * kStateSize + index] = q;
      k_values[output_base + target * kStateSize + index] = k;
      const auto v_source = token * conv_stride + qk_rows * 2U + target * kStateSize + index;
      v_values[output_base + target * kStateSize + index] = conv_output[v_source];
    }
  }
  if (lane < repeat_factor) {
    const auto target = warp + lane * source_head_count;
    const auto scalar_index = token * head_count + target;
    const float alpha_input = alpha_pre[scalar_index] + dt_bias[target];
    const float alpha = log1pf(expf(-fabsf(alpha_input))) + fmaxf(alpha_input, 0.0F);
    g_values[scalar_index] = alpha * ssm_a[target];
    beta_values[scalar_index] = 1.0F / (1.0F + expf(-beta_pre[scalar_index]));
  }
}

__global__ void qwen35_prepare_f32_batched_kernel(
    const float* conv_output, const float* alpha_pre, const float* beta_pre,
    const float* dt_bias, const float* ssm_a, float* q_values, float* k_values,
    float* v_values, float* g_values, float* beta_values, std::uint64_t batch,
    std::uint64_t state_size, std::uint64_t source_head_count, std::uint64_t head_count,
    float epsilon) {
  constexpr int kBlockSize = 256;
  const auto linear_block = static_cast<std::uint64_t>(blockIdx.x);
  const auto source_head = linear_block % source_head_count;
  const auto token = linear_block / source_head_count;
  if (token >= batch) {
    return;
  }
  __shared__ float q_partial_sums[kBlockSize];
  __shared__ float k_partial_sums[kBlockSize];
  __shared__ float q_scale;
  __shared__ float k_scale;
  const auto qk_rows = source_head_count * state_size;
  const auto source_offset = token * (qk_rows * 2 + head_count * state_size) + source_head * state_size;
  const auto k_source_offset = source_offset + qk_rows;
  const auto token_head_offset = token * head_count * state_size;
  const auto v_offset = token * (qk_rows * 2 + head_count * state_size) + qk_rows * 2;
  const auto repeat_factor = head_count / source_head_count;
  float q_sum = 0.0F;
  float k_sum = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < state_size; index += blockDim.x) {
    const float q_value = conv_output[source_offset + index];
    const float k_value = conv_output[k_source_offset + index];
    q_sum += q_value * q_value;
    k_sum += k_value * k_value;
  }
  q_partial_sums[threadIdx.x] = q_sum;
  k_partial_sums[threadIdx.x] = k_sum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      q_partial_sums[threadIdx.x] += q_partial_sums[threadIdx.x + stride];
      k_partial_sums[threadIdx.x] += k_partial_sums[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    q_scale = 1.0F / fmaxf(sqrtf(q_partial_sums[0]), epsilon);
    k_scale = 1.0F / fmaxf(sqrtf(k_partial_sums[0]), epsilon);
  }
  __syncthreads();
  for (std::uint64_t index = threadIdx.x; index < state_size; index += blockDim.x) {
    const float q_value = conv_output[source_offset + index] * q_scale;
    const float k_value = conv_output[k_source_offset + index] * k_scale;
    for (std::uint64_t repeat = 0; repeat < repeat_factor; ++repeat) {
      const auto target_head = source_head + repeat * source_head_count;
      const auto target_offset = token_head_offset + target_head * state_size + index;
      q_values[target_offset] = q_value;
      k_values[target_offset] = k_value;
      v_values[target_offset] = conv_output[v_offset + target_head * state_size + index];
    }
  }
  const auto alpha_base = token * head_count;
  for (std::uint64_t repeat = threadIdx.x; repeat < repeat_factor; repeat += blockDim.x) {
    const auto target_head = source_head + repeat * source_head_count;
    const float alpha_input = alpha_pre[alpha_base + target_head] + dt_bias[target_head];
    const float alpha = log1pf(expf(-fabsf(alpha_input))) + fmaxf(alpha_input, 0.0F);
    g_values[alpha_base + target_head] = alpha * ssm_a[target_head];
    beta_values[alpha_base + target_head] = 1.0F / (1.0F + expf(-beta_pre[alpha_base + target_head]));
  }
}

// The production Qwen3.5 hybrid geometry is state_size=128. Each source head
// owns 128 q channels, 128 k channels, and repeat_factor*128 v channels. A
// single 512-thread block computes those convolution channels, normalizes q/k,
// and materializes the prepare outputs without a conv-output round trip.
__global__ void qwen35_conv_prepare_state128_f32_kernel(
    const float* current, const float* weight, float* state, std::uint64_t conv_kernel,
    const float* alpha_pre, const float* beta_pre, const float* dt_bias, const float* ssm_a,
    float* q_values, float* k_values, float* v_values, float* g_values, float* beta_values,
    std::uint64_t source_head_count, std::uint64_t head_count, float epsilon) {
  constexpr std::uint64_t kStateSize = 128;
  constexpr int kBlockSize = 512;
  constexpr std::uint64_t kQkPerSourceHead = kStateSize * 2;
  __shared__ float q_conv[kStateSize];
  __shared__ float k_conv[kStateSize];
  __shared__ float q_partial[kStateSize];
  __shared__ float k_partial[kStateSize];
  __shared__ float q_scale;
  __shared__ float k_scale;

  const auto source_head = static_cast<std::uint64_t>(blockIdx.x);
  if (source_head >= source_head_count) {
    return;
  }

  const auto local = static_cast<std::uint64_t>(threadIdx.x);
  const auto qk_rows = source_head_count * kStateSize;
  const auto q_source_offset = source_head * kStateSize;
  const auto repeat_factor = head_count / source_head_count;
  const auto v_offset = qk_rows * 2;

  std::uint64_t channel = 0;
  std::uint64_t local_index = 0;
  std::uint64_t target_head = 0;
  enum class ChannelKind : unsigned int { kQ, kK, kV };
  ChannelKind kind = ChannelKind::kQ;
  if (local < kStateSize) {
    kind = ChannelKind::kQ;
    local_index = local;
    channel = q_source_offset + local_index;
  } else if (local < kQkPerSourceHead) {
    kind = ChannelKind::kK;
    local_index = local - kStateSize;
    channel = qk_rows + q_source_offset + local_index;
  } else {
    kind = ChannelKind::kV;
    const auto v_local = local - kQkPerSourceHead;
    const auto repeat = v_local / kStateSize;
    local_index = v_local - repeat * kStateSize;
    target_head = source_head + repeat * source_head_count;
    channel = v_offset + target_head * kStateSize + local_index;
  }

  // The production geometry guarantees repeat_factor*128 + 256 == 512. Keep
  // the guard for defensive use if a future caller changes the head contract.
  if (local < static_cast<std::uint64_t>(kBlockSize) &&
      (kind != ChannelKind::kV || local - kQkPerSourceHead < repeat_factor * kStateSize)) {
    const auto state_stride = conv_kernel > 0 ? conv_kernel - 1 : 0;
    const auto state_base = channel * state_stride;
    float sum = 0.0F;
    for (std::uint64_t tap = 0; tap < conv_kernel; ++tap) {
      const auto weight_index = channel * conv_kernel + tap;
      const float value = tap + 1 == conv_kernel ? current[channel] : state[state_base + tap];
      sum += value * weight[weight_index];
    }
    const float conv_value = sum / (1.0F + expf(-sum));
    if (kind == ChannelKind::kQ) {
      q_conv[local_index] = conv_value;
    } else if (kind == ChannelKind::kK) {
      k_conv[local_index] = conv_value;
    } else {
      v_values[target_head * kStateSize + local_index] = conv_value;
    }

    if (conv_kernel > 1) {
      for (std::uint64_t tap = 0; tap + 1 < state_stride; ++tap) {
        state[state_base + tap] = state[state_base + tap + 1];
      }
      state[state_base + state_stride - 1] = current[channel];
    }
  }
  __syncthreads();

  if (local < kStateSize) {
    q_partial[local] = q_conv[local] * q_conv[local];
    k_partial[local] = k_conv[local] * k_conv[local];
  }
  __syncthreads();
  for (unsigned int stride = kStateSize / 2U; stride > 0U; stride >>= 1U) {
    if (local < stride) {
      q_partial[local] += q_partial[local + stride];
    }
    if (local >= kStateSize && local < kStateSize + stride) {
      const auto index = local - kStateSize;
      k_partial[index] += k_partial[index + stride];
    }
    __syncthreads();
  }
  if (local == 0) {
    q_scale = 1.0F / fmaxf(sqrtf(q_partial[0]), epsilon);
  }
  if (local == kStateSize) {
    k_scale = 1.0F / fmaxf(sqrtf(k_partial[0]), epsilon);
  }
  __syncthreads();

  if (local < kStateSize) {
    const auto index = local;
    const float q_value = q_conv[index] * q_scale;
    const float k_value = k_conv[index] * k_scale;
    for (std::uint64_t repeat = 0; repeat < repeat_factor; ++repeat) {
      const auto target = source_head + repeat * source_head_count;
      const auto target_offset = target * kStateSize + index;
      q_values[target_offset] = q_value;
      k_values[target_offset] = k_value;
    }
  }
  if (local < repeat_factor) {
    const auto target = source_head + local * source_head_count;
    const float alpha_input = alpha_pre[target] + dt_bias[target];
    const float alpha = log1pf(expf(-fabsf(alpha_input))) + fmaxf(alpha_input, 0.0F);
    g_values[target] = alpha * ssm_a[target];
    beta_values[target] = 1.0F / (1.0F + expf(-beta_pre[target]));
  }
}

// Batched version of the fused state128 conv/prepare path.  Convolution state
// is recurrent along the token dimension, so each source-head CTA walks its
// tokens in order while independent source heads execute concurrently.  The
// conv output is kept in shared memory only for the current token and is never
// written to or read back from a global intermediate buffer.
__global__ void qwen35_conv_prepare_state128_f32_batched_kernel(
    const float* current, const float* weight, float* state, std::uint64_t conv_kernel,
    const float* alpha_pre, const float* beta_pre, const float* dt_bias, const float* ssm_a,
    float* q_values, float* k_values, float* v_values, float* g_values, float* beta_values,
    std::uint64_t batch, std::uint64_t source_head_count, std::uint64_t head_count,
    float epsilon) {
  constexpr std::uint64_t kStateSize = 128;
  constexpr int kBlockSize = 512;
  constexpr std::uint64_t kQkPerSourceHead = kStateSize * 2;
  __shared__ float q_conv[kStateSize];
  __shared__ float k_conv[kStateSize];
  __shared__ float q_partial[kStateSize];
  __shared__ float k_partial[kStateSize];
  __shared__ float q_scale;
  __shared__ float k_scale;

  const auto source_head = static_cast<std::uint64_t>(blockIdx.x);
  if (source_head >= source_head_count) return;
  const auto local = static_cast<std::uint64_t>(threadIdx.x);
  const auto qk_rows = source_head_count * kStateSize;
  const auto token_stride = qk_rows * 2U + kStateSize * head_count;
  const auto q_source_offset = source_head * kStateSize;
  const auto repeat_factor = head_count / source_head_count;
  const auto v_offset = qk_rows * 2U;

  std::uint64_t channel = 0;
  std::uint64_t local_index = 0;
  std::uint64_t target_head = 0;
  enum class ChannelKind : unsigned int { kQ, kK, kV };
  ChannelKind kind = ChannelKind::kQ;
  if (local < kStateSize) {
    kind = ChannelKind::kQ;
    local_index = local;
    channel = q_source_offset + local_index;
  } else if (local < kQkPerSourceHead) {
    kind = ChannelKind::kK;
    local_index = local - kStateSize;
    channel = qk_rows + q_source_offset + local_index;
  } else {
    kind = ChannelKind::kV;
    const auto v_local = local - kQkPerSourceHead;
    const auto repeat = v_local / kStateSize;
    local_index = v_local - repeat * kStateSize;
    target_head = source_head + repeat * source_head_count;
    channel = v_offset + target_head * kStateSize + local_index;
  }

  const auto state_stride = conv_kernel > 0 ? conv_kernel - 1U : 0U;
  const auto state_base = channel * state_stride;
  const auto valid_channel = local < static_cast<std::uint64_t>(kBlockSize) &&
                             (kind != ChannelKind::kV ||
                              local - kQkPerSourceHead < repeat_factor * kStateSize);

  for (std::uint64_t token = 0; token < batch; ++token) {
    const auto current_base = token * token_stride;
    const auto q_output_base = token * head_count * kStateSize;
    const auto v_output_base = q_output_base;
    if (valid_channel) {
      float sum = 0.0F;
      for (std::uint64_t tap = 0; tap < conv_kernel; ++tap) {
        const auto weight_index = channel * conv_kernel + tap;
        const float value = tap + 1U == conv_kernel
                                ? current[current_base + channel]
                                : state[state_base + tap];
        sum += value * weight[weight_index];
      }
      const float conv_value = sum / (1.0F + expf(-sum));
      if (kind == ChannelKind::kQ) {
        q_conv[local_index] = conv_value;
      } else if (kind == ChannelKind::kK) {
        k_conv[local_index] = conv_value;
      } else {
        v_values[v_output_base + target_head * kStateSize + local_index] = conv_value;
      }
      if (conv_kernel > 1U) {
        for (std::uint64_t tap = 0; tap + 1U < state_stride; ++tap)
          state[state_base + tap] = state[state_base + tap + 1U];
        state[state_base + state_stride - 1U] = current[current_base + channel];
      }
    }
    __syncthreads();

    if (local < kStateSize) {
      q_partial[local] = q_conv[local] * q_conv[local];
      k_partial[local] = k_conv[local] * k_conv[local];
    }
    __syncthreads();
    for (unsigned int stride = kStateSize / 2U; stride > 0U; stride >>= 1U) {
      if (local < stride) q_partial[local] += q_partial[local + stride];
      if (local >= kStateSize && local < kStateSize + stride) {
        const auto index = local - kStateSize;
        k_partial[index] += k_partial[index + stride];
      }
      __syncthreads();
    }
    if (local == 0) q_scale = 1.0F / fmaxf(sqrtf(q_partial[0]), epsilon);
    if (local == kStateSize) k_scale = 1.0F / fmaxf(sqrtf(k_partial[0]), epsilon);
    __syncthreads();

    if (local < kStateSize) {
      const auto index = local;
      const float q_value = q_conv[index] * q_scale;
      const float k_value = k_conv[index] * k_scale;
      for (std::uint64_t repeat = 0; repeat < repeat_factor; ++repeat) {
        const auto target = source_head + repeat * source_head_count;
        q_values[q_output_base + target * kStateSize + index] = q_value;
        k_values[q_output_base + target * kStateSize + index] = k_value;
      }
    }
    if (local < repeat_factor) {
      const auto target = source_head + local * source_head_count;
      const auto scalar_index = token * head_count + target;
      const float alpha_input = alpha_pre[scalar_index] + dt_bias[target];
      const float alpha = log1pf(expf(-fabsf(alpha_input))) + fmaxf(alpha_input, 0.0F);
      g_values[scalar_index] = alpha * ssm_a[target];
      beta_values[scalar_index] = 1.0F / (1.0F + expf(-beta_pre[scalar_index]));
    }
    __syncthreads();
  }
}

__global__ void qwen35_headwise_rms_norm_f32_kernel(const float* input, const float* weight,
                                                    float* output, std::uint64_t state_size,
                                                    std::uint64_t head_count, float epsilon) {
  const auto head = static_cast<std::uint64_t>(blockIdx.x);
  if (head >= head_count) {
    return;
  }

  __shared__ float partial_sums[256];
  __shared__ float inv_rms;
  const auto head_offset = head * state_size;

  float sum = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < state_size; index += blockDim.x) {
    const float value = input[head_offset + index];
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

  if (threadIdx.x == 0) {
    const float mean_square = partial_sums[0] / static_cast<float>(state_size);
    inv_rms = rsqrtf(mean_square + epsilon);
  }
  __syncthreads();

  for (std::uint64_t index = threadIdx.x; index < state_size; index += blockDim.x) {
    output[head_offset + index] = input[head_offset + index] * inv_rms * weight[index];
  }
}

double launch_qwen35_conv_step_f32_kernel(const void* current_device_ptr,
                                          const void* weight_device_ptr, void* state_device_ptr,
                                          void* output_device_ptr, std::uint64_t conv_kernel,
                                          std::uint64_t channel_count) {
  if (current_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 conv current device pointer cannot be null");
  }
  if (weight_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 conv weight device pointer cannot be null");
  }
  if (state_device_ptr == nullptr && conv_kernel > 1) {
    throw std::runtime_error("CUDA qwen35 conv state device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 conv output device pointer cannot be null");
  }

  const auto kBlockSize = choose_qwen35_block_size(channel_count);
  const auto blocks = static_cast<unsigned int>((channel_count + kBlockSize - 1U) / kBlockSize);

  const auto* current = static_cast<const float*>(current_device_ptr);
  const auto* weight = static_cast<const float*>(weight_device_ptr);
  auto* state = static_cast<float*>(state_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);

  EventTimer timer;
  timer.start();
  qwen35_conv_step_f32_kernel<<<blocks, kBlockSize>>>(current, weight, state, output, conv_kernel,
                                                      channel_count);
  check(cudaGetLastError(), "qwen35_conv_step_f32_kernel launch");
  return timer.stop();
}

double launch_qwen35_conv_step_f32_batched_kernel(
    const void* current_device_ptr, const void* weight_device_ptr, void* state_device_ptr,
    void* output_device_ptr, std::uint64_t batch, std::uint64_t conv_kernel,
    std::uint64_t channel_count) {
  if (current_device_ptr == nullptr || weight_device_ptr == nullptr ||
      state_device_ptr == nullptr || output_device_ptr == nullptr || batch == 0 ||
      conv_kernel == 0 || channel_count == 0) {
    throw std::runtime_error("CUDA qwen35 batched conv arguments are invalid");
  }
  // Long prefill makes each channel CTA walk the complete token sequence.
  // Use 64 threads for the production-wide channel geometry to expose enough
  // independent recurrent scans to fill a many-SM GPU; the single-token path
  // keeps its existing width-selected launch configuration.
  const auto block_size = channel_count >= 1024U ? 64 : choose_qwen35_block_size(channel_count);
  const auto blocks = static_cast<unsigned int>((channel_count + block_size - 1U) / block_size);
  EventTimer timer;
  timer.start();
  if (conv_kernel == 4U) {
    qwen35_conv_step_f32_batched_conv4_register_kernel<<<blocks, block_size>>>(
        static_cast<const float*>(current_device_ptr), static_cast<const float*>(weight_device_ptr),
        static_cast<float*>(state_device_ptr), static_cast<float*>(output_device_ptr), batch,
        channel_count);
    check(cudaGetLastError(), "qwen35_conv_step_f32_batched_conv4_register_kernel launch");
  } else {
    qwen35_conv_step_f32_batched_kernel<<<blocks, block_size>>>(
        static_cast<const float*>(current_device_ptr), static_cast<const float*>(weight_device_ptr),
        static_cast<float*>(state_device_ptr), static_cast<float*>(output_device_ptr), batch,
        conv_kernel, channel_count);
    check(cudaGetLastError(), "qwen35_conv_step_f32_batched_kernel launch");
  }
  return timer.stop();
}

double launch_qwen35_gated_delta_net_f32_kernel(
    const void* q_device_ptr, const void* k_device_ptr, const void* v_device_ptr,
    const void* g_device_ptr, const void* beta_device_ptr, void* state_device_ptr,
    void* output_device_ptr, std::uint64_t state_size, std::uint64_t head_count) {
  if (q_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 deltanet q device pointer cannot be null");
  }
  if (k_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 deltanet k device pointer cannot be null");
  }
  if (v_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 deltanet v device pointer cannot be null");
  }
  if (g_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 deltanet g device pointer cannot be null");
  }
  if (beta_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 deltanet beta device pointer cannot be null");
  }
  if (state_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 deltanet state device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 deltanet output device pointer cannot be null");
  }

  const auto use_state128_kernel = state_size == 128;
  const auto kBlockSize = use_state128_kernel ? 512 : choose_qwen35_block_size(state_size);
  const auto blocks = static_cast<unsigned int>(head_count);

  const auto* q = static_cast<const float*>(q_device_ptr);
  const auto* k = static_cast<const float*>(k_device_ptr);
  const auto* v = static_cast<const float*>(v_device_ptr);
  const auto* g = static_cast<const float*>(g_device_ptr);
  const auto* beta = static_cast<const float*>(beta_device_ptr);
  auto* state = static_cast<float*>(state_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);
  EventTimer timer;
  timer.start();
  if (use_state128_kernel) {
    qwen35_gated_delta_net_state128_f32_kernel<<<blocks, kBlockSize>>>(
        q, k, v, g, beta, state, output, head_count);
  } else {
    qwen35_gated_delta_net_f32_kernel<<<blocks, kBlockSize>>>(
        q, k, v, g, beta, state, output, state_size, head_count);
  }
  check(cudaGetLastError(), "qwen35_gated_delta_net_f32_kernel launch");
  return timer.stop();
}

double launch_qwen35_gated_delta_net_state128_headwise_rms_f32_kernel(
    const void* q_device_ptr, const void* k_device_ptr, const void* v_device_ptr,
    const void* g_device_ptr, const void* beta_device_ptr, const void* norm_weight_device_ptr,
    void* state_device_ptr, void* output_device_ptr, std::uint64_t head_count, float epsilon) {
  if (q_device_ptr == nullptr || k_device_ptr == nullptr || v_device_ptr == nullptr ||
      g_device_ptr == nullptr || beta_device_ptr == nullptr || norm_weight_device_ptr == nullptr ||
      state_device_ptr == nullptr || output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 state128 fused deltanet device pointer cannot be null");
  }
  if (head_count == 0 || !std::isfinite(epsilon) || epsilon <= 0.0F) {
    throw std::runtime_error("CUDA qwen35 state128 fused deltanet shape is invalid");
  }

  constexpr int kBlockSize = 512;
  const auto blocks = static_cast<unsigned int>(head_count);
  EventTimer timer;
  timer.start();
  qwen35_gated_delta_net_state128_headwise_rms_f32_kernel<<<blocks, kBlockSize>>>(
      static_cast<const float*>(q_device_ptr), static_cast<const float*>(k_device_ptr),
      static_cast<const float*>(v_device_ptr), static_cast<const float*>(g_device_ptr),
      static_cast<const float*>(beta_device_ptr), static_cast<const float*>(norm_weight_device_ptr),
      static_cast<float*>(state_device_ptr), static_cast<float*>(output_device_ptr), head_count,
      epsilon);
  check(cudaGetLastError(), "qwen35_gated_delta_net_state128_headwise_rms_f32_kernel launch");
  return timer.stop();
}

double launch_qwen35_gated_delta_net_state128_headwise_rms_f32_batched_kernel(
    const void* q_device_ptr, const void* k_device_ptr, const void* v_device_ptr,
    const void* g_device_ptr, const void* beta_device_ptr, const void* norm_weight_device_ptr,
    void* state_device_ptr, void* output_device_ptr, std::uint64_t batch,
    std::uint64_t head_count, float epsilon) {
  if (q_device_ptr == nullptr || k_device_ptr == nullptr || v_device_ptr == nullptr ||
      g_device_ptr == nullptr || beta_device_ptr == nullptr || norm_weight_device_ptr == nullptr ||
      state_device_ptr == nullptr || output_device_ptr == nullptr || batch == 0 ||
      head_count == 0 || !std::isfinite(epsilon) || epsilon <= 0.0F) {
    throw std::runtime_error("CUDA qwen35 batched state128 deltanet arguments are invalid");
  }
  EventTimer timer;
  timer.start();
  qwen35_gated_delta_net_state128_headwise_rms_f32_batched_kernel<<<
      static_cast<unsigned int>(head_count), 512>>>(
      static_cast<const float*>(q_device_ptr), static_cast<const float*>(k_device_ptr),
      static_cast<const float*>(v_device_ptr), static_cast<const float*>(g_device_ptr),
      static_cast<const float*>(beta_device_ptr), static_cast<const float*>(norm_weight_device_ptr),
      static_cast<float*>(state_device_ptr), static_cast<float*>(output_device_ptr), batch,
      head_count, epsilon);
  check(cudaGetLastError(), "qwen35_gated_delta_net_state128_headwise_rms_f32_batched_kernel launch");
  return timer.stop();
}

double launch_qwen35_gated_delta_net_state128_chunk2_f32_batched_kernel(
    const void* q_device_ptr, const void* k_device_ptr, const void* v_device_ptr,
    const void* g_device_ptr, const void* beta_device_ptr, void* state_device_ptr,
    void* output_device_ptr, void* workspace_device_ptr, std::uint64_t batch,
    std::uint64_t head_count) {
  if (q_device_ptr == nullptr || k_device_ptr == nullptr || v_device_ptr == nullptr ||
      g_device_ptr == nullptr || beta_device_ptr == nullptr || state_device_ptr == nullptr ||
      output_device_ptr == nullptr || workspace_device_ptr == nullptr || batch == 0 ||
      head_count == 0) {
    throw std::runtime_error("CUDA qwen35 chunk2 state128 deltanet arguments are invalid");
  }
  const auto chunks = (batch + 1) / 2;
  const dim3 precompute_block(32, 2, 1);
  const dim3 precompute_grid(static_cast<unsigned int>(chunks),
                             static_cast<unsigned int>(head_count), 1);
  const dim3 forward_block(32, 1, 1);
  const dim3 forward_grid(static_cast<unsigned int>(head_count), 1, 16);
  EventTimer timer;
  timer.start();
  qwen35_gated_delta_net_state128_chunk2_precompute_kernel<<<precompute_grid, precompute_block>>>(
      static_cast<const float*>(q_device_ptr), static_cast<const float*>(k_device_ptr),
      static_cast<const float*>(g_device_ptr), static_cast<const float*>(beta_device_ptr),
      static_cast<float*>(workspace_device_ptr), batch, head_count, chunks);
  check(cudaGetLastError(), "qwen35_gated_delta_net_state128_chunk2_precompute_kernel launch");
  if (batch % 2 == 0) {
    qwen35_gated_delta_net_state128_chunk2_kernel<true, 16, 4><<<forward_grid, forward_block>>>(
        static_cast<const float*>(q_device_ptr), static_cast<const float*>(k_device_ptr),
        static_cast<const float*>(v_device_ptr), static_cast<const float*>(workspace_device_ptr),
        static_cast<float*>(state_device_ptr), static_cast<float*>(output_device_ptr), batch,
        head_count, chunks);
  } else {
    qwen35_gated_delta_net_state128_chunk2_kernel<false, 16, 4><<<forward_grid, forward_block>>>(
        static_cast<const float*>(q_device_ptr), static_cast<const float*>(k_device_ptr),
        static_cast<const float*>(v_device_ptr), static_cast<const float*>(workspace_device_ptr),
        static_cast<float*>(state_device_ptr), static_cast<float*>(output_device_ptr), batch,
        head_count, chunks);
  }
  check(cudaGetLastError(), "qwen35_gated_delta_net_state128_chunk2_kernel launch");
  return timer.stop();
}


double launch_qwen35_headwise_rms_norm_f32_batched_kernel(
    const void* input_device_ptr, const void* weight_device_ptr, void* output_device_ptr,
    std::uint64_t batch, std::uint64_t state_size, std::uint64_t head_count, float epsilon) {
  if (input_device_ptr == nullptr || weight_device_ptr == nullptr || output_device_ptr == nullptr ||
      batch == 0 || state_size == 0 || head_count == 0 || !std::isfinite(epsilon) || epsilon <= 0.0F) {
    throw std::runtime_error("CUDA qwen35 batched headwise RMS arguments are invalid");
  }
  EventTimer timer;
  timer.start();
  qwen35_headwise_rms_norm_f32_batched_kernel<<<
      static_cast<unsigned int>(batch * head_count), 128>>>(
      static_cast<const float*>(input_device_ptr), static_cast<const float*>(weight_device_ptr),
      static_cast<float*>(output_device_ptr), batch, state_size, head_count, epsilon);
  check(cudaGetLastError(), "qwen35_headwise_rms_norm_f32_batched_kernel launch");
  return timer.stop();
}

// Token-batched fusion for the hybrid SSM output bridge.  A token CTA first
// computes each head's RMS with the same 128-thread reduction order as the
// standalone kernel, then immediately applies the gate and finds the token
// quantization scale.  This replaces one CTA per token/head plus a second
// full-width activation pass with a single CTA per token.
__global__ void qwen35_headwise_rms_silu_quantize_f32_batched_kernel(
    const float* input, const float* gate, const float* norm_weight,
    std::int8_t* output, float* scales, std::uint64_t batch,
    std::uint64_t state_size, std::uint64_t head_count, float epsilon) {
  constexpr unsigned int kThreads = 128U;
  constexpr unsigned int kMaxHeads = 32U;
  __shared__ float partial[kThreads];
  __shared__ float inv_rms[kMaxHeads];
  const auto token = static_cast<std::uint64_t>(blockIdx.x);
  if (token >= batch || head_count > kMaxHeads) return;
  const auto tid = static_cast<unsigned int>(threadIdx.x);
  const auto width = state_size * head_count;
  const auto token_base = token * width;

  // Preserve the standalone headwise RMS reduction order: one value per
  // thread followed by the same shared-memory tree, repeated per head.
  for (std::uint64_t head = 0; head < head_count; ++head) {
    const auto row = static_cast<std::uint64_t>(tid);
    partial[tid] = row < state_size
                       ? input[token_base + head * state_size + row] *
                             input[token_base + head * state_size + row]
                       : 0.0F;
    __syncthreads();
    for (unsigned int stride = kThreads / 2U; stride > 0U; stride >>= 1U) {
      if (tid < stride) partial[tid] += partial[tid + stride];
      __syncthreads();
    }
    if (tid == 0U)
      inv_rms[head] = rsqrtf(partial[0] / static_cast<float>(state_size) + epsilon);
    __syncthreads();
  }

  float local_max = 0.0F;
  for (std::uint64_t index = tid; index < width; index += kThreads) {
    const auto head = index / state_size;
    const auto row = index - head * state_size;
    const auto normalized = input[token_base + index] * inv_rms[head] * norm_weight[row];
    const auto gate_value = gate[token_base + index];
    const auto value = (gate_value / (1.0F + expf(-gate_value))) * normalized;
    local_max = fmaxf(local_max, fabsf(value));
  }
  partial[tid] = local_max;
  __syncthreads();
  for (unsigned int stride = kThreads / 2U; stride > 0U; stride >>= 1U) {
    if (tid < stride) partial[tid] = fmaxf(partial[tid], partial[tid + stride]);
    __syncthreads();
  }
  const float scale = partial[0] == 0.0F ? 1.0F : partial[0] / 127.0F;
  if (tid == 0U) scales[token] = scale;
  __syncthreads();
  for (std::uint64_t index = tid; index < width; index += kThreads) {
    const auto head = index / state_size;
    const auto row = index - head * state_size;
    const auto normalized = input[token_base + index] * inv_rms[head] * norm_weight[row];
    const auto gate_value = gate[token_base + index];
    const auto value = (gate_value / (1.0F + expf(-gate_value))) * normalized;
    const auto scaled = value / scale;
    const auto rounded = scaled >= 0.0F ? floorf(scaled + 0.5F) : ceilf(scaled - 0.5F);
    output[token_base + index] = static_cast<std::int8_t>(fminf(127.0F, fmaxf(-127.0F, rounded)));
  }
}

double launch_qwen35_headwise_rms_silu_quantize_f32_batched_kernel(
    const void* input_device_ptr, const void* gate_device_ptr,
    const void* norm_weight_device_ptr, void* output_device_ptr,
    void* scales_device_ptr, std::uint64_t batch, std::uint64_t state_size,
    std::uint64_t head_count, float epsilon) {
  if (input_device_ptr == nullptr || gate_device_ptr == nullptr ||
      norm_weight_device_ptr == nullptr || output_device_ptr == nullptr ||
      scales_device_ptr == nullptr || batch == 0 || state_size == 0 ||
      head_count == 0 || head_count > 32 || !std::isfinite(epsilon) || epsilon <= 0.0F) {
    throw std::runtime_error("CUDA qwen35 fused RMS/SiLU arguments are invalid");
  }
  EventTimer timer;
  timer.start();
  qwen35_headwise_rms_silu_quantize_f32_batched_kernel<<<
      static_cast<unsigned int>(batch), 128>>>(
      static_cast<const float*>(input_device_ptr), static_cast<const float*>(gate_device_ptr),
      static_cast<const float*>(norm_weight_device_ptr), static_cast<std::int8_t*>(output_device_ptr),
      static_cast<float*>(scales_device_ptr), batch, state_size, head_count, epsilon);
  check(cudaGetLastError(), "qwen35 fused RMS/SiLU kernel launch");
  return timer.stop();
}

double launch_qwen35_prepare_f32_kernels(
    const void* conv_output_device_ptr, const void* alpha_device_ptr, const void* beta_device_ptr,
    const void* dt_bias_device_ptr, const void* ssm_a_device_ptr, void* q_device_ptr,
    void* k_device_ptr, void* v_device_ptr, void* g_device_ptr, void* beta_output_device_ptr,
    std::uint64_t state_size, std::uint64_t source_head_count, std::uint64_t head_count,
    float epsilon) {
  if (conv_output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 prepare conv output device pointer cannot be null");
  }
  if (alpha_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 prepare alpha device pointer cannot be null");
  }
  if (beta_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 prepare beta device pointer cannot be null");
  }
  if (dt_bias_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 prepare dt_bias device pointer cannot be null");
  }
  if (ssm_a_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 prepare ssm_a device pointer cannot be null");
  }
  if (q_device_ptr == nullptr || k_device_ptr == nullptr || v_device_ptr == nullptr ||
      g_device_ptr == nullptr || beta_output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 prepare output device pointer cannot be null");
  }

  const auto prepare_width = state_size > (head_count / source_head_count)
                                 ? state_size
                                 : (head_count / source_head_count);
  const auto kBlockSize = choose_qwen35_block_size(prepare_width);
  const auto qk_blocks = static_cast<unsigned int>(source_head_count);

  const auto* conv_output = static_cast<const float*>(conv_output_device_ptr);
  const auto* alpha_pre = static_cast<const float*>(alpha_device_ptr);
  const auto* beta_pre = static_cast<const float*>(beta_device_ptr);
  const auto* dt_bias = static_cast<const float*>(dt_bias_device_ptr);
  const auto* ssm_a = static_cast<const float*>(ssm_a_device_ptr);
  auto* q_values = static_cast<float*>(q_device_ptr);
  auto* k_values = static_cast<float*>(k_device_ptr);
  auto* v_values = static_cast<float*>(v_device_ptr);
  auto* g_values = static_cast<float*>(g_device_ptr);
  auto* beta_values = static_cast<float*>(beta_output_device_ptr);

  EventTimer timer;
  timer.start();
  qwen35_prepare_f32_kernel<<<qk_blocks, kBlockSize>>>(
      conv_output, alpha_pre, beta_pre, dt_bias, ssm_a, q_values, k_values, v_values, g_values,
      beta_values, state_size, source_head_count, head_count, epsilon);
  check(cudaGetLastError(), "qwen35_prepare_f32_kernel launch");
  return timer.stop();
}

double launch_qwen35_prepare_f32_batched_kernel(
    const void* conv_output_device_ptr, const void* alpha_device_ptr, const void* beta_device_ptr,
    const void* dt_bias_device_ptr, const void* ssm_a_device_ptr, void* q_device_ptr,
    void* k_device_ptr, void* v_device_ptr, void* g_device_ptr, void* beta_output_device_ptr,
    std::uint64_t batch, std::uint64_t state_size, std::uint64_t source_head_count,
    std::uint64_t head_count, float epsilon) {
  if (conv_output_device_ptr == nullptr || alpha_device_ptr == nullptr || beta_device_ptr == nullptr ||
      dt_bias_device_ptr == nullptr || ssm_a_device_ptr == nullptr || q_device_ptr == nullptr ||
      k_device_ptr == nullptr || v_device_ptr == nullptr || g_device_ptr == nullptr ||
      beta_output_device_ptr == nullptr || batch == 0 || state_size == 0 ||
      source_head_count == 0 || head_count == 0 || head_count % source_head_count != 0 ||
      !std::isfinite(epsilon) || epsilon <= 0.0F) {
    throw std::runtime_error("CUDA qwen35 batched prepare arguments are invalid");
  }
  EventTimer timer;
  timer.start();
  if (state_size == 128 && head_count == source_head_count * 2U && source_head_count <= 16U) {
    qwen35_prepare_state128_f32_batched_token_kernel<<<static_cast<unsigned int>(batch), 512>>>(
        static_cast<const float*>(conv_output_device_ptr), static_cast<const float*>(alpha_device_ptr),
        static_cast<const float*>(beta_device_ptr), static_cast<const float*>(dt_bias_device_ptr),
        static_cast<const float*>(ssm_a_device_ptr), static_cast<float*>(q_device_ptr),
        static_cast<float*>(k_device_ptr), static_cast<float*>(v_device_ptr),
        static_cast<float*>(g_device_ptr), static_cast<float*>(beta_output_device_ptr), batch,
        source_head_count, head_count, epsilon);
    check(cudaGetLastError(), "qwen35_prepare_state128_f32_batched_token_kernel launch");
  } else {
    const auto blocks = static_cast<unsigned int>(batch * source_head_count);
    qwen35_prepare_f32_batched_kernel<<<blocks, 256>>>(
        static_cast<const float*>(conv_output_device_ptr), static_cast<const float*>(alpha_device_ptr),
        static_cast<const float*>(beta_device_ptr), static_cast<const float*>(dt_bias_device_ptr),
        static_cast<const float*>(ssm_a_device_ptr), static_cast<float*>(q_device_ptr),
        static_cast<float*>(k_device_ptr), static_cast<float*>(v_device_ptr),
        static_cast<float*>(g_device_ptr), static_cast<float*>(beta_output_device_ptr), batch,
        state_size, source_head_count, head_count, epsilon);
    check(cudaGetLastError(), "qwen35_prepare_f32_batched_kernel launch");
  }
  return timer.stop();
}

double launch_qwen35_conv_prepare_state128_f32_kernel(
    const void* current_device_ptr, const void* weight_device_ptr, void* state_device_ptr,
    std::uint64_t conv_kernel, const void* alpha_device_ptr, const void* beta_device_ptr,
    const void* dt_bias_device_ptr, const void* ssm_a_device_ptr, void* q_device_ptr,
    void* k_device_ptr, void* v_device_ptr, void* g_device_ptr, void* beta_output_device_ptr,
    std::uint64_t source_head_count, std::uint64_t head_count, float epsilon) {
  if (current_device_ptr == nullptr || weight_device_ptr == nullptr || state_device_ptr == nullptr ||
      alpha_device_ptr == nullptr || beta_device_ptr == nullptr || dt_bias_device_ptr == nullptr ||
      ssm_a_device_ptr == nullptr || q_device_ptr == nullptr || k_device_ptr == nullptr ||
      v_device_ptr == nullptr || g_device_ptr == nullptr || beta_output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 fused conv/prepare device pointer cannot be null");
  }
  if (conv_kernel == 0 || source_head_count == 0 || head_count == 0 ||
      head_count % source_head_count != 0 || head_count / source_head_count != 2 ||
      !std::isfinite(epsilon) || epsilon <= 0.0F) {
    throw std::runtime_error("CUDA qwen35 fused conv/prepare geometry is invalid");
  }

  EventTimer timer;
  timer.start();
  qwen35_conv_prepare_state128_f32_kernel<<<static_cast<unsigned int>(source_head_count), 512>>>(
      static_cast<const float*>(current_device_ptr), static_cast<const float*>(weight_device_ptr),
      static_cast<float*>(state_device_ptr), conv_kernel, static_cast<const float*>(alpha_device_ptr),
      static_cast<const float*>(beta_device_ptr), static_cast<const float*>(dt_bias_device_ptr),
      static_cast<const float*>(ssm_a_device_ptr), static_cast<float*>(q_device_ptr),
      static_cast<float*>(k_device_ptr), static_cast<float*>(v_device_ptr),
      static_cast<float*>(g_device_ptr), static_cast<float*>(beta_output_device_ptr),
      source_head_count, head_count, epsilon);
  check(cudaGetLastError(), "qwen35_conv_prepare_state128_f32_kernel launch");
  return timer.stop();
}

double launch_qwen35_conv_prepare_state128_f32_batched_kernel(
    const void* current_device_ptr, const void* weight_device_ptr, void* state_device_ptr,
    std::uint64_t conv_kernel, const void* alpha_device_ptr, const void* beta_device_ptr,
    const void* dt_bias_device_ptr, const void* ssm_a_device_ptr, void* q_device_ptr,
    void* k_device_ptr, void* v_device_ptr, void* g_device_ptr, void* beta_output_device_ptr,
    std::uint64_t batch, std::uint64_t source_head_count, std::uint64_t head_count,
    float epsilon) {
  if (current_device_ptr == nullptr || weight_device_ptr == nullptr || state_device_ptr == nullptr ||
      alpha_device_ptr == nullptr || beta_device_ptr == nullptr || dt_bias_device_ptr == nullptr ||
      ssm_a_device_ptr == nullptr || q_device_ptr == nullptr || k_device_ptr == nullptr ||
      v_device_ptr == nullptr || g_device_ptr == nullptr || beta_output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 batched fused conv/prepare device pointer cannot be null");
  }
  if (batch == 0 || conv_kernel == 0 || source_head_count == 0 || head_count == 0 ||
      head_count % source_head_count != 0 || head_count / source_head_count != 2 ||
      !std::isfinite(epsilon) || epsilon <= 0.0F) {
    throw std::runtime_error("CUDA qwen35 batched fused conv/prepare geometry is invalid");
  }
  EventTimer timer;
  timer.start();
  qwen35_conv_prepare_state128_f32_batched_kernel<<<
      static_cast<unsigned int>(source_head_count), 512>>>(
      static_cast<const float*>(current_device_ptr), static_cast<const float*>(weight_device_ptr),
      static_cast<float*>(state_device_ptr), conv_kernel, static_cast<const float*>(alpha_device_ptr),
      static_cast<const float*>(beta_device_ptr), static_cast<const float*>(dt_bias_device_ptr),
      static_cast<const float*>(ssm_a_device_ptr), static_cast<float*>(q_device_ptr),
      static_cast<float*>(k_device_ptr), static_cast<float*>(v_device_ptr),
      static_cast<float*>(g_device_ptr), static_cast<float*>(beta_output_device_ptr), batch,
      source_head_count, head_count, epsilon);
  check(cudaGetLastError(), "qwen35_conv_prepare_state128_f32_batched_kernel launch");
  return timer.stop();
}

double launch_qwen35_headwise_rms_norm_f32_kernel(const void* input_device_ptr,
                                                  const void* weight_device_ptr,
                                                  void* output_device_ptr,
                                                  std::uint64_t state_size,
                                                  std::uint64_t head_count, float epsilon) {
  if (input_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 headwise RMS input device pointer cannot be null");
  }
  if (weight_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 headwise RMS weight device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA qwen35 headwise RMS output device pointer cannot be null");
  }

  const auto kBlockSize = choose_qwen35_block_size(state_size);
  const auto blocks = static_cast<unsigned int>(head_count);

  const auto* input = static_cast<const float*>(input_device_ptr);
  const auto* weight = static_cast<const float*>(weight_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);

  EventTimer timer;
  timer.start();
  qwen35_headwise_rms_norm_f32_kernel<<<blocks, kBlockSize>>>(
      input, weight, output, state_size, head_count, epsilon);
  check(cudaGetLastError(), "qwen35_headwise_rms_norm_f32_kernel launch");
  return timer.stop();
}

}  // namespace

CudaQwen35ConvStepIntoResult qwen35_conv_step_f32_device_into(
    const DeviceBuffer& current, const DeviceBuffer& weight, DeviceBuffer& state,
    DeviceBuffer& output, std::uint64_t conv_kernel, std::uint64_t channel_count) {
  if (current.device_index() < 0) {
    throw std::runtime_error("CUDA qwen35 conv current buffer has no device");
  }
  if (weight.device_index() < 0) {
    throw std::runtime_error("CUDA qwen35 conv weight buffer has no device");
  }
  if (state.device_index() < 0) {
    throw std::runtime_error("CUDA qwen35 conv state buffer has no device");
  }
  if (output.device_index() < 0) {
    throw std::runtime_error("CUDA qwen35 conv output buffer has no device");
  }
  if (current.device_index() != weight.device_index() ||
      current.device_index() != state.device_index() ||
      current.device_index() != output.device_index()) {
    throw std::runtime_error("CUDA qwen35 conv buffers must be on the same device");
  }
  if (conv_kernel == 0) {
    throw std::runtime_error("CUDA qwen35 conv kernel size must be greater than zero");
  }
  if (channel_count == 0) {
    throw std::runtime_error("CUDA qwen35 conv channel count must be greater than zero");
  }

  (void)checked_to_size(channel_count, "CUDA qwen35 conv channel count");
  const auto current_bytes = bytes_for_f32_count(channel_count, "CUDA qwen35 conv current");
  const auto weight_bytes =
      bytes_for_f32_count(conv_kernel * channel_count, "CUDA qwen35 conv weight");
  const auto state_count = conv_kernel > 0 ? (conv_kernel - 1) * channel_count : 0;
  const auto state_bytes = bytes_for_f32_count(state_count, "CUDA qwen35 conv state");
  const auto output_bytes = bytes_for_f32_count(channel_count, "CUDA qwen35 conv output");

  if (current.size_bytes() < current_bytes) {
    throw std::runtime_error("CUDA qwen35 conv current buffer is smaller than channel_count*sizeof(float)");
  }
  if (weight.size_bytes() < weight_bytes) {
    throw std::runtime_error("CUDA qwen35 conv weight buffer is smaller than conv_kernel*channel_count*sizeof(float)");
  }
  if (state.size_bytes() < state_bytes) {
    throw std::runtime_error("CUDA qwen35 conv state buffer is smaller than (conv_kernel-1)*channel_count*sizeof(float)");
  }
  if (output.size_bytes() < output_bytes) {
    throw std::runtime_error("CUDA qwen35 conv output buffer is smaller than channel_count*sizeof(float)");
  }

  CudaQwen35ConvStepIntoResult result;
  result.device_index = current.device_index();
  result.conv_kernel = conv_kernel;
  result.channel_count = channel_count;
  result.current_bytes = current_bytes;
  result.weight_bytes = weight_bytes;
  result.state_bytes = state_bytes;
  result.output_bytes = output_bytes;

  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_qwen35_conv_step_f32_kernel(
      current.data(), weight.data(), state.data(), output.data(), conv_kernel, channel_count);
  return result;
}

CudaQwen35ConvStepResult qwen35_conv_step_f32_device(const DeviceBuffer& current,
                                                     const DeviceBuffer& weight,
                                                     DeviceBuffer& state,
                                                     std::uint64_t conv_kernel,
                                                     std::uint64_t channel_count) {
  if (current.device_index() < 0) {
    throw std::runtime_error("CUDA qwen35 conv current buffer has no device");
  }
  const auto output_bytes =
      bytes_for_f32_count(channel_count, "CUDA qwen35 conv output allocation");

  CudaQwen35ConvStepResult result;
  result.output = std::make_unique<DeviceBuffer>(output_bytes, current.device_index());
  const auto into = qwen35_conv_step_f32_device_into(current, weight, state, *result.output,
                                                     conv_kernel, channel_count);
  result.device_index = into.device_index;
  result.conv_kernel = into.conv_kernel;
  result.channel_count = into.channel_count;
  result.current_bytes = into.current_bytes;
  result.weight_bytes = into.weight_bytes;
  result.state_bytes = into.state_bytes;
  result.output_bytes = into.output_bytes;
  result.kernel_elapsed_ms = into.kernel_elapsed_ms;
  return result;
}

CudaQwen35ConvStepIntoResult qwen35_conv_step_f32_batched_device_into(
    const DeviceBuffer& current, const DeviceBuffer& weight, DeviceBuffer& state,
    DeviceBuffer& output, std::uint64_t batch, std::uint64_t conv_kernel,
    std::uint64_t channel_count) {
  const DeviceBuffer* buffers[] = {&current, &weight, &state, &output};
  for (const auto* buffer : buffers) {
    if (buffer->device_index() < 0) {
      throw std::runtime_error("CUDA qwen35 batched conv buffer has no device");
    }
  }
  for (const auto* buffer : buffers) {
    if (buffer->device_index() != current.device_index()) {
      throw std::runtime_error("CUDA qwen35 batched conv buffers must share a device");
    }
  }
  if (batch == 0 || conv_kernel == 0 || channel_count == 0) {
    throw std::runtime_error("CUDA qwen35 batched conv dimensions must be non-zero");
  }
  const auto current_bytes = bytes_for_f32_count(batch * channel_count,
                                                 "CUDA qwen35 batched conv current");
  const auto weight_bytes = bytes_for_f32_count(conv_kernel * channel_count,
                                                "CUDA qwen35 batched conv weight");
  const auto state_bytes = bytes_for_f32_count((conv_kernel - 1) * channel_count,
                                               "CUDA qwen35 batched conv state");
  const auto output_bytes = current_bytes;
  if (current.size_bytes() < current_bytes || weight.size_bytes() < weight_bytes ||
      state.size_bytes() < state_bytes || output.size_bytes() < output_bytes) {
    throw std::runtime_error("CUDA qwen35 batched conv workspace is too small");
  }
  CudaQwen35ConvStepIntoResult result;
  result.device_index = current.device_index();
  result.conv_kernel = conv_kernel;
  result.channel_count = channel_count;
  result.current_bytes = current_bytes;
  result.weight_bytes = weight_bytes;
  result.state_bytes = state_bytes;
  result.output_bytes = output_bytes;
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_qwen35_conv_step_f32_batched_kernel(
      current.data(), weight.data(), state.data(), output.data(), batch, conv_kernel,
      channel_count);
  return result;
}

CudaQwen35GatedDeltaNetIntoResult qwen35_gated_delta_net_f32_device_into(
    const DeviceBuffer& q_values, const DeviceBuffer& k_values, const DeviceBuffer& v_values,
    const DeviceBuffer& g_values, const DeviceBuffer& beta_values, DeviceBuffer& state,
    DeviceBuffer& output, std::uint64_t state_size, std::uint64_t head_count) {
  if (q_values.device_index() < 0) {
    throw std::runtime_error("CUDA qwen35 deltanet q buffer has no device");
  }
  if (k_values.device_index() < 0) {
    throw std::runtime_error("CUDA qwen35 deltanet k buffer has no device");
  }
  if (v_values.device_index() < 0) {
    throw std::runtime_error("CUDA qwen35 deltanet v buffer has no device");
  }
  if (g_values.device_index() < 0) {
    throw std::runtime_error("CUDA qwen35 deltanet g buffer has no device");
  }
  if (beta_values.device_index() < 0) {
    throw std::runtime_error("CUDA qwen35 deltanet beta buffer has no device");
  }
  if (state.device_index() < 0) {
    throw std::runtime_error("CUDA qwen35 deltanet state buffer has no device");
  }
  if (output.device_index() < 0) {
    throw std::runtime_error("CUDA qwen35 deltanet output buffer has no device");
  }
  if (q_values.device_index() != k_values.device_index() ||
      q_values.device_index() != v_values.device_index() ||
      q_values.device_index() != g_values.device_index() ||
      q_values.device_index() != beta_values.device_index() ||
      q_values.device_index() != state.device_index() ||
      q_values.device_index() != output.device_index()) {
    throw std::runtime_error("CUDA qwen35 deltanet buffers must be on the same device");
  }
  if (state_size == 0) {
    throw std::runtime_error("CUDA qwen35 deltanet state_size must be greater than zero");
  }
  if (head_count == 0) {
    throw std::runtime_error("CUDA qwen35 deltanet head_count must be greater than zero");
  }

  const auto total_value_count = state_size * head_count;
  const auto q_bytes = bytes_for_f32_count(total_value_count, "CUDA qwen35 deltanet q");
  const auto k_bytes = bytes_for_f32_count(total_value_count, "CUDA qwen35 deltanet k");
  const auto v_bytes = bytes_for_f32_count(total_value_count, "CUDA qwen35 deltanet v");
  const auto g_bytes = bytes_for_f32_count(head_count, "CUDA qwen35 deltanet g");
  const auto beta_bytes = bytes_for_f32_count(head_count, "CUDA qwen35 deltanet beta");
  const auto state_bytes =
      bytes_for_f32_count(state_size * state_size * head_count, "CUDA qwen35 deltanet state");
  const auto output_bytes =
      bytes_for_f32_count(total_value_count, "CUDA qwen35 deltanet output");

  if (q_values.size_bytes() < q_bytes) {
    throw std::runtime_error("CUDA qwen35 deltanet q buffer is smaller than state_size*head_count*sizeof(float)");
  }
  if (k_values.size_bytes() < k_bytes) {
    throw std::runtime_error("CUDA qwen35 deltanet k buffer is smaller than state_size*head_count*sizeof(float)");
  }
  if (v_values.size_bytes() < v_bytes) {
    throw std::runtime_error("CUDA qwen35 deltanet v buffer is smaller than state_size*head_count*sizeof(float)");
  }
  if (g_values.size_bytes() < g_bytes) {
    throw std::runtime_error("CUDA qwen35 deltanet g buffer is smaller than head_count*sizeof(float)");
  }
  if (beta_values.size_bytes() < beta_bytes) {
    throw std::runtime_error("CUDA qwen35 deltanet beta buffer is smaller than head_count*sizeof(float)");
  }
  if (state.size_bytes() < state_bytes) {
    throw std::runtime_error("CUDA qwen35 deltanet state buffer is smaller than state_size*state_size*head_count*sizeof(float)");
  }
  if (output.size_bytes() < output_bytes) {
    throw std::runtime_error("CUDA qwen35 deltanet output buffer is smaller than state_size*head_count*sizeof(float)");
  }

  CudaQwen35GatedDeltaNetIntoResult result;
  result.device_index = q_values.device_index();
  result.state_size = state_size;
  result.head_count = head_count;
  result.q_bytes = q_bytes;
  result.k_bytes = k_bytes;
  result.v_bytes = v_bytes;
  result.g_bytes = g_bytes;
  result.beta_bytes = beta_bytes;
  result.state_bytes = state_bytes;
  result.output_bytes = output_bytes;

  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_qwen35_gated_delta_net_f32_kernel(
      q_values.data(), k_values.data(), v_values.data(), g_values.data(), beta_values.data(),
      state.data(), output.data(), state_size, head_count);
  return result;
}

CudaQwen35GatedDeltaNetIntoResult
qwen35_gated_delta_net_state128_headwise_rms_f32_device_into(
    const DeviceBuffer& q_values, const DeviceBuffer& k_values, const DeviceBuffer& v_values,
    const DeviceBuffer& g_values, const DeviceBuffer& beta_values, const DeviceBuffer& norm_weight,
    DeviceBuffer& state, DeviceBuffer& output, std::uint64_t head_count, float epsilon) {
  if (q_values.device_index() < 0 || k_values.device_index() < 0 ||
      v_values.device_index() < 0 || g_values.device_index() < 0 ||
      beta_values.device_index() < 0 || norm_weight.device_index() < 0 ||
      state.device_index() < 0 || output.device_index() < 0) {
    throw std::runtime_error("CUDA qwen35 state128 fused deltanet buffers must have device residency");
  }
  const auto device_index = q_values.device_index();
  if (device_index != k_values.device_index() || device_index != v_values.device_index() ||
      device_index != g_values.device_index() || device_index != beta_values.device_index() ||
      device_index != norm_weight.device_index() || device_index != state.device_index() ||
      device_index != output.device_index()) {
    throw std::runtime_error("CUDA qwen35 state128 fused deltanet buffers must share a device");
  }
  if (head_count == 0 || !std::isfinite(epsilon) || epsilon <= 0.0F) {
    throw std::runtime_error("CUDA qwen35 state128 fused deltanet arguments are invalid");
  }

  constexpr std::uint64_t kStateSize = 128;
  const auto total_value_count = kStateSize * head_count;
  const auto q_bytes = bytes_for_f32_count(total_value_count, "CUDA qwen35 state128 fused q");
  const auto k_bytes = bytes_for_f32_count(total_value_count, "CUDA qwen35 state128 fused k");
  const auto v_bytes = bytes_for_f32_count(total_value_count, "CUDA qwen35 state128 fused v");
  const auto g_bytes = bytes_for_f32_count(head_count, "CUDA qwen35 state128 fused g");
  const auto beta_bytes = bytes_for_f32_count(head_count, "CUDA qwen35 state128 fused beta");
  const auto norm_bytes = bytes_for_f32_count(kStateSize, "CUDA qwen35 state128 fused norm");
  const auto state_bytes = bytes_for_f32_count(
      kStateSize * kStateSize * head_count, "CUDA qwen35 state128 fused state");
  const auto output_bytes = bytes_for_f32_count(
      total_value_count, "CUDA qwen35 state128 fused output");
  if (q_values.size_bytes() < q_bytes || k_values.size_bytes() < k_bytes ||
      v_values.size_bytes() < v_bytes || g_values.size_bytes() < g_bytes ||
      beta_values.size_bytes() < beta_bytes || norm_weight.size_bytes() < norm_bytes ||
      state.size_bytes() < state_bytes || output.size_bytes() < output_bytes) {
    throw std::runtime_error("CUDA qwen35 state128 fused deltanet workspace is too small");
  }

  CudaQwen35GatedDeltaNetIntoResult result;
  result.device_index = device_index;
  result.state_size = kStateSize;
  result.head_count = head_count;
  result.q_bytes = q_bytes;
  result.k_bytes = k_bytes;
  result.v_bytes = v_bytes;
  result.g_bytes = g_bytes;
  result.beta_bytes = beta_bytes;
  result.state_bytes = state_bytes;
  result.output_bytes = output_bytes;
  DeviceGuard guard(device_index);
  result.kernel_elapsed_ms = launch_qwen35_gated_delta_net_state128_headwise_rms_f32_kernel(
      q_values.data(), k_values.data(), v_values.data(), g_values.data(), beta_values.data(),
      norm_weight.data(), state.data(), output.data(), head_count, epsilon);
  return result;
}

CudaQwen35BatchedResult qwen35_gated_delta_net_state128_headwise_rms_f32_batched_device_into(
    const DeviceBuffer& q_values, const DeviceBuffer& k_values, const DeviceBuffer& v_values,
    const DeviceBuffer& g_values, const DeviceBuffer& beta_values, const DeviceBuffer& norm_weight,
    DeviceBuffer& state, DeviceBuffer& output, std::uint64_t batch,
    std::uint64_t head_count, float epsilon) {
  const DeviceBuffer* buffers[] = {&q_values, &k_values, &v_values, &g_values, &beta_values,
                                   &norm_weight, &state, &output};
  for (const auto* buffer : buffers) {
    if (buffer->device_index() < 0 || buffer->device_index() != q_values.device_index()) {
      throw std::runtime_error("CUDA qwen35 batched deltanet buffers must share a device");
    }
  }
  if (batch == 0 || head_count == 0 || !std::isfinite(epsilon) || epsilon <= 0.0F) {
    throw std::runtime_error("CUDA qwen35 batched deltanet dimensions are invalid");
  }
  constexpr std::uint64_t state_size = 128;
  const auto values = batch * head_count * state_size;
  const auto q_bytes = bytes_for_f32_count(values, "CUDA qwen35 batched deltanet q");
  const auto g_bytes = bytes_for_f32_count(batch * head_count, "CUDA qwen35 batched deltanet g");
  const auto state_bytes = bytes_for_f32_count(head_count * state_size * state_size,
                                               "CUDA qwen35 batched deltanet state");
  if (q_values.size_bytes() < q_bytes || k_values.size_bytes() < q_bytes ||
      v_values.size_bytes() < q_bytes || output.size_bytes() < q_bytes ||
      g_values.size_bytes() < g_bytes || beta_values.size_bytes() < g_bytes ||
      norm_weight.size_bytes() < bytes_for_f32_count(state_size, "CUDA qwen35 batched norm") ||
      state.size_bytes() < state_bytes) {
    throw std::runtime_error("CUDA qwen35 batched deltanet workspace is too small");
  }
  CudaQwen35BatchedResult result;
  result.device_index = q_values.device_index();
  result.batch = batch;
  result.state_size = state_size;
  result.head_count = head_count;
  result.input_bytes = q_bytes * 3 + g_bytes * 2;
  result.output_bytes = q_bytes;
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_qwen35_gated_delta_net_state128_headwise_rms_f32_batched_kernel(
      q_values.data(), k_values.data(), v_values.data(), g_values.data(), beta_values.data(),
      norm_weight.data(), state.data(), output.data(), batch, head_count, epsilon);
  return result;
}

CudaQwen35BatchedResult qwen35_gated_delta_net_state128_chunk2_f32_batched_device_into(
    const DeviceBuffer& q_values, const DeviceBuffer& k_values, const DeviceBuffer& v_values,
    const DeviceBuffer& g_values, const DeviceBuffer& beta_values, DeviceBuffer& state,
    DeviceBuffer& output, DeviceBuffer& workspace, std::uint64_t batch,
    std::uint64_t head_count) {
  const DeviceBuffer* buffers[] = {&q_values, &k_values, &v_values, &g_values, &beta_values,
                                   &state, &output, &workspace};
  for (const auto* buffer : buffers) {
    if (buffer->device_index() < 0 || buffer->device_index() != q_values.device_index()) {
      throw std::runtime_error("CUDA qwen35 chunk2 deltanet buffers must share a device");
    }
  }
  if (batch == 0 || head_count == 0) {
    throw std::runtime_error("CUDA qwen35 chunk2 deltanet dimensions are invalid");
  }
  constexpr std::uint64_t state_size = 128;
  const auto values = batch * head_count * state_size;
  const auto q_bytes = bytes_for_f32_count(values, "CUDA qwen35 chunk2 deltanet q");
  const auto scalar_bytes = bytes_for_f32_count(batch * head_count,
                                                 "CUDA qwen35 chunk2 deltanet scalars");
  const auto state_bytes = bytes_for_f32_count(head_count * state_size * state_size,
                                                "CUDA qwen35 chunk2 deltanet state");
  const auto chunks = (batch + 1) / 2;
  const auto workspace_bytes = bytes_for_f32_count(head_count * chunks * 6,
                                                    "CUDA qwen35 chunk2 deltanet workspace");
  if (q_values.size_bytes() < q_bytes || k_values.size_bytes() < q_bytes ||
      v_values.size_bytes() < q_bytes || output.size_bytes() < q_bytes ||
      g_values.size_bytes() < scalar_bytes || beta_values.size_bytes() < scalar_bytes ||
      state.size_bytes() < state_bytes || workspace.size_bytes() < workspace_bytes) {
    throw std::runtime_error("CUDA qwen35 chunk2 deltanet workspace is too small");
  }
  CudaQwen35BatchedResult result;
  result.device_index = q_values.device_index();
  result.batch = batch;
  result.state_size = state_size;
  result.head_count = head_count;
  result.input_bytes = q_bytes * 3 + scalar_bytes * 2;
  result.output_bytes = q_bytes;
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_qwen35_gated_delta_net_state128_chunk2_f32_batched_kernel(
      q_values.data(), k_values.data(), v_values.data(), g_values.data(), beta_values.data(),
      state.data(), output.data(), workspace.data(), batch, head_count);
  return result;
}


CudaQwen35BatchedResult qwen35_headwise_rms_norm_f32_batched_device_into(
    const DeviceBuffer& input, const DeviceBuffer& weight, DeviceBuffer& output,
    std::uint64_t batch, std::uint64_t state_size, std::uint64_t head_count, float epsilon) {
  const DeviceBuffer* buffers[] = {&input, &weight, &output};
  for (const auto* buffer : buffers) {
    if (buffer->device_index() < 0 || buffer->device_index() != input.device_index()) {
      throw std::runtime_error("CUDA qwen35 batched headwise RMS buffers must share a device");
    }
  }
  if (batch == 0 || state_size == 0 || head_count == 0 || !std::isfinite(epsilon) ||
      epsilon <= 0.0F) {
    throw std::runtime_error("CUDA qwen35 batched headwise RMS dimensions are invalid");
  }
  const auto values = batch * head_count * state_size;
  const auto bytes = bytes_for_f32_count(values, "CUDA qwen35 batched headwise RMS values");
  if (input.size_bytes() < bytes || output.size_bytes() < bytes ||
      weight.size_bytes() < bytes_for_f32_count(state_size, "CUDA qwen35 batched RMS weight")) {
    throw std::runtime_error("CUDA qwen35 batched headwise RMS workspace is too small");
  }
  CudaQwen35BatchedResult result;
  result.device_index = input.device_index();
  result.batch = batch;
  result.state_size = state_size;
  result.head_count = head_count;
  result.input_bytes = bytes;
  result.output_bytes = bytes;
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_qwen35_headwise_rms_norm_f32_batched_kernel(
      input.data(), weight.data(), output.data(), batch, state_size, head_count, epsilon);
  return result;
}

CudaQwen35BatchedResult qwen35_headwise_rms_silu_quantize_f32_batched_device_into(
    const DeviceBuffer& input, const DeviceBuffer& gate, const DeviceBuffer& norm_weight,
    DeviceBuffer& output, DeviceBuffer& scales, std::uint64_t batch,
    std::uint64_t state_size, std::uint64_t head_count, float epsilon) {
  const DeviceBuffer* buffers[] = {&input, &gate, &norm_weight, &output, &scales};
  for (const auto* buffer : buffers) {
    if (buffer->device_index() < 0 || buffer->device_index() != input.device_index()) {
      throw std::runtime_error("CUDA qwen35 fused RMS/SiLU buffers must share a device");
    }
  }
  if (batch == 0 || state_size == 0 || head_count == 0 || head_count > 32 ||
      !std::isfinite(epsilon) || epsilon <= 0.0F) {
    throw std::runtime_error("CUDA qwen35 fused RMS/SiLU dimensions are invalid");
  }
  const auto values = batch * head_count * state_size;
  const auto input_bytes = bytes_for_f32_count(values, "CUDA qwen35 fused RMS/SiLU input");
  const auto output_bytes = bytes_for_i8_count(values, "CUDA qwen35 fused RMS/SiLU output");
  const auto weight_bytes = bytes_for_f32_count(state_size, "CUDA qwen35 fused RMS/SiLU weight");
  const auto scale_bytes = bytes_for_f32_count(batch, "CUDA qwen35 fused RMS/SiLU scales");
  if (input.size_bytes() < input_bytes || gate.size_bytes() < input_bytes ||
      norm_weight.size_bytes() < weight_bytes || output.size_bytes() < output_bytes ||
      scales.size_bytes() < scale_bytes) {
    throw std::runtime_error("CUDA qwen35 fused RMS/SiLU workspace is too small");
  }
  CudaQwen35BatchedResult result;
  result.device_index = input.device_index();
  result.batch = batch;
  result.state_size = state_size;
  result.head_count = head_count;
  result.input_bytes = input_bytes * 2 + weight_bytes;
  result.output_bytes = output_bytes + scale_bytes;
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_qwen35_headwise_rms_silu_quantize_f32_batched_kernel(
      input.data(), gate.data(), norm_weight.data(), output.data(), scales.data(), batch,
      state_size, head_count, epsilon);
  return result;
}

CudaQwen35GatedDeltaNetResult qwen35_gated_delta_net_f32_device(
    const DeviceBuffer& q_values, const DeviceBuffer& k_values, const DeviceBuffer& v_values,
    const DeviceBuffer& g_values, const DeviceBuffer& beta_values, DeviceBuffer& state,
    std::uint64_t state_size, std::uint64_t head_count) {
  if (q_values.device_index() < 0) {
    throw std::runtime_error("CUDA qwen35 deltanet q buffer has no device");
  }
  const auto output_bytes = bytes_for_f32_count(state_size * head_count,
                                                "CUDA qwen35 deltanet output allocation");

  CudaQwen35GatedDeltaNetResult result;
  result.output = std::make_unique<DeviceBuffer>(output_bytes, q_values.device_index());
  const auto into = qwen35_gated_delta_net_f32_device_into(
      q_values, k_values, v_values, g_values, beta_values, state, *result.output, state_size,
      head_count);
  result.device_index = into.device_index;
  result.state_size = into.state_size;
  result.head_count = into.head_count;
  result.q_bytes = into.q_bytes;
  result.k_bytes = into.k_bytes;
  result.v_bytes = into.v_bytes;
  result.g_bytes = into.g_bytes;
  result.beta_bytes = into.beta_bytes;
  result.state_bytes = into.state_bytes;
  result.output_bytes = into.output_bytes;
  result.kernel_elapsed_ms = into.kernel_elapsed_ms;
  return result;
}

CudaQwen35PrepareIntoResult qwen35_prepare_f32_device_into(
    const DeviceBuffer& conv_output, const DeviceBuffer& alpha_pre, const DeviceBuffer& beta_pre,
    const DeviceBuffer& dt_bias, const DeviceBuffer& ssm_a, DeviceBuffer& q_values,
    DeviceBuffer& k_values, DeviceBuffer& v_values, DeviceBuffer& g_values,
    DeviceBuffer& beta_values, std::uint64_t state_size, std::uint64_t source_head_count,
    std::uint64_t head_count, float epsilon) {
  if (conv_output.device_index() < 0 || alpha_pre.device_index() < 0 || beta_pre.device_index() < 0 ||
      dt_bias.device_index() < 0 || ssm_a.device_index() < 0 || q_values.device_index() < 0 ||
      k_values.device_index() < 0 || v_values.device_index() < 0 || g_values.device_index() < 0 ||
      beta_values.device_index() < 0) {
    throw std::runtime_error("CUDA qwen35 prepare buffers must have device residency");
  }
  if (conv_output.device_index() != alpha_pre.device_index() ||
      conv_output.device_index() != beta_pre.device_index() ||
      conv_output.device_index() != dt_bias.device_index() ||
      conv_output.device_index() != ssm_a.device_index() ||
      conv_output.device_index() != q_values.device_index() ||
      conv_output.device_index() != k_values.device_index() ||
      conv_output.device_index() != v_values.device_index() ||
      conv_output.device_index() != g_values.device_index() ||
      conv_output.device_index() != beta_values.device_index()) {
    throw std::runtime_error("CUDA qwen35 prepare buffers must be on the same device");
  }
  if (state_size == 0) {
    throw std::runtime_error("CUDA qwen35 prepare state_size must be greater than zero");
  }
  if (source_head_count == 0 || head_count == 0) {
    throw std::runtime_error("CUDA qwen35 prepare head counts must be greater than zero");
  }
  if (head_count % source_head_count != 0) {
    throw std::runtime_error("CUDA qwen35 prepare head geometry must be repeatable");
  }
  if (epsilon <= 0.0F) {
    throw std::runtime_error("CUDA qwen35 prepare epsilon must be greater than zero");
  }

  const auto total_value_count = state_size * head_count;
  const auto qk_rows = state_size * source_head_count;
  const auto conv_channel_count = qk_rows * 2 + total_value_count;
  const auto conv_output_bytes =
      bytes_for_f32_count(conv_channel_count, "CUDA qwen35 prepare conv output");
  const auto alpha_bytes = bytes_for_f32_count(head_count, "CUDA qwen35 prepare alpha");
  const auto beta_bytes = bytes_for_f32_count(head_count, "CUDA qwen35 prepare beta");
  const auto dt_bias_bytes = bytes_for_f32_count(head_count, "CUDA qwen35 prepare dt_bias");
  const auto ssm_a_bytes = bytes_for_f32_count(head_count, "CUDA qwen35 prepare ssm_a");
  const auto q_bytes = bytes_for_f32_count(total_value_count, "CUDA qwen35 prepare q");
  const auto k_bytes = bytes_for_f32_count(total_value_count, "CUDA qwen35 prepare k");
  const auto v_bytes = bytes_for_f32_count(total_value_count, "CUDA qwen35 prepare v");
  const auto g_bytes = bytes_for_f32_count(head_count, "CUDA qwen35 prepare g");
  const auto beta_output_bytes =
      bytes_for_f32_count(head_count, "CUDA qwen35 prepare beta output");

  if (conv_output.size_bytes() < conv_output_bytes) {
    throw std::runtime_error(
        "CUDA qwen35 prepare conv_output buffer is smaller than conv_channel_count*sizeof(float)");
  }
  if (alpha_pre.size_bytes() < alpha_bytes || beta_pre.size_bytes() < beta_bytes ||
      dt_bias.size_bytes() < dt_bias_bytes || ssm_a.size_bytes() < ssm_a_bytes) {
    throw std::runtime_error("CUDA qwen35 prepare scalar buffer is too small");
  }
  if (q_values.size_bytes() < q_bytes || k_values.size_bytes() < k_bytes ||
      v_values.size_bytes() < v_bytes) {
    throw std::runtime_error("CUDA qwen35 prepare q/k/v buffer is too small");
  }
  if (g_values.size_bytes() < g_bytes || beta_values.size_bytes() < beta_output_bytes) {
    throw std::runtime_error("CUDA qwen35 prepare g/beta buffer is too small");
  }

  CudaQwen35PrepareIntoResult result;
  result.device_index = conv_output.device_index();
  result.state_size = state_size;
  result.source_head_count = source_head_count;
  result.head_count = head_count;
  result.epsilon = epsilon;
  result.conv_output_bytes = conv_output_bytes;
  result.alpha_bytes = alpha_bytes;
  result.beta_bytes = beta_bytes;
  result.dt_bias_bytes = dt_bias_bytes;
  result.ssm_a_bytes = ssm_a_bytes;
  result.q_bytes = q_bytes;
  result.k_bytes = k_bytes;
  result.v_bytes = v_bytes;
  result.g_bytes = g_bytes;
  result.beta_output_bytes = beta_output_bytes;

  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_qwen35_prepare_f32_kernels(
      conv_output.data(), alpha_pre.data(), beta_pre.data(), dt_bias.data(), ssm_a.data(),
      q_values.data(), k_values.data(), v_values.data(), g_values.data(), beta_values.data(),
      state_size, source_head_count, head_count, epsilon);
  return result;
}

CudaQwen35BatchedResult qwen35_prepare_f32_batched_device_into(
    const DeviceBuffer& conv_output, const DeviceBuffer& alpha_pre,
    const DeviceBuffer& beta_pre, const DeviceBuffer& dt_bias, const DeviceBuffer& ssm_a,
    DeviceBuffer& q_values, DeviceBuffer& k_values, DeviceBuffer& v_values,
    DeviceBuffer& g_values, DeviceBuffer& beta_values, std::uint64_t batch,
    std::uint64_t state_size, std::uint64_t source_head_count, std::uint64_t head_count,
    float epsilon) {
  const DeviceBuffer* buffers[] = {&conv_output, &alpha_pre, &beta_pre, &dt_bias, &ssm_a,
                                   &q_values, &k_values, &v_values, &g_values, &beta_values};
  for (const auto* buffer : buffers) {
    if (buffer->device_index() < 0 || buffer->device_index() != conv_output.device_index()) {
      throw std::runtime_error("CUDA qwen35 batched prepare buffers must share a device");
    }
  }
  if (batch == 0 || state_size == 0 || source_head_count == 0 || head_count == 0 ||
      head_count % source_head_count != 0 || !std::isfinite(epsilon) || epsilon <= 0.0F) {
    throw std::runtime_error("CUDA qwen35 batched prepare dimensions are invalid");
  }
  const auto qk_rows = state_size * source_head_count;
  const auto conv_channels = qk_rows * 2 + state_size * head_count;
  const auto conv_bytes = bytes_for_f32_count(batch * conv_channels,
                                              "CUDA qwen35 batched prepare conv");
  const auto values = batch * state_size * head_count;
  const auto value_bytes = bytes_for_f32_count(values, "CUDA qwen35 batched prepare values");
  const auto scalar_bytes = bytes_for_f32_count(batch * head_count,
                                                "CUDA qwen35 batched prepare scalars");
  if (conv_output.size_bytes() < conv_bytes || q_values.size_bytes() < value_bytes ||
      k_values.size_bytes() < value_bytes || v_values.size_bytes() < value_bytes ||
      g_values.size_bytes() < scalar_bytes || beta_values.size_bytes() < scalar_bytes ||
      alpha_pre.size_bytes() < scalar_bytes || beta_pre.size_bytes() < scalar_bytes ||
      dt_bias.size_bytes() < bytes_for_f32_count(head_count, "CUDA qwen35 dt bias") ||
      ssm_a.size_bytes() < bytes_for_f32_count(head_count, "CUDA qwen35 ssm a")) {
    throw std::runtime_error("CUDA qwen35 batched prepare workspace is too small");
  }
  CudaQwen35BatchedResult result;
  result.device_index = conv_output.device_index();
  result.batch = batch;
  result.state_size = state_size;
  result.head_count = head_count;
  result.input_bytes = conv_bytes + scalar_bytes * 2;
  result.output_bytes = value_bytes * 3 + scalar_bytes * 2;
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_qwen35_prepare_f32_batched_kernel(
      conv_output.data(), alpha_pre.data(), beta_pre.data(), dt_bias.data(), ssm_a.data(),
      q_values.data(), k_values.data(), v_values.data(), g_values.data(), beta_values.data(),
      batch, state_size, source_head_count, head_count, epsilon);
  return result;
}

CudaQwen35ConvPrepareIntoResult qwen35_conv_prepare_f32_device_into(
    const DeviceBuffer& current, const DeviceBuffer& weight, DeviceBuffer& state,
    std::uint64_t conv_kernel, const DeviceBuffer& alpha_pre, const DeviceBuffer& beta_pre,
    const DeviceBuffer& dt_bias, const DeviceBuffer& ssm_a, DeviceBuffer& q_values,
    DeviceBuffer& k_values, DeviceBuffer& v_values, DeviceBuffer& g_values,
    DeviceBuffer& beta_values, std::uint64_t state_size, std::uint64_t source_head_count,
    std::uint64_t head_count, float epsilon) {
  const DeviceBuffer* buffers[] = {&current, &weight, &state, &alpha_pre, &beta_pre, &dt_bias,
                                   &ssm_a,  &q_values, &k_values, &v_values, &g_values,
                                   &beta_values};
  for (const auto* buffer : buffers) {
    if (buffer->device_index() < 0) {
      throw std::runtime_error("CUDA qwen35 fused conv/prepare buffer has no device");
    }
  }
  const auto device_index = current.device_index();
  for (const auto* buffer : buffers) {
    if (buffer->device_index() != device_index) {
      throw std::runtime_error("CUDA qwen35 fused conv/prepare buffers must share a device");
    }
  }
  if (state_size != 128 || conv_kernel == 0 || source_head_count == 0 || head_count == 0 ||
      head_count % source_head_count != 0 || head_count / source_head_count != 2 ||
      epsilon <= 0.0F || !std::isfinite(epsilon)) {
    throw std::runtime_error("CUDA qwen35 fused conv/prepare arguments are invalid");
  }

  const auto qk_rows = state_size * source_head_count;
  const auto conv_channel_count = qk_rows * 2 + state_size * head_count;
  const auto current_bytes = bytes_for_f32_count(conv_channel_count,
                                                 "CUDA qwen35 fused conv/prepare current");
  const auto weight_bytes = bytes_for_f32_count(conv_kernel * conv_channel_count,
                                                "CUDA qwen35 fused conv/prepare weight");
  const auto state_bytes = bytes_for_f32_count((conv_kernel - 1) * conv_channel_count,
                                               "CUDA qwen35 fused conv/prepare state");
  const auto alpha_bytes = bytes_for_f32_count(head_count, "CUDA qwen35 fused conv/prepare alpha");
  const auto beta_bytes = bytes_for_f32_count(head_count, "CUDA qwen35 fused conv/prepare beta");
  const auto dt_bias_bytes =
      bytes_for_f32_count(head_count, "CUDA qwen35 fused conv/prepare dt_bias");
  const auto ssm_a_bytes = bytes_for_f32_count(head_count, "CUDA qwen35 fused conv/prepare ssm_a");
  const auto q_bytes = bytes_for_f32_count(state_size * head_count,
                                           "CUDA qwen35 fused conv/prepare q");
  const auto k_bytes = bytes_for_f32_count(state_size * head_count,
                                           "CUDA qwen35 fused conv/prepare k");
  const auto v_bytes = bytes_for_f32_count(state_size * head_count,
                                           "CUDA qwen35 fused conv/prepare v");
  const auto g_bytes = bytes_for_f32_count(head_count, "CUDA qwen35 fused conv/prepare g");
  const auto beta_output_bytes =
      bytes_for_f32_count(head_count, "CUDA qwen35 fused conv/prepare beta output");
  if (current.size_bytes() < current_bytes || weight.size_bytes() < weight_bytes ||
      state.size_bytes() < state_bytes || alpha_pre.size_bytes() < alpha_bytes ||
      beta_pre.size_bytes() < beta_bytes || dt_bias.size_bytes() < dt_bias_bytes ||
      ssm_a.size_bytes() < ssm_a_bytes || q_values.size_bytes() < q_bytes ||
      k_values.size_bytes() < k_bytes || v_values.size_bytes() < v_bytes ||
      g_values.size_bytes() < g_bytes || beta_values.size_bytes() < beta_output_bytes) {
    throw std::runtime_error("CUDA qwen35 fused conv/prepare workspace is too small");
  }

  CudaQwen35ConvPrepareIntoResult result;
  result.device_index = device_index;
  result.conv_kernel = conv_kernel;
  result.state_size = state_size;
  result.source_head_count = source_head_count;
  result.head_count = head_count;
  result.epsilon = epsilon;
  result.current_bytes = current_bytes;
  result.weight_bytes = weight_bytes;
  result.state_bytes = state_bytes;
  result.alpha_bytes = alpha_bytes;
  result.beta_bytes = beta_bytes;
  result.dt_bias_bytes = dt_bias_bytes;
  result.ssm_a_bytes = ssm_a_bytes;
  result.q_bytes = q_bytes;
  result.k_bytes = k_bytes;
  result.v_bytes = v_bytes;
  result.g_bytes = g_bytes;
  result.beta_output_bytes = beta_output_bytes;

  DeviceGuard guard(device_index);
  result.kernel_elapsed_ms = launch_qwen35_conv_prepare_state128_f32_kernel(
      current.data(), weight.data(), state.data(), conv_kernel, alpha_pre.data(), beta_pre.data(),
      dt_bias.data(), ssm_a.data(), q_values.data(), k_values.data(), v_values.data(),
      g_values.data(), beta_values.data(), source_head_count, head_count, epsilon);
  return result;
}

CudaQwen35ConvPrepareIntoResult qwen35_conv_prepare_f32_batched_state128_device_into(
    const DeviceBuffer& current, const DeviceBuffer& weight, DeviceBuffer& state,
    std::uint64_t conv_kernel, const DeviceBuffer& alpha_pre, const DeviceBuffer& beta_pre,
    const DeviceBuffer& dt_bias, const DeviceBuffer& ssm_a, DeviceBuffer& q_values,
    DeviceBuffer& k_values, DeviceBuffer& v_values, DeviceBuffer& g_values,
    DeviceBuffer& beta_values, std::uint64_t batch, std::uint64_t state_size,
    std::uint64_t source_head_count, std::uint64_t head_count, float epsilon) {
  const DeviceBuffer* buffers[] = {&current, &weight, &state, &alpha_pre, &beta_pre, &dt_bias,
                                   &ssm_a, &q_values, &k_values, &v_values, &g_values,
                                   &beta_values};
  for (const auto* buffer : buffers) {
    if (buffer->device_index() < 0 || buffer->device_index() != current.device_index())
      throw std::runtime_error("CUDA qwen35 batched fused conv/prepare buffers must share a device");
  }
  if (batch == 0 || state_size != 128 || conv_kernel == 0 || source_head_count == 0 ||
      head_count == 0 || head_count % source_head_count != 0 ||
      head_count / source_head_count != 2 || !std::isfinite(epsilon) || epsilon <= 0.0F) {
    throw std::runtime_error("CUDA qwen35 batched fused conv/prepare arguments are invalid");
  }
  const auto qk_rows = state_size * source_head_count;
  const auto conv_channels = qk_rows * 2U + state_size * head_count;
  const auto current_bytes = bytes_for_f32_count(batch * conv_channels,
                                                 "CUDA qwen35 batched fused current");
  const auto weight_bytes = bytes_for_f32_count(conv_kernel * conv_channels,
                                                "CUDA qwen35 batched fused weight");
  const auto state_bytes = bytes_for_f32_count((conv_kernel - 1U) * conv_channels,
                                               "CUDA qwen35 batched fused state");
  const auto scalar_bytes = bytes_for_f32_count(batch * head_count,
                                                "CUDA qwen35 batched fused scalars");
  const auto output_bytes = bytes_for_f32_count(batch * state_size * head_count,
                                                "CUDA qwen35 batched fused values");
  const auto head_bytes = bytes_for_f32_count(head_count, "CUDA qwen35 batched fused head data");
  if (current.size_bytes() < current_bytes || weight.size_bytes() < weight_bytes ||
      state.size_bytes() < state_bytes || alpha_pre.size_bytes() < scalar_bytes ||
      beta_pre.size_bytes() < scalar_bytes || dt_bias.size_bytes() < head_bytes ||
      ssm_a.size_bytes() < head_bytes || q_values.size_bytes() < output_bytes ||
      k_values.size_bytes() < output_bytes || v_values.size_bytes() < output_bytes ||
      g_values.size_bytes() < scalar_bytes || beta_values.size_bytes() < scalar_bytes) {
    throw std::runtime_error("CUDA qwen35 batched fused conv/prepare workspace is too small");
  }
  CudaQwen35ConvPrepareIntoResult result;
  result.device_index = current.device_index();
  result.conv_kernel = conv_kernel;
  result.state_size = state_size;
  result.source_head_count = source_head_count;
  result.head_count = head_count;
  result.epsilon = epsilon;
  result.current_bytes = current_bytes;
  result.weight_bytes = weight_bytes;
  result.state_bytes = state_bytes;
  result.alpha_bytes = scalar_bytes;
  result.beta_bytes = scalar_bytes;
  result.dt_bias_bytes = head_bytes;
  result.ssm_a_bytes = head_bytes;
  result.q_bytes = output_bytes;
  result.k_bytes = output_bytes;
  result.v_bytes = output_bytes;
  result.g_bytes = scalar_bytes;
  result.beta_output_bytes = scalar_bytes;
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_qwen35_conv_prepare_state128_f32_batched_kernel(
      current.data(), weight.data(), state.data(), conv_kernel, alpha_pre.data(), beta_pre.data(),
      dt_bias.data(), ssm_a.data(), q_values.data(), k_values.data(), v_values.data(),
      g_values.data(), beta_values.data(), batch, source_head_count, head_count, epsilon);
  return result;
}

CudaQwen35HeadwiseRmsNormIntoResult qwen35_headwise_rms_norm_f32_device_into(
    const DeviceBuffer& input, const DeviceBuffer& weight, DeviceBuffer& output,
    std::uint64_t state_size, std::uint64_t head_count, float epsilon) {
  if (input.device_index() < 0 || weight.device_index() < 0 || output.device_index() < 0) {
    throw std::runtime_error("CUDA qwen35 headwise RMS buffers must have device residency");
  }
  if (input.device_index() != weight.device_index() ||
      input.device_index() != output.device_index()) {
    throw std::runtime_error("CUDA qwen35 headwise RMS buffers must be on the same device");
  }
  if (state_size == 0 || head_count == 0) {
    throw std::runtime_error("CUDA qwen35 headwise RMS geometry must be non-zero");
  }
  if (epsilon <= 0.0F) {
    throw std::runtime_error("CUDA qwen35 headwise RMS epsilon must be greater than zero");
  }

  const auto total_value_count = state_size * head_count;
  const auto input_bytes =
      bytes_for_f32_count(total_value_count, "CUDA qwen35 headwise RMS input");
  const auto weight_bytes =
      bytes_for_f32_count(state_size, "CUDA qwen35 headwise RMS weight");
  const auto output_bytes =
      bytes_for_f32_count(total_value_count, "CUDA qwen35 headwise RMS output");

  if (input.size_bytes() < input_bytes) {
    throw std::runtime_error(
        "CUDA qwen35 headwise RMS input buffer is smaller than state_size*head_count*sizeof(float)");
  }
  if (weight.size_bytes() < weight_bytes) {
    throw std::runtime_error(
        "CUDA qwen35 headwise RMS weight buffer is smaller than state_size*sizeof(float)");
  }
  if (output.size_bytes() < output_bytes) {
    throw std::runtime_error(
        "CUDA qwen35 headwise RMS output buffer is smaller than state_size*head_count*sizeof(float)");
  }

  CudaQwen35HeadwiseRmsNormIntoResult result;
  result.device_index = input.device_index();
  result.state_size = state_size;
  result.head_count = head_count;
  result.epsilon = epsilon;
  result.input_bytes = input_bytes;
  result.weight_bytes = weight_bytes;
  result.output_bytes = output_bytes;

  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_qwen35_headwise_rms_norm_f32_kernel(
      input.data(), weight.data(), output.data(), state_size, head_count, epsilon);
  return result;
}

}  // namespace cubulate::cuda
