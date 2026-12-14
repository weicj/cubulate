#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include "cubulate/cuda/shortconv.hpp"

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

std::size_t checked_to_size(std::uint64_t value, const std::string& context) {
  if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error(context + " is too large for this platform");
  }
  return static_cast<std::size_t>(value);
}

std::uint64_t checked_multiply_u64(std::uint64_t left, std::uint64_t right,
                                   const std::string& context) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::runtime_error(context + " overflow");
  }
  return left * right;
}

std::size_t bytes_for_f32_count(std::uint64_t count, const std::string& context) {
  const auto count_size = checked_to_size(count, context + " element count");
  if (count_size > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    throw std::runtime_error(context + " byte count overflow");
  }
  return count_size * sizeof(float);
}

__global__ void lfm2_shortconv_step_kernel(const float* projection, const float* conv_weight,
                                           float* conv_state, float* output,
                                           std::uint64_t hidden_size, std::uint64_t kernel_size) {
  const auto channel = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (channel >= hidden_size) {
    return;
  }

  const float b = projection[channel];
  const float c = projection[hidden_size + channel];
  const float x = projection[2ULL * hidden_size + channel];
  const float bx = b * x;

  const auto base = channel * kernel_size;
  for (std::uint64_t i = 0; i + 1 < kernel_size; ++i) {
    conv_state[base + i] = conv_state[base + i + 1];
  }
  conv_state[base + kernel_size - 1] = bx;

  float conv_out = 0.0F;
  for (std::uint64_t i = 0; i < kernel_size; ++i) {
    conv_out += conv_state[base + i] * conv_weight[base + i];
  }
  output[channel] = c * conv_out;
}

double launch_lfm2_shortconv_step_kernel(const void* projection_device_ptr,
                                         const void* conv_weight_device_ptr,
                                         void* conv_state_device_ptr, void* output_device_ptr,
                                         std::uint64_t hidden_size, std::uint64_t kernel_size) {
  if (projection_device_ptr == nullptr) {
    throw std::runtime_error("CUDA LFM2 shortconv projection device pointer cannot be null");
  }
  if (conv_weight_device_ptr == nullptr) {
    throw std::runtime_error("CUDA LFM2 shortconv weight device pointer cannot be null");
  }
  if (conv_state_device_ptr == nullptr) {
    throw std::runtime_error("CUDA LFM2 shortconv state device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA LFM2 shortconv output device pointer cannot be null");
  }

  constexpr int kBlockSize = 256;
  if (hidden_size > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) *
                        static_cast<std::uint64_t>(kBlockSize)) {
    throw std::runtime_error("CUDA LFM2 shortconv hidden size is too large for one launch");
  }

  cudaEvent_t start_event{};
  cudaEvent_t stop_event{};
  check(cudaEventCreate(&start_event), "cudaEventCreate CUDA LFM2 shortconv start");
  check(cudaEventCreate(&stop_event), "cudaEventCreate CUDA LFM2 shortconv stop");

  const auto grid_size = static_cast<int>((hidden_size + kBlockSize - 1U) / kBlockSize);
  const auto* projection = static_cast<const float*>(projection_device_ptr);
  const auto* conv_weight = static_cast<const float*>(conv_weight_device_ptr);
  auto* conv_state = static_cast<float*>(conv_state_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);

  check(cudaEventRecord(start_event), "cudaEventRecord CUDA LFM2 shortconv start");
  lfm2_shortconv_step_kernel<<<grid_size, kBlockSize>>>(projection, conv_weight, conv_state, output,
                                                        hidden_size, kernel_size);
  check(cudaGetLastError(), "lfm2_shortconv_step_kernel launch");
  check(cudaEventRecord(stop_event), "cudaEventRecord CUDA LFM2 shortconv stop");
  check(cudaEventSynchronize(stop_event), "cudaEventSynchronize CUDA LFM2 shortconv stop");

  float kernel_ms = 0.0F;
  check(cudaEventElapsedTime(&kernel_ms, start_event, stop_event), "cudaEventElapsedTime");
  (void)cudaEventDestroy(start_event);
  (void)cudaEventDestroy(stop_event);
  return static_cast<double>(kernel_ms);
}

void validate_lfm2_shortconv_buffers(const DeviceBuffer& projection,
                                     const DeviceBuffer& conv_weight,
                                     const DeviceBuffer& conv_state, const DeviceBuffer& output,
                                     std::uint64_t hidden_size, std::uint64_t kernel_size) {
  if (projection.device_index() < 0) {
    throw std::runtime_error("CUDA LFM2 shortconv projection buffer has no device");
  }
  if (conv_weight.device_index() < 0) {
    throw std::runtime_error("CUDA LFM2 shortconv weight buffer has no device");
  }
  if (conv_state.device_index() < 0) {
    throw std::runtime_error("CUDA LFM2 shortconv state buffer has no device");
  }
  if (output.device_index() < 0) {
    throw std::runtime_error("CUDA LFM2 shortconv output buffer has no device");
  }
  if (projection.device_index() != conv_weight.device_index() ||
      projection.device_index() != conv_state.device_index() ||
      projection.device_index() != output.device_index()) {
    throw std::runtime_error("CUDA LFM2 shortconv buffers must be on the same device");
  }
  if (hidden_size == 0) {
    throw std::runtime_error("CUDA LFM2 shortconv hidden size must be greater than zero");
  }
  if (kernel_size == 0) {
    throw std::runtime_error("CUDA LFM2 shortconv kernel size must be greater than zero");
  }

  const auto projection_size =
      checked_multiply_u64(hidden_size, 3, "CUDA LFM2 shortconv projection size");
  const auto state_size =
      checked_multiply_u64(hidden_size, kernel_size, "CUDA LFM2 shortconv state size");
  const auto projection_bytes = bytes_for_f32_count(projection_size, "CUDA LFM2 shortconv");
  const auto state_bytes = bytes_for_f32_count(state_size, "CUDA LFM2 shortconv");
  const auto output_bytes = bytes_for_f32_count(hidden_size, "CUDA LFM2 shortconv");

  if (projection.size_bytes() < projection_bytes) {
    throw std::runtime_error("CUDA LFM2 shortconv projection buffer is too small");
  }
  if (conv_weight.size_bytes() < state_bytes) {
    throw std::runtime_error("CUDA LFM2 shortconv weight buffer is too small");
  }
  if (conv_state.size_bytes() < state_bytes) {
    throw std::runtime_error("CUDA LFM2 shortconv state buffer is too small");
  }
  if (output.size_bytes() < output_bytes) {
    throw std::runtime_error("CUDA LFM2 shortconv output buffer is too small");
  }
}

}  // namespace

CudaLfm2ShortconvStepIntoResult lfm2_shortconv_step_f32_device_into(
    const DeviceBuffer& projection, const DeviceBuffer& conv_weight, DeviceBuffer& conv_state,
    DeviceBuffer& output, std::uint64_t hidden_size, std::uint64_t kernel_size) {
  validate_lfm2_shortconv_buffers(projection, conv_weight, conv_state, output, hidden_size,
                                  kernel_size);

  const auto projection_size =
      checked_multiply_u64(hidden_size, 3, "CUDA LFM2 shortconv projection size");
  const auto state_size =
      checked_multiply_u64(hidden_size, kernel_size, "CUDA LFM2 shortconv state size");

  CudaLfm2ShortconvStepIntoResult result;
  result.device_index = projection.device_index();
  result.hidden_size = hidden_size;
  result.kernel_size = kernel_size;
  result.projection_size = projection_size;
  result.projection_bytes = bytes_for_f32_count(projection_size, "CUDA LFM2 shortconv");
  result.conv_weight_bytes = bytes_for_f32_count(state_size, "CUDA LFM2 shortconv");
  result.state_bytes = result.conv_weight_bytes;
  result.output_bytes = bytes_for_f32_count(hidden_size, "CUDA LFM2 shortconv");

  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms =
      launch_lfm2_shortconv_step_kernel(projection.data(), conv_weight.data(), conv_state.data(),
                                        output.data(), hidden_size, kernel_size);
  return result;
}

CudaLfm2ShortconvStepResult lfm2_shortconv_step_f32_device(const DeviceBuffer& projection,
                                                           const DeviceBuffer& conv_weight,
                                                           DeviceBuffer& conv_state,
                                                           std::uint64_t hidden_size,
                                                           std::uint64_t kernel_size) {
  if (projection.device_index() < 0) {
    throw std::runtime_error("CUDA LFM2 shortconv projection buffer has no device");
  }
  auto output = std::make_unique<DeviceBuffer>(
      bytes_for_f32_count(hidden_size, "CUDA LFM2 shortconv"), projection.device_index());
  const auto into = lfm2_shortconv_step_f32_device_into(projection, conv_weight, conv_state,
                                                        *output, hidden_size, kernel_size);

  CudaLfm2ShortconvStepResult result;
  result.device_index = into.device_index;
  result.hidden_size = into.hidden_size;
  result.kernel_size = into.kernel_size;
  result.projection_size = into.projection_size;
  result.projection_bytes = into.projection_bytes;
  result.conv_weight_bytes = into.conv_weight_bytes;
  result.state_bytes = into.state_bytes;
  result.output_bytes = into.output_bytes;
  result.kernel_elapsed_ms = into.kernel_elapsed_ms;
  result.output = std::move(output);
  return result;
}

}  // namespace cubulate::cuda
