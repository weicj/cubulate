#include <cuda_runtime.h>
#include <math_constants.h>

#include <cfloat>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include "cubulate/cuda/softmax.hpp"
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

std::uint64_t checked_multiply(std::uint64_t left, std::uint64_t right,
                               const std::string& context) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::runtime_error(context + " overflow");
  }
  return left * right;
}

std::uint64_t ceil_div(std::uint64_t value, std::uint64_t divisor) {
  return (value + divisor - 1) / divisor;
}

constexpr int kArgmaxBlockSize = 256;
constexpr std::uint64_t kArgmaxValuesPerThread = 4;

std::size_t argmax_partial_count(std::uint64_t width) {
  return checked_to_size(
      ceil_div(width, static_cast<std::uint64_t>(kArgmaxBlockSize) * kArgmaxValuesPerThread),
      "CUDA argmax partial count");
}

__device__ bool argmax_candidate_is_better(const CudaArgmaxF32Value candidate,
                                           const CudaArgmaxF32Value current) {
  const bool candidate_initial_nan = candidate.index == 0 && isnan(candidate.value);
  const bool current_initial_nan = current.index == 0 && isnan(current.value);
  if (candidate_initial_nan != current_initial_nan) {
    return candidate_initial_nan;
  }
  if (isnan(candidate.value)) {
    return false;
  }
  if (isnan(current.value)) {
    return true;
  }
  return candidate.value > current.value ||
         (candidate.value == current.value && candidate.index < current.index);
}

__device__ CudaArgmaxF32Value argmax_choose(const CudaArgmaxF32Value left,
                                             const CudaArgmaxF32Value right) {
  return argmax_candidate_is_better(right, left) ? right : left;
}

__global__ void argmax_f32_stage_one_kernel(const float* input, CudaArgmaxF32Value* partials,
                                             std::uint64_t width) {
  __shared__ CudaArgmaxF32Value shared[kArgmaxBlockSize];
  const auto thread = static_cast<std::uint64_t>(threadIdx.x);
  const auto block_base = static_cast<std::uint64_t>(blockIdx.x) *
                          static_cast<std::uint64_t>(kArgmaxBlockSize) *
                          kArgmaxValuesPerThread;
  CudaArgmaxF32Value best{-CUDART_INF_F, ~std::uint64_t{0}};
  for (std::uint64_t item = 0; item < kArgmaxValuesPerThread; ++item) {
    const auto index = block_base + thread + item * static_cast<std::uint64_t>(kArgmaxBlockSize);
    if (index < width) {
      best = argmax_choose(best, CudaArgmaxF32Value{input[index], index});
    }
  }
  shared[threadIdx.x] = best;
  __syncthreads();
  for (unsigned int stride = kArgmaxBlockSize / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      shared[threadIdx.x] = argmax_choose(shared[threadIdx.x], shared[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    partials[blockIdx.x] = shared[0];
  }
}

__global__ void argmax_f32_final_reduce_kernel(const CudaArgmaxF32Value* partials,
                                                CudaArgmaxF32Value* output,
                                                std::size_t partial_count) {
  __shared__ CudaArgmaxF32Value shared[kArgmaxBlockSize];
  CudaArgmaxF32Value best{-CUDART_INF_F, ~std::uint64_t{0}};
  for (std::size_t index = threadIdx.x; index < partial_count; index += kArgmaxBlockSize) {
    best = argmax_choose(best, partials[index]);
  }
  shared[threadIdx.x] = best;
  __syncthreads();
  for (unsigned int stride = kArgmaxBlockSize / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      shared[threadIdx.x] = argmax_choose(shared[threadIdx.x], shared[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    output[0] = shared[0];
  }
}

__global__ void argmax_f32_batched_stage_one_kernel(
    const float* input, CudaArgmaxF32Value* partials, std::uint64_t batch,
    std::uint64_t width, std::size_t partial_count) {
  const auto row = static_cast<std::uint64_t>(blockIdx.y);
  const auto partial = static_cast<std::size_t>(blockIdx.x);
  if (row >= batch || partial >= partial_count) return;
  __shared__ CudaArgmaxF32Value shared[kArgmaxBlockSize];
  const auto thread = static_cast<std::uint64_t>(threadIdx.x);
  const auto block_base = partial * static_cast<std::size_t>(kArgmaxBlockSize) *
                          kArgmaxValuesPerThread;
  CudaArgmaxF32Value best{-CUDART_INF_F, ~std::uint64_t{0}};
  for (std::uint64_t item = 0; item < kArgmaxValuesPerThread; ++item) {
    const auto index = block_base + thread + item * static_cast<std::uint64_t>(kArgmaxBlockSize);
    if (index < width) {
      best = argmax_choose(best, CudaArgmaxF32Value{
          input[row * width + index], static_cast<std::uint64_t>(index)});
    }
  }
  shared[threadIdx.x] = best;
  __syncthreads();
  for (unsigned int stride = kArgmaxBlockSize / 2U; stride > 0; stride >>= 1U) {
    if (threadIdx.x < stride)
      shared[threadIdx.x] = argmax_choose(shared[threadIdx.x], shared[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0)
    partials[row * partial_count + partial] = shared[0];
}

__global__ void argmax_f32_batched_final_reduce_kernel(
    const CudaArgmaxF32Value* partials, CudaArgmaxF32Value* output,
    std::uint64_t batch, std::size_t partial_count) {
  const auto row = static_cast<std::uint64_t>(blockIdx.x);
  if (row >= batch) return;
  __shared__ CudaArgmaxF32Value shared[kArgmaxBlockSize];
  CudaArgmaxF32Value best{-CUDART_INF_F, ~std::uint64_t{0}};
  for (std::size_t index = threadIdx.x; index < partial_count; index += kArgmaxBlockSize)
    best = argmax_choose(best, partials[row * partial_count + index]);
  shared[threadIdx.x] = best;
  __syncthreads();
  for (unsigned int stride = kArgmaxBlockSize / 2U; stride > 0; stride >>= 1U) {
    if (threadIdx.x < stride)
      shared[threadIdx.x] = argmax_choose(shared[threadIdx.x], shared[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0) output[row] = shared[0];
}

double launch_argmax_f32_kernels(const void* input_device_ptr, void* workspace_device_ptr,
                                 std::uint64_t width, std::size_t partial_count) {
  const bool collect_timing = kernel_timing_enabled();
  cudaEvent_t start_event{};
  cudaEvent_t stop_event{};
  if (collect_timing) {
    check(cudaEventCreate(&start_event), "cudaEventCreate CUDA argmax start");
    check(cudaEventCreate(&stop_event), "cudaEventCreate CUDA argmax stop");
    check(cudaEventRecord(start_event), "cudaEventRecord CUDA argmax start");
  }
  const auto* input = static_cast<const float*>(input_device_ptr);
  auto* workspace = static_cast<CudaArgmaxF32Value*>(workspace_device_ptr);
  argmax_f32_stage_one_kernel<<<partial_count, kArgmaxBlockSize>>>(input, workspace, width);
  check(cudaGetLastError(), "argmax_f32_stage_one_kernel launch");
  argmax_f32_final_reduce_kernel<<<1, kArgmaxBlockSize>>>(workspace, workspace, partial_count);
  check(cudaGetLastError(), "argmax_f32_final_reduce_kernel launch");
  if (!collect_timing) {
    return 0.0;
  }
  check(cudaEventRecord(stop_event), "cudaEventRecord CUDA argmax stop");
  check(cudaEventSynchronize(stop_event), "cudaEventSynchronize CUDA argmax stop");
  float kernel_ms = 0.0F;
  check(cudaEventElapsedTime(&kernel_ms, start_event, stop_event), "cudaEventElapsedTime CUDA argmax");
  (void)cudaEventDestroy(start_event);
  (void)cudaEventDestroy(stop_event);
  return static_cast<double>(kernel_ms);
}

__global__ void softmax_f32_kernel(const float* input, float* output, std::uint64_t width) {
  extern __shared__ float partials[];

  float max_value = -FLT_MAX;
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    max_value = fmaxf(max_value, input[index]);
  }
  partials[threadIdx.x] = max_value;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partials[threadIdx.x] = fmaxf(partials[threadIdx.x], partials[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const float row_max = partials[0];

  float sum = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    sum += expf(input[index] - row_max);
  }
  partials[threadIdx.x] = sum;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partials[threadIdx.x] += partials[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float inv_sum = 1.0F / partials[0];

  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    output[index] = expf(input[index] - row_max) * inv_sum;
  }
}

__global__ void softmax_rows_f32_kernel(const float* input, float* output,
                                        std::uint64_t row_count, std::uint64_t width) {
  extern __shared__ float partials[];

  const auto row = static_cast<std::uint64_t>(blockIdx.x);
  if (row >= row_count) {
    return;
  }

  const auto* row_input = input + row * width;
  auto* row_output = output + row * width;

  float max_value = -FLT_MAX;
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    max_value = fmaxf(max_value, row_input[index]);
  }
  partials[threadIdx.x] = max_value;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partials[threadIdx.x] = fmaxf(partials[threadIdx.x], partials[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  const float row_max = partials[0];

  float sum = 0.0F;
  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    sum += expf(row_input[index] - row_max);
  }
  partials[threadIdx.x] = sum;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride) {
      partials[threadIdx.x] += partials[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float inv_sum = 1.0F / partials[0];

  for (std::uint64_t index = threadIdx.x; index < width; index += blockDim.x) {
    row_output[index] = expf(row_input[index] - row_max) * inv_sum;
  }
}

double launch_softmax_f32_kernel(const void* input_device_ptr, void* output_device_ptr,
                                 std::uint64_t width) {
  if (input_device_ptr == nullptr) {
    throw std::runtime_error("CUDA Softmax input device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA Softmax output device pointer cannot be null");
  }

  constexpr int kBlockSize = 256;
  const bool collect_timing = kernel_timing_enabled();
  cudaEvent_t start_event{};
  cudaEvent_t stop_event{};
  if (collect_timing) {
    check(cudaEventCreate(&start_event), "cudaEventCreate CUDA Softmax start");
    check(cudaEventCreate(&stop_event), "cudaEventCreate CUDA Softmax stop");
  }

  const auto* input = static_cast<const float*>(input_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);
  const auto shared_bytes = static_cast<std::size_t>(kBlockSize) * sizeof(float);

  if (collect_timing) {
    check(cudaEventRecord(start_event), "cudaEventRecord CUDA Softmax start");
  }
  softmax_f32_kernel<<<1, kBlockSize, shared_bytes>>>(input, output, width);
  check(cudaGetLastError(), "softmax_f32_kernel launch");
  if (!collect_timing) {
    return 0.0;
  }
  check(cudaEventRecord(stop_event), "cudaEventRecord CUDA Softmax stop");
  check(cudaEventSynchronize(stop_event), "cudaEventSynchronize CUDA Softmax stop");

  float kernel_ms = 0.0F;
  check(cudaEventElapsedTime(&kernel_ms, start_event, stop_event), "cudaEventElapsedTime");
  (void)cudaEventDestroy(start_event);
  (void)cudaEventDestroy(stop_event);
  return static_cast<double>(kernel_ms);
}

double launch_softmax_rows_f32_kernel(const void* input_device_ptr, void* output_device_ptr,
                                      std::uint64_t row_count, std::uint64_t width) {
  if (input_device_ptr == nullptr) {
    throw std::runtime_error("CUDA row Softmax input device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA row Softmax output device pointer cannot be null");
  }

  constexpr int kBlockSize = 256;
  const bool collect_timing = kernel_timing_enabled();
  cudaEvent_t start_event{};
  cudaEvent_t stop_event{};
  if (collect_timing) {
    check(cudaEventCreate(&start_event), "cudaEventCreate CUDA row Softmax start");
    check(cudaEventCreate(&stop_event), "cudaEventCreate CUDA row Softmax stop");
  }

  const auto* input = static_cast<const float*>(input_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);
  const auto shared_bytes = static_cast<std::size_t>(kBlockSize) * sizeof(float);
  const auto grid = checked_to_size(row_count, "CUDA row Softmax row count");

  if (collect_timing) {
    check(cudaEventRecord(start_event), "cudaEventRecord CUDA row Softmax start");
  }
  softmax_rows_f32_kernel<<<grid, kBlockSize, shared_bytes>>>(input, output, row_count, width);
  check(cudaGetLastError(), "softmax_rows_f32_kernel launch");
  if (!collect_timing) {
    return 0.0;
  }
  check(cudaEventRecord(stop_event), "cudaEventRecord CUDA row Softmax stop");
  check(cudaEventSynchronize(stop_event), "cudaEventSynchronize CUDA row Softmax stop");

  float kernel_ms = 0.0F;
  check(cudaEventElapsedTime(&kernel_ms, start_event, stop_event), "cudaEventElapsedTime");
  (void)cudaEventDestroy(start_event);
  (void)cudaEventDestroy(stop_event);
  return static_cast<double>(kernel_ms);
}

}  // namespace

CudaSoftmaxF32IntoResult softmax_f32_device_into(const DeviceBuffer& input, DeviceBuffer& output,
                                                 std::uint64_t width) {
  if (input.device_index() < 0) {
    throw std::runtime_error("CUDA Softmax input buffer has no device");
  }
  if (output.device_index() < 0) {
    throw std::runtime_error("CUDA Softmax output buffer has no device");
  }
  if (input.device_index() != output.device_index()) {
    throw std::runtime_error("CUDA Softmax buffers must be on the same device");
  }
  if (width == 0) {
    throw std::runtime_error("CUDA Softmax width must be greater than zero");
  }

  (void)checked_to_size(width, "CUDA Softmax width");
  const auto required_bytes = bytes_for_f32_count(width, "CUDA Softmax");
  if (input.size_bytes() < required_bytes) {
    throw std::runtime_error("CUDA Softmax input buffer is smaller than width*sizeof(float)");
  }
  if (output.size_bytes() < required_bytes) {
    throw std::runtime_error("CUDA Softmax output buffer is smaller than width*sizeof(float)");
  }

  CudaSoftmaxF32IntoResult result;
  result.device_index = input.device_index();
  result.width = width;
  result.input_bytes = required_bytes;
  result.output_bytes = required_bytes;

  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_softmax_f32_kernel(input.data(), output.data(), width);
  return result;
}

CudaRowSoftmaxF32IntoResult softmax_rows_f32_device_into(const DeviceBuffer& input,
                                                         DeviceBuffer& output,
                                                         std::uint64_t row_count,
                                                         std::uint64_t width) {
  if (input.device_index() < 0) {
    throw std::runtime_error("CUDA row Softmax input buffer has no device");
  }
  if (output.device_index() < 0) {
    throw std::runtime_error("CUDA row Softmax output buffer has no device");
  }
  if (input.device_index() != output.device_index()) {
    throw std::runtime_error("CUDA row Softmax buffers must be on the same device");
  }
  if (row_count == 0 || width == 0) {
    throw std::runtime_error("CUDA row Softmax dimensions must be greater than zero");
  }

  (void)checked_to_size(row_count, "CUDA row Softmax row count");
  (void)checked_to_size(width, "CUDA row Softmax width");
  const auto value_count = checked_multiply(row_count, width, "CUDA row Softmax value count");
  const auto required_bytes = bytes_for_f32_count(value_count, "CUDA row Softmax");
  if (input.size_bytes() < required_bytes) {
    throw std::runtime_error("CUDA row Softmax input buffer is too small");
  }
  if (output.size_bytes() < required_bytes) {
    throw std::runtime_error("CUDA row Softmax output buffer is too small");
  }

  CudaRowSoftmaxF32IntoResult result;
  result.device_index = input.device_index();
  result.row_count = row_count;
  result.width = width;
  result.input_bytes = required_bytes;
  result.output_bytes = required_bytes;

  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms =
      launch_softmax_rows_f32_kernel(input.data(), output.data(), row_count, width);
  return result;
}

CudaSoftmaxF32Result softmax_f32_device(const DeviceBuffer& input, std::uint64_t width) {
  if (input.device_index() < 0) {
    throw std::runtime_error("CUDA Softmax input buffer has no device");
  }
  if (width == 0) {
    throw std::runtime_error("CUDA Softmax width must be greater than zero");
  }
  const auto required_bytes = bytes_for_f32_count(width, "CUDA Softmax");

  CudaSoftmaxF32Result result;
  result.output = std::make_unique<DeviceBuffer>(required_bytes, input.device_index());
  const auto into = softmax_f32_device_into(input, *result.output, width);
  result.device_index = into.device_index;
  result.width = into.width;
  result.input_bytes = into.input_bytes;
  result.output_bytes = into.output_bytes;
  result.kernel_elapsed_ms = into.kernel_elapsed_ms;
  return result;
}

CudaRowSoftmaxF32Result softmax_rows_f32_device(const DeviceBuffer& input,
                                                std::uint64_t row_count, std::uint64_t width) {
  if (input.device_index() < 0) {
    throw std::runtime_error("CUDA row Softmax input buffer has no device");
  }
  if (row_count == 0 || width == 0) {
    throw std::runtime_error("CUDA row Softmax dimensions must be greater than zero");
  }
  const auto value_count = checked_multiply(row_count, width, "CUDA row Softmax value count");
  const auto required_bytes = bytes_for_f32_count(value_count, "CUDA row Softmax");

  CudaRowSoftmaxF32Result result;
  result.output = std::make_unique<DeviceBuffer>(required_bytes, input.device_index());
  const auto into = softmax_rows_f32_device_into(input, *result.output, row_count, width);
  result.device_index = into.device_index;
  result.row_count = into.row_count;
  result.width = into.width;
  result.input_bytes = into.input_bytes;
  result.output_bytes = into.output_bytes;
  result.kernel_elapsed_ms = into.kernel_elapsed_ms;
  return result;
}

std::size_t argmax_f32_workspace_bytes(std::uint64_t width) {
  if (width == 0) {
    throw std::runtime_error("CUDA argmax width must be greater than zero");
  }
  const auto partial_count = argmax_partial_count(width);
  if (partial_count > std::numeric_limits<std::size_t>::max() / sizeof(CudaArgmaxF32Value)) {
    throw std::runtime_error("CUDA argmax workspace byte count overflow");
  }
  return partial_count * sizeof(CudaArgmaxF32Value);
}

CudaArgmaxF32IntoResult argmax_f32_device_into(const DeviceBuffer& input,
                                                DeviceBuffer& workspace,
                                                std::uint64_t width) {
  if (input.device_index() < 0 || workspace.device_index() < 0) {
    throw std::runtime_error("CUDA argmax requires device buffers");
  }
  if (input.device_index() != workspace.device_index()) {
    throw std::runtime_error("CUDA argmax input and workspace must be on the same device");
  }
  if (input.data() == workspace.data()) {
    throw std::runtime_error("CUDA argmax input and workspace must not alias");
  }
  const auto input_bytes = bytes_for_f32_count(width, "CUDA argmax input");
  const auto workspace_bytes = argmax_f32_workspace_bytes(width);
  if (input.size_bytes() < input_bytes) {
    throw std::runtime_error("CUDA argmax input buffer is too small");
  }
  if (workspace.size_bytes() < workspace_bytes) {
    throw std::runtime_error("CUDA argmax workspace buffer is too small");
  }

  CudaArgmaxF32IntoResult result;
  result.device_index = input.device_index();
  result.width = width;
  result.input_bytes = input_bytes;
  result.workspace_bytes = workspace_bytes;
  result.partial_count = argmax_partial_count(width);
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms =
      launch_argmax_f32_kernels(input.data(), workspace.data(), width, result.partial_count);
  return result;
}

CudaArgmaxF32IntoResult argmax_f32_batched_device_into(
    const DeviceBuffer& input, DeviceBuffer& workspace, DeviceBuffer& output,
    std::uint64_t batch, std::uint64_t width) {
  if (batch == 0 || width == 0 || input.device_index() < 0 ||
      workspace.device_index() != input.device_index() ||
      output.device_index() != input.device_index()) {
    throw std::runtime_error("CUDA batched argmax dimensions/devices are invalid");
  }
  const auto partial_count = argmax_partial_count(width);
  const auto input_bytes = bytes_for_f32_count(batch * width, "CUDA batched argmax input");
  const auto workspace_bytes = bytes_for_f32_count(
      batch * partial_count * (sizeof(CudaArgmaxF32Value) / sizeof(float)),
      "CUDA batched argmax workspace");
  const auto output_bytes = batch * sizeof(CudaArgmaxF32Value);
  if (input.size_bytes() < input_bytes || workspace.size_bytes() < workspace_bytes ||
      output.size_bytes() < output_bytes) {
    throw std::runtime_error("CUDA batched argmax workspace is too small");
  }
  CudaArgmaxF32IntoResult result;
  result.device_index = input.device_index();
  result.width = width;
  result.input_bytes = input_bytes;
  result.workspace_bytes = workspace_bytes;
  result.partial_count = batch * partial_count;
  DeviceGuard guard(result.device_index);
  dim3 grid(static_cast<unsigned int>(partial_count), static_cast<unsigned int>(batch), 1U);
  argmax_f32_batched_stage_one_kernel<<<grid, kArgmaxBlockSize>>>(
      static_cast<const float*>(input.data()),
      static_cast<CudaArgmaxF32Value*>(workspace.data()), batch, width, partial_count);
  check(cudaGetLastError(), "argmax_f32_batched_stage_one_kernel launch");
  argmax_f32_batched_final_reduce_kernel<<<static_cast<unsigned int>(batch), kArgmaxBlockSize>>>(
      static_cast<const CudaArgmaxF32Value*>(workspace.data()),
      static_cast<CudaArgmaxF32Value*>(output.data()), batch, partial_count);
  check(cudaGetLastError(), "argmax_f32_batched_final_reduce_kernel launch");
  return result;
}

}  // namespace cubulate::cuda
