#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <sm_61_intrinsics.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include "cubulate/cuda/linear.hpp"
#include "cubulate/cuda/timing.hpp"

namespace cubulate::cuda {
namespace {

void check(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(status));
  }
}

void check_cublas(cublasStatus_t status, const char* context) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(context) + " failed with cuBLAS status " +
                             std::to_string(static_cast<int>(status)));
  }
}

cublasHandle_t batched_matmul_handle() {
  static thread_local cublasHandle_t handle = nullptr;
  if (handle == nullptr) {
    check_cublas(cublasCreate(&handle), "cublasCreate batched INT8 matmul");
  }
  return handle;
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
    check(cudaEventCreate(&start_event_), "cudaEventCreate CUDA linear start");
    check(cudaEventCreate(&stop_event_), "cudaEventCreate CUDA linear stop");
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
    check(cudaEventRecord(start_event_), "cudaEventRecord CUDA linear start");
  }

  double stop() {
    if (stop_event_ == nullptr) {
      return 0.0;
    }
    check(cudaEventRecord(stop_event_), "cudaEventRecord CUDA linear stop");
    check(cudaEventSynchronize(stop_event_), "cudaEventSynchronize CUDA linear stop");
    float kernel_ms = 0.0F;
    check(cudaEventElapsedTime(&kernel_ms, start_event_, stop_event_), "cudaEventElapsedTime");
    return static_cast<double>(kernel_ms);
  }

 private:
  cudaEvent_t start_event_{};
  cudaEvent_t stop_event_{};
};

std::uint64_t checked_multiply(std::uint64_t left, std::uint64_t right,
                               const std::string& context) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::runtime_error("integer overflow while calculating " + context);
  }
  return left * right;
}

std::uint64_t ceil_div(std::uint64_t value, std::uint64_t divisor) {
  return (value + divisor - 1) / divisor;
}

std::size_t checked_to_size(std::uint64_t value, const std::string& context) {
  if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error(context + " is too large for this platform");
  }
  return static_cast<std::size_t>(value);
}

int choose_int8_rowwise_matvec_block_size(std::size_t output_count) {
  if (output_count <= 32) {
    return 32;
  }
  if (output_count <= 64) {
    return 64;
  }
  return 128;
}

constexpr int kInt8WarpSize = 32;
constexpr int kInt8WarpPerRowBlockSize = 128;
constexpr int kInt8HalfWarpPerRowBlockSize = 128;
// A 2,048-row decode projection only creates 16 blocks in the one-thread-per-row
// kernel.  Four warps per block supplies enough parallel work to occupy Pascal
// while retaining coalesced row-major DP4A loads.
constexpr std::size_t kInt8WarpPerRowMinRows = 1024;
constexpr std::size_t kInt8WarpPerRowDualMinRows = 1024;
// Qwen3.5 hybrid SSM alpha/beta use a narrow row count but a wide hidden
// vector (typically 32 x 2,560).  Four warp rows per block avoids serializing
// hundreds of DP4A operations in one thread for this specific geometry.
constexpr std::size_t kInt8WarpPerRowDualSmallWideMaxRows = 64;
constexpr std::uint64_t kInt8WarpPerRowDualSmallWideMinCols = 2048;
constexpr std::uint64_t kInt8WarpPerRowMinCols = 256;
constexpr std::size_t kInt8HalfWarpPerRowMinRows = 65536;

bool should_use_int8_warp_per_row_matvec(std::size_t output_count, std::uint64_t cols) {
  return output_count >= kInt8WarpPerRowMinRows && cols >= kInt8WarpPerRowMinCols &&
         (cols & 3U) == 0U;
}

bool should_use_int8_warp_per_row_dual_matvec(std::size_t output_count, std::uint64_t cols) {
  // Qwen3.5 hybrid SSM alpha/beta are two 16x1024 projections. A one-thread
  // row serializes 256 DP4A operations there; four warp rows per block keeps
  // enough lanes active while retaining coalesced row-major loads.
  const bool large_projection = output_count >= kInt8WarpPerRowDualMinRows;
  const bool small_1024_projection = cols == 1024 && output_count >= 4;
  const bool small_wide_projection =
      output_count <= kInt8WarpPerRowDualSmallWideMaxRows &&
      cols >= kInt8WarpPerRowDualSmallWideMinCols;
  return (large_projection || small_1024_projection || small_wide_projection) &&
         cols >= kInt8WarpPerRowMinCols && (cols & 3U) == 0U;
}

bool should_use_int8_half_warp_per_row_matvec(std::size_t output_count, std::uint64_t cols) {
  return output_count >= kInt8HalfWarpPerRowMinRows && cols == 1024;
}

bool should_use_int8_eighth_warp_per_row_matvec(std::size_t output_count, std::uint64_t cols) {
  (void)output_count;
  (void)cols;
  return false;
}

std::size_t bytes_for_f32_count(std::size_t count, const std::string& context) {
  if (count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    throw std::runtime_error(context + " byte count overflow");
  }
  return count * sizeof(float);
}

std::size_t bytes_for_i8_count(std::uint64_t count, const std::string& context) {
  return checked_to_size(count, context);
}

constexpr std::size_t kDeviceInputScaleBytes = sizeof(float);
constexpr std::size_t kDeviceInputScaleAndSumBytes = sizeof(float) + sizeof(std::int32_t);

std::size_t bytes_for_i4_rowwise(std::uint64_t rows, std::uint64_t cols,
                                 const std::string& context) {
  return checked_to_size(checked_multiply(rows, 2U * ceil_div(cols, 4U), context), context);
}

bool is_int4_rowwise_weight(const DeviceBuffer& values, std::uint64_t rows, std::uint64_t cols,
                            const std::string& context) {
  const auto int8_bytes = bytes_for_i8_count(checked_multiply(rows, cols, context), context);
  const auto int4_bytes = bytes_for_i4_rowwise(rows, cols, context);
  if (values.size_bytes() == int4_bytes) {
    return true;
  }
  if (values.size_bytes() >= int8_bytes) {
    return false;
  }
  throw std::runtime_error(context + " has neither packed INT4 nor INT8 rowwise storage");
}

struct KQuantLayout {
  const char* name;
  std::uint64_t block_elements;
  std::uint64_t block_bytes;
};

KQuantLayout kquant_layout(std::uint32_t ggml_type) {
  switch (ggml_type) {
    case 12:
      return KQuantLayout{"Q4_K", 256, 144};
    case 13:
      return KQuantLayout{"Q5_K", 256, 176};
    case 14:
      return KQuantLayout{"Q6_K", 256, 210};
    default:
      throw std::runtime_error(
          "CUDA kquant matvec currently supports only GGML Q4_K, Q5_K, and Q6_K");
  }
}

__device__ std::uint16_t load_le_u16_device(const std::uint8_t* data) {
  return static_cast<std::uint16_t>(data[0]) |
         static_cast<std::uint16_t>(static_cast<std::uint16_t>(data[1]) << 8U);
}

__device__ void get_scale_min_k4_device(unsigned int index, const std::uint8_t* scales,
                                        std::uint8_t& scale, std::uint8_t& min) {
  if (index < 4U) {
    scale = scales[index] & 63U;
    min = scales[index + 4U] & 63U;
    return;
  }

  scale =
      static_cast<std::uint8_t>((scales[index + 4U] & 0x0FU) | ((scales[index - 4U] >> 6U) << 4U));
  min = static_cast<std::uint8_t>((scales[index + 4U] >> 4U) | ((scales[index] >> 6U) << 4U));
}

__device__ float dequantize_q4_k_value_device(const std::uint8_t* encoded,
                                              std::uint64_t value_index) {
  constexpr std::uint64_t kBlockElements = 256;
  constexpr std::uint64_t kBlockBytes = 144;

  const auto block_index = value_index / kBlockElements;
  const auto block_offset = value_index - block_index * kBlockElements;
  const auto* base = encoded + block_index * kBlockBytes;
  const float d = __half2float(__ushort_as_half(load_le_u16_device(base)));
  const float dmin = __half2float(__ushort_as_half(load_le_u16_device(base + 2)));
  const auto* scales = base + 4;
  const auto* qs = base + 16;

  const auto group = block_offset / 64;
  const auto group_offset = block_offset - group * 64;
  const auto segment = group_offset / 32;
  const auto lane = group_offset - segment * 32;
  const auto scale_index = static_cast<unsigned int>(group * 2 + segment);
  const auto quant_byte = qs[group * 32 + lane];
  const auto quantized =
      segment == 0 ? static_cast<int>(quant_byte & 0x0FU) : static_cast<int>(quant_byte >> 4U);

  std::uint8_t scale = 0;
  std::uint8_t min = 0;
  get_scale_min_k4_device(scale_index, scales, scale, min);
  return d * static_cast<float>(scale) * static_cast<float>(quantized) -
         dmin * static_cast<float>(min);
}

__device__ float dequantize_q5_k_value_device(const std::uint8_t* encoded,
                                              std::uint64_t value_index) {
  constexpr std::uint64_t kBlockElements = 256;
  constexpr std::uint64_t kBlockBytes = 176;

  const auto block_index = value_index / kBlockElements;
  const auto block_offset = value_index - block_index * kBlockElements;
  const auto* base = encoded + block_index * kBlockBytes;
  const float d = __half2float(__ushort_as_half(load_le_u16_device(base)));
  const float dmin = __half2float(__ushort_as_half(load_le_u16_device(base + 2)));
  const auto* scales = base + 4;
  const auto* qh = base + 16;
  const auto* qs = base + 48;

  const auto group = block_offset / 64;
  const auto group_offset = block_offset - group * 64;
  const auto segment = group_offset / 32;
  const auto lane = group_offset - segment * 32;
  const auto scale_index = static_cast<unsigned int>(group * 2 + segment);
  const auto quant_byte = qs[group * 32 + lane];
  const auto low_bits =
      segment == 0 ? static_cast<int>(quant_byte & 0x0FU) : static_cast<int>(quant_byte >> 4U);
  const auto high_mask = static_cast<std::uint8_t>(1U << (group * 2 + segment));
  const auto quantized = low_bits + ((qh[lane] & high_mask) != 0 ? 16 : 0);

  std::uint8_t scale = 0;
  std::uint8_t min = 0;
  get_scale_min_k4_device(scale_index, scales, scale, min);
  return d * static_cast<float>(scale) * static_cast<float>(quantized) -
         dmin * static_cast<float>(min);
}

__device__ float dequantize_q6_k_value_device(const std::uint8_t* encoded,
                                              std::uint64_t value_index) {
  constexpr std::uint64_t kBlockElements = 256;
  constexpr std::uint64_t kBlockBytes = 210;

  const auto block_index = value_index / kBlockElements;
  const auto block_offset = value_index - block_index * kBlockElements;
  const auto* base = encoded + block_index * kBlockBytes;
  const auto* ql = base;
  const auto* qh = base + 128;
  const auto* scales = reinterpret_cast<const std::int8_t*>(base + 192);
  const float d = __half2float(__ushort_as_half(load_le_u16_device(base + 208)));

  const auto group = block_offset / 128;
  const auto group_offset = block_offset - group * 128;
  const auto segment = group_offset / 32;
  const auto lane = group_offset - segment * 32;
  const auto* ql_cursor = ql + group * 64;
  const auto* qh_cursor = qh + group * 32;
  const auto* scale_cursor = scales + group * 8;
  const auto scale_slot_base = lane / 16;

  int quantized = 0;
  int scale_slot = 0;
  switch (segment) {
    case 0:
      quantized =
          static_cast<int>((ql_cursor[lane] & 0x0FU) | (((qh_cursor[lane] >> 0U) & 3U) << 4U)) - 32;
      scale_slot = static_cast<int>(scale_slot_base);
      break;
    case 1:
      quantized = static_cast<int>((ql_cursor[lane + 32] & 0x0FU) |
                                   (((qh_cursor[lane] >> 2U) & 3U) << 4U)) -
                  32;
      scale_slot = static_cast<int>(scale_slot_base + 2);
      break;
    case 2:
      quantized =
          static_cast<int>((ql_cursor[lane] >> 4U) | (((qh_cursor[lane] >> 4U) & 3U) << 4U)) - 32;
      scale_slot = static_cast<int>(scale_slot_base + 4);
      break;
    default:
      quantized =
          static_cast<int>((ql_cursor[lane + 32] >> 4U) | (((qh_cursor[lane] >> 6U) & 3U) << 4U)) -
          32;
      scale_slot = static_cast<int>(scale_slot_base + 6);
      break;
  }

  return d * static_cast<float>(scale_cursor[scale_slot]) * static_cast<float>(quantized);
}

__device__ float dequantize_k_value_device(const std::uint8_t* encoded, std::uint32_t ggml_type,
                                           std::uint64_t value_index) {
  if (ggml_type == 12) {
    return dequantize_q4_k_value_device(encoded, value_index);
  }
  if (ggml_type == 13) {
    return dequantize_q5_k_value_device(encoded, value_index);
  }
  return dequantize_q6_k_value_device(encoded, value_index);
}

__global__ void kquant_matvec_kernel(const std::uint8_t* encoded, std::uint32_t ggml_type,
                                     std::uint64_t cols, float* output, std::size_t output_count,
                                     const float* input) {
  const auto row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= output_count) {
    return;
  }

  float sum = 0.0F;
  const auto row_base = static_cast<std::uint64_t>(row) * cols;
  for (std::uint64_t col = 0; col < cols; ++col) {
    sum += dequantize_k_value_device(encoded, ggml_type, row_base + col) * input[col];
  }
  output[row] = sum;
}

__global__ void kquant_extract_row_kernel(const std::uint8_t* encoded, std::uint32_t ggml_type,
                                          std::uint64_t cols, std::uint64_t row_index,
                                          float* output) {
  const auto col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= cols) {
    return;
  }
  output[col] = dequantize_k_value_device(encoded, ggml_type, row_index * cols + col);
}

__global__ void int8_rowwise_extract_row_kernel(const std::int8_t* weight_values,
                                                 const float* row_scales,
                                                 std::uint64_t cols,
                                                 std::uint64_t row_index, float* output) {
  const auto col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= cols) {
    return;
  }
  const auto row_base = row_index * cols;
  output[col] = static_cast<float>(weight_values[row_base + col]) * row_scales[row_index];
}

__global__ void int8_rowwise_extract_rows_kernel(const std::int8_t* weight_values,
                                                  const float* row_scales,
                                                  const std::uint64_t* row_indices,
                                                  std::uint64_t cols, std::uint64_t batch,
                                                  float* output) {
  const auto index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= batch * cols) return;
  const auto token = index / cols;
  const auto col = index % cols;
  const auto row = row_indices[token];
  output[index] = static_cast<float>(weight_values[row * cols + col]) * row_scales[row];
}

__global__ void int8_rowwise_matvec_kernel(const std::int8_t* weight_values,
                                           const float* row_scales, std::uint64_t cols,
                                           const std::int8_t* input_values, float input_scale,
                                           const float* device_input_scale, float* output,
                                           std::size_t output_count) {
  const auto row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= output_count) {
    return;
  }

  std::int32_t accumulator = 0;
  const auto row_base = static_cast<std::uint64_t>(row) * cols;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  if ((cols & 3U) == 0U) {
    const auto vector_count = cols / 4U;
    const auto* weight_vector = reinterpret_cast<const int*>(weight_values + row_base);
    const auto* input_vector = reinterpret_cast<const int*>(input_values);
    for (std::uint64_t index = 0; index < vector_count; ++index) {
      accumulator = __dp4a(weight_vector[index], input_vector[index], accumulator);
    }
  } else {
    for (std::uint64_t col = 0; col < cols; ++col) {
      accumulator += static_cast<std::int32_t>(weight_values[row_base + col]) *
                     static_cast<std::int32_t>(input_values[col]);
    }
  }
#else
  for (std::uint64_t col = 0; col < cols; ++col) {
    accumulator += static_cast<std::int32_t>(weight_values[row_base + col]) *
                   static_cast<std::int32_t>(input_values[col]);
  }
#endif
  const auto scale = device_input_scale == nullptr ? input_scale : device_input_scale[0];
  output[row] = static_cast<float>(accumulator) * row_scales[row] * scale;
}

// cuBLAS stores the INT32 product as column-major [rows, batch]. This kernel
// converts it to Cubulate's token-major [batch, rows] F32 contract and applies
// both rowwise weight and per-token activation scales.
__global__ void int8_rowwise_batched_postscale_kernel(
    const std::int32_t* accumulator, const float* row_scales, const float* input_scales,
    std::uint64_t batch, std::uint64_t rows, float* output) {
  // Accumulator and token-major output are contiguous in the row dimension.
  // Map rows to x so each warp performs coalesced loads/stores.
  const auto row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto token = static_cast<std::uint64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (token >= batch || row >= rows) {
    return;
  }
  const auto cublas_index = row + token * rows;
  output[token * rows + row] = static_cast<float>(accumulator[cublas_index]) * row_scales[row] *
                               input_scales[token];
}

__global__ void int8_rowwise_batched_postscale_add_kernel(
    const std::int32_t* accumulator, const float* row_scales, const float* input_scales,
    const float* residual, std::uint64_t batch, std::uint64_t rows, float* output) {
  const auto row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto token = static_cast<std::uint64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (token >= batch || row >= rows) return;
  const auto index = row + token * rows;
  const float projected = static_cast<float>(accumulator[index]) * row_scales[row] *
                          input_scales[token];
  output[index] = residual[index] + projected;
}

__device__ inline std::int8_t linear_quantize_symmetric_to_i8(float value, float scale) {
  const float scaled = value / scale;
  const float rounded = scaled >= 0.0F ? floorf(scaled + 0.5F) : ceilf(scaled - 0.5F);
  return static_cast<std::int8_t>(fminf(127.0F, fmaxf(-127.0F, rounded)));
}

// Fused post-processing for the hybrid SSM output.  The GEMM remains in the
// INT32 accumulator, so this kernel can perform residual add, RMSNorm and
// token-wise quantization without materializing an intermediate F32 tensor.
__global__ void int8_rowwise_batched_postscale_add_rmsnorm_quantize_kernel(
    const std::int32_t* accumulator, const float* row_scales, const float* input_scales,
    const float* residual, const float* norm_weight, std::int8_t* quantized_output,
    float* quantized_scales, std::uint64_t batch, std::uint64_t rows, float epsilon) {
  extern __shared__ float partial_values[];
  const auto token = static_cast<std::uint64_t>(blockIdx.x);
  if (token >= batch) return;
  const auto base = token * rows;
  float sum = 0.0F;
  for (std::uint64_t row = threadIdx.x; row < rows; row += blockDim.x) {
    const auto index = base + row;
    const float projected = static_cast<float>(accumulator[row + token * rows]) *
                            row_scales[row] * input_scales[token];
    const float value = residual[index] + projected;
    sum += value * value;
  }
  partial_values[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride)
      partial_values[threadIdx.x] += partial_values[threadIdx.x + stride];
    __syncthreads();
  }
  const float inv_rms = rsqrtf(partial_values[0] / static_cast<float>(rows) + epsilon);
  float local_max_abs = 0.0F;
  for (std::uint64_t row = threadIdx.x; row < rows; row += blockDim.x) {
    const auto index = base + row;
    const float projected = static_cast<float>(accumulator[row + token * rows]) *
                            row_scales[row] * input_scales[token];
    const float normalized = (residual[index] + projected) * inv_rms * norm_weight[row];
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
    quantized_scales[token] = partial_values[0] == 0.0F ? 1.0F : partial_values[0] / 127.0F;
  __syncthreads();
  const float scale = quantized_scales[token];
  for (std::uint64_t row = threadIdx.x; row < rows; row += blockDim.x) {
    const auto index = base + row;
    const float projected = static_cast<float>(accumulator[row + token * rows]) *
                            row_scales[row] * input_scales[token];
    const float normalized = (residual[index] + projected) * inv_rms * norm_weight[row];
    quantized_output[index] = linear_quantize_symmetric_to_i8(normalized, scale);
  }
}


__global__ void int8_rowwise_batched_postscale_scatter4_kernel(
    const std::int32_t* accumulator, const float* row_scales, const float* input_scales,
    std::uint64_t batch, std::uint64_t first_rows, std::uint64_t second_rows,
    std::uint64_t third_rows, std::uint64_t fourth_rows, float* first_output,
    float* second_output, float* third_output, float* fourth_output) {
  const auto rows = first_rows + second_rows + third_rows + fourth_rows;
  const auto row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto token = static_cast<std::uint64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (token >= batch || row >= rows) return;
  const float value = static_cast<float>(accumulator[row + token * rows]) * row_scales[row] *
                      input_scales[token];
  if (row < first_rows) {
    first_output[token * first_rows + row] = value;
  } else if (row < first_rows + second_rows) {
    second_output[token * second_rows + row - first_rows] = value;
  } else if (row < first_rows + second_rows + third_rows) {
    third_output[token * third_rows + row - first_rows - second_rows] = value;
  } else {
    fourth_output[token * fourth_rows + row - first_rows - second_rows - third_rows] = value;
  }
}

__global__ void int8_rowwise_batched_postscale_scatter3_kernel(
    const std::int32_t* accumulator, const float* row_scales, const float* input_scales,
    std::uint64_t batch, std::uint64_t first_rows, std::uint64_t second_rows,
    std::uint64_t third_rows, float* first_output, float* second_output, float* third_output) {
  const auto rows = first_rows + second_rows + third_rows;
  const auto row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto token = static_cast<std::uint64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (token >= batch || row >= rows) return;
  const float value = static_cast<float>(accumulator[row + token * rows]) * row_scales[row] *
                      input_scales[token];
  if (row < first_rows) {
    first_output[token * first_rows + row] = value;
  } else if (row < first_rows + second_rows) {
    second_output[token * second_rows + row - first_rows] = value;
  } else {
    third_output[token * third_rows + row - first_rows - second_rows] = value;
  }
}

__global__ void int8_rowwise_batched_postscale_scatter2_kernel(
    const std::int32_t* accumulator, const float* row_scales, const float* input_scales,
    std::uint64_t batch, std::uint64_t first_rows, std::uint64_t second_rows,
    float* first_output, float* second_output) {
  const auto rows = first_rows + second_rows;
  const auto row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto token = static_cast<std::uint64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (token >= batch || row >= rows) return;
  const float value = static_cast<float>(accumulator[row + token * rows]) * row_scales[row] *
                      input_scales[token];
  if (row < first_rows) {
    first_output[token * first_rows + row] = value;
  } else {
    second_output[token * second_rows + row - first_rows] = value;
  }
}

__device__ inline std::int8_t quantize_silu_fused_i8(float value, float scale) {
  const float scaled = value / scale;
  const float rounded = scaled >= 0.0F ? floorf(scaled + 0.5F) : ceilf(scaled - 0.5F);
  return static_cast<std::int8_t>(fminf(127.0F, fmaxf(-127.0F, rounded)));
}

// The accumulator is column-major [rows, batch]. One block owns one token,
// so gate/up rows are read coalesced in both reduction and quantization. The
// product is recomputed for the second pass to avoid a large F32 temporary.
__global__ void int8_rowwise_batched_postscale_scatter2_silu_quantize_kernel(
    const std::int32_t* accumulator, const float* row_scales, const float* input_scales,
    std::uint64_t batch, std::uint64_t rows, std::uint64_t first_rows,
    std::int8_t* fused_output, float* fused_scales) {
  const auto token = static_cast<std::uint64_t>(blockIdx.x);
  if (token >= batch) return;
  extern __shared__ float partial[];
  const float input_scale = input_scales[token];
  float local_max = 0.0F;
  for (std::uint64_t row = threadIdx.x; row < first_rows; row += blockDim.x) {
    const auto gate_acc = accumulator[row + token * rows];
    const auto up_acc = accumulator[(first_rows + row) + token * rows];
    const float gate = static_cast<float>(gate_acc) * row_scales[row] * input_scale;
    const float up = static_cast<float>(up_acc) * row_scales[first_rows + row] * input_scale;
    const float value = gate / (1.0F + expf(-gate)) * up;
    local_max = fmaxf(local_max, fabsf(value));
  }
  partial[threadIdx.x] = local_max;
  __syncthreads();
  for (unsigned int stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
    if (threadIdx.x < stride)
      partial[threadIdx.x] = fmaxf(partial[threadIdx.x], partial[threadIdx.x + stride]);
    __syncthreads();
  }
  const float scale = partial[0] == 0.0F ? 1.0F : partial[0] / 127.0F;
  if (threadIdx.x == 0) fused_scales[token] = scale;
  __syncthreads();
  for (std::uint64_t row = threadIdx.x; row < first_rows; row += blockDim.x) {
    const auto gate_acc = accumulator[row + token * rows];
    const auto up_acc = accumulator[(first_rows + row) + token * rows];
    const float gate = static_cast<float>(gate_acc) * row_scales[row] * input_scale;
    const float up = static_cast<float>(up_acc) * row_scales[first_rows + row] * input_scale;
    const float value = gate / (1.0F + expf(-gate)) * up;
    fused_output[token * first_rows + row] = quantize_silu_fused_i8(value, scale);
  }
}

__global__ void int8_rowwise_warp_per_row_matvec_kernel(const std::int8_t* weight_values,
                                                        const float* row_scales, std::uint64_t cols,
                                                        const std::int8_t* input_values,
                                                        float input_scale,
                                                        const float* device_input_scale,
                                                        float* output, std::size_t output_count) {
  const auto lane = threadIdx.x & (kInt8WarpSize - 1);
  const auto warps_per_block = blockDim.x / kInt8WarpSize;
  const auto row =
      static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(warps_per_block) +
      static_cast<std::size_t>(threadIdx.x / kInt8WarpSize);
  if (row >= output_count) {
    return;
  }

  std::int32_t accumulator = 0;
  const auto row_base = static_cast<std::uint64_t>(row) * cols;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  const auto vector_count = cols / 4U;
  const auto* weight_vector = reinterpret_cast<const int*>(weight_values + row_base);
  const auto* input_vector = reinterpret_cast<const int*>(input_values);
  for (std::uint64_t index = static_cast<std::uint64_t>(lane); index < vector_count;
       index += kInt8WarpSize) {
    accumulator = __dp4a(weight_vector[index], input_vector[index], accumulator);
  }
#else
  for (std::uint64_t col = static_cast<std::uint64_t>(lane); col < cols; col += kInt8WarpSize) {
    accumulator += static_cast<std::int32_t>(weight_values[row_base + col]) *
                   static_cast<std::int32_t>(input_values[col]);
  }
#endif

  for (int offset = kInt8WarpSize / 2; offset > 0; offset /= 2) {
    accumulator += __shfl_down_sync(0xFFFFFFFFU, accumulator, offset);
  }
  if (lane == 0) {
    const auto scale = device_input_scale == nullptr ? input_scale : device_input_scale[0];
    output[row] = static_cast<float>(accumulator) * row_scales[row] * scale;
  }
}

__global__ void int8_rowwise_matvec_add_kernel(const std::int8_t* weight_values,
                                                const float* row_scales, std::uint64_t cols,
                                                const std::int8_t* input_values,
                                                const float* input_scale, const float* addend,
                                                float* output, std::size_t output_count) {
  const auto row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= output_count) {
    return;
  }

  std::int32_t accumulator = 0;
  const auto row_base = static_cast<std::uint64_t>(row) * cols;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  if ((cols & 3U) == 0U) {
    const auto vector_count = cols / 4U;
    const auto* weight_vector = reinterpret_cast<const int*>(weight_values + row_base);
    const auto* input_vector = reinterpret_cast<const int*>(input_values);
    for (std::uint64_t index = 0; index < vector_count; ++index) {
      accumulator = __dp4a(weight_vector[index], input_vector[index], accumulator);
    }
  } else {
    for (std::uint64_t col = 0; col < cols; ++col) {
      accumulator += static_cast<std::int32_t>(weight_values[row_base + col]) *
                     static_cast<std::int32_t>(input_values[col]);
    }
  }
#else
  for (std::uint64_t col = 0; col < cols; ++col) {
    accumulator += static_cast<std::int32_t>(weight_values[row_base + col]) *
                   static_cast<std::int32_t>(input_values[col]);
  }
#endif
  const float projection = static_cast<float>(accumulator) * row_scales[row] * input_scale[0];
  output[row] = __fadd_rn(projection, addend[row]);
}

__global__ void int8_rowwise_warp_per_row_matvec_add_kernel(
    const std::int8_t* weight_values, const float* row_scales, std::uint64_t cols,
    const std::int8_t* input_values, const float* input_scale, const float* addend,
    float* output, std::size_t output_count) {
  const auto lane = threadIdx.x & (kInt8WarpSize - 1);
  const auto warps_per_block = blockDim.x / kInt8WarpSize;
  const auto row =
      static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(warps_per_block) +
      static_cast<std::size_t>(threadIdx.x / kInt8WarpSize);
  if (row >= output_count) {
    return;
  }

  std::int32_t accumulator = 0;
  const auto row_base = static_cast<std::uint64_t>(row) * cols;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  const auto vector_count = cols / 4U;
  const auto* weight_vector = reinterpret_cast<const int*>(weight_values + row_base);
  const auto* input_vector = reinterpret_cast<const int*>(input_values);
  for (std::uint64_t index = static_cast<std::uint64_t>(lane); index < vector_count;
       index += kInt8WarpSize) {
    accumulator = __dp4a(weight_vector[index], input_vector[index], accumulator);
  }
#else
  for (std::uint64_t col = static_cast<std::uint64_t>(lane); col < cols; col += kInt8WarpSize) {
    accumulator += static_cast<std::int32_t>(weight_values[row_base + col]) *
                   static_cast<std::int32_t>(input_values[col]);
  }
#endif

  for (int offset = kInt8WarpSize / 2; offset > 0; offset /= 2) {
    accumulator += __shfl_down_sync(0xFFFFFFFFU, accumulator, offset);
  }
  if (lane == 0) {
    const float projection = static_cast<float>(accumulator) * row_scales[row] * input_scale[0];
    output[row] = __fadd_rn(projection, addend[row]);
  }
}

__global__ void int8_rowwise_half_warp_per_row_matvec_kernel(
    const std::int8_t* weight_values, const float* row_scales, std::uint64_t cols,
    const std::int8_t* input_values, float input_scale, const float* device_input_scale,
    float* output, std::size_t output_count) {
  constexpr int kLanesPerRow = 16;
  const auto lane = threadIdx.x & (kLanesPerRow - 1);
  const auto rows_per_block = blockDim.x / kLanesPerRow;
  const auto row = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(rows_per_block) +
                   static_cast<std::size_t>(threadIdx.x / kLanesPerRow);
  if (row >= output_count) {
    return;
  }

  std::int32_t accumulator = 0;
  const auto row_base = static_cast<std::uint64_t>(row) * cols;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  const auto vector_count = cols / 4U;
  const auto* weight_vector = reinterpret_cast<const int*>(weight_values + row_base);
  const auto* input_vector = reinterpret_cast<const int*>(input_values);
  for (std::uint64_t index = static_cast<std::uint64_t>(lane); index < vector_count;
       index += kLanesPerRow) {
    accumulator = __dp4a(weight_vector[index], input_vector[index], accumulator);
  }
#else
  for (std::uint64_t col = static_cast<std::uint64_t>(lane); col < cols; col += kLanesPerRow) {
    accumulator += static_cast<std::int32_t>(weight_values[row_base + col]) *
                   static_cast<std::int32_t>(input_values[col]);
  }
#endif
  for (int offset = kLanesPerRow / 2; offset > 0; offset /= 2) {
    accumulator += __shfl_down_sync(0xFFFFFFFFU, accumulator, offset, kLanesPerRow);
  }
  if (lane == 0) {
    const auto scale = device_input_scale == nullptr ? input_scale : device_input_scale[0];
    output[row] = static_cast<float>(accumulator) * row_scales[row] * scale;
  }
}

__global__ void int8_rowwise_eighth_warp_per_row_matvec_kernel(
    const std::int8_t* weight_values, const float* row_scales, std::uint64_t cols,
    const std::int8_t* input_values, float input_scale, const float* device_input_scale,
    float* output, std::size_t output_count) {
  constexpr int kLanesPerRow = 8;
  const auto lane = threadIdx.x & (kLanesPerRow - 1);
  const auto rows_per_block = blockDim.x / kLanesPerRow;
  const auto row = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(rows_per_block) +
                   static_cast<std::size_t>(threadIdx.x / kLanesPerRow);
  if (row >= output_count) {
    return;
  }

  std::int32_t accumulator = 0;
  const auto row_base = static_cast<std::uint64_t>(row) * cols;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  const auto vector_count = cols / 4U;
  const auto* weight_vector = reinterpret_cast<const int*>(weight_values + row_base);
  const auto* input_vector = reinterpret_cast<const int*>(input_values);
  for (std::uint64_t index = static_cast<std::uint64_t>(lane); index < vector_count;
       index += kLanesPerRow) {
    accumulator = __dp4a(weight_vector[index], input_vector[index], accumulator);
  }
#else
  for (std::uint64_t col = static_cast<std::uint64_t>(lane); col < cols; col += kLanesPerRow) {
    accumulator += static_cast<std::int32_t>(weight_values[row_base + col]) *
                   static_cast<std::int32_t>(input_values[col]);
  }
#endif
  for (int offset = kLanesPerRow / 2; offset > 0; offset /= 2) {
    accumulator += __shfl_down_sync(0xFFFFFFFFU, accumulator, offset, kLanesPerRow);
  }
  if (lane == 0) {
    const auto scale = device_input_scale == nullptr ? input_scale : device_input_scale[0];
    output[row] = static_cast<float>(accumulator) * row_scales[row] * scale;
  }
}

__device__ __forceinline__ std::int32_t unpack_signed_int4(std::uint8_t packed, bool high_nibble) {
  const auto nibble =
      static_cast<std::int32_t>(high_nibble ? (packed >> 4U) & 0x0FU : packed & 0x0FU);
  return (nibble ^ 0x8) - 0x8;
}

__device__ __forceinline__ std::int32_t unpack_signed_int4_interleaved(const std::uint8_t* values,
                                                                       std::uint64_t row_base,
                                                                       std::uint64_t col) {
  const auto packed_col = 2U * (col / 4U) + (col & 1U);
  return unpack_signed_int4(values[row_base + packed_col], (col & 2U) != 0U);
}

__device__ __forceinline__ int unpack_signed_int4x4(std::uint16_t packed) {
  // Packed groups store lanes 0/2 and 1/3 in adjacent bytes. This places the
  // four nibbles into byte lanes with two masks, one shift, and one OR.
  const auto nibbles = static_cast<unsigned int>(packed);
  const auto byte_lanes = (nibbles & 0x0F0FU) | ((nibbles & 0xF0F0U) << 12U);
  return static_cast<int>(__vsub4(byte_lanes ^ 0x08080808U, 0x08080808U));
}

__device__ __forceinline__ int unpack_offset_int4x4(std::uint16_t packed) {
  // Signed INT4 values are stored as two's-complement nibbles. XORing their
  // sign bit produces the positive offset-binary representation w + 8, so
  // DP4A can consume it directly and the row can subtract 8 * sum(x) once.
  const auto nibbles = static_cast<unsigned int>(packed);
  const auto byte_lanes = (nibbles & 0x0F0FU) | ((nibbles & 0xF0F0U) << 12U);
  return static_cast<int>(byte_lanes ^ 0x08080808U);
}

constexpr int kInt8RowwiseRepackToInt4BlockSize = 256;

__device__ __forceinline__ int quantize_int8_value_to_int4(std::int8_t value, float source_scale,
                                                           float packed_scale) {
  const auto normalized = static_cast<float>(value) * source_scale / packed_scale;
  const auto rounded = normalized >= 0.0F ? static_cast<int>(floorf(normalized + 0.5F))
                                          : static_cast<int>(ceilf(normalized - 0.5F));
  return rounded < -7 ? -7 : (rounded > 7 ? 7 : rounded);
}

// The output format stores lanes 0/2 in the first byte and lanes 1/3 in the
// second byte. It deliberately matches the CPU reference packer.
__global__ void int8_rowwise_repack_to_int4_kernel(const std::int8_t* source_values,
                                                   const float* source_row_scales,
                                                   std::uint64_t rows, std::uint64_t cols,
                                                   std::int8_t* packed_values,
                                                   float* packed_row_scales) {
  const auto row = static_cast<std::uint64_t>(blockIdx.x);
  if (row >= rows) {
    return;
  }

  const auto thread = threadIdx.x;
  const auto row_offset = row * cols;
  int local_max_abs = 0;
  for (std::uint64_t col = static_cast<std::uint64_t>(thread); col < cols;
       col += static_cast<std::uint64_t>(blockDim.x)) {
    const auto value = static_cast<int>(source_values[row_offset + col]);
    const auto magnitude = value < 0 ? -value : value;
    local_max_abs = local_max_abs > magnitude ? local_max_abs : magnitude;
  }

  __shared__ int max_abs_values[kInt8RowwiseRepackToInt4BlockSize];
  __shared__ float packed_scale;
  max_abs_values[thread] = local_max_abs;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (thread < stride) {
      const auto other = max_abs_values[thread + stride];
      max_abs_values[thread] = max_abs_values[thread] > other ? max_abs_values[thread] : other;
    }
    __syncthreads();
  }
  if (thread == 0) {
    packed_scale = max_abs_values[0] == 0
                       ? 1.0F
                       : static_cast<float>(max_abs_values[0]) * source_row_scales[row] / 7.0F;
    packed_row_scales[row] = packed_scale;
  }
  __syncthreads();

  const auto packed_groups = (cols + 3U) / 4U;
  const auto packed_row_offset = row * packed_groups * 2U;
  const auto source_scale = source_row_scales[row];
  for (std::uint64_t group = static_cast<std::uint64_t>(thread); group < packed_groups;
       group += static_cast<std::uint64_t>(blockDim.x)) {
    const auto col = group * 4U;
    const auto quantized_0 = col < cols
                                 ? quantize_int8_value_to_int4(source_values[row_offset + col],
                                                               source_scale, packed_scale)
                                 : 0;
    const auto quantized_1 = col + 1U < cols
                                 ? quantize_int8_value_to_int4(source_values[row_offset + col + 1U],
                                                               source_scale, packed_scale)
                                 : 0;
    const auto quantized_2 = col + 2U < cols
                                 ? quantize_int8_value_to_int4(source_values[row_offset + col + 2U],
                                                               source_scale, packed_scale)
                                 : 0;
    const auto quantized_3 = col + 3U < cols
                                 ? quantize_int8_value_to_int4(source_values[row_offset + col + 3U],
                                                               source_scale, packed_scale)
                                 : 0;
    const auto first_byte =
        static_cast<std::uint8_t>((quantized_0 & 0x0F) | ((quantized_2 & 0x0F) << 4U));
    const auto second_byte =
        static_cast<std::uint8_t>((quantized_1 & 0x0F) | ((quantized_3 & 0x0F) << 4U));
    packed_values[packed_row_offset + group * 2U] = static_cast<std::int8_t>(first_byte);
    packed_values[packed_row_offset + group * 2U + 1U] = static_cast<std::int8_t>(second_byte);
  }
}

template <bool kOffsetBinary>
__global__ void int4_rowwise_matvec_kernel(const std::int8_t* packed_weight_values,
                                           const float* row_scales, std::uint64_t cols,
                                           const std::int8_t* input_values, float input_scale,
                                           const float* device_input_scale,
                                           const std::int32_t* device_input_sum, float* output,
                                           std::size_t output_count) {
  const auto row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= output_count) {
    return;
  }

  std::int32_t accumulator = 0;
  const auto row_bytes = 2U * ((cols + 3U) / 4U);
  const auto row_base = static_cast<std::uint64_t>(row) * row_bytes;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  if ((cols & 3U) == 0U) {
    const auto vector_count = cols / 4U;
    const auto* input_vector = reinterpret_cast<const int*>(input_values);
    const auto* weight_vector =
        reinterpret_cast<const std::uint16_t*>(packed_weight_values + row_base);
    for (std::uint64_t index = 0; index < vector_count; ++index) {
      const auto weights = kOffsetBinary ? unpack_offset_int4x4(weight_vector[index])
                                         : unpack_signed_int4x4(weight_vector[index]);
      accumulator = __dp4a(weights, input_vector[index], accumulator);
    }
  } else
#endif
  {
    const auto* weights = reinterpret_cast<const std::uint8_t*>(packed_weight_values);
    for (std::uint64_t col = 0; col < cols; ++col) {
      accumulator += unpack_signed_int4_interleaved(weights, row_base, col) *
                     static_cast<std::int32_t>(input_values[col]);
    }
  }
  if constexpr (kOffsetBinary) {
    accumulator -= 8 * device_input_sum[0];
  }
  const auto scale = device_input_scale == nullptr ? input_scale : device_input_scale[0];
  output[row] = static_cast<float>(accumulator) * row_scales[row] * scale;
}

template <bool kOffsetBinary>
__global__ void int4_rowwise_warp_per_row_matvec_kernel(
    const std::int8_t* packed_weight_values, const float* row_scales, std::uint64_t cols,
    const std::int8_t* input_values, float input_scale, const float* device_input_scale,
    const std::int32_t* device_input_sum, float* output, std::size_t output_count) {
  const auto lane = threadIdx.x & (kInt8WarpSize - 1);
  const auto warps_per_block = blockDim.x / kInt8WarpSize;
  const auto row =
      static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(warps_per_block) +
      static_cast<std::size_t>(threadIdx.x / kInt8WarpSize);
  if (row >= output_count) {
    return;
  }

  std::int32_t accumulator = 0;
  const auto row_bytes = 2U * ((cols + 3U) / 4U);
  const auto row_base = static_cast<std::uint64_t>(row) * row_bytes;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  if ((cols & 3U) == 0U) {
    const auto vector_count = cols / 4U;
    const auto* input_vector = reinterpret_cast<const int*>(input_values);
    const auto* weight_vector =
        reinterpret_cast<const std::uint16_t*>(packed_weight_values + row_base);
    for (std::uint64_t index = static_cast<std::uint64_t>(lane); index < vector_count;
         index += kInt8WarpSize) {
      const auto weights = kOffsetBinary ? unpack_offset_int4x4(weight_vector[index])
                                         : unpack_signed_int4x4(weight_vector[index]);
      accumulator = __dp4a(weights, input_vector[index], accumulator);
    }
  } else
#endif
  {
    const auto* weights = reinterpret_cast<const std::uint8_t*>(packed_weight_values);
    for (std::uint64_t col = static_cast<std::uint64_t>(lane); col < cols; col += kInt8WarpSize) {
      accumulator += unpack_signed_int4_interleaved(weights, row_base, col) *
                     static_cast<std::int32_t>(input_values[col]);
    }
  }
  for (int offset = kInt8WarpSize / 2; offset > 0; offset /= 2) {
    accumulator += __shfl_down_sync(0xFFFFFFFFU, accumulator, offset);
  }
  if (lane == 0) {
    if constexpr (kOffsetBinary) {
      accumulator -= 8 * device_input_sum[0];
    }
    const auto scale = device_input_scale == nullptr ? input_scale : device_input_scale[0];
    output[row] = static_cast<float>(accumulator) * row_scales[row] * scale;
  }
}

template <bool kOffsetBinary>
__global__ void int4_rowwise_prefix_dual_matvec_kernel(
    const std::int8_t* first_weight_values, const float* first_row_scales, std::uint64_t first_rows,
    const std::int8_t* second_weight_values, const float* second_row_scales,
    std::uint64_t second_rows, std::uint64_t cols, const std::int8_t* input_values,
    float input_scale, const float* device_input_scale, const std::int32_t* device_input_sum,
    float* first_output, float* second_output) {
  const auto row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= first_rows) {
    return;
  }

  std::int32_t first_accumulator = 0;
  std::int32_t second_accumulator = 0;
  const auto row_bytes = 2U * ((cols + 3U) / 4U);
  const auto row_base = row * row_bytes;
  const auto has_second = row < second_rows;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  if ((cols & 3U) == 0U) {
    const auto vector_count = cols / 4U;
    const auto* first_weight_vector =
        reinterpret_cast<const std::uint16_t*>(first_weight_values + row_base);
    const auto* input_vector = reinterpret_cast<const int*>(input_values);
    if (has_second) {
      const auto* second_weight_vector =
          reinterpret_cast<const std::uint16_t*>(second_weight_values + row_base);
      for (std::uint64_t index = 0; index < vector_count; ++index) {
        const auto input_chunk = input_vector[index];
        const auto first_weights = kOffsetBinary ? unpack_offset_int4x4(first_weight_vector[index])
                                                 : unpack_signed_int4x4(first_weight_vector[index]);
        const auto second_weights = kOffsetBinary
                                        ? unpack_offset_int4x4(second_weight_vector[index])
                                        : unpack_signed_int4x4(second_weight_vector[index]);
        first_accumulator = __dp4a(first_weights, input_chunk, first_accumulator);
        second_accumulator = __dp4a(second_weights, input_chunk, second_accumulator);
      }
    } else {
      for (std::uint64_t index = 0; index < vector_count; ++index) {
        const auto first_weights = kOffsetBinary ? unpack_offset_int4x4(first_weight_vector[index])
                                                 : unpack_signed_int4x4(first_weight_vector[index]);
        first_accumulator = __dp4a(first_weights, input_vector[index], first_accumulator);
      }
    }
  } else
#endif
  {
    const auto* first_weights = reinterpret_cast<const std::uint8_t*>(first_weight_values);
    const auto* second_weights = reinterpret_cast<const std::uint8_t*>(second_weight_values);
    for (std::uint64_t col = 0; col < cols; ++col) {
      const auto input_value = static_cast<std::int32_t>(input_values[col]);
      first_accumulator +=
          unpack_signed_int4_interleaved(first_weights, row_base, col) * input_value;
      if (has_second) {
        second_accumulator +=
            unpack_signed_int4_interleaved(second_weights, row_base, col) * input_value;
      }
    }
  }
  if constexpr (kOffsetBinary) {
    first_accumulator -= 8 * device_input_sum[0];
    if (has_second) {
      second_accumulator -= 8 * device_input_sum[0];
    }
  }
  const auto scale = device_input_scale == nullptr ? input_scale : device_input_scale[0];
  first_output[row] = static_cast<float>(first_accumulator) * first_row_scales[row] * scale;
  if (has_second) {
    second_output[row] = static_cast<float>(second_accumulator) * second_row_scales[row] * scale;
  }
}

template <bool kOffsetBinary>
__global__ void int4_rowwise_warp_per_row_prefix_dual_matvec_kernel(
    const std::int8_t* first_weight_values, const float* first_row_scales, std::uint64_t first_rows,
    const std::int8_t* second_weight_values, const float* second_row_scales,
    std::uint64_t second_rows, std::uint64_t cols, const std::int8_t* input_values,
    float input_scale, const float* device_input_scale, const std::int32_t* device_input_sum,
    float* first_output, float* second_output) {
  const auto lane = threadIdx.x & (kInt8WarpSize - 1);
  const auto warps_per_block = blockDim.x / kInt8WarpSize;
  const auto row = static_cast<std::uint64_t>(blockIdx.x) * warps_per_block +
                   static_cast<std::uint64_t>(threadIdx.x / kInt8WarpSize);
  if (row >= first_rows) {
    return;
  }

  std::int32_t first_accumulator = 0;
  std::int32_t second_accumulator = 0;
  const auto row_bytes = 2U * ((cols + 3U) / 4U);
  const auto row_base = row * row_bytes;
  const auto has_second = row < second_rows;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  if ((cols & 3U) == 0U) {
    const auto vector_count = cols / 4U;
    const auto* first_weight_vector =
        reinterpret_cast<const std::uint16_t*>(first_weight_values + row_base);
    const auto* input_vector = reinterpret_cast<const int*>(input_values);
    if (has_second) {
      const auto* second_weight_vector =
          reinterpret_cast<const std::uint16_t*>(second_weight_values + row_base);
      for (std::uint64_t index = static_cast<std::uint64_t>(lane); index < vector_count;
           index += kInt8WarpSize) {
        const auto input_chunk = input_vector[index];
        const auto first_weights = kOffsetBinary ? unpack_offset_int4x4(first_weight_vector[index])
                                                 : unpack_signed_int4x4(first_weight_vector[index]);
        const auto second_weights = kOffsetBinary
                                        ? unpack_offset_int4x4(second_weight_vector[index])
                                        : unpack_signed_int4x4(second_weight_vector[index]);
        first_accumulator = __dp4a(first_weights, input_chunk, first_accumulator);
        second_accumulator = __dp4a(second_weights, input_chunk, second_accumulator);
      }
    } else {
      for (std::uint64_t index = static_cast<std::uint64_t>(lane); index < vector_count;
           index += kInt8WarpSize) {
        const auto first_weights = kOffsetBinary ? unpack_offset_int4x4(first_weight_vector[index])
                                                 : unpack_signed_int4x4(first_weight_vector[index]);
        first_accumulator = __dp4a(first_weights, input_vector[index], first_accumulator);
      }
    }
  } else
#endif
  {
    const auto* first_weights = reinterpret_cast<const std::uint8_t*>(first_weight_values);
    const auto* second_weights = reinterpret_cast<const std::uint8_t*>(second_weight_values);
    for (std::uint64_t col = static_cast<std::uint64_t>(lane); col < cols; col += kInt8WarpSize) {
      const auto input_value = static_cast<std::int32_t>(input_values[col]);
      first_accumulator +=
          unpack_signed_int4_interleaved(first_weights, row_base, col) * input_value;
      if (has_second) {
        second_accumulator +=
            unpack_signed_int4_interleaved(second_weights, row_base, col) * input_value;
      }
    }
  }
  for (int offset = kInt8WarpSize / 2; offset > 0; offset /= 2) {
    first_accumulator += __shfl_down_sync(0xFFFFFFFFU, first_accumulator, offset);
    second_accumulator += __shfl_down_sync(0xFFFFFFFFU, second_accumulator, offset);
  }
  if (lane == 0) {
    if constexpr (kOffsetBinary) {
      first_accumulator -= 8 * device_input_sum[0];
      if (has_second) {
        second_accumulator -= 8 * device_input_sum[0];
      }
    }
    const auto scale = device_input_scale == nullptr ? input_scale : device_input_scale[0];
    first_output[row] = static_cast<float>(first_accumulator) * first_row_scales[row] * scale;
    if (has_second) {
      second_output[row] = static_cast<float>(second_accumulator) * second_row_scales[row] * scale;
    }
  }
}

__global__ void int8_rowwise_dual_matvec_kernel(
    const std::int8_t* first_weight_values, const float* first_row_scales,
    const std::int8_t* second_weight_values, const float* second_row_scales, std::uint64_t cols,
    const std::int8_t* input_values, float input_scale, const float* device_input_scale,
    float* first_output, float* second_output, std::size_t output_count) {
  const auto row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= output_count) {
    return;
  }

  std::int32_t first_accumulator = 0;
  std::int32_t second_accumulator = 0;
  const auto row_base = static_cast<std::uint64_t>(row) * cols;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  if ((cols & 3U) == 0U) {
    const auto vector_count = cols / 4U;
    const auto* first_weight_vector = reinterpret_cast<const int*>(first_weight_values + row_base);
    const auto* second_weight_vector =
        reinterpret_cast<const int*>(second_weight_values + row_base);
    const auto* input_vector = reinterpret_cast<const int*>(input_values);
    for (std::uint64_t index = 0; index < vector_count; ++index) {
      const auto input_chunk = input_vector[index];
      first_accumulator = __dp4a(first_weight_vector[index], input_chunk, first_accumulator);
      second_accumulator = __dp4a(second_weight_vector[index], input_chunk, second_accumulator);
    }
  } else {
    for (std::uint64_t col = 0; col < cols; ++col) {
      const auto input_value = static_cast<std::int32_t>(input_values[col]);
      first_accumulator +=
          static_cast<std::int32_t>(first_weight_values[row_base + col]) * input_value;
      second_accumulator +=
          static_cast<std::int32_t>(second_weight_values[row_base + col]) * input_value;
    }
  }
#else
  for (std::uint64_t col = 0; col < cols; ++col) {
    const auto input_value = static_cast<std::int32_t>(input_values[col]);
    first_accumulator +=
        static_cast<std::int32_t>(first_weight_values[row_base + col]) * input_value;
    second_accumulator +=
        static_cast<std::int32_t>(second_weight_values[row_base + col]) * input_value;
  }
#endif
  const auto scale = device_input_scale == nullptr ? input_scale : device_input_scale[0];
  first_output[row] = static_cast<float>(first_accumulator) * first_row_scales[row] * scale;
  second_output[row] = static_cast<float>(second_accumulator) * second_row_scales[row] * scale;
}

__global__ void int8_rowwise_warp_per_row_dual_matvec_kernel(
    const std::int8_t* first_weight_values, const float* first_row_scales,
    const std::int8_t* second_weight_values, const float* second_row_scales, std::uint64_t cols,
    const std::int8_t* input_values, float input_scale, const float* device_input_scale,
    float* first_output, float* second_output, std::size_t output_count) {
  const auto lane = threadIdx.x & (kInt8WarpSize - 1);
  const auto warps_per_block = blockDim.x / kInt8WarpSize;
  const auto row =
      static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(warps_per_block) +
      static_cast<std::size_t>(threadIdx.x / kInt8WarpSize);
  if (row >= output_count) {
    return;
  }

  std::int32_t first_accumulator = 0;
  std::int32_t second_accumulator = 0;
  const auto row_base = static_cast<std::uint64_t>(row) * cols;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  const auto vector_count = cols / 4U;
  const auto* first_weight_vector = reinterpret_cast<const int*>(first_weight_values + row_base);
  const auto* second_weight_vector = reinterpret_cast<const int*>(second_weight_values + row_base);
  const auto* input_vector = reinterpret_cast<const int*>(input_values);
  for (std::uint64_t index = static_cast<std::uint64_t>(lane); index < vector_count;
       index += kInt8WarpSize) {
    const auto input_chunk = input_vector[index];
    first_accumulator = __dp4a(first_weight_vector[index], input_chunk, first_accumulator);
    second_accumulator = __dp4a(second_weight_vector[index], input_chunk, second_accumulator);
  }
#else
  for (std::uint64_t col = static_cast<std::uint64_t>(lane); col < cols; col += kInt8WarpSize) {
    const auto input_value = static_cast<std::int32_t>(input_values[col]);
    first_accumulator +=
        static_cast<std::int32_t>(first_weight_values[row_base + col]) * input_value;
    second_accumulator +=
        static_cast<std::int32_t>(second_weight_values[row_base + col]) * input_value;
  }
#endif
  for (int offset = kInt8WarpSize / 2; offset > 0; offset /= 2) {
    first_accumulator += __shfl_down_sync(0xFFFFFFFFU, first_accumulator, offset);
    second_accumulator += __shfl_down_sync(0xFFFFFFFFU, second_accumulator, offset);
  }
  if (lane == 0) {
    const auto scale = device_input_scale == nullptr ? input_scale : device_input_scale[0];
    first_output[row] = static_cast<float>(first_accumulator) * first_row_scales[row] * scale;
    second_output[row] = static_cast<float>(second_accumulator) * second_row_scales[row] * scale;
  }
}

// Gate and up projections in the Qwen3.5 FFN share a 1,024-wide activation.
// A fixed extent removes loop control from the eight DP4A operations per lane.
__global__ void int8_rowwise_warp_per_row_dual_1024_matvec_kernel(
    const std::int8_t* first_weight_values, const float* first_row_scales,
    const std::int8_t* second_weight_values, const float* second_row_scales,
    const std::int8_t* input_values, float input_scale, const float* device_input_scale,
    float* first_output, float* second_output, std::size_t output_count) {
  constexpr std::uint64_t kCols = 1024;
  constexpr std::uint64_t kVectorCount = kCols / sizeof(int);
  const auto lane = threadIdx.x & (kInt8WarpSize - 1);
  const auto warps_per_block = blockDim.x / kInt8WarpSize;
  const auto row =
      static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(warps_per_block) +
      static_cast<std::size_t>(threadIdx.x / kInt8WarpSize);
  if (row >= output_count) {
    return;
  }

  std::int32_t first_accumulator = 0;
  std::int32_t second_accumulator = 0;
  const auto row_base = static_cast<std::uint64_t>(row) * kCols;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  const auto* first_weight_vector = reinterpret_cast<const int*>(first_weight_values + row_base);
  const auto* second_weight_vector = reinterpret_cast<const int*>(second_weight_values + row_base);
  const auto* input_vector = reinterpret_cast<const int*>(input_values);
#pragma unroll
  for (std::uint64_t offset = 0; offset < kVectorCount; offset += kInt8WarpSize) {
    const auto index = offset + static_cast<std::uint64_t>(lane);
    const auto input_chunk = input_vector[index];
    first_accumulator = __dp4a(first_weight_vector[index], input_chunk, first_accumulator);
    second_accumulator = __dp4a(second_weight_vector[index], input_chunk, second_accumulator);
  }
#else
  for (std::uint64_t col = static_cast<std::uint64_t>(lane); col < kCols; col += kInt8WarpSize) {
    const auto input_value = static_cast<std::int32_t>(input_values[col]);
    first_accumulator +=
        static_cast<std::int32_t>(first_weight_values[row_base + col]) * input_value;
    second_accumulator +=
        static_cast<std::int32_t>(second_weight_values[row_base + col]) * input_value;
  }
#endif
  for (int offset = kInt8WarpSize / 2; offset > 0; offset /= 2) {
    first_accumulator += __shfl_down_sync(0xFFFFFFFFU, first_accumulator, offset);
    second_accumulator += __shfl_down_sync(0xFFFFFFFFU, second_accumulator, offset);
  }
  if (lane == 0) {
    const auto scale = device_input_scale == nullptr ? input_scale : device_input_scale[0];
    first_output[row] = static_cast<float>(first_accumulator) * first_row_scales[row] * scale;
    second_output[row] = static_cast<float>(second_accumulator) * second_row_scales[row] * scale;
  }
}

// W8-only FFN candidate. Four warps compute four gate/up rows per block and
// immediately materialize SiLU(gate)*up. The block max is retained as a
// partial so the following quantizer does not need to reread gate/up values
// just to rediscover the activation range.
__global__ void int8_rowwise_warp_per_row_dual_silu_f32_partial_kernel(
    const std::int8_t* first_weight_values, const float* first_row_scales,
    const std::int8_t* second_weight_values, const float* second_row_scales, std::uint64_t cols,
    const std::int8_t* input_values, const float* device_input_scale, float* fused_output,
    float* partials, float* max_abs, std::size_t output_count) {
  __shared__ float block_max[kInt8WarpPerRowBlockSize / kInt8WarpSize];

  const auto lane = threadIdx.x & (kInt8WarpSize - 1);
  const auto warp = threadIdx.x / kInt8WarpSize;
  const auto warps_per_block = blockDim.x / kInt8WarpSize;
  const auto row = static_cast<std::size_t>(blockIdx.x) * warps_per_block + warp;
  const bool valid = row < output_count;

  std::int32_t first_accumulator = 0;
  std::int32_t second_accumulator = 0;
  if (valid) {
    const auto row_base = static_cast<std::uint64_t>(row) * cols;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    const auto vector_count = cols / 4U;
    const auto* first_weight_vector =
        reinterpret_cast<const int*>(first_weight_values + row_base);
    const auto* second_weight_vector =
        reinterpret_cast<const int*>(second_weight_values + row_base);
    const auto* input_vector = reinterpret_cast<const int*>(input_values);
    for (std::uint64_t index = static_cast<std::uint64_t>(lane); index < vector_count;
         index += kInt8WarpSize) {
      const auto input_chunk = input_vector[index];
      first_accumulator = __dp4a(first_weight_vector[index], input_chunk, first_accumulator);
      second_accumulator = __dp4a(second_weight_vector[index], input_chunk, second_accumulator);
    }
#else
    for (std::uint64_t col = static_cast<std::uint64_t>(lane); col < cols;
         col += kInt8WarpSize) {
      const auto input_value = static_cast<std::int32_t>(input_values[col]);
      first_accumulator +=
          static_cast<std::int32_t>(first_weight_values[row_base + col]) * input_value;
      second_accumulator +=
          static_cast<std::int32_t>(second_weight_values[row_base + col]) * input_value;
    }
#endif
  }

  for (int offset = kInt8WarpSize / 2; offset > 0; offset /= 2) {
    first_accumulator += __shfl_down_sync(0xFFFFFFFFU, first_accumulator, offset);
    second_accumulator += __shfl_down_sync(0xFFFFFFFFU, second_accumulator, offset);
  }

  float fused_value = 0.0F;
  if (lane == 0 && valid) {
    const auto scale = device_input_scale[0];
    const auto gate_value = static_cast<float>(first_accumulator) * first_row_scales[row] * scale;
    const auto up_value = static_cast<float>(second_accumulator) * second_row_scales[row] * scale;
    fused_value = gate_value / (1.0F + expf(-gate_value)) * up_value;
    fused_output[row] = fused_value;
  }
  if (lane == 0) {
    block_max[warp] = fabsf(fused_value);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float max_value = block_max[0];
#pragma unroll
    for (int index = 1; index < kInt8WarpPerRowBlockSize / kInt8WarpSize; ++index) {
      max_value = fmaxf(max_value, block_max[index]);
    }
    if (max_abs == nullptr) {
      partials[blockIdx.x] = max_value;
    } else {
      // Positive IEEE-754 values preserve numeric ordering as unsigned integers.
      // The host zeros max_abs before launch, so a block-local max can atomically
      // publish the global activation range without a follow-up reduction kernel.
      atomicMax(reinterpret_cast<unsigned int*>(max_abs), __float_as_uint(max_value));
    }
  }
}

__global__ void int8_rowwise_prefix_dual_matvec_kernel(
    const std::int8_t* first_weight_values, const float* first_row_scales, std::uint64_t first_rows,
    const std::int8_t* second_weight_values, const float* second_row_scales,
    std::uint64_t second_rows, std::uint64_t cols, const std::int8_t* input_values,
    const float* input_scale, float* first_output, float* second_output) {
  const auto row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= first_rows) {
    return;
  }

  std::int32_t first_accumulator = 0;
  std::int32_t second_accumulator = 0;
  const auto first_row_base = row * cols;
  const auto has_second = row < second_rows;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  if ((cols & 3U) == 0U) {
    const auto vector_count = cols / 4U;
    const auto* first_weight_vector =
        reinterpret_cast<const int*>(first_weight_values + first_row_base);
    const auto* input_vector = reinterpret_cast<const int*>(input_values);
    if (has_second) {
      const auto* second_weight_vector =
          reinterpret_cast<const int*>(second_weight_values + first_row_base);
      for (std::uint64_t index = 0; index < vector_count; ++index) {
        const auto input_chunk = input_vector[index];
        first_accumulator = __dp4a(first_weight_vector[index], input_chunk, first_accumulator);
        second_accumulator = __dp4a(second_weight_vector[index], input_chunk, second_accumulator);
      }
    } else {
      for (std::uint64_t index = 0; index < vector_count; ++index) {
        first_accumulator =
            __dp4a(first_weight_vector[index], input_vector[index], first_accumulator);
      }
    }
  } else
#endif
  {
    if (has_second) {
      for (std::uint64_t col = 0; col < cols; ++col) {
        const auto input_value = static_cast<std::int32_t>(input_values[col]);
        first_accumulator +=
            static_cast<std::int32_t>(first_weight_values[first_row_base + col]) * input_value;
        second_accumulator +=
            static_cast<std::int32_t>(second_weight_values[first_row_base + col]) * input_value;
      }
    } else {
      for (std::uint64_t col = 0; col < cols; ++col) {
        first_accumulator += static_cast<std::int32_t>(first_weight_values[first_row_base + col]) *
                             static_cast<std::int32_t>(input_values[col]);
      }
    }
  }

  const auto scale = input_scale[0];
  first_output[row] = static_cast<float>(first_accumulator) * first_row_scales[row] * scale;
  if (has_second) {
    second_output[row] = static_cast<float>(second_accumulator) * second_row_scales[row] * scale;
  }
}

__global__ void int8_rowwise_warp_per_row_prefix_dual_matvec_kernel(
    const std::int8_t* first_weight_values, const float* first_row_scales, std::uint64_t first_rows,
    const std::int8_t* second_weight_values, const float* second_row_scales,
    std::uint64_t second_rows, std::uint64_t cols, const std::int8_t* input_values,
    const float* input_scale, float* first_output, float* second_output) {
  const auto lane = threadIdx.x & (kInt8WarpSize - 1);
  const auto warps_per_block = blockDim.x / kInt8WarpSize;
  const auto row = static_cast<std::uint64_t>(blockIdx.x) * warps_per_block +
                   static_cast<std::uint64_t>(threadIdx.x / kInt8WarpSize);
  if (row >= first_rows) {
    return;
  }

  std::int32_t first_accumulator = 0;
  std::int32_t second_accumulator = 0;
  const auto row_base = row * cols;
  const auto has_second = row < second_rows;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  if ((cols & 3U) == 0U) {
    const auto vector_count = cols / 4U;
    const auto* first_weight_vector = reinterpret_cast<const int*>(first_weight_values + row_base);
    const auto* input_vector = reinterpret_cast<const int*>(input_values);
    if (has_second) {
      const auto* second_weight_vector =
          reinterpret_cast<const int*>(second_weight_values + row_base);
      for (std::uint64_t index = static_cast<std::uint64_t>(lane); index < vector_count;
           index += kInt8WarpSize) {
        const auto input_chunk = input_vector[index];
        first_accumulator = __dp4a(first_weight_vector[index], input_chunk, first_accumulator);
        second_accumulator = __dp4a(second_weight_vector[index], input_chunk, second_accumulator);
      }
    } else {
      for (std::uint64_t index = static_cast<std::uint64_t>(lane); index < vector_count;
           index += kInt8WarpSize) {
        first_accumulator =
            __dp4a(first_weight_vector[index], input_vector[index], first_accumulator);
      }
    }
  } else
#endif
  {
    if (has_second) {
      for (std::uint64_t col = static_cast<std::uint64_t>(lane); col < cols; col += kInt8WarpSize) {
        const auto input_value = static_cast<std::int32_t>(input_values[col]);
        first_accumulator +=
            static_cast<std::int32_t>(first_weight_values[row_base + col]) * input_value;
        second_accumulator +=
            static_cast<std::int32_t>(second_weight_values[row_base + col]) * input_value;
      }
    } else {
      for (std::uint64_t col = static_cast<std::uint64_t>(lane); col < cols; col += kInt8WarpSize) {
        first_accumulator += static_cast<std::int32_t>(first_weight_values[row_base + col]) *
                             static_cast<std::int32_t>(input_values[col]);
      }
    }
  }
  for (int offset = kInt8WarpSize / 2; offset > 0; offset /= 2) {
    first_accumulator += __shfl_down_sync(0xFFFFFFFFU, first_accumulator, offset);
    second_accumulator += __shfl_down_sync(0xFFFFFFFFU, second_accumulator, offset);
  }
  if (lane == 0) {
    const auto scale = input_scale[0];
    first_output[row] = static_cast<float>(first_accumulator) * first_row_scales[row] * scale;
    if (has_second) {
      second_output[row] = static_cast<float>(second_accumulator) * second_row_scales[row] * scale;
    }
  }
}

// The hybrid decode path uses 1,024-wide QKV and attention-gate projections.
// Keeping this extent static lets nvcc remove the loop bookkeeping from the eight
// DP4A iterations each lane performs.
__global__ void int8_rowwise_warp_per_row_prefix_dual_1024_matvec_kernel(
    const std::int8_t* first_weight_values, const float* first_row_scales, std::uint64_t first_rows,
    const std::int8_t* second_weight_values, const float* second_row_scales,
    std::uint64_t second_rows, const std::int8_t* input_values, const float* input_scale,
    float* first_output, float* second_output) {
  constexpr std::uint64_t kCols = 1024;
  constexpr std::uint64_t kVectorCount = kCols / sizeof(int);
  const auto lane = threadIdx.x & (kInt8WarpSize - 1);
  const auto warps_per_block = blockDim.x / kInt8WarpSize;
  const auto row = static_cast<std::uint64_t>(blockIdx.x) * warps_per_block +
                   static_cast<std::uint64_t>(threadIdx.x / kInt8WarpSize);
  if (row >= first_rows) {
    return;
  }

  std::int32_t first_accumulator = 0;
  std::int32_t second_accumulator = 0;
  const auto row_base = row * kCols;
  const auto has_second = row < second_rows;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  const auto* first_weight_vector = reinterpret_cast<const int*>(first_weight_values + row_base);
  const auto* input_vector = reinterpret_cast<const int*>(input_values);
  if (has_second) {
    const auto* second_weight_vector =
        reinterpret_cast<const int*>(second_weight_values + row_base);
#pragma unroll
    for (std::uint64_t offset = 0; offset < kVectorCount; offset += kInt8WarpSize) {
      const auto index = offset + static_cast<std::uint64_t>(lane);
      const auto input_chunk = input_vector[index];
      first_accumulator = __dp4a(first_weight_vector[index], input_chunk, first_accumulator);
      second_accumulator = __dp4a(second_weight_vector[index], input_chunk, second_accumulator);
    }
  } else {
#pragma unroll
    for (std::uint64_t offset = 0; offset < kVectorCount; offset += kInt8WarpSize) {
      const auto index = offset + static_cast<std::uint64_t>(lane);
      first_accumulator =
          __dp4a(first_weight_vector[index], input_vector[index], first_accumulator);
    }
  }
#else
  if (has_second) {
    for (std::uint64_t col = static_cast<std::uint64_t>(lane); col < kCols; col += kInt8WarpSize) {
      const auto input_value = static_cast<std::int32_t>(input_values[col]);
      first_accumulator +=
          static_cast<std::int32_t>(first_weight_values[row_base + col]) * input_value;
      second_accumulator +=
          static_cast<std::int32_t>(second_weight_values[row_base + col]) * input_value;
    }
  } else {
    for (std::uint64_t col = static_cast<std::uint64_t>(lane); col < kCols; col += kInt8WarpSize) {
      first_accumulator += static_cast<std::int32_t>(first_weight_values[row_base + col]) *
                           static_cast<std::int32_t>(input_values[col]);
    }
  }
#endif
  for (int offset = kInt8WarpSize / 2; offset > 0; offset /= 2) {
    first_accumulator += __shfl_down_sync(0xFFFFFFFFU, first_accumulator, offset);
    second_accumulator += __shfl_down_sync(0xFFFFFFFFU, second_accumulator, offset);
  }
  if (lane == 0) {
    const auto scale = input_scale[0];
    first_output[row] = static_cast<float>(first_accumulator) * first_row_scales[row] * scale;
    if (has_second) {
      second_output[row] = static_cast<float>(second_accumulator) * second_row_scales[row] * scale;
    }
  }
}

// Qwen3.5 hybrid projections share one activation width and form a strict
// prefix chain (qkv, gate, alpha, beta).  A single warp computes all outputs
// that exist for its row; rows outside a shorter projection only accumulate
// the projections whose prefix contains that row.
__global__ void int8_rowwise_warp_per_row_quad_prefix_matvec_kernel(
    const std::int8_t* first_weight_values, const float* first_row_scales,
    std::uint64_t first_rows, const std::int8_t* second_weight_values,
    const float* second_row_scales, std::uint64_t second_rows,
    const std::int8_t* third_weight_values, const float* third_row_scales,
    std::uint64_t third_rows, const std::int8_t* fourth_weight_values,
    const float* fourth_row_scales, std::uint64_t fourth_rows, std::uint64_t cols,
    const std::int8_t* input_values, const float* input_scale, float* first_output,
    float* second_output, float* third_output, float* fourth_output) {
  const auto lane = threadIdx.x & (kInt8WarpSize - 1);
  const auto warps_per_block = blockDim.x / kInt8WarpSize;
  const auto row = static_cast<std::uint64_t>(blockIdx.x) *
                       static_cast<std::uint64_t>(warps_per_block) +
                   static_cast<std::uint64_t>(threadIdx.x / kInt8WarpSize);
  if (row >= first_rows) {
    return;
  }

  const auto has_second = row < second_rows;
  const auto has_third = row < third_rows;
  const auto has_fourth = row < fourth_rows;
  std::int32_t first_accumulator = 0;
  std::int32_t second_accumulator = 0;
  std::int32_t third_accumulator = 0;
  std::int32_t fourth_accumulator = 0;
  const auto row_base = row * cols;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  if ((cols & 3U) == 0U) {
    const auto vector_count = cols / 4U;
    const auto* first_weight_vector =
        reinterpret_cast<const int*>(first_weight_values + row_base);
    const auto* second_weight_vector = has_second
                                           ? reinterpret_cast<const int*>(
                                                 second_weight_values + row_base)
                                           : nullptr;
    const auto* third_weight_vector = has_third
                                          ? reinterpret_cast<const int*>(
                                                third_weight_values + row_base)
                                          : nullptr;
    const auto* fourth_weight_vector = has_fourth
                                           ? reinterpret_cast<const int*>(
                                                 fourth_weight_values + row_base)
                                           : nullptr;
    const auto* input_vector = reinterpret_cast<const int*>(input_values);
    for (std::uint64_t index = static_cast<std::uint64_t>(lane); index < vector_count;
         index += kInt8WarpSize) {
      const auto input_chunk = input_vector[index];
      first_accumulator = __dp4a(first_weight_vector[index], input_chunk, first_accumulator);
      if (has_second) {
        second_accumulator =
            __dp4a(second_weight_vector[index], input_chunk, second_accumulator);
      }
      if (has_third) {
        third_accumulator = __dp4a(third_weight_vector[index], input_chunk, third_accumulator);
      }
      if (has_fourth) {
        fourth_accumulator =
            __dp4a(fourth_weight_vector[index], input_chunk, fourth_accumulator);
      }
    }
  } else
#endif
  {
    for (std::uint64_t col = static_cast<std::uint64_t>(lane); col < cols;
         col += kInt8WarpSize) {
      const auto input_value = static_cast<std::int32_t>(input_values[col]);
      first_accumulator +=
          static_cast<std::int32_t>(first_weight_values[row_base + col]) * input_value;
      if (has_second) {
        second_accumulator +=
            static_cast<std::int32_t>(second_weight_values[row_base + col]) * input_value;
      }
      if (has_third) {
        third_accumulator +=
            static_cast<std::int32_t>(third_weight_values[row_base + col]) * input_value;
      }
      if (has_fourth) {
        fourth_accumulator +=
            static_cast<std::int32_t>(fourth_weight_values[row_base + col]) * input_value;
      }
    }
  }
  for (int offset = kInt8WarpSize / 2; offset > 0; offset /= 2) {
    first_accumulator += __shfl_down_sync(0xFFFFFFFFU, first_accumulator, offset);
    second_accumulator += __shfl_down_sync(0xFFFFFFFFU, second_accumulator, offset);
    third_accumulator += __shfl_down_sync(0xFFFFFFFFU, third_accumulator, offset);
    fourth_accumulator += __shfl_down_sync(0xFFFFFFFFU, fourth_accumulator, offset);
  }
  if (lane == 0) {
    const auto scale = input_scale[0];
    first_output[row] = static_cast<float>(first_accumulator) * first_row_scales[row] * scale;
    if (has_second) {
      second_output[row] = static_cast<float>(second_accumulator) * second_row_scales[row] * scale;
    }
    if (has_third) {
      third_output[row] = static_cast<float>(third_accumulator) * third_row_scales[row] * scale;
    }
    if (has_fourth) {
      fourth_output[row] = static_cast<float>(fourth_accumulator) * fourth_row_scales[row] * scale;
    }
  }
}

// Generic fallback for shapes that are too narrow or not DP4A aligned.  The
// public helper normally selects the warp kernel for production geometry, but
// retaining this path keeps the API well-defined for small fixtures.
__global__ void int8_rowwise_quad_prefix_matvec_kernel(
    const std::int8_t* first_weight_values, const float* first_row_scales,
    std::uint64_t first_rows, const std::int8_t* second_weight_values,
    const float* second_row_scales, std::uint64_t second_rows,
    const std::int8_t* third_weight_values, const float* third_row_scales,
    std::uint64_t third_rows, const std::int8_t* fourth_weight_values,
    const float* fourth_row_scales, std::uint64_t fourth_rows, std::uint64_t cols,
    const std::int8_t* input_values, const float* input_scale, float* first_output,
    float* second_output, float* third_output, float* fourth_output) {
  const auto row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= first_rows) {
    return;
  }
  const auto has_second = row < second_rows;
  const auto has_third = row < third_rows;
  const auto has_fourth = row < fourth_rows;
  std::int32_t first_accumulator = 0;
  std::int32_t second_accumulator = 0;
  std::int32_t third_accumulator = 0;
  std::int32_t fourth_accumulator = 0;
  const auto row_base = row * cols;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  if ((cols & 3U) == 0U) {
    const auto vector_count = cols / 4U;
    const auto* first_weight_vector =
        reinterpret_cast<const int*>(first_weight_values + row_base);
    const auto* second_weight_vector = has_second
                                           ? reinterpret_cast<const int*>(
                                                 second_weight_values + row_base)
                                           : nullptr;
    const auto* third_weight_vector = has_third
                                          ? reinterpret_cast<const int*>(
                                                third_weight_values + row_base)
                                          : nullptr;
    const auto* fourth_weight_vector = has_fourth
                                           ? reinterpret_cast<const int*>(
                                                 fourth_weight_values + row_base)
                                           : nullptr;
    const auto* input_vector = reinterpret_cast<const int*>(input_values);
    for (std::uint64_t index = 0; index < vector_count; ++index) {
      const auto input_chunk = input_vector[index];
      first_accumulator = __dp4a(first_weight_vector[index], input_chunk, first_accumulator);
      if (has_second) {
        second_accumulator =
            __dp4a(second_weight_vector[index], input_chunk, second_accumulator);
      }
      if (has_third) {
        third_accumulator = __dp4a(third_weight_vector[index], input_chunk, third_accumulator);
      }
      if (has_fourth) {
        fourth_accumulator =
            __dp4a(fourth_weight_vector[index], input_chunk, fourth_accumulator);
      }
    }
  } else
#endif
  {
    for (std::uint64_t col = 0; col < cols; ++col) {
      const auto input_value = static_cast<std::int32_t>(input_values[col]);
      first_accumulator +=
          static_cast<std::int32_t>(first_weight_values[row_base + col]) * input_value;
      if (has_second) {
        second_accumulator +=
            static_cast<std::int32_t>(second_weight_values[row_base + col]) * input_value;
      }
      if (has_third) {
        third_accumulator +=
            static_cast<std::int32_t>(third_weight_values[row_base + col]) * input_value;
      }
      if (has_fourth) {
        fourth_accumulator +=
            static_cast<std::int32_t>(fourth_weight_values[row_base + col]) * input_value;
      }
    }
  }
  const auto scale = input_scale[0];
  first_output[row] = static_cast<float>(first_accumulator) * first_row_scales[row] * scale;
  if (has_second) {
    second_output[row] = static_cast<float>(second_accumulator) * second_row_scales[row] * scale;
  }
  if (has_third) {
    third_output[row] = static_cast<float>(third_accumulator) * third_row_scales[row] * scale;
  }
  if (has_fourth) {
    fourth_output[row] = static_cast<float>(fourth_accumulator) * fourth_row_scales[row] * scale;
  }
}

__global__ void int8_rowwise_qkv_matvec_kernel(
    const std::int8_t* q_weight_values, const float* q_row_scales, std::uint64_t q_rows,
    const std::int8_t* k_weight_values, const float* k_row_scales,
    const std::int8_t* v_weight_values, const float* v_row_scales, std::uint64_t kv_rows,
    std::uint64_t cols, const std::int8_t* input_values, const float* input_scale, float* q_output,
    float* k_output, float* v_output) {
  const auto row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= q_rows) {
    return;
  }

  std::int32_t q_accumulator = 0;
  std::int32_t k_accumulator = 0;
  std::int32_t v_accumulator = 0;
  const auto q_row_base = row * cols;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  if ((cols & 3U) == 0U) {
    const auto vector_count = cols / 4U;
    const auto* q_weight_vector = reinterpret_cast<const int*>(q_weight_values + q_row_base);
    const auto* input_vector = reinterpret_cast<const int*>(input_values);
    if (row < kv_rows) {
      const auto* k_weight_vector = reinterpret_cast<const int*>(k_weight_values + q_row_base);
      const auto* v_weight_vector = reinterpret_cast<const int*>(v_weight_values + q_row_base);
      for (std::uint64_t index = 0; index < vector_count; ++index) {
        const auto input_chunk = input_vector[index];
        q_accumulator = __dp4a(q_weight_vector[index], input_chunk, q_accumulator);
        k_accumulator = __dp4a(k_weight_vector[index], input_chunk, k_accumulator);
        v_accumulator = __dp4a(v_weight_vector[index], input_chunk, v_accumulator);
      }
    } else {
      for (std::uint64_t index = 0; index < vector_count; ++index) {
        q_accumulator = __dp4a(q_weight_vector[index], input_vector[index], q_accumulator);
      }
    }
  } else
#endif
  {
    if (row < kv_rows) {
      for (std::uint64_t col = 0; col < cols; ++col) {
        const auto input_value = static_cast<std::int32_t>(input_values[col]);
        q_accumulator += static_cast<std::int32_t>(q_weight_values[q_row_base + col]) * input_value;
        k_accumulator += static_cast<std::int32_t>(k_weight_values[q_row_base + col]) * input_value;
        v_accumulator += static_cast<std::int32_t>(v_weight_values[q_row_base + col]) * input_value;
      }
    } else {
      for (std::uint64_t col = 0; col < cols; ++col) {
        q_accumulator += static_cast<std::int32_t>(q_weight_values[q_row_base + col]) *
                         static_cast<std::int32_t>(input_values[col]);
      }
    }
  }

  const auto scale = input_scale[0];
  q_output[row] = static_cast<float>(q_accumulator) * q_row_scales[row] * scale;
  if (row < kv_rows) {
    k_output[row] = static_cast<float>(k_accumulator) * k_row_scales[row] * scale;
    v_output[row] = static_cast<float>(v_accumulator) * v_row_scales[row] * scale;
  }
}

__global__ void int8_rowwise_warp_per_row_qkv_matvec_kernel(
    const std::int8_t* q_weight_values, const float* q_row_scales, std::uint64_t q_rows,
    const std::int8_t* k_weight_values, const float* k_row_scales,
    const std::int8_t* v_weight_values, const float* v_row_scales, std::uint64_t kv_rows,
    std::uint64_t cols, const std::int8_t* input_values, const float* input_scale, float* q_output,
    float* k_output, float* v_output) {
  const auto lane = threadIdx.x & (kInt8WarpSize - 1);
  const auto warps_per_block = blockDim.x / kInt8WarpSize;
  const auto row = static_cast<std::uint64_t>(blockIdx.x) * warps_per_block +
                   static_cast<std::uint64_t>(threadIdx.x / kInt8WarpSize);
  if (row >= q_rows) {
    return;
  }

  std::int32_t q_accumulator = 0;
  std::int32_t k_accumulator = 0;
  std::int32_t v_accumulator = 0;
  const auto q_row_base = row * cols;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  const auto vector_count = cols / 4U;
  const auto* q_weight_vector = reinterpret_cast<const int*>(q_weight_values + q_row_base);
  const auto* input_vector = reinterpret_cast<const int*>(input_values);
  if (row < kv_rows) {
    const auto* k_weight_vector = reinterpret_cast<const int*>(k_weight_values + q_row_base);
    const auto* v_weight_vector = reinterpret_cast<const int*>(v_weight_values + q_row_base);
    for (std::uint64_t index = static_cast<std::uint64_t>(lane); index < vector_count;
         index += kInt8WarpSize) {
      const auto input_chunk = input_vector[index];
      q_accumulator = __dp4a(q_weight_vector[index], input_chunk, q_accumulator);
      k_accumulator = __dp4a(k_weight_vector[index], input_chunk, k_accumulator);
      v_accumulator = __dp4a(v_weight_vector[index], input_chunk, v_accumulator);
    }
  } else {
    for (std::uint64_t index = static_cast<std::uint64_t>(lane); index < vector_count;
         index += kInt8WarpSize) {
      q_accumulator = __dp4a(q_weight_vector[index], input_vector[index], q_accumulator);
    }
  }
#else
  if (row < kv_rows) {
    for (std::uint64_t col = static_cast<std::uint64_t>(lane); col < cols; col += kInt8WarpSize) {
      const auto input_value = static_cast<std::int32_t>(input_values[col]);
      q_accumulator += static_cast<std::int32_t>(q_weight_values[q_row_base + col]) * input_value;
      k_accumulator += static_cast<std::int32_t>(k_weight_values[q_row_base + col]) * input_value;
      v_accumulator += static_cast<std::int32_t>(v_weight_values[q_row_base + col]) * input_value;
    }
  } else {
    for (std::uint64_t col = static_cast<std::uint64_t>(lane); col < cols; col += kInt8WarpSize) {
      q_accumulator += static_cast<std::int32_t>(q_weight_values[q_row_base + col]) *
                       static_cast<std::int32_t>(input_values[col]);
    }
  }
#endif

  for (int offset = kInt8WarpSize / 2; offset > 0; offset /= 2) {
    q_accumulator += __shfl_down_sync(0xFFFFFFFFU, q_accumulator, offset);
    k_accumulator += __shfl_down_sync(0xFFFFFFFFU, k_accumulator, offset);
    v_accumulator += __shfl_down_sync(0xFFFFFFFFU, v_accumulator, offset);
  }
  if (lane == 0) {
    const auto scale = input_scale[0];
    q_output[row] = static_cast<float>(q_accumulator) * q_row_scales[row] * scale;
    if (row < kv_rows) {
      k_output[row] = static_cast<float>(k_accumulator) * k_row_scales[row] * scale;
      v_output[row] = static_cast<float>(v_accumulator) * v_row_scales[row] * scale;
    }
  }
}

__global__ void f32_matvec_kernel(const float* weight, std::uint64_t cols, float* output,
                                  std::size_t output_count, const float* input) {
  const auto row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= output_count) {
    return;
  }

  float sum = 0.0F;
  const auto row_base = static_cast<std::uint64_t>(row) * cols;
  for (std::uint64_t col = 0; col < cols; ++col) {
    sum += weight[row_base + col] * input[col];
  }
  output[row] = sum;
}

__global__ void f32_extract_row_kernel(const float* weight, std::uint64_t cols,
                                       std::uint64_t row_index, float* output) {
  const auto col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= cols) {
    return;
  }
  output[col] = weight[row_index * cols + col];
}

double launch_f32_matvec_kernel(const void* weight_device_ptr, std::uint64_t cols,
                                void* output_device_ptr, std::size_t output_count,
                                const void* input_device_ptr) {
  if (weight_device_ptr == nullptr) {
    throw std::runtime_error("CUDA F32 matvec weight device pointer cannot be null");
  }
  if (input_device_ptr == nullptr) {
    throw std::runtime_error("CUDA F32 matvec input device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA F32 matvec output device pointer cannot be null");
  }
  if (output_count == 0) {
    return 0.0;
  }

  constexpr int kBlockSize = 128;
  if (output_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) *
                         static_cast<std::size_t>(kBlockSize)) {
    throw std::runtime_error("CUDA F32 matvec output is too large for one kernel launch");
  }

  const bool collect_timing = kernel_timing_enabled();
  cudaEvent_t start_event{};
  cudaEvent_t stop_event{};
  if (collect_timing) {
    check(cudaEventCreate(&start_event), "cudaEventCreate CUDA F32 matvec start");
    check(cudaEventCreate(&stop_event), "cudaEventCreate CUDA F32 matvec stop");
  }

  const auto grid_size = static_cast<int>((output_count + kBlockSize - 1) / kBlockSize);
  const auto* weight = static_cast<const float*>(weight_device_ptr);
  const auto* input = static_cast<const float*>(input_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);

  if (collect_timing) {
    check(cudaEventRecord(start_event), "cudaEventRecord CUDA F32 matvec start");
  }
  f32_matvec_kernel<<<grid_size, kBlockSize>>>(weight, cols, output, output_count, input);
  check(cudaGetLastError(), "f32_matvec_kernel launch");
  if (!collect_timing) {
    return 0.0;
  }
  check(cudaEventRecord(stop_event), "cudaEventRecord CUDA F32 matvec stop");
  check(cudaEventSynchronize(stop_event), "cudaEventSynchronize CUDA F32 matvec stop");

  float kernel_ms = 0.0F;
  check(cudaEventElapsedTime(&kernel_ms, start_event, stop_event), "cudaEventElapsedTime");
  (void)cudaEventDestroy(start_event);
  (void)cudaEventDestroy(stop_event);
  return static_cast<double>(kernel_ms);
}

double launch_f32_extract_row_kernel(const void* weight_device_ptr, std::uint64_t cols,
                                     std::uint64_t row_index, void* output_device_ptr) {
  if (weight_device_ptr == nullptr) {
    throw std::runtime_error("CUDA F32 row extract weight device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA F32 row extract output device pointer cannot be null");
  }

  constexpr int kBlockSize = 256;
  if (cols > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) *
                 static_cast<std::uint64_t>(kBlockSize)) {
    throw std::runtime_error("CUDA F32 row extract cols is too large for one kernel launch");
  }

  const bool collect_timing = kernel_timing_enabled();
  cudaEvent_t start_event{};
  cudaEvent_t stop_event{};
  if (collect_timing) {
    check(cudaEventCreate(&start_event), "cudaEventCreate CUDA F32 row extract start");
    check(cudaEventCreate(&stop_event), "cudaEventCreate CUDA F32 row extract stop");
  }

  const auto grid_size = static_cast<int>((cols + kBlockSize - 1) / kBlockSize);
  const auto* weight = static_cast<const float*>(weight_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);

  if (collect_timing) {
    check(cudaEventRecord(start_event), "cudaEventRecord CUDA F32 row extract start");
  }
  f32_extract_row_kernel<<<grid_size, kBlockSize>>>(weight, cols, row_index, output);
  check(cudaGetLastError(), "f32_extract_row_kernel launch");
  if (!collect_timing) {
    return 0.0;
  }
  check(cudaEventRecord(stop_event), "cudaEventRecord CUDA F32 row extract stop");
  check(cudaEventSynchronize(stop_event), "cudaEventSynchronize CUDA F32 row extract stop");

  float kernel_ms = 0.0F;
  check(cudaEventElapsedTime(&kernel_ms, start_event, stop_event), "cudaEventElapsedTime");
  (void)cudaEventDestroy(start_event);
  (void)cudaEventDestroy(stop_event);
  return static_cast<double>(kernel_ms);
}

double launch_kquant_matvec_kernel(std::uint32_t ggml_type, const void* encoded_device_ptr,
                                   std::uint64_t cols, void* output_device_ptr,
                                   std::size_t output_count, const void* input_device_ptr) {
  if (encoded_device_ptr == nullptr) {
    throw std::runtime_error("CUDA kquant matvec encoded device pointer cannot be null");
  }
  if (input_device_ptr == nullptr) {
    throw std::runtime_error("CUDA kquant matvec input device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA kquant matvec output device pointer cannot be null");
  }
  if (output_count == 0) {
    return 0.0;
  }

  constexpr int kBlockSize = 128;
  if (output_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) *
                         static_cast<std::size_t>(kBlockSize)) {
    throw std::runtime_error("CUDA kquant matvec output is too large for one kernel launch");
  }

  const bool collect_timing = kernel_timing_enabled();
  cudaEvent_t start_event{};
  cudaEvent_t stop_event{};
  if (collect_timing) {
    check(cudaEventCreate(&start_event), "cudaEventCreate CUDA kquant matvec start");
    check(cudaEventCreate(&stop_event), "cudaEventCreate CUDA kquant matvec stop");
  }

  const auto grid_size = static_cast<int>((output_count + kBlockSize - 1) / kBlockSize);
  const auto* encoded = static_cast<const std::uint8_t*>(encoded_device_ptr);
  const auto* input = static_cast<const float*>(input_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);

  if (collect_timing) {
    check(cudaEventRecord(start_event), "cudaEventRecord CUDA kquant matvec start");
  }
  kquant_matvec_kernel<<<grid_size, kBlockSize>>>(encoded, ggml_type, cols, output, output_count,
                                                  input);
  check(cudaGetLastError(), "kquant_matvec_kernel launch");
  if (!collect_timing) {
    return 0.0;
  }
  check(cudaEventRecord(stop_event), "cudaEventRecord CUDA kquant matvec stop");
  check(cudaEventSynchronize(stop_event), "cudaEventSynchronize CUDA kquant matvec stop");

  float kernel_ms = 0.0F;
  check(cudaEventElapsedTime(&kernel_ms, start_event, stop_event), "cudaEventElapsedTime");
  (void)cudaEventDestroy(start_event);
  (void)cudaEventDestroy(stop_event);
  return static_cast<double>(kernel_ms);
}

double launch_kquant_extract_row_kernel(std::uint32_t ggml_type, const void* encoded_device_ptr,
                                        std::uint64_t cols, std::uint64_t row_index,
                                        void* output_device_ptr) {
  if (encoded_device_ptr == nullptr) {
    throw std::runtime_error("CUDA kquant row extract encoded device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA kquant row extract output device pointer cannot be null");
  }

  constexpr int kBlockSize = 256;
  if (cols > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) *
                 static_cast<std::uint64_t>(kBlockSize)) {
    throw std::runtime_error("CUDA kquant row extract cols is too large for one kernel launch");
  }

  const bool collect_timing = kernel_timing_enabled();
  cudaEvent_t start_event{};
  cudaEvent_t stop_event{};
  if (collect_timing) {
    check(cudaEventCreate(&start_event), "cudaEventCreate CUDA kquant row extract start");
    check(cudaEventCreate(&stop_event), "cudaEventCreate CUDA kquant row extract stop");
  }

  const auto grid_size = static_cast<int>((cols + kBlockSize - 1) / kBlockSize);
  const auto* encoded = static_cast<const std::uint8_t*>(encoded_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);

  if (collect_timing) {
    check(cudaEventRecord(start_event), "cudaEventRecord CUDA kquant row extract start");
  }
  kquant_extract_row_kernel<<<grid_size, kBlockSize>>>(encoded, ggml_type, cols, row_index, output);
  check(cudaGetLastError(), "kquant_extract_row_kernel launch");
  if (!collect_timing) {
    return 0.0;
  }
  check(cudaEventRecord(stop_event), "cudaEventRecord CUDA kquant row extract stop");
  check(cudaEventSynchronize(stop_event), "cudaEventSynchronize CUDA kquant row extract stop");

  float kernel_ms = 0.0F;
  check(cudaEventElapsedTime(&kernel_ms, start_event, stop_event), "cudaEventElapsedTime");
  (void)cudaEventDestroy(start_event);
  (void)cudaEventDestroy(stop_event);
  return static_cast<double>(kernel_ms);
}

double launch_int8_rowwise_extract_row_kernel(const void* weight_values_device_ptr,
                                              const void* row_scales_device_ptr,
                                              std::uint64_t cols, std::uint64_t row_index,
                                              void* output_device_ptr) {
  if (weight_values_device_ptr == nullptr || row_scales_device_ptr == nullptr ||
      output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA INT8 rowwise row extract device pointer cannot be null");
  }

  constexpr int kBlockSize = 256;
  if (cols > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) *
                 static_cast<std::uint64_t>(kBlockSize)) {
    throw std::runtime_error("CUDA INT8 rowwise row extract cols is too large for one kernel launch");
  }

  const bool collect_timing = kernel_timing_enabled();
  cudaEvent_t start_event{};
  cudaEvent_t stop_event{};
  if (collect_timing) {
    check(cudaEventCreate(&start_event), "cudaEventCreate CUDA INT8 row extract start");
    check(cudaEventCreate(&stop_event), "cudaEventCreate CUDA INT8 row extract stop");
  }

  const auto grid_size = static_cast<int>((cols + kBlockSize - 1) / kBlockSize);
  const auto* weight_values = static_cast<const std::int8_t*>(weight_values_device_ptr);
  const auto* row_scales = static_cast<const float*>(row_scales_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);

  if (collect_timing) {
    check(cudaEventRecord(start_event), "cudaEventRecord CUDA INT8 row extract start");
  }
  int8_rowwise_extract_row_kernel<<<grid_size, kBlockSize>>>(weight_values, row_scales, cols,
                                                              row_index, output);
  check(cudaGetLastError(), "int8_rowwise_extract_row_kernel launch");
  if (!collect_timing) {
    return 0.0;
  }
  check(cudaEventRecord(stop_event), "cudaEventRecord CUDA INT8 row extract stop");
  check(cudaEventSynchronize(stop_event), "cudaEventSynchronize CUDA INT8 row extract stop");

  float kernel_ms = 0.0F;
  check(cudaEventElapsedTime(&kernel_ms, start_event, stop_event), "cudaEventElapsedTime");
  (void)cudaEventDestroy(start_event);
  (void)cudaEventDestroy(stop_event);
  return static_cast<double>(kernel_ms);
}

double launch_int8_rowwise_repack_to_int4_kernel(const void* source_weight_values_device_ptr,
                                                 const void* source_row_scales_device_ptr,
                                                 std::uint64_t rows, std::uint64_t cols,
                                                 void* packed_weight_values_device_ptr,
                                                 void* packed_row_scales_device_ptr) {
  if (source_weight_values_device_ptr == nullptr || source_row_scales_device_ptr == nullptr ||
      packed_weight_values_device_ptr == nullptr || packed_row_scales_device_ptr == nullptr) {
    throw std::runtime_error("CUDA INT8-to-INT4 rowwise repack device pointer cannot be null");
  }
  if (rows == 0 || cols == 0) {
    throw std::runtime_error("CUDA INT8-to-INT4 rowwise repack dimensions must be non-zero");
  }
  if (rows > static_cast<std::uint64_t>(std::numeric_limits<unsigned int>::max())) {
    throw std::runtime_error("CUDA INT8-to-INT4 rowwise repack row count is too large");
  }

  const auto* source_values = static_cast<const std::int8_t*>(source_weight_values_device_ptr);
  const auto* source_row_scales = static_cast<const float*>(source_row_scales_device_ptr);
  auto* packed_values = static_cast<std::int8_t*>(packed_weight_values_device_ptr);
  auto* packed_row_scales = static_cast<float*>(packed_row_scales_device_ptr);

  EventTimer timer;
  timer.start();
  int8_rowwise_repack_to_int4_kernel<<<static_cast<unsigned int>(rows),
                                       kInt8RowwiseRepackToInt4BlockSize>>>(
      source_values, source_row_scales, rows, cols, packed_values, packed_row_scales);
  check(cudaGetLastError(), "int8_rowwise_repack_to_int4_kernel launch");
  return timer.stop();
}

double launch_int8_rowwise_matvec_kernel(const void* weight_values_device_ptr,
                                         const void* row_scales_device_ptr, std::uint64_t cols,
                                         const void* input_values_device_ptr, float input_scale,
                                         void* output_device_ptr, std::size_t output_count) {
  if (weight_values_device_ptr == nullptr) {
    throw std::runtime_error("CUDA INT8 rowwise matvec weight device pointer cannot be null");
  }
  if (row_scales_device_ptr == nullptr) {
    throw std::runtime_error("CUDA INT8 rowwise matvec row scale device pointer cannot be null");
  }
  if (input_values_device_ptr == nullptr) {
    throw std::runtime_error("CUDA INT8 rowwise matvec input device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA INT8 rowwise matvec output device pointer cannot be null");
  }
  if (!std::isfinite(input_scale) || input_scale <= 0.0F) {
    throw std::runtime_error("CUDA INT8 rowwise matvec input scale must be finite and positive");
  }
  if (output_count == 0) {
    return 0.0;
  }

  const auto use_eighth_warp_per_row =
      should_use_int8_eighth_warp_per_row_matvec(output_count, cols);
  const auto use_half_warp_per_row =
      !use_eighth_warp_per_row && should_use_int8_half_warp_per_row_matvec(output_count, cols);
  const auto use_warp_per_row =
      !use_half_warp_per_row && should_use_int8_warp_per_row_matvec(output_count, cols);
  const auto kBlockSize = use_half_warp_per_row ? kInt8HalfWarpPerRowBlockSize
                          : (use_eighth_warp_per_row || use_warp_per_row)
                              ? kInt8WarpPerRowBlockSize
                              : choose_int8_rowwise_matvec_block_size(output_count);
  const auto rows_per_block = use_eighth_warp_per_row ? kBlockSize / 8
                              : use_half_warp_per_row ? kBlockSize / 16
                              : use_warp_per_row      ? kBlockSize / kInt8WarpSize
                                                      : kBlockSize;
  if (output_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) *
                         static_cast<std::size_t>(rows_per_block)) {
    throw std::runtime_error("CUDA INT8 rowwise matvec output is too large for one kernel launch");
  }

  const auto grid_size =
      static_cast<int>((output_count + static_cast<std::size_t>(rows_per_block) - 1) /
                       static_cast<std::size_t>(rows_per_block));
  const auto* weight_values = static_cast<const std::int8_t*>(weight_values_device_ptr);
  const auto* row_scales = static_cast<const float*>(row_scales_device_ptr);
  const auto* input_values = static_cast<const std::int8_t*>(input_values_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);

  EventTimer timer;
  timer.start();
  if (use_eighth_warp_per_row) {
    int8_rowwise_eighth_warp_per_row_matvec_kernel<<<grid_size, kBlockSize>>>(
        weight_values, row_scales, cols, input_values, input_scale, nullptr, output, output_count);
  } else if (use_half_warp_per_row) {
    int8_rowwise_half_warp_per_row_matvec_kernel<<<grid_size, kBlockSize>>>(
        weight_values, row_scales, cols, input_values, input_scale, nullptr, output, output_count);
  } else if (use_warp_per_row) {
    int8_rowwise_warp_per_row_matvec_kernel<<<grid_size, kBlockSize>>>(
        weight_values, row_scales, cols, input_values, input_scale, nullptr, output, output_count);
  } else {
    int8_rowwise_matvec_kernel<<<grid_size, kBlockSize>>>(
        weight_values, row_scales, cols, input_values, input_scale, nullptr, output, output_count);
  }
  check(cudaGetLastError(), "int8_rowwise_matvec_kernel launch");
  return timer.stop();
}

double launch_int4_rowwise_matvec_kernel(const void* weight_values_device_ptr,
                                         const void* row_scales_device_ptr, std::uint64_t cols,
                                         const void* input_values_device_ptr, float input_scale,
                                         const void* device_input_scale_device_ptr,
                                         const void* device_input_sum_device_ptr,
                                         void* output_device_ptr, std::size_t output_count) {
  if (weight_values_device_ptr == nullptr || row_scales_device_ptr == nullptr ||
      input_values_device_ptr == nullptr || output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA INT4 rowwise matvec device pointer cannot be null");
  }
  if (device_input_scale_device_ptr == nullptr &&
      (!std::isfinite(input_scale) || input_scale <= 0.0F)) {
    throw std::runtime_error("CUDA INT4 rowwise matvec input scale must be finite and positive");
  }
  if (output_count == 0) {
    return 0.0;
  }

  const auto use_warp_per_row = should_use_int8_warp_per_row_matvec(output_count, cols);
  const auto kBlockSize = use_warp_per_row ? kInt8WarpPerRowBlockSize
                                           : choose_int8_rowwise_matvec_block_size(output_count);
  const auto rows_per_block = use_warp_per_row ? kBlockSize / kInt8WarpSize : kBlockSize;
  if (output_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) *
                         static_cast<std::size_t>(rows_per_block)) {
    throw std::runtime_error("CUDA INT4 rowwise matvec output is too large for one kernel launch");
  }
  const auto grid_size =
      static_cast<int>((output_count + static_cast<std::size_t>(rows_per_block) - 1) /
                       static_cast<std::size_t>(rows_per_block));
  const auto* weights = static_cast<const std::int8_t*>(weight_values_device_ptr);
  const auto* scales = static_cast<const float*>(row_scales_device_ptr);
  const auto* input = static_cast<const std::int8_t*>(input_values_device_ptr);
  const auto* device_scale = static_cast<const float*>(device_input_scale_device_ptr);
  const auto* device_sum = static_cast<const std::int32_t*>(device_input_sum_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);

  EventTimer timer;
  timer.start();
  // Offset-binary DP4A only applies to complete groups of four weights.  The
  // scalar tail path still unpacks signed INT4 values, so it must not apply
  // the offset correction for widths that are not divisible by four.
  const bool use_offset_binary = device_sum != nullptr && (cols & 3U) == 0U;
  if (use_offset_binary) {
    if (use_warp_per_row) {
      int4_rowwise_warp_per_row_matvec_kernel<true>
          <<<grid_size, kBlockSize>>>(weights, scales, cols, input, input_scale, device_scale,
                                      device_sum, output, output_count);
    } else {
      int4_rowwise_matvec_kernel<true><<<grid_size, kBlockSize>>>(weights, scales, cols, input,
                                                                  input_scale, device_scale,
                                                                  device_sum, output, output_count);
    }
  } else if (use_warp_per_row) {
    int4_rowwise_warp_per_row_matvec_kernel<false><<<grid_size, kBlockSize>>>(
        weights, scales, cols, input, input_scale, device_scale, nullptr, output, output_count);
  } else {
    int4_rowwise_matvec_kernel<false><<<grid_size, kBlockSize>>>(
        weights, scales, cols, input, input_scale, device_scale, nullptr, output, output_count);
  }
  check(cudaGetLastError(), "int4_rowwise_matvec_kernel launch");
  return timer.stop();
}

double launch_int4_rowwise_prefix_dual_matvec_kernel(
    const void* first_weight_values_device_ptr, const void* first_row_scales_device_ptr,
    std::uint64_t first_rows, const void* second_weight_values_device_ptr,
    const void* second_row_scales_device_ptr, std::uint64_t second_rows, std::uint64_t cols,
    const void* input_values_device_ptr, float input_scale, const void* input_scale_device_ptr,
    const void* input_sum_device_ptr, void* first_output_device_ptr,
    void* second_output_device_ptr) {
  if (first_weight_values_device_ptr == nullptr || first_row_scales_device_ptr == nullptr ||
      second_weight_values_device_ptr == nullptr || second_row_scales_device_ptr == nullptr ||
      input_values_device_ptr == nullptr || first_output_device_ptr == nullptr ||
      second_output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA INT4 prefix dual rowwise matvec device pointer cannot be null");
  }
  if (input_scale_device_ptr == nullptr && (!std::isfinite(input_scale) || input_scale <= 0.0F)) {
    throw std::runtime_error(
        "CUDA INT4 prefix dual rowwise matvec input scale must be finite and positive");
  }
  if (first_rows == 0 || second_rows == 0 || second_rows > first_rows || cols == 0) {
    throw std::runtime_error("CUDA INT4 prefix dual rowwise matvec shape is invalid");
  }

  const auto use_warp_per_row = should_use_int8_warp_per_row_matvec(
      checked_to_size(first_rows, "CUDA INT4 prefix dual rowwise row count"), cols);
  const auto kBlockSize = use_warp_per_row ? kInt8WarpPerRowBlockSize : 128;
  const auto rows_per_block = use_warp_per_row ? kBlockSize / kInt8WarpSize : kBlockSize;
  if (first_rows > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) * rows_per_block) {
    throw std::runtime_error("CUDA INT4 prefix dual rowwise matvec output is too large");
  }
  const auto grid_size = static_cast<int>((first_rows + rows_per_block - 1) / rows_per_block);
  const auto* first_weight_values = static_cast<const std::int8_t*>(first_weight_values_device_ptr);
  const auto* first_row_scales = static_cast<const float*>(first_row_scales_device_ptr);
  const auto* second_weight_values =
      static_cast<const std::int8_t*>(second_weight_values_device_ptr);
  const auto* second_row_scales = static_cast<const float*>(second_row_scales_device_ptr);
  const auto* input_values = static_cast<const std::int8_t*>(input_values_device_ptr);
  const auto* device_input_scale = static_cast<const float*>(input_scale_device_ptr);
  const auto* device_input_sum = static_cast<const std::int32_t*>(input_sum_device_ptr);
  auto* first_output = static_cast<float*>(first_output_device_ptr);
  auto* second_output = static_cast<float*>(second_output_device_ptr);

  EventTimer timer;
  timer.start();
  // See the single-projection launcher above: the scalar tail uses signed
  // unpacking and therefore cannot use the offset-binary correction.
  const bool use_offset_binary = device_input_sum != nullptr && (cols & 3U) == 0U;
  if (use_offset_binary) {
    if (use_warp_per_row) {
      int4_rowwise_warp_per_row_prefix_dual_matvec_kernel<true><<<grid_size, kBlockSize>>>(
          first_weight_values, first_row_scales, first_rows, second_weight_values,
          second_row_scales, second_rows, cols, input_values, input_scale, device_input_scale,
          device_input_sum, first_output, second_output);
    } else {
      int4_rowwise_prefix_dual_matvec_kernel<true><<<grid_size, kBlockSize>>>(
          first_weight_values, first_row_scales, first_rows, second_weight_values,
          second_row_scales, second_rows, cols, input_values, input_scale, device_input_scale,
          device_input_sum, first_output, second_output);
    }
  } else if (use_warp_per_row) {
    int4_rowwise_warp_per_row_prefix_dual_matvec_kernel<false><<<grid_size, kBlockSize>>>(
        first_weight_values, first_row_scales, first_rows, second_weight_values, second_row_scales,
        second_rows, cols, input_values, input_scale, device_input_scale, nullptr, first_output,
        second_output);
  } else {
    int4_rowwise_prefix_dual_matvec_kernel<false><<<grid_size, kBlockSize>>>(
        first_weight_values, first_row_scales, first_rows, second_weight_values, second_row_scales,
        second_rows, cols, input_values, input_scale, device_input_scale, nullptr, first_output,
        second_output);
  }
  check(cudaGetLastError(), "int4_rowwise_prefix_dual_matvec_kernel launch");
  return timer.stop();
}

double launch_int8_rowwise_dual_matvec_kernel(
    const void* first_weight_values_device_ptr, const void* first_row_scales_device_ptr,
    const void* second_weight_values_device_ptr, const void* second_row_scales_device_ptr,
    std::uint64_t cols, const void* input_values_device_ptr, float input_scale,
    void* first_output_device_ptr, void* second_output_device_ptr, std::size_t output_count) {
  if (first_weight_values_device_ptr == nullptr || second_weight_values_device_ptr == nullptr) {
    throw std::runtime_error("CUDA INT8 dual rowwise matvec weight device pointer cannot be null");
  }
  if (first_row_scales_device_ptr == nullptr || second_row_scales_device_ptr == nullptr) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise matvec row scale device pointer cannot be null");
  }
  if (input_values_device_ptr == nullptr) {
    throw std::runtime_error("CUDA INT8 dual rowwise matvec input device pointer cannot be null");
  }
  if (first_output_device_ptr == nullptr || second_output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA INT8 dual rowwise matvec output device pointer cannot be null");
  }
  if (!std::isfinite(input_scale) || input_scale <= 0.0F) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise matvec input scale must be finite and positive");
  }
  if (output_count == 0) {
    return 0.0;
  }

  const auto use_warp_per_row = should_use_int8_warp_per_row_dual_matvec(output_count, cols);
  const auto use_warp_per_row_1024 = use_warp_per_row && cols == 1024;
  const auto kBlockSize = use_warp_per_row ? kInt8WarpPerRowBlockSize
                                           : choose_int8_rowwise_matvec_block_size(output_count);
  const auto rows_per_block = use_warp_per_row ? kBlockSize / kInt8WarpSize : kBlockSize;
  if (output_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) *
                         static_cast<std::size_t>(rows_per_block)) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise matvec output is too large for one kernel launch");
  }

  const auto grid_size =
      static_cast<int>((output_count + static_cast<std::size_t>(rows_per_block) - 1) /
                       static_cast<std::size_t>(rows_per_block));
  const auto* first_weight_values = static_cast<const std::int8_t*>(first_weight_values_device_ptr);
  const auto* first_row_scales = static_cast<const float*>(first_row_scales_device_ptr);
  const auto* second_weight_values =
      static_cast<const std::int8_t*>(second_weight_values_device_ptr);
  const auto* second_row_scales = static_cast<const float*>(second_row_scales_device_ptr);
  const auto* input_values = static_cast<const std::int8_t*>(input_values_device_ptr);
  auto* first_output = static_cast<float*>(first_output_device_ptr);
  auto* second_output = static_cast<float*>(second_output_device_ptr);

  EventTimer timer;
  timer.start();
  if (use_warp_per_row_1024) {
    int8_rowwise_warp_per_row_dual_1024_matvec_kernel<<<grid_size, kBlockSize>>>(
        first_weight_values, first_row_scales, second_weight_values, second_row_scales,
        input_values, input_scale, nullptr, first_output, second_output, output_count);
  } else if (use_warp_per_row) {
    int8_rowwise_warp_per_row_dual_matvec_kernel<<<grid_size, kBlockSize>>>(
        first_weight_values, first_row_scales, second_weight_values, second_row_scales, cols,
        input_values, input_scale, nullptr, first_output, second_output, output_count);
  } else {
    int8_rowwise_dual_matvec_kernel<<<grid_size, kBlockSize>>>(
        first_weight_values, first_row_scales, second_weight_values, second_row_scales, cols,
        input_values, input_scale, nullptr, first_output, second_output, output_count);
  }
  check(cudaGetLastError(), "int8_rowwise_dual_matvec_kernel launch");
  return timer.stop();
}

double launch_int8_rowwise_matvec_device_scale_kernel(
    const void* weight_values_device_ptr, const void* row_scales_device_ptr, std::uint64_t cols,
    const void* input_values_device_ptr, const void* input_scale_device_ptr,
    void* output_device_ptr, std::size_t output_count) {
  if (weight_values_device_ptr == nullptr || row_scales_device_ptr == nullptr ||
      input_values_device_ptr == nullptr || input_scale_device_ptr == nullptr ||
      output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA INT8 rowwise device-scale matvec device pointer cannot be null");
  }
  if (output_count == 0) {
    return 0.0;
  }

  const auto use_eighth_warp_per_row =
      should_use_int8_eighth_warp_per_row_matvec(output_count, cols);
  const auto use_half_warp_per_row =
      !use_eighth_warp_per_row && should_use_int8_half_warp_per_row_matvec(output_count, cols);
  const auto use_warp_per_row =
      !use_half_warp_per_row && should_use_int8_warp_per_row_matvec(output_count, cols);
  const auto kBlockSize = use_half_warp_per_row ? kInt8HalfWarpPerRowBlockSize
                          : (use_eighth_warp_per_row || use_warp_per_row)
                              ? kInt8WarpPerRowBlockSize
                              : choose_int8_rowwise_matvec_block_size(output_count);
  const auto rows_per_block = use_eighth_warp_per_row ? kBlockSize / 8
                              : use_half_warp_per_row ? kBlockSize / 16
                              : use_warp_per_row      ? kBlockSize / kInt8WarpSize
                                                      : kBlockSize;
  if (output_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) *
                         static_cast<std::size_t>(rows_per_block)) {
    throw std::runtime_error(
        "CUDA INT8 rowwise device-scale matvec output is too large for one kernel launch");
  }
  const auto grid_size =
      static_cast<int>((output_count + static_cast<std::size_t>(rows_per_block) - 1) /
                       static_cast<std::size_t>(rows_per_block));
  const auto* weight_values = static_cast<const std::int8_t*>(weight_values_device_ptr);
  const auto* row_scales = static_cast<const float*>(row_scales_device_ptr);
  const auto* input_values = static_cast<const std::int8_t*>(input_values_device_ptr);
  const auto* input_scale = static_cast<const float*>(input_scale_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);

  EventTimer timer;
  timer.start();
  if (use_eighth_warp_per_row) {
    int8_rowwise_eighth_warp_per_row_matvec_kernel<<<grid_size, kBlockSize>>>(
        weight_values, row_scales, cols, input_values, 0.0F, input_scale, output, output_count);
  } else if (use_half_warp_per_row) {
    int8_rowwise_half_warp_per_row_matvec_kernel<<<grid_size, kBlockSize>>>(
        weight_values, row_scales, cols, input_values, 0.0F, input_scale, output, output_count);
  } else if (use_warp_per_row) {
    int8_rowwise_warp_per_row_matvec_kernel<<<grid_size, kBlockSize>>>(
        weight_values, row_scales, cols, input_values, 0.0F, input_scale, output, output_count);
  } else {
    int8_rowwise_matvec_kernel<<<grid_size, kBlockSize>>>(
        weight_values, row_scales, cols, input_values, 0.0F, input_scale, output, output_count);
  }
  check(cudaGetLastError(), "int8_rowwise_matvec device-scale kernel launch");
  return timer.stop();
}

double launch_int8_rowwise_matvec_device_scale_add_kernel(
    const void* weight_values_device_ptr, const void* row_scales_device_ptr, std::uint64_t cols,
    const void* input_values_device_ptr, const void* input_scale_device_ptr,
    const void* addend_device_ptr, void* output_device_ptr, std::size_t output_count) {
  if (weight_values_device_ptr == nullptr || row_scales_device_ptr == nullptr ||
      input_values_device_ptr == nullptr || input_scale_device_ptr == nullptr ||
      addend_device_ptr == nullptr || output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA INT8 rowwise device-scale add matvec device pointer cannot be null");
  }
  if (output_count == 0) {
    return 0.0;
  }

  const auto use_warp_per_row = should_use_int8_warp_per_row_matvec(output_count, cols);
  const auto kBlockSize = use_warp_per_row ? kInt8WarpPerRowBlockSize
                                           : choose_int8_rowwise_matvec_block_size(output_count);
  const auto rows_per_block = use_warp_per_row ? kBlockSize / kInt8WarpSize : kBlockSize;
  if (output_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) *
                         static_cast<std::size_t>(rows_per_block)) {
    throw std::runtime_error(
        "CUDA INT8 rowwise device-scale add matvec output is too large for one kernel launch");
  }

  const auto grid_size =
      static_cast<int>((output_count + static_cast<std::size_t>(rows_per_block) - 1) /
                       static_cast<std::size_t>(rows_per_block));
  const auto* weight_values = static_cast<const std::int8_t*>(weight_values_device_ptr);
  const auto* row_scales = static_cast<const float*>(row_scales_device_ptr);
  const auto* input_values = static_cast<const std::int8_t*>(input_values_device_ptr);
  const auto* input_scale = static_cast<const float*>(input_scale_device_ptr);
  const auto* addend = static_cast<const float*>(addend_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);

  EventTimer timer;
  timer.start();
  if (use_warp_per_row) {
    int8_rowwise_warp_per_row_matvec_add_kernel<<<grid_size, kBlockSize>>>(
        weight_values, row_scales, cols, input_values, input_scale, addend, output, output_count);
  } else {
    int8_rowwise_matvec_add_kernel<<<grid_size, kBlockSize>>>(
        weight_values, row_scales, cols, input_values, input_scale, addend, output, output_count);
  }
  check(cudaGetLastError(), "int8_rowwise_matvec device-scale add kernel launch");
  return timer.stop();
}

double launch_int8_rowwise_dual_matvec_device_scale_kernel(
    const void* first_weight_values_device_ptr, const void* first_row_scales_device_ptr,
    const void* second_weight_values_device_ptr, const void* second_row_scales_device_ptr,
    std::uint64_t cols, const void* input_values_device_ptr, const void* input_scale_device_ptr,
    void* first_output_device_ptr, void* second_output_device_ptr, std::size_t output_count) {
  if (first_weight_values_device_ptr == nullptr || first_row_scales_device_ptr == nullptr ||
      second_weight_values_device_ptr == nullptr || second_row_scales_device_ptr == nullptr ||
      input_values_device_ptr == nullptr || input_scale_device_ptr == nullptr ||
      first_output_device_ptr == nullptr || second_output_device_ptr == nullptr) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise device-scale matvec device pointer cannot be null");
  }
  if (output_count == 0) {
    return 0.0;
  }

  const auto use_warp_per_row = should_use_int8_warp_per_row_dual_matvec(output_count, cols);
  const auto use_warp_per_row_1024 = use_warp_per_row && cols == 1024;
  const auto kBlockSize = use_warp_per_row ? kInt8WarpPerRowBlockSize
                                           : choose_int8_rowwise_matvec_block_size(output_count);
  const auto rows_per_block = use_warp_per_row ? kBlockSize / kInt8WarpSize : kBlockSize;
  if (output_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) *
                         static_cast<std::size_t>(rows_per_block)) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise device-scale matvec output is too large for one kernel launch");
  }
  const auto grid_size =
      static_cast<int>((output_count + static_cast<std::size_t>(rows_per_block) - 1) /
                       static_cast<std::size_t>(rows_per_block));
  const auto* first_weight_values = static_cast<const std::int8_t*>(first_weight_values_device_ptr);
  const auto* first_row_scales = static_cast<const float*>(first_row_scales_device_ptr);
  const auto* second_weight_values =
      static_cast<const std::int8_t*>(second_weight_values_device_ptr);
  const auto* second_row_scales = static_cast<const float*>(second_row_scales_device_ptr);
  const auto* input_values = static_cast<const std::int8_t*>(input_values_device_ptr);
  const auto* input_scale = static_cast<const float*>(input_scale_device_ptr);
  auto* first_output = static_cast<float*>(first_output_device_ptr);
  auto* second_output = static_cast<float*>(second_output_device_ptr);

  EventTimer timer;
  timer.start();
  if (use_warp_per_row_1024) {
    int8_rowwise_warp_per_row_dual_1024_matvec_kernel<<<grid_size, kBlockSize>>>(
        first_weight_values, first_row_scales, second_weight_values, second_row_scales,
        input_values, 0.0F, input_scale, first_output, second_output, output_count);
  } else if (use_warp_per_row) {
    int8_rowwise_warp_per_row_dual_matvec_kernel<<<grid_size, kBlockSize>>>(
        first_weight_values, first_row_scales, second_weight_values, second_row_scales, cols,
        input_values, 0.0F, input_scale, first_output, second_output, output_count);
  } else {
    int8_rowwise_dual_matvec_kernel<<<grid_size, kBlockSize>>>(
        first_weight_values, first_row_scales, second_weight_values, second_row_scales, cols,
        input_values, 0.0F, input_scale, first_output, second_output, output_count);
  }
  check(cudaGetLastError(), "int8_rowwise_dual_matvec device-scale kernel launch");
  return timer.stop();
}

double launch_int8_rowwise_dual_matvec_device_scale_warp_per_row_kernel(
    const void* first_weight_values_device_ptr, const void* first_row_scales_device_ptr,
    const void* second_weight_values_device_ptr, const void* second_row_scales_device_ptr,
    std::uint64_t cols, const void* input_values_device_ptr, const void* input_scale_device_ptr,
    void* first_output_device_ptr, void* second_output_device_ptr, std::size_t output_count) {
  if (first_weight_values_device_ptr == nullptr || first_row_scales_device_ptr == nullptr ||
      second_weight_values_device_ptr == nullptr || second_row_scales_device_ptr == nullptr ||
      input_values_device_ptr == nullptr || input_scale_device_ptr == nullptr ||
      first_output_device_ptr == nullptr || second_output_device_ptr == nullptr) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise forced warp device-scale matvec device pointer cannot be null");
  }
  if (output_count == 0) {
    return 0.0;
  }
  if (cols < kInt8WarpPerRowMinCols || (cols & 3U) != 0U) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise forced warp device-scale matvec requires DP4A-aligned columns");
  }
  const auto rows_per_block = kInt8WarpPerRowBlockSize / kInt8WarpSize;
  if (output_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) *
                         static_cast<std::size_t>(rows_per_block)) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise forced warp device-scale matvec output is too large for one kernel launch");
  }
  const auto grid_size =
      static_cast<int>((output_count + static_cast<std::size_t>(rows_per_block) - 1U) /
                       static_cast<std::size_t>(rows_per_block));
  const auto* first_weight_values = static_cast<const std::int8_t*>(first_weight_values_device_ptr);
  const auto* first_row_scales = static_cast<const float*>(first_row_scales_device_ptr);
  const auto* second_weight_values =
      static_cast<const std::int8_t*>(second_weight_values_device_ptr);
  const auto* second_row_scales = static_cast<const float*>(second_row_scales_device_ptr);
  const auto* input_values = static_cast<const std::int8_t*>(input_values_device_ptr);
  const auto* input_scale = static_cast<const float*>(input_scale_device_ptr);
  auto* first_output = static_cast<float*>(first_output_device_ptr);
  auto* second_output = static_cast<float*>(second_output_device_ptr);

  EventTimer timer;
  timer.start();
  if (cols == 1024) {
    int8_rowwise_warp_per_row_dual_1024_matvec_kernel<<<grid_size,
                                                         kInt8WarpPerRowBlockSize>>>(
        first_weight_values, first_row_scales, second_weight_values, second_row_scales,
        input_values, 0.0F, input_scale, first_output, second_output, output_count);
  } else {
    int8_rowwise_warp_per_row_dual_matvec_kernel<<<grid_size, kInt8WarpPerRowBlockSize>>>(
        first_weight_values, first_row_scales, second_weight_values, second_row_scales, cols,
        input_values, 0.0F, input_scale, first_output, second_output, output_count);
  }
  check(cudaGetLastError(), "int8_rowwise_dual_matvec forced warp device-scale kernel launch");
  return timer.stop();
}

double launch_int8_rowwise_dual_matvec_silu_f32_partial_device_scale_kernel(
    const void* first_weight_values_device_ptr, const void* first_row_scales_device_ptr,
    const void* second_weight_values_device_ptr, const void* second_row_scales_device_ptr,
    std::uint64_t cols, const void* input_values_device_ptr, const void* input_scale_device_ptr,
    void* fused_output_device_ptr, void* partials_device_ptr, std::size_t output_count) {
  if (first_weight_values_device_ptr == nullptr || second_weight_values_device_ptr == nullptr ||
      first_row_scales_device_ptr == nullptr || second_row_scales_device_ptr == nullptr ||
      input_values_device_ptr == nullptr || input_scale_device_ptr == nullptr ||
      fused_output_device_ptr == nullptr || partials_device_ptr == nullptr) {
    throw std::runtime_error(
        "CUDA INT8 fused gate/up SiLU device pointer cannot be null");
  }
  if (output_count == 0) {
    return 0.0;
  }
  if (!should_use_int8_warp_per_row_dual_matvec(output_count, cols)) {
    throw std::runtime_error(
        "CUDA INT8 fused gate/up SiLU requires a wide warp-per-row W8 shape");
  }

  constexpr auto kBlockSize = kInt8WarpPerRowBlockSize;
  constexpr auto kRowsPerBlock = kBlockSize / kInt8WarpSize;
  const auto grid_size = static_cast<int>((output_count + kRowsPerBlock - 1) / kRowsPerBlock);
  const auto* first_weight_values =
      static_cast<const std::int8_t*>(first_weight_values_device_ptr);
  const auto* first_row_scales = static_cast<const float*>(first_row_scales_device_ptr);
  const auto* second_weight_values =
      static_cast<const std::int8_t*>(second_weight_values_device_ptr);
  const auto* second_row_scales = static_cast<const float*>(second_row_scales_device_ptr);
  const auto* input_values = static_cast<const std::int8_t*>(input_values_device_ptr);
  const auto* input_scale = static_cast<const float*>(input_scale_device_ptr);
  auto* fused_output = static_cast<float*>(fused_output_device_ptr);
  auto* partials = static_cast<float*>(partials_device_ptr);

  EventTimer timer;
  timer.start();
  int8_rowwise_warp_per_row_dual_silu_f32_partial_kernel<<<grid_size, kBlockSize>>>(
      first_weight_values, first_row_scales, second_weight_values, second_row_scales, cols,
      input_values, input_scale, fused_output, partials, nullptr, output_count);
  check(cudaGetLastError(),
        "int8_rowwise_warp_per_row_dual_silu_f32_partial_kernel launch");
  return timer.stop();
}

double launch_int8_rowwise_dual_matvec_silu_f32_max_abs_device_scale_kernel(
    const void* first_weight_values_device_ptr, const void* first_row_scales_device_ptr,
    const void* second_weight_values_device_ptr, const void* second_row_scales_device_ptr,
    std::uint64_t cols, const void* input_values_device_ptr, const void* input_scale_device_ptr,
    void* fused_output_device_ptr, void* max_abs_device_ptr, std::size_t output_count) {
  if (first_weight_values_device_ptr == nullptr || second_weight_values_device_ptr == nullptr ||
      first_row_scales_device_ptr == nullptr || second_row_scales_device_ptr == nullptr ||
      input_values_device_ptr == nullptr || input_scale_device_ptr == nullptr ||
      fused_output_device_ptr == nullptr || max_abs_device_ptr == nullptr) {
    throw std::runtime_error(
        "CUDA INT8 fused gate/up SiLU direct-max device pointer cannot be null");
  }
  if (output_count == 0) {
    return 0.0;
  }
  if (!should_use_int8_warp_per_row_dual_matvec(output_count, cols)) {
    throw std::runtime_error(
        "CUDA INT8 fused gate/up SiLU direct-max requires a wide warp-per-row W8 shape");
  }

  constexpr auto kBlockSize = kInt8WarpPerRowBlockSize;
  constexpr auto kRowsPerBlock = kBlockSize / kInt8WarpSize;
  const auto grid_size = static_cast<int>((output_count + kRowsPerBlock - 1) / kRowsPerBlock);
  const auto* first_weight_values =
      static_cast<const std::int8_t*>(first_weight_values_device_ptr);
  const auto* first_row_scales = static_cast<const float*>(first_row_scales_device_ptr);
  const auto* second_weight_values =
      static_cast<const std::int8_t*>(second_weight_values_device_ptr);
  const auto* second_row_scales = static_cast<const float*>(second_row_scales_device_ptr);
  const auto* input_values = static_cast<const std::int8_t*>(input_values_device_ptr);
  const auto* input_scale = static_cast<const float*>(input_scale_device_ptr);
  auto* fused_output = static_cast<float*>(fused_output_device_ptr);
  auto* max_abs = static_cast<float*>(max_abs_device_ptr);

  check(cudaMemsetAsync(max_abs, 0, sizeof(*max_abs), cudaStreamPerThread),
        "cudaMemsetAsync CUDA INT8 fused gate/up SiLU direct max");
  EventTimer timer;
  timer.start();
  int8_rowwise_warp_per_row_dual_silu_f32_partial_kernel<<<grid_size, kBlockSize>>>(
      first_weight_values, first_row_scales, second_weight_values, second_row_scales, cols,
      input_values, input_scale, fused_output, nullptr, max_abs, output_count);
  check(cudaGetLastError(),
        "int8_rowwise_dual_matvec fused gate/up SiLU direct-max kernel launch");
  return timer.stop();
}

double launch_int8_rowwise_prefix_dual_matvec_device_scale_kernel(
    const void* first_weight_values_device_ptr, const void* first_row_scales_device_ptr,
    std::uint64_t first_rows, const void* second_weight_values_device_ptr,
    const void* second_row_scales_device_ptr, std::uint64_t second_rows, std::uint64_t cols,
    const void* input_values_device_ptr, const void* input_scale_device_ptr,
    void* first_output_device_ptr, void* second_output_device_ptr) {
  if (first_weight_values_device_ptr == nullptr || first_row_scales_device_ptr == nullptr ||
      second_weight_values_device_ptr == nullptr || second_row_scales_device_ptr == nullptr ||
      input_values_device_ptr == nullptr || input_scale_device_ptr == nullptr ||
      first_output_device_ptr == nullptr || second_output_device_ptr == nullptr) {
    throw std::runtime_error(
        "CUDA INT8 prefix dual rowwise device-scale matvec device pointer cannot be null");
  }
  if (first_rows == 0 || second_rows == 0 || second_rows > first_rows || cols == 0) {
    throw std::runtime_error("CUDA INT8 prefix dual rowwise device-scale matvec shape is invalid");
  }

  const auto use_warp_per_row = should_use_int8_warp_per_row_matvec(
      checked_to_size(first_rows, "CUDA INT8 prefix dual rowwise row count"), cols);
  const auto use_warp_per_row_1024 = use_warp_per_row && cols == 1024;
  const auto kBlockSize = use_warp_per_row ? kInt8WarpPerRowBlockSize : 128;
  const auto rows_per_block = use_warp_per_row ? kBlockSize / kInt8WarpSize : kBlockSize;
  if (first_rows > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) * rows_per_block) {
    throw std::runtime_error(
        "CUDA INT8 prefix dual rowwise device-scale matvec output is too large");
  }
  const auto grid_size = static_cast<int>((first_rows + rows_per_block - 1) / rows_per_block);
  const auto* first_weight_values = static_cast<const std::int8_t*>(first_weight_values_device_ptr);
  const auto* first_row_scales = static_cast<const float*>(first_row_scales_device_ptr);
  const auto* second_weight_values =
      static_cast<const std::int8_t*>(second_weight_values_device_ptr);
  const auto* second_row_scales = static_cast<const float*>(second_row_scales_device_ptr);
  const auto* input_values = static_cast<const std::int8_t*>(input_values_device_ptr);
  const auto* input_scale = static_cast<const float*>(input_scale_device_ptr);
  auto* first_output = static_cast<float*>(first_output_device_ptr);
  auto* second_output = static_cast<float*>(second_output_device_ptr);

  EventTimer timer;
  timer.start();
  if (use_warp_per_row_1024) {
    int8_rowwise_warp_per_row_prefix_dual_1024_matvec_kernel<<<grid_size, kBlockSize>>>(
        first_weight_values, first_row_scales, first_rows, second_weight_values, second_row_scales,
        second_rows, input_values, input_scale, first_output, second_output);
  } else if (use_warp_per_row) {
    int8_rowwise_warp_per_row_prefix_dual_matvec_kernel<<<grid_size, kBlockSize>>>(
        first_weight_values, first_row_scales, first_rows, second_weight_values, second_row_scales,
        second_rows, cols, input_values, input_scale, first_output, second_output);
  } else {
    int8_rowwise_prefix_dual_matvec_kernel<<<grid_size, kBlockSize>>>(
        first_weight_values, first_row_scales, first_rows, second_weight_values, second_row_scales,
        second_rows, cols, input_values, input_scale, first_output, second_output);
  }
  check(cudaGetLastError(), "int8_rowwise_prefix_dual_matvec device-scale kernel launch");
  return timer.stop();
}

double launch_int8_rowwise_quad_prefix_matvec_device_scale_kernel(
    const void* first_weight_values_device_ptr, const void* first_row_scales_device_ptr,
    std::uint64_t first_rows, const void* second_weight_values_device_ptr,
    const void* second_row_scales_device_ptr, std::uint64_t second_rows,
    const void* third_weight_values_device_ptr, const void* third_row_scales_device_ptr,
    std::uint64_t third_rows, const void* fourth_weight_values_device_ptr,
    const void* fourth_row_scales_device_ptr, std::uint64_t fourth_rows, std::uint64_t cols,
    const void* input_values_device_ptr, const void* input_scale_device_ptr,
    void* first_output_device_ptr, void* second_output_device_ptr,
    void* third_output_device_ptr, void* fourth_output_device_ptr) {
  if (first_weight_values_device_ptr == nullptr || first_row_scales_device_ptr == nullptr ||
      second_weight_values_device_ptr == nullptr || second_row_scales_device_ptr == nullptr ||
      third_weight_values_device_ptr == nullptr || third_row_scales_device_ptr == nullptr ||
      fourth_weight_values_device_ptr == nullptr || fourth_row_scales_device_ptr == nullptr ||
      input_values_device_ptr == nullptr || input_scale_device_ptr == nullptr ||
      first_output_device_ptr == nullptr || second_output_device_ptr == nullptr ||
      third_output_device_ptr == nullptr || fourth_output_device_ptr == nullptr) {
    throw std::runtime_error(
        "CUDA INT8 quad prefix rowwise device-scale matvec device pointer cannot be null");
  }
  if (first_rows == 0 || second_rows == 0 || third_rows == 0 || fourth_rows == 0 ||
      second_rows > first_rows || third_rows > second_rows || fourth_rows > third_rows ||
      cols == 0) {
    throw std::runtime_error("CUDA INT8 quad prefix rowwise device-scale matvec shape is invalid");
  }

  const auto first_rows_size = checked_to_size(first_rows, "CUDA INT8 quad prefix first rows");
  const auto use_warp_per_row =
      should_use_int8_warp_per_row_matvec(first_rows_size, cols);
  const auto block_size = use_warp_per_row ? kInt8WarpPerRowBlockSize : 128;
  const auto rows_per_block = use_warp_per_row ? block_size / kInt8WarpSize : block_size;
  if (first_rows > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) *
                       static_cast<std::uint64_t>(rows_per_block)) {
    throw std::runtime_error("CUDA INT8 quad prefix rowwise device-scale matvec output is too large");
  }
  const auto grid_size = static_cast<int>((first_rows + rows_per_block - 1U) / rows_per_block);
  const auto* first_weight_values =
      static_cast<const std::int8_t*>(first_weight_values_device_ptr);
  const auto* first_row_scales = static_cast<const float*>(first_row_scales_device_ptr);
  const auto* second_weight_values =
      static_cast<const std::int8_t*>(second_weight_values_device_ptr);
  const auto* second_row_scales = static_cast<const float*>(second_row_scales_device_ptr);
  const auto* third_weight_values =
      static_cast<const std::int8_t*>(third_weight_values_device_ptr);
  const auto* third_row_scales = static_cast<const float*>(third_row_scales_device_ptr);
  const auto* fourth_weight_values =
      static_cast<const std::int8_t*>(fourth_weight_values_device_ptr);
  const auto* fourth_row_scales = static_cast<const float*>(fourth_row_scales_device_ptr);
  const auto* input_values = static_cast<const std::int8_t*>(input_values_device_ptr);
  const auto* input_scale = static_cast<const float*>(input_scale_device_ptr);
  auto* first_output = static_cast<float*>(first_output_device_ptr);
  auto* second_output = static_cast<float*>(second_output_device_ptr);
  auto* third_output = static_cast<float*>(third_output_device_ptr);
  auto* fourth_output = static_cast<float*>(fourth_output_device_ptr);

  EventTimer timer;
  timer.start();
  if (use_warp_per_row) {
    int8_rowwise_warp_per_row_quad_prefix_matvec_kernel<<<grid_size, block_size>>>(
        first_weight_values, first_row_scales, first_rows, second_weight_values,
        second_row_scales, second_rows, third_weight_values, third_row_scales, third_rows,
        fourth_weight_values, fourth_row_scales, fourth_rows, cols, input_values, input_scale,
        first_output, second_output, third_output, fourth_output);
  } else {
    int8_rowwise_quad_prefix_matvec_kernel<<<grid_size, block_size>>>(
        first_weight_values, first_row_scales, first_rows, second_weight_values,
        second_row_scales, second_rows, third_weight_values, third_row_scales, third_rows,
        fourth_weight_values, fourth_row_scales, fourth_rows, cols, input_values, input_scale,
        first_output, second_output, third_output, fourth_output);
  }
  check(cudaGetLastError(), "int8_rowwise_quad_prefix_matvec device-scale kernel launch");
  return timer.stop();
}

double launch_int8_rowwise_qkv_matvec_device_scale_kernel(
    const void* q_weight_values_device_ptr, const void* q_row_scales_device_ptr,
    std::uint64_t q_rows, const void* k_weight_values_device_ptr,
    const void* k_row_scales_device_ptr, const void* v_weight_values_device_ptr,
    const void* v_row_scales_device_ptr, std::uint64_t kv_rows, std::uint64_t cols,
    const void* input_values_device_ptr, const void* input_scale_device_ptr,
    void* q_output_device_ptr, void* k_output_device_ptr, void* v_output_device_ptr) {
  if (q_weight_values_device_ptr == nullptr || q_row_scales_device_ptr == nullptr ||
      k_weight_values_device_ptr == nullptr || k_row_scales_device_ptr == nullptr ||
      v_weight_values_device_ptr == nullptr || v_row_scales_device_ptr == nullptr ||
      input_values_device_ptr == nullptr || input_scale_device_ptr == nullptr ||
      q_output_device_ptr == nullptr || k_output_device_ptr == nullptr ||
      v_output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA INT8 QKV device-scale matvec device pointer cannot be null");
  }
  if (q_rows == 0 || kv_rows == 0 || cols == 0 || kv_rows > q_rows) {
    throw std::runtime_error("CUDA INT8 QKV device-scale matvec shape is invalid");
  }

  const auto use_warp_per_row = should_use_int8_warp_per_row_matvec(q_rows, cols);
  const auto kBlockSize = use_warp_per_row ? kInt8WarpPerRowBlockSize : 128;
  const auto rows_per_block = use_warp_per_row ? kBlockSize / kInt8WarpSize : kBlockSize;
  if (q_rows > static_cast<std::uint64_t>(std::numeric_limits<int>::max()) * rows_per_block) {
    throw std::runtime_error("CUDA INT8 QKV device-scale matvec output is too large");
  }
  const auto grid_size = static_cast<int>((q_rows + rows_per_block - 1) / rows_per_block);
  const auto* q_weight_values = static_cast<const std::int8_t*>(q_weight_values_device_ptr);
  const auto* q_row_scales = static_cast<const float*>(q_row_scales_device_ptr);
  const auto* k_weight_values = static_cast<const std::int8_t*>(k_weight_values_device_ptr);
  const auto* k_row_scales = static_cast<const float*>(k_row_scales_device_ptr);
  const auto* v_weight_values = static_cast<const std::int8_t*>(v_weight_values_device_ptr);
  const auto* v_row_scales = static_cast<const float*>(v_row_scales_device_ptr);
  const auto* input_values = static_cast<const std::int8_t*>(input_values_device_ptr);
  const auto* input_scale = static_cast<const float*>(input_scale_device_ptr);
  auto* q_output = static_cast<float*>(q_output_device_ptr);
  auto* k_output = static_cast<float*>(k_output_device_ptr);
  auto* v_output = static_cast<float*>(v_output_device_ptr);

  EventTimer timer;
  timer.start();
  if (use_warp_per_row) {
    int8_rowwise_warp_per_row_qkv_matvec_kernel<<<grid_size, kBlockSize>>>(
        q_weight_values, q_row_scales, q_rows, k_weight_values, k_row_scales, v_weight_values,
        v_row_scales, kv_rows, cols, input_values, input_scale, q_output, k_output, v_output);
  } else {
    int8_rowwise_qkv_matvec_kernel<<<grid_size, kBlockSize>>>(
        q_weight_values, q_row_scales, q_rows, k_weight_values, k_row_scales, v_weight_values,
        v_row_scales, kv_rows, cols, input_values, input_scale, q_output, k_output, v_output);
  }
  check(cudaGetLastError(), "int8_rowwise_qkv_matvec device-scale kernel launch");
  return timer.stop();
}

}  // namespace

CudaKQuantMatvecIntoResult f32_matvec_f32_device_into(const DeviceBuffer& weight,
                                                      const std::vector<std::uint64_t>& dimensions,
                                                      const DeviceBuffer& input,
                                                      DeviceBuffer& output,
                                                      std::size_t output_limit) {
  if (weight.device_index() < 0) {
    throw std::runtime_error("CUDA F32 matvec weight buffer has no device");
  }
  if (input.device_index() < 0) {
    throw std::runtime_error("CUDA F32 matvec input buffer has no device");
  }
  if (output.device_index() < 0) {
    throw std::runtime_error("CUDA F32 matvec output buffer has no device");
  }
  if (weight.device_index() != input.device_index() ||
      weight.device_index() != output.device_index()) {
    throw std::runtime_error("CUDA F32 matvec buffers must be on the same device");
  }
  if (dimensions.size() != 2) {
    throw std::runtime_error("CUDA F32 matvec requires a rank-2 tensor");
  }
  if (dimensions[0] == 0 || dimensions[1] == 0) {
    throw std::runtime_error("CUDA F32 matvec dimensions must be greater than zero");
  }

  const auto cols = dimensions[0];
  const auto rows = dimensions[1];
  const auto element_count = checked_multiply(rows, cols, "CUDA F32 matvec element count");
  const auto required_bytes_u64 =
      checked_multiply(element_count, sizeof(float), "CUDA F32 matvec weight bytes");
  const auto required_bytes = checked_to_size(required_bytes_u64, "CUDA F32 matvec weight bytes");
  if (weight.size_bytes() < required_bytes) {
    throw std::runtime_error("CUDA F32 matvec weight buffer is smaller than required bytes");
  }

  const auto cols_size = checked_to_size(cols, "CUDA F32 matvec input element count");
  const auto input_bytes = bytes_for_f32_count(cols_size, "CUDA F32 matvec input");
  if (input.size_bytes() < input_bytes) {
    throw std::runtime_error("CUDA F32 matvec input buffer is smaller than cols*sizeof(float)");
  }

  const auto output_count_u64 =
      std::min<std::uint64_t>(rows, static_cast<std::uint64_t>(output_limit));
  const auto output_count = checked_to_size(output_count_u64, "CUDA F32 matvec output count");
  const auto output_bytes = bytes_for_f32_count(output_count, "CUDA F32 matvec output");
  if (output.size_bytes() < output_bytes) {
    throw std::runtime_error(
        "CUDA F32 matvec output buffer is smaller than output_count*sizeof(float)");
  }

  CudaKQuantMatvecIntoResult result;
  result.device_index = weight.device_index();
  result.ggml_type = 0;
  result.cols = cols;
  result.rows = rows;
  result.element_count = element_count;
  result.output_count = output_count;
  result.encoded_bytes = required_bytes;
  result.input_bytes = input_bytes;
  result.output_bytes = output_bytes;
  if (output_count == 0) {
    return result;
  }

  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms =
      launch_f32_matvec_kernel(weight.data(), cols, output.data(), output_count, input.data());
  return result;
}

CudaKQuantMatvecResult f32_matvec_f32_device(const DeviceBuffer& weight,
                                             const std::vector<std::uint64_t>& dimensions,
                                             const DeviceBuffer& input, std::size_t output_limit) {
  if (weight.device_index() < 0) {
    throw std::runtime_error("CUDA F32 matvec weight buffer has no device");
  }
  if (dimensions.size() != 2) {
    throw std::runtime_error("CUDA F32 matvec requires a rank-2 tensor");
  }
  const auto output_count_u64 =
      std::min<std::uint64_t>(dimensions[1], static_cast<std::uint64_t>(output_limit));
  const auto output_count = checked_to_size(output_count_u64, "CUDA F32 matvec output count");
  const auto output_bytes = bytes_for_f32_count(output_count, "CUDA F32 matvec output");

  CudaKQuantMatvecResult result;
  if (output_count == 0) {
    return result;
  }
  result.output = std::make_unique<DeviceBuffer>(output_bytes, weight.device_index());
  const auto into =
      f32_matvec_f32_device_into(weight, dimensions, input, *result.output, output_limit);
  result.device_index = into.device_index;
  result.ggml_type = into.ggml_type;
  result.cols = into.cols;
  result.rows = into.rows;
  result.element_count = into.element_count;
  result.output_count = into.output_count;
  result.encoded_bytes = into.encoded_bytes;
  result.input_bytes = into.input_bytes;
  result.output_bytes = into.output_bytes;
  result.kernel_elapsed_ms = into.kernel_elapsed_ms;
  return result;
}

CudaKQuantRowExtractResult f32_extract_row_f32_device(const DeviceBuffer& weight,
                                                      const std::vector<std::uint64_t>& dimensions,
                                                      std::uint64_t row_index) {
  if (weight.device_index() < 0) {
    throw std::runtime_error("CUDA F32 row extract weight buffer has no device");
  }
  if (dimensions.size() != 2) {
    throw std::runtime_error("CUDA F32 row extract requires a rank-2 tensor");
  }
  if (dimensions[0] == 0 || dimensions[1] == 0) {
    throw std::runtime_error("CUDA F32 row extract dimensions must be greater than zero");
  }

  const auto cols = dimensions[0];
  const auto rows = dimensions[1];
  if (row_index >= rows) {
    throw std::runtime_error("CUDA F32 row extract row_index is out of range");
  }

  const auto element_count = checked_multiply(rows, cols, "CUDA F32 row extract element count");
  const auto required_bytes_u64 =
      checked_multiply(element_count, sizeof(float), "CUDA F32 row extract weight bytes");
  const auto required_bytes =
      checked_to_size(required_bytes_u64, "CUDA F32 row extract weight bytes");
  if (weight.size_bytes() < required_bytes) {
    throw std::runtime_error("CUDA F32 row extract weight buffer is smaller than required bytes");
  }

  const auto output_count = checked_to_size(cols, "CUDA F32 row extract output element count");
  const auto output_bytes = bytes_for_f32_count(output_count, "CUDA F32 row extract output");

  CudaKQuantRowExtractResult result;
  result.device_index = weight.device_index();
  result.ggml_type = 0;
  result.cols = cols;
  result.rows = rows;
  result.row_index = row_index;
  result.element_count = element_count;
  result.encoded_bytes = required_bytes;
  result.output_count = output_count;
  result.output_bytes = output_bytes;

  DeviceGuard guard(result.device_index);
  result.output = std::make_unique<DeviceBuffer>(output_bytes, result.device_index);
  result.kernel_elapsed_ms =
      launch_f32_extract_row_kernel(weight.data(), cols, row_index, result.output->data());
  return result;
}

CudaKQuantMatvecIntoResult kquant_matvec_f32_device_into(
    const DeviceBuffer& encoded_weight, std::uint32_t ggml_type,
    const std::vector<std::uint64_t>& dimensions, const DeviceBuffer& input, DeviceBuffer& output,
    std::size_t output_limit) {
  if (encoded_weight.device_index() < 0) {
    throw std::runtime_error("CUDA kquant matvec encoded buffer has no device");
  }
  if (input.device_index() < 0) {
    throw std::runtime_error("CUDA kquant matvec input buffer has no device");
  }
  if (output.device_index() < 0) {
    throw std::runtime_error("CUDA kquant matvec output buffer has no device");
  }
  if (encoded_weight.device_index() != input.device_index() ||
      encoded_weight.device_index() != output.device_index()) {
    throw std::runtime_error("CUDA kquant matvec buffers must be on the same device");
  }
  if (dimensions.size() != 2) {
    throw std::runtime_error("CUDA kquant matvec requires a rank-2 GGUF tensor");
  }
  if (dimensions[0] == 0 || dimensions[1] == 0) {
    throw std::runtime_error("CUDA kquant matvec dimensions must be greater than zero");
  }

  const auto layout = kquant_layout(ggml_type);
  const auto cols = dimensions[0];
  const auto rows = dimensions[1];
  const auto element_count = checked_multiply(rows, cols, "CUDA kquant matvec element count");
  const auto block_count = ceil_div(element_count, layout.block_elements);
  const auto required_bytes_u64 =
      checked_multiply(block_count, layout.block_bytes,
                       std::string(layout.name) + " CUDA kquant matvec encoded bytes");
  const auto required_bytes =
      checked_to_size(required_bytes_u64, std::string(layout.name) + " CUDA kquant matvec input");
  if (encoded_weight.size_bytes() < required_bytes) {
    throw std::runtime_error("CUDA kquant matvec encoded buffer is smaller than required bytes");
  }

  const auto cols_size = checked_to_size(cols, "CUDA kquant matvec input element count");
  const auto input_bytes = bytes_for_f32_count(cols_size, "CUDA kquant matvec input");
  if (input.size_bytes() < input_bytes) {
    throw std::runtime_error("CUDA kquant matvec input buffer is smaller than cols*sizeof(float)");
  }

  const auto output_count_u64 =
      std::min<std::uint64_t>(rows, static_cast<std::uint64_t>(output_limit));
  const auto output_count =
      checked_to_size(output_count_u64, std::string(layout.name) + " CUDA kquant matvec output");
  const auto output_bytes = bytes_for_f32_count(output_count, "CUDA kquant matvec output");
  if (output.size_bytes() < output_bytes) {
    throw std::runtime_error(
        "CUDA kquant matvec output buffer is smaller than output_count*sizeof(float)");
  }

  CudaKQuantMatvecIntoResult result;
  result.device_index = encoded_weight.device_index();
  result.ggml_type = ggml_type;
  result.cols = cols;
  result.rows = rows;
  result.element_count = element_count;
  result.output_count = output_count;
  result.encoded_bytes = required_bytes;
  result.input_bytes = input_bytes;
  result.output_bytes = output_bytes;
  if (output_count == 0) {
    return result;
  }

  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_kquant_matvec_kernel(ggml_type, encoded_weight.data(), cols,
                                                         output.data(), output_count, input.data());
  return result;
}

CudaKQuantMatvecResult kquant_matvec_f32_device(const DeviceBuffer& encoded_weight,
                                                std::uint32_t ggml_type,
                                                const std::vector<std::uint64_t>& dimensions,
                                                const DeviceBuffer& input,
                                                std::size_t output_limit) {
  if (encoded_weight.device_index() < 0) {
    throw std::runtime_error("CUDA kquant matvec encoded buffer has no device");
  }
  if (dimensions.size() != 2) {
    throw std::runtime_error("CUDA kquant matvec requires a rank-2 GGUF tensor");
  }
  const auto output_count_u64 =
      std::min<std::uint64_t>(dimensions[1], static_cast<std::uint64_t>(output_limit));
  const auto output_count = checked_to_size(output_count_u64, "CUDA kquant matvec output");
  const auto output_bytes = bytes_for_f32_count(output_count, "CUDA kquant matvec output");

  CudaKQuantMatvecResult result;
  if (output_count == 0) {
    return result;
  }
  result.output = std::make_unique<DeviceBuffer>(output_bytes, encoded_weight.device_index());
  const auto into = kquant_matvec_f32_device_into(encoded_weight, ggml_type, dimensions, input,
                                                  *result.output, output_limit);
  result.device_index = into.device_index;
  result.ggml_type = into.ggml_type;
  result.cols = into.cols;
  result.rows = into.rows;
  result.element_count = into.element_count;
  result.output_count = into.output_count;
  result.encoded_bytes = into.encoded_bytes;
  result.input_bytes = into.input_bytes;
  result.output_bytes = into.output_bytes;
  result.kernel_elapsed_ms = into.kernel_elapsed_ms;
  return result;
}

CudaKQuantRowExtractResult kquant_extract_row_f32_device(
    const DeviceBuffer& encoded_weight, std::uint32_t ggml_type,
    const std::vector<std::uint64_t>& dimensions, std::uint64_t row_index) {
  if (encoded_weight.device_index() < 0) {
    throw std::runtime_error("CUDA kquant row extract encoded buffer has no device");
  }
  if (dimensions.size() != 2) {
    throw std::runtime_error("CUDA kquant row extract requires a rank-2 GGUF tensor");
  }
  if (dimensions[0] == 0 || dimensions[1] == 0) {
    throw std::runtime_error("CUDA kquant row extract dimensions must be greater than zero");
  }

  const auto layout = kquant_layout(ggml_type);
  const auto cols = dimensions[0];
  const auto rows = dimensions[1];
  if (row_index >= rows) {
    throw std::runtime_error("CUDA kquant row extract row_index is out of range");
  }

  const auto element_count = checked_multiply(rows, cols, "CUDA kquant row extract element count");
  const auto block_count = ceil_div(element_count, layout.block_elements);
  const auto required_bytes_u64 =
      checked_multiply(block_count, layout.block_bytes,
                       std::string(layout.name) + " CUDA kquant row extract encoded bytes");
  const auto required_bytes = checked_to_size(
      required_bytes_u64, std::string(layout.name) + " CUDA kquant row extract input");
  if (encoded_weight.size_bytes() < required_bytes) {
    throw std::runtime_error(
        "CUDA kquant row extract encoded buffer is smaller than required bytes");
  }

  const auto output_count = checked_to_size(cols, "CUDA kquant row extract output element count");
  const auto output_bytes = bytes_for_f32_count(output_count, "CUDA kquant row extract output");

  CudaKQuantRowExtractResult result;
  result.device_index = encoded_weight.device_index();
  result.ggml_type = ggml_type;
  result.cols = cols;
  result.rows = rows;
  result.row_index = row_index;
  result.element_count = element_count;
  result.encoded_bytes = required_bytes;
  result.output_count = output_count;
  result.output_bytes = output_bytes;

  DeviceGuard guard(result.device_index);
  result.output = std::make_unique<DeviceBuffer>(output_bytes, result.device_index);
  result.kernel_elapsed_ms = launch_kquant_extract_row_kernel(
      ggml_type, encoded_weight.data(), cols, row_index, result.output->data());
  return result;
}

CudaInt8RowwiseRowExtractResult int8_rowwise_extract_row_f32_device(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales, std::uint64_t rows,
    std::uint64_t cols, std::uint64_t row_index) {
  if (weight_values.device_index() < 0 || row_scales.device_index() < 0) {
    throw std::runtime_error("CUDA INT8 rowwise row extract buffers have no device");
  }
  if (weight_values.device_index() != row_scales.device_index()) {
    throw std::runtime_error("CUDA INT8 rowwise row extract buffers must be on the same device");
  }
  if (rows == 0 || cols == 0) {
    throw std::runtime_error("CUDA INT8 rowwise row extract dimensions must be greater than zero");
  }
  if (row_index >= rows) {
    throw std::runtime_error("CUDA INT8 rowwise row extract row_index is out of range");
  }

  const auto element_count =
      checked_multiply(rows, cols, "CUDA INT8 rowwise row extract element count");
  const auto weight_value_bytes = bytes_for_i8_count(
      element_count, "CUDA INT8 rowwise row extract weight value bytes");
  const auto row_scale_bytes = bytes_for_f32_count(
      checked_to_size(rows, "CUDA INT8 rowwise row extract row count"),
      "CUDA INT8 rowwise row extract row scale bytes");
  if (weight_values.size_bytes() < weight_value_bytes ||
      row_scales.size_bytes() < row_scale_bytes) {
    throw std::runtime_error("CUDA INT8 rowwise row extract source buffer is too small");
  }

  const auto output_count =
      checked_to_size(cols, "CUDA INT8 rowwise row extract output element count");
  const auto output_bytes =
      bytes_for_f32_count(output_count, "CUDA INT8 rowwise row extract output bytes");

  CudaInt8RowwiseRowExtractResult result;
  result.device_index = weight_values.device_index();
  result.rows = rows;
  result.cols = cols;
  result.row_index = row_index;
  result.element_count = element_count;
  result.weight_value_bytes = weight_value_bytes;
  result.row_scale_bytes = row_scale_bytes;
  result.output_count = output_count;
  result.output_bytes = output_bytes;

  DeviceGuard guard(result.device_index);
  result.output = std::make_unique<DeviceBuffer>(output_bytes, result.device_index);
  result.kernel_elapsed_ms = launch_int8_rowwise_extract_row_kernel(
      weight_values.data(), row_scales.data(), cols, row_index, result.output->data());
  return result;
}

CudaInt8RowwiseRowExtractResult int8_rowwise_extract_row_f32_device_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales, std::uint64_t rows,
    std::uint64_t cols, std::uint64_t row_index, DeviceBuffer& output) {
  if (weight_values.device_index() < 0 || row_scales.device_index() < 0 ||
      output.device_index() < 0) {
    throw std::runtime_error("CUDA INT8 rowwise row extract buffers have no device");
  }
  if (weight_values.device_index() != row_scales.device_index() ||
      weight_values.device_index() != output.device_index()) {
    throw std::runtime_error("CUDA INT8 rowwise row extract buffers must share a device");
  }
  if (rows == 0 || cols == 0 || row_index >= rows) {
    throw std::runtime_error("CUDA INT8 rowwise row extract dimensions or row index are invalid");
  }
  const auto element_count = checked_multiply(rows, cols,
                                              "CUDA INT8 rowwise row extract element count");
  const auto weight_value_bytes = bytes_for_i8_count(
      element_count, "CUDA INT8 rowwise row extract weight value bytes");
  const auto row_scale_bytes = bytes_for_f32_count(
      checked_to_size(rows, "CUDA INT8 rowwise row extract row count"),
      "CUDA INT8 rowwise row extract row scale bytes");
  const auto output_count = checked_to_size(cols,
                                            "CUDA INT8 rowwise row extract output element count");
  const auto output_bytes = bytes_for_f32_count(
      output_count, "CUDA INT8 rowwise row extract output bytes");
  if (weight_values.size_bytes() < weight_value_bytes || row_scales.size_bytes() < row_scale_bytes ||
      output.size_bytes() < output_bytes) {
    throw std::runtime_error("CUDA INT8 rowwise row extract buffer is too small");
  }
  CudaInt8RowwiseRowExtractResult result;
  result.device_index = weight_values.device_index();
  result.rows = rows;
  result.cols = cols;
  result.row_index = row_index;
  result.element_count = element_count;
  result.weight_value_bytes = weight_value_bytes;
  result.row_scale_bytes = row_scale_bytes;
  result.output_count = output_count;
  result.output_bytes = output_bytes;
  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_int8_rowwise_extract_row_kernel(
      weight_values.data(), row_scales.data(), cols, row_index, output.data());
  return result;
}

CudaInt8RowwiseBatchedRowExtractIntoResult int8_rowwise_extract_rows_f32_device_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales,
    std::uint64_t rows, std::uint64_t cols, const DeviceBuffer& row_indices,
    std::uint64_t batch, DeviceBuffer& output) {
  const DeviceBuffer* buffers[] = {&weight_values, &row_scales, &row_indices, &output};
  for (const auto* buffer : buffers) {
    if (buffer->device_index() < 0 || buffer->device_index() != weight_values.device_index())
      throw std::runtime_error("CUDA INT8 batched row extract buffers must share a device");
  }
  if (rows == 0 || cols == 0 || batch == 0) throw std::runtime_error("CUDA INT8 batched row extract dimensions are invalid");
  const auto weight_bytes = bytes_for_i8_count(rows * cols, "CUDA batched row extract weights");
  const auto scales_bytes = bytes_for_f32_count(rows, "CUDA batched row extract scales");
  const auto output_bytes = bytes_for_f32_count(batch * cols, "CUDA batched row extract output");
  if (weight_values.size_bytes() < weight_bytes || row_scales.size_bytes() < scales_bytes ||
      row_indices.size_bytes() < batch * sizeof(std::uint64_t) || output.size_bytes() < output_bytes)
    throw std::runtime_error("CUDA INT8 batched row extract workspace is too small");
  CudaInt8RowwiseBatchedRowExtractIntoResult result;
  result.device_index = weight_values.device_index(); result.batch = batch; result.rows = rows;
  result.cols = cols; result.output_bytes = output_bytes;
  DeviceGuard guard(result.device_index);
  constexpr int block_size = 256;
  const auto blocks = static_cast<unsigned int>((batch * cols + block_size - 1U) / block_size);
  EventTimer timer; timer.start();
  int8_rowwise_extract_rows_kernel<<<blocks, block_size>>>(
      static_cast<const std::int8_t*>(weight_values.data()), static_cast<const float*>(row_scales.data()),
      static_cast<const std::uint64_t*>(row_indices.data()), cols, batch,
      static_cast<float*>(output.data()));
  check(cudaGetLastError(), "int8_rowwise_extract_rows_kernel launch");
  result.kernel_elapsed_ms = timer.stop();
  return result;
}

CudaInt8RowwiseRepackToInt4IntoResult int8_rowwise_repack_to_int4_device_into(
    const DeviceBuffer& source_weight_values, const DeviceBuffer& source_row_scales,
    std::uint64_t rows, std::uint64_t cols, DeviceBuffer& packed_weight_values,
    DeviceBuffer& packed_row_scales) {
  if (source_weight_values.device_index() < 0 || source_row_scales.device_index() < 0 ||
      packed_weight_values.device_index() < 0 || packed_row_scales.device_index() < 0) {
    throw std::runtime_error("CUDA INT8-to-INT4 rowwise repack buffer has no device");
  }
  if (source_weight_values.device_index() != source_row_scales.device_index() ||
      source_weight_values.device_index() != packed_weight_values.device_index() ||
      source_weight_values.device_index() != packed_row_scales.device_index()) {
    throw std::runtime_error("CUDA INT8-to-INT4 rowwise repack buffers must be on the same device");
  }
  if (rows == 0 || cols == 0) {
    throw std::runtime_error(
        "CUDA INT8-to-INT4 rowwise repack rows and cols must be greater than zero");
  }
  if (&source_weight_values == &packed_weight_values || &source_row_scales == &packed_row_scales) {
    throw std::runtime_error("CUDA INT8-to-INT4 rowwise repack source and destination must differ");
  }

  const auto source_weight_value_bytes = bytes_for_i8_count(
      checked_multiply(rows, cols, "CUDA INT8-to-INT4 rowwise source element count"),
      "CUDA INT8-to-INT4 rowwise source weight bytes");
  const auto source_row_scale_bytes =
      bytes_for_f32_count(checked_to_size(rows, "CUDA INT8-to-INT4 rowwise source row count"),
                          "CUDA INT8-to-INT4 rowwise source scale bytes");
  const auto packed_row_bytes =
      checked_multiply(ceil_div(cols, 4U), 2U, "CUDA INT8-to-INT4 rowwise packed row bytes");
  const auto packed_weight_value_bytes = bytes_for_i8_count(
      checked_multiply(rows, packed_row_bytes, "CUDA INT8-to-INT4 rowwise packed element count"),
      "CUDA INT8-to-INT4 rowwise packed weight bytes");
  const auto packed_row_scale_bytes =
      bytes_for_f32_count(checked_to_size(rows, "CUDA INT8-to-INT4 rowwise packed row count"),
                          "CUDA INT8-to-INT4 rowwise packed scale bytes");
  if (source_weight_values.size_bytes() < source_weight_value_bytes ||
      source_row_scales.size_bytes() < source_row_scale_bytes ||
      packed_weight_values.size_bytes() < packed_weight_value_bytes ||
      packed_row_scales.size_bytes() < packed_row_scale_bytes) {
    throw std::runtime_error("CUDA INT8-to-INT4 rowwise repack workspace is too small");
  }

  CudaInt8RowwiseRepackToInt4IntoResult result;
  result.device_index = source_weight_values.device_index();
  result.rows = rows;
  result.cols = cols;
  result.source_weight_value_bytes = source_weight_value_bytes;
  result.source_row_scale_bytes = source_row_scale_bytes;
  result.packed_weight_value_bytes = packed_weight_value_bytes;
  result.packed_row_scale_bytes = packed_row_scale_bytes;

  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms = launch_int8_rowwise_repack_to_int4_kernel(
      source_weight_values.data(), source_row_scales.data(), rows, cols,
      packed_weight_values.data(), packed_row_scales.data());
  return result;
}

CudaInt8RowwiseMatvecIntoResult int8_rowwise_matvec_f32_device_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales, std::uint64_t rows,
    std::uint64_t cols, const DeviceBuffer& input_values, float input_scale, DeviceBuffer& output,
    std::size_t output_limit) {
  if (weight_values.device_index() < 0) {
    throw std::runtime_error("CUDA INT8 rowwise matvec weight buffer has no device");
  }
  if (row_scales.device_index() < 0) {
    throw std::runtime_error("CUDA INT8 rowwise matvec row scale buffer has no device");
  }
  if (input_values.device_index() < 0) {
    throw std::runtime_error("CUDA INT8 rowwise matvec input buffer has no device");
  }
  if (output.device_index() < 0) {
    throw std::runtime_error("CUDA INT8 rowwise matvec output buffer has no device");
  }
  if (weight_values.device_index() != row_scales.device_index() ||
      weight_values.device_index() != input_values.device_index() ||
      weight_values.device_index() != output.device_index()) {
    throw std::runtime_error("CUDA INT8 rowwise matvec buffers must be on the same device");
  }
  if (rows == 0 || cols == 0) {
    throw std::runtime_error("CUDA INT8 rowwise matvec rows and cols must be greater than zero");
  }
  if (!std::isfinite(input_scale) || input_scale <= 0.0F) {
    throw std::runtime_error("CUDA INT8 rowwise matvec input scale must be finite and positive");
  }

  const auto element_count =
      checked_multiply(rows, cols, "CUDA INT8 rowwise matvec weight element count");
  const auto use_int4_weights = is_int4_rowwise_weight(
      weight_values, rows, cols, "CUDA INT8 rowwise matvec weight buffer size");
  const auto required_weight_bytes =
      use_int4_weights
          ? bytes_for_i4_rowwise(rows, cols, "CUDA INT4 rowwise matvec weight buffer size")
          : bytes_for_i8_count(element_count, "CUDA INT8 rowwise matvec weight buffer size");

  const auto required_row_scale_bytes =
      bytes_for_f32_count(checked_to_size(rows, "CUDA INT8 rowwise matvec row count"),
                          "CUDA INT8 rowwise matvec row scales");
  if (row_scales.size_bytes() < required_row_scale_bytes) {
    throw std::runtime_error(
        "CUDA INT8 rowwise matvec row scale buffer is smaller than rows*sizeof(float)");
  }

  const auto required_input_bytes =
      bytes_for_i8_count(cols, "CUDA INT8 rowwise matvec input buffer size");
  if (input_values.size_bytes() < required_input_bytes) {
    throw std::runtime_error(
        "CUDA INT8 rowwise matvec input buffer is smaller than cols*sizeof(int8)");
  }

  const auto output_count_u64 =
      std::min<std::uint64_t>(rows, static_cast<std::uint64_t>(output_limit));
  const auto output_count =
      checked_to_size(output_count_u64, "CUDA INT8 rowwise matvec output count");
  const auto required_output_bytes =
      bytes_for_f32_count(output_count, "CUDA INT8 rowwise matvec output");
  if (output.size_bytes() < required_output_bytes) {
    throw std::runtime_error(
        "CUDA INT8 rowwise matvec output buffer is smaller than output_count*sizeof(float)");
  }

  CudaInt8RowwiseMatvecIntoResult result;
  result.device_index = weight_values.device_index();
  result.rows = rows;
  result.cols = cols;
  result.element_count = element_count;
  result.output_count = output_count;
  result.weight_value_bytes = required_weight_bytes;
  result.row_scale_bytes = required_row_scale_bytes;
  result.input_bytes = required_input_bytes;
  result.output_bytes = required_output_bytes;
  result.input_scale = input_scale;
  if (output_count == 0) {
    return result;
  }

  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms =
      use_int4_weights ? launch_int4_rowwise_matvec_kernel(
                             weight_values.data(), row_scales.data(), cols, input_values.data(),
                             input_scale, nullptr, nullptr, output.data(), output_count)
                       : launch_int8_rowwise_matvec_kernel(weight_values.data(), row_scales.data(),
                                                           cols, input_values.data(), input_scale,
                                                           output.data(), output_count);
  return result;
}

CudaInt8RowwiseMatvecIntoResult int8_rowwise_matvec_f32_device_scale_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales, std::uint64_t rows,
    std::uint64_t cols, const DeviceBuffer& input_values, const DeviceBuffer& input_scale_device,
    DeviceBuffer& output, std::size_t output_limit) {
  if (weight_values.device_index() < 0 || row_scales.device_index() < 0 ||
      input_values.device_index() < 0 || input_scale_device.device_index() < 0 ||
      output.device_index() < 0) {
    throw std::runtime_error("CUDA INT8 rowwise device-scale matvec buffer has no device");
  }
  const auto device_index = weight_values.device_index();
  if (device_index != row_scales.device_index() || device_index != input_values.device_index() ||
      device_index != input_scale_device.device_index() || device_index != output.device_index()) {
    throw std::runtime_error(
        "CUDA INT8 rowwise device-scale matvec buffers must be on the same device");
  }
  if (rows == 0 || cols == 0) {
    throw std::runtime_error(
        "CUDA INT8 rowwise device-scale matvec rows and cols must be greater than zero");
  }

  const auto element_count =
      checked_multiply(rows, cols, "CUDA INT8 rowwise device-scale matvec weight element count");
  const auto use_int4_weights = is_int4_rowwise_weight(
      weight_values, rows, cols, "CUDA INT8 rowwise device-scale matvec weight buffer size");
  const auto required_weight_bytes =
      use_int4_weights
          ? bytes_for_i4_rowwise(rows, cols,
                                 "CUDA INT4 rowwise device-scale matvec weight buffer size")
          : bytes_for_i8_count(element_count,
                               "CUDA INT8 rowwise device-scale matvec weight buffer size");
  const auto required_row_scale_bytes =
      bytes_for_f32_count(checked_to_size(rows, "CUDA INT8 rowwise device-scale matvec row count"),
                          "CUDA INT8 rowwise device-scale matvec row scales");
  const auto required_input_bytes =
      bytes_for_i8_count(cols, "CUDA INT8 rowwise device-scale matvec input buffer size");
  const auto output_count_u64 =
      std::min<std::uint64_t>(rows, static_cast<std::uint64_t>(output_limit));
  const auto output_count =
      checked_to_size(output_count_u64, "CUDA INT8 rowwise device-scale matvec output count");
  const auto required_output_bytes =
      bytes_for_f32_count(output_count, "CUDA INT8 rowwise device-scale matvec output");
  const auto required_scale_bytes =
      use_int4_weights ? kDeviceInputScaleAndSumBytes : kDeviceInputScaleBytes;
  if (weight_values.size_bytes() < required_weight_bytes ||
      row_scales.size_bytes() < required_row_scale_bytes ||
      input_values.size_bytes() < required_input_bytes ||
      input_scale_device.size_bytes() < required_scale_bytes ||
      output.size_bytes() < required_output_bytes) {
    throw std::runtime_error("CUDA INT8 rowwise device-scale matvec workspace is too small");
  }

  CudaInt8RowwiseMatvecIntoResult result;
  result.device_index = device_index;
  result.rows = rows;
  result.cols = cols;
  result.element_count = element_count;
  result.output_count = output_count;
  result.weight_value_bytes = required_weight_bytes;
  result.row_scale_bytes = required_row_scale_bytes;
  result.input_bytes = required_input_bytes;
  result.output_bytes = required_output_bytes;
  result.input_scale = 0.0F;
  result.input_scale_device_resident = true;
  if (output_count == 0) {
    return result;
  }

  DeviceGuard guard(device_index);
  result.kernel_elapsed_ms =
      use_int4_weights ? launch_int4_rowwise_matvec_kernel(
                             weight_values.data(), row_scales.data(), cols, input_values.data(),
                             0.0F, input_scale_device.data(),
                             static_cast<const std::uint8_t*>(input_scale_device.data()) +
                                 kDeviceInputScaleBytes,
                             output.data(), output_count)
                       : launch_int8_rowwise_matvec_device_scale_kernel(
                             weight_values.data(), row_scales.data(), cols, input_values.data(),
                             input_scale_device.data(), output.data(), output_count);
  return result;
}

CudaInt8RowwiseBatchedMatmulIntoResult
int8_rowwise_batched_matmul_f32_device_scale_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales, std::uint64_t rows,
    std::uint64_t cols, const DeviceBuffer& input_values, const DeviceBuffer& input_scales,
    std::uint64_t batch, DeviceBuffer& output, DeviceBuffer* accumulator_workspace) {
  if (weight_values.device_index() < 0 || row_scales.device_index() < 0 ||
      input_values.device_index() < 0 || input_scales.device_index() < 0 ||
      output.device_index() < 0) {
    throw std::runtime_error("CUDA INT8 batched matmul buffer has no device");
  }
  const auto device_index = weight_values.device_index();
  if (device_index != row_scales.device_index() || device_index != input_values.device_index() ||
      device_index != input_scales.device_index() || device_index != output.device_index()) {
    throw std::runtime_error("CUDA INT8 batched matmul buffers must be on the same device");
  }
  if (rows == 0 || cols == 0 || batch == 0) {
    throw std::runtime_error("CUDA INT8 batched matmul dimensions must be greater than zero");
  }
  if (is_int4_rowwise_weight(weight_values, rows, cols,
                             "CUDA INT8 batched matmul weight buffer size")) {
    throw std::runtime_error("CUDA INT8 batched matmul requires unpacked W8 weights");
  }

  const auto weight_bytes = bytes_for_i8_count(
      checked_multiply(rows, cols, "CUDA INT8 batched matmul weight elements"),
      "CUDA INT8 batched matmul weight bytes");
  const auto row_scale_bytes = bytes_for_f32_count(
      checked_to_size(rows, "CUDA INT8 batched matmul row count"),
      "CUDA INT8 batched matmul row scales");
  const auto input_bytes = bytes_for_i8_count(
      checked_multiply(batch, cols, "CUDA INT8 batched matmul input elements"),
      "CUDA INT8 batched matmul input bytes");
  const auto input_scale_bytes = bytes_for_f32_count(
      checked_to_size(batch, "CUDA INT8 batched matmul batch count"),
      "CUDA INT8 batched matmul input scales");
  const auto output_bytes = bytes_for_f32_count(
      checked_to_size(checked_multiply(batch, rows, "CUDA INT8 batched matmul output elements"),
                      "CUDA INT8 batched matmul output count"),
      "CUDA INT8 batched matmul output bytes");
  if (weight_values.size_bytes() < weight_bytes || row_scales.size_bytes() < row_scale_bytes ||
      input_values.size_bytes() < input_bytes || input_scales.size_bytes() < input_scale_bytes ||
      output.size_bytes() < output_bytes) {
    throw std::runtime_error("CUDA INT8 batched matmul workspace is too small");
  }
  if (accumulator_workspace != nullptr &&
      (accumulator_workspace->device_index() != device_index ||
       accumulator_workspace->size_bytes() < output_bytes)) {
    throw std::runtime_error("CUDA INT8 batched matmul accumulator workspace is invalid");
  }

  CudaInt8RowwiseBatchedMatmulIntoResult result;
  result.device_index = device_index;
  result.batch = batch;
  result.rows = rows;
  result.cols = cols;
  result.input_bytes = input_bytes;
  result.output_bytes = output_bytes;
  result.input_scales_device_resident = true;

  DeviceGuard guard(device_index);
  // INT8 Tensor Core GEMM is the production path on SM86.
  std::unique_ptr<DeviceBuffer> fallback_accumulator;
  DeviceBuffer* accumulator = accumulator_workspace;
  if (accumulator == nullptr) {
    fallback_accumulator = std::make_unique<DeviceBuffer>(output_bytes, device_index);
    accumulator = fallback_accumulator.get();
  }
  const auto handle = batched_matmul_handle();
  try {
    check_cublas(cublasSetStream(handle, cudaStreamPerThread),
                 "cublasSetStream batched INT8 matmul");
    const int alpha = 1;
    const int beta = 0;
    EventTimer timer;
    timer.start();
    const auto status = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(rows), static_cast<int>(batch),
        static_cast<int>(cols), &alpha, weight_values.data(), CUDA_R_8I, static_cast<int>(cols),
        input_values.data(), CUDA_R_8I, static_cast<int>(cols), &beta, accumulator->data(),
        CUDA_R_32I, static_cast<int>(rows), CUDA_R_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (status == CUBLAS_STATUS_SUCCESS) {
      constexpr unsigned int kRowTile = 32;
      constexpr unsigned int kBatchTile = 8;
      const dim3 block(kRowTile, kBatchTile, 1);
      const dim3 grid(static_cast<unsigned int>((rows + kRowTile - 1U) / kRowTile),
                      static_cast<unsigned int>((batch + kBatchTile - 1U) / kBatchTile), 1);
      int8_rowwise_batched_postscale_kernel<<<grid, block>>>(
          static_cast<const std::int32_t*>(accumulator->data()),
          static_cast<const float*>(row_scales.data()), static_cast<const float*>(input_scales.data()),
          batch, rows, static_cast<float*>(output.data()));
      check(cudaGetLastError(), "int8_rowwise_batched_postscale_kernel launch");
      result.kernel_elapsed_ms = timer.stop();
    }
    check_cublas(status, "cublasGemmEx batched INT8 matmul");
  } catch (...) {
    throw;
  }
  return result;

}

CudaInt8RowwiseBatchedMatmulIntoResult
int8_rowwise_batched_matmul_f32_device_scale_add_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales,
    std::uint64_t rows, std::uint64_t cols, const DeviceBuffer& input_values,
    const DeviceBuffer& input_scales, std::uint64_t batch, const DeviceBuffer& residual,
    DeviceBuffer& output, DeviceBuffer* accumulator_workspace) {
  const DeviceBuffer* buffers[] = {&weight_values, &row_scales, &input_values, &input_scales,
                                   &residual, &output};
  const auto device_index = weight_values.device_index();
  for (const auto* buffer : buffers) {
    if (device_index < 0 || buffer->device_index() != device_index)
      throw std::runtime_error("CUDA INT8 batched residual matmul buffers must share one device");
  }
  if (rows == 0 || cols == 0 || batch == 0)
    throw std::runtime_error("CUDA INT8 batched residual matmul dimensions must be positive");
  const auto weight_bytes = bytes_for_i8_count(
      checked_multiply(rows, cols, "CUDA INT8 batched residual matmul weights"),
      "CUDA INT8 batched residual matmul weights");
  const auto scale_bytes = bytes_for_f32_count(rows, "CUDA INT8 batched residual matmul scales");
  const auto input_bytes = bytes_for_i8_count(
      checked_multiply(batch, cols, "CUDA INT8 batched residual matmul input"),
      "CUDA INT8 batched residual matmul input");
  const auto input_scale_bytes = bytes_for_f32_count(batch, "CUDA INT8 batched residual input scales");
  const auto output_bytes = bytes_for_f32_count(
      checked_multiply(batch, rows, "CUDA INT8 batched residual matmul output"),
      "CUDA INT8 batched residual matmul output");
  if (weight_values.size_bytes() < weight_bytes || row_scales.size_bytes() < scale_bytes ||
      input_values.size_bytes() < input_bytes || input_scales.size_bytes() < input_scale_bytes ||
      residual.size_bytes() < output_bytes || output.size_bytes() < output_bytes)
    throw std::runtime_error("CUDA INT8 batched residual matmul workspace is too small");
  std::unique_ptr<DeviceBuffer> fallback_accumulator;
  DeviceBuffer* accumulator = accumulator_workspace;
  if (accumulator == nullptr) {
    fallback_accumulator = std::make_unique<DeviceBuffer>(output_bytes, device_index);
    accumulator = fallback_accumulator.get();
  }
  if (accumulator->device_index() != device_index || accumulator->size_bytes() < output_bytes)
    throw std::runtime_error("CUDA INT8 batched residual matmul accumulator is invalid");
  DeviceGuard guard(device_index);
  const auto handle = batched_matmul_handle();
  check_cublas(cublasSetStream(handle, cudaStreamPerThread),
               "cublasSetStream batched INT8 residual matmul");
  const int alpha = 1;
  const int beta = 0;
  EventTimer timer;
  timer.start();
  const auto status = cublasGemmEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(rows), static_cast<int>(batch),
      static_cast<int>(cols), &alpha, weight_values.data(), CUDA_R_8I, static_cast<int>(cols),
      input_values.data(), CUDA_R_8I, static_cast<int>(cols), &beta, accumulator->data(),
      CUDA_R_32I, static_cast<int>(rows), CUDA_R_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  check_cublas(status, "cublasGemmEx batched INT8 residual matmul");
  constexpr unsigned int kRowTile = 32;
  constexpr unsigned int kBatchTile = 8;
  const dim3 block(kRowTile, kBatchTile, 1);
  const dim3 grid(static_cast<unsigned int>((rows + kRowTile - 1U) / kRowTile),
                  static_cast<unsigned int>((batch + kBatchTile - 1U) / kBatchTile), 1);
  int8_rowwise_batched_postscale_add_kernel<<<grid, block>>>(
      static_cast<const std::int32_t*>(accumulator->data()),
      static_cast<const float*>(row_scales.data()), static_cast<const float*>(input_scales.data()),
      static_cast<const float*>(residual.data()), batch, rows, static_cast<float*>(output.data()));
  check(cudaGetLastError(), "int8_rowwise_batched_postscale_add_kernel launch");
  CudaInt8RowwiseBatchedMatmulIntoResult result;
  result.device_index = device_index;
  result.batch = batch;
  result.rows = rows;
  result.cols = cols;
  result.input_bytes = input_bytes;
  result.output_bytes = output_bytes;
  result.input_scales_device_resident = true;
  result.kernel_elapsed_ms = timer.stop();
  return result;
}

CudaInt8RowwiseBatchedMatmulIntoResult
int8_rowwise_batched_matmul_f32_device_scale_add_rmsnorm_quantize_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales,
    std::uint64_t rows, std::uint64_t cols, const DeviceBuffer& input_values,
    const DeviceBuffer& input_scales, std::uint64_t batch, const DeviceBuffer& residual,
    const DeviceBuffer& norm_weight, DeviceBuffer& quantized_output,
    DeviceBuffer& quantized_scales, DeviceBuffer& accumulator_workspace, float epsilon) {
  const DeviceBuffer* buffers[] = {&weight_values, &row_scales, &input_values, &input_scales,
                                   &residual, &norm_weight, &quantized_output, &quantized_scales,
                                   &accumulator_workspace};
  const auto device_index = weight_values.device_index();
  for (const auto* buffer : buffers) {
    if (device_index < 0 || buffer->device_index() != device_index)
      throw std::runtime_error("CUDA fused residual RMSNorm buffers must share one device");
  }
  if (rows == 0 || cols == 0 || batch == 0 || epsilon <= 0.0F)
    throw std::runtime_error("CUDA fused residual RMSNorm dimensions must be positive");
  const auto weight_bytes = bytes_for_i8_count(
      checked_multiply(rows, cols, "CUDA fused residual RMSNorm weights"),
      "CUDA fused residual RMSNorm weights");
  const auto scale_bytes = bytes_for_f32_count(rows, "CUDA fused residual RMSNorm scales");
  const auto input_bytes = bytes_for_i8_count(
      checked_multiply(batch, cols, "CUDA fused residual RMSNorm input"),
      "CUDA fused residual RMSNorm input");
  const auto residual_bytes = bytes_for_f32_count(
      checked_multiply(batch, rows, "CUDA fused residual RMSNorm residual"),
      "CUDA fused residual RMSNorm residual");
  const auto norm_bytes = bytes_for_f32_count(rows, "CUDA fused residual RMSNorm weight");
  const auto output_bytes = bytes_for_i8_count(
      checked_multiply(batch, rows, "CUDA fused residual RMSNorm output"),
      "CUDA fused residual RMSNorm output");
  const auto output_scale_bytes = bytes_for_f32_count(batch, "CUDA fused residual RMSNorm scales");
  if (weight_values.size_bytes() < weight_bytes || row_scales.size_bytes() < scale_bytes ||
      input_values.size_bytes() < input_bytes || input_scales.size_bytes() < output_scale_bytes ||
      residual.size_bytes() < residual_bytes || norm_weight.size_bytes() < norm_bytes ||
      quantized_output.size_bytes() < output_bytes ||
      quantized_scales.size_bytes() < output_scale_bytes ||
      accumulator_workspace.size_bytes() < bytes_for_f32_count(
          checked_multiply(batch, rows, "CUDA fused residual RMSNorm accumulator"),
          "CUDA fused residual RMSNorm accumulator")) {
    throw std::runtime_error("CUDA fused residual RMSNorm workspace is too small");
  }
  DeviceGuard guard(device_index);
  const auto handle = batched_matmul_handle();
  check_cublas(cublasSetStream(handle, cudaStreamPerThread),
               "cublasSetStream fused residual RMSNorm matmul");
  const int alpha = 1;
  const int beta = 0;
  EventTimer timer;
  timer.start();
  const auto status = cublasGemmEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(rows), static_cast<int>(batch),
      static_cast<int>(cols), &alpha, weight_values.data(), CUDA_R_8I, static_cast<int>(cols),
      input_values.data(), CUDA_R_8I, static_cast<int>(cols), &beta, accumulator_workspace.data(),
      CUDA_R_32I, static_cast<int>(rows), CUDA_R_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  check_cublas(status, "cublasGemmEx fused residual RMSNorm matmul");
  constexpr unsigned int kBlockSize = 256;
  int8_rowwise_batched_postscale_add_rmsnorm_quantize_kernel<<<
      static_cast<unsigned int>(batch), kBlockSize, kBlockSize * sizeof(float)>>>(
      static_cast<const std::int32_t*>(accumulator_workspace.data()),
      static_cast<const float*>(row_scales.data()), static_cast<const float*>(input_scales.data()),
      static_cast<const float*>(residual.data()), static_cast<const float*>(norm_weight.data()),
      static_cast<std::int8_t*>(quantized_output.data()), static_cast<float*>(quantized_scales.data()),
      batch, rows, epsilon);
  check(cudaGetLastError(),
        "int8_rowwise_batched_postscale_add_rmsnorm_quantize_kernel launch");
  CudaInt8RowwiseBatchedMatmulIntoResult result;
  result.device_index = device_index;
  result.batch = batch;
  result.rows = rows;
  result.cols = cols;
  result.input_bytes = input_bytes;
  result.output_bytes = output_bytes;
  result.input_scales_device_resident = true;
  result.kernel_elapsed_ms = timer.stop();
  return result;
}


CudaInt8RowwiseBatchedMatmulIntoResult
int8_rowwise_batched_matmul_f32_device_scale_scatter4_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales, std::uint64_t rows,
    std::uint64_t cols, const DeviceBuffer& input_values, const DeviceBuffer& input_scales,
    std::uint64_t batch, std::uint64_t first_rows, std::uint64_t second_rows,
    std::uint64_t third_rows, std::uint64_t fourth_rows, DeviceBuffer& first_output,
    DeviceBuffer& second_output, DeviceBuffer& third_output, DeviceBuffer& fourth_output,
    DeviceBuffer& accumulator_workspace) {
  if (rows == 0 || cols == 0 || batch == 0 ||
      rows != first_rows + second_rows + third_rows + fourth_rows || first_rows == 0 ||
      second_rows == 0 || third_rows == 0 || fourth_rows == 0) {
    throw std::runtime_error("CUDA packed W8A8 scatter matmul dimensions are invalid");
  }
  const DeviceBuffer* buffers[] = {&weight_values, &row_scales, &input_values, &input_scales,
                                   &first_output, &second_output, &third_output, &fourth_output,
                                   &accumulator_workspace};
  const auto device_index = weight_values.device_index();
  for (const auto* buffer : buffers) {
    if (device_index < 0 || buffer->device_index() != device_index) {
      throw std::runtime_error("CUDA packed W8A8 scatter matmul buffers must share a device");
    }
  }
  const auto weight_bytes = bytes_for_i8_count(
      checked_multiply(rows, cols, "CUDA packed W8A8 scatter matmul weight elements"),
      "CUDA packed W8A8 scatter matmul weight bytes");
  const auto scale_bytes = bytes_for_f32_count(checked_to_size(rows, "CUDA packed rows"),
                                                "CUDA packed W8A8 scatter matmul scales");
  const auto input_bytes = bytes_for_i8_count(
      checked_multiply(batch, cols, "CUDA packed W8A8 scatter matmul input elements"),
      "CUDA packed W8A8 scatter matmul input bytes");
  const auto input_scale_bytes = bytes_for_f32_count(
      checked_to_size(batch, "CUDA packed batch"), "CUDA packed W8A8 scatter input scales");
  const auto output_bytes = bytes_for_f32_count(
      checked_to_size(checked_multiply(batch, rows, "CUDA packed W8A8 scatter output elements"),
                      "CUDA packed output count"),
      "CUDA packed W8A8 scatter output bytes");
  const auto output_size = [&](std::uint64_t output_rows, const DeviceBuffer& output,
                               const char* context) {
    if (output.size_bytes() < bytes_for_f32_count(
                                  checked_to_size(checked_multiply(batch, output_rows, context),
                                                  context), context)) {
      throw std::runtime_error(std::string(context) + " is too small");
    }
  };
  if (weight_values.size_bytes() < weight_bytes || row_scales.size_bytes() < scale_bytes ||
      input_values.size_bytes() < input_bytes || input_scales.size_bytes() < input_scale_bytes ||
      accumulator_workspace.size_bytes() < output_bytes) {
    throw std::runtime_error("CUDA packed W8A8 scatter matmul workspace is too small");
  }
  output_size(first_rows, first_output, "CUDA packed first output");
  output_size(second_rows, second_output, "CUDA packed second output");
  output_size(third_rows, third_output, "CUDA packed third output");
  output_size(fourth_rows, fourth_output, "CUDA packed fourth output");

  CudaInt8RowwiseBatchedMatmulIntoResult result;
  result.device_index = device_index;
  result.batch = batch;
  result.rows = rows;
  result.cols = cols;
  result.input_bytes = input_bytes;
  result.output_bytes = output_bytes;
  result.input_scales_device_resident = true;
  DeviceGuard guard(device_index);
  const auto handle = batched_matmul_handle();
  check_cublas(cublasSetStream(handle, cudaStreamPerThread),
               "cublasSetStream packed W8A8 scatter matmul");
  const int alpha = 1;
  const int beta = 0;
  EventTimer timer;
  timer.start();
  const auto status = cublasGemmEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(rows), static_cast<int>(batch),
      static_cast<int>(cols), &alpha, weight_values.data(), CUDA_R_8I, static_cast<int>(cols),
      input_values.data(), CUDA_R_8I, static_cast<int>(cols), &beta, accumulator_workspace.data(),
      CUDA_R_32I, static_cast<int>(rows), CUDA_R_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  check_cublas(status, "cublasGemmEx packed W8A8 scatter matmul");
  constexpr unsigned int kRowTile = 32;
  constexpr unsigned int kBatchTile = 8;
  const dim3 block(kRowTile, kBatchTile, 1);
  const dim3 grid(static_cast<unsigned int>((rows + kRowTile - 1U) / kRowTile),
                  static_cast<unsigned int>((batch + kBatchTile - 1U) / kBatchTile), 1);
  int8_rowwise_batched_postscale_scatter4_kernel<<<grid, block>>>(
      static_cast<const std::int32_t*>(accumulator_workspace.data()),
      static_cast<const float*>(row_scales.data()), static_cast<const float*>(input_scales.data()),
      batch, first_rows, second_rows, third_rows, fourth_rows,
      static_cast<float*>(first_output.data()), static_cast<float*>(second_output.data()),
      static_cast<float*>(third_output.data()), static_cast<float*>(fourth_output.data()));
  check(cudaGetLastError(), "int8_rowwise_batched_postscale_scatter4_kernel launch");
  result.kernel_elapsed_ms = timer.stop();
  return result;
}

CudaInt8RowwiseBatchedMatmulIntoResult
int8_rowwise_batched_matmul_f32_device_scale_scatter3_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales, std::uint64_t rows,
    std::uint64_t cols, const DeviceBuffer& input_values, const DeviceBuffer& input_scales,
    std::uint64_t batch, std::uint64_t first_rows, std::uint64_t second_rows,
    std::uint64_t third_rows, DeviceBuffer& first_output, DeviceBuffer& second_output,
    DeviceBuffer& third_output, DeviceBuffer& accumulator_workspace) {
  if (rows == 0 || cols == 0 || batch == 0 || rows != first_rows + second_rows + third_rows ||
      first_rows == 0 || second_rows == 0 || third_rows == 0) {
    throw std::runtime_error("CUDA packed W8A8 scatter3 dimensions are invalid");
  }
  const DeviceBuffer* buffers[] = {&weight_values, &row_scales, &input_values, &input_scales,
                                   &first_output, &second_output, &third_output,
                                   &accumulator_workspace};
  const auto device_index = weight_values.device_index();
  for (const auto* buffer : buffers) {
    if (device_index < 0 || buffer->device_index() != device_index)
      throw std::runtime_error("CUDA packed W8A8 scatter3 buffers must share a device");
  }
  const auto weight_bytes = bytes_for_i8_count(
      checked_multiply(rows, cols, "CUDA packed scatter3 weight elements"),
      "CUDA packed scatter3 weight bytes");
  const auto scale_bytes = bytes_for_f32_count(checked_to_size(rows, "CUDA packed scatter3 rows"),
                                               "CUDA packed scatter3 scales");
  const auto input_bytes = bytes_for_i8_count(
      checked_multiply(batch, cols, "CUDA packed scatter3 input elements"),
      "CUDA packed scatter3 input bytes");
  const auto input_scale_bytes = bytes_for_f32_count(
      checked_to_size(batch, "CUDA packed scatter3 batch"), "CUDA packed scatter3 input scales");
  const auto output_bytes = bytes_for_f32_count(
      checked_to_size(checked_multiply(batch, rows, "CUDA packed scatter3 accumulator elements"),
                      "CUDA packed scatter3 accumulator count"),
      "CUDA packed scatter3 accumulator bytes");
  const auto output_size = [&](std::uint64_t output_rows, const DeviceBuffer& output,
                               const char* context) {
    if (output.size_bytes() < bytes_for_f32_count(
                                  checked_to_size(checked_multiply(batch, output_rows, context),
                                                  context), context))
      throw std::runtime_error(std::string(context) + " is too small");
  };
  if (weight_values.size_bytes() < weight_bytes || row_scales.size_bytes() < scale_bytes ||
      input_values.size_bytes() < input_bytes || input_scales.size_bytes() < input_scale_bytes ||
      accumulator_workspace.size_bytes() < output_bytes)
    throw std::runtime_error("CUDA packed W8A8 scatter3 workspace is too small");
  output_size(first_rows, first_output, "CUDA packed scatter3 first output");
  output_size(second_rows, second_output, "CUDA packed scatter3 second output");
  output_size(third_rows, third_output, "CUDA packed scatter3 third output");

  CudaInt8RowwiseBatchedMatmulIntoResult result;
  result.device_index = device_index;
  result.batch = batch;
  result.rows = rows;
  result.cols = cols;
  result.input_bytes = input_bytes;
  result.output_bytes = output_bytes;
  result.input_scales_device_resident = true;
  DeviceGuard guard(device_index);
  const auto handle = batched_matmul_handle();
  check_cublas(cublasSetStream(handle, cudaStreamPerThread),
               "cublasSetStream packed W8A8 scatter3 matmul");
  const int alpha = 1;
  const int beta = 0;
  EventTimer timer;
  timer.start();
  const auto status = cublasGemmEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(rows), static_cast<int>(batch),
      static_cast<int>(cols), &alpha, weight_values.data(), CUDA_R_8I, static_cast<int>(cols),
      input_values.data(), CUDA_R_8I, static_cast<int>(cols), &beta, accumulator_workspace.data(),
      CUDA_R_32I, static_cast<int>(rows), CUDA_R_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  check_cublas(status, "cublasGemmEx packed W8A8 scatter3 matmul");
  constexpr unsigned int kRowTile = 32;
  constexpr unsigned int kBatchTile = 8;
  const dim3 block(kRowTile, kBatchTile, 1);
  const dim3 grid(static_cast<unsigned int>((rows + kRowTile - 1U) / kRowTile),
                  static_cast<unsigned int>((batch + kBatchTile - 1U) / kBatchTile), 1);
  int8_rowwise_batched_postscale_scatter3_kernel<<<grid, block>>>(
      static_cast<const std::int32_t*>(accumulator_workspace.data()),
      static_cast<const float*>(row_scales.data()), static_cast<const float*>(input_scales.data()),
      batch, first_rows, second_rows, third_rows, static_cast<float*>(first_output.data()),
      static_cast<float*>(second_output.data()), static_cast<float*>(third_output.data()));
  check(cudaGetLastError(), "int8_rowwise_batched_postscale_scatter3_kernel launch");
  result.kernel_elapsed_ms = timer.stop();
  return result;
}

CudaInt8RowwiseBatchedMatmulIntoResult
int8_rowwise_batched_matmul_f32_device_scale_scatter2_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales, std::uint64_t rows,
    std::uint64_t cols, const DeviceBuffer& input_values, const DeviceBuffer& input_scales,
    std::uint64_t batch, std::uint64_t first_rows, std::uint64_t second_rows,
    DeviceBuffer& first_output, DeviceBuffer& second_output, DeviceBuffer& accumulator_workspace) {
  if (rows == 0 || cols == 0 || batch == 0 || rows != first_rows + second_rows ||
      first_rows == 0 || second_rows == 0) {
    throw std::runtime_error("CUDA packed W8A8 scatter matmul dimensions are invalid");
  }
  const DeviceBuffer* buffers[] = {&weight_values, &row_scales, &input_values, &input_scales,
                                   &first_output, &second_output, &accumulator_workspace};
  const auto device_index = weight_values.device_index();
  for (const auto* buffer : buffers) {
    if (device_index < 0 || buffer->device_index() != device_index) {
      throw std::runtime_error("CUDA packed W8A8 scatter matmul buffers must share a device");
    }
  }
  const auto weight_bytes = bytes_for_i8_count(
      checked_multiply(rows, cols, "CUDA packed W8A8 scatter matmul weight elements"),
      "CUDA packed W8A8 scatter matmul weight bytes");
  const auto scale_bytes = bytes_for_f32_count(checked_to_size(rows, "CUDA packed rows"),
                                                "CUDA packed W8A8 scatter matmul scales");
  const auto input_bytes = bytes_for_i8_count(
      checked_multiply(batch, cols, "CUDA packed W8A8 scatter matmul input elements"),
      "CUDA packed W8A8 scatter matmul input bytes");
  const auto input_scale_bytes = bytes_for_f32_count(
      checked_to_size(batch, "CUDA packed batch"), "CUDA packed W8A8 scatter input scales");
  const auto output_bytes = bytes_for_f32_count(
      checked_to_size(checked_multiply(batch, rows, "CUDA packed W8A8 scatter output elements"),
                      "CUDA packed output count"),
      "CUDA packed W8A8 scatter output bytes");
  const auto output_size = [&](std::uint64_t output_rows, const DeviceBuffer& output,
                               const char* context) {
    if (output.size_bytes() < bytes_for_f32_count(
                                  checked_to_size(checked_multiply(batch, output_rows, context),
                                                  context), context)) {
      throw std::runtime_error(std::string(context) + " is too small");
    }
  };
  if (weight_values.size_bytes() < weight_bytes || row_scales.size_bytes() < scale_bytes ||
      input_values.size_bytes() < input_bytes || input_scales.size_bytes() < input_scale_bytes ||
      accumulator_workspace.size_bytes() < output_bytes) {
    throw std::runtime_error("CUDA packed W8A8 scatter matmul workspace is too small");
  }
  output_size(first_rows, first_output, "CUDA packed first output");
  output_size(second_rows, second_output, "CUDA packed second output");

  CudaInt8RowwiseBatchedMatmulIntoResult result;
  result.device_index = device_index;
  result.batch = batch;
  result.rows = rows;
  result.cols = cols;
  result.input_bytes = input_bytes;
  result.output_bytes = output_bytes;
  result.input_scales_device_resident = true;
  DeviceGuard guard(device_index);
  const auto handle = batched_matmul_handle();
  check_cublas(cublasSetStream(handle, cudaStreamPerThread),
               "cublasSetStream packed W8A8 scatter matmul");
  const int alpha = 1;
  const int beta = 0;
  EventTimer timer;
  timer.start();
  const auto status = cublasGemmEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(rows), static_cast<int>(batch),
      static_cast<int>(cols), &alpha, weight_values.data(), CUDA_R_8I, static_cast<int>(cols),
      input_values.data(), CUDA_R_8I, static_cast<int>(cols), &beta, accumulator_workspace.data(),
      CUDA_R_32I, static_cast<int>(rows), CUDA_R_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  check_cublas(status, "cublasGemmEx packed W8A8 scatter matmul");
  constexpr unsigned int kRowTile = 32;
  constexpr unsigned int kBatchTile = 8;
  const dim3 block(kRowTile, kBatchTile, 1);
  const dim3 grid(static_cast<unsigned int>((rows + kRowTile - 1U) / kRowTile),
                  static_cast<unsigned int>((batch + kBatchTile - 1U) / kBatchTile), 1);
  int8_rowwise_batched_postscale_scatter2_kernel<<<grid, block>>>(
      static_cast<const std::int32_t*>(accumulator_workspace.data()),
      static_cast<const float*>(row_scales.data()), static_cast<const float*>(input_scales.data()),
      batch, first_rows, second_rows, static_cast<float*>(first_output.data()),
      static_cast<float*>(second_output.data()));
  check(cudaGetLastError(), "int8_rowwise_batched_postscale_scatter2_kernel launch");
  result.kernel_elapsed_ms = timer.stop();
  return result;
}

CudaInt8RowwiseBatchedMatmulIntoResult
int8_rowwise_batched_matmul_f32_device_scale_scatter2_silu_quantize_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales, std::uint64_t rows,
    std::uint64_t cols, const DeviceBuffer& input_values, const DeviceBuffer& input_scales,
    std::uint64_t batch, std::uint64_t first_rows, std::uint64_t second_rows,
    DeviceBuffer& fused_output, DeviceBuffer& fused_scales, DeviceBuffer& accumulator_workspace) {
  if (rows == 0 || cols == 0 || batch == 0 || rows != first_rows + second_rows ||
      first_rows == 0 || second_rows == 0) {
    throw std::runtime_error("CUDA packed W8A8 fused SiLU matmul dimensions are invalid");
  }
  const DeviceBuffer* buffers[] = {&weight_values, &row_scales, &input_values, &input_scales,
                                   &fused_output, &fused_scales, &accumulator_workspace};
  const auto device_index = weight_values.device_index();
  for (const auto* buffer : buffers) {
    if (device_index < 0 || buffer->device_index() != device_index)
      throw std::runtime_error("CUDA packed W8A8 fused SiLU buffers must share a device");
  }
  const auto weight_bytes = bytes_for_i8_count(
      checked_multiply(rows, cols, "CUDA packed fused SiLU weight elements"),
      "CUDA packed fused SiLU weight bytes");
  const auto scale_bytes = bytes_for_f32_count(checked_to_size(rows, "CUDA packed fused rows"),
                                               "CUDA packed fused row scales");
  const auto input_bytes = bytes_for_i8_count(
      checked_multiply(batch, cols, "CUDA packed fused SiLU input elements"),
      "CUDA packed fused SiLU input bytes");
  const auto input_scale_bytes = bytes_for_f32_count(
      checked_to_size(batch, "CUDA packed fused SiLU batch"), "CUDA packed fused input scales");
  const auto accumulator_bytes = bytes_for_f32_count(
      checked_to_size(checked_multiply(batch, rows, "CUDA packed fused accumulator elements"),
                      "CUDA packed fused accumulator count"),
      "CUDA packed fused accumulator bytes");
  const auto fused_bytes = bytes_for_i8_count(
      checked_multiply(batch, first_rows, "CUDA packed fused output elements"),
      "CUDA packed fused output bytes");
  const auto fused_scale_bytes = bytes_for_f32_count(
      checked_to_size(batch, "CUDA packed fused scale count"), "CUDA packed fused scales bytes");
  if (weight_values.size_bytes() < weight_bytes || row_scales.size_bytes() < scale_bytes ||
      input_values.size_bytes() < input_bytes || input_scales.size_bytes() < input_scale_bytes ||
      accumulator_workspace.size_bytes() < accumulator_bytes || fused_output.size_bytes() < fused_bytes ||
      fused_scales.size_bytes() < fused_scale_bytes) {
    throw std::runtime_error("CUDA packed W8A8 fused SiLU workspace is too small");
  }

  CudaInt8RowwiseBatchedMatmulIntoResult result;
  result.device_index = device_index;
  result.batch = batch;
  result.rows = first_rows;
  result.cols = cols;
  result.input_bytes = input_bytes;
  result.output_bytes = fused_bytes;
  result.input_scales_device_resident = true;
  DeviceGuard guard(device_index);
  const auto handle = batched_matmul_handle();
  check_cublas(cublasSetStream(handle, cudaStreamPerThread),
               "cublasSetStream packed fused SiLU matmul");
  const int alpha = 1;
  const int beta = 0;
  EventTimer timer;
  timer.start();
  const auto status = cublasGemmEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(rows), static_cast<int>(batch),
      static_cast<int>(cols), &alpha, weight_values.data(), CUDA_R_8I, static_cast<int>(cols),
      input_values.data(), CUDA_R_8I, static_cast<int>(cols), &beta, accumulator_workspace.data(),
      CUDA_R_32I, static_cast<int>(rows), CUDA_R_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  check_cublas(status, "cublasGemmEx packed fused SiLU matmul");
  constexpr unsigned int kBlockSize = 256;
  int8_rowwise_batched_postscale_scatter2_silu_quantize_kernel<<<
      static_cast<unsigned int>(batch), kBlockSize, kBlockSize * sizeof(float)>>>(
      static_cast<const std::int32_t*>(accumulator_workspace.data()),
      static_cast<const float*>(row_scales.data()), static_cast<const float*>(input_scales.data()),
      batch, rows, first_rows, static_cast<std::int8_t*>(fused_output.data()),
      static_cast<float*>(fused_scales.data()));
  check(cudaGetLastError(), "int8_rowwise_batched fused SiLU kernel launch");
  result.kernel_elapsed_ms = timer.stop();
  return result;
}

CudaInt8RowwiseMatvecIntoResult int8_rowwise_matvec_f32_device_scale_add_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales, std::uint64_t rows,
    std::uint64_t cols, const DeviceBuffer& input_values, const DeviceBuffer& input_scale_device,
    const DeviceBuffer& addend, DeviceBuffer& output, std::size_t output_limit) {
  if (weight_values.device_index() < 0 || row_scales.device_index() < 0 ||
      input_values.device_index() < 0 || input_scale_device.device_index() < 0 ||
      addend.device_index() < 0 || output.device_index() < 0) {
    throw std::runtime_error("CUDA INT8 rowwise device-scale add matvec buffer has no device");
  }
  const auto device_index = weight_values.device_index();
  if (device_index != row_scales.device_index() || device_index != input_values.device_index() ||
      device_index != input_scale_device.device_index() || device_index != addend.device_index() ||
      device_index != output.device_index()) {
    throw std::runtime_error(
        "CUDA INT8 rowwise device-scale add matvec buffers must be on the same device");
  }
  if (rows == 0 || cols == 0) {
    throw std::runtime_error(
        "CUDA INT8 rowwise device-scale add matvec rows and cols must be greater than zero");
  }

  const auto element_count =
      checked_multiply(rows, cols, "CUDA INT8 rowwise device-scale add matvec weight element count");
  if (is_int4_rowwise_weight(weight_values, rows, cols,
                             "CUDA INT8 rowwise device-scale add matvec weight buffer size")) {
    throw std::runtime_error("CUDA INT8 rowwise device-scale add matvec requires W8 weights");
  }
  const auto required_weight_bytes = bytes_for_i8_count(
      element_count, "CUDA INT8 rowwise device-scale add matvec weight buffer size");
  const auto required_row_scale_bytes = bytes_for_f32_count(
      checked_to_size(rows, "CUDA INT8 rowwise device-scale add matvec row count"),
      "CUDA INT8 rowwise device-scale add matvec row scales");
  const auto required_input_bytes = bytes_for_i8_count(
      cols, "CUDA INT8 rowwise device-scale add matvec input buffer size");
  const auto output_count_u64 =
      std::min<std::uint64_t>(rows, static_cast<std::uint64_t>(output_limit));
  const auto output_count = checked_to_size(
      output_count_u64, "CUDA INT8 rowwise device-scale add matvec output count");
  const auto required_output_bytes = bytes_for_f32_count(
      output_count, "CUDA INT8 rowwise device-scale add matvec output");
  if (weight_values.size_bytes() < required_weight_bytes ||
      row_scales.size_bytes() < required_row_scale_bytes ||
      input_values.size_bytes() < required_input_bytes ||
      input_scale_device.size_bytes() < kDeviceInputScaleBytes ||
      addend.size_bytes() < required_output_bytes || output.size_bytes() < required_output_bytes) {
    throw std::runtime_error("CUDA INT8 rowwise device-scale add matvec workspace is too small");
  }

  CudaInt8RowwiseMatvecIntoResult result;
  result.device_index = device_index;
  result.rows = rows;
  result.cols = cols;
  result.element_count = element_count;
  result.output_count = output_count;
  result.weight_value_bytes = required_weight_bytes;
  result.row_scale_bytes = required_row_scale_bytes;
  result.input_bytes = required_input_bytes;
  result.output_bytes = required_output_bytes;
  result.input_scale_device_resident = true;
  if (output_count == 0) {
    return result;
  }

  DeviceGuard guard(device_index);
  result.kernel_elapsed_ms = launch_int8_rowwise_matvec_device_scale_add_kernel(
      weight_values.data(), row_scales.data(), cols, input_values.data(), input_scale_device.data(),
      addend.data(), output.data(), output_count);
  return result;
}

CudaInt8RowwiseDualMatvecIntoResult int8_rowwise_dual_matvec_f32_device_into(
    const DeviceBuffer& first_weight_values, const DeviceBuffer& first_row_scales,
    const DeviceBuffer& second_weight_values, const DeviceBuffer& second_row_scales,
    std::uint64_t rows, std::uint64_t cols, const DeviceBuffer& input_values, float input_scale,
    DeviceBuffer& first_output, DeviceBuffer& second_output, std::size_t output_limit) {
  if (first_weight_values.device_index() < 0 || second_weight_values.device_index() < 0) {
    throw std::runtime_error("CUDA INT8 dual rowwise matvec weight buffer has no device");
  }
  if (first_row_scales.device_index() < 0 || second_row_scales.device_index() < 0) {
    throw std::runtime_error("CUDA INT8 dual rowwise matvec row scale buffer has no device");
  }
  if (input_values.device_index() < 0) {
    throw std::runtime_error("CUDA INT8 dual rowwise matvec input buffer has no device");
  }
  if (first_output.device_index() < 0 || second_output.device_index() < 0) {
    throw std::runtime_error("CUDA INT8 dual rowwise matvec output buffer has no device");
  }
  const auto device_index = first_weight_values.device_index();
  if (device_index != first_row_scales.device_index() ||
      device_index != second_weight_values.device_index() ||
      device_index != second_row_scales.device_index() ||
      device_index != input_values.device_index() || device_index != first_output.device_index() ||
      device_index != second_output.device_index()) {
    throw std::runtime_error("CUDA INT8 dual rowwise matvec buffers must be on the same device");
  }
  if (rows == 0 || cols == 0) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise matvec rows and cols must be greater than zero");
  }
  if (!std::isfinite(input_scale) || input_scale <= 0.0F) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise matvec input scale must be finite and positive");
  }

  const auto element_count =
      checked_multiply(rows, cols, "CUDA INT8 dual rowwise matvec weight element count");
  const auto first_uses_int4 = is_int4_rowwise_weight(
      first_weight_values, rows, cols, "CUDA INT8 dual rowwise first weight buffer size");
  const auto second_uses_int4 = is_int4_rowwise_weight(
      second_weight_values, rows, cols, "CUDA INT8 dual rowwise second weight buffer size");
  if (first_uses_int4 != second_uses_int4) {
    throw std::runtime_error("CUDA INT8 dual rowwise matvec requires matching weight formats");
  }
  const auto required_weight_bytes =
      first_uses_int4
          ? bytes_for_i4_rowwise(rows, cols, "CUDA INT4 dual rowwise matvec weight buffer size")
          : bytes_for_i8_count(element_count, "CUDA INT8 dual rowwise matvec weight buffer size");

  const auto required_row_scale_bytes =
      bytes_for_f32_count(checked_to_size(rows, "CUDA INT8 dual rowwise matvec row count"),
                          "CUDA INT8 dual rowwise matvec row scales");
  if (first_row_scales.size_bytes() < required_row_scale_bytes ||
      second_row_scales.size_bytes() < required_row_scale_bytes) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise matvec row scale buffer is smaller than rows*sizeof(float)");
  }

  const auto required_input_bytes =
      bytes_for_i8_count(cols, "CUDA INT8 dual rowwise matvec input buffer size");
  if (input_values.size_bytes() < required_input_bytes) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise matvec input buffer is smaller than cols*sizeof(int8)");
  }

  const auto output_count_u64 =
      std::min<std::uint64_t>(rows, static_cast<std::uint64_t>(output_limit));
  const auto output_count =
      checked_to_size(output_count_u64, "CUDA INT8 dual rowwise matvec output count");
  const auto required_output_bytes =
      bytes_for_f32_count(output_count, "CUDA INT8 dual rowwise matvec output");
  if (first_output.size_bytes() < required_output_bytes ||
      second_output.size_bytes() < required_output_bytes) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise matvec output buffer is smaller than output_count*sizeof(float)");
  }

  CudaInt8RowwiseDualMatvecIntoResult result;
  result.device_index = device_index;
  result.rows = rows;
  result.cols = cols;
  result.element_count = element_count;
  result.output_count = output_count;
  result.first_weight_value_bytes = required_weight_bytes;
  result.first_row_scale_bytes = required_row_scale_bytes;
  result.second_weight_value_bytes = required_weight_bytes;
  result.second_row_scale_bytes = required_row_scale_bytes;
  result.input_bytes = required_input_bytes;
  result.first_output_bytes = required_output_bytes;
  result.second_output_bytes = required_output_bytes;
  result.input_scale = input_scale;
  if (output_count == 0) {
    return result;
  }

  DeviceGuard guard(result.device_index);
  result.kernel_elapsed_ms =
      first_uses_int4
          ? launch_int4_rowwise_prefix_dual_matvec_kernel(
                first_weight_values.data(), first_row_scales.data(), output_count,
                second_weight_values.data(), second_row_scales.data(), output_count, cols,
                input_values.data(), input_scale, nullptr, nullptr, first_output.data(),
                second_output.data())
          : launch_int8_rowwise_dual_matvec_kernel(
                first_weight_values.data(), first_row_scales.data(), second_weight_values.data(),
                second_row_scales.data(), cols, input_values.data(), input_scale,
                first_output.data(), second_output.data(), output_count);
  return result;
}

CudaInt8RowwiseDualMatvecIntoResult int8_rowwise_dual_matvec_f32_device_scale_into(
    const DeviceBuffer& first_weight_values, const DeviceBuffer& first_row_scales,
    const DeviceBuffer& second_weight_values, const DeviceBuffer& second_row_scales,
    std::uint64_t rows, std::uint64_t cols, const DeviceBuffer& input_values,
    const DeviceBuffer& input_scale_device, DeviceBuffer& first_output, DeviceBuffer& second_output,
    std::size_t output_limit) {
  if (first_weight_values.device_index() < 0 || first_row_scales.device_index() < 0 ||
      second_weight_values.device_index() < 0 || second_row_scales.device_index() < 0 ||
      input_values.device_index() < 0 || input_scale_device.device_index() < 0 ||
      first_output.device_index() < 0 || second_output.device_index() < 0) {
    throw std::runtime_error("CUDA INT8 dual rowwise device-scale matvec buffer has no device");
  }
  const auto device_index = first_weight_values.device_index();
  if (device_index != first_row_scales.device_index() ||
      device_index != second_weight_values.device_index() ||
      device_index != second_row_scales.device_index() ||
      device_index != input_values.device_index() ||
      device_index != input_scale_device.device_index() ||
      device_index != first_output.device_index() || device_index != second_output.device_index()) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise device-scale matvec buffers must be on the same device");
  }
  if (rows == 0 || cols == 0) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise device-scale matvec rows and cols must be greater than zero");
  }

  const auto element_count = checked_multiply(
      rows, cols, "CUDA INT8 dual rowwise device-scale matvec weight element count");
  const auto first_uses_int4 =
      is_int4_rowwise_weight(first_weight_values, rows, cols,
                             "CUDA INT8 dual rowwise device-scale first weight buffer size");
  const auto second_uses_int4 =
      is_int4_rowwise_weight(second_weight_values, rows, cols,
                             "CUDA INT8 dual rowwise device-scale second weight buffer size");
  if (first_uses_int4 != second_uses_int4) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise device-scale matvec requires matching weight formats");
  }
  const auto required_weight_bytes =
      first_uses_int4
          ? bytes_for_i4_rowwise(rows, cols,
                                 "CUDA INT4 dual rowwise device-scale matvec weight buffer size")
          : bytes_for_i8_count(element_count,
                               "CUDA INT8 dual rowwise device-scale matvec weight buffer size");
  const auto required_row_scale_bytes = bytes_for_f32_count(
      checked_to_size(rows, "CUDA INT8 dual rowwise device-scale matvec row count"),
      "CUDA INT8 dual rowwise device-scale matvec row scales");
  const auto required_input_bytes =
      bytes_for_i8_count(cols, "CUDA INT8 dual rowwise device-scale matvec input buffer size");
  const auto output_count_u64 =
      std::min<std::uint64_t>(rows, static_cast<std::uint64_t>(output_limit));
  const auto output_count =
      checked_to_size(output_count_u64, "CUDA INT8 dual rowwise device-scale matvec output count");
  const auto required_output_bytes =
      bytes_for_f32_count(output_count, "CUDA INT8 dual rowwise device-scale matvec output");
  const auto required_scale_bytes =
      first_uses_int4 ? kDeviceInputScaleAndSumBytes : kDeviceInputScaleBytes;
  if (first_weight_values.size_bytes() < required_weight_bytes ||
      second_weight_values.size_bytes() < required_weight_bytes ||
      first_row_scales.size_bytes() < required_row_scale_bytes ||
      second_row_scales.size_bytes() < required_row_scale_bytes ||
      input_values.size_bytes() < required_input_bytes ||
      input_scale_device.size_bytes() < required_scale_bytes ||
      first_output.size_bytes() < required_output_bytes ||
      second_output.size_bytes() < required_output_bytes) {
    throw std::runtime_error("CUDA INT8 dual rowwise device-scale matvec workspace is too small");
  }

  CudaInt8RowwiseDualMatvecIntoResult result;
  result.device_index = device_index;
  result.rows = rows;
  result.cols = cols;
  result.element_count = element_count;
  result.output_count = output_count;
  result.first_weight_value_bytes = required_weight_bytes;
  result.first_row_scale_bytes = required_row_scale_bytes;
  result.second_weight_value_bytes = required_weight_bytes;
  result.second_row_scale_bytes = required_row_scale_bytes;
  result.input_bytes = required_input_bytes;
  result.first_output_bytes = required_output_bytes;
  result.second_output_bytes = required_output_bytes;
  result.input_scale = 0.0F;
  result.input_scale_device_resident = true;
  if (output_count == 0) {
    return result;
  }

  DeviceGuard guard(device_index);
  result.kernel_elapsed_ms =
      first_uses_int4
          ? launch_int4_rowwise_prefix_dual_matvec_kernel(
                first_weight_values.data(), first_row_scales.data(), output_count,
                second_weight_values.data(), second_row_scales.data(), output_count, cols,
                input_values.data(), 0.0F, input_scale_device.data(),
                static_cast<const std::uint8_t*>(input_scale_device.data()) +
                    kDeviceInputScaleBytes,
                first_output.data(), second_output.data())
          : launch_int8_rowwise_dual_matvec_device_scale_kernel(
                first_weight_values.data(), first_row_scales.data(), second_weight_values.data(),
                second_row_scales.data(), cols, input_values.data(), input_scale_device.data(),
                first_output.data(), second_output.data(), output_count);
  return result;
}

CudaInt8RowwiseDualMatvecIntoResult
int8_rowwise_dual_matvec_f32_device_scale_warp_per_row_into(
    const DeviceBuffer& first_weight_values, const DeviceBuffer& first_row_scales,
    const DeviceBuffer& second_weight_values, const DeviceBuffer& second_row_scales,
    std::uint64_t rows, std::uint64_t cols, const DeviceBuffer& input_values,
    const DeviceBuffer& input_scale_device, DeviceBuffer& first_output, DeviceBuffer& second_output,
    std::size_t output_limit) {
  if (first_weight_values.device_index() < 0 || first_row_scales.device_index() < 0 ||
      second_weight_values.device_index() < 0 || second_row_scales.device_index() < 0 ||
      input_values.device_index() < 0 || input_scale_device.device_index() < 0 ||
      first_output.device_index() < 0 || second_output.device_index() < 0) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise forced warp device-scale matvec buffer has no device");
  }
  const auto device_index = first_weight_values.device_index();
  if (device_index != first_row_scales.device_index() ||
      device_index != second_weight_values.device_index() ||
      device_index != second_row_scales.device_index() ||
      device_index != input_values.device_index() ||
      device_index != input_scale_device.device_index() ||
      device_index != first_output.device_index() || device_index != second_output.device_index()) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise forced warp device-scale matvec buffers must be on the same device");
  }
  if (rows == 0 || cols == 0) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise forced warp device-scale matvec rows and cols must be greater than zero");
  }
  if (cols < kInt8WarpPerRowMinCols || (cols & 3U) != 0U) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise forced warp device-scale matvec requires DP4A-aligned columns");
  }

  const auto element_count = checked_multiply(
      rows, cols, "CUDA INT8 dual rowwise forced warp device-scale matvec weight element count");
  if (is_int4_rowwise_weight(first_weight_values, rows, cols,
                             "CUDA INT8 dual rowwise forced warp first weight buffer size") ||
      is_int4_rowwise_weight(second_weight_values, rows, cols,
                             "CUDA INT8 dual rowwise forced warp second weight buffer size")) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise forced warp device-scale matvec requires W8 rowwise weights");
  }
  const auto required_weight_bytes = bytes_for_i8_count(
      element_count, "CUDA INT8 dual rowwise forced warp device-scale matvec weight buffer size");
  const auto required_row_scale_bytes = bytes_for_f32_count(
      checked_to_size(rows, "CUDA INT8 dual rowwise forced warp device-scale matvec row count"),
      "CUDA INT8 dual rowwise forced warp device-scale matvec row scales");
  const auto required_input_bytes = bytes_for_i8_count(
      cols, "CUDA INT8 dual rowwise forced warp device-scale matvec input buffer size");
  const auto output_count_u64 = std::min<std::uint64_t>(rows, static_cast<std::uint64_t>(output_limit));
  const auto output_count = checked_to_size(
      output_count_u64, "CUDA INT8 dual rowwise forced warp device-scale matvec output count");
  const auto required_output_bytes = bytes_for_f32_count(
      output_count, "CUDA INT8 dual rowwise forced warp device-scale matvec output");
  if (first_weight_values.size_bytes() < required_weight_bytes ||
      second_weight_values.size_bytes() < required_weight_bytes ||
      first_row_scales.size_bytes() < required_row_scale_bytes ||
      second_row_scales.size_bytes() < required_row_scale_bytes ||
      input_values.size_bytes() < required_input_bytes ||
      input_scale_device.size_bytes() < kDeviceInputScaleBytes ||
      first_output.size_bytes() < required_output_bytes ||
      second_output.size_bytes() < required_output_bytes) {
    throw std::runtime_error(
        "CUDA INT8 dual rowwise forced warp device-scale matvec workspace is too small");
  }

  CudaInt8RowwiseDualMatvecIntoResult result;
  result.device_index = device_index;
  result.rows = rows;
  result.cols = cols;
  result.element_count = element_count;
  result.output_count = output_count;
  result.first_weight_value_bytes = required_weight_bytes;
  result.first_row_scale_bytes = required_row_scale_bytes;
  result.second_weight_value_bytes = required_weight_bytes;
  result.second_row_scale_bytes = required_row_scale_bytes;
  result.input_bytes = required_input_bytes;
  result.first_output_bytes = required_output_bytes;
  result.second_output_bytes = required_output_bytes;
  result.input_scale = 0.0F;
  result.input_scale_device_resident = true;
  if (output_count == 0) {
    return result;
  }

  DeviceGuard guard(device_index);
  result.kernel_elapsed_ms = launch_int8_rowwise_dual_matvec_device_scale_warp_per_row_kernel(
      first_weight_values.data(), first_row_scales.data(), second_weight_values.data(),
      second_row_scales.data(), cols, input_values.data(), input_scale_device.data(),
      first_output.data(), second_output.data(), output_count);
  return result;
}

CudaInt8RowwiseDualMatvecSiluIntoResult
int8_rowwise_dual_matvec_silu_f32_device_scale_into(
    const DeviceBuffer& first_weight_values, const DeviceBuffer& first_row_scales,
    const DeviceBuffer& second_weight_values, const DeviceBuffer& second_row_scales,
    std::uint64_t rows, std::uint64_t cols, const DeviceBuffer& input_values,
    const DeviceBuffer& input_scale_device, DeviceBuffer& fused_output, DeviceBuffer& partials,
    std::size_t output_limit) {
  if (first_weight_values.device_index() < 0 || first_row_scales.device_index() < 0 ||
      second_weight_values.device_index() < 0 || second_row_scales.device_index() < 0 ||
      input_values.device_index() < 0 || input_scale_device.device_index() < 0 ||
      fused_output.device_index() < 0 || partials.device_index() < 0) {
    throw std::runtime_error("CUDA INT8 fused gate/up SiLU buffer has no device");
  }
  const auto device_index = first_weight_values.device_index();
  if (device_index != first_row_scales.device_index() ||
      device_index != second_weight_values.device_index() ||
      device_index != second_row_scales.device_index() || device_index != input_values.device_index() ||
      device_index != input_scale_device.device_index() || device_index != fused_output.device_index() ||
      device_index != partials.device_index()) {
    throw std::runtime_error("CUDA INT8 fused gate/up SiLU buffers must be on the same device");
  }
  if (rows == 0 || cols == 0) {
    throw std::runtime_error("CUDA INT8 fused gate/up SiLU rows and cols must be greater than zero");
  }
  if (is_int4_rowwise_weight(first_weight_values, rows, cols,
                             "CUDA INT8 fused gate/up first weight buffer size") ||
      is_int4_rowwise_weight(second_weight_values, rows, cols,
                             "CUDA INT8 fused gate/up second weight buffer size")) {
    throw std::runtime_error("CUDA INT8 fused gate/up SiLU requires W8 rowwise weights");
  }
  if (cols < kInt8WarpPerRowMinCols || (cols & 3U) != 0U) {
    throw std::runtime_error(
        "CUDA INT8 fused gate/up SiLU requires DP4A-aligned wide columns");
  }

  const auto element_count =
      checked_multiply(rows, cols, "CUDA INT8 fused gate/up SiLU weight element count");
  const auto required_weight_bytes =
      bytes_for_i8_count(element_count, "CUDA INT8 fused gate/up SiLU weight buffer");
  const auto required_row_scale_bytes = bytes_for_f32_count(
      checked_to_size(rows, "CUDA INT8 fused gate/up SiLU row count"),
      "CUDA INT8 fused gate/up SiLU row scales");
  const auto required_input_bytes =
      bytes_for_i8_count(cols, "CUDA INT8 fused gate/up SiLU input buffer");
  const auto output_count = checked_to_size(
      std::min(rows, static_cast<std::uint64_t>(output_limit)),
      "CUDA INT8 fused gate/up SiLU output count");
  const auto output_bytes =
      bytes_for_f32_count(output_count, "CUDA INT8 fused gate/up SiLU output");
  constexpr std::size_t kRowsPerBlock = kInt8WarpPerRowBlockSize / kInt8WarpSize;
  const auto partial_count =
      std::max<std::size_t>(1, (output_count + kRowsPerBlock - 1) / kRowsPerBlock);
  const auto partial_bytes = bytes_for_f32_count(
      partial_count, "CUDA INT8 fused gate/up SiLU partial workspace");
  if (first_weight_values.size_bytes() < required_weight_bytes ||
      second_weight_values.size_bytes() < required_weight_bytes ||
      first_row_scales.size_bytes() < required_row_scale_bytes ||
      second_row_scales.size_bytes() < required_row_scale_bytes ||
      input_values.size_bytes() < required_input_bytes ||
      input_scale_device.size_bytes() < kDeviceInputScaleBytes ||
      fused_output.size_bytes() < output_bytes || partials.size_bytes() < partial_bytes) {
    throw std::runtime_error("CUDA INT8 fused gate/up SiLU workspace is too small");
  }

  CudaInt8RowwiseDualMatvecSiluIntoResult result;
  result.device_index = device_index;
  result.rows = rows;
  result.cols = cols;
  result.element_count = element_count;
  result.output_count = output_count;
  result.output_bytes = output_bytes;
  result.input_bytes = required_input_bytes;
  result.first_weight_value_bytes = required_weight_bytes;
  result.second_weight_value_bytes = required_weight_bytes;
  result.first_row_scale_bytes = required_row_scale_bytes;
  result.second_row_scale_bytes = required_row_scale_bytes;
  result.partial_count = partial_count;
  result.input_scale_device_resident = true;
  if (output_count == 0) {
    return result;
  }

  DeviceGuard guard(device_index);
  result.kernel_elapsed_ms = launch_int8_rowwise_dual_matvec_silu_f32_partial_device_scale_kernel(
      first_weight_values.data(), first_row_scales.data(), second_weight_values.data(),
      second_row_scales.data(), cols, input_values.data(), input_scale_device.data(),
      fused_output.data(), partials.data(), output_count);
  return result;
}

CudaInt8RowwiseDualMatvecSiluIntoResult
int8_rowwise_dual_matvec_silu_f32_device_scale_max_abs_into(
    const DeviceBuffer& first_weight_values, const DeviceBuffer& first_row_scales,
    const DeviceBuffer& second_weight_values, const DeviceBuffer& second_row_scales,
    std::uint64_t rows, std::uint64_t cols, const DeviceBuffer& input_values,
    const DeviceBuffer& input_scale_device, DeviceBuffer& fused_output, DeviceBuffer& max_abs,
    std::size_t output_limit) {
  if (first_weight_values.device_index() < 0 || first_row_scales.device_index() < 0 ||
      second_weight_values.device_index() < 0 || second_row_scales.device_index() < 0 ||
      input_values.device_index() < 0 || input_scale_device.device_index() < 0 ||
      fused_output.device_index() < 0 || max_abs.device_index() < 0) {
    throw std::runtime_error("CUDA INT8 fused gate/up SiLU direct-max buffer has no device");
  }
  const auto device_index = first_weight_values.device_index();
  if (device_index != first_row_scales.device_index() ||
      device_index != second_weight_values.device_index() ||
      device_index != second_row_scales.device_index() || device_index != input_values.device_index() ||
      device_index != input_scale_device.device_index() || device_index != fused_output.device_index() ||
      device_index != max_abs.device_index()) {
    throw std::runtime_error(
        "CUDA INT8 fused gate/up SiLU direct-max buffers must be on the same device");
  }
  if (rows == 0 || cols == 0) {
    throw std::runtime_error(
        "CUDA INT8 fused gate/up SiLU direct-max rows and cols must be greater than zero");
  }
  if (is_int4_rowwise_weight(first_weight_values, rows, cols,
                             "CUDA INT8 fused gate/up direct-max first weight buffer size") ||
      is_int4_rowwise_weight(second_weight_values, rows, cols,
                             "CUDA INT8 fused gate/up direct-max second weight buffer size")) {
    throw std::runtime_error("CUDA INT8 fused gate/up SiLU direct-max requires W8 rowwise weights");
  }
  if (cols < kInt8WarpPerRowMinCols || (cols & 3U) != 0U) {
    throw std::runtime_error(
        "CUDA INT8 fused gate/up SiLU direct-max requires DP4A-aligned wide columns");
  }

  const auto element_count =
      checked_multiply(rows, cols, "CUDA INT8 fused gate/up direct-max weight element count");
  const auto required_weight_bytes =
      bytes_for_i8_count(element_count, "CUDA INT8 fused gate/up direct-max weight buffer");
  const auto required_row_scale_bytes = bytes_for_f32_count(
      checked_to_size(rows, "CUDA INT8 fused gate/up direct-max row count"),
      "CUDA INT8 fused gate/up direct-max row scales");
  const auto required_input_bytes =
      bytes_for_i8_count(cols, "CUDA INT8 fused gate/up direct-max input buffer");
  const auto output_count = checked_to_size(
      std::min(rows, static_cast<std::uint64_t>(output_limit)),
      "CUDA INT8 fused gate/up direct-max output count");
  const auto output_bytes =
      bytes_for_f32_count(output_count, "CUDA INT8 fused gate/up direct-max output");
  if (first_weight_values.size_bytes() < required_weight_bytes ||
      second_weight_values.size_bytes() < required_weight_bytes ||
      first_row_scales.size_bytes() < required_row_scale_bytes ||
      second_row_scales.size_bytes() < required_row_scale_bytes ||
      input_values.size_bytes() < required_input_bytes ||
      input_scale_device.size_bytes() < kDeviceInputScaleBytes ||
      fused_output.size_bytes() < output_bytes || max_abs.size_bytes() < sizeof(float)) {
    throw std::runtime_error("CUDA INT8 fused gate/up direct-max workspace is too small");
  }

  CudaInt8RowwiseDualMatvecSiluIntoResult result;
  result.device_index = device_index;
  result.rows = rows;
  result.cols = cols;
  result.element_count = element_count;
  result.output_count = output_count;
  result.output_bytes = output_bytes;
  result.input_bytes = required_input_bytes;
  result.first_weight_value_bytes = required_weight_bytes;
  result.second_weight_value_bytes = required_weight_bytes;
  result.first_row_scale_bytes = required_row_scale_bytes;
  result.second_row_scale_bytes = required_row_scale_bytes;
  result.partial_count = 1;
  result.input_scale_device_resident = true;
  if (output_count == 0) {
    return result;
  }

  DeviceGuard guard(device_index);
  result.kernel_elapsed_ms = launch_int8_rowwise_dual_matvec_silu_f32_max_abs_device_scale_kernel(
      first_weight_values.data(), first_row_scales.data(), second_weight_values.data(),
      second_row_scales.data(), cols, input_values.data(), input_scale_device.data(),
      fused_output.data(), max_abs.data(), output_count);
  return result;
}

CudaInt8RowwisePrefixDualMatvecIntoResult int8_rowwise_prefix_dual_matvec_f32_device_scale_into(
    const DeviceBuffer& first_weight_values, const DeviceBuffer& first_row_scales,
    std::uint64_t first_rows, const DeviceBuffer& second_weight_values,
    const DeviceBuffer& second_row_scales, std::uint64_t second_rows, std::uint64_t cols,
    const DeviceBuffer& input_values, const DeviceBuffer& input_scale_device,
    DeviceBuffer& first_output, DeviceBuffer& second_output) {
  if (first_weight_values.device_index() < 0 || first_row_scales.device_index() < 0 ||
      second_weight_values.device_index() < 0 || second_row_scales.device_index() < 0 ||
      input_values.device_index() < 0 || input_scale_device.device_index() < 0 ||
      first_output.device_index() < 0 || second_output.device_index() < 0) {
    throw std::runtime_error(
        "CUDA INT8 prefix dual rowwise device-scale matvec buffer has no device");
  }
  const auto device_index = first_weight_values.device_index();
  if (device_index != first_row_scales.device_index() ||
      device_index != second_weight_values.device_index() ||
      device_index != second_row_scales.device_index() ||
      device_index != input_values.device_index() ||
      device_index != input_scale_device.device_index() ||
      device_index != first_output.device_index() || device_index != second_output.device_index()) {
    throw std::runtime_error(
        "CUDA INT8 prefix dual rowwise device-scale matvec buffers must be on the same device");
  }
  if (first_rows == 0 || second_rows == 0 || second_rows > first_rows || cols == 0) {
    throw std::runtime_error("CUDA INT8 prefix dual rowwise device-scale matvec shape is invalid");
  }

  const auto first_element_count = checked_multiply(
      first_rows, cols, "CUDA INT8 prefix dual rowwise first weight element count");
  const auto second_element_count = checked_multiply(
      second_rows, cols, "CUDA INT8 prefix dual rowwise second weight element count");
  const auto first_uses_int4 = is_int4_rowwise_weight(
      first_weight_values, first_rows, cols, "CUDA INT8 prefix dual first weight buffer size");
  const auto second_uses_int4 = is_int4_rowwise_weight(
      second_weight_values, second_rows, cols, "CUDA INT8 prefix dual second weight buffer size");
  if (first_uses_int4 != second_uses_int4) {
    throw std::runtime_error(
        "CUDA INT8 prefix dual rowwise matvec requires matching weight formats");
  }
  const auto first_weight_bytes =
      first_uses_int4
          ? bytes_for_i4_rowwise(first_rows, cols, "CUDA INT4 prefix dual first weight buffer size")
          : bytes_for_i8_count(first_element_count,
                               "CUDA INT8 prefix dual rowwise first weight buffer size");
  const auto second_weight_bytes =
      second_uses_int4
          ? bytes_for_i4_rowwise(second_rows, cols,
                                 "CUDA INT4 prefix dual second weight buffer size")
          : bytes_for_i8_count(second_element_count,
                               "CUDA INT8 prefix dual rowwise second weight buffer size");
  const auto first_scale_bytes = bytes_for_f32_count(
      checked_to_size(first_rows, "CUDA INT8 prefix dual rowwise first row count"),
      "CUDA INT8 prefix dual rowwise first row scales");
  const auto second_scale_bytes = bytes_for_f32_count(
      checked_to_size(second_rows, "CUDA INT8 prefix dual rowwise second row count"),
      "CUDA INT8 prefix dual rowwise second row scales");
  const auto input_bytes =
      bytes_for_i8_count(cols, "CUDA INT8 prefix dual rowwise input buffer size");
  const auto first_output_bytes = bytes_for_f32_count(
      checked_to_size(first_rows, "CUDA INT8 prefix dual rowwise first output count"),
      "CUDA INT8 prefix dual rowwise first output");
  const auto second_output_bytes = bytes_for_f32_count(
      checked_to_size(second_rows, "CUDA INT8 prefix dual rowwise second output count"),
      "CUDA INT8 prefix dual rowwise second output");
  const auto required_scale_bytes =
      first_uses_int4 ? kDeviceInputScaleAndSumBytes : kDeviceInputScaleBytes;
  if (first_weight_values.size_bytes() < first_weight_bytes ||
      second_weight_values.size_bytes() < second_weight_bytes ||
      first_row_scales.size_bytes() < first_scale_bytes ||
      second_row_scales.size_bytes() < second_scale_bytes ||
      input_values.size_bytes() < input_bytes ||
      input_scale_device.size_bytes() < required_scale_bytes ||
      first_output.size_bytes() < first_output_bytes ||
      second_output.size_bytes() < second_output_bytes) {
    throw std::runtime_error(
        "CUDA INT8 prefix dual rowwise device-scale matvec workspace is too small");
  }

  CudaInt8RowwisePrefixDualMatvecIntoResult result;
  result.device_index = device_index;
  result.first_rows = first_rows;
  result.second_rows = second_rows;
  result.cols = cols;
  result.first_output_count =
      checked_to_size(first_rows, "CUDA INT8 prefix dual rowwise first output count");
  result.second_output_count =
      checked_to_size(second_rows, "CUDA INT8 prefix dual rowwise second output count");
  result.input_scale_device_resident = true;

  DeviceGuard guard(device_index);
  result.kernel_elapsed_ms =
      first_uses_int4 ? launch_int4_rowwise_prefix_dual_matvec_kernel(
                            first_weight_values.data(), first_row_scales.data(), first_rows,
                            second_weight_values.data(), second_row_scales.data(), second_rows,
                            cols, input_values.data(), 0.0F, input_scale_device.data(),
                            static_cast<const std::uint8_t*>(input_scale_device.data()) +
                                kDeviceInputScaleBytes,
                            first_output.data(), second_output.data())
                      : launch_int8_rowwise_prefix_dual_matvec_device_scale_kernel(
                            first_weight_values.data(), first_row_scales.data(), first_rows,
                            second_weight_values.data(), second_row_scales.data(), second_rows,
                            cols, input_values.data(), input_scale_device.data(),
                            first_output.data(), second_output.data());
  return result;
}

CudaInt8RowwiseQuadPrefixMatvecIntoResult
int8_rowwise_quad_prefix_matvec_f32_device_scale_into(
    const DeviceBuffer& first_weight_values, const DeviceBuffer& first_row_scales,
    std::uint64_t first_rows, const DeviceBuffer& second_weight_values,
    const DeviceBuffer& second_row_scales, std::uint64_t second_rows,
    const DeviceBuffer& third_weight_values, const DeviceBuffer& third_row_scales,
    std::uint64_t third_rows, const DeviceBuffer& fourth_weight_values,
    const DeviceBuffer& fourth_row_scales, std::uint64_t fourth_rows, std::uint64_t cols,
    const DeviceBuffer& input_values, const DeviceBuffer& input_scale_device,
    DeviceBuffer& first_output, DeviceBuffer& second_output, DeviceBuffer& third_output,
    DeviceBuffer& fourth_output) {
  const DeviceBuffer* buffers[] = {
      &first_weight_values, &first_row_scales,   &second_weight_values, &second_row_scales,
      &third_weight_values, &third_row_scales,   &fourth_weight_values, &fourth_row_scales,
      &input_values,        &input_scale_device, &first_output,          &second_output,
      &third_output,        &fourth_output,
  };
  for (const auto* buffer : buffers) {
    if (buffer->device_index() < 0) {
      throw std::runtime_error(
          "CUDA INT8 quad prefix rowwise device-scale matvec buffer has no device");
    }
  }
  const auto device_index = first_weight_values.device_index();
  for (const auto* buffer : buffers) {
    if (buffer->device_index() != device_index) {
      throw std::runtime_error(
          "CUDA INT8 quad prefix rowwise device-scale matvec buffers must be on one device");
    }
  }
  if (first_rows == 0 || second_rows == 0 || third_rows == 0 || fourth_rows == 0 ||
      second_rows > first_rows || third_rows > second_rows || fourth_rows > third_rows ||
      cols == 0) {
    throw std::runtime_error("CUDA INT8 quad prefix rowwise device-scale matvec shape is invalid");
  }
  const auto first_uses_int4 = is_int4_rowwise_weight(
      first_weight_values, first_rows, cols, "CUDA INT8 quad prefix first weight buffer size");
  const auto second_uses_int4 = is_int4_rowwise_weight(
      second_weight_values, second_rows, cols, "CUDA INT8 quad prefix second weight buffer size");
  const auto third_uses_int4 = is_int4_rowwise_weight(
      third_weight_values, third_rows, cols, "CUDA INT8 quad prefix third weight buffer size");
  const auto fourth_uses_int4 = is_int4_rowwise_weight(
      fourth_weight_values, fourth_rows, cols, "CUDA INT8 quad prefix fourth weight buffer size");
  if (first_uses_int4 || second_uses_int4 || third_uses_int4 || fourth_uses_int4) {
    throw std::runtime_error(
        "CUDA INT8 quad prefix rowwise device-scale matvec supports W8 weights only");
  }

  const auto first_weight_bytes = bytes_for_i8_count(
      checked_multiply(first_rows, cols, "CUDA INT8 quad prefix first weight elements"),
      "CUDA INT8 quad prefix first weight bytes");
  const auto second_weight_bytes = bytes_for_i8_count(
      checked_multiply(second_rows, cols, "CUDA INT8 quad prefix second weight elements"),
      "CUDA INT8 quad prefix second weight bytes");
  const auto third_weight_bytes = bytes_for_i8_count(
      checked_multiply(third_rows, cols, "CUDA INT8 quad prefix third weight elements"),
      "CUDA INT8 quad prefix third weight bytes");
  const auto fourth_weight_bytes = bytes_for_i8_count(
      checked_multiply(fourth_rows, cols, "CUDA INT8 quad prefix fourth weight elements"),
      "CUDA INT8 quad prefix fourth weight bytes");
  const auto first_scale_bytes = bytes_for_f32_count(
      checked_to_size(first_rows, "CUDA INT8 quad prefix first row count"),
      "CUDA INT8 quad prefix first row scales");
  const auto second_scale_bytes = bytes_for_f32_count(
      checked_to_size(second_rows, "CUDA INT8 quad prefix second row count"),
      "CUDA INT8 quad prefix second row scales");
  const auto third_scale_bytes = bytes_for_f32_count(
      checked_to_size(third_rows, "CUDA INT8 quad prefix third row count"),
      "CUDA INT8 quad prefix third row scales");
  const auto fourth_scale_bytes = bytes_for_f32_count(
      checked_to_size(fourth_rows, "CUDA INT8 quad prefix fourth row count"),
      "CUDA INT8 quad prefix fourth row scales");
  const auto input_bytes = bytes_for_i8_count(cols, "CUDA INT8 quad prefix input bytes");
  const auto first_output_bytes = bytes_for_f32_count(
      checked_to_size(first_rows, "CUDA INT8 quad prefix first output count"),
      "CUDA INT8 quad prefix first output bytes");
  const auto second_output_bytes = bytes_for_f32_count(
      checked_to_size(second_rows, "CUDA INT8 quad prefix second output count"),
      "CUDA INT8 quad prefix second output bytes");
  const auto third_output_bytes = bytes_for_f32_count(
      checked_to_size(third_rows, "CUDA INT8 quad prefix third output count"),
      "CUDA INT8 quad prefix third output bytes");
  const auto fourth_output_bytes = bytes_for_f32_count(
      checked_to_size(fourth_rows, "CUDA INT8 quad prefix fourth output count"),
      "CUDA INT8 quad prefix fourth output bytes");
  if (first_weight_values.size_bytes() < first_weight_bytes ||
      second_weight_values.size_bytes() < second_weight_bytes ||
      third_weight_values.size_bytes() < third_weight_bytes ||
      fourth_weight_values.size_bytes() < fourth_weight_bytes ||
      first_row_scales.size_bytes() < first_scale_bytes ||
      second_row_scales.size_bytes() < second_scale_bytes ||
      third_row_scales.size_bytes() < third_scale_bytes ||
      fourth_row_scales.size_bytes() < fourth_scale_bytes || input_values.size_bytes() < input_bytes ||
      input_scale_device.size_bytes() < kDeviceInputScaleBytes ||
      first_output.size_bytes() < first_output_bytes || second_output.size_bytes() < second_output_bytes ||
      third_output.size_bytes() < third_output_bytes || fourth_output.size_bytes() < fourth_output_bytes) {
    throw std::runtime_error(
        "CUDA INT8 quad prefix rowwise device-scale matvec workspace is too small");
  }

  CudaInt8RowwiseQuadPrefixMatvecIntoResult result;
  result.device_index = device_index;
  result.first_rows = first_rows;
  result.second_rows = second_rows;
  result.third_rows = third_rows;
  result.fourth_rows = fourth_rows;
  result.cols = cols;
  result.input_scale_device_resident = true;

  DeviceGuard guard(device_index);
  result.kernel_elapsed_ms = launch_int8_rowwise_quad_prefix_matvec_device_scale_kernel(
      first_weight_values.data(), first_row_scales.data(), first_rows, second_weight_values.data(),
      second_row_scales.data(), second_rows, third_weight_values.data(), third_row_scales.data(),
      third_rows, fourth_weight_values.data(), fourth_row_scales.data(), fourth_rows, cols,
      input_values.data(), input_scale_device.data(), first_output.data(), second_output.data(),
      third_output.data(), fourth_output.data());
  return result;
}

CudaInt8RowwiseMatvecResult int8_rowwise_matvec_f32_device(const DeviceBuffer& weight_values,
                                                           const DeviceBuffer& row_scales,
                                                           std::uint64_t rows, std::uint64_t cols,
                                                           const DeviceBuffer& input_values,
                                                           float input_scale,
                                                           std::size_t output_limit) {
  if (weight_values.device_index() < 0) {
    throw std::runtime_error("CUDA INT8 rowwise matvec weight buffer has no device");
  }
  const auto output_count_u64 =
      std::min<std::uint64_t>(rows, static_cast<std::uint64_t>(output_limit));
  const auto output_count =
      checked_to_size(output_count_u64, "CUDA INT8 rowwise matvec output count");
  const auto output_bytes = bytes_for_f32_count(output_count, "CUDA INT8 rowwise matvec output");

  CudaInt8RowwiseMatvecResult result;
  if (output_count == 0) {
    result.rows = rows;
    result.cols = cols;
    result.output_count = 0;
    result.input_scale = input_scale;
    return result;
  }
  result.output = std::make_unique<DeviceBuffer>(output_bytes, weight_values.device_index());
  const auto into =
      int8_rowwise_matvec_f32_device_into(weight_values, row_scales, rows, cols, input_values,
                                          input_scale, *result.output, output_limit);
  result.device_index = into.device_index;
  result.rows = into.rows;
  result.cols = into.cols;
  result.element_count = into.element_count;
  result.output_count = into.output_count;
  result.weight_value_bytes = into.weight_value_bytes;
  result.row_scale_bytes = into.row_scale_bytes;
  result.input_bytes = into.input_bytes;
  result.output_bytes = into.output_bytes;
  result.input_scale = into.input_scale;
  result.kernel_elapsed_ms = into.kernel_elapsed_ms;
  return result;
}

CudaInt8RowwiseQkvMatvecIntoResult int8_rowwise_qkv_matvec_f32_device_scale_into(
    const DeviceBuffer& q_weight_values, const DeviceBuffer& q_row_scales, std::uint64_t q_rows,
    const DeviceBuffer& k_weight_values, const DeviceBuffer& k_row_scales,
    const DeviceBuffer& v_weight_values, const DeviceBuffer& v_row_scales, std::uint64_t kv_rows,
    std::uint64_t cols, const DeviceBuffer& input_values, const DeviceBuffer& input_scale_device,
    DeviceBuffer& q_output, DeviceBuffer& k_output, DeviceBuffer& v_output) {
  const auto device_index = q_weight_values.device_index();
  if (device_index < 0 || q_row_scales.device_index() != device_index ||
      k_weight_values.device_index() != device_index ||
      k_row_scales.device_index() != device_index ||
      v_weight_values.device_index() != device_index ||
      v_row_scales.device_index() != device_index || input_values.device_index() != device_index ||
      input_scale_device.device_index() != device_index ||
      q_output.device_index() != device_index || k_output.device_index() != device_index ||
      v_output.device_index() != device_index) {
    throw std::runtime_error("CUDA INT8 QKV device-scale matvec buffers must share one device");
  }
  if (q_rows == 0 || kv_rows == 0 || cols == 0 || kv_rows > q_rows) {
    throw std::runtime_error("CUDA INT8 QKV device-scale matvec rows and cols are invalid");
  }

  const auto q_element_count = checked_multiply(q_rows, cols, "CUDA INT8 QKV Q weight elements");
  const auto kv_element_count = checked_multiply(kv_rows, cols, "CUDA INT8 QKV KV weight elements");
  const auto q_uses_int4 =
      is_int4_rowwise_weight(q_weight_values, q_rows, cols, "CUDA INT8 QKV Q weight buffer size");
  const auto k_uses_int4 =
      is_int4_rowwise_weight(k_weight_values, kv_rows, cols, "CUDA INT8 QKV K weight buffer size");
  const auto v_uses_int4 =
      is_int4_rowwise_weight(v_weight_values, kv_rows, cols, "CUDA INT8 QKV V weight buffer size");
  if (q_uses_int4 != k_uses_int4 || q_uses_int4 != v_uses_int4) {
    throw std::runtime_error("CUDA INT8 QKV device-scale matvec requires matching weight formats");
  }
  const auto q_weight_bytes =
      q_uses_int4 ? bytes_for_i4_rowwise(q_rows, cols, "CUDA INT4 QKV Q weight bytes")
                  : bytes_for_i8_count(q_element_count, "CUDA INT8 QKV Q weight bytes");
  const auto kv_weight_bytes =
      q_uses_int4 ? bytes_for_i4_rowwise(kv_rows, cols, "CUDA INT4 QKV KV weight bytes")
                  : bytes_for_i8_count(kv_element_count, "CUDA INT8 QKV KV weight bytes");
  const auto q_scale_bytes = bytes_for_f32_count(checked_to_size(q_rows, "CUDA INT8 QKV Q rows"),
                                                 "CUDA INT8 QKV Q row scales");
  const auto kv_scale_bytes = bytes_for_f32_count(checked_to_size(kv_rows, "CUDA INT8 QKV KV rows"),
                                                  "CUDA INT8 QKV KV row scales");
  const auto input_bytes = bytes_for_i8_count(cols, "CUDA INT8 QKV input bytes");
  const auto q_output_bytes = bytes_for_f32_count(
      checked_to_size(q_rows, "CUDA INT8 QKV Q output rows"), "CUDA INT8 QKV Q output");
  const auto kv_output_bytes = bytes_for_f32_count(
      checked_to_size(kv_rows, "CUDA INT8 QKV KV output rows"), "CUDA INT8 QKV KV output");
  const auto required_scale_bytes =
      q_uses_int4 ? kDeviceInputScaleAndSumBytes : kDeviceInputScaleBytes;
  if (q_weight_values.size_bytes() < q_weight_bytes ||
      k_weight_values.size_bytes() < kv_weight_bytes ||
      v_weight_values.size_bytes() < kv_weight_bytes || q_row_scales.size_bytes() < q_scale_bytes ||
      k_row_scales.size_bytes() < kv_scale_bytes || v_row_scales.size_bytes() < kv_scale_bytes ||
      input_values.size_bytes() < input_bytes ||
      input_scale_device.size_bytes() < required_scale_bytes ||
      q_output.size_bytes() < q_output_bytes || k_output.size_bytes() < kv_output_bytes ||
      v_output.size_bytes() < kv_output_bytes) {
    throw std::runtime_error("CUDA INT8 QKV device-scale matvec workspace is too small");
  }

  CudaInt8RowwiseQkvMatvecIntoResult result;
  result.device_index = device_index;
  result.q_rows = q_rows;
  result.kv_rows = kv_rows;
  result.cols = cols;
  result.q_element_count = q_element_count;
  result.kv_element_count = kv_element_count;
  result.q_output_count = checked_to_size(q_rows, "CUDA INT8 QKV Q output count");
  result.kv_output_count = checked_to_size(kv_rows, "CUDA INT8 QKV KV output count");
  result.input_scale_device_resident = true;

  DeviceGuard guard(device_index);
  result.kernel_elapsed_ms =
      q_uses_int4
          ? launch_int4_rowwise_matvec_kernel(
                q_weight_values.data(), q_row_scales.data(), cols, input_values.data(), 0.0F,
                input_scale_device.data(),
                static_cast<const std::uint8_t*>(input_scale_device.data()) +
                    kDeviceInputScaleBytes,
                q_output.data(), checked_to_size(q_rows, "CUDA INT4 QKV Q output count")) +
                launch_int4_rowwise_matvec_kernel(
                    k_weight_values.data(), k_row_scales.data(), cols, input_values.data(), 0.0F,
                    input_scale_device.data(),
                    static_cast<const std::uint8_t*>(input_scale_device.data()) +
                        kDeviceInputScaleBytes,
                    k_output.data(), checked_to_size(kv_rows, "CUDA INT4 QKV K output count")) +
                launch_int4_rowwise_matvec_kernel(
                    v_weight_values.data(), v_row_scales.data(), cols, input_values.data(), 0.0F,
                    input_scale_device.data(),
                    static_cast<const std::uint8_t*>(input_scale_device.data()) +
                        kDeviceInputScaleBytes,
                    v_output.data(), checked_to_size(kv_rows, "CUDA INT4 QKV V output count"))
          : launch_int8_rowwise_qkv_matvec_device_scale_kernel(
                q_weight_values.data(), q_row_scales.data(), q_rows, k_weight_values.data(),
                k_row_scales.data(), v_weight_values.data(), v_row_scales.data(), kv_rows, cols,
                input_values.data(), input_scale_device.data(), q_output.data(), k_output.data(),
                v_output.data());
  return result;
}

}  // namespace cubulate::cuda
