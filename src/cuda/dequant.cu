#include "cubulate/cuda/dequant.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include "cubulate/cuda/buffer.hpp"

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
    check(cudaSetDevice(target_device), "cudaSetDevice");
  }

  ~DeviceGuard() {
    (void)cudaSetDevice(previous_device_);
  }

  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;

 private:
  int previous_device_{};
};

std::uint64_t checked_multiply(std::uint64_t left,
                               std::uint64_t right,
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

__device__ std::uint16_t load_le_u16_device(const std::uint8_t* data) {
  return static_cast<std::uint16_t>(data[0]) |
         static_cast<std::uint16_t>(static_cast<std::uint16_t>(data[1]) << 8U);
}

__device__ void get_scale_min_k4_device(unsigned int index,
                                        const std::uint8_t* scales,
                                        std::uint8_t& scale,
                                        std::uint8_t& min) {
  if (index < 4U) {
    scale = scales[index] & 63U;
    min = scales[index + 4U] & 63U;
    return;
  }

  scale = static_cast<std::uint8_t>((scales[index + 4U] & 0x0FU) |
                                    ((scales[index - 4U] >> 6U) << 4U));
  min = static_cast<std::uint8_t>((scales[index + 4U] >> 4U) |
                                  ((scales[index] >> 6U) << 4U));
}

struct CudaDequantLayout {
  const char* name;
  std::uint64_t block_elements;
  std::uint64_t block_bytes;
};

CudaDequantLayout cuda_dequant_layout(std::uint32_t ggml_type) {
  switch (ggml_type) {
    case 12:
      return CudaDequantLayout{"Q4_K", 256, 144};
    case 13:
      return CudaDequantLayout{"Q5_K", 256, 176};
    case 14:
      return CudaDequantLayout{"Q6_K", 256, 210};
    default:
      throw std::runtime_error(
          "CUDA dequantize_to_f32 currently supports only GGML Q4_K, Q5_K, and Q6_K");
  }
}

std::size_t output_bytes_for_count(std::size_t output_count) {
  if (output_count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    throw std::runtime_error("CUDA dequant output byte count overflow");
  }
  return output_count * sizeof(float);
}

__global__ void dequantize_q4_k_kernel(const std::uint8_t* encoded,
                                       float* output,
                                       std::size_t output_count) {
  const auto index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= output_count) {
    return;
  }

  constexpr std::size_t kBlockElements = 256;
  constexpr std::size_t kBlockBytes = 144;

  const auto block_index = index / kBlockElements;
  const auto block_offset = index - block_index * kBlockElements;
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
  const auto quantized = segment == 0 ? static_cast<int>(quant_byte & 0x0FU)
                                      : static_cast<int>(quant_byte >> 4U);

  std::uint8_t scale = 0;
  std::uint8_t min = 0;
  get_scale_min_k4_device(scale_index, scales, scale, min);
  output[index] =
      d * static_cast<float>(scale) * static_cast<float>(quantized) -
      dmin * static_cast<float>(min);
}

__global__ void dequantize_q5_k_kernel(const std::uint8_t* encoded,
                                       float* output,
                                       std::size_t output_count) {
  const auto index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= output_count) {
    return;
  }

  constexpr std::size_t kBlockElements = 256;
  constexpr std::size_t kBlockBytes = 176;

  const auto block_index = index / kBlockElements;
  const auto block_offset = index - block_index * kBlockElements;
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
  const auto low_bits = segment == 0 ? static_cast<int>(quant_byte & 0x0FU)
                                     : static_cast<int>(quant_byte >> 4U);
  const auto high_mask = static_cast<std::uint8_t>(1U << (group * 2 + segment));
  const auto quantized = low_bits + ((qh[lane] & high_mask) != 0 ? 16 : 0);

  std::uint8_t scale = 0;
  std::uint8_t min = 0;
  get_scale_min_k4_device(scale_index, scales, scale, min);
  output[index] =
      d * static_cast<float>(scale) * static_cast<float>(quantized) -
      dmin * static_cast<float>(min);
}

__global__ void dequantize_q6_k_kernel(const std::uint8_t* encoded,
                                       float* output,
                                       std::size_t output_count) {
  const auto index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= output_count) {
    return;
  }

  constexpr std::size_t kBlockElements = 256;
  constexpr std::size_t kBlockBytes = 210;

  const auto block_index = index / kBlockElements;
  const auto block_offset = index - block_index * kBlockElements;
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
      quantized = static_cast<int>((ql_cursor[lane] & 0x0FU) |
                                   (((qh_cursor[lane] >> 0U) & 3U) << 4U)) -
                  32;
      scale_slot = static_cast<int>(scale_slot_base);
      break;
    case 1:
      quantized = static_cast<int>((ql_cursor[lane + 32] & 0x0FU) |
                                   (((qh_cursor[lane] >> 2U) & 3U) << 4U)) -
                  32;
      scale_slot = static_cast<int>(scale_slot_base + 2);
      break;
    case 2:
      quantized = static_cast<int>((ql_cursor[lane] >> 4U) |
                                   (((qh_cursor[lane] >> 4U) & 3U) << 4U)) -
                  32;
      scale_slot = static_cast<int>(scale_slot_base + 4);
      break;
    default:
      quantized = static_cast<int>((ql_cursor[lane + 32] >> 4U) |
                                   (((qh_cursor[lane] >> 6U) & 3U) << 4U)) -
                  32;
      scale_slot = static_cast<int>(scale_slot_base + 6);
      break;
  }

  output[index] = d * static_cast<float>(scale_cursor[scale_slot]) * static_cast<float>(quantized);
}

double launch_dequant_kernel(std::uint32_t ggml_type,
                             const void* encoded_device_ptr,
                             void* output_device_ptr,
                             std::size_t output_count) {
  if (encoded_device_ptr == nullptr) {
    throw std::runtime_error("CUDA dequant encoded device pointer cannot be null");
  }
  if (output_device_ptr == nullptr) {
    throw std::runtime_error("CUDA dequant output device pointer cannot be null");
  }
  if (output_count == 0) {
    return 0.0;
  }

  cudaEvent_t start_event{};
  cudaEvent_t stop_event{};
  check(cudaEventCreate(&start_event), "cudaEventCreate CUDA dequant start");
  check(cudaEventCreate(&stop_event), "cudaEventCreate CUDA dequant stop");

  constexpr int kBlockSize = 256;
  if (output_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) *
                         static_cast<std::size_t>(kBlockSize)) {
    throw std::runtime_error("CUDA dequant output is too large for one kernel launch");
  }
  const auto grid_size = static_cast<int>((output_count + kBlockSize - 1) / kBlockSize);
  const auto* input = static_cast<const std::uint8_t*>(encoded_device_ptr);
  auto* output = static_cast<float*>(output_device_ptr);

  check(cudaEventRecord(start_event), "cudaEventRecord CUDA dequant start");
  switch (ggml_type) {
    case 12:
      dequantize_q4_k_kernel<<<grid_size, kBlockSize>>>(input, output, output_count);
      check(cudaGetLastError(), "dequantize_q4_k_kernel launch");
      break;
    case 13:
      dequantize_q5_k_kernel<<<grid_size, kBlockSize>>>(input, output, output_count);
      check(cudaGetLastError(), "dequantize_q5_k_kernel launch");
      break;
    case 14:
      dequantize_q6_k_kernel<<<grid_size, kBlockSize>>>(input, output, output_count);
      check(cudaGetLastError(), "dequantize_q6_k_kernel launch");
      break;
    default:
      throw std::runtime_error("unsupported CUDA dequant type after layout validation");
  }
  check(cudaEventRecord(stop_event), "cudaEventRecord CUDA dequant stop");
  check(cudaEventSynchronize(stop_event), "cudaEventSynchronize CUDA dequant stop");

  float kernel_ms = 0.0F;
  check(cudaEventElapsedTime(&kernel_ms, start_event, stop_event), "cudaEventElapsedTime");
  (void)cudaEventDestroy(start_event);
  (void)cudaEventDestroy(stop_event);
  return static_cast<double>(kernel_ms);
}

}  // namespace

CudaDeviceDequantizeResult dequantize_to_f32_device(const DeviceBuffer& encoded,
                                                    std::uint32_t ggml_type,
                                                    std::uint64_t element_count,
                                                    std::size_t output_limit) {
  if (element_count == 0) {
    throw std::runtime_error("CUDA dequantize_to_f32_device element count must be greater than zero");
  }
  if (encoded.device_index() < 0) {
    throw std::runtime_error("CUDA dequantize_to_f32_device encoded buffer has no device");
  }

  const auto layout = cuda_dequant_layout(ggml_type);
  const auto block_count = ceil_div(element_count, layout.block_elements);
  const auto required_bytes_u64 = checked_multiply(
      block_count, layout.block_bytes, std::string(layout.name) + " CUDA dequant encoded bytes");
  const auto required_bytes =
      checked_to_size(required_bytes_u64, std::string(layout.name) + " CUDA dequant input");
  if (encoded.size_bytes() < required_bytes) {
    throw std::runtime_error(
        "CUDA dequantize_to_f32_device encoded buffer is smaller than required bytes");
  }

  const auto output_count_u64 =
      std::min<std::uint64_t>(element_count, static_cast<std::uint64_t>(output_limit));
  const auto output_count =
      checked_to_size(output_count_u64, std::string(layout.name) + " CUDA dequant output");

  CudaDeviceDequantizeResult result;
  result.device_index = encoded.device_index();
  result.ggml_type = ggml_type;
  result.element_count = element_count;
  result.output_count = output_count;
  result.encoded_bytes = required_bytes;
  result.output_bytes = output_bytes_for_count(output_count);
  if (output_count == 0) {
    return result;
  }

  DeviceGuard guard(result.device_index);
  result.output = std::make_unique<DeviceBuffer>(result.output_bytes, result.device_index);
  result.kernel_elapsed_ms =
      launch_dequant_kernel(ggml_type, encoded.data(), result.output->data(), output_count);
  return result;
}

CudaDequantizeResult dequantize_to_f32(int device_index,
                                       std::uint32_t ggml_type,
                                       const void* encoded,
                                       std::size_t encoded_bytes,
                                       std::uint64_t element_count,
                                       std::size_t output_limit) {
  if (element_count == 0) {
    throw std::runtime_error("CUDA dequantize_to_f32 element count must be greater than zero");
  }
  if (encoded == nullptr) {
    throw std::runtime_error("CUDA dequantize_to_f32 encoded pointer cannot be null");
  }

  const auto layout = cuda_dequant_layout(ggml_type);
  const auto block_count = ceil_div(element_count, layout.block_elements);
  const auto required_bytes_u64 = checked_multiply(
      block_count, layout.block_bytes, std::string(layout.name) + " CUDA dequant encoded bytes");
  const auto required_bytes =
      checked_to_size(required_bytes_u64, std::string(layout.name) + " CUDA dequant input");
  if (encoded_bytes < required_bytes) {
    throw std::runtime_error("CUDA dequantize_to_f32 encoded span is smaller than required bytes");
  }

  const auto output_count_u64 =
      std::min<std::uint64_t>(element_count, static_cast<std::uint64_t>(output_limit));
  const auto output_count =
      checked_to_size(output_count_u64, std::string(layout.name) + " CUDA dequant output");

  CudaDequantizeResult result;
  result.device_index = device_index;
  result.ggml_type = ggml_type;
  result.element_count = element_count;
  result.output_count = output_count;
  result.encoded_bytes = required_bytes;
  if (output_count == 0) {
    return result;
  }

  DeviceGuard guard(device_index);
  DeviceBuffer input(required_bytes, device_index);
  input.copy_from_host(encoded, required_bytes);
  const auto device_result = dequantize_to_f32_device(input, ggml_type, element_count, output_limit);
  result.kernel_elapsed_ms = device_result.kernel_elapsed_ms;
  result.values.resize(device_result.output_count);
  device_result.output->copy_to_host(result.values.data(), device_result.output_bytes);
  return result;
}

}  // namespace cubulate::cuda
