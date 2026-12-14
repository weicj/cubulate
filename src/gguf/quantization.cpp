#include "cubulate/gguf/quantization.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace cubulate::gguf {
namespace {

std::uint64_t checked_multiply(std::uint64_t left, std::uint64_t right,
                               const std::string& context) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::runtime_error("integer overflow while calculating " + context);
  }
  return left * right;
}

std::uint64_t ceil_div(std::uint64_t value, std::uint64_t divisor) {
  if (divisor == 0) {
    throw std::runtime_error("division by zero in quantization contract");
  }
  return (value + divisor - 1) / divisor;
}

std::uint16_t load_le_u16(const std::uint8_t* data) {
  return static_cast<std::uint16_t>(data[0]) |
         static_cast<std::uint16_t>(static_cast<std::uint16_t>(data[1]) << 8);
}

std::uint32_t load_le_u32(const std::uint8_t* data) {
  return static_cast<std::uint32_t>(data[0]) | (static_cast<std::uint32_t>(data[1]) << 8) |
         (static_cast<std::uint32_t>(data[2]) << 16) | (static_cast<std::uint32_t>(data[3]) << 24);
}

std::uint64_t load_le_u64(const std::uint8_t* data) {
  return static_cast<std::uint64_t>(load_le_u32(data)) |
         (static_cast<std::uint64_t>(load_le_u32(data + 4)) << 32);
}

float load_le_f32(const std::uint8_t* data) {
  const auto raw = load_le_u32(data);
  float value = 0.0F;
  std::memcpy(&value, &raw, sizeof(value));
  return value;
}

double load_le_f64(const std::uint8_t* data) {
  const auto raw = load_le_u64(data);
  double value = 0.0;
  std::memcpy(&value, &raw, sizeof(value));
  return value;
}

float fp16_to_f32(std::uint16_t half) {
  const std::uint32_t sign = (static_cast<std::uint32_t>(half & 0x8000U)) << 16;
  std::uint32_t exponent = (half >> 10U) & 0x1FU;
  std::uint32_t mantissa = half & 0x03FFU;

  std::uint32_t raw = 0;
  if (exponent == 0) {
    if (mantissa == 0) {
      raw = sign;
    } else {
      exponent = 1;
      while ((mantissa & 0x0400U) == 0) {
        mantissa <<= 1U;
        --exponent;
      }
      mantissa &= 0x03FFU;
      const auto single_exponent = exponent + (127U - 15U);
      raw = sign | (single_exponent << 23U) | (mantissa << 13U);
    }
  } else if (exponent == 0x1FU) {
    raw = sign | 0x7F800000U | (mantissa << 13U);
  } else {
    const auto single_exponent = exponent + (127U - 15U);
    raw = sign | (single_exponent << 23U) | (mantissa << 13U);
  }

  float value = 0.0F;
  std::memcpy(&value, &raw, sizeof(value));
  return value;
}

float bf16_to_f32(std::uint16_t bf16) {
  const std::uint32_t raw = static_cast<std::uint32_t>(bf16) << 16U;
  float value = 0.0F;
  std::memcpy(&value, &raw, sizeof(value));
  return value;
}

template <typename T>
void append_scalar_values(std::span<const std::uint8_t> encoded, std::uint64_t element_count,
                          std::size_t output_limit, std::vector<float>& output, T reader) {
  const auto count = std::min<std::uint64_t>(element_count, output_limit);
  output.reserve(static_cast<std::size_t>(count));
  for (std::uint64_t i = 0; i < count; ++i) {
    output.push_back(reader(encoded.data() + i * sizeof(T)));
  }
}

void dequantize_q4_0(std::span<const std::uint8_t> encoded, std::uint64_t element_count,
                     std::size_t output_limit, std::vector<float>& output) {
  constexpr std::uint64_t kBlock = 32;
  constexpr std::uint64_t kBytes = 18;
  const auto blocks = ceil_div(element_count, kBlock);
  output.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(element_count, output_limit)));
  for (std::uint64_t block = 0; block < blocks && output.size() < output_limit; ++block) {
    const auto* base = encoded.data() + block * kBytes;
    const float d = fp16_to_f32(load_le_u16(base));
    const auto* qs = base + 2;
    float values[kBlock]{};
    for (std::uint64_t j = 0; j < kBlock / 2; ++j) {
      values[j] = static_cast<float>(static_cast<int>(qs[j] & 0x0FU) - 8) * d;
      values[j + kBlock / 2] = static_cast<float>(static_cast<int>(qs[j] >> 4U) - 8) * d;
    }
    const auto block_elements = std::min<std::uint64_t>(kBlock, element_count - block * kBlock);
    for (std::uint64_t j = 0; j < block_elements && output.size() < output_limit; ++j) {
      output.push_back(values[j]);
    }
  }
}

void dequantize_q4_1(std::span<const std::uint8_t> encoded, std::uint64_t element_count,
                     std::size_t output_limit, std::vector<float>& output) {
  constexpr std::uint64_t kBlock = 32;
  constexpr std::uint64_t kBytes = 20;
  const auto blocks = ceil_div(element_count, kBlock);
  output.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(element_count, output_limit)));
  for (std::uint64_t block = 0; block < blocks && output.size() < output_limit; ++block) {
    const auto* base = encoded.data() + block * kBytes;
    const float d = fp16_to_f32(load_le_u16(base));
    const float m = fp16_to_f32(load_le_u16(base + 2));
    const auto* qs = base + 4;
    float values[kBlock]{};
    for (std::uint64_t j = 0; j < kBlock / 2; ++j) {
      values[j] = static_cast<float>(qs[j] & 0x0FU) * d + m;
      values[j + kBlock / 2] = static_cast<float>(qs[j] >> 4U) * d + m;
    }
    const auto block_elements = std::min<std::uint64_t>(kBlock, element_count - block * kBlock);
    for (std::uint64_t j = 0; j < block_elements && output.size() < output_limit; ++j) {
      output.push_back(values[j]);
    }
  }
}

void dequantize_q5(std::span<const std::uint8_t> encoded, std::uint64_t element_count,
                   std::size_t output_limit, std::vector<float>& output, bool has_min) {
  constexpr std::uint64_t kBlock = 32;
  const std::uint64_t block_bytes = has_min ? 24 : 22;
  const auto blocks = ceil_div(element_count, kBlock);
  output.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(element_count, output_limit)));
  for (std::uint64_t block = 0; block < blocks && output.size() < output_limit; ++block) {
    const auto* base = encoded.data() + block * block_bytes;
    const float d = fp16_to_f32(load_le_u16(base));
    const float m = has_min ? fp16_to_f32(load_le_u16(base + 2)) : 0.0F;
    const auto* qh_data = base + (has_min ? 4 : 2);
    const auto qh = load_le_u32(qh_data);
    const auto* qs = qh_data + 4;
    float values[kBlock]{};
    for (std::uint64_t j = 0; j < kBlock / 2; ++j) {
      const auto high0 = static_cast<std::uint8_t>(((qh >> j) << 4U) & 0x10U);
      const auto high1 = static_cast<std::uint8_t>((qh >> (j + 12U)) & 0x10U);
      const auto x0 = static_cast<int>((qs[j] & 0x0FU) | high0) - (has_min ? 0 : 16);
      const auto x1 = static_cast<int>((qs[j] >> 4U) | high1) - (has_min ? 0 : 16);
      values[j] = static_cast<float>(x0) * d + m;
      values[j + kBlock / 2] = static_cast<float>(x1) * d + m;
    }
    const auto block_elements = std::min<std::uint64_t>(kBlock, element_count - block * kBlock);
    for (std::uint64_t j = 0; j < block_elements && output.size() < output_limit; ++j) {
      output.push_back(values[j]);
    }
  }
}

void dequantize_q8(std::span<const std::uint8_t> encoded, std::uint64_t element_count,
                   std::size_t output_limit, std::vector<float>& output, bool has_sum) {
  constexpr std::uint64_t kBlock = 32;
  const std::uint64_t block_bytes = has_sum ? 36 : 34;
  const auto blocks = ceil_div(element_count, kBlock);
  output.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(element_count, output_limit)));
  for (std::uint64_t block = 0; block < blocks && output.size() < output_limit; ++block) {
    const auto* base = encoded.data() + block * block_bytes;
    const float d = fp16_to_f32(load_le_u16(base));
    const auto* qs = base + (has_sum ? 4 : 2);
    const auto block_elements = std::min<std::uint64_t>(kBlock, element_count - block * kBlock);
    for (std::uint64_t j = 0; j < block_elements && output.size() < output_limit; ++j) {
      output.push_back(static_cast<float>(static_cast<std::int8_t>(qs[j])) * d);
    }
  }
}

void get_scale_min_k4(std::size_t index, const std::uint8_t* scales, std::uint8_t& scale,
                      std::uint8_t& min) {
  if (index < 4) {
    scale = scales[index] & 63U;
    min = scales[index + 4] & 63U;
    return;
  }

  scale =
      static_cast<std::uint8_t>((scales[index + 4] & 0x0FU) | ((scales[index - 4] >> 6U) << 4U));
  min = static_cast<std::uint8_t>((scales[index + 4] >> 4U) | ((scales[index] >> 6U) << 4U));
}

void append_block_values(const float* values, std::uint64_t block_elements,
                         std::size_t output_limit, std::vector<float>& output) {
  for (std::uint64_t i = 0; i < block_elements && output.size() < output_limit; ++i) {
    output.push_back(values[i]);
  }
}

void dequantize_q4_k(std::span<const std::uint8_t> encoded, std::uint64_t element_count,
                     std::size_t output_limit, std::vector<float>& output) {
  constexpr std::uint64_t kBlock = 256;
  constexpr std::uint64_t kBytes = 144;
  const auto blocks = ceil_div(element_count, kBlock);
  output.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(element_count, output_limit)));
  for (std::uint64_t block = 0; block < blocks && output.size() < output_limit; ++block) {
    const auto* base = encoded.data() + block * kBytes;
    const float d = fp16_to_f32(load_le_u16(base));
    const float dmin = fp16_to_f32(load_le_u16(base + 2));
    const auto* scales = base + 4;
    const auto* qs = base + 16;
    float values[kBlock]{};

    std::size_t scale_index = 0;
    const std::uint8_t* q = qs;
    for (std::size_t j = 0; j < kBlock; j += 64) {
      std::uint8_t scale = 0;
      std::uint8_t min = 0;
      get_scale_min_k4(scale_index + 0, scales, scale, min);
      const float d1 = d * static_cast<float>(scale);
      const float m1 = dmin * static_cast<float>(min);
      get_scale_min_k4(scale_index + 1, scales, scale, min);
      const float d2 = d * static_cast<float>(scale);
      const float m2 = dmin * static_cast<float>(min);
      for (std::size_t l = 0; l < 32; ++l) {
        values[j + l] = d1 * static_cast<float>(q[l] & 0x0FU) - m1;
      }
      for (std::size_t l = 0; l < 32; ++l) {
        values[j + 32 + l] = d2 * static_cast<float>(q[l] >> 4U) - m2;
      }
      q += 32;
      scale_index += 2;
    }

    const auto block_elements = std::min<std::uint64_t>(kBlock, element_count - block * kBlock);
    append_block_values(values, block_elements, output_limit, output);
  }
}

void dequantize_q5_k(std::span<const std::uint8_t> encoded, std::uint64_t element_count,
                     std::size_t output_limit, std::vector<float>& output) {
  constexpr std::uint64_t kBlock = 256;
  constexpr std::uint64_t kBytes = 176;
  const auto blocks = ceil_div(element_count, kBlock);
  output.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(element_count, output_limit)));
  for (std::uint64_t block = 0; block < blocks && output.size() < output_limit; ++block) {
    const auto* base = encoded.data() + block * kBytes;
    const float d = fp16_to_f32(load_le_u16(base));
    const float dmin = fp16_to_f32(load_le_u16(base + 2));
    const auto* scales = base + 4;
    const auto* qh = base + 16;
    const auto* qs = base + 48;
    float values[kBlock]{};

    std::size_t scale_index = 0;
    std::uint8_t high_low = 1;
    std::uint8_t high_high = 2;
    const std::uint8_t* q = qs;
    for (std::size_t j = 0; j < kBlock; j += 64) {
      std::uint8_t scale = 0;
      std::uint8_t min = 0;
      get_scale_min_k4(scale_index + 0, scales, scale, min);
      const float d1 = d * static_cast<float>(scale);
      const float m1 = dmin * static_cast<float>(min);
      get_scale_min_k4(scale_index + 1, scales, scale, min);
      const float d2 = d * static_cast<float>(scale);
      const float m2 = dmin * static_cast<float>(min);
      for (std::size_t l = 0; l < 32; ++l) {
        const auto value = static_cast<int>(q[l] & 0x0FU) + ((qh[l] & high_low) != 0 ? 16 : 0);
        values[j + l] = d1 * static_cast<float>(value) - m1;
      }
      for (std::size_t l = 0; l < 32; ++l) {
        const auto value = static_cast<int>(q[l] >> 4U) + ((qh[l] & high_high) != 0 ? 16 : 0);
        values[j + 32 + l] = d2 * static_cast<float>(value) - m2;
      }
      q += 32;
      scale_index += 2;
      high_low = static_cast<std::uint8_t>(high_low << 2U);
      high_high = static_cast<std::uint8_t>(high_high << 2U);
    }

    const auto block_elements = std::min<std::uint64_t>(kBlock, element_count - block * kBlock);
    append_block_values(values, block_elements, output_limit, output);
  }
}

void dequantize_q6_k(std::span<const std::uint8_t> encoded, std::uint64_t element_count,
                     std::size_t output_limit, std::vector<float>& output) {
  constexpr std::uint64_t kBlock = 256;
  constexpr std::uint64_t kBytes = 210;
  const auto blocks = ceil_div(element_count, kBlock);
  output.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(element_count, output_limit)));
  for (std::uint64_t block = 0; block < blocks && output.size() < output_limit; ++block) {
    const auto* base = encoded.data() + block * kBytes;
    const auto* ql = base;
    const auto* qh = base + 128;
    const auto* scales = reinterpret_cast<const std::int8_t*>(base + 192);
    const float d = fp16_to_f32(load_le_u16(base + 208));
    float values[kBlock]{};

    const std::uint8_t* ql_cursor = ql;
    const std::uint8_t* qh_cursor = qh;
    const std::int8_t* scale_cursor = scales;
    for (std::size_t j = 0; j < kBlock; j += 128) {
      for (std::size_t l = 0; l < 32; ++l) {
        const std::size_t scale_slot = l / 16;
        const auto q1 =
            static_cast<int>((ql_cursor[l] & 0x0FU) | (((qh_cursor[l] >> 0U) & 3U) << 4U)) - 32;
        const auto q2 =
            static_cast<int>((ql_cursor[l + 32] & 0x0FU) | (((qh_cursor[l] >> 2U) & 3U) << 4U)) -
            32;
        const auto q3 =
            static_cast<int>((ql_cursor[l] >> 4U) | (((qh_cursor[l] >> 4U) & 3U) << 4U)) - 32;
        const auto q4 =
            static_cast<int>((ql_cursor[l + 32] >> 4U) | (((qh_cursor[l] >> 6U) & 3U) << 4U)) - 32;
        values[j + l] =
            d * static_cast<float>(scale_cursor[scale_slot + 0]) * static_cast<float>(q1);
        values[j + 32 + l] =
            d * static_cast<float>(scale_cursor[scale_slot + 2]) * static_cast<float>(q2);
        values[j + 64 + l] =
            d * static_cast<float>(scale_cursor[scale_slot + 4]) * static_cast<float>(q3);
        values[j + 96 + l] =
            d * static_cast<float>(scale_cursor[scale_slot + 6]) * static_cast<float>(q4);
      }
      ql_cursor += 64;
      qh_cursor += 32;
      scale_cursor += 8;
    }

    const auto block_elements = std::min<std::uint64_t>(kBlock, element_count - block * kBlock);
    append_block_values(values, block_elements, output_limit, output);
  }
}

}  // namespace

std::optional<GgmlTypeLayout> ggml_type_layout(std::uint32_t ggml_type) {
  switch (ggml_type) {
    case 0:
      return GgmlTypeLayout{ggml_type, "F32", 1, 4, false, true, false};
    case 1:
      return GgmlTypeLayout{ggml_type, "F16", 1, 2, false, true, false};
    case 2:
      return GgmlTypeLayout{ggml_type, "Q4_0", 32, 18, true, true, false};
    case 3:
      return GgmlTypeLayout{ggml_type, "Q4_1", 32, 20, true, true, false};
    case 6:
      return GgmlTypeLayout{ggml_type, "Q5_0", 32, 22, true, true, false};
    case 7:
      return GgmlTypeLayout{ggml_type, "Q5_1", 32, 24, true, true, false};
    case 8:
      return GgmlTypeLayout{ggml_type, "Q8_0", 32, 34, true, true, false};
    case 9:
      return GgmlTypeLayout{ggml_type, "Q8_1", 32, 36, true, true, false};
    case 10:
      return GgmlTypeLayout{ggml_type, "Q2_K", 256, 84, true, false, false};
    case 11:
      return GgmlTypeLayout{ggml_type, "Q3_K", 256, 110, true, false, false};
    case 12:
      return GgmlTypeLayout{ggml_type, "Q4_K", 256, 144, true, true, false};
    case 13:
      return GgmlTypeLayout{ggml_type, "Q5_K", 256, 176, true, true, false};
    case 14:
      return GgmlTypeLayout{ggml_type, "Q6_K", 256, 210, true, true, false};
    case 15:
      return GgmlTypeLayout{ggml_type, "Q8_K", 256, 292, true, false, false};
    case 24:
      return GgmlTypeLayout{ggml_type, "I8", 1, 1, false, true, false};
    case 25:
      return GgmlTypeLayout{ggml_type, "I16", 1, 2, false, true, false};
    case 26:
      return GgmlTypeLayout{ggml_type, "I32", 1, 4, false, true, false};
    case 27:
      return GgmlTypeLayout{ggml_type, "I64", 1, 8, false, true, false};
    case 28:
      return GgmlTypeLayout{ggml_type, "F64", 1, 8, false, true, false};
    case 30:
      return GgmlTypeLayout{ggml_type, "BF16", 1, 2, false, true, false};
    default:
      return std::nullopt;
  }
}

std::uint64_t tensor_element_count(const std::vector<std::uint64_t>& dimensions,
                                   const std::string& tensor_name) {
  if (dimensions.empty()) {
    return 1;
  }

  std::uint64_t count = 1;
  for (const auto dimension : dimensions) {
    if (dimension == 0) {
      throw std::runtime_error("GGUF tensor has zero dimension: " + tensor_name);
    }
    count = checked_multiply(count, dimension, "tensor element count for " + tensor_name);
  }
  return count;
}

std::optional<std::uint64_t> logical_tensor_size(std::uint32_t ggml_type,
                                                 const std::vector<std::uint64_t>& dimensions,
                                                 const std::string& tensor_name) {
  const auto layout = ggml_type_layout(ggml_type);
  if (!layout.has_value()) {
    return std::nullopt;
  }
  const auto elements = tensor_element_count(dimensions, tensor_name);
  const auto blocks = ceil_div(elements, layout->block_size);
  return checked_multiply(blocks, layout->type_size, "logical tensor size for " + tensor_name);
}

QuantContractResult validate_quant_contract(const QuantContractRequest& request) {
  QuantContractResult result;
  result.layout = ggml_type_layout(request.ggml_type);
  result.supported_type = result.layout.has_value();
  if (!result.layout.has_value()) {
    result.error = "unsupported GGML type for quantization contract";
    return result;
  }

  const auto& layout = *result.layout;
  result.block_count = ceil_div(request.element_count, layout.block_size);
  result.required_encoded_bytes = checked_multiply(
      result.block_count, layout.type_size, "required encoded bytes for " + request.tensor_name);
  result.produced_elements = request.element_count;
  result.produced_bytes = checked_multiply(request.element_count, sizeof(float),
                                           "produced decoded bytes for " + request.tensor_name);
  result.tail_elements = request.element_count % layout.block_size;

  switch (request.operation) {
    case QuantOperation::Dequantize:
      result.supported_operation = layout.dequantize_supported;
      break;
    case QuantOperation::Quantize:
      result.supported_operation = layout.quantize_supported;
      break;
  }

  if (request.encoded_span_bytes < result.required_encoded_bytes) {
    result.error = "encoded span is smaller than required bytes for quantization contract";
    return result;
  }
  if (!result.supported_operation) {
    result.error = "operation is not implemented for this GGML type";
    return result;
  }

  result.ok = true;
  return result;
}

DequantizeResult dequantize_to_f32(std::uint32_t ggml_type, std::span<const std::uint8_t> encoded,
                                   std::uint64_t element_count, std::size_t output_limit) {
  DequantizeResult result;
  const auto contract = validate_quant_contract(
      QuantContractRequest{"dequantize", ggml_type, element_count, encoded.size()});
  if (!contract.ok) {
    result.error = contract.error;
    return result;
  }
  if (output_limit == 0) {
    result.ok = true;
    return result;
  }

  const auto limit = static_cast<std::size_t>(
      std::min<std::uint64_t>(element_count, static_cast<std::uint64_t>(output_limit)));

  switch (ggml_type) {
    case 0:
      result.values.reserve(limit);
      for (std::size_t i = 0; i < limit; ++i) {
        result.values.push_back(load_le_f32(encoded.data() + i * 4));
      }
      break;
    case 1:
      result.values.reserve(limit);
      for (std::size_t i = 0; i < limit; ++i) {
        result.values.push_back(fp16_to_f32(load_le_u16(encoded.data() + i * 2)));
      }
      break;
    case 2:
      dequantize_q4_0(encoded, element_count, limit, result.values);
      break;
    case 3:
      dequantize_q4_1(encoded, element_count, limit, result.values);
      break;
    case 6:
      dequantize_q5(encoded, element_count, limit, result.values, false);
      break;
    case 7:
      dequantize_q5(encoded, element_count, limit, result.values, true);
      break;
    case 8:
      dequantize_q8(encoded, element_count, limit, result.values, false);
      break;
    case 9:
      dequantize_q8(encoded, element_count, limit, result.values, true);
      break;
    case 12:
      dequantize_q4_k(encoded, element_count, limit, result.values);
      break;
    case 13:
      dequantize_q5_k(encoded, element_count, limit, result.values);
      break;
    case 14:
      dequantize_q6_k(encoded, element_count, limit, result.values);
      break;
    case 24:
      result.values.reserve(limit);
      for (std::size_t i = 0; i < limit; ++i) {
        result.values.push_back(static_cast<float>(static_cast<std::int8_t>(encoded[i])));
      }
      break;
    case 25:
      result.values.reserve(limit);
      for (std::size_t i = 0; i < limit; ++i) {
        result.values.push_back(
            static_cast<float>(static_cast<std::int16_t>(load_le_u16(encoded.data() + i * 2))));
      }
      break;
    case 26:
      result.values.reserve(limit);
      for (std::size_t i = 0; i < limit; ++i) {
        result.values.push_back(
            static_cast<float>(static_cast<std::int32_t>(load_le_u32(encoded.data() + i * 4))));
      }
      break;
    case 27:
      result.values.reserve(limit);
      for (std::size_t i = 0; i < limit; ++i) {
        result.values.push_back(
            static_cast<float>(static_cast<std::int64_t>(load_le_u64(encoded.data() + i * 8))));
      }
      break;
    case 28:
      result.values.reserve(limit);
      for (std::size_t i = 0; i < limit; ++i) {
        result.values.push_back(static_cast<float>(load_le_f64(encoded.data() + i * 8)));
      }
      break;
    case 30:
      result.values.reserve(limit);
      for (std::size_t i = 0; i < limit; ++i) {
        result.values.push_back(bf16_to_f32(load_le_u16(encoded.data() + i * 2)));
      }
      break;
    default:
      result.error = "dequantization is not implemented for this GGML type";
      return result;
  }

  result.ok = true;
  result.produced_elements = result.values.size();
  return result;
}

}  // namespace cubulate::gguf
