#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cubulate::gguf {

enum class QuantOperation {
  Dequantize,
  Quantize,
};

struct GgmlTypeLayout {
  std::uint32_t ggml_type{};
  std::string name;
  std::uint64_t block_size{};
  std::uint64_t type_size{};
  bool quantized{};
  bool dequantize_supported{};
  bool quantize_supported{};
};

struct QuantContractRequest {
  std::string tensor_name;
  std::uint32_t ggml_type{};
  std::uint64_t element_count{};
  std::uint64_t encoded_span_bytes{};
  QuantOperation operation{QuantOperation::Dequantize};
};

struct QuantContractResult {
  bool ok{};
  bool supported_type{};
  bool supported_operation{};
  std::optional<GgmlTypeLayout> layout;
  std::uint64_t block_count{};
  std::uint64_t required_encoded_bytes{};
  std::uint64_t produced_elements{};
  std::uint64_t produced_bytes{};
  std::uint64_t tail_elements{};
  std::string error;
};

struct DequantizeResult {
  bool ok{};
  std::uint64_t produced_elements{};
  std::vector<float> values;
  std::string error;
};

std::optional<GgmlTypeLayout> ggml_type_layout(std::uint32_t ggml_type);

std::uint64_t tensor_element_count(const std::vector<std::uint64_t>& dimensions,
                                   const std::string& tensor_name);

std::optional<std::uint64_t> logical_tensor_size(std::uint32_t ggml_type,
                                                 const std::vector<std::uint64_t>& dimensions,
                                                 const std::string& tensor_name);

QuantContractResult validate_quant_contract(const QuantContractRequest& request);

DequantizeResult dequantize_to_f32(std::uint32_t ggml_type, std::span<const std::uint8_t> encoded,
                                   std::uint64_t element_count, std::size_t output_limit);

}  // namespace cubulate::gguf
