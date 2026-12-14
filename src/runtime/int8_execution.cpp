#include "cubulate/runtime/int8_execution.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace cubulate::runtime {
namespace {

std::size_t checked_size_from_u64(std::uint64_t value, const std::string& context) {
  if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error(context + " is too large for this platform");
  }
  return static_cast<std::size_t>(value);
}

float max_abs_value(std::span<const float> values) {
  float max_abs = 0.0F;
  for (const auto value : values) {
    max_abs = std::max(max_abs, std::fabs(value));
  }
  return max_abs;
}

std::int8_t quantize_symmetric_to_i8(float value, float scale) {
  if (!std::isfinite(value)) {
    throw std::runtime_error("INT8 quantization input must be finite");
  }
  if (!std::isfinite(scale) || scale <= 0.0F) {
    throw std::runtime_error("INT8 quantization scale must be finite and positive");
  }
  const auto quantized = std::lround(value / scale);
  const auto clamped = std::clamp<long>(quantized, -127L, 127L);
  return static_cast<std::int8_t>(clamped);
}

std::int8_t quantize_symmetric_to_i4(float value, float scale) {
  if (!std::isfinite(value)) {
    throw std::runtime_error("INT4 quantization input must be finite");
  }
  if (!std::isfinite(scale) || scale <= 0.0F) {
    throw std::runtime_error("INT4 quantization scale must be finite and positive");
  }
  const auto quantized = std::lround(value / scale);
  const auto clamped = std::clamp<long>(quantized, -7L, 7L);
  return static_cast<std::int8_t>(clamped);
}

std::uint8_t pack_int4_pair(std::int8_t low, std::int8_t high) {
  return static_cast<std::uint8_t>(static_cast<std::uint8_t>(low) & 0x0FU) |
         static_cast<std::uint8_t>((static_cast<std::uint8_t>(high) & 0x0FU) << 4U);
}

std::int32_t unpack_signed_int4(std::uint8_t packed, bool high_nibble) {
  const auto nibble =
      static_cast<std::int32_t>(high_nibble ? (packed >> 4U) & 0x0FU : packed & 0x0FU);
  return (nibble ^ 0x8) - 0x8;
}

std::size_t int4_rowwise_packed_cols(std::uint64_t cols) {
  const auto cols_size = checked_size_from_u64(cols, "INT4 rowwise cols");
  return ((cols_size + 3U) / 4U) * 2U;
}

}  // namespace

Int8WeightMatrix repack_weights_to_int8_rowwise(std::span<const float> weights, std::uint64_t rows,
                                                std::uint64_t cols) {
  if (rows == 0 || cols == 0) {
    throw std::runtime_error("INT8 weight repack requires non-zero rows and cols");
  }
  const auto rows_size = checked_size_from_u64(rows, "INT8 weight rows");
  const auto cols_size = checked_size_from_u64(cols, "INT8 weight cols");
  const auto element_count_u64 = rows * cols;
  const auto element_count = checked_size_from_u64(element_count_u64, "INT8 weight element count");
  if (weights.size() != element_count) {
    throw std::runtime_error("INT8 weight repack input size does not match rows*cols");
  }

  Int8WeightMatrix result;
  result.rows = rows;
  result.cols = cols;
  result.values.resize(element_count);
  result.row_scales.resize(rows_size);
  result.max_abs_weight = max_abs_value(weights);

  for (std::size_t row = 0; row < rows_size; ++row) {
    const auto row_offset = row * cols_size;
    const auto row_span = weights.subspan(row_offset, cols_size);
    const auto row_max_abs = max_abs_value(row_span);
    const auto row_scale = row_max_abs == 0.0F ? 1.0F : (row_max_abs / 127.0F);
    result.row_scales[row] = row_scale;
    for (std::size_t col = 0; col < cols_size; ++col) {
      result.values[row_offset + col] = quantize_symmetric_to_i8(row_span[col], row_scale);
    }
  }

  return result;
}

Int8WeightMatrix repack_int8_rowwise_weights_to_int4(const Int8WeightMatrix& weights) {
  if (weights.format != "ExecW8A8RowwiseSymmetric") {
    throw std::runtime_error("INT4 weight repack requires an ExecW8A8RowwiseSymmetric source");
  }
  if (weights.rows == 0 || weights.cols == 0) {
    throw std::runtime_error("INT4 weight repack requires non-zero rows and cols");
  }
  const auto rows_size = checked_size_from_u64(weights.rows, "INT4 weight rows");
  const auto cols_size = checked_size_from_u64(weights.cols, "INT4 weight cols");
  const auto source_count =
      checked_size_from_u64(weights.rows * weights.cols, "INT4 source weight element count");
  if (weights.values.size() != source_count || weights.row_scales.size() != rows_size) {
    throw std::runtime_error("INT4 weight repack source matrix is malformed");
  }

  const auto packed_cols = ((cols_size + 3U) / 4U) * 2U;
  Int8WeightMatrix result;
  result.format = "ExecW4A8RowwiseSymmetric";
  result.rows = weights.rows;
  result.cols = weights.cols;
  result.values.resize(rows_size * packed_cols);
  result.row_scales.resize(rows_size);
  result.max_abs_weight = weights.max_abs_weight;

  for (std::size_t row = 0; row < rows_size; ++row) {
    const auto source_offset = row * cols_size;
    float row_max_abs = 0.0F;
    for (std::size_t col = 0; col < cols_size; ++col) {
      const auto value =
          static_cast<float>(weights.values[source_offset + col]) * weights.row_scales[row];
      row_max_abs = std::max(row_max_abs, std::fabs(value));
    }
    const auto row_scale = row_max_abs == 0.0F ? 1.0F : row_max_abs / 7.0F;
    result.row_scales[row] = row_scale;

    const auto packed_offset = row * packed_cols;
    for (std::size_t col = 0; col < cols_size; col += 4U) {
      const auto quantize_column = [&](std::size_t offset) {
        return col + offset < cols_size
                   ? quantize_symmetric_to_i4(
                         static_cast<float>(weights.values[source_offset + col + offset]) *
                             weights.row_scales[row],
                         row_scale)
                   : static_cast<std::int8_t>(0);
      };
      const auto packed_group = packed_offset + (col / 4U) * 2U;
      result.values[packed_group] =
          static_cast<std::int8_t>(pack_int4_pair(quantize_column(0), quantize_column(2)));
      result.values[packed_group + 1U] =
          static_cast<std::int8_t>(pack_int4_pair(quantize_column(1), quantize_column(3)));
    }
  }

  return result;
}

std::vector<float> extract_row_from_int8_rowwise(const Int8WeightMatrix& weights,
                                                 std::uint64_t row_index) {
  if (row_index >= weights.rows) {
    throw std::runtime_error("INT8 row extract index is out of range");
  }
  const auto uses_int4 = weights.format == "ExecW4A8RowwiseSymmetric";
  if (!uses_int4 && weights.format != "ExecW8A8RowwiseSymmetric") {
    throw std::runtime_error("INT8 row extract weight format is unsupported");
  }
  const auto cols_size = checked_size_from_u64(weights.cols, "INT8 row extract cols");
  const auto packed_cols = uses_int4 ? int4_rowwise_packed_cols(weights.cols) : cols_size;
  const auto expected_value_count =
      checked_size_from_u64(weights.rows, "INT8 row extract rows") * packed_cols;
  if (weights.values.size() != expected_value_count) {
    throw std::runtime_error("INT8 row extract weight buffer size mismatch");
  }
  if (weights.row_scales.size() !=
      checked_size_from_u64(weights.rows, "INT8 row extract row count")) {
    throw std::runtime_error("INT8 row extract row scale count mismatch");
  }

  const auto row_offset =
      checked_size_from_u64(row_index, "INT8 row extract row index") * packed_cols;
  std::vector<float> output(cols_size);
  for (std::size_t col = 0; col < cols_size; ++col) {
    const auto value =
        uses_int4
            ? unpack_signed_int4(static_cast<std::uint8_t>(
                                     weights.values[row_offset + 2U * (col / 4U) + (col & 1U)]),
                                 (col & 2U) != 0U)
            : static_cast<std::int32_t>(weights.values[row_offset + col]);
    output[col] =
        static_cast<float>(value) * weights.row_scales[static_cast<std::size_t>(row_index)];
  }
  return output;
}

Int8ActivationVector quantize_activation_to_int8(std::span<const float> input) {
  if (input.empty()) {
    throw std::runtime_error("INT8 activation quantization requires a non-empty input");
  }

  Int8ActivationVector result;
  result.element_count =
      static_cast<std::uint64_t>(checked_size_from_u64(input.size(), "INT8 activation count"));
  result.values.resize(input.size());
  result.max_abs = max_abs_value(input);
  result.scale = result.max_abs == 0.0F ? 1.0F : (result.max_abs / 127.0F);

  for (std::size_t i = 0; i < input.size(); ++i) {
    result.values[i] = quantize_symmetric_to_i8(input[i], result.scale);
  }

  return result;
}

Int8MatvecResult matvec_int8_rowwise(const Int8WeightMatrix& weights,
                                     const Int8ActivationVector& input, std::size_t output_limit) {
  if (output_limit == 0) {
    throw std::runtime_error("INT8 matvec requires output_limit > 0");
  }
  if (weights.cols != input.element_count) {
    throw std::runtime_error("INT8 matvec input width does not match weight cols");
  }
  const auto uses_int4 = weights.format == "ExecW4A8RowwiseSymmetric";
  if (!uses_int4 && weights.format != "ExecW8A8RowwiseSymmetric") {
    throw std::runtime_error("INT8 matvec weight format is unsupported");
  }
  const auto cols_size = checked_size_from_u64(weights.cols, "INT8 matvec cols");
  const auto packed_cols = uses_int4 ? int4_rowwise_packed_cols(weights.cols) : cols_size;
  const auto expected_value_count =
      checked_size_from_u64(weights.rows, "INT8 matvec rows") * packed_cols;
  if (weights.values.size() != expected_value_count) {
    throw std::runtime_error("INT8 matvec weight buffer size mismatch");
  }
  if (weights.row_scales.size() != checked_size_from_u64(weights.rows, "INT8 matvec row count")) {
    throw std::runtime_error("INT8 matvec row scale count mismatch");
  }
  if (input.values.size() !=
      checked_size_from_u64(input.element_count, "INT8 matvec input count")) {
    throw std::runtime_error("INT8 matvec activation buffer size mismatch");
  }

  Int8MatvecResult result;
  result.rows = weights.rows;
  result.cols = weights.cols;
  result.output_count = static_cast<std::size_t>(
      std::min<std::uint64_t>(weights.rows, static_cast<std::uint64_t>(output_limit)));
  result.input_scale = input.scale;
  result.accumulators.resize(result.output_count);
  result.output.resize(result.output_count);

  for (std::size_t row = 0; row < result.output_count; ++row) {
    std::int32_t accumulator = 0;
    const auto row_offset = row * packed_cols;
    for (std::size_t col = 0; col < cols_size; ++col) {
      const auto weight_value =
          uses_int4
              ? unpack_signed_int4(static_cast<std::uint8_t>(
                                       weights.values[row_offset + 2U * (col / 4U) + (col & 1U)]),
                                   (col & 2U) != 0U)
              : static_cast<std::int32_t>(weights.values[row_offset + col]);
      accumulator += weight_value * static_cast<std::int32_t>(input.values[col]);
    }
    result.accumulators[row] = accumulator;
    result.output[row] =
        static_cast<float>(accumulator) * weights.row_scales[row] * result.input_scale;
  }

  return result;
}

}  // namespace cubulate::runtime
