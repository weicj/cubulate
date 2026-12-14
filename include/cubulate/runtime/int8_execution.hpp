#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace cubulate::runtime {

struct Int8WeightMatrix {
  std::string format{"ExecW8A8RowwiseSymmetric"};
  std::uint64_t rows{};
  std::uint64_t cols{};
  std::vector<std::int8_t> values;
  std::vector<float> row_scales;
  float max_abs_weight{};
};

struct Int8ActivationVector {
  std::uint64_t element_count{};
  std::vector<std::int8_t> values;
  float scale{1.0F};
  float max_abs{};
};

struct Int8MatvecResult {
  std::uint64_t rows{};
  std::uint64_t cols{};
  std::size_t output_count{};
  float input_scale{1.0F};
  std::vector<std::int32_t> accumulators;
  std::vector<float> output;
};

Int8WeightMatrix repack_weights_to_int8_rowwise(std::span<const float> weights, std::uint64_t rows,
                                                std::uint64_t cols);

// Requantizes a W8 rowwise matrix to packed signed INT4 weights. Each four-value
// group stores lanes 0/2 and 1/3 together so CUDA can expand it efficiently for DP4A.
// Activations remain INT8.
Int8WeightMatrix repack_int8_rowwise_weights_to_int4(const Int8WeightMatrix& weights);

std::vector<float> extract_row_from_int8_rowwise(const Int8WeightMatrix& weights,
                                                 std::uint64_t row_index);

Int8ActivationVector quantize_activation_to_int8(std::span<const float> input);

// Executes rowwise W8A8 or W4A8 weights with INT8 activations. W4 values use
// the packed interleaved layout produced by repack_int8_rowwise_weights_to_int4.
Int8MatvecResult matvec_int8_rowwise(const Int8WeightMatrix& weights,
                                     const Int8ActivationVector& input, std::size_t output_limit);

}  // namespace cubulate::runtime
