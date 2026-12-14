#include <cmath>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cubulate/runtime/int8_execution.hpp"
#include "cubulate/runtime/cuda_w6_precision_policy.hpp"

namespace {

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::vector<float> matvec_reference(const std::vector<float>& weights, std::uint64_t rows,
                                    std::uint64_t cols, const std::vector<float>& input) {
  std::vector<float> output(static_cast<std::size_t>(rows));
  for (std::size_t row = 0; row < output.size(); ++row) {
    float sum = 0.0F;
    const auto row_offset = row * static_cast<std::size_t>(cols);
    for (std::size_t col = 0; col < static_cast<std::size_t>(cols); ++col) {
      sum += weights[row_offset + col] * input[col];
    }
    output[row] = sum;
  }
  return output;
}

void test_rowwise_w8a8_matvec_tracks_f32_reference() {
  const std::uint64_t rows = 2;
  const std::uint64_t cols = 4;
  const std::vector<float> weights = {
      0.5F, -1.0F, 1.5F, -2.0F, 4.0F, -3.0F, 2.0F, -1.0F,
  };
  const std::vector<float> input = {0.25F, -0.5F, 0.75F, -1.25F};

  const auto packed = cubulate::runtime::repack_weights_to_int8_rowwise(weights, rows, cols);
  const auto activation = cubulate::runtime::quantize_activation_to_int8(input);
  const auto result = cubulate::runtime::matvec_int8_rowwise(packed, activation, rows);
  const auto expected = matvec_reference(weights, rows, cols, input);

  expect(packed.format == "ExecW8A8RowwiseSymmetric", "unexpected packed format");
  expect(packed.rows == rows, "unexpected packed rows");
  expect(packed.cols == cols, "unexpected packed cols");
  expect(packed.values.size() == weights.size(), "unexpected packed value count");
  expect(packed.row_scales.size() == static_cast<std::size_t>(rows), "unexpected row scale count");
  expect(activation.values.size() == input.size(), "unexpected activation count");
  expect(result.output_count == static_cast<std::size_t>(rows), "unexpected output count");
  expect(result.accumulators.size() == static_cast<std::size_t>(rows),
         "unexpected accumulator count");

  float max_abs_error = 0.0F;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    max_abs_error = std::max(max_abs_error, std::fabs(result.output[i] - expected[i]));
  }
  expect(max_abs_error < 0.05F, "INT8 matvec drifted too far from F32 reference");
}

void test_zero_activation_quantizes_cleanly() {
  const std::vector<float> input = {0.0F, 0.0F, 0.0F};
  const auto activation = cubulate::runtime::quantize_activation_to_int8(input);
  expect(activation.scale == 1.0F, "zero activation should use unit scale");
  for (const auto value : activation.values) {
    expect(value == 0, "zero activation should quantize to zero");
  }
}

void test_rowwise_w4a8_matvec_and_row_extract() {
  const std::uint64_t rows = 2;
  const std::uint64_t cols = 4;
  const std::vector<float> weights = {
      0.5F, -1.0F, 1.5F, -2.0F, 4.0F, -3.0F, 2.0F, -1.0F,
  };
  const std::vector<float> input = {0.25F, -0.5F, 0.75F, -1.25F};

  const auto w8 = cubulate::runtime::repack_weights_to_int8_rowwise(weights, rows, cols);
  const auto w4 = cubulate::runtime::repack_int8_rowwise_weights_to_int4(w8);
  const auto activation = cubulate::runtime::quantize_activation_to_int8(input);
  const auto result = cubulate::runtime::matvec_int8_rowwise(w4, activation, rows);

  expect(w4.format == "ExecW4A8RowwiseSymmetric", "unexpected INT4 packed format");
  expect(w4.values.size() == 4, "unexpected INT4 packed value count");
  for (std::size_t row = 0; row < static_cast<std::size_t>(rows); ++row) {
    const auto extracted = cubulate::runtime::extract_row_from_int8_rowwise(w4, row);
    float expected = 0.0F;
    for (std::size_t col = 0; col < extracted.size(); ++col) {
      expected += extracted[col] * static_cast<float>(activation.values[col]) * activation.scale;
    }
    expect(std::fabs(result.output[row] - expected) < 0.000001F,
           "INT4 rowwise matvec does not match extracted-row reference");
  }
}

void test_w6_precision_policy_manifest() {
  const auto default_policy = cubulate::runtime::default_cuda_w6_precision_policy();
  cubulate::runtime::validate_cuda_w6_precision_policy(default_policy, "default W6 policy");
  expect(cubulate::runtime::cuda_w6_precision_policy_is_builtin(default_policy),
         "default W6 policy should be builtin");
  expect(std::string(cubulate::runtime::cuda_w6_precision_policy_profile_name(default_policy)) ==
             "balanced-w6",
         "unexpected default W6 profile name");
  expect(cubulate::runtime::resolve_cuda_w6_precision_policy_weight_bits(
             default_policy, "blk.3.ffn_gate.weight") == 4,
         "default W6 gate should use W4");
  expect(cubulate::runtime::resolve_cuda_w6_precision_policy_weight_bits(
             default_policy, "blk.3.ffn_up.weight") == 4,
         "default W6 up should use W4");
  expect(cubulate::runtime::resolve_cuda_w6_precision_policy_weight_bits(
             default_policy, "blk.3.ffn_down.weight") == 8,
         "default W6 down should use W8");
  expect(cubulate::runtime::resolve_cuda_w6_precision_policy_weight_bits(
             default_policy, "blk.3.attn_q.weight") == 8,
         "default W6 attention should use W8");

  const auto unique_suffix = std::to_string(
      std::chrono::high_resolution_clock::now().time_since_epoch().count());
  const auto manifest_path = std::filesystem::temp_directory_path() /
                             ("nexallm_w6_precision_policy_manifest_test_" + unique_suffix +
                              ".txt");
  std::filesystem::remove(manifest_path);
  {
    std::ofstream output(manifest_path);
    output << "nexallm-cuda-w6-policy 1\n";
    output << "name all-ffn-w4\n";
    output << "ffn_gate_up_bits 4\n";
    output << "ffn_down_bits 4\n";
  }

  try {
    const auto manifest_policy = cubulate::runtime::load_cuda_w6_precision_policy(manifest_path);
    expect(!cubulate::runtime::cuda_w6_precision_policy_is_builtin(manifest_policy),
           "manifest W6 policy should not be builtin");
    expect(manifest_policy.name == "all-ffn-w4", "manifest policy name was not preserved");
    expect(std::string(cubulate::runtime::cuda_w6_precision_policy_profile_name(manifest_policy)) ==
               "manifest-w6",
           "unexpected manifest W6 profile name");
    expect(cubulate::runtime::resolve_cuda_w6_precision_policy_weight_bits(
               manifest_policy, "blk.3.ffn_down.weight") == 4,
           "manifest W6 down should use W4");
    expect(cubulate::runtime::resolve_cuda_w6_precision_policy_weight_bits(
               manifest_policy, "blk.3.attn_output.weight") == 8,
           "manifest W6 must retain W8 outside the FFN policy scope");

    bool invalid_rejected = false;
    {
      std::ofstream output(manifest_path);
      output << "nexallm-cuda-w6-policy 1\n";
      output << "name invalid-policy\n";
      output << "ffn_gate_up_bits 4\n";
      output << "ffn_down_bits 2\n";
    }
    try {
      (void)cubulate::runtime::load_cuda_w6_precision_policy(manifest_path);
    } catch (const std::runtime_error&) {
      invalid_rejected = true;
    }
    expect(invalid_rejected, "invalid W6 manifest was accepted");
  } catch (...) {
    std::filesystem::remove(manifest_path);
    throw;
  }
  std::filesystem::remove(manifest_path);
}

}  // namespace

int main() {
  try {
    test_rowwise_w8a8_matvec_tracks_f32_reference();
    test_zero_activation_quantizes_cleanly();
    test_rowwise_w4a8_matvec_and_row_extract();
    test_w6_precision_policy_manifest();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "INT8 execution test failed: " << error.what() << "\n";
    return 1;
  }
}
