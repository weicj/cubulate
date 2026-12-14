#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "cubulate/cuda/buffer.hpp"
#include "cubulate/gguf/types.hpp"
#include "cubulate/runtime/cuda_w6_precision_policy.hpp"

namespace cubulate::runtime {

struct CudaInt8RowwiseWeightDeviceState {
  std::string tensor_name;
  std::string type_name;
  std::uint32_t ggml_type{};
  std::vector<std::uint64_t> dimensions;
  std::uint64_t rows{};
  std::uint64_t cols{};
  std::uint64_t element_count{};
  std::uint64_t required_encoded_bytes{};
  std::size_t weight_value_bytes{};
  std::size_t row_scale_bytes{};
  float max_abs_weight{};
  std::string source{"gguf_repacked_cuda"};
  std::string int8_repack_cache_path;
  bool int8_repack_cache_used{};
  std::uint8_t requested_weight_bits{8};
  std::uint8_t effective_weight_bits{8};
  std::string quantization_profile{"w8"};
  std::string w6_precision_policy_name;
  std::string w6_precision_policy_source;
  std::string execution_format{"ExecW8A8RowwiseSymmetric"};
  std::shared_ptr<cubulate::cuda::DeviceBuffer> weight_values;
  std::shared_ptr<cubulate::cuda::DeviceBuffer> row_scales;
};

struct CudaInt8RowwiseWeightLoadOptions {
  std::string model_path;
  std::string tensor_name;
  std::string int8_repack_cache_path;
  bool int8_repack_cache_required{};
  std::uint8_t int8_weight_bits{8};
  CudaW6PrecisionPolicy w6_precision_policy;
  int device_index{};
  std::optional<std::uint64_t> expected_rows;
  std::optional<std::uint64_t> expected_cols;
  std::string context;
};

[[nodiscard]] bool cuda_int8_weight_bits_supported(std::uint8_t requested_weight_bits) noexcept;

// W6 is a user-facing balanced profile, not a native six-bit execution layout.
// It keeps sensitive weights at W8 and packs the two expansion projections of a
// standard FFN at W4.
[[nodiscard]] const char* cuda_int8_weight_profile_name(
    std::uint8_t requested_weight_bits) noexcept;
[[nodiscard]] const char* cuda_int8_weight_profile_name(
    std::uint8_t requested_weight_bits, const CudaW6PrecisionPolicy& w6_precision_policy) noexcept;
[[nodiscard]] std::uint8_t resolve_cuda_int8_rowwise_weight_bits(std::uint8_t requested_weight_bits,
                                                                 std::string_view tensor_name);
[[nodiscard]] std::uint8_t resolve_cuda_int8_rowwise_weight_bits(
    std::uint8_t requested_weight_bits, std::string_view tensor_name,
    const CudaW6PrecisionPolicy& w6_precision_policy);

CudaInt8RowwiseWeightDeviceState load_cuda_int8_rowwise_weight_device_state(
    const cubulate::gguf::ModelInfo& info, const CudaInt8RowwiseWeightLoadOptions& options);

}  // namespace cubulate::runtime
