#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

namespace cubulate::runtime {

// W6 remains a mixed W4/W8 product profile. This policy deliberately covers
// only the dense FFN roles whose execution formats are independently safe.
struct CudaW6PrecisionPolicy {
  std::string name{"balanced-w6-v1"};
  std::string source{"builtin"};
  std::string manifest_path;
  std::uint8_t ffn_gate_up_weight_bits{4};
  std::uint8_t ffn_down_weight_bits{8};
};

[[nodiscard]] CudaW6PrecisionPolicy default_cuda_w6_precision_policy();
[[nodiscard]] CudaW6PrecisionPolicy load_cuda_w6_precision_policy(
    const std::filesystem::path& manifest_path);

void validate_cuda_w6_precision_policy(const CudaW6PrecisionPolicy& policy,
                                       const std::string& context);

[[nodiscard]] bool cuda_w6_precision_policy_is_builtin(
    const CudaW6PrecisionPolicy& policy) noexcept;
[[nodiscard]] const char* cuda_w6_precision_policy_profile_name(
    const CudaW6PrecisionPolicy& policy) noexcept;
[[nodiscard]] std::string cuda_w6_precision_policy_cache_key(
    const CudaW6PrecisionPolicy& policy);
[[nodiscard]] std::uint8_t resolve_cuda_w6_precision_policy_weight_bits(
    const CudaW6PrecisionPolicy& policy, const std::string& tensor_name);

}  // namespace cubulate::runtime
