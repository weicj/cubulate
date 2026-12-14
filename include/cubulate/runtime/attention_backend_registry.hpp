#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "cubulate/compute/backend.hpp"
#include "cubulate/compute/kernel_registry.hpp"

namespace cubulate::runtime {

// Attention family and execution phase are semantic planner inputs.  A
// backend implementation may support both families, but the selection
// contract keeps full attention and recurrent/linear attention explicit.
enum class AttentionBackendFamily : std::uint8_t {
  kFull = 0,
  kLinear = 1,
};

enum class AttentionBackendPhase : std::uint8_t {
  kPrefill = 0,
  kDecode = 1,
};

[[nodiscard]] std::string_view attention_backend_family_name(
    AttentionBackendFamily family) noexcept;
[[nodiscard]] std::string_view attention_backend_phase_name(
    AttentionBackendPhase phase) noexcept;

// A backend-neutral query.  It contains no native stream, pointer, tensor or
// kernel handle, so a planner can select a route before the executor is
// materialized.
struct AttentionBackendQuery {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  AttentionBackendFamily family{AttentionBackendFamily::kFull};
  AttentionBackendPhase phase{AttentionBackendPhase::kPrefill};
  std::string architecture;
  std::string activation_dtype;
  std::string kv_dtype;
  std::uint32_t page_size{};
  std::uint32_t head_dim{};
  std::uint32_t kv_head_count{};
  bool graph_required{};
  bool speculative{};
  compute::PhysicalDevice device;

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
};

// A capability is declarative.  It is intentionally separate from a CUDA or
// HIP launcher; a later executor may bind the selected ABI to native code.
struct AttentionBackendCapability {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::string name;
  std::string abi;
  AttentionBackendFamily family{AttentionBackendFamily::kFull};
  std::vector<AttentionBackendPhase> phases;
  // Empty lists are wildcards.  Values are canonical lowercase strings such
  // as "f16", "bf16", "int8" and "fp8".
  std::vector<std::string> activation_dtypes;
  std::vector<std::string> kv_dtypes;
  std::string architecture;
  std::uint32_t min_page_size{};
  std::uint32_t max_page_size{};
  std::uint32_t min_head_dim{};
  std::uint32_t max_head_dim{};
  bool supports_graph{};
  bool supports_speculative{};
  compute::KernelCapabilityPredicate device;
  std::uint32_t priority{};
  double estimated_cost{1.0};

  void validate() const;
  [[nodiscard]] bool matches(const AttentionBackendQuery& query,
                             std::string* reason = nullptr) const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
};

struct AttentionBackendCandidateDiagnostic {
  std::string name;
  bool eligible{};
  std::string reason;
  std::uint32_t priority{};
  double estimated_cost{};

  [[nodiscard]] std::string debug_json() const;
};

struct AttentionBackendSelection {
  std::vector<AttentionBackendCandidateDiagnostic> candidates;
  std::optional<AttentionBackendCapability> selected;

  [[nodiscard]] bool found() const noexcept { return selected.has_value(); }
  [[nodiscard]] std::string debug_json() const;
};

// Registry for both full-attention and linear/recurrent attention routes.
// Selection is deterministic and always returns rejection reasons, which
// prevents an unsupported route from being mistaken for a fast-path hit.
class AttentionBackendRegistry final {
 public:
  void register_backend(AttentionBackendCapability capability);
  void clear() noexcept;

  [[nodiscard]] std::size_t size() const noexcept { return capabilities_.size(); }
  [[nodiscard]] const std::vector<AttentionBackendCapability>& capabilities() const noexcept {
    return capabilities_;
  }

  void validate() const;
  [[nodiscard]] AttentionBackendSelection select(
      const AttentionBackendQuery& query) const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;

 private:
  std::vector<AttentionBackendCapability> capabilities_;
};

}  // namespace cubulate::runtime
