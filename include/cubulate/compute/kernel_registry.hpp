#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "cubulate/compute/backend.hpp"

namespace cubulate::compute {

enum class KernelDeterminism : std::uint8_t {
  deterministic = 0,
  nondeterministic,
};

[[nodiscard]] std::string_view kernel_determinism_name(KernelDeterminism value) noexcept;

// A predicate describes facts required by a kernel implementation.  An
// unknown backend or zero limit is a wildcard; predicates never inspect
// backend-native handles and can therefore be evaluated by a host planner.
struct KernelCapabilityPredicate {
  BackendKind backend{BackendKind::unknown};
  std::string architecture;
  std::uint64_t min_global_memory_bytes{};
  std::uint32_t min_compute_units{};
  std::uint32_t min_subgroup_size{};
  std::uint32_t max_subgroup_size{};
  bool require_fp16{};
  bool require_bf16{};
  bool require_tf32{};
  bool require_int8_dot{};
  bool require_int4_dot{};
  bool require_tensor_cores{};
  bool require_matrix_cores{};
  bool require_async_alloc{};
  bool require_graph_capture{};
  bool require_concurrent_kernels{};
  bool require_unified_addressing{};
  bool require_managed_memory{};
  bool require_peer_access{};

  [[nodiscard]] ValidationReport validate() const;
  [[nodiscard]] bool matches(const PhysicalDevice& device) const noexcept;
  [[nodiscard]] std::uint64_t stable_hash() const noexcept;
  [[nodiscard]] std::string debug_dump() const;
};

struct OpContract {
  // `name` identifies a concrete implementation; multiple implementations
  // may share the same operation name and compete during selection.
  std::string name;
  std::string operation;
  KernelCapabilityPredicate capability;
  KernelDeterminism determinism{KernelDeterminism::deterministic};
  double estimated_cost{1.0};
  std::uint32_t priority{};
  std::string abi;

  [[nodiscard]] ValidationReport validate() const;
  [[nodiscard]] bool matches(const PhysicalDevice& device,
                             bool require_deterministic = false,
                             std::string_view required_abi = {}) const noexcept;
  [[nodiscard]] std::uint64_t stable_hash() const noexcept;
  [[nodiscard]] std::string debug_dump() const;
};

struct KernelSelectionOptions {
  bool require_deterministic{};
  std::string required_abi;

  [[nodiscard]] ValidationReport validate() const;
};

struct KernelCandidateDiagnostic {
  std::string name;
  bool eligible{};
  std::string reason;
  double estimated_cost{};
  std::uint32_t priority{};

  [[nodiscard]] std::string debug_dump() const;
};

struct KernelSelectionResult {
  std::optional<OpContract> selected;
  std::vector<KernelCandidateDiagnostic> candidates;

  [[nodiscard]] bool found() const noexcept { return selected.has_value(); }
  [[nodiscard]] std::string debug_dump() const;
};

class KernelRegistry final {
 public:
  void register_kernel(OpContract contract);
  void clear() noexcept;

  [[nodiscard]] std::size_t size() const noexcept { return contracts_.size(); }
  [[nodiscard]] const std::vector<OpContract>& contracts() const noexcept { return contracts_; }

  [[nodiscard]] ValidationReport validate() const;
  [[nodiscard]] KernelSelectionResult select(
      std::string_view operation_name, const PhysicalDevice& device,
      const KernelSelectionOptions& options = {}) const;
  [[nodiscard]] std::uint64_t stable_hash() const noexcept;
  [[nodiscard]] std::string debug_dump() const;

 private:
  std::vector<OpContract> contracts_;
};

}  // namespace cubulate::compute
