#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "nexa/compute/backend.hpp"
#include "nexa/compute/kernel_registry.hpp"
#include "nexa/model/model_ir.hpp"
#include "nexa/runtime/execution_dispatch.hpp"
#include "nexa/runtime/model_execution_contract.hpp"
#include "nexa/runtime/quantization_contract.hpp"

namespace nexa::runtime {

// This is the first backend-neutral lowering boundary.  It consumes semantic
// Model IR and device facts, then produces an immutable description that an
// executor can consume.  It intentionally owns no buffers, streams, or CUDA
// handles; those belong to the backend runtime.
struct ExecutionCompilerOptions {
  bool require_deterministic{};
  bool allow_unresolved_nodes{};
  // Legacy callers may still compile a source-native ModelSpec while the
  // loader/executor migration is in progress. Strict deployments can require
  // an explicit executable W8A8/W4A8 lowering at compile time.
  bool require_supported_quantization{};
  std::string required_kernel_abi;
  // The compiler and CUDA loader must derive the same KV/quantization identity.
  // Keeping these options here makes that identity part of the compiled-plan
  // cache key instead of leaving it to a later runtime allocation decision.
  ModelExecutionContractOptions execution_contract_options{};

  [[nodiscard]] std::uint64_t stable_hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
};

struct ExecutionNodePlan {
  std::uint64_t layer_index{};
  std::string node_name;
  nexa::model::NodeKind node_kind{nexa::model::NodeKind::Linear};
  std::string operation;
  std::string kernel_name;
  std::string kernel_abi;
  std::string unresolved_reason;
  std::uint64_t workspace_bytes{};

  [[nodiscard]] bool resolved() const noexcept { return !kernel_name.empty(); }
  [[nodiscard]] std::uint64_t stable_hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
};

struct CompiledExecutionPlan {
  static constexpr std::uint32_t kCurrentSchemaVersion = 2;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::uint64_t model_hash{};
  std::uint64_t device_hash{};
  std::uint64_t kernel_registry_hash{};
  std::uint64_t compiler_options_hash{};
  std::uint64_t execution_contract_hash{};
  std::vector<ExecutionNodePlan> nodes;
  std::vector<std::string> diagnostics;
  bool quantization_lowering_supported{true};
  std::string execution_quantization_identity;
  std::string quantization_diagnostic;

  void validate() const;
  [[nodiscard]] bool fully_resolved() const noexcept;
  [[nodiscard]] std::uint64_t stable_hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
  [[nodiscard]] ExecutionPlanIdentity dispatch_identity(
      const ExecutionPlacement& placement, std::string kernel_abi,
      std::string route) const;
};

// Maps semantic node kinds to stable operation names.  Kernel implementations
// register those names independently, which keeps model adapters free of
// backend-specific dispatch.
[[nodiscard]] std::string_view execution_operation_name(
    nexa::model::NodeKind kind) noexcept;

[[nodiscard]] CompiledExecutionPlan compile_execution_plan(
    const nexa::model::ModelSpec& model, const nexa::compute::PhysicalDevice& device,
    const nexa::compute::KernelRegistry& kernels,
    const ExecutionCompilerOptions& options = {});

// Preferred path when the loader has already derived a ModelExecutionContract.
// The compiler consumes the same KV/quantization identity rather than lowering
// a second, potentially divergent copy.
[[nodiscard]] CompiledExecutionPlan compile_execution_plan(
    const nexa::model::ModelSpec& model, const ModelExecutionContract& execution_contract,
    const nexa::compute::PhysicalDevice& device, const nexa::compute::KernelRegistry& kernels,
    const ExecutionCompilerOptions& options = {});

}  // namespace nexa::runtime
