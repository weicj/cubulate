#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "cubulate/runtime/execution_continuation.hpp"
#include "cubulate/runtime/execution_plan.hpp"

namespace cubulate::runtime {

// KV ownership is part of the scheduler/executor hand-off.  It identifies
// which sequence owns the blocks touched by one executable step; it does not
// expose allocator or backend handles.
struct KvOwnership {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  enum class Mode : std::uint8_t {
    kBorrowed = 0,
    kExclusive = 1,
    kTransfer = 2,
  };

  std::uint32_t schema_version{kCurrentSchemaVersion};
  Mode mode{Mode::kExclusive};
  std::uint64_t owner_sequence_id{};
  std::vector<std::uint64_t> block_ids;
  std::vector<std::uint64_t> newly_allocated_block_ids;
  std::uint64_t read_token_count{};
  std::uint64_t write_token_count{};
  bool allow_rollback{};
  bool prefix_cache{};

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
  [[nodiscard]] std::string debug_string() const { return debug_json(); }
};

// Placement is a logical target selected by the planner.  The executor maps
// backend/device_profile to native handles; the contract deliberately carries
// no CUDA/HIP/CPU runtime types.
struct ExecutionPlacement {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::string backend;
  std::string device_profile;
  std::int32_t device_index{-1};
  ResidencyMode residency_mode{ResidencyMode::kDevicePreferred};
  std::uint64_t workspace_bytes{};
  std::uint64_t staging_bytes{};
  bool host_fallback{};

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
  [[nodiscard]] std::string debug_string() const { return debug_json(); }
};

// Identity of the immutable plan that produced a dispatch.  The scheduler can
// leave this unbound while legacy callers migrate, but a compiled backend path
// should populate it so a launcher can reject stale model, quantization, device
// or kernel selections before touching native state.
struct ExecutionPlanIdentity {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::uint64_t model_hash{};
  std::uint64_t compiled_plan_hash{};
  std::uint64_t execution_contract_hash{};
  std::string quantization_identity;
  std::string backend;
  std::string device_profile;
  std::string kernel_abi;
  std::string route;

  [[nodiscard]] bool bound() const noexcept {
    return model_hash != 0 || compiled_plan_hash != 0 || execution_contract_hash != 0 ||
           !quantization_identity.empty() || !backend.empty() || !device_profile.empty() ||
           !kernel_abi.empty() || !route.empty();
  }
  void validate() const;
  void validate_against(const ExecutionPlacement& placement,
                        const std::string& selected_kernel_abi,
                        const std::string& selected_route) const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
  [[nodiscard]] std::string debug_string() const { return debug_json(); }

  [[nodiscard]] static ExecutionPlanIdentity from_compiled_plan(
      std::uint64_t model_hash, std::uint64_t compiled_plan_hash,
      std::uint64_t execution_contract_hash, std::string quantization_identity,
      const ExecutionPlacement& placement, std::string kernel_abi, std::string route);
};

// Immutable (after validation) scheduler-to-executor dispatch envelope.  A
// scheduler may build this value, while an executor only consumes a const
// instance.  In particular, no backend or model-format dependency is allowed
// to leak across this boundary.
struct ExecutionPlan {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::uint64_t plan_id{};
  ExecutionBatchPlan batch;
  ExecutionPlacement placement;
  KvOwnership kv;
  std::string selected_kernel_abi;
  std::string route;
  ExecutionPlanIdentity plan_identity;
  bool graph_required{};
  bool allow_eager_fallback{true};
  bool retry{};

  void validate() const;
  [[nodiscard]] std::uint64_t total_token_count() const noexcept {
    return batch.total_token_count();
  }
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
  [[nodiscard]] std::string debug_string() const { return debug_json(); }

  // This helper keeps the boundary construction explicit while leaving
  // placement and KV ownership decisions in the scheduler/compiler.
  [[nodiscard]] static ExecutionPlan from_batch(
      ExecutionBatchPlan batch, ExecutionPlacement placement, KvOwnership kv,
      std::string selected_kernel_abi, std::string route = "eager",
      bool graph_required = false, bool allow_eager_fallback = true,
      bool retry = false, std::uint64_t plan_id = 0);
};

// Multi-request scheduler-to-executor envelope. This is intentionally
// separate from ExecutionPlan: the latter remains the compatibility envelope
// consumed by the current single-request CUDA session, while this value owns
// one immutable KV ownership record per batch sequence.
struct ExecutionBatchDispatch {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::uint64_t dispatch_id{};
  ExecutionBatchPlan batch;
  ExecutionPlacement placement;
  std::vector<KvOwnership> kv_ownership;
  // Runtime-owned frontier for each sequence, aligned with batch.sequences
  // and kv_ownership. Executors consume this snapshot instead of rebuilding
  // state from scheduler internals.
  std::vector<ExecutionContinuationState> continuations;
  std::string selected_kernel_abi;
  std::string route;
  ExecutionPlanIdentity plan_identity;
  bool graph_required{};
  bool allow_eager_fallback{true};
  bool retry{};

  void validate() const;
  [[nodiscard]] std::uint64_t total_token_count() const noexcept {
    return batch.total_token_count();
  }
  [[nodiscard]] std::uint64_t request_count() const noexcept {
    return batch.request_count();
  }
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
  [[nodiscard]] std::string debug_string() const { return debug_json(); }

  [[nodiscard]] static ExecutionBatchDispatch from_batch(
      ExecutionBatchPlan batch, ExecutionPlacement placement,
      std::vector<KvOwnership> kv_ownership, std::string selected_kernel_abi,
      std::string route = "eager", bool graph_required = false,
      bool allow_eager_fallback = true, bool retry = false,
      std::uint64_t dispatch_id = 0, ExecutionPlanIdentity plan_identity = {});
};

[[nodiscard]] const char* kv_ownership_mode_name(KvOwnership::Mode mode) noexcept;
[[nodiscard]] std::string to_debug_json(const KvOwnership& value);
[[nodiscard]] std::string to_debug_json(const ExecutionPlacement& value);
[[nodiscard]] std::string to_debug_json(const ExecutionPlanIdentity& value);
[[nodiscard]] std::string to_debug_json(const ExecutionPlan& value);
[[nodiscard]] std::string to_debug_json(const ExecutionBatchDispatch& value);

}  // namespace cubulate::runtime
