#pragma once

#include <cstdint>
#include <string>

#include "cubulate/runtime/execution_continuation.hpp"

namespace cubulate::runtime {

// Identity of the model/device execution environment shared by request
// contexts. This carries no CUDA handle; it makes context-to-session binding
// auditable before native continuation work begins.
struct CudaSessionSharedBinding {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::string model_path;
  std::int32_t device_index{-1};
  std::uint64_t execution_contract_hash{};
  std::uint64_t execution_route_hash{};

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
};

// Request-scoped CUDA identity and frontier.  This type intentionally owns no
// CUDA pointer: model weights and reusable executors stay in PreparedCudaSession,
// while a scheduler/request owns this value for the lifetime of one sequence.
struct CudaSessionRequestState {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  ExecutionContinuationState continuation;
  std::uint64_t native_kv_identity{};
  std::uint64_t native_recurrent_identity{};
  std::uint64_t native_graph_identity{};
  std::uint64_t native_workspace_identity{};
  bool kv_bound{};
  bool recurrent_bound{};
  bool graph_bound{};
  bool workspace_bound{};

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;

  // Hydration is the explicit boundary where a scheduler snapshot is bound
  // to native request resources. It does not allocate or touch a CUDA handle.
  void hydrate(ExecutionContinuationState state, std::uint64_t kv_identity,
               std::uint64_t recurrent_identity, std::uint64_t graph_identity,
               std::uint64_t workspace_identity, bool rollback_supported);

  // Used by the coordinator after a receipt is committed. Keeping this
  // operation explicit prevents a backend callback from publishing state early.
  void commit(const ExecutionContinuationState& next_state);

  [[nodiscard]] ExecutionContinuationState snapshot() const;
};

[[nodiscard]] std::string to_debug_json(const CudaSessionRequestState& value);
[[nodiscard]] std::string to_debug_json(const CudaSessionSharedBinding& value);

}  // namespace cubulate::runtime
