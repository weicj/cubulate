#pragma once

#include <cstdint>
#include <string>

#include "cubulate/runtime/execution_plan.hpp"

namespace cubulate::runtime {

// Runtime-owned frontier handed to an executor for one request.  It describes
// the state *before* the dispatch writes new tokens; native backend handles and
// model-format objects deliberately stay outside this contract.
struct ExecutionContinuationState {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::string request_id;
  std::uint64_t sequence_id{};
  std::uint64_t next_token_position{};
  std::uint64_t kv_visible_length{};
  std::uint64_t recurrent_state_epoch{};
  std::uint64_t recurrent_state_identity{};
  std::uint64_t graph_identity{};
  std::uint64_t workspace_identity{};
  std::uint64_t rollback_token_position{};
  std::uint64_t rollback_kv_visible_length{};
  bool initialized{};
  bool rollback_supported{};

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;

  // Construct the logical frontier represented by a scheduler snapshot.  A
  // backend adapter may replace the runtime identities after binding native
  // workspaces, but must preserve request/sequence and token ownership.
  [[nodiscard]] static ExecutionContinuationState from_sequence(
      const SequenceBatchPlan& sequence, std::uint64_t graph_identity = 0,
      std::uint64_t workspace_identity = 0, std::uint64_t recurrent_state_identity = 0,
      std::uint64_t recurrent_state_epoch = 0, bool initialized = false,
      bool rollback_supported = false);
};

[[nodiscard]] std::string to_debug_json(const ExecutionContinuationState& value);

}  // namespace cubulate::runtime
