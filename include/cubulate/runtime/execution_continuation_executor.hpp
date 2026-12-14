#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string_view>
#include <vector>

#include "cubulate/runtime/execution_coordinator.hpp"

namespace cubulate::runtime {

// A backend adapter returns the result and the post-step frontier together.
// Native work is performed by the callback; this class owns only the
// scheduler-facing continuation transaction and never stores backend handles.
struct ExecutionContinuationStep {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  ExecutionSequenceResult result;
  ExecutionContinuationState next_state;

  void validate(const ExecutionContinuationState& current) const;
};

using ExecutionContinuationStepFn = std::function<ExecutionContinuationStep(
    const ExecutionBatchDispatch&, std::size_t, const ExecutionContinuationState&)>;
using ExecutionContinuationRollbackFn =
    std::function<void(const ExecutionBatchDispatch&, const KvDispatchLease&)>;
using ExecutionContinuationCommitFn =
    std::function<void(const ExecutionContinuationState&)>;

// Shared fail-closed contract for a backend's scalar persistent-state path.
// It does not claim that logical KV blocks are bound to native storage.
void validate_single_token_continuation_dispatch(
    const ExecutionBatchDispatch& dispatch, std::size_t index,
    const ExecutionContinuationState& current, std::string_view backend,
    std::int32_t device_index);

// Transactional adapter for continuation-aware backends. CUDA/HIP executors
// can provide a step callback while sharing the same frontier validation,
// staging, commit and rollback semantics.
class ContinuationBatchExecutor final : public ExecutionBatchExecutor {
 public:
  explicit ContinuationBatchExecutor(ExecutionContinuationStepFn step,
                                     ExecutionContinuationRollbackFn rollback = {},
                                     ExecutionContinuationCommitFn commit = {});

  [[nodiscard]] ExecutionBatchResult execute(const ExecutionBatchDispatch& dispatch,
                                              const KvDispatchLease& lease) override;
  void rollback(const ExecutionBatchDispatch& dispatch,
                const KvDispatchLease& lease) override;
  void commit(const ExecutionBatchDispatch& dispatch, const ExecutionBatchResult& result,
              const KvDispatchLease& lease) override;

  [[nodiscard]] const ExecutionContinuationState* state(std::uint64_t sequence_id) const noexcept;

 private:
  struct PendingState {
    std::uint64_t dispatch_hash{};
    std::uint64_t lease_id{};
    std::vector<ExecutionContinuationState> next_states;
  };

  ExecutionContinuationStepFn step_;
  ExecutionContinuationRollbackFn rollback_hook_;
  ExecutionContinuationCommitFn commit_hook_;
  std::map<std::uint64_t, ExecutionContinuationState> committed_states_;
  PendingState pending_;
  bool pending_valid_{};
};

}  // namespace cubulate::runtime
