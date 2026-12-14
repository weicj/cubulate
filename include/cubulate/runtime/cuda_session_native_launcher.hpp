#pragma once

#include <functional>
#include <map>
#include <optional>

#include "cubulate/runtime/cuda_batch_executor.hpp"
#include "cubulate/runtime/cuda_session_decode.hpp"
#include "cubulate/runtime/cuda_session_request_checkpoint.hpp"

namespace cubulate::runtime {

using CudaSessionContinuationStepFn = std::function<CudaSessionContinuationStepResult(
    const CudaSessionExecutionView&, const CudaSessionGreedyDecodeOptions&,
    std::uint64_t, std::int64_t)>;

// Session-backed one-token-per-request decode launcher. Registry batches are
// executed sequentially; the launcher owns no scheduler or allocator state.
class CudaSessionNativeBatchLauncher final : public CudaNativeBatchLauncher {
 public:
  CudaSessionNativeBatchLauncher(
      PreparedCudaSession& session, CudaSessionRequestState& request_state,
      CudaSessionGreedyDecodeOptions options,
      CudaNativeBatchRollback native_rollback = {},
      CudaNativeBatchCommit native_commit = {},
      std::optional<ExecutionPlanIdentity> expected_plan = std::nullopt,
      CudaSessionContinuationStepFn continuation_step = {});

  CudaSessionNativeBatchLauncher(
      CudaSessionExecutionView execution_view, CudaSessionRequestState& request_state,
      CudaSessionGreedyDecodeOptions options,
      CudaNativeBatchRollback native_rollback = {},
      CudaNativeBatchCommit native_commit = {},
      std::optional<ExecutionPlanIdentity> expected_plan = std::nullopt,
      CudaSessionContinuationStepFn continuation_step = {});

  // Shared model plus independent request contexts. The injected step is for
  // transaction fault tests; production uses the CUDA continuation runner.
  CudaSessionNativeBatchLauncher(
      PreparedCudaSession& session, CudaSessionRequestRegistry& request_registry,
      CudaSessionGreedyDecodeOptions options,
      CudaNativeBatchRollback native_rollback = {},
      CudaNativeBatchCommit native_commit = {},
      std::optional<ExecutionPlanIdentity> expected_plan = std::nullopt,
      CudaSessionContinuationStepFn continuation_step = {});

  [[nodiscard]] std::optional<ExecutionPlanIdentity> expected_plan_identity() const override;
  void validate_dispatch(const ExecutionBatchDispatch& dispatch) const override;
  [[nodiscard]] std::vector<CudaSessionRequestNativeBinding> bind(
      const ExecutionBatchDispatch& dispatch) override;
  [[nodiscard]] ExecutionBatchResult execute(const ExecutionBatchDispatch& dispatch,
                                              const KvDispatchLease& lease) override;
  void rollback(const ExecutionBatchDispatch& dispatch,
                const KvDispatchLease& lease) override;
  void commit(const ExecutionBatchDispatch& dispatch, const ExecutionBatchResult& result,
              const KvDispatchLease& lease) override;

  [[nodiscard]] bool pending() const noexcept { return !pending_transactions_.empty(); }

 private:
  void validate_single_request_dispatch(const ExecutionBatchDispatch& dispatch) const;
  void validate_multi_request_dispatch(const ExecutionBatchDispatch& dispatch) const;

  CudaSessionExecutionView execution_view_{};
  CudaSessionRequestState* request_state_{};
  CudaSessionRequestRegistry* request_registry_{};
  CudaSessionGreedyDecodeOptions options_;
  CudaNativeBatchRollback native_rollback_;
  CudaNativeBatchCommit native_commit_;
  std::optional<ExecutionPlanIdentity> expected_plan_;
  CudaSessionContinuationStepFn continuation_step_;
  struct PendingSequence {
    std::uint64_t sequence_id{};
    ExecutionContinuationState next_state;
    CudaSessionRequestCheckpoint checkpoint;
  };
  struct PendingTransaction {
    std::uint64_t dispatch_hash{};
    std::uint64_t lease_id{};
    std::vector<PendingSequence> sequences;
  };
  std::map<std::uint64_t, PendingTransaction> pending_transactions_;
};

}  // namespace cubulate::runtime
