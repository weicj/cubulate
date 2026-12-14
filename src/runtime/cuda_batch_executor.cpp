#include "cubulate/runtime/cuda_batch_executor.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace cubulate::runtime {
namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::invalid_argument(std::string("invalid CUDA batch executor: ") + message);
  }
}

}  // namespace

CudaCallbackBatchLauncher::CudaCallbackBatchLauncher(
    CudaNativeBindingFactory binding_factory, CudaNativeBatchExecute execute,
    CudaNativeBatchRollback rollback, CudaNativeBatchCommit commit)
    : binding_factory_(std::move(binding_factory)),
      execute_(std::move(execute)),
      rollback_(std::move(rollback)),
      commit_(std::move(commit)) {
  require(static_cast<bool>(binding_factory_), "native binding factory must not be empty");
  require(static_cast<bool>(execute_), "native batch execute callback must not be empty");
  require(static_cast<bool>(rollback_), "native batch rollback callback must not be empty");
  require(static_cast<bool>(commit_), "native batch commit callback must not be empty");
}

std::vector<CudaSessionRequestNativeBinding> CudaCallbackBatchLauncher::bind(
    const ExecutionBatchDispatch& dispatch) {
  return binding_factory_(dispatch);
}

ExecutionBatchResult CudaCallbackBatchLauncher::execute(const ExecutionBatchDispatch& dispatch,
                                                         const KvDispatchLease& lease) {
  return execute_(dispatch, lease);
}

void CudaCallbackBatchLauncher::rollback(const ExecutionBatchDispatch& dispatch,
                                         const KvDispatchLease& lease) {
  rollback_(dispatch, lease);
}

void CudaCallbackBatchLauncher::commit(const ExecutionBatchDispatch& dispatch,
                                       const ExecutionBatchResult& result,
                                       const KvDispatchLease& lease) {
  commit_(dispatch, result, lease);
}

CudaBatchExecutor::CudaBatchExecutor(CudaSessionRequestDispatchAdapter& request_adapter,
                                     CudaNativeBatchLauncher& launcher)
    : request_adapter_(request_adapter), launcher_(&launcher) {
  require(launcher_ != nullptr, "native batch launcher must not be null");
}

CudaBatchExecutor::CudaBatchExecutor(CudaSessionRequestDispatchAdapter& request_adapter,
                                     CudaNativeBindingFactory binding_factory,
                                     CudaNativeBatchExecute execute,
                                     CudaNativeBatchRollback rollback,
                                     CudaNativeBatchCommit commit)
    : request_adapter_(request_adapter),
      callback_launcher_(std::make_unique<CudaCallbackBatchLauncher>(
          std::move(binding_factory), std::move(execute), std::move(rollback),
          std::move(commit))),
      launcher_(callback_launcher_.get()) {}

ExecutionBatchResult CudaBatchExecutor::execute(const ExecutionBatchDispatch& dispatch,
                                                const KvDispatchLease& lease) {
  dispatch.validate();
  lease.validate();
  require(!pending_receipts_.contains(lease.lease_id),
          "CUDA batch executor already has this KV lease pending");
  require(lease.state == KvDispatchLease::State::kPrepared,
          "CUDA batch executor requires a prepared KV lease");

  // Reject stale model/device/kernel routes before bind() can stage native
  // state. This is deliberately a launcher-owned policy check because only
  // the backend knows which compiled artifact and graph cache it holds.
  launcher_->validate_dispatch(dispatch);
  auto bindings = launcher_->bind(dispatch);
  auto receipt = request_adapter_.bind_dispatch(dispatch, bindings);
  const auto [inserted, ok] = pending_receipts_.emplace(lease.lease_id, std::move(receipt));
  require(ok && inserted != pending_receipts_.end(),
          "CUDA batch executor could not retain the request binding receipt");
  // Keep the binding receipt alive if native execution throws. The coordinator
  // will call rollback() and remove only the contexts hydrated by this batch.
  auto result = launcher_->execute(dispatch, lease);
  result.validate(dispatch);
  return result;
}

void CudaBatchExecutor::rollback(const ExecutionBatchDispatch& dispatch,
                                 const KvDispatchLease& lease) {
  dispatch.validate();
  lease.validate();
  require(lease.state == KvDispatchLease::State::kPrepared,
          "CUDA batch rollback requires a prepared KV lease");
  // A factory or bind failure can happen before a logical receipt exists. In
  // that case there is no request frontier to undo, but the physical callback
  // still gets a chance to release any native staging it created.
  launcher_->rollback(dispatch, lease);
  const auto pending = pending_receipts_.find(lease.lease_id);
  if (pending == pending_receipts_.end()) {
    return;
  }
  request_adapter_.rollback_dispatch(dispatch, pending->second);
  pending_receipts_.erase(pending);
}

void CudaBatchExecutor::commit(const ExecutionBatchDispatch& dispatch,
                               const ExecutionBatchResult& result,
                               const KvDispatchLease& lease) {
  dispatch.validate();
  lease.validate();
  const auto pending = pending_receipts_.find(lease.lease_id);
  require(pending != pending_receipts_.end(),
          "CUDA batch executor has no staged binding for this lease");
  require(lease.state == KvDispatchLease::State::kCommitted,
          "CUDA batch commit requires a committed KV lease");
  result.validate(dispatch);
  require(result.all_committed(), "CUDA batch executor cannot commit a partial result");
  // The coordinator calls this only after scheduler/KV commit. Keep the
  // receipt pending if native publication fails so reconciliation can inspect
  // the staged request frontier.
  launcher_->commit(dispatch, result, lease);
  request_adapter_.commit_dispatch(dispatch, result);
  pending_receipts_.erase(pending);
}

}  // namespace cubulate::runtime
