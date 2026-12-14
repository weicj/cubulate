#pragma once

#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <vector>

#include "cubulate/runtime/cuda_session.hpp"
#include "cubulate/runtime/execution_artifact.hpp"
#include "cubulate/runtime/execution_coordinator.hpp"

namespace cubulate::runtime {

// Backend-owned callbacks are the only native execution seam. They may capture
// CUDA streams, device buffers and model runners, but those objects never cross
// the scheduler/coordinator API.
using CudaNativeBindingFactory = std::function<std::vector<CudaSessionRequestNativeBinding>(
    const ExecutionBatchDispatch& dispatch)>;
using CudaNativeBatchExecute = std::function<ExecutionBatchResult(
    const ExecutionBatchDispatch& dispatch, const KvDispatchLease& lease)>;
// Native execution may have already mutated device-resident recurrent/KV state
// when the callback returns a partial result or throws. The backend must use
// this hook to restore or invalidate that state before logical rollback.
using CudaNativeBatchRollback = std::function<void(
    const ExecutionBatchDispatch& dispatch, const KvDispatchLease& lease)>;
using CudaNativeBatchCommit = std::function<void(
    const ExecutionBatchDispatch& dispatch, const ExecutionBatchResult& result,
    const KvDispatchLease& lease)>;

// Backend-owned native launch strategy.  The strategy may retain a prepared
// model, CUDA stream, graph cache, paged-KV materializer and workspace ledger;
// none of those objects cross the scheduler/coordinator boundary.  Binding
// identities are published through CudaSessionRequestDispatchAdapter only
// after this strategy has staged the native resources.
class CudaNativeBatchLauncher {
 public:
  virtual ~CudaNativeBatchLauncher() = default;

  // A production launcher may expose the immutable compiled artifact it has
  // prepared.  The executor compares this identity with each dispatch before
  // bind() can stage native state.  Returning nullopt preserves the source
  // compatibility of callback and legacy launchers while they migrate.
  [[nodiscard]] virtual std::optional<ExecutionPlanIdentity> expected_plan_identity() const {
    return std::nullopt;
  }

  // Optional backend-side admission check. A real launcher should compare
  // dispatch.plan_identity with the compiled artifact/graph it owns before
  // staging any request bindings. The default keeps legacy callback launchers
  // source-compatible while they migrate to explicit plan identities.
  virtual void validate_dispatch(const ExecutionBatchDispatch& dispatch) const;

  [[nodiscard]] virtual std::vector<CudaSessionRequestNativeBinding> bind(
      const ExecutionBatchDispatch& dispatch) = 0;
  [[nodiscard]] virtual ExecutionBatchResult execute(const ExecutionBatchDispatch& dispatch,
                                                      const KvDispatchLease& lease) = 0;
  virtual void rollback(const ExecutionBatchDispatch& dispatch,
                        const KvDispatchLease& lease) = 0;
  virtual void commit(const ExecutionBatchDispatch& dispatch,
                      const ExecutionBatchResult& result,
                      const KvDispatchLease& lease) = 0;
};

// Admission decorator for production launchers. It makes the artifact check
// unskippable at the CUDA executor boundary while preserving the underlying
// launcher's ownership of streams, graphs, workspaces and request state.
class ArtifactValidatedCudaBatchLauncher final : public CudaNativeBatchLauncher {
 public:
  ArtifactValidatedCudaBatchLauncher(CudaNativeBatchLauncher& delegate,
                                     ExecutionArtifact artifact);

  void validate_dispatch(const ExecutionBatchDispatch& dispatch) const override;
  [[nodiscard]] std::vector<CudaSessionRequestNativeBinding> bind(
      const ExecutionBatchDispatch& dispatch) override;
  [[nodiscard]] ExecutionBatchResult execute(const ExecutionBatchDispatch& dispatch,
                                              const KvDispatchLease& lease) override;
  void rollback(const ExecutionBatchDispatch& dispatch,
                const KvDispatchLease& lease) override;
  void commit(const ExecutionBatchDispatch& dispatch, const ExecutionBatchResult& result,
              const KvDispatchLease& lease) override;

  [[nodiscard]] const ExecutionArtifact& artifact() const noexcept { return artifact_; }

 private:
  CudaNativeBatchLauncher* delegate_;
  ExecutionArtifact artifact_;
};

// Compatibility adapter for launchers that are still being migrated from the
// original callback bundle.  It is deliberately a strategy object as well,
// so production launchers and test doubles share exactly the same lifecycle.
class CudaCallbackBatchLauncher final : public CudaNativeBatchLauncher {
 public:
  CudaCallbackBatchLauncher(CudaNativeBindingFactory binding_factory,
                            CudaNativeBatchExecute execute,
                            CudaNativeBatchRollback rollback,
                            CudaNativeBatchCommit commit);

  [[nodiscard]] std::vector<CudaSessionRequestNativeBinding> bind(
      const ExecutionBatchDispatch& dispatch) override;
  [[nodiscard]] ExecutionBatchResult execute(const ExecutionBatchDispatch& dispatch,
                                              const KvDispatchLease& lease) override;
  void rollback(const ExecutionBatchDispatch& dispatch,
                const KvDispatchLease& lease) override;
  void commit(const ExecutionBatchDispatch& dispatch, const ExecutionBatchResult& result,
              const KvDispatchLease& lease) override;

 private:
  CudaNativeBindingFactory binding_factory_;
  CudaNativeBatchExecute execute_;
  CudaNativeBatchRollback rollback_;
  CudaNativeBatchCommit commit_;
};

// Transaction adapter between ExecutionBatchCoordinator and request-owned
// CUDA context frontiers. bind_dispatch() happens before native work;
// rollback/commit are invoked by the coordinator only after the corresponding
// executor transaction outcome is known.
class CudaBatchExecutor final : public ExecutionBatchExecutor {
 public:
  CudaBatchExecutor(CudaSessionRequestDispatchAdapter& request_adapter,
                    CudaNativeBatchLauncher& launcher);
  CudaBatchExecutor(CudaSessionRequestDispatchAdapter& request_adapter,
                    CudaNativeBindingFactory binding_factory,
                    CudaNativeBatchExecute execute,
                    CudaNativeBatchRollback rollback,
                    CudaNativeBatchCommit commit);

  [[nodiscard]] ExecutionBatchResult execute(const ExecutionBatchDispatch& dispatch,
                                              const KvDispatchLease& lease) override;
  void rollback(const ExecutionBatchDispatch& dispatch,
                const KvDispatchLease& lease) override;
  void commit(const ExecutionBatchDispatch& dispatch, const ExecutionBatchResult& result,
              const KvDispatchLease& lease) override;

  [[nodiscard]] bool pending() const noexcept { return !pending_receipts_.empty(); }
  [[nodiscard]] std::size_t pending_count() const noexcept { return pending_receipts_.size(); }

 private:
  CudaSessionRequestDispatchAdapter& request_adapter_;
  std::unique_ptr<CudaCallbackBatchLauncher> callback_launcher_;
  CudaNativeBatchLauncher* launcher_;
  // One request batch may remain pending while another disjoint batch is
  // executing. Keying by lease id prevents cross-request rollback/commit and
  // removes the old single-slot executor bottleneck.
  std::map<std::uint64_t, CudaSessionRequestBindingReceipt> pending_receipts_;
};

}  // namespace cubulate::runtime
