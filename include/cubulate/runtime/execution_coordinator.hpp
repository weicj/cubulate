#pragma once

#include <cstdint>
#include <string>

#include "cubulate/runtime/execution_kv_storage.hpp"
#include "cubulate/runtime/execution_result.hpp"
#include "cubulate/runtime/kv_block_allocator.hpp"
#include "cubulate/runtime/request_context_coordinator.hpp"
#include "cubulate/runtime/request_scheduler.hpp"

namespace cubulate::runtime {

// Backend implementations provide only the model/device work. Ownership,
// result validation and rollback stay in ExecutionBatchCoordinator.
class ExecutionBatchExecutor {
 public:
  virtual ~ExecutionBatchExecutor() = default;

  [[nodiscard]] virtual ExecutionBatchResult execute(
      const ExecutionBatchDispatch& dispatch, const KvDispatchLease& lease) = 0;

  // Executors may stage mutable backend state during execute(). The
  // coordinator calls rollback() for every non-committed run, including
  // scheduler/allocator validation failures, and commit() only after the
  // scheduler has accepted the receipt. Stateless executors keep the default
  // no-op hooks.
  virtual void rollback(const ExecutionBatchDispatch& dispatch,
                        const KvDispatchLease& lease) {
    (void)dispatch;
    (void)lease;
  }
  virtual void commit(const ExecutionBatchDispatch& dispatch,
                      const ExecutionBatchResult& result,
                      const KvDispatchLease& lease) {
    (void)dispatch;
    (void)result;
    (void)lease;
  }
};

enum class ExecutionBatchCommitState : std::uint8_t {
  kCommitted = 0,
  kRolledBack = 1,
};

struct ExecutionBatchRunReceipt {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  ExecutionBatchCommitState commit_state{ExecutionBatchCommitState::kRolledBack};
  ExecutionBatchResult result;
  std::string failure_diagnostic;

  void validate(const ExecutionBatchDispatch& dispatch) const;
  [[nodiscard]] bool committed() const noexcept {
    return commit_state == ExecutionBatchCommitState::kCommitted;
  }
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
};

// Coordinates one immutable scheduler dispatch with one allocator lease and
// one backend executor. The scheduler is changed only after the full result
// receipt and all current request snapshots have passed validation.
class ExecutionBatchCoordinator {
 public:
  ExecutionBatchCoordinator(RequestScheduler& scheduler, KvBlockAllocator& allocator,
                            ExecutionBatchKvStorage* kv_storage = nullptr,
                            RequestContextCoordinator* context_coordinator = nullptr)
      : scheduler_(scheduler),
        allocator_(allocator),
        kv_storage_(kv_storage),
        context_coordinator_(context_coordinator) {}

  [[nodiscard]] ExecutionBatchRunReceipt run(const ExecutionBatchDispatch& dispatch,
                                              ExecutionBatchExecutor& executor);

 private:
  [[nodiscard]] ExecutionBatchResult make_failure_result(
      const ExecutionBatchDispatch& dispatch, std::uint64_t lease_id,
      const std::string& diagnostic) const;

  RequestScheduler& scheduler_;
  KvBlockAllocator& allocator_;
  ExecutionBatchKvStorage* kv_storage_{};
  RequestContextCoordinator* context_coordinator_{};
};

[[nodiscard]] const char* execution_batch_commit_state_name(
    ExecutionBatchCommitState state) noexcept;
[[nodiscard]] std::string to_debug_json(const ExecutionBatchRunReceipt& value);

}  // namespace cubulate::runtime
