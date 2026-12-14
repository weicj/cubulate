#include "cubulate/runtime/execution_coordinator.hpp"

#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using cubulate::runtime::ExecutionBatchDispatch;
using cubulate::runtime::ExecutionBatchExecutor;
using cubulate::runtime::ExecutionBatchCoordinator;
using cubulate::runtime::ExecutionBatchKvStorage;
using cubulate::runtime::ExecutionBatchKvStorageIndeterminate;
using cubulate::runtime::ExecutionBatchResult;
using cubulate::runtime::ExecutionBatchRunReceipt;
using cubulate::runtime::ExecutionSequenceResult;
using cubulate::runtime::ExecutionSequenceStatus;
using cubulate::runtime::KvBlockAllocator;
using cubulate::runtime::KvBlockAllocatorOptions;
using cubulate::runtime::KvCacheFormat;
using cubulate::runtime::KvDispatchLease;
using cubulate::runtime::HostRequestContextRegistry;
using cubulate::runtime::RequestContextCoordinator;
using cubulate::runtime::RequestContextSnapshot;
using cubulate::runtime::RequestScheduler;
using cubulate::runtime::RequestState;
using cubulate::runtime::SchedulerBatchExecutionOptions;
using cubulate::runtime::SchedulerOptions;
using cubulate::runtime::ResidencyMode;

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

RequestState make_request(std::string request_id, std::uint64_t sequence_id) {
  RequestState request;
  request.request_id = std::move(request_id);
  request.sequence_id = sequence_id;
  request.progress.prompt_token_count = 1;
  request.progress.max_model_tokens = 8;
  return request;
}

KvCacheFormat make_kv_format() {
  KvCacheFormat format;
  format.key_dtype = "int8";
  format.value_dtype = "int8";
  format.head_dim = 64;
  format.kv_head_count = 4;
  format.key_scale_group_size = 32;
  format.value_scale_group_size = 32;
  return format;
}

SchedulerBatchExecutionOptions make_options() {
  SchedulerBatchExecutionOptions options;
  options.selection.step_id = 4;
  options.selection.token_budget = 2;
  options.selection.kv_cache_format = make_kv_format();
  options.placement.backend = "host";
  options.placement.device_profile = "reference";
  options.placement.device_index = -1;
  options.placement.residency_mode = ResidencyMode::kHostPreferred;
  options.selected_kernel_abi = "reference-v1";
  options.route = "host_reference";
  options.allow_rollback = true;
  return options;
}

ExecutionBatchResult make_committed_result(const ExecutionBatchDispatch& dispatch,
                                           const KvDispatchLease& lease) {
  ExecutionBatchResult result;
  result.dispatch_id = dispatch.dispatch_id;
  result.dispatch_hash = dispatch.hash();
  result.lease_id = lease.lease_id;
  for (const auto& sequence : dispatch.batch.sequences) {
    ExecutionSequenceResult sequence_result;
    sequence_result.request_id = sequence.request_id;
    sequence_result.sequence_id = sequence.sequence_id;
    sequence_result.status = ExecutionSequenceStatus::kCommitted;
    sequence_result.read_token_count = sequence.computed_token_count;
    sequence_result.write_token_count = sequence.num_new_tokens;
    sequence_result.committed_token_count = sequence.num_new_tokens;
    result.sequences.push_back(std::move(sequence_result));
  }
  return result;
}

class CommittingExecutor final : public ExecutionBatchExecutor {
 public:
  ExecutionBatchResult execute(const ExecutionBatchDispatch& dispatch,
                               const KvDispatchLease& lease) override {
    return make_committed_result(dispatch, lease);
  }
};

class RetryableExecutor final : public ExecutionBatchExecutor {
 public:
  ExecutionBatchResult execute(const ExecutionBatchDispatch& dispatch,
                               const KvDispatchLease& lease) override {
    auto result = make_committed_result(dispatch, lease);
    result.sequences.front().status = ExecutionSequenceStatus::kRetryable;
    result.sequences.front().committed_token_count = 0;
    result.sequences.front().diagnostic = "temporary workspace pressure";
    return result;
  }
};

class ThrowingExecutor final : public ExecutionBatchExecutor {
 public:
  ExecutionBatchResult execute(const ExecutionBatchDispatch&, const KvDispatchLease&) override {
    throw std::runtime_error("backend launch failed");
  }
};

class TransactionalExecutor final : public ExecutionBatchExecutor {
 public:
  explicit TransactionalExecutor(bool throw_after_staging = false)
      : throw_after_staging_(throw_after_staging) {}

  ExecutionBatchResult execute(const ExecutionBatchDispatch& dispatch,
                               const KvDispatchLease& lease) override {
    staged_ = true;
    if (throw_after_staging_) {
      throw std::runtime_error("transactional executor launch failed");
    }
    return make_committed_result(dispatch, lease);
  }

  void rollback(const ExecutionBatchDispatch&, const KvDispatchLease&) override {
    expect(staged_, "executor rollback was called before execute staging");
    staged_ = false;
    ++rollback_count_;
  }

  void commit(const ExecutionBatchDispatch&, const ExecutionBatchResult&,
              const KvDispatchLease&) override {
    expect(staged_, "executor commit was called before execute staging");
    staged_ = false;
    ++commit_count_;
  }

  [[nodiscard]] bool staged() const noexcept { return staged_; }
  [[nodiscard]] std::size_t commit_count() const noexcept { return commit_count_; }
  [[nodiscard]] std::size_t rollback_count() const noexcept { return rollback_count_; }

 private:
  bool throw_after_staging_{};
  bool staged_{};
  std::size_t commit_count_{};
  std::size_t rollback_count_{};
};

class CancelingExecutor final : public ExecutionBatchExecutor {
 public:
  explicit CancelingExecutor(RequestScheduler& scheduler) : scheduler_(scheduler) {}

  ExecutionBatchResult execute(const ExecutionBatchDispatch& dispatch,
                               const KvDispatchLease& lease) override {
    scheduler_.cancel("a", "client canceled during execution");
    return make_committed_result(dispatch, lease);
  }

 private:
  RequestScheduler& scheduler_;
};

class RecordingKvStorage final : public ExecutionBatchKvStorage {
 public:
  enum class Failure { kNone, kPrepare, kIndeterminatePrepare, kRollback, kCommit };

  explicit RecordingKvStorage(Failure failure = Failure::kNone) : failure_(failure) {}

  void prepare_for_execution(const ExecutionBatchDispatch& dispatch,
                             const KvDispatchLease& lease) override {
    if (failure_ == Failure::kPrepare) {
      throw std::runtime_error("device KV prepare failed");
    }
    if (failure_ == Failure::kIndeterminatePrepare) {
      throw ExecutionBatchKvStorageIndeterminate("device KV cleanup failed");
    }
    expect(!prepared_, "device KV storage was prepared twice");
    expect(dispatch.hash() == lease.dispatch_hash, "device KV binding lost dispatch identity");
    prepared_ = true;
    events_.push_back("prepare");
  }

  void commit(const KvDispatchLease& lease) override {
    if (failure_ == Failure::kCommit) {
      throw std::runtime_error("device KV commit failed");
    }
    expect(prepared_, "device KV commit did not follow prepare");
    expect(lease.state == KvDispatchLease::State::kCommitted,
           "device KV commit observed an uncommitted host lease");
    prepared_ = false;
    events_.push_back("commit");
  }

  void rollback(const KvDispatchLease& lease) override {
    if (failure_ == Failure::kRollback) {
      throw std::runtime_error("device KV rollback failed");
    }
    expect(prepared_, "device KV rollback did not follow prepare");
    expect(lease.state == KvDispatchLease::State::kPrepared,
           "device KV rollback observed a finalized host lease");
    prepared_ = false;
    events_.push_back("rollback");
  }

  [[nodiscard]] bool prepared() const noexcept { return prepared_; }
  [[nodiscard]] const std::vector<std::string>& events() const noexcept { return events_; }

 private:
  Failure failure_;
  bool prepared_{};
  std::vector<std::string> events_;
};

struct Fixture {
  RequestScheduler scheduler;
  KvBlockAllocator allocator;
  ExecutionBatchDispatch dispatch;

  Fixture()
      : scheduler([] {
          SchedulerOptions options;
          options.max_resident_requests = 2;
          options.max_queued_requests = 2;
          return options;
        }()),
        allocator([] {
          KvBlockAllocatorOptions options;
          options.block_count = 2;
          return options;
        }()),
        dispatch(build()) {}

 private:
  ExecutionBatchDispatch build() {
    expect(scheduler.admit(make_request("a", 7)).accepted(),
           "coordinator fixture did not admit request a");
    expect(scheduler.admit(make_request("b", 8)).accepted(),
           "coordinator fixture did not admit request b");
    scheduler.begin_prefill("a");
    scheduler.begin_prefill("b");
    scheduler.schedule_tokens("a", {1}, {0});
    scheduler.schedule_tokens("b", {2}, {0});
    const auto first = allocator.reserve(7, 1);
    const auto second = allocator.reserve(8, 1);
    scheduler.set_kv_blocks("a", first.block_ids, first.block_ids);
    scheduler.set_kv_blocks("b", second.block_ids, second.block_ids);
    return scheduler.build_execution_batch_dispatch(make_options());
  }
};

HostRequestContextRegistry make_context_registry(const ExecutionBatchDispatch& dispatch) {
  HostRequestContextRegistry registry;
  for (std::size_t index = 0; index < dispatch.batch.sequences.size(); ++index) {
    const auto& sequence = dispatch.batch.sequences[index];
    RequestContextSnapshot context;
    context.request_id = sequence.request_id;
    context.sequence_id = sequence.sequence_id;
    context.continuation = dispatch.continuations[index];
    context.hydrated = false;
    context.validate();
    registry.insert(std::move(context));
  }
  return registry;
}

void test_commit_path_is_atomic() {
  Fixture fixture;
  ExecutionBatchCoordinator coordinator(fixture.scheduler, fixture.allocator);
  CommittingExecutor executor;
  const auto receipt = coordinator.run(fixture.dispatch, executor);
  expect(receipt.committed(), "committing executor did not commit receipt");
  expect(receipt.result.all_committed(), "commit receipt contains non-committed result");
  expect(fixture.scheduler.request("a").progress.computed_token_count == 1 &&
             fixture.scheduler.request("b").progress.computed_token_count == 1,
         "coordinator did not commit all scheduler progress");
  expect(fixture.allocator.committed_block_count() == 2 &&
             fixture.allocator.reserved_block_count() == 0,
         "coordinator did not commit all KV blocks");
  expect(fixture.scheduler.request("a").newly_allocated_kv_block_ids.empty() &&
             fixture.scheduler.request("b").newly_allocated_kv_block_ids.empty(),
         "committed KV blocks retained the one-step allocation marker");

  fixture.scheduler.begin_decode("a");
  fixture.scheduler.begin_decode("b");
  fixture.scheduler.schedule_tokens("a", {3}, {1});
  fixture.scheduler.schedule_tokens("b", {4}, {1});
  const auto next_dispatch = fixture.scheduler.build_execution_batch_dispatch(make_options());
  expect(coordinator.run(next_dispatch, executor).committed(),
         "committed KV blocks could not be reused in the next decode step");
  expect(fixture.allocator.committed_block_count() == 2,
         "next decode step changed existing KV ownership");
}

void test_retry_path_rolls_back_without_scheduler_mutation() {
  Fixture fixture;
  ExecutionBatchCoordinator coordinator(fixture.scheduler, fixture.allocator);
  RetryableExecutor executor;
  const auto receipt = coordinator.run(fixture.dispatch, executor);
  expect(!receipt.committed(), "retryable executor was marked committed");
  expect(fixture.scheduler.request("a").progress.computed_token_count == 0 &&
             fixture.scheduler.request("b").progress.computed_token_count == 0,
         "retryable result changed scheduler progress");
  expect(fixture.allocator.free_block_count() == 2 &&
             fixture.allocator.reserved_block_count() == 0,
         "retryable result leaked KV reservations");
  expect(fixture.scheduler.request("a").kv_block_ids.empty() &&
             fixture.scheduler.request("b").kv_block_ids.empty(),
         "retryable result left scheduler references to freed KV blocks");
  expect(fixture.scheduler.request("a").scheduled_token_ids.size() == 1 &&
             fixture.scheduler.request("b").scheduled_token_ids.size() == 1,
         "retryable result lost the scheduled token inputs");

  const auto first = fixture.allocator.reserve(7, 1);
  const auto second = fixture.allocator.reserve(8, 1);
  fixture.scheduler.set_kv_blocks("a", first.block_ids, first.block_ids);
  fixture.scheduler.set_kv_blocks("b", second.block_ids, second.block_ids);
  const auto retry_dispatch = fixture.scheduler.build_execution_batch_dispatch(make_options());
  CommittingExecutor committing_executor;
  expect(coordinator.run(retry_dispatch, committing_executor).committed(),
         "a rolled-back request could not be retried with fresh KV reservations");
}

void test_backend_exception_becomes_failed_receipt_and_rolls_back() {
  Fixture fixture;
  ExecutionBatchCoordinator coordinator(fixture.scheduler, fixture.allocator);
  ThrowingExecutor executor;
  const auto receipt = coordinator.run(fixture.dispatch, executor);
  expect(!receipt.committed(), "throwing executor was marked committed");
  expect(receipt.failure_diagnostic.find("backend launch failed") != std::string::npos,
         "backend failure diagnostic was lost");
  expect(fixture.scheduler.request("a").progress.computed_token_count == 0 &&
             fixture.scheduler.request("b").progress.computed_token_count == 0,
         "backend exception changed scheduler progress");
  expect(fixture.allocator.free_block_count() == 2,
         "backend exception leaked KV reservations");
  expect(fixture.scheduler.request("a").kv_block_ids.empty() &&
             fixture.scheduler.request("b").kv_block_ids.empty(),
         "backend exception left scheduler references to freed KV blocks");
}

void test_executor_state_hooks_follow_coordinator_transaction() {
  Fixture committed_fixture;
  ExecutionBatchCoordinator committed_coordinator(committed_fixture.scheduler,
                                                   committed_fixture.allocator);
  TransactionalExecutor committed_executor;
  expect(committed_coordinator.run(committed_fixture.dispatch, committed_executor).committed(),
         "transactional executor commit path did not commit");
  expect(!committed_executor.staged() && committed_executor.commit_count() == 1 &&
             committed_executor.rollback_count() == 0,
         "executor commit hook ordering was incorrect");

  Fixture failed_fixture;
  ExecutionBatchCoordinator failed_coordinator(failed_fixture.scheduler,
                                                failed_fixture.allocator);
  TransactionalExecutor failed_executor(true);
  const auto receipt = failed_coordinator.run(failed_fixture.dispatch, failed_executor);
  expect(!receipt.committed(), "throwing transactional executor was marked committed");
  expect(!failed_executor.staged() && failed_executor.commit_count() == 0 &&
             failed_executor.rollback_count() == 1,
         "executor rollback hook did not clear staged state");
}

void test_request_context_hook_commits_with_dual_request_batch() {
  Fixture fixture;
  auto registry = make_context_registry(fixture.dispatch);
  RequestContextCoordinator context_coordinator(registry);
  ExecutionBatchCoordinator coordinator(fixture.scheduler, fixture.allocator, nullptr,
                                         &context_coordinator);
  CommittingExecutor executor;

  const auto receipt = coordinator.run(fixture.dispatch, executor);
  expect(receipt.committed(), "context-aware dual-request batch did not commit");
  expect(registry.find(7)->snapshot().hydrated && registry.find(8)->snapshot().hydrated,
         "context-aware commit published only part of the batch");
  expect(registry.find(7)->snapshot().context_revision == 1 &&
             registry.find(8)->snapshot().context_revision == 1,
         "context-aware commit did not advance both context revisions");

  fixture.scheduler.begin_decode("a");
  fixture.scheduler.begin_decode("b");
  fixture.scheduler.schedule_tokens("a", {3}, {1});
  fixture.scheduler.schedule_tokens("b", {4}, {1});
  const auto next_dispatch = fixture.scheduler.build_execution_batch_dispatch(make_options());
  expect(coordinator.run(next_dispatch, executor).committed(),
         "context-aware coordinator could not advance to the next decode step");
  expect(registry.find(7)->snapshot().context_revision == 2 &&
             registry.find(8)->snapshot().context_revision == 2 &&
             registry.find(7)->snapshot().continuation.next_token_position == 2 &&
             registry.find(8)->snapshot().continuation.next_token_position == 2,
         "context frontier did not follow the committed scheduler progress");
}

void test_request_context_hook_rolls_back_on_executor_failure_and_reuses() {
  Fixture fixture;
  auto registry = make_context_registry(fixture.dispatch);
  const auto before_first = registry.find(7)->snapshot().debug_json();
  const auto before_second = registry.find(8)->snapshot().debug_json();
  RequestContextCoordinator context_coordinator(registry);
  ExecutionBatchCoordinator coordinator(fixture.scheduler, fixture.allocator, nullptr,
                                         &context_coordinator);
  ThrowingExecutor throwing_executor;

  const auto failure = coordinator.run(fixture.dispatch, throwing_executor);
  expect(!failure.committed(), "context-aware executor failure was marked committed");
  expect(registry.find(7)->snapshot().debug_json() == before_first &&
             registry.find(8)->snapshot().debug_json() == before_second,
         "executor failure left a staged request context behind");

  const auto first = fixture.allocator.reserve(7, 1);
  const auto second = fixture.allocator.reserve(8, 1);
  fixture.scheduler.set_kv_blocks("a", first.block_ids, first.block_ids);
  fixture.scheduler.set_kv_blocks("b", second.block_ids, second.block_ids);
  const auto retry_dispatch = fixture.scheduler.build_execution_batch_dispatch(make_options());
  CommittingExecutor committing_executor;
  expect(coordinator.run(retry_dispatch, committing_executor).committed(),
         "context-aware coordinator could not be reused after rollback");
}

void test_cancellation_cleans_only_rolled_back_blocks() {
  Fixture fixture;
  ExecutionBatchCoordinator coordinator(fixture.scheduler, fixture.allocator);
  CancelingExecutor executor(fixture.scheduler);
  const auto receipt = coordinator.run(fixture.dispatch, executor);
  expect(!receipt.committed(), "stale scheduler snapshot was committed");
  expect(fixture.scheduler.request("a").lifecycle == cubulate::runtime::RequestLifecycle::kCanceled,
         "executor-side cancellation was lost");
  expect(fixture.scheduler.request("a").kv_block_ids.empty() &&
             fixture.scheduler.request("b").kv_block_ids.empty(),
         "cancellation left references to rolled-back KV blocks");
  expect(fixture.allocator.free_block_count() == 2,
         "cancellation leaked KV reservations");
}

void test_device_kv_storage_follows_host_transaction() {
  Fixture fixture;
  RecordingKvStorage storage;
  ExecutionBatchCoordinator coordinator(fixture.scheduler, fixture.allocator, &storage);
  CommittingExecutor executor;
  const auto receipt = coordinator.run(fixture.dispatch, executor);
  expect(receipt.committed(), "device KV commit path did not commit receipt");
  expect(!storage.prepared(), "device KV storage retained a committed lease");
  expect(storage.events() == std::vector<std::string>{"prepare", "commit"},
         "device KV storage commit ordering changed");
}

void test_device_kv_storage_rolls_back_before_host_ledger() {
  Fixture fixture;
  RecordingKvStorage storage;
  ExecutionBatchCoordinator coordinator(fixture.scheduler, fixture.allocator, &storage);
  RetryableExecutor executor;
  const auto receipt = coordinator.run(fixture.dispatch, executor);
  expect(!receipt.committed(), "device KV retry path was marked committed");
  expect(!storage.prepared(), "device KV storage retained a rolled-back lease");
  expect(storage.events() == std::vector<std::string>{"prepare", "rollback"},
         "device KV storage rollback ordering changed");
  expect(fixture.allocator.free_block_count() == 2,
         "device KV retry leaked host KV blocks");
}

void test_device_kv_prepare_failure_rolls_back_host_ledger() {
  Fixture fixture;
  RecordingKvStorage storage(RecordingKvStorage::Failure::kPrepare);
  ExecutionBatchCoordinator coordinator(fixture.scheduler, fixture.allocator, &storage);
  CommittingExecutor executor;
  const auto receipt = coordinator.run(fixture.dispatch, executor);
  expect(!receipt.committed(), "device KV prepare failure was marked committed");
  expect(receipt.failure_diagnostic.find("device KV prepare failed") != std::string::npos,
         "device KV prepare failure was not reported");
  expect(fixture.allocator.free_block_count() == 2,
         "device KV prepare failure leaked host KV blocks");
}

void test_device_kv_rollback_failure_retains_host_lease() {
  Fixture fixture;
  RecordingKvStorage storage(RecordingKvStorage::Failure::kRollback);
  ExecutionBatchCoordinator coordinator(fixture.scheduler, fixture.allocator, &storage);
  ThrowingExecutor executor;
  bool failed = false;
  try {
    (void)coordinator.run(fixture.dispatch, executor);
  } catch (const std::runtime_error& error) {
    failed = std::string(error.what()).find("host lease retained") != std::string::npos;
  }
  expect(failed, "device KV rollback failure was not escalated");
  expect(fixture.allocator.reserved_block_count() == 2,
         "device KV rollback failure freed potentially dirty pages");
  expect(storage.prepared(), "device KV rollback failure lost physical lease ownership");
  expect(fixture.allocator.prepared_lease(1).block_ids.size() == 2,
         "retained host lease cannot be inspected for reconciliation");
}

void test_indeterminate_device_kv_prepare_retains_host_lease() {
  Fixture fixture;
  RecordingKvStorage storage(RecordingKvStorage::Failure::kIndeterminatePrepare);
  ExecutionBatchCoordinator coordinator(fixture.scheduler, fixture.allocator, &storage);
  CommittingExecutor executor;
  bool failed = false;
  try {
    (void)coordinator.run(fixture.dispatch, executor);
  } catch (const std::runtime_error& error) {
    failed = std::string(error.what()).find("host lease retained") != std::string::npos;
  }
  expect(failed, "indeterminate device KV prepare was not escalated");
  expect(fixture.allocator.reserved_block_count() == 2,
         "indeterminate device KV prepare freed potentially unsafe pages");
  expect(fixture.allocator.prepared_lease(1).block_ids.size() == 2,
         "indeterminate physical state lost its host recovery handle");
}

void test_device_kv_commit_failure_requires_reconciliation() {
  Fixture fixture;
  RecordingKvStorage storage(RecordingKvStorage::Failure::kCommit);
  ExecutionBatchCoordinator coordinator(fixture.scheduler, fixture.allocator, &storage);
  CommittingExecutor executor;
  bool failed = false;
  try {
    (void)coordinator.run(fixture.dispatch, executor);
  } catch (const std::runtime_error& error) {
    failed = std::string(error.what()).find("reconciliation required") != std::string::npos;
  }
  expect(failed, "device KV commit failure was not escalated");
  expect(fixture.allocator.committed_block_count() == 2,
         "device KV commit failure silently rolled back committed host pages");
}

}  // namespace

int main() {
  try {
    test_commit_path_is_atomic();
    test_retry_path_rolls_back_without_scheduler_mutation();
    test_backend_exception_becomes_failed_receipt_and_rolls_back();
    test_executor_state_hooks_follow_coordinator_transaction();
    test_request_context_hook_commits_with_dual_request_batch();
    test_request_context_hook_rolls_back_on_executor_failure_and_reuses();
    test_cancellation_cleans_only_rolled_back_blocks();
    test_device_kv_storage_follows_host_transaction();
    test_device_kv_storage_rolls_back_before_host_ledger();
    test_device_kv_prepare_failure_rolls_back_host_ledger();
    test_device_kv_rollback_failure_retains_host_lease();
    test_indeterminate_device_kv_prepare_retains_host_lease();
    test_device_kv_commit_failure_requires_reconciliation();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Execution coordinator contract test failed: " << error.what() << '\n';
    return 1;
  }
}
