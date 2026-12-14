#include "cubulate/runtime/execution_continuation_executor.hpp"

#include <iostream>
#include <stdexcept>
#include <utility>

namespace {

using namespace cubulate::runtime;

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

RequestState make_request() {
  RequestState request;
  request.request_id = "continuation-request";
  request.sequence_id = 31;
  request.progress.prompt_token_count = 0;
  request.progress.max_model_tokens = 16;
  return request;
}

ExecutionBatchDispatch make_dispatch(RequestScheduler& scheduler, std::uint64_t step) {
  SchedulerBatchExecutionOptions options;
  options.selection.step_id = step;
  options.selection.token_budget = 1;
  options.selection.kv_cache_format.key_dtype = "int8";
  options.selection.kv_cache_format.value_dtype = "int8";
  options.selection.kv_cache_format.head_dim = 64;
  options.selection.kv_cache_format.kv_head_count = 4;
  options.placement.backend = "host";
  options.placement.device_profile = "continuation-test";
  options.placement.device_index = -1;
  options.placement.residency_mode = ResidencyMode::kHostPreferred;
  options.selected_kernel_abi = "continuation-test-v1";
  options.route = "host_continuation";
  options.allow_rollback = true;
  return scheduler.build_execution_batch_dispatch(options);
}

ExecutionContinuationStep step_one(const ExecutionBatchDispatch& dispatch, std::size_t index,
                                   const ExecutionContinuationState& current) {
  const auto& sequence = dispatch.batch.sequences[index];
  ExecutionContinuationStep step;
  step.result.request_id = sequence.request_id;
  step.result.sequence_id = sequence.sequence_id;
  step.result.status = ExecutionSequenceStatus::kCommitted;
  step.result.read_token_count = sequence.computed_token_count;
  step.result.write_token_count = sequence.num_new_tokens;
  step.result.committed_token_count = sequence.num_new_tokens;
  step.next_state = current;
  step.next_state.next_token_position += sequence.num_new_tokens;
  step.next_state.kv_visible_length += sequence.num_new_tokens;
  step.next_state.initialized = true;
  step.next_state.recurrent_state_epoch = current.recurrent_state_epoch + 1;
  step.next_state.recurrent_state_identity = current.recurrent_state_identity + 101;
  return step;
}

void test_commit_and_next_frontier() {
  RequestScheduler scheduler;
  expect(scheduler.admit(make_request()).accepted(), "continuation request was not admitted");
  scheduler.begin_decode("continuation-request");
  scheduler.schedule_tokens("continuation-request", {9}, {0});
  auto executor = ContinuationBatchExecutor(step_one);
  KvBlockAllocatorOptions allocator_options;
  allocator_options.block_count = 1;
  KvBlockAllocator allocator(allocator_options);
  const auto allocation = allocator.reserve(31, 1);
  scheduler.set_kv_blocks("continuation-request", allocation.block_ids, allocation.block_ids);
  auto dispatch = make_dispatch(scheduler, 1);
  ExecutionBatchCoordinator coordinator(scheduler, allocator);
  const auto receipt = coordinator.run(dispatch, executor);
  expect(receipt.committed(), "continuation executor did not commit");
  const auto* state = executor.state(31);
  expect(state != nullptr && state->next_token_position == 1 && state->kv_visible_length == 1,
         "continuation executor did not retain the next frontier");

  scheduler.schedule_tokens("continuation-request", {10}, {1});
  const auto next_dispatch = make_dispatch(scheduler, 2);
  const auto next_receipt = coordinator.run(next_dispatch, executor);
  expect(next_receipt.committed(), "continuation executor rejected a matching next frontier");
}

void test_rollback_discards_staged_frontier() {
  RequestScheduler scheduler;
  expect(scheduler.admit(make_request()).accepted(), "rollback request was not admitted");
  scheduler.begin_decode("continuation-request");
  scheduler.schedule_tokens("continuation-request", {9}, {0});
  auto executor = ContinuationBatchExecutor([](const auto& dispatch, std::size_t index,
                                                const auto& current) {
    auto step = step_one(dispatch, index, current);
    step.result.status = ExecutionSequenceStatus::kRetryable;
    step.result.committed_token_count = 0;
    step.result.diagnostic = "retry";
    step.next_state = current;
    return step;
  });
  KvBlockAllocatorOptions allocator_options;
  allocator_options.block_count = 1;
  KvBlockAllocator allocator(allocator_options);
  const auto allocation = allocator.reserve(31, 1);
  scheduler.set_kv_blocks("continuation-request", allocation.block_ids, allocation.block_ids);
  auto dispatch = make_dispatch(scheduler, 1);
  ExecutionBatchCoordinator coordinator(scheduler, allocator);
  const auto receipt = coordinator.run(dispatch, executor);
  expect(!receipt.committed() && executor.state(31) == nullptr,
         "rollback retained a staged continuation frontier");
}

void test_native_rollback_hook_runs_after_step_failure() {
  RequestScheduler scheduler;
  expect(scheduler.admit(make_request()).accepted(), "hook request was not admitted");
  scheduler.begin_decode("continuation-request");
  scheduler.schedule_tokens("continuation-request", {9}, {0});
  KvBlockAllocatorOptions allocator_options;
  allocator_options.block_count = 1;
  KvBlockAllocator allocator(allocator_options);
  const auto allocation = allocator.reserve(31, 1);
  scheduler.set_kv_blocks("continuation-request", allocation.block_ids, allocation.block_ids);
  bool native_rollback = false;
  auto executor = ContinuationBatchExecutor(
      [](const auto&, std::size_t, const auto&) -> ExecutionContinuationStep {
        throw std::runtime_error("native step failed");
      },
      [&native_rollback](const auto&, const auto&) { native_rollback = true; });
  ExecutionBatchCoordinator coordinator(scheduler, allocator);
  const auto receipt = coordinator.run(make_dispatch(scheduler, 1), executor);
  expect(!receipt.committed() && native_rollback,
         "native rollback hook did not run after a step failure");
}

void test_commit_hook_publishes_only_after_coordinator_commit() {
  RequestScheduler scheduler;
  expect(scheduler.admit(make_request()).accepted(), "commit-hook request was not admitted");
  scheduler.begin_decode("continuation-request");
  scheduler.schedule_tokens("continuation-request", {9}, {0});
  KvBlockAllocatorOptions allocator_options;
  allocator_options.block_count = 1;
  KvBlockAllocator allocator(allocator_options);
  const auto allocation = allocator.reserve(31, 1);
  scheduler.set_kv_blocks("continuation-request", allocation.block_ids, allocation.block_ids);
  bool published = false;
  std::uint64_t published_position = 0;
  auto executor = ContinuationBatchExecutor(
      step_one, {}, [&published, &published_position](const auto& state) {
        published = true;
        published_position = state.next_token_position;
      });
  ExecutionBatchCoordinator coordinator(scheduler, allocator);
  const auto receipt = coordinator.run(make_dispatch(scheduler, 1), executor);
  expect(receipt.committed() && published && published_position == 1,
         "continuation commit hook did not publish the committed frontier");
}

void test_single_token_backend_contract() {
  RequestScheduler scheduler;
  expect(scheduler.admit(make_request()).accepted(), "contract request was not admitted");
  scheduler.begin_decode("continuation-request");
  scheduler.schedule_tokens("continuation-request", {9}, {0});
  auto dispatch = make_dispatch(scheduler, 1);
  auto& current = dispatch.continuations.front();
  current.initialized = true;
  current.recurrent_state_identity = 71;
  current.rollback_supported = true;
  dispatch.validate();
  validate_single_token_continuation_dispatch(dispatch, 0, current, "host", -1);

  auto reject = [&](const ExecutionBatchDispatch& candidate,
                    const ExecutionContinuationState& state) {
    bool failed = false;
    try {
      validate_single_token_continuation_dispatch(candidate, 0, state, "host", -1);
    } catch (const std::invalid_argument&) {
      failed = true;
    }
    expect(failed, "single-token backend contract accepted invalid state");
  };
  auto unhydrated = current;
  unhydrated.initialized = false;
  reject(dispatch, unhydrated);
  auto stale = current;
  stale.next_token_position = 1;
  reject(dispatch, stale);
  auto wrong_position = dispatch;
  wrong_position.batch.sequences.front().positions.front() = 1;
  reject(wrong_position, current);
  auto no_rollback = current;
  no_rollback.rollback_supported = false;
  reject(dispatch, no_rollback);
  auto graph_required = dispatch;
  graph_required.graph_required = true;
  reject(graph_required, current);
}

}  // namespace

int main() {
  try {
    test_commit_and_next_frontier();
    test_rollback_discards_staged_frontier();
    test_native_rollback_hook_runs_after_step_failure();
    test_commit_hook_publishes_only_after_coordinator_commit();
    test_single_token_backend_contract();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Continuation executor test failed: " << error.what() << '\n';
    return 1;
  }
}
