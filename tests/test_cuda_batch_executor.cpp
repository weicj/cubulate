#include "cubulate/runtime/cuda_batch_executor.hpp"

#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace cubulate::runtime;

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

ExecutionBatchDispatch make_dispatch(RequestScheduler& scheduler) {
  SchedulerBatchExecutionOptions options;
  options.selection.step_id = 1;
  options.selection.token_budget = 2;
  options.selection.kv_cache_format.key_dtype = "int8";
  options.selection.kv_cache_format.value_dtype = "int8";
  options.selection.kv_cache_format.head_dim = 64;
  options.selection.kv_cache_format.kv_head_count = 4;
  options.selection.kv_cache_format.key_scale_group_size = 32;
  options.selection.kv_cache_format.value_scale_group_size = 32;
  options.placement.backend = "cuda";
  options.placement.device_profile = "contract-sm86";
  options.placement.device_index = 0;
  options.placement.residency_mode = ResidencyMode::kDevicePreferred;
  options.selected_kernel_abi = "cuda-contract-v1";
  options.route = "cuda_contract";
  options.plan_identity = ExecutionPlanIdentity::from_compiled_plan(
      101, 202, 303, "w8a8:int8-kv-v1", options.placement,
      options.selected_kernel_abi, options.route);
  options.allow_rollback = true;
  return scheduler.build_execution_batch_dispatch(options);
}

CudaSessionRequestContext make_cuda_context(const std::string& request_id,
                                            std::uint64_t sequence_id,
                                            const CudaSessionSharedBinding& binding) {
  CudaSessionRequestContext context;
  context.request_id = request_id;
  context.sequence_id = sequence_id;
  context.shared_binding_hash = binding.hash();
  context.native_context_identity = 1000 + sequence_id;
  context.native_kv_identity = 2000 + sequence_id;
  return context;
}

ExecutionBatchResult committed_result(const ExecutionBatchDispatch& dispatch,
                                      const KvDispatchLease& lease) {
  ExecutionBatchResult result;
  result.dispatch_id = dispatch.dispatch_id;
  result.dispatch_hash = dispatch.hash();
  result.lease_id = lease.lease_id;
  for (const auto& sequence : dispatch.batch.sequences) {
    ExecutionSequenceResult item;
    item.request_id = sequence.request_id;
    item.sequence_id = sequence.sequence_id;
    item.status = ExecutionSequenceStatus::kCommitted;
    item.read_token_count = sequence.computed_token_count;
    item.write_token_count = sequence.num_new_tokens;
    item.committed_token_count = sequence.num_new_tokens;
    result.sequences.push_back(std::move(item));
  }
  return result;
}

struct Fixture {
  RequestScheduler scheduler;
  KvBlockAllocator allocator;
  ExecutionBatchDispatch dispatch;
  CudaSessionSharedBinding binding;
  CudaSessionRequestRegistry cuda_registry;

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
        dispatch(build_dispatch()),
        binding(make_binding()),
        cuda_registry(binding) {
    cuda_registry.insert(make_cuda_context("a", 7, binding));
    cuda_registry.insert(make_cuda_context("b", 8, binding));
  }

 private:
  static CudaSessionSharedBinding make_binding() {
    CudaSessionSharedBinding value;
    value.model_path = "fixture.gguf";
    value.device_index = 0;
    value.execution_contract_hash = 11;
    value.execution_route_hash = 13;
    value.validate();
    return value;
  }

  ExecutionBatchDispatch build_dispatch() {
    expect(scheduler.admit(make_request("a", 7)).accepted(), "request a was not admitted");
    expect(scheduler.admit(make_request("b", 8)).accepted(), "request b was not admitted");
    scheduler.begin_prefill("a");
    scheduler.begin_prefill("b");
    scheduler.schedule_tokens("a", {1}, {0});
    scheduler.schedule_tokens("b", {2}, {0});
    scheduler.commit_scheduled_tokens("a");
    scheduler.commit_scheduled_tokens("b");
    scheduler.begin_decode("a");
    scheduler.begin_decode("b");
    scheduler.schedule_tokens("a", {3}, {1});
    scheduler.schedule_tokens("b", {4}, {1});
    const auto first = allocator.reserve(7, 1);
    const auto second = allocator.reserve(8, 1);
    scheduler.set_kv_blocks("a", first.block_ids, first.block_ids);
    scheduler.set_kv_blocks("b", second.block_ids, second.block_ids);
    return ::make_dispatch(scheduler);
  }
};

std::vector<CudaSessionRequestNativeBinding> native_bindings(
    const ExecutionBatchDispatch& dispatch) {
  std::vector<CudaSessionRequestNativeBinding> bindings;
  bindings.reserve(dispatch.batch.sequences.size());
  for (std::size_t index = 0; index < dispatch.batch.sequences.size(); ++index) {
    const auto workspace = dispatch.continuations[index].workspace_identity;
    bindings.push_back({501 + index, 0, workspace, 1, true, true});
  }
  return bindings;
}

class RecordingLauncher final : public CudaNativeBatchLauncher {
 public:
  std::size_t bind_calls{};
  std::size_t execute_calls{};
  std::size_t rollback_calls{};
  std::size_t commit_calls{};
  bool throw_execute{};
  bool throw_commit{};
  std::optional<ExecutionPlanIdentity> expected_identity;

  [[nodiscard]] std::optional<ExecutionPlanIdentity> expected_plan_identity() const override {
    return expected_identity;
  }

  [[nodiscard]] std::vector<CudaSessionRequestNativeBinding> bind(
      const ExecutionBatchDispatch& dispatch) override {
    ++bind_calls;
    return native_bindings(dispatch);
  }

  [[nodiscard]] ExecutionBatchResult execute(const ExecutionBatchDispatch& dispatch,
                                              const KvDispatchLease& lease) override {
    ++execute_calls;
    if (throw_execute) {
      throw std::runtime_error("recording launcher execute failed");
    }
    return committed_result(dispatch, lease);
  }

  void rollback(const ExecutionBatchDispatch&, const KvDispatchLease&) override {
    ++rollback_calls;
  }

  void commit(const ExecutionBatchDispatch&, const ExecutionBatchResult&,
              const KvDispatchLease&) override {
    ++commit_calls;
    if (throw_commit) {
      throw std::runtime_error("recording launcher commit failed");
    }
  }
};

void test_commit_wires_adapter_to_coordinator() {
  Fixture fixture;
  CudaSessionRequestDispatchAdapter adapter(fixture.cuda_registry);
  std::size_t native_calls = 0;
  std::size_t commit_calls = 0;
  CudaCallbackBatchLauncher launcher(
      native_bindings,
      [&native_calls](const auto& dispatch, const auto& lease) {
        ++native_calls;
        return committed_result(dispatch, lease);
      },
      [](const auto&, const auto&) {},
      [&commit_calls](const auto&, const auto&, const auto&) { ++commit_calls; });
  CudaBatchExecutor executor(adapter, launcher);
  ExecutionBatchCoordinator coordinator(fixture.scheduler, fixture.allocator);
  const auto receipt = coordinator.run(fixture.dispatch, executor);
  expect(receipt.committed() && native_calls == 1 && commit_calls == 1 && !executor.pending(),
         "CUDA batch executor did not commit through coordinator");
  expect(fixture.cuda_registry.find(7)->continuation_state.has_value() &&
             fixture.cuda_registry.find(8)->continuation_state.has_value(),
         "CUDA request contexts were not bound");
  expect(fixture.cuda_registry.find(7)->continuation_state->continuation.next_token_position == 2 &&
             fixture.cuda_registry.find(8)->continuation_state->continuation.next_token_position == 2,
         "CUDA request frontiers did not advance atomically");
}

void test_strategy_execute_exception_rolls_back_binding() {
  Fixture fixture;
  CudaSessionRequestDispatchAdapter adapter(fixture.cuda_registry);
  RecordingLauncher launcher;
  launcher.throw_execute = true;
  CudaBatchExecutor executor(adapter, launcher);
  ExecutionBatchCoordinator coordinator(fixture.scheduler, fixture.allocator);
  const auto receipt = coordinator.run(fixture.dispatch, executor);
  expect(!receipt.committed() && !executor.pending() && launcher.bind_calls == 1 &&
             launcher.execute_calls == 1 && launcher.rollback_calls == 1 &&
             launcher.commit_calls == 0,
         "strategy execute failure did not roll back the native transaction");
  expect(!fixture.cuda_registry.find(7)->continuation_state.has_value() &&
             !fixture.cuda_registry.find(8)->continuation_state.has_value(),
         "strategy execute failure left request bindings published");
}

void test_strategy_commit_failure_retains_reconciliation_state() {
  Fixture fixture;
  CudaSessionRequestDispatchAdapter adapter(fixture.cuda_registry);
  RecordingLauncher launcher;
  launcher.throw_commit = true;
  CudaBatchExecutor executor(adapter, launcher);
  ExecutionBatchCoordinator coordinator(fixture.scheduler, fixture.allocator);
  bool reconciliation_required = false;
  try {
    (void)coordinator.run(fixture.dispatch, executor);
  } catch (const std::runtime_error& error) {
    reconciliation_required =
        std::string(error.what()).find("reconciliation required") != std::string::npos;
  }
  expect(reconciliation_required && executor.pending() && launcher.bind_calls == 1 &&
             launcher.execute_calls == 1 && launcher.rollback_calls == 0 &&
             launcher.commit_calls == 1,
         "strategy commit failure did not retain reconciliation state");
}

void test_strategy_identity_mismatch_fails_before_bind() {
  Fixture fixture;
  CudaSessionRequestDispatchAdapter adapter(fixture.cuda_registry);
  RecordingLauncher launcher;
  launcher.expected_identity = fixture.dispatch.plan_identity;
  auto stale_dispatch = fixture.dispatch;
  ++stale_dispatch.plan_identity.compiled_plan_hash;
  stale_dispatch.validate();

  CudaBatchExecutor executor(adapter, launcher);
  ExecutionBatchCoordinator coordinator(fixture.scheduler, fixture.allocator);
  const auto receipt = coordinator.run(stale_dispatch, executor);
  expect(!receipt.committed() && !executor.pending() && launcher.bind_calls == 0 &&
             launcher.execute_calls == 0 && launcher.rollback_calls == 1,
         "stale compiled plan reached native bind");
}

void test_native_exception_rolls_back_binding() {
  Fixture fixture;
  CudaSessionRequestDispatchAdapter adapter(fixture.cuda_registry);
  std::size_t rollback_calls = 0;
  CudaBatchExecutor executor(
      adapter, native_bindings,
      [](const auto&, const auto&) -> ExecutionBatchResult {
        throw std::runtime_error("fake native launch failed");
      },
      [&rollback_calls](const auto&, const auto&) { ++rollback_calls; },
      [](const auto&, const auto&, const auto&) {});
  ExecutionBatchCoordinator coordinator(fixture.scheduler, fixture.allocator);
  const auto receipt = coordinator.run(fixture.dispatch, executor);
  expect(!receipt.committed() && !executor.pending() && rollback_calls == 1,
         "native exception retained a pending CUDA transaction");
  expect(!fixture.cuda_registry.find(7)->continuation_state.has_value() &&
             !fixture.cuda_registry.find(8)->continuation_state.has_value(),
         "native exception did not roll back all request bindings");
}

void test_partial_result_rolls_back_binding() {
  Fixture fixture;
  CudaSessionRequestDispatchAdapter adapter(fixture.cuda_registry);
  std::size_t rollback_calls = 0;
  CudaBatchExecutor executor(
      adapter, native_bindings,
      [](const auto& dispatch, const auto& lease) {
        auto result = committed_result(dispatch, lease);
        result.sequences.back().status = ExecutionSequenceStatus::kRetryable;
        result.sequences.back().committed_token_count = 0;
        result.sequences.back().diagnostic = "retry";
        return result;
      },
      [&rollback_calls](const auto&, const auto&) { ++rollback_calls; },
      [](const auto&, const auto&, const auto&) {});
  ExecutionBatchCoordinator coordinator(fixture.scheduler, fixture.allocator);
  const auto receipt = coordinator.run(fixture.dispatch, executor);
  expect(!receipt.committed() && !executor.pending() && rollback_calls == 1,
         "partial native result was not rolled back");
  expect(!fixture.cuda_registry.find(7)->continuation_state.has_value() &&
             !fixture.cuda_registry.find(8)->continuation_state.has_value(),
         "partial native result left a half-bound batch");
}

void test_binding_factory_failure_uses_native_cleanup_without_receipt() {
  Fixture fixture;
  CudaSessionRequestDispatchAdapter adapter(fixture.cuda_registry);
  std::size_t rollback_calls = 0;
  CudaBatchExecutor executor(
      adapter,
      [](const auto&) -> std::vector<CudaSessionRequestNativeBinding> {
        throw std::runtime_error("fake native binding allocation failed");
      },
      [](const auto&, const auto&) -> ExecutionBatchResult {
        throw std::runtime_error("native execute must not be called");
      },
      [&rollback_calls](const auto&, const auto&) { ++rollback_calls; },
      [](const auto&, const auto&, const auto&) {});
  ExecutionBatchCoordinator coordinator(fixture.scheduler, fixture.allocator);
  const auto receipt = coordinator.run(fixture.dispatch, executor);
  expect(!receipt.committed() && !executor.pending() && rollback_calls == 1,
         "binding factory failure did not run native cleanup");
  expect(!fixture.cuda_registry.find(7)->continuation_state.has_value() &&
             !fixture.cuda_registry.find(8)->continuation_state.has_value(),
         "binding factory failure published request state");
}

void test_native_commit_failure_requires_reconciliation() {
  Fixture fixture;
  CudaSessionRequestDispatchAdapter adapter(fixture.cuda_registry);
  std::size_t rollback_calls = 0;
  std::size_t commit_calls = 0;
  CudaBatchExecutor executor(
      adapter, native_bindings,
      [](const auto& dispatch, const auto& lease) {
        return committed_result(dispatch, lease);
      },
      [&rollback_calls](const auto&, const auto&) { ++rollback_calls; },
      [&commit_calls](const auto&, const auto&, const auto&) {
        ++commit_calls;
        throw std::runtime_error("fake native publication failed");
      });
  ExecutionBatchCoordinator coordinator(fixture.scheduler, fixture.allocator);
  bool reconciliation_required = false;
  try {
    (void)coordinator.run(fixture.dispatch, executor);
  } catch (const std::runtime_error& error) {
    reconciliation_required =
        std::string(error.what()).find("reconciliation required") != std::string::npos;
  }
  expect(reconciliation_required && executor.pending() && rollback_calls == 0 &&
             commit_calls == 1,
         "native commit failure did not retain reconciliation state");
}

void test_disjoint_dispatches_keep_independent_pending_receipts() {
  RequestScheduler scheduler_a([] {
    SchedulerOptions options;
    options.max_resident_requests = 2;
    options.max_queued_requests = 2;
    return options;
  }());
  RequestScheduler scheduler_b([] {
    SchedulerOptions options;
    options.max_resident_requests = 2;
    options.max_queued_requests = 2;
    return options;
  }());
  KvBlockAllocator allocator([] {
    KvBlockAllocatorOptions options;
    options.block_count = 2;
    return options;
  }());
  expect(scheduler_a.admit(make_request("a", 7)).accepted(), "request a was not admitted");
  expect(scheduler_b.admit(make_request("b", 8)).accepted(), "request b was not admitted");
  for (auto* scheduler : {&scheduler_a, &scheduler_b}) {
    const auto request_id = scheduler == &scheduler_a ? "a" : "b";
    scheduler->begin_prefill(request_id);
    scheduler->schedule_tokens(request_id, {1}, {0});
    scheduler->commit_scheduled_tokens(request_id);
    scheduler->begin_decode(request_id);
    scheduler->schedule_tokens(request_id, {2}, {1});
  }
  const auto allocation_a = allocator.reserve(7, 1);
  const auto allocation_b = allocator.reserve(8, 1);
  scheduler_a.set_kv_blocks("a", allocation_a.block_ids, allocation_a.block_ids);
  scheduler_b.set_kv_blocks("b", allocation_b.block_ids, allocation_b.block_ids);

  SchedulerBatchExecutionOptions options;
  options.selection.token_budget = 1;
  options.selection.max_requests = 1;
  options.selection.kv_cache_format.key_dtype = "int8";
  options.selection.kv_cache_format.value_dtype = "int8";
  options.selection.kv_cache_format.head_dim = 64;
  options.selection.kv_cache_format.kv_head_count = 4;
  options.selection.kv_cache_format.key_scale_group_size = 32;
  options.selection.kv_cache_format.value_scale_group_size = 32;
  options.placement.backend = "cuda";
  options.placement.device_profile = "contract-sm86";
  options.placement.device_index = 0;
  options.placement.residency_mode = ResidencyMode::kDevicePreferred;
  options.selected_kernel_abi = "cuda-contract-v1";
  options.route = "cuda_contract";
  options.plan_identity = ExecutionPlanIdentity::from_compiled_plan(
      101, 202, 303, "w8a8:int8-kv-v1", options.placement,
      options.selected_kernel_abi, options.route);
  options.allow_rollback = true;
  options.selection.step_id = 31;
  options.dispatch_id = 31;
  options.selection.work_policy = SchedulerBatchWorkPolicy::kDecodeOnly;
  const auto dispatch_a = scheduler_a.build_execution_batch_dispatch(options);
  options.selection.step_id = 32;
  options.dispatch_id = 32;
  const auto dispatch_b = scheduler_b.build_execution_batch_dispatch(options);

  CudaSessionSharedBinding binding;
  binding.model_path = "fixture.gguf";
  binding.device_index = 0;
  binding.execution_contract_hash = 11;
  binding.execution_route_hash = 13;
  binding.validate();
  CudaSessionRequestRegistry registry(binding);
  registry.insert(make_cuda_context("a", 7, binding));
  registry.insert(make_cuda_context("b", 8, binding));
  CudaSessionRequestDispatchAdapter adapter(registry);
  RecordingLauncher launcher;
  CudaBatchExecutor executor(adapter, launcher);

  auto lease_a = allocator.prepare(dispatch_a);
  const auto result_a = executor.execute(dispatch_a, lease_a);
  auto lease_b = allocator.prepare(dispatch_b);
  const auto result_b = executor.execute(dispatch_b, lease_b);
  expect(executor.pending_count() == 2,
         "executor did not retain both disjoint lease receipts");

  executor.rollback(dispatch_a, lease_a);
  allocator.rollback(lease_a);
  expect(executor.pending_count() == 1 &&
             !registry.find(7)->continuation_state.has_value() &&
             registry.find(8)->continuation_state.has_value(),
         "rolling back one dispatch changed the other pending request");

  allocator.commit(lease_b);
  executor.commit(dispatch_b, result_b, lease_b);
  scheduler_b.commit_execution_batch(dispatch_b, result_b);
  expect(executor.pending_count() == 0 &&
             !registry.find(7)->continuation_state.has_value() &&
             registry.find(8)->continuation_state->continuation.next_token_position == 2,
         "committing the surviving dispatch did not finalize only its request");
}

}  // namespace

int main() {
  try {
    test_commit_wires_adapter_to_coordinator();
    test_strategy_execute_exception_rolls_back_binding();
    test_strategy_commit_failure_retains_reconciliation_state();
    test_strategy_identity_mismatch_fails_before_bind();
    test_native_exception_rolls_back_binding();
    test_partial_result_rolls_back_binding();
    test_binding_factory_failure_uses_native_cleanup_without_receipt();
    test_native_commit_failure_requires_reconciliation();
    test_disjoint_dispatches_keep_independent_pending_receipts();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA batch executor test failed: " << error.what() << '\n';
    return 1;
  }
}
