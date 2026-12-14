#include "cubulate/runtime/cuda_batch_executor.hpp"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using namespace cubulate::runtime;

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

ExecutionBatchDispatch make_dispatch() {
  ExecutionBatchPlan batch;
  batch.step_id = 1;
  batch.token_budget = 1;
  batch.work_kind = BatchWorkKind::kDecode;
  batch.residency_mode = ResidencyMode::kDevicePreferred;
  batch.kv_cache_format.key_dtype = "int8";
  batch.kv_cache_format.value_dtype = "int8";
  batch.kv_cache_format.head_dim = 128;
  batch.kv_cache_format.kv_head_count = 8;
  batch.kv_cache_format.key_scale_group_size = 32;
  batch.kv_cache_format.value_scale_group_size = 32;
  SequenceBatchPlan sequence;
  sequence.request_id = "artifact-request";
  sequence.sequence_id = 7;
  sequence.prompt_token_count = 1;
  sequence.computed_token_count = 1;
  sequence.num_new_tokens = 1;
  sequence.max_model_tokens = 8;
  sequence.token_ids = {4};
  sequence.positions = {1};
  sequence.kv_block_ids = {9};
  sequence.newly_allocated_kv_block_ids = {9};
  batch.sequences.push_back(std::move(sequence));

  ExecutionPlacement placement;
  placement.backend = "cuda";
  placement.device_profile = "sm86";
  placement.device_index = 0;
  placement.residency_mode = ResidencyMode::kDevicePreferred;
  placement.workspace_bytes = 1024;
  placement.staging_bytes = 256;

  KvOwnership ownership;
  ownership.owner_sequence_id = 7;
  ownership.block_ids = {9};
  ownership.newly_allocated_block_ids = {9};
  ownership.read_token_count = 1;
  ownership.write_token_count = 1;
  ownership.allow_rollback = true;

  const auto identity = ExecutionPlanIdentity::from_compiled_plan(
      11, 22, 33, "w8a8:int8-kv", placement, "cuda-sm86-v1", "decode");
  return ExecutionBatchDispatch::from_batch(
      std::move(batch), placement, {ownership}, "cuda-sm86-v1", "decode", false, true,
      false, 44, identity);
}

enum class Event : std::uint8_t {
  kBind,
  kExecute,
  kRollback,
  kCommit,
};

class RecordingLauncher final : public CudaNativeBatchLauncher {
 public:
  std::vector<Event> events;
  const ExecutionBatchDispatch* bound_dispatch{};
  const ExecutionBatchDispatch* executed_dispatch{};
  const ExecutionBatchDispatch* rolled_back_dispatch{};
  const ExecutionBatchDispatch* committed_dispatch{};
  const ExecutionBatchResult* committed_result{};
  const KvDispatchLease* executed_lease{};
  const KvDispatchLease* rolled_back_lease{};
  const KvDispatchLease* committed_lease{};
  ExecutionBatchResult execute_result;
  std::vector<CudaSessionRequestNativeBinding> native_bindings;

  [[nodiscard]] std::vector<CudaSessionRequestNativeBinding> bind(
      const ExecutionBatchDispatch& dispatch) override {
    events.push_back(Event::kBind);
    bound_dispatch = &dispatch;
    return native_bindings;
  }

  [[nodiscard]] ExecutionBatchResult execute(const ExecutionBatchDispatch& dispatch,
                                              const KvDispatchLease& lease) override {
    events.push_back(Event::kExecute);
    executed_dispatch = &dispatch;
    executed_lease = &lease;
    return execute_result;
  }

  void rollback(const ExecutionBatchDispatch& dispatch,
                const KvDispatchLease& lease) override {
    events.push_back(Event::kRollback);
    rolled_back_dispatch = &dispatch;
    rolled_back_lease = &lease;
  }

  void commit(const ExecutionBatchDispatch& dispatch, const ExecutionBatchResult& result,
              const KvDispatchLease& lease) override {
    events.push_back(Event::kCommit);
    committed_dispatch = &dispatch;
    committed_result = &result;
    committed_lease = &lease;
  }
};

void test_launcher_lifecycle_contract() {
  ExecutionBatchDispatch dispatch;
  KvDispatchLease lease;
  ExecutionBatchResult result;
  RecordingLauncher launcher;
  launcher.execute_result = result;

  const auto bindings = launcher.bind(dispatch);
  const auto executed = launcher.execute(dispatch, lease);
  launcher.commit(dispatch, executed, lease);

  expect(bindings.empty(), "launcher bind did not return its native bindings");
  expect(launcher.events.size() == 3 && launcher.events[0] == Event::kBind &&
             launcher.events[1] == Event::kExecute && launcher.events[2] == Event::kCommit,
         "launcher commit lifecycle order is incorrect");
  expect(launcher.bound_dispatch == &dispatch && launcher.executed_dispatch == &dispatch &&
             launcher.executed_lease == &lease && launcher.committed_dispatch == &dispatch &&
             launcher.committed_result == &executed && launcher.committed_lease == &lease,
         "launcher lifecycle did not preserve dispatch and lease identity");

  launcher.rollback(dispatch, lease);
  expect(launcher.events.back() == Event::kRollback && launcher.rolled_back_dispatch == &dispatch &&
             launcher.rolled_back_lease == &lease,
         "launcher rollback did not receive the original transaction identity");
}

void test_launcher_can_publish_bindings_without_cuda_runtime() {
  ExecutionBatchDispatch dispatch;
  RecordingLauncher launcher;
  CudaSessionRequestNativeBinding binding;
  binding.recurrent_state_identity = 11;
  binding.graph_identity = 12;
  binding.workspace_identity = 13;
  binding.recurrent_state_epoch = 1;
  binding.initialized = true;
  binding.rollback_supported = true;
  launcher.native_bindings.push_back(binding);

  const auto published = launcher.bind(dispatch);
  expect(published.size() == 1 && published.front().graph_identity == 12 &&
             published.front().workspace_identity == 13,
         "launcher did not publish backend binding identities");
}

void test_artifact_admission_happens_before_bind() {
  auto dispatch = make_dispatch();
  RecordingLauncher delegate;
  ArtifactValidatedCudaBatchLauncher launcher(
      delegate, ExecutionArtifact{ExecutionArtifact::kCurrentSchemaVersion,
                                  dispatch.plan_identity,
                                  dispatch.placement,
                                  dispatch.placement.workspace_bytes,
                                  dispatch.placement.staging_bytes,
                                  false});

  const auto bindings = launcher.bind(dispatch);
  expect(bindings.empty(), "artifact launcher changed delegate binding result");
  expect(delegate.events.size() == 1 && delegate.events.front() == Event::kBind,
         "artifact launcher did not delegate a valid dispatch");

  auto stale = dispatch;
  stale.plan_identity.device_profile = "sm90";
  bool rejected = false;
  try {
    (void)launcher.bind(stale);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  expect(rejected, "artifact launcher admitted a stale device identity");
  expect(delegate.events.size() == 1,
         "artifact launcher touched the delegate before rejecting stale identity");
}

}  // namespace

int main() {
  try {
    test_launcher_lifecycle_contract();
    test_launcher_can_publish_bindings_without_cuda_runtime();
    test_artifact_admission_happens_before_bind();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA native batch launcher test failed: " << error.what() << '\n';
    return 1;
  }
}
