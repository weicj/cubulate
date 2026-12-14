#include "cubulate/runtime/cuda_session_native_launcher.hpp"
#include "cubulate/runtime/cuda_session_request_checkpoint.hpp"

#include <cuda_runtime.h>

#include <array>
#include <iostream>
#include <stdexcept>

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
  batch.kv_cache_format.layout = "contiguous_token_major";
  batch.kv_cache_format.key_dtype = "int8";
  batch.kv_cache_format.value_dtype = "int8";
  batch.kv_cache_format.key_scale_group_size = 32;
  batch.kv_cache_format.head_dim = 64;
  batch.kv_cache_format.kv_head_count = 4;

  SequenceBatchPlan sequence;
  sequence.request_id = "native-single";
  sequence.sequence_id = 9;
  sequence.prompt_token_count = 1;
  sequence.computed_token_count = 1;
  sequence.num_new_tokens = 1;
  sequence.max_model_tokens = 8;
  sequence.token_ids = {42};
  sequence.positions = {1};
  sequence.kv_block_ids = {3};
  sequence.newly_allocated_kv_block_ids = {3};
  batch.sequences.push_back(std::move(sequence));

  ExecutionPlacement placement;
  placement.backend = "cuda";
  placement.device_profile = "sm86";
  placement.device_index = 0;
  placement.workspace_bytes = 1024;
  placement.staging_bytes = 256;

  KvOwnership ownership;
  ownership.owner_sequence_id = 9;
  ownership.block_ids = {3};
  ownership.newly_allocated_block_ids = {3};
  ownership.read_token_count = 1;
  ownership.write_token_count = 1;
  ownership.allow_rollback = false;

  return ExecutionBatchDispatch::from_batch(
      std::move(batch), placement, {ownership}, "cuda-session-v1", "decode", false, true,
      false, 77);
}

CudaSessionRequestState make_request_state(const ExecutionBatchDispatch& dispatch) {
  const auto& sequence = dispatch.batch.sequences.front();
  auto continuation = ExecutionContinuationState::from_sequence(sequence);
  continuation.graph_identity = dispatch.continuations.front().graph_identity;
  continuation.workspace_identity = dispatch.continuations.front().workspace_identity;
  continuation.recurrent_state_identity = 101;
  continuation.recurrent_state_epoch = 1;
  continuation.initialized = true;
  continuation.rollback_supported = false;

  CudaSessionRequestState state;
  state.hydrate(std::move(continuation), 202, 101,
                dispatch.continuations.front().graph_identity,
                dispatch.continuations.front().workspace_identity, false);
  return state;
}

void bind_session_owner(PreparedCudaSession& session,
                        const CudaSessionRequestState& request_state) {
  CudaSessionSharedBinding shared_binding;
  shared_binding.model_path = "fixture.gguf";
  shared_binding.device_index = 0;
  shared_binding.execution_route_hash = 1;
  shared_binding.validate();
  session.shared_binding = shared_binding;
  session.request_context().shared_binding_hash = shared_binding.hash();
  session.request_id = request_state.continuation.request_id;
  session.sequence_id = request_state.continuation.sequence_id;
  session.model.options.device_index = 0;
  session.native_context_identity = 303;
  session.native_kv_identity = request_state.native_kv_identity;
}

void test_single_request_admission_and_binding() {
  const auto dispatch = make_dispatch();
  auto request_state = make_request_state(dispatch);
  PreparedCudaSession session;
  bind_session_owner(session, request_state);
  CudaSessionGreedyDecodeOptions options;
  CudaSessionNativeBatchLauncher launcher(session, request_state, options);

  launcher.validate_dispatch(dispatch);
  const auto bindings = launcher.bind(dispatch);
  expect(bindings.size() == 1, "native launcher did not bind one request");
  expect(bindings.front().recurrent_state_identity == 101,
         "native launcher bound the wrong recurrent identity");
  expect(!launcher.pending(), "binding must not create an execution transaction");
}

void test_mismatched_physical_request_owner_is_rejected() {
  const auto dispatch = make_dispatch();
  auto request_state = make_request_state(dispatch);
  PreparedCudaSession session;
  bind_session_owner(session, request_state);
  session.native_kv_identity += 1;
  bool rejected = false;
  try {
    CudaSessionNativeBatchLauncher launcher(session, request_state, {});
    (void)launcher;
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  expect(rejected, "native launcher admitted a mismatched physical KV owner");
}

void test_independent_request_context_is_admitted_by_owner_identity() {
  const auto dispatch = make_dispatch();
  auto request_state = make_request_state(dispatch);
  PreparedCudaSession session;
  bind_session_owner(session, request_state);
  CudaSessionRequestContext independent;
  independent.request_id = request_state.continuation.request_id;
  independent.sequence_id = request_state.continuation.sequence_id;
  independent.shared_binding_hash = session.shared_binding->hash();
  independent.native_context_identity = 404;
  independent.native_kv_identity = request_state.native_kv_identity;
  CudaSessionNativeBatchLauncher launcher(
      make_cuda_session_execution_view(session, independent), request_state, {});
  launcher.validate_dispatch(dispatch);
}

void test_execution_view_rejects_stale_request_state() {
  const auto dispatch = make_dispatch();
  auto request_state = make_request_state(dispatch);
  PreparedCudaSession session;
  bind_session_owner(session, request_state);

  CudaSessionRequestContext independent;
  independent.request_id = request_state.continuation.request_id;
  independent.sequence_id = request_state.continuation.sequence_id;
  independent.shared_binding_hash = session.shared_binding->hash();
  independent.native_context_identity = 404;
  independent.native_kv_identity = request_state.native_kv_identity;
  auto view = make_cuda_session_execution_view(session, independent);
  view.validate_request_state(request_state);

  request_state.native_kv_identity += 1;
  bool rejected = false;
  try {
    view.validate_request_state(request_state);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  expect(rejected, "execution view admitted a stale request-state KV identity");
}

void test_multi_request_is_rejected_before_native_bind() {
  auto dispatch = make_dispatch();
  auto second = dispatch.batch.sequences.front();
  second.request_id = "native-second";
  second.sequence_id = 10;
  second.kv_block_ids = {4};
  second.newly_allocated_kv_block_ids = {4};
  dispatch.batch.sequences.push_back(second);
  auto ownership = dispatch.kv_ownership.front();
  ownership.owner_sequence_id = 10;
  ownership.block_ids = {4};
  ownership.newly_allocated_block_ids = {4};
  dispatch.kv_ownership.push_back(ownership);
  dispatch.batch.token_budget = 2;
  auto placement = dispatch.placement;
  dispatch = ExecutionBatchDispatch::from_batch(
      std::move(dispatch.batch), std::move(placement), std::move(dispatch.kv_ownership),
      "cuda-session-v1", "decode", false, true, false, 78);

  auto single_dispatch = make_dispatch();
  auto request_state = make_request_state(single_dispatch);
  PreparedCudaSession session;
  bind_session_owner(session, request_state);
  CudaSessionNativeBatchLauncher launcher(session, request_state, {});
  bool rejected = false;
  try {
    launcher.validate_dispatch(dispatch);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  expect(rejected, "native launcher admitted a multi-request dispatch");
}

void test_registry_launcher_execution_requires_prepared_model() {
  auto first = make_dispatch();
  auto second = first.batch.sequences.front();
  second.request_id = "native-second";
  second.sequence_id = 10;
  second.kv_block_ids = {4};
  second.newly_allocated_kv_block_ids = {4};
  first.batch.sequences.push_back(second);
  auto ownership = first.kv_ownership.front();
  ownership.owner_sequence_id = 10;
  ownership.block_ids = {4};
  ownership.newly_allocated_block_ids = {4};
  first.kv_ownership.push_back(ownership);
  first.batch.token_budget = 2;
  first = ExecutionBatchDispatch::from_batch(
      std::move(first.batch), first.placement, std::move(first.kv_ownership),
      "cuda-session-v1", "decode", false, true, false, 79);

  CudaSessionSharedBinding shared_binding;
  shared_binding.model_path = "fixture.gguf";
  shared_binding.device_index = 0;
  shared_binding.execution_route_hash = 1;
  shared_binding.validate();
  CudaSessionRequestRegistry registry(shared_binding);
  CudaSessionRequestContext first_context;
  first_context.request_id = "native-single";
  first_context.sequence_id = 9;
  first_context.shared_binding_hash = shared_binding.hash();
  first_context.native_context_identity = 301;
  first_context.native_kv_identity = 302;
  first_context.kv_cache.plan.bytes_per_element = 1;
  first_context.kv_cache.plan.int8_key_scale_group_size = 32;
  first_context.kv_cache.plan.context_length = 8;
  CudaSessionRequestContext second_context;
  second_context.request_id = "native-second";
  second_context.sequence_id = 10;
  second_context.shared_binding_hash = shared_binding.hash();
  second_context.native_context_identity = 401;
  second_context.native_kv_identity = 402;
  second_context.kv_cache.plan.bytes_per_element = 1;
  second_context.kv_cache.plan.int8_key_scale_group_size = 32;
  second_context.kv_cache.plan.context_length = 8;
  registry.insert(std::move(first_context));
  registry.insert(std::move(second_context));

  for (std::size_t index = 0; index < first.batch.sequences.size(); ++index) {
    auto continuation = first.continuations[index];
    continuation.recurrent_state_identity = 900 + index;
    continuation.recurrent_state_epoch = 1;
    continuation.initialized = true;
    continuation.rollback_supported = false;
    auto* context = registry.find(first.batch.sequences[index].sequence_id);
    CudaSessionRequestState state;
    state.hydrate(std::move(continuation), context->native_kv_identity,
                  900 + index, first.continuations[index].graph_identity,
                  first.continuations[index].workspace_identity, false);
    context->continuation_state = std::move(state);
  }

  // Hydrate both request frontiers using the same immutable dispatch metadata
  // the request adapter would receive before native execution.
  std::vector<CudaSessionRequestNativeBinding> bindings{
      {900, first.continuations[0].graph_identity, first.continuations[0].workspace_identity, 1,
       true, false},
      {901, first.continuations[1].graph_identity, first.continuations[1].workspace_identity, 1,
       true, false},
  };
  PreparedCudaSession session;
  session.model.options.device_index = 0;
  session.shared_binding = shared_binding;
  session.request_context().request_id = "native-single";
  session.request_context().sequence_id = 9;
  session.request_context().shared_binding_hash = shared_binding.hash();
  session.request_context().native_context_identity = 501;
  session.request_context().native_kv_identity = 502;
  CudaSessionGreedyDecodeOptions options;
  CudaSessionNativeBatchLauncher launcher(session, registry, options);
  launcher.validate_dispatch(first);
  const auto native_bindings = launcher.bind(first);
  expect(native_bindings.size() == 2,
         "registry launcher did not return one native binding per sequence");
  expect(!launcher.pending(), "binding must not create an execution transaction");

  KvDispatchLease lease;
  lease.lease_id = 1001;
  lease.dispatch_hash = first.hash();
  lease.owner_sequence_ids = {9, 10};
  lease.block_ids = {3, 4};
  lease.state = KvDispatchLease::State::kPrepared;
  bool rejected = false;
  try {
    (void)launcher.execute(first, lease);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  expect(rejected && !launcher.pending(),
         "native execution did not fail closed without prepared model resources");

  int device_count = 0;
  const bool device_available = cudaGetDeviceCount(&device_count) == cudaSuccess &&
                                device_count > 0;
  const std::array<std::uint8_t, 16> initial_key{17, 19, 23, 29, 31, 37, 41, 43,
                                                  47, 53, 59, 61, 67, 71, 73, 79};
  if (device_available) {
    for (const auto sequence_id : {9U, 10U}) {
      auto* context = registry.find(sequence_id);
      CudaKvCacheLayer layer;
      layer.plan.layer_index = 0;
      layer.key_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(initial_key.size(), 0);
      layer.key_buffer->copy_from_host(initial_key.data(), initial_key.size());
      context->kv_cache.layers.push_back(std::move(layer));
    }
  }

  int calls = 0;
  CudaSessionContinuationStepFn failing_step =
      [&](const CudaSessionExecutionView& view, const CudaSessionGreedyDecodeOptions&,
          std::uint64_t, std::int64_t) {
        ++calls;
        auto& context = view.request();
        if (device_available) {
          context.kv_cache.layers[0].key_buffer->fill_zero();
        }
        if (calls == 1) {
          Qwen35HybridLayerRuntimeState new_layer;
          if (device_available) {
            new_layer.conv_state_buffer =
                std::make_unique<cubulate::cuda::DeviceBuffer>(16, 0);
            new_layer.ssm_state_buffer =
                std::make_unique<cubulate::cuda::DeviceBuffer>(16, 0);
          }
          context.qwen35_hybrid_layers.emplace(99, std::move(new_layer));
        }
        auto next = context.continuation_state->snapshot();
        ++next.next_token_position;
        ++next.kv_visible_length;
        context.continuation_state->commit(next);
        if (calls == 2) {
          throw std::runtime_error("injected second request failure");
        }
        CudaSessionContinuationStepResult step;
        step.next_token_id = 42;
        return step;
      };
  CudaSessionNativeBatchLauncher failing_launcher(
      session, registry, options, {}, {}, std::nullopt, failing_step);
  CudaSessionRequestDispatchAdapter adapter(registry);
  CudaBatchExecutor failing_executor(adapter, failing_launcher);
  rejected = false;
  try {
    (void)failing_executor.execute(first, lease);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  expect(rejected && calls == 2 && !failing_launcher.pending(),
         "mid-batch failure did not roll back the native transaction");
  failing_executor.rollback(first, lease);
  expect(!failing_executor.pending() &&
             registry.find(9)->continuation_state->continuation.next_token_position == 1 &&
             registry.find(10)->continuation_state->continuation.next_token_position == 1 &&
             registry.find(9)->qwen35_hybrid_layers.empty(),
         "mid-batch failure did not restore both request frontiers");
  if (device_available) {
    for (const auto sequence_id : {9U, 10U}) {
      std::array<std::uint8_t, 16> restored{};
      registry.find(sequence_id)->kv_cache.layers[0].key_buffer->copy_to_host(
          restored.data(), restored.size());
      expect(restored == initial_key, "mid-batch failure did not restore device KV");
    }
    std::cout << "native launcher device KV rollback verified on CUDA device 0\n";
  }

  CudaSessionContinuationStepFn successful_step =
      [](const CudaSessionExecutionView&, const CudaSessionGreedyDecodeOptions&,
         std::uint64_t, std::int64_t) {
        CudaSessionContinuationStepResult step;
        step.next_token_id = 43;
        return step;
      };
  CudaSessionNativeBatchLauncher successful_launcher(
      session, registry, options, {}, {}, std::nullopt, successful_step);
  CudaBatchExecutor successful_executor(adapter, successful_launcher);
  auto result = successful_executor.execute(first, lease);
  expect(successful_launcher.pending() && result.sequences.size() == 2,
         "successful native batch did not retain its transaction");
  lease.state = KvDispatchLease::State::kCommitted;
  successful_executor.commit(first, result, lease);
  expect(!successful_launcher.pending() && !successful_executor.pending() &&
             registry.find(9)->continuation_state->continuation.next_token_position == 2 &&
             registry.find(10)->continuation_state->continuation.next_token_position == 2,
         "registry commit did not publish each frontier exactly once");
}

void test_request_checkpoint_restores_frontier_identity() {
  CudaSessionRequestContext context;
  context.request_id = "checkpoint-request";
  context.sequence_id = 77;
  context.shared_binding_hash = 123;
  context.native_context_identity = 456;
  context.native_kv_identity = 789;
  ExecutionContinuationState continuation;
  continuation.request_id = context.request_id;
  continuation.sequence_id = context.sequence_id;
  continuation.next_token_position = 4;
  continuation.kv_visible_length = 4;
  continuation.rollback_token_position = 4;
  continuation.rollback_kv_visible_length = 4;
  continuation.recurrent_state_identity = 9001;
  continuation.recurrent_state_epoch = 3;
  continuation.initialized = true;
  continuation.rollback_supported = false;
  CudaSessionRequestState state;
  state.hydrate(std::move(continuation), context.native_kv_identity, 9001, 0, 0, false);
  context.continuation_state = std::move(state);

  CudaSessionRequestCheckpoint checkpoint;
  checkpoint.capture(context);
  expect(!checkpoint.empty() && checkpoint.sequence_id() == 77 &&
             checkpoint.mutable_buffer_count() == 0,
         "request checkpoint did not capture metadata-only context");
  checkpoint.validate_destination(context);
  auto next = context.continuation_state->snapshot();
  next.next_token_position = 5;
  next.kv_visible_length = 5;
  next.rollback_token_position = 4;
  next.rollback_kv_visible_length = 4;
  context.continuation_state->commit(next);
  checkpoint.restore(context);
  expect(context.continuation_state->continuation.next_token_position == 4 &&
             context.continuation_state->continuation.kv_visible_length == 4,
         "request checkpoint did not restore continuation frontier");

  context.sequence_id = 78;
  bool rejected = false;
  try {
    checkpoint.restore(context);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  expect(rejected, "request checkpoint restored into a different sequence");
}

}  // namespace

int main() {
  try {
    test_single_request_admission_and_binding();
    test_mismatched_physical_request_owner_is_rejected();
    test_independent_request_context_is_admitted_by_owner_identity();
    test_execution_view_rejects_stale_request_state();
    test_multi_request_is_rejected_before_native_bind();
    test_registry_launcher_execution_requires_prepared_model();
    test_request_checkpoint_restores_frontier_identity();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA session native launcher test failed: " << error.what() << '\n';
    return 1;
  }
}
