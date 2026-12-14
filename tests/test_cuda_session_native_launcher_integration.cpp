#include "cubulate/runtime/cuda_session_native_launcher.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace cubulate::runtime;

const char* env_or(const char* name, const char* fallback) {
  const auto* value = std::getenv(name);
  return value == nullptr || *value == '\0' ? fallback : value;
}

std::uint64_t env_u64(const char* name, std::uint64_t fallback) {
  const auto* value = std::getenv(name);
  if (value == nullptr || *value == '\0') return fallback;
  std::size_t consumed = 0;
  const auto parsed = std::stoull(value, &consumed, 0);
  if (consumed != std::string(value).size()) {
    throw std::invalid_argument(std::string("invalid ") + name);
  }
  return parsed;
}

void expect(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

ExecutionBatchDispatch make_decode_dispatch(const PreparedCudaSession& session,
                                            const std::vector<std::uint64_t>& sequence_ids,
                                            std::uint64_t prompt_tokens) {
  ExecutionBatchPlan batch;
  batch.step_id = 1;
  batch.token_budget = sequence_ids.size();
  batch.work_kind = BatchWorkKind::kDecode;
  batch.kv_cache_format.layout = "contiguous_token_major";
  batch.kv_cache_format.key_dtype =
      session.kv_cache.plan.bytes_per_element == 1 ? "int8" :
      session.kv_cache.plan.bytes_per_element == 2 ? "f16" : "f32";
  batch.kv_cache_format.value_dtype = batch.kv_cache_format.key_dtype;
  batch.kv_cache_format.key_scale_group_size =
      session.kv_cache.plan.bytes_per_element == 1
          ? session.kv_cache.plan.int8_key_scale_group_size
          : 0;
  batch.kv_cache_format.value_scale_group_size = 0;
  batch.kv_cache_format.head_dim = session.kv_cache.plan.head_dim;
  batch.kv_cache_format.kv_head_count = 0;
  for (const auto& layer : session.kv_cache.plan.layers) {
    if (layer.kv_head_count != 0) {
      batch.kv_cache_format.kv_head_count = layer.kv_head_count;
      batch.kv_cache_format.head_dim = layer.head_dim;
      break;
    }
  }
  expect(batch.kv_cache_format.kv_head_count != 0,
         "integration KV plan has no attention layer geometry");

  std::vector<KvOwnership> ownership;
  ownership.reserve(sequence_ids.size());
  for (const auto sequence_id : sequence_ids) {
    SequenceBatchPlan sequence;
    sequence.request_id = "qwen35-integration-" + std::to_string(sequence_id);
    sequence.sequence_id = sequence_id;
    sequence.prompt_token_count = prompt_tokens;
    sequence.computed_token_count = prompt_tokens;
    sequence.num_new_tokens = 1;
    sequence.max_model_tokens = session.kv_cache.plan.context_length;
    sequence.token_ids = {279};
    sequence.positions = {prompt_tokens};
    batch.sequences.push_back(std::move(sequence));

    KvOwnership owner;
    owner.mode = KvOwnership::Mode::kExclusive;
    owner.owner_sequence_id = sequence_id;
    owner.read_token_count = prompt_tokens;
    owner.write_token_count = 1;
    owner.allow_rollback = true;
    ownership.push_back(std::move(owner));
  }

  ExecutionPlacement placement;
  placement.backend = "cuda";
  placement.device_profile = env_or("NEXALLM_CUDA_DEVICE_PROFILE", "sm61");
  placement.device_index = session.model.options.device_index;
  placement.workspace_bytes = 1;
  placement.staging_bytes = 1;
  return ExecutionBatchDispatch::from_batch(
      std::move(batch), std::move(placement), std::move(ownership),
      "cuda-session-v1", "decode", false, true, false, 9001);
}

void hydrate_registry(CudaSessionRequestRegistry& registry, PreparedCudaSession& session,
                      ExecutionBatchDispatch& dispatch, std::uint64_t prompt_tokens) {
  for (std::size_t index = 0; index < dispatch.batch.sequences.size(); ++index) {
    auto& sequence = dispatch.batch.sequences[index];
    CudaSessionRequestContextOptions context_options;
    context_options.request_id = sequence.request_id;
    context_options.sequence_id = sequence.sequence_id;
    context_options.context_length_override = session.kv_cache.plan.context_length;
    auto context = make_cuda_session_request_context(session, context_options);
    const auto prompt = std::vector<std::int64_t>{279, 279};
    expect(prompt.size() == prompt_tokens, "integration prompt length mismatch");
    // The request-view prefill owns its token stream independently from the
    // prepared session.  Layer helpers use this metadata for request-local
    // FFN/shortconv validation, so mirror the synthetic prompt here.
    context.encoded_prompt.token_ids = prompt;
    context.encoded_prompt.encoding_kind = "synthetic_token_ids";
    context.encoded_prompt.preliminary = false;
    if (index == 0) {
      // Request contexts may apply an explicit context-length override while
      // deriving their per-layer geometry. Publish the actual request-owned
      // KV format into the dispatch rather than assuming the prepared legacy
      // session's aggregate fields are identical.
      dispatch.batch.kv_cache_format.head_dim = context.kv_cache.plan.head_dim;
      dispatch.batch.kv_cache_format.kv_head_count = 0;
      for (const auto& layer : context.kv_cache.plan.layers) {
        if (layer.kv_head_count != 0) {
          dispatch.batch.kv_cache_format.kv_head_count = layer.kv_head_count;
          dispatch.batch.kv_cache_format.head_dim = layer.head_dim;
          break;
        }
      }
      dispatch.batch.kv_cache_format.key_scale_group_size =
          context.kv_cache.plan.bytes_per_element == 1
              ? context.kv_cache.plan.int8_key_scale_group_size
              : 0;
    }
    prefill_cuda_session_request(
        make_cuda_session_execution_view(session, context), CudaSessionGreedyDecodeOptions{},
        prompt);
    auto frontier = dispatch.continuations[index];
    frontier.recurrent_state_identity = 10000 + sequence.sequence_id;
    frontier.recurrent_state_epoch = 1;
    frontier.initialized = true;
    frontier.rollback_supported = true;
    dispatch.continuations[index] = frontier;
    CudaSessionRequestState state;
    state.hydrate(std::move(frontier), context.native_kv_identity,
                  10000 + sequence.sequence_id, dispatch.continuations[index].graph_identity,
                  dispatch.continuations[index].workspace_identity, true);
    context.continuation_state = std::move(state);
    registry.insert(std::move(context));
  }
  dispatch.validate();
}

RequestState make_scheduler_request(const std::string& request_id,
                                    std::uint64_t sequence_id) {
  RequestState request;
  request.request_id = request_id;
  request.sequence_id = sequence_id;
  request.progress.prompt_token_count = 2;
  request.progress.computed_token_count = 0;
  request.progress.max_model_tokens = 8;
  return request;
}

void schedule_request_at_frontier(RequestScheduler& scheduler, const std::string& request_id,
                                  std::uint64_t computed_tokens,
                                  std::int64_t token_id = 279) {
  scheduler.begin_prefill(request_id);
  scheduler.schedule_tokens(request_id, {token_id, token_id}, {0, 1});
  scheduler.commit_scheduled_tokens(request_id);
  scheduler.begin_decode(request_id);
  if (computed_tokens > 2) {
    scheduler.schedule_tokens(request_id, {token_id}, {2});
    scheduler.commit_scheduled_tokens(request_id);
  }
  expect(scheduler.request(request_id).progress.computed_token_count == computed_tokens,
         "scheduler setup did not reach the requested native frontier");
  scheduler.schedule_tokens(request_id, {token_id}, {computed_tokens});
}

ExecutionBatchDispatch make_scheduler_dispatch(RequestScheduler& scheduler,
                                                const KvCacheFormat& kv_format,
                                                const ExecutionPlacement& placement,
                                                std::uint64_t step_id) {
  SchedulerBatchExecutionOptions options;
  options.selection.step_id = step_id;
  options.selection.token_budget = 2;
  options.selection.work_policy = SchedulerBatchWorkPolicy::kDecodeOnly;
  options.selection.kv_cache_format = kv_format;
  options.selection.residency_mode = placement.residency_mode;
  options.placement = placement;
  options.selected_kernel_abi = "cuda-session-v1";
  options.route = "decode";
  options.allow_rollback = true;
  options.dispatch_id = 10000 + step_id;
  return scheduler.build_execution_batch_dispatch(options);
}

void align_scheduler_dispatch_with_native_registry(ExecutionBatchDispatch& dispatch,
                                                   const CudaSessionRequestRegistry& registry) {
  for (std::size_t index = 0; index < dispatch.batch.sequences.size(); ++index) {
    const auto sequence_id = dispatch.batch.sequences[index].sequence_id;
    const auto* context = registry.find(sequence_id);
    expect(context != nullptr && context->continuation_state.has_value(),
           "scheduler dispatch lost a native request context");
    dispatch.continuations[index] = context->continuation_state->continuation;
  }
  dispatch.validate();
}

void run_scheduler_owned_cuda_transaction(PreparedCudaSession& session,
                                          CudaSessionRequestRegistry& registry,
                                          const ExecutionBatchDispatch& reference_dispatch) {
  SchedulerOptions scheduler_options;
  scheduler_options.max_resident_requests = 2;
  scheduler_options.max_queued_requests = 2;
  RequestScheduler scheduler(scheduler_options);
  expect(scheduler.admit(make_scheduler_request("qwen35-integration-1", 1))
             .accepted(),
         "scheduler request 1 was not admitted");
  expect(scheduler.admit(make_scheduler_request("qwen35-integration-2", 2))
             .accepted(),
         "scheduler request 2 was not admitted");
  schedule_request_at_frontier(scheduler, "qwen35-integration-1", 3);
  schedule_request_at_frontier(scheduler, "qwen35-integration-2", 3);

  KvBlockAllocatorOptions allocator_options;
  allocator_options.block_count = 4;
  allocator_options.block_size_tokens = 16;
  KvBlockAllocator allocator(allocator_options);
  const auto first = allocator.reserve(1, 1);
  const auto second = allocator.reserve(2, 1);
  scheduler.set_kv_blocks("qwen35-integration-1", first.block_ids, first.block_ids);
  scheduler.set_kv_blocks("qwen35-integration-2", second.block_ids, second.block_ids);

  ExecutionPlacement placement;
  placement.backend = "cuda";
  placement.device_profile = env_or("NEXALLM_CUDA_DEVICE_PROFILE", "sm61");
  placement.device_index = session.model.options.device_index;
  placement.residency_mode = ResidencyMode::kDevicePreferred;
  placement.workspace_bytes = 1;
  placement.staging_bytes = 1;
  auto dispatch = make_scheduler_dispatch(scheduler, reference_dispatch.batch.kv_cache_format,
                                           placement, 2);
  align_scheduler_dispatch_with_native_registry(dispatch, registry);

  CudaSessionGreedyDecodeOptions options;
  options.fuse_decode_layer_sequence_graph = false;
  options.fuse_prefill_layer_sequence_graph = false;
  options.use_batch_prefill = false;
  options.max_new_tokens = 1;
  int calls = 0;
  CudaSessionContinuationStepFn injected_failure =
      [&](const CudaSessionExecutionView& view, const CudaSessionGreedyDecodeOptions& decode,
          std::uint64_t token_index, std::int64_t token_id) {
        ++calls;
        auto step = compute_cuda_session_continuation_step(view, decode, token_index, token_id);
        if (calls == 2) {
          throw std::runtime_error("injected scheduler-owned second-request failure");
        }
        return step;
      };
  const CudaNativeBatchRollback native_rollback =
      [](const ExecutionBatchDispatch&, const KvDispatchLease&) {};
  CudaSessionNativeBatchLauncher failing_launcher(session, registry, options, native_rollback,
                                                  {}, std::nullopt, injected_failure);
  CudaSessionRequestDispatchAdapter failing_adapter(registry);
  CudaBatchExecutor failing_executor(failing_adapter, failing_launcher);
  ExecutionBatchCoordinator coordinator(scheduler, allocator);
  const auto failed_receipt = coordinator.run(dispatch, failing_executor);
  expect(!failed_receipt.committed() && calls == 2 && !failing_executor.pending(),
         "scheduler-owned native failure did not return a rolled-back receipt");
  expect(scheduler.request("qwen35-integration-1").progress.computed_token_count == 3 &&
             scheduler.request("qwen35-integration-2").progress.computed_token_count == 3,
         "scheduler progress changed during a failed native batch");
  expect(scheduler.request("qwen35-integration-1").kv_block_ids.empty() &&
             scheduler.request("qwen35-integration-2").kv_block_ids.empty() &&
             allocator.free_block_count() == 4,
         "scheduler-owned KV reservation was not rolled back");
  for (const auto sequence_id : {1U, 2U}) {
    expect(registry.find(sequence_id)->continuation_state->continuation.next_token_position == 3,
           "native registry frontier was not restored by coordinator rollback");
  }

  const auto retry_first = allocator.reserve(1, 1);
  const auto retry_second = allocator.reserve(2, 1);
  scheduler.set_kv_blocks("qwen35-integration-1", retry_first.block_ids,
                          retry_first.block_ids);
  scheduler.set_kv_blocks("qwen35-integration-2", retry_second.block_ids,
                          retry_second.block_ids);
  auto retry_dispatch = make_scheduler_dispatch(scheduler, reference_dispatch.batch.kv_cache_format,
                                                 placement, 3);
  align_scheduler_dispatch_with_native_registry(retry_dispatch, registry);
  CudaSessionNativeBatchLauncher clean_launcher(session, registry, options, native_rollback);
  CudaSessionRequestDispatchAdapter clean_adapter(registry);
  CudaBatchExecutor clean_executor(clean_adapter, clean_launcher);
  ExecutionBatchCoordinator retry_coordinator(scheduler, allocator);
  const auto committed_receipt = retry_coordinator.run(retry_dispatch, clean_executor);
  expect(committed_receipt.committed() && !clean_executor.pending() &&
             scheduler.request("qwen35-integration-1").progress.computed_token_count == 4 &&
             scheduler.request("qwen35-integration-2").progress.computed_token_count == 4,
         "scheduler-owned retry did not commit token progress exactly once");
  expect(allocator.committed_block_count() == 2 && allocator.reserved_block_count() == 0,
         "scheduler-owned retry did not commit KV blocks");
  for (const auto sequence_id : {1U, 2U}) {
    expect(registry.find(sequence_id)->continuation_state->continuation.next_token_position == 4,
           "native registry frontier did not commit exactly once after scheduler retry");
  }
  std::cout << "scheduler-owned CUDA transaction rollback+retry passed\n";
}

}  // namespace

int main() {
  try {
    const auto* model_path = std::getenv("NEXALLM_QWEN35_MODEL");
    if (model_path == nullptr || *model_path == '\0') {
      std::cout << "SKIP: set NEXALLM_QWEN35_MODEL for a real-model integration run\n";
      return 0;
    }
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
      std::cout << "SKIP: no CUDA device\n";
      return 0;
    }

    CudaSessionPrepareOptions prepare;
    prepare.model_path = model_path;
    prepare.synthetic_prompt_token_id = 279;
    prepare.synthetic_prompt_token_count = 1;
    prepare.load_options.device_index = static_cast<int>(env_u64("NEXALLM_CUDA_DEVICE", 0));
    prepare.load_options.gpu_budget_bytes = env_u64(
        "NEXALLM_CUDA_GPU_BUDGET_BYTES", 7ULL * 1024ULL * 1024ULL * 1024ULL);
    prepare.load_options.staging_bytes = 64ULL * 1024ULL * 1024ULL;
    prepare.load_options.int8_weight_bits = 8;
    prepare.load_options.int8_repack_cache_path =
        env_or("NEXALLM_QWEN35_NXI8", "");
    prepare.load_options.int8_repack_cache_explicit_request =
        !prepare.load_options.int8_repack_cache_path.empty();
    prepare.load_options.int8_repack_cache_required =
        prepare.load_options.int8_repack_cache_explicit_request;
    prepare.load_options.require_no_execution_gguf_read =
        prepare.load_options.int8_repack_cache_required;
    prepare.cache_backed_execution_weights =
        prepare.load_options.int8_repack_cache_required;
    // The NXI8 artifact owns the Q8_0 embedding/output rowwise execution
    // weights. Keep the source GGUF embedding out of residency so this test
    // exercises the same cache-backed route used by production CLI runs.
    prepare.cache_only_int8_embedding = true;
    // Keep the P4 integration focused on request ownership. Full-model
    // executor prewarm can exceed the 8 GiB device budget before execution.
    prepare.prewarm_int8_execution_weights = false;
    prepare.kv_cache_options.device_index = prepare.load_options.device_index;
    prepare.kv_cache_options.plan_options.context_length_override =
        env_u64("NEXALLM_QWEN35_CONTEXT", 8);
    prepare.kv_cache_options.plan_options.bytes_per_element = 2;

    auto session = prepare_cuda_session(prepare);
    constexpr std::uint64_t kPromptTokens = 2;
    auto shared_binding = *session.shared_binding;
    CudaSessionRequestRegistry registry(shared_binding);
    const auto device = session.model.options.device_index;
    const auto profile = env_or("NEXALLM_CUDA_DEVICE_PROFILE", "sm61");
    (void)device;
    (void)profile;
    auto dispatch = make_decode_dispatch(session, {1, 2}, kPromptTokens);
    hydrate_registry(registry, session, dispatch, kPromptTokens);

    CudaSessionGreedyDecodeOptions options;
    options.fuse_decode_layer_sequence_graph = false;
    options.fuse_prefill_layer_sequence_graph = false;
    options.use_batch_prefill = false;
    options.max_new_tokens = 1;
    int calls = 0;
    CudaSessionContinuationStepFn injected_failure =
        [&](const CudaSessionExecutionView& view, const CudaSessionGreedyDecodeOptions& decode,
            std::uint64_t token_index, std::int64_t token_id) {
          ++calls;
          auto step = compute_cuda_session_continuation_step(view, decode, token_index, token_id);
          if (calls == 2) throw std::runtime_error("injected real-model second-request failure");
          return step;
        };
    const CudaNativeBatchRollback native_rollback =
        [](const ExecutionBatchDispatch&, const KvDispatchLease&) {};
    CudaSessionNativeBatchLauncher launcher(session, registry, options, native_rollback, {},
                                            std::nullopt, injected_failure);
    CudaSessionRequestDispatchAdapter adapter(registry);
    CudaBatchExecutor executor(adapter, launcher);
    KvDispatchLease lease;
    lease.lease_id = 991;
    lease.dispatch_hash = dispatch.hash();
    lease.owner_sequence_ids = {1, 2};
    // The native launcher test does not own a scheduler allocator, but the
    // dispatch lease still needs a non-empty block receipt to satisfy the
    // common lease contract.
    lease.block_ids = {7001, 7002};
    lease.state = KvDispatchLease::State::kPrepared;

    bool failed = false;
    try {
      (void)executor.execute(dispatch, lease);
    } catch (const std::runtime_error&) {
      failed = true;
    }
    expect(failed && calls == 2 && !launcher.pending(),
           "real-model injected failure did not rollback the batch");
    executor.rollback(dispatch, lease);
    for (const auto sequence_id : {1U, 2U}) {
      expect(registry.find(sequence_id)->continuation_state->continuation.next_token_position ==
                 kPromptTokens,
             "real-model rollback did not restore request frontier");
    }

    // Reuse the restored request contexts for a clean commit. This catches
    // double-publish bugs where rollback restores device state but leaves the
    // logical adapter frontier or pending lease receipt advanced.
    auto committed_dispatch = make_decode_dispatch(session, {1, 2}, kPromptTokens);
    for (std::size_t index = 0; index < committed_dispatch.batch.sequences.size(); ++index) {
      committed_dispatch.continuations[index] =
          registry.find(committed_dispatch.batch.sequences[index].sequence_id)
              ->continuation_state->continuation;
    }
    committed_dispatch.validate();
    KvDispatchLease committed_lease;
    committed_lease.lease_id = 992;
    committed_lease.dispatch_hash = committed_dispatch.hash();
    committed_lease.owner_sequence_ids = {1, 2};
    committed_lease.block_ids = {7003, 7004};
    committed_lease.state = KvDispatchLease::State::kPrepared;
    const auto committed_result = executor.execute(committed_dispatch, committed_lease);
    expect(committed_result.all_committed(),
           "real-model clean multi-request commit returned a partial result");
    expect(committed_result.sequences.size() == 2 &&
               committed_result.sequences[0].generated_token_ids ==
                   committed_result.sequences[1].generated_token_ids,
           "real-model identical prompts produced divergent request tokens");
    committed_lease.state = KvDispatchLease::State::kCommitted;
    executor.commit(committed_dispatch, committed_result, committed_lease);
    expect(!launcher.pending(), "real-model clean commit left a native transaction pending");
    for (const auto sequence_id : {1U, 2U}) {
      expect(registry.find(sequence_id)->continuation_state->continuation.next_token_position ==
                 kPromptTokens + 1,
             "real-model clean commit did not advance request frontier exactly once");
    }
    run_scheduler_owned_cuda_transaction(session, registry, committed_dispatch);
    std::cout << "real-model multi-request rollback+commit passed model=" << model_path
              << " device=" << prepare.load_options.device_index << "\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "real-model native launcher integration failed: " << error.what() << '\n';
    return 1;
  }
}
