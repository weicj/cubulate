#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cubulate/runtime/cuda_session_decode.hpp"

namespace {

cubulate::runtime::ExecutionBatchDispatch make_dispatch(
    const std::vector<std::pair<std::string, std::uint64_t>>& requests,
    std::uint64_t computed_token_count = 0) {
  cubulate::runtime::ExecutionBatchPlan batch;
  batch.step_id = computed_token_count + 1;
  batch.token_budget = requests.size();
  batch.work_kind = cubulate::runtime::BatchWorkKind::kPrefill;
  batch.residency_mode = cubulate::runtime::ResidencyMode::kHostPreferred;
  batch.kv_cache_format.key_dtype = "f16";
  batch.kv_cache_format.value_dtype = "f16";
  batch.kv_cache_format.head_dim = 64;
  batch.kv_cache_format.kv_head_count = 4;
  for (const auto& [request_id, sequence_id] : requests) {
    cubulate::runtime::SequenceBatchPlan sequence;
    sequence.request_id = request_id;
    sequence.sequence_id = sequence_id;
    sequence.prompt_token_count = computed_token_count + 1;
    sequence.computed_token_count = computed_token_count;
    sequence.num_new_tokens = 1;
    sequence.max_model_tokens = 16;
    sequence.token_ids = {static_cast<std::int64_t>(sequence_id)};
    sequence.positions = {computed_token_count};
    sequence.kv_block_ids = {sequence_id + 100};
    batch.sequences.push_back(std::move(sequence));
  }

  cubulate::runtime::ExecutionPlacement placement;
  placement.backend = "host";
  placement.device_profile = "reference";
  placement.device_index = -1;
  placement.residency_mode = cubulate::runtime::ResidencyMode::kHostPreferred;
  std::vector<cubulate::runtime::KvOwnership> ownership;
  ownership.reserve(batch.sequences.size());
  for (const auto& sequence : batch.sequences) {
    cubulate::runtime::KvOwnership value;
    value.mode = cubulate::runtime::KvOwnership::Mode::kExclusive;
    value.owner_sequence_id = sequence.sequence_id;
    value.block_ids = sequence.kv_block_ids;
    value.read_token_count = sequence.computed_token_count;
    value.write_token_count = sequence.num_new_tokens;
    value.allow_rollback = true;
    ownership.push_back(std::move(value));
  }
  return cubulate::runtime::ExecutionBatchDispatch::from_batch(
      std::move(batch), std::move(placement), std::move(ownership), "reference-v1",
      "host_reference", false, true, false, 700 + computed_token_count);
}

cubulate::runtime::CudaSessionRequestContext make_context(
    const std::string& request_id, std::uint64_t sequence_id,
    const cubulate::runtime::CudaSessionSharedBinding& binding) {
  cubulate::runtime::CudaSessionRequestContext context;
  context.request_id = request_id;
  context.sequence_id = sequence_id;
  context.shared_binding_hash = binding.hash();
  context.native_context_identity = 1000 + sequence_id;
  context.native_kv_identity = 2000 + sequence_id;
  return context;
}

cubulate::runtime::ExecutionBatchResult make_result(
    const cubulate::runtime::ExecutionBatchDispatch& dispatch) {
  cubulate::runtime::ExecutionBatchResult result;
  result.dispatch_id = dispatch.dispatch_id;
  result.dispatch_hash = dispatch.hash();
  result.lease_id = 1;
  for (const auto& sequence : dispatch.batch.sequences) {
    cubulate::runtime::ExecutionSequenceResult sequence_result;
    sequence_result.request_id = sequence.request_id;
    sequence_result.sequence_id = sequence.sequence_id;
    sequence_result.status = cubulate::runtime::ExecutionSequenceStatus::kCommitted;
    sequence_result.read_token_count = sequence.computed_token_count;
    sequence_result.write_token_count = sequence.num_new_tokens;
    sequence_result.committed_token_count = sequence.num_new_tokens;
    result.sequences.push_back(std::move(sequence_result));
  }
  return result;
}

}  // namespace

int main() {
  cubulate::runtime::PreparedCudaSession session;
  cubulate::runtime::CudaSessionGreedyDecodeOptions options;
  bool legacy_rejected = false;
  try {
    (void)cubulate::runtime::make_cuda_session_continuation_executor(session, options);
  } catch (const std::invalid_argument&) {
    legacy_rejected = true;
  }
  if (!legacy_rejected) {
    return 1;
  }

  cubulate::runtime::SequenceBatchPlan sequence;
  sequence.request_id = "cuda-contract";
  sequence.sequence_id = 9;
  sequence.prompt_token_count = 1;
  sequence.computed_token_count = 1;
  sequence.num_new_tokens = 1;
  sequence.max_model_tokens = 8;
  sequence.token_ids = {4};
  sequence.positions = {1};
  sequence.kv_block_ids = {2};
  sequence.validate();
  cubulate::runtime::CudaSessionRequestState request_state;
  request_state.hydrate(
      cubulate::runtime::ExecutionContinuationState::from_sequence(sequence, 11, 12, 13, 1,
                                                                true, true),
      101, 13, 11, 12, true);

  cubulate::runtime::CudaSessionSharedBinding shared_binding;
  shared_binding.model_path = "fixture.gguf";
  shared_binding.device_index = 0;
  shared_binding.execution_route_hash = 17;
  shared_binding.validate();

  // A native request context must bind its scheduler frontier only after the
  // factory has assigned the request and KV identities. This contract is
  // deliberately driver-free; physical allocation is covered by build/link
  // evidence and the runtime factory remains a separate device-level test.
  cubulate::runtime::CudaSessionRequestContext request_context;
  request_context.request_id = "cuda-contract";
  request_context.sequence_id = 9;
  request_context.shared_binding_hash = shared_binding.hash();
  request_context.native_context_identity = 1001;
  request_context.native_kv_identity = 1002;
  if (!request_context.is_bound_to(shared_binding)) {
    return 1;
  }

  // The view is the explicit model/request ownership boundary. Independent
  // request contexts must remain isolated throughout the continuation path.
  cubulate::runtime::PreparedCudaSession view_session;
  view_session.shared_binding = shared_binding;
  view_session.request_context().shared_binding_hash = shared_binding.hash();
  const auto legacy_view = cubulate::runtime::make_cuda_session_execution_view(
      view_session, view_session.request_context());
  if (!legacy_view.is_legacy_session_alias()) {
    return 1;
  }
  cubulate::runtime::CudaSessionRequestContext independent_view_context;
  independent_view_context.request_id = "cuda-contract";
  independent_view_context.sequence_id = 9;
  independent_view_context.shared_binding_hash = shared_binding.hash();
  independent_view_context.native_context_identity = 1001;
  independent_view_context.native_kv_identity = 1002;
  const auto independent_view = cubulate::runtime::make_cuda_session_execution_view(
      view_session, independent_view_context);
  if (independent_view.is_legacy_session_alias()) {
    return 1;
  }
  if (&independent_view.shared() != &view_session ||
      &independent_view.request() != &independent_view_context ||
      &independent_view.request().kv_cache != &independent_view_context.kv_cache) {
    return 1;
  }
  bool independent_continuation_reached_legacy_validation = false;
  try {
    (void)cubulate::runtime::compute_cuda_session_continuation_step(
        independent_view, cubulate::runtime::CudaSessionGreedyDecodeOptions{}, 0, 1);
  } catch (const std::runtime_error& error) {
    independent_continuation_reached_legacy_validation =
        std::string(error.what()).find("outside KV context") != std::string::npos;
  }
  if (!independent_continuation_reached_legacy_validation) {
    return 1;
  }
  if (independent_view_context.request_id != "cuda-contract" ||
      independent_view_context.native_context_identity != 1001 ||
      view_session.request_context().request_id != "" ||
      view_session.request_context().native_context_identity != 0) {
    return 1;
  }

  // Two request views may share the prepared model binding, but their prompt
  // and KV ownership must remain independently mutable.  This is deliberately
  // metadata-only so the contract stays runnable without a CUDA driver.
  cubulate::runtime::CudaSessionRequestContext second_view_context;
  second_view_context.request_id = "second-request";
  second_view_context.sequence_id = 10;
  second_view_context.shared_binding_hash = shared_binding.hash();
  second_view_context.native_context_identity = 2001;
  second_view_context.native_kv_identity = 2002;
  second_view_context.encoded_prompt.token_ids = {8, 9};
  second_view_context.kv_cache.plan.context_length = 128;
  independent_view_context.encoded_prompt.token_ids = {4, 5};
  independent_view_context.kv_cache.plan.context_length = 64;
  const auto second_view = cubulate::runtime::make_cuda_session_execution_view(
      view_session, second_view_context);
  if (&second_view.shared() != &independent_view.shared() ||
      &second_view.request() == &independent_view.request() ||
      &second_view.request().kv_cache == &independent_view.request().kv_cache) {
    return 1;
  }
  independent_view.request().encoded_prompt.token_ids[0] = 42;
  independent_view.request().kv_cache.plan.context_length = 32;
  if (second_view.request().encoded_prompt.token_ids[0] != 8 ||
      second_view.request().kv_cache.plan.context_length != 128) {
    return 1;
  }
  second_view.request().encoded_prompt.token_ids[0] = 73;
  second_view.request().kv_cache.plan.context_length = 256;
  if (independent_view.request().encoded_prompt.token_ids[0] != 42 ||
      independent_view.request().kv_cache.plan.context_length != 32) {
    return 1;
  }

  request_context.bind_native_request_state(request_state.snapshot(), 13, 11, 12, true);
  if (!request_context.continuation_state.has_value() ||
      request_context.continuation_state->snapshot().sequence_id != 9) {
    return 1;
  }
  bool duplicate_bind_rejected = false;
  try {
    request_context.bind_native_request_state(request_state.snapshot(), 13, 11, 12, true);
  } catch (const std::invalid_argument&) {
    duplicate_bind_rejected = true;
  }
  if (!duplicate_bind_rejected) {
    return 1;
  }

  cubulate::runtime::CudaSessionRequestContext mismatched_frontier_context;
  mismatched_frontier_context.request_id = "other-request";
  mismatched_frontier_context.sequence_id = 10;
  mismatched_frontier_context.shared_binding_hash = shared_binding.hash();
  mismatched_frontier_context.native_context_identity = 1101;
  mismatched_frontier_context.native_kv_identity = 1102;
  bool mismatched_frontier_rejected = false;
  try {
    mismatched_frontier_context.bind_native_request_state(request_state.snapshot(), 13, 11, 12,
                                                           true);
  } catch (const std::invalid_argument&) {
    mismatched_frontier_rejected = true;
  }
  if (!mismatched_frontier_rejected) {
    return 1;
  }

  cubulate::runtime::CudaSessionRequestRegistry registry(shared_binding);
  registry.insert(std::move(request_context));
  if (registry.size() != 1 || registry.find(9) == nullptr ||
      registry.find(9)->request_id != "cuda-contract" || registry.find(10) != nullptr) {
    return 1;
  }
  bool duplicate_sequence_rejected = false;
  cubulate::runtime::CudaSessionRequestContext duplicate_context;
  duplicate_context.request_id = "another-request";
  duplicate_context.sequence_id = 9;
  duplicate_context.shared_binding_hash = shared_binding.hash();
  duplicate_context.native_context_identity = 2001;
  duplicate_context.native_kv_identity = 2002;
  try {
    registry.insert(std::move(duplicate_context));
  } catch (const std::invalid_argument&) {
    duplicate_sequence_rejected = true;
  }
  if (!duplicate_sequence_rejected) {
    return 1;
  }
  auto taken_context = registry.take(9);
  if (!registry.empty() || taken_context.sequence_id != 9 ||
      taken_context.request_id != "cuda-contract") {
    return 1;
  }
  cubulate::runtime::CudaSessionRequestContext erased_context;
  erased_context.request_id = "erase-request";
  erased_context.sequence_id = 10;
  erased_context.shared_binding_hash = shared_binding.hash();
  erased_context.native_context_identity = 2101;
  erased_context.native_kv_identity = 2102;
  registry.insert(std::move(erased_context));
  if (!registry.erase(10) || registry.erase(10) || !registry.empty()) {
    return 1;
  }
  cubulate::runtime::CudaSessionRequestRegistry wrong_binding_registry(shared_binding);
  cubulate::runtime::CudaSessionRequestContext wrong_binding_context;
  wrong_binding_context.request_id = "wrong-binding";
  wrong_binding_context.sequence_id = 10;
  wrong_binding_context.shared_binding_hash = shared_binding.hash() + 1;
  wrong_binding_context.native_context_identity = 3001;
  wrong_binding_context.native_kv_identity = 3002;
  bool wrong_binding_rejected = false;
  try {
    wrong_binding_registry.insert(std::move(wrong_binding_context));
  } catch (const std::invalid_argument&) {
    wrong_binding_rejected = true;
  }
  if (!wrong_binding_rejected) {
    return 1;
  }

  bool explicit_rejected = false;
  try {
    (void)cubulate::runtime::make_cuda_session_continuation_executor(session, options, request_state);
  } catch (const std::invalid_argument&) {
    explicit_rejected = true;
  }
  if (!explicit_rejected) {
    return 1;
  }

  // Move construction/assignment must preserve request-independent workspace
  // ownership. Graph handles are intentionally invalidated by rebind, but the
  // reusable allocation metadata must not silently disappear.
  session.prefill_batch_capacity = 37;
  session.request_context().kv_cache.plan.context_length = 4096;
  session.shared_binding = shared_binding;
  bool shared_binding_rejected = false;
  try {
    (void)cubulate::runtime::make_cuda_session_continuation_executor(
        session, options,
        [](const cubulate::runtime::ExecutionBatchDispatch&,
           const cubulate::runtime::KvDispatchLease&) {});
  } catch (const std::invalid_argument&) {
    shared_binding_rejected = true;
  }
  if (!shared_binding_rejected) {
    return 1;
  }
  session.request_context().continuation_state = request_state;
  session.prefill_ffn_workspace.batch_capacity = 23;
  session.prefill_graph_input = reinterpret_cast<const void*>(0x1);
  session.prefill_graph_output = reinterpret_cast<void*>(0x2);
  session.prefill_graph_manager_used = true;
  session.batch_prefill_graph_batch = 9;
  session.request_context().invalidate_graph_captures();
  if (session.prefill_graph_input != nullptr || session.prefill_graph_output != nullptr ||
      session.prefill_graph_manager_used || session.batch_prefill_graph_batch != 0 ||
      session.prefill_ffn_workspace.batch_capacity != 23) {
    return 1;
  }
  session.batch_prefill_graph_batch = 5;
  session.batch_prefill_hybrid_device_elapsed_ms = 1.25;
  session.prefill_ffn_workspace.batch_capacity = 11;
  session.stats.token_count = 17;
  cubulate::runtime::PreparedCudaSession moved(std::move(session));
  if (moved.request_context().kv_cache.plan.context_length != 4096 ||
      !moved.shared_binding.has_value() ||
      moved.shared_binding->model_path != "fixture.gguf" ||
      !moved.request_context().continuation_state.has_value() ||
      moved.request_context().continuation_state->continuation.sequence_id != 9 ||
      moved.prefill_batch_capacity != 37 || moved.batch_prefill_graph_batch != 5 ||
      moved.batch_prefill_hybrid_device_elapsed_ms != 1.25 ||
      moved.prefill_ffn_workspace.batch_capacity != 11 || moved.stats.token_count != 17) {
    return 1;
  }
  cubulate::runtime::PreparedCudaSession assigned;
  assigned = std::move(moved);
  if (assigned.request_context().kv_cache.plan.context_length != 4096 ||
      !assigned.shared_binding.has_value() ||
      assigned.shared_binding->execution_route_hash != 17 ||
      !assigned.request_context().continuation_state.has_value() ||
      assigned.request_context().continuation_state->continuation.sequence_id != 9 ||
      assigned.prefill_batch_capacity != 37 || assigned.batch_prefill_graph_batch != 5 ||
      assigned.batch_prefill_hybrid_device_elapsed_ms != 1.25 ||
      assigned.prefill_ffn_workspace.batch_capacity != 11 || assigned.stats.token_count != 17) {
    return 1;
  }

  // The dispatch adapter owns only request-context frontier publication. It
  // must support a genuinely multi-request batch, reject half-valid native
  // bindings without mutating either context, and advance both frontiers
  // atomically after a committed receipt.
  cubulate::runtime::CudaSessionRequestRegistry multi_registry(shared_binding);
  multi_registry.insert(make_context("multi-a", 21, shared_binding));
  multi_registry.insert(make_context("multi-b", 22, shared_binding));
  cubulate::runtime::CudaSessionRequestDispatchAdapter adapter(multi_registry);
  const auto multi_dispatch = make_dispatch({{"multi-a", 21}, {"multi-b", 22}});
  const auto workspace_identity = multi_dispatch.continuations.front().workspace_identity;
  std::vector<cubulate::runtime::CudaSessionRequestNativeBinding> native_bindings{
      {501, 0, workspace_identity, 1, true, true},
      {502, 0, workspace_identity, 1, true, true},
  };
  const auto receipt = adapter.bind_dispatch(multi_dispatch, native_bindings);
  if (receipt.sequence_ids.size() != 2 || receipt.newly_bound.size() != 2 ||
      !receipt.newly_bound[0] || !receipt.newly_bound[1] ||
      multi_registry.find(21) == nullptr || multi_registry.find(22) == nullptr ||
      !multi_registry.find(21)->continuation_state.has_value() ||
      !multi_registry.find(22)->continuation_state.has_value()) {
    return 1;
  }
  adapter.commit_dispatch(multi_dispatch, make_result(multi_dispatch));
  const auto* committed_a = multi_registry.find(21);
  const auto* committed_b = multi_registry.find(22);
  if (committed_a == nullptr || committed_b == nullptr ||
      !committed_a->continuation_state.has_value() ||
      !committed_b->continuation_state.has_value() ||
      committed_a->continuation_state->continuation.next_token_position != 1 ||
      committed_b->continuation_state->continuation.next_token_position != 1 ||
      committed_a->continuation_state->continuation.kv_visible_length != 1 ||
      committed_b->continuation_state->continuation.kv_visible_length != 1 ||
      committed_a->continuation_state->continuation.recurrent_state_epoch != 2 ||
      committed_b->continuation_state->continuation.recurrent_state_epoch != 2) {
    return 1;
  }

  // A subsequent scheduler step must bind against the advanced frontier and
  // the incremented recurrent epoch without recreating the native state.
  const auto next_dispatch = make_dispatch({{"multi-a", 21}, {"multi-b", 22}}, 1);
  std::vector<cubulate::runtime::CudaSessionRequestNativeBinding> next_bindings{
      {501, 0, next_dispatch.continuations.front().workspace_identity, 2, true, true},
      {502, 0, next_dispatch.continuations.back().workspace_identity, 2, true, true},
  };
  const auto next_receipt = adapter.bind_dispatch(next_dispatch, next_bindings);
  if (next_receipt.newly_bound.size() != 2 || next_receipt.newly_bound[0] ||
      next_receipt.newly_bound[1]) {
    return 1;
  }

  // Validate-before-mutate is important for mixed batches: an invalid native
  // binding in the second sequence must not hydrate the first one.
  cubulate::runtime::CudaSessionRequestRegistry invalid_registry(shared_binding);
  invalid_registry.insert(make_context("invalid-a", 31, shared_binding));
  invalid_registry.insert(make_context("invalid-b", 32, shared_binding));
  cubulate::runtime::CudaSessionRequestDispatchAdapter invalid_adapter(invalid_registry);
  const auto invalid_dispatch = make_dispatch({{"invalid-a", 31}, {"invalid-b", 32}});
  const auto invalid_workspace = invalid_dispatch.continuations.front().workspace_identity;
  std::vector<cubulate::runtime::CudaSessionRequestNativeBinding> invalid_bindings{
      {601, 0, invalid_workspace, 1, true, true},
      {602, 0, invalid_workspace + 1, 1, true, true},
  };
  bool mixed_binding_rejected = false;
  try {
    (void)invalid_adapter.bind_dispatch(invalid_dispatch, invalid_bindings);
  } catch (const std::invalid_argument&) {
    mixed_binding_rejected = true;
  }
  if (!mixed_binding_rejected || invalid_registry.find(31)->continuation_state.has_value() ||
      invalid_registry.find(32)->continuation_state.has_value()) {
    return 1;
  }

  // A successful bind can be safely undone before execution commits. Only
  // continuations created by this receipt are removed.
  const auto rollback_receipt = invalid_adapter.bind_dispatch(
      invalid_dispatch,
      std::vector<cubulate::runtime::CudaSessionRequestNativeBinding>{
          {601, 0, invalid_workspace, 1, true, true},
          {602, 0, invalid_workspace, 1, true, true},
      });
  invalid_adapter.rollback_dispatch(invalid_dispatch, rollback_receipt);
  if (invalid_registry.find(31)->continuation_state.has_value() ||
      invalid_registry.find(32)->continuation_state.has_value()) {
    return 1;
  }
  return 0;
}
