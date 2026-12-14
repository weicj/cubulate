#include "cubulate/runtime/cuda_session_native_launcher.hpp"

#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace cubulate::runtime {
namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::invalid_argument(std::string("invalid CUDA session native launcher: ") + message);
  }
}

}  // namespace

CudaSessionNativeBatchLauncher::CudaSessionNativeBatchLauncher(
    PreparedCudaSession& session, CudaSessionRequestState& request_state,
    CudaSessionGreedyDecodeOptions options, CudaNativeBatchRollback native_rollback,
    CudaNativeBatchCommit native_commit, std::optional<ExecutionPlanIdentity> expected_plan,
    CudaSessionContinuationStepFn continuation_step)
    : CudaSessionNativeBatchLauncher(
          make_cuda_session_execution_view(session, session.request_context()), request_state,
          std::move(options), std::move(native_rollback), std::move(native_commit),
          std::move(expected_plan), std::move(continuation_step)) {}

CudaSessionNativeBatchLauncher::CudaSessionNativeBatchLauncher(
    CudaSessionExecutionView execution_view, CudaSessionRequestState& request_state,
    CudaSessionGreedyDecodeOptions options, CudaNativeBatchRollback native_rollback,
    CudaNativeBatchCommit native_commit, std::optional<ExecutionPlanIdentity> expected_plan,
    CudaSessionContinuationStepFn continuation_step)
    : execution_view_(execution_view),
      request_state_(&request_state),
      options_(std::move(options)),
      native_rollback_(std::move(native_rollback)),
      native_commit_(std::move(native_commit)),
      expected_plan_(std::move(expected_plan)),
      continuation_step_(std::move(continuation_step)) {
  execution_view_.validate();
  require(request_state_ != nullptr, "CUDA request state must not be null");
  execution_view_.validate_request_state(*request_state_);
  const auto& request = execution_view_.request();
  require(request.native_context_identity != 0 && request.native_kv_identity != 0,
          "execution view must own a hydrated native request context");
}

CudaSessionNativeBatchLauncher::CudaSessionNativeBatchLauncher(
    PreparedCudaSession& session, CudaSessionRequestRegistry& request_registry,
    CudaSessionGreedyDecodeOptions options, CudaNativeBatchRollback native_rollback,
    CudaNativeBatchCommit native_commit, std::optional<ExecutionPlanIdentity> expected_plan,
    CudaSessionContinuationStepFn continuation_step)
    : execution_view_{&session, nullptr},
      request_registry_(&request_registry),
      options_(std::move(options)),
      native_rollback_(std::move(native_rollback)),
      native_commit_(std::move(native_commit)),
      expected_plan_(std::move(expected_plan)),
      continuation_step_(std::move(continuation_step)) {
  require(execution_view_.shared_model != nullptr,
          "prepared CUDA session must not be null");
  if (session.shared_binding.has_value()) {
    session.shared_binding->validate();
    require(session.shared_binding->device_index == session.model.options.device_index,
            "shared binding device does not match the prepared CUDA session");
    require(request_registry.shared_binding().hash() == session.shared_binding->hash(),
            "request registry does not match the prepared session binding");
  }
}

std::optional<ExecutionPlanIdentity>
CudaSessionNativeBatchLauncher::expected_plan_identity() const {
  return expected_plan_;
}

void CudaSessionNativeBatchLauncher::validate_single_request_dispatch(
    const ExecutionBatchDispatch& dispatch) const {
  dispatch.validate();
  require(dispatch.batch.sequences.size() == 1,
          "session-native launcher currently accepts one request only");
  require(dispatch.kv_ownership.size() == 1 && dispatch.continuations.size() == 1,
          "session-native launcher requires one KV ownership and continuation record");
  require(dispatch.batch.work_kind == BatchWorkKind::kDecode,
          "session-native launcher currently accepts decode work only");
  require(dispatch.batch.token_budget == 1 &&
              dispatch.batch.sequences.front().num_new_tokens == 1,
          "session-native launcher currently accepts one decode token only");
  require(dispatch.placement.backend == "cuda",
          "session-native launcher requires a CUDA placement");
  require(dispatch.placement.device_index ==
              execution_view_.shared_model->model.options.device_index,
          "dispatch device does not match the prepared CUDA session");

  execution_view_.validate_request_state(*request_state_);
  const auto& sequence = dispatch.batch.sequences.front();
  const auto& current = request_state_->continuation;
  const auto& frontier = dispatch.continuations.front();
  require(execution_view_.request().request_id == sequence.request_id &&
              execution_view_.request().sequence_id == sequence.sequence_id,
          "dispatch sequence does not own the execution-view request context");
  require(execution_view_.request().native_kv_identity ==
              request_state_->native_kv_identity,
          "request state KV identity no longer matches the execution view owner");
  require(current.request_id == sequence.request_id &&
              current.sequence_id == sequence.sequence_id,
          "request state does not match dispatch sequence");
  require(current.next_token_position == frontier.next_token_position &&
              current.kv_visible_length == frontier.kv_visible_length,
          "request state frontier does not match dispatch");
  require(current.graph_identity == frontier.graph_identity &&
              current.workspace_identity == frontier.workspace_identity,
          "request state native identities do not match dispatch");
  require(current.recurrent_state_identity != 0 && current.recurrent_state_epoch != 0,
          "request state must bind a recurrent state identity and epoch");
  if (frontier.recurrent_state_identity != 0) {
    require(current.recurrent_state_identity == frontier.recurrent_state_identity,
            "request state recurrent identity does not match dispatch");
  }
  if (frontier.recurrent_state_epoch != 0) {
    require(current.recurrent_state_epoch == frontier.recurrent_state_epoch,
            "request state recurrent epoch does not match dispatch");
  }
  require(dispatch.kv_ownership.front().allow_rollback ==
              static_cast<bool>(native_rollback_),
          "dispatch rollback capability does not match the native rollback hook");
  require(!sequence.token_ids.empty(), "decode dispatch must contain an input token");
}

void CudaSessionNativeBatchLauncher::validate_multi_request_dispatch(
    const ExecutionBatchDispatch& dispatch) const {
  dispatch.validate();
  require(request_registry_ != nullptr,
          "multi-request dispatch requires a request registry launcher");
  require(!dispatch.batch.sequences.empty(), "multi-request dispatch cannot be empty");
  require(dispatch.kv_ownership.size() == dispatch.batch.sequences.size() &&
              dispatch.continuations.size() == dispatch.batch.sequences.size(),
          "multi-request dispatch metadata count does not match sequences");
  require(dispatch.batch.work_kind == BatchWorkKind::kDecode,
          "session-native launcher currently accepts decode work only");
  require(dispatch.batch.token_budget == dispatch.batch.sequences.size(),
          "session-native launcher currently accepts one decode token per sequence");
  require(dispatch.placement.backend == "cuda",
          "session-native launcher requires a CUDA placement");
  require(dispatch.placement.device_index ==
              execution_view_.shared_model->model.options.device_index,
          "dispatch device does not match the prepared CUDA session");
  for (std::size_t index = 0; index < dispatch.batch.sequences.size(); ++index) {
    const auto& sequence = dispatch.batch.sequences[index];
    const auto* context = request_registry_->find(sequence.sequence_id);
    require(context != nullptr && context->request_id == sequence.request_id,
            "dispatch sequence has no matching request context");
    require(context->native_kv_identity != 0,
            "request context has no native KV identity");
    require(context->continuation_state.has_value(),
            "request context has no hydrated continuation state");
    context->continuation_state->validate();
    const auto& state = *context->continuation_state;
    const auto& current = state.continuation;
    const auto& frontier = dispatch.continuations[index];
    require(state.native_kv_identity == context->native_kv_identity,
            "request continuation KV identity does not match its context");
    require(current.request_id == sequence.request_id &&
                current.sequence_id == sequence.sequence_id &&
                current.next_token_position == frontier.next_token_position &&
                current.kv_visible_length == frontier.kv_visible_length,
            "request continuation frontier does not match dispatch");
    require(current.graph_identity == frontier.graph_identity &&
                current.workspace_identity == frontier.workspace_identity,
            "request native identities do not match dispatch");
    require(current.recurrent_state_identity != 0 && current.recurrent_state_epoch != 0,
            "request continuation must bind recurrent state identity and epoch");
    require(dispatch.kv_ownership[index].allow_rollback ==
                static_cast<bool>(native_rollback_),
            "dispatch rollback capability does not match the native rollback hook");
    require(dispatch.kv_ownership[index].write_token_count == 1 &&
                sequence.num_new_tokens == 1 && !sequence.token_ids.empty(),
            "session-native launcher currently accepts one decode token per sequence");
    const auto expected_dtype = context->kv_cache.plan.bytes_per_element == 1
                                    ? "int8"
                                    : context->kv_cache.plan.bytes_per_element == 2 ? "f16"
                                                                                   : "f32";
    const auto& format = dispatch.batch.kv_cache_format;
    require(format.layout == "contiguous_token_major" && format.key_dtype == expected_dtype &&
                format.value_dtype == expected_dtype,
            "dispatch KV format does not match request context storage");
    if (context->kv_cache.plan.bytes_per_element == 1) {
      require(format.key_scale_group_size ==
                  context->kv_cache.plan.int8_key_scale_group_size &&
                  format.value_scale_group_size == 0,
              "dispatch INT8 KV scales do not match request context storage");
    }
    for (const auto& layer : context->kv_cache.plan.layers) {
      if (layer.kv_head_count != 0) {
        require(layer.kv_head_count == format.kv_head_count &&
                    layer.head_dim == format.head_dim,
                "dispatch KV geometry does not match request context storage");
      }
    }
  }
}

void CudaSessionNativeBatchLauncher::validate_dispatch(
    const ExecutionBatchDispatch& dispatch) const {
  CudaNativeBatchLauncher::validate_dispatch(dispatch);
  if (request_registry_ != nullptr) {
    validate_multi_request_dispatch(dispatch);
  } else {
    validate_single_request_dispatch(dispatch);
  }
}

std::vector<CudaSessionRequestNativeBinding> CudaSessionNativeBatchLauncher::bind(
    const ExecutionBatchDispatch& dispatch) {
  validate_dispatch(dispatch);
  std::vector<CudaSessionRequestNativeBinding> bindings;
  bindings.reserve(dispatch.batch.sequences.size());
  for (std::size_t index = 0; index < dispatch.batch.sequences.size(); ++index) {
    const auto& frontier = dispatch.continuations[index];
    const auto& state = request_registry_ == nullptr
                            ? *request_state_
                            : *request_registry_->find(dispatch.batch.sequences[index].sequence_id)
                                  ->continuation_state;
    CudaSessionRequestNativeBinding binding;
    binding.recurrent_state_identity = state.native_recurrent_identity;
    binding.graph_identity = frontier.graph_identity;
    binding.workspace_identity = frontier.workspace_identity;
    binding.recurrent_state_epoch = state.continuation.recurrent_state_epoch;
    binding.initialized = state.continuation.initialized;
    binding.rollback_supported = dispatch.kv_ownership[index].allow_rollback;
    binding.validate();
    bindings.push_back(binding);
  }
  return bindings;
}

ExecutionBatchResult CudaSessionNativeBatchLauncher::execute(
    const ExecutionBatchDispatch& dispatch, const KvDispatchLease& lease) {
  if (request_registry_ != nullptr) {
    validate_multi_request_dispatch(dispatch);
  } else {
    validate_single_request_dispatch(dispatch);
  }
  lease.validate();
  require(lease.state == KvDispatchLease::State::kPrepared,
          "session-native launcher requires a prepared KV lease");
  require(!pending_transactions_.contains(lease.lease_id),
          "session-native launcher already has this lease pending");
  for (const auto& [pending_lease_id, transaction] : pending_transactions_) {
    (void)pending_lease_id;
    for (const auto& pending_sequence : transaction.sequences) {
      for (const auto& sequence : dispatch.batch.sequences) {
        require(pending_sequence.sequence_id != sequence.sequence_id,
                "request already has a pending native transaction");
      }
    }
  }
  ExecutionBatchResult result;
  result.dispatch_id = dispatch.dispatch_id;
  result.dispatch_hash = dispatch.hash();
  result.lease_id = lease.lease_id;
  PendingTransaction pending;
  pending.dispatch_hash = dispatch.hash();
  pending.lease_id = lease.lease_id;
  pending.sequences.reserve(dispatch.batch.sequences.size());
  std::vector<CudaSessionExecutionView> views;
  views.reserve(dispatch.batch.sequences.size());

  // Complete all validation and device snapshots before any request mutates
  // KV or recurrent state. A later request cannot invalidate an earlier one.
  for (std::size_t index = 0; index < dispatch.batch.sequences.size(); ++index) {
    const auto& sequence = dispatch.batch.sequences[index];
    const auto& current = dispatch.continuations[index];
    const auto& ownership = dispatch.kv_ownership[index];
    CudaSessionRequestContext* request_context = nullptr;
    CudaSessionRequestState* request_state = request_state_;
    CudaSessionExecutionView view = execution_view_;
    if (request_registry_ != nullptr) {
      request_context = request_registry_->find(sequence.sequence_id);
      require(request_context != nullptr, "request context disappeared during execution");
      require(request_context->continuation_state.has_value(),
              "request continuation disappeared during execution");
      request_state = &*request_context->continuation_state;
      view = make_cuda_session_execution_view(*execution_view_.shared_model, *request_context);
      view.validate_request_state(*request_state);
    } else {
      request_context = &execution_view_.request();
      require(request_state != nullptr, "single-request state is missing during execution");
    }
    CudaSessionRequestCheckpoint checkpoint;
    checkpoint.capture(*request_context, *request_state);
    require(ownership.write_token_count <=
                std::numeric_limits<std::uint64_t>::max() - current.next_token_position &&
                ownership.write_token_count <=
                    std::numeric_limits<std::uint64_t>::max() - current.kv_visible_length,
            "session-native launcher frontier overflow");
    auto next = current;
    next.next_token_position += ownership.write_token_count;
    next.kv_visible_length += ownership.write_token_count;
    next.rollback_token_position = current.next_token_position;
    next.rollback_kv_visible_length = current.kv_visible_length;
    require(next.recurrent_state_epoch != std::numeric_limits<std::uint64_t>::max(),
            "session-native launcher recurrent epoch overflow");
    ++next.recurrent_state_epoch;
    next.validate();
    pending.sequences.push_back({sequence.sequence_id, std::move(next), std::move(checkpoint)});
    views.push_back(view);
  }
  const bool inserted =
      pending_transactions_.emplace(lease.lease_id, std::move(pending)).second;
  require(inserted, "session-native launcher could not retain the transaction checkpoint");
  try {
    for (std::size_t index = 0; index < dispatch.batch.sequences.size(); ++index) {
      const auto& sequence = dispatch.batch.sequences[index];
      const auto& current = dispatch.continuations[index];
      const auto& ownership = dispatch.kv_ownership[index];
      const auto step = continuation_step_
                            ? continuation_step_(views[index], options_,
                                                 current.next_token_position,
                                                 sequence.token_ids.front())
                            : compute_cuda_session_continuation_step(
                                  views[index], options_, current.next_token_position,
                                  sequence.token_ids.front());
      ExecutionSequenceResult sequence_result;
      sequence_result.request_id = sequence.request_id;
      sequence_result.sequence_id = sequence.sequence_id;
      sequence_result.status = ExecutionSequenceStatus::kCommitted;
      sequence_result.read_token_count = ownership.read_token_count;
      sequence_result.write_token_count = ownership.write_token_count;
      sequence_result.committed_token_count = ownership.write_token_count;
      sequence_result.generated_token_ids = {step.next_token_id};
      result.sequences.push_back(std::move(sequence_result));
    }
    result.validate(dispatch);
  } catch (...) {
    const auto execution_error = std::current_exception();
    rollback(dispatch, lease);
    std::rethrow_exception(execution_error);
  }
  return result;
}

void CudaSessionNativeBatchLauncher::rollback(const ExecutionBatchDispatch& dispatch,
                                              const KvDispatchLease& lease) {
  dispatch.validate();
  lease.validate();
  const auto pending = pending_transactions_.find(lease.lease_id);
  if (pending == pending_transactions_.end()) {
    return;
  }
  require(pending->second.dispatch_hash == dispatch.hash(),
          "rollback dispatch does not match pending native transaction");
  for (auto& sequence : pending->second.sequences) {
    CudaSessionRequestContext* context = nullptr;
    if (request_registry_ != nullptr) {
      context = request_registry_->find(sequence.sequence_id);
      require(context != nullptr, "request context disappeared before rollback");
      require(context->continuation_state.has_value(),
              "request continuation disappeared before rollback");
    } else {
      context = &execution_view_.request();
      require(request_state_ != nullptr, "single-request state disappeared before rollback");
    }
    const auto& state = request_registry_ != nullptr
                            ? *context->continuation_state
                            : *request_state_;
    sequence.checkpoint.validate_destination(*context, state);
  }
  for (auto& sequence : pending->second.sequences) {
    auto* context = request_registry_ != nullptr
                        ? request_registry_->find(sequence.sequence_id)
                        : &execution_view_.request();
    auto& state = request_registry_ != nullptr
                      ? *context->continuation_state
                      : *request_state_;
    sequence.checkpoint.restore(*context, state);
  }
  if (native_rollback_) {
    native_rollback_(dispatch, lease);
  }
  pending_transactions_.erase(pending);
}

void CudaSessionNativeBatchLauncher::commit(const ExecutionBatchDispatch& dispatch,
                                            const ExecutionBatchResult& result,
                                            const KvDispatchLease& lease) {
  dispatch.validate();
  result.validate(dispatch);
  lease.validate();
  require(lease.state == KvDispatchLease::State::kCommitted,
          "session-native launcher requires a committed KV lease");
  require(result.all_committed(), "session-native launcher cannot commit a partial result");
  const auto pending = pending_transactions_.find(lease.lease_id);
  require(pending != pending_transactions_.end() &&
              pending->second.dispatch_hash == dispatch.hash(),
          "commit dispatch does not match pending native transaction");
  require(pending->second.sequences.size() == dispatch.batch.sequences.size(),
          "session-native launcher pending frontier count does not match dispatch");
  if (native_commit_) {
    native_commit_(dispatch, result, lease);
  }
  for (const auto& sequence : pending->second.sequences) {
    if (request_registry_ == nullptr) {
      require(request_state_ != nullptr, "single-request state disappeared before commit");
      request_state_->commit(sequence.next_state);
    }
  }
  pending_transactions_.erase(pending);
}

}  // namespace cubulate::runtime
