#include "cubulate/runtime/execution_continuation_executor.hpp"

#include <limits>
#include <stdexcept>
#include <string>

namespace cubulate::runtime {
namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::invalid_argument("invalid continuation executor: " + message);
  }
}

}  // namespace

void ExecutionContinuationStep::validate(const ExecutionContinuationState& current) const {
  require(schema_version == kCurrentSchemaVersion,
          "continuation step schema version is unsupported");
  current.validate();
  result.validate();
  next_state.validate();
  require(result.request_id == current.request_id,
          "continuation result request id does not match current state");
  require(result.sequence_id == current.sequence_id,
          "continuation result sequence id does not match current state");
  require(next_state.request_id == current.request_id,
          "next continuation request id does not match current state");
  require(next_state.sequence_id == current.sequence_id,
          "next continuation sequence id does not match current state");
  require(next_state.graph_identity == current.graph_identity,
          "continuation graph identity changed during one step");
  require(next_state.workspace_identity == current.workspace_identity,
          "continuation workspace identity changed during one step");
  if (result.status == ExecutionSequenceStatus::kCommitted) {
    require(result.write_token_count <=
                std::numeric_limits<std::uint64_t>::max() - current.next_token_position,
            "continuation token frontier overflow");
    require(result.write_token_count <=
                std::numeric_limits<std::uint64_t>::max() - current.kv_visible_length,
            "continuation KV frontier overflow");
    require(next_state.next_token_position ==
                current.next_token_position + result.write_token_count,
            "committed continuation did not advance token frontier by the write count");
    require(next_state.kv_visible_length ==
                current.kv_visible_length + result.write_token_count,
            "committed continuation did not advance KV frontier by the write count");
  } else {
    require(next_state.next_token_position == current.next_token_position,
            "non-committed continuation changed token frontier");
    require(next_state.kv_visible_length == current.kv_visible_length,
            "non-committed continuation changed KV frontier");
  }
}

ContinuationBatchExecutor::ContinuationBatchExecutor(ExecutionContinuationStepFn step,
                                                     ExecutionContinuationRollbackFn rollback,
                                                     ExecutionContinuationCommitFn commit)
    : step_(std::move(step)),
      rollback_hook_(std::move(rollback)),
      commit_hook_(std::move(commit)) {
  if (!step_) {
    throw std::invalid_argument("continuation executor step callback must not be empty");
  }
}

void validate_single_token_continuation_dispatch(
    const ExecutionBatchDispatch& dispatch, const std::size_t index,
    const ExecutionContinuationState& current, const std::string_view backend,
    const std::int32_t device_index) {
  dispatch.validate();
  current.validate();
  require(dispatch.batch.sequences.size() == 1 && dispatch.continuations.size() == 1 &&
              dispatch.kv_ownership.size() == 1 && index == 0,
          "single-token continuation requires exactly one sequence");
  require(dispatch.batch.work_kind == BatchWorkKind::kDecode,
          "single-token continuation requires decode work");
  require(dispatch.placement.backend == backend &&
              dispatch.placement.device_index == device_index,
          "single-token continuation placement does not match the backend device");
  require(!dispatch.graph_required && !dispatch.batch.graph_key.enabled,
          "single-token continuation does not support graph dispatch");
  const auto& sequence = dispatch.batch.sequences.front();
  const auto& ownership = dispatch.kv_ownership.front();
  require(sequence.num_new_tokens == 1 && sequence.token_ids.size() == 1 &&
              sequence.positions.size() == 1 && sequence.draft_slots == 0,
          "single-token continuation requires one non-draft token");
  require(current.initialized && current.rollback_supported && ownership.allow_rollback,
          "single-token continuation requires hydrated and rollback-capable state");
  require(current.request_id == sequence.request_id &&
              current.sequence_id == sequence.sequence_id,
          "single-token continuation state identity does not match the sequence");
  require(current.next_token_position == sequence.computed_token_count &&
              current.kv_visible_length == current.next_token_position &&
              ownership.read_token_count == current.kv_visible_length &&
              sequence.positions.front() == current.next_token_position,
          "single-token continuation frontier does not match the scheduled position");
  require(sequence.token_ids.front() >= 0,
          "single-token continuation token id must be non-negative");
}

ExecutionBatchResult ContinuationBatchExecutor::execute(const ExecutionBatchDispatch& dispatch,
                                                        const KvDispatchLease& lease) {
  dispatch.validate();
  require(!pending_valid_, "continuation executor has an uncommitted step");
  require(lease.state == KvDispatchLease::State::kPrepared,
          "continuation executor requires a prepared lease");
  pending_ = {};
  pending_.dispatch_hash = dispatch.hash();
  pending_.lease_id = lease.lease_id;
  pending_.next_states.reserve(dispatch.continuations.size());
  pending_valid_ = true;

  ExecutionBatchResult result;
  result.dispatch_id = dispatch.dispatch_id;
  result.dispatch_hash = pending_.dispatch_hash;
  result.lease_id = lease.lease_id;
  result.sequences.reserve(dispatch.continuations.size());
  try {
    for (std::size_t index = 0; index < dispatch.continuations.size(); ++index) {
      const auto& input = dispatch.continuations[index];
      const auto found = committed_states_.find(input.sequence_id);
      const auto& current = found == committed_states_.end() ? input : found->second;
      require(current.request_id == input.request_id && current.sequence_id == input.sequence_id,
              "continuation state identity does not match dispatch");
      require(current.next_token_position == input.next_token_position,
              "dispatch continuation token frontier is stale");
      require(current.kv_visible_length == input.kv_visible_length,
              "dispatch continuation KV frontier is stale");
      require(current.graph_identity == input.graph_identity,
              "dispatch continuation graph identity is stale");
      require(current.workspace_identity == input.workspace_identity,
              "dispatch continuation workspace identity is stale");
      // Scheduler snapshots do not own backend recurrent handles. A zero
      // recurrent identity is therefore a wildcard; once an adapter publishes
      // a non-zero identity it is checked on the next hydrated dispatch.
      if (input.initialized || input.recurrent_state_epoch != 0 ||
          input.recurrent_state_identity != 0) {
        require(current.initialized == input.initialized &&
                    current.recurrent_state_epoch == input.recurrent_state_epoch &&
                    current.recurrent_state_identity == input.recurrent_state_identity,
                "dispatch continuation recurrent state identity is stale");
      }
      auto step = step_(dispatch, index, current);
      step.validate(current);
      result.sequences.push_back(step.result);
      pending_.next_states.push_back(std::move(step.next_state));
    }
    result.validate(dispatch);
    return result;
  } catch (...) {
    // Leave the transaction marked pending so the coordinator can invoke the
    // rollback hook even when native work throws before a receipt is formed.
    throw;
  }
}

void ContinuationBatchExecutor::rollback(const ExecutionBatchDispatch& dispatch,
                                         const KvDispatchLease& lease) {
  require(pending_valid_, "continuation executor has no staged step to roll back");
  require(pending_.dispatch_hash == dispatch.hash(),
          "continuation rollback dispatch identity does not match staged state");
  require(pending_.lease_id == lease.lease_id,
          "continuation rollback lease does not match staged state");
  if (rollback_hook_) {
    rollback_hook_(dispatch, lease);
  }
  pending_ = {};
  pending_valid_ = false;
}

void ContinuationBatchExecutor::commit(const ExecutionBatchDispatch& dispatch,
                                       const ExecutionBatchResult& result,
                                       const KvDispatchLease& lease) {
  require(pending_valid_, "continuation executor has no staged step to commit");
  require(pending_.dispatch_hash == dispatch.hash(),
          "continuation commit dispatch identity does not match staged state");
  require(pending_.lease_id == lease.lease_id,
          "continuation commit lease does not match staged state");
  result.validate(dispatch);
  require(result.all_committed(), "continuation executor cannot commit a partial result");
  require(pending_.next_states.size() == dispatch.continuations.size(),
          "continuation staged state count does not match dispatch");
  // Publish request-owned native context only after the scheduler/coordinator
  // has accepted the receipt. The hook is deliberately absent from execute(),
  // so a native failure or allocator rollback leaves the prior state intact.
  if (commit_hook_) {
    for (const auto& state : pending_.next_states) {
      commit_hook_(state);
    }
  }
  for (const auto& state : pending_.next_states) {
    committed_states_[state.sequence_id] = state;
  }
  pending_ = {};
  pending_valid_ = false;
}

const ExecutionContinuationState* ContinuationBatchExecutor::state(
    std::uint64_t sequence_id) const noexcept {
  const auto found = committed_states_.find(sequence_id);
  return found == committed_states_.end() ? nullptr : &found->second;
}

}  // namespace cubulate::runtime
