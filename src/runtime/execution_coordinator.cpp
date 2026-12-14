#include "cubulate/runtime/execution_coordinator.hpp"

#include <stdexcept>
#include <string_view>

namespace cubulate::runtime {
namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::invalid_argument("invalid execution batch coordinator: " + message);
  }
}

void require_schema(std::uint32_t schema, std::uint32_t current, const char* type) {
  require(schema == current,
          std::string(type) + " schema version is unsupported (expected " +
              std::to_string(current) + ")");
}

bool valid_commit_state(ExecutionBatchCommitState state) noexcept {
  return state == ExecutionBatchCommitState::kCommitted ||
         state == ExecutionBatchCommitState::kRolledBack;
}

std::string quote(std::string_view value) {
  std::string result;
  result.reserve(value.size() + 2);
  result.push_back('"');
  for (const unsigned char character : value) {
    switch (character) {
      case '"':
        result += "\\\"";
        break;
      case '\\':
        result += "\\\\";
        break;
      case '\n':
        result += "\\n";
        break;
      case '\r':
        result += "\\r";
        break;
      case '\t':
        result += "\\t";
        break;
      default:
        result.push_back(static_cast<char>(character));
        break;
    }
  }
  result.push_back('"');
  return result;
}

void append_field(std::string& output, bool& first, std::string_view name,
                  std::string_view value) {
  if (!first) {
    output.push_back(',');
  }
  first = false;
  output += quote(name);
  output.push_back(':');
  output += value;
}

void append_string(std::string& output, bool& first, std::string_view name,
                   std::string_view value) {
  append_field(output, first, name, quote(value));
}

}  // namespace

const char* execution_batch_commit_state_name(ExecutionBatchCommitState state) noexcept {
  switch (state) {
    case ExecutionBatchCommitState::kCommitted:
      return "committed";
    case ExecutionBatchCommitState::kRolledBack:
      return "rolled_back";
  }
  return "unknown";
}

void ExecutionBatchRunReceipt::validate(const ExecutionBatchDispatch& dispatch) const {
  require_schema(schema_version, kCurrentSchemaVersion, "ExecutionBatchRunReceipt");
  require(valid_commit_state(commit_state), "batch commit state is unsupported");
  result.validate(dispatch);
  if (committed()) {
    require(result.all_committed(), "committed receipt contains a non-committed sequence");
    require(failure_diagnostic.empty(), "committed receipt contains a failure diagnostic");
  } else {
    require(!failure_diagnostic.empty(),
            "rolled-back receipt requires a failure diagnostic");
    require(!result.all_committed(),
            "rolled-back receipt cannot contain an all-committed result");
  }
}

std::string to_debug_json(const ExecutionBatchRunReceipt& value) {
  std::string result{"{"};
  bool first = true;
  append_field(result, first, "schema_version", std::to_string(value.schema_version));
  append_string(result, first, "commit_state",
                execution_batch_commit_state_name(value.commit_state));
  append_field(result, first, "result", value.result.debug_json());
  append_string(result, first, "failure_diagnostic", value.failure_diagnostic);
  result.push_back('}');
  return result;
}

std::uint64_t ExecutionBatchRunReceipt::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string ExecutionBatchRunReceipt::debug_json() const { return to_debug_json(*this); }

ExecutionBatchResult ExecutionBatchCoordinator::make_failure_result(
    const ExecutionBatchDispatch& dispatch, std::uint64_t lease_id,
    const std::string& diagnostic) const {
  ExecutionBatchResult result;
  result.dispatch_id = dispatch.dispatch_id;
  result.dispatch_hash = dispatch.hash();
  result.lease_id = lease_id;
  result.sequences.reserve(dispatch.batch.sequences.size());
  for (const auto& sequence : dispatch.batch.sequences) {
    ExecutionSequenceResult sequence_result;
    sequence_result.request_id = sequence.request_id;
    sequence_result.sequence_id = sequence.sequence_id;
    sequence_result.status = ExecutionSequenceStatus::kFailed;
    sequence_result.read_token_count = sequence.computed_token_count;
    sequence_result.write_token_count = sequence.num_new_tokens;
    sequence_result.diagnostic = diagnostic;
    result.sequences.push_back(std::move(sequence_result));
  }
  return result;
}

ExecutionBatchRunReceipt ExecutionBatchCoordinator::run(
    const ExecutionBatchDispatch& dispatch, ExecutionBatchExecutor& executor) {
  dispatch.validate();
  auto lease = allocator_.prepare(dispatch);
  bool allocator_committed = false;
  bool kv_storage_prepared = false;
    const auto rollback_kv_storage = [&]() {
    if (!kv_storage_prepared) {
      return;
    }
    kv_storage_->rollback(lease);
    kv_storage_prepared = false;
  };
  ExecutionBatchRunReceipt receipt;
  receipt.result.dispatch_id = dispatch.dispatch_id;
  receipt.result.dispatch_hash = dispatch.hash();
  receipt.result.lease_id = lease.lease_id;
  bool executor_state_pending = false;
  RequestContextTransaction context_transaction;
  bool context_transaction_active = false;
  const auto rollback_context = [&]() {
    if (!context_transaction_active) {
      return;
    }
    context_transaction_active = false;
    context_coordinator_->rollback(context_transaction);
  };
  const auto rollback_executor = [&]() {
    if (!executor_state_pending) {
      return;
    }
    executor_state_pending = false;
    executor.rollback(dispatch, lease);
  };

  try {
    if (kv_storage_ != nullptr) {
      kv_storage_->prepare_for_execution(dispatch, lease);
      kv_storage_prepared = true;
    }
    if (context_coordinator_ != nullptr) {
      context_transaction = context_coordinator_->hydrate(dispatch);
      context_transaction_active = true;
    }
    // Mark the executor state as pending before entering backend code: an
    // executor may mutate native state and then throw before returning a
    // receipt.
    executor_state_pending = true;
    receipt.result = executor.execute(dispatch, lease);
    receipt.result.validate(dispatch);
    require(receipt.result.lease_id == lease.lease_id,
            "executor result lease id does not match allocator lease");
    if (!receipt.result.all_committed()) {
      receipt.failure_diagnostic = "executor returned a non-committed sequence result";
      rollback_executor();
      rollback_context();
      rollback_kv_storage();
      allocator_.rollback(lease);
      scheduler_.rollback_execution_batch(dispatch);
      receipt.commit_state = ExecutionBatchCommitState::kRolledBack;
      receipt.validate(dispatch);
      return receipt;
    }

    // Validate the scheduler snapshot before committing ownership. A failure
    // after the host commit is irrecoverable here and must be reconciled by
    // the caller rather than reported as a successful rollback.
    scheduler_.validate_execution_batch_commit(dispatch, receipt.result);
    allocator_.commit(lease);
    allocator_committed = true;
    if (kv_storage_prepared) {
      kv_storage_->commit(lease);
      kv_storage_prepared = false;
    }
    scheduler_.commit_execution_batch(dispatch, receipt.result);
    if (context_transaction_active) {
      context_transaction_active = false;
      context_coordinator_->commit(context_transaction, dispatch, receipt.result);
    }
    receipt.commit_state = ExecutionBatchCommitState::kCommitted;
    receipt.failure_diagnostic.clear();
    executor.commit(dispatch, receipt.result, lease);
    executor_state_pending = false;
    receipt.validate(dispatch);
    return receipt;
  } catch (const std::exception& error) {
    if (allocator_committed || lease.state == KvDispatchLease::State::kCommitted) {
      std::string context_cleanup_error;
      if (context_transaction_active) {
        try {
          rollback_context();
        } catch (const std::exception& rollback_error) {
          context_cleanup_error = rollback_error.what();
        }
      }
      std::string diagnostic =
          "execution batch finalization failed after KV commit; reconciliation required: ";
      diagnostic += error.what();
      if (!context_cleanup_error.empty()) {
        diagnostic += "; request context cleanup failed: ";
        diagnostic += context_cleanup_error;
      }
      throw std::runtime_error(diagnostic);
    }
    try {
      rollback_executor();
    } catch (const std::exception& rollback_error) {
      throw std::runtime_error(std::string("executor state rollback failed; host lease retained for reconciliation: ") +
                               rollback_error.what() + "; lease_id=" +
                               std::to_string(lease.lease_id) + "; original error: " + error.what());
    }
    try {
      rollback_context();
    } catch (const std::exception& rollback_error) {
      throw std::runtime_error(std::string("request context rollback failed; host lease retained for reconciliation: ") +
                               rollback_error.what() + "; lease_id=" +
                               std::to_string(lease.lease_id) + "; original error: " + error.what());
    }
    if (dynamic_cast<const ExecutionBatchKvStorageIndeterminate*>(&error) != nullptr) {
      throw std::runtime_error(std::string("device KV preparation is indeterminate; host lease retained for reconciliation: lease_id=") +
                               std::to_string(lease.lease_id) + "; original error: " + error.what());
    }
    try {
      rollback_kv_storage();
    } catch (const std::exception& rollback_error) {
      throw std::runtime_error(std::string("device KV rollback failed; host lease retained for reconciliation: ") +
                               rollback_error.what() + "; lease_id=" +
                               std::to_string(lease.lease_id) + "; original error: " + error.what());
    }
    if (lease.state == KvDispatchLease::State::kPrepared) {
      try {
        allocator_.rollback(lease);
      } catch (const std::exception& rollback_error) {
        throw std::runtime_error(std::string("execution batch rollback failed: ") +
                                 rollback_error.what() + "; original error: " + error.what());
      }
    }
    std::string diagnostic = error.what();
    try {
      scheduler_.rollback_execution_batch(dispatch);
    } catch (const std::exception& cleanup_error) {
      diagnostic += "; scheduler KV cleanup requires reconciliation: ";
      diagnostic += cleanup_error.what();
    }
    receipt.result = make_failure_result(dispatch, lease.lease_id, diagnostic);
    receipt.failure_diagnostic = diagnostic;
    receipt.commit_state = ExecutionBatchCommitState::kRolledBack;
    receipt.validate(dispatch);
    return receipt;
  }
}

}  // namespace cubulate::runtime
