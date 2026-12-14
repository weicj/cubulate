#include "cubulate/runtime/request_context_coordinator.hpp"

#include <algorithm>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace cubulate::runtime {
namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::invalid_argument("invalid request context coordinator: " + message);
  }
}

void require_schema(std::uint32_t schema, std::uint32_t current, const char* type) {
  require(schema == current,
          std::string(type) + " schema version is unsupported (expected " +
              std::to_string(current) + ")");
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
        if (character < 0x20U) {
          constexpr char kHex[] = "0123456789abcdef";
          result += "\\u00";
          result.push_back(kHex[(character >> 4U) & 0x0fU]);
          result.push_back(kHex[character & 0x0fU]);
        } else {
          result.push_back(static_cast<char>(character));
        }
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

template <typename Integer>
void append_integer(std::string& output, bool& first, std::string_view name, Integer value) {
  append_field(output, first, name, std::to_string(value));
}

void append_bool(std::string& output, bool& first, std::string_view name, bool value) {
  append_field(output, first, name, value ? "true" : "false");
}

std::string integer_array(const std::vector<std::uint64_t>& values) {
  std::string result{"["};
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) {
      result.push_back(',');
    }
    result += std::to_string(values[index]);
  }
  result.push_back(']');
  return result;
}

bool contains(const std::vector<std::uint64_t>& values, std::uint64_t value) noexcept {
  return std::find(values.begin(), values.end(), value) != values.end();
}

void require_unique(const std::vector<std::uint64_t>& values, const char* name) {
  for (std::size_t index = 0; index < values.size(); ++index) {
    require(!contains(std::vector<std::uint64_t>(values.begin(), values.begin() + index),
                     values[index]),
            std::string(name) + " must be unique");
  }
}

void validate_dispatch_identity(const ExecutionBatchDispatch& dispatch) {
  require(dispatch.dispatch_id != 0, "dispatch id must be non-zero");
  require(dispatch.hash() != 0, "dispatch hash must be non-zero");
  std::vector<std::string> request_ids;
  std::vector<std::uint64_t> sequence_ids;
  request_ids.reserve(dispatch.batch.sequences.size());
  sequence_ids.reserve(dispatch.batch.sequences.size());
  for (const auto& sequence : dispatch.batch.sequences) {
    require(!sequence.request_id.empty(), "dispatch request id must not be empty");
    require(sequence.sequence_id != 0, "dispatch sequence id must be non-zero");
    require(std::find(request_ids.begin(), request_ids.end(), sequence.request_id) ==
                request_ids.end(),
            "duplicate request context in dispatch: " + sequence.request_id);
    require(!contains(sequence_ids, sequence.sequence_id),
            "duplicate sequence context in dispatch: " +
                std::to_string(sequence.sequence_id));
    request_ids.push_back(sequence.request_id);
    sequence_ids.push_back(sequence.sequence_id);
  }
}

void validate_registry_identity(const RequestContextRegistry& registry) {
  std::vector<std::string> request_ids;
  std::vector<std::uint64_t> sequence_ids;
  request_ids.reserve(registry.size());
  sequence_ids.reserve(registry.size());
  for (std::size_t index = 0; index < registry.size(); ++index) {
    const auto* adapter = registry.at(index);
    require(adapter != nullptr, "registry contains a null context adapter");
    const auto snapshot = adapter->snapshot();
    snapshot.validate();
    require(std::find(request_ids.begin(), request_ids.end(), snapshot.request_id) ==
                request_ids.end(),
            "registry contains duplicate request context: " + snapshot.request_id);
    require(!contains(sequence_ids, snapshot.sequence_id),
            "registry contains duplicate sequence context: " +
                std::to_string(snapshot.sequence_id));
    request_ids.push_back(snapshot.request_id);
    sequence_ids.push_back(snapshot.sequence_id);
  }
}

void validate_frontier(const ExecutionContinuationState& dispatch_state,
                       const RequestContextSnapshot& context,
                       const KvOwnership& ownership) {
  const auto& current = context.continuation;
  require(current.request_id == dispatch_state.request_id,
          "request_id does not match registry context");
  require(current.sequence_id == dispatch_state.sequence_id,
          "sequence_id does not match registry context");
  require(current.next_token_position == dispatch_state.next_token_position &&
              current.kv_visible_length == dispatch_state.kv_visible_length,
          "registry context frontier is stale");
  require(current.graph_identity == 0 ||
              current.graph_identity == dispatch_state.graph_identity,
          "registry graph identity does not match dispatch");
  require(current.workspace_identity == 0 ||
              current.workspace_identity == dispatch_state.workspace_identity,
          "registry workspace identity does not match dispatch");
  if (dispatch_state.recurrent_state_identity != 0) {
    require(current.recurrent_state_identity == dispatch_state.recurrent_state_identity,
            "registry recurrent identity does not match dispatch");
  }
  if (dispatch_state.recurrent_state_epoch != 0) {
    require(current.recurrent_state_epoch == dispatch_state.recurrent_state_epoch,
            "registry recurrent epoch does not match dispatch");
  }
  if (dispatch_state.initialized) {
    require(current.initialized, "dispatch requires a hydrated registry context");
  }
  if (dispatch_state.rollback_supported) {
    require(current.rollback_supported,
            "dispatch requires rollback-capable registry context");
  }
  require(ownership.owner_sequence_id == dispatch_state.sequence_id,
          "KV ownership sequence does not match dispatch context");
}

RequestContextHydration make_hydration(const ExecutionBatchDispatch& dispatch,
                                       std::size_t index,
                                       const RequestContextSnapshot& context) {
  const auto& dispatch_state = dispatch.continuations[index];
  const auto& ownership = dispatch.kv_ownership[index];
  RequestContextHydration hydration;
  hydration.dispatch_id = dispatch.dispatch_id;
  hydration.dispatch_hash = dispatch.hash();
  hydration.expected_revision = context.context_revision;
  hydration.next = context;
  hydration.next.request_id = dispatch_state.request_id;
  hydration.next.sequence_id = dispatch_state.sequence_id;
  hydration.next.continuation = dispatch_state;
  if (context.continuation.recurrent_state_identity != 0 &&
      dispatch_state.recurrent_state_identity == 0) {
    hydration.next.continuation.recurrent_state_identity =
        context.continuation.recurrent_state_identity;
  }
  if (context.continuation.recurrent_state_epoch != 0 &&
      dispatch_state.recurrent_state_epoch == 0) {
    hydration.next.continuation.recurrent_state_epoch = context.continuation.recurrent_state_epoch;
  }
  hydration.next.continuation.initialized =
      context.continuation.initialized || dispatch_state.initialized;
  hydration.next.continuation.rollback_supported =
      context.continuation.rollback_supported || dispatch_state.rollback_supported;
  hydration.next.continuation.rollback_token_position =
      context.continuation.rollback_token_position;
  hydration.next.continuation.rollback_kv_visible_length =
      context.continuation.rollback_kv_visible_length;
  hydration.next.kv_identity = context.kv_identity == 0 ? ownership.hash() : context.kv_identity;
  hydration.next.hydrated = true;
  hydration.next.context_revision = context.context_revision;
  hydration.validate();
  return hydration;
}

void require_transaction_match(const RequestContextTransaction& transaction,
                               const RequestContextTransaction& expected) {
  transaction.validate();
  require(transaction.active, "request context transaction is no longer active");
  require(transaction.dispatch_id == expected.dispatch_id &&
              transaction.dispatch_hash == expected.dispatch_hash,
          "request context transaction identity does not match pending dispatch");
  require(transaction.sequence_ids == expected.sequence_ids,
          "request context transaction sequence set does not match pending dispatch");
}

}  // namespace

void RequestContextSnapshot::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "RequestContextSnapshot");
  require(!request_id.empty(), "request context request id must not be empty");
  require(sequence_id != 0, "request context sequence id must be non-zero");
  continuation.validate();
  require(continuation.request_id == request_id,
          "request context continuation request id does not match context");
  require(continuation.sequence_id == sequence_id,
          "request context continuation sequence id does not match context");
  if (hydrated) {
    require(kv_identity != 0, "hydrated request context requires a KV identity");
  }
}

std::uint64_t RequestContextSnapshot::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string RequestContextSnapshot::debug_json() const { return to_debug_json(*this); }

void RequestContextHydration::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "RequestContextHydration");
  require(dispatch_id != 0, "hydration dispatch id must be non-zero");
  require(dispatch_hash != 0, "hydration dispatch hash must be non-zero");
  next.validate();
  require(next.hydrated, "hydration target must be marked hydrated");
}

std::uint64_t RequestContextHydration::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string RequestContextHydration::debug_json() const { return to_debug_json(*this); }

HostRequestContextAdapter::HostRequestContextAdapter(RequestContextSnapshot initial)
    : state_(std::move(initial)) {
  state_.validate();
}

RequestContextSnapshot HostRequestContextAdapter::snapshot() const {
  state_.validate();
  return state_;
}

void HostRequestContextAdapter::stage_hydrate(const RequestContextHydration& hydration) {
  hydration.validate();
  // A successful commit belongs to the completed coordinator transaction.
  // Drop its retained rollback image before accepting the next dispatch.
  if (transaction_state_ == TransactionState::kCommitted) {
    pending_ = {};
    transaction_state_ = TransactionState::kIdle;
  }
  require(transaction_state_ == TransactionState::kIdle,
          "request context already has a staged transaction");
  require(hydration.next.request_id == state_.request_id &&
              hydration.next.sequence_id == state_.sequence_id,
          "hydration identity does not match request context");
  require(hydration.expected_revision == state_.context_revision,
          "request context revision is stale");
  require(state_.continuation.next_token_position ==
              hydration.next.continuation.next_token_position &&
              state_.continuation.kv_visible_length == hydration.next.continuation.kv_visible_length,
          "request context frontier changed before hydration");
  require(state_.continuation.graph_identity == 0 ||
              state_.continuation.graph_identity == hydration.next.continuation.graph_identity,
          "request context graph identity changed before hydration");
  require(state_.continuation.workspace_identity == 0 ||
              state_.continuation.workspace_identity == hydration.next.continuation.workspace_identity,
          "request context workspace identity changed before hydration");
  if (state_.continuation.recurrent_state_identity != 0) {
    require(hydration.next.continuation.recurrent_state_identity ==
                state_.continuation.recurrent_state_identity,
            "request context recurrent identity changed before hydration");
  }
  pending_.dispatch_id = hydration.dispatch_id;
  pending_.dispatch_hash = hydration.dispatch_hash;
  pending_.previous = state_;
  pending_.next = hydration.next;
  transaction_state_ = TransactionState::kStaged;
}

void HostRequestContextAdapter::stage_execution_result(
    const ExecutionBatchDispatch& dispatch, const ExecutionBatchResult& result) {
  dispatch.validate();
  result.validate(dispatch);
  require(result.all_committed(),
          "request context cannot publish a non-committed execution result");
  require(transaction_state_ == TransactionState::kStaged,
          "request context has no staged hydration");
  require(pending_.dispatch_id == dispatch.dispatch_id &&
              pending_.dispatch_hash == dispatch.hash() &&
              result.dispatch_id == dispatch.dispatch_id,
          "request context result identity does not match staged hydration");

  std::size_t result_index = dispatch.batch.sequences.size();
  for (std::size_t index = 0; index < dispatch.batch.sequences.size(); ++index) {
    if (dispatch.batch.sequences[index].sequence_id == state_.sequence_id) {
      result_index = index;
      break;
    }
  }
  require(result_index < dispatch.batch.sequences.size(),
          "request context result does not contain this sequence");
  const auto committed_tokens = result.sequences[result_index].committed_token_count;
  auto& continuation = pending_.next.continuation;
  require(continuation.next_token_position <=
              std::numeric_limits<std::uint64_t>::max() - committed_tokens,
          "request context token frontier overflow");
  require(continuation.kv_visible_length <=
              std::numeric_limits<std::uint64_t>::max() - committed_tokens,
          "request context KV frontier overflow");
  continuation.rollback_token_position = continuation.next_token_position;
  continuation.rollback_kv_visible_length = continuation.kv_visible_length;
  continuation.next_token_position += committed_tokens;
  continuation.kv_visible_length += committed_tokens;
  if (continuation.initialized) {
    require(continuation.recurrent_state_epoch != std::numeric_limits<std::uint64_t>::max(),
            "request context recurrent epoch overflow");
    continuation.recurrent_state_epoch =
        continuation.recurrent_state_epoch == 0 ? 1 : continuation.recurrent_state_epoch + 1;
  }
  continuation.validate();
}

void HostRequestContextAdapter::commit(const std::uint64_t dispatch_id,
                                      const std::uint64_t dispatch_hash) {
  require(transaction_state_ == TransactionState::kStaged,
          "request context has no staged hydration");
  require(pending_.dispatch_id == dispatch_id && pending_.dispatch_hash == dispatch_hash,
          "request context commit identity does not match staged hydration");
  state_ = pending_.next;
  ++state_.context_revision;
  pending_.previous.context_revision = state_.context_revision - 1;
  pending_.next.context_revision = state_.context_revision;
  transaction_state_ = TransactionState::kCommitted;
}

void HostRequestContextAdapter::rollback(const std::uint64_t dispatch_id,
                                         const std::uint64_t dispatch_hash) {
  require(transaction_state_ != TransactionState::kIdle,
          "request context has no transaction to roll back");
  require(pending_.dispatch_id == dispatch_id && pending_.dispatch_hash == dispatch_hash,
          "request context rollback identity does not match staged hydration");
  if (transaction_state_ == TransactionState::kCommitted) {
    state_ = pending_.previous;
  }
  pending_ = {};
  transaction_state_ = TransactionState::kIdle;
  state_.validate();
}

HostRequestContextAdapter& HostRequestContextRegistry::insert(RequestContextSnapshot snapshot) {
  snapshot.validate();
  require(contexts_.find(snapshot.sequence_id) == contexts_.end(),
          "registry already contains sequence context");
  for (const auto& [sequence_id, context] : contexts_) {
    (void)sequence_id;
    require(context->snapshot().request_id != snapshot.request_id,
            "registry already contains request context");
  }
  auto adapter = std::make_unique<HostRequestContextAdapter>(std::move(snapshot));
  auto* result = adapter.get();
  contexts_.emplace(result->snapshot().sequence_id, std::move(adapter));
  return *result;
}

bool HostRequestContextRegistry::erase(const std::uint64_t sequence_id) noexcept {
  return contexts_.erase(sequence_id) != 0;
}

void HostRequestContextRegistry::clear() noexcept { contexts_.clear(); }

RequestContextAdapter* HostRequestContextRegistry::find(const std::uint64_t sequence_id) noexcept {
  const auto found = contexts_.find(sequence_id);
  return found == contexts_.end() ? nullptr : found->second.get();
}

const RequestContextAdapter* HostRequestContextRegistry::find(
    const std::uint64_t sequence_id) const noexcept {
  const auto found = contexts_.find(sequence_id);
  return found == contexts_.end() ? nullptr : found->second.get();
}

RequestContextAdapter* HostRequestContextRegistry::at(const std::size_t index) noexcept {
  if (index >= contexts_.size()) {
    return nullptr;
  }
  auto found = contexts_.begin();
  std::advance(found, static_cast<std::ptrdiff_t>(index));
  return found->second.get();
}

const RequestContextAdapter* HostRequestContextRegistry::at(const std::size_t index) const noexcept {
  if (index >= contexts_.size()) {
    return nullptr;
  }
  auto found = contexts_.begin();
  std::advance(found, static_cast<std::ptrdiff_t>(index));
  return found->second.get();
}

void RequestContextTransaction::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "RequestContextTransaction");
  require(dispatch_id != 0, "transaction dispatch id must be non-zero");
  require(dispatch_hash != 0, "transaction dispatch hash must be non-zero");
  require(!sequence_ids.empty(), "transaction must contain at least one sequence");
  require_unique(sequence_ids, "transaction sequence ids");
}

std::uint64_t RequestContextTransaction::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string RequestContextTransaction::debug_json() const { return to_debug_json(*this); }

RequestContextCoordinator::~RequestContextCoordinator() {
  if (pending_ == nullptr) {
    return;
  }
  try {
    for (auto* adapter : pending_->adapters) {
      adapter->rollback(pending_->transaction.dispatch_id, pending_->transaction.dispatch_hash);
    }
  } catch (...) {
    // Destructors cannot report a failed cleanup. The adapter contract keeps
    // the normal explicit rollback path observable to callers.
  }
}

RequestContextTransaction RequestContextCoordinator::hydrate(
    const ExecutionBatchDispatch& dispatch) {
  require(pending_ == nullptr, "another request context transaction is already active");
  dispatch.validate();
  validate_dispatch_identity(dispatch);
  validate_registry_identity(registry_);

  std::vector<RequestContextAdapter*> adapters;
  std::vector<RequestContextHydration> hydrations;
  adapters.reserve(dispatch.batch.sequences.size());
  hydrations.reserve(dispatch.batch.sequences.size());
  for (std::size_t index = 0; index < dispatch.batch.sequences.size(); ++index) {
    const auto& sequence = dispatch.batch.sequences[index];
    auto* adapter = registry_.find(sequence.sequence_id);
    require(adapter != nullptr,
            "missing request context for sequence " + std::to_string(sequence.sequence_id));
    require(std::find(adapters.begin(), adapters.end(), adapter) == adapters.end(),
            "duplicate request context adapter in dispatch");
    const auto snapshot = adapter->snapshot();
    snapshot.validate();
    validate_frontier(dispatch.continuations[index], snapshot, dispatch.kv_ownership[index]);
    adapters.push_back(adapter);
    hydrations.push_back(make_hydration(dispatch, index, snapshot));
  }

  auto pending = std::make_unique<PendingTransaction>();
  pending->transaction.dispatch_id = dispatch.dispatch_id;
  pending->transaction.dispatch_hash = dispatch.hash();
  pending->transaction.active = true;
  pending->transaction.sequence_ids.reserve(dispatch.batch.sequences.size());
  for (const auto& sequence : dispatch.batch.sequences) {
    pending->transaction.sequence_ids.push_back(sequence.sequence_id);
  }
  pending->transaction.validate();
  pending->adapters = adapters;
  try {
    for (std::size_t index = 0; index < adapters.size(); ++index) {
      adapters[index]->stage_hydrate(hydrations[index]);
    }
  } catch (...) {
    for (std::size_t index = 0; index < adapters.size(); ++index) {
      try {
        adapters[index]->rollback(dispatch.dispatch_id, dispatch.hash());
      } catch (...) {
      }
    }
    throw;
  }
  const auto result = pending->transaction;
  pending_ = std::move(pending);
  return result;
}

void RequestContextCoordinator::commit(RequestContextTransaction& transaction) {
  require(pending_ != nullptr, "no request context transaction is active");
  require_transaction_match(transaction, pending_->transaction);
  try {
    for (auto* adapter : pending_->adapters) {
      adapter->commit(transaction.dispatch_id, transaction.dispatch_hash);
    }
  } catch (...) {
    for (auto* adapter : pending_->adapters) {
      try {
        adapter->rollback(transaction.dispatch_id, transaction.dispatch_hash);
      } catch (...) {
      }
    }
    pending_.reset();
    transaction.active = false;
    throw;
  }
  pending_.reset();
  transaction.active = false;
}

void RequestContextCoordinator::commit(RequestContextTransaction& transaction,
                                       const ExecutionBatchDispatch& dispatch,
                                       const ExecutionBatchResult& result) {
  require(pending_ != nullptr, "no request context transaction is active");
  try {
    require_transaction_match(transaction, pending_->transaction);
    dispatch.validate();
    result.validate(dispatch);
    require(dispatch.dispatch_id == transaction.dispatch_id &&
                dispatch.hash() == transaction.dispatch_hash,
            "request context commit dispatch does not match pending transaction");
    require(result.all_committed(),
            "request context commit requires an all-committed execution result");
    for (auto* adapter : pending_->adapters) {
      adapter->stage_execution_result(dispatch, result);
    }
    for (auto* adapter : pending_->adapters) {
      adapter->commit(transaction.dispatch_id, transaction.dispatch_hash);
    }
  } catch (...) {
    for (auto* adapter : pending_->adapters) {
      try {
        adapter->rollback(transaction.dispatch_id, transaction.dispatch_hash);
      } catch (...) {
      }
    }
    pending_.reset();
    transaction.active = false;
    throw;
  }
  pending_.reset();
  transaction.active = false;
}

void RequestContextCoordinator::rollback(RequestContextTransaction& transaction) {
  require(pending_ != nullptr, "no request context transaction is active");
  require_transaction_match(transaction, pending_->transaction);
  std::string rollback_error;
  for (auto* adapter : pending_->adapters) {
    try {
      adapter->rollback(transaction.dispatch_id, transaction.dispatch_hash);
    } catch (const std::exception& error) {
      if (!rollback_error.empty()) {
        rollback_error += "; ";
      }
      rollback_error += error.what();
    }
  }
  pending_.reset();
  transaction.active = false;
  if (!rollback_error.empty()) {
    throw std::runtime_error("request context rollback failed: " + rollback_error);
  }
}

std::string to_debug_json(const RequestContextSnapshot& value) {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "schema_version", value.schema_version);
  append_string(result, first, "request_id", value.request_id);
  append_integer(result, first, "sequence_id", value.sequence_id);
  append_field(result, first, "continuation", value.continuation.debug_json());
  append_integer(result, first, "kv_identity", value.kv_identity);
  append_integer(result, first, "context_revision", value.context_revision);
  append_bool(result, first, "hydrated", value.hydrated);
  result.push_back('}');
  return result;
}

std::string to_debug_json(const RequestContextHydration& value) {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "schema_version", value.schema_version);
  append_integer(result, first, "dispatch_id", value.dispatch_id);
  append_integer(result, first, "dispatch_hash", value.dispatch_hash);
  append_integer(result, first, "expected_revision", value.expected_revision);
  append_field(result, first, "next", value.next.debug_json());
  result.push_back('}');
  return result;
}

std::string to_debug_json(const RequestContextTransaction& value) {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "schema_version", value.schema_version);
  append_integer(result, first, "dispatch_id", value.dispatch_id);
  append_integer(result, first, "dispatch_hash", value.dispatch_hash);
  append_field(result, first, "sequence_ids", integer_array(value.sequence_ids));
  append_bool(result, first, "active", value.active);
  result.push_back('}');
  return result;
}

}  // namespace cubulate::runtime
