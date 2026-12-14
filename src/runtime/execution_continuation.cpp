#include "cubulate/runtime/execution_continuation.hpp"

#include <limits>
#include <stdexcept>
#include <string_view>

namespace cubulate::runtime {
namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::invalid_argument("invalid execution continuation: " + message);
  }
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

template <typename Integer>
void append_integer(std::string& output, bool& first, std::string_view name, Integer value) {
  append_field(output, first, name, std::to_string(value));
}

void append_bool(std::string& output, bool& first, std::string_view name, bool value) {
  append_field(output, first, name, value ? "true" : "false");
}

}  // namespace

void ExecutionContinuationState::validate() const {
  require(schema_version == kCurrentSchemaVersion,
          "ExecutionContinuationState schema version is unsupported");
  require(!request_id.empty(), "request_id must not be empty");
  require(sequence_id != 0, "sequence_id must be non-zero");
  require(kv_visible_length <= next_token_position,
          "KV visible length cannot exceed the next token position");
  require(rollback_token_position <= next_token_position,
          "rollback token position cannot exceed the next token position");
  require(rollback_kv_visible_length <= kv_visible_length,
          "rollback KV visible length cannot exceed the current visible length");
  if (initialized) {
    require(recurrent_state_epoch != 0 || recurrent_state_identity != 0,
            "initialized continuation requires recurrent state identity or epoch");
  }
  if (rollback_supported) {
    require(rollback_token_position <= next_token_position,
            "rollback checkpoint is ahead of the current frontier");
  }
}

std::string to_debug_json(const ExecutionContinuationState& value) {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "schema_version", value.schema_version);
  append_string(result, first, "request_id", value.request_id);
  append_integer(result, first, "sequence_id", value.sequence_id);
  append_integer(result, first, "next_token_position", value.next_token_position);
  append_integer(result, first, "kv_visible_length", value.kv_visible_length);
  append_integer(result, first, "recurrent_state_epoch", value.recurrent_state_epoch);
  append_integer(result, first, "recurrent_state_identity", value.recurrent_state_identity);
  append_integer(result, first, "graph_identity", value.graph_identity);
  append_integer(result, first, "workspace_identity", value.workspace_identity);
  append_integer(result, first, "rollback_token_position", value.rollback_token_position);
  append_integer(result, first, "rollback_kv_visible_length", value.rollback_kv_visible_length);
  append_bool(result, first, "initialized", value.initialized);
  append_bool(result, first, "rollback_supported", value.rollback_supported);
  result.push_back('}');
  return result;
}

std::uint64_t ExecutionContinuationState::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string ExecutionContinuationState::debug_json() const { return to_debug_json(*this); }

ExecutionContinuationState ExecutionContinuationState::from_sequence(
    const SequenceBatchPlan& sequence, std::uint64_t graph_identity_value,
    std::uint64_t workspace_identity_value, std::uint64_t recurrent_state_identity_value,
    std::uint64_t recurrent_state_epoch_value, bool initialized_value,
    bool rollback_supported_value) {
  sequence.validate();
  require(sequence.sequence_id != 0, "sequence sequence_id must be non-zero");
  ExecutionContinuationState state;
  state.request_id = sequence.request_id;
  state.sequence_id = sequence.sequence_id;
  state.next_token_position = sequence.computed_token_count;
  state.kv_visible_length = sequence.computed_token_count;
  state.recurrent_state_epoch = recurrent_state_epoch_value;
  state.recurrent_state_identity = recurrent_state_identity_value;
  state.graph_identity = graph_identity_value;
  state.workspace_identity = workspace_identity_value;
  state.rollback_token_position = sequence.computed_token_count;
  state.rollback_kv_visible_length = sequence.computed_token_count;
  state.initialized = initialized_value;
  state.rollback_supported = rollback_supported_value;
  state.validate();
  return state;
}

}  // namespace cubulate::runtime
