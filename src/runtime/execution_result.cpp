#include "cubulate/runtime/execution_result.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace cubulate::runtime {
namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::invalid_argument("invalid execution result: " + message);
  }
}

void require_schema(std::uint32_t schema, std::uint32_t current, const char* type) {
  require(schema == current,
          std::string(type) + " schema version is unsupported (expected " +
              std::to_string(current) + ")");
}

bool valid_status(ExecutionSequenceStatus status) noexcept {
  return status == ExecutionSequenceStatus::kCommitted ||
         status == ExecutionSequenceStatus::kRetryable ||
         status == ExecutionSequenceStatus::kCanceled ||
         status == ExecutionSequenceStatus::kFailed;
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

std::string result_array(const std::vector<ExecutionSequenceResult>& values) {
  std::string result{"["};
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) {
      result.push_back(',');
    }
    result += to_debug_json(values[index]);
  }
  result.push_back(']');
  return result;
}

std::string token_array(const std::vector<std::int64_t>& values) {
  std::string result{"["};
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) result.push_back(',');
    result += std::to_string(values[index]);
  }
  result.push_back(']');
  return result;
}

}  // namespace

const char* execution_sequence_status_name(ExecutionSequenceStatus status) noexcept {
  switch (status) {
    case ExecutionSequenceStatus::kCommitted:
      return "committed";
    case ExecutionSequenceStatus::kRetryable:
      return "retryable";
    case ExecutionSequenceStatus::kCanceled:
      return "canceled";
    case ExecutionSequenceStatus::kFailed:
      return "failed";
  }
  return "unknown";
}

void ExecutionSequenceResult::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "ExecutionSequenceResult");
  require(!request_id.empty(), "result request_id must not be empty");
  require(valid_status(status), "result sequence status is unsupported");
  require(write_token_count <= std::numeric_limits<std::uint64_t>::max() - read_token_count,
          "result token counts overflow");
  if (status == ExecutionSequenceStatus::kCommitted) {
    require(committed_token_count == write_token_count,
            "committed result token count does not match write count");
    require(diagnostic.empty(), "committed result must not contain a failure diagnostic");
    require(generated_token_ids.empty() ||
                generated_token_ids.size() == committed_token_count,
            "generated token count does not match committed token count");
    require(std::all_of(generated_token_ids.begin(), generated_token_ids.end(),
                        [](std::int64_t token) { return token >= 0; }),
            "generated token ids must be non-negative");
  } else {
    require(committed_token_count == 0,
            "non-committed result cannot publish committed tokens");
    require(!diagnostic.empty(), "non-committed result requires a diagnostic");
    require(generated_token_ids.empty(), "non-committed result cannot publish generated tokens");
  }
}

std::string to_debug_json(const ExecutionSequenceResult& value) {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "schema_version", value.schema_version);
  append_string(result, first, "request_id", value.request_id);
  append_integer(result, first, "sequence_id", value.sequence_id);
  append_string(result, first, "status", execution_sequence_status_name(value.status));
  append_integer(result, first, "read_token_count", value.read_token_count);
  append_integer(result, first, "write_token_count", value.write_token_count);
  append_integer(result, first, "committed_token_count", value.committed_token_count);
  append_field(result, first, "generated_token_ids", token_array(value.generated_token_ids));
  append_string(result, first, "diagnostic", value.diagnostic);
  result.push_back('}');
  return result;
}

std::uint64_t ExecutionSequenceResult::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string ExecutionSequenceResult::debug_json() const { return to_debug_json(*this); }

void ExecutionBatchResult::validate(const ExecutionBatchDispatch& dispatch) const {
  require_schema(schema_version, kCurrentSchemaVersion, "ExecutionBatchResult");
  dispatch.validate();
  require(dispatch_id == dispatch.dispatch_id, "result dispatch id does not match dispatch");
  require(dispatch_hash == dispatch.hash(), "result dispatch hash does not match dispatch");
  require(lease_id != 0, "result lease id must be non-zero");
  require(sequences.size() == dispatch.batch.sequences.size(),
          "result sequence count does not match dispatch");
  for (std::size_t index = 0; index < sequences.size(); ++index) {
    const auto& result = sequences[index];
    result.validate();
    const auto& sequence = dispatch.batch.sequences[index];
    require(result.request_id == sequence.request_id,
            "result request id does not match dispatch order");
    require(result.sequence_id == sequence.sequence_id,
            "result sequence id does not match dispatch order");
    const auto& ownership = dispatch.kv_ownership[index];
    require(result.read_token_count == ownership.read_token_count,
            "result read token count does not match dispatch");
    require(result.write_token_count == ownership.write_token_count,
            "result write token count does not match dispatch");
  }
  for (std::size_t index = 0; index < sequences.size(); ++index) {
    for (std::size_t previous = 0; previous < index; ++previous) {
      require(sequences[previous].request_id != sequences[index].request_id,
              "result request ids must be unique");
      require(sequences[previous].sequence_id != sequences[index].sequence_id,
              "result sequence ids must be unique");
    }
  }
}

bool ExecutionBatchResult::all_committed() const noexcept {
  return !sequences.empty() &&
         std::all_of(sequences.begin(), sequences.end(), [](const auto& result) {
           return result.status == ExecutionSequenceStatus::kCommitted;
         });
}

std::string to_debug_json(const ExecutionBatchResult& value) {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "schema_version", value.schema_version);
  append_integer(result, first, "dispatch_id", value.dispatch_id);
  append_integer(result, first, "dispatch_hash", value.dispatch_hash);
  append_integer(result, first, "lease_id", value.lease_id);
  append_field(result, first, "sequences", result_array(value.sequences));
  result.push_back('}');
  return result;
}

std::uint64_t ExecutionBatchResult::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string ExecutionBatchResult::debug_json() const { return to_debug_json(*this); }

}  // namespace cubulate::runtime
