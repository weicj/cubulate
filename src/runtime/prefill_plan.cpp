#include "cubulate/runtime/prefill_plan.hpp"

#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace cubulate::runtime {
namespace {

constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

void require(bool condition, std::string_view message) {
  if (!condition) {
    throw std::invalid_argument("invalid prefill plan: " + std::string(message));
  }
}

void require_non_empty(std::string_view value, std::string_view field) {
  require(!value.empty(), std::string(field) + " must not be empty");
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
      case '\b':
        result += "\\b";
        break;
      case '\f':
        result += "\\f";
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

std::uint64_t stable_hash(std::string_view value) noexcept {
  std::uint64_t result = kFnvOffset;
  for (const unsigned char byte : value) {
    result ^= byte;
    result *= kFnvPrime;
  }
  return result;
}

void validate_common(const PrefillWorkspacePlan& value) {
  require(value.schema_version == PrefillWorkspacePlan::kCurrentSchemaVersion,
          "schema_version is unsupported");
  require(value.backend == "host", "backend must be host for this contract");
  require_non_empty(value.route, "route");
  require(value.prompt_token_count != 0, "prompt_token_count must be greater than zero");
  require(value.chunk_size != 0, "chunk_size must be greater than zero");
  require(value.chunk_size <= value.prompt_token_count,
          "chunk_size cannot exceed prompt_token_count");
  require(value.max_activation_tokens != 0, "max_activation_tokens must be greater than zero");
  require(value.max_activation_tokens >= value.chunk_size,
          "max_activation_tokens cannot be below chunk_size");
  require(value.workspace_bytes != 0, "workspace_bytes must be greater than zero");
  require(value.kv_reservation_tokens != 0,
          "kv_reservation_tokens must be greater than zero");
  require(value.kv_reservation_tokens >= value.chunk_size,
          "KV reservation tokens cannot be below chunk_size");
  require(value.kv_reservation_bytes != 0, "kv_reservation_bytes must be greater than zero");
  require(value.prefix_length <= value.token_start,
          "prefix_length cannot exceed token_start");
  require(value.token_start <= value.prompt_token_count,
          "token_start cannot exceed prompt_token_count");
  require(value.chunk_size <= value.prompt_token_count - value.token_start,
          "chunk window exceeds prompt_token_count");
  if (value.workspace_ready) {
    require(!value.out_of_memory, "ready workspace cannot be marked out_of_memory");
  }
  if (value.kv_reservation_ready) {
    require(!value.out_of_memory, "ready KV reservation cannot be marked out_of_memory");
  }
  if (!value.workspace_ready && !value.kv_reservation_ready) {
    require(value.out_of_memory || value.fallback_used,
            "unready workspace and KV reservation require OOM or fallback evidence");
  }
  if (value.graph_eligible) {
    require(value.workspace_ready && value.kv_reservation_ready,
            "graph eligibility requires ready workspace and KV reservation");
    require(!value.fallback_used && !value.out_of_memory,
            "fallback or OOM plan cannot be graph eligible");
  }
  if (value.fallback_used) {
    require_non_empty(value.fallback_reason, "fallback_reason");
    require_non_empty(value.fallback_route, "fallback_route");
    require(value.fallback_route != value.route, "fallback_route must differ from route");
  } else {
    require(value.fallback_reason.empty() && value.fallback_route.empty(),
            "fallback fields must be empty when fallback_used is false");
  }
  if (value.out_of_memory) {
    require_non_empty(value.oom_reason, "oom_reason");
  } else {
    require(value.oom_reason.empty(), "oom_reason requires out_of_memory=true");
  }
}

}  // namespace

void PrefillWorkspacePlan::validate() const { validate_common(*this); }

std::uint64_t PrefillWorkspacePlan::hash() const noexcept {
  try {
    return stable_hash(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string to_debug_json(const PrefillWorkspacePlan& value) {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "schema_version", value.schema_version);
  append_string(result, first, "backend", value.backend);
  append_string(result, first, "route", value.route);
  append_integer(result, first, "prompt_token_count", value.prompt_token_count);
  append_integer(result, first, "chunk_size", value.chunk_size);
  append_integer(result, first, "max_activation_tokens", value.max_activation_tokens);
  append_integer(result, first, "workspace_bytes", value.workspace_bytes);
  append_integer(result, first, "kv_reservation_tokens", value.kv_reservation_tokens);
  append_integer(result, first, "kv_reservation_bytes", value.kv_reservation_bytes);
  append_integer(result, first, "token_start", value.token_start);
  append_integer(result, first, "prefix_length", value.prefix_length);
  append_bool(result, first, "workspace_ready", value.workspace_ready);
  append_bool(result, first, "kv_reservation_ready", value.kv_reservation_ready);
  append_bool(result, first, "graph_eligible", value.graph_eligible);
  append_bool(result, first, "fallback_used", value.fallback_used);
  append_bool(result, first, "out_of_memory", value.out_of_memory);
  append_string(result, first, "fallback_reason", value.fallback_reason);
  append_string(result, first, "fallback_route", value.fallback_route);
  append_string(result, first, "oom_reason", value.oom_reason);
  result.push_back('}');
  return result;
}

std::string PrefillWorkspacePlan::debug_json() const { return to_debug_json(*this); }

void ChunkedPrefillPlan::validate() const {
  validate_common(*this);
  require(chunk_schema_version == kCurrentSchemaVersion,
          "chunk_schema_version is unsupported");
  require(chunk_count != 0, "chunk_count must be greater than zero");
  require(chunk_index < chunk_count, "chunk_index must be below chunk_count");
  if (final_chunk) {
    require(chunk_index + 1 == chunk_count,
            "final_chunk must be the last chunk");
  } else {
    require(chunk_index + 1 < chunk_count,
            "non-final chunk must have a following chunk");
  }
}

std::uint64_t ChunkedPrefillPlan::hash() const noexcept {
  try {
    return stable_hash(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string to_debug_json(const ChunkedPrefillPlan& value) {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "chunk_schema_version", value.chunk_schema_version);
  append_integer(result, first, "chunk_index", value.chunk_index);
  append_integer(result, first, "chunk_count", value.chunk_count);
  append_bool(result, first, "final_chunk", value.final_chunk);
  const auto workspace_json = to_debug_json(static_cast<const PrefillWorkspacePlan&>(value));
  // The base object is already deterministic JSON. Embed its fields under a
  // stable key so chunk identity includes both the window and chunk position.
  append_field(result, first, "workspace", workspace_json);
  result.push_back('}');
  return result;
}

std::string ChunkedPrefillPlan::debug_json() const { return to_debug_json(*this); }

}  // namespace cubulate::runtime
