#include "cubulate/runtime/cuda_session_request_state.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace cubulate::runtime {
namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::invalid_argument(std::string("invalid CUDA session request state: ") + message);
  }
}

void append_field(std::string& output, bool& first, const char* name, std::string value) {
  if (!first) {
    output.push_back(',');
  }
  first = false;
  output.push_back('"');
  output += name;
  output += "\":";
  output += std::move(value);
}

void append_integer(std::string& output, bool& first, const char* name, std::uint64_t value) {
  append_field(output, first, name, std::to_string(value));
}

void append_bool(std::string& output, bool& first, const char* name, bool value) {
  append_field(output, first, name, value ? "true" : "false");
}

void append_string(std::string& output, bool& first, const char* name,
                   const std::string& value) {
  std::string escaped{"\""};
  for (const char character : value) {
    if (character == '\"' || character == '\\') {
      escaped.push_back('\\');
    }
    escaped.push_back(character);
  }
  escaped.push_back('\"');
  append_field(output, first, name, std::move(escaped));
}

std::uint64_t hash_string(const std::string& value) noexcept {
  constexpr std::uint64_t offset = UINT64_C(14695981039346656037);
  constexpr std::uint64_t prime = UINT64_C(1099511628211);
  std::uint64_t hash = offset;
  for (const unsigned char character : value) {
    hash ^= character;
    hash *= prime;
  }
  return hash;
}

void mix_hash(std::uint64_t& value, const std::uint64_t input) noexcept {
  value ^= input + UINT64_C(0x9e3779b97f4a7c15) + (value << 6) + (value >> 2);
}

}  // namespace

void CudaSessionSharedBinding::validate() const {
  require(schema_version == kCurrentSchemaVersion, "unsupported binding schema version");
  require(!model_path.empty(), "bound model path must not be empty");
  require(device_index >= 0, "bound device index must be non-negative");
  require(execution_route_hash != 0, "bound execution route hash must be non-zero");
}

std::uint64_t CudaSessionSharedBinding::hash() const noexcept {
  std::uint64_t value = hash_string("cuda_session_shared_binding_v1");
  mix_hash(value, hash_string(model_path));
  mix_hash(value, static_cast<std::uint64_t>(device_index));
  mix_hash(value, execution_contract_hash);
  mix_hash(value, execution_route_hash);
  return value;
}

std::string CudaSessionSharedBinding::debug_json() const {
  return to_debug_json(*this);
}

void CudaSessionRequestState::validate() const {
  require(schema_version == kCurrentSchemaVersion, "unsupported schema version");
  continuation.validate();
  require((native_kv_identity != 0) == kv_bound,
          "KV identity and KV bound flag disagree");
  require((native_recurrent_identity != 0) == recurrent_bound,
          "recurrent identity and recurrent bound flag disagree");
  require((native_graph_identity != 0) == graph_bound,
          "graph identity and graph bound flag disagree");
  require((native_workspace_identity != 0) == workspace_bound,
          "workspace identity and workspace bound flag disagree");
  if (continuation.initialized) {
    require(kv_bound, "initialized request must bind native KV state");
    require(recurrent_bound, "initialized request must bind recurrent state");
    require(continuation.recurrent_state_identity == native_recurrent_identity,
            "continuation recurrent identity does not match native binding");
  }
  if (graph_bound) {
    require(continuation.graph_identity == native_graph_identity,
            "continuation graph identity does not match native binding");
  } else {
    require(continuation.graph_identity == 0,
            "continuation graph identity is present without native binding");
  }
  if (workspace_bound) {
    require(continuation.workspace_identity == native_workspace_identity,
            "continuation workspace identity does not match native binding");
  } else {
    require(continuation.workspace_identity == 0,
            "continuation workspace identity is present without native binding");
  }
  if (continuation.rollback_supported) {
    require(kv_bound && recurrent_bound,
            "rollback-capable request must bind KV and recurrent state");
  }
}

std::uint64_t CudaSessionRequestState::hash() const noexcept {
  std::uint64_t value = continuation.hash();
  const auto mix = [&value](std::uint64_t input) {
    value ^= input + UINT64_C(0x9e3779b97f4a7c15) + (value << 6) + (value >> 2);
  };
  mix(native_kv_identity);
  mix(native_recurrent_identity);
  mix(native_graph_identity);
  mix(native_workspace_identity);
  mix(kv_bound ? 1 : 0);
  mix(recurrent_bound ? 1 : 0);
  mix(graph_bound ? 1 : 0);
  mix(workspace_bound ? 1 : 0);
  return value;
}

std::string CudaSessionRequestState::debug_json() const {
  return to_debug_json(*this);
}

void CudaSessionRequestState::hydrate(ExecutionContinuationState state,
                                      const std::uint64_t kv_identity,
                                      const std::uint64_t recurrent_identity,
                                      const std::uint64_t graph_identity,
                                      const std::uint64_t workspace_identity,
                                      const bool rollback_supported) {
  state.validate();
  require(kv_identity != 0, "native KV identity must be non-zero");
  require(recurrent_identity != 0, "native recurrent identity must be non-zero");
  require(state.initialized, "hydration requires an initialized continuation");
  state.rollback_supported = rollback_supported;
  if (state.recurrent_state_identity == 0) {
    state.recurrent_state_identity = recurrent_identity;
  }
  require(state.recurrent_state_identity == recurrent_identity,
          "hydrated recurrent identity does not match continuation");
  state.validate();
  continuation = std::move(state);
  native_kv_identity = kv_identity;
  native_recurrent_identity = recurrent_identity;
  native_graph_identity = graph_identity;
  native_workspace_identity = workspace_identity;
  kv_bound = true;
  recurrent_bound = true;
  graph_bound = graph_identity != 0;
  workspace_bound = workspace_identity != 0;
  validate();
}

void CudaSessionRequestState::commit(const ExecutionContinuationState& next_state) {
  validate();
  next_state.validate();
  require(next_state.request_id == continuation.request_id,
          "committed request id does not match bound state");
  require(next_state.sequence_id == continuation.sequence_id,
          "committed sequence id does not match bound state");
  require(next_state.graph_identity == continuation.graph_identity,
          "committed graph identity changed");
  require(next_state.workspace_identity == continuation.workspace_identity,
          "committed workspace identity changed");
  require(next_state.initialized == continuation.initialized,
          "committed initialized state changed");
  require(next_state.rollback_supported == continuation.rollback_supported,
          "committed rollback capability changed");
  if (continuation.recurrent_state_identity != 0) {
    require(next_state.recurrent_state_identity == continuation.recurrent_state_identity,
            "committed recurrent identity changed");
  }
  continuation = next_state;
  validate();
}

ExecutionContinuationState CudaSessionRequestState::snapshot() const {
  validate();
  return continuation;
}

std::string to_debug_json(const CudaSessionRequestState& value) {
  value.validate();
  std::string output{"{"};
  bool first = true;
  append_integer(output, first, "schema_version", value.schema_version);
  append_field(output, first, "continuation", value.continuation.debug_json());
  append_integer(output, first, "native_kv_identity", value.native_kv_identity);
  append_integer(output, first, "native_recurrent_identity", value.native_recurrent_identity);
  append_integer(output, first, "native_graph_identity", value.native_graph_identity);
  append_integer(output, first, "native_workspace_identity", value.native_workspace_identity);
  append_bool(output, first, "kv_bound", value.kv_bound);
  append_bool(output, first, "recurrent_bound", value.recurrent_bound);
  append_bool(output, first, "graph_bound", value.graph_bound);
  append_bool(output, first, "workspace_bound", value.workspace_bound);
  output.push_back('}');
  return output;
}

std::string to_debug_json(const CudaSessionSharedBinding& value) {
  value.validate();
  std::string output{"{"};
  bool first = true;
  append_integer(output, first, "schema_version", value.schema_version);
  append_string(output, first, "model_path", value.model_path);
  append_field(output, first, "device_index", std::to_string(value.device_index));
  append_integer(output, first, "execution_contract_hash", value.execution_contract_hash);
  append_integer(output, first, "execution_route_hash", value.execution_route_hash);
  output.push_back('}');
  return output;
}

}  // namespace cubulate::runtime
