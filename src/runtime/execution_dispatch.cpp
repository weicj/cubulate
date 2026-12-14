#include "cubulate/runtime/execution_dispatch.hpp"

#include <algorithm>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace cubulate::runtime {
namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::invalid_argument("invalid execution dispatch: " + message);
  }
}

void require_schema(std::uint32_t schema, std::uint32_t current, const char* type) {
  require(schema == current,
          std::string(type) + " schema version is unsupported (expected " +
              std::to_string(current) + ")");
}

bool valid_ownership_mode(KvOwnership::Mode mode) noexcept {
  return mode == KvOwnership::Mode::kBorrowed || mode == KvOwnership::Mode::kExclusive ||
         mode == KvOwnership::Mode::kTransfer;
}

const char* residency_mode_name(ResidencyMode mode) noexcept {
  switch (mode) {
    case ResidencyMode::kDeviceOnly:
      return "device_only";
    case ResidencyMode::kDevicePreferred:
      return "device_preferred";
    case ResidencyMode::kHostPreferred:
      return "host_preferred";
    case ResidencyMode::kHostOnly:
      return "host_only";
  }
  return "unknown";
}

bool valid_residency_mode(ResidencyMode mode) noexcept {
  return mode == ResidencyMode::kDeviceOnly || mode == ResidencyMode::kDevicePreferred ||
         mode == ResidencyMode::kHostPreferred || mode == ResidencyMode::kHostOnly;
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

template <typename Integer>
std::string integer_array(const std::vector<Integer>& values) {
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

bool has_duplicates(const std::vector<std::uint64_t>& values) noexcept {
  for (std::size_t index = 0; index < values.size(); ++index) {
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (values[previous] == values[index]) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace

const char* kv_ownership_mode_name(KvOwnership::Mode mode) noexcept {
  switch (mode) {
    case KvOwnership::Mode::kBorrowed:
      return "borrowed";
    case KvOwnership::Mode::kExclusive:
      return "exclusive";
    case KvOwnership::Mode::kTransfer:
      return "transfer";
  }
  return "unknown";
}

void KvOwnership::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "KvOwnership");
  require(valid_ownership_mode(mode), "KV ownership mode is unsupported");
  require(!has_duplicates(block_ids), "KV block ids must be unique");
  require(!has_duplicates(newly_allocated_block_ids),
          "newly allocated KV block ids must be unique");
  for (const auto block_id : newly_allocated_block_ids) {
    require(contains(block_ids, block_id),
            "newly allocated KV block id is absent from the owned block list");
  }
  if (allow_rollback) {
    require(mode != Mode::kBorrowed,
            "borrowed KV ownership cannot allow rollback");
  }
  require(write_token_count != 0, "KV ownership must describe at least one write token");
}

std::string to_debug_json(const KvOwnership& value) {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "schema_version", value.schema_version);
  append_string(result, first, "mode", kv_ownership_mode_name(value.mode));
  append_integer(result, first, "owner_sequence_id", value.owner_sequence_id);
  append_field(result, first, "block_ids", integer_array(value.block_ids));
  append_field(result, first, "newly_allocated_block_ids",
               integer_array(value.newly_allocated_block_ids));
  append_integer(result, first, "read_token_count", value.read_token_count);
  append_integer(result, first, "write_token_count", value.write_token_count);
  append_bool(result, first, "allow_rollback", value.allow_rollback);
  append_bool(result, first, "prefix_cache", value.prefix_cache);
  result.push_back('}');
  return result;
}

std::uint64_t KvOwnership::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string KvOwnership::debug_json() const { return to_debug_json(*this); }

void ExecutionPlacement::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "ExecutionPlacement");
  require(!backend.empty(), "placement backend must not be empty");
  require(!device_profile.empty(), "placement device profile must not be empty");
  require(valid_residency_mode(residency_mode), "placement residency mode is unsupported");
  require(device_index >= -1, "placement device index must be -1 or non-negative");
  if (residency_mode == ResidencyMode::kDeviceOnly) {
    require(!host_fallback, "device-only placement cannot allow host fallback");
  }
}

std::string to_debug_json(const ExecutionPlacement& value) {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "schema_version", value.schema_version);
  append_string(result, first, "backend", value.backend);
  append_string(result, first, "device_profile", value.device_profile);
  append_integer(result, first, "device_index", value.device_index);
  append_string(result, first, "residency_mode", residency_mode_name(value.residency_mode));
  append_integer(result, first, "workspace_bytes", value.workspace_bytes);
  append_integer(result, first, "staging_bytes", value.staging_bytes);
  append_bool(result, first, "host_fallback", value.host_fallback);
  result.push_back('}');
  return result;
}

std::uint64_t ExecutionPlacement::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string ExecutionPlacement::debug_json() const { return to_debug_json(*this); }

void ExecutionPlanIdentity::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "ExecutionPlanIdentity");
  if (!bound()) {
    require(model_hash == 0 && compiled_plan_hash == 0 && execution_contract_hash == 0 &&
                quantization_identity.empty() && backend.empty() && device_profile.empty() &&
                kernel_abi.empty() && route.empty(),
            "unbound execution plan identity contains partial fields");
    return;
  }
  require(model_hash != 0, "bound execution plan identity is missing model hash");
  require(compiled_plan_hash != 0,
          "bound execution plan identity is missing compiled plan hash");
  require(execution_contract_hash != 0,
          "bound execution plan identity is missing execution contract hash");
  require(!quantization_identity.empty(),
          "bound execution plan identity is missing quantization identity");
  require(!backend.empty(), "bound execution plan identity is missing backend");
  require(!device_profile.empty(),
          "bound execution plan identity is missing device profile");
  require(!kernel_abi.empty(), "bound execution plan identity is missing kernel ABI");
  require(!route.empty(), "bound execution plan identity is missing execution route");
}

void ExecutionPlanIdentity::validate_against(const ExecutionPlacement& placement,
                                              const std::string& selected_kernel_abi,
                                              const std::string& selected_route) const {
  validate();
  if (!bound()) {
    return;
  }
  require(backend == placement.backend,
          "execution plan identity backend does not match placement");
  require(device_profile == placement.device_profile,
          "execution plan identity device profile does not match placement");
  require(kernel_abi == selected_kernel_abi,
          "execution plan identity kernel ABI does not match dispatch");
  require(route == selected_route,
          "execution plan identity route does not match dispatch");
}

std::uint64_t ExecutionPlanIdentity::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string ExecutionPlanIdentity::debug_json() const { return to_debug_json(*this); }

ExecutionPlanIdentity ExecutionPlanIdentity::from_compiled_plan(
    std::uint64_t model_hash_value, std::uint64_t compiled_plan_hash_value,
    std::uint64_t execution_contract_hash_value, std::string quantization_identity_value,
    const ExecutionPlacement& placement, std::string kernel_abi_value,
    std::string route_value) {
  ExecutionPlanIdentity identity;
  identity.model_hash = model_hash_value;
  identity.compiled_plan_hash = compiled_plan_hash_value;
  identity.execution_contract_hash = execution_contract_hash_value;
  identity.quantization_identity = std::move(quantization_identity_value);
  identity.backend = placement.backend;
  identity.device_profile = placement.device_profile;
  identity.kernel_abi = std::move(kernel_abi_value);
  identity.route = std::move(route_value);
  identity.validate_against(placement, identity.kernel_abi, identity.route);
  return identity;
}

std::string to_debug_json(const ExecutionPlanIdentity& value) {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "schema_version", value.schema_version);
  append_integer(result, first, "model_hash", value.model_hash);
  append_integer(result, first, "compiled_plan_hash", value.compiled_plan_hash);
  append_integer(result, first, "execution_contract_hash", value.execution_contract_hash);
  append_string(result, first, "quantization_identity", value.quantization_identity);
  append_string(result, first, "backend", value.backend);
  append_string(result, first, "device_profile", value.device_profile);
  append_string(result, first, "kernel_abi", value.kernel_abi);
  append_string(result, first, "route", value.route);
  result.push_back('}');
  return result;
}

ExecutionPlan ExecutionPlan::from_batch(ExecutionBatchPlan batch_value,
                                         ExecutionPlacement placement_value,
                                         KvOwnership kv_value,
                                         std::string selected_kernel_abi_value,
                                         std::string route_value,
                                         bool graph_required_value,
                                         bool allow_eager_fallback_value,
                                         bool retry_value,
                                         std::uint64_t plan_id_value) {
  ExecutionPlan plan;
  // A caller may provide a scheduler-owned id.  For small adapters and
  // tests, deriving a deterministic fallback keeps the factory usable without
  // inventing a second id service at this boundary.
  plan.plan_id = plan_id_value == 0 ? batch_value.hash() : plan_id_value;
  if (plan.plan_id == 0) {
    plan.plan_id = 1;
  }
  plan.batch = std::move(batch_value);
  plan.placement = std::move(placement_value);
  plan.kv = std::move(kv_value);
  plan.selected_kernel_abi = std::move(selected_kernel_abi_value);
  plan.route = std::move(route_value);
  plan.graph_required = graph_required_value;
  plan.allow_eager_fallback = allow_eager_fallback_value;
  plan.retry = retry_value;
  plan.validate();
  return plan;
}

void ExecutionPlan::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "ExecutionPlan");
  require(plan_id != 0, "execution plan id must be non-zero");
  batch.validate();
  placement.validate();
  kv.validate();
  require(batch.request_count() == 1,
          "single-request execution dispatch is required by this contract");
  require(placement.residency_mode == batch.residency_mode,
          "placement residency mode does not match the batch");
  require(!selected_kernel_abi.empty(), "selected kernel ABI must not be empty");
  require(!route.empty(), "execution route must not be empty");
  require(retry == batch.retry, "dispatch retry flag does not match the batch");
  plan_identity.validate_against(placement, selected_kernel_abi, route);

  const auto& sequence = batch.sequences.front();
  require(kv.owner_sequence_id == sequence.sequence_id,
          "KV ownership sequence does not match the batch sequence");
  require(kv.block_ids == sequence.kv_block_ids,
          "KV ownership blocks do not match the batch sequence");
  require(kv.newly_allocated_block_ids == sequence.newly_allocated_kv_block_ids,
          "newly allocated KV blocks do not match the batch sequence");
  require(kv.write_token_count == batch.total_token_count(),
          "KV write token count does not match the batch token count");

  if (batch.graph_key.enabled) {
    require(batch.graph_key.backend == placement.backend,
            "graph backend does not match execution placement");
    require(batch.graph_key.device_profile == placement.device_profile,
            "graph device profile does not match execution placement");
    require(!batch.graph_key.kernel_abi.empty(), "enabled graph key ABI must not be empty");
    require(batch.graph_key.kernel_abi == selected_kernel_abi,
            "graph key ABI does not match the selected kernel ABI");
  }
  if (graph_required) {
    require(batch.graph_key.enabled, "a required graph must have an enabled graph key");
    require(!allow_eager_fallback, "a required graph cannot allow eager fallback");
  }
}

std::string to_debug_json(const ExecutionPlan& value) {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "schema_version", value.schema_version);
  append_integer(result, first, "plan_id", value.plan_id);
  append_field(result, first, "batch", to_debug_json(value.batch));
  append_field(result, first, "placement", to_debug_json(value.placement));
  append_field(result, first, "kv", to_debug_json(value.kv));
  append_string(result, first, "selected_kernel_abi", value.selected_kernel_abi);
  append_string(result, first, "route", value.route);
  append_field(result, first, "plan_identity", to_debug_json(value.plan_identity));
  append_bool(result, first, "graph_required", value.graph_required);
  append_bool(result, first, "allow_eager_fallback", value.allow_eager_fallback);
  append_bool(result, first, "retry", value.retry);
  result.push_back('}');
  return result;
}

std::uint64_t ExecutionPlan::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string ExecutionPlan::debug_json() const { return to_debug_json(*this); }

namespace {

std::string ownership_array(const std::vector<KvOwnership>& values) {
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

std::string continuation_array(const std::vector<ExecutionContinuationState>& values) {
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

}  // namespace

ExecutionBatchDispatch ExecutionBatchDispatch::from_batch(
    ExecutionBatchPlan batch_value, ExecutionPlacement placement_value,
    std::vector<KvOwnership> kv_ownership_value, std::string selected_kernel_abi_value,
    std::string route_value, bool graph_required_value, bool allow_eager_fallback_value,
    bool retry_value, std::uint64_t dispatch_id_value,
    ExecutionPlanIdentity plan_identity_value) {
  require(kv_ownership_value.size() == batch_value.sequences.size(),
          "batch dispatch KV ownership count does not match sequence count");
  ExecutionBatchDispatch dispatch;
  dispatch.batch = std::move(batch_value);
  dispatch.placement = std::move(placement_value);
  dispatch.kv_ownership = std::move(kv_ownership_value);
  dispatch.continuations.reserve(dispatch.batch.sequences.size());
  const auto graph_identity = dispatch.batch.graph_key.enabled
                                  ? dispatch.batch.graph_key.hash()
                                  : std::uint64_t{0};
  const auto workspace_identity = dispatch.placement.hash();
  for (std::size_t index = 0; index < dispatch.batch.sequences.size(); ++index) {
    dispatch.continuations.push_back(ExecutionContinuationState::from_sequence(
        dispatch.batch.sequences[index], graph_identity, workspace_identity, 0, 0, false,
        dispatch.kv_ownership[index].allow_rollback));
  }
  dispatch.selected_kernel_abi = std::move(selected_kernel_abi_value);
  dispatch.route = std::move(route_value);
  dispatch.plan_identity = std::move(plan_identity_value);
  dispatch.graph_required = graph_required_value;
  dispatch.allow_eager_fallback = allow_eager_fallback_value;
  dispatch.retry = retry_value;
  dispatch.dispatch_id = dispatch_id_value == 0 ? dispatch.batch.hash() : dispatch_id_value;
  if (dispatch.dispatch_id == 0) {
    dispatch.dispatch_id = 1;
  }
  dispatch.validate();
  return dispatch;
}

void ExecutionBatchDispatch::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "ExecutionBatchDispatch");
  require(dispatch_id != 0, "batch dispatch id must be non-zero");
  batch.validate();
  placement.validate();
  require(kv_ownership.size() == batch.sequences.size(),
          "batch dispatch KV ownership count does not match sequence count");
  require(continuations.size() == batch.sequences.size(),
          "batch dispatch continuation count does not match sequence count");
  require(!selected_kernel_abi.empty(), "batch dispatch selected kernel ABI must not be empty");
  require(!route.empty(), "batch dispatch route must not be empty");
  require(retry == batch.retry, "batch dispatch retry flag does not match the batch");
  plan_identity.validate_against(placement, selected_kernel_abi, route);

  if (batch.graph_key.enabled) {
    require(batch.graph_key.backend == placement.backend,
            "batch graph backend does not match execution placement");
    require(batch.graph_key.device_profile == placement.device_profile,
            "batch graph device profile does not match execution placement");
    require(!batch.graph_key.kernel_abi.empty(), "enabled batch graph key ABI must not be empty");
    require(batch.graph_key.kernel_abi == selected_kernel_abi,
            "batch graph key ABI does not match the selected kernel ABI");
  }
  if (graph_required) {
    require(batch.graph_key.enabled, "a required batch graph must have an enabled graph key");
    require(!allow_eager_fallback, "a required batch graph cannot allow eager fallback");
  }

  for (std::size_t index = 0; index < batch.sequences.size(); ++index) {
    const auto& sequence = batch.sequences[index];
    const auto& ownership = kv_ownership[index];
    const auto& continuation = continuations[index];
    ownership.validate();
    continuation.validate();
    require(continuation.request_id == sequence.request_id,
            "batch continuation request does not match the batch sequence");
    require(continuation.sequence_id == sequence.sequence_id,
            "batch continuation sequence does not match the batch sequence");
    require(continuation.next_token_position == sequence.computed_token_count,
            "batch continuation token frontier does not match the sequence (continuation=" +
                std::to_string(continuation.next_token_position) + ", sequence=" +
                std::to_string(sequence.computed_token_count) + ")");
    require(continuation.kv_visible_length == sequence.computed_token_count,
            "batch continuation KV frontier does not match the sequence (continuation=" +
                std::to_string(continuation.kv_visible_length) + ", sequence=" +
                std::to_string(sequence.computed_token_count) + ")");
    require(continuation.graph_identity ==
                (batch.graph_key.enabled ? batch.graph_key.hash() : std::uint64_t{0}),
            "batch continuation graph identity does not match the graph key");
    require(continuation.workspace_identity == placement.hash(),
            "batch continuation workspace identity does not match placement");
    require(ownership.owner_sequence_id == sequence.sequence_id,
            "batch KV ownership sequence does not match the batch sequence");
    require(ownership.block_ids == sequence.kv_block_ids,
            "batch KV ownership blocks do not match the batch sequence");
    require(ownership.newly_allocated_block_ids == sequence.newly_allocated_kv_block_ids,
            "batch newly allocated KV blocks do not match the batch sequence");
    require(ownership.read_token_count == sequence.computed_token_count,
            "batch KV read token count does not match the sequence");
    require(ownership.write_token_count == sequence.num_new_tokens,
            "batch KV write token count does not match the sequence");
  }
}

std::string to_debug_json(const ExecutionBatchDispatch& value) {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "schema_version", value.schema_version);
  append_integer(result, first, "dispatch_id", value.dispatch_id);
  append_field(result, first, "batch", to_debug_json(value.batch));
  append_field(result, first, "placement", to_debug_json(value.placement));
  append_field(result, first, "kv_ownership", ownership_array(value.kv_ownership));
  append_field(result, first, "continuations", continuation_array(value.continuations));
  append_string(result, first, "selected_kernel_abi", value.selected_kernel_abi);
  append_string(result, first, "route", value.route);
  append_field(result, first, "plan_identity", to_debug_json(value.plan_identity));
  append_bool(result, first, "graph_required", value.graph_required);
  append_bool(result, first, "allow_eager_fallback", value.allow_eager_fallback);
  append_bool(result, first, "retry", value.retry);
  result.push_back('}');
  return result;
}

std::uint64_t ExecutionBatchDispatch::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string ExecutionBatchDispatch::debug_json() const { return to_debug_json(*this); }

}  // namespace cubulate::runtime
