#include "cubulate/runtime/execution_plan.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace cubulate::runtime {
namespace {

constexpr std::uint64_t kFnvOffset = 1469598103934665603ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

const char* batch_work_kind_name(BatchWorkKind value) noexcept {
  switch (value) {
    case BatchWorkKind::kPrefill:
      return "prefill";
    case BatchWorkKind::kDecode:
      return "decode";
    case BatchWorkKind::kMixed:
      return "mixed";
  }
  return "unknown";
}

bool valid_batch_work_kind(BatchWorkKind value) noexcept {
  return value == BatchWorkKind::kPrefill || value == BatchWorkKind::kDecode ||
         value == BatchWorkKind::kMixed;
}

const char* residency_mode_name(ResidencyMode value) noexcept {
  switch (value) {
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

bool valid_residency_mode(ResidencyMode value) noexcept {
  return value == ResidencyMode::kDeviceOnly || value == ResidencyMode::kDevicePreferred ||
         value == ResidencyMode::kHostPreferred || value == ResidencyMode::kHostOnly;
}

bool valid_dtype(std::string_view value) noexcept {
  return value == "f16" || value == "bf16" || value == "f32" || value == "int8" ||
         value == "fp8" || value == "fp8_e4m3" || value == "fp8_e5m2";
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

template <typename Integer>
std::string integer_string(Integer value) {
  char buffer[32]{};
  const auto converted = std::to_chars(std::begin(buffer), std::end(buffer), value);
  if (converted.ec != std::errc{}) {
    throw std::runtime_error("failed to serialize integer execution-plan field");
  }
  return std::string(buffer, converted.ptr);
}

std::string number_string(double value) {
  if (!std::isfinite(value)) {
    throw std::invalid_argument("execution-plan floating-point field must be finite");
  }
  char buffer[64]{};
  const auto converted = std::to_chars(std::begin(buffer), std::end(buffer), value,
                                       std::chars_format::general,
                                       std::numeric_limits<double>::max_digits10);
  if (converted.ec == std::errc{}) {
    return std::string(buffer, converted.ptr);
  }
  std::ostringstream stream;
  stream << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
  return stream.str();
}

std::string boolean_string(bool value) { return value ? "true" : "false"; }

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::invalid_argument("invalid execution plan: " + message);
  }
}

void require_schema(std::uint32_t schema, std::uint32_t current, const char* type) {
  require(schema == current,
          std::string(type) + " schema version " + integer_string(schema) +
              " is not supported (expected " + integer_string(current) + ")");
}

void append_json_field(std::string& output, bool& first, std::string_view name,
                       std::string_view value) {
  if (!first) {
    output.push_back(',');
  }
  first = false;
  output += quote(name);
  output.push_back(':');
  output += value;
}

void append_json_string(std::string& output, bool& first, std::string_view name,
                        std::string_view value) {
  append_json_field(output, first, name, quote(value));
}

void append_json_bool(std::string& output, bool& first, std::string_view name, bool value) {
  append_json_field(output, first, name, boolean_string(value));
}

template <typename Integer>
void append_json_integer(std::string& output, bool& first, std::string_view name, Integer value) {
  append_json_field(output, first, name, integer_string(value));
}

void append_json_number(std::string& output, bool& first, std::string_view name, double value) {
  append_json_field(output, first, name, number_string(value));
}

template <typename Integer>
std::string integer_array(const std::vector<Integer>& values) {
  std::string result{"["};
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) {
      result.push_back(',');
    }
    result += integer_string(values[index]);
  }
  result.push_back(']');
  return result;
}

std::string sequence_array(const std::vector<SequenceBatchPlan>& values) {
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

bool sequence_is_prefill(const SequenceBatchPlan& sequence) noexcept {
  return sequence.num_new_tokens != 0 &&
         sequence.computed_token_count < sequence.prompt_token_count;
}

}  // namespace

std::uint64_t stable_hash64(std::string_view value) noexcept {
  std::uint64_t result = kFnvOffset;
  for (const unsigned char byte : value) {
    result ^= byte;
    result *= kFnvPrime;
  }
  return result;
}

void KvCacheFormat::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "KvCacheFormat");
  require(valid_dtype(key_dtype), "KV key dtype is unsupported: " + key_dtype);
  require(valid_dtype(value_dtype), "KV value dtype is unsupported: " + value_dtype);
  require(scale_dtype == "f16" || scale_dtype == "f32", "KV scale dtype is unsupported");
  require(!layout.empty(), "KV layout must not be empty");
  require(page_size != 0, "KV page size must be greater than zero");
  require(head_dim != 0, "KV head dimension must be greater than zero");
  require(kv_head_count != 0, "KV head count must be greater than zero");
  if (key_dtype == "int8") {
    require(key_scale_group_size <= head_dim,
            "KV key scale group size must not exceed the head dimension");
  } else {
    require(key_scale_group_size == 0, "non-INT8 KV keys cannot define a scale group size");
  }
  if (value_dtype == "int8") {
    require(value_scale_group_size <= head_dim,
            "KV value scale group size must not exceed the head dimension");
  } else {
    require(value_scale_group_size == 0,
            "non-INT8 KV values cannot define a scale group size");
  }
}

std::string to_debug_json(const KvCacheFormat& value) {
  std::string result{"{"};
  bool first = true;
  append_json_integer(result, first, "schema_version", value.schema_version);
  append_json_string(result, first, "key_dtype", value.key_dtype);
  append_json_string(result, first, "value_dtype", value.value_dtype);
  append_json_string(result, first, "scale_dtype", value.scale_dtype);
  append_json_string(result, first, "layout", value.layout);
  append_json_integer(result, first, "page_size", value.page_size);
  append_json_integer(result, first, "head_dim", value.head_dim);
  append_json_integer(result, first, "kv_head_count", value.kv_head_count);
  append_json_integer(result, first, "key_scale_group_size", value.key_scale_group_size);
  append_json_integer(result, first, "value_scale_group_size", value.value_scale_group_size);
  result.push_back('}');
  return result;
}

std::uint64_t KvCacheFormat::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string KvCacheFormat::debug_json() const { return to_debug_json(*this); }

void GraphKey::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "GraphKey");
  if (!enabled) {
    return;
  }
  require(!backend.empty(), "enabled graph key backend must not be empty");
  require(token_count != 0, "enabled graph key token count must be greater than zero");
  require(request_count != 0, "enabled graph key request count must be greater than zero");
  require(!uniform || !mixed_prefill_decode,
          "a uniform graph key cannot describe a mixed prefill/decode batch");
}

std::string to_debug_json(const GraphKey& value) {
  std::string result{"{"};
  bool first = true;
  append_json_integer(result, first, "schema_version", value.schema_version);
  append_json_bool(result, first, "enabled", value.enabled);
  append_json_string(result, first, "model_fingerprint", value.model_fingerprint);
  append_json_string(result, first, "execution_plan_hash", value.execution_plan_hash);
  append_json_string(result, first, "backend", value.backend);
  append_json_string(result, first, "device_profile", value.device_profile);
  append_json_string(result, first, "kernel_abi", value.kernel_abi);
  append_json_string(result, first, "quant_profile", value.quant_profile);
  append_json_string(result, first, "kv_format_hash", value.kv_format_hash);
  append_json_integer(result, first, "buffer_binding_hash", value.buffer_binding_hash);
  append_json_integer(result, first, "token_count", value.token_count);
  append_json_integer(result, first, "request_count", value.request_count);
  append_json_integer(result, first, "context_bucket", value.context_bucket);
  append_json_integer(result, first, "mtp_draft_length", value.mtp_draft_length);
  append_json_integer(result, first, "lora_adapter_count", value.lora_adapter_count);
  append_json_bool(result, first, "uniform", value.uniform);
  append_json_bool(result, first, "mixed_prefill_decode", value.mixed_prefill_decode);
  result.push_back('}');
  return result;
}

std::uint64_t GraphKey::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string GraphKey::debug_json() const { return to_debug_json(*this); }

bool operator==(const GraphKey& left, const GraphKey& right) noexcept {
  // Compare the fields directly: this keeps equality truly noexcept and avoids
  // allocating diagnostic JSON on a hot cache-lookup path.  The stable hash is
  // still available for indexing, but equality must not rely on hash values.
  return left.schema_version == right.schema_version && left.enabled == right.enabled &&
         left.model_fingerprint == right.model_fingerprint &&
         left.execution_plan_hash == right.execution_plan_hash && left.backend == right.backend &&
         left.device_profile == right.device_profile && left.kernel_abi == right.kernel_abi &&
         left.quant_profile == right.quant_profile && left.kv_format_hash == right.kv_format_hash &&
         left.buffer_binding_hash == right.buffer_binding_hash &&
         left.token_count == right.token_count && left.request_count == right.request_count &&
         left.context_bucket == right.context_bucket &&
         left.mtp_draft_length == right.mtp_draft_length &&
         left.lora_adapter_count == right.lora_adapter_count && left.uniform == right.uniform &&
         left.mixed_prefill_decode == right.mixed_prefill_decode;
}

std::string graph_execution_identity(const std::uint64_t execution_contract_hash,
                                     const std::uint64_t execution_route_hash) {
  return "contract:" + std::to_string(execution_contract_hash) +
         ";route:" + std::to_string(execution_route_hash);
}

void SequenceBatchPlan::validate() const {
  require(!request_id.empty(), "batch sequence request_id must not be empty");
  require(num_new_tokens == token_ids.size(),
          "batch sequence token_ids size must equal num_new_tokens");
  require(num_new_tokens == positions.size(),
          "batch sequence positions size must equal num_new_tokens");
  if (num_new_tokens == 0) {
    require(canceled || finished, "an empty batch sequence must be canceled or finished");
  }
  if (max_model_tokens != 0) {
    require(computed_token_count <= max_model_tokens,
            "batch sequence computed tokens exceed max_model_tokens");
    require(num_new_tokens <= max_model_tokens - computed_token_count,
            "batch sequence exceeds max_model_tokens");
  }
  for (std::size_t index = 1; index < positions.size(); ++index) {
    require(positions[index] > positions[index - 1],
            "batch sequence positions must be strictly increasing");
  }
}

std::string to_debug_json(const SequenceBatchPlan& value) {
  std::string result{"{"};
  bool first = true;
  append_json_string(result, first, "request_id", value.request_id);
  append_json_integer(result, first, "sequence_id", value.sequence_id);
  append_json_integer(result, first, "prompt_token_count", value.prompt_token_count);
  append_json_integer(result, first, "computed_token_count", value.computed_token_count);
  append_json_integer(result, first, "num_new_tokens", value.num_new_tokens);
  append_json_integer(result, first, "max_model_tokens", value.max_model_tokens);
  append_json_field(result, first, "token_ids", integer_array(value.token_ids));
  append_json_field(result, first, "positions", integer_array(value.positions));
  append_json_field(result, first, "kv_block_ids", integer_array(value.kv_block_ids));
  append_json_field(result, first, "newly_allocated_kv_block_ids",
                    integer_array(value.newly_allocated_kv_block_ids));
  append_json_integer(result, first, "draft_slots", value.draft_slots);
  append_json_bool(result, first, "canceled", value.canceled);
  append_json_bool(result, first, "finished", value.finished);
  result.push_back('}');
  return result;
}

std::uint64_t SequenceBatchPlan::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string SequenceBatchPlan::debug_json() const { return to_debug_json(*this); }

void ExecutionBatchPlan::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "ExecutionBatchPlan");
  require(valid_batch_work_kind(work_kind), "execution batch work kind is unsupported");
  require(valid_residency_mode(residency_mode), "execution batch residency mode is unsupported");
  require(!sequences.empty(), "execution batch must contain at least one sequence");
  require(token_budget != 0, "execution batch token budget must be greater than zero");
  kv_cache_format.validate();
  graph_key.validate();

  const auto total = total_token_count();
  require(total != 0, "execution batch must schedule at least one token");
  require(total <= token_budget, "execution batch exceeds its token budget");
  for (std::size_t index = 0; index < sequences.size(); ++index) {
    const auto& sequence = sequences[index];
    sequence.validate();
    for (std::size_t previous = 0; previous < index; ++previous) {
      require(sequences[previous].request_id != sequence.request_id,
              "execution batch request ids must be unique");
      require(sequences[previous].sequence_id != sequence.sequence_id,
              "execution batch sequence ids must be unique");
    }
  }

  const auto prefill = has_prefill();
  const auto decode = has_decode();
  if (work_kind == BatchWorkKind::kPrefill) {
    require(prefill && !decode, "prefill batch contains a decode sequence");
  } else if (work_kind == BatchWorkKind::kDecode) {
    require(decode && !prefill, "decode batch contains a prefill sequence");
  }
  if (graph_key.enabled) {
    require(graph_key.token_count == total,
            "graph key token count does not match execution batch");
    require(graph_key.request_count == sequences.size(),
            "graph key request count does not match execution batch");
    require(graph_key.uniform == uniform_query_lengths(),
            "graph key uniform flag does not match execution batch");
    require(graph_key.mixed_prefill_decode == (prefill && decode),
            "graph key mixed flag does not match execution batch");
  }
}

std::uint64_t ExecutionBatchPlan::total_token_count() const noexcept {
  std::uint64_t total = 0;
  for (const auto& sequence : sequences) {
    if (sequence.num_new_tokens > std::numeric_limits<std::uint64_t>::max() - total) {
      return std::numeric_limits<std::uint64_t>::max();
    }
    total += sequence.num_new_tokens;
  }
  return total;
}

std::uint64_t ExecutionBatchPlan::request_count() const noexcept {
  return static_cast<std::uint64_t>(sequences.size());
}

bool ExecutionBatchPlan::has_prefill() const noexcept {
  return std::any_of(sequences.begin(), sequences.end(), sequence_is_prefill);
}

bool ExecutionBatchPlan::has_decode() const noexcept {
  return std::any_of(sequences.begin(), sequences.end(),
                     [](const auto& sequence) {
                       // Empty canceled/finished entries are bookkeeping and
                       // must not turn an otherwise-prefill batch into mixed
                       // work.  Non-empty entries are classified by the
                       // computed/prompt boundary.
                       return sequence.num_new_tokens != 0 &&
                              !sequence_is_prefill(sequence);
                     });
}

bool ExecutionBatchPlan::uniform_query_lengths() const noexcept {
  const auto first_active = std::find_if(
      sequences.begin(), sequences.end(),
      [](const auto& sequence) { return sequence.num_new_tokens != 0; });
  if (first_active == sequences.end()) {
    return false;
  }
  const auto query_length = first_active->num_new_tokens;
  return std::all_of(first_active, sequences.end(), [query_length](const auto& sequence) {
    return sequence.num_new_tokens == 0 || sequence.num_new_tokens == query_length;
  });
}

std::string to_debug_json(const ExecutionBatchPlan& value) {
  std::string result{"{"};
  bool first = true;
  append_json_integer(result, first, "schema_version", value.schema_version);
  append_json_integer(result, first, "step_id", value.step_id);
  append_json_integer(result, first, "token_budget", value.token_budget);
  append_json_string(result, first, "work_kind", batch_work_kind_name(value.work_kind));
  append_json_field(result, first, "sequences", sequence_array(value.sequences));
  append_json_field(result, first, "kv_cache_format", to_debug_json(value.kv_cache_format));
  append_json_field(result, first, "graph_key", to_debug_json(value.graph_key));
  append_json_string(result, first, "residency_mode", residency_mode_name(value.residency_mode));
  append_json_bool(result, first, "allow_overlap", value.allow_overlap);
  append_json_bool(result, first, "retry", value.retry);
  result.push_back('}');
  return result;
}

std::uint64_t ExecutionBatchPlan::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string ExecutionBatchPlan::debug_json() const { return to_debug_json(*this); }

void ResidencyPolicy::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "ResidencyPolicy");
  if (mode == ResidencyMode::kDeviceOnly) {
    require(!allow_cpu_fallback, "device-only residency cannot allow CPU fallback");
  }
  if (mode == ResidencyMode::kHostOnly) {
    require(!require_cache_backed_execution,
            "host-only residency cannot require cache-backed device execution");
  }
}

std::string to_debug_json(const ResidencyPolicy& value) {
  std::string result{"{"};
  bool first = true;
  append_json_integer(result, first, "schema_version", value.schema_version);
  append_json_string(result, first, "mode", residency_mode_name(value.mode));
  append_json_integer(result, first, "device_budget_bytes", value.device_budget_bytes);
  append_json_integer(result, first, "host_budget_bytes", value.host_budget_bytes);
  append_json_integer(result, first, "staging_bytes", value.staging_bytes);
  append_json_bool(result, first, "allow_eviction", value.allow_eviction);
  append_json_bool(result, first, "allow_cpu_fallback", value.allow_cpu_fallback);
  append_json_bool(result, first, "require_cache_backed_execution",
                   value.require_cache_backed_execution);
  result.push_back('}');
  return result;
}

std::uint64_t ResidencyPolicy::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string ResidencyPolicy::debug_json() const { return to_debug_json(*this); }

void PlacementCostModel::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "PlacementCostModel");
  const double costs[] = {compute_cost_per_token,
                          memory_cost_per_byte,
                          host_to_device_cost_per_byte,
                          device_to_host_cost_per_byte,
                          peer_transfer_cost_per_byte,
                          synchronization_cost,
                          graph_capture_cost,
                          graph_launch_cost,
                          quantization_cost_per_element};
  for (const auto cost : costs) {
    require(std::isfinite(cost) && cost >= 0.0, "placement costs must be finite and non-negative");
  }
}

double PlacementCostModel::estimate(std::uint64_t tokens, std::uint64_t resident_bytes,
                                    std::uint64_t host_to_device_bytes,
                                    std::uint64_t device_to_host_bytes) const noexcept {
  return static_cast<double>(tokens) * compute_cost_per_token +
         static_cast<double>(resident_bytes) * memory_cost_per_byte +
         static_cast<double>(host_to_device_bytes) * host_to_device_cost_per_byte +
         static_cast<double>(device_to_host_bytes) * device_to_host_cost_per_byte;
}

std::string to_debug_json(const PlacementCostModel& value) {
  std::string result{"{"};
  bool first = true;
  append_json_integer(result, first, "schema_version", value.schema_version);
  append_json_number(result, first, "compute_cost_per_token", value.compute_cost_per_token);
  append_json_number(result, first, "memory_cost_per_byte", value.memory_cost_per_byte);
  append_json_number(result, first, "host_to_device_cost_per_byte",
                     value.host_to_device_cost_per_byte);
  append_json_number(result, first, "device_to_host_cost_per_byte",
                     value.device_to_host_cost_per_byte);
  append_json_number(result, first, "peer_transfer_cost_per_byte",
                     value.peer_transfer_cost_per_byte);
  append_json_number(result, first, "synchronization_cost", value.synchronization_cost);
  append_json_number(result, first, "graph_capture_cost", value.graph_capture_cost);
  append_json_number(result, first, "graph_launch_cost", value.graph_launch_cost);
  append_json_number(result, first, "quantization_cost_per_element",
                     value.quantization_cost_per_element);
  append_json_bool(result, first, "calibrated", value.calibrated);
  result.push_back('}');
  return result;
}

std::uint64_t PlacementCostModel::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string PlacementCostModel::debug_json() const { return to_debug_json(*this); }

void QualityBudget::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "QualityBudget");
  const double divergences[] = {max_first_token_kl, max_mean_token_kl, max_logit_abs_delta};
  for (const auto divergence : divergences) {
    require(std::isfinite(divergence) && divergence >= 0.0,
            "quality divergence limits must be finite and non-negative");
  }
  require(std::isfinite(min_top_k_overlap) && min_top_k_overlap >= 0.0 &&
              min_top_k_overlap <= 1.0,
          "minimum top-k overlap must be in [0, 1]");
  require(std::isfinite(min_logit_cosine) && min_logit_cosine >= -1.0 && min_logit_cosine <= 1.0,
          "minimum logit cosine must be in [-1, 1]");
}

std::string to_debug_json(const QualityBudget& value) {
  std::string result{"{"};
  bool first = true;
  append_json_integer(result, first, "schema_version", value.schema_version);
  append_json_number(result, first, "max_first_token_kl", value.max_first_token_kl);
  append_json_number(result, first, "max_mean_token_kl", value.max_mean_token_kl);
  append_json_number(result, first, "max_logit_abs_delta", value.max_logit_abs_delta);
  append_json_number(result, first, "min_top_k_overlap", value.min_top_k_overlap);
  append_json_number(result, first, "min_logit_cosine", value.min_logit_cosine);
  append_json_integer(result, first, "max_tokens_without_stop", value.max_tokens_without_stop);
  append_json_bool(result, first, "require_deterministic_tokens",
                   value.require_deterministic_tokens);
  append_json_bool(result, first, "require_stop_token", value.require_stop_token);
  result.push_back('}');
  return result;
}

std::uint64_t QualityBudget::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string QualityBudget::debug_json() const { return to_debug_json(*this); }

}  // namespace cubulate::runtime
