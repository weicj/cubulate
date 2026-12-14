#include "cubulate/runtime/attention_backend_registry.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace cubulate::runtime {
namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::invalid_argument("invalid attention backend contract: " + message);
  }
}

bool valid_family(AttentionBackendFamily family) noexcept {
  return family == AttentionBackendFamily::kFull ||
         family == AttentionBackendFamily::kLinear;
}

bool valid_phase(AttentionBackendPhase phase) noexcept {
  return phase == AttentionBackendPhase::kPrefill || phase == AttentionBackendPhase::kDecode;
}

std::string quote(std::string_view value) {
  std::string result{"\""};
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

void append(std::string& output, bool& first, std::string_view name,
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
  append(output, first, name, quote(value));
}

void append_bool(std::string& output, bool& first, std::string_view name, bool value) {
  append(output, first, name, value ? "true" : "false");
}

template <typename Integer>
void append_integer(std::string& output, bool& first, std::string_view name, Integer value) {
  append(output, first, name, std::to_string(value));
}

template <typename Enum>
std::string enum_array(const std::vector<Enum>& values,
                       std::string_view (*name)(Enum) noexcept) {
  std::string output{"["};
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) {
      output.push_back(',');
    }
    output += quote(name(values[index]));
  }
  output.push_back(']');
  return output;
}

std::string string_array(const std::vector<std::string>& values) {
  std::string output{"["};
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) {
      output.push_back(',');
    }
    output += quote(values[index]);
  }
  output.push_back(']');
  return output;
}

bool contains(const std::vector<std::string>& values, std::string_view value) noexcept {
  return std::find(values.begin(), values.end(), value) != values.end();
}

bool contains(const std::vector<AttentionBackendPhase>& values,
              AttentionBackendPhase value) noexcept {
  return std::find(values.begin(), values.end(), value) != values.end();
}

void add_hash(std::uint64_t& value, std::uint64_t input) noexcept {
  value ^= input + UINT64_C(0x9e3779b97f4a7c15) + (value << 6) + (value >> 2);
}

std::uint64_t hash_string(std::string_view value) noexcept {
  std::uint64_t hash = UINT64_C(14695981039346656037);
  for (const unsigned char character : value) {
    hash ^= character;
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

std::string capability_mismatch(const AttentionBackendCapability& capability,
                               const AttentionBackendQuery& query) {
  if (capability.family != query.family) {
    return "attention family mismatch";
  }
  if (!contains(capability.phases, query.phase)) {
    return "execution phase is unsupported";
  }
  if (!capability.architecture.empty() && capability.architecture != query.architecture) {
    return "architecture mismatch";
  }
  if (!capability.activation_dtypes.empty() &&
      !contains(capability.activation_dtypes, query.activation_dtype)) {
    return "activation dtype is unsupported";
  }
  if (!capability.kv_dtypes.empty() && !contains(capability.kv_dtypes, query.kv_dtype)) {
    return "KV dtype is unsupported";
  }
  if (capability.min_page_size != 0 && query.page_size < capability.min_page_size) {
    return "page size is below the backend minimum";
  }
  if (capability.max_page_size != 0 && query.page_size > capability.max_page_size) {
    return "page size exceeds the backend maximum";
  }
  if (capability.min_head_dim != 0 && query.head_dim < capability.min_head_dim) {
    return "head dimension is below the backend minimum";
  }
  if (capability.max_head_dim != 0 && query.head_dim > capability.max_head_dim) {
    return "head dimension exceeds the backend maximum";
  }
  if (query.graph_required && !capability.supports_graph) {
    return "graph capture is required but unsupported";
  }
  if (query.speculative && !capability.supports_speculative) {
    return "speculative execution is unsupported";
  }
  if (!capability.device.matches(query.device)) {
    return "device capability predicate did not match";
  }
  return {};
}

bool candidate_less(const AttentionBackendCapability& left,
                    const AttentionBackendCapability& right) noexcept {
  if (left.priority != right.priority) {
    return left.priority > right.priority;
  }
  if (left.estimated_cost != right.estimated_cost) {
    return left.estimated_cost < right.estimated_cost;
  }
  if (left.name != right.name) {
    return left.name < right.name;
  }
  return left.abi < right.abi;
}

bool diagnostic_less(const AttentionBackendCandidateDiagnostic& left,
                     const AttentionBackendCandidateDiagnostic& right) noexcept {
  if (left.priority != right.priority) {
    return left.priority > right.priority;
  }
  if (left.estimated_cost != right.estimated_cost) {
    return left.estimated_cost < right.estimated_cost;
  }
  return left.name < right.name;
}

}  // namespace

std::string_view attention_backend_family_name(AttentionBackendFamily family) noexcept {
  switch (family) {
    case AttentionBackendFamily::kFull:
      return "full";
    case AttentionBackendFamily::kLinear:
      return "linear";
  }
  return "unknown";
}

std::string_view attention_backend_phase_name(AttentionBackendPhase phase) noexcept {
  switch (phase) {
    case AttentionBackendPhase::kPrefill:
      return "prefill";
    case AttentionBackendPhase::kDecode:
      return "decode";
  }
  return "unknown";
}

void AttentionBackendQuery::validate() const {
  require(schema_version == kCurrentSchemaVersion, "unsupported query schema version");
  require(valid_family(family), "unknown attention family");
  require(valid_phase(phase), "unknown attention phase");
  require(!architecture.empty(), "architecture must not be empty");
  require(!activation_dtype.empty(), "activation dtype must not be empty");
  require(!kv_dtype.empty(), "KV dtype must not be empty");
  require(page_size != 0, "page size must be non-zero");
  require(head_dim != 0, "head dimension must be non-zero");
  require(kv_head_count != 0, "KV head count must be non-zero");
  const auto report = device.validate();
  require(report.ok(), "query device is invalid: " + report.debug_string());
}

std::uint64_t AttentionBackendQuery::hash() const noexcept {
  try {
    return hash_string(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string AttentionBackendQuery::debug_json() const {
  std::string output{"{"};
  bool first = true;
  append_integer(output, first, "schema_version", schema_version);
  append_string(output, first, "family", attention_backend_family_name(family));
  append_string(output, first, "phase", attention_backend_phase_name(phase));
  append_string(output, first, "architecture", architecture);
  append_string(output, first, "activation_dtype", activation_dtype);
  append_string(output, first, "kv_dtype", kv_dtype);
  append_integer(output, first, "page_size", page_size);
  append_integer(output, first, "head_dim", head_dim);
  append_integer(output, first, "kv_head_count", kv_head_count);
  append_bool(output, first, "graph_required", graph_required);
  append_bool(output, first, "speculative", speculative);
  append_integer(output, first, "device_hash", device.stable_hash());
  output.push_back('}');
  return output;
}

void AttentionBackendCapability::validate() const {
  require(schema_version == kCurrentSchemaVersion,
          "unsupported capability schema version");
  require(!name.empty(), "backend name must not be empty");
  require(!abi.empty(), "backend ABI must not be empty");
  require(valid_family(family), "unknown capability family");
  require(!phases.empty(), "backend must support at least one execution phase");
  for (const auto phase : phases) {
    require(valid_phase(phase), "backend contains an unknown execution phase");
  }
  require(min_page_size == 0 || max_page_size == 0 || min_page_size <= max_page_size,
          "page size range is inverted");
  require(min_head_dim == 0 || max_head_dim == 0 || min_head_dim <= max_head_dim,
          "head dimension range is inverted");
  require(std::isfinite(estimated_cost) && estimated_cost >= 0.0,
          "estimated cost must be finite and non-negative");
  const auto report = device.validate();
  require(report.ok(), "backend device predicate is invalid: " + report.debug_string());
  for (const auto& dtype : activation_dtypes) {
    require(!dtype.empty(), "activation dtype list contains an empty value");
  }
  for (const auto& dtype : kv_dtypes) {
    require(!dtype.empty(), "KV dtype list contains an empty value");
  }
}

bool AttentionBackendCapability::matches(const AttentionBackendQuery& query,
                                         std::string* reason) const {
  validate();
  query.validate();
  const auto mismatch = capability_mismatch(*this, query);
  if (reason != nullptr) {
    *reason = mismatch;
  }
  return mismatch.empty();
}

std::uint64_t AttentionBackendCapability::hash() const noexcept {
  try {
    return hash_string(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string AttentionBackendCapability::debug_json() const {
  std::string output{"{"};
  bool first = true;
  append_integer(output, first, "schema_version", schema_version);
  append_string(output, first, "name", name);
  append_string(output, first, "abi", abi);
  append_string(output, first, "family", attention_backend_family_name(family));
  append(output, first, "phases", enum_array(phases, attention_backend_phase_name));
  append(output, first, "activation_dtypes", string_array(activation_dtypes));
  append(output, first, "kv_dtypes", string_array(kv_dtypes));
  append_string(output, first, "architecture", architecture);
  append_integer(output, first, "min_page_size", min_page_size);
  append_integer(output, first, "max_page_size", max_page_size);
  append_integer(output, first, "min_head_dim", min_head_dim);
  append_integer(output, first, "max_head_dim", max_head_dim);
  append_bool(output, first, "supports_graph", supports_graph);
  append_bool(output, first, "supports_speculative", supports_speculative);
  append_integer(output, first, "device_predicate_hash", device.stable_hash());
  append_integer(output, first, "priority", priority);
  append(output, first, "estimated_cost", [&] {
    std::ostringstream encoded;
    encoded << estimated_cost;
    return encoded.str();
  }());
  output.push_back('}');
  return output;
}

std::string AttentionBackendCandidateDiagnostic::debug_json() const {
  std::string output{"{"};
  bool first = true;
  append_string(output, first, "name", name);
  append_bool(output, first, "eligible", eligible);
  append_string(output, first, "reason", reason);
  append_integer(output, first, "priority", priority);
  append(output, first, "estimated_cost", [&] {
    std::ostringstream encoded;
    encoded << estimated_cost;
    return encoded.str();
  }());
  output.push_back('}');
  return output;
}

std::string AttentionBackendSelection::debug_json() const {
  std::string output{"{\"selected\":"};
  output += selected.has_value() ? quote(selected->name) : "null";
  output += ",\"candidates\":[";
  for (std::size_t index = 0; index < candidates.size(); ++index) {
    if (index != 0) {
      output.push_back(',');
    }
    output += candidates[index].debug_json();
  }
  output += "]}";
  return output;
}

void AttentionBackendRegistry::register_backend(AttentionBackendCapability capability) {
  capability.validate();
  require(std::none_of(capabilities_.begin(), capabilities_.end(),
                       [&](const auto& current) { return current.name == capability.name; }),
          "backend name is already registered: " + capability.name);
  capabilities_.push_back(std::move(capability));
}

void AttentionBackendRegistry::clear() noexcept { capabilities_.clear(); }

void AttentionBackendRegistry::validate() const {
  for (const auto& capability : capabilities_) {
    capability.validate();
  }
  for (std::size_t index = 0; index < capabilities_.size(); ++index) {
    for (std::size_t previous = 0; previous < index; ++previous) {
      require(capabilities_[previous].name != capabilities_[index].name,
              "duplicate backend name: " + capabilities_[index].name);
    }
  }
}

AttentionBackendSelection AttentionBackendRegistry::select(
    const AttentionBackendQuery& query) const {
  query.validate();
  validate();
  AttentionBackendSelection result;
  std::vector<const AttentionBackendCapability*> eligible;
  for (const auto& capability : capabilities_) {
    std::string reason;
    const bool matched = capability.matches(query, &reason);
    result.candidates.push_back(
        AttentionBackendCandidateDiagnostic{capability.name, matched, std::move(reason),
                                            capability.priority, capability.estimated_cost});
    if (matched) {
      eligible.push_back(&capability);
    }
  }
  std::stable_sort(eligible.begin(), eligible.end(),
                   [](const auto* left, const auto* right) { return candidate_less(*left, *right); });
  if (!eligible.empty()) {
    result.selected = *eligible.front();
  }
  std::stable_sort(result.candidates.begin(), result.candidates.end(), diagnostic_less);
  return result;
}

std::uint64_t AttentionBackendRegistry::hash() const noexcept {
  try {
    std::vector<const AttentionBackendCapability*> ordered;
    ordered.reserve(capabilities_.size());
    for (const auto& capability : capabilities_) {
      ordered.push_back(&capability);
    }
    std::sort(ordered.begin(), ordered.end(),
              [](const auto* left, const auto* right) { return left->name < right->name; });
    std::uint64_t value = hash_string("attention_backend_registry_v1");
    for (const auto* capability : ordered) {
      add_hash(value, capability->hash());
    }
    return value;
  } catch (...) {
    return 0;
  }
}

std::string AttentionBackendRegistry::debug_json() const {
  std::vector<const AttentionBackendCapability*> ordered;
  ordered.reserve(capabilities_.size());
  for (const auto& capability : capabilities_) {
    ordered.push_back(&capability);
  }
  std::sort(ordered.begin(), ordered.end(), [](const auto* left, const auto* right) {
    if (left->name != right->name) {
      return left->name < right->name;
    }
    return left->abi < right->abi;
  });

  std::string output{"{\"backends\":["};
  for (std::size_t index = 0; index < ordered.size(); ++index) {
    if (index != 0) {
      output.push_back(',');
    }
    output += ordered[index]->debug_json();
  }
  output += "]}";
  return output;
}

}  // namespace cubulate::runtime
