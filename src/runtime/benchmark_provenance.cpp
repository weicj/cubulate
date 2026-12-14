#include "cubulate/runtime/benchmark_provenance.hpp"

#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace cubulate::runtime {
namespace {

constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

void require(bool condition, std::string_view message) {
  if (!condition) {
    throw std::invalid_argument("invalid benchmark provenance: " + std::string(message));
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
        // Benchmark identifiers are expected to be UTF-8. Preserve bytes
        // above ASCII while escaping JSON control bytes deterministically.
        if (character < 0x20U) {
          std::ostringstream escaped;
          escaped << "\\u" << std::hex << std::setfill('0') << std::setw(4)
                  << static_cast<unsigned int>(character);
          result += escaped.str();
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

std::string format_hash(std::uint64_t value) {
  std::ostringstream output;
  output << "fnv1a64:" << std::hex << std::nouppercase << std::setfill('0') << std::setw(16)
         << value;
  return output.str();
}

}  // namespace

void BenchmarkProvenance::validate() const {
  require(schema_version == kCurrentSchemaVersion,
          "schema_version is unsupported (expected " +
              std::to_string(kCurrentSchemaVersion) + ")");

  require_non_empty(benchmark_id, "benchmark_id");
  require_non_empty(benchmark_version, "benchmark_version");
  require_non_empty(workload_id, "workload_id");
  require_non_empty(input_shape, "input_shape");
  require(prompt_tokens != 0, "prompt_tokens must be greater than zero");
  require(generated_tokens != 0, "generated_tokens must be greater than zero");
  require(batch_size != 0, "batch_size must be greater than zero");
  require_non_empty(concurrency_mode, "concurrency_mode");

  require_non_empty(model_id, "model_id");
  require_non_empty(model_family, "model_family");
  require_non_empty(model_revision, "model_revision");
  require_non_empty(source_model_hash, "source_model_hash");
  require_non_empty(artifact_id, "artifact_id");
  require_non_empty(artifact_format, "artifact_format");
  require_non_empty(artifact_hash, "artifact_hash");

  require_non_empty(quantization_policy, "quantization_policy");
  require_non_empty(execution_quant_identity, "execution_quant_identity");
  require_non_empty(kv_format, "kv_format");
  require(kv_bits == 8U || kv_bits == 16U || kv_bits == 32U,
          "kv_bits must be 8, 16, or 32");
  require_non_empty(kv_layout, "kv_layout");
  require_non_empty(kv_scale_provenance, "kv_scale_provenance");

  require_non_empty(backend, "backend");
  require_non_empty(device_uuid, "device_uuid");
  require_non_empty(device_name, "device_name");
  require_non_empty(device_architecture, "device_architecture");
  require_non_empty(route, "route");
  require_non_empty(kernel_abi, "kernel_abi");
  require_non_empty(graph_state, "graph_state");
  if (device_real) {
    require(!simulated, "device_real and simulated cannot both be true");
    require_non_empty(driver_version, "driver_version");
    require_non_empty(runtime_version, "runtime_version");
    require(runtime_executed, "a real device requires runtime_executed=true");
  }
  if (simulated) {
    require(!device_real, "simulated and device_real cannot both be true");
  }
  require(device_real || simulated,
          "evidence must identify either a real device or a simulated execution");
  require(runtime_executed || simulated,
          "non-executed evidence must be explicitly marked simulated");

  if (graph_state == "captured" || graph_state == "ready" || graph_state == "replay") {
    require_non_empty(graph_key_hash, "graph_key_hash");
  }

  if (!cache_enabled) {
    require(!cache_hit && !cache_complete, "disabled cache cannot be hit or complete");
    require(cache_kind.empty() && cache_identity.empty(),
            "disabled cache must not carry cache identity");
    require(cache_hit_count == 0 && cache_miss_count == 0,
            "disabled cache cannot carry cache counters");
  } else {
    require_non_empty(cache_kind, "cache_kind");
    require_non_empty(cache_identity, "cache_identity");
    if (cache_hit) {
      require(cache_hit_count != 0, "cache_hit requires a positive cache_hit_count");
    }
    if (cache_complete) {
      require(cache_hit || cache_hit_count != 0,
              "cache_complete requires an observed cache hit");
    }
  }

  require(measured_iterations != 0, "measured_iterations must be greater than zero");
  if (warmup_iterations != 0) {
    require(warmup_completed, "warmup_completed must be true when warmup_iterations is non-zero");
  } else {
    require(!warmup_completed, "warmup_completed cannot be true without warmup iterations");
  }
  require_non_empty(timer_kind, "timer_kind");
  require_non_empty(timer_scope, "timer_scope");

  if (fallback_used) {
    require_non_empty(fallback_reason, "fallback_reason");
    require_non_empty(fallback_route, "fallback_route");
    require(fallback_route != route, "fallback_route must differ from route");
  } else {
    require(fallback_reason.empty() && fallback_route.empty(),
            "fallback fields must be empty when fallback_used is false");
  }
}

std::uint64_t BenchmarkProvenance::hash() const noexcept {
  try {
    return stable_hash(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string BenchmarkProvenance::identity() const {
  return "benchmark_provenance:v" + std::to_string(schema_version) + ":" + format_hash(hash());
}

std::string to_debug_json(const BenchmarkProvenance& value) {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "schema_version", value.schema_version);
  append_string(result, first, "benchmark_id", value.benchmark_id);
  append_string(result, first, "benchmark_version", value.benchmark_version);
  append_string(result, first, "workload_id", value.workload_id);
  append_string(result, first, "input_shape", value.input_shape);
  append_integer(result, first, "prompt_tokens", value.prompt_tokens);
  append_integer(result, first, "generated_tokens", value.generated_tokens);
  append_integer(result, first, "batch_size", value.batch_size);
  append_string(result, first, "concurrency_mode", value.concurrency_mode);
  append_string(result, first, "model_id", value.model_id);
  append_string(result, first, "model_family", value.model_family);
  append_string(result, first, "model_revision", value.model_revision);
  append_string(result, first, "source_model_hash", value.source_model_hash);
  append_string(result, first, "artifact_id", value.artifact_id);
  append_string(result, first, "artifact_format", value.artifact_format);
  append_string(result, first, "artifact_hash", value.artifact_hash);
  append_string(result, first, "quantization_policy", value.quantization_policy);
  append_string(result, first, "execution_quant_identity", value.execution_quant_identity);
  append_string(result, first, "kv_format", value.kv_format);
  append_integer(result, first, "kv_bits", value.kv_bits);
  append_string(result, first, "kv_layout", value.kv_layout);
  append_string(result, first, "kv_scale_provenance", value.kv_scale_provenance);
  append_string(result, first, "backend", value.backend);
  append_string(result, first, "device_uuid", value.device_uuid);
  append_string(result, first, "device_name", value.device_name);
  append_string(result, first, "device_architecture", value.device_architecture);
  append_string(result, first, "driver_version", value.driver_version);
  append_string(result, first, "runtime_version", value.runtime_version);
  append_string(result, first, "route", value.route);
  append_string(result, first, "kernel_abi", value.kernel_abi);
  append_string(result, first, "graph_state", value.graph_state);
  append_string(result, first, "graph_key_hash", value.graph_key_hash);
  append_string(result, first, "cache_kind", value.cache_kind);
  append_string(result, first, "cache_identity", value.cache_identity);
  append_bool(result, first, "cache_enabled", value.cache_enabled);
  append_bool(result, first, "cache_hit", value.cache_hit);
  append_bool(result, first, "cache_complete", value.cache_complete);
  append_integer(result, first, "cache_hit_count", value.cache_hit_count);
  append_integer(result, first, "cache_miss_count", value.cache_miss_count);
  append_integer(result, first, "warmup_iterations", value.warmup_iterations);
  append_integer(result, first, "measured_iterations", value.measured_iterations);
  append_bool(result, first, "warmup_completed", value.warmup_completed);
  append_string(result, first, "timer_kind", value.timer_kind);
  append_string(result, first, "timer_scope", value.timer_scope);
  append_bool(result, first, "synchronized_before_measurement", value.synchronized_before_measurement);
  append_bool(result, first, "synchronized_after_measurement", value.synchronized_after_measurement);
  append_bool(result, first, "include_load_time", value.include_load_time);
  append_bool(result, first, "include_warmup_time", value.include_warmup_time);
  append_bool(result, first, "fallback_used", value.fallback_used);
  append_string(result, first, "fallback_reason", value.fallback_reason);
  append_string(result, first, "fallback_route", value.fallback_route);
  append_bool(result, first, "device_real", value.device_real);
  append_bool(result, first, "simulated", value.simulated);
  append_bool(result, first, "runtime_executed", value.runtime_executed);
  result.push_back('}');
  return result;
}

std::string BenchmarkProvenance::debug_json() const { return to_debug_json(*this); }

}  // namespace cubulate::runtime
