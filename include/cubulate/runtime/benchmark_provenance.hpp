#pragma once

#include <cstdint>
#include <string>

namespace cubulate::runtime {

// Backend-neutral evidence describing exactly what a benchmark measured.  This
// contract intentionally contains identifiers and measurement policy only;
// CUDA handles, GGUF objects and live request/session state stay outside it.
struct BenchmarkProvenance {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};

  // Benchmark/workload identity.
  std::string benchmark_id;
  std::string benchmark_version;
  std::string workload_id;
  std::string input_shape;
  std::uint64_t prompt_tokens{};
  std::uint64_t generated_tokens{};
  std::uint32_t batch_size{1};
  std::string concurrency_mode;

  // Source model and lowered execution artifact identity.
  std::string model_id;
  std::string model_family;
  std::string model_revision;
  std::string source_model_hash;
  std::string artifact_id;
  std::string artifact_format;
  std::string artifact_hash;

  // Quantization and KV storage policy used by the measured run.
  std::string quantization_policy;
  std::string execution_quant_identity;
  std::string kv_format;
  std::uint32_t kv_bits{};
  std::string kv_layout;
  std::string kv_scale_provenance;

  // Backend, physical device and selected execution route.
  std::string backend;
  std::string device_uuid;
  std::string device_name;
  std::string device_architecture;
  std::string driver_version;
  std::string runtime_version;
  std::string route;
  std::string kernel_abi;
  std::string graph_state;
  std::string graph_key_hash;

  // Cache state observed by the run.  Counters are deliberately part of the
  // contract so warm-cache and cold-cache numbers cannot be conflated.
  std::string cache_kind;
  std::string cache_identity;
  bool cache_enabled{};
  bool cache_hit{};
  bool cache_complete{};
  std::uint64_t cache_hit_count{};
  std::uint64_t cache_miss_count{};

  // Warmup and timer semantics.  A benchmark result without these fields is
  // not comparable to another result with a different timing boundary.
  std::uint32_t warmup_iterations{};
  std::uint32_t measured_iterations{};
  bool warmup_completed{};
  std::string timer_kind;
  std::string timer_scope;
  bool synchronized_before_measurement{};
  bool synchronized_after_measurement{};
  bool include_load_time{};
  bool include_warmup_time{};

  // Evidence classification and any execution fallback.
  bool fallback_used{};
  std::string fallback_reason;
  std::string fallback_route;
  bool device_real{};
  bool simulated{};
  bool runtime_executed{};

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string identity() const;
  [[nodiscard]] std::string debug_json() const;
  [[nodiscard]] std::string debug_string() const { return debug_json(); }
};

[[nodiscard]] std::string to_debug_json(const BenchmarkProvenance& value);

}  // namespace cubulate::runtime
