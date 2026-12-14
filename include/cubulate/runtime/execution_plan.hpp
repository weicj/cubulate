#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cubulate::runtime {

// These contracts are deliberately backend neutral.  They are value objects:
// planners may build them incrementally, but executors should treat validated
// instances as immutable inputs for a run.

enum class BatchWorkKind : std::uint8_t {
  kPrefill = 0,
  kDecode = 1,
  kMixed = 2,
};

enum class ResidencyMode : std::uint8_t {
  kDeviceOnly = 0,
  kDevicePreferred = 1,
  kHostPreferred = 2,
  kHostOnly = 3,
};

struct KvCacheFormat {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::string key_dtype{"f16"};
  std::string value_dtype{"f16"};
  std::string scale_dtype{"f32"};
  std::string layout{"paged_token_major"};
  std::uint64_t page_size{16};
  std::uint64_t head_dim{};
  std::uint64_t kv_head_count{};
  // Zero means one scale per token/head (the legacy INT8-KV contract).
  std::uint64_t key_scale_group_size{};
  // Zero means one scale per token/head for values.
  std::uint64_t value_scale_group_size{};

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
  [[nodiscard]] std::string debug_string() const { return debug_json(); }
};

struct GraphKey {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  bool enabled{};
  std::string model_fingerprint;
  std::string execution_plan_hash;
  std::string backend;
  std::string device_profile;
  std::string kernel_abi;
  std::string quant_profile;
  std::string kv_format_hash;
  // Addresses and ABI-sensitive workspace bindings are part of graph
  // identity. A graph captured for another session's buffers is not reusable.
  std::uint64_t buffer_binding_hash{};
  std::uint64_t token_count{};
  std::uint64_t request_count{};
  std::uint64_t context_bucket{};
  std::uint32_t mtp_draft_length{};
  std::uint32_t lora_adapter_count{};
  bool uniform{};
  bool mixed_prefill_decode{};

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
  [[nodiscard]] std::string debug_string() const { return debug_json(); }

  friend bool operator==(const GraphKey& left, const GraphKey& right) noexcept;
  friend bool operator!=(const GraphKey& left, const GraphKey& right) noexcept {
    return !(left == right);
  }
};

// Graph identity must bind both semantic execution policy and the selected
// backend route; either changing is a different capture.
[[nodiscard]] std::string graph_execution_identity(std::uint64_t execution_contract_hash,
                                                   std::uint64_t execution_route_hash);

struct SequenceBatchPlan {
  std::string request_id;
  std::uint64_t sequence_id{};
  std::uint64_t prompt_token_count{};
  std::uint64_t computed_token_count{};
  std::uint64_t num_new_tokens{};
  std::uint64_t max_model_tokens{};
  std::vector<std::int64_t> token_ids;
  std::vector<std::uint64_t> positions;
  std::vector<std::uint64_t> kv_block_ids;
  std::vector<std::uint64_t> newly_allocated_kv_block_ids;
  std::uint32_t draft_slots{};
  bool canceled{};
  bool finished{};

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
  [[nodiscard]] std::string debug_string() const { return debug_json(); }
};

struct ExecutionBatchPlan {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::uint64_t step_id{};
  std::uint64_t token_budget{};
  BatchWorkKind work_kind{BatchWorkKind::kMixed};
  std::vector<SequenceBatchPlan> sequences;
  KvCacheFormat kv_cache_format;
  GraphKey graph_key;
  ResidencyMode residency_mode{ResidencyMode::kDevicePreferred};
  bool allow_overlap{};
  bool retry{};

  void validate() const;
  [[nodiscard]] std::uint64_t total_token_count() const noexcept;
  [[nodiscard]] std::uint64_t request_count() const noexcept;
  [[nodiscard]] bool has_prefill() const noexcept;
  [[nodiscard]] bool has_decode() const noexcept;
  [[nodiscard]] bool uniform_query_lengths() const noexcept;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
  [[nodiscard]] std::string debug_string() const { return debug_json(); }
};

struct ResidencyPolicy {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  ResidencyMode mode{ResidencyMode::kDevicePreferred};
  std::uint64_t device_budget_bytes{};
  std::uint64_t host_budget_bytes{};
  std::uint64_t staging_bytes{};
  bool allow_eviction{true};
  bool allow_cpu_fallback{};
  bool require_cache_backed_execution{};

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
  [[nodiscard]] std::string debug_string() const { return debug_json(); }
};

struct PlacementCostModel {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  // Costs are arbitrary non-negative planner units.  They are intentionally
  // independent from wall-clock units so a calibrated profile can be reused.
  double compute_cost_per_token{1.0};
  double memory_cost_per_byte{};
  double host_to_device_cost_per_byte{};
  double device_to_host_cost_per_byte{};
  double peer_transfer_cost_per_byte{};
  double synchronization_cost{};
  double graph_capture_cost{};
  double graph_launch_cost{};
  double quantization_cost_per_element{};
  bool calibrated{};

  void validate() const;
  [[nodiscard]] double estimate(std::uint64_t tokens, std::uint64_t resident_bytes,
                                std::uint64_t host_to_device_bytes = 0,
                                std::uint64_t device_to_host_bytes = 0) const noexcept;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
  [[nodiscard]] std::string debug_string() const { return debug_json(); }
};

struct QualityBudget {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  // A zero limit disables that individual check.  Overlap is a probability in
  // [0, 1]; cosine is allowed in [-1, 1] for deliberately permissive checks.
  double max_first_token_kl{};
  double max_mean_token_kl{};
  double max_logit_abs_delta{};
  double min_top_k_overlap{};
  double min_logit_cosine{};
  std::uint64_t max_tokens_without_stop{};
  bool require_deterministic_tokens{};
  bool require_stop_token{};

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
  [[nodiscard]] std::string debug_string() const { return debug_json(); }
};

// Stable, deterministic serialization and hashing helpers.  The JSON is a
// diagnostic contract, not a general purpose parser input format.
[[nodiscard]] std::uint64_t stable_hash64(std::string_view value) noexcept;
[[nodiscard]] std::string to_debug_json(const KvCacheFormat& value);
[[nodiscard]] std::string to_debug_json(const GraphKey& value);
[[nodiscard]] std::string to_debug_json(const SequenceBatchPlan& value);
[[nodiscard]] std::string to_debug_json(const ExecutionBatchPlan& value);
[[nodiscard]] std::string to_debug_json(const ResidencyPolicy& value);
[[nodiscard]] std::string to_debug_json(const PlacementCostModel& value);
[[nodiscard]] std::string to_debug_json(const QualityBudget& value);

}  // namespace cubulate::runtime
