#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "cubulate/runtime/execution_dispatch.hpp"

namespace cubulate::runtime {

// Request lifecycle is scheduler state, not executor state.  It deliberately
// has no CUDA/GGUF dependencies so a scheduler can validate transitions before
// handing a batch to a backend.
enum class RequestLifecycle : std::uint8_t {
  kQueued = 0,
  kPrefill = 1,
  kDecode = 2,
  kFinished = 3,
  kCanceled = 4,
  kFailed = 5,
};

enum class RequestTransition : std::uint8_t {
  kBeginPrefill = 0,
  kBeginDecode = 1,
  kFinish = 2,
  kCancel = 3,
  kFail = 4,
};

[[nodiscard]] const char* request_lifecycle_name(RequestLifecycle value) noexcept;
[[nodiscard]] const char* request_transition_name(RequestTransition value) noexcept;

struct TokenProgress {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::uint64_t prompt_token_count{};
  std::uint64_t computed_token_count{};
  std::uint64_t max_model_tokens{};

  void validate() const;
  [[nodiscard]] bool prefill_complete() const noexcept;
  [[nodiscard]] std::uint64_t generated_token_count() const noexcept;
  [[nodiscard]] std::uint64_t remaining_capacity() const noexcept;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
  [[nodiscard]] std::string debug_string() const { return debug_json(); }
};

// Scheduler-owned inputs for turning one validated RequestState step into the
// immutable scheduler-to-executor envelope. This keeps placement, route and
// rollback policy explicit without leaking backend handles into RequestState.
struct RequestExecutionOptions {
  std::uint64_t step_id{};
  std::uint64_t token_budget{};
  KvCacheFormat kv_cache_format;
  ExecutionPlacement placement;
  std::string selected_kernel_abi;
  std::string route{"eager"};
  GraphKey graph_key;
  bool graph_required{};
  bool allow_eager_fallback{true};
  bool allow_overlap{};
  bool retry{};
  KvOwnership::Mode kv_ownership_mode{KvOwnership::Mode::kExclusive};
  bool allow_rollback{};
  bool prefix_cache{};
  std::uint64_t plan_id{};
};

struct RequestState {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::string request_id;
  std::uint64_t sequence_id{};
  RequestLifecycle lifecycle{RequestLifecycle::kQueued};
  TokenProgress progress;

  // The scheduler fills these vectors for one executable step.  They are
  // consumed by to_sequence_batch_plan() and committed after execution.
  std::vector<std::int64_t> scheduled_token_ids;
  std::vector<std::uint64_t> scheduled_positions;
  std::vector<std::uint64_t> kv_block_ids;
  std::vector<std::uint64_t> newly_allocated_kv_block_ids;
  std::uint32_t draft_slots{};
  std::string terminal_reason;

  void validate() const;
  [[nodiscard]] bool can_transition(RequestTransition transition) const noexcept;
  void transition(RequestTransition transition);
  void finish(std::string reason = "finished");
  void cancel(std::string reason = "canceled");
  void fail(std::string reason = "failed");

  void schedule_tokens(std::vector<std::int64_t> token_ids,
                       std::vector<std::uint64_t> positions,
                       std::uint32_t draft_slots = 0);
  void set_kv_blocks(std::vector<std::uint64_t> block_ids,
                     std::vector<std::uint64_t> newly_allocated_block_ids = {});
  void commit_scheduled_tokens();
  void rollback_scheduled_kv_blocks(const std::vector<std::uint64_t>& block_ids);

  [[nodiscard]] SequenceBatchPlan to_sequence_batch_plan() const;
  [[nodiscard]] ExecutionBatchPlan to_execution_batch_plan(
      std::uint64_t step_id, std::uint64_t token_budget, KvCacheFormat kv_cache_format,
      GraphKey graph_key = {},
      ResidencyMode residency_mode = ResidencyMode::kDevicePreferred,
      bool allow_overlap = false, bool retry = false) const;
  [[nodiscard]] ExecutionPlan to_execution_plan(const RequestExecutionOptions& options) const;

  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
  [[nodiscard]] std::string debug_string() const { return debug_json(); }
};

[[nodiscard]] std::string to_debug_json(const TokenProgress& value);
[[nodiscard]] std::string to_debug_json(const RequestState& value);

}  // namespace cubulate::runtime
