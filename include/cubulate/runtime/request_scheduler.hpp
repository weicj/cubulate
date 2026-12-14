#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <string>
#include <vector>

#include "cubulate/runtime/request_state.hpp"
#include "cubulate/runtime/execution_result.hpp"

namespace cubulate::runtime {

enum class SchedulerAdmissionStatus : std::uint8_t {
  kAdmitted = 0,
  kDuplicateRequest = 1,
  kResidentCapacity = 2,
  kQueueCapacity = 3,
  kTokenCapacity = 4,
  kInvalidRequest = 5,
};

// Selection policy for the backend-neutral batch builder.  kMixed means that
// both prefill and decode requests are eligible; the resulting plan records
// the actual work kind instead of forcing a mixed label for a homogeneous set.
enum class SchedulerBatchWorkPolicy : std::uint8_t {
  kMixed = 0,
  kPrefillOnly = 1,
  kDecodeOnly = 2,
};

[[nodiscard]] const char* scheduler_admission_status_name(
    SchedulerAdmissionStatus status) noexcept;
[[nodiscard]] const char* scheduler_batch_work_policy_name(
    SchedulerBatchWorkPolicy policy) noexcept;

struct SchedulerOptions {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  // A zero token limit means that the scheduler does not reserve a global
  // token budget. Non-zero limits require bounded requests at admission.
  std::size_t max_resident_requests{1};
  std::size_t max_queued_requests{1};
  std::uint64_t max_reserved_model_tokens{};

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
};

struct SchedulerAdmissionResult {
  SchedulerAdmissionStatus status{SchedulerAdmissionStatus::kInvalidRequest};
  std::string request_id;
  std::size_t queue_position{};
  std::string diagnostic;

  [[nodiscard]] bool accepted() const noexcept {
    return status == SchedulerAdmissionStatus::kAdmitted;
  }
  [[nodiscard]] std::string debug_json() const;
};

struct SchedulerBatchOptions {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::uint64_t step_id{};
  // Zero means select as many requests/tokens as the resident state allows.
  std::size_t max_requests{};
  std::uint64_t token_budget{};
  SchedulerBatchWorkPolicy work_policy{SchedulerBatchWorkPolicy::kMixed};
  KvCacheFormat kv_cache_format;
  GraphKey graph_key;
  ResidencyMode residency_mode{ResidencyMode::kDevicePreferred};
  bool allow_overlap{};
  bool retry{};

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
};

// Executor-facing options for one scheduler-selected multi-request batch.
// Request state and KV ownership are still derived by RequestScheduler; the
// caller supplies only backend-neutral route and placement decisions.
struct SchedulerBatchExecutionOptions {
  SchedulerBatchOptions selection;
  ExecutionPlacement placement;
  std::string selected_kernel_abi;
  std::string route{"eager"};
  bool graph_required{};
  bool allow_eager_fallback{true};
  // Optional identity emitted by the backend-neutral compiler. Legacy
  // callers may leave it unbound during migration.
  ExecutionPlanIdentity plan_identity;
  KvOwnership::Mode kv_ownership_mode{KvOwnership::Mode::kExclusive};
  bool allow_rollback{};
  bool prefix_cache{};
  std::uint64_t dispatch_id{};
};

// Host-only scheduler ownership boundary. The scheduler owns request state and
// lifecycle transitions; executors receive only the immutable plan returned by
// build_execution_plan(). This first slice is deliberately single-threaded and
// single-request dispatch compatible, but its ownership rules are batch-ready.
class RequestScheduler {
 public:
  explicit RequestScheduler(SchedulerOptions options = {});

  [[nodiscard]] const SchedulerOptions& options() const noexcept { return options_; }
  [[nodiscard]] SchedulerAdmissionResult admit(RequestState request);

  [[nodiscard]] bool contains(const std::string& request_id) const noexcept;
  [[nodiscard]] const RequestState& request(const std::string& request_id) const;

  void begin_prefill(const std::string& request_id);
  void begin_decode(const std::string& request_id);
  void schedule_tokens(const std::string& request_id,
                       std::vector<std::int64_t> token_ids,
                       std::vector<std::uint64_t> positions,
                       std::uint32_t draft_slots = 0);
  void set_kv_blocks(const std::string& request_id,
                    std::vector<std::uint64_t> block_ids,
                    std::vector<std::uint64_t> newly_allocated_block_ids = {});
  void commit_scheduled_tokens(const std::string& request_id);
  void finish(const std::string& request_id, std::string reason = "finished");
  void cancel(const std::string& request_id, std::string reason = "canceled");
  void fail(const std::string& request_id, std::string reason = "failed");

  [[nodiscard]] ExecutionPlan build_execution_plan(
      const std::string& request_id, const RequestExecutionOptions& options) const;

  // Selects immutable batch data from active requests without mutating
  // lifecycle, token progress, or KV ownership.  The returned plan is ready
  // for a future multi-request dispatch adapter; ExecutionPlan remains a
  // deliberately single-request compatibility envelope for now.
  [[nodiscard]] ExecutionBatchPlan build_execution_batch_plan(
      const SchedulerBatchOptions& options) const;

  [[nodiscard]] ExecutionBatchDispatch build_execution_batch_dispatch(
      const SchedulerBatchExecutionOptions& options) const;

  // Commits token progress only after an executor receipt matches the exact
  // scheduler snapshot used to build the dispatch. Partial or stale receipts
  // leave every request unchanged for retry/cancellation handling.
  void commit_execution_batch(const ExecutionBatchDispatch& dispatch,
                              const ExecutionBatchResult& result);
  void validate_execution_batch_commit(const ExecutionBatchDispatch& dispatch,
                                       const ExecutionBatchResult& result) const;
  void rollback_execution_batch(const ExecutionBatchDispatch& dispatch);

  void remove_terminal(const std::string& request_id);
  void validate() const;

  [[nodiscard]] std::size_t size() const noexcept { return requests_.size(); }
  [[nodiscard]] std::size_t queued_count() const noexcept;
  [[nodiscard]] std::size_t active_count() const noexcept;
  [[nodiscard]] std::uint64_t reserved_model_tokens() const noexcept;
  [[nodiscard]] std::vector<std::string> request_ids() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;

 private:
  [[nodiscard]] RequestState& mutable_request(const std::string& request_id);
  [[nodiscard]] const RequestState& find_request(const std::string& request_id) const;
  void remove_from_queue(const std::string& request_id) noexcept;

  SchedulerOptions options_;
  std::map<std::string, RequestState> requests_;
  std::deque<std::string> queued_order_;
};

}  // namespace cubulate::runtime
