#include "cubulate/runtime/request_scheduler.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace cubulate::runtime {
namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::invalid_argument("invalid request scheduler: " + message);
  }
}

void require_schema(std::uint32_t schema, std::uint32_t current, const char* type) {
  require(schema == current,
          std::string(type) + " schema version is unsupported (expected " +
              std::to_string(current) + ")");
}

bool terminal(RequestLifecycle lifecycle) noexcept {
  return lifecycle == RequestLifecycle::kFinished || lifecycle == RequestLifecycle::kCanceled ||
         lifecycle == RequestLifecycle::kFailed;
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
        result.push_back(static_cast<char>(character));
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

void append_integer(std::string& output, bool& first, std::string_view name,
                    std::uint64_t value) {
  append_field(output, first, name, std::to_string(value));
}

}  // namespace

const char* scheduler_admission_status_name(SchedulerAdmissionStatus status) noexcept {
  switch (status) {
    case SchedulerAdmissionStatus::kAdmitted:
      return "admitted";
    case SchedulerAdmissionStatus::kDuplicateRequest:
      return "duplicate_request";
    case SchedulerAdmissionStatus::kResidentCapacity:
      return "resident_capacity";
    case SchedulerAdmissionStatus::kQueueCapacity:
      return "queue_capacity";
    case SchedulerAdmissionStatus::kTokenCapacity:
      return "token_capacity";
    case SchedulerAdmissionStatus::kInvalidRequest:
      return "invalid_request";
  }
  return "unknown";
}

const char* scheduler_batch_work_policy_name(SchedulerBatchWorkPolicy policy) noexcept {
  switch (policy) {
    case SchedulerBatchWorkPolicy::kMixed:
      return "mixed";
    case SchedulerBatchWorkPolicy::kPrefillOnly:
      return "prefill_only";
    case SchedulerBatchWorkPolicy::kDecodeOnly:
      return "decode_only";
  }
  return "unknown";
}

namespace {

bool valid_batch_work_policy(SchedulerBatchWorkPolicy policy) noexcept {
  return policy == SchedulerBatchWorkPolicy::kMixed ||
         policy == SchedulerBatchWorkPolicy::kPrefillOnly ||
         policy == SchedulerBatchWorkPolicy::kDecodeOnly;
}

bool valid_residency_mode(ResidencyMode mode) noexcept {
  return mode == ResidencyMode::kDeviceOnly || mode == ResidencyMode::kDevicePreferred ||
         mode == ResidencyMode::kHostPreferred || mode == ResidencyMode::kHostOnly;
}

const char* scheduler_residency_mode_name(ResidencyMode mode) noexcept {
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

}  // namespace

void SchedulerBatchOptions::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "SchedulerBatchOptions");
  require(valid_batch_work_policy(work_policy), "batch work policy is unsupported");
  require(valid_residency_mode(residency_mode), "batch residency mode is unsupported");
  kv_cache_format.validate();

  // token_count/request_count are derived from the selected requests. Validate
  // the graph template with safe non-zero placeholders, then validate the
  // derived key again after selection.
  auto graph_template = graph_key;
  if (graph_template.enabled) {
    graph_template.token_count = 1;
    graph_template.request_count = 1;
    graph_template.mixed_prefill_decode = false;
  }
  graph_template.validate();
}

std::string SchedulerBatchOptions::debug_json() const {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "schema_version", schema_version);
  append_integer(result, first, "step_id", step_id);
  append_integer(result, first, "max_requests", max_requests);
  append_integer(result, first, "token_budget", token_budget);
  append_string(result, first, "work_policy", scheduler_batch_work_policy_name(work_policy));
  append_field(result, first, "kv_cache_format", kv_cache_format.debug_json());
  append_field(result, first, "graph_key", graph_key.debug_json());
  append_string(result, first, "residency_mode", scheduler_residency_mode_name(residency_mode));
  append_field(result, first, "allow_overlap", allow_overlap ? "true" : "false");
  append_field(result, first, "retry", retry ? "true" : "false");
  result.push_back('}');
  return result;
}

std::uint64_t SchedulerBatchOptions::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

void SchedulerOptions::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "SchedulerOptions");
  require(max_resident_requests != 0, "max_resident_requests must be greater than zero");
  require(max_queued_requests != 0, "max_queued_requests must be greater than zero");
  require(max_queued_requests <= max_resident_requests,
          "max_queued_requests cannot exceed max_resident_requests");
}

std::string SchedulerOptions::debug_json() const {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "schema_version", schema_version);
  append_integer(result, first, "max_resident_requests", max_resident_requests);
  append_integer(result, first, "max_queued_requests", max_queued_requests);
  append_integer(result, first, "max_reserved_model_tokens", max_reserved_model_tokens);
  result.push_back('}');
  return result;
}

std::uint64_t SchedulerOptions::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string SchedulerAdmissionResult::debug_json() const {
  std::string result{"{"};
  bool first = true;
  append_string(result, first, "status", scheduler_admission_status_name(status));
  append_string(result, first, "request_id", request_id);
  append_integer(result, first, "queue_position", queue_position);
  append_string(result, first, "diagnostic", diagnostic);
  result.push_back('}');
  return result;
}

RequestScheduler::RequestScheduler(SchedulerOptions options) : options_(std::move(options)) {
  options_.validate();
}

SchedulerAdmissionResult RequestScheduler::admit(RequestState request_value) {
  SchedulerAdmissionResult result;
  result.request_id = request_value.request_id;
  try {
    request_value.validate();
  } catch (const std::invalid_argument& error) {
    result.status = SchedulerAdmissionStatus::kInvalidRequest;
    result.diagnostic = error.what();
    return result;
  }
  if (request_value.request_id.empty() || request_value.lifecycle != RequestLifecycle::kQueued) {
    result.status = SchedulerAdmissionStatus::kInvalidRequest;
    result.diagnostic = "admission requires a non-empty queued request";
    return result;
  }
  if (requests_.contains(request_value.request_id)) {
    result.status = SchedulerAdmissionStatus::kDuplicateRequest;
    result.diagnostic = "request id is already resident";
    return result;
  }
  if (requests_.size() >= options_.max_resident_requests) {
    result.status = SchedulerAdmissionStatus::kResidentCapacity;
    result.diagnostic = "resident request capacity is exhausted";
    return result;
  }
  if (queued_count() >= options_.max_queued_requests) {
    result.status = SchedulerAdmissionStatus::kQueueCapacity;
    result.diagnostic = "queued request capacity is exhausted";
    return result;
  }
  if (options_.max_reserved_model_tokens != 0) {
    if (request_value.progress.max_model_tokens == 0) {
      result.status = SchedulerAdmissionStatus::kTokenCapacity;
      result.diagnostic = "bounded scheduler requires max_model_tokens on every request";
      return result;
    }
    const auto reserved = reserved_model_tokens();
    if (request_value.progress.max_model_tokens >
        options_.max_reserved_model_tokens -
            std::min(options_.max_reserved_model_tokens, reserved)) {
      result.status = SchedulerAdmissionStatus::kTokenCapacity;
      result.diagnostic = "reserved model-token capacity is exhausted";
      return result;
    }
  }

  requests_.emplace(request_value.request_id, std::move(request_value));
  queued_order_.push_back(result.request_id);
  result.status = SchedulerAdmissionStatus::kAdmitted;
  result.queue_position = queued_order_.size() - 1;
  return result;
}

bool RequestScheduler::contains(const std::string& request_id) const noexcept {
  return requests_.contains(request_id);
}

const RequestState& RequestScheduler::find_request(const std::string& request_id) const {
  const auto found = requests_.find(request_id);
  if (found == requests_.end()) {
    throw std::out_of_range("request scheduler request id is not resident: " + request_id);
  }
  return found->second;
}

RequestState& RequestScheduler::mutable_request(const std::string& request_id) {
  const auto found = requests_.find(request_id);
  if (found == requests_.end()) {
    throw std::out_of_range("request scheduler request id is not resident: " + request_id);
  }
  return found->second;
}

void RequestScheduler::remove_from_queue(const std::string& request_id) noexcept {
  const auto found = std::find(queued_order_.begin(), queued_order_.end(), request_id);
  if (found != queued_order_.end()) {
    queued_order_.erase(found);
  }
}

const RequestState& RequestScheduler::request(const std::string& request_id) const {
  return find_request(request_id);
}

void RequestScheduler::begin_prefill(const std::string& request_id) {
  auto& state = mutable_request(request_id);
  state.transition(RequestTransition::kBeginPrefill);
  remove_from_queue(request_id);
}

void RequestScheduler::begin_decode(const std::string& request_id) {
  auto& state = mutable_request(request_id);
  state.transition(RequestTransition::kBeginDecode);
  remove_from_queue(request_id);
}

void RequestScheduler::schedule_tokens(const std::string& request_id,
                                       std::vector<std::int64_t> token_ids,
                                       std::vector<std::uint64_t> positions,
                                       std::uint32_t draft_slots) {
  mutable_request(request_id).schedule_tokens(std::move(token_ids), std::move(positions),
                                              draft_slots);
}

void RequestScheduler::set_kv_blocks(
    const std::string& request_id, std::vector<std::uint64_t> block_ids,
    std::vector<std::uint64_t> newly_allocated_block_ids) {
  mutable_request(request_id).set_kv_blocks(std::move(block_ids),
                                             std::move(newly_allocated_block_ids));
}

void RequestScheduler::commit_scheduled_tokens(const std::string& request_id) {
  mutable_request(request_id).commit_scheduled_tokens();
}

void RequestScheduler::finish(const std::string& request_id, std::string reason) {
  auto& state = mutable_request(request_id);
  state.finish(std::move(reason));
  remove_from_queue(request_id);
}

void RequestScheduler::cancel(const std::string& request_id, std::string reason) {
  auto& state = mutable_request(request_id);
  state.cancel(std::move(reason));
  remove_from_queue(request_id);
}

void RequestScheduler::fail(const std::string& request_id, std::string reason) {
  auto& state = mutable_request(request_id);
  state.fail(std::move(reason));
  remove_from_queue(request_id);
}

ExecutionPlan RequestScheduler::build_execution_plan(
    const std::string& request_id, const RequestExecutionOptions& options) const {
  return find_request(request_id).to_execution_plan(options);
}

ExecutionBatchPlan RequestScheduler::build_execution_batch_plan(
    const SchedulerBatchOptions& options) const {
  options.validate();

  ExecutionBatchPlan plan;
  plan.step_id = options.step_id;
  plan.kv_cache_format = options.kv_cache_format;
  plan.graph_key = options.graph_key;
  plan.residency_mode = options.residency_mode;
  plan.allow_overlap = options.allow_overlap;
  plan.retry = options.retry;

  const auto request_limit = options.max_requests == 0 ? requests_.size() : options.max_requests;
  std::uint64_t total_tokens = 0;
  bool has_prefill = false;
  bool has_decode = false;
  for (const auto& [request_id, state] : requests_) {
    if (plan.sequences.size() >= request_limit) {
      break;
    }
    if (state.lifecycle != RequestLifecycle::kPrefill &&
        state.lifecycle != RequestLifecycle::kDecode) {
      continue;
    }
    if (options.work_policy == SchedulerBatchWorkPolicy::kPrefillOnly &&
        state.lifecycle != RequestLifecycle::kPrefill) {
      continue;
    }
    if (options.work_policy == SchedulerBatchWorkPolicy::kDecodeOnly &&
        state.lifecycle != RequestLifecycle::kDecode) {
      continue;
    }
    if (state.scheduled_token_ids.empty()) {
      continue;
    }

    auto sequence = state.to_sequence_batch_plan();
    const auto sequence_tokens = sequence.num_new_tokens;
    if (options.token_budget != 0) {
      if (total_tokens > options.token_budget ||
          sequence_tokens > options.token_budget - total_tokens) {
        continue;
      }
    }
    if (sequence_tokens > std::numeric_limits<std::uint64_t>::max() - total_tokens) {
      throw std::invalid_argument("execution batch token count overflow");
    }
    total_tokens += sequence_tokens;
    has_prefill = has_prefill || state.lifecycle == RequestLifecycle::kPrefill;
    has_decode = has_decode || state.lifecycle == RequestLifecycle::kDecode;
    plan.sequences.push_back(std::move(sequence));
  }

  require(!plan.sequences.empty(),
          "no active scheduled requests match the batch selection policy and budget");
  plan.token_budget = options.token_budget == 0 ? total_tokens : options.token_budget;
  plan.work_kind = has_prefill && has_decode
                       ? BatchWorkKind::kMixed
                       : (has_prefill ? BatchWorkKind::kPrefill : BatchWorkKind::kDecode);
  if (plan.graph_key.enabled) {
    plan.graph_key.token_count = total_tokens;
    plan.graph_key.request_count = plan.sequences.size();
    plan.graph_key.uniform = plan.uniform_query_lengths();
    plan.graph_key.mixed_prefill_decode = has_prefill && has_decode;
  }
  plan.validate();
  return plan;
}

ExecutionBatchDispatch RequestScheduler::build_execution_batch_dispatch(
    const SchedulerBatchExecutionOptions& options) const {
  auto batch = build_execution_batch_plan(options.selection);
  std::vector<KvOwnership> ownership;
  ownership.reserve(batch.sequences.size());
  for (const auto& sequence : batch.sequences) {
    const auto& state = find_request(sequence.request_id);
    require(state.sequence_id == sequence.sequence_id,
            "batch dispatch sequence changed during scheduler snapshot");
    KvOwnership value;
    value.mode = options.kv_ownership_mode;
    value.owner_sequence_id = sequence.sequence_id;
    value.block_ids = sequence.kv_block_ids;
    value.newly_allocated_block_ids = sequence.newly_allocated_kv_block_ids;
    value.read_token_count = sequence.computed_token_count;
    value.write_token_count = sequence.num_new_tokens;
    value.allow_rollback = options.allow_rollback;
    value.prefix_cache = options.prefix_cache;
    ownership.push_back(std::move(value));
  }
  return ExecutionBatchDispatch::from_batch(
      std::move(batch), options.placement, std::move(ownership), options.selected_kernel_abi,
      options.route, options.graph_required, options.allow_eager_fallback,
      options.selection.retry, options.dispatch_id, options.plan_identity);
}

void RequestScheduler::commit_execution_batch(const ExecutionBatchDispatch& dispatch,
                                               const ExecutionBatchResult& result) {
  validate_execution_batch_commit(dispatch, result);

  for (const auto& sequence : dispatch.batch.sequences) {
    mutable_request(sequence.request_id).commit_scheduled_tokens();
  }
  validate();
}

void RequestScheduler::validate_execution_batch_commit(
    const ExecutionBatchDispatch& dispatch, const ExecutionBatchResult& result) const {
  result.validate(dispatch);
  require(result.all_committed(),
          "scheduler cannot commit a batch with retryable, canceled or failed sequences");

  // Validate every request snapshot before mutating any one of them. This is
  // the scheduler-side half of the executor transaction boundary.
  for (const auto& sequence : dispatch.batch.sequences) {
    const auto& state = find_request(sequence.request_id);
    require(state.sequence_id == sequence.sequence_id,
            "scheduler request sequence changed before batch commit");
    const auto snapshot = state.to_sequence_batch_plan();
    require(snapshot.debug_json() == sequence.debug_json(),
            "scheduler request state changed after batch dispatch");
  }
}

void RequestScheduler::rollback_execution_batch(const ExecutionBatchDispatch& dispatch) {
  dispatch.validate();
  for (std::size_t index = 0; index < dispatch.batch.sequences.size(); ++index) {
    const auto& sequence = dispatch.batch.sequences[index];
    const auto found = requests_.find(sequence.request_id);
    if (found != requests_.end() && found->second.sequence_id == sequence.sequence_id) {
      found->second.rollback_scheduled_kv_blocks(
          dispatch.kv_ownership[index].newly_allocated_block_ids);
    }
  }
  validate();
}

void RequestScheduler::remove_terminal(const std::string& request_id) {
  const auto found = requests_.find(request_id);
  if (found == requests_.end()) {
    throw std::out_of_range("request scheduler request id is not resident: " + request_id);
  }
  require(terminal(found->second.lifecycle), "only terminal requests may be removed");
  remove_from_queue(request_id);
  requests_.erase(found);
}

void RequestScheduler::validate() const {
  options_.validate();
  require(requests_.size() <= options_.max_resident_requests,
          "resident request capacity is exceeded");
  require(queued_count() <= options_.max_queued_requests,
          "queued request capacity is exceeded");
  require(queued_order_.size() == queued_count(),
          "queued order does not match queued request count");
  for (std::size_t index = 0; index < queued_order_.size(); ++index) {
    const auto& request_id = queued_order_[index];
    const auto found = requests_.find(request_id);
    require(found != requests_.end(), "queued order references a missing request");
    require(found->second.lifecycle == RequestLifecycle::kQueued,
            "queued order references a non-queued request");
    for (std::size_t previous = 0; previous < index; ++previous) {
      require(queued_order_[previous] != request_id, "queued order contains a duplicate request");
    }
  }
  if (options_.max_reserved_model_tokens != 0) {
    require(reserved_model_tokens() <= options_.max_reserved_model_tokens,
            "reserved model-token capacity is exceeded");
  }
  for (const auto& [request_id, state] : requests_) {
    require(request_id == state.request_id, "request map key does not match request_id");
    state.validate();
  }
}

std::size_t RequestScheduler::queued_count() const noexcept {
  std::size_t count = 0;
  for (const auto& [request_id, state] : requests_) {
    (void)request_id;
    count += state.lifecycle == RequestLifecycle::kQueued ? 1U : 0U;
  }
  return count;
}

std::size_t RequestScheduler::active_count() const noexcept {
  std::size_t count = 0;
  for (const auto& [request_id, state] : requests_) {
    (void)request_id;
    count += state.lifecycle == RequestLifecycle::kPrefill ||
                     state.lifecycle == RequestLifecycle::kDecode
                 ? 1U
                 : 0U;
  }
  return count;
}

std::uint64_t RequestScheduler::reserved_model_tokens() const noexcept {
  std::uint64_t total = 0;
  for (const auto& [request_id, state] : requests_) {
    (void)request_id;
    if (state.progress.max_model_tokens == 0 ||
        state.progress.max_model_tokens > std::numeric_limits<std::uint64_t>::max() - total) {
      return std::numeric_limits<std::uint64_t>::max();
    }
    total += state.progress.max_model_tokens;
  }
  return total;
}

std::vector<std::string> RequestScheduler::request_ids() const {
  std::vector<std::string> ids;
  ids.reserve(requests_.size());
  for (const auto& [request_id, state] : requests_) {
    (void)state;
    ids.push_back(request_id);
  }
  return ids;
}

std::string RequestScheduler::debug_json() const {
  std::string result{"{"};
  bool first = true;
  append_field(result, first, "options", options_.debug_json());
  append_integer(result, first, "size", size());
  append_integer(result, first, "queued_count", queued_count());
  append_integer(result, first, "active_count", active_count());
  append_integer(result, first, "reserved_model_tokens", reserved_model_tokens());
  std::string queue{"["};
  for (std::size_t index = 0; index < queued_order_.size(); ++index) {
    if (index != 0) {
      queue.push_back(',');
    }
    queue += quote(queued_order_[index]);
  }
  queue.push_back(']');
  append_field(result, first, "queued_order", queue);
  std::string requests{"["};
  bool first_request = true;
  for (const auto& [request_id, state] : requests_) {
    (void)request_id;
    if (!first_request) {
      requests.push_back(',');
    }
    first_request = false;
    requests += state.debug_json();
  }
  requests.push_back(']');
  append_field(result, first, "requests", requests);
  result.push_back('}');
  return result;
}

std::uint64_t RequestScheduler::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

}  // namespace cubulate::runtime
