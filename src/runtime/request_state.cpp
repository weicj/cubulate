#include "cubulate/runtime/request_state.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace cubulate::runtime {
namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::invalid_argument("invalid request state: " + message);
  }
}

bool valid_lifecycle(RequestLifecycle value) noexcept {
  return value == RequestLifecycle::kQueued || value == RequestLifecycle::kPrefill ||
         value == RequestLifecycle::kDecode || value == RequestLifecycle::kFinished ||
         value == RequestLifecycle::kCanceled || value == RequestLifecycle::kFailed;
}

bool terminal(RequestLifecycle value) noexcept {
  return value == RequestLifecycle::kFinished || value == RequestLifecycle::kCanceled ||
         value == RequestLifecycle::kFailed;
}

bool active(RequestLifecycle value) noexcept {
  return value == RequestLifecycle::kPrefill || value == RequestLifecycle::kDecode;
}

std::string quote(std::string_view value) {
  std::string result;
  result.reserve(value.size() + 2);
  result.push_back('"');
  for (const auto character : value) {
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
        if (static_cast<unsigned char>(character) < 0x20U) {
          constexpr char kHex[] = "0123456789abcdef";
          result += "\\u00";
          result.push_back(kHex[(static_cast<unsigned char>(character) >> 4U) & 0x0fU]);
          result.push_back(kHex[static_cast<unsigned char>(character) & 0x0fU]);
        } else {
          result.push_back(character);
        }
        break;
    }
  }
  result.push_back('"');
  return result;
}

std::string integer_array(const std::vector<std::int64_t>& values) {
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

std::string unsigned_integer_array(const std::vector<std::uint64_t>& values) {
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

}  // namespace

const char* request_lifecycle_name(RequestLifecycle value) noexcept {
  switch (value) {
    case RequestLifecycle::kQueued:
      return "queued";
    case RequestLifecycle::kPrefill:
      return "prefill";
    case RequestLifecycle::kDecode:
      return "decode";
    case RequestLifecycle::kFinished:
      return "finished";
    case RequestLifecycle::kCanceled:
      return "canceled";
    case RequestLifecycle::kFailed:
      return "failed";
  }
  return "unknown";
}

const char* request_transition_name(RequestTransition value) noexcept {
  switch (value) {
    case RequestTransition::kBeginPrefill:
      return "begin_prefill";
    case RequestTransition::kBeginDecode:
      return "begin_decode";
    case RequestTransition::kFinish:
      return "finish";
    case RequestTransition::kCancel:
      return "cancel";
    case RequestTransition::kFail:
      return "fail";
  }
  return "unknown";
}

void TokenProgress::validate() const {
  require(schema_version == kCurrentSchemaVersion,
          "TokenProgress schema version is unsupported");
  if (max_model_tokens != 0) {
    require(prompt_token_count <= max_model_tokens,
            "prompt token count exceeds max_model_tokens");
    require(computed_token_count <= max_model_tokens,
            "computed token count exceeds max_model_tokens");
  }
}

bool TokenProgress::prefill_complete() const noexcept {
  return computed_token_count >= prompt_token_count;
}

std::uint64_t TokenProgress::generated_token_count() const noexcept {
  return computed_token_count > prompt_token_count ? computed_token_count - prompt_token_count : 0;
}

std::uint64_t TokenProgress::remaining_capacity() const noexcept {
  if (max_model_tokens == 0 || computed_token_count >= max_model_tokens) {
    return max_model_tokens == 0 ? std::numeric_limits<std::uint64_t>::max() : 0;
  }
  return max_model_tokens - computed_token_count;
}

std::string to_debug_json(const TokenProgress& value) {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "schema_version", value.schema_version);
  append_integer(result, first, "prompt_token_count", value.prompt_token_count);
  append_integer(result, first, "computed_token_count", value.computed_token_count);
  append_integer(result, first, "max_model_tokens", value.max_model_tokens);
  result.push_back('}');
  return result;
}

std::uint64_t TokenProgress::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string TokenProgress::debug_json() const { return to_debug_json(*this); }

void RequestState::validate() const {
  require(schema_version == kCurrentSchemaVersion,
          "RequestState schema version is unsupported");
  require(!request_id.empty(), "request_id must not be empty");
  require(valid_lifecycle(lifecycle), "request lifecycle is unsupported");
  progress.validate();

  require(scheduled_token_ids.size() == scheduled_positions.size(),
          "scheduled token and position sizes must match");
  if (!scheduled_positions.empty()) {
    require(active(lifecycle), "only active requests may have scheduled tokens");
    require(scheduled_positions.front() == progress.computed_token_count,
            "scheduled positions must start at computed_token_count");
    for (std::size_t index = 1; index < scheduled_positions.size(); ++index) {
      require(scheduled_positions[index] > scheduled_positions[index - 1],
              "scheduled positions must be strictly increasing");
    }
    require(static_cast<std::uint64_t>(scheduled_positions.size()) <=
                progress.remaining_capacity(),
            "scheduled tokens exceed max_model_tokens");
    if (lifecycle == RequestLifecycle::kPrefill) {
      require(progress.computed_token_count <= progress.prompt_token_count,
              "prefill progress has crossed the prompt boundary");
      require(static_cast<std::uint64_t>(scheduled_positions.size()) <=
                  progress.prompt_token_count - progress.computed_token_count,
              "prefill schedule crosses the prompt boundary");
      require(draft_slots == 0, "prefill requests cannot schedule draft slots");
    } else {
      require(progress.prefill_complete(), "decode request is ahead of prefill progress");
    }
  } else {
    require(draft_slots == 0, "draft slots require scheduled decode tokens");
  }

  if (lifecycle == RequestLifecycle::kQueued) {
    require(progress.computed_token_count == 0,
            "queued requests cannot have computed tokens");
  }
  if (terminal(lifecycle)) {
    require(terminal_reason.size() != 0, "terminal requests require a terminal reason");
    require(scheduled_token_ids.empty(), "terminal requests cannot have scheduled tokens");
  } else {
    require(terminal_reason.empty(), "non-terminal requests cannot have a terminal reason");
  }
}

bool RequestState::can_transition(RequestTransition transition_value) const noexcept {
  switch (transition_value) {
    case RequestTransition::kBeginPrefill:
      return lifecycle == RequestLifecycle::kQueued && progress.prompt_token_count != 0;
    case RequestTransition::kBeginDecode:
      return (lifecycle == RequestLifecycle::kQueued && progress.prompt_token_count == 0) ||
             (lifecycle == RequestLifecycle::kPrefill && progress.prefill_complete() &&
              scheduled_token_ids.empty());
    case RequestTransition::kFinish:
      return (lifecycle == RequestLifecycle::kDecode ||
              (lifecycle == RequestLifecycle::kPrefill && progress.prefill_complete())) &&
             scheduled_token_ids.empty();
    case RequestTransition::kCancel:
    case RequestTransition::kFail:
      return lifecycle == RequestLifecycle::kQueued || active(lifecycle);
  }
  return false;
}

void RequestState::transition(RequestTransition transition_value) {
  validate();
  require(can_transition(transition_value),
          std::string("transition is not allowed: ") + request_transition_name(transition_value));
  switch (transition_value) {
    case RequestTransition::kBeginPrefill:
      lifecycle = RequestLifecycle::kPrefill;
      break;
    case RequestTransition::kBeginDecode:
      lifecycle = RequestLifecycle::kDecode;
      break;
    case RequestTransition::kFinish:
      finish();
      break;
    case RequestTransition::kCancel:
      cancel();
      break;
    case RequestTransition::kFail:
      fail();
      break;
  }
}

void RequestState::finish(std::string reason) {
  validate();
  require(can_transition(RequestTransition::kFinish), "finish transition is not allowed");
  require(!reason.empty(), "finish reason must not be empty");
  lifecycle = RequestLifecycle::kFinished;
  terminal_reason = std::move(reason);
  validate();
}

void RequestState::cancel(std::string reason) {
  validate();
  require(can_transition(RequestTransition::kCancel), "cancel transition is not allowed");
  require(!reason.empty(), "cancel reason must not be empty");
  lifecycle = RequestLifecycle::kCanceled;
  terminal_reason = std::move(reason);
  scheduled_token_ids.clear();
  scheduled_positions.clear();
  draft_slots = 0;
  validate();
}

void RequestState::fail(std::string reason) {
  validate();
  require(can_transition(RequestTransition::kFail), "fail transition is not allowed");
  require(!reason.empty(), "failure reason must not be empty");
  lifecycle = RequestLifecycle::kFailed;
  terminal_reason = std::move(reason);
  scheduled_token_ids.clear();
  scheduled_positions.clear();
  draft_slots = 0;
  validate();
}

void RequestState::schedule_tokens(std::vector<std::int64_t> token_ids,
                                   std::vector<std::uint64_t> positions,
                                   std::uint32_t scheduled_draft_slots) {
  require(active(lifecycle), "only active requests may schedule tokens");
  require(!token_ids.empty(), "scheduled token list must not be empty");
  require(token_ids.size() == positions.size(), "scheduled token and position sizes must match");

  auto candidate = *this;
  candidate.scheduled_token_ids = std::move(token_ids);
  candidate.scheduled_positions = std::move(positions);
  candidate.draft_slots = scheduled_draft_slots;
  candidate.validate();
  scheduled_token_ids = std::move(candidate.scheduled_token_ids);
  scheduled_positions = std::move(candidate.scheduled_positions);
  draft_slots = candidate.draft_slots;
}

void RequestState::set_kv_blocks(std::vector<std::uint64_t> block_ids,
                                 std::vector<std::uint64_t> newly_allocated_block_ids) {
  require(!terminal(lifecycle), "terminal requests cannot change KV blocks");
  kv_block_ids = std::move(block_ids);
  newly_allocated_kv_block_ids = std::move(newly_allocated_block_ids);
  validate();
}

void RequestState::commit_scheduled_tokens() {
  validate();
  require(!scheduled_token_ids.empty(), "there are no scheduled tokens to commit");
  const auto count = static_cast<std::uint64_t>(scheduled_token_ids.size());
  require(count <= progress.remaining_capacity(), "committed tokens exceed max_model_tokens");
  require(count <= std::numeric_limits<std::uint64_t>::max() - progress.computed_token_count,
          "committed tokens overflow computed_token_count");
  progress.computed_token_count += count;
  scheduled_token_ids.clear();
  scheduled_positions.clear();
  newly_allocated_kv_block_ids.clear();
  draft_slots = 0;
  validate();
}

void RequestState::rollback_scheduled_kv_blocks(const std::vector<std::uint64_t>& block_ids) {
  validate();
  auto rolled_back = [&block_ids](std::uint64_t block_id) {
    return std::find(block_ids.begin(), block_ids.end(), block_id) != block_ids.end();
  };
  kv_block_ids.erase(std::remove_if(kv_block_ids.begin(), kv_block_ids.end(), rolled_back),
                     kv_block_ids.end());
  newly_allocated_kv_block_ids.erase(
      std::remove_if(newly_allocated_kv_block_ids.begin(),
                     newly_allocated_kv_block_ids.end(), rolled_back),
      newly_allocated_kv_block_ids.end());
  validate();
}

SequenceBatchPlan RequestState::to_sequence_batch_plan() const {
  validate();
  require(lifecycle != RequestLifecycle::kFailed,
          "failed requests cannot be represented by SequenceBatchPlan");
  require(terminal(lifecycle) || !scheduled_token_ids.empty(),
          "active request has no scheduled tokens");

  SequenceBatchPlan sequence;
  sequence.request_id = request_id;
  sequence.sequence_id = sequence_id;
  sequence.prompt_token_count = progress.prompt_token_count;
  sequence.computed_token_count = progress.computed_token_count;
  sequence.num_new_tokens = scheduled_token_ids.size();
  sequence.max_model_tokens = progress.max_model_tokens;
  sequence.token_ids = scheduled_token_ids;
  sequence.positions = scheduled_positions;
  sequence.kv_block_ids = kv_block_ids;
  sequence.newly_allocated_kv_block_ids = newly_allocated_kv_block_ids;
  sequence.draft_slots = draft_slots;
  sequence.canceled = lifecycle == RequestLifecycle::kCanceled;
  sequence.finished = lifecycle == RequestLifecycle::kFinished;
  sequence.validate();
  return sequence;
}

ExecutionBatchPlan RequestState::to_execution_batch_plan(
    std::uint64_t step_id, std::uint64_t token_budget, KvCacheFormat kv_cache_format,
    GraphKey graph_key, ResidencyMode residency_mode, bool allow_overlap, bool retry) const {
  auto sequence = to_sequence_batch_plan();
  require(sequence.num_new_tokens != 0, "terminal request cannot form an executable batch");

  ExecutionBatchPlan plan;
  plan.step_id = step_id;
  plan.token_budget = token_budget == 0 ? sequence.num_new_tokens : token_budget;
  plan.work_kind = lifecycle == RequestLifecycle::kPrefill ? BatchWorkKind::kPrefill
                                                            : BatchWorkKind::kDecode;
  plan.sequences.push_back(std::move(sequence));
  plan.kv_cache_format = std::move(kv_cache_format);
  plan.graph_key = std::move(graph_key);
  if (plan.graph_key.enabled) {
    plan.graph_key.token_count = plan.total_token_count();
    plan.graph_key.request_count = 1;
    plan.graph_key.uniform = true;
    plan.graph_key.mixed_prefill_decode = false;
  }
  plan.residency_mode = residency_mode;
  plan.allow_overlap = allow_overlap;
  plan.retry = retry;
  plan.validate();
  return plan;
}

ExecutionPlan RequestState::to_execution_plan(const RequestExecutionOptions& options) const {
  options.placement.validate();
  auto batch = to_execution_batch_plan(
      options.step_id, options.token_budget, options.kv_cache_format, options.graph_key,
      options.placement.residency_mode, options.allow_overlap, options.retry);
  require(!batch.sequences.empty(), "execution plan requires one scheduled sequence");
  const auto& sequence = batch.sequences.front();

  KvOwnership ownership;
  ownership.mode = options.kv_ownership_mode;
  ownership.owner_sequence_id = sequence.sequence_id;
  ownership.block_ids = sequence.kv_block_ids;
  ownership.newly_allocated_block_ids = sequence.newly_allocated_kv_block_ids;
  ownership.read_token_count = sequence.computed_token_count;
  ownership.write_token_count = batch.total_token_count();
  ownership.allow_rollback = options.allow_rollback;
  ownership.prefix_cache = options.prefix_cache;

  return ExecutionPlan::from_batch(
      std::move(batch), options.placement, std::move(ownership), options.selected_kernel_abi,
      options.route, options.graph_required, options.allow_eager_fallback, options.retry,
      options.plan_id);
}

std::string to_debug_json(const RequestState& value) {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "schema_version", value.schema_version);
  append_string(result, first, "request_id", value.request_id);
  append_integer(result, first, "sequence_id", value.sequence_id);
  append_string(result, first, "lifecycle", request_lifecycle_name(value.lifecycle));
  append_field(result, first, "progress", to_debug_json(value.progress));
  append_field(result, first, "scheduled_token_ids", integer_array(value.scheduled_token_ids));
  append_field(result, first, "scheduled_positions",
               unsigned_integer_array(value.scheduled_positions));
  append_field(result, first, "kv_block_ids", unsigned_integer_array(value.kv_block_ids));
  append_field(result, first, "newly_allocated_kv_block_ids",
               unsigned_integer_array(value.newly_allocated_kv_block_ids));
  append_integer(result, first, "draft_slots", value.draft_slots);
  append_string(result, first, "terminal_reason", value.terminal_reason);
  result.push_back('}');
  return result;
}

std::uint64_t RequestState::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string RequestState::debug_json() const { return to_debug_json(*this); }

}  // namespace cubulate::runtime
