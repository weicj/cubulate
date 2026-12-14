#include "cubulate/runtime/request_scheduler.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using cubulate::runtime::KvCacheFormat;
using cubulate::runtime::ExecutionBatchResult;
using cubulate::runtime::ExecutionSequenceResult;
using cubulate::runtime::ExecutionSequenceStatus;
using cubulate::runtime::RequestExecutionOptions;
using cubulate::runtime::RequestScheduler;
using cubulate::runtime::RequestState;
using cubulate::runtime::RequestTransition;
using cubulate::runtime::SchedulerAdmissionStatus;
using cubulate::runtime::SchedulerBatchOptions;
using cubulate::runtime::SchedulerBatchExecutionOptions;
using cubulate::runtime::SchedulerBatchWorkPolicy;
using cubulate::runtime::SchedulerOptions;

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

KvCacheFormat make_kv_format() {
  KvCacheFormat format;
  format.key_dtype = "int8";
  format.value_dtype = "int8";
  format.head_dim = 128;
  format.kv_head_count = 8;
  format.key_scale_group_size = 32;
  format.value_scale_group_size = 32;
  return format;
}

RequestState make_request(std::string request_id, std::uint64_t sequence_id) {
  RequestState state;
  state.request_id = std::move(request_id);
  state.sequence_id = sequence_id;
  state.progress.prompt_token_count = 1;
  state.progress.max_model_tokens = 8;
  return state;
}

RequestExecutionOptions make_dispatch_options() {
  RequestExecutionOptions options;
  options.step_id = 11;
  options.token_budget = 1;
  options.kv_cache_format = make_kv_format();
  options.placement.backend = "cuda";
  options.placement.device_profile = "sm86";
  options.placement.device_index = 0;
  options.placement.residency_mode = cubulate::runtime::ResidencyMode::kDevicePreferred;
  options.selected_kernel_abi = "test-v1";
  options.route = "cuda_eager";
  return options;
}

ExecutionBatchResult make_committed_result(
    const cubulate::runtime::ExecutionBatchDispatch& dispatch) {
  ExecutionBatchResult result;
  result.dispatch_id = dispatch.dispatch_id;
  result.dispatch_hash = dispatch.hash();
  result.lease_id = 1;
  for (const auto& sequence : dispatch.batch.sequences) {
    ExecutionSequenceResult row;
    row.request_id = sequence.request_id;
    row.sequence_id = sequence.sequence_id;
    row.status = ExecutionSequenceStatus::kCommitted;
    row.read_token_count = sequence.computed_token_count;
    row.write_token_count = sequence.num_new_tokens;
    row.committed_token_count = sequence.num_new_tokens;
    result.sequences.push_back(std::move(row));
  }
  return result;
}

void test_admission_and_direct_dispatch() {
  SchedulerOptions options;
  options.max_resident_requests = 2;
  options.max_queued_requests = 2;
  options.max_reserved_model_tokens = 16;
  RequestScheduler scheduler(options);

  const auto first = scheduler.admit(make_request("request-a", 7));
  expect(first.status == SchedulerAdmissionStatus::kAdmitted,
         "first request was not admitted");
  expect(first.queue_position == 0, "first request queue position is incorrect");

  const auto duplicate = scheduler.admit(make_request("request-a", 8));
  expect(duplicate.status == SchedulerAdmissionStatus::kDuplicateRequest,
         "duplicate request was admitted");
  const auto second = scheduler.admit(make_request("request-b", 8));
  expect(second.status == SchedulerAdmissionStatus::kAdmitted && second.queue_position == 1,
         "second request did not preserve admission order");
  expect(scheduler.queued_count() == 2, "queued request count is incorrect");
  scheduler.validate();

  scheduler.begin_prefill("request-a");
  expect(scheduler.queued_count() == 1,
         "beginning prefill did not remove the request from the queued order");
  scheduler.schedule_tokens("request-a", {10}, {0});
  scheduler.set_kv_blocks("request-a", {3}, {3});
  auto dispatch_options = make_dispatch_options();
  const auto plan = scheduler.build_execution_plan("request-a", dispatch_options);
  expect(plan.kv.owner_sequence_id == 7, "scheduler did not preserve sequence ownership");
  expect(plan.kv.write_token_count == 1, "scheduler did not derive write token count");
  expect(plan.batch.has_prefill(), "scheduler dispatch did not preserve prefill work kind");
  expect(scheduler.active_count() == 1, "active request count is incorrect");

  scheduler.commit_scheduled_tokens("request-a");
  scheduler.begin_decode("request-a");
  scheduler.schedule_tokens("request-a", {11}, {1});
  scheduler.commit_scheduled_tokens("request-a");
  scheduler.finish("request-a", "eos");
  expect(scheduler.request("request-a").lifecycle == cubulate::runtime::RequestLifecycle::kFinished,
         "scheduler did not finish request");
  scheduler.remove_terminal("request-a");
  expect(!scheduler.contains("request-a"), "terminal request was not removed");
  scheduler.validate();
}

void test_capacity_and_deterministic_state() {
  SchedulerOptions options;
  options.max_resident_requests = 1;
  options.max_queued_requests = 1;
  options.max_reserved_model_tokens = 8;
  RequestScheduler scheduler(options);
  expect(scheduler.admit(make_request("request-a", 1)).accepted(),
         "bounded scheduler rejected first request");
  const auto resident_full = scheduler.admit(make_request("request-b", 2));
  expect(resident_full.status == SchedulerAdmissionStatus::kResidentCapacity,
         "resident capacity was not enforced");
  expect(scheduler.hash() != 0, "scheduler hash should be nonzero");
  expect(scheduler.debug_json() == scheduler.debug_json(),
         "scheduler debug JSON should be deterministic");
  expect(scheduler.request_ids().size() == 1, "scheduler request id snapshot is incorrect");
}

void test_invalid_request_and_unknown_id() {
  RequestScheduler scheduler;
  RequestState invalid;
  invalid.request_id.clear();
  invalid.progress.prompt_token_count = 1;
  const auto invalid_result = scheduler.admit(invalid);
  expect(invalid_result.status == SchedulerAdmissionStatus::kInvalidRequest,
         "invalid request was admitted");

  bool rejected = false;
  try {
    scheduler.begin_decode("missing");
  } catch (const std::out_of_range&) {
    rejected = true;
  }
  expect(rejected, "unknown scheduler request did not fail closed");
}

void test_batch_selection_is_deterministic_and_budgeted() {
  SchedulerOptions options;
  options.max_resident_requests = 4;
  options.max_queued_requests = 4;
  RequestScheduler scheduler(options);

  auto prefill = make_request("prefill", 10);
  prefill.progress.prompt_token_count = 3;
  expect(scheduler.admit(std::move(prefill)).accepted(), "prefill request was not admitted");
  scheduler.begin_prefill("prefill");
  scheduler.schedule_tokens("prefill", {1, 2, 3}, {0, 1, 2});

  auto decode = make_request("decode", 11);
  expect(scheduler.admit(std::move(decode)).accepted(), "decode request was not admitted");
  scheduler.begin_prefill("decode");
  scheduler.schedule_tokens("decode", {4}, {0});
  scheduler.commit_scheduled_tokens("decode");
  scheduler.begin_decode("decode");
  scheduler.schedule_tokens("decode", {5}, {1});

  SchedulerBatchOptions batch_options;
  batch_options.step_id = 9;
  batch_options.token_budget = 4;
  batch_options.kv_cache_format = make_kv_format();
  batch_options.graph_key.enabled = true;
  batch_options.graph_key.model_fingerprint = "batch-model";
  batch_options.graph_key.backend = "cuda";
  batch_options.graph_key.device_profile = "sm86";
  batch_options.graph_key.kernel_abi = "batch-v1";
  batch_options.graph_key.quant_profile = "w8a8";
  batch_options.residency_mode = cubulate::runtime::ResidencyMode::kDevicePreferred;
  const auto batch = scheduler.build_execution_batch_plan(batch_options);
  expect(batch.request_count() == 2, "batch selector did not include both active requests");
  expect(batch.total_token_count() == 4, "batch selector token budget is incorrect");
  expect(batch.work_kind == cubulate::runtime::BatchWorkKind::kMixed,
         "batch selector did not derive mixed work");
  expect(batch.graph_key.request_count == 2 && batch.graph_key.token_count == 4,
         "batch graph key was not derived from selected sequences");
  expect(batch.graph_key.mixed_prefill_decode,
         "batch graph key did not record mixed prefill/decode work");
  expect(scheduler.request("prefill").scheduled_token_ids.size() == 3,
         "batch selection mutated scheduler state");

  SchedulerBatchExecutionOptions dispatch_options;
  dispatch_options.selection = batch_options;
  dispatch_options.placement.backend = "cuda";
  dispatch_options.placement.device_profile = "sm86";
  dispatch_options.placement.device_index = 0;
  dispatch_options.placement.residency_mode =
      cubulate::runtime::ResidencyMode::kDevicePreferred;
  dispatch_options.selected_kernel_abi = "batch-v1";
  dispatch_options.route = "cuda_graph";
  dispatch_options.graph_required = true;
  dispatch_options.allow_eager_fallback = false;
  dispatch_options.dispatch_id = 99;
  const auto dispatch = scheduler.build_execution_batch_dispatch(dispatch_options);
  expect(dispatch.request_count() == 2 && dispatch.kv_ownership.size() == 2,
         "scheduler did not derive per-sequence KV ownership");
  expect(dispatch.batch.sequences[0].request_id == "decode" &&
             dispatch.kv_ownership[0].write_token_count == 1 &&
             dispatch.batch.sequences[1].request_id == "prefill" &&
             dispatch.kv_ownership[1].write_token_count == 3,
         "scheduler derived incorrect per-sequence KV write counts");
  expect(dispatch.graph_required && !dispatch.allow_eager_fallback,
         "scheduler did not preserve batch graph policy");

  auto decode_only = batch_options;
  decode_only.work_policy = SchedulerBatchWorkPolicy::kDecodeOnly;
  decode_only.token_budget = 0;
  decode_only.graph_key.enabled = false;
  const auto decode_batch = scheduler.build_execution_batch_plan(decode_only);
  expect(decode_batch.request_count() == 1 && decode_batch.has_decode(),
         "decode-only batch selection included the wrong requests");
  expect(decode_batch.sequences.front().request_id == "decode",
         "batch selection order is not deterministic");

  auto no_match = decode_only;
  no_match.work_policy = SchedulerBatchWorkPolicy::kPrefillOnly;
  no_match.token_budget = 1;
  bool no_match_rejected = false;
  try {
    (void)scheduler.build_execution_batch_plan(no_match);
  } catch (const std::invalid_argument&) {
    no_match_rejected = true;
  }
  expect(no_match_rejected, "an empty batch selection was accepted");

  auto invalid_policy = decode_only;
  invalid_policy.work_policy = static_cast<SchedulerBatchWorkPolicy>(255);
  bool invalid_policy_rejected = false;
  try {
    (void)scheduler.build_execution_batch_plan(invalid_policy);
  } catch (const std::invalid_argument&) {
    invalid_policy_rejected = true;
  }
  expect(invalid_policy_rejected, "an unknown batch work policy was accepted");
}

void test_batch_commit_is_atomic_and_rejects_stale_receipts() {
  SchedulerOptions options;
  options.max_resident_requests = 2;
  options.max_queued_requests = 2;
  RequestScheduler scheduler(options);
  expect(scheduler.admit(make_request("a", 31)).accepted(),
         "first commit test request was not admitted");
  expect(scheduler.admit(make_request("b", 32)).accepted(),
         "second commit test request was not admitted");
  scheduler.begin_prefill("a");
  scheduler.begin_prefill("b");
  scheduler.schedule_tokens("a", {1}, {0});
  scheduler.schedule_tokens("b", {2}, {0});

  SchedulerBatchExecutionOptions options_for_batch;
  options_for_batch.selection.step_id = 5;
  options_for_batch.selection.token_budget = 2;
  options_for_batch.selection.kv_cache_format = make_kv_format();
  options_for_batch.placement.backend = "cuda";
  options_for_batch.placement.device_profile = "sm86";
  options_for_batch.placement.device_index = 0;
  options_for_batch.selected_kernel_abi = "test-v1";
  auto dispatch = scheduler.build_execution_batch_dispatch(options_for_batch);
  auto result = make_committed_result(dispatch);

  auto partial = result;
  partial.sequences.front().status = ExecutionSequenceStatus::kRetryable;
  partial.sequences.front().committed_token_count = 0;
  partial.sequences.front().diagnostic = "retry";
  bool rejected = false;
  try {
    scheduler.commit_execution_batch(dispatch, partial);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  expect(rejected, "scheduler accepted a partially committed batch");
  expect(scheduler.request("a").progress.computed_token_count == 0 &&
             scheduler.request("b").progress.computed_token_count == 0,
         "partial result changed scheduler token progress");

  scheduler.schedule_tokens("b", {3}, {0});
  rejected = false;
  try {
    scheduler.commit_execution_batch(dispatch, result);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  expect(rejected, "scheduler accepted a stale batch snapshot");
  expect(scheduler.request("a").progress.computed_token_count == 0 &&
             scheduler.request("b").progress.computed_token_count == 0,
         "stale result partially committed scheduler state");

  scheduler.schedule_tokens("b", {2}, {0});
  scheduler.commit_execution_batch(dispatch, result);
  expect(scheduler.request("a").progress.computed_token_count == 1 &&
             scheduler.request("b").progress.computed_token_count == 1,
         "committed result did not advance every sequence");
}

}  // namespace

int main() {
  try {
    test_admission_and_direct_dispatch();
    test_capacity_and_deterministic_state();
    test_invalid_request_and_unknown_id();
    test_batch_selection_is_deterministic_and_budgeted();
    test_batch_commit_is_atomic_and_rejects_stale_receipts();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Request scheduler contract test failed: " << error.what() << '\n';
    return 1;
  }
}
