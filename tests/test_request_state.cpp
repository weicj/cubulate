#include "cubulate/runtime/request_state.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using cubulate::runtime::BatchWorkKind;
using cubulate::runtime::GraphKey;
using cubulate::runtime::KvCacheFormat;
using cubulate::runtime::RequestLifecycle;
using cubulate::runtime::RequestState;
using cubulate::runtime::RequestTransition;

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <typename Function>
void expect_invalid(Function&& function, const char* message) {
  bool rejected = false;
  try {
    function();
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  expect(rejected, message);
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

GraphKey make_graph_key() {
  GraphKey key;
  key.enabled = true;
  key.model_fingerprint = "model";
  key.backend = "cuda";
  key.device_profile = "sm86";
  key.kernel_abi = "test-v1";
  key.quant_profile = "w8a8";
  return key;
}

RequestState make_request() {
  RequestState state;
  state.request_id = "request-1";
  state.sequence_id = 7;
  state.progress.prompt_token_count = 4;
  state.progress.max_model_tokens = 16;
  return state;
}

void test_prefill_decode_progression_builds_execution_plans() {
  auto state = make_request();
  state.validate();
  state.transition(RequestTransition::kBeginPrefill);
  state.schedule_tokens({10, 11}, {0, 1});

  const auto first_prefill = state.to_sequence_batch_plan();
  expect(first_prefill.num_new_tokens == 2, "prefill schedule token count is incorrect");
  expect(first_prefill.computed_token_count == 0,
         "prefill plan should start at zero computed tokens");
  const auto prefill_plan = state.to_execution_batch_plan(
      3, 2, make_kv_format(), {}, cubulate::runtime::ResidencyMode::kDevicePreferred);
  expect(prefill_plan.work_kind == BatchWorkKind::kPrefill,
         "request did not produce a prefill execution plan");
  expect(prefill_plan.total_token_count() == 2, "prefill execution token count is incorrect");

  state.commit_scheduled_tokens();
  state.schedule_tokens({12, 13}, {2, 3});
  state.commit_scheduled_tokens();
  expect(state.progress.prefill_complete(), "prefill did not reach the prompt boundary");
  state.transition(RequestTransition::kBeginDecode);
  state.set_kv_blocks({4, 5}, {5});
  state.schedule_tokens({14}, {4}, 2);

  auto decode_plan = state.to_execution_batch_plan(4, 0, make_kv_format(), make_graph_key());
  expect(decode_plan.work_kind == BatchWorkKind::kDecode,
         "request did not produce a decode execution plan");
  expect(decode_plan.token_budget == 1, "zero token budget was not derived from the schedule");
  expect(decode_plan.graph_key.token_count == 1, "graph token count was not derived");
  expect(decode_plan.graph_key.request_count == 1, "graph request count was not derived");
  expect(decode_plan.graph_key.uniform, "single-request graph should be uniform");

  cubulate::runtime::RequestExecutionOptions dispatch_options;
  dispatch_options.step_id = 4;
  dispatch_options.token_budget = 0;
  dispatch_options.kv_cache_format = make_kv_format();
  dispatch_options.placement.backend = "cuda";
  dispatch_options.placement.device_profile = "sm86";
  dispatch_options.placement.device_index = 0;
  dispatch_options.placement.residency_mode =
      cubulate::runtime::ResidencyMode::kDevicePreferred;
  dispatch_options.selected_kernel_abi = "test-v1";
  dispatch_options.route = "cuda_graph";
  dispatch_options.graph_key = make_graph_key();
  dispatch_options.graph_required = true;
  dispatch_options.allow_eager_fallback = false;
  dispatch_options.allow_rollback = true;
  const auto dispatch_plan = state.to_execution_plan(dispatch_options);
  expect(dispatch_plan.kv.owner_sequence_id == state.sequence_id,
         "direct request dispatch did not preserve sequence ownership");
  expect(dispatch_plan.kv.block_ids == state.kv_block_ids,
         "direct request dispatch did not preserve KV blocks");
  expect(dispatch_plan.graph_required && !dispatch_plan.allow_eager_fallback,
         "direct request dispatch did not preserve graph policy");

  state.commit_scheduled_tokens();
  state.finish("eos");
  const auto finished = state.to_sequence_batch_plan();
  expect(finished.finished && !finished.canceled, "finished request flags are incorrect");
  expect(finished.num_new_tokens == 0, "finished request retained stale scheduled tokens");
}

void test_invalid_transitions_and_schedules_are_rejected() {
  auto state = make_request();
  expect_invalid([&] { state.transition(RequestTransition::kBeginDecode); },
                 "decode began before prefill");

  state.transition(RequestTransition::kBeginPrefill);
  auto incomplete = make_request();
  incomplete.transition(RequestTransition::kBeginPrefill);
  expect_invalid([&] { incomplete.finish(); },
                 "incomplete prefill was allowed to finish");

  expect_invalid([&] { state.schedule_tokens({1, 2}, {1, 2}); },
                 "schedule did not start at computed position");
  expect_invalid([&] { state.schedule_tokens({1, 2, 3, 4, 5}, {0, 1, 2, 3, 4}); },
                 "schedule exceeded prompt boundary");

  state.schedule_tokens({1, 2}, {0, 1});
  state.cancel("client_disconnect");
  expect(state.lifecycle == RequestLifecycle::kCanceled, "cancel transition failed");
  const auto canceled = state.to_sequence_batch_plan();
  expect(canceled.canceled && canceled.num_new_tokens == 0,
         "cancel did not clear the executable schedule");
  expect_invalid([&] { state.transition(RequestTransition::kBeginDecode); },
                 "terminal request accepted a new transition");
}

void test_deterministic_debug_contract() {
  auto state = make_request();
  state.request_id = "quote\"and\nnewline";
  const auto first = state.debug_json();
  expect(first == state.debug_json(), "request debug JSON is not deterministic");
  expect(first.find("quote\\\"and\\nnewline") != std::string::npos,
         "request debug JSON did not escape request id");
  expect(state.hash() != 0, "request state hash should be nonzero");
}

}  // namespace

int main() {
  try {
    test_prefill_decode_progression_builds_execution_plans();
    test_invalid_transitions_and_schedules_are_rejected();
    test_deterministic_debug_contract();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Request state contract test failed: " << error.what() << "\n";
    return 1;
  }
}
