#include "cubulate/runtime/execution_continuation.hpp"

#include <iostream>
#include <stdexcept>

namespace {

using cubulate::runtime::ExecutionContinuationState;
using cubulate::runtime::SequenceBatchPlan;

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

SequenceBatchPlan make_sequence() {
  SequenceBatchPlan sequence;
  sequence.request_id = "request-a";
  sequence.sequence_id = 17;
  sequence.prompt_token_count = 4;
  sequence.computed_token_count = 4;
  sequence.num_new_tokens = 1;
  sequence.max_model_tokens = 32;
  sequence.token_ids = {42};
  sequence.positions = {4};
  sequence.kv_block_ids = {3};
  sequence.validate();
  return sequence;
}

void test_scheduler_frontier() {
  const auto state = ExecutionContinuationState::from_sequence(make_sequence());
  state.validate();
  expect(state.next_token_position == 4, "unexpected continuation token frontier");
  expect(state.kv_visible_length == 4, "unexpected continuation KV frontier");
  expect(state.rollback_token_position == 4, "unexpected rollback checkpoint");
  expect(state.hash() != 0, "continuation hash should be non-zero");
}

void test_identity_and_frontier_fail_closed() {
  auto state = ExecutionContinuationState::from_sequence(make_sequence(), 11, 12, 13, 1,
                                                         true, true);
  state.validate();

  auto stale = state;
  stale.request_id.clear();
  expect_invalid([&] { stale.validate(); }, "empty request id was accepted");

  stale = state;
  stale.kv_visible_length = stale.next_token_position + 1;
  expect_invalid([&] { stale.validate(); }, "KV frontier ahead of token frontier was accepted");

  stale = state;
  stale.initialized = true;
  stale.recurrent_state_epoch = 0;
  stale.recurrent_state_identity = 0;
  expect_invalid([&] { stale.validate(); }, "initialized state without identity was accepted");
}

}  // namespace

int main() {
  try {
    test_scheduler_frontier();
    test_identity_and_frontier_fail_closed();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Execution continuation contract test failed: " << error.what() << '\n';
    return 1;
  }
}
