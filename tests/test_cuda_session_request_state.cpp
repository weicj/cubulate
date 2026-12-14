#include "cubulate/runtime/cuda_session_request_state.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using cubulate::runtime::CudaSessionRequestState;
using cubulate::runtime::CudaSessionSharedBinding;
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

ExecutionContinuationState make_continuation() {
  SequenceBatchPlan sequence;
  sequence.request_id = "request-cuda";
  sequence.sequence_id = 42;
  sequence.prompt_token_count = 4;
  sequence.computed_token_count = 4;
  sequence.num_new_tokens = 1;
  sequence.max_model_tokens = 32;
  sequence.token_ids = {17};
  sequence.positions = {4};
  sequence.kv_block_ids = {3};
  sequence.validate();
  return ExecutionContinuationState::from_sequence(sequence, 11, 12, 13, 7, true, true);
}

void test_hydration_and_commit() {
  CudaSessionRequestState state;
  state.hydrate(make_continuation(), 101, 13, 11, 12, true);
  expect(state.kv_bound && state.recurrent_bound, "native request resources were not bound");
  expect(state.snapshot().next_token_position == 4, "hydrated frontier is incorrect");
  expect(state.hash() != 0, "request state hash should be non-zero");
  expect(state.debug_json().find("native_kv_identity") != std::string::npos,
         "request state debug JSON omitted native identities");

  auto next = state.snapshot();
  ++next.next_token_position;
  ++next.kv_visible_length;
  next.rollback_token_position = 4;
  next.rollback_kv_visible_length = 4;
  ++next.recurrent_state_epoch;
  state.commit(next);
  expect(state.snapshot().next_token_position == 5, "committed frontier was not published");
}

void test_binding_mismatch_is_rejected() {
  CudaSessionRequestState state;
  state.hydrate(make_continuation(), 101, 13, 11, 12, true);

  auto mismatched = state.snapshot();
  mismatched.recurrent_state_identity = 99;
  expect_invalid([&] { state.commit(mismatched); },
                 "commit accepted a changed recurrent identity");

  auto invalid = state;
  invalid.native_kv_identity = 0;
  expect_invalid([&] { invalid.validate(); }, "unbound KV identity was accepted");
}

void test_shared_binding_identity() {
  CudaSessionSharedBinding binding;
  binding.model_path = "fixture.gguf";
  binding.device_index = 1;
  binding.execution_contract_hash = 7;
  binding.execution_route_hash = 11;
  binding.validate();
  expect(binding.hash() != 0, "shared binding hash should be non-zero");
  expect(binding.debug_json().find("fixture.gguf") != std::string::npos,
         "shared binding debug JSON omitted model path");

  auto invalid = binding;
  invalid.execution_route_hash = 0;
  expect_invalid([&] { invalid.validate(); },
                 "shared binding accepted a zero route identity");
  invalid = binding;
  invalid.device_index = -1;
  expect_invalid([&] { invalid.validate(); },
                 "shared binding accepted a negative device index");
}

}  // namespace

int main() {
  try {
    test_hydration_and_commit();
    test_binding_mismatch_is_rejected();
    test_shared_binding_identity();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA session request state contract test failed: " << error.what() << '\n';
    return 1;
  }
}
