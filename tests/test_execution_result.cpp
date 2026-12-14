#include "cubulate/runtime/execution_result.hpp"

#include <iostream>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace {

using cubulate::runtime::BatchWorkKind;
using cubulate::runtime::ExecutionBatchDispatch;
using cubulate::runtime::ExecutionBatchPlan;
using cubulate::runtime::ExecutionBatchResult;
using cubulate::runtime::ExecutionPlacement;
using cubulate::runtime::ExecutionSequenceResult;
using cubulate::runtime::ExecutionSequenceStatus;
using cubulate::runtime::KvCacheFormat;
using cubulate::runtime::KvOwnership;
using cubulate::runtime::ResidencyMode;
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

ExecutionBatchDispatch make_dispatch() {
  ExecutionBatchPlan batch;
  batch.step_id = 3;
  batch.token_budget = 3;
  batch.work_kind = BatchWorkKind::kDecode;
  batch.kv_cache_format.key_dtype = "int8";
  batch.kv_cache_format.value_dtype = "int8";
  batch.kv_cache_format.head_dim = 64;
  batch.kv_cache_format.kv_head_count = 4;
  batch.kv_cache_format.key_scale_group_size = 32;
  batch.kv_cache_format.value_scale_group_size = 32;

  for (const auto& [request_id, sequence_id, block_id] :
       {std::tuple{"a", std::uint64_t{7}, std::uint64_t{1}},
        std::tuple{"b", std::uint64_t{8}, std::uint64_t{2}}}) {
    SequenceBatchPlan sequence;
    sequence.request_id = request_id;
    sequence.sequence_id = sequence_id;
    sequence.prompt_token_count = 1;
    sequence.computed_token_count = 1;
    sequence.num_new_tokens = 1;
    sequence.max_model_tokens = 8;
    sequence.token_ids = {10};
    sequence.positions = {1};
    sequence.kv_block_ids = {block_id};
    batch.sequences.push_back(std::move(sequence));
  }
  batch.graph_key.enabled = false;

  ExecutionPlacement placement;
  placement.backend = "host";
  placement.device_profile = "reference";
  placement.device_index = -1;
  placement.residency_mode = ResidencyMode::kHostPreferred;

  KvOwnership first;
  first.owner_sequence_id = 7;
  first.block_ids = {1};
  first.read_token_count = 1;
  first.write_token_count = 1;
  KvOwnership second = first;
  second.owner_sequence_id = 8;
  second.block_ids = {2};
  return ExecutionBatchDispatch::from_batch(
      std::move(batch), std::move(placement), {std::move(first), std::move(second)},
      "reference-v1", "host_eager", false, true, false, 33);
}

ExecutionBatchResult make_result(const ExecutionBatchDispatch& dispatch) {
  ExecutionBatchResult result;
  result.dispatch_id = dispatch.dispatch_id;
  result.dispatch_hash = dispatch.hash();
  result.lease_id = 91;
  for (const auto& sequence : dispatch.batch.sequences) {
    ExecutionSequenceResult sequence_result;
    sequence_result.request_id = sequence.request_id;
    sequence_result.sequence_id = sequence.sequence_id;
    sequence_result.status = ExecutionSequenceStatus::kCommitted;
    sequence_result.read_token_count = sequence.computed_token_count;
    sequence_result.write_token_count = sequence.num_new_tokens;
    sequence_result.committed_token_count = sequence.num_new_tokens;
    result.sequences.push_back(std::move(sequence_result));
  }
  return result;
}

void test_valid_result_and_identity() {
  const auto dispatch = make_dispatch();
  auto result = make_result(dispatch);
  result.validate(dispatch);
  expect(result.all_committed(), "committed result was not recognized");
  expect(result.hash() != 0, "result hash should be non-zero");
  expect(result.debug_json() == result.debug_json(), "result JSON should be deterministic");
  result.sequences.front().generated_token_ids = {17};
  result.validate(dispatch);
  expect(result.debug_json().find("\"generated_token_ids\":[17]") != std::string::npos,
         "result omitted generated token ids");
}

void test_retryable_sequence_does_not_publish_tokens() {
  const auto dispatch = make_dispatch();
  auto result = make_result(dispatch);
  result.sequences.front().status = ExecutionSequenceStatus::kRetryable;
  result.sequences.front().committed_token_count = 0;
  result.sequences.front().diagnostic = "workspace retry";
  result.validate(dispatch);
  expect(!result.all_committed(), "partial retryable result was marked committed");
}

void test_fail_closed_identity_and_shape() {
  const auto dispatch = make_dispatch();
  auto result = make_result(dispatch);
  result.dispatch_hash ^= 1U;
  expect_invalid([&] { result.validate(dispatch); },
                 "result accepted a stale dispatch hash");

  result = make_result(dispatch);
  result.sequences.front().request_id = "missing";
  expect_invalid([&] { result.validate(dispatch); },
                 "result accepted an unknown request id");

  result = make_result(dispatch);
  std::swap(result.sequences.front(), result.sequences.back());
  expect_invalid([&] { result.validate(dispatch); },
                 "result accepted sequences in a different order");

  result = make_result(dispatch);
  result.sequences.front().write_token_count = 0;
  expect_invalid([&] { result.validate(dispatch); },
                 "result accepted a write-token mismatch");

  result = make_result(dispatch);
  result.sequences.front().status = ExecutionSequenceStatus::kFailed;
  result.sequences.front().committed_token_count = 0;
  result.sequences.front().diagnostic.clear();
  expect_invalid([&] { result.validate(dispatch); },
                 "failed result without diagnostic was accepted");

  result = make_result(dispatch);
  result.sequences.push_back(result.sequences.front());
  expect_invalid([&] { result.validate(dispatch); },
                 "result with a wrong sequence count was accepted");

  result = make_result(dispatch);
  result.sequences.front().generated_token_ids = {17, 18};
  expect_invalid([&] { result.validate(dispatch); },
                 "result accepted a generated token count mismatch");

  result = make_result(dispatch);
  result.sequences.front().generated_token_ids = {-1};
  expect_invalid([&] { result.validate(dispatch); },
                 "result accepted a negative generated token id");

  result = make_result(dispatch);
  result.sequences.front().status = ExecutionSequenceStatus::kRetryable;
  result.sequences.front().committed_token_count = 0;
  result.sequences.front().generated_token_ids = {17};
  result.sequences.front().diagnostic = "retry";
  expect_invalid([&] { result.validate(dispatch); },
                 "retryable result published a generated token");
}

}  // namespace

int main() {
  try {
    test_valid_result_and_identity();
    test_retryable_sequence_does_not_publish_tokens();
    test_fail_closed_identity_and_shape();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Execution result contract test failed: " << error.what() << '\n';
    return 1;
  }
}
