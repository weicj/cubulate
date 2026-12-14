#include "cubulate/runtime/execution_dispatch.hpp"
#include "cubulate/runtime/request_state.hpp"

#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using cubulate::runtime::BatchWorkKind;
using cubulate::runtime::ExecutionBatchPlan;
using cubulate::runtime::ExecutionBatchDispatch;
using cubulate::runtime::ExecutionPlan;
using cubulate::runtime::ExecutionPlanIdentity;
using cubulate::runtime::ExecutionPlacement;
using cubulate::runtime::GraphKey;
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

ExecutionBatchPlan make_batch() {
  ExecutionBatchPlan batch;
  batch.step_id = 9;
  batch.token_budget = 2;
  batch.work_kind = BatchWorkKind::kDecode;
  SequenceBatchPlan sequence;
  sequence.request_id = "request-1";
  sequence.sequence_id = 42;
  sequence.prompt_token_count = 4;
  sequence.computed_token_count = 4;
  sequence.num_new_tokens = 2;
  sequence.max_model_tokens = 16;
  sequence.token_ids = {10, 11};
  sequence.positions = {4, 5};
  sequence.kv_block_ids = {7, 8};
  sequence.newly_allocated_kv_block_ids = {8};
  batch.sequences.push_back(std::move(sequence));
  batch.kv_cache_format = make_kv_format();
  batch.residency_mode = ResidencyMode::kDevicePreferred;
  batch.validate();
  return batch;
}

ExecutionPlacement make_placement() {
  ExecutionPlacement placement;
  placement.backend = "cuda";
  placement.device_profile = "sm86";
  placement.device_index = 0;
  placement.residency_mode = ResidencyMode::kDevicePreferred;
  placement.workspace_bytes = 4096;
  placement.staging_bytes = 1024;
  return placement;
}

KvOwnership make_ownership() {
  KvOwnership ownership;
  ownership.mode = KvOwnership::Mode::kExclusive;
  ownership.owner_sequence_id = 42;
  ownership.block_ids = {7, 8};
  ownership.newly_allocated_block_ids = {8};
  ownership.read_token_count = 4;
  ownership.write_token_count = 2;
  ownership.allow_rollback = true;
  return ownership;
}

ExecutionBatchPlan make_multi_request_batch() {
  auto batch = make_batch();
  auto second = batch.sequences.front();
  second.request_id = "request-2";
  second.sequence_id = 43;
  second.token_ids = {12, 13};
  second.positions = {4, 5};
  second.kv_block_ids = {9, 10};
  second.newly_allocated_kv_block_ids = {10};
  batch.sequences.push_back(std::move(second));
  batch.token_budget = 4;
  batch.graph_key.enabled = false;
  batch.validate();
  return batch;
}

KvOwnership make_second_ownership() {
  KvOwnership ownership;
  ownership.mode = KvOwnership::Mode::kExclusive;
  ownership.owner_sequence_id = 43;
  ownership.block_ids = {9, 10};
  ownership.newly_allocated_block_ids = {10};
  ownership.read_token_count = 4;
  ownership.write_token_count = 2;
  ownership.allow_rollback = true;
  return ownership;
}

void test_valid_dispatch_and_stable_identity() {
  auto plan = ExecutionPlan::from_batch(make_batch(), make_placement(), make_ownership(),
                                        "cuda-int8-v1", "cuda_eager", false, true, false, 17);
  expect(plan.total_token_count() == 2, "dispatch token count is incorrect");
  expect(plan.hash() != 0, "dispatch hash should be nonzero");
  expect(plan.debug_json() == plan.debug_json(), "dispatch JSON must be deterministic");
  expect(plan.debug_json().find("cuda-int8-v1") != std::string::npos,
         "dispatch JSON omitted selected ABI");
}

void test_request_state_can_be_wrapped() {
  cubulate::runtime::RequestState state;
  state.request_id = "request-2";
  state.sequence_id = 3;
  state.progress.prompt_token_count = 0;
  state.transition(cubulate::runtime::RequestTransition::kBeginDecode);
  state.schedule_tokens({99}, {0});
  auto batch = state.to_execution_batch_plan(1, 1, make_kv_format());
  auto placement = make_placement();
  placement.backend = "cpu";
  placement.device_profile = "host";
  placement.device_index = -1;
  placement.residency_mode = ResidencyMode::kDevicePreferred;
  auto ownership = KvOwnership{};
  ownership.owner_sequence_id = 3;
  ownership.write_token_count = 1;
  const auto plan = ExecutionPlan::from_batch(std::move(batch), std::move(placement),
                                               std::move(ownership), "host-reference-v1",
                                               "host_eager", false, true, false, 18);
  expect(plan.kv.owner_sequence_id == 3, "request state sequence was not preserved");
}

void test_cross_boundary_validation() {
  auto batch = make_batch();
  auto placement = make_placement();
  auto ownership = make_ownership();
  ownership.owner_sequence_id = 99;
  expect_invalid(
      [&] { (void)ExecutionPlan::from_batch(batch, placement, ownership, "cuda-int8-v1", "eager",
                                            false, true, false, 1); },
      "mismatched KV owner was accepted");

  ownership = make_ownership();
  ownership.write_token_count = 1;
  expect_invalid(
      [&] { (void)ExecutionPlan::from_batch(batch, placement, ownership, "cuda-int8-v1", "eager",
                                            false, true, false, 1); },
      "mismatched KV write count was accepted");

  ownership = make_ownership();
  expect_invalid(
      [&] { (void)ExecutionPlan::from_batch(batch, placement, ownership, "", "eager", false, true,
                                            false, 1); },
      "empty selected ABI was accepted");

  ownership = make_ownership();
  expect_invalid(
      [&] { (void)ExecutionPlan::from_batch(batch, placement, ownership, "cuda-int8-v1", "eager",
                                            true, true, false, 1); },
      "required graph with eager fallback was accepted");

  ownership = make_ownership();
  expect_invalid(
      [&] { (void)ExecutionPlan::from_batch(batch, placement, ownership, "cuda-int8-v1", "eager",
                                            true, false, false, 1); },
      "required graph without an enabled graph key was accepted");

  ownership = make_ownership();
  auto graph_batch = batch;
  graph_batch.graph_key.enabled = true;
  graph_batch.graph_key.backend = "cuda";
  graph_batch.graph_key.device_profile = "sm86";
  graph_batch.graph_key.kernel_abi = "cuda-int8-v1";
  graph_batch.graph_key.token_count = 2;
  graph_batch.graph_key.request_count = 1;
  graph_batch.graph_key.uniform = true;
  graph_batch.graph_key.mixed_prefill_decode = false;
  const auto graph_plan = ExecutionPlan::from_batch(
      std::move(graph_batch), make_placement(), ownership, "cuda-int8-v1", "cuda_graph", true,
      false, false, 2);
  expect(graph_plan.graph_required, "required graph flag was not preserved");
}

void test_multi_request_dispatch_contract() {
  const auto identity = ExecutionPlanIdentity::from_compiled_plan(
      11, 22, 33, "w8a8:int8-kv-v1", make_placement(), "cuda-int8-v1", "cuda_eager");
  const auto dispatch = ExecutionBatchDispatch::from_batch(
      make_multi_request_batch(), make_placement(), {make_ownership(), make_second_ownership()},
      "cuda-int8-v1", "cuda_eager", false, true, false, 23, identity);
  expect(dispatch.request_count() == 2, "batch dispatch request count is incorrect");
  expect(dispatch.total_token_count() == 4, "batch dispatch token count is incorrect");
  expect(dispatch.hash() != 0, "batch dispatch hash should be nonzero");
  expect(dispatch.continuations.size() == 2,
         "batch dispatch did not materialize per-sequence continuations");
  expect(dispatch.plan_identity.bound() && dispatch.plan_identity.hash() != 0,
         "batch dispatch did not preserve compiled plan identity");
  expect(dispatch.debug_json().find("request-2") != std::string::npos,
         "batch dispatch JSON omitted the second request");

  auto stale_identity = dispatch;
  stale_identity.plan_identity.device_profile = "sm90";
  expect_invalid([&] { stale_identity.validate(); },
                 "batch dispatch accepted a plan identity for another device");

  auto ownership = std::vector<KvOwnership>{make_ownership()};
  expect_invalid(
      [&] { (void)ExecutionBatchDispatch::from_batch(
                make_multi_request_batch(), make_placement(), ownership, "cuda-int8-v1", "eager",
                false, true, false, 24); },
      "batch dispatch accepted an incomplete KV ownership vector");

  auto bad_second = make_second_ownership();
  bad_second.write_token_count = 1;
  expect_invalid(
      [&] { (void)ExecutionBatchDispatch::from_batch(
                make_multi_request_batch(), make_placement(),
                {make_ownership(), bad_second}, "cuda-int8-v1", "eager", false, true, false,
                25); },
      "batch dispatch accepted a per-sequence KV write mismatch");

  auto valid = ExecutionBatchDispatch::from_batch(
      make_multi_request_batch(), make_placement(), {make_ownership(), make_second_ownership()},
      "cuda-int8-v1", "cuda_eager", false, true, false, 26);
  valid.continuations.front().request_id = "wrong-request";
  expect_invalid([&] { valid.validate(); },
                 "batch dispatch accepted a continuation for another request");

  valid = ExecutionBatchDispatch::from_batch(
      make_multi_request_batch(), make_placement(), {make_ownership(), make_second_ownership()},
      "cuda-int8-v1", "cuda_eager", false, true, false, 27);
  valid.continuations.front().workspace_identity ^= 1U;
  expect_invalid([&] { valid.validate(); },
                 "batch dispatch accepted a stale workspace identity");

  auto duplicate = make_multi_request_batch();
  duplicate.sequences[1].request_id = duplicate.sequences[0].request_id;
  expect_invalid([&] { duplicate.validate(); }, "duplicate batch request ids were accepted");
}

}  // namespace

int main() {
  try {
    test_valid_dispatch_and_stable_identity();
    test_request_state_can_be_wrapped();
    test_cross_boundary_validation();
    test_multi_request_dispatch_contract();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Execution dispatch contract test failed: " << error.what() << "\n";
    return 1;
  }
}
