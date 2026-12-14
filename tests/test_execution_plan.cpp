#include "cubulate/runtime/execution_plan.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using cubulate::runtime::BatchWorkKind;
using cubulate::runtime::ExecutionBatchPlan;
using cubulate::runtime::GraphKey;
using cubulate::runtime::KvCacheFormat;
using cubulate::runtime::PlacementCostModel;
using cubulate::runtime::QualityBudget;
using cubulate::runtime::ResidencyMode;
using cubulate::runtime::ResidencyPolicy;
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
  format.value_dtype = "f16";
  format.page_size = 16;
  format.head_dim = 128;
  format.kv_head_count = 8;
  format.key_scale_group_size = 32;
  return format;
}

SequenceBatchPlan make_prefill_sequence() {
  SequenceBatchPlan sequence;
  sequence.request_id = "prompt-1";
  sequence.sequence_id = 7;
  sequence.prompt_token_count = 4;
  sequence.computed_token_count = 0;
  sequence.num_new_tokens = 4;
  sequence.max_model_tokens = 64;
  sequence.token_ids = {10, 11, 12, 13};
  sequence.positions = {0, 1, 2, 3};
  sequence.kv_block_ids = {3};
  sequence.newly_allocated_kv_block_ids = {3};
  return sequence;
}

SequenceBatchPlan make_decode_sequence() {
  SequenceBatchPlan sequence;
  sequence.request_id = "decode-2";
  sequence.sequence_id = 8;
  sequence.prompt_token_count = 4;
  sequence.computed_token_count = 4;
  sequence.num_new_tokens = 1;
  sequence.max_model_tokens = 64;
  sequence.token_ids = {14};
  sequence.positions = {4};
  sequence.kv_block_ids = {4};
  sequence.newly_allocated_kv_block_ids = {4};
  sequence.draft_slots = 2;
  return sequence;
}

GraphKey make_graph_key() {
  GraphKey key;
  key.enabled = true;
  key.model_fingerprint = "model-fingerprint";
  key.execution_plan_hash = "plan-hash";
  key.backend = "cuda";
  key.device_profile = "sm86";
  key.kernel_abi = "cuda-kernel-v1";
  key.quant_profile = "w8a8";
  key.kv_format_hash = "kv-hash";
  key.token_count = 5;
  key.request_count = 2;
  key.context_bucket = 128;
  key.uniform = false;
  key.mixed_prefill_decode = true;
  return key;
}

ExecutionBatchPlan make_mixed_plan() {
  ExecutionBatchPlan plan;
  plan.step_id = 17;
  plan.token_budget = 8;
  plan.work_kind = BatchWorkKind::kMixed;
  plan.sequences = {make_prefill_sequence(), make_decode_sequence()};
  plan.kv_cache_format = make_kv_format();
  plan.graph_key = make_graph_key();
  plan.residency_mode = ResidencyMode::kDevicePreferred;
  plan.allow_overlap = true;
  return plan;
}

void test_valid_plan_and_derived_properties() {
  auto plan = make_mixed_plan();
  plan.validate();
  expect(plan.total_token_count() == 5, "unexpected total token count");
  expect(plan.request_count() == 2, "unexpected request count");
  expect(plan.has_prefill(), "mixed plan should contain prefill work");
  expect(plan.has_decode(), "mixed plan should contain decode work");
  expect(!plan.uniform_query_lengths(), "mixed query lengths should not be uniform");

  auto prefill_only = plan;
  prefill_only.sequences.resize(1);
  prefill_only.graph_key.enabled = false;
  prefill_only.work_kind = BatchWorkKind::kPrefill;
  prefill_only.validate();
  expect(prefill_only.has_prefill(), "prefill-only plan lost prefill work");
  expect(!prefill_only.has_decode(), "prefill-only plan reports decode work");
}

void test_graph_key_hash_and_debug_serialization() {
  const auto first = make_graph_key();
  const auto second = make_graph_key();
  expect(first == second, "equal graph keys should compare equal");
  expect(first.hash() == second.hash(), "equal graph keys should hash equally");
  expect(first.debug_json() == second.debug_json(), "graph key JSON must be stable");
  expect(first.debug_json().find("\"backend\":\"cuda\"") != std::string::npos,
         "graph key JSON omitted backend");

  auto changed = second;
  changed.context_bucket = 256;
  expect(changed != first, "changed graph key should compare different");
  expect(changed.hash() != first.hash(), "changed graph key should hash differently");

  changed = second;
  changed.buffer_binding_hash = 0x1234U;
  expect(changed != first, "changed graph buffer binding should compare different");
  expect(changed.hash() != first.hash(), "changed graph buffer binding should hash differently");

  auto sequence = make_prefill_sequence();
  sequence.request_id = "quote\"and\nnewline";
  const auto json = sequence.debug_json();
  expect(json.find("quote\\\"and\\nnewline") != std::string::npos,
         "debug JSON did not escape request id");
}

void test_validation_rejects_inconsistent_contracts() {
  auto kv = make_kv_format();
  kv.key_scale_group_size = 256;
  expect_invalid([&] { kv.validate(); }, "oversized KV scale group was accepted");

  auto non_int8 = make_kv_format();
  non_int8.key_dtype = "f16";
  expect_invalid([&] { non_int8.validate(); }, "non-INT8 key scale was accepted");

  auto sequence = make_prefill_sequence();
  sequence.positions.pop_back();
  expect_invalid([&] { sequence.validate(); }, "mismatched sequence positions were accepted");

  auto plan = make_mixed_plan();
  plan.token_budget = 4;
  expect_invalid([&] { plan.validate(); }, "token budget overflow was accepted");

  plan = make_mixed_plan();
  plan.graph_key.token_count = 4;
  expect_invalid([&] { plan.validate(); }, "stale graph token count was accepted");

  plan = make_mixed_plan();
  plan.work_kind = BatchWorkKind::kDecode;
  expect_invalid([&] { plan.validate(); }, "mixed work in decode plan was accepted");

  plan = make_mixed_plan();
  plan.work_kind = static_cast<BatchWorkKind>(255);
  expect_invalid([&] { plan.validate(); }, "unknown batch work kind was accepted");

  plan = make_mixed_plan();
  plan.residency_mode = static_cast<ResidencyMode>(255);
  expect_invalid([&] { plan.validate(); }, "unknown residency mode was accepted");

  GraphKey key;
  key.enabled = true;
  expect_invalid([&] { key.validate(); }, "incomplete enabled graph key was accepted");
}

void test_empty_terminal_entries_do_not_change_work_classification() {
  auto plan = make_mixed_plan();
  SequenceBatchPlan terminal;
  terminal.request_id = "finished";
  terminal.sequence_id = 9;
  terminal.prompt_token_count = 4;
  terminal.computed_token_count = 4;
  terminal.finished = true;
  plan.sequences.push_back(terminal);
  plan.graph_key.enabled = false;
  plan.validate();
  expect(plan.has_prefill(), "active prefill work was lost with terminal entry");
  expect(plan.has_decode(), "active decode work was lost with terminal entry");
  expect(!plan.uniform_query_lengths(), "terminal entry changed query-length uniformity");
}

void test_policy_budget_and_cost_model() {
  ResidencyPolicy policy;
  policy.mode = ResidencyMode::kDeviceOnly;
  policy.allow_cpu_fallback = true;
  expect_invalid([&] { policy.validate(); }, "device-only CPU fallback was accepted");

  PlacementCostModel costs;
  costs.compute_cost_per_token = 2.0;
  costs.memory_cost_per_byte = 0.5;
  costs.host_to_device_cost_per_byte = 3.0;
  costs.validate();
  // 4*2 (compute) + 10*0.5 (resident) + 2*3 (H2D) = 19.
  expect(std::fabs(costs.estimate(4, 10, 2) - 19.0) < 0.000001,
         "placement cost estimate is incorrect");

  costs.graph_launch_cost = std::numeric_limits<double>::quiet_NaN();
  expect_invalid([&] { costs.validate(); }, "NaN placement cost was accepted");

  QualityBudget quality;
  quality.max_first_token_kl = 0.02;
  quality.max_mean_token_kl = 0.01;
  quality.min_top_k_overlap = 0.95;
  quality.min_logit_cosine = 0.99;
  quality.require_deterministic_tokens = true;
  quality.validate();
  expect(quality.hash() != 0, "quality budget hash should be nonzero");

  quality.min_top_k_overlap = 1.1;
  expect_invalid([&] { quality.validate(); }, "invalid quality overlap was accepted");
}

}  // namespace

int main() {
  try {
    test_valid_plan_and_derived_properties();
    test_graph_key_hash_and_debug_serialization();
    test_validation_rejects_inconsistent_contracts();
    test_empty_terminal_entries_do_not_change_work_classification();
    test_policy_budget_and_cost_model();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Execution plan contract test failed: " << error.what() << "\n";
    return 1;
  }
}
