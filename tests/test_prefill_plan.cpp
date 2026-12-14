#include <iostream>
#include <stdexcept>
#include <string>

#include "cubulate/runtime/prefill_plan.hpp"

namespace {

using cubulate::runtime::ChunkedPrefillPlan;
using cubulate::runtime::PrefillWorkspacePlan;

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

PrefillWorkspacePlan valid_workspace() {
  PrefillWorkspacePlan plan;
  plan.prompt_token_count = 4096;
  plan.chunk_size = 1024;
  plan.max_activation_tokens = 1024;
  plan.workspace_bytes = 8 * 1024 * 1024;
  plan.kv_reservation_tokens = 1024;
  plan.kv_reservation_bytes = 4 * 1024 * 1024;
  plan.token_start = 128;
  plan.prefix_length = 128;
  plan.workspace_ready = true;
  plan.kv_reservation_ready = true;
  plan.graph_eligible = true;
  return plan;
}

void test_workspace_contract_and_identity() {
  const auto plan = valid_workspace();
  plan.validate();
  expect(plan.hash() != 0, "prefill workspace hash should be non-zero");
  expect(plan.debug_json() == plan.debug_json(), "prefill workspace JSON is not deterministic");
  expect(plan.debug_json().find("\"prompt_token_count\":4096") != std::string::npos,
         "prompt token count is missing from JSON");
  auto changed = plan;
  changed.workspace_bytes += 1;
  expect(changed.hash() != plan.hash(), "workspace change did not change identity");
}

void test_chunked_contract() {
  ChunkedPrefillPlan plan;
  static_cast<PrefillWorkspacePlan&>(plan) = valid_workspace();
  plan.chunk_index = 1;
  plan.chunk_count = 4;
  plan.final_chunk = false;
  plan.validate();
  expect(plan.hash() != 0, "chunked prefill hash should be non-zero");
  expect(plan.debug_json().find("\"chunk_index\":1") != std::string::npos,
         "chunk index is missing from JSON");

  plan.chunk_index = 3;
  plan.final_chunk = true;
  plan.validate();
}

void test_fail_closed_window_and_resource_rules() {
  auto plan = valid_workspace();
  plan.backend = "cuda";
  expect_invalid([&] { plan.validate(); }, "non-host backend was accepted");

  plan = valid_workspace();
  plan.token_start = 4000;
  expect_invalid([&] { plan.validate(); }, "chunk window beyond prompt was accepted");

  plan = valid_workspace();
  plan.graph_eligible = true;
  plan.workspace_ready = false;
  plan.out_of_memory = true;
  plan.oom_reason = "host workspace budget exceeded";
  expect_invalid([&] { plan.validate(); }, "OOM graph-eligible plan was accepted");

  plan = valid_workspace();
  plan.fallback_used = true;
  plan.fallback_reason = "chunk exceeds preferred workspace";
  expect_invalid([&] { plan.validate(); }, "fallback without fallback route was accepted");

  plan = valid_workspace();
  plan.out_of_memory = true;
  expect_invalid([&] { plan.validate(); }, "OOM without reason was accepted");

  plan = valid_workspace();
  plan.workspace_ready = false;
  plan.kv_reservation_ready = false;
  expect_invalid([&] { plan.validate(); }, "unready plan without failure evidence was accepted");
}

void test_chunk_order_rules() {
  auto plan = ChunkedPrefillPlan{};
  static_cast<PrefillWorkspacePlan&>(plan) = valid_workspace();
  plan.chunk_count = 2;
  plan.chunk_index = 0;
  plan.final_chunk = true;
  expect_invalid([&] { plan.validate(); }, "early final chunk was accepted");
  plan.chunk_index = 1;
  plan.final_chunk = false;
  expect_invalid([&] { plan.validate(); }, "non-final last chunk was accepted");
}

}  // namespace

int main() {
  try {
    test_workspace_contract_and_identity();
    test_chunked_contract();
    test_fail_closed_window_and_resource_rules();
    test_chunk_order_rules();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Prefill plan contract test failed: " << error.what() << '\n';
    return 1;
  }
}
