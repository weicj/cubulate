#include "cubulate/runtime/graph_manager.hpp"

#include <iostream>
#include <stdexcept>

namespace {

using cubulate::runtime::GraphKey;
using cubulate::runtime::GraphLifecycleState;
using cubulate::runtime::GraphManager;

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

GraphKey make_key() {
  GraphKey key;
  key.enabled = true;
  key.model_fingerprint = "fixture-model";
  key.execution_plan_hash = "fixture-plan";
  key.backend = "cpu";
  key.device_profile = "host";
  key.kernel_abi = "reference-v1";
  key.quant_profile = "f16";
  key.kv_format_hash = "kv-f16";
  key.token_count = 4;
  key.request_count = 1;
  key.context_bucket = 16;
  key.uniform = true;
  return key;
}

void test_lifecycle_and_cache_hit() {
  auto backend = cubulate::compute::make_host_backend();
  GraphManager manager(*backend);
  const auto key = make_key();

  const auto first = manager.prepare(key);
  expect(!first.cache_hit, "first graph prepare unexpectedly hit cache");
  expect(first.state == GraphLifecycleState::kWarmup, "first graph was not warmup");
  expect(first.should_capture, "first graph did not request capture");

  manager.begin_capture(key);
  manager.mark_ready(key);
  expect(manager.find(key)->launchable(), "host graph was not launchable after capture");
  manager.record_launch(key);

  const auto second = manager.prepare(key);
  expect(second.cache_hit, "second graph prepare missed cache");
  expect(second.state == GraphLifecycleState::kReady, "ready graph changed state on cache hit");
  expect(!second.should_capture && !second.should_fallback,
         "ready graph returned an incorrect dispatch decision");
  expect(manager.find(key)->launch_count == 1, "graph launch count was not recorded");
}

void test_backend_bound_capture_lifecycle() {
  auto backend = cubulate::compute::make_host_backend();
  auto stream = backend->create_stream();
  GraphManager manager(*backend);
  const auto key = make_key();

  (void)manager.prepare(key);
  manager.begin_capture(key, *stream);
  manager.end_capture(key, *stream);
  expect(manager.find(key)->launchable(), "backend-bound graph was not ready");
  manager.launch(key, *stream);
  expect(manager.find(key)->launch_count == 1,
         "backend-bound graph launch was not accounted for");
}

void test_invalidated_and_fallback_states_are_explicit() {
  auto backend = cubulate::compute::make_host_backend();
  GraphManager manager(*backend);
  const auto key = make_key();
  (void)manager.prepare(key);
  manager.mark_fallback(key, "capture disabled by capability policy");
  const auto fallback = manager.prepare(key);
  expect(fallback.state == GraphLifecycleState::kFallback, "fallback state was not retained");
  expect(fallback.should_fallback, "fallback dispatch decision was not explicit");
  expect(fallback.reason == "capture disabled by capability policy",
         "fallback reason was lost");

  manager.invalidate(key);
  const auto invalidated = manager.prepare(key);
  expect(invalidated.state == GraphLifecycleState::kInvalidated,
         "invalidated graph changed state on lookup");
  expect(invalidated.should_fallback, "invalidated graph did not fail closed");
  expect(manager.debug_json().find("invalidated") != std::string::npos,
         "graph debug output omitted lifecycle state");
}

void test_execution_identity_does_not_alias_graphs() {
  auto backend = cubulate::compute::make_host_backend();
  GraphManager manager(*backend);
  auto contract_key = make_key();
  contract_key.execution_plan_hash = cubulate::runtime::graph_execution_identity(101, 7);
  (void)manager.prepare(contract_key);

  auto kv_policy_key = contract_key;
  kv_policy_key.execution_plan_hash = cubulate::runtime::graph_execution_identity(102, 7);
  const auto prepared = manager.prepare(kv_policy_key);
  expect(!prepared.cache_hit,
         "a changed execution contract was incorrectly treated as a graph cache hit");
  expect(manager.size() == 2, "graph manager aliased distinct execution identities");

  auto route_key = contract_key;
  route_key.execution_plan_hash = cubulate::runtime::graph_execution_identity(101, 8);
  const auto route_prepared = manager.prepare(route_key);
  expect(!route_prepared.cache_hit,
         "a changed backend route was incorrectly treated as a graph cache hit");
  expect(manager.size() == 3, "graph manager dropped a distinct backend route identity");

  auto quant_policy_key = contract_key;
  quant_policy_key.quant_profile = "w6a8:builtin:balanced-w6-v1:4:8:";
  expect(!manager.prepare(quant_policy_key).cache_hit,
         "a changed quantization policy was incorrectly treated as a graph cache hit");
  auto alternate_w6_key = quant_policy_key;
  alternate_w6_key.quant_profile = "w6a8:manifest:alternate:8:4:/policy";
  expect(!manager.prepare(alternate_w6_key).cache_hit,
         "a changed W6 policy was incorrectly treated as a graph cache hit");
  expect(manager.size() == 5, "graph manager aliased distinct quantization policies");
}

void test_disabled_key_is_rejected() {
  auto backend = cubulate::compute::make_host_backend();
  GraphManager manager(*backend);
  GraphKey key;
  bool rejected = false;
  try {
    (void)manager.prepare(key);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  expect(rejected, "disabled GraphKey was accepted by GraphManager");
}

}  // namespace

int main() {
  try {
    test_lifecycle_and_cache_hit();
    test_backend_bound_capture_lifecycle();
    test_invalidated_and_fallback_states_are_explicit();
    test_execution_identity_does_not_alias_graphs();
    test_disabled_key_is_rejected();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Graph manager contract test failed: " << error.what() << '\n';
    return 1;
  }
}
