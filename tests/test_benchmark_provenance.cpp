#include <iostream>
#include <stdexcept>
#include <string>

#include "cubulate/runtime/benchmark_provenance.hpp"

namespace {

using cubulate::runtime::BenchmarkProvenance;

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

BenchmarkProvenance valid_provenance() {
  BenchmarkProvenance value;
  value.benchmark_id = "nexallm-host-contract";
  value.benchmark_version = "0.0.603";
  value.workload_id = "qwen35-4b-4k-128";
  value.input_shape = "4096/128";
  value.prompt_tokens = 4096;
  value.generated_tokens = 128;
  value.batch_size = 1;
  value.concurrency_mode = "single";
  value.model_id = "Qwen3.5-4B";
  value.model_family = "qwen3.5";
  value.model_revision = "main";
  value.source_model_hash = "sha256:model";
  value.artifact_id = "nxi8:qwen35-4b";
  value.artifact_format = "nxi8";
  value.artifact_hash = "sha256:artifact";
  value.quantization_policy = "w8a8";
  value.execution_quant_identity = "ExecW8A8RowwiseSymmetric.v1";
  value.kv_format = "int8";
  value.kv_bits = 8;
  value.kv_layout = "paged_token_major";
  value.kv_scale_provenance = "per_token_head.v1";
  value.backend = "host";
  value.device_uuid = "host-cpu-0";
  value.device_name = "host-reference";
  value.device_architecture = "x86_64";
  value.driver_version = "none";
  value.runtime_version = "nexallm-host";
  value.route = "host_reference";
  value.kernel_abi = "host-reference-v1";
  value.graph_state = "eager";
  value.cache_enabled = true;
  value.cache_kind = "execution_artifact";
  value.cache_identity = "fnv1a64:cache";
  value.cache_hit = true;
  value.cache_complete = true;
  value.cache_hit_count = 1;
  value.warmup_iterations = 2;
  value.measured_iterations = 5;
  value.warmup_completed = true;
  value.timer_kind = "host_steady_clock";
  value.timer_scope = "end_to_end";
  value.synchronized_before_measurement = true;
  value.synchronized_after_measurement = true;
  value.device_real = false;
  value.simulated = true;
  value.runtime_executed = true;
  return value;
}

void test_valid_identity_and_json() {
  const auto value = valid_provenance();
  value.validate();
  expect(value.hash() != 0, "benchmark provenance hash should be non-zero");
  expect(value.debug_json() == value.debug_json(), "benchmark provenance JSON is not deterministic");
  expect(value.identity().find("benchmark_provenance:v1:fnv1a64:") == 0,
         "benchmark provenance identity has an unexpected format");
  expect(value.debug_json().find("\"kv_bits\":8") != std::string::npos,
         "benchmark provenance JSON omitted KV precision");
}

void test_identity_changes_on_semantic_change() {
  const auto value = valid_provenance();
  auto changed = value;
  changed.route = "host_fallback";
  expect(value.hash() != changed.hash(), "route change did not change evidence hash");
  changed = value;
  changed.cache_hit = false;
  changed.cache_hit_count = 0;
  changed.cache_complete = false;
  expect(value.identity() != changed.identity(), "cache state did not change evidence identity");
}

void test_fail_closed_rules() {
  auto value = valid_provenance();
  value.model_id.clear();
  expect_invalid([&] { value.validate(); }, "missing model identity was accepted");

  value = valid_provenance();
  value.measured_iterations = 0;
  expect_invalid([&] { value.validate(); }, "zero measured iterations were accepted");

  value = valid_provenance();
  value.warmup_completed = false;
  expect_invalid([&] { value.validate(); }, "incomplete warmup was accepted");

  value = valid_provenance();
  value.device_real = true;
  value.simulated = true;
  expect_invalid([&] { value.validate(); }, "real and simulated device flags were combined");

  value = valid_provenance();
  value.fallback_used = true;
  value.fallback_reason = "graph unavailable";
  expect_invalid([&] { value.validate(); }, "fallback without fallback route was accepted");

  value = valid_provenance();
  value.cache_enabled = false;
  expect_invalid([&] { value.validate(); }, "cache hit with disabled cache was accepted");

  value = valid_provenance();
  value.kv_bits = 4;
  expect_invalid([&] { value.validate(); }, "unsupported KV precision was accepted");

  value = valid_provenance();
  value.device_real = true;
  value.simulated = false;
  value.driver_version.clear();
  expect_invalid([&] { value.validate(); }, "real device without driver identity was accepted");

  value = valid_provenance();
  value.runtime_executed = false;
  value.simulated = true;
  value.validate();
}

}  // namespace

int main() {
  try {
    test_valid_identity_and_json();
    test_identity_changes_on_semantic_change();
    test_fail_closed_rules();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Benchmark provenance contract test failed: " << error.what() << '\n';
    return 1;
  }
}
