#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

#include "cubulate/runtime/quantization_contract.hpp"

namespace {

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void test_canonical_w8_spec() {
  const auto spec = cubulate::runtime::canonical_w8a8_execution_quant_spec();
  cubulate::runtime::validate_execution_quant_spec(spec, "canonical W8");
  expect(spec.format_id == "ExecW8A8RowwiseSymmetric", "unexpected W8 format");
  expect(spec.weight_bits == 8 && spec.activation_bits == 8, "unexpected W8 bit widths");
  expect(spec.source_provenance == "GGUF->F32->rowwise_int8.v1",
         "W8 source provenance was not declared");
  expect(spec.weight_granularity == cubulate::runtime::QuantGranularity::PerRow,
         "W8 must be rowwise");
  const auto identity = cubulate::runtime::execution_quant_spec_identity(spec);
  expect(identity.find("format=ExecW8A8RowwiseSymmetric") != std::string::npos,
         "W8 identity did not include format");
  expect(identity == cubulate::runtime::execution_quant_spec_identity(spec),
         "W8 identity is not deterministic");
}

void test_groupwise_contract_rejects_missing_group_size() {
  auto spec = cubulate::runtime::canonical_w8a8_execution_quant_spec();
  spec.weight_granularity = cubulate::runtime::QuantGranularity::PerGroup;
  bool rejected = false;
  try {
    cubulate::runtime::validate_execution_quant_spec(spec, "groupwise W8");
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  expect(rejected, "groupwise spec without a group size was accepted");

  spec = cubulate::runtime::canonical_w8a8_execution_quant_spec();
  spec.symmetric_weight = false;
  rejected = false;
  try {
    cubulate::runtime::validate_execution_quant_spec(spec, "asymmetric W8");
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  expect(rejected, "asymmetric spec without a zero dtype was accepted");
}

cubulate::runtime::ExecutionArtifactProvenance valid_provenance() {
  auto provenance = cubulate::runtime::ExecutionArtifactProvenance{};
  provenance.source_model_contract_fingerprint_algorithm = "fnv1a64";
  provenance.source_model_contract_fingerprint = "fnv1a64:0123456789abcdef";
  provenance.producer_version = "0.0.560";
  provenance.runtime_min_version = "0.0.560";
  provenance.layout_abi = "ExecW8A8RowwiseSymmetric.v1";
  provenance.payload_hash_algorithm = "sha256";
  provenance.payload_hash = "sha256:0123456789abcdef";
  return provenance;
}

void test_artifact_provenance_requires_identity_fields() {
  const auto provenance = valid_provenance();
  cubulate::runtime::validate_execution_artifact_provenance(provenance, "artifact");
  expect(cubulate::runtime::execution_artifact_provenance_identity(provenance).find("source_fp=fnv1a64:") !=
             std::string::npos,
         "provenance identity did not include source fingerprint");

  auto missing_payload = provenance;
  missing_payload.payload_hash.clear();
  bool rejected = false;
  try {
    cubulate::runtime::validate_execution_artifact_provenance(missing_payload, "artifact");
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  expect(rejected, "artifact without payload hash was accepted");
}

void test_quality_gate_pass_and_fail() {
  cubulate::runtime::QuantQualityGate gate;
  gate.thresholds.max_mean_kl = 0.02;
  gate.thresholds.max_p95_kl = 0.05;
  gate.thresholds.min_top1_agreement = 0.99;
  gate.thresholds.min_topk_overlap = 0.98;
  gate.thresholds.min_stop_rate = 1.0;
  gate.evidence.prompt_count = 6;
  gate.evidence.compared_token_count = 128;
  gate.evidence.max_context_tokens = 4096;
  gate.evidence.teacher_forced_logits_checked = true;
  gate.evidence.deterministic_repeats_checked = true;
  gate.evidence.long_context_checked = true;
  gate.evidence.mean_kl = 0.01;
  gate.evidence.p95_kl = 0.03;
  gate.evidence.top1_agreement = 1.0;
  gate.evidence.topk_overlap = 0.99;
  gate.evidence.stop_rate = 1.0;
  const auto passed = cubulate::runtime::evaluate_quant_quality_gate(gate);
  expect(passed.passed && passed.reason.empty(), "valid quality gate did not pass");

  gate.evidence.mean_kl = 0.03;
  const auto failed = cubulate::runtime::evaluate_quant_quality_gate(gate);
  expect(!failed.passed && !failed.reason.empty(), "quality threshold violation was accepted");

  gate.evidence.mean_kl = 0.01;
  gate.evidence.p95_kl = std::nan("");
  const auto non_finite = cubulate::runtime::evaluate_quant_quality_gate(gate);
  expect(!non_finite.passed, "non-finite quality evidence was accepted");
}

cubulate::model::QuantSpec explicit_execution_quant(std::string scheme, std::uint8_t weight_bits,
                                                std::uint8_t kv_cache_bits = 0) {
  return cubulate::model::QuantSpec{std::move(scheme), weight_bits, 8, kv_cache_bits,
                                cubulate::model::QuantizationGranularity::PerChannel, 0, true, {}};
}

void test_model_quantization_lowering() {
  const auto w8 = cubulate::runtime::lower_model_quant_spec(
      explicit_execution_quant("w8a8", 8), "w8 contract");
  expect(w8.supported && w8.diagnostic.empty(), "explicit W8A8 lowering failed");
  expect(w8.execution.format_id == "ExecW8A8RowwiseSymmetric",
         "W8A8 lowering selected an unexpected execution format");
  expect(w8.execution.weight_dtype == cubulate::runtime::QuantDType::Int8,
         "W8A8 lowering did not select INT8 weights");
  expect(w8.execution.activation_dtype == cubulate::runtime::QuantDType::Int8,
         "W8A8 lowering did not select INT8 activations");
  expect(cubulate::runtime::execution_quant_spec_identity(w8.execution) ==
             cubulate::runtime::execution_quant_spec_identity(w8.execution),
         "lowered W8A8 execution identity is not deterministic");

  const auto w4 = cubulate::runtime::lower_model_quant_spec(
      explicit_execution_quant("w4a8", 4), "w4 contract");
  expect(w4.supported && w4.execution.format_id == "ExecW4A8RowwiseSymmetric",
         "explicit W4A8 lowering failed");
  expect(w4.execution.weight_dtype == cubulate::runtime::QuantDType::Int4 &&
             w4.execution.weight_bits == 4,
         "W4A8 lowering did not select INT4 weights");

  const auto int8_kv = cubulate::runtime::lower_model_quant_spec(
      explicit_execution_quant("w8a8", 8, 8), "INT8 KV contract");
  expect(int8_kv.supported && int8_kv.execution.kv_key_dtype == cubulate::runtime::QuantDType::Int8 &&
             int8_kv.execution.kv_value_dtype == cubulate::runtime::QuantDType::Int8 &&
             int8_kv.execution.kv_key_bits == 8 && int8_kv.execution.kv_value_bits == 8,
         "INT8-KV lowering did not select INT8 key/value state");
  expect(cubulate::runtime::execution_quant_spec_identity(int8_kv.execution) ==
             cubulate::runtime::execution_quant_spec_identity(int8_kv.execution),
         "lowered execution identity is not deterministic");
}

void test_model_quantization_lowering_fails_closed() {
  const auto source_native = cubulate::runtime::lower_model_quant_spec(
      cubulate::model::QuantSpec{"source-native", 8, 0, 0,
                             cubulate::model::QuantizationGranularity::Unknown, 0, false, {}},
      "source Q8_0");
  expect(!source_native.supported &&
             source_native.diagnostic.find("source-native") != std::string::npos,
         "source-native Q8_0 was incorrectly treated as packed W8A8");

  const auto mixed = cubulate::runtime::lower_model_quant_spec(
      cubulate::model::QuantSpec{"source-mixed", 0, 0, 0,
                             cubulate::model::QuantizationGranularity::Unknown, 0, false, {4, 8}},
      "mixed Q4/Q8");
  expect(!mixed.supported && mixed.diagnostic.find("mixed precision") != std::string::npos,
         "mixed Q4/Q8 was incorrectly lowered as a single execution profile");
  expect(mixed.execution.format_id != "MixedW4W8A8RowwiseSymmetric",
         "failed mixed lowering returned a fabricated W6 execution format");

  auto incomplete = explicit_execution_quant("w8a8", 8);
  incomplete.activation_bits = 0;
  const auto missing_activation =
      cubulate::runtime::lower_model_quant_spec(incomplete, "missing activation contract");
  expect(!missing_activation.supported &&
             missing_activation.diagnostic.find("activation_bits=8") != std::string::npos,
         "incomplete W8 source contract was silently promoted to W8A8");
}

}  // namespace

int main() {
  try {
    test_canonical_w8_spec();
    test_groupwise_contract_rejects_missing_group_size();
    test_artifact_provenance_requires_identity_fields();
    test_quality_gate_pass_and_fail();
    test_model_quantization_lowering();
    test_model_quantization_lowering_fails_closed();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Quantization contract test failed: " << error.what() << "\n";
    return 1;
  }
}
