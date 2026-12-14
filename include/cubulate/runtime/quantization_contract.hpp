#pragma once

#include <cstdint>
#include <string>

#include "cubulate/model/model_ir.hpp"

namespace cubulate::runtime {

// Logical dtypes are deliberately independent of a backend's packed storage
// layout.  A backend may lower one QuantSpec to a different physical format.
enum class QuantDType : std::uint8_t {
  Unknown = 0,
  F32,
  F16,
  BF16,
  Int4,
  Int8,
  Int32,
};

enum class QuantGranularity : std::uint8_t {
  Unknown = 0,
  PerTensor,
  PerRow,
  PerToken,
  PerHead,
  PerGroup,
};

// This is the lowered execution quantization contract for one physical tensor
// profile.  The backend-neutral model quantization semantics live in
// cubulate::model::QuantSpec; model roles and backend packing remain outside this
// value object.
struct ExecutionQuantSpec {
  std::string format_id{"ExecW8A8RowwiseSymmetric"};
  std::string quantizer_id{"nexallm.rowwise.symmetric.v1"};
  std::string calibration_id{"none"};
  std::string source_provenance{"GGUF->F32->rowwise_int8.v1"};

  QuantDType weight_dtype{QuantDType::Int8};
  QuantDType activation_dtype{QuantDType::Int8};
  QuantDType accumulator_dtype{QuantDType::Int32};
  QuantDType scale_dtype{QuantDType::F32};
  QuantDType zero_dtype{QuantDType::Unknown};
  QuantDType kv_key_dtype{QuantDType::F16};
  QuantDType kv_value_dtype{QuantDType::F16};

  // Mixed profiles such as W6 are expressed by artifact policy_id and a set
  // of per-tensor specs; this value remains the physical tensor bit width.
  std::uint32_t weight_bits{8};
  std::uint32_t activation_bits{8};
  std::uint32_t kv_key_bits{16};
  std::uint32_t kv_value_bits{16};

  QuantGranularity weight_granularity{QuantGranularity::PerRow};
  QuantGranularity activation_granularity{QuantGranularity::PerToken};
  QuantGranularity kv_key_granularity{QuantGranularity::Unknown};
  QuantGranularity kv_value_granularity{QuantGranularity::Unknown};

  // A zero group size means that the selected granularity is not groupwise.
  std::uint32_t weight_group_size{};
  std::uint32_t activation_group_size{};
  std::uint32_t kv_key_group_size{};
  std::uint32_t kv_value_group_size{};

  bool symmetric_weight{true};
  bool symmetric_activation{true};
};

[[nodiscard]] ExecutionQuantSpec canonical_w8a8_execution_quant_spec();

// Result of lowering logical model quantization semantics into one concrete
// execution profile.  A source-format declaration (for example Q8_0 or a
// mixed Q4/Q8 artifact) is intentionally not sufficient to claim that the
// runtime payload has already been packed for W8A8/W4A8 execution.
struct ExecutionQuantSpecLoweringResult {
  bool supported{false};
  ExecutionQuantSpec execution{};
  std::string diagnostic;
};

// Lowers an explicit model execution contract (currently w8a8 and w4a8) to
// the physical profiles consumed by the existing runtime kernels.  The
// context is included in diagnostics and defaults to a stable label for
// callers that do not need a custom path.
[[nodiscard]] ExecutionQuantSpecLoweringResult lower_model_quant_spec(
    const cubulate::model::QuantSpec& model_spec,
    const std::string& context = "model quantization");

// Returns a stable, human-readable identity suitable for cache keys and
// telemetry.  It is not a cryptographic digest.
[[nodiscard]] std::string execution_quant_spec_identity(const ExecutionQuantSpec& spec);

// Throws std::runtime_error when a spec is incomplete or internally
// inconsistent.  The error text is intended for artifact diagnostics.
void validate_execution_quant_spec(const ExecutionQuantSpec& spec, const std::string& context);

struct ExecutionArtifactProvenance {
  std::uint32_t schema_version{1};
  std::string artifact_kind{"canonical_execution_weights"};
  std::string source_format{"GGUF"};
  std::string source_model_contract_fingerprint_algorithm;
  std::string source_model_contract_fingerprint;
  std::string producer_name{"Cubulate"};
  std::string producer_version;
  std::string runtime_min_version;
  std::string backend_family{"portable"};
  std::string backend_target{"canonical"};
  std::string layout_abi;
  std::string policy_id{"default"};
  std::string payload_hash_algorithm;
  std::string payload_hash;
  ExecutionQuantSpec execution_quant_spec{};
};

[[nodiscard]] std::string execution_artifact_provenance_identity(
    const ExecutionArtifactProvenance& provenance);

void validate_execution_artifact_provenance(const ExecutionArtifactProvenance& provenance,
                                            const std::string& context);

struct QuantQualityGateThresholds {
  double max_mean_kl{0.0};
  double max_p95_kl{0.0};
  double min_top1_agreement{1.0};
  double min_topk_overlap{1.0};
  double min_stop_rate{1.0};
};

struct QuantQualityGateEvidence {
  std::uint64_t prompt_count{};
  std::uint64_t compared_token_count{};
  std::uint64_t max_context_tokens{};
  bool teacher_forced_logits_checked{};
  bool deterministic_repeats_checked{};
  bool long_context_checked{};
  double mean_kl{};
  double p95_kl{};
  double top1_agreement{};
  double topk_overlap{};
  double stop_rate{};
};

struct QuantQualityGate {
  std::string reference_profile{"f16"};
  QuantQualityGateThresholds thresholds{};
  QuantQualityGateEvidence evidence{};
};

struct QuantQualityGateResult {
  bool passed{};
  std::string reason;
};

[[nodiscard]] QuantQualityGateResult evaluate_quant_quality_gate(
    const QuantQualityGate& gate);

}  // namespace cubulate::runtime
