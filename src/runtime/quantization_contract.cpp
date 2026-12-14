#include "cubulate/runtime/quantization_contract.hpp"

#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace cubulate::runtime {
namespace {

[[nodiscard]] std::string_view dtype_name(QuantDType dtype) {
  switch (dtype) {
    case QuantDType::F32:
      return "f32";
    case QuantDType::F16:
      return "f16";
    case QuantDType::BF16:
      return "bf16";
    case QuantDType::Int4:
      return "i4";
    case QuantDType::Int8:
      return "i8";
    case QuantDType::Int32:
      return "i32";
    case QuantDType::Unknown:
      return "unknown";
  }
  return "unknown";
}

[[nodiscard]] std::string_view granularity_name(QuantGranularity granularity) {
  switch (granularity) {
    case QuantGranularity::PerTensor:
      return "per_tensor";
    case QuantGranularity::PerRow:
      return "per_row";
    case QuantGranularity::PerToken:
      return "per_token";
    case QuantGranularity::PerHead:
      return "per_head";
    case QuantGranularity::PerGroup:
      return "per_group";
    case QuantGranularity::Unknown:
      return "unknown";
  }
  return "unknown";
}

[[nodiscard]] bool is_allowed_bits(std::uint32_t bits) {
  return bits == 4 || bits == 8 || bits == 16 || bits == 32;
}

[[nodiscard]] bool is_allowed_weight_bits(std::uint32_t bits) {
  // An ExecutionQuantSpec describes one physical tensor.  W6/W2 are policy
  // profiles, not native dtypes, and are represented by per-tensor specs plus
  // policy_id.
  return bits == 4 || bits == 8 || bits == 16 || bits == 32;
}

[[nodiscard]] bool is_finite(double value) { return std::isfinite(value); }

void require_non_empty(std::string_view value, std::string_view field,
                       const std::string& context) {
  if (value.empty()) {
    throw std::runtime_error(context + " " + std::string(field) + " must be non-empty");
  }
}

void validate_group(std::uint32_t group_size, QuantGranularity granularity,
                    std::string_view field, const std::string& context) {
  if (granularity == QuantGranularity::PerGroup && group_size == 0) {
    throw std::runtime_error(context + " " + std::string(field) + " requires a group size");
  }
  if (granularity != QuantGranularity::PerGroup && group_size != 0) {
    throw std::runtime_error(context + " " + std::string(field) +
                             " group size is only valid for per_group granularity");
  }
}

void validate_dtype_bits(QuantDType dtype, std::uint32_t bits, std::string_view field,
                         const std::string& context) {
  if (!is_allowed_bits(bits)) {
    throw std::runtime_error(context + " " + std::string(field) + " has unsupported bit width");
  }
  if (dtype == QuantDType::Unknown) {
    throw std::runtime_error(context + " " + std::string(field) + " dtype is unknown");
  }
  const std::uint32_t expected = dtype == QuantDType::Int4   ? 4U
                                 : dtype == QuantDType::Int8  ? 8U
                                 : dtype == QuantDType::Int32 ? 32U
                                 : dtype == QuantDType::F16 || dtype == QuantDType::BF16 ? 16U
                                                                                        : 32U;
  if (bits != expected) {
    throw std::runtime_error(context + " " + std::string(field) + " dtype/bit width mismatch");
  }
}

}  // namespace

ExecutionQuantSpec canonical_w8a8_execution_quant_spec() { return {}; }

ExecutionQuantSpecLoweringResult lower_model_quant_spec(
    const cubulate::model::QuantSpec& model_spec, const std::string& context) {
  ExecutionQuantSpecLoweringResult result;
  result.execution = canonical_w8a8_execution_quant_spec();

  const auto unsupported = [&result, &context](std::string reason) {
    result.supported = false;
    result.diagnostic = context + ": " + std::move(reason);
    return result;
  };

  if (model_spec.scheme.empty()) {
    return unsupported("quantization scheme must be explicit");
  }
  if (!model_spec.weight_bit_options.empty()) {
    return unsupported("mixed precision weight options (Q4/Q8) are unsupported by the "
                       "single-profile lowering; do not represent them as W6");
  }

  // `source-native` and `source-mixed` are deliberately kept as source
  // provenance in Model IR.  They do not establish that an execution payload
  // has been repacked into the runtime's rowwise format.
  if (model_spec.scheme == "source-native" || model_spec.scheme == "source-mixed") {
    return unsupported("source-native/source-mixed describes source weights only; an explicit "
                       "w8a8 or w4a8 execution contract is required");
  }

  const bool is_w8a8 = model_spec.scheme == "w8a8";
  const bool is_w4a8 = model_spec.scheme == "w4a8";
  if (!is_w8a8 && !is_w4a8) {
    return unsupported("execution scheme '" + model_spec.scheme +
                       "' is not a supported explicit w8a8/w4a8 contract");
  }

  const std::uint8_t expected_weight_bits = is_w8a8 ? 8U : 4U;
  if (model_spec.weight_bits != expected_weight_bits) {
    return unsupported("scheme '" + model_spec.scheme + "' requires weight_bits=" +
                       std::to_string(expected_weight_bits));
  }
  // Activation quantization is part of the execution contract.  A zero value
  // means that the source did not declare it and must not silently become W8A8.
  if (model_spec.activation_bits != 8U) {
    return unsupported("explicit " + model_spec.scheme +
                       " execution requires activation_bits=8");
  }
  if (model_spec.kv_cache_bits != 0U && model_spec.kv_cache_bits != 8U &&
      model_spec.kv_cache_bits != 16U) {
    return unsupported("kv_cache_bits must be 0 (default FP16), 8 (INT8), or 16 (FP16)");
  }

  switch (model_spec.weight_granularity) {
    case cubulate::model::QuantizationGranularity::Unknown:
    case cubulate::model::QuantizationGranularity::PerChannel:
      result.execution.weight_granularity = QuantGranularity::PerRow;
      break;
    case cubulate::model::QuantizationGranularity::PerTensor:
      result.execution.weight_granularity = QuantGranularity::PerTensor;
      break;
    case cubulate::model::QuantizationGranularity::PerGroup:
    case cubulate::model::QuantizationGranularity::Block:
      return unsupported("grouped/block weight granularity has no canonical W8A8/W4A8 "
                         "execution layout yet");
  }

  if (model_spec.group_size != 0U) {
    return unsupported("group_size is only supported by grouped source quantization, which "
                       "cannot be lowered to the current rowwise execution profile");
  }

  result.execution.weight_dtype = is_w8a8 ? QuantDType::Int8 : QuantDType::Int4;
  result.execution.weight_bits = expected_weight_bits;
  result.execution.activation_dtype = QuantDType::Int8;
  result.execution.activation_bits = 8U;
  result.execution.format_id = is_w8a8 ? "ExecW8A8RowwiseSymmetric"
                                       : "ExecW4A8RowwiseSymmetric";
  result.execution.source_provenance = "ModelIR->" + result.execution.format_id + ".v1";

  if (model_spec.kv_cache_bits == 8U) {
    result.execution.kv_key_dtype = QuantDType::Int8;
    result.execution.kv_value_dtype = QuantDType::Int8;
    result.execution.kv_key_bits = 8U;
    result.execution.kv_value_bits = 8U;
  }

  try {
    validate_execution_quant_spec(result.execution, context + " execution");
  } catch (const std::runtime_error& error) {
    return unsupported(std::string("lowered execution contract is invalid: ") + error.what());
  }
  result.supported = true;
  return result;
}

std::string execution_quant_spec_identity(const ExecutionQuantSpec& spec) {
  std::ostringstream output;
  output << "format=" << spec.format_id << ";quantizer=" << spec.quantizer_id
         << ";calibration=" << spec.calibration_id << ";w=" << dtype_name(spec.weight_dtype)
         << "/" << spec.weight_bits << "/" << granularity_name(spec.weight_granularity)
         << "/" << spec.weight_group_size << ";a=" << dtype_name(spec.activation_dtype) << "/"
         << spec.activation_bits << "/" << granularity_name(spec.activation_granularity) << "/"
         << spec.activation_group_size << ";acc=" << dtype_name(spec.accumulator_dtype)
         << ";scale=" << dtype_name(spec.scale_dtype) << ";kvk=" << dtype_name(spec.kv_key_dtype)
         << "/" << spec.kv_key_bits << "/" << granularity_name(spec.kv_key_granularity) << "/"
         << spec.kv_key_group_size << ";kvv=" << dtype_name(spec.kv_value_dtype) << "/"
         << spec.kv_value_bits << "/" << granularity_name(spec.kv_value_granularity) << "/"
         << spec.kv_value_group_size << ";symw=" << (spec.symmetric_weight ? 1 : 0)
         << ";syma=" << (spec.symmetric_activation ? 1 : 0) << ";zero="
         << dtype_name(spec.zero_dtype) << ";provenance=" << spec.source_provenance;
  return output.str();
}

void validate_execution_quant_spec(const ExecutionQuantSpec& spec, const std::string& context) {
  require_non_empty(spec.format_id, "format_id", context);
  require_non_empty(spec.quantizer_id, "quantizer_id", context);
  require_non_empty(spec.calibration_id, "calibration_id", context);
  require_non_empty(spec.source_provenance, "source_provenance", context);
  if (!is_allowed_weight_bits(spec.weight_bits)) {
    throw std::runtime_error(context + " weight bit width is unsupported");
  }
  validate_dtype_bits(spec.weight_dtype, spec.weight_bits, "weight", context);
  validate_dtype_bits(spec.activation_dtype, spec.activation_bits, "activation", context);
  validate_dtype_bits(spec.kv_key_dtype, spec.kv_key_bits, "kv key", context);
  validate_dtype_bits(spec.kv_value_dtype, spec.kv_value_bits, "kv value", context);
  if (spec.accumulator_dtype == QuantDType::Unknown || spec.scale_dtype == QuantDType::Unknown) {
    throw std::runtime_error(context + " accumulator and scale dtypes must be known");
  }
  if (spec.symmetric_weight && spec.zero_dtype != QuantDType::Unknown) {
    throw std::runtime_error(context + " symmetric weights cannot carry a zero dtype");
  }
  if (!spec.symmetric_weight && spec.zero_dtype == QuantDType::Unknown) {
    throw std::runtime_error(context + " asymmetric weights require a zero dtype");
  }
  validate_group(spec.weight_group_size, spec.weight_granularity, "weight", context);
  validate_group(spec.activation_group_size, spec.activation_granularity, "activation", context);
  validate_group(spec.kv_key_group_size, spec.kv_key_granularity, "kv key", context);
  validate_group(spec.kv_value_group_size, spec.kv_value_granularity, "kv value", context);
}

std::string execution_artifact_provenance_identity(
    const ExecutionArtifactProvenance& provenance) {
  std::ostringstream output;
  output << "schema=" << provenance.schema_version << ";kind=" << provenance.artifact_kind
         << ";source=" << provenance.source_format << ";source_fp="
         << provenance.source_model_contract_fingerprint_algorithm << ":"
         << provenance.source_model_contract_fingerprint << ";producer=" << provenance.producer_name
         << "@" << provenance.producer_version << ";runtime_min=" << provenance.runtime_min_version
         << ";backend=" << provenance.backend_family << "/" << provenance.backend_target
         << ";layout=" << provenance.layout_abi << ";policy=" << provenance.policy_id
         << ";payload=" << provenance.payload_hash_algorithm << ":" << provenance.payload_hash
         << ";quant=" << execution_quant_spec_identity(provenance.execution_quant_spec);
  return output.str();
}

void validate_execution_artifact_provenance(const ExecutionArtifactProvenance& provenance,
                                            const std::string& context) {
  if (provenance.schema_version == 0) {
    throw std::runtime_error(context + " schema_version must be positive");
  }
  require_non_empty(provenance.artifact_kind, "artifact_kind", context);
  require_non_empty(provenance.source_format, "source_format", context);
  require_non_empty(provenance.source_model_contract_fingerprint_algorithm,
                    "source_model_contract_fingerprint_algorithm", context);
  require_non_empty(provenance.source_model_contract_fingerprint,
                    "source_model_contract_fingerprint", context);
  require_non_empty(provenance.producer_name, "producer_name", context);
  require_non_empty(provenance.producer_version, "producer_version", context);
  require_non_empty(provenance.runtime_min_version, "runtime_min_version", context);
  require_non_empty(provenance.backend_family, "backend_family", context);
  require_non_empty(provenance.backend_target, "backend_target", context);
  require_non_empty(provenance.layout_abi, "layout_abi", context);
  require_non_empty(provenance.policy_id, "policy_id", context);
  require_non_empty(provenance.payload_hash_algorithm, "payload_hash_algorithm", context);
  require_non_empty(provenance.payload_hash, "payload_hash", context);
  validate_execution_quant_spec(provenance.execution_quant_spec, context + " execution_quant_spec");
}

QuantQualityGateResult evaluate_quant_quality_gate(const QuantQualityGate& gate) {
  const auto fail = [](std::string reason) {
    return QuantQualityGateResult{false, std::move(reason)};
  };
  if (gate.reference_profile.empty()) {
    return fail("reference_profile must be non-empty");
  }
  if (gate.evidence.prompt_count == 0 || gate.evidence.compared_token_count == 0) {
    return fail("quality evidence must contain prompts and compared tokens");
  }
  if (gate.evidence.max_context_tokens == 0) {
    return fail("quality evidence must declare max_context_tokens");
  }
  if (!gate.evidence.teacher_forced_logits_checked ||
      !gate.evidence.deterministic_repeats_checked || !gate.evidence.long_context_checked) {
    return fail("quality evidence is missing teacher-forced, deterministic, or long-context checks");
  }
  if (!is_finite(gate.evidence.mean_kl) || !is_finite(gate.evidence.p95_kl) ||
      !is_finite(gate.evidence.top1_agreement) || !is_finite(gate.evidence.topk_overlap) ||
      !is_finite(gate.evidence.stop_rate)) {
    return fail("quality evidence contains a non-finite metric");
  }
  if (gate.evidence.mean_kl < 0.0 || gate.evidence.p95_kl < gate.evidence.mean_kl ||
      gate.evidence.top1_agreement < 0.0 || gate.evidence.top1_agreement > 1.0 ||
      gate.evidence.topk_overlap < 0.0 || gate.evidence.topk_overlap > 1.0 ||
      gate.evidence.stop_rate < 0.0 || gate.evidence.stop_rate > 1.0) {
    return fail("quality evidence metric is outside its valid range");
  }
  if (!is_finite(gate.thresholds.max_mean_kl) || !is_finite(gate.thresholds.max_p95_kl) ||
      !is_finite(gate.thresholds.min_top1_agreement) ||
      !is_finite(gate.thresholds.min_topk_overlap) || !is_finite(gate.thresholds.min_stop_rate) ||
      gate.thresholds.max_mean_kl < 0.0 || gate.thresholds.max_p95_kl < 0.0 ||
      gate.thresholds.min_top1_agreement < 0.0 || gate.thresholds.min_top1_agreement > 1.0 ||
      gate.thresholds.min_topk_overlap < 0.0 || gate.thresholds.min_topk_overlap > 1.0 ||
      gate.thresholds.min_stop_rate < 0.0 || gate.thresholds.min_stop_rate > 1.0) {
    return fail("quality gate threshold is outside its valid range");
  }
  if (gate.evidence.mean_kl > gate.thresholds.max_mean_kl ||
      gate.evidence.p95_kl > gate.thresholds.max_p95_kl ||
      gate.evidence.top1_agreement < gate.thresholds.min_top1_agreement ||
      gate.evidence.topk_overlap < gate.thresholds.min_topk_overlap ||
      gate.evidence.stop_rate < gate.thresholds.min_stop_rate) {
    return fail("quality evidence did not meet thresholds");
  }
  return {true, {}};
}

}  // namespace cubulate::runtime
