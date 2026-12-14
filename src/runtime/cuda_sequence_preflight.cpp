#include "cubulate/runtime/cuda_sequence_preflight.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "cubulate/gguf/quantization.hpp"
#include "cubulate/runtime/int8_repack_cache.hpp"
#include "cubulate/runtime/layer_execution_plan.hpp"
#include "cubulate/runtime/layer_shape_contract.hpp"

namespace cubulate::runtime {
namespace {

std::uint64_t checked_add_u64(std::uint64_t left, std::uint64_t right,
                              const std::string& context) {
  if (right > std::numeric_limits<std::uint64_t>::max() - left) {
    throw std::runtime_error("integer overflow while calculating " + context);
  }
  return left + right;
}

std::size_t checked_size_from_u64(std::uint64_t value, const std::string& context) {
  if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error(context + " is too large for this platform");
  }
  return static_cast<std::size_t>(value);
}

std::size_t parse_layer_count_value(const std::string& value, const std::string& flag) {
  std::size_t parsed = 0;
  const auto parsed_value = std::stoull(value, &parsed);
  if (parsed != value.size()) {
    throw std::runtime_error(flag + " must be an unsigned integer");
  }
  if (parsed_value > static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error(flag + " is too large for this platform");
  }
  return static_cast<std::size_t>(parsed_value);
}

std::uint64_t checked_multiply_u64(std::uint64_t left, std::uint64_t right,
                                   const std::string& context) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::runtime_error("integer overflow while calculating " + context);
  }
  return left * right;
}

std::uint64_t metadata_uint(const gguf::ModelInfo& info, const std::string& key) {
  for (const auto& entry : info.metadata) {
    if (entry.key != key) {
      continue;
    }
    if (entry.value_uint.has_value()) {
      return *entry.value_uint;
    }
    if (entry.value_int.has_value() && *entry.value_int >= 0) {
      return static_cast<std::uint64_t>(*entry.value_int);
    }
  }
  return 0;
}

const gguf::TensorInfo* find_tensor_info_if_present(const gguf::ModelInfo& info,
                                                    const std::string& tensor_name) {
  const auto found = std::find_if(info.tensors.begin(), info.tensors.end(),
                                  [&](const auto& tensor) { return tensor.name == tensor_name; });
  return found == info.tensors.end() ? nullptr : &*found;
}

const LayerSubgraphShapeContract* find_subgraph_if_present(const LayerShapeContract& contract,
                                                           const std::string& name) {
  const auto found = std::find_if(contract.subgraphs.begin(), contract.subgraphs.end(),
                                  [&](const auto& subgraph) { return subgraph.name == name; });
  return found == contract.subgraphs.end() ? nullptr : &*found;
}

LayerExecutionPlan build_model_layer_execution_plan(const LoadedCudaModel& model,
                                                    std::uint64_t layer_index) {
  if (model.model_spec.has_value()) {
    return build_layer_execution_plan(model.weight_bindings, *model.model_spec, layer_index);
  }
  return build_layer_execution_plan(model.weight_bindings, layer_index);
}

bool qwen35_hybrid_signature_present(const LoadedCudaModel& model, std::uint64_t layer_index) {
  // The adapter is the source of truth once a model has been lowered.  Keep
  // the tensor-name probe only for synthetic/legacy models that predate the
  // ModelSpec migration.
  if (model.model_spec.has_value()) {
    const auto& spec = *model.model_spec;
    if (layer_index >= spec.blocks.size()) {
      return false;
    }
    const auto& block = spec.blocks[static_cast<std::size_t>(layer_index)];
    return block.kind == cubulate::model::BlockKind::Hybrid && !block.has_key_value_state;
  }
  if (model_architecture(model) != "qwen35" || model.model_info.tensors.empty()) {
    return false;
  }
  const auto prefix = "blk." + std::to_string(layer_index) + ".";
  return find_tensor_info_if_present(model.model_info, prefix + "attn_qkv.weight") != nullptr &&
         find_tensor_info_if_present(model.model_info, prefix + "attn_k.weight") == nullptr &&
         find_tensor_info_if_present(model.model_info, prefix + "attn_v.weight") == nullptr;
}

std::uint64_t model_block_count(const LoadedCudaModel& model) {
  if (model.model_spec.has_value()) {
    return model.model_spec->layer_count;
  }
  return model.plan.block_count;
}

CudaSequenceExecutionContractKind resolve_layer_execution_contract_kind(
    const LoadedCudaModel& model, std::uint64_t layer_index,
    const CudaSequenceExecutionContractKind execution_contract_kind) {
  if (execution_contract_kind != CudaSequenceExecutionContractKind::SessionDecodeAutoRoute) {
    return execution_contract_kind;
  }
  if (qwen35_hybrid_signature_present(model, layer_index)) {
    return CudaSequenceExecutionContractKind::SessionDecodeQwen35Hybrid;
  }
  return CudaSequenceExecutionContractKind::SessionDecodeStandardBlock;
}

std::string validate_dequant_tensor_contract(const gguf::TensorInfo* tensor,
                                             const std::uint64_t expected_element_count,
                                             const char* missing_reason,
                                             const char* shape_reason,
                                             const char* quant_reason) {
  if (tensor == nullptr) {
    return missing_reason;
  }
  const auto element_count = gguf::tensor_element_count(tensor->dimensions, tensor->name);
  if (element_count != expected_element_count) {
    return shape_reason;
  }
  const auto layout = gguf::ggml_type_layout(tensor->ggml_type);
  if (!layout.has_value() || !layout->dequantize_supported) {
    return quant_reason;
  }
  gguf::QuantContractRequest request;
  request.tensor_name = tensor->name;
  request.ggml_type = tensor->ggml_type;
  request.element_count = element_count;
  request.encoded_span_bytes = tensor->logical_size.value_or(tensor->physical_size);
  const auto contract = gguf::validate_quant_contract(request);
  if (!contract.ok) {
    return quant_reason;
  }
  return {};
}

std::string validate_rank2_execution_tensor_contract(
    const LoadedCudaModel& model, const gguf::TensorInfo* tensor, const std::uint64_t expected_rows,
    const std::uint64_t expected_cols, const char* missing_reason, const char* shape_reason,
    const char* quant_reason, const char* cache_reason) {
  const auto validation =
      validate_dequant_tensor_contract(tensor,
                                       checked_multiply_u64(expected_rows, expected_cols,
                                                            "hybrid tensor element count"),
                                       missing_reason, shape_reason, quant_reason);
  if (!validation.empty()) {
    return validation;
  }
  if (tensor->dimensions.size() != 2 || tensor->dimensions[1] != expected_rows ||
      tensor->dimensions[0] != expected_cols) {
    return shape_reason;
  }
  if (!model.options.int8_repack_cache_required) {
    return {};
  }
  try {
    (void)load_int8_rowwise_weight_reference_from_repack_cache(
        model.model_info, model.plan.path, model.options.int8_repack_cache_path, true,
        tensor->name);
  } catch (const std::exception&) {
    return cache_reason;
  }
  return {};
}

struct HybridAttentionContractDiagnostic {
  bool has_attention{};
  bool attention_shape_ready{};
  std::string reason;
};

struct HybridAttentionShapeInputs {
  std::uint64_t conv_kernel{};
  std::uint64_t state_size{};
  std::uint64_t group_count{};
  std::uint64_t time_step_rank{};
  std::uint64_t inner_size{};
  const gguf::TensorInfo* qkv{};
  const gguf::TensorInfo* attn_gate{};
  const gguf::TensorInfo* ssm_alpha{};
  const gguf::TensorInfo* ssm_beta{};
  const gguf::TensorInfo* ssm_out{};
  const gguf::TensorInfo* ssm_a{};
  const gguf::TensorInfo* ssm_dt_bias{};
  const gguf::TensorInfo* ssm_norm{};
  const gguf::TensorInfo* ssm_conv1d{};
};

std::uint64_t concrete_shape_dimension(const cubulate::model::Shape& shape, std::size_t index) {
  if (index >= shape.dimensions.size() || shape.dimensions[index].symbolic) {
    return 0;
  }
  return shape.dimensions[index].value;
}

const cubulate::model::StateSlotSpec* find_model_state_slot(const cubulate::model::ModelSpec& model,
                                                        std::string_view name) {
  const auto found = std::find_if(
      model.state.slots.begin(), model.state.slots.end(),
      [name](const auto& slot) { return slot.name == name; });
  return found == model.state.slots.end() ? nullptr : &*found;
}

const cubulate::model::TensorBinding* find_model_block_tensor(const cubulate::model::BlockSpec& block,
                                                          std::string_view suffix) {
  const auto found = std::find_if(
      block.tensors.begin(), block.tensors.end(), [suffix](const auto& tensor) {
        return tensor.source_name.size() >= suffix.size() &&
               tensor.source_name.substr(tensor.source_name.size() - suffix.size()) == suffix;
      });
  return found == block.tensors.end() ? nullptr : &*found;
}

const gguf::TensorInfo* find_bound_tensor_info(const LoadedCudaModel& model,
                                               const cubulate::model::TensorBinding* binding) {
  return binding == nullptr ? nullptr
                            : find_tensor_info_if_present(model.model_info, binding->source_name);
}

bool build_model_spec_hybrid_inputs(const LoadedCudaModel& model, std::uint64_t layer_index,
                                    HybridAttentionShapeInputs& inputs) {
  if (!model.model_spec.has_value() || layer_index >= model.model_spec->blocks.size()) {
    return false;
  }
  const auto& block = model.model_spec->blocks[static_cast<std::size_t>(layer_index)];
  if (block.kind != cubulate::model::BlockKind::Hybrid || block.has_key_value_state) {
    return false;
  }
  const auto prefix = "layer." + std::to_string(layer_index) + ".";
  const auto* recurrent = find_model_state_slot(*model.model_spec, prefix + "recurrent");
  const auto* convolution = find_model_state_slot(*model.model_spec, prefix + "conv");
  if (recurrent == nullptr || convolution == nullptr || recurrent->shape.dimensions.size() < 4 ||
      convolution->shape.dimensions.size() < 3) {
    return false;
  }
  inputs.group_count = concrete_shape_dimension(recurrent->shape, 1);
  inputs.state_size = concrete_shape_dimension(recurrent->shape, 2);
  inputs.inner_size = concrete_shape_dimension(recurrent->shape, 3);
  inputs.conv_kernel = concrete_shape_dimension(convolution->shape, 2);
  const auto* alpha = find_model_block_tensor(block, "ssm_alpha.weight");
  inputs.time_step_rank = alpha == nullptr ? 0 : concrete_shape_dimension(alpha->shape, 1);
  inputs.qkv = find_bound_tensor_info(model, find_model_block_tensor(block, "attn_qkv.weight"));
  inputs.attn_gate =
      find_bound_tensor_info(model, find_model_block_tensor(block, "attn_gate.weight"));
  inputs.ssm_alpha = find_bound_tensor_info(model, alpha);
  inputs.ssm_beta =
      find_bound_tensor_info(model, find_model_block_tensor(block, "ssm_beta.weight"));
  inputs.ssm_out =
      find_bound_tensor_info(model, find_model_block_tensor(block, "ssm_out.weight"));
  inputs.ssm_a = find_bound_tensor_info(model, find_model_block_tensor(block, "ssm_a"));
  inputs.ssm_dt_bias =
      find_bound_tensor_info(model, find_model_block_tensor(block, "ssm_dt.bias"));
  inputs.ssm_norm =
      find_bound_tensor_info(model, find_model_block_tensor(block, "ssm_norm.weight"));
  inputs.ssm_conv1d =
      find_bound_tensor_info(model, find_model_block_tensor(block, "ssm_conv1d.weight"));
  return inputs.conv_kernel != 0 && inputs.state_size != 0 && inputs.group_count != 0 &&
         inputs.time_step_rank != 0 && inputs.inner_size != 0;
}

HybridAttentionContractDiagnostic build_qwen35_hybrid_attention_contract_diagnostic(
    const LoadedCudaModel& model, std::uint64_t layer_index, std::uint64_t hidden_size) {
  HybridAttentionContractDiagnostic diagnostic;
  HybridAttentionShapeInputs inputs;
  const bool model_spec_inputs = build_model_spec_hybrid_inputs(model, layer_index, inputs);
  if (!model_spec_inputs) {
    // Once an adapter has produced a ModelSpec, an incomplete state contract
    // is a model-lowering error.  Do not silently re-open qwen35.* metadata;
    // that would make the supposedly format-neutral runtime depend on the
    // source format again.
    if (model.model_spec.has_value()) {
      diagnostic.reason = "model_spec_hybrid_state_not_ready";
      return diagnostic;
    }
    if (model_architecture(model) != "qwen35" || model.model_info.tensors.empty()) {
      diagnostic.reason = "missing_qwen35_model_info";
      return diagnostic;
    }
    inputs.conv_kernel = metadata_uint(model.model_info, "qwen35.ssm.conv_kernel");
    inputs.state_size = metadata_uint(model.model_info, "qwen35.ssm.state_size");
    inputs.group_count = metadata_uint(model.model_info, "qwen35.ssm.group_count");
    inputs.time_step_rank = metadata_uint(model.model_info, "qwen35.ssm.time_step_rank");
    inputs.inner_size = metadata_uint(model.model_info, "qwen35.ssm.inner_size");
  }

  const auto conv_kernel = inputs.conv_kernel;
  const auto state_size = inputs.state_size;
  const auto group_count = inputs.group_count;
  const auto time_step_rank = inputs.time_step_rank;
  const auto inner_size = inputs.inner_size;
  if (conv_kernel == 0 || state_size == 0 || group_count == 0 || time_step_rank == 0 ||
      inner_size == 0) {
    diagnostic.reason = "missing_ssm_metadata";
    return diagnostic;
  }
  if (inner_size % time_step_rank != 0 || inner_size / time_step_rank != state_size) {
    diagnostic.reason = "ssm_metadata_mismatch";
    return diagnostic;
  }

  const auto qk_rows =
      checked_multiply_u64(group_count, state_size, "qwen35 hybrid qk rows");
  const auto conv_channel_count =
      checked_add_u64(inner_size,
                      checked_multiply_u64(2, qk_rows, "qwen35 hybrid qkv rows"),
                      "qwen35 hybrid conv channel count");
  const auto prefix = "blk." + std::to_string(layer_index) + ".";
  const auto bound_or_legacy_tensor = [&](const gguf::TensorInfo* bound,
                                          const std::string& legacy_name) {
    if (bound != nullptr || model.model_spec.has_value()) {
      return bound;
    }
    return find_tensor_info_if_present(model.model_info, legacy_name);
  };
  const auto* qkv = bound_or_legacy_tensor(inputs.qkv, prefix + "attn_qkv.weight");
  const auto* attn_gate =
      bound_or_legacy_tensor(inputs.attn_gate, prefix + "attn_gate.weight");
  const auto* ssm_alpha =
      bound_or_legacy_tensor(inputs.ssm_alpha, prefix + "ssm_alpha.weight");
  const auto* ssm_beta = bound_or_legacy_tensor(inputs.ssm_beta, prefix + "ssm_beta.weight");
  const auto* ssm_out = bound_or_legacy_tensor(inputs.ssm_out, prefix + "ssm_out.weight");

  diagnostic.has_attention = qkv != nullptr || attn_gate != nullptr || ssm_alpha != nullptr ||
                             ssm_beta != nullptr || ssm_out != nullptr;

  if (const auto reason = validate_rank2_execution_tensor_contract(
          model, qkv, conv_channel_count, hidden_size, "missing_attn_qkv",
          "attn_qkv_shape_not_ready", "attn_qkv_quant_contract_not_ready",
          "attn_qkv_cache_not_ready");
      !reason.empty()) {
    diagnostic.reason = reason;
    return diagnostic;
  }
  if (const auto reason = validate_rank2_execution_tensor_contract(
          model, attn_gate, inner_size, hidden_size, "missing_attn_gate",
          "attn_gate_shape_not_ready", "attn_gate_quant_contract_not_ready",
          "attn_gate_cache_not_ready");
      !reason.empty()) {
    diagnostic.reason = reason;
    return diagnostic;
  }
  if (const auto reason = validate_rank2_execution_tensor_contract(
          model, ssm_alpha, time_step_rank, hidden_size, "missing_ssm_alpha",
          "ssm_alpha_shape_not_ready", "ssm_alpha_quant_contract_not_ready",
          "ssm_alpha_cache_not_ready");
      !reason.empty()) {
    diagnostic.reason = reason;
    return diagnostic;
  }
  if (const auto reason = validate_rank2_execution_tensor_contract(
          model, ssm_beta, time_step_rank, hidden_size, "missing_ssm_beta",
          "ssm_beta_shape_not_ready", "ssm_beta_quant_contract_not_ready",
          "ssm_beta_cache_not_ready");
      !reason.empty()) {
    diagnostic.reason = reason;
    return diagnostic;
  }
  if (const auto reason = validate_rank2_execution_tensor_contract(
          model, ssm_out, hidden_size, inner_size, "missing_ssm_out",
          "ssm_out_shape_not_ready", "ssm_out_quant_contract_not_ready",
          "ssm_out_cache_not_ready");
      !reason.empty()) {
    diagnostic.reason = reason;
    return diagnostic;
  }

  const auto* ssm_a = bound_or_legacy_tensor(inputs.ssm_a, prefix + "ssm_a");
  const auto* ssm_dt_bias =
      bound_or_legacy_tensor(inputs.ssm_dt_bias, prefix + "ssm_dt.bias");
  const auto* ssm_norm =
      bound_or_legacy_tensor(inputs.ssm_norm, prefix + "ssm_norm.weight");
  const auto* ssm_conv1d =
      bound_or_legacy_tensor(inputs.ssm_conv1d, prefix + "ssm_conv1d.weight");

  if (const auto reason = validate_dequant_tensor_contract(
          ssm_a, time_step_rank,
          "missing_ssm_a", "ssm_a_shape_not_ready", "ssm_a_quant_contract_not_ready");
      !reason.empty()) {
    diagnostic.reason = reason;
    return diagnostic;
  }
  if (const auto reason = validate_dequant_tensor_contract(
          ssm_dt_bias, time_step_rank, "missing_ssm_dt_bias", "ssm_dt_bias_shape_not_ready",
          "ssm_dt_bias_quant_contract_not_ready");
      !reason.empty()) {
    diagnostic.reason = reason;
    return diagnostic;
  }
  if (const auto reason = validate_dequant_tensor_contract(
          ssm_norm, state_size,
          "missing_ssm_norm", "ssm_norm_shape_not_ready",
          "ssm_norm_quant_contract_not_ready");
      !reason.empty()) {
    diagnostic.reason = reason;
    return diagnostic;
  }
  if (const auto reason = validate_dequant_tensor_contract(
          ssm_conv1d,
          checked_multiply_u64(conv_kernel, conv_channel_count,
                               "qwen35 hybrid ssm_conv1d element count"),
          "missing_ssm_conv1d", "ssm_conv1d_shape_not_ready",
          "ssm_conv1d_quant_contract_not_ready");
      !reason.empty()) {
    diagnostic.reason = reason;
    return diagnostic;
  }

  diagnostic.attention_shape_ready = diagnostic.has_attention;
  return diagnostic;
}

std::string ready_contract_label(const CudaSequenceExecutionContractKind execution_contract_kind) {
  switch (execution_contract_kind) {
    case CudaSequenceExecutionContractKind::LegacyShortconvFfn:
      return "shortconv+FFN layers";
    case CudaSequenceExecutionContractKind::SessionDecodeStandardBlock:
      return "norm+attention+FFN layers";
    case CudaSequenceExecutionContractKind::SessionDecodeQwen35Hybrid:
      return "qwen35 hybrid layers";
    case CudaSequenceExecutionContractKind::SessionDecodeAutoRoute:
      return "session-decode layers";
  }
  return "layers";
}

std::string build_contract_block_reason(
    const LayerExecutionPlan& preview_plan, const LayerShapeContract& preview_contract,
    const CudaSequenceExecutionContractKind execution_contract_kind,
    const std::string& hybrid_attention_reason) {
  switch (execution_contract_kind) {
    case CudaSequenceExecutionContractKind::LegacyShortconvFfn:
      if (!preview_contract.has_shortconv) {
        return "missing_shortconv";
      }
      if (!preview_contract.shortconv_shape_ready) {
        return "shortconv_shape_not_ready";
      }
      if (!preview_contract.has_ffn) {
        return "missing_ffn";
      }
      if (!preview_contract.ffn_shape_ready) {
        return "ffn_shape_not_ready";
      }
      if (!preview_contract.hidden_size_ready || preview_contract.hidden_size == 0) {
        return "hidden_size_not_ready";
      }
      if (!preview_plan.ready || !preview_contract.binding_ready) {
        return "binding_not_ready";
      }
      return {};
    case CudaSequenceExecutionContractKind::SessionDecodeStandardBlock:
    case CudaSequenceExecutionContractKind::SessionDecodeAutoRoute:
      if (!preview_contract.has_norm) {
        return "missing_norm";
      }
      if (!preview_contract.norm_shape_ready) {
        return "norm_shape_not_ready";
      }
      if (!preview_contract.has_attention) {
        return "missing_attention";
      }
      if (!preview_contract.attention_shape_ready) {
        return "attention_shape_not_ready";
      }
      if (!preview_contract.has_ffn) {
        return "missing_ffn";
      }
      if (!preview_contract.ffn_shape_ready) {
        return "ffn_shape_not_ready";
      }
      if (!preview_contract.hidden_size_ready || preview_contract.hidden_size == 0) {
        return "hidden_size_not_ready";
      }
      if (!preview_plan.ready || !preview_contract.binding_ready) {
        return "binding_not_ready";
      }
      return {};
    case CudaSequenceExecutionContractKind::SessionDecodeQwen35Hybrid: {
      const auto* norm = find_subgraph_if_present(preview_contract, "norm");
      const auto* ffn = find_subgraph_if_present(preview_contract, "ffn");
      if (!preview_contract.has_norm) {
        return "missing_norm";
      }
      if (!preview_contract.norm_shape_ready) {
        return "norm_shape_not_ready";
      }
      if (!preview_contract.has_ffn) {
        return "missing_ffn";
      }
      if (!preview_contract.ffn_shape_ready) {
        return "ffn_shape_not_ready";
      }
      if (!preview_contract.hidden_size_ready || preview_contract.hidden_size == 0) {
        return "hidden_size_not_ready";
      }
      if (norm == nullptr || !norm->binding_ready || ffn == nullptr || !ffn->binding_ready) {
        return "binding_not_ready";
      }
      if (!hybrid_attention_reason.empty()) {
        return hybrid_attention_reason;
      }
      return {};
    }
  }
  return "unsupported_execution_contract";
}

}  // namespace

const char* cuda_sequence_execution_contract_kind_name(
    const CudaSequenceExecutionContractKind kind) {
  switch (kind) {
    case CudaSequenceExecutionContractKind::LegacyShortconvFfn:
      return "legacy_shortconv_ffn";
    case CudaSequenceExecutionContractKind::SessionDecodeStandardBlock:
      return "session_decode_standard_block";
    case CudaSequenceExecutionContractKind::SessionDecodeQwen35Hybrid:
      return "session_decode_qwen35_hybrid";
    case CudaSequenceExecutionContractKind::SessionDecodeAutoRoute:
      return "session_decode_autoroute";
  }
  return "unknown";
}

CudaSequenceLayerContractDiagnostic build_cuda_sequence_layer_contract_diagnostic(
    const LoadedCudaModel& model, std::uint64_t layer_index,
    const CudaSequenceExecutionContractKind execution_contract_kind) {
  const auto preview_plan = build_model_layer_execution_plan(model, layer_index);
  const auto preview_contract = build_layer_shape_contract(preview_plan);
  const auto resolved_execution_contract_kind =
      resolve_layer_execution_contract_kind(model, layer_index, execution_contract_kind);
  CudaSequenceLayerContractDiagnostic diagnostic;
  diagnostic.execution_contract_kind = resolved_execution_contract_kind;
  diagnostic.layer_index = layer_index;
  diagnostic.hidden_size = preview_contract.hidden_size;
  diagnostic.ffn_intermediate_size = preview_contract.ffn_intermediate_size;
  diagnostic.shortconv_projection_size = preview_contract.shortconv_projection_size;
  diagnostic.shortconv_channel_size = preview_contract.shortconv_channel_size;
  diagnostic.shortconv_kernel_size = preview_contract.shortconv_kernel_size;
  diagnostic.binding_ready = preview_contract.binding_ready;
  diagnostic.hidden_size_ready = preview_contract.hidden_size_ready;
  diagnostic.has_norm = preview_contract.has_norm;
  diagnostic.norm_shape_ready = preview_contract.norm_shape_ready;
  diagnostic.has_attention = preview_contract.has_attention;
  diagnostic.attention_shape_ready = preview_contract.attention_shape_ready;
  diagnostic.has_shortconv = preview_contract.has_shortconv;
  diagnostic.shortconv_shape_ready = preview_contract.shortconv_shape_ready;
  diagnostic.has_ffn = preview_contract.has_ffn;
  diagnostic.ffn_shape_ready = preview_contract.ffn_shape_ready;
  std::string hybrid_attention_reason;
  if (resolved_execution_contract_kind ==
      CudaSequenceExecutionContractKind::SessionDecodeQwen35Hybrid) {
    const auto hybrid_attention = build_qwen35_hybrid_attention_contract_diagnostic(
        model, layer_index, preview_contract.hidden_size);
    const auto* norm = find_subgraph_if_present(preview_contract, "norm");
    const auto* ffn = find_subgraph_if_present(preview_contract, "ffn");
    diagnostic.binding_ready = norm != nullptr && norm->binding_ready && ffn != nullptr &&
                               ffn->binding_ready;
    diagnostic.has_attention = hybrid_attention.has_attention;
    diagnostic.attention_shape_ready = hybrid_attention.attention_shape_ready;
    hybrid_attention_reason = hybrid_attention.reason;
  }
  diagnostic.reason = build_contract_block_reason(preview_plan, preview_contract,
                                                  resolved_execution_contract_kind,
                                                  hybrid_attention_reason);
  if (!diagnostic.reason.empty()) {
    return diagnostic;
  }
  diagnostic.executable = true;
  return diagnostic;
}

CudaSequenceExecutableRangePlan plan_cuda_sequence_executable_range(
    const LoadedCudaModel& model, std::uint64_t layer_start, std::size_t requested_layer_count,
    const std::string& context,
    const CudaSequenceExecutionContractKind execution_contract_kind) {
  if (requested_layer_count == 0) {
    throw std::runtime_error(context + " executable range requires a positive layer count");
  }
  const auto available_block_count = model_block_count(model);
  if (available_block_count == 0 ||
      (!model.model_spec.has_value() && !model.plan.block_count_ready)) {
    throw std::runtime_error(context +
                             " executable range requires model block_count metadata");
  }

  const auto requested_layer_count_u64 = static_cast<std::uint64_t>(requested_layer_count);
  if (requested_layer_count_u64 != requested_layer_count) {
    throw std::runtime_error(context + " requested layer count is too large");
  }
  if (layer_start >= available_block_count) {
    throw std::runtime_error(context + " --layer-start is outside model block range");
  }
  const auto requested_layer_end_exclusive =
      checked_add_u64(layer_start, requested_layer_count_u64, context);
  if (requested_layer_end_exclusive > available_block_count) {
    throw std::runtime_error(context + " requested layer range exceeds model block_count");
  }

  CudaSequenceExecutableRangePlan plan;
  plan.execution_contract_kind = execution_contract_kind;
  plan.model_block_count = available_block_count;
  plan.layer_start = layer_start;
  plan.requested_layer_count = requested_layer_count;
  plan.requested_layer_end_exclusive = requested_layer_end_exclusive;
  plan.layer_range_valid = true;
  plan.executable_layer_end_exclusive = layer_start;
  plan.layer_contracts.reserve(requested_layer_count);

  bool executable_prefix_blocked = false;
  for (std::uint64_t layer_index = layer_start; layer_index < requested_layer_end_exclusive;
       ++layer_index) {
    auto diagnostic = build_cuda_sequence_layer_contract_diagnostic(
        model, layer_index, execution_contract_kind);
    if (!diagnostic.executable) {
      if (!plan.first_unexecutable_layer_index.has_value()) {
        plan.first_unexecutable_layer_index = layer_index;
        plan.first_unexecutable_layer_reason = diagnostic.reason;
      }
      executable_prefix_blocked = true;
    }
    if (diagnostic.executable && !executable_prefix_blocked) {
      ++plan.executable_layer_count;
      plan.executable_layer_end_exclusive = layer_index + 1;
    }
    plan.layer_contracts.push_back(std::move(diagnostic));
  }
  plan.all_requested_layers_executable =
      plan.executable_layer_count == plan.requested_layer_count;
  return plan;
}

CudaSequenceLayerCountResolution resolve_cuda_sequence_layer_count(
    const LoadedCudaModel& model, std::uint64_t layer_start,
    const std::string& requested_layer_count, const std::string& context,
    const CudaSequenceExecutionContractKind execution_contract_kind) {
  const auto layer_count_auto = requested_layer_count == "auto";
  const auto layer_count_ready = requested_layer_count == "ready";
  auto layer_count = (layer_count_auto || layer_count_ready)
                         ? std::size_t{0}
                         : parse_layer_count_value(requested_layer_count, "--layer-count");
  if (!layer_count_auto && !layer_count_ready && layer_count == 0) {
    throw std::runtime_error(context + " --layer-count must be greater than zero");
  }

  std::size_t executable_scan_layer_count = layer_count;
  if (layer_count_auto || layer_count_ready) {
    if (!model.plan.block_count_ready || model.plan.block_count == 0) {
      throw std::runtime_error(context +
                               " --layer-count auto/ready requires model block_count metadata");
    }
    if (layer_start >= model.plan.block_count) {
      throw std::runtime_error(context + " --layer-start is outside model block range");
    }
    executable_scan_layer_count =
        checked_size_from_u64(model.plan.block_count - layer_start,
                              context + " executable scan layer count");
  }

  CudaSequenceLayerCountResolution resolution;
  resolution.execution_contract_kind = execution_contract_kind;
  resolution.requested_layer_count = requested_layer_count;
  resolution.executable_range =
      plan_cuda_sequence_executable_range(model, layer_start, executable_scan_layer_count,
                                          context, execution_contract_kind);
  resolution.layer_contract_range = resolution.executable_range;
  resolution.resolved_layer_count = layer_count;
  if (layer_count_ready) {
    resolution.layer_count_source = "runtime_contract";
    if (resolution.executable_range.executable_layer_count == 0) {
      throw std::runtime_error(context + " --layer-count ready found no executable " +
                               ready_contract_label(execution_contract_kind));
    }
    resolution.resolved_layer_count = resolution.executable_range.executable_layer_count;
    resolution.executable_range =
        plan_cuda_sequence_executable_range(model, layer_start, resolution.resolved_layer_count,
                                            context, execution_contract_kind);
  } else if (layer_count_auto) {
    resolution.layer_count_source = "model_metadata";
    if (executable_scan_layer_count == 0) {
      throw std::runtime_error(context + " --layer-count auto resolved to zero");
    }
    resolution.resolved_layer_count = executable_scan_layer_count;
  }
  return resolution;
}

}  // namespace cubulate::runtime
