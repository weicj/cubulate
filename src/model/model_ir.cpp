#include "cubulate/model/model_ir.hpp"

#include "cubulate/model/qwen35_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "cubulate/model/architecture_adapter.hpp"

namespace cubulate::model {
namespace {

template <typename Enum>
std::string_view unknown_enum_name(Enum) noexcept {
  return "unknown";
}

void add_issue(ValidationResult& result, std::string code, std::string message) {
  result.issues.push_back(ValidationIssue{std::move(code), std::move(message)});
}

void append_json_string(std::string& output, std::string_view value) {
  output.push_back('"');
  for (const auto character : value) {
    switch (character) {
      case '"':
        output += "\\\"";
        break;
      case '\\':
        output += "\\\\";
        break;
      case '\n':
        output += "\\n";
        break;
      case '\r':
        output += "\\r";
        break;
      case '\t':
        output += "\\t";
        break;
      default:
        if (static_cast<unsigned char>(character) < 0x20U) {
          std::ostringstream escaped;
          escaped << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                  << static_cast<unsigned int>(static_cast<unsigned char>(character));
          output += escaped.str();
        } else {
          output.push_back(character);
        }
        break;
    }
  }
  output.push_back('"');
}

void append_json_bool(std::string& output, bool value) { output += value ? "true" : "false"; }

void append_json_float(std::string& output, float value) {
  std::ostringstream encoded;
  encoded << std::setprecision(std::numeric_limits<float>::max_digits10) << std::defaultfloat
          << value;
  output += encoded.str();
}

void append_json_shape_dim(std::string& output, const ShapeDim& dimension) {
  output += "{";
  output += "\"symbolic\":";
  append_json_bool(output, dimension.symbolic);
  output += ",\"value\":" + std::to_string(dimension.value);
  output += ",\"symbol\":";
  append_json_string(output, dimension.symbol);
  output += "}";
}

void append_json_shape(std::string& output, const Shape& shape) {
  output += "[";
  for (std::size_t index = 0; index < shape.dimensions.size(); ++index) {
    if (index != 0) {
      output.push_back(',');
    }
    append_json_shape_dim(output, shape.dimensions[index]);
  }
  output += "]";
}

void append_json_roles(std::string& output, const std::vector<TensorRole>& roles) {
  output += "[";
  for (std::size_t index = 0; index < roles.size(); ++index) {
    if (index != 0) {
      output.push_back(',');
    }
    append_json_string(output, tensor_role_name(roles[index]));
  }
  output += "]";
}

void append_json_strings(std::string& output, const std::vector<std::string>& values) {
  output += "[";
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) {
      output.push_back(',');
    }
    append_json_string(output, values[index]);
  }
  output += "]";
}

void append_json_tensor_binding(std::string& output, const TensorBinding& tensor) {
  output += "{\"role\":";
  append_json_string(output, tensor_role_name(tensor.role));
  output += ",\"source_name\":";
  append_json_string(output, tensor.source_name);
  output += ",\"shape\":";
  append_json_shape(output, tensor.shape);
  output += ",\"dtype\":";
  append_json_string(output, data_type_name(tensor.dtype));
  output += ",\"block_index\":";
  if (tensor.block_index.has_value()) {
    output += std::to_string(*tensor.block_index);
  } else {
    output += "null";
  }
  output += ",\"optional\":";
  append_json_bool(output, tensor.optional);
  output += "}";
}

void append_json_node(std::string& output, const NodeSpec& node) {
  output += "{\"kind\":";
  append_json_string(output, node_kind_name(node.kind));
  output += ",\"name\":";
  append_json_string(output, node.name);
  output += ",\"weight_roles\":";
  append_json_roles(output, node.weight_roles);
  output += ",\"state_reads\":";
  append_json_strings(output, node.state_reads);
  output += ",\"state_writes\":";
  append_json_strings(output, node.state_writes);
  output += ",\"optional\":";
  append_json_bool(output, node.optional);
  output += "}";
}

void append_json_block(std::string& output, const BlockSpec& block) {
  output += "{\"index\":" + std::to_string(block.index);
  output += ",\"kind\":";
  append_json_string(output, block_kind_name(block.kind));
  output += ",\"attention_head_count\":" + std::to_string(block.attention_head_count);
  output += ",\"key_value_head_count\":" + std::to_string(block.key_value_head_count);
  output += ",\"key_head_dim\":" + std::to_string(block.key_head_dim);
  output += ",\"value_head_dim\":" + std::to_string(block.value_head_dim);
  output += ",\"has_key_value_state\":";
  append_json_bool(output, block.has_key_value_state);
  output += ",\"nodes\":[";
  for (std::size_t index = 0; index < block.nodes.size(); ++index) {
    if (index != 0) {
      output.push_back(',');
    }
    append_json_node(output, block.nodes[index]);
  }
  output += "],\"tensors\":[";
  for (std::size_t index = 0; index < block.tensors.size(); ++index) {
    if (index != 0) {
      output.push_back(',');
    }
    append_json_tensor_binding(output, block.tensors[index]);
  }
  output += "]}";
}

void append_json_state_slot(std::string& output, const StateSlotSpec& slot) {
  output += "{\"name\":";
  append_json_string(output, slot.name);
  output += ",\"kind\":";
  append_json_string(output, state_slot_kind_name(slot.kind));
  output += ",\"shape\":";
  append_json_shape(output, slot.shape);
  output += ",\"dtype\":";
  append_json_string(output, data_type_name(slot.dtype));
  output += ",\"quantized\":";
  append_json_bool(output, slot.quantized);
  output += ",\"quantization_group_size\":" + std::to_string(slot.quantization_group_size);
  output += ",\"supports_prefix_cache\":";
  append_json_bool(output, slot.supports_prefix_cache);
  output += ",\"supports_rollback\":";
  append_json_bool(output, slot.supports_rollback);
  output += "}";
}

void append_json_mtp(std::string& output, const MtpSpec& mtp) {
  output += "{\"enabled\":";
  append_json_bool(output, mtp.enabled);
  output += ",\"draft_head_count\":" + std::to_string(mtp.draft_head_count);
  output += ",\"proposal_length\":" + std::to_string(mtp.proposal_length);
  output += ",\"vocabulary_size\":" + std::to_string(mtp.vocabulary_size);
  output += ",\"shares_embedding\":";
  append_json_bool(output, mtp.shares_embedding);
  output += ",\"supports_rollback\":";
  append_json_bool(output, mtp.supports_rollback);
  output += ",\"hidden_state_sources\":";
  append_json_strings(output, mtp.hidden_state_sources);
  output += "}";
}

void append_json_rope(std::string& output, const RopeSpec& rope) {
  output += "{\"dimension_count\":" + std::to_string(rope.dimension_count);
  output += ",\"frequency_base\":";
  std::ostringstream frequency;
  frequency.imbue(std::locale::classic());
  frequency << std::setprecision(std::numeric_limits<double>::max_digits10)
            << rope.frequency_base;
  output += frequency.str();
  output += ",\"dimension_sections\":[";
  for (std::size_t index = 0; index < rope.dimension_sections.size(); ++index) {
    if (index != 0) {
      output.push_back(',');
    }
    output += std::to_string(rope.dimension_sections[index]);
  }
  output += "]}";
}

void append_json_quantization(std::string& output, const QuantSpec& quantization) {
  output += "{\"scheme\":";
  append_json_string(output, quantization.scheme);
  output += ",\"weight_bits\":" + std::to_string(quantization.weight_bits);
  output += ",\"activation_bits\":" + std::to_string(quantization.activation_bits);
  output += ",\"kv_cache_bits\":" + std::to_string(quantization.kv_cache_bits);
  output += ",\"weight_granularity\":";
  append_json_string(output,
                    quantization_granularity_name(quantization.weight_granularity));
  output += ",\"group_size\":" + std::to_string(quantization.group_size);
  output += ",\"symmetric\":";
  append_json_bool(output, quantization.symmetric);
  output += ",\"weight_bit_options\":[";
  for (std::size_t index = 0; index < quantization.weight_bit_options.size(); ++index) {
    if (index != 0) {
      output.push_back(',');
    }
    output += std::to_string(quantization.weight_bit_options[index]);
  }
  output += "]";
  output += "}";
}

void append_json_artifact(std::string& output, const ArtifactIdentity& artifact) {
  output += "{\"format\":";
  append_json_string(output, artifact.format);
  output += ",\"schema_version\":" + std::to_string(artifact.schema_version);
  output += ",\"producer\":";
  append_json_string(output, artifact.producer);
  output += ",\"source_contract_fingerprint_algorithm\":";
  append_json_string(output, artifact.source_contract_fingerprint_algorithm);
  output += ",\"source_contract_fingerprint\":";
  append_json_string(output, artifact.source_contract_fingerprint);
  output += "}";
}

void validate_shape(ValidationResult& result, const Shape& shape, std::string_view context) {
  for (std::size_t index = 0; index < shape.dimensions.size(); ++index) {
    const auto& dimension = shape.dimensions[index];
    if (!dimension.valid()) {
      add_issue(result, "invalid_shape_dimension",
                std::string(context) + " dimension " + std::to_string(index) + " is invalid");
    }
  }
}

void validate_tensor_bindings(ValidationResult& result, const std::vector<TensorBinding>& tensors,
                              std::string_view context) {
  for (std::size_t index = 0; index < tensors.size(); ++index) {
    const auto& tensor = tensors[index];
    const auto prefix = std::string(context) + " tensor " + std::to_string(index);
    if (tensor.role == TensorRole::Unknown) {
      add_issue(result, "unknown_tensor_role", prefix + " has an unknown role");
    }
    if (tensor.source_name.empty()) {
      add_issue(result, "missing_tensor_source", prefix + " has no source name");
    }
    if (tensor.dtype == DataType::Unknown) {
      add_issue(result, "unknown_tensor_dtype", prefix + " has an unknown dtype");
    }
    if (!tensor.shape.valid()) {
      add_issue(result, "invalid_tensor_shape", prefix + " has an invalid shape");
    }
    validate_shape(result, tensor.shape, prefix);
  }
}

}  // namespace

ShapeDim ShapeDim::constant(std::uint64_t dimension_value) {
  ShapeDim dimension;
  dimension.value = dimension_value;
  return dimension;
}

ShapeDim ShapeDim::named(std::string dimension_symbol) {
  ShapeDim dimension;
  dimension.symbolic = true;
  dimension.symbol = std::move(dimension_symbol);
  return dimension;
}

bool ShapeDim::valid() const noexcept {
  return symbolic ? value == 0 && !symbol.empty() : value > 0 && symbol.empty();
}

bool Shape::valid() const noexcept {
  return std::all_of(dimensions.begin(), dimensions.end(),
                     [](const ShapeDim& dimension) { return dimension.valid(); });
}

std::string_view data_type_name(DataType type) noexcept {
  switch (type) {
    case DataType::Unknown:
      return "unknown";
    case DataType::F32:
      return "f32";
    case DataType::F16:
      return "f16";
    case DataType::BF16:
      return "bf16";
    case DataType::I8:
      return "i8";
    case DataType::I4:
      return "i4";
  }
  return unknown_enum_name(type);
}

std::string_view tensor_role_name(TensorRole role) noexcept {
  switch (role) {
    case TensorRole::Unknown:
      return "unknown";
    case TensorRole::TokenEmbedding:
      return "token_embedding";
    case TensorRole::OutputProjection:
      return "output_projection";
    case TensorRole::OutputNorm:
      return "output_norm";
    case TensorRole::AttentionNorm:
      return "attention_norm";
    case TensorRole::AttentionQ:
      return "attention_q";
    case TensorRole::AttentionK:
      return "attention_k";
    case TensorRole::AttentionV:
      return "attention_v";
    case TensorRole::AttentionQkv:
      return "attention_qkv";
    case TensorRole::AttentionQNorm:
      return "attention_q_norm";
    case TensorRole::AttentionKNorm:
      return "attention_k_norm";
    case TensorRole::AttentionOutput:
      return "attention_output";
    case TensorRole::FfnNorm:
      return "ffn_norm";
    case TensorRole::FfnGate:
      return "ffn_gate";
    case TensorRole::FfnUp:
      return "ffn_up";
    case TensorRole::FfnDown:
      return "ffn_down";
    case TensorRole::MoEGate:
      return "moe_gate";
    case TensorRole::MoEExpertGate:
      return "moe_expert_gate";
    case TensorRole::MoEExpertUp:
      return "moe_expert_up";
    case TensorRole::MoEExpertDown:
      return "moe_expert_down";
    case TensorRole::ShortconvInput:
      return "shortconv_input";
    case TensorRole::ShortconvKernel:
      return "shortconv_kernel";
    case TensorRole::ShortconvOutput:
      return "shortconv_output";
    case TensorRole::SsmAlpha:
      return "ssm_alpha";
    case TensorRole::SsmBeta:
      return "ssm_beta";
    case TensorRole::SsmOutput:
      return "ssm_output";
    case TensorRole::MtpEmbedding:
      return "mtp_embedding";
    case TensorRole::MtpOutput:
      return "mtp_output";
    case TensorRole::Auxiliary:
      return "auxiliary";
  }
  return unknown_enum_name(role);
}

std::string_view node_kind_name(NodeKind kind) noexcept {
  switch (kind) {
    case NodeKind::Embedding:
      return "embedding";
    case NodeKind::Norm:
      return "norm";
    case NodeKind::Linear:
      return "linear";
    case NodeKind::QkvProjection:
      return "qkv_projection";
    case NodeKind::RotaryEmbedding:
      return "rotary_embedding";
    case NodeKind::Attention:
      return "attention";
    case NodeKind::Ffn:
      return "ffn";
    case NodeKind::MoE:
      return "moe";
    case NodeKind::Conv1d:
      return "conv1d";
    case NodeKind::Ssm:
      return "ssm";
    case NodeKind::ResidualAdd:
      return "residual_add";
    case NodeKind::OutputNorm:
      return "output_norm";
    case NodeKind::Logits:
      return "logits";
    case NodeKind::MtpHead:
      return "mtp_head";
  }
  return unknown_enum_name(kind);
}

std::string_view block_kind_name(BlockKind kind) noexcept {
  switch (kind) {
    case BlockKind::Standard:
      return "standard";
    case BlockKind::Attention:
      return "attention";
    case BlockKind::Recurrent:
      return "recurrent";
    case BlockKind::Hybrid:
      return "hybrid";
    case BlockKind::MoE:
      return "moe";
    case BlockKind::Custom:
      return "custom";
  }
  return unknown_enum_name(kind);
}

std::string_view state_slot_kind_name(StateSlotKind kind) noexcept {
  switch (kind) {
    case StateSlotKind::KeyValue:
      return "key_value";
    case StateSlotKind::SlidingWindowKeyValue:
      return "sliding_window_key_value";
    case StateSlotKind::Recurrent:
      return "recurrent";
    case StateSlotKind::Convolution:
      return "convolution";
    case StateSlotKind::Mtp:
      return "mtp";
  }
  return unknown_enum_name(kind);
}

std::string_view quantization_granularity_name(
    QuantizationGranularity granularity) noexcept {
  switch (granularity) {
    case QuantizationGranularity::Unknown:
      return "unknown";
    case QuantizationGranularity::PerTensor:
      return "per_tensor";
    case QuantizationGranularity::PerChannel:
      return "per_channel";
    case QuantizationGranularity::PerGroup:
      return "per_group";
    case QuantizationGranularity::Block:
      return "block";
  }
  return unknown_enum_name(granularity);
}

ValidationResult ModelSpec::validate() const {
  ValidationResult result;
  if (architecture.empty()) {
    add_issue(result, "missing_architecture", "architecture must not be empty");
  }
  if (family.empty()) {
    add_issue(result, "missing_family", "family must not be empty");
  }
  if (vocabulary_size == 0 || hidden_size == 0 || layer_count == 0 ||
      attention_head_count == 0 || key_value_head_count == 0 || head_dim == 0 ||
      context_length == 0) {
    add_issue(result, "invalid_model_dimensions", "model dimensions must be non-zero");
  }
  if (attention_head_count != 0 && key_value_head_count != 0 &&
      (key_value_head_count > attention_head_count ||
       attention_head_count % key_value_head_count != 0)) {
    add_issue(result, "invalid_head_mapping", "attention heads must be divisible by KV heads");
  }
  if (hidden_size != 0 && head_dim != 0 && attention_head_count != 0) {
    const bool head_product_overflow =
        head_dim > std::numeric_limits<std::uint64_t>::max() / attention_head_count;
    if (head_product_overflow || hidden_size != attention_head_count * head_dim) {
      add_issue(result, "hidden_head_mismatch",
                "hidden size must equal head count times head dim");
    }
  }
  if (rms_norm_epsilon.has_value() &&
      (!std::isfinite(*rms_norm_epsilon) || *rms_norm_epsilon <= 0.0F)) {
    add_issue(result, "invalid_rms_norm_epsilon",
              "RMSNorm epsilon must be finite and greater than zero");
  }
  if (blocks.size() != layer_count) {
    add_issue(result, "block_count_mismatch", "block list size must equal layer count");
  }
  for (std::size_t position = 0; position < blocks.size(); ++position) {
    const auto& block = blocks[position];
    if (block.index != position) {
      add_issue(result, "non_contiguous_block_index",
                "block indices must be contiguous and begin at zero");
    }
    if (block.nodes.empty()) {
      add_issue(result, "empty_block", "model blocks must contain at least one node");
    }
    if (block.has_key_value_state) {
      if (block.attention_head_count == 0 || block.key_value_head_count == 0 ||
          block.key_head_dim == 0 || block.value_head_dim == 0) {
        add_issue(result, "invalid_block_kv_contract",
                  "KV blocks require non-zero attention heads, KV heads, and head dimensions");
      } else if (block.key_value_head_count > block.attention_head_count ||
                 block.attention_head_count % block.key_value_head_count != 0) {
        add_issue(result, "invalid_block_head_mapping",
                  "block attention heads must be divisible by KV heads");
      } else if (block.key_head_dim != block.value_head_dim) {
        add_issue(result, "invalid_block_kv_dimensions",
                  "block key and value head dimensions must match");
      }
    }
    std::vector<std::string> node_names;
    for (const auto& node : block.nodes) {
      if (node.name.empty()) {
        add_issue(result, "missing_node_name", "block node name must not be empty");
      }
      if (std::find(node_names.begin(), node_names.end(), node.name) != node_names.end()) {
        add_issue(result, "duplicate_node_name", "node names must be unique within a block");
      }
      node_names.push_back(node.name);
      for (const auto role : node.weight_roles) {
        if (role == TensorRole::Unknown) {
          add_issue(result, "unknown_node_weight_role", "node has an unknown weight role");
        }
      }
      for (const auto& state_name : node.state_reads) {
        if (state_name.empty()) {
          add_issue(result, "empty_state_read", "node state read name must not be empty");
        }
      }
      for (const auto& state_name : node.state_writes) {
        if (state_name.empty()) {
          add_issue(result, "empty_state_write", "node state write name must not be empty");
        }
      }
    }
    for (const auto& tensor : block.tensors) {
      if (tensor.block_index.has_value() && *tensor.block_index >= layer_count) {
        add_issue(result, "tensor_block_out_of_range",
                  "block tensor references a block outside layer_count");
      }
    }
    validate_tensor_bindings(result, block.tensors, "block " + std::to_string(position));
  }
  for (const auto& tensor : tensors) {
    if (tensor.block_index.has_value() && *tensor.block_index >= layer_count) {
      add_issue(result, "tensor_block_out_of_range",
                "model tensor references a block outside layer_count");
    }
  }
  validate_tensor_bindings(result, tensors, "model");

  if (rope.has_value()) {
    const auto& rope_spec = *rope;
    if (rope_spec.dimension_count == 0) {
      add_issue(result, "invalid_rope_dimension", "RoPE dimension count must be non-zero");
    } else {
      if ((rope_spec.dimension_count & 1U) != 0U) {
        add_issue(result, "invalid_rope_dimension", "RoPE dimension count must be even");
      }
      if (head_dim != 0 && rope_spec.dimension_count > head_dim) {
        add_issue(result, "rope_dimension_exceeds_head", "RoPE dimension count exceeds head dim");
      }
    }
    if (!std::isfinite(rope_spec.frequency_base) || rope_spec.frequency_base <= 1.0) {
      add_issue(result, "invalid_rope_frequency", "RoPE frequency base must be finite and greater than one");
    }
    if (!rope_spec.dimension_sections.empty()) {
      if (rope_spec.dimension_sections.size() != 4) {
        add_issue(result, "invalid_rope_sections", "RoPE dimension sections must contain four axes");
      } else {
        std::uint64_t section_sum = 0;
        bool overflow = false;
        for (const auto section : rope_spec.dimension_sections) {
          if (section > std::numeric_limits<std::uint64_t>::max() - section_sum) {
            overflow = true;
            break;
          }
          section_sum += section;
        }
        if (overflow || section_sum == 0 ||
            (rope_spec.dimension_count != 0 &&
             (section_sum > std::numeric_limits<std::uint64_t>::max() / 2 ||
              section_sum * 2 != rope_spec.dimension_count))) {
          add_issue(result, "invalid_rope_sections",
                    "RoPE dimension sections must sum to half the rotary dimension");
        }
      }
    }
  }

  if (quantization.has_value()) {
    const auto& quant = *quantization;
    if (quant.scheme.empty()) {
      add_issue(result, "missing_quantization_scheme", "quantization scheme must not be empty");
    }
    const auto valid_bits = [](std::uint8_t bits) { return bits == 0 || (bits >= 2 && bits <= 16); };
    if (!valid_bits(quant.weight_bits) || !valid_bits(quant.activation_bits) ||
        !valid_bits(quant.kv_cache_bits)) {
      add_issue(result, "invalid_quantization_bits",
                "quantization bit widths must be zero or between two and sixteen");
    }
    if (quant.weight_bits == 0 && quant.weight_bit_options.empty()) {
      add_issue(result, "missing_quantization_weight_bits",
                "quantization requires a weight bit width or mixed precision options");
    }
    if (!quant.weight_bit_options.empty() && quant.weight_bits != 0) {
      add_issue(result, "ambiguous_quantization_weight_bits",
                "uniform weight bits and mixed precision options cannot both be set");
    }
    for (const auto bits : quant.weight_bit_options) {
      if (!valid_bits(bits) || bits == 0) {
        add_issue(result, "invalid_quantization_weight_options",
                  "mixed weight precision options must be between two and sixteen bits");
      }
    }
    if (!std::is_sorted(quant.weight_bit_options.begin(), quant.weight_bit_options.end()) ||
        std::adjacent_find(quant.weight_bit_options.begin(), quant.weight_bit_options.end()) !=
            quant.weight_bit_options.end()) {
      add_issue(result, "non_canonical_quantization_weight_options",
                "mixed weight precision options must be sorted and unique");
    }
    const auto group_based = quant.weight_granularity == QuantizationGranularity::PerGroup ||
                             quant.weight_granularity == QuantizationGranularity::Block;
    if (group_based && quant.group_size == 0) {
      add_issue(result, "missing_quantization_group_size",
                "grouped quantization requires a non-zero group size");
    }
    if (!group_based && quant.group_size != 0) {
      add_issue(result, "unexpected_quantization_group_size",
                "quantization group size is only valid for grouped granularity");
    }
  }

  if (artifact.has_value()) {
    const auto& identity = *artifact;
    if (identity.format.empty()) {
      add_issue(result, "missing_artifact_format", "artifact format must not be empty");
    }
    if (identity.producer.empty()) {
      add_issue(result, "missing_artifact_producer", "artifact producer must not be empty");
    }
    if (identity.schema_version == 0) {
      add_issue(result, "invalid_artifact_schema_version",
                "artifact schema version must be non-zero");
    }
    if (!identity.source_contract_fingerprint.empty() &&
        identity.source_contract_fingerprint_algorithm.empty()) {
      add_issue(result, "missing_artifact_contract_algorithm",
                "artifact source contract fingerprint requires an algorithm");
    }
    if (identity.source_contract_fingerprint.empty() &&
        !identity.source_contract_fingerprint_algorithm.empty()) {
      add_issue(result, "missing_artifact_contract_fingerprint",
                "artifact source contract algorithm requires a fingerprint");
    }
  }

  std::vector<std::string> state_names;
  for (const auto& slot : state.slots) {
    if (slot.name.empty()) {
      add_issue(result, "missing_state_name", "state slot name must not be empty");
    }
    if (std::find(state_names.begin(), state_names.end(), slot.name) != state_names.end()) {
      add_issue(result, "duplicate_state_name", "state slot names must be unique");
    }
    state_names.push_back(slot.name);
    if (!slot.shape.valid()) {
      add_issue(result, "invalid_state_shape", "state slot has an invalid shape");
    }
    if (slot.dtype == DataType::Unknown) {
      add_issue(result, "unknown_state_dtype", "state slot has an unknown dtype");
    }
    validate_shape(result, slot.shape, "state slot " + slot.name);
    if (slot.quantized && slot.quantization_group_size == 0) {
      add_issue(result, "missing_quantization_group_size",
                "quantized state slots require a non-zero group size");
    }
  }

  auto state_exists = [&state_names](const std::string& name) {
    return std::find(state_names.begin(), state_names.end(), name) != state_names.end();
  };
  for (const auto& block : blocks) {
    for (const auto& node : block.nodes) {
      for (const auto& state_name : node.state_reads) {
        if (!state_name.empty() && !state_exists(state_name)) {
          add_issue(result, "unknown_state_read", "node reads an undeclared state slot");
        }
      }
      for (const auto& state_name : node.state_writes) {
        if (!state_name.empty() && !state_exists(state_name)) {
          add_issue(result, "unknown_state_write", "node writes an undeclared state slot");
        }
      }
    }
  }

  if (mtp.has_value() && mtp->enabled) {
    if (mtp->draft_head_count == 0 || mtp->proposal_length == 0 || mtp->vocabulary_size == 0) {
      add_issue(result, "invalid_mtp_dimensions", "enabled MTP requires heads, length, and vocab");
    }
    if (vocabulary_size != 0 && mtp->vocabulary_size != 0 &&
        mtp->vocabulary_size != vocabulary_size) {
      add_issue(result, "mtp_vocab_mismatch", "MTP vocabulary must match model vocabulary");
    }
    if (mtp->supports_rollback && !std::any_of(
            state.slots.begin(), state.slots.end(),
            [](const StateSlotSpec& slot) { return slot.supports_rollback; })) {
      add_issue(result, "mtp_rollback_without_state",
                "MTP rollback requires at least one rollback-capable state slot");
    }
  }
  return result;
}

std::string ModelSpec::debug_json() const {
  std::string output;
  output.reserve(2048);
  output += "{\"architecture\":";
  append_json_string(output, architecture);
  output += ",\"family\":";
  append_json_string(output, family);
  output += ",\"revision\":";
  append_json_string(output, revision);
  output += ",\"vocabulary_size\":" + std::to_string(vocabulary_size);
  output += ",\"hidden_size\":" + std::to_string(hidden_size);
  output += ",\"layer_count\":" + std::to_string(layer_count);
  output += ",\"attention_head_count\":" + std::to_string(attention_head_count);
  output += ",\"key_value_head_count\":" + std::to_string(key_value_head_count);
  output += ",\"head_dim\":" + std::to_string(head_dim);
  output += ",\"context_length\":" + std::to_string(context_length);
  output += ",\"activation_dtype\":";
  append_json_string(output, data_type_name(activation_dtype));
  output += ",\"weight_dtype\":";
  append_json_string(output, data_type_name(weight_dtype));
  output += ",\"tie_word_embeddings\":";
  append_json_bool(output, tie_word_embeddings);
  output += ",\"rms_norm_epsilon\":";
  if (rms_norm_epsilon.has_value()) {
    append_json_float(output, *rms_norm_epsilon);
  } else {
    output += "null";
  }
  output += ",\"tensors\":[";
  for (std::size_t index = 0; index < tensors.size(); ++index) {
    if (index != 0) {
      output.push_back(',');
    }
    append_json_tensor_binding(output, tensors[index]);
  }
  output += "],\"blocks\":[";
  for (std::size_t index = 0; index < blocks.size(); ++index) {
    if (index != 0) {
      output.push_back(',');
    }
    append_json_block(output, blocks[index]);
  }
  output += "],\"state\":{\"slots\":[";
  for (std::size_t index = 0; index < state.slots.size(); ++index) {
    if (index != 0) {
      output.push_back(',');
    }
    append_json_state_slot(output, state.slots[index]);
  }
  output += "]},\"rope\":";
  if (rope.has_value()) {
    append_json_rope(output, *rope);
  } else {
    output += "null";
  }
  output += ",\"quantization\":";
  if (quantization.has_value()) {
    append_json_quantization(output, *quantization);
  } else {
    output += "null";
  }
  output += ",\"artifact\":";
  if (artifact.has_value()) {
    append_json_artifact(output, *artifact);
  } else {
    output += "null";
  }
  output += ",\"mtp\":";
  if (mtp.has_value()) {
    append_json_mtp(output, *mtp);
  } else {
    output += "null";
  }
  output += "}";
  return output;
}

std::uint64_t ModelSpec::stable_hash() const {
  // Source tensor names are compatibility bindings and may change when a
  // loader aliases the same semantic tensor. Keep them visible in debug JSON,
  // but exclude them from the canonical model identity used by plans/cache.
  auto canonical = *this;
  const auto clear_source_names = [](std::vector<TensorBinding>& tensors) {
    for (auto& tensor : tensors) {
      tensor.source_name.clear();
    }
  };
  clear_source_names(canonical.tensors);
  for (auto& block : canonical.blocks) {
    clear_source_names(block.tensors);
  }
  constexpr std::uint64_t offset_basis = 14695981039346656037ULL;
  constexpr std::uint64_t prime = 1099511628211ULL;
  std::uint64_t hash = offset_basis;
  for (const auto character : canonical.debug_json()) {
    hash ^= static_cast<std::uint8_t>(character);
    hash *= prime;
  }
  return hash;
}

void ArchitectureAdapterRegistry::register_adapter(
    std::shared_ptr<const ArchitectureAdapter> adapter) {
  if (adapter == nullptr) {
    throw std::invalid_argument("architecture adapter must not be null");
  }
  adapters_.push_back(std::move(adapter));
}

AdapterProbeResult ArchitectureAdapterRegistry::probe(const SourceModelView& source) const {
  AdapterProbeResult result;
  for (const auto& adapter : adapters_) {
    const auto match = adapter->probe(source);
    if (!match.matched()) {
      continue;
    }
    if (result.adapter == nullptr || match.confidence > result.match.confidence) {
      result.adapter = adapter.get();
      result.match = match;
      result.ambiguous = false;
      result.tied_matches.clear();
      result.tied_matches.push_back(match);
    } else if (match.confidence == result.match.confidence) {
      result.ambiguous = true;
      result.tied_matches.push_back(match);
    }
  }
  return result;
}

ArchitectureAdapterRegistry ArchitectureAdapterRegistry::with_builtin_adapters() {
  ArchitectureAdapterRegistry registry;
  registry.register_adapter(std::make_shared<Qwen35ArchitectureAdapter>());
  return registry;
}

}  // namespace cubulate::model
