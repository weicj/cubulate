#include "cubulate/model/qwen35_adapter.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstdint>
#include <cerrno>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace cubulate::model {
namespace {

const SourceMetadataView* find_metadata(const SourceModelView& source, std::string_view key) {
  const auto found = std::find_if(source.metadata.begin(), source.metadata.end(),
                                  [key](const auto& entry) { return entry.key == key; });
  return found == source.metadata.end() ? nullptr : &*found;
}

bool parse_u64(std::string_view text, std::uint64_t& result) {
  if (text.empty()) {
    return false;
  }
  const auto* begin = text.data();
  const auto* end = text.data() + text.size();
  const auto parsed = std::from_chars(begin, end, result);
  return parsed.ec == std::errc{} && parsed.ptr == end;
}

std::uint64_t metadata_u64(const SourceModelView& source, std::string_view key,
                           std::uint64_t fallback = 0) {
  const auto* entry = find_metadata(source, key);
  if (entry == nullptr) {
    return fallback;
  }
  for (auto iterator = entry->unsigned_integer_values.rbegin();
       iterator != entry->unsigned_integer_values.rend(); ++iterator) {
    if (*iterator != 0) {
      return *iterator;
    }
  }
  for (auto iterator = entry->integer_values.rbegin(); iterator != entry->integer_values.rend();
       ++iterator) {
    if (*iterator > 0) {
      return static_cast<std::uint64_t>(*iterator);
    }
  }
  std::uint64_t parsed = 0;
  return parse_u64(entry->value, parsed) ? parsed : fallback;
}

std::vector<std::uint64_t> metadata_u64_array(const SourceModelView& source,
                                              std::string_view key) {
  const auto* entry = find_metadata(source, key);
  if (entry == nullptr) {
    return {};
  }
  if (!entry->unsigned_integer_values.empty()) {
    return entry->unsigned_integer_values;
  }
  std::vector<std::uint64_t> values;
  values.reserve(entry->integer_values.size());
  for (const auto value : entry->integer_values) {
    if (value < 0) {
      throw std::invalid_argument("negative integer array in metadata: " + std::string(key));
    }
    values.push_back(static_cast<std::uint64_t>(value));
  }
  return values;
}

double metadata_float(const SourceModelView& source, std::string_view key, double fallback) {
  const auto* entry = find_metadata(source, key);
  if (entry == nullptr || entry->value.empty()) {
    return fallback;
  }
  errno = 0;
  char* end = nullptr;
  const auto parsed = std::strtod(entry->value.c_str(), &end);
  if (errno != 0 || end == entry->value.c_str() || *end != '\0' || !std::isfinite(parsed)) {
    return fallback;
  }
  return parsed;
}

std::string metadata_string(const SourceModelView& source, std::string_view key) {
  const auto* entry = find_metadata(source, key);
  return entry == nullptr ? std::string{} : entry->value;
}

const SourceTensorView* find_tensor(const SourceModelView& source, std::string_view name) {
  const auto found = std::find_if(source.tensors.begin(), source.tensors.end(),
                                  [name](const auto& tensor) { return tensor.name == name; });
  return found == source.tensors.end() ? nullptr : &*found;
}

const SourceTensorView* find_layer_tensor(const SourceModelView& source, std::uint64_t layer,
                                          std::string_view role) {
  const auto prefix = "blk." + std::to_string(layer) + ".";
  return find_tensor(source, prefix + std::string(role));
}

std::uint64_t infer_layer_count(const SourceModelView& source) {
  std::uint64_t max_layer = 0;
  bool found = false;
  for (const auto& tensor : source.tensors) {
    if (tensor.name.rfind("blk.", 0) != 0) {
      continue;
    }
    const auto dot = tensor.name.find('.', 4);
    if (dot == std::string::npos) {
      continue;
    }
    std::uint64_t index = 0;
    if (!parse_u64(std::string_view(tensor.name).substr(4, dot - 4), index)) {
      continue;
    }
    found = true;
    max_layer = std::max(max_layer, index);
  }
  return found ? max_layer + 1 : 0;
}

std::uint64_t infer_dimension(const SourceTensorView* tensor, std::size_t preferred) {
  if (tensor == nullptr || tensor->dimensions.empty()) {
    return 0;
  }
  if (preferred < tensor->dimensions.size() && tensor->dimensions[preferred] != 0) {
    return tensor->dimensions[preferred];
  }
  return tensor->dimensions.front();
}

std::uint64_t projection_output_size(const SourceTensorView* tensor) {
  return infer_dimension(tensor, 1);
}

DataType map_dtype(std::string_view source_dtype) {
  if (source_dtype == "F32") {
    return DataType::F32;
  }
  if (source_dtype == "F16") {
    return DataType::F16;
  }
  if (source_dtype == "BF16") {
    return DataType::BF16;
  }
  if (source_dtype == "I8" || source_dtype.find('8') != std::string_view::npos) {
    return DataType::I8;
  }
  if (source_dtype.find('Q') != std::string_view::npos ||
      source_dtype.find('I') != std::string_view::npos) {
    return DataType::I4;
  }
  return DataType::Unknown;
}

std::uint8_t quantization_bits(std::string_view source_dtype) {
  // GGUF names such as Q4_K, Q8_0, I4 and I8 encode logical precision
  // directly. This does not infer a physical block or backend layout.
  if (source_dtype.empty() || (source_dtype.front() != 'Q' && source_dtype.front() != 'I')) {
    return 0;
  }
  std::uint32_t value = 0;
  for (std::size_t index = 1; index < source_dtype.size(); ++index) {
    const auto character = source_dtype[index];
    if (character < '0' || character > '9') {
      break;
    }
    value = value * 10U + static_cast<std::uint32_t>(character - '0');
    if (value > 16U) {
      return 0;
    }
  }
  return value >= 2U && value <= 16U ? static_cast<std::uint8_t>(value) : 0;
}

Shape tensor_shape(const SourceTensorView& tensor) {
  Shape shape;
  shape.dimensions.reserve(tensor.dimensions.size());
  for (const auto dimension : tensor.dimensions) {
    shape.dimensions.push_back(ShapeDim::constant(dimension));
  }
  return shape;
}

std::optional<std::uint64_t> layer_index_for_tensor(std::string_view name) {
  if (name.rfind("blk.", 0) != 0) {
    return std::nullopt;
  }
  const auto dot = name.find('.', 4);
  if (dot == std::string_view::npos || dot == 4) {
    return std::nullopt;
  }
  std::uint64_t index = 0;
  if (!parse_u64(name.substr(4, dot - 4), index)) {
    return std::nullopt;
  }
  return index;
}

TensorRole tensor_role(std::string_view name) {
  const auto first_dot = name.rfind("blk.", 0) == 0 ? name.find('.', 4)
                                                     : std::string_view::npos;
  const auto role = first_dot != std::string_view::npos ? name.substr(first_dot + 1) : name;
  if (role == "token_embd.weight") return TensorRole::TokenEmbedding;
  if (role == "output.weight") return TensorRole::OutputProjection;
  if (role == "output_norm.weight") return TensorRole::OutputNorm;
  if (role == "attn_norm.weight") return TensorRole::AttentionNorm;
  if (role == "attn_q.weight") return TensorRole::AttentionQ;
  if (role == "attn_k.weight") return TensorRole::AttentionK;
  if (role == "attn_v.weight") return TensorRole::AttentionV;
  if (role == "attn_qkv.weight") return TensorRole::AttentionQkv;
  if (role == "attn_q_norm.weight") return TensorRole::AttentionQNorm;
  if (role == "attn_k_norm.weight") return TensorRole::AttentionKNorm;
  if (role == "attn_output.weight") return TensorRole::AttentionOutput;
  if (role == "attn_gate.weight") return TensorRole::SsmOutput;
  if (role == "ffn_norm.weight") return TensorRole::FfnNorm;
  if (role == "ffn_gate.weight") return TensorRole::FfnGate;
  if (role == "ffn_up.weight") return TensorRole::FfnUp;
  if (role == "ffn_down.weight") return TensorRole::FfnDown;
  if (role == "ssm_alpha.weight") return TensorRole::SsmAlpha;
  if (role == "ssm_beta.weight") return TensorRole::SsmBeta;
  if (role == "ssm_out.weight") return TensorRole::SsmOutput;
  if (role == "ssm_conv1d.weight") return TensorRole::ShortconvKernel;
  if (role == "ssm_norm.weight") return TensorRole::SsmOutput;
  return TensorRole::Auxiliary;
}

bool has_tensor_role(const SourceModelView& source, std::uint64_t layer, std::string_view role) {
  return find_layer_tensor(source, layer, role) != nullptr;
}

bool is_hybrid_layer(const SourceModelView& source, std::uint64_t layer,
                    std::uint64_t full_attention_interval) {
  const bool explicit_hybrid = has_tensor_role(source, layer, "attn_qkv.weight") &&
                               !has_tensor_role(source, layer, "attn_k.weight") &&
                               !has_tensor_role(source, layer, "attn_v.weight");
  if (explicit_hybrid) {
    return true;
  }
  return full_attention_interval != 0 && ((layer + 1) % full_attention_interval) != 0;
}

void add_state(ModelSpec& spec, std::string name, StateSlotKind kind, Shape shape,
               bool prefix_cache) {
  StateSlotSpec slot;
  slot.name = std::move(name);
  slot.kind = kind;
  slot.shape = std::move(shape);
  slot.dtype = DataType::F16;
  slot.supports_prefix_cache = prefix_cache;
  slot.supports_rollback = true;
  spec.state.slots.push_back(std::move(slot));
}

ShapeDim metadata_dimension(std::uint64_t value, std::string symbol) {
  return value == 0 ? ShapeDim::named(std::move(symbol)) : ShapeDim::constant(value);
}

std::uint64_t checked_state_channel_count(std::uint64_t inner_size, std::uint64_t group_count,
                                          std::uint64_t state_size) {
  if (inner_size == 0 || group_count == 0 || state_size == 0) {
    return 0;
  }
  if (group_count > std::numeric_limits<std::uint64_t>::max() / state_size) {
    throw std::invalid_argument("qwen35 recurrent state dimensions overflow");
  }
  const auto qk_rows = group_count * state_size;
  if (qk_rows > (std::numeric_limits<std::uint64_t>::max() - inner_size) / 2) {
    throw std::invalid_argument("qwen35 convolution state dimensions overflow");
  }
  return inner_size + 2 * qk_rows;
}

}  // namespace

AdapterMatch Qwen35ArchitectureAdapter::probe(const SourceModelView& source) const {
  const auto architecture = metadata_string(source, "general.architecture");
  if (architecture != "qwen35") {
    return {};
  }
  return {"qwen", "3.5", 100, {"general.architecture=qwen35"}};
}

ModelSpec Qwen35ArchitectureAdapter::build_model_spec(const SourceModelView& source) const {
  const auto match = probe(source);
  if (!match.matched()) {
    throw std::invalid_argument("Qwen35ArchitectureAdapter received a non-qwen35 source");
  }

  ModelSpec spec;
  spec.architecture = "qwen35";
  spec.family = "qwen";
  spec.revision = metadata_string(source, "general.name");
  spec.layer_count = metadata_u64(source, "qwen35.block_count", infer_layer_count(source));
  spec.hidden_size = metadata_u64(source, "qwen35.embedding_length");
  spec.attention_head_count = metadata_u64(source, "qwen35.attention.head_count");
  spec.key_value_head_count = metadata_u64(source, "qwen35.attention.head_count_kv", 0);
  spec.context_length = metadata_u64(
      source, "qwen35.context_length", metadata_u64(source, "general.context_length"));

  if (spec.key_value_head_count == 0) {
    spec.key_value_head_count = spec.attention_head_count;
  }
  spec.head_dim = spec.attention_head_count == 0
                      ? 0
                      : spec.hidden_size / spec.attention_head_count;

  const auto* token_embedding = find_tensor(source, "token_embd.weight");
  const auto* output = find_tensor(source, "output.weight");
  spec.vocabulary_size = metadata_u64(source, "tokenizer.ggml.tokens");
  if (spec.vocabulary_size == 0) {
    spec.vocabulary_size = infer_dimension(output != nullptr ? output : token_embedding, 1);
  }
  if (spec.hidden_size == 0) {
    spec.hidden_size = infer_dimension(token_embedding != nullptr ? token_embedding : output, 0);
    spec.head_dim = spec.attention_head_count == 0
                        ? 0
                        : spec.hidden_size / spec.attention_head_count;
  }
  spec.activation_dtype = DataType::F16;
  const auto rms_norm_epsilon =
      metadata_float(source, "qwen35.attention.layer_norm_rms_epsilon", 0.0);
  if (rms_norm_epsilon > 0.0 && std::isfinite(rms_norm_epsilon)) {
    spec.rms_norm_epsilon = static_cast<float>(rms_norm_epsilon);
  }
  std::set<std::uint8_t> quantized_weight_bits;
  for (const auto& tensor : source.tensors) {
    if (tensor.dimensions.size() == 2) {
      spec.weight_dtype = map_dtype(tensor.data_type);
      const auto bits = quantization_bits(tensor.data_type);
      if (bits != 0) {
        quantized_weight_bits.insert(bits);
      }
    }
  }
  if (!quantized_weight_bits.empty()) {
    QuantSpec quantization;
    quantization.scheme = quantized_weight_bits.size() == 1 ? "source-native"
                                                             : "source-mixed";
    if (quantized_weight_bits.size() == 1) {
      quantization.weight_bits = *quantized_weight_bits.begin();
    } else {
      quantization.weight_bit_options.assign(quantized_weight_bits.begin(),
                                             quantized_weight_bits.end());
    }
    spec.quantization = std::move(quantization);
  }

  const auto rope_dimension = metadata_u64(source, "qwen35.rope.dimension_count");
  const auto rope_sections = metadata_u64_array(source, "qwen35.rope.dimension_sections");
  const auto* rope_frequency_metadata = find_metadata(source, "qwen35.rope.freq_base");
  if (rope_dimension != 0 || !rope_sections.empty() || rope_frequency_metadata != nullptr) {
    RopeSpec rope;
    rope.dimension_count = rope_dimension;
    rope.frequency_base = metadata_float(source, "qwen35.rope.freq_base", 10000000.0);
    rope.dimension_sections = rope_sections;
    spec.rope = std::move(rope);
  }

  std::vector<std::vector<TensorBinding>> block_tensor_bindings(
      static_cast<std::size_t>(spec.layer_count));
  spec.tensors.reserve(source.tensors.size());
  for (const auto& tensor : source.tensors) {
    TensorBinding binding;
    binding.role = tensor_role(tensor.name);
    binding.source_name = tensor.name;
    binding.shape = tensor_shape(tensor);
    binding.dtype = map_dtype(tensor.data_type);
    binding.block_index = layer_index_for_tensor(tensor.name);
    if (binding.block_index.has_value() && *binding.block_index < spec.layer_count) {
      block_tensor_bindings[static_cast<std::size_t>(*binding.block_index)].push_back(
          std::move(binding));
    } else {
      spec.tensors.push_back(std::move(binding));
    }
  }

  const auto full_attention_interval = metadata_u64(source, "qwen35.full_attention_interval");
  const auto kv_head_count_by_layer =
      metadata_u64_array(source, "qwen35.attention.head_count_kv");
  spec.blocks.reserve(static_cast<std::size_t>(spec.layer_count));
  for (std::uint64_t layer = 0; layer < spec.layer_count; ++layer) {
    const bool hybrid = is_hybrid_layer(source, layer, full_attention_interval);
    BlockSpec block;
    block.index = layer;
    block.kind = hybrid ? BlockKind::Hybrid : BlockKind::Attention;
    block.attention_head_count = spec.attention_head_count;

    const auto layer_prefix = "layer." + std::to_string(layer) + ".";
    if (hybrid) {
      const auto ssm_state_size = metadata_u64(source, "qwen35.ssm.state_size");
      const auto ssm_group_count = metadata_u64(source, "qwen35.ssm.group_count");
      const auto ssm_inner_size = metadata_u64(source, "qwen35.ssm.inner_size");
      const auto ssm_conv_kernel = metadata_u64(source, "qwen35.ssm.conv_kernel");
      const auto conv_channels =
          checked_state_channel_count(ssm_inner_size, ssm_group_count, ssm_state_size);
      add_state(spec, layer_prefix + "recurrent", StateSlotKind::Recurrent,
                {{ShapeDim::named("batch"),
                  metadata_dimension(ssm_group_count, "groups"),
                  metadata_dimension(ssm_state_size, "state_size"),
                  metadata_dimension(ssm_inner_size, "inner_size")}},
                false);
      add_state(spec, layer_prefix + "conv", StateSlotKind::Convolution,
                {{ShapeDim::named("batch"),
                  metadata_dimension(conv_channels, "conv_channels"),
                  metadata_dimension(ssm_conv_kernel, "conv_kernel")}},
                false);
      block.nodes.push_back(NodeSpec{NodeKind::Conv1d, "shortconv", {TensorRole::ShortconvKernel},
                                     {}, {layer_prefix + "conv"}, false});
      block.nodes.push_back(NodeSpec{NodeKind::Ssm, "ssm",
                                     {TensorRole::AttentionQkv, TensorRole::SsmAlpha,
                                      TensorRole::SsmBeta, TensorRole::SsmOutput},
                                     {layer_prefix + "recurrent"}, {layer_prefix + "recurrent"},
                                     false});
    } else {
      block.has_key_value_state = true;
      block.key_value_head_count = spec.key_value_head_count;
      if (layer < kv_head_count_by_layer.size() && kv_head_count_by_layer[layer] != 0) {
        block.key_value_head_count = kv_head_count_by_layer[layer];
      }
      if (block.key_value_head_count == 0) {
        block.key_value_head_count = block.attention_head_count;
      }
      const auto* key_tensor = find_layer_tensor(source, layer, "attn_k.weight");
      const auto* value_tensor = find_layer_tensor(source, layer, "attn_v.weight");
      block.key_head_dim = block.key_value_head_count == 0
                               ? spec.head_dim
                               : projection_output_size(key_tensor) / block.key_value_head_count;
      block.value_head_dim = block.key_value_head_count == 0
                                 ? spec.head_dim
                                 : projection_output_size(value_tensor) /
                                       block.key_value_head_count;
      if (block.key_head_dim == 0) {
        block.key_head_dim = spec.head_dim;
      }
      if (block.value_head_dim == 0) {
        block.value_head_dim = spec.head_dim;
      }
      add_state(spec, layer_prefix + "kv", StateSlotKind::KeyValue,
                { {ShapeDim::named("batch"), ShapeDim::named("kv_heads"),
                    ShapeDim::named("position"), ShapeDim::named("head_dim")} }, true);
      block.nodes.push_back(NodeSpec{NodeKind::Attention, "attention",
                                     {TensorRole::AttentionQ, TensorRole::AttentionK,
                                      TensorRole::AttentionV, TensorRole::AttentionOutput},
                                     {layer_prefix + "kv"}, {layer_prefix + "kv"}, false});
    }
    block.nodes.push_back(NodeSpec{NodeKind::Ffn, "ffn",
                                   {TensorRole::FfnGate, TensorRole::FfnUp, TensorRole::FfnDown},
                                   {}, {}, false});
    block.tensors = std::move(block_tensor_bindings[static_cast<std::size_t>(layer)]);
    spec.blocks.push_back(std::move(block));
  }

  const auto draft_heads = metadata_u64(source, "qwen35.mtp.draft_head_count",
                                        metadata_u64(source, "qwen35.mtp.head_count"));
  if (draft_heads != 0) {
    MtpSpec mtp;
    mtp.enabled = true;
    mtp.draft_head_count = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        draft_heads, std::numeric_limits<std::uint32_t>::max()));
    mtp.proposal_length = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        metadata_u64(source, "qwen35.mtp.proposal_length", 1),
        std::numeric_limits<std::uint32_t>::max()));
    mtp.vocabulary_size = spec.vocabulary_size;
    mtp.shares_embedding = find_tensor(source, "token_embd.weight") != nullptr;
    mtp.supports_rollback = true;
    mtp.hidden_state_sources = {"target.h_nextn"};
    spec.mtp = std::move(mtp);
    add_state(spec, "mtp", StateSlotKind::Mtp,
              {{ShapeDim::named("batch"), ShapeDim::named("proposal_length"),
                ShapeDim::named("hidden_size")}}, false);
  }

  const auto validation = spec.validate();
  if (!validation.ok()) {
    throw std::invalid_argument("invalid qwen35 ModelSpec: " + validation.issues.front().message);
  }
  return spec;
}

}  // namespace cubulate::model
