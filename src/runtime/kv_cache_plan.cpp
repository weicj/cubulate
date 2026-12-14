#include "cubulate/runtime/kv_cache_plan.hpp"

#include <charconv>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "cubulate/model/gguf_source_adapter.hpp"
#include "cubulate/model/model_lowering.hpp"

namespace cubulate::runtime {
namespace {

std::string metadata_string(const gguf::ModelInfo& info, const std::string& key) {
  for (const auto& entry : info.metadata) {
    if (entry.key == key && entry.value_string.has_value()) {
      return *entry.value_string;
    }
  }
  return {};
}

std::uint64_t metadata_uint(const gguf::ModelInfo& info, const std::string& key,
                            std::uint64_t fallback = 0) {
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
  return fallback;
}

std::vector<std::uint64_t> metadata_uint_array(const gguf::ModelInfo& info,
                                               const std::string& key) {
  for (const auto& entry : info.metadata) {
    if (entry.key != key) {
      continue;
    }
    if (!entry.value_int_array.empty()) {
      std::vector<std::uint64_t> values;
      values.reserve(entry.value_int_array.size());
      for (const auto value : entry.value_int_array) {
        if (value < 0) {
          throw std::runtime_error("KV cache metadata contains negative integer: " + key);
        }
        values.push_back(static_cast<std::uint64_t>(value));
      }
      return values;
    }
    if (!entry.value_uint_array.empty()) {
      return entry.value_uint_array;
    }
  }
  return {};
}

std::size_t checked_size(std::uint64_t value, const std::string& context) {
  if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error(context + " is too large for this platform");
  }
  return static_cast<std::size_t>(value);
}

std::uint64_t checked_add(std::uint64_t left, std::uint64_t right, const std::string& context) {
  if (right > std::numeric_limits<std::uint64_t>::max() - left) {
    throw std::runtime_error(context + " overflow");
  }
  return left + right;
}

std::uint64_t checked_multiply(std::uint64_t left, std::uint64_t right,
                               const std::string& context) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::runtime_error(context + " overflow");
  }
  return left * right;
}

std::uint64_t require_nonzero(std::uint64_t value, const std::string& key) {
  if (value == 0) {
    throw std::runtime_error("missing or zero KV cache metadata: " + key);
  }
  return value;
}

std::uint64_t first_nonzero_kv_head_count(const std::vector<std::uint64_t>& kv_heads,
                                          std::uint64_t fallback) {
  for (const auto kv_head_count : kv_heads) {
    if (kv_head_count != 0) {
      return kv_head_count;
    }
  }
  return fallback;
}

std::optional<std::uint64_t> parse_layer_index(std::string_view name) {
  constexpr std::string_view kPrefix = "blk.";
  if (name.rfind(kPrefix, 0) != 0) {
    return std::nullopt;
  }

  name.remove_prefix(kPrefix.size());
  const auto dot = name.find('.');
  if (dot == std::string_view::npos || dot == 0) {
    return std::nullopt;
  }

  std::uint64_t layer_index = 0;
  const auto* begin = name.data();
  const auto* end = name.data() + dot;
  const auto result = std::from_chars(begin, end, layer_index);
  if (result.ec != std::errc{} || result.ptr != end) {
    return std::nullopt;
  }
  return layer_index;
}

std::string parse_role(std::string_view name) {
  const auto layer_index = parse_layer_index(name);
  if (!layer_index.has_value()) {
    return {};
  }

  const auto first_dot = name.find('.');
  if (first_dot == std::string_view::npos) {
    return {};
  }
  const auto second_dot = name.find('.', first_dot + 1);
  if (second_dot == std::string_view::npos || second_dot + 1 >= name.size()) {
    return {};
  }
  return std::string(name.substr(second_dot + 1));
}

std::uint64_t projection_rows(const gguf::TensorInfo& tensor) {
  return tensor.dimensions.size() >= 2 ? tensor.dimensions[1] : 0;
}

const gguf::TensorInfo* find_layer_tensor(const gguf::ModelInfo& info, std::uint64_t layer_index,
                                          std::string_view role);

const gguf::TensorInfo* find_layer_tensor(const gguf::ModelInfo& info, std::uint64_t layer_index,
                                          std::string_view role) {
  for (const auto& tensor : info.tensors) {
    const auto tensor_layer_index = parse_layer_index(tensor.name);
    if (!tensor_layer_index.has_value() || *tensor_layer_index != layer_index) {
      continue;
    }
    if (parse_role(tensor.name) == role) {
      return &tensor;
    }
  }
  return nullptr;
}

std::uint64_t infer_layer_head_dim(const gguf::ModelInfo& info, std::uint64_t layer_index,
                                   std::uint64_t kv_head_count, std::uint64_t fallback) {
  std::uint64_t inferred = 0;
  std::string inferred_role;
  std::uint64_t inferred_rows = 0;
  std::uint64_t inferred_head_count = 0;
  const auto consider_projection = [&](const gguf::TensorInfo* tensor, std::uint64_t head_count,
                                       const std::string& role) {
    if (tensor == nullptr) {
      return;
    }
    const auto rows = projection_rows(*tensor);
    if (rows == 0 || head_count == 0 || rows % head_count != 0) {
      throw std::runtime_error("KV cache layer " + std::to_string(layer_index) + " tensor " + role +
                               " has rows=" + std::to_string(rows) +
                               " and head_count=" + std::to_string(head_count) +
                               "; rows must be divisible by head count");
    }
    const auto head_dim = rows / head_count;
    if (inferred == 0) {
      inferred = head_dim;
      inferred_role = role;
      inferred_rows = rows;
      inferred_head_count = head_count;
      return;
    }
    if (inferred != head_dim) {
      throw std::runtime_error(
          "KV cache layer " + std::to_string(layer_index) +
          " head dimension mismatch: " + inferred_role + " => " + std::to_string(inferred_rows) +
          "/" + std::to_string(inferred_head_count) + "=" + std::to_string(inferred) + ", " + role +
          " => " + std::to_string(rows) + "/" + std::to_string(head_count) + "=" +
          std::to_string(head_dim));
    }
  };

  consider_projection(find_layer_tensor(info, layer_index, "attn_k.weight"), kv_head_count,
                      "attn_k.weight");
  consider_projection(find_layer_tensor(info, layer_index, "attn_v.weight"), kv_head_count,
                      "attn_v.weight");
  return inferred == 0 ? fallback : inferred;
}

struct ModelKvLayerDescriptor {
  std::size_t layer_index{};
  std::uint64_t kv_head_count{};
  std::uint64_t head_dim{};
  bool has_kv_state = false;
};

KvCachePlan build_kv_cache_plan_from_descriptors(
    std::string path, std::string architecture, std::uint64_t layer_count,
    std::uint64_t model_context_length, std::uint64_t embedding_length,
    std::uint64_t head_count, std::uint64_t default_head_dim,
    const std::vector<ModelKvLayerDescriptor>& descriptors, KvCachePlanOptions options) {
  KvCachePlan plan;
  plan.path = std::move(path);
  plan.architecture = std::move(architecture);
  plan.layer_count = layer_count;
  plan.model_context_length = require_nonzero(model_context_length, "model context length");
  plan.context_length = options.context_length_override == 0
                            ? plan.model_context_length
                            : options.context_length_override;
  plan.embedding_length = require_nonzero(embedding_length, "embedding length");
  plan.head_count = require_nonzero(head_count, "attention head count");
  plan.head_dim = require_nonzero(default_head_dim, "head dimension");
  plan.bytes_per_element = require_nonzero(options.bytes_per_element, "bytes_per_element");
  plan.int8_key_scale_group_size = options.int8_key_scale_group_size;
  if (plan.bytes_per_element != sizeof(float) && plan.bytes_per_element != 2 &&
      plan.bytes_per_element != sizeof(std::int8_t)) {
    throw std::runtime_error("KV cache bytes_per_element must be 1, 2, or 4");
  }
  if (plan.embedding_length % plan.head_count != 0) {
    throw std::runtime_error("KV cache embedding length is not divisible by attention heads");
  }
  if (descriptors.size() != checked_size(plan.layer_count, "KV cache layer count")) {
    throw std::runtime_error("KV cache descriptor count does not match block count");
  }

  plan.layers.reserve(descriptors.size());
  std::uint64_t representative_layer_head_dim = 0;
  for (const auto& descriptor : descriptors) {
    KvCacheLayerPlan layer;
    layer.layer_index = descriptor.layer_index;
    if (descriptor.has_kv_state) {
      layer.kv_head_count = require_nonzero(descriptor.kv_head_count,
                                            "KV cache block KV head count");
      layer.head_dim = require_nonzero(descriptor.head_dim, "KV cache block head dimension");
      if (layer.kv_head_count > plan.head_count || plan.head_count % layer.kv_head_count != 0) {
        throw std::runtime_error("KV cache block head mapping is not divisible");
      }
      const auto context_heads = checked_multiply(
          plan.context_length, layer.kv_head_count, "KV cache context-head product");
      const auto elements = checked_multiply(context_heads, layer.head_dim,
                                             "KV cache layer element count");
      const auto bytes = checked_multiply(elements, plan.bytes_per_element,
                                          "KV cache layer byte count");
      const auto key_scale_groups =
          plan.bytes_per_element == sizeof(std::int8_t) && plan.int8_key_scale_group_size != 0
              ? (layer.head_dim + plan.int8_key_scale_group_size - 1) /
                    plan.int8_key_scale_group_size
              : 1;
      const auto key_scale_count = plan.bytes_per_element == sizeof(std::int8_t)
                                       ? checked_multiply(context_heads, key_scale_groups,
                                                          "KV cache key scale count")
                                       : 0;
      layer.key_bytes = bytes;
      layer.value_bytes = bytes;
      layer.key_scale_bytes = plan.bytes_per_element == sizeof(std::int8_t)
                                  ? checked_multiply(key_scale_count, sizeof(float),
                                                     "KV cache key scale byte count")
                                  : 0;
      layer.value_scale_bytes = plan.bytes_per_element == sizeof(std::int8_t)
                                    ? checked_multiply(context_heads, sizeof(float),
                                                       "KV cache value scale byte count")
                                    : 0;
      layer.int8_key_scale_group_size = plan.int8_key_scale_group_size;
      layer.total_bytes = checked_add(
          checked_add(layer.key_bytes, layer.value_bytes, "KV cache layer value total"),
          checked_add(layer.key_scale_bytes, layer.value_scale_bytes,
                      "KV cache layer scale total"),
          "KV cache layer total");
      if (representative_layer_head_dim == 0) {
        representative_layer_head_dim = layer.head_dim;
      }
      plan.kv_head_count_total =
          checked_add(plan.kv_head_count_total, layer.kv_head_count, "KV cache head total");
      plan.key_bytes_total = checked_add(plan.key_bytes_total, layer.key_bytes,
                                         "KV cache key total");
      plan.value_bytes_total = checked_add(plan.value_bytes_total, layer.value_bytes,
                                           "KV cache value total");
      plan.key_scale_bytes_total = checked_add(plan.key_scale_bytes_total, layer.key_scale_bytes,
                                               "KV cache key scale total");
      plan.value_scale_bytes_total = checked_add(
          plan.value_scale_bytes_total, layer.value_scale_bytes, "KV cache value scale total");
      plan.kv_bytes_total =
          checked_add(plan.kv_bytes_total, layer.total_bytes, "KV cache total");
    }
    plan.layers.push_back(layer);
  }
  if (representative_layer_head_dim != 0) {
    plan.head_dim = representative_layer_head_dim;
  }
  plan.plan_ready = true;
  return plan;
}

}  // namespace

KvCachePlan build_kv_cache_plan(const cubulate::model::ModelSpec& model,
                                KvCachePlanOptions options, std::string path) {
  const auto validation = model.validate();
  if (!validation.ok()) {
    throw std::runtime_error("cannot build KV cache plan from invalid ModelSpec: " +
                             validation.issues.front().message);
  }

  if (options.use_model_quantization && model.quantization.has_value() &&
      model.quantization->kv_cache_bits != 0) {
    switch (model.quantization->kv_cache_bits) {
      case 8:
        options.bytes_per_element = 1;
        break;
      case 16:
        options.bytes_per_element = 2;
        break;
      case 32:
        options.bytes_per_element = 4;
        break;
      default:
        throw std::invalid_argument(
            "ModelSpec KV quantization supports only 8, 16, or 32 bits for execution");
    }
  }

  std::vector<ModelKvLayerDescriptor> descriptors;
  descriptors.reserve(model.blocks.size());
  for (const auto& block : model.blocks) {
    descriptors.push_back(ModelKvLayerDescriptor{
        static_cast<std::size_t>(block.index), block.key_value_head_count,
        block.key_head_dim == 0 ? block.value_head_dim : block.key_head_dim,
        block.has_key_value_state});
  }
  return build_kv_cache_plan_from_descriptors(
      std::move(path), model.architecture, model.layer_count, model.context_length,
      model.hidden_size, model.attention_head_count, model.head_dim, descriptors, options);
}

KvCachePlan build_kv_cache_plan(const gguf::ModelInfo& info, KvCachePlanOptions options) {
  const auto source = cubulate::model::make_source_model_view(info);
  if (const auto model_spec = cubulate::model::lower_source_model(source); model_spec.has_value()) {
    return build_kv_cache_plan(*model_spec, options, info.path.string());
  }

  KvCachePlan plan;
  plan.path = info.path.string();
  plan.architecture = metadata_string(info, "general.architecture");
  const auto prefix = plan.architecture;
  if (prefix.empty()) {
    throw std::runtime_error("missing KV cache metadata: general.architecture");
  }

  plan.layer_count =
      require_nonzero(metadata_uint(info, prefix + ".block_count"), prefix + ".block_count");
  plan.model_context_length =
      require_nonzero(metadata_uint(info, prefix + ".context_length"), prefix + ".context_length");
  plan.context_length = options.context_length_override == 0 ? plan.model_context_length
                                                             : options.context_length_override;
  plan.embedding_length = require_nonzero(metadata_uint(info, prefix + ".embedding_length"),
                                          prefix + ".embedding_length");
  plan.head_count = require_nonzero(metadata_uint(info, prefix + ".attention.head_count"),
                                    prefix + ".attention.head_count");
  plan.bytes_per_element = require_nonzero(options.bytes_per_element, "bytes_per_element");
  plan.int8_key_scale_group_size = options.int8_key_scale_group_size;
  if (plan.bytes_per_element != sizeof(float) && plan.bytes_per_element != 2 &&
      plan.bytes_per_element != sizeof(std::int8_t)) {
    throw std::runtime_error("KV cache bytes_per_element must be 1, 2, or 4");
  }

  if (plan.embedding_length % plan.head_count != 0) {
    throw std::runtime_error("KV cache embedding_length is not divisible by attention.head_count");
  }
  const auto default_head_dim = plan.embedding_length / plan.head_count;

  auto kv_heads = metadata_uint_array(info, prefix + ".attention.head_count_kv");
  if (kv_heads.empty()) {
    const auto scalar_kv_heads = metadata_uint(info, prefix + ".attention.head_count_kv");
    if (scalar_kv_heads != 0) {
      kv_heads.assign(checked_size(plan.layer_count, "KV cache layer count"), scalar_kv_heads);
    }
  }
  if (kv_heads.empty()) {
    kv_heads.assign(checked_size(plan.layer_count, "KV cache layer count"), plan.head_count);
  }
  if (kv_heads.size() != checked_size(plan.layer_count, "KV cache layer count")) {
    throw std::runtime_error("KV cache head_count_kv length does not match block_count");
  }

  plan.head_dim = default_head_dim;
  const auto representative_kv_heads = first_nonzero_kv_head_count(kv_heads, plan.head_count);
  const auto key_length = metadata_uint(info, prefix + ".attention.key_length");
  const auto value_length = metadata_uint(info, prefix + ".attention.value_length");
  if (key_length != 0) {
    if (key_length % representative_kv_heads != 0) {
      throw std::runtime_error("KV cache attention.key_length is not divisible by kv head count");
    }
    plan.head_dim = key_length / representative_kv_heads;
  }
  if (value_length != 0) {
    if (value_length % representative_kv_heads != 0) {
      throw std::runtime_error("KV cache attention.value_length is not divisible by kv head count");
    }
    const auto value_head_dim = value_length / representative_kv_heads;
    if (value_head_dim != plan.head_dim) {
      throw std::runtime_error("KV cache key/value head dimensions do not match");
    }
  }

  plan.layers.reserve(kv_heads.size());
  std::uint64_t representative_layer_head_dim = 0;
  for (std::size_t i = 0; i < kv_heads.size(); ++i) {
    auto kv_head_count = kv_heads[i];
    if (kv_head_count == 0) {
      kv_head_count = plan.head_count;
    }

    const auto layer_head_dim = infer_layer_head_dim(info, i, kv_head_count, plan.head_dim);
    const auto context_heads =
        checked_multiply(plan.context_length, kv_head_count, "KV cache context-head product");
    const auto elements =
        checked_multiply(context_heads, layer_head_dim, "KV cache layer element count");
    const auto bytes =
        checked_multiply(elements, plan.bytes_per_element, "KV cache layer byte count");
    const auto key_scale_groups = plan.bytes_per_element == sizeof(std::int8_t) &&
                                          plan.int8_key_scale_group_size != 0
                                      ? (layer_head_dim + plan.int8_key_scale_group_size - 1) /
                                            plan.int8_key_scale_group_size
                                      : 1;
    const auto key_scale_count = plan.bytes_per_element == sizeof(std::int8_t)
                                     ? checked_multiply(context_heads, key_scale_groups,
                                                        "KV cache key scale count")
                                     : 0;
    const auto scale_bytes = plan.bytes_per_element == sizeof(std::int8_t)
                                 ? checked_multiply(key_scale_count, sizeof(float),
                                                    "KV cache key scale byte count")
                                 : 0;
    const auto value_scale_bytes =
        plan.bytes_per_element == sizeof(std::int8_t)
            ? checked_multiply(context_heads, sizeof(float), "KV cache value scale byte count")
            : 0;

    KvCacheLayerPlan layer;
    layer.layer_index = i;
    layer.kv_head_count = kv_head_count;
    layer.head_dim = layer_head_dim;
    layer.key_bytes = bytes;
    layer.value_bytes = bytes;
    layer.key_scale_bytes = scale_bytes;
    layer.value_scale_bytes = value_scale_bytes;
    layer.int8_key_scale_group_size = plan.int8_key_scale_group_size;
    layer.total_bytes = checked_add(
        checked_add(layer.key_bytes, layer.value_bytes, "KV cache layer value total"),
        checked_add(layer.key_scale_bytes, layer.value_scale_bytes, "KV cache layer scale total"),
        "KV cache layer total");
    if (representative_layer_head_dim == 0 && layer_head_dim != 0) {
      representative_layer_head_dim = layer_head_dim;
    }

    plan.kv_head_count_total =
        checked_add(plan.kv_head_count_total, kv_head_count, "KV cache head total");
    plan.key_bytes_total = checked_add(plan.key_bytes_total, layer.key_bytes, "KV cache key total");
    plan.value_bytes_total =
        checked_add(plan.value_bytes_total, layer.value_bytes, "KV cache value total");
    plan.key_scale_bytes_total =
        checked_add(plan.key_scale_bytes_total, layer.key_scale_bytes, "KV cache key scale total");
    plan.value_scale_bytes_total = checked_add(
        plan.value_scale_bytes_total, layer.value_scale_bytes, "KV cache value scale total");
    plan.kv_bytes_total = checked_add(plan.kv_bytes_total, layer.total_bytes, "KV cache total");
    plan.layers.push_back(layer);
  }
  if (representative_layer_head_dim != 0) {
    plan.head_dim = representative_layer_head_dim;
  }

  plan.plan_ready = true;
  return plan;
}

}  // namespace cubulate::runtime
