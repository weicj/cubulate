#include "cubulate/runtime/layer_execution_plan.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace cubulate::runtime {
namespace {

void add_bytes(std::uint64_t& target, std::uint64_t value, const std::string& context) {
  if (value > std::numeric_limits<std::uint64_t>::max() - target) {
    throw std::runtime_error(context + " overflow");
  }
  target += value;
}

std::string role_group(std::string_view role) {
  if (role.find("norm") != std::string_view::npos) {
    return "norm";
  }
  if (role.rfind("attn_", 0) == 0 || role.rfind("attention.", 0) == 0) {
    return "attention";
  }
  if (role.rfind("ffn_", 0) == 0) {
    return "ffn";
  }
  if (role.rfind("shortconv.", 0) == 0) {
    return "shortconv";
  }
  return "other";
}

bool string_ends_with(std::string_view value, std::string_view suffix) {
  return value.size() >= suffix.size() &&
         value.substr(value.size() - suffix.size()) == suffix;
}

std::string replace_suffix(std::string_view value, std::string_view suffix,
                           std::string_view replacement) {
  std::string updated(value.substr(0, value.size() - suffix.size()));
  updated += replacement;
  return updated;
}

}  // namespace

LayerExecutionPlan build_layer_execution_plan(const WeightBindingTable& bindings,
                                              std::uint64_t layer_index) {
  LayerExecutionPlan plan;
  plan.path = bindings.path;
  plan.architecture = bindings.architecture;
  plan.layer_index = layer_index;

  for (const auto& binding : bindings.entries) {
    if (!binding.layer_index.has_value() || *binding.layer_index != layer_index) {
      continue;
    }

    LayerRoleExecutionBinding role;
    role.catalog_index = binding.catalog_index;
    role.name = binding.name;
    role.role = binding.role;
    role.group = role_group(binding.role);
    role.type_name = binding.type_name;
    role.dimensions = binding.dimensions;
    role.planned_bytes = binding.planned_bytes;
    role.cuda_resident = binding.cuda_resident;
    role.bound = binding.bound;
    role.cache_backed_execution = binding.cache_backed_execution;
    role.cache_backed_execution_bytes = binding.cache_backed_execution_bytes;
    role.loaded_tensor_index = binding.loaded_tensor_index;
    role.device_index = binding.device_index;
    role.buffer_bytes = binding.buffer_bytes;
    role.uploaded_bytes = binding.uploaded_bytes;

    if (role.group == "attention") {
      plan.has_attention = true;
    } else if (role.group == "ffn") {
      plan.has_ffn = true;
    } else if (role.group == "shortconv") {
      plan.has_shortconv = true;
    } else if (role.group == "norm") {
      plan.has_norm = true;
    }
    if (role.cuda_resident) {
      ++plan.cuda_resident_role_count;
    }
    if (role.cache_backed_execution) {
      ++plan.cache_backed_execution_role_count;
      add_bytes(plan.cache_backed_execution_bytes_total, role.cache_backed_execution_bytes,
                "layer execution cache-backed bytes");
    }
    if (role.bound) {
      ++plan.bound_role_count;
      add_bytes(plan.bound_bytes_total, role.buffer_bytes, "layer execution bound bytes");
      add_bytes(plan.uploaded_bytes_total, role.uploaded_bytes, "layer execution uploaded bytes");
    } else {
      ++plan.unbound_role_count;
    }
    add_bytes(plan.planned_bytes_total, role.planned_bytes, "layer execution planned bytes");
    plan.roles.push_back(std::move(role));
  }

  std::sort(plan.roles.begin(), plan.roles.end(), [](const auto& left, const auto& right) {
    return left.catalog_index < right.catalog_index;
  });
  plan.role_count = plan.roles.size();
  plan.ready = plan.role_count > 0 && plan.unbound_role_count == 0;
  return plan;
}

LayerExecutionPlan build_layer_execution_plan(const WeightBindingTable& bindings,
                                              const cubulate::model::ModelSpec& model,
                                              std::uint64_t layer_index) {
  auto plan = build_layer_execution_plan(bindings, layer_index);
  if (layer_index >= model.blocks.size()) {
    throw std::out_of_range("layer execution plan ModelSpec block index is out of range");
  }
  const auto& block = model.blocks[static_cast<std::size_t>(layer_index)];
  plan.model_spec_bound = true;
  plan.block_kind = block.kind;
  plan.attention_head_count = block.attention_head_count;
  plan.key_value_head_count = block.key_value_head_count;
  plan.key_head_dim = block.key_head_dim;
  plan.value_head_dim = block.value_head_dim;
  for (const auto& node : block.nodes) {
    plan.state_reads.insert(plan.state_reads.end(), node.state_reads.begin(), node.state_reads.end());
    plan.state_writes.insert(plan.state_writes.end(), node.state_writes.begin(), node.state_writes.end());
  }
  return plan;
}

const LayerRoleExecutionBinding* find_layer_role_by_name(const LayerExecutionPlan& plan,
                                                         std::string_view name) {
  const auto found = std::find_if(plan.roles.begin(), plan.roles.end(),
                                  [name](const auto& role) { return role.name == name; });
  return found == plan.roles.end() ? nullptr : &*found;
}

const LayerRoleExecutionBinding* find_layer_role_by_role(const LayerExecutionPlan& plan,
                                                         std::string_view role) {
  const auto found = std::find_if(plan.roles.begin(), plan.roles.end(),
                                  [role](const auto& entry) { return entry.role == role; });
  return found == plan.roles.end() ? nullptr : &*found;
}

std::string resolve_layer_ffn_norm_tensor_name(const LayerExecutionPlan& plan,
                                               const std::string& requested_tensor_name) {
  constexpr std::string_view kDefaultFfnNormRole = "ffn_norm.weight";
  constexpr std::string_view kFallbackRoles[] = {"post_attention_norm.weight",
                                                 "post_ffw_norm.weight",
                                                 "post_norm.weight"};

  if (requested_tensor_name.empty()) {
    for (const auto fallback_role : kFallbackRoles) {
      if (const auto* fallback = find_layer_role_by_role(plan, fallback_role); fallback != nullptr) {
        return fallback->name;
      }
    }
    if (const auto* direct = find_layer_role_by_role(plan, kDefaultFfnNormRole); direct != nullptr) {
      return direct->name;
    }
    return "blk." + std::to_string(plan.layer_index) + "." + std::string(kDefaultFfnNormRole);
  }

  if (find_layer_role_by_name(plan, requested_tensor_name) != nullptr) {
    return requested_tensor_name;
  }
  if (!string_ends_with(requested_tensor_name, kDefaultFfnNormRole)) {
    return requested_tensor_name;
  }

  for (const auto fallback_role : kFallbackRoles) {
    const auto fallback_name =
        replace_suffix(requested_tensor_name, kDefaultFfnNormRole, fallback_role);
    if (find_layer_role_by_name(plan, fallback_name) != nullptr) {
      return fallback_name;
    }
  }
  return requested_tensor_name;
}

}  // namespace cubulate::runtime
