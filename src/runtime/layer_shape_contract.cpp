#include "cubulate/runtime/layer_shape_contract.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace cubulate::runtime {
namespace {

constexpr std::uint64_t kF32Bytes = 4;

void add_issue(std::vector<LayerShapeIssue>& issues, std::string code, std::string role,
               std::string message) {
  LayerShapeIssue issue;
  issue.code = std::move(code);
  issue.role = std::move(role);
  issue.message = std::move(message);
  issues.push_back(std::move(issue));
}

void add_bytes(std::uint64_t& target, std::uint64_t value, const std::string& context) {
  if (value > std::numeric_limits<std::uint64_t>::max() - target) {
    throw std::runtime_error(context + " overflow");
  }
  target += value;
}

std::uint64_t multiply_u64(std::uint64_t left, std::uint64_t right, const std::string& context) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::runtime_error(context + " overflow");
  }
  return left * right;
}

bool role_is(const LayerRoleExecutionBinding& role, std::string_view expected) {
  return role.role == expected;
}

const LayerRoleExecutionBinding* find_role(const LayerExecutionPlan& plan, std::string_view role) {
  const auto found = std::find_if(plan.roles.begin(), plan.roles.end(),
                                  [role](const auto& entry) { return entry.role == role; });
  return found == plan.roles.end() ? nullptr : &*found;
}

std::vector<const LayerRoleExecutionBinding*> roles_in_group(const LayerExecutionPlan& plan,
                                                             std::string_view group) {
  std::vector<const LayerRoleExecutionBinding*> roles;
  for (const auto& role : plan.roles) {
    if (role.group == group) {
      roles.push_back(&role);
    }
  }
  return roles;
}

std::uint64_t rows(const LayerRoleExecutionBinding& role) {
  return role.dimensions.size() >= 2 ? role.dimensions[1] : 0;
}

std::uint64_t cols(const LayerRoleExecutionBinding& role) {
  return role.dimensions.empty() ? 0 : role.dimensions[0];
}

std::uint64_t vector_width(const LayerRoleExecutionBinding& role) {
  return role.dimensions.size() == 1 ? role.dimensions[0] : 0;
}

bool is_executable_weight_rank(const LayerRoleExecutionBinding& role) {
  return role.dimensions.size() == 2;
}

bool is_norm_vector(const LayerRoleExecutionBinding& role) { return role.dimensions.size() == 1; }

bool is_hidden_norm_role(const LayerRoleExecutionBinding& role) {
  return role.role == "attn_norm.weight" || role.role == "ffn_norm.weight" ||
         role.role == "post_attention_norm.weight" || role.role == "post_ffw_norm.weight" ||
         role.role == "post_norm.weight";
}

bool is_known_norm_role(const LayerRoleExecutionBinding& role) {
  return is_hidden_norm_role(role) || role.role == "attn_q_norm.weight" ||
         role.role == "attn_k_norm.weight";
}

bool is_known_auxiliary_role(const LayerRoleExecutionBinding& role) {
  return role.role == "inp_gate.weight" || role.role == "layer_output_scale.weight" ||
         role.role == "proj.weight";
}

bool is_shortconv_kernel(const LayerRoleExecutionBinding& role) {
  return role.dimensions.size() == 2 && role.role == "shortconv.conv.weight";
}

bool role_known_for_shape(const LayerRoleExecutionBinding& role) {
  if (is_known_auxiliary_role(role)) {
    return true;
  }
  if (role.group == "norm") {
    return is_norm_vector(role) && is_known_norm_role(role);
  }
  if (role.group == "attention") {
    return is_executable_weight_rank(role);
  }
  if (role.group == "ffn") {
    return is_executable_weight_rank(role);
  }
  if (role.group == "shortconv") {
    return is_executable_weight_rank(role);
  }
  return false;
}

void add_temp_buffer(LayerShapeContract& contract, std::string name, std::string purpose,
                     std::vector<std::uint64_t> dimensions) {
  LayerTempBufferPlan buffer;
  buffer.name = std::move(name);
  buffer.purpose = std::move(purpose);
  buffer.element_type = "F32";
  buffer.dimensions = std::move(dimensions);
  buffer.element_count = 1;
  for (const auto dimension : buffer.dimensions) {
    buffer.element_count = multiply_u64(buffer.element_count, dimension, buffer.name);
  }
  buffer.bytes = multiply_u64(buffer.element_count, kF32Bytes, buffer.name);
  add_bytes(contract.temp_buffer_bytes_total, buffer.bytes, "layer temp buffer bytes");
  contract.max_temp_buffer_bytes = std::max(contract.max_temp_buffer_bytes, buffer.bytes);
  contract.temp_buffers.push_back(std::move(buffer));
}

void add_role_to_subgraph(LayerSubgraphShapeContract& subgraph,
                          const LayerRoleExecutionBinding& role) {
  subgraph.roles.push_back(role.role);
  if (!role.bound) {
    subgraph.unbound_roles.push_back(role.role);
  }
}

void add_missing_role(LayerSubgraphShapeContract& subgraph, std::string role) {
  subgraph.missing_roles.push_back(std::move(role));
}

std::uint64_t infer_hidden_size_from_norms(const LayerExecutionPlan& plan) {
  std::uint64_t hidden = 0;
  for (const auto& role : plan.roles) {
    if (role.group != "norm" || !is_hidden_norm_role(role) || !is_norm_vector(role)) {
      continue;
    }
    const auto width = vector_width(role);
    if (width > hidden) {
      hidden = width;
    }
  }
  return hidden;
}

std::uint64_t infer_hidden_size_from_weights(const LayerExecutionPlan& plan) {
  std::uint64_t hidden = 0;
  for (const auto& role : plan.roles) {
    if (!is_executable_weight_rank(role)) {
      continue;
    }
    if (role_is(role, "ffn_gate.weight") || role_is(role, "ffn_up.weight") ||
        role_is(role, "shortconv.in_proj.weight") || role_is(role, "shortconv.out_proj.weight") ||
        role.group == "attention") {
      hidden = std::max(hidden, cols(role));
    }
    if (role_is(role, "ffn_down.weight")) {
      hidden = std::max(hidden, rows(role));
    }
  }
  return hidden;
}

void finalize_subgraph(LayerSubgraphShapeContract& subgraph) {
  subgraph.binding_ready = subgraph.present && subgraph.unbound_roles.empty();
  subgraph.shape_ready =
      subgraph.present && subgraph.missing_roles.empty() && subgraph.issues.empty();
}

LayerSubgraphShapeContract build_norm_contract(const LayerExecutionPlan& plan,
                                               std::uint64_t hidden_size, bool hidden_size_ready) {
  LayerSubgraphShapeContract subgraph;
  subgraph.name = "norm";
  subgraph.input_width = hidden_size;
  subgraph.output_width = hidden_size;

  for (const auto& role : plan.roles) {
    if (role.group != "norm") {
      continue;
    }
    subgraph.present = true;
    add_role_to_subgraph(subgraph, role);
    if (!is_norm_vector(role)) {
      add_issue(subgraph.issues, "rank_mismatch", role.role, "norm role must be rank-1");
      continue;
    }
    if (!is_hidden_norm_role(role)) {
      continue;
    }
    if (hidden_size_ready && vector_width(role) != hidden_size) {
      add_issue(subgraph.issues, "hidden_size_mismatch", role.role,
                "norm vector width does not match hidden_size");
    }
  }

  finalize_subgraph(subgraph);
  return subgraph;
}

LayerSubgraphShapeContract build_ffn_contract(const LayerExecutionPlan& plan,
                                              std::uint64_t hidden_size, bool hidden_size_ready) {
  LayerSubgraphShapeContract subgraph;
  subgraph.name = "ffn";
  subgraph.input_width = hidden_size;
  subgraph.output_width = hidden_size;

  const auto* gate = find_role(plan, "ffn_gate.weight");
  const auto* up = find_role(plan, "ffn_up.weight");
  const auto* down = find_role(plan, "ffn_down.weight");

  if (gate != nullptr || up != nullptr || down != nullptr) {
    subgraph.present = true;
  }
  if (gate != nullptr) {
    add_role_to_subgraph(subgraph, *gate);
  } else if (subgraph.present) {
    add_missing_role(subgraph, "ffn_gate.weight");
  }
  if (up != nullptr) {
    add_role_to_subgraph(subgraph, *up);
  } else if (subgraph.present) {
    add_missing_role(subgraph, "ffn_up.weight");
  }
  if (down != nullptr) {
    add_role_to_subgraph(subgraph, *down);
  } else if (subgraph.present) {
    add_missing_role(subgraph, "ffn_down.weight");
  }

  if (gate != nullptr && !is_executable_weight_rank(*gate)) {
    add_issue(subgraph.issues, "rank_mismatch", gate->role, "ffn gate must be rank-2");
  }
  if (up != nullptr && !is_executable_weight_rank(*up)) {
    add_issue(subgraph.issues, "rank_mismatch", up->role, "ffn up must be rank-2");
  }
  if (down != nullptr && !is_executable_weight_rank(*down)) {
    add_issue(subgraph.issues, "rank_mismatch", down->role, "ffn down must be rank-2");
  }

  if (gate != nullptr && up != nullptr && is_executable_weight_rank(*gate) &&
      is_executable_weight_rank(*up)) {
    if (cols(*gate) != cols(*up)) {
      add_issue(subgraph.issues, "input_width_mismatch", up->role,
                "ffn gate/up input widths must match");
    }
    if (rows(*gate) != rows(*up)) {
      add_issue(subgraph.issues, "intermediate_width_mismatch", up->role,
                "ffn gate/up intermediate widths must match");
    }
    subgraph.intermediate_width = rows(*gate);
  }
  if (down != nullptr && is_executable_weight_rank(*down)) {
    if (subgraph.intermediate_width != 0 && cols(*down) != subgraph.intermediate_width) {
      add_issue(subgraph.issues, "down_input_mismatch", down->role,
                "ffn down input width must match gate/up intermediate width");
    }
    if (hidden_size_ready && rows(*down) != hidden_size) {
      add_issue(subgraph.issues, "output_width_mismatch", down->role,
                "ffn down output width must match hidden_size");
    }
    if (subgraph.intermediate_width == 0) {
      subgraph.intermediate_width = cols(*down);
    }
  }
  if (gate != nullptr && is_executable_weight_rank(*gate) && hidden_size_ready &&
      cols(*gate) != hidden_size) {
    add_issue(subgraph.issues, "input_width_mismatch", gate->role,
              "ffn gate input width must match hidden_size");
  }
  if (up != nullptr && is_executable_weight_rank(*up) && hidden_size_ready &&
      cols(*up) != hidden_size) {
    add_issue(subgraph.issues, "input_width_mismatch", up->role,
              "ffn up input width must match hidden_size");
  }

  finalize_subgraph(subgraph);
  return subgraph;
}

LayerSubgraphShapeContract build_shortconv_contract(const LayerExecutionPlan& plan,
                                                    std::uint64_t hidden_size,
                                                    bool hidden_size_ready) {
  LayerSubgraphShapeContract subgraph;
  subgraph.name = "shortconv";
  subgraph.input_width = hidden_size;
  subgraph.output_width = hidden_size;

  const auto* in_proj = find_role(plan, "shortconv.in_proj.weight");
  const auto* conv = find_role(plan, "shortconv.conv.weight");
  const auto* out_proj = find_role(plan, "shortconv.out_proj.weight");

  if (in_proj != nullptr || conv != nullptr || out_proj != nullptr) {
    subgraph.present = true;
  }
  if (in_proj != nullptr) {
    add_role_to_subgraph(subgraph, *in_proj);
  } else if (subgraph.present) {
    add_missing_role(subgraph, "shortconv.in_proj.weight");
  }
  if (conv != nullptr) {
    add_role_to_subgraph(subgraph, *conv);
  } else if (subgraph.present) {
    add_missing_role(subgraph, "shortconv.conv.weight");
  }
  if (out_proj != nullptr) {
    add_role_to_subgraph(subgraph, *out_proj);
  } else if (subgraph.present) {
    add_missing_role(subgraph, "shortconv.out_proj.weight");
  }

  if (in_proj != nullptr && !is_executable_weight_rank(*in_proj)) {
    add_issue(subgraph.issues, "rank_mismatch", in_proj->role,
              "shortconv input projection must be rank-2");
  }
  if (conv != nullptr && !is_shortconv_kernel(*conv)) {
    add_issue(subgraph.issues, "rank_mismatch", conv->role, "shortconv kernel must be rank-2");
  }
  if (out_proj != nullptr && !is_executable_weight_rank(*out_proj)) {
    add_issue(subgraph.issues, "rank_mismatch", out_proj->role,
              "shortconv output projection must be rank-2");
  }

  if (in_proj != nullptr && is_executable_weight_rank(*in_proj)) {
    subgraph.intermediate_width = rows(*in_proj);
    if (hidden_size_ready && cols(*in_proj) != hidden_size) {
      add_issue(subgraph.issues, "input_width_mismatch", in_proj->role,
                "shortconv input projection width must match hidden_size");
    }
    if (hidden_size_ready && rows(*in_proj) != multiply_u64(hidden_size, 3, "shortconv in_proj")) {
      add_issue(subgraph.issues, "projection_width_mismatch", in_proj->role,
                "shortconv input projection output width must be 3*hidden_size");
    }
  }
  if (conv != nullptr && is_shortconv_kernel(*conv)) {
    if (hidden_size_ready && rows(*conv) != hidden_size) {
      add_issue(subgraph.issues, "kernel_channel_mismatch", conv->role,
                "shortconv kernel channel count must match hidden_size");
    }
  }
  if (out_proj != nullptr && is_executable_weight_rank(*out_proj)) {
    if (hidden_size_ready && cols(*out_proj) != hidden_size) {
      add_issue(subgraph.issues, "output_projection_input_mismatch", out_proj->role,
                "shortconv output projection input width must match hidden_size");
    }
    if (hidden_size_ready && rows(*out_proj) != hidden_size) {
      add_issue(subgraph.issues, "output_width_mismatch", out_proj->role,
                "shortconv output projection width must match hidden_size");
    }
  }

  finalize_subgraph(subgraph);
  return subgraph;
}

LayerSubgraphShapeContract build_attention_contract(const LayerExecutionPlan& plan,
                                                    std::uint64_t hidden_size,
                                                    bool hidden_size_ready) {
  LayerSubgraphShapeContract subgraph;
  subgraph.name = "attention";
  subgraph.input_width = hidden_size;
  subgraph.output_width = hidden_size;

  const auto* q = find_role(plan, "attn_q.weight");
  const auto* k = find_role(plan, "attn_k.weight");
  const auto* v = find_role(plan, "attn_v.weight");
  const auto* output = find_role(plan, "attn_output.weight");
  const auto attention_roles = roles_in_group(plan, "attention");
  subgraph.present = !attention_roles.empty();
  for (const auto* role : attention_roles) {
    add_role_to_subgraph(subgraph, *role);
    if (!is_executable_weight_rank(*role)) {
      add_issue(subgraph.issues, "rank_mismatch", role->role,
                "attention projection must be rank-2");
      continue;
    }
    if (!role_is(*role, "attn_output.weight") && hidden_size_ready && cols(*role) != hidden_size) {
      add_issue(subgraph.issues, "input_width_mismatch", role->role,
                "attention projection input width must match hidden_size");
    }
    if (role_is(*role, "attn_q.weight")) {
      subgraph.projection_width = std::max(subgraph.projection_width, rows(*role));
    }
  }

  const bool has_q = q != nullptr;
  const bool has_k = k != nullptr;
  const bool has_v = v != nullptr;
  const bool has_output = output != nullptr;
  const bool complete_named_set = has_q && has_k && has_v && has_output;
  if (subgraph.present && !complete_named_set) {
    add_issue(subgraph.issues, "incomplete_attention_roles", "attention",
              "attention roles are present but do not form q/k/v/output set");
  }
  if (output != nullptr && is_executable_weight_rank(*output) && hidden_size_ready &&
      rows(*output) != hidden_size) {
    add_issue(subgraph.issues, "output_width_mismatch", output->role,
              "attention output width must match hidden_size");
  }

  if (output != nullptr && is_executable_weight_rank(*output)) {
    subgraph.intermediate_width = cols(*output);
  }
  if (q != nullptr && is_executable_weight_rank(*q) && subgraph.intermediate_width > 0) {
    if (subgraph.projection_width == subgraph.intermediate_width) {
      subgraph.packed_gate = false;
    } else if (subgraph.projection_width ==
               multiply_u64(subgraph.intermediate_width, 2, "packed attention q width")) {
      subgraph.packed_gate = true;
    } else {
      add_issue(subgraph.issues, "q_projection_width_mismatch", q->role,
                "attention Q projection width must match output width or packed Q||gate width");
    }
  }
  if (output != nullptr && is_executable_weight_rank(*output) && subgraph.intermediate_width == 0) {
    add_issue(subgraph.issues, "output_input_width_mismatch", output->role,
              "attention output input width must be greater than zero");
  }

  finalize_subgraph(subgraph);
  return subgraph;
}

}  // namespace

LayerShapeContract build_layer_shape_contract(const LayerExecutionPlan& plan) {
  LayerShapeContract contract;
  contract.path = plan.path;
  contract.architecture = plan.architecture;
  contract.layer_index = plan.layer_index;
  contract.layer_execution_plan_ready = plan.ready;
  contract.binding_ready = plan.role_count > 0 && plan.unbound_role_count == 0;

  contract.hidden_size = infer_hidden_size_from_norms(plan);
  if (contract.hidden_size == 0) {
    contract.hidden_size = infer_hidden_size_from_weights(plan);
  }
  contract.hidden_size_ready = contract.hidden_size > 0;

  for (const auto& role : plan.roles) {
    if (!role_known_for_shape(role)) {
      ++contract.unknown_role_count;
      contract.unknown_roles.push_back(role.role);
      add_issue(contract.issues, "unknown_role_shape", role.role,
                "role is not covered by the layer shape contract");
    }
  }

  auto norm = build_norm_contract(plan, contract.hidden_size, contract.hidden_size_ready);
  auto ffn = build_ffn_contract(plan, contract.hidden_size, contract.hidden_size_ready);
  auto shortconv = build_shortconv_contract(plan, contract.hidden_size, contract.hidden_size_ready);
  auto attention = build_attention_contract(plan, contract.hidden_size, contract.hidden_size_ready);

  contract.has_norm = norm.present;
  contract.norm_shape_ready = !norm.present || norm.shape_ready;
  contract.has_ffn = ffn.present;
  contract.ffn_shape_ready = !ffn.present || ffn.shape_ready;
  contract.ffn_intermediate_size = ffn.intermediate_width;
  contract.has_shortconv = shortconv.present;
  contract.shortconv_shape_ready = !shortconv.present || shortconv.shape_ready;
  contract.shortconv_projection_size = shortconv.intermediate_width;
  if (const auto* conv = find_role(plan, "shortconv.conv.weight");
      conv != nullptr && conv->dimensions.size() == 2) {
    contract.shortconv_kernel_size = conv->dimensions[0];
    contract.shortconv_channel_size = conv->dimensions[1];
  }
  if (contract.shortconv_channel_size == 0) {
    contract.shortconv_channel_size = contract.hidden_size;
  }
  if (contract.shortconv_kernel_size > 0 && contract.shortconv_channel_size > 0) {
    contract.shortconv_state_size = multiply_u64(
        contract.shortconv_kernel_size, contract.shortconv_channel_size, "shortconv state size");
  }
  contract.has_attention = attention.present;
  contract.attention_shape_ready = !attention.present || attention.shape_ready;
  contract.attention_q_projection_size =
      attention.projection_width > 0 ? attention.projection_width : attention.intermediate_width;
  contract.attention_q_size = attention.intermediate_width;
  contract.attention_q_packed_gate = attention.packed_gate;
  if (const auto* key = find_role(plan, "attn_k.weight");
      key != nullptr && is_executable_weight_rank(*key)) {
    contract.attention_kv_size = rows(*key);
  }

  if (contract.hidden_size_ready) {
    add_temp_buffer(contract, "residual", "layer input/output residual staging",
                    {contract.hidden_size});
  }
  if (contract.has_norm && contract.hidden_size_ready) {
    add_temp_buffer(contract, "norm_output", "normalized hidden activation",
                    {contract.hidden_size});
  }
  if (contract.has_attention && contract.attention_shape_ready) {
    if (contract.attention_q_projection_size > 0 &&
        contract.attention_q_projection_size != contract.attention_q_size) {
      add_temp_buffer(contract, "attention_q_projection", "attention raw query projection",
                      {contract.attention_q_projection_size});
    }
    if (contract.attention_q_size > 0) {
      add_temp_buffer(contract, "attention_q", "attention query projection",
                      {contract.attention_q_size});
      if (contract.attention_q_packed_gate) {
        add_temp_buffer(contract, "attention_q_gate", "attention packed Q gate",
                        {contract.attention_q_size});
      }
    }
    if (contract.attention_kv_size > 0) {
      add_temp_buffer(contract, "attention_k", "attention key projection",
                      {contract.attention_kv_size});
      add_temp_buffer(contract, "attention_v", "attention value projection",
                      {contract.attention_kv_size});
    }
    if (contract.hidden_size_ready) {
      add_temp_buffer(contract, "attention_output", "attention output projection",
                      {contract.hidden_size});
    }
  }
  if (contract.has_shortconv && contract.shortconv_shape_ready &&
      contract.shortconv_projection_size > 0) {
    add_temp_buffer(contract, "shortconv_projection", "short convolution projection",
                    {contract.shortconv_projection_size});
    if (contract.shortconv_state_size > 0) {
      add_temp_buffer(contract, "shortconv_state", "short convolution rolling state",
                      {contract.shortconv_channel_size, contract.shortconv_kernel_size});
    }
    if (contract.hidden_size_ready) {
      add_temp_buffer(contract, "shortconv_output", "short convolution output",
                      {contract.hidden_size});
    }
  }
  if (contract.has_ffn && contract.ffn_shape_ready && contract.ffn_intermediate_size > 0) {
    add_temp_buffer(contract, "ffn_gate", "ffn gate activation", {contract.ffn_intermediate_size});
    add_temp_buffer(contract, "ffn_up", "ffn up activation", {contract.ffn_intermediate_size});
    add_temp_buffer(contract, "ffn_fused", "ffn fused activation",
                    {contract.ffn_intermediate_size});
    if (contract.hidden_size_ready) {
      add_temp_buffer(contract, "ffn_output", "ffn output activation", {contract.hidden_size});
    }
  }

  contract.subgraphs.push_back(std::move(norm));
  contract.subgraphs.push_back(std::move(attention));
  contract.subgraphs.push_back(std::move(shortconv));
  contract.subgraphs.push_back(std::move(ffn));

  for (const auto& subgraph : contract.subgraphs) {
    contract.issues.insert(contract.issues.end(), subgraph.issues.begin(), subgraph.issues.end());
  }
  contract.issue_count = contract.issues.size();
  contract.shape_contract_ready =
      plan.role_count > 0 && contract.hidden_size_ready && contract.unknown_role_count == 0 &&
      contract.issue_count == 0 && contract.norm_shape_ready && contract.attention_shape_ready &&
      contract.shortconv_shape_ready && contract.ffn_shape_ready;
  contract.layer_shape_contract_ready = contract.shape_contract_ready;
  return contract;
}

}  // namespace cubulate::runtime
