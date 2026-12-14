#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "cubulate/model/model_ir.hpp"
#include "cubulate/runtime/weight_binding.hpp"

namespace cubulate::runtime {

struct LayerRoleExecutionBinding {
  std::size_t catalog_index{};
  std::string name;
  std::string role;
  std::string group;
  std::string type_name;
  std::vector<std::uint64_t> dimensions;
  std::uint64_t planned_bytes{};
  bool cuda_resident{};
  bool bound{};
  bool cache_backed_execution{};
  std::uint64_t cache_backed_execution_bytes{};
  std::optional<std::size_t> loaded_tensor_index;
  int device_index{-1};
  std::uint64_t buffer_bytes{};
  std::uint64_t uploaded_bytes{};
};

struct LayerExecutionPlan {
  std::string path;
  std::string architecture;
  std::uint64_t layer_index{};
  bool ready{};
  std::size_t role_count{};
  std::size_t bound_role_count{};
  std::size_t unbound_role_count{};
  std::size_t cuda_resident_role_count{};
  std::size_t cache_backed_execution_role_count{};
  std::uint64_t planned_bytes_total{};
  std::uint64_t bound_bytes_total{};
  std::uint64_t uploaded_bytes_total{};
  std::uint64_t cache_backed_execution_bytes_total{};
  bool has_attention{};
  bool has_ffn{};
  bool has_shortconv{};
  bool has_norm{};
  bool model_spec_bound{};
  cubulate::model::BlockKind block_kind{cubulate::model::BlockKind::Standard};
  std::uint64_t attention_head_count{};
  std::uint64_t key_value_head_count{};
  std::uint64_t key_head_dim{};
  std::uint64_t value_head_dim{};
  std::vector<std::string> state_reads;
  std::vector<std::string> state_writes;
  std::vector<LayerRoleExecutionBinding> roles;
};

LayerExecutionPlan build_layer_execution_plan(const WeightBindingTable& bindings,
                                              std::uint64_t layer_index);

// Preferred overload during the adapter migration.  The legacy overload
// remains available for synthetic/manual plans without a ModelSpec.
LayerExecutionPlan build_layer_execution_plan(const WeightBindingTable& bindings,
                                              const cubulate::model::ModelSpec& model,
                                              std::uint64_t layer_index);

const LayerRoleExecutionBinding* find_layer_role_by_name(const LayerExecutionPlan& plan,
                                                         std::string_view name);

const LayerRoleExecutionBinding* find_layer_role_by_role(const LayerExecutionPlan& plan,
                                                         std::string_view role);

std::string resolve_layer_ffn_norm_tensor_name(const LayerExecutionPlan& plan,
                                               const std::string& requested_tensor_name);

}  // namespace cubulate::runtime
