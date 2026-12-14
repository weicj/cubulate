#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cubulate/runtime/layer_execution_plan.hpp"

namespace cubulate::runtime {

struct LayerShapeIssue {
  std::string code;
  std::string role;
  std::string message;
};

struct LayerTempBufferPlan {
  std::string name;
  std::string purpose;
  std::string element_type;
  std::vector<std::uint64_t> dimensions;
  std::uint64_t element_count{};
  std::uint64_t bytes{};
};

struct LayerSubgraphShapeContract {
  std::string name;
  bool present{};
  bool binding_ready{};
  bool shape_ready{};
  std::vector<std::string> roles;
  std::vector<std::string> missing_roles;
  std::vector<std::string> unbound_roles;
  std::uint64_t input_width{};
  std::uint64_t output_width{};
  std::uint64_t intermediate_width{};
  std::uint64_t projection_width{};
  bool packed_gate{};
  std::vector<LayerShapeIssue> issues;
};

struct LayerShapeContract {
  std::string path;
  std::string architecture;
  std::uint64_t layer_index{};
  bool layer_execution_plan_ready{};
  bool binding_ready{};
  bool shape_contract_ready{};
  bool layer_shape_contract_ready{};
  bool hidden_size_ready{};
  std::uint64_t hidden_size{};
  bool has_attention{};
  bool attention_shape_ready{};
  std::uint64_t attention_q_projection_size{};
  std::uint64_t attention_q_size{};
  bool attention_q_packed_gate{};
  std::uint64_t attention_kv_size{};
  bool has_ffn{};
  bool ffn_shape_ready{};
  std::uint64_t ffn_intermediate_size{};
  bool has_shortconv{};
  bool shortconv_shape_ready{};
  std::uint64_t shortconv_projection_size{};
  std::uint64_t shortconv_channel_size{};
  std::uint64_t shortconv_kernel_size{};
  std::uint64_t shortconv_state_size{};
  bool has_norm{};
  bool norm_shape_ready{};
  std::uint64_t temp_buffer_bytes_total{};
  std::uint64_t max_temp_buffer_bytes{};
  std::size_t unknown_role_count{};
  std::size_t issue_count{};
  std::vector<std::string> unknown_roles;
  std::vector<LayerTempBufferPlan> temp_buffers;
  std::vector<LayerSubgraphShapeContract> subgraphs;
  std::vector<LayerShapeIssue> issues;
};

LayerShapeContract build_layer_shape_contract(const LayerExecutionPlan& plan);

}  // namespace cubulate::runtime
