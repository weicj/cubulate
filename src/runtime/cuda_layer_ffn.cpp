#include "cubulate/runtime/cuda_layer_ffn.hpp"

#include <limits>
#include <stdexcept>
#include <string>

namespace cubulate::runtime {
namespace {

const LayerRoleExecutionBinding* find_layer_role_or_throw(const LayerExecutionPlan& plan,
                                                          const std::string& role_name,
                                                          const std::string& context) {
  for (const auto& role : plan.roles) {
    if (role.role == role_name) {
      return &role;
    }
  }
  throw std::runtime_error(context + " could not find layer role: " + role_name);
}

LayerWorkspaceBuffer& find_layer_workspace_buffer_or_throw(LayerWorkspace& workspace,
                                                           const std::string& buffer_name,
                                                           const std::string& context) {
  for (auto& buffer : workspace.buffers) {
    if (buffer.name == buffer_name) {
      if (buffer.buffer == nullptr) {
        throw std::runtime_error(context +
                                 " workspace buffer has no CUDA allocation: " + buffer_name);
      }
      return buffer;
    }
  }
  throw std::runtime_error(context + " could not find workspace buffer: " + buffer_name);
}

std::uint32_t kquant_type_from_name(const std::string& type_name, const std::string& context) {
  if (type_name == "Q4_K") {
    return 12;
  }
  if (type_name == "Q5_K") {
    return 13;
  }
  if (type_name == "Q6_K") {
    return 14;
  }
  throw std::runtime_error(context + " requires Q4_K, Q5_K, or Q6_K tensors");
}

std::uint64_t checked_multiply_u64(std::uint64_t left, std::uint64_t right,
                                   const std::string& context) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::runtime_error(context + " overflow");
  }
  return left * right;
}

std::size_t to_size(std::uint64_t value, const std::string& context) {
  if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error(context + " is too large for this platform");
  }
  return static_cast<std::size_t>(value);
}

void validate_projection_role(const LayerRoleExecutionBinding& role,
                              const std::string& expected_role, std::uint64_t hidden_size,
                              std::uint64_t intermediate_size, const LoadedCudaModel& model,
                              const std::string& context) {
  if (role.role != expected_role || role.group != "ffn") {
    throw std::runtime_error(context + " selected role mismatch");
  }
  if (role.dimensions.size() != 2 || role.dimensions[0] != hidden_size ||
      role.dimensions[1] != intermediate_size) {
    throw std::runtime_error(context + " FFN projection shape mismatch: " + role.name);
  }
  if (!role.bound || !role.cuda_resident || !role.loaded_tensor_index.has_value()) {
    throw std::runtime_error(context + " selected FFN role is not CUDA resident: " + role.name);
  }
  if (*role.loaded_tensor_index >= model.loaded_tensors.size()) {
    throw std::runtime_error(context + " loaded tensor index is out of range");
  }
  if (model.loaded_tensors.at(*role.loaded_tensor_index).buffer == nullptr) {
    throw std::runtime_error(context + " selected FFN tensor has no buffer: " + role.name);
  }
}

void validate_down_role(const LayerRoleExecutionBinding& role, std::uint64_t hidden_size,
                        std::uint64_t intermediate_size, const LoadedCudaModel& model,
                        const std::string& context) {
  if (role.role != "ffn_down.weight" || role.group != "ffn") {
    throw std::runtime_error(context + " selected down role mismatch");
  }
  if (role.dimensions.size() != 2 || role.dimensions[0] != intermediate_size ||
      role.dimensions[1] != hidden_size) {
    throw std::runtime_error(context + " FFN down shape mismatch: " + role.name);
  }
  if (!role.bound || !role.cuda_resident || !role.loaded_tensor_index.has_value()) {
    throw std::runtime_error(context + " selected down role is not CUDA resident: " + role.name);
  }
  if (*role.loaded_tensor_index >= model.loaded_tensors.size()) {
    throw std::runtime_error(context + " loaded down tensor index is out of range");
  }
  if (model.loaded_tensors.at(*role.loaded_tensor_index).buffer == nullptr) {
    throw std::runtime_error(context + " selected down tensor has no buffer: " + role.name);
  }
}

void validate_workspace_buffer(const LayerWorkspaceBuffer& buffer, const std::string& expected_name,
                               std::uint64_t expected_elements, std::uint64_t required_bytes,
                               int device_index, const std::string& context) {
  if (buffer.name != expected_name) {
    throw std::runtime_error(context + " workspace name mismatch");
  }
  if (buffer.element_type != "F32") {
    throw std::runtime_error(context + " workspace buffer must be F32: " + buffer.name);
  }
  if (buffer.device_index != device_index) {
    throw std::runtime_error(context + " workspace buffer is on the wrong device: " + buffer.name);
  }
  if (buffer.dimensions.size() != 1 || buffer.dimensions[0] != expected_elements) {
    throw std::runtime_error(context + " workspace shape mismatch: " + buffer.name);
  }
  if (buffer.element_count != expected_elements) {
    throw std::runtime_error(context + " workspace element count mismatch: " + buffer.name);
  }
  if (buffer.allocated_bytes < required_bytes ||
      buffer.buffer->size_bytes() < static_cast<std::size_t>(required_bytes)) {
    throw std::runtime_error(context + " workspace buffer is too small: " + buffer.name);
  }
}

CudaLayerFfnTensorState tensor_state(const LayerRoleExecutionBinding& role, std::uint32_t ggml_type,
                                     const cubulate::cuda::DeviceBuffer& buffer,
                                     std::size_t required_encoded_bytes) {
  CudaLayerFfnTensorState state;
  state.tensor_name = role.name;
  state.role = role.role;
  state.type_name = role.type_name;
  state.ggml_type = ggml_type;
  state.dimensions = role.dimensions;
  state.loaded_tensor_index = *role.loaded_tensor_index;
  state.resident_buffer_bytes = static_cast<std::uint64_t>(buffer.size_bytes());
  state.required_encoded_bytes = required_encoded_bytes;
  return state;
}

CudaLayerFfnWorkspaceState workspace_state(const LayerWorkspaceBuffer& buffer) {
  CudaLayerFfnWorkspaceState state;
  state.name = buffer.name;
  state.allocated_bytes = buffer.allocated_bytes;
  return state;
}

}  // namespace

CudaLayerFfnResult compute_cuda_layer_ffn(const LoadedCudaModel& model,
                                          const CudaLayerFfnOptions& options,
                                          const cubulate::cuda::DeviceBuffer& hidden) {
  constexpr const char* kContext = "CUDA layer FFN";

  const auto plan = build_layer_execution_plan(model.weight_bindings, options.layer_index);
  const auto contract = build_layer_shape_contract(plan);
  auto workspace = allocate_layer_workspace(contract, model.options.device_index);
  if (!workspace.workspace_ready) {
    throw std::runtime_error("CUDA layer FFN requires a ready layer workspace");
  }
  if (!contract.has_ffn || !contract.ffn_shape_ready || !contract.hidden_size_ready ||
      contract.hidden_size == 0 || contract.ffn_intermediate_size == 0) {
    throw std::runtime_error("CUDA layer FFN requires a ready FFN shape contract");
  }
  if (hidden.device_index() != model.options.device_index) {
    throw std::runtime_error("CUDA layer FFN hidden input is on the wrong device");
  }
  const auto hidden_bytes = checked_multiply_u64(contract.hidden_size, sizeof(float),
                                                 "CUDA layer FFN hidden input bytes");
  if (hidden.size_bytes() < to_size(hidden_bytes, "CUDA layer FFN hidden input bytes")) {
    throw std::runtime_error("CUDA layer FFN hidden input buffer is too small");
  }

  const auto& gate_role = *find_layer_role_or_throw(plan, "ffn_gate.weight", kContext);
  const auto& up_role = *find_layer_role_or_throw(plan, "ffn_up.weight", kContext);
  const auto& down_role = *find_layer_role_or_throw(plan, "ffn_down.weight", kContext);
  validate_projection_role(gate_role, "ffn_gate.weight", contract.hidden_size,
                           contract.ffn_intermediate_size, model, kContext);
  validate_projection_role(up_role, "ffn_up.weight", contract.hidden_size,
                           contract.ffn_intermediate_size, model, kContext);
  validate_down_role(down_role, contract.hidden_size, contract.ffn_intermediate_size, model,
                     kContext);

  const auto gate_ggml_type = kquant_type_from_name(gate_role.type_name, "CUDA layer FFN gate");
  const auto up_ggml_type = kquant_type_from_name(up_role.type_name, "CUDA layer FFN up");
  const auto down_ggml_type = kquant_type_from_name(down_role.type_name, "CUDA layer FFN down");

  auto& gate_workspace = find_layer_workspace_buffer_or_throw(workspace, "ffn_gate", kContext);
  auto& up_workspace = find_layer_workspace_buffer_or_throw(workspace, "ffn_up", kContext);
  auto& fused_workspace = find_layer_workspace_buffer_or_throw(workspace, "ffn_fused", kContext);
  auto& output_workspace = find_layer_workspace_buffer_or_throw(workspace, "ffn_output", kContext);
  const auto intermediate_bytes = checked_multiply_u64(
      contract.ffn_intermediate_size, sizeof(float), "CUDA layer FFN intermediate bytes");
  validate_workspace_buffer(gate_workspace, "ffn_gate", contract.ffn_intermediate_size,
                            intermediate_bytes, model.options.device_index, kContext);
  validate_workspace_buffer(up_workspace, "ffn_up", contract.ffn_intermediate_size,
                            intermediate_bytes, model.options.device_index, kContext);
  validate_workspace_buffer(fused_workspace, "ffn_fused", contract.ffn_intermediate_size,
                            intermediate_bytes, model.options.device_index, kContext);
  validate_workspace_buffer(output_workspace, "ffn_output", contract.hidden_size, hidden_bytes,
                            model.options.device_index, kContext);

  const auto& gate_resident = model.loaded_tensors.at(*gate_role.loaded_tensor_index);
  const auto& up_resident = model.loaded_tensors.at(*up_role.loaded_tensor_index);
  const auto& down_resident = model.loaded_tensors.at(*down_role.loaded_tensor_index);
  const auto width_size =
      to_size(contract.ffn_intermediate_size, "CUDA layer FFN intermediate size");
  const auto hidden_size = to_size(contract.hidden_size, "CUDA layer FFN hidden size");

  CudaLayerFfnResult result;
  result.device_index = model.options.device_index;
  result.layer_index = options.layer_index;
  result.hidden_size = contract.hidden_size;
  result.ffn_intermediate_size = contract.ffn_intermediate_size;
  result.plan = plan;
  result.contract = contract;
  result.gate_projection = cubulate::cuda::kquant_matvec_f32_device_into(
      *gate_resident.buffer, gate_ggml_type, gate_role.dimensions, hidden, *gate_workspace.buffer,
      width_size);
  result.up_projection = cubulate::cuda::kquant_matvec_f32_device_into(
      *up_resident.buffer, up_ggml_type, up_role.dimensions, hidden, *up_workspace.buffer,
      width_size);
  result.fuse = cubulate::cuda::silu_gate_f32_device_into(*gate_workspace.buffer, *up_workspace.buffer,
                                                      *fused_workspace.buffer,
                                                      contract.ffn_intermediate_size);
  result.down_projection = cubulate::cuda::kquant_matvec_f32_device_into(
      *down_resident.buffer, down_ggml_type, down_role.dimensions, *fused_workspace.buffer,
      *output_workspace.buffer, hidden_size);
  result.gate = tensor_state(gate_role, gate_ggml_type, *gate_resident.buffer,
                             result.gate_projection.encoded_bytes);
  result.up =
      tensor_state(up_role, up_ggml_type, *up_resident.buffer, result.up_projection.encoded_bytes);
  result.down = tensor_state(down_role, down_ggml_type, *down_resident.buffer,
                             result.down_projection.encoded_bytes);
  result.gate_workspace = workspace_state(gate_workspace);
  result.up_workspace = workspace_state(up_workspace);
  result.fused_workspace = workspace_state(fused_workspace);
  result.output_workspace = workspace_state(output_workspace);
  result.workspace = std::move(workspace);
  return result;
}

}  // namespace cubulate::runtime
