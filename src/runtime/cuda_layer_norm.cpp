#include "cubulate/runtime/cuda_layer_norm.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace cubulate::runtime {
namespace {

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

bool role_is_rmsnorm_candidate(const LayerRoleExecutionBinding& role, std::uint64_t hidden_size) {
  return role.group == "norm" && role.type_name == "F32" && role.dimensions.size() == 1 &&
         !role.dimensions.empty() && role.dimensions[0] == hidden_size;
}

std::size_t count_rmsnorm_candidates(const LayerExecutionPlan& plan, std::uint64_t hidden_size) {
  return static_cast<std::size_t>(std::count_if(
      plan.roles.begin(), plan.roles.end(),
      [hidden_size](const auto& role) { return role_is_rmsnorm_candidate(role, hidden_size); }));
}

const LayerRoleExecutionBinding& select_layer_rmsnorm_role(const LayerExecutionPlan& plan,
                                                           const std::string& tensor_name,
                                                           std::uint64_t hidden_size) {
  if (!tensor_name.empty()) {
    const auto found = std::find_if(plan.roles.begin(), plan.roles.end(),
                                    [&](const auto& role) { return role.name == tensor_name; });
    if (found == plan.roles.end()) {
      throw std::runtime_error("CUDA layer RMSNorm tensor is not in the selected layer: " +
                               tensor_name);
    }
    return *found;
  }

  const auto found =
      std::find_if(plan.roles.begin(), plan.roles.end(), [hidden_size](const auto& role) {
        return role_is_rmsnorm_candidate(role, hidden_size) && role.bound && role.cuda_resident &&
               role.loaded_tensor_index.has_value();
      });
  if (found == plan.roles.end()) {
    throw std::runtime_error(
        "CUDA layer RMSNorm requires a resident rank-1 F32 norm matching hidden_size");
  }
  return *found;
}

void validate_role(const LayerRoleExecutionBinding& role, std::uint64_t hidden_size,
                   const LoadedCudaModel& model) {
  if (role.group != "norm" || role.type_name != "F32") {
    throw std::runtime_error("CUDA layer RMSNorm selected role must be an F32 norm");
  }
  if (role.dimensions.size() != 1 || role.dimensions[0] == 0) {
    throw std::runtime_error("CUDA layer RMSNorm selected norm must be rank-1");
  }
  if (role.dimensions[0] != hidden_size) {
    throw std::runtime_error("CUDA layer RMSNorm norm width must match hidden_size");
  }
  if (!role.bound || !role.cuda_resident || !role.loaded_tensor_index.has_value()) {
    throw std::runtime_error("CUDA layer RMSNorm selected norm is not CUDA resident");
  }
  if (*role.loaded_tensor_index >= model.loaded_tensors.size()) {
    throw std::runtime_error("CUDA layer RMSNorm loaded tensor index is out of range");
  }
  if (model.loaded_tensors.at(*role.loaded_tensor_index).buffer == nullptr) {
    throw std::runtime_error("CUDA layer RMSNorm selected tensor has no CUDA buffer");
  }
}

void validate_workspace_buffer(const LayerWorkspaceBuffer& buffer, std::uint64_t width,
                               std::uint64_t required_bytes, int device_index) {
  if (buffer.name != "norm_output") {
    throw std::runtime_error("CUDA layer RMSNorm workspace name mismatch");
  }
  if (buffer.element_type != "F32") {
    throw std::runtime_error("CUDA layer RMSNorm norm_output must be F32");
  }
  if (buffer.device_index != device_index) {
    throw std::runtime_error("CUDA layer RMSNorm norm_output is on the wrong device");
  }
  if (buffer.dimensions.size() != 1 || buffer.dimensions[0] != width) {
    throw std::runtime_error("CUDA layer RMSNorm norm_output shape mismatch");
  }
  if (buffer.element_count != width) {
    throw std::runtime_error("CUDA layer RMSNorm norm_output element count mismatch");
  }
  if (buffer.allocated_bytes < required_bytes ||
      buffer.buffer->size_bytes() < static_cast<std::size_t>(required_bytes)) {
    throw std::runtime_error("CUDA layer RMSNorm norm_output buffer is too small");
  }
}

}  // namespace

CudaLayerRmsNormResult compute_cuda_layer_rmsnorm(const LoadedCudaModel& model,
                                                  const CudaLayerRmsNormOptions& options,
                                                  const cubulate::cuda::DeviceBuffer& hidden) {
  if (options.epsilon <= 0.0F) {
    throw std::runtime_error("CUDA layer RMSNorm epsilon must be greater than zero");
  }

  const auto plan = build_layer_execution_plan(model.weight_bindings, options.layer_index);
  const auto contract = build_layer_shape_contract(plan);
  auto workspace = allocate_layer_workspace(contract, model.options.device_index);
  if (!contract.hidden_size_ready || contract.hidden_size == 0 || !contract.has_norm ||
      !contract.norm_shape_ready) {
    throw std::runtime_error("CUDA layer RMSNorm requires a ready norm shape contract");
  }
  if (!workspace.allocated) {
    throw std::runtime_error("CUDA layer RMSNorm requires an allocated layer workspace");
  }
  const auto width = contract.hidden_size;
  const auto required_bytes =
      checked_multiply_u64(width, sizeof(float), "CUDA layer RMSNorm hidden/output bytes");
  if (hidden.device_index() != model.options.device_index) {
    throw std::runtime_error("CUDA layer RMSNorm hidden input is on the wrong device");
  }
  if (hidden.size_bytes() < to_size(required_bytes, "CUDA layer RMSNorm hidden input bytes")) {
    throw std::runtime_error("CUDA layer RMSNorm hidden input buffer is too small");
  }

  const auto& role = select_layer_rmsnorm_role(plan, options.tensor_name, width);
  validate_role(role, width, model);
  auto& norm_output =
      find_layer_workspace_buffer_or_throw(workspace, "norm_output", "CUDA layer RMSNorm");
  validate_workspace_buffer(norm_output, width, required_bytes, model.options.device_index);

  const auto& resident = model.loaded_tensors.at(*role.loaded_tensor_index);
  CudaLayerRmsNormResult result;
  result.device_index = model.options.device_index;
  result.layer_index = options.layer_index;
  result.hidden_size = width;
  result.selected_norm_candidate_count = count_rmsnorm_candidates(plan, width);
  result.plan = plan;
  result.contract = contract;
  result.norm = cubulate::cuda::rms_norm_f32_device_into(hidden, *resident.buffer, *norm_output.buffer,
                                                     width, options.epsilon);
  result.tensor.tensor_name = role.name;
  result.tensor.role = role.role;
  result.tensor.type_name = role.type_name;
  result.tensor.ggml_type = 0;
  result.tensor.dimensions = role.dimensions;
  result.tensor.loaded_tensor_index = *role.loaded_tensor_index;
  result.tensor.resident_buffer_bytes = static_cast<std::uint64_t>(resident.buffer->size_bytes());
  result.output_workspace.name = norm_output.name;
  result.output_workspace.element_count = norm_output.element_count;
  result.output_workspace.allocated_bytes = norm_output.allocated_bytes;
  result.workspace = std::move(workspace);
  return result;
}

const cubulate::cuda::DeviceBuffer& resolve_cuda_layer_rmsnorm_weight(
    const LoadedCudaModel& model, const CudaLayerRmsNormOptions& options,
    std::uint64_t expected_hidden_size) {
  if (expected_hidden_size == 0) {
    throw std::runtime_error("CUDA layer RMSNorm expected hidden size must be greater than zero");
  }

  const auto plan = build_layer_execution_plan(model.weight_bindings, options.layer_index);
  const auto contract = build_layer_shape_contract(plan);
  if (!contract.hidden_size_ready || contract.hidden_size != expected_hidden_size ||
      !contract.has_norm || !contract.norm_shape_ready) {
    throw std::runtime_error("CUDA layer RMSNorm requires a matching ready norm shape contract");
  }

  const auto& role = select_layer_rmsnorm_role(plan, options.tensor_name, expected_hidden_size);
  validate_role(role, expected_hidden_size, model);
  return *model.loaded_tensors.at(*role.loaded_tensor_index).buffer;
}

}  // namespace cubulate::runtime
