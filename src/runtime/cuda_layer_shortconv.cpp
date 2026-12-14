#include "cubulate/runtime/cuda_layer_shortconv.hpp"

#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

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

const LayerWorkspaceBuffer& find_layer_workspace_buffer_or_throw(const LayerWorkspace& workspace,
                                                                 const std::string& buffer_name,
                                                                 const std::string& context) {
  for (const auto& buffer : workspace.buffers) {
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

void validate_kquant_role(const LayerRoleExecutionBinding& role, const std::string& expected_role,
                          std::uint64_t cols, std::uint64_t rows, const LoadedCudaModel& model,
                          const std::string& context) {
  if (role.role != expected_role || role.group != "shortconv") {
    throw std::runtime_error(context + " selected role mismatch");
  }
  if (role.dimensions.size() != 2 || role.dimensions[0] != cols || role.dimensions[1] != rows) {
    throw std::runtime_error(context + " projection shape mismatch: " + role.name);
  }
  if (!role.bound || !role.cuda_resident || !role.loaded_tensor_index.has_value()) {
    throw std::runtime_error(context + " selected projection is not CUDA resident: " + role.name);
  }
  if (*role.loaded_tensor_index >= model.loaded_tensors.size()) {
    throw std::runtime_error(context + " loaded tensor index is out of range");
  }
  if (model.loaded_tensors.at(*role.loaded_tensor_index).buffer == nullptr) {
    throw std::runtime_error(context + " selected tensor has no buffer: " + role.name);
  }
}

void validate_conv_role(const LayerRoleExecutionBinding& role, std::uint64_t hidden_size,
                        std::uint64_t kernel_size, const LoadedCudaModel& model,
                        const std::string& context) {
  if (role.role != "shortconv.conv.weight" || role.group != "shortconv") {
    throw std::runtime_error(context + " selected conv role mismatch");
  }
  if (role.type_name != "F32") {
    throw std::runtime_error(context + " conv tensor must be F32: " + role.name);
  }
  if (role.dimensions.size() != 2 || role.dimensions[0] != kernel_size ||
      role.dimensions[1] != hidden_size) {
    throw std::runtime_error(context + " conv shape mismatch: " + role.name);
  }
  if (!role.bound || !role.cuda_resident || !role.loaded_tensor_index.has_value()) {
    throw std::runtime_error(context + " selected conv tensor is not CUDA resident: " + role.name);
  }
  if (*role.loaded_tensor_index >= model.loaded_tensors.size()) {
    throw std::runtime_error(context + " loaded conv tensor index is out of range");
  }
  if (model.loaded_tensors.at(*role.loaded_tensor_index).buffer == nullptr) {
    throw std::runtime_error(context + " selected conv tensor has no buffer: " + role.name);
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
  if (buffer.element_count != expected_elements) {
    throw std::runtime_error(context + " workspace element count mismatch: " + buffer.name);
  }
  if (buffer.allocated_bytes < required_bytes ||
      buffer.buffer->size_bytes() < static_cast<std::size_t>(required_bytes)) {
    throw std::runtime_error(context + " workspace buffer is too small: " + buffer.name);
  }
}

CudaLayerShortconvTensorState kquant_tensor_state(const LayerRoleExecutionBinding& role,
                                                  std::uint32_t ggml_type,
                                                  const cubulate::cuda::DeviceBuffer& buffer,
                                                  std::size_t required_encoded_bytes) {
  CudaLayerShortconvTensorState state;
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

CudaLayerShortconvF32TensorState f32_tensor_state(const LayerRoleExecutionBinding& role,
                                                  const cubulate::cuda::DeviceBuffer& buffer,
                                                  std::size_t required_bytes) {
  CudaLayerShortconvF32TensorState state;
  state.tensor_name = role.name;
  state.role = role.role;
  state.type_name = role.type_name;
  state.ggml_type = 0;
  state.dimensions = role.dimensions;
  state.loaded_tensor_index = *role.loaded_tensor_index;
  state.resident_buffer_bytes = static_cast<std::uint64_t>(buffer.size_bytes());
  state.required_bytes = required_bytes;
  return state;
}

CudaLayerShortconvWorkspaceState workspace_state(const LayerWorkspaceBuffer& buffer) {
  CudaLayerShortconvWorkspaceState state;
  state.name = buffer.name;
  state.allocated_bytes = buffer.allocated_bytes;
  return state;
}

}  // namespace

CudaLayerShortconvExecutor::CudaLayerShortconvExecutor(const LoadedCudaModel& model,
                                                       const CudaLayerShortconvOptions& options)
    : model_(&model), options_(options) {
  constexpr const char* kContext = "CUDA layer shortconv";
  if (model_->options.device_index < 0) {
    throw std::runtime_error("CUDA layer shortconv requires a non-negative device index");
  }

  plan_ = build_layer_execution_plan(model_->weight_bindings, options_.layer_index);
  contract_ = build_layer_shape_contract(plan_);
  if (!contract_.layer_shape_contract_ready || !contract_.has_shortconv ||
      !contract_.shortconv_shape_ready || !contract_.hidden_size_ready ||
      contract_.hidden_size == 0 || contract_.shortconv_projection_size == 0 ||
      contract_.shortconv_kernel_size == 0 ||
      contract_.shortconv_channel_size != contract_.hidden_size) {
    throw std::runtime_error("CUDA layer shortconv requires a ready shortconv shape contract");
  }

  const auto& in_proj_role = *find_layer_role_or_throw(plan_, "shortconv.in_proj.weight", kContext);
  const auto& conv_role = *find_layer_role_or_throw(plan_, "shortconv.conv.weight", kContext);
  const auto& out_proj_role =
      *find_layer_role_or_throw(plan_, "shortconv.out_proj.weight", kContext);

  validate_kquant_role(in_proj_role, "shortconv.in_proj.weight", contract_.hidden_size,
                       contract_.shortconv_projection_size, *model_, kContext);
  validate_conv_role(conv_role, contract_.hidden_size, contract_.shortconv_kernel_size, *model_,
                     kContext);
  validate_kquant_role(out_proj_role, "shortconv.out_proj.weight", contract_.hidden_size,
                       contract_.hidden_size, *model_, kContext);

  workspace_ = allocate_layer_workspace(contract_, model_->options.device_index);
  ++workspace_allocation_count_;
  if (!workspace_.workspace_ready) {
    throw std::runtime_error("CUDA layer shortconv requires a ready layer workspace");
  }

  const auto hidden_bytes = checked_multiply_u64(contract_.hidden_size, sizeof(float),
                                                 "CUDA layer shortconv hidden bytes");
  const auto projection_bytes = checked_multiply_u64(
      contract_.shortconv_projection_size, sizeof(float), "CUDA layer shortconv projection bytes");
  const auto state_elements =
      checked_multiply_u64(contract_.shortconv_channel_size, contract_.shortconv_kernel_size,
                           "CUDA layer shortconv state elements");
  const auto state_bytes =
      checked_multiply_u64(state_elements, sizeof(float), "CUDA layer shortconv state bytes");
  validate_workspace_buffer(
      find_layer_workspace_buffer_or_throw(workspace_, "shortconv_projection", kContext),
      "shortconv_projection", contract_.shortconv_projection_size, projection_bytes,
      model_->options.device_index, kContext);
  validate_workspace_buffer(
      find_layer_workspace_buffer_or_throw(workspace_, "shortconv_state", kContext),
      "shortconv_state", state_elements, state_bytes, model_->options.device_index, kContext);
  validate_workspace_buffer(
      find_layer_workspace_buffer_or_throw(workspace_, "shortconv_output", kContext),
      "shortconv_output", contract_.hidden_size, hidden_bytes, model_->options.device_index,
      kContext);
  validate_workspace_buffer(find_layer_workspace_buffer_or_throw(workspace_, "residual", kContext),
                            "residual", contract_.hidden_size, hidden_bytes,
                            model_->options.device_index, kContext);

  reset_state();
}

const LayerExecutionPlan& CudaLayerShortconvExecutor::plan() const noexcept { return plan_; }

const LayerShapeContract& CudaLayerShortconvExecutor::contract() const noexcept {
  return contract_;
}

const LayerWorkspace& CudaLayerShortconvExecutor::workspace() const noexcept { return workspace_; }

LayerWorkspace& CudaLayerShortconvExecutor::workspace() noexcept { return workspace_; }

std::size_t CudaLayerShortconvExecutor::workspace_allocation_count() const noexcept {
  return workspace_allocation_count_;
}

std::size_t CudaLayerShortconvExecutor::state_reset_count() const noexcept {
  return state_reset_count_;
}

const LayerWorkspaceBuffer& CudaLayerShortconvExecutor::state() const {
  return find_layer_workspace_buffer_or_throw(workspace_, "shortconv_state",
                                              "CUDA layer shortconv");
}

const LayerWorkspaceBuffer& CudaLayerShortconvExecutor::output() const {
  return find_layer_workspace_buffer_or_throw(workspace_, "residual", "CUDA layer shortconv");
}

void CudaLayerShortconvExecutor::reset_state() {
  auto& state_workspace =
      find_layer_workspace_buffer_or_throw(workspace_, "shortconv_state", "CUDA layer shortconv");
  state_workspace.buffer->fill_zero();
  ++state_reset_count_;
}

CudaLayerShortconvExecutionResult CudaLayerShortconvExecutor::run(
    const cubulate::cuda::DeviceBuffer& hidden) {
  constexpr const char* kContext = "CUDA layer shortconv";
  if (model_ == nullptr) {
    throw std::runtime_error("CUDA layer shortconv executor has no model");
  }
  if (hidden.device_index() != model_->options.device_index) {
    throw std::runtime_error("CUDA layer shortconv hidden input is on the wrong device");
  }
  const auto hidden_bytes = checked_multiply_u64(contract_.hidden_size, sizeof(float),
                                                 "CUDA layer shortconv hidden bytes");
  if (hidden.size_bytes() < to_size(hidden_bytes, "CUDA layer shortconv hidden bytes")) {
    throw std::runtime_error("CUDA layer shortconv hidden input buffer is too small");
  }

  const auto& in_proj_role = *find_layer_role_or_throw(plan_, "shortconv.in_proj.weight", kContext);
  const auto& conv_role = *find_layer_role_or_throw(plan_, "shortconv.conv.weight", kContext);
  const auto& out_proj_role =
      *find_layer_role_or_throw(plan_, "shortconv.out_proj.weight", kContext);

  const auto in_proj_ggml_type =
      kquant_type_from_name(in_proj_role.type_name, "CUDA layer shortconv in_proj");
  const auto out_proj_ggml_type =
      kquant_type_from_name(out_proj_role.type_name, "CUDA layer shortconv out_proj");

  auto& projection_workspace =
      find_layer_workspace_buffer_or_throw(workspace_, "shortconv_projection", kContext);
  auto& state_workspace =
      find_layer_workspace_buffer_or_throw(workspace_, "shortconv_state", kContext);
  auto& conv_output_workspace =
      find_layer_workspace_buffer_or_throw(workspace_, "shortconv_output", kContext);
  auto& output_workspace = find_layer_workspace_buffer_or_throw(workspace_, "residual", kContext);

  const auto projection_bytes = checked_multiply_u64(
      contract_.shortconv_projection_size, sizeof(float), "CUDA layer shortconv projection bytes");
  const auto state_elements =
      checked_multiply_u64(contract_.shortconv_channel_size, contract_.shortconv_kernel_size,
                           "CUDA layer shortconv state elements");
  const auto state_bytes =
      checked_multiply_u64(state_elements, sizeof(float), "CUDA layer shortconv state bytes");
  validate_workspace_buffer(projection_workspace, "shortconv_projection",
                            contract_.shortconv_projection_size, projection_bytes,
                            model_->options.device_index, kContext);
  validate_workspace_buffer(state_workspace, "shortconv_state", state_elements, state_bytes,
                            model_->options.device_index, kContext);
  validate_workspace_buffer(conv_output_workspace, "shortconv_output", contract_.hidden_size,
                            hidden_bytes, model_->options.device_index, kContext);
  validate_workspace_buffer(output_workspace, "residual", contract_.hidden_size, hidden_bytes,
                            model_->options.device_index, kContext);

  const auto& in_proj_resident = model_->loaded_tensors.at(*in_proj_role.loaded_tensor_index);
  const auto& conv_resident = model_->loaded_tensors.at(*conv_role.loaded_tensor_index);
  const auto& out_proj_resident = model_->loaded_tensors.at(*out_proj_role.loaded_tensor_index);
  const auto projection_count =
      to_size(contract_.shortconv_projection_size, "CUDA layer shortconv projection size");
  const auto hidden_size = to_size(contract_.hidden_size, "CUDA layer shortconv hidden size");

  CudaLayerShortconvExecutionResult result;
  result.device_index = model_->options.device_index;
  result.layer_index = options_.layer_index;
  result.hidden_size = contract_.hidden_size;
  result.shortconv_projection_size = contract_.shortconv_projection_size;
  result.shortconv_kernel_size = contract_.shortconv_kernel_size;
  result.shortconv_channel_size = contract_.shortconv_channel_size;
  result.workspace_allocation_count = workspace_allocation_count_;
  result.state_reset_count = state_reset_count_;
  result.plan = plan_;
  result.contract = contract_;
  result.in_projection = cubulate::cuda::kquant_matvec_f32_device_into(
      *in_proj_resident.buffer, in_proj_ggml_type, in_proj_role.dimensions, hidden,
      *projection_workspace.buffer, projection_count);
  result.conv_step = cubulate::cuda::lfm2_shortconv_step_f32_device_into(
      *projection_workspace.buffer, *conv_resident.buffer, *state_workspace.buffer,
      *conv_output_workspace.buffer, contract_.hidden_size, contract_.shortconv_kernel_size);
  result.out_projection = cubulate::cuda::kquant_matvec_f32_device_into(
      *out_proj_resident.buffer, out_proj_ggml_type, out_proj_role.dimensions,
      *conv_output_workspace.buffer, *output_workspace.buffer, hidden_size);
  result.in_proj = kquant_tensor_state(in_proj_role, in_proj_ggml_type, *in_proj_resident.buffer,
                                       result.in_projection.encoded_bytes);
  result.conv =
      f32_tensor_state(conv_role, *conv_resident.buffer, result.conv_step.conv_weight_bytes);
  result.out_proj =
      kquant_tensor_state(out_proj_role, out_proj_ggml_type, *out_proj_resident.buffer,
                          result.out_projection.encoded_bytes);
  result.projection_workspace = workspace_state(projection_workspace);
  result.state_workspace = workspace_state(state_workspace);
  result.conv_output_workspace = workspace_state(conv_output_workspace);
  result.output_workspace = workspace_state(output_workspace);
  return result;
}

CudaLayerShortconvResult compute_cuda_layer_shortconv(const LoadedCudaModel& model,
                                                      const CudaLayerShortconvOptions& options,
                                                      const cubulate::cuda::DeviceBuffer& hidden) {
  CudaLayerShortconvExecutor executor(model, options);
  auto execution = executor.run(hidden);

  CudaLayerShortconvResult result;
  result.device_index = execution.device_index;
  result.layer_index = execution.layer_index;
  result.hidden_size = execution.hidden_size;
  result.shortconv_projection_size = execution.shortconv_projection_size;
  result.shortconv_kernel_size = execution.shortconv_kernel_size;
  result.shortconv_channel_size = execution.shortconv_channel_size;
  result.plan = std::move(execution.plan);
  result.contract = std::move(execution.contract);
  result.workspace = std::move(executor.workspace());
  result.in_proj = std::move(execution.in_proj);
  result.conv = std::move(execution.conv);
  result.out_proj = std::move(execution.out_proj);
  result.projection_workspace = std::move(execution.projection_workspace);
  result.state_workspace = std::move(execution.state_workspace);
  result.conv_output_workspace = std::move(execution.conv_output_workspace);
  result.output_workspace = std::move(execution.output_workspace);
  result.in_projection = execution.in_projection;
  result.conv_step = execution.conv_step;
  result.out_projection = execution.out_projection;
  return result;
}

}  // namespace cubulate::runtime
