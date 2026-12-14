#include "cubulate/runtime/cuda_layer_ffn_block.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "cubulate/cuda/timing.hpp"
#include "cubulate/gguf/quantization.hpp"
#include "cubulate/runtime/cuda_layer_block_runner.hpp"

namespace cubulate::runtime {
namespace {

LayerExecutionPlan build_model_layer_execution_plan(const LoadedCudaModel& model,
                                                    std::uint64_t layer_index) {
  if (model.model_spec.has_value()) {
    return build_layer_execution_plan(model.weight_bindings, *model.model_spec, layer_index);
  }
  // Synthetic fixtures and older callers may not have an architecture adapter
  // result yet. Keep the legacy binding-only plan as an explicit compatibility
  // path during the migration.
  return build_layer_execution_plan(model.weight_bindings, layer_index);
}

void check_cuda(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(status));
  }
}

class DeviceGuard {
 public:
  explicit DeviceGuard(int target_device) {
    check_cuda(cudaGetDevice(&previous_device_), "cudaGetDevice");
    if (previous_device_ != target_device) {
      check_cuda(cudaSetDevice(target_device), "cudaSetDevice");
      switched_ = true;
    }
  }

  ~DeviceGuard() {
    if (switched_) {
      (void)cudaSetDevice(previous_device_);
    }
  }

  DeviceGuard(const DeviceGuard&) = delete;
  DeviceGuard& operator=(const DeviceGuard&) = delete;

 private:
  int previous_device_{};
  bool switched_{};
};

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

bool model_path_available(const LoadedCudaModel& model) {
  return !model.plan.path.empty() || !model.options.model_path.empty();
}

std::string resolve_model_path_or_throw(const LoadedCudaModel& model,
                                        const std::string& context) {
  if (!model.plan.path.empty()) {
    return model.plan.path;
  }
  if (!model.options.model_path.empty()) {
    return model.options.model_path;
  }
  throw std::runtime_error(context + " requires a non-empty model path");
}

void copy_device_to_device(const cubulate::cuda::DeviceBuffer& source,
                           cubulate::cuda::DeviceBuffer& destination, std::size_t bytes,
                           const std::string& context) {
  if (source.device_index() < 0 || destination.device_index() < 0) {
    throw std::runtime_error(context + " requires device buffers");
  }
  if (source.device_index() != destination.device_index()) {
    throw std::runtime_error(context + " source/destination device mismatch");
  }
  if (source.size_bytes() < bytes || destination.size_bytes() < bytes) {
    throw std::runtime_error(context + " copy exceeds buffer size");
  }

  DeviceGuard guard(source.device_index());
  if (cubulate::cuda::kernel_timing_enabled()) {
    check_cuda(cudaMemcpy(destination.data(), source.data(), bytes, cudaMemcpyDeviceToDevice),
               context.c_str());
  } else {
    check_cuda(cudaMemcpyAsync(destination.data(), source.data(), bytes, cudaMemcpyDeviceToDevice,
                               cudaStreamPerThread),
               context.c_str());
  }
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

const LayerRoleExecutionBinding& select_layer_rmsnorm_role(const LayerExecutionPlan& plan,
                                                           const std::string& tensor_name,
                                                           std::uint64_t hidden_size) {
  if (!tensor_name.empty()) {
    const auto found = std::find_if(plan.roles.begin(), plan.roles.end(),
                                    [&](const auto& role) { return role.name == tensor_name; });
    if (found == plan.roles.end()) {
      throw std::runtime_error(
          "CUDA layer FFN block RMSNorm tensor is not in the selected layer: " + tensor_name);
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
        "CUDA layer FFN block requires a resident rank-1 F32 norm matching hidden_size");
  }
  return *found;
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

void validate_norm_role(const LayerRoleExecutionBinding& role, std::uint64_t hidden_size,
                        const LoadedCudaModel& model) {
  if (role.group != "norm" || role.type_name != "F32") {
    throw std::runtime_error("CUDA layer FFN block selected norm must be an F32 norm");
  }
  if (role.dimensions.size() != 1 || role.dimensions[0] != hidden_size) {
    throw std::runtime_error("CUDA layer FFN block norm width must match hidden_size");
  }
  if (!role.bound || !role.cuda_resident || !role.loaded_tensor_index.has_value()) {
    throw std::runtime_error("CUDA layer FFN block selected norm is not CUDA resident");
  }
  if (*role.loaded_tensor_index >= model.loaded_tensors.size()) {
    throw std::runtime_error("CUDA layer FFN block norm tensor index is out of range");
  }
  if (model.loaded_tensors.at(*role.loaded_tensor_index).buffer == nullptr) {
    throw std::runtime_error("CUDA layer FFN block selected norm has no CUDA buffer");
  }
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

void validate_f32_vector_buffer(const cubulate::cuda::DeviceBuffer& buffer, int device_index,
                                std::uint64_t required_bytes, const std::string& context) {
  if (buffer.device_index() != device_index) {
    throw std::runtime_error(context + " buffer is on the wrong device");
  }
  if (buffer.size_bytes() < to_size(required_bytes, context + " bytes")) {
    throw std::runtime_error(context + " buffer is too small");
  }
}

CudaLayerRmsNormTensorState norm_tensor_state(const LayerRoleExecutionBinding& role,
                                              const cubulate::cuda::DeviceBuffer& buffer) {
  CudaLayerRmsNormTensorState state;
  state.tensor_name = role.name;
  state.role = role.role;
  state.type_name = role.type_name;
  state.ggml_type = 0;
  state.dimensions = role.dimensions;
  state.loaded_tensor_index = *role.loaded_tensor_index;
  state.resident_buffer_bytes = static_cast<std::uint64_t>(buffer.size_bytes());
  return state;
}

CudaLayerRmsNormWorkspaceState norm_workspace_state(const LayerWorkspaceBuffer& buffer) {
  CudaLayerRmsNormWorkspaceState state;
  state.name = buffer.name;
  state.element_count = buffer.element_count;
  state.allocated_bytes = buffer.allocated_bytes;
  return state;
}

CudaLayerFfnTensorState ffn_tensor_state(const LayerRoleExecutionBinding& role,
                                         std::uint32_t ggml_type,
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

CudaLayerFfnWorkspaceState ffn_workspace_state(const LayerWorkspaceBuffer& buffer) {
  CudaLayerFfnWorkspaceState state;
  state.name = buffer.name;
  state.allocated_bytes = buffer.allocated_bytes;
  return state;
}

bool can_use_int8_ffn_catalog_tensor(const TensorCatalogEntry& tensor,
                                     const LayerRoleExecutionBinding& role) {
  if (tensor.dimensions.size() != 2 || tensor.dimensions != role.dimensions) {
    return false;
  }
  const auto layout = cubulate::gguf::ggml_type_layout(tensor.ggml_type);
  return layout.has_value() && layout->dequantize_supported;
}

CudaLayerFfnTensorState tensor_state_from_int8_execution(
    const LayerRoleExecutionBinding& role, const CudaInt8FfnTensorState& tensor,
    const LoadedCudaModel& model, const std::string& context) {
  if (!role.loaded_tensor_index.has_value()) {
    throw std::runtime_error(context + " missing loaded tensor index: " + role.name);
  }
  if (tensor.tensor_name != role.name) {
    throw std::runtime_error(context + " tensor name mismatch: " + role.name);
  }
  if (tensor.dimensions != role.dimensions) {
    throw std::runtime_error(context + " tensor dimensions mismatch: " + role.name);
  }
  if (*role.loaded_tensor_index >= model.loaded_tensors.size()) {
    throw std::runtime_error(context + " loaded tensor index is out of range: " + role.name);
  }

  CudaLayerFfnTensorState state;
  state.tensor_name = role.name;
  state.role = role.role;
  state.type_name = tensor.type_name;
  state.ggml_type = tensor.ggml_type;
  state.dimensions = tensor.dimensions;
  state.loaded_tensor_index = *role.loaded_tensor_index;
  const auto& resident = model.loaded_tensors.at(*role.loaded_tensor_index);
  if (resident.buffer != nullptr) {
    state.resident_buffer_bytes = static_cast<std::uint64_t>(resident.buffer->size_bytes());
  }
  state.required_encoded_bytes = tensor.required_encoded_bytes;
  state.source = tensor.source;
  state.int8_repack_cache_path = tensor.int8_repack_cache_path;
  state.int8_repack_cache_used = tensor.int8_repack_cache_used;
  return state;
}

cubulate::cuda::CudaKQuantMatvecIntoResult projection_state_from_int8_execution(
    const CudaInt8FfnTensorState& tensor,
    const cubulate::cuda::CudaInt8RowwiseMatvecIntoResult& projection,
    const std::string& context) {
  cubulate::cuda::CudaKQuantMatvecIntoResult result;
  result.device_index = projection.device_index;
  result.ggml_type = tensor.ggml_type;
  result.cols = projection.cols;
  result.rows = projection.rows;
  result.element_count = projection.element_count;
  result.output_count = projection.output_count;
  result.encoded_bytes = to_size(tensor.required_encoded_bytes, context + " encoded bytes");
  result.input_bytes = projection.input_bytes;
  result.output_bytes = projection.output_bytes;
  result.kernel_elapsed_ms = projection.kernel_elapsed_ms;
  return result;
}

bool can_use_int8_ffn_block(const LoadedCudaModel& model, const LayerExecutionPlan& plan,
                            const LayerShapeContract& contract) {
  constexpr const char* kContext = "CUDA layer FFN block INT8";

  if (!model_path_available(model)) {
    return false;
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

  const auto* gate_tensor = find_tensor(model.catalog, gate_role.name);
  const auto* up_tensor = find_tensor(model.catalog, up_role.name);
  const auto* down_tensor = find_tensor(model.catalog, down_role.name);
  if (gate_tensor == nullptr || up_tensor == nullptr || down_tensor == nullptr) {
    return false;
  }

  return can_use_int8_ffn_catalog_tensor(*gate_tensor, gate_role) &&
         can_use_int8_ffn_catalog_tensor(*up_tensor, up_role) &&
         can_use_int8_ffn_catalog_tensor(*down_tensor, down_role);
}

CudaLayerFfnResult compute_cuda_layer_ffn_int8(const LoadedCudaModel& model,
                                               const CudaLayerFfnOptions& options,
                                               const LayerExecutionPlan& plan,
                                               const LayerShapeContract& contract,
                                               const cubulate::cuda::DeviceBuffer& hidden,
                                               CudaLayerBlockRunner* runner,
                                               const cubulate::cuda::DeviceBuffer* fused_norm_weight = nullptr,
                                               float fused_norm_epsilon = 0.0F) {
  constexpr const char* kContext = "CUDA layer FFN INT8";

  if (!contract.has_ffn || !contract.ffn_shape_ready || !contract.hidden_size_ready ||
      contract.hidden_size == 0 || contract.ffn_intermediate_size == 0) {
    throw std::runtime_error("CUDA layer FFN INT8 requires a ready FFN shape contract");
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

  const auto hidden_bytes =
      checked_multiply_u64(contract.hidden_size, sizeof(float), "CUDA layer FFN INT8 hidden bytes");
  validate_f32_vector_buffer(hidden, model.options.device_index, hidden_bytes, kContext);

  auto workspace = allocate_layer_workspace(contract, model.options.device_index);
  if (!workspace.workspace_ready) {
    throw std::runtime_error("CUDA layer FFN INT8 requires a ready layer workspace");
  }

  auto& gate_workspace = find_layer_workspace_buffer_or_throw(workspace, "ffn_gate", kContext);
  auto& up_workspace = find_layer_workspace_buffer_or_throw(workspace, "ffn_up", kContext);
  auto& fused_workspace = find_layer_workspace_buffer_or_throw(workspace, "ffn_fused", kContext);
  auto& output_workspace = find_layer_workspace_buffer_or_throw(workspace, "ffn_output", kContext);
  const auto intermediate_bytes = checked_multiply_u64(contract.ffn_intermediate_size, sizeof(float),
                                                       "CUDA layer FFN INT8 intermediate bytes");
  validate_workspace_buffer(gate_workspace, "ffn_gate", contract.ffn_intermediate_size,
                            intermediate_bytes, model.options.device_index, kContext);
  validate_workspace_buffer(up_workspace, "ffn_up", contract.ffn_intermediate_size,
                            intermediate_bytes, model.options.device_index, kContext);
  validate_workspace_buffer(fused_workspace, "ffn_fused", contract.ffn_intermediate_size,
                            intermediate_bytes, model.options.device_index, kContext);
  validate_workspace_buffer(output_workspace, "ffn_output", contract.hidden_size, hidden_bytes,
                            model.options.device_index, kContext);

  CudaInt8FfnOptions int8_options;
  int8_options.model_path = resolve_model_path_or_throw(model, kContext);
  int8_options.device_index = model.options.device_index;
  int8_options.layer_index = options.layer_index;
  int8_options.gate_tensor_name = gate_role.name;
  int8_options.up_tensor_name = up_role.name;
  int8_options.down_tensor_name = down_role.name;
  int8_options.int8_repack_cache_path = model.options.int8_repack_cache_path;
  int8_options.int8_repack_cache_required = model.options.int8_repack_cache_required;
  int8_options.int8_weight_bits = model.options.int8_weight_bits;
  int8_options.w6_precision_policy = model.options.w6_precision_policy;

  std::unique_ptr<CudaInt8FfnExecutor> local_executor;
  CudaInt8FfnExecutor* executor = nullptr;
  if (runner != nullptr) {
    executor = &runner->int8_ffn_executor(int8_options);
  } else {
    local_executor = std::make_unique<CudaInt8FfnExecutor>(int8_options);
    executor = local_executor.get();
  }

  const auto execution = fused_norm_weight != nullptr
                             ? executor->run_fused_rmsnorm_quantized(
                                   hidden, *fused_norm_weight, fused_norm_epsilon,
                                   *output_workspace.buffer)
                             : executor->run(hidden, *output_workspace.buffer);
  if (execution.hidden_size != contract.hidden_size ||
      execution.ffn_intermediate_size != contract.ffn_intermediate_size) {
    throw std::runtime_error(
        "CUDA layer FFN INT8 runtime shape does not match layer shape contract");
  }

  copy_device_to_device(executor->gate_output_buffer(), *gate_workspace.buffer,
                        execution.gate_projection.output_bytes,
                        "CUDA layer FFN INT8 gate workspace copy");
  copy_device_to_device(executor->up_output_buffer(), *up_workspace.buffer,
                        execution.up_projection.output_bytes,
                        "CUDA layer FFN INT8 up workspace copy");
  copy_device_to_device(executor->fused_output_buffer(), *fused_workspace.buffer,
                        execution.fuse.output_bytes,
                        "CUDA layer FFN INT8 fused workspace copy");

  CudaLayerFfnResult result;
  result.device_index = model.options.device_index;
  result.layer_index = options.layer_index;
  result.hidden_size = contract.hidden_size;
  result.ffn_intermediate_size = contract.ffn_intermediate_size;
  result.source = execution.source;
  result.int8_runtime_ready = true;
  result.input_rmsnorm_int8_fused = execution.input_rmsnorm_int8_fused;
  result.int8_repack_cache_path = execution.int8_repack_cache_path;
  result.int8_repack_cache_used = execution.int8_repack_cache_used;
  result.execution_format = execution.execution_format;
  result.plan = plan;
  result.contract = contract;
  result.workspace = std::move(workspace);
  result.gate = tensor_state_from_int8_execution(gate_role, execution.gate, model, kContext);
  result.up = tensor_state_from_int8_execution(up_role, execution.up, model, kContext);
  result.down = tensor_state_from_int8_execution(down_role, execution.down, model, kContext);
  result.gate_workspace = ffn_workspace_state(gate_workspace);
  result.up_workspace = ffn_workspace_state(up_workspace);
  result.fused_workspace = ffn_workspace_state(fused_workspace);
  result.output_workspace = ffn_workspace_state(output_workspace);
  result.gate_projection =
      projection_state_from_int8_execution(execution.gate, execution.gate_projection, kContext);
  result.up_projection =
      projection_state_from_int8_execution(execution.up, execution.up_projection, kContext);
  result.fuse = execution.fuse;
  result.down_projection =
      projection_state_from_int8_execution(execution.down, execution.down_projection, kContext);
  return result;
}

CudaLayerFfnBlockWorkspaceState block_workspace_state(const LayerWorkspace& workspace) {
  CudaLayerFfnBlockWorkspaceState state;
  state.buffer_count = workspace.stats.buffer_count;
  state.planned_bytes_total = workspace.stats.planned_bytes_total;
  state.allocated_bytes_total = workspace.stats.allocated_bytes_total;
  state.max_buffer_bytes = workspace.stats.max_buffer_bytes;
  state.allocation_wall_ms = workspace.stats.allocation_wall_ms;
  return state;
}

}  // namespace

CudaLayerFfnBlockExecutor::CudaLayerFfnBlockExecutor(const LoadedCudaModel& model,
                                                     const CudaLayerFfnBlockOptions& options)
    : model_(&model), options_(options) {
  if (options_.epsilon <= 0.0F) {
    throw std::runtime_error("CUDA layer FFN block epsilon must be greater than zero");
  }
  if (model_->options.device_index < 0) {
    throw std::runtime_error("CUDA layer FFN block requires a non-negative device index");
  }
  plan_ = build_model_layer_execution_plan(*model_, options_.layer_index);
  options_.norm_tensor_name = resolve_layer_ffn_norm_tensor_name(plan_, options_.norm_tensor_name);
  contract_ = build_layer_shape_contract(plan_);
  if (!contract_.layer_shape_contract_ready || !contract_.hidden_size_ready ||
      contract_.hidden_size == 0 || !contract_.has_norm || !contract_.norm_shape_ready ||
      !contract_.has_ffn || !contract_.ffn_shape_ready || contract_.ffn_intermediate_size == 0) {
    throw std::runtime_error("CUDA layer FFN block requires ready norm and FFN shape contracts");
  }

  const auto& norm_role =
      select_layer_rmsnorm_role(plan_, options_.norm_tensor_name, contract_.hidden_size);
  validate_norm_role(norm_role, contract_.hidden_size, *model_);

  const auto& gate_role =
      *find_layer_role_or_throw(plan_, "ffn_gate.weight", "CUDA layer FFN block");
  const auto& up_role =
      *find_layer_role_or_throw(plan_, "ffn_up.weight", "CUDA layer FFN block");
  const auto& down_role =
      *find_layer_role_or_throw(plan_, "ffn_down.weight", "CUDA layer FFN block");
  validate_projection_role(gate_role, "ffn_gate.weight", contract_.hidden_size,
                           contract_.ffn_intermediate_size, *model_, "CUDA layer FFN block");
  validate_projection_role(up_role, "ffn_up.weight", contract_.hidden_size,
                           contract_.ffn_intermediate_size, *model_, "CUDA layer FFN block");
  validate_down_role(down_role, contract_.hidden_size, contract_.ffn_intermediate_size, *model_,
                     "CUDA layer FFN block");

  workspace_ = allocate_layer_workspace(contract_, model_->options.device_index);
  ++workspace_allocation_count_;
  if (!workspace_.workspace_ready) {
    throw std::runtime_error("CUDA layer FFN block requires a ready layer workspace");
  }

  const auto hidden_bytes = checked_multiply_u64(contract_.hidden_size, sizeof(float),
                                                 "CUDA layer FFN block hidden bytes");
  const auto intermediate_bytes = checked_multiply_u64(
      contract_.ffn_intermediate_size, sizeof(float), "CUDA layer FFN block intermediate bytes");
  validate_workspace_buffer(
      find_layer_workspace_buffer_or_throw(workspace_, "norm_output", "CUDA layer FFN block"),
      "norm_output", contract_.hidden_size, hidden_bytes, model_->options.device_index,
      "CUDA layer FFN block");
  validate_workspace_buffer(
      find_layer_workspace_buffer_or_throw(workspace_, "ffn_gate", "CUDA layer FFN block"),
      "ffn_gate", contract_.ffn_intermediate_size, intermediate_bytes, model_->options.device_index,
      "CUDA layer FFN block");
  validate_workspace_buffer(
      find_layer_workspace_buffer_or_throw(workspace_, "ffn_up", "CUDA layer FFN block"), "ffn_up",
      contract_.ffn_intermediate_size, intermediate_bytes, model_->options.device_index,
      "CUDA layer FFN block");
  validate_workspace_buffer(
      find_layer_workspace_buffer_or_throw(workspace_, "ffn_fused", "CUDA layer FFN block"),
      "ffn_fused", contract_.ffn_intermediate_size, intermediate_bytes,
      model_->options.device_index, "CUDA layer FFN block");
  validate_workspace_buffer(
      find_layer_workspace_buffer_or_throw(workspace_, "ffn_output", "CUDA layer FFN block"),
      "ffn_output", contract_.hidden_size, hidden_bytes, model_->options.device_index,
      "CUDA layer FFN block");
}

const LayerExecutionPlan& CudaLayerFfnBlockExecutor::plan() const noexcept { return plan_; }

const LayerShapeContract& CudaLayerFfnBlockExecutor::contract() const noexcept { return contract_; }

const LayerWorkspace& CudaLayerFfnBlockExecutor::workspace() const noexcept { return workspace_; }

LayerWorkspace& CudaLayerFfnBlockExecutor::workspace() noexcept { return workspace_; }

std::size_t CudaLayerFfnBlockExecutor::workspace_allocation_count() const noexcept {
  return workspace_allocation_count_;
}

const LayerWorkspaceBuffer& CudaLayerFfnBlockExecutor::norm_output() const {
  return find_layer_workspace_buffer_or_throw(workspace_, "norm_output", "CUDA layer FFN block");
}

const LayerWorkspaceBuffer& CudaLayerFfnBlockExecutor::ffn_output() const {
  return find_layer_workspace_buffer_or_throw(workspace_, "ffn_output", "CUDA layer FFN block");
}

CudaLayerFfnBlockExecutionResult CudaLayerFfnBlockExecutor::run(
    const cubulate::cuda::DeviceBuffer& residual_input, cubulate::cuda::DeviceBuffer& residual_output) {
  if (model_ == nullptr) {
    throw std::runtime_error("CUDA layer FFN block executor has no model");
  }

  const auto hidden_bytes = checked_multiply_u64(contract_.hidden_size, sizeof(float),
                                                 "CUDA layer FFN block hidden bytes");
  validate_f32_vector_buffer(residual_input, model_->options.device_index, hidden_bytes,
                             "CUDA layer FFN block residual input");
  validate_f32_vector_buffer(residual_output, model_->options.device_index, hidden_bytes,
                             "CUDA layer FFN block residual output");

  auto& norm_output_buffer =
      find_layer_workspace_buffer_or_throw(workspace_, "norm_output", "CUDA layer FFN block");
  auto& gate_workspace =
      find_layer_workspace_buffer_or_throw(workspace_, "ffn_gate", "CUDA layer FFN block");
  auto& up_workspace =
      find_layer_workspace_buffer_or_throw(workspace_, "ffn_up", "CUDA layer FFN block");
  auto& fused_workspace =
      find_layer_workspace_buffer_or_throw(workspace_, "ffn_fused", "CUDA layer FFN block");
  auto& output_workspace =
      find_layer_workspace_buffer_or_throw(workspace_, "ffn_output", "CUDA layer FFN block");

  const auto intermediate_bytes = checked_multiply_u64(
      contract_.ffn_intermediate_size, sizeof(float), "CUDA layer FFN block intermediate bytes");
  validate_workspace_buffer(norm_output_buffer, "norm_output", contract_.hidden_size, hidden_bytes,
                            model_->options.device_index, "CUDA layer FFN block");
  validate_workspace_buffer(gate_workspace, "ffn_gate", contract_.ffn_intermediate_size,
                            intermediate_bytes, model_->options.device_index,
                            "CUDA layer FFN block");
  validate_workspace_buffer(up_workspace, "ffn_up", contract_.ffn_intermediate_size,
                            intermediate_bytes, model_->options.device_index,
                            "CUDA layer FFN block");
  validate_workspace_buffer(fused_workspace, "ffn_fused", contract_.ffn_intermediate_size,
                            intermediate_bytes, model_->options.device_index,
                            "CUDA layer FFN block");
  validate_workspace_buffer(output_workspace, "ffn_output", contract_.hidden_size, hidden_bytes,
                            model_->options.device_index, "CUDA layer FFN block");

  const auto& norm_role =
      select_layer_rmsnorm_role(plan_, options_.norm_tensor_name, contract_.hidden_size);
  const auto& gate_role =
      *find_layer_role_or_throw(plan_, "ffn_gate.weight", "CUDA layer FFN block");
  const auto& up_role =
      *find_layer_role_or_throw(plan_, "ffn_up.weight", "CUDA layer FFN block");
  const auto& down_role =
      *find_layer_role_or_throw(plan_, "ffn_down.weight", "CUDA layer FFN block");
  const auto& norm_resident = model_->loaded_tensors.at(*norm_role.loaded_tensor_index);
  const auto& gate_resident = model_->loaded_tensors.at(*gate_role.loaded_tensor_index);
  const auto& up_resident = model_->loaded_tensors.at(*up_role.loaded_tensor_index);
  const auto& down_resident = model_->loaded_tensors.at(*down_role.loaded_tensor_index);

  const auto gate_ggml_type =
      kquant_type_from_name(gate_role.type_name, "CUDA layer FFN block gate");
  const auto up_ggml_type = kquant_type_from_name(up_role.type_name, "CUDA layer FFN block up");
  const auto down_ggml_type =
      kquant_type_from_name(down_role.type_name, "CUDA layer FFN block down");
  const auto width_size =
      to_size(contract_.ffn_intermediate_size, "CUDA layer FFN block intermediate size");
  const auto hidden_size = to_size(contract_.hidden_size, "CUDA layer FFN block hidden size");

  CudaLayerFfnBlockExecutionResult result;
  result.device_index = model_->options.device_index;
  result.layer_index = options_.layer_index;
  result.hidden_size = contract_.hidden_size;
  result.ffn_intermediate_size = contract_.ffn_intermediate_size;
  result.selected_norm_candidate_count = count_rmsnorm_candidates(plan_, contract_.hidden_size);
  result.workspace_allocation_count = workspace_allocation_count_;
  result.plan = plan_;
  result.contract = contract_;
  result.workspace = block_workspace_state(workspace_);
  result.norm = cubulate::cuda::rms_norm_f32_device_into(residual_input, *norm_resident.buffer,
                                                     *norm_output_buffer.buffer,
                                                     contract_.hidden_size, options_.epsilon);
  result.gate_projection = cubulate::cuda::kquant_matvec_f32_device_into(
      *gate_resident.buffer, gate_ggml_type, gate_role.dimensions, *norm_output_buffer.buffer,
      *gate_workspace.buffer, width_size);
  result.up_projection = cubulate::cuda::kquant_matvec_f32_device_into(
      *up_resident.buffer, up_ggml_type, up_role.dimensions, *norm_output_buffer.buffer,
      *up_workspace.buffer, width_size);
  result.fuse = cubulate::cuda::silu_gate_f32_device_into(*gate_workspace.buffer, *up_workspace.buffer,
                                                      *fused_workspace.buffer,
                                                      contract_.ffn_intermediate_size);
  result.down_projection = cubulate::cuda::kquant_matvec_f32_device_into(
      *down_resident.buffer, down_ggml_type, down_role.dimensions, *fused_workspace.buffer,
      *output_workspace.buffer, hidden_size);
  result.residual = cubulate::cuda::add_f32_device_into(residual_input, *output_workspace.buffer,
                                                    residual_output, contract_.hidden_size);

  result.norm_tensor = norm_tensor_state(norm_role, *norm_resident.buffer);
  result.norm_output_workspace = norm_workspace_state(norm_output_buffer);
  result.gate = ffn_tensor_state(gate_role, gate_ggml_type, *gate_resident.buffer,
                                 result.gate_projection.encoded_bytes);
  result.up = ffn_tensor_state(up_role, up_ggml_type, *up_resident.buffer,
                               result.up_projection.encoded_bytes);
  result.down = ffn_tensor_state(down_role, down_ggml_type, *down_resident.buffer,
                                 result.down_projection.encoded_bytes);
  result.gate_workspace = ffn_workspace_state(gate_workspace);
  result.up_workspace = ffn_workspace_state(up_workspace);
  result.fused_workspace = ffn_workspace_state(fused_workspace);
  result.output_workspace = ffn_workspace_state(output_workspace);
  return result;
}

CudaLayerFfnBlockResult compute_cuda_layer_ffn_block(const LoadedCudaModel& model,
                                                     const CudaLayerFfnBlockOptions& options,
                                                     const cubulate::cuda::DeviceBuffer& residual_input,
                                                     cubulate::cuda::DeviceBuffer& residual_output,
                                                     CudaLayerBlockRunner* runner) {
  if (options.epsilon <= 0.0F) {
    throw std::runtime_error("CUDA layer FFN block epsilon must be greater than zero");
  }

  const auto plan = build_model_layer_execution_plan(model, options.layer_index);
  const auto contract = build_layer_shape_contract(plan);
  CudaLayerRmsNormOptions norm_options;
  norm_options.layer_index = options.layer_index;
  norm_options.tensor_name = resolve_layer_ffn_norm_tensor_name(plan, options.norm_tensor_name);
  norm_options.epsilon = options.epsilon;

  CudaLayerFfnOptions ffn_options;
  ffn_options.layer_index = options.layer_index;
  const auto use_int8_ffn = can_use_int8_ffn_block(model, plan, contract);
  const auto fuse_rmsnorm_to_int8 = use_int8_ffn && !cubulate::cuda::kernel_timing_enabled();
  CudaLayerRmsNormResult norm;
  CudaLayerFfnResult ffn;
  if (fuse_rmsnorm_to_int8) {
    const auto& norm_weight =
        resolve_cuda_layer_rmsnorm_weight(model, norm_options, contract.hidden_size);
    ffn = compute_cuda_layer_ffn_int8(model, ffn_options, plan, contract, residual_input, runner,
                                      &norm_weight, options.epsilon);
    const auto hidden_bytes = checked_multiply_u64(contract.hidden_size, sizeof(float),
                                                   "CUDA layer FFN block hidden bytes");
    norm.device_index = model.options.device_index;
    norm.layer_index = options.layer_index;
    norm.hidden_size = contract.hidden_size;
    norm.f32_output_materialized = false;
    norm.fused_int8_activation = true;
    norm.plan = plan;
    norm.contract = contract;
    norm.tensor.tensor_name = norm_options.tensor_name;
    norm.norm.device_index = model.options.device_index;
    norm.norm.width = contract.hidden_size;
    norm.norm.epsilon = options.epsilon;
    norm.norm.input_bytes = to_size(hidden_bytes, "CUDA layer FFN block hidden bytes");
    norm.norm.weight_bytes = to_size(hidden_bytes, "CUDA layer FFN block norm weight bytes");
  } else {
    norm = compute_cuda_layer_rmsnorm(model, norm_options, residual_input);
    auto& norm_output = find_layer_workspace_buffer_or_throw(
        norm.workspace, "norm_output", "CUDA layer FFN block");
    ffn = use_int8_ffn
              ? compute_cuda_layer_ffn_int8(model, ffn_options, plan, contract,
                                            *norm_output.buffer, runner)
              : compute_cuda_layer_ffn(model, ffn_options, *norm_output.buffer);
  }

  auto& ffn_output =
      find_layer_workspace_buffer_or_throw(ffn.workspace, "ffn_output", "CUDA layer FFN block");

  CudaLayerResidualAddOptions residual_options;
  residual_options.layer_index = options.layer_index;
  auto residual = compute_cuda_layer_residual_add(model, residual_options, residual_input,
                                                  *ffn_output.buffer, residual_output);

  CudaLayerFfnBlockResult result;
  result.device_index = model.options.device_index;
  result.layer_index = options.layer_index;
  result.hidden_size = residual.hidden_size;
  result.ffn_intermediate_size = ffn.ffn_intermediate_size;
  result.norm = std::move(norm);
  result.ffn = std::move(ffn);
  result.residual = std::move(residual);
  return result;
}

}  // namespace cubulate::runtime
