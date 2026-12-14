#include "cubulate/runtime/cuda_layer_attention_block.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "cubulate/cuda/timing.hpp"
#include "cubulate/gguf/quantization.hpp"
#include "cubulate/runtime/cuda_int8_attention.hpp"
#include "cubulate/runtime/cuda_layer_block_runner.hpp"

namespace cubulate::runtime {
namespace {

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

std::string default_attention_norm_tensor_name(std::uint64_t layer_index) {
  return "blk." + std::to_string(layer_index) + ".attn_norm.weight";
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

void validate_attention_projection_shape(const LayerRoleExecutionBinding& role,
                                         const std::string& expected_role,
                                         std::uint64_t hidden_size, std::uint64_t output_size,
                                         const std::string& context) {
  if (role.role != expected_role || role.group != "attention") {
    throw std::runtime_error(context + " selected role mismatch");
  }
  if (role.dimensions.size() != 2 || role.dimensions[0] != hidden_size ||
      role.dimensions[1] != output_size) {
    throw std::runtime_error(context + " attention projection shape mismatch: " + role.name);
  }
}

bool model_path_available(const LoadedCudaModel& model) {
  return !model.plan.path.empty() || !model.options.model_path.empty();
}

std::optional<std::uint32_t> ggml_type_from_name(const std::string& type_name) {
  for (std::uint32_t ggml_type = 0; ggml_type <= 30; ++ggml_type) {
    const auto layout = cubulate::gguf::ggml_type_layout(ggml_type);
    if (layout.has_value() && layout->name == type_name) {
      return ggml_type;
    }
  }
  return std::nullopt;
}

bool resolve_int8_attention_runtime_supported_type(const std::string& type_name,
                                                   std::uint32_t& ggml_type) {
  const auto resolved = ggml_type_from_name(type_name);
  if (!resolved.has_value()) {
    return false;
  }
  const auto layout = cubulate::gguf::ggml_type_layout(*resolved);
  if (!layout.has_value() || !layout->dequantize_supported) {
    return false;
  }
  ggml_type = *resolved;
  return true;
}

bool can_use_int8_attention_role_tensor(const LoadedCudaModel& model,
                                        const LayerRoleExecutionBinding& role) {
  std::uint32_t ggml_type = 0;
  if (!resolve_int8_attention_runtime_supported_type(role.type_name, ggml_type)) {
    return false;
  }
  if (role.dimensions.size() != 2) {
    return false;
  }
  if (const auto* tensor = find_tensor(model.catalog, role.name)) {
    return tensor->dimensions.size() == 2 && tensor->dimensions == role.dimensions;
  }
  return true;
}

bool can_use_int8_attention_qkv(const LoadedCudaModel& model, const LayerExecutionPlan& plan,
                                const LayerShapeContract& contract) {
  constexpr const char* kContext = "CUDA layer attention block INT8 QKV";

  if (!contract.layer_shape_contract_ready || !contract.has_attention ||
      !contract.attention_shape_ready || !contract.hidden_size_ready || contract.hidden_size == 0 ||
      contract.attention_q_projection_size == 0 || contract.attention_q_size == 0 ||
      contract.attention_kv_size == 0) {
    return false;
  }
  if (!model_path_available(model)) {
    return false;
  }

  const auto* q_role = find_layer_role_or_throw(plan, "attn_q.weight", kContext);
  const auto* k_role = find_layer_role_or_throw(plan, "attn_k.weight", kContext);
  const auto* v_role = find_layer_role_or_throw(plan, "attn_v.weight", kContext);
  validate_attention_projection_shape(*q_role, "attn_q.weight", contract.hidden_size,
                                      contract.attention_q_projection_size, kContext);
  validate_attention_projection_shape(*k_role, "attn_k.weight", contract.hidden_size,
                                      contract.attention_kv_size, kContext);
  validate_attention_projection_shape(*v_role, "attn_v.weight", contract.hidden_size,
                                      contract.attention_kv_size, kContext);

  if (!q_role->bound || !k_role->bound || !v_role->bound) {
    return false;
  }

  return can_use_int8_attention_role_tensor(model, *q_role) &&
         can_use_int8_attention_role_tensor(model, *k_role) &&
         can_use_int8_attention_role_tensor(model, *v_role);
}

bool can_use_int8_attention_output_projection(const LoadedCudaModel& model,
                                              const LayerRoleExecutionBinding& role,
                                              const LayerShapeContract& contract,
                                              const std::string& context) {
  validate_attention_projection_shape(role, "attn_output.weight", contract.attention_q_size,
                                      contract.hidden_size, context);
  if (!role.bound) {
    return false;
  }
  if (!model_path_available(model)) {
    return false;
  }
  return can_use_int8_attention_role_tensor(model, role);
}

void validate_workspace_buffer(const LayerWorkspaceBuffer& buffer, const std::string& expected_name,
                               std::uint64_t expected_elements, std::uint64_t required_bytes,
                               int device_index, const std::string& context) {
  if (buffer.name != expected_name) {
    throw std::runtime_error(context + " workspace name mismatch: " + buffer.name);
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
  if (buffer.allocated_bytes < required_bytes || buffer.buffer == nullptr ||
      buffer.buffer->size_bytes() < to_size(required_bytes, context + " workspace bytes")) {
    throw std::runtime_error(context + " workspace buffer is too small: " + buffer.name);
  }
}

float resolve_score_scale(float requested_scale, std::uint64_t head_dim) {
  if (requested_scale == 0.0F) {
    return 1.0F / std::sqrt(static_cast<float>(head_dim));
  }
  if (!std::isfinite(requested_scale) || requested_scale <= 0.0F) {
    throw std::runtime_error("CUDA layer attention block requires a positive finite score scale");
  }
  return requested_scale;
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

std::string resolve_model_path_or_throw(const LoadedCudaModel& model, const std::string& context) {
  if (!model.plan.path.empty()) {
    return model.plan.path;
  }
  if (!model.options.model_path.empty()) {
    return model.options.model_path;
  }
  throw std::runtime_error(context + " requires a non-empty model path");
}

CudaLayerAttentionWorkspaceState workspace_state(const LayerWorkspaceBuffer& buffer) {
  CudaLayerAttentionWorkspaceState state;
  state.name = buffer.name;
  state.allocated_bytes = buffer.allocated_bytes;
  return state;
}

CudaLayerAttentionTensorState tensor_state_from_int8_execution(
    const LayerRoleExecutionBinding& role, const CudaInt8AttentionTensorState& tensor,
    const LoadedCudaModel& model, const std::string& context) {
  if (tensor.tensor_name != role.name) {
    throw std::runtime_error(context + " tensor name mismatch: " + role.name);
  }
  if (tensor.dimensions != role.dimensions) {
    throw std::runtime_error(context + " tensor dimensions mismatch: " + role.name);
  }

  CudaLayerAttentionTensorState state;
  state.tensor_name = role.name;
  state.role = role.role;
  state.type_name = tensor.type_name;
  state.ggml_type = tensor.ggml_type;
  state.dimensions = tensor.dimensions;
  state.loaded_tensor_index = role.loaded_tensor_index;
  if (role.loaded_tensor_index.has_value()) {
    if (*role.loaded_tensor_index >= model.loaded_tensors.size()) {
      throw std::runtime_error(context + " loaded tensor index is out of range: " + role.name);
    }
    const auto& resident = model.loaded_tensors.at(*role.loaded_tensor_index);
    if (resident.buffer != nullptr) {
      state.resident_buffer_bytes = static_cast<std::uint64_t>(resident.buffer->size_bytes());
    }
  }
  state.required_encoded_bytes =
      to_size(tensor.required_encoded_bytes, context + " encoded tensor bytes");
  state.source = tensor.source;
  state.int8_repack_cache_path = tensor.int8_repack_cache_path;
  state.int8_repack_cache_used = tensor.int8_repack_cache_used;
  return state;
}

cubulate::cuda::CudaKQuantMatvecIntoResult projection_state_from_int8_execution(
    const CudaInt8AttentionTensorState& tensor,
    const cubulate::cuda::CudaInt8RowwiseMatvecIntoResult& projection, const std::string& context) {
  cubulate::cuda::CudaKQuantMatvecIntoResult result;
  result.device_index = projection.device_index;
  result.ggml_type = tensor.ggml_type;
  result.cols = projection.cols;
  result.rows = projection.rows;
  result.element_count = projection.element_count;
  result.output_count = projection.output_count;
  result.encoded_bytes =
      to_size(tensor.required_encoded_bytes, context + " encoded projection bytes");
  result.input_bytes = projection.input_bytes;
  result.output_bytes = projection.output_bytes;
  result.kernel_elapsed_ms = projection.kernel_elapsed_ms;
  return result;
}

struct Int8AttentionQkvBundle {
  CudaLayerAttentionQkvResult qkv;
  CudaLayerAttentionQkvExecutionState execution;
};

Int8AttentionQkvBundle compute_cuda_layer_attention_qkv_int8(
    const LoadedCudaModel& model, const CudaLayerAttentionOptions& options,
    const cubulate::cuda::DeviceBuffer& hidden, CudaLayerBlockRunner* runner,
    const cubulate::cuda::DeviceBuffer* fused_norm_weight = nullptr, float fused_norm_epsilon = 0.0F) {
  constexpr const char* kContext = "CUDA layer attention block INT8 QKV";

  const auto plan = build_layer_execution_plan(model.weight_bindings, options.layer_index);
  const auto contract = build_layer_shape_contract(plan);
  if (!contract.layer_shape_contract_ready) {
    throw std::runtime_error(
        "CUDA layer attention block INT8 QKV requires a ready layer shape contract");
  }
  if (!contract.has_attention || !contract.attention_shape_ready || !contract.hidden_size_ready ||
      contract.hidden_size == 0 || contract.attention_q_size == 0 ||
      contract.attention_kv_size == 0) {
    throw std::runtime_error(
        "CUDA layer attention block INT8 QKV requires a ready attention shape contract");
  }

  validate_f32_vector_buffer(
      hidden, model.options.device_index,
      checked_multiply_u64(contract.hidden_size, sizeof(float),
                           "CUDA layer attention block INT8 QKV hidden input bytes"),
      "CUDA layer attention block INT8 QKV hidden input");

  auto workspace = allocate_layer_workspace(contract, model.options.device_index);
  if (!workspace.workspace_ready) {
    throw std::runtime_error(
        "CUDA layer attention block INT8 QKV requires a ready layer workspace");
  }

  const auto* q_role = find_layer_role_or_throw(plan, "attn_q.weight", kContext);
  const auto* k_role = find_layer_role_or_throw(plan, "attn_k.weight", kContext);
  const auto* v_role = find_layer_role_or_throw(plan, "attn_v.weight", kContext);
  validate_attention_projection_shape(*q_role, "attn_q.weight", contract.hidden_size,
                                      contract.attention_q_projection_size, kContext);
  validate_attention_projection_shape(*k_role, "attn_k.weight", contract.hidden_size,
                                      contract.attention_kv_size, kContext);
  validate_attention_projection_shape(*v_role, "attn_v.weight", contract.hidden_size,
                                      contract.attention_kv_size, kContext);

  auto* q_projection_workspace =
      contract.attention_q_projection_size != contract.attention_q_size
          ? &find_layer_workspace_buffer_or_throw(workspace, "attention_q_projection", kContext)
          : nullptr;
  auto& q_workspace = find_layer_workspace_buffer_or_throw(workspace, "attention_q", kContext);
  auto* q_gate_workspace =
      contract.attention_q_packed_gate
          ? &find_layer_workspace_buffer_or_throw(workspace, "attention_q_gate", kContext)
          : nullptr;
  auto& k_workspace = find_layer_workspace_buffer_or_throw(workspace, "attention_k", kContext);
  auto& v_workspace = find_layer_workspace_buffer_or_throw(workspace, "attention_v", kContext);
  const auto q_projection_bytes =
      checked_multiply_u64(contract.attention_q_projection_size, sizeof(float),
                           "CUDA layer attention block INT8 Q projection bytes");
  const auto q_bytes = checked_multiply_u64(contract.attention_q_size, sizeof(float),
                                            "CUDA layer attention block INT8 Q bytes");
  const auto kv_bytes = checked_multiply_u64(contract.attention_kv_size, sizeof(float),
                                             "CUDA layer attention block INT8 KV bytes");
  if (q_projection_workspace != nullptr) {
    validate_workspace_buffer(*q_projection_workspace, "attention_q_projection",
                              contract.attention_q_projection_size, q_projection_bytes,
                              model.options.device_index, kContext);
  }
  validate_workspace_buffer(q_workspace, "attention_q", contract.attention_q_size, q_bytes,
                            model.options.device_index, kContext);
  if (q_gate_workspace != nullptr) {
    validate_workspace_buffer(*q_gate_workspace, "attention_q_gate", contract.attention_q_size,
                              q_bytes, model.options.device_index, kContext);
  }
  validate_workspace_buffer(k_workspace, "attention_k", contract.attention_kv_size, kv_bytes,
                            model.options.device_index, kContext);
  validate_workspace_buffer(v_workspace, "attention_v", contract.attention_kv_size, kv_bytes,
                            model.options.device_index, kContext);

  CudaInt8AttentionQkvOptions int8_options;
  int8_options.model_path = resolve_model_path_or_throw(model, kContext);
  int8_options.device_index = model.options.device_index;
  int8_options.layer_index = options.layer_index;
  int8_options.attention_q_effective_size = contract.attention_q_size;
  int8_options.q_projection_packed_gate = contract.attention_q_packed_gate;
  int8_options.int8_repack_cache_path = model.options.int8_repack_cache_path;
  int8_options.int8_repack_cache_required = model.options.int8_repack_cache_required;
  int8_options.int8_weight_bits = model.options.int8_weight_bits;
  int8_options.w6_precision_policy = model.options.w6_precision_policy;
  std::unique_ptr<CudaInt8AttentionQkvExecutor> local_executor;
  CudaInt8AttentionQkvExecutor* executor = nullptr;
  if (runner != nullptr) {
    executor = &runner->int8_attention_qkv_executor(int8_options);
  } else {
    local_executor = std::make_unique<CudaInt8AttentionQkvExecutor>(int8_options);
    executor = local_executor.get();
  }
  const auto execution = fused_norm_weight != nullptr
                             ? executor->run_fused_rmsnorm_quantized(
                                   hidden, *fused_norm_weight, fused_norm_epsilon)
                             : executor->run(hidden);
  if (execution.hidden_size != contract.hidden_size ||
      execution.attention_q_projection_size != contract.attention_q_projection_size ||
      execution.attention_q_size != contract.attention_q_size ||
      execution.q_projection_packed_gate != contract.attention_q_packed_gate ||
      execution.attention_kv_size != contract.attention_kv_size) {
    throw std::runtime_error(
        "CUDA layer attention block INT8 QKV runtime shape does not match layer shape contract");
  }

  if (q_projection_workspace != nullptr) {
    copy_device_to_device(executor->q_projection_output_buffer(), *q_projection_workspace->buffer,
                          execution.q_projection.output_bytes,
                          "CUDA layer attention block INT8 Q projection workspace copy");
  }
  copy_device_to_device(executor->q_output_buffer(), *q_workspace.buffer,
                        to_size(q_bytes, "CUDA layer attention block INT8 Q bytes"),
                        "CUDA layer attention block INT8 Q workspace copy");
  if (q_gate_workspace != nullptr) {
    const auto* q_gate_output = executor->q_gate_output_buffer();
    if (q_gate_output == nullptr) {
      throw std::runtime_error(
          "CUDA layer attention block INT8 QKV missing packed gate output buffer");
    }
    copy_device_to_device(*q_gate_output, *q_gate_workspace->buffer,
                          to_size(q_bytes, "CUDA layer attention block INT8 Q gate bytes"),
                          "CUDA layer attention block INT8 Q gate workspace copy");
  }
  copy_device_to_device(executor->k_output_buffer(), *k_workspace.buffer,
                        to_size(kv_bytes, "CUDA layer attention block INT8 K bytes"),
                        "CUDA layer attention block INT8 K workspace copy");
  copy_device_to_device(executor->v_output_buffer(), *v_workspace.buffer,
                        to_size(kv_bytes, "CUDA layer attention block INT8 V bytes"),
                        "CUDA layer attention block INT8 V workspace copy");

  Int8AttentionQkvBundle bundle;
  bundle.qkv.device_index = model.options.device_index;
  bundle.qkv.layer_index = options.layer_index;
  bundle.qkv.hidden_size = contract.hidden_size;
  bundle.qkv.attention_q_projection_size = contract.attention_q_projection_size;
  bundle.qkv.attention_q_size = contract.attention_q_size;
  bundle.qkv.attention_q_packed_gate = contract.attention_q_packed_gate;
  bundle.qkv.attention_kv_size = contract.attention_kv_size;
  bundle.qkv.plan = plan;
  bundle.qkv.contract = contract;
  bundle.qkv.q = tensor_state_from_int8_execution(*q_role, execution.q, model, kContext);
  bundle.qkv.k = tensor_state_from_int8_execution(*k_role, execution.k, model, kContext);
  bundle.qkv.v = tensor_state_from_int8_execution(*v_role, execution.v, model, kContext);
  bundle.qkv.q_projection_workspace =
      workspace_state(q_projection_workspace != nullptr ? *q_projection_workspace : q_workspace);
  bundle.qkv.q_workspace = workspace_state(q_workspace);
  if (q_gate_workspace != nullptr) {
    bundle.qkv.q_gate_workspace = workspace_state(*q_gate_workspace);
  }
  bundle.qkv.k_workspace = workspace_state(k_workspace);
  bundle.qkv.v_workspace = workspace_state(v_workspace);
  bundle.qkv.workspace = std::move(workspace);
  bundle.qkv.q_projection =
      projection_state_from_int8_execution(execution.q, execution.q_projection, kContext);
  bundle.qkv.k_projection =
      projection_state_from_int8_execution(execution.k, execution.k_projection, kContext);
  bundle.qkv.v_projection =
      projection_state_from_int8_execution(execution.v, execution.v_projection, kContext);
  bundle.execution.source = execution.source;
  bundle.execution.int8_runtime_ready = true;
  bundle.execution.input_rmsnorm_int8_fused = execution.input_rmsnorm_int8_fused;
  bundle.execution.int8_repack_cache_path = execution.int8_repack_cache_path;
  bundle.execution.int8_repack_cache_used = execution.int8_repack_cache_used;
  bundle.execution.execution_format = execution.execution_format;
  return bundle;
}

CudaLayerAttentionQkResult qk_view_from_qkv(CudaLayerAttentionQkvResult& qkv) {
  CudaLayerAttentionQkResult qk;
  qk.device_index = qkv.device_index;
  qk.layer_index = qkv.layer_index;
  qk.hidden_size = qkv.hidden_size;
  qk.attention_q_projection_size = qkv.attention_q_projection_size;
  qk.attention_q_size = qkv.attention_q_size;
  qk.attention_q_packed_gate = qkv.attention_q_packed_gate;
  qk.attention_kv_size = qkv.attention_kv_size;
  qk.plan = qkv.plan;
  qk.contract = qkv.contract;
  qk.q = qkv.q;
  qk.k = qkv.k;
  qk.q_projection_workspace = qkv.q_projection_workspace;
  qk.q_workspace = qkv.q_workspace;
  qk.q_gate_workspace = qkv.q_gate_workspace;
  qk.k_workspace = qkv.k_workspace;
  qk.q_projection = qkv.q_projection;
  qk.k_projection = qkv.k_projection;
  qk.workspace = std::move(qkv.workspace);
  return qk;
}

}  // namespace

CudaLayerAttentionBlockResult compute_cuda_layer_attention_block(
    const LoadedCudaModel& model, AllocatedCudaKvCache& cache,
    const CudaLayerAttentionBlockOptions& options, const cubulate::cuda::DeviceBuffer& residual_input,
    cubulate::cuda::DeviceBuffer& residual_output, CudaLayerBlockRunner* runner) {
  if (options.epsilon <= 0.0F) {
    throw std::runtime_error("CUDA layer attention block epsilon must be greater than zero");
  }
  if (model.options.device_index < 0) {
    throw std::runtime_error("CUDA layer attention block requires a non-negative device index");
  }
  if (cache.options.device_index != model.options.device_index) {
    throw std::runtime_error("CUDA layer attention block KV cache is on the wrong device");
  }
  if (cache.plan.bytes_per_element != sizeof(float) && cache.plan.bytes_per_element != 2 &&
      cache.plan.bytes_per_element != sizeof(std::int8_t)) {
    throw std::runtime_error(
        "CUDA layer attention block currently supports only KV cache bytes_per_element=1, 2, or 4");
  }
  if (options.layer_index >= static_cast<std::uint64_t>(cache.layers.size())) {
    throw std::runtime_error("CUDA layer attention block layer index is outside KV cache");
  }
  if (options.token_index >= cache.plan.context_length) {
    throw std::runtime_error("CUDA layer attention block token index is outside context length");
  }

  const auto preview_plan = build_layer_execution_plan(model.weight_bindings, options.layer_index);
  const auto preview_contract = build_layer_shape_contract(preview_plan);
  if (can_use_int8_attention_qkv(model, preview_plan, preview_contract)) {
    return compute_cuda_layer_attention_block_int8_qkv(model, cache, options, residual_input,
                                                       residual_output, runner);
  }

  CudaLayerRmsNormOptions norm_options;
  norm_options.layer_index = options.layer_index;
  norm_options.tensor_name = options.norm_tensor_name.empty()
                                 ? default_attention_norm_tensor_name(options.layer_index)
                                 : options.norm_tensor_name;
  norm_options.epsilon = options.epsilon;
  auto norm = compute_cuda_layer_rmsnorm(model, norm_options, residual_input);
  const auto hidden_bytes = checked_multiply_u64(norm.hidden_size, sizeof(float),
                                                 "CUDA layer attention block hidden bytes");
  validate_f32_vector_buffer(residual_input, model.options.device_index, hidden_bytes,
                             "CUDA layer attention block residual input");
  validate_f32_vector_buffer(residual_output, model.options.device_index, hidden_bytes,
                             "CUDA layer attention block residual output");

  auto& norm_output = find_layer_workspace_buffer_or_throw(norm.workspace, "norm_output",
                                                           "CUDA layer attention block");
  CudaLayerAttentionOptions attention_options;
  attention_options.layer_index = options.layer_index;
  auto qkv = compute_cuda_layer_attention_qkv(model, attention_options, *norm_output.buffer);

  auto& cache_layer =
      cache.layers.at(to_size(options.layer_index, "CUDA layer attention block layer index"));
  const auto layer_head_dim = cache_layer.plan.head_dim;
  const auto expected_q_elements = checked_multiply_u64(cache.plan.head_count, layer_head_dim,
                                                        "CUDA layer attention block Q elements");
  const auto expected_kv_elements = checked_multiply_u64(
      cache_layer.plan.kv_head_count, layer_head_dim, "CUDA layer attention block KV elements");
  if (expected_q_elements != qkv.attention_q_size ||
      expected_kv_elements != qkv.attention_kv_size) {
    throw std::runtime_error("CUDA layer attention block head geometry does not match Q/K/V sizes");
  }

  auto& k_workspace = find_layer_workspace_buffer_or_throw(qkv.workspace, "attention_k",
                                                           "CUDA layer attention block");
  auto& v_workspace = find_layer_workspace_buffer_or_throw(qkv.workspace, "attention_v",
                                                           "CUDA layer attention block");
  CudaKvCacheWriteOptions write_options;
  write_options.layer_index = options.layer_index;
  write_options.token_index = options.token_index;
  auto kv_write =
      write_cuda_kv_cache_token(cache, write_options, *k_workspace.buffer, *v_workspace.buffer);

  const auto visible_context_length = options.token_index + 1;
  CudaLayerAttentionKCacheScoresOptions projection_options;
  projection_options.layer_index = options.layer_index;
  projection_options.head_size = layer_head_dim;
  projection_options.q_head_count = cache.plan.head_count;
  projection_options.kv_head_count = cache_layer.plan.kv_head_count;
  projection_options.context_length = visible_context_length;
  projection_options.bytes_per_element = cache.plan.bytes_per_element;
  projection_options.scale = resolve_score_scale(options.score_scale, layer_head_dim);
  projection_options.int8_query_quant_workspace = cache_layer.query_quant_buffer.get();
  projection_options.int8_query_scale_workspace = cache_layer.query_scale_buffer.get();
  const auto* output_role =
      find_layer_role_or_throw(qkv.plan, "attn_output.weight", "CUDA layer attention block");
  const auto use_int8_output = can_use_int8_attention_output_projection(
      model, *output_role, qkv.contract, "CUDA layer attention block");
  auto attention =
      use_int8_output
          ? compute_cuda_layer_attention_output_projection_int8_from_qk(
                model, projection_options, qk_view_from_qkv(qkv), *cache_layer.key_buffer,
                *cache_layer.value_buffer, cache_layer.key_scale_buffer.get(),
                cache_layer.value_scale_buffer.get(), runner)
          : compute_cuda_layer_attention_output_projection_from_qk(
                model, projection_options, qk_view_from_qkv(qkv), *cache_layer.key_buffer,
                *cache_layer.value_buffer, cache_layer.key_scale_buffer.get(),
                cache_layer.value_scale_buffer.get());

  auto& attention_output = find_layer_workspace_buffer_or_throw(
      attention.context.scores.qk.workspace, "attention_output", "CUDA layer attention block");
  CudaLayerResidualAddOptions residual_options;
  residual_options.layer_index = options.layer_index;
  auto residual = compute_cuda_layer_residual_add(model, residual_options, residual_input,
                                                  *attention_output.buffer, residual_output);

  CudaLayerAttentionBlockResult result;
  result.device_index = model.options.device_index;
  result.layer_index = options.layer_index;
  result.token_index = options.token_index;
  result.hidden_size = norm.hidden_size;
  result.attention_q_size = qkv.attention_q_size;
  result.attention_kv_size = qkv.attention_kv_size;
  result.context_length = cache.plan.context_length;
  result.visible_context_length = visible_context_length;
  result.head_count = cache.plan.head_count;
  result.kv_head_count = cache_layer.plan.kv_head_count;
  result.head_dim = layer_head_dim;
  result.norm = std::move(norm);
  result.qkv = std::move(qkv);
  result.qkv_execution.source = "cuda_resident_kquant_f32";
  result.kv_write = kv_write;
  result.attention = std::move(attention);
  result.residual = std::move(residual);
  result.kv_cache_int8 = cache.plan.bytes_per_element == sizeof(std::int8_t);
  result.attention_score_int8 = result.attention.context.scores.scores_step.int8_score_path;
  result.attention_value_cache_int8 = result.attention.context.values_step.int8_value_cache_path;
  result.projected_q_reused = true;
  result.q_projection_execution_count = 1;
  result.k_projection_execution_count = 1;
  result.v_projection_execution_count = 1;
  return result;
}

CudaLayerAttentionBlockResult compute_cuda_layer_attention_block_int8_qkv(
    const LoadedCudaModel& model, AllocatedCudaKvCache& cache,
    const CudaLayerAttentionBlockOptions& options, const cubulate::cuda::DeviceBuffer& residual_input,
    cubulate::cuda::DeviceBuffer& residual_output, CudaLayerBlockRunner* runner) {
  if (options.epsilon <= 0.0F) {
    throw std::runtime_error("CUDA layer attention block epsilon must be greater than zero");
  }
  if (model.options.device_index < 0) {
    throw std::runtime_error("CUDA layer attention block requires a non-negative device index");
  }
  if (cache.options.device_index != model.options.device_index) {
    throw std::runtime_error("CUDA layer attention block KV cache is on the wrong device");
  }
  if (cache.plan.bytes_per_element != sizeof(float) && cache.plan.bytes_per_element != 2 &&
      cache.plan.bytes_per_element != sizeof(std::int8_t)) {
    throw std::runtime_error(
        "CUDA layer attention block currently supports only KV cache bytes_per_element=1, 2, or 4");
  }
  if (options.layer_index >= static_cast<std::uint64_t>(cache.layers.size())) {
    throw std::runtime_error("CUDA layer attention block layer index is outside KV cache");
  }
  if (options.token_index >= cache.plan.context_length) {
    throw std::runtime_error("CUDA layer attention block token index is outside context length");
  }

  CudaLayerRmsNormOptions norm_options;
  norm_options.layer_index = options.layer_index;
  norm_options.tensor_name = options.norm_tensor_name.empty()
                                 ? default_attention_norm_tensor_name(options.layer_index)
                                 : options.norm_tensor_name;
  norm_options.epsilon = options.epsilon;
  const auto norm_plan = build_layer_execution_plan(model.weight_bindings, options.layer_index);
  const auto norm_contract = build_layer_shape_contract(norm_plan);
  if (!norm_contract.hidden_size_ready || norm_contract.hidden_size == 0 ||
      !norm_contract.has_norm || !norm_contract.norm_shape_ready) {
    throw std::runtime_error("CUDA layer attention block requires a ready norm shape contract");
  }
  const auto hidden_bytes = checked_multiply_u64(norm_contract.hidden_size, sizeof(float),
                                                 "CUDA layer attention block hidden bytes");
  validate_f32_vector_buffer(residual_input, model.options.device_index, hidden_bytes,
                             "CUDA layer attention block residual input");
  validate_f32_vector_buffer(residual_output, model.options.device_index, hidden_bytes,
                             "CUDA layer attention block residual output");

  CudaLayerAttentionOptions attention_options;
  attention_options.layer_index = options.layer_index;
  const auto fuse_rmsnorm_to_int8 = !cubulate::cuda::kernel_timing_enabled();
  CudaLayerRmsNormResult norm;
  Int8AttentionQkvBundle int8_qkv;
  if (fuse_rmsnorm_to_int8) {
    const auto& norm_weight =
        resolve_cuda_layer_rmsnorm_weight(model, norm_options, norm_contract.hidden_size);
    int8_qkv = compute_cuda_layer_attention_qkv_int8(model, attention_options, residual_input,
                                                      runner, &norm_weight, options.epsilon);
    norm.device_index = model.options.device_index;
    norm.layer_index = options.layer_index;
    norm.hidden_size = norm_contract.hidden_size;
    norm.f32_output_materialized = false;
    norm.fused_int8_activation = true;
    norm.plan = norm_plan;
    norm.contract = norm_contract;
    norm.tensor.tensor_name = norm_options.tensor_name;
    norm.norm.device_index = model.options.device_index;
    norm.norm.width = norm_contract.hidden_size;
    norm.norm.epsilon = options.epsilon;
    norm.norm.input_bytes = to_size(hidden_bytes, "CUDA layer attention block hidden bytes");
    norm.norm.weight_bytes = to_size(hidden_bytes, "CUDA layer attention block norm weight bytes");
  } else {
    norm = compute_cuda_layer_rmsnorm(model, norm_options, residual_input);
    auto& norm_output = find_layer_workspace_buffer_or_throw(norm.workspace, "norm_output",
                                                             "CUDA layer attention block");
    int8_qkv =
        compute_cuda_layer_attention_qkv_int8(model, attention_options, *norm_output.buffer, runner);
  }
  auto qkv = std::move(int8_qkv.qkv);

  auto& cache_layer =
      cache.layers.at(to_size(options.layer_index, "CUDA layer attention block layer index"));
  const auto layer_head_dim = cache_layer.plan.head_dim;
  const auto expected_q_elements = checked_multiply_u64(cache.plan.head_count, layer_head_dim,
                                                        "CUDA layer attention block Q elements");
  const auto expected_kv_elements = checked_multiply_u64(
      cache_layer.plan.kv_head_count, layer_head_dim, "CUDA layer attention block KV elements");
  if (expected_q_elements != qkv.attention_q_size ||
      expected_kv_elements != qkv.attention_kv_size) {
    throw std::runtime_error("CUDA layer attention block head geometry does not match Q/K/V sizes");
  }

  auto& k_workspace = find_layer_workspace_buffer_or_throw(qkv.workspace, "attention_k",
                                                           "CUDA layer attention block");
  auto& v_workspace = find_layer_workspace_buffer_or_throw(qkv.workspace, "attention_v",
                                                           "CUDA layer attention block");
  CudaKvCacheWriteOptions write_options;
  write_options.layer_index = options.layer_index;
  write_options.token_index = options.token_index;
  auto kv_write =
      write_cuda_kv_cache_token(cache, write_options, *k_workspace.buffer, *v_workspace.buffer);

  const auto visible_context_length = options.token_index + 1;
  CudaLayerAttentionKCacheScoresOptions projection_options;
  projection_options.layer_index = options.layer_index;
  projection_options.head_size = layer_head_dim;
  projection_options.q_head_count = cache.plan.head_count;
  projection_options.kv_head_count = cache_layer.plan.kv_head_count;
  projection_options.context_length = visible_context_length;
  projection_options.bytes_per_element = cache.plan.bytes_per_element;
  projection_options.scale = resolve_score_scale(options.score_scale, layer_head_dim);
  projection_options.int8_query_quant_workspace = cache_layer.query_quant_buffer.get();
  projection_options.int8_query_scale_workspace = cache_layer.query_scale_buffer.get();
  const auto* output_role =
      find_layer_role_or_throw(qkv.plan, "attn_output.weight", "CUDA layer attention block");
  const auto use_int8_output = can_use_int8_attention_output_projection(
      model, *output_role, qkv.contract, "CUDA layer attention block");
  auto attention =
      use_int8_output
          ? compute_cuda_layer_attention_output_projection_int8_from_qk(
                model, projection_options, qk_view_from_qkv(qkv), *cache_layer.key_buffer,
                *cache_layer.value_buffer, cache_layer.key_scale_buffer.get(),
                cache_layer.value_scale_buffer.get(), runner)
          : compute_cuda_layer_attention_output_projection_from_qk(
                model, projection_options, qk_view_from_qkv(qkv), *cache_layer.key_buffer,
                *cache_layer.value_buffer, cache_layer.key_scale_buffer.get(),
                cache_layer.value_scale_buffer.get());

  auto& attention_output = find_layer_workspace_buffer_or_throw(
      attention.context.scores.qk.workspace, "attention_output", "CUDA layer attention block");
  CudaLayerResidualAddOptions residual_options;
  residual_options.layer_index = options.layer_index;
  auto residual = compute_cuda_layer_residual_add(model, residual_options, residual_input,
                                                  *attention_output.buffer, residual_output);

  CudaLayerAttentionBlockResult result;
  result.device_index = model.options.device_index;
  result.layer_index = options.layer_index;
  result.token_index = options.token_index;
  result.hidden_size = norm.hidden_size;
  result.attention_q_size = qkv.attention_q_size;
  result.attention_kv_size = qkv.attention_kv_size;
  result.context_length = cache.plan.context_length;
  result.visible_context_length = visible_context_length;
  result.head_count = cache.plan.head_count;
  result.kv_head_count = cache_layer.plan.kv_head_count;
  result.head_dim = layer_head_dim;
  result.norm = std::move(norm);
  result.qkv = std::move(qkv);
  result.qkv_execution = std::move(int8_qkv.execution);
  result.kv_write = kv_write;
  result.attention = std::move(attention);
  result.residual = std::move(residual);
  result.kv_cache_int8 = cache.plan.bytes_per_element == sizeof(std::int8_t);
  result.attention_score_int8 = result.attention.context.scores.scores_step.int8_score_path;
  result.attention_value_cache_int8 = result.attention.context.values_step.int8_value_cache_path;
  result.projected_q_reused = true;
  result.q_projection_execution_count = 1;
  result.k_projection_execution_count = 1;
  result.v_projection_execution_count = 1;
  return result;
}

}  // namespace cubulate::runtime
