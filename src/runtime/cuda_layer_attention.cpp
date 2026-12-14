#include "cubulate/runtime/cuda_layer_attention.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include "cubulate/cuda/activation.hpp"
#include "cubulate/cuda/timing.hpp"
#include "cubulate/runtime/cuda_int8_attention.hpp"
#include "cubulate/runtime/cuda_layer_block_runner.hpp"

namespace cubulate::runtime {
namespace {

constexpr const char* kContext = "CUDA layer attention QKV";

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

const LayerRoleExecutionBinding* find_layer_role_or_throw(const LayerExecutionPlan& plan,
                                                          const std::string& role_name) {
  for (const auto& role : plan.roles) {
    if (role.role == role_name) {
      return &role;
    }
  }
  throw std::runtime_error(std::string(kContext) + " could not find layer role: " + role_name);
}

LayerWorkspaceBuffer& find_layer_workspace_buffer_or_throw(LayerWorkspace& workspace,
                                                           const std::string& buffer_name) {
  for (auto& buffer : workspace.buffers) {
    if (buffer.name == buffer_name) {
      if (buffer.buffer == nullptr) {
        throw std::runtime_error(std::string(kContext) +
                                 " workspace buffer has no CUDA allocation: " + buffer_name);
      }
      return buffer;
    }
  }
  throw std::runtime_error(std::string(kContext) +
                           " could not find workspace buffer: " + buffer_name);
}

LayerWorkspaceBuffer* find_layer_workspace_buffer(LayerWorkspace& workspace,
                                                  const std::string& buffer_name) {
  for (auto& buffer : workspace.buffers) {
    if (buffer.name == buffer_name) {
      return &buffer;
    }
  }
  return nullptr;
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

bool is_f32_type(const std::string& type_name) { return type_name == "F32"; }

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

std::string resolve_model_path_or_throw(const LoadedCudaModel& model, const std::string& context) {
  if (!model.plan.path.empty()) {
    return model.plan.path;
  }
  throw std::runtime_error(context + " requires a non-empty model path");
}

void validate_attention_projection_role(const LayerRoleExecutionBinding& role,
                                        const std::string& expected_role, std::uint64_t hidden_size,
                                        std::uint64_t output_size, const LoadedCudaModel& model,
                                        const std::string& context) {
  if (role.role != expected_role || role.group != "attention") {
    throw std::runtime_error(context + " selected role mismatch");
  }
  if (role.dimensions.size() != 2 || role.dimensions[0] != hidden_size ||
      role.dimensions[1] != output_size) {
    throw std::runtime_error(context + " attention projection shape mismatch: " + role.name);
  }
  if (!role.bound || !role.cuda_resident || !role.loaded_tensor_index.has_value()) {
    throw std::runtime_error(context +
                             " selected attention role is not CUDA resident: " + role.name);
  }
  if (*role.loaded_tensor_index >= model.loaded_tensors.size()) {
    throw std::runtime_error(context + " loaded tensor index is out of range");
  }
  if (model.loaded_tensors.at(*role.loaded_tensor_index).buffer == nullptr) {
    throw std::runtime_error(context + " selected attention tensor has no buffer: " + role.name);
  }
}

void validate_workspace_buffer(const LayerWorkspaceBuffer& buffer, const std::string& expected_name,
                               std::uint64_t expected_elements, std::uint64_t required_bytes,
                               int device_index) {
  if (buffer.name != expected_name) {
    throw std::runtime_error(std::string(kContext) + " workspace name mismatch");
  }
  if (buffer.element_type != "F32") {
    throw std::runtime_error(std::string(kContext) +
                             " workspace buffer must be F32: " + buffer.name);
  }
  if (buffer.device_index != device_index) {
    throw std::runtime_error(std::string(kContext) +
                             " workspace buffer is on the wrong device: " + buffer.name);
  }
  if (buffer.dimensions.size() != 1 || buffer.dimensions[0] != expected_elements) {
    throw std::runtime_error(std::string(kContext) + " workspace shape mismatch: " + buffer.name);
  }
  if (buffer.element_count != expected_elements) {
    throw std::runtime_error(std::string(kContext) +
                             " workspace element count mismatch: " + buffer.name);
  }
  if (buffer.allocated_bytes < required_bytes ||
      buffer.buffer->size_bytes() < static_cast<std::size_t>(required_bytes)) {
    throw std::runtime_error(std::string(kContext) +
                             " workspace buffer is too small: " + buffer.name);
  }
}

CudaLayerAttentionTensorState tensor_state(const LayerRoleExecutionBinding& role,
                                           std::uint32_t ggml_type,
                                           const cubulate::cuda::DeviceBuffer& buffer,
                                           std::size_t required_encoded_bytes) {
  CudaLayerAttentionTensorState state;
  state.tensor_name = role.name;
  state.role = role.role;
  state.type_name = role.type_name;
  state.ggml_type = ggml_type;
  state.dimensions = role.dimensions;
  state.loaded_tensor_index = role.loaded_tensor_index;
  state.resident_buffer_bytes = static_cast<std::uint64_t>(buffer.size_bytes());
  state.required_encoded_bytes = required_encoded_bytes;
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

void copy_device_to_device_slice(const cubulate::cuda::DeviceBuffer& source,
                                 std::size_t source_offset_bytes,
                                 cubulate::cuda::DeviceBuffer& destination,
                                 std::size_t destination_offset_bytes, std::size_t bytes,
                                 const std::string& context) {
  if (source.device_index() < 0 || destination.device_index() < 0) {
    throw std::runtime_error(context + " requires device buffers");
  }
  if (source.device_index() != destination.device_index()) {
    throw std::runtime_error(context + " source/destination device mismatch");
  }
  if (source_offset_bytes > source.size_bytes() ||
      bytes > source.size_bytes() - source_offset_bytes) {
    throw std::runtime_error(context + " source slice exceeds buffer size");
  }
  if (destination_offset_bytes > destination.size_bytes() ||
      bytes > destination.size_bytes() - destination_offset_bytes) {
    throw std::runtime_error(context + " destination slice exceeds buffer size");
  }

  auto* destination_ptr = static_cast<void*>(static_cast<unsigned char*>(destination.data()) +
                                             destination_offset_bytes);
  const auto* source_ptr = static_cast<const void*>(
      static_cast<const unsigned char*>(source.data()) + source_offset_bytes);

  DeviceGuard guard(source.device_index());
  if (cubulate::cuda::kernel_timing_enabled()) {
    check_cuda(cudaMemcpy(destination_ptr, source_ptr, bytes, cudaMemcpyDeviceToDevice),
               context.c_str());
  } else {
    check_cuda(cudaMemcpyAsync(destination_ptr, source_ptr, bytes, cudaMemcpyDeviceToDevice,
                               cudaStreamPerThread),
               context.c_str());
  }
}

CudaLayerAttentionWorkspaceState workspace_state(const LayerWorkspaceBuffer& buffer) {
  CudaLayerAttentionWorkspaceState state;
  state.name = buffer.name;
  state.allocated_bytes = buffer.allocated_bytes;
  return state;
}

CudaLayerAttentionWorkspaceState scores_state(const cubulate::cuda::DeviceBuffer& buffer,
                                              std::uint64_t score_count,
                                              const std::string& name = "attention_scores") {
  CudaLayerAttentionWorkspaceState state;
  state.name = name;
  state.allocated_bytes =
      checked_multiply_u64(score_count, sizeof(float), "CUDA layer attention scores bytes");
  if (buffer.size_bytes() <
      to_size(state.allocated_bytes, "CUDA layer attention scores allocated bytes")) {
    throw std::runtime_error("CUDA layer attention scores buffer is too small");
  }
  return state;
}

CudaLayerAttentionWorkspaceState f32_buffer_state(const cubulate::cuda::DeviceBuffer& buffer,
                                                  std::uint64_t element_count,
                                                  const std::string& name) {
  CudaLayerAttentionWorkspaceState state;
  state.name = name;
  state.allocated_bytes =
      checked_multiply_u64(element_count, sizeof(float), "CUDA layer attention F32 buffer bytes");
  if (buffer.size_bytes() <
      to_size(state.allocated_bytes, "CUDA layer attention F32 buffer allocated bytes")) {
    throw std::runtime_error("CUDA layer attention F32 buffer is too small: " + name);
  }
  return state;
}

}  // namespace

CudaLayerAttentionQkResult compute_cuda_layer_attention_qk(const LoadedCudaModel& model,
                                                           const CudaLayerAttentionOptions& options,
                                                           const cubulate::cuda::DeviceBuffer& hidden) {
  const auto plan = build_layer_execution_plan(model.weight_bindings, options.layer_index);
  const auto contract = build_layer_shape_contract(plan);
  if (!plan.ready || !contract.layer_shape_contract_ready) {
    throw std::runtime_error("CUDA layer attention QK requires a ready layer shape contract");
  }
  auto workspace = allocate_layer_workspace(contract, model.options.device_index);
  if (!workspace.workspace_ready) {
    throw std::runtime_error("CUDA layer attention QK requires a ready layer workspace");
  }
  if (!contract.has_attention || !contract.attention_shape_ready || !contract.hidden_size_ready ||
      contract.hidden_size == 0 || contract.attention_q_size == 0 ||
      contract.attention_kv_size == 0) {
    throw std::runtime_error("CUDA layer attention QK requires a ready attention shape contract");
  }
  if (hidden.device_index() != model.options.device_index) {
    throw std::runtime_error("CUDA layer attention QK hidden input is on the wrong device");
  }
  const auto hidden_bytes = checked_multiply_u64(contract.hidden_size, sizeof(float),
                                                 "CUDA layer attention QK hidden input bytes");
  if (hidden.size_bytes() < to_size(hidden_bytes, "CUDA layer attention QK hidden input bytes")) {
    throw std::runtime_error("CUDA layer attention QK hidden input buffer is too small");
  }

  const auto* q_role = find_layer_role_or_throw(plan, "attn_q.weight");
  const auto* k_role = find_layer_role_or_throw(plan, "attn_k.weight");
  validate_attention_projection_role(*q_role, "attn_q.weight", contract.hidden_size,
                                     contract.attention_q_projection_size, model, kContext);
  validate_attention_projection_role(*k_role, "attn_k.weight", contract.hidden_size,
                                     contract.attention_kv_size, model, kContext);

  const auto q_ggml_type = kquant_type_from_name(q_role->type_name, "CUDA layer attention Q");
  const auto k_ggml_type = kquant_type_from_name(k_role->type_name, "CUDA layer attention K");

  auto* q_projection_workspace = find_layer_workspace_buffer(workspace, "attention_q_projection");
  auto& q_workspace = find_layer_workspace_buffer_or_throw(workspace, "attention_q");
  auto* q_gate_workspace = find_layer_workspace_buffer(workspace, "attention_q_gate");
  auto& k_workspace = find_layer_workspace_buffer_or_throw(workspace, "attention_k");
  const auto q_projection_bytes =
      checked_multiply_u64(contract.attention_q_projection_size, sizeof(float),
                           "CUDA layer attention Q projection bytes");
  const auto q_bytes = checked_multiply_u64(contract.attention_q_size, sizeof(float),
                                            "CUDA layer attention Q bytes");
  const auto kv_bytes = checked_multiply_u64(contract.attention_kv_size, sizeof(float),
                                             "CUDA layer attention KV bytes");
  if (q_projection_workspace != nullptr) {
    validate_workspace_buffer(*q_projection_workspace, "attention_q_projection",
                              contract.attention_q_projection_size, q_projection_bytes,
                              model.options.device_index);
  }
  validate_workspace_buffer(q_workspace, "attention_q", contract.attention_q_size, q_bytes,
                            model.options.device_index);
  if (contract.attention_q_packed_gate) {
    if (q_gate_workspace == nullptr) {
      throw std::runtime_error("CUDA layer attention QK requires packed Q gate workspace");
    }
    validate_workspace_buffer(*q_gate_workspace, "attention_q_gate", contract.attention_q_size,
                              q_bytes, model.options.device_index);
  }
  validate_workspace_buffer(k_workspace, "attention_k", contract.attention_kv_size, kv_bytes,
                            model.options.device_index);

  const auto& q_resident = model.loaded_tensors.at(*q_role->loaded_tensor_index);
  const auto& k_resident = model.loaded_tensors.at(*k_role->loaded_tensor_index);
  auto* q_projection_buffer = q_projection_workspace != nullptr
                                  ? q_projection_workspace->buffer.get()
                                  : q_workspace.buffer.get();
  const auto q_projection_size =
      to_size(contract.attention_q_projection_size, "CUDA layer attention Q projection size");
  const auto kv_size = to_size(contract.attention_kv_size, "CUDA layer attention KV size");

  CudaLayerAttentionQkResult result;
  result.device_index = model.options.device_index;
  result.layer_index = options.layer_index;
  result.hidden_size = contract.hidden_size;
  result.attention_q_projection_size = contract.attention_q_projection_size;
  result.attention_q_size = contract.attention_q_size;
  result.attention_q_packed_gate = contract.attention_q_packed_gate;
  result.attention_kv_size = contract.attention_kv_size;
  result.plan = plan;
  result.contract = contract;
  result.q_projection =
      cubulate::cuda::kquant_matvec_f32_device_into(*q_resident.buffer, q_ggml_type, q_role->dimensions,
                                                hidden, *q_projection_buffer, q_projection_size);
  result.k_projection = cubulate::cuda::kquant_matvec_f32_device_into(
      *k_resident.buffer, k_ggml_type, k_role->dimensions, hidden, *k_workspace.buffer, kv_size);
  if (contract.attention_q_packed_gate) {
    copy_device_to_device_slice(*q_projection_buffer, 0, *q_workspace.buffer, 0, q_bytes,
                                "CUDA layer attention packed Q workspace copy");
    copy_device_to_device_slice(*q_projection_buffer, q_bytes, *q_gate_workspace->buffer, 0,
                                q_bytes, "CUDA layer attention packed Q gate workspace copy");
  } else if (q_projection_buffer != q_workspace.buffer.get()) {
    copy_device_to_device_slice(*q_projection_buffer, 0, *q_workspace.buffer, 0, q_bytes,
                                "CUDA layer attention Q workspace copy");
  }
  result.q =
      tensor_state(*q_role, q_ggml_type, *q_resident.buffer, result.q_projection.encoded_bytes);
  result.k =
      tensor_state(*k_role, k_ggml_type, *k_resident.buffer, result.k_projection.encoded_bytes);
  result.q_projection_workspace =
      workspace_state(q_projection_workspace != nullptr ? *q_projection_workspace : q_workspace);
  result.q_workspace = workspace_state(q_workspace);
  if (q_gate_workspace != nullptr) {
    result.q_gate_workspace = workspace_state(*q_gate_workspace);
  }
  result.k_workspace = workspace_state(k_workspace);
  result.workspace = std::move(workspace);
  return result;
}

CudaLayerAttentionQkvResult compute_cuda_layer_attention_qkv(
    const LoadedCudaModel& model, const CudaLayerAttentionOptions& options,
    const cubulate::cuda::DeviceBuffer& hidden) {
  auto qk = compute_cuda_layer_attention_qk(model, options, hidden);
  const auto* v_role = find_layer_role_or_throw(qk.plan, "attn_v.weight");
  validate_attention_projection_role(*v_role, "attn_v.weight", qk.contract.hidden_size,
                                     qk.contract.attention_kv_size, model, kContext);
  const auto v_ggml_type = kquant_type_from_name(v_role->type_name, "CUDA layer attention V");
  auto& v_workspace = find_layer_workspace_buffer_or_throw(qk.workspace, "attention_v");
  const auto kv_bytes = checked_multiply_u64(qk.contract.attention_kv_size, sizeof(float),
                                             "CUDA layer attention KV bytes");
  validate_workspace_buffer(v_workspace, "attention_v", qk.contract.attention_kv_size, kv_bytes,
                            model.options.device_index);
  const auto& v_resident = model.loaded_tensors.at(*v_role->loaded_tensor_index);
  const auto kv_size = to_size(qk.contract.attention_kv_size, "CUDA layer attention KV size");

  CudaLayerAttentionQkvResult result;
  result.device_index = qk.device_index;
  result.layer_index = qk.layer_index;
  result.hidden_size = qk.hidden_size;
  result.attention_q_projection_size = qk.attention_q_projection_size;
  result.attention_q_size = qk.attention_q_size;
  result.attention_q_packed_gate = qk.attention_q_packed_gate;
  result.attention_kv_size = qk.attention_kv_size;
  result.v_projection = cubulate::cuda::kquant_matvec_f32_device_into(
      *v_resident.buffer, v_ggml_type, v_role->dimensions, hidden, *v_workspace.buffer, kv_size);
  result.v =
      tensor_state(*v_role, v_ggml_type, *v_resident.buffer, result.v_projection.encoded_bytes);
  result.v_workspace = workspace_state(v_workspace);
  result.q = std::move(qk.q);
  result.k = std::move(qk.k);
  result.q_projection_workspace = std::move(qk.q_projection_workspace);
  result.q_workspace = std::move(qk.q_workspace);
  result.q_gate_workspace = std::move(qk.q_gate_workspace);
  result.k_workspace = std::move(qk.k_workspace);
  result.q_projection = qk.q_projection;
  result.k_projection = qk.k_projection;
  result.plan = std::move(qk.plan);
  result.contract = std::move(qk.contract);
  result.workspace = std::move(qk.workspace);
  return result;
}

CudaLayerAttentionScoresResult compute_cuda_layer_attention_scores(
    const LoadedCudaModel& model, const CudaLayerAttentionScoresOptions& options,
    const cubulate::cuda::DeviceBuffer& hidden) {
  if (options.head_size == 0 || options.q_head_count == 0 || options.kv_head_count == 0) {
    throw std::runtime_error("CUDA layer attention scores requires non-zero head geometry");
  }
  if (options.q_head_count < options.kv_head_count ||
      options.q_head_count % options.kv_head_count != 0) {
    throw std::runtime_error(
        "CUDA layer attention scores requires q_head_count to be a multiple of kv_head_count");
  }
  if (!std::isfinite(options.scale) || options.scale <= 0.0F) {
    throw std::runtime_error("CUDA layer attention scores requires a positive finite scale");
  }

  CudaLayerAttentionOptions qk_options;
  qk_options.layer_index = options.layer_index;
  auto qk = compute_cuda_layer_attention_qk(model, qk_options, hidden);
  const auto expected_q_size = checked_multiply_u64(options.q_head_count, options.head_size,
                                                    "CUDA layer attention scores Q head geometry");
  const auto expected_kv_size = checked_multiply_u64(
      options.kv_head_count, options.head_size, "CUDA layer attention scores KV head geometry");
  if (expected_q_size != qk.attention_q_size || expected_kv_size != qk.attention_kv_size) {
    throw std::runtime_error("CUDA layer attention scores head geometry does not match Q/K sizes");
  }

  auto& q_workspace = find_layer_workspace_buffer_or_throw(qk.workspace, "attention_q");
  auto& k_workspace = find_layer_workspace_buffer_or_throw(qk.workspace, "attention_k");
  if (q_workspace.buffer == nullptr || k_workspace.buffer == nullptr) {
    throw std::runtime_error("CUDA layer attention scores requires Q/K workspace buffers");
  }

  auto scores = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(options.q_head_count, sizeof(float),
                                   "CUDA layer attention scores bytes"),
              "CUDA layer attention scores bytes"),
      model.options.device_index);
  auto scores_step = cubulate::cuda::attention_scores_f32_device_into(
      *q_workspace.buffer, *k_workspace.buffer, *scores, options.head_size, options.q_head_count,
      options.kv_head_count, options.scale);

  CudaLayerAttentionScoresResult result;
  result.head_size = options.head_size;
  result.q_head_count = options.q_head_count;
  result.kv_head_count = options.kv_head_count;
  result.q_heads_per_kv_head = options.q_head_count / options.kv_head_count;
  result.scores_buffer = scores_state(*scores, options.q_head_count);
  result.scores_step = scores_step;
  result.scores = std::move(scores);
  result.qk = std::move(qk);
  return result;
}

CudaLayerAttentionKCacheScoresResult compute_cuda_layer_attention_kcache_scores(
    const LoadedCudaModel& model, const CudaLayerAttentionKCacheScoresOptions& options,
    const cubulate::cuda::DeviceBuffer& hidden, const cubulate::cuda::DeviceBuffer& key_cache,
    const cubulate::cuda::DeviceBuffer* key_scale_cache) {
  CudaLayerAttentionOptions qk_options;
  qk_options.layer_index = options.layer_index;
  return compute_cuda_layer_attention_kcache_scores_from_qk(
      model, options, compute_cuda_layer_attention_qk(model, qk_options, hidden), key_cache,
      key_scale_cache);
}

CudaLayerAttentionKCacheScoresResult compute_cuda_layer_attention_kcache_scores_from_qk(
    const LoadedCudaModel& model, const CudaLayerAttentionKCacheScoresOptions& options,
    CudaLayerAttentionQkResult qk, const cubulate::cuda::DeviceBuffer& key_cache,
    const cubulate::cuda::DeviceBuffer* key_scale_cache) {
  if (options.head_size == 0 || options.q_head_count == 0 || options.kv_head_count == 0 ||
      options.context_length == 0) {
    throw std::runtime_error("CUDA layer attention K-cache scores requires non-zero geometry");
  }
  if (options.bytes_per_element != sizeof(float) && options.bytes_per_element != 2 &&
      options.bytes_per_element != sizeof(std::int8_t)) {
    throw std::runtime_error(
        "CUDA layer attention K-cache scores currently supports only bytes_per_element=1, 2, or 4");
  }
  if (options.q_head_count < options.kv_head_count ||
      options.q_head_count % options.kv_head_count != 0) {
    throw std::runtime_error(
        "CUDA layer attention K-cache scores requires q_head_count to be a multiple of "
        "kv_head_count");
  }
  if (!std::isfinite(options.scale) || options.scale <= 0.0F) {
    throw std::runtime_error(
        "CUDA layer attention K-cache scores requires a positive finite scale");
  }
  if (key_cache.device_index() != model.options.device_index) {
    throw std::runtime_error(
        "CUDA layer attention K-cache scores key cache is on the wrong device");
  }
  if (qk.device_index != model.options.device_index) {
    throw std::runtime_error(
        "CUDA layer attention K-cache scores Q/K result is on the wrong device");
  }
  if (qk.layer_index != options.layer_index) {
    throw std::runtime_error("CUDA layer attention K-cache scores Q/K result layer mismatch");
  }
  const auto expected_q_size = checked_multiply_u64(options.q_head_count, options.head_size,
                                                    "CUDA layer attention K-cache Q head geometry");
  const auto expected_kv_size = checked_multiply_u64(
      options.kv_head_count, options.head_size, "CUDA layer attention K-cache KV head geometry");
  if (expected_q_size != qk.attention_q_size || expected_kv_size != qk.attention_kv_size) {
    throw std::runtime_error(
        "CUDA layer attention K-cache scores head geometry does not match Q/K sizes");
  }

  auto& q_workspace = find_layer_workspace_buffer_or_throw(qk.workspace, "attention_q");
  if (q_workspace.buffer == nullptr) {
    throw std::runtime_error("CUDA layer attention K-cache scores requires Q workspace buffer");
  }

  const auto score_count = checked_multiply_u64(options.q_head_count, options.context_length,
                                                "CUDA layer attention K-cache score count");
  auto scores = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(score_count, sizeof(float),
                                   "CUDA layer attention K-cache scores bytes"),
              "CUDA layer attention K-cache scores bytes"),
      model.options.device_index);
  cubulate::cuda::CudaAttentionKCacheScoresF32IntoResult scores_step;
  if (options.bytes_per_element == sizeof(std::int8_t)) {
    if (key_scale_cache == nullptr) {
      throw std::runtime_error("CUDA layer attention INT8 K-cache scores requires key scales");
    }
    if (options.int8_query_quant_workspace == nullptr ||
        options.int8_query_scale_workspace == nullptr) {
      throw std::runtime_error(
          "CUDA layer attention INT8 K-cache scores requires query quantization workspaces");
    }
    scores_step = cubulate::cuda::attention_kcache_scores_int8_device_into(
        *q_workspace.buffer, key_cache, *key_scale_cache, *options.int8_query_quant_workspace,
        *options.int8_query_scale_workspace, *scores, options.head_size, options.q_head_count,
        options.kv_head_count, options.context_length, options.scale);
  } else {
    scores_step = cubulate::cuda::attention_kcache_scores_f32_device_into(
        *q_workspace.buffer, key_cache, *scores, options.head_size, options.q_head_count,
        options.kv_head_count, options.context_length, options.scale, options.bytes_per_element);
  }

  CudaLayerAttentionKCacheScoresResult result;
  result.head_size = options.head_size;
  result.q_head_count = options.q_head_count;
  result.kv_head_count = options.kv_head_count;
  result.q_heads_per_kv_head = options.q_head_count / options.kv_head_count;
  result.context_length = options.context_length;
  result.scores_buffer = scores_state(*scores, score_count, "attention_kcache_scores");
  result.scores_step = scores_step;
  result.scores = std::move(scores);
  result.qk = std::move(qk);
  return result;
}

CudaLayerAttentionContextResult compute_cuda_layer_attention_context(
    const LoadedCudaModel& model, const CudaLayerAttentionKCacheScoresOptions& options,
    const cubulate::cuda::DeviceBuffer& hidden, const cubulate::cuda::DeviceBuffer& key_cache,
    const cubulate::cuda::DeviceBuffer& value_cache, const cubulate::cuda::DeviceBuffer* key_scale_cache,
    const cubulate::cuda::DeviceBuffer* value_scale_cache) {
  CudaLayerAttentionOptions qk_options;
  qk_options.layer_index = options.layer_index;
  return compute_cuda_layer_attention_context_from_qk(
      model, options, compute_cuda_layer_attention_qk(model, qk_options, hidden), key_cache,
      value_cache, key_scale_cache, value_scale_cache);
}

CudaLayerAttentionContextResult compute_cuda_layer_attention_context_from_qk(
    const LoadedCudaModel& model, const CudaLayerAttentionKCacheScoresOptions& options,
    CudaLayerAttentionQkResult qk, const cubulate::cuda::DeviceBuffer& key_cache,
    const cubulate::cuda::DeviceBuffer& value_cache, const cubulate::cuda::DeviceBuffer* key_scale_cache,
    const cubulate::cuda::DeviceBuffer* value_scale_cache) {
  if (value_cache.device_index() != model.options.device_index) {
    throw std::runtime_error("CUDA layer attention context value cache is on the wrong device");
  }

  auto scores = compute_cuda_layer_attention_kcache_scores_from_qk(model, options, std::move(qk),
                                                                   key_cache, key_scale_cache);
  if (scores.scores == nullptr) {
    throw std::runtime_error("CUDA layer attention context requires K-cache scores");
  }

  const auto score_count = checked_multiply_u64(options.q_head_count, options.context_length,
                                                "CUDA layer attention context score count");
  auto weights = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(score_count, sizeof(float),
                                   "CUDA layer attention context weight bytes"),
              "CUDA layer attention context weight bytes"),
      model.options.device_index);
  auto softmax_step = cubulate::cuda::softmax_rows_f32_device_into(
      *scores.scores, *weights, options.q_head_count, options.context_length);

  const auto context_count = checked_multiply_u64(options.q_head_count, options.head_size,
                                                  "CUDA layer attention context output count");
  auto context = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(context_count, sizeof(float),
                                   "CUDA layer attention context output bytes"),
              "CUDA layer attention context output bytes"),
      model.options.device_index);
  cubulate::cuda::CudaAttentionValuesF32IntoResult values_step;
  if (options.bytes_per_element == sizeof(std::int8_t)) {
    if (value_scale_cache == nullptr) {
      throw std::runtime_error("CUDA layer attention INT8 context requires value scales");
    }
    values_step = cubulate::cuda::attention_values_int8_device_into(
        *weights, value_cache, *value_scale_cache, *context, options.head_size,
        options.q_head_count, options.kv_head_count, options.context_length);
  } else {
    values_step = cubulate::cuda::attention_values_f32_device_into(
        *weights, value_cache, *context, options.head_size, options.q_head_count,
        options.kv_head_count, options.context_length, options.bytes_per_element);
  }

  CudaLayerAttentionContextResult result;
  result.head_size = options.head_size;
  result.q_head_count = options.q_head_count;
  result.kv_head_count = options.kv_head_count;
  result.q_heads_per_kv_head = options.q_head_count / options.kv_head_count;
  result.context_length = options.context_length;
  result.weights_buffer = f32_buffer_state(*weights, score_count, "attention_weights");
  result.softmax_step = softmax_step;
  result.context_buffer = f32_buffer_state(*context, context_count, "attention_context");
  result.values_step = values_step;
  if (scores.qk.attention_q_packed_gate) {
    auto& q_gate_workspace =
        find_layer_workspace_buffer_or_throw(scores.qk.workspace, "attention_q_gate");
    (void)cubulate::cuda::sigmoid_multiply_f32_device_into(*q_gate_workspace.buffer, *context, *context,
                                                       context_count);
  }
  result.context = std::move(context);
  result.weights = std::move(weights);
  result.scores = std::move(scores);
  return result;
}

CudaLayerAttentionOutputProjectionResult compute_cuda_layer_attention_output_projection(
    const LoadedCudaModel& model, const CudaLayerAttentionKCacheScoresOptions& options,
    const cubulate::cuda::DeviceBuffer& hidden, const cubulate::cuda::DeviceBuffer& key_cache,
    const cubulate::cuda::DeviceBuffer& value_cache, const cubulate::cuda::DeviceBuffer* key_scale_cache,
    const cubulate::cuda::DeviceBuffer* value_scale_cache) {
  CudaLayerAttentionOptions qk_options;
  qk_options.layer_index = options.layer_index;
  return compute_cuda_layer_attention_output_projection_from_qk(
      model, options, compute_cuda_layer_attention_qk(model, qk_options, hidden), key_cache,
      value_cache, key_scale_cache, value_scale_cache);
}

CudaLayerAttentionOutputProjectionResult compute_cuda_layer_attention_output_projection_from_qk(
    const LoadedCudaModel& model, const CudaLayerAttentionKCacheScoresOptions& options,
    CudaLayerAttentionQkResult qk, const cubulate::cuda::DeviceBuffer& key_cache,
    const cubulate::cuda::DeviceBuffer& value_cache, const cubulate::cuda::DeviceBuffer* key_scale_cache,
    const cubulate::cuda::DeviceBuffer* value_scale_cache) {
  auto context = compute_cuda_layer_attention_context_from_qk(
      model, options, std::move(qk), key_cache, value_cache, key_scale_cache, value_scale_cache);
  if (context.context == nullptr) {
    throw std::runtime_error("CUDA layer attention output projection requires context buffer");
  }

  const auto& contract = context.scores.qk.contract;
  const auto context_count = checked_multiply_u64(context.q_head_count, context.head_size,
                                                  "CUDA layer attention output context count");
  if (context_count != contract.attention_q_size ||
      context.values_step.output_count !=
          to_size(contract.attention_q_size, "CUDA layer attention output context size")) {
    throw std::runtime_error(
        "CUDA layer attention output projection context width does not match attention Q size");
  }

  const auto* output_role = find_layer_role_or_throw(context.scores.qk.plan, "attn_output.weight");
  validate_attention_projection_role(*output_role, "attn_output.weight", contract.attention_q_size,
                                     contract.hidden_size, model,
                                     "CUDA layer attention output projection");
  auto& output_workspace =
      find_layer_workspace_buffer_or_throw(context.scores.qk.workspace, "attention_output");
  const auto output_bytes = checked_multiply_u64(
      contract.hidden_size, sizeof(float), "CUDA layer attention output projection output bytes");
  validate_workspace_buffer(output_workspace, "attention_output", contract.hidden_size,
                            output_bytes, model.options.device_index);

  const auto& output_resident = model.loaded_tensors.at(*output_role->loaded_tensor_index);
  const auto hidden_size =
      to_size(contract.hidden_size, "CUDA layer attention output projection hidden size");

  CudaLayerAttentionOutputProjectionResult result;
  result.device_index = model.options.device_index;
  result.layer_index = options.layer_index;
  result.hidden_size = contract.hidden_size;
  result.attention_q_size = contract.attention_q_size;
  if (is_f32_type(output_role->type_name)) {
    result.output_source = "cuda_resident_f32";
    result.output_projection = cubulate::cuda::f32_matvec_f32_device_into(
        *output_resident.buffer, output_role->dimensions, *context.context, *output_workspace.buffer,
        hidden_size);
    result.output = tensor_state(*output_role, 0, *output_resident.buffer,
                                 result.output_projection.encoded_bytes);
  } else {
    result.output_source = "cuda_resident_kquant_f32";
    const auto output_ggml_type =
        kquant_type_from_name(output_role->type_name, "CUDA layer attention output projection");
    result.output_projection = cubulate::cuda::kquant_matvec_f32_device_into(
        *output_resident.buffer, output_ggml_type, output_role->dimensions, *context.context,
        *output_workspace.buffer, hidden_size);
    result.output = tensor_state(*output_role, output_ggml_type, *output_resident.buffer,
                                 result.output_projection.encoded_bytes);
  }
  result.output_workspace = workspace_state(output_workspace);
  result.context = std::move(context);
  return result;
}

CudaLayerAttentionOutputProjectionResult
compute_cuda_layer_attention_output_projection_int8_from_qk(
    const LoadedCudaModel& model, const CudaLayerAttentionKCacheScoresOptions& options,
    CudaLayerAttentionQkResult qk, const cubulate::cuda::DeviceBuffer& key_cache,
    const cubulate::cuda::DeviceBuffer& value_cache, const cubulate::cuda::DeviceBuffer* key_scale_cache,
    const cubulate::cuda::DeviceBuffer* value_scale_cache, CudaLayerBlockRunner* runner) {
  auto context = compute_cuda_layer_attention_context_from_qk(
      model, options, std::move(qk), key_cache, value_cache, key_scale_cache, value_scale_cache);
  if (context.context == nullptr) {
    throw std::runtime_error("CUDA layer attention INT8 output projection requires context buffer");
  }

  const auto& contract = context.scores.qk.contract;
  const auto context_count = checked_multiply_u64(context.q_head_count, context.head_size,
                                                  "CUDA layer attention INT8 output context count");
  if (context_count != contract.attention_q_size ||
      context.values_step.output_count !=
          to_size(contract.attention_q_size, "CUDA layer attention INT8 output context size")) {
    throw std::runtime_error(
        "CUDA layer attention INT8 output projection context width does not match attention Q "
        "size");
  }

  const auto* output_role = find_layer_role_or_throw(context.scores.qk.plan, "attn_output.weight");
  if (output_role->role != "attn_output.weight" || output_role->group != "attention" ||
      output_role->dimensions.size() != 2 ||
      output_role->dimensions[0] != contract.attention_q_size ||
      output_role->dimensions[1] != contract.hidden_size || !output_role->bound) {
    throw std::runtime_error(
        "CUDA layer attention INT8 output projection requires a bound attention output role");
  }
  auto& output_workspace =
      find_layer_workspace_buffer_or_throw(context.scores.qk.workspace, "attention_output");
  const auto output_bytes =
      checked_multiply_u64(contract.hidden_size, sizeof(float),
                           "CUDA layer attention INT8 output projection output bytes");
  validate_workspace_buffer(output_workspace, "attention_output", contract.hidden_size,
                            output_bytes, model.options.device_index);

  CudaInt8AttentionOutputOptions int8_options;
  int8_options.model_path =
      resolve_model_path_or_throw(model, "CUDA layer attention INT8 output projection");
  int8_options.device_index = model.options.device_index;
  int8_options.layer_index = options.layer_index;
  int8_options.attention_q_size = contract.attention_q_size;
  int8_options.output_tensor_name = output_role->name;
  int8_options.int8_repack_cache_path = model.options.int8_repack_cache_path;
  int8_options.int8_repack_cache_required = model.options.int8_repack_cache_required;
  int8_options.int8_weight_bits = model.options.int8_weight_bits;
  int8_options.w6_precision_policy = model.options.w6_precision_policy;
  std::unique_ptr<CudaInt8AttentionOutputExecutor> local_executor;
  CudaInt8AttentionOutputExecutor* executor = nullptr;
  if (runner != nullptr) {
    executor = &runner->int8_attention_output_executor(int8_options);
  } else {
    local_executor = std::make_unique<CudaInt8AttentionOutputExecutor>(int8_options);
    executor = local_executor.get();
  }
  const auto execution = executor->run(*context.context);
  if (execution.hidden_size != contract.hidden_size ||
      execution.attention_q_size != contract.attention_q_size) {
    throw std::runtime_error(
        "CUDA layer attention INT8 output projection runtime shape does not match layer shape "
        "contract");
  }

  copy_device_to_device_slice(
      executor->output_buffer(), 0, *output_workspace.buffer, 0,
      to_size(output_bytes, "CUDA layer attention INT8 output projection output bytes"),
      "CUDA layer attention INT8 output projection workspace copy");

  CudaLayerAttentionOutputProjectionResult result;
  result.device_index = model.options.device_index;
  result.layer_index = options.layer_index;
  result.hidden_size = contract.hidden_size;
  result.attention_q_size = contract.attention_q_size;
  result.output_source = execution.source;
  result.output_int8_runtime_ready = true;
  result.output_int8_repack_cache_path = execution.int8_repack_cache_path;
  result.output_int8_repack_cache_used = execution.int8_repack_cache_used;
  result.output_execution_format = execution.execution_format;
  result.output = tensor_state_from_int8_execution(*output_role, execution.output, model,
                                                   "CUDA layer attention INT8 output projection");
  result.output_workspace = workspace_state(output_workspace);
  result.output_projection = projection_state_from_int8_execution(
      execution.output, execution.output_projection, "CUDA layer attention INT8 output projection");
  result.context = std::move(context);
  return result;
}

}  // namespace cubulate::runtime
