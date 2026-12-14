#include "cubulate/runtime/cuda_int8_attention.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "cubulate/cuda/norm.hpp"
#include "cubulate/cuda/timing.hpp"
#include "cubulate/gguf/reader.hpp"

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

std::string default_layer_tensor_name(std::uint64_t layer_index, const char* suffix) {
  return "blk." + std::to_string(layer_index) + "." + suffix;
}

std::uint64_t checked_multiply_u64(std::uint64_t left, std::uint64_t right,
                                   const std::string& context) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::runtime_error(context + " overflow");
  }
  return left * right;
}

std::size_t checked_to_size(std::uint64_t value, const std::string& context) {
  if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error(context + " is too large for this platform");
  }
  return static_cast<std::size_t>(value);
}

std::size_t bytes_for_f32_count(std::uint64_t count, const std::string& context) {
  const auto bytes = checked_multiply_u64(count, sizeof(float), context);
  return checked_to_size(bytes, context);
}

CudaInt8AttentionQkvOptions normalized_options(CudaInt8AttentionQkvOptions options) {
  if (options.model_path.empty()) {
    throw std::runtime_error("CUDA INT8 attention executor requires a non-empty model path");
  }
  if (options.device_index < 0) {
    throw std::runtime_error("CUDA INT8 attention executor requires a non-negative device index");
  }
  if (!cuda_int8_weight_bits_supported(options.int8_weight_bits)) {
    throw std::runtime_error(
        "CUDA INT8 attention executor requires int8_weight_bits to be 4, 6, or 8");
  }
  if (options.int8_weight_bits == 6) {
    validate_cuda_w6_precision_policy(options.w6_precision_policy,
                                      "CUDA INT8 attention executor W6 policy");
  }
  if (options.q_tensor_name.empty()) {
    options.q_tensor_name = default_layer_tensor_name(options.layer_index, "attn_q.weight");
  }
  if (options.k_tensor_name.empty()) {
    options.k_tensor_name = default_layer_tensor_name(options.layer_index, "attn_k.weight");
  }
  if (options.v_tensor_name.empty()) {
    options.v_tensor_name = default_layer_tensor_name(options.layer_index, "attn_v.weight");
  }
  return options;
}

CudaInt8AttentionOutputOptions normalized_options(CudaInt8AttentionOutputOptions options) {
  if (options.model_path.empty()) {
    throw std::runtime_error("CUDA INT8 attention output executor requires a non-empty model path");
  }
  if (options.device_index < 0) {
    throw std::runtime_error(
        "CUDA INT8 attention output executor requires a non-negative device index");
  }
  if (!cuda_int8_weight_bits_supported(options.int8_weight_bits)) {
    throw std::runtime_error(
        "CUDA INT8 attention output executor requires int8_weight_bits to be 4, 6, or 8");
  }
  if (options.int8_weight_bits == 6) {
    validate_cuda_w6_precision_policy(options.w6_precision_policy,
                                      "CUDA INT8 attention output executor W6 policy");
  }
  if (options.output_tensor_name.empty()) {
    options.output_tensor_name =
        default_layer_tensor_name(options.layer_index, "attn_output.weight");
  }
  return options;
}

CudaInt8AttentionTensorState make_tensor_state(const CudaInt8RowwiseWeightDeviceState& source) {
  CudaInt8AttentionTensorState state;
  state.tensor_name = source.tensor_name;
  state.type_name = source.type_name;
  state.ggml_type = source.ggml_type;
  state.dimensions = source.dimensions;
  state.rows = source.rows;
  state.cols = source.cols;
  state.element_count = source.element_count;
  state.required_encoded_bytes = source.required_encoded_bytes;
  state.weight_value_bytes = source.weight_value_bytes;
  state.row_scale_bytes = source.row_scale_bytes;
  state.max_abs_weight = source.max_abs_weight;
  state.source = source.source;
  state.int8_repack_cache_path = source.int8_repack_cache_path;
  state.int8_repack_cache_used = source.int8_repack_cache_used;
  return state;
}

std::string combined_source(std::string_view first, std::string_view second,
                            std::string_view third) {
  if (first == second && second == third) {
    return std::string(first);
  }
  return "mixed_nxi8_cache_gguf_repacked_cuda";
}

std::string first_non_empty_path(std::string_view first, std::string_view second,
                                 std::string_view third) {
  if (!first.empty()) {
    return std::string(first);
  }
  if (!second.empty()) {
    return std::string(second);
  }
  return std::string(third);
}

CudaInt8AttentionBufferState make_buffer_state(const std::string& name,
                                               const std::string& element_type,
                                               std::uint64_t element_count,
                                               const cubulate::cuda::DeviceBuffer& buffer) {
  CudaInt8AttentionBufferState state;
  state.name = name;
  state.element_type = element_type;
  state.element_count = element_count;
  state.allocated_bytes = buffer.size_bytes();
  return state;
}

void validate_f32_vector_buffer(const cubulate::cuda::DeviceBuffer& buffer, int device_index,
                                std::uint64_t element_count, const std::string& context) {
  if (buffer.device_index() != device_index) {
    throw std::runtime_error(context + " buffer is on the wrong device");
  }
  const auto required_bytes = bytes_for_f32_count(element_count, context + " bytes");
  if (buffer.size_bytes() < required_bytes) {
    throw std::runtime_error(context + " buffer is too small");
  }
}

const cubulate::cuda::DeviceBuffer& require_buffer(
    const std::unique_ptr<cubulate::cuda::DeviceBuffer>& buffer, const std::string& context) {
  if (buffer == nullptr) {
    throw std::runtime_error(context + " buffer is not initialized");
  }
  return *buffer;
}

cubulate::cuda::DeviceBuffer& require_buffer(std::unique_ptr<cubulate::cuda::DeviceBuffer>& buffer,
                                         const std::string& context) {
  if (buffer == nullptr) {
    throw std::runtime_error(context + " buffer is not initialized");
  }
  return *buffer;
}

void assign_projection_from_dual(cubulate::cuda::CudaInt8RowwiseMatvecIntoResult& destination,
                                 const cubulate::cuda::CudaInt8RowwiseDualMatvecIntoResult& dual_result,
                                 std::size_t weight_value_bytes, std::size_t row_scale_bytes,
                                 std::size_t output_bytes, double kernel_elapsed_ms) {
  destination.device_index = dual_result.device_index;
  destination.rows = dual_result.rows;
  destination.cols = dual_result.cols;
  destination.element_count = dual_result.element_count;
  destination.output_count = dual_result.output_count;
  destination.weight_value_bytes = weight_value_bytes;
  destination.row_scale_bytes = row_scale_bytes;
  destination.input_bytes = dual_result.input_bytes;
  destination.output_bytes = output_bytes;
  destination.input_scale = dual_result.input_scale;
  destination.input_scale_device_resident = dual_result.input_scale_device_resident;
  destination.kernel_elapsed_ms = kernel_elapsed_ms;
}

void require_weight_state(const std::shared_ptr<const CudaInt8RowwiseWeightDeviceState>& state,
                          int device_index, const std::string& context) {
  if (state == nullptr) {
    throw std::runtime_error(context + " state is null");
  }
  if (state->weight_values == nullptr || state->row_scales == nullptr) {
    throw std::runtime_error(context + " device buffers are not initialized");
  }
  if (state->weight_values->device_index() != device_index ||
      state->row_scales->device_index() != device_index) {
    throw std::runtime_error(context + " device buffers are on the wrong device");
  }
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
    check_cuda(
        cudaMemcpyAsync(destination_ptr, source_ptr, bytes, cudaMemcpyDeviceToDevice,
                        cudaStreamPerThread),
        context.c_str());
  }
}

}  // namespace

CudaInt8AttentionQkvExecutor::CudaInt8AttentionQkvExecutor(
    const CudaInt8AttentionQkvOptions& options)
    : options_(normalized_options(options)) {
  cubulate::gguf::Reader reader;
  const auto info = reader.read(options_.model_path);

  CudaInt8RowwiseWeightLoadOptions q_options;
  q_options.model_path = options_.model_path;
  q_options.tensor_name = options_.q_tensor_name;
  q_options.int8_repack_cache_path = options_.int8_repack_cache_path;
  q_options.int8_repack_cache_required = options_.int8_repack_cache_required;
  q_options.int8_weight_bits = options_.int8_weight_bits;
  q_options.w6_precision_policy = options_.w6_precision_policy;
  q_options.device_index = options_.device_index;
  q_options.context = "CUDA INT8 attention Q";

  CudaInt8RowwiseWeightLoadOptions k_options = q_options;
  k_options.tensor_name = options_.k_tensor_name;
  k_options.context = "CUDA INT8 attention K";

  CudaInt8RowwiseWeightLoadOptions v_options = q_options;
  v_options.tensor_name = options_.v_tensor_name;
  v_options.context = "CUDA INT8 attention V";

  initialize_from_weights(std::make_shared<CudaInt8RowwiseWeightDeviceState>(
                              load_cuda_int8_rowwise_weight_device_state(info, q_options)),
                          std::make_shared<CudaInt8RowwiseWeightDeviceState>(
                              load_cuda_int8_rowwise_weight_device_state(info, k_options)),
                          std::make_shared<CudaInt8RowwiseWeightDeviceState>(
                              load_cuda_int8_rowwise_weight_device_state(info, v_options)));
}

CudaInt8AttentionQkvExecutor::CudaInt8AttentionQkvExecutor(
    const CudaInt8AttentionQkvOptions& options,
    std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> q_state,
    std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> k_state,
    std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> v_state)
    : options_(normalized_options(options)) {
  initialize_from_weights(std::move(q_state), std::move(k_state), std::move(v_state));
}

void CudaInt8AttentionQkvExecutor::initialize_from_weights(
    std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> q_state,
    std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> k_state,
    std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> v_state) {
  require_weight_state(q_state, options_.device_index, "CUDA INT8 attention Q");
  require_weight_state(k_state, options_.device_index, "CUDA INT8 attention K");
  require_weight_state(v_state, options_.device_index, "CUDA INT8 attention V");

  if (q_state->cols != k_state->cols || q_state->cols != v_state->cols) {
    throw std::runtime_error("CUDA INT8 attention Q/K/V hidden size mismatch");
  }
  if (k_state->rows != v_state->rows) {
    throw std::runtime_error("CUDA INT8 attention K/V projection size mismatch");
  }
  if (q_state->execution_format != k_state->execution_format ||
      q_state->execution_format != v_state->execution_format) {
    throw std::runtime_error("CUDA INT8 attention execution format mismatch");
  }

  q_state_ = std::move(q_state);
  k_state_ = std::move(k_state);
  v_state_ = std::move(v_state);

  hidden_size_ = q_state_->cols;
  attention_q_projection_size_ = q_state_->rows;
  q_projection_packed_gate_ = options_.q_projection_packed_gate;
  attention_q_size_ = options_.attention_q_effective_size;
  if (attention_q_size_ == 0) {
    if (q_projection_packed_gate_) {
      if (attention_q_projection_size_ % 2 != 0) {
        throw std::runtime_error("CUDA INT8 attention packed Q projection size must be even");
      }
      attention_q_size_ = attention_q_projection_size_ / 2;
    } else {
      attention_q_size_ = attention_q_projection_size_;
    }
  }
  if (q_projection_packed_gate_) {
    if (attention_q_projection_size_ !=
        checked_multiply_u64(attention_q_size_, 2, "CUDA INT8 attention packed Q rows")) {
      throw std::runtime_error(
          "CUDA INT8 attention packed Q projection width must equal 2 * effective Q width");
    }
  } else if (attention_q_projection_size_ != attention_q_size_) {
    throw std::runtime_error("CUDA INT8 attention Q projection width must match effective Q width");
  }

  attention_kv_size_ = k_state_->rows;
  source_ = combined_source(q_state_->source, k_state_->source, v_state_->source);
  int8_repack_cache_path_ =
      first_non_empty_path(q_state_->int8_repack_cache_path, k_state_->int8_repack_cache_path,
                           v_state_->int8_repack_cache_path);
  int8_repack_cache_used_ = q_state_->int8_repack_cache_used || k_state_->int8_repack_cache_used ||
                            v_state_->int8_repack_cache_used;
  execution_format_ = q_state_->execution_format;
  q_ = make_tensor_state(*q_state_);
  k_ = make_tensor_state(*k_state_);
  v_ = make_tensor_state(*v_state_);

  input_quant_buffer_ = std::make_unique<cubulate::cuda::DeviceBuffer>(
      checked_to_size(hidden_size_, "CUDA INT8 attention input quant bytes"),
      options_.device_index);
  input_quant_partials_buffer_ = std::make_unique<cubulate::cuda::DeviceBuffer>(
      cubulate::cuda::symmetric_int8_quantize_partial_count(hidden_size_) * sizeof(float),
      options_.device_index);
  input_quant_scale_buffer_ = std::make_unique<cubulate::cuda::DeviceBuffer>(
      sizeof(float) + sizeof(std::int32_t), options_.device_index);
  if (attention_q_projection_size_ != attention_q_size_) {
    q_projection_output_buffer_ = std::make_unique<cubulate::cuda::DeviceBuffer>(
        bytes_for_f32_count(attention_q_projection_size_,
                            "CUDA INT8 attention Q projection output bytes"),
        options_.device_index);
  }
  q_output_buffer_ = std::make_unique<cubulate::cuda::DeviceBuffer>(
      bytes_for_f32_count(attention_q_size_, "CUDA INT8 attention Q output bytes"),
      options_.device_index);
  if (q_projection_packed_gate_) {
    q_gate_output_buffer_ = std::make_unique<cubulate::cuda::DeviceBuffer>(
        bytes_for_f32_count(attention_q_size_, "CUDA INT8 attention Q gate output bytes"),
        options_.device_index);
  }
  k_output_buffer_ = std::make_unique<cubulate::cuda::DeviceBuffer>(
      bytes_for_f32_count(attention_kv_size_, "CUDA INT8 attention K output bytes"),
      options_.device_index);
  v_output_buffer_ = std::make_unique<cubulate::cuda::DeviceBuffer>(
      bytes_for_f32_count(attention_kv_size_, "CUDA INT8 attention V output bytes"),
      options_.device_index);
}

const CudaInt8AttentionQkvOptions& CudaInt8AttentionQkvExecutor::options() const noexcept {
  return options_;
}

int CudaInt8AttentionQkvExecutor::device_index() const noexcept { return options_.device_index; }

std::uint64_t CudaInt8AttentionQkvExecutor::hidden_size() const noexcept { return hidden_size_; }

std::uint64_t CudaInt8AttentionQkvExecutor::attention_q_projection_size() const noexcept {
  return attention_q_projection_size_;
}

std::uint64_t CudaInt8AttentionQkvExecutor::attention_q_size() const noexcept {
  return attention_q_size_;
}

bool CudaInt8AttentionQkvExecutor::q_projection_packed_gate() const noexcept {
  return q_projection_packed_gate_;
}

std::uint64_t CudaInt8AttentionQkvExecutor::attention_kv_size() const noexcept {
  return attention_kv_size_;
}

const std::string& CudaInt8AttentionQkvExecutor::source() const noexcept { return source_; }

const std::string& CudaInt8AttentionQkvExecutor::int8_repack_cache_path() const noexcept {
  return int8_repack_cache_path_;
}

bool CudaInt8AttentionQkvExecutor::int8_repack_cache_used() const noexcept {
  return int8_repack_cache_used_;
}

const std::string& CudaInt8AttentionQkvExecutor::execution_format() const noexcept {
  return execution_format_;
}

const CudaInt8AttentionTensorState& CudaInt8AttentionQkvExecutor::q() const noexcept { return q_; }

const CudaInt8AttentionTensorState& CudaInt8AttentionQkvExecutor::k() const noexcept { return k_; }

const CudaInt8AttentionTensorState& CudaInt8AttentionQkvExecutor::v() const noexcept { return v_; }

const CudaInt8RowwiseWeightDeviceState& CudaInt8AttentionQkvExecutor::q_weight_state() const {
  if (q_state_ == nullptr) throw std::runtime_error("CUDA INT8 attention Q weight is not initialized");
  return *q_state_;
}
const CudaInt8RowwiseWeightDeviceState& CudaInt8AttentionQkvExecutor::k_weight_state() const {
  if (k_state_ == nullptr) throw std::runtime_error("CUDA INT8 attention K weight is not initialized");
  return *k_state_;
}
const CudaInt8RowwiseWeightDeviceState& CudaInt8AttentionQkvExecutor::v_weight_state() const {
  if (v_state_ == nullptr) throw std::runtime_error("CUDA INT8 attention V weight is not initialized");
  return *v_state_;
}

const cubulate::cuda::DeviceBuffer& CudaInt8AttentionQkvExecutor::input_quant_buffer() const {
  return require_buffer(input_quant_buffer_, "CUDA INT8 attention input quant");
}

const cubulate::cuda::DeviceBuffer& CudaInt8AttentionQkvExecutor::q_projection_output_buffer() const {
  if (q_projection_output_buffer_ != nullptr) {
    return *q_projection_output_buffer_;
  }
  return q_output_buffer();
}

cubulate::cuda::DeviceBuffer& CudaInt8AttentionQkvExecutor::q_projection_output_buffer_mutable() {
  if (q_projection_output_buffer_ != nullptr) {
    return *q_projection_output_buffer_;
  }
  return q_output_buffer_mutable();
}

const cubulate::cuda::DeviceBuffer& CudaInt8AttentionQkvExecutor::q_output_buffer() const {
  return require_buffer(q_output_buffer_, "CUDA INT8 attention Q output");
}

cubulate::cuda::DeviceBuffer& CudaInt8AttentionQkvExecutor::q_output_buffer_mutable() {
  return require_buffer(q_output_buffer_, "CUDA INT8 attention Q output");
}

const cubulate::cuda::DeviceBuffer* CudaInt8AttentionQkvExecutor::q_gate_output_buffer()
    const noexcept {
  return q_gate_output_buffer_.get();
}

cubulate::cuda::DeviceBuffer* CudaInt8AttentionQkvExecutor::q_gate_output_buffer_mutable() noexcept {
  return q_gate_output_buffer_.get();
}

const cubulate::cuda::DeviceBuffer& CudaInt8AttentionQkvExecutor::k_output_buffer() const {
  return require_buffer(k_output_buffer_, "CUDA INT8 attention K output");
}

cubulate::cuda::DeviceBuffer& CudaInt8AttentionQkvExecutor::k_output_buffer_mutable() {
  return require_buffer(k_output_buffer_, "CUDA INT8 attention K output");
}

const cubulate::cuda::DeviceBuffer& CudaInt8AttentionQkvExecutor::v_output_buffer() const {
  return require_buffer(v_output_buffer_, "CUDA INT8 attention V output");
}

CudaInt8AttentionQkvExecutionResult CudaInt8AttentionQkvExecutor::make_execution_result() const {
  CudaInt8AttentionQkvExecutionResult result;
  result.device_index = options_.device_index;
  result.model_path = options_.model_path;
  result.layer_index = options_.layer_index;
  result.hidden_size = hidden_size_;
  result.attention_q_projection_size = attention_q_projection_size_;
  result.attention_q_size = attention_q_size_;
  result.q_projection_packed_gate = q_projection_packed_gate_;
  result.attention_kv_size = attention_kv_size_;
  result.source = source_;
  result.int8_repack_cache_path = int8_repack_cache_path_;
  result.int8_repack_cache_used = int8_repack_cache_used_;
  result.execution_format = execution_format_;
  result.q = q_;
  result.k = k_;
  result.v = v_;
  return result;
}

CudaInt8AttentionQkvExecutionResult CudaInt8AttentionQkvExecutor::run_quantized_input(
    CudaInt8AttentionQkvExecutionResult result, bool use_device_scales) {
  auto& q_projection_output =
      q_projection_output_buffer_ != nullptr ? *q_projection_output_buffer_ : *q_output_buffer_;
  result.q_projection =
      use_device_scales ? cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
                              *q_state_->weight_values, *q_state_->row_scales, q_.rows, q_.cols,
                              *input_quant_buffer_, *input_quant_scale_buffer_, q_projection_output,
                              checked_to_size(q_.rows, "CUDA INT8 attention Q rows"))
                        : cubulate::cuda::int8_rowwise_matvec_f32_device_into(
                              *q_state_->weight_values, *q_state_->row_scales, q_.rows, q_.cols,
                              *input_quant_buffer_, result.input_quant.scale, q_projection_output,
                              checked_to_size(q_.rows, "CUDA INT8 attention Q rows"));

  const auto q_bytes =
      bytes_for_f32_count(attention_q_size_, "CUDA INT8 attention Q output copy bytes");
  if (q_projection_packed_gate_) {
    auto* q_gate_output = q_gate_output_buffer_.get();
    if (q_gate_output == nullptr) {
      throw std::runtime_error("CUDA INT8 attention packed Q gate buffer is not initialized");
    }
    copy_device_to_device_slice(q_projection_output, 0, *q_output_buffer_, 0, q_bytes,
                                "CUDA INT8 attention Q workspace copy");
    copy_device_to_device_slice(q_projection_output, q_bytes, *q_gate_output, 0, q_bytes,
                                "CUDA INT8 attention Q gate workspace copy");
  } else if (q_projection_output_buffer_ != nullptr) {
    copy_device_to_device_slice(q_projection_output, 0, *q_output_buffer_, 0, q_bytes,
                                "CUDA INT8 attention Q projection copy");
  }

  if (k_.rows == v_.rows && k_.cols == v_.cols) {
    const auto kv_projection =
        use_device_scales
            ? cubulate::cuda::int8_rowwise_dual_matvec_f32_device_scale_into(
                  *k_state_->weight_values, *k_state_->row_scales, *v_state_->weight_values,
                  *v_state_->row_scales, k_.rows, k_.cols, *input_quant_buffer_,
                  *input_quant_scale_buffer_, *k_output_buffer_, *v_output_buffer_,
                  checked_to_size(k_.rows, "CUDA INT8 attention K rows"))
            : cubulate::cuda::int8_rowwise_dual_matvec_f32_device_into(
                  *k_state_->weight_values, *k_state_->row_scales, *v_state_->weight_values,
                  *v_state_->row_scales, k_.rows, k_.cols, *input_quant_buffer_,
                  result.input_quant.scale, *k_output_buffer_, *v_output_buffer_,
                  checked_to_size(k_.rows, "CUDA INT8 attention K rows"));
    const auto shared_kernel_elapsed_ms = kv_projection.kernel_elapsed_ms * 0.5;
    assign_projection_from_dual(result.k_projection, kv_projection,
                                kv_projection.first_weight_value_bytes,
                                kv_projection.first_row_scale_bytes,
                                kv_projection.first_output_bytes, shared_kernel_elapsed_ms);
    assign_projection_from_dual(result.v_projection, kv_projection,
                                kv_projection.second_weight_value_bytes,
                                kv_projection.second_row_scale_bytes,
                                kv_projection.second_output_bytes, shared_kernel_elapsed_ms);
  } else {
    result.k_projection =
        use_device_scales ? cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
                                *k_state_->weight_values, *k_state_->row_scales, k_.rows, k_.cols,
                                *input_quant_buffer_, *input_quant_scale_buffer_, *k_output_buffer_,
                                checked_to_size(k_.rows, "CUDA INT8 attention K rows"))
                          : cubulate::cuda::int8_rowwise_matvec_f32_device_into(
                                *k_state_->weight_values, *k_state_->row_scales, k_.rows, k_.cols,
                                *input_quant_buffer_, result.input_quant.scale, *k_output_buffer_,
                                checked_to_size(k_.rows, "CUDA INT8 attention K rows"));
    result.v_projection =
        use_device_scales ? cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
                                *v_state_->weight_values, *v_state_->row_scales, v_.rows, v_.cols,
                                *input_quant_buffer_, *input_quant_scale_buffer_, *v_output_buffer_,
                                checked_to_size(v_.rows, "CUDA INT8 attention V rows"))
                          : cubulate::cuda::int8_rowwise_matvec_f32_device_into(
                                *v_state_->weight_values, *v_state_->row_scales, v_.rows, v_.cols,
                                *input_quant_buffer_, result.input_quant.scale, *v_output_buffer_,
                                checked_to_size(v_.rows, "CUDA INT8 attention V rows"));
  }
  result.input_quant_buffer =
      make_buffer_state("input_quant", "INT8", hidden_size_, *input_quant_buffer_);
  result.q_projection_buffer = make_buffer_state(
      q_projection_output_buffer_ != nullptr ? "attention_q_projection" : "attention_q", "F32",
      attention_q_projection_size_, q_projection_output);
  result.q_output_buffer =
      make_buffer_state("attention_q", "F32", attention_q_size_, *q_output_buffer_);
  if (q_gate_output_buffer_ != nullptr) {
    result.q_gate_output_buffer =
        make_buffer_state("attention_q_gate", "F32", attention_q_size_, *q_gate_output_buffer_);
  }
  result.k_output_buffer =
      make_buffer_state("attention_k", "F32", attention_kv_size_, *k_output_buffer_);
  result.v_output_buffer =
      make_buffer_state("attention_v", "F32", attention_kv_size_, *v_output_buffer_);
  return result;
}

void CudaInt8AttentionQkvExecutor::run_quantized_input_device_scale_fast() {
  auto& q_projection_output =
      q_projection_output_buffer_ != nullptr ? *q_projection_output_buffer_ : *q_output_buffer_;
  const auto can_fuse_qkv =
      q_.cols == k_.cols && q_.cols == v_.cols && k_.rows == v_.rows && q_.rows >= k_.rows;
  if (can_fuse_qkv) {
    (void)cubulate::cuda::int8_rowwise_qkv_matvec_f32_device_scale_into(
        *q_state_->weight_values, *q_state_->row_scales, q_.rows, *k_state_->weight_values,
        *k_state_->row_scales, *v_state_->weight_values, *v_state_->row_scales, k_.rows, q_.cols,
        *input_quant_buffer_, *input_quant_scale_buffer_, q_projection_output, *k_output_buffer_,
        *v_output_buffer_);
  } else {
    (void)cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
        *q_state_->weight_values, *q_state_->row_scales, q_.rows, q_.cols, *input_quant_buffer_,
        *input_quant_scale_buffer_, q_projection_output,
        checked_to_size(q_.rows, "CUDA INT8 attention Q rows"));
  }

  const auto q_bytes =
      bytes_for_f32_count(attention_q_size_, "CUDA INT8 attention Q output copy bytes");
  if (q_projection_packed_gate_) {
    auto* q_gate_output = q_gate_output_buffer_.get();
    if (q_gate_output == nullptr) {
      throw std::runtime_error("CUDA INT8 attention packed Q gate buffer is not initialized");
    }
    copy_device_to_device_slice(q_projection_output, 0, *q_output_buffer_, 0, q_bytes,
                                "CUDA INT8 attention Q workspace copy");
    copy_device_to_device_slice(q_projection_output, q_bytes, *q_gate_output, 0, q_bytes,
                                "CUDA INT8 attention Q gate workspace copy");
  } else if (q_projection_output_buffer_ != nullptr) {
    copy_device_to_device_slice(q_projection_output, 0, *q_output_buffer_, 0, q_bytes,
                                "CUDA INT8 attention Q projection copy");
  }

  if (!can_fuse_qkv) {
    if (k_.rows == v_.rows && k_.cols == v_.cols) {
      (void)cubulate::cuda::int8_rowwise_dual_matvec_f32_device_scale_into(
          *k_state_->weight_values, *k_state_->row_scales, *v_state_->weight_values,
          *v_state_->row_scales, k_.rows, k_.cols, *input_quant_buffer_, *input_quant_scale_buffer_,
          *k_output_buffer_, *v_output_buffer_,
          checked_to_size(k_.rows, "CUDA INT8 attention K rows"));
    } else {
      (void)cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
          *k_state_->weight_values, *k_state_->row_scales, k_.rows, k_.cols, *input_quant_buffer_,
          *input_quant_scale_buffer_, *k_output_buffer_,
          checked_to_size(k_.rows, "CUDA INT8 attention K rows"));
      (void)cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
          *v_state_->weight_values, *v_state_->row_scales, v_.rows, v_.cols, *input_quant_buffer_,
          *input_quant_scale_buffer_, *v_output_buffer_,
          checked_to_size(v_.rows, "CUDA INT8 attention V rows"));
    }
  }
}

CudaInt8AttentionQkvExecutionResult CudaInt8AttentionQkvExecutor::run(
    const cubulate::cuda::DeviceBuffer& input) {
  validate_f32_vector_buffer(input, options_.device_index, hidden_size_,
                             "CUDA INT8 attention input");

  const auto use_device_scales = !cubulate::cuda::kernel_timing_enabled();
  auto result = make_execution_result();
  result.input_quant = use_device_scales
                           ? cubulate::cuda::quantize_f32_to_int8_symmetric_device_scale_into(
                                 input, *input_quant_buffer_, *input_quant_partials_buffer_,
                                 *input_quant_scale_buffer_, hidden_size_)
                           : cubulate::cuda::quantize_f32_to_int8_symmetric_device_into(
                                 input, *input_quant_buffer_, hidden_size_);
  return run_quantized_input(std::move(result), use_device_scales);
}

CudaInt8AttentionQkvExecutionResult CudaInt8AttentionQkvExecutor::run_fused_rmsnorm_quantized(
    const cubulate::cuda::DeviceBuffer& input, const cubulate::cuda::DeviceBuffer& norm_weight,
    float epsilon) {
  if (cubulate::cuda::kernel_timing_enabled()) {
    throw std::runtime_error(
        "CUDA fused RMSNorm INT8 attention input requires kernel timing to be disabled");
  }
  validate_f32_vector_buffer(input, options_.device_index, hidden_size_,
                             "CUDA INT8 attention input");

  const auto fused = cubulate::cuda::rms_norm_f32_quantize_int8_symmetric_device_scale_into(
      input, norm_weight, *input_quant_buffer_, *input_quant_scale_buffer_, hidden_size_, epsilon);
  auto result = make_execution_result();
  result.input_rmsnorm_int8_fused = true;
  result.input_quant.device_index = fused.device_index;
  result.input_quant.element_count = fused.width;
  result.input_quant.input_bytes = fused.input_bytes;
  result.input_quant.output_bytes = fused.output_bytes;
  result.input_quant.scale = fused.scale;
  result.input_quant.max_abs = fused.max_abs;
  result.input_quant.scale_device_resident = fused.scale_device_resident;
  result.input_quant.reduction_elapsed_ms = fused.reduction_elapsed_ms;
  result.input_quant.kernel_elapsed_ms = fused.kernel_elapsed_ms;
  return run_quantized_input(std::move(result), true);
}

void CudaInt8AttentionQkvExecutor::run_fused_rmsnorm_quantized_fast(
    const cubulate::cuda::DeviceBuffer& input, const cubulate::cuda::DeviceBuffer& norm_weight,
    float epsilon) {
  if (cubulate::cuda::kernel_timing_enabled()) {
    throw std::runtime_error(
        "CUDA fused RMSNorm INT8 attention fast input requires kernel timing to be disabled");
  }
  validate_f32_vector_buffer(input, options_.device_index, hidden_size_,
                             "CUDA INT8 attention input");
  (void)cubulate::cuda::rms_norm_f32_quantize_int8_symmetric_device_scale_into(
      input, norm_weight, *input_quant_buffer_, *input_quant_scale_buffer_, hidden_size_, epsilon);
  run_quantized_input_device_scale_fast();
}

CudaInt8AttentionQkvExecutionResult compute_cuda_int8_attention_qkv(
    const CudaInt8AttentionQkvOptions& options, const cubulate::cuda::DeviceBuffer& input) {
  CudaInt8AttentionQkvExecutor executor(options);
  return executor.run(input);
}

CudaInt8AttentionOutputExecutor::CudaInt8AttentionOutputExecutor(
    const CudaInt8AttentionOutputOptions& options)
    : options_(normalized_options(options)) {
  cubulate::gguf::Reader reader;
  const auto info = reader.read(options_.model_path);

  CudaInt8RowwiseWeightLoadOptions output_options;
  output_options.model_path = options_.model_path;
  output_options.tensor_name = options_.output_tensor_name;
  output_options.int8_repack_cache_path = options_.int8_repack_cache_path;
  output_options.int8_repack_cache_required = options_.int8_repack_cache_required;
  output_options.int8_weight_bits = options_.int8_weight_bits;
  output_options.w6_precision_policy = options_.w6_precision_policy;
  output_options.device_index = options_.device_index;
  output_options.context = "CUDA INT8 attention output";

  initialize_from_weight(std::make_shared<CudaInt8RowwiseWeightDeviceState>(
      load_cuda_int8_rowwise_weight_device_state(info, output_options)));
}

CudaInt8AttentionOutputExecutor::CudaInt8AttentionOutputExecutor(
    const CudaInt8AttentionOutputOptions& options,
    std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> output_state)
    : options_(normalized_options(options)) {
  initialize_from_weight(std::move(output_state));
}

void CudaInt8AttentionOutputExecutor::initialize_from_weight(
    std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> output_state) {
  require_weight_state(output_state, options_.device_index, "CUDA INT8 attention output");

  output_state_ = std::move(output_state);
  attention_q_size_ =
      options_.attention_q_size != 0 ? options_.attention_q_size : output_state_->cols;
  if (output_state_->cols != attention_q_size_) {
    throw std::runtime_error("CUDA INT8 attention output projection input width mismatch");
  }

  hidden_size_ = output_state_->rows;
  source_ = output_state_->source;
  int8_repack_cache_path_ = output_state_->int8_repack_cache_path;
  int8_repack_cache_used_ = output_state_->int8_repack_cache_used;
  execution_format_ = output_state_->execution_format;
  output_ = make_tensor_state(*output_state_);

  input_quant_buffer_ = std::make_unique<cubulate::cuda::DeviceBuffer>(
      checked_to_size(attention_q_size_, "CUDA INT8 attention output input quant bytes"),
      options_.device_index);
  input_quant_partials_buffer_ = std::make_unique<cubulate::cuda::DeviceBuffer>(
      cubulate::cuda::symmetric_int8_quantize_partial_count(attention_q_size_) * sizeof(float),
      options_.device_index);
  input_quant_scale_buffer_ = std::make_unique<cubulate::cuda::DeviceBuffer>(
      sizeof(float) + sizeof(std::int32_t), options_.device_index);
  output_buffer_ = std::make_unique<cubulate::cuda::DeviceBuffer>(
      bytes_for_f32_count(hidden_size_, "CUDA INT8 attention output projection bytes"),
      options_.device_index);
}

const CudaInt8AttentionOutputOptions& CudaInt8AttentionOutputExecutor::options() const noexcept {
  return options_;
}

int CudaInt8AttentionOutputExecutor::device_index() const noexcept { return options_.device_index; }

std::uint64_t CudaInt8AttentionOutputExecutor::hidden_size() const noexcept { return hidden_size_; }

std::uint64_t CudaInt8AttentionOutputExecutor::attention_q_size() const noexcept {
  return attention_q_size_;
}

const std::string& CudaInt8AttentionOutputExecutor::source() const noexcept { return source_; }

const std::string& CudaInt8AttentionOutputExecutor::int8_repack_cache_path() const noexcept {
  return int8_repack_cache_path_;
}

bool CudaInt8AttentionOutputExecutor::int8_repack_cache_used() const noexcept {
  return int8_repack_cache_used_;
}

const std::string& CudaInt8AttentionOutputExecutor::execution_format() const noexcept {
  return execution_format_;
}

const CudaInt8AttentionTensorState& CudaInt8AttentionOutputExecutor::output() const noexcept {
  return output_;
}

const CudaInt8RowwiseWeightDeviceState&
CudaInt8AttentionOutputExecutor::output_weight_state() const {
  if (output_state_ == nullptr) {
    throw std::runtime_error("CUDA INT8 attention output weight state is not initialized");
  }
  return *output_state_;
}

const cubulate::cuda::DeviceBuffer& CudaInt8AttentionOutputExecutor::input_quant_buffer() const {
  return require_buffer(input_quant_buffer_, "CUDA INT8 attention output input quant");
}

const cubulate::cuda::DeviceBuffer& CudaInt8AttentionOutputExecutor::output_buffer() const {
  return require_buffer(output_buffer_, "CUDA INT8 attention output buffer");
}

CudaInt8AttentionOutputExecutionResult CudaInt8AttentionOutputExecutor::make_execution_result()
    const {
  CudaInt8AttentionOutputExecutionResult result;
  result.device_index = options_.device_index;
  result.model_path = options_.model_path;
  result.layer_index = options_.layer_index;
  result.hidden_size = hidden_size_;
  result.attention_q_size = attention_q_size_;
  result.source = source_;
  result.int8_repack_cache_path = int8_repack_cache_path_;
  result.int8_repack_cache_used = int8_repack_cache_used_;
  result.execution_format = execution_format_;
  result.output = output_;
  return result;
}

CudaInt8AttentionOutputExecutionResult CudaInt8AttentionOutputExecutor::run_quantized_input(
    CudaInt8AttentionOutputExecutionResult result, bool use_device_scales) {
  result.output_projection =
      use_device_scales
          ? cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
                *output_state_->weight_values, *output_state_->row_scales, output_.rows,
                output_.cols, *input_quant_buffer_, *input_quant_scale_buffer_, *output_buffer_,
                checked_to_size(output_.rows, "CUDA INT8 attention output rows"))
          : cubulate::cuda::int8_rowwise_matvec_f32_device_into(
                *output_state_->weight_values, *output_state_->row_scales, output_.rows,
                output_.cols, *input_quant_buffer_, result.input_quant.scale, *output_buffer_,
                checked_to_size(output_.rows, "CUDA INT8 attention output rows"));
  result.input_quant_buffer =
      make_buffer_state("input_quant", "INT8", attention_q_size_, *input_quant_buffer_);
  result.output_buffer =
      make_buffer_state("attention_output", "F32", hidden_size_, *output_buffer_);
  return result;
}

void CudaInt8AttentionOutputExecutor::run_quantized_input_device_scale_fast() {
  (void)cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
      *output_state_->weight_values, *output_state_->row_scales, output_.rows, output_.cols,
      *input_quant_buffer_, *input_quant_scale_buffer_, *output_buffer_,
      checked_to_size(output_.rows, "CUDA INT8 attention output rows"));
}

CudaInt8AttentionOutputExecutionResult CudaInt8AttentionOutputExecutor::run(
    const cubulate::cuda::DeviceBuffer& input) {
  validate_f32_vector_buffer(input, options_.device_index, attention_q_size_,
                             "CUDA INT8 attention output input");

  const auto use_device_scales = !cubulate::cuda::kernel_timing_enabled();
  auto result = make_execution_result();
  result.input_quant = use_device_scales
                           ? cubulate::cuda::quantize_f32_to_int8_symmetric_device_scale_into(
                                 input, *input_quant_buffer_, *input_quant_partials_buffer_,
                                 *input_quant_scale_buffer_, attention_q_size_)
                           : cubulate::cuda::quantize_f32_to_int8_symmetric_device_into(
                                 input, *input_quant_buffer_, attention_q_size_);
  return run_quantized_input(std::move(result), use_device_scales);
}

CudaInt8AttentionOutputExecutionResult CudaInt8AttentionOutputExecutor::run_fused_rmsnorm_quantized(
    const cubulate::cuda::DeviceBuffer& input, const cubulate::cuda::DeviceBuffer& norm_weight,
    float epsilon) {
  if (cubulate::cuda::kernel_timing_enabled()) {
    throw std::runtime_error(
        "CUDA fused RMSNorm INT8 attention output requires kernel timing to be disabled");
  }
  validate_f32_vector_buffer(input, options_.device_index, attention_q_size_,
                             "CUDA INT8 attention output input");
  validate_f32_vector_buffer(norm_weight, options_.device_index, attention_q_size_,
                             "CUDA INT8 attention output norm weight");

  const auto fused = cubulate::cuda::rms_norm_f32_quantize_int8_symmetric_device_scale_into(
      input, norm_weight, *input_quant_buffer_, *input_quant_scale_buffer_, attention_q_size_,
      epsilon);
  auto result = make_execution_result();
  result.input_rmsnorm_int8_fused = true;
  result.input_quant.device_index = fused.device_index;
  result.input_quant.element_count = fused.width;
  result.input_quant.input_bytes = fused.input_bytes;
  result.input_quant.output_bytes = fused.output_bytes;
  result.input_quant.scale = fused.scale;
  result.input_quant.max_abs = fused.max_abs;
  result.input_quant.scale_device_resident = fused.scale_device_resident;
  result.input_quant.reduction_elapsed_ms = fused.reduction_elapsed_ms;
  result.input_quant.kernel_elapsed_ms = fused.kernel_elapsed_ms;
  return run_quantized_input(std::move(result), true);
}

void CudaInt8AttentionOutputExecutor::run_fast(const cubulate::cuda::DeviceBuffer& input) {
  if (cubulate::cuda::kernel_timing_enabled()) {
    throw std::runtime_error(
        "CUDA INT8 attention output fast run requires kernel timing to be disabled");
  }
  validate_f32_vector_buffer(input, options_.device_index, attention_q_size_,
                             "CUDA INT8 attention output input");
  (void)cubulate::cuda::quantize_f32_to_int8_symmetric_device_scale_into(
      input, *input_quant_buffer_, *input_quant_partials_buffer_, *input_quant_scale_buffer_,
      attention_q_size_);
  run_quantized_input_device_scale_fast();
}

void CudaInt8AttentionOutputExecutor::run_fused_rmsnorm_quantized_fast(
    const cubulate::cuda::DeviceBuffer& input, const cubulate::cuda::DeviceBuffer& norm_weight,
    float epsilon) {
  if (cubulate::cuda::kernel_timing_enabled()) {
    throw std::runtime_error(
        "CUDA fused RMSNorm INT8 attention output fast run requires kernel timing to be disabled");
  }
  validate_f32_vector_buffer(input, options_.device_index, attention_q_size_,
                             "CUDA INT8 attention output input");
  validate_f32_vector_buffer(norm_weight, options_.device_index, attention_q_size_,
                             "CUDA INT8 attention output norm weight");
  (void)cubulate::cuda::rms_norm_f32_quantize_int8_symmetric_device_scale_into(
      input, norm_weight, *input_quant_buffer_, *input_quant_scale_buffer_, attention_q_size_,
      epsilon);
  run_quantized_input_device_scale_fast();
}

CudaInt8AttentionOutputExecutionResult compute_cuda_int8_attention_output_projection(
    const CudaInt8AttentionOutputOptions& options, const cubulate::cuda::DeviceBuffer& input) {
  CudaInt8AttentionOutputExecutor executor(options);
  return executor.run(input);
}

}  // namespace cubulate::runtime
