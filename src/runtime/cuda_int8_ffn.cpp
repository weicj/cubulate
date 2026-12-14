#include "cubulate/runtime/cuda_int8_ffn.hpp"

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

CudaInt8FfnOptions normalized_options(CudaInt8FfnOptions options) {
  if (options.model_path.empty()) {
    throw std::runtime_error("CUDA INT8 FFN executor requires a non-empty model path");
  }
  if (options.device_index < 0) {
    throw std::runtime_error("CUDA INT8 FFN executor requires a non-negative device index");
  }
  if (!cuda_int8_weight_bits_supported(options.int8_weight_bits)) {
    throw std::runtime_error("CUDA INT8 FFN executor requires int8_weight_bits to be 4, 6, or 8");
  }
  if (options.int8_weight_bits == 6) {
    validate_cuda_w6_precision_policy(options.w6_precision_policy,
                                      "CUDA INT8 FFN executor W6 policy");
  }
  if (options.gate_tensor_name.empty()) {
    options.gate_tensor_name = default_layer_tensor_name(options.layer_index, "ffn_gate.weight");
  }
  if (options.up_tensor_name.empty()) {
    options.up_tensor_name = default_layer_tensor_name(options.layer_index, "ffn_up.weight");
  }
  if (options.down_tensor_name.empty()) {
    options.down_tensor_name = default_layer_tensor_name(options.layer_index, "ffn_down.weight");
  }
  return options;
}

CudaInt8FfnTensorState make_tensor_state(const CudaInt8RowwiseWeightDeviceState& source) {
  CudaInt8FfnTensorState state;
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
  state.requested_weight_bits = source.requested_weight_bits;
  state.effective_weight_bits = source.effective_weight_bits;
  state.quantization_profile = source.quantization_profile;
  state.execution_format = source.execution_format;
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

CudaInt8FfnBufferState make_buffer_state(const std::string& name, const std::string& element_type,
                                         std::uint64_t element_count,
                                         const cubulate::cuda::DeviceBuffer& buffer) {
  CudaInt8FfnBufferState state;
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
                          const std::string& context) {
  if (state == nullptr) {
    throw std::runtime_error(context + " state is null");
  }
  if (state->weight_values == nullptr || state->row_scales == nullptr) {
    throw std::runtime_error(context + " device buffers are not initialized");
  }
}

}  // namespace

CudaInt8FfnExecutor::CudaInt8FfnExecutor(const CudaInt8FfnOptions& options)
    : options_(normalized_options(options)) {
  cubulate::gguf::Reader reader;
  const auto info = reader.read(options_.model_path);

  CudaInt8RowwiseWeightLoadOptions gate_options;
  gate_options.model_path = options_.model_path;
  gate_options.tensor_name = options_.gate_tensor_name;
  gate_options.int8_repack_cache_path = options_.int8_repack_cache_path;
  gate_options.int8_repack_cache_required = options_.int8_repack_cache_required;
  gate_options.int8_weight_bits = options_.int8_weight_bits;
  gate_options.w6_precision_policy = options_.w6_precision_policy;
  gate_options.device_index = options_.device_index;
  gate_options.context = "CUDA INT8 FFN gate";

  CudaInt8RowwiseWeightLoadOptions up_options = gate_options;
  up_options.tensor_name = options_.up_tensor_name;
  up_options.context = "CUDA INT8 FFN up";

  CudaInt8RowwiseWeightLoadOptions down_options = gate_options;
  down_options.tensor_name = options_.down_tensor_name;
  down_options.context = "CUDA INT8 FFN down";

  initialize_from_weights(std::make_shared<CudaInt8RowwiseWeightDeviceState>(
                              load_cuda_int8_rowwise_weight_device_state(info, gate_options)),
                          std::make_shared<CudaInt8RowwiseWeightDeviceState>(
                              load_cuda_int8_rowwise_weight_device_state(info, up_options)),
                          std::make_shared<CudaInt8RowwiseWeightDeviceState>(
                              load_cuda_int8_rowwise_weight_device_state(info, down_options)));
}

CudaInt8FfnExecutor::CudaInt8FfnExecutor(
    const CudaInt8FfnOptions& options,
    std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> gate_state,
    std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> up_state,
    std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> down_state)
    : options_(normalized_options(options)) {
  initialize_from_weights(std::move(gate_state), std::move(up_state), std::move(down_state));
}

void CudaInt8FfnExecutor::initialize_from_weights(
    std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> gate_state,
    std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> up_state,
    std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> down_state) {
  require_weight_state(gate_state, "CUDA INT8 FFN gate");
  require_weight_state(up_state, "CUDA INT8 FFN up");
  require_weight_state(down_state, "CUDA INT8 FFN down");

  if (gate_state->cols != up_state->cols || gate_state->rows != up_state->rows) {
    throw std::runtime_error("CUDA INT8 FFN gate/up tensor shape mismatch");
  }
  if (down_state->cols != gate_state->rows || down_state->rows != gate_state->cols) {
    throw std::runtime_error("CUDA INT8 FFN down tensor shape mismatch");
  }
  if (gate_state->execution_format != up_state->execution_format) {
    throw std::runtime_error(
        "CUDA INT8 FFN gate/up execution formats must match for dual projection");
  }

  gate_state_ = std::move(gate_state);
  up_state_ = std::move(up_state);
  down_state_ = std::move(down_state);

  hidden_size_ = gate_state_->cols;
  ffn_intermediate_size_ = gate_state_->rows;
  source_ = combined_source(gate_state_->source, up_state_->source, down_state_->source);
  int8_repack_cache_path_ =
      first_non_empty_path(gate_state_->int8_repack_cache_path, up_state_->int8_repack_cache_path,
                           down_state_->int8_repack_cache_path);
  int8_repack_cache_used_ = gate_state_->int8_repack_cache_used ||
                            up_state_->int8_repack_cache_used ||
                            down_state_->int8_repack_cache_used;
  execution_format_ = gate_state_->execution_format == down_state_->execution_format
                          ? gate_state_->execution_format
                          : "MixedW4W8A8RowwiseSymmetric";
  gate_ = make_tensor_state(*gate_state_);
  up_ = make_tensor_state(*up_state_);
  down_ = make_tensor_state(*down_state_);

  input_quant_buffer_ = std::make_unique<cubulate::cuda::DeviceBuffer>(
      checked_to_size(hidden_size_, "CUDA INT8 FFN input quant bytes"), options_.device_index);
  input_quant_partials_buffer_ = std::make_unique<cubulate::cuda::DeviceBuffer>(
      cubulate::cuda::symmetric_int8_quantize_partial_count(hidden_size_) * sizeof(float),
      options_.device_index);
  input_quant_scale_buffer_ = std::make_unique<cubulate::cuda::DeviceBuffer>(
      sizeof(float) + sizeof(std::int32_t), options_.device_index);
  const auto intermediate_bytes =
      bytes_for_f32_count(ffn_intermediate_size_, "CUDA INT8 FFN intermediate bytes");
  gate_output_buffer_ =
      std::make_unique<cubulate::cuda::DeviceBuffer>(intermediate_bytes, options_.device_index);
  up_output_buffer_ =
      std::make_unique<cubulate::cuda::DeviceBuffer>(intermediate_bytes, options_.device_index);
  fused_output_buffer_ =
      std::make_unique<cubulate::cuda::DeviceBuffer>(intermediate_bytes, options_.device_index);
  fused_quant_buffer_ = std::make_unique<cubulate::cuda::DeviceBuffer>(
      checked_to_size(ffn_intermediate_size_, "CUDA INT8 FFN fused quant bytes"),
      options_.device_index);
  fused_quant_partials_buffer_ = std::make_unique<cubulate::cuda::DeviceBuffer>(
      // The projection-fused candidate emits one partial per warp-per-row
      // block, which is larger than the ordinary 256-element quantizer
      // partial count for the production 9,216-wide FFN.
      bytes_for_f32_count(ffn_intermediate_size_, "CUDA INT8 FFN fused partial bytes"),
      options_.device_index);
  fused_quant_max_abs_buffer_ = std::make_unique<cubulate::cuda::DeviceBuffer>(
      sizeof(float), options_.device_index);
  fused_quant_scale_buffer_ = std::make_unique<cubulate::cuda::DeviceBuffer>(
      sizeof(float) + sizeof(std::int32_t), options_.device_index);
}

const CudaInt8FfnOptions& CudaInt8FfnExecutor::options() const noexcept { return options_; }

int CudaInt8FfnExecutor::device_index() const noexcept { return options_.device_index; }

std::uint64_t CudaInt8FfnExecutor::hidden_size() const noexcept { return hidden_size_; }

std::uint64_t CudaInt8FfnExecutor::ffn_intermediate_size() const noexcept {
  return ffn_intermediate_size_;
}

const std::string& CudaInt8FfnExecutor::source() const noexcept { return source_; }

const std::string& CudaInt8FfnExecutor::int8_repack_cache_path() const noexcept {
  return int8_repack_cache_path_;
}

bool CudaInt8FfnExecutor::int8_repack_cache_used() const noexcept {
  return int8_repack_cache_used_;
}

const std::string& CudaInt8FfnExecutor::execution_format() const noexcept {
  return execution_format_;
}

const CudaInt8FfnTensorState& CudaInt8FfnExecutor::gate() const noexcept { return gate_; }

const CudaInt8FfnTensorState& CudaInt8FfnExecutor::up() const noexcept { return up_; }

const CudaInt8FfnTensorState& CudaInt8FfnExecutor::down() const noexcept { return down_; }

const CudaInt8RowwiseWeightDeviceState& CudaInt8FfnExecutor::gate_weight_state() const {
  if (gate_state_ == nullptr) throw std::runtime_error("CUDA INT8 FFN gate weight is not initialized");
  return *gate_state_;
}

const CudaInt8RowwiseWeightDeviceState& CudaInt8FfnExecutor::up_weight_state() const {
  if (up_state_ == nullptr) throw std::runtime_error("CUDA INT8 FFN up weight is not initialized");
  return *up_state_;
}

bool CudaInt8FfnExecutor::supports_fused_output_residual_add_fast() const noexcept {
  return down_.effective_weight_bits == 8;
}

bool CudaInt8FfnExecutor::supports_fused_gate_up_silu_fast() const noexcept {
  return gate_.effective_weight_bits == 8 && up_.effective_weight_bits == 8 &&
         gate_.rows == up_.rows && gate_.cols == up_.cols && gate_.rows >= 1024 &&
         gate_.cols >= 256 && (gate_.cols & 3U) == 0U;
}

bool CudaInt8FfnExecutor::gate_up_silu_fusion_used() const noexcept {
  return gate_up_silu_fusion_used_;
}

const cubulate::cuda::DeviceBuffer& CudaInt8FfnExecutor::input_quant_buffer() const {
  return require_buffer(input_quant_buffer_, "CUDA INT8 FFN input quant");
}

const cubulate::cuda::DeviceBuffer& CudaInt8FfnExecutor::gate_output_buffer() const {
  return require_buffer(gate_output_buffer_, "CUDA INT8 FFN gate output");
}

const cubulate::cuda::DeviceBuffer& CudaInt8FfnExecutor::up_output_buffer() const {
  return require_buffer(up_output_buffer_, "CUDA INT8 FFN up output");
}

const cubulate::cuda::DeviceBuffer& CudaInt8FfnExecutor::fused_output_buffer() const {
  return require_buffer(fused_output_buffer_, "CUDA INT8 FFN fused output");
}

const cubulate::cuda::DeviceBuffer& CudaInt8FfnExecutor::fused_quant_buffer() const {
  return require_buffer(fused_quant_buffer_, "CUDA INT8 FFN fused quant");
}

CudaInt8FfnExecutionResult CudaInt8FfnExecutor::make_execution_result() const {
  CudaInt8FfnExecutionResult result;
  result.device_index = options_.device_index;
  result.model_path = options_.model_path;
  result.layer_index = options_.layer_index;
  result.hidden_size = hidden_size_;
  result.ffn_intermediate_size = ffn_intermediate_size_;
  result.source = source_;
  result.int8_repack_cache_path = int8_repack_cache_path_;
  result.int8_repack_cache_used = int8_repack_cache_used_;
  result.requested_weight_bits = gate_.requested_weight_bits;
  result.quantization_profile = gate_.quantization_profile;
  result.execution_format = execution_format_;
  result.gate = gate_;
  result.up = up_;
  result.down = down_;
  return result;
}

CudaInt8FfnExecutionResult CudaInt8FfnExecutor::run_quantized_input(
    CudaInt8FfnExecutionResult result, bool use_device_scales, cubulate::cuda::DeviceBuffer& output) {
  if (gate_.rows == up_.rows && gate_.cols == up_.cols) {
    const auto dual_projection =
        use_device_scales
            ? cubulate::cuda::int8_rowwise_dual_matvec_f32_device_scale_into(
                  *gate_state_->weight_values, *gate_state_->row_scales, *up_state_->weight_values,
                  *up_state_->row_scales, gate_.rows, gate_.cols, *input_quant_buffer_,
                  *input_quant_scale_buffer_, *gate_output_buffer_, *up_output_buffer_,
                  checked_to_size(gate_.rows, "CUDA INT8 FFN gate rows"))
            : cubulate::cuda::int8_rowwise_dual_matvec_f32_device_into(
                  *gate_state_->weight_values, *gate_state_->row_scales, *up_state_->weight_values,
                  *up_state_->row_scales, gate_.rows, gate_.cols, *input_quant_buffer_,
                  result.input_quant.scale, *gate_output_buffer_, *up_output_buffer_,
                  checked_to_size(gate_.rows, "CUDA INT8 FFN gate rows"));
    const auto shared_kernel_elapsed_ms = dual_projection.kernel_elapsed_ms * 0.5;
    assign_projection_from_dual(result.gate_projection, dual_projection,
                                dual_projection.first_weight_value_bytes,
                                dual_projection.first_row_scale_bytes,
                                dual_projection.first_output_bytes, shared_kernel_elapsed_ms);
    assign_projection_from_dual(result.up_projection, dual_projection,
                                dual_projection.second_weight_value_bytes,
                                dual_projection.second_row_scale_bytes,
                                dual_projection.second_output_bytes, shared_kernel_elapsed_ms);
  } else {
    result.gate_projection =
        use_device_scales
            ? cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
                  *gate_state_->weight_values, *gate_state_->row_scales, gate_.rows, gate_.cols,
                  *input_quant_buffer_, *input_quant_scale_buffer_, *gate_output_buffer_,
                  checked_to_size(gate_.rows, "CUDA INT8 FFN gate rows"))
            : cubulate::cuda::int8_rowwise_matvec_f32_device_into(
                  *gate_state_->weight_values, *gate_state_->row_scales, gate_.rows, gate_.cols,
                  *input_quant_buffer_, result.input_quant.scale, *gate_output_buffer_,
                  checked_to_size(gate_.rows, "CUDA INT8 FFN gate rows"));
    result.up_projection =
        use_device_scales
            ? cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
                  *up_state_->weight_values, *up_state_->row_scales, up_.rows, up_.cols,
                  *input_quant_buffer_, *input_quant_scale_buffer_, *up_output_buffer_,
                  checked_to_size(up_.rows, "CUDA INT8 FFN up rows"))
            : cubulate::cuda::int8_rowwise_matvec_f32_device_into(
                  *up_state_->weight_values, *up_state_->row_scales, up_.rows, up_.cols,
                  *input_quant_buffer_, result.input_quant.scale, *up_output_buffer_,
                  checked_to_size(up_.rows, "CUDA INT8 FFN up rows"));
  }
  result.fuse = cubulate::cuda::silu_gate_f32_device_into(
      *gate_output_buffer_, *up_output_buffer_, *fused_output_buffer_, ffn_intermediate_size_);
  result.fused_quant =
      use_device_scales
          ? cubulate::cuda::quantize_f32_to_int8_symmetric_device_scale_into(
                *fused_output_buffer_, *fused_quant_buffer_, *fused_quant_partials_buffer_,
                *fused_quant_scale_buffer_, ffn_intermediate_size_)
          : cubulate::cuda::quantize_f32_to_int8_symmetric_device_into(
                *fused_output_buffer_, *fused_quant_buffer_, ffn_intermediate_size_);
  result.down_projection =
      use_device_scales ? cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
                              *down_state_->weight_values, *down_state_->row_scales, down_.rows,
                              down_.cols, *fused_quant_buffer_, *fused_quant_scale_buffer_, output,
                              checked_to_size(down_.rows, "CUDA INT8 FFN down rows"))
                        : cubulate::cuda::int8_rowwise_matvec_f32_device_into(
                              *down_state_->weight_values, *down_state_->row_scales, down_.rows,
                              down_.cols, *fused_quant_buffer_, result.fused_quant.scale, output,
                              checked_to_size(down_.rows, "CUDA INT8 FFN down rows"));
  result.input_quant_buffer =
      make_buffer_state("input_quant", "INT8", hidden_size_, *input_quant_buffer_);
  result.gate_output_buffer =
      make_buffer_state("ffn_gate", "F32", ffn_intermediate_size_, *gate_output_buffer_);
  result.up_output_buffer =
      make_buffer_state("ffn_up", "F32", ffn_intermediate_size_, *up_output_buffer_);
  result.fused_output_buffer =
      make_buffer_state("ffn_fused", "F32", ffn_intermediate_size_, *fused_output_buffer_);
  result.fused_quant_buffer =
      make_buffer_state("ffn_fused_quant", "INT8", ffn_intermediate_size_, *fused_quant_buffer_);
  result.output_buffer_bytes = output.size_bytes();
  return result;
}

void CudaInt8FfnExecutor::run_quantized_input_device_scale_fast(
    cubulate::cuda::DeviceBuffer& output, const cubulate::cuda::DeviceBuffer* residual_addend,
    bool fuse_gate_up_silu) {
  gate_up_silu_fusion_used_ = false;
  if (fuse_gate_up_silu && supports_fused_gate_up_silu_fast()) {
    gate_up_silu_fusion_used_ = true;
    const auto fused_projection =
        cubulate::cuda::int8_rowwise_dual_matvec_silu_f32_device_scale_max_abs_into(
            *gate_state_->weight_values, *gate_state_->row_scales, *up_state_->weight_values,
            *up_state_->row_scales, gate_.rows, gate_.cols, *input_quant_buffer_,
            *input_quant_scale_buffer_, *fused_output_buffer_, *fused_quant_max_abs_buffer_,
            checked_to_size(gate_.rows, "CUDA INT8 FFN fused gate/up rows"));
    (void)fused_projection;
    (void)cubulate::cuda::quantize_f32_to_int8_symmetric_device_scale_from_max_abs_into(
        *fused_output_buffer_, *fused_quant_buffer_, *fused_quant_max_abs_buffer_,
        *fused_quant_scale_buffer_, ffn_intermediate_size_);
    const auto down_rows = checked_to_size(down_.rows, "CUDA INT8 FFN down rows");
    if (residual_addend == nullptr) {
      (void)cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
          *down_state_->weight_values, *down_state_->row_scales, down_.rows, down_.cols,
          *fused_quant_buffer_, *fused_quant_scale_buffer_, output, down_rows);
    } else {
      if (!supports_fused_output_residual_add_fast()) {
        throw std::runtime_error("CUDA INT8 FFN fused output residual add requires W8 down weights");
      }
      (void)cubulate::cuda::int8_rowwise_matvec_f32_device_scale_add_into(
          *down_state_->weight_values, *down_state_->row_scales, down_.rows, down_.cols,
          *fused_quant_buffer_, *fused_quant_scale_buffer_, *residual_addend, output, down_rows);
    }
    return;
  }

  if (gate_.rows == up_.rows && gate_.cols == up_.cols) {
    (void)cubulate::cuda::int8_rowwise_dual_matvec_f32_device_scale_into(
        *gate_state_->weight_values, *gate_state_->row_scales, *up_state_->weight_values,
        *up_state_->row_scales, gate_.rows, gate_.cols, *input_quant_buffer_,
        *input_quant_scale_buffer_, *gate_output_buffer_, *up_output_buffer_,
        checked_to_size(gate_.rows, "CUDA INT8 FFN gate rows"));
  } else {
    (void)cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
        *gate_state_->weight_values, *gate_state_->row_scales, gate_.rows, gate_.cols,
        *input_quant_buffer_, *input_quant_scale_buffer_, *gate_output_buffer_,
        checked_to_size(gate_.rows, "CUDA INT8 FFN gate rows"));
    (void)cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
        *up_state_->weight_values, *up_state_->row_scales, up_.rows, up_.cols, *input_quant_buffer_,
        *input_quant_scale_buffer_, *up_output_buffer_,
        checked_to_size(up_.rows, "CUDA INT8 FFN up rows"));
  }
  (void)cubulate::cuda::silu_gate_quantize_f32_to_int8_symmetric_device_scale_into(
      *gate_output_buffer_, *up_output_buffer_, *fused_quant_buffer_, *fused_quant_partials_buffer_,
      *fused_quant_scale_buffer_, ffn_intermediate_size_);
  const auto down_rows = checked_to_size(down_.rows, "CUDA INT8 FFN down rows");
  if (residual_addend == nullptr) {
    (void)cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
        *down_state_->weight_values, *down_state_->row_scales, down_.rows, down_.cols,
        *fused_quant_buffer_, *fused_quant_scale_buffer_, output, down_rows);
  } else {
    if (!supports_fused_output_residual_add_fast()) {
      throw std::runtime_error("CUDA INT8 FFN fused output residual add requires W8 down weights");
    }
    (void)cubulate::cuda::int8_rowwise_matvec_f32_device_scale_add_into(
        *down_state_->weight_values, *down_state_->row_scales, down_.rows, down_.cols,
        *fused_quant_buffer_, *fused_quant_scale_buffer_, *residual_addend, output, down_rows);
  }
}

CudaInt8FfnExecutionResult CudaInt8FfnExecutor::run(const cubulate::cuda::DeviceBuffer& input,
                                                    cubulate::cuda::DeviceBuffer& output) {
  validate_f32_vector_buffer(input, options_.device_index, hidden_size_, "CUDA INT8 FFN input");
  validate_f32_vector_buffer(output, options_.device_index, hidden_size_, "CUDA INT8 FFN output");

  const auto use_device_scales = !cubulate::cuda::kernel_timing_enabled();
  auto result = make_execution_result();
  result.input_quant = use_device_scales
                           ? cubulate::cuda::quantize_f32_to_int8_symmetric_device_scale_into(
                                 input, *input_quant_buffer_, *input_quant_partials_buffer_,
                                 *input_quant_scale_buffer_, hidden_size_)
                           : cubulate::cuda::quantize_f32_to_int8_symmetric_device_into(
                                 input, *input_quant_buffer_, hidden_size_);
  return run_quantized_input(std::move(result), use_device_scales, output);
}

CudaInt8FfnExecutionResult CudaInt8FfnExecutor::run_fused_rmsnorm_quantized(
    const cubulate::cuda::DeviceBuffer& input, const cubulate::cuda::DeviceBuffer& norm_weight,
    float epsilon, cubulate::cuda::DeviceBuffer& output) {
  if (cubulate::cuda::kernel_timing_enabled()) {
    throw std::runtime_error(
        "CUDA fused RMSNorm INT8 FFN input requires kernel timing to be disabled");
  }
  validate_f32_vector_buffer(input, options_.device_index, hidden_size_, "CUDA INT8 FFN input");
  validate_f32_vector_buffer(output, options_.device_index, hidden_size_, "CUDA INT8 FFN output");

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
  return run_quantized_input(std::move(result), true, output);
}

void CudaInt8FfnExecutor::run_fused_rmsnorm_quantized_fast(
    const cubulate::cuda::DeviceBuffer& input, const cubulate::cuda::DeviceBuffer& norm_weight,
    float epsilon, cubulate::cuda::DeviceBuffer& output, bool fuse_gate_up_silu) {
  if (cubulate::cuda::kernel_timing_enabled()) {
    throw std::runtime_error(
        "CUDA fused RMSNorm INT8 FFN fast input requires kernel timing to be disabled");
  }
  validate_f32_vector_buffer(input, options_.device_index, hidden_size_, "CUDA INT8 FFN input");
  validate_f32_vector_buffer(output, options_.device_index, hidden_size_, "CUDA INT8 FFN output");
  (void)cubulate::cuda::rms_norm_f32_quantize_int8_symmetric_device_scale_into(
      input, norm_weight, *input_quant_buffer_, *input_quant_scale_buffer_, hidden_size_, epsilon);
  run_quantized_input_device_scale_fast(output, nullptr, fuse_gate_up_silu);
}

void CudaInt8FfnExecutor::run_fused_rmsnorm_quantized_batched_fast(
    const cubulate::cuda::DeviceBuffer& input, const cubulate::cuda::DeviceBuffer& norm_weight,
    float epsilon, std::uint64_t batch, cubulate::cuda::DeviceBuffer& output) {
  CudaInt8FfnBatchedWorkspace workspace;
  run_fused_rmsnorm_quantized_batched_fast(input, norm_weight, epsilon, batch, output,
                                           workspace);
}

void CudaInt8FfnExecutor::run_fused_rmsnorm_quantized_batched_fast(
    const cubulate::cuda::DeviceBuffer& input, const cubulate::cuda::DeviceBuffer& norm_weight,
    float epsilon, std::uint64_t batch, cubulate::cuda::DeviceBuffer& output,
    CudaInt8FfnBatchedWorkspace& workspace,
    const cubulate::cuda::DeviceBuffer* packed_gate_up_weight_values,
    const cubulate::cuda::DeviceBuffer* packed_gate_up_row_scales,
    const cubulate::cuda::DeviceBuffer* fused_residual,
    const cubulate::cuda::DeviceBuffer* fused_update,
    cubulate::cuda::DeviceBuffer* fused_residual_output,
    const cubulate::cuda::DeviceBuffer* final_residual_addend,
    const cubulate::cuda::DeviceBuffer* prequantized_input,
    const cubulate::cuda::DeviceBuffer* prequantized_input_scales) {
  if (cubulate::cuda::kernel_timing_enabled()) {
    throw std::runtime_error(
        "CUDA batched INT8 FFN requires kernel timing to be disabled");
  }
  if (batch == 0 || hidden_size_ == 0 || ffn_intermediate_size_ == 0) {
    throw std::runtime_error("CUDA batched INT8 FFN dimensions must be positive");
  }
  if (gate_.effective_weight_bits != 8 || up_.effective_weight_bits != 8 ||
      down_.effective_weight_bits != 8) {
    throw std::runtime_error("CUDA batched INT8 FFN currently requires W8 weights");
  }
  const auto hidden_elements =
      checked_multiply_u64(batch, hidden_size_, "CUDA batched FFN hidden");
  const auto hidden_f32_bytes = bytes_for_f32_count(hidden_elements, "CUDA batched FFN hidden bytes");
  if (input.device_index() != options_.device_index || norm_weight.device_index() != options_.device_index ||
      output.device_index() != options_.device_index || input.size_bytes() < hidden_f32_bytes ||
      norm_weight.size_bytes() < bytes_for_f32_count(hidden_size_, "CUDA batched FFN norm weight") ||
      output.size_bytes() < hidden_f32_bytes) {
    throw std::runtime_error("CUDA batched INT8 FFN workspace is invalid");
  }
  if ((packed_gate_up_weight_values == nullptr) != (packed_gate_up_row_scales == nullptr)) {
    throw std::runtime_error("CUDA batched INT8 FFN packed gate/up buffers must be paired");
  }
  if ((prequantized_input == nullptr) != (prequantized_input_scales == nullptr)) {
    throw std::runtime_error("CUDA batched INT8 FFN prequantized input buffers must be paired");
  }
  const bool use_fused_residual = fused_residual != nullptr || fused_update != nullptr ||
                                  fused_residual_output != nullptr;
  if (use_fused_residual &&
      (fused_residual == nullptr || fused_update == nullptr || fused_residual_output == nullptr)) {
    throw std::runtime_error("CUDA batched INT8 FFN fused residual buffers must be paired");
  }
  if (use_fused_residual) {
    const auto validate = [&](const cubulate::cuda::DeviceBuffer& buffer, const char* context) {
      if (buffer.device_index() != options_.device_index || buffer.size_bytes() < hidden_f32_bytes)
        throw std::runtime_error(std::string(context) + " workspace is invalid");
    };
    validate(*fused_residual, "CUDA batched INT8 FFN fused residual");
    validate(*fused_update, "CUDA batched INT8 FFN fused update");
    validate(*fused_residual_output, "CUDA batched INT8 FFN fused residual output");
  }
  if (final_residual_addend != nullptr &&
      (final_residual_addend->device_index() != options_.device_index ||
       final_residual_addend->size_bytes() < hidden_f32_bytes)) {
    throw std::runtime_error("CUDA batched INT8 FFN final residual addend workspace is invalid");
  }
  if (prequantized_input != nullptr &&
      (prequantized_input->device_index() != options_.device_index ||
       prequantized_input_scales->device_index() != options_.device_index ||
       prequantized_input->size_bytes() < checked_to_size(hidden_elements,
                                                          "CUDA batched FFN prequantized input") ||
       prequantized_input_scales->size_bytes() < bytes_for_f32_count(
           batch, "CUDA batched FFN prequantized scales"))) {
    throw std::runtime_error("CUDA batched INT8 FFN prequantized input workspace is invalid");
  }
  const auto packed_gate_up_rows = packed_gate_up_weight_values == nullptr ? 0U : gate_.rows + up_.rows;
  const auto required_gemm_elements = checked_multiply_u64(
      batch, std::max(ffn_intermediate_size_, packed_gate_up_rows),
      "CUDA batched FFN required GEMM accumulator");
  const auto needs_workspace =
      workspace.device_index != options_.device_index || workspace.batch_capacity < batch ||
      workspace.hidden_size_capacity < hidden_size_ ||
      workspace.intermediate_size_capacity < ffn_intermediate_size_ ||
      workspace.input_quant == nullptr || workspace.input_scales == nullptr ||
      workspace.gate_output == nullptr || workspace.up_output == nullptr ||
      workspace.fused_quant == nullptr || workspace.fused_scales == nullptr ||
      workspace.gemm_accumulator == nullptr ||
      workspace.gemm_accumulator->size_bytes() <
          bytes_for_f32_count(required_gemm_elements, "CUDA batched FFN required GEMM bytes");
  if (needs_workspace) {
    const auto workspace_batch = std::max(batch, workspace.batch_capacity);
    const auto workspace_hidden = std::max(hidden_size_, workspace.hidden_size_capacity);
    const auto workspace_intermediate =
        std::max(ffn_intermediate_size_, workspace.intermediate_size_capacity);
    const auto workspace_hidden_elements = checked_multiply_u64(
        workspace_batch, workspace_hidden, "CUDA batched FFN workspace hidden");
    const auto workspace_intermediate_elements = checked_multiply_u64(
        workspace_batch, workspace_intermediate, "CUDA batched FFN workspace intermediate");
    const auto workspace_gemm_rows = std::max(
        std::max(workspace_hidden, workspace_intermediate), packed_gate_up_rows);
    const auto workspace_gemm_elements = checked_multiply_u64(
        workspace_batch, workspace_gemm_rows, "CUDA batched FFN workspace GEMM accumulator");
    workspace.device_index = options_.device_index;
    workspace.batch_capacity = workspace_batch;
    workspace.hidden_size_capacity = workspace_hidden;
    workspace.intermediate_size_capacity = workspace_intermediate;
    workspace.input_quant = std::make_unique<cubulate::cuda::DeviceBuffer>(
        checked_to_size(workspace_hidden_elements, "CUDA batched FFN workspace input quant"),
        options_.device_index);
    workspace.input_scales = std::make_unique<cubulate::cuda::DeviceBuffer>(
        bytes_for_f32_count(workspace_batch, "CUDA batched FFN workspace input scales"),
        options_.device_index);
    workspace.gate_output = std::make_unique<cubulate::cuda::DeviceBuffer>(
        bytes_for_f32_count(workspace_intermediate_elements,
                            "CUDA batched FFN workspace gate output"),
        options_.device_index);
    workspace.up_output = std::make_unique<cubulate::cuda::DeviceBuffer>(
        bytes_for_f32_count(workspace_intermediate_elements,
                            "CUDA batched FFN workspace up output"),
        options_.device_index);
    workspace.fused_quant = std::make_unique<cubulate::cuda::DeviceBuffer>(
        checked_to_size(workspace_intermediate_elements,
                        "CUDA batched FFN workspace fused quant"),
        options_.device_index);
    workspace.fused_scales = std::make_unique<cubulate::cuda::DeviceBuffer>(
        bytes_for_f32_count(workspace_batch, "CUDA batched FFN workspace fused scales"),
        options_.device_index);
    workspace.gemm_accumulator = std::make_unique<cubulate::cuda::DeviceBuffer>(
        bytes_for_f32_count(workspace_gemm_elements,
                            "CUDA batched FFN workspace GEMM accumulator"),
        options_.device_index);
  }
  const auto* input_quant = prequantized_input != nullptr ? prequantized_input
                                                           : workspace.input_quant.get();
  const auto* input_scales = prequantized_input_scales != nullptr
                                 ? prequantized_input_scales
                                 : workspace.input_scales.get();
  if (prequantized_input == nullptr && use_fused_residual) {
    (void)cubulate::cuda::add_rms_norm_f32_quantize_int8_symmetric_batched_device_scale_into(
        *fused_residual, *fused_update, norm_weight, *fused_residual_output,
        *workspace.input_quant, *workspace.input_scales, batch, hidden_size_, epsilon);
  } else if (prequantized_input == nullptr) {
    (void)cubulate::cuda::rms_norm_f32_quantize_int8_symmetric_batched_device_scale_into(
        input, norm_weight, *workspace.input_quant, *workspace.input_scales, batch, hidden_size_, epsilon);
  }
  if (packed_gate_up_weight_values != nullptr) {
    // Keep gate/up in the INT32 accumulator until the fused activation pass.
    // This avoids writing and rereading two batch-sized F32 projections.
    (void)cubulate::cuda::int8_rowwise_batched_matmul_f32_device_scale_scatter2_silu_quantize_into(
        *packed_gate_up_weight_values, *packed_gate_up_row_scales, gate_.rows + up_.rows,
        gate_.cols, *input_quant, *input_scales, batch, gate_.rows, up_.rows,
        *workspace.fused_quant, *workspace.fused_scales, *workspace.gemm_accumulator);
  } else {
    (void)cubulate::cuda::int8_rowwise_batched_matmul_f32_device_scale_into(
        *gate_state_->weight_values, *gate_state_->row_scales, gate_.rows, gate_.cols,
        *input_quant, *input_scales, batch, *workspace.gate_output,
        workspace.gemm_accumulator.get());
    (void)cubulate::cuda::int8_rowwise_batched_matmul_f32_device_scale_into(
        *up_state_->weight_values, *up_state_->row_scales, up_.rows, up_.cols,
        *input_quant, *input_scales, batch, *workspace.up_output,
        workspace.gemm_accumulator.get());
  }
  if (packed_gate_up_weight_values == nullptr) {
    (void)cubulate::cuda::silu_gate_quantize_f32_to_int8_symmetric_batched_device_scale_into(
        *workspace.gate_output, *workspace.up_output, *workspace.fused_quant,
        *workspace.fused_scales, batch, ffn_intermediate_size_);
  }
  if (final_residual_addend != nullptr) {
    (void)cubulate::cuda::int8_rowwise_batched_matmul_f32_device_scale_add_into(
        *down_state_->weight_values, *down_state_->row_scales, down_.rows, down_.cols,
        *workspace.fused_quant, *workspace.fused_scales, batch, *final_residual_addend, output,
        workspace.gemm_accumulator.get());
  } else {
    (void)cubulate::cuda::int8_rowwise_batched_matmul_f32_device_scale_into(
        *down_state_->weight_values, *down_state_->row_scales, down_.rows, down_.cols,
        *workspace.fused_quant, *workspace.fused_scales, batch, output,
        workspace.gemm_accumulator.get());
  }
}

void CudaInt8FfnExecutor::run_fused_residual_rmsnorm_quantized_fast(
    const cubulate::cuda::DeviceBuffer& residual, const cubulate::cuda::DeviceBuffer& update,
    cubulate::cuda::DeviceBuffer& residual_output, const cubulate::cuda::DeviceBuffer& norm_weight,
    float epsilon, cubulate::cuda::DeviceBuffer& output, bool fuse_gate_up_silu) {
  if (cubulate::cuda::kernel_timing_enabled()) {
    throw std::runtime_error(
        "CUDA fused residual RMSNorm INT8 FFN fast input requires kernel timing to be disabled");
  }
  validate_f32_vector_buffer(residual, options_.device_index, hidden_size_,
                             "CUDA INT8 FFN residual input");
  validate_f32_vector_buffer(update, options_.device_index, hidden_size_,
                             "CUDA INT8 FFN residual update");
  validate_f32_vector_buffer(residual_output, options_.device_index, hidden_size_,
                             "CUDA INT8 FFN residual output");
  validate_f32_vector_buffer(output, options_.device_index, hidden_size_, "CUDA INT8 FFN output");
  (void)cubulate::cuda::add_rms_norm_f32_quantize_int8_symmetric_device_scale_into(
      residual, update, norm_weight, residual_output, *input_quant_buffer_,
      *input_quant_scale_buffer_, hidden_size_, epsilon);
  run_quantized_input_device_scale_fast(output, nullptr, fuse_gate_up_silu);
}

void CudaInt8FfnExecutor::run_fused_residual_rmsnorm_quantized_add_fast(
    const cubulate::cuda::DeviceBuffer& residual, const cubulate::cuda::DeviceBuffer& update,
    cubulate::cuda::DeviceBuffer& attention_residual, const cubulate::cuda::DeviceBuffer& norm_weight,
    float epsilon, cubulate::cuda::DeviceBuffer& residual_output, bool fuse_gate_up_silu) {
  if (cubulate::cuda::kernel_timing_enabled()) {
    throw std::runtime_error(
        "CUDA fused residual RMSNorm INT8 FFN output residual add requires kernel timing to be disabled");
  }
  if (!supports_fused_output_residual_add_fast()) {
    throw std::runtime_error("CUDA fused residual RMSNorm INT8 FFN output residual add requires W8 down weights");
  }
  validate_f32_vector_buffer(residual, options_.device_index, hidden_size_,
                             "CUDA INT8 FFN residual input");
  validate_f32_vector_buffer(update, options_.device_index, hidden_size_,
                             "CUDA INT8 FFN residual update");
  validate_f32_vector_buffer(attention_residual, options_.device_index, hidden_size_,
                             "CUDA INT8 FFN attention residual");
  validate_f32_vector_buffer(residual_output, options_.device_index, hidden_size_,
                             "CUDA INT8 FFN final residual output");
  (void)cubulate::cuda::add_rms_norm_f32_quantize_int8_symmetric_device_scale_into(
      residual, update, norm_weight, attention_residual, *input_quant_buffer_,
      *input_quant_scale_buffer_, hidden_size_, epsilon);
  run_quantized_input_device_scale_fast(residual_output, &attention_residual, fuse_gate_up_silu);
}

CudaInt8FfnExecutionResult compute_cuda_int8_ffn(const CudaInt8FfnOptions& options,
                                                 const cubulate::cuda::DeviceBuffer& input,
                                                 cubulate::cuda::DeviceBuffer& output) {
  CudaInt8FfnExecutor executor(options);
  return executor.run(input, output);
}

}  // namespace cubulate::runtime
