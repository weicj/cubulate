#include "cubulate/runtime/cuda_int8_rowwise_weight.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "cubulate/cuda/linear.hpp"
#include "cubulate/gguf/quantization.hpp"
#include "cubulate/runtime/int8_execution.hpp"
#include "cubulate/runtime/int8_repack_cache.hpp"

namespace cubulate::runtime {
namespace {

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

const cubulate::gguf::TensorInfo& find_tensor_or_throw(const cubulate::gguf::ModelInfo& info,
                                                   const std::string& tensor_name,
                                                   const std::string& context) {
  const auto found = std::find_if(info.tensors.begin(), info.tensors.end(),
                                  [&](const auto& tensor) { return tensor.name == tensor_name; });
  if (found == info.tensors.end()) {
    throw std::runtime_error(context + " could not find tensor in GGUF: " + tensor_name);
  }
  return *found;
}

void require_supported_rank2_tensor(const cubulate::gguf::TensorInfo& tensor,
                                    const std::string& context) {
  if (tensor.dimensions.size() != 2) {
    throw std::runtime_error(context + " requires a rank-2 tensor");
  }
  const auto layout = cubulate::gguf::ggml_type_layout(tensor.ggml_type);
  if (!layout.has_value() || !layout->dequantize_supported) {
    throw std::runtime_error(context + " requires a dequantize-supported tensor");
  }
}

std::vector<char> read_tensor_encoded_bytes(const cubulate::gguf::ModelInfo& info,
                                            const cubulate::gguf::TensorInfo& tensor,
                                            std::uint64_t bytes, const std::string& context) {
  const auto size = checked_to_size(bytes, context + " encoded bytes");
  std::vector<char> data(size);
  std::ifstream input(info.path, std::ios::binary);
  if (!input) {
    throw std::runtime_error(context + " failed to open GGUF: " + info.path.string());
  }
  input.seekg(static_cast<std::streamoff>(tensor.absolute_offset));
  input.read(data.data(), static_cast<std::streamsize>(data.size()));
  if (!input) {
    throw std::runtime_error(context + " failed to read tensor bytes: " + tensor.name);
  }
  return data;
}

void validate_expected_shape(const CudaInt8RowwiseWeightLoadOptions& options,
                             const cubulate::gguf::TensorInfo& tensor) {
  if (!options.expected_rows.has_value() && !options.expected_cols.has_value()) {
    return;
  }
  if (!options.expected_rows.has_value() || !options.expected_cols.has_value()) {
    throw std::runtime_error(
        options.context + " requires both expected rows and expected cols when validating shape");
  }
  const auto rows = tensor.dimensions[1];
  const auto cols = tensor.dimensions[0];
  if (rows != *options.expected_rows || cols != *options.expected_cols) {
    throw std::runtime_error(options.context + " tensor shape mismatch: " + tensor.name);
  }
}

std::size_t int4_rowwise_value_bytes(std::uint64_t rows, std::uint64_t cols,
                                     const std::string& context) {
  const auto packed_groups = cols / 4U + (cols % 4U == 0U ? 0U : 1U);
  const auto packed_row_bytes = checked_multiply_u64(packed_groups, 2U, context + " packed row");
  return checked_to_size(checked_multiply_u64(rows, packed_row_bytes, context), context);
}

void validate_w8_reference_for_gpu_int4_repack(const Int8RowwiseWeightReference& reference) {
  const auto rows = checked_to_size(reference.rows, "CUDA GPU INT4 repack rows");
  const auto source_values = checked_to_size(
      checked_multiply_u64(reference.rows, reference.cols, "CUDA GPU INT4 repack source values"),
      "CUDA GPU INT4 repack source values");
  if (reference.packed.format != "ExecW8A8RowwiseSymmetric" ||
      reference.packed.values.size() != source_values ||
      reference.packed.row_scales.size() != rows) {
    throw std::runtime_error("CUDA GPU INT4 repack source matrix is malformed");
  }
  for (const auto scale : reference.packed.row_scales) {
    if (!std::isfinite(scale) || scale <= 0.0F) {
      throw std::runtime_error("CUDA GPU INT4 repack source row scale must be finite and positive");
    }
  }
}

CudaInt8RowwiseWeightDeviceState build_device_state_from_reference(
    const Int8RowwiseWeightReference& reference, int device_index, const std::string& source,
    const std::string& cache_path, bool cache_used, std::uint8_t requested_weight_bits,
    const CudaW6PrecisionPolicy& w6_precision_policy) {
  if (reference.dimensions.size() != 2 || reference.rows == 0 || reference.cols == 0) {
    throw std::runtime_error(
        "CUDA INT8 rowwise weight cached tensor requires non-empty rank-2 dimensions");
  }

  if (!cuda_int8_weight_bits_supported(requested_weight_bits)) {
    throw std::runtime_error("CUDA INT8 rowwise weight bits must be 4, 6, or 8");
  }
  const auto effective_weight_bits =
      resolve_cuda_int8_rowwise_weight_bits(requested_weight_bits, reference.tensor_name,
                                            w6_precision_policy);

  CudaInt8RowwiseWeightDeviceState state;
  state.tensor_name = reference.tensor_name;
  state.type_name = cubulate::gguf::ggml_type_name(reference.ggml_type);
  state.ggml_type = reference.ggml_type;
  state.dimensions = reference.dimensions;
  state.rows = reference.rows;
  state.cols = reference.cols;
  state.element_count = reference.element_count;
  state.required_encoded_bytes = reference.required_encoded_bytes;
  state.max_abs_weight = reference.packed.max_abs_weight;
  state.source = source;
  state.int8_repack_cache_path = cache_path;
  state.int8_repack_cache_used = cache_used;
  state.requested_weight_bits = requested_weight_bits;
  state.effective_weight_bits = effective_weight_bits;
  state.quantization_profile =
      cuda_int8_weight_profile_name(requested_weight_bits, w6_precision_policy);
  if (requested_weight_bits == 6) {
    state.w6_precision_policy_name = w6_precision_policy.name;
    state.w6_precision_policy_source = w6_precision_policy.source;
  }

  if (effective_weight_bits == 4) {
    validate_w8_reference_for_gpu_int4_repack(reference);
    state.execution_format = "ExecW4A8RowwiseSymmetric";
    state.weight_value_bytes = int4_rowwise_value_bytes(reference.rows, reference.cols,
                                                        "CUDA GPU INT4 repack output bytes");
    state.row_scale_bytes = checked_to_size(
        checked_multiply_u64(reference.rows, sizeof(float), "CUDA GPU INT4 repack output scales"),
        "CUDA GPU INT4 repack output scales");

    cubulate::cuda::DeviceBuffer source_values(reference.packed.values.size(), device_index);
    cubulate::cuda::DeviceBuffer source_row_scales(reference.packed.row_scales.size() * sizeof(float),
                                               device_index);
    source_values.copy_from_host(reference.packed.values.data(), reference.packed.values.size());
    source_row_scales.copy_from_host(reference.packed.row_scales.data(),
                                     reference.packed.row_scales.size() * sizeof(float));

    state.weight_values =
        std::make_shared<cubulate::cuda::DeviceBuffer>(state.weight_value_bytes, device_index);
    state.row_scales =
        std::make_shared<cubulate::cuda::DeviceBuffer>(state.row_scale_bytes, device_index);
    (void)cubulate::cuda::int8_rowwise_repack_to_int4_device_into(
        source_values, source_row_scales, reference.rows, reference.cols, *state.weight_values,
        *state.row_scales);
    return state;
  }

  state.execution_format = reference.packed.format;
  state.weight_value_bytes = reference.packed.values.size();
  state.row_scale_bytes = reference.packed.row_scales.size() * sizeof(float);
  state.weight_values =
      std::make_shared<cubulate::cuda::DeviceBuffer>(state.weight_value_bytes, device_index);
  state.weight_values->copy_from_host(reference.packed.values.data(), state.weight_value_bytes);
  state.row_scales =
      std::make_shared<cubulate::cuda::DeviceBuffer>(state.row_scale_bytes, device_index);
  state.row_scales->copy_from_host(reference.packed.row_scales.data(), state.row_scale_bytes);
  return state;
}

}  // namespace

bool cuda_int8_weight_bits_supported(std::uint8_t requested_weight_bits) noexcept {
  return requested_weight_bits == 4 || requested_weight_bits == 6 || requested_weight_bits == 8;
}

const char* cuda_int8_weight_profile_name(std::uint8_t requested_weight_bits) noexcept {
  switch (requested_weight_bits) {
    case 4:
      return "w4";
    case 6:
      return "balanced-w6";
    case 8:
      return "w8";
    default:
      return "invalid";
  }
}

const char* cuda_int8_weight_profile_name(
    std::uint8_t requested_weight_bits, const CudaW6PrecisionPolicy& w6_precision_policy) noexcept {
  switch (requested_weight_bits) {
    case 4:
      return "w4";
    case 6:
      return cuda_w6_precision_policy_profile_name(w6_precision_policy);
    case 8:
      return "w8";
    default:
      return "invalid";
  }
}

std::uint8_t resolve_cuda_int8_rowwise_weight_bits(std::uint8_t requested_weight_bits,
                                                   std::string_view tensor_name) {
  return resolve_cuda_int8_rowwise_weight_bits(requested_weight_bits, tensor_name,
                                               default_cuda_w6_precision_policy());
}

std::uint8_t resolve_cuda_int8_rowwise_weight_bits(
    std::uint8_t requested_weight_bits, std::string_view tensor_name,
    const CudaW6PrecisionPolicy& w6_precision_policy) {
  if (!cuda_int8_weight_bits_supported(requested_weight_bits)) {
    throw std::runtime_error("CUDA INT8 rowwise weight bits must be 4, 6, or 8");
  }
  if (requested_weight_bits == 6) {
    return resolve_cuda_w6_precision_policy_weight_bits(w6_precision_policy,
                                                        std::string(tensor_name));
  }
  return requested_weight_bits;
}

CudaInt8RowwiseWeightDeviceState load_cuda_int8_rowwise_weight_device_state(
    const cubulate::gguf::ModelInfo& info, const CudaInt8RowwiseWeightLoadOptions& options) {
  if (options.model_path.empty()) {
    throw std::runtime_error("CUDA INT8 rowwise weight load requires a non-empty model path");
  }
  if (options.tensor_name.empty()) {
    throw std::runtime_error("CUDA INT8 rowwise weight load requires a non-empty tensor name");
  }
  if (options.device_index < 0) {
    throw std::runtime_error("CUDA INT8 rowwise weight load requires a non-negative device index");
  }
  if (options.context.empty()) {
    throw std::runtime_error("CUDA INT8 rowwise weight load requires a non-empty context");
  }
  if (!cuda_int8_weight_bits_supported(options.int8_weight_bits)) {
    throw std::runtime_error(
        "CUDA INT8 rowwise weight load requires int8_weight_bits to be 4, 6, or 8");
  }
  if (options.int8_weight_bits == 6) {
    validate_cuda_w6_precision_policy(options.w6_precision_policy,
                                      "CUDA INT8 rowwise weight load W6 policy");
  }

  const auto& tensor = find_tensor_or_throw(info, options.tensor_name, options.context);
  // A cache-backed rowwise artifact is already dequantized/repacked.  Its
  // source GGML type therefore does not need to be supported by the raw CUDA
  // dequantizer (Q8_0 is the important example).  Validate only the physical
  // rank/shape before attaching the cache, and defer the stricter source
  // dequantization check to the uncached fallback below.
  if (tensor.dimensions.size() != 2) {
    throw std::runtime_error(options.context + " requires a rank-2 tensor");
  }
  validate_expected_shape(options, tensor);

  const auto cache = load_int8_rowwise_weight_reference_from_repack_cache(
      info, options.model_path, options.int8_repack_cache_path, options.int8_repack_cache_required,
      options.tensor_name);
  if (cache.reference != nullptr) {
    return build_device_state_from_reference(*cache.reference, options.device_index, cache.source,
                                             cache.cache_path, true, options.int8_weight_bits,
                                             options.w6_precision_policy);
  }

  require_supported_rank2_tensor(tensor, options.context);

  const auto element_count = cubulate::gguf::tensor_element_count(tensor.dimensions, tensor.name);
  cubulate::gguf::QuantContractRequest request;
  request.tensor_name = tensor.name;
  request.ggml_type = tensor.ggml_type;
  request.element_count = element_count;
  request.encoded_span_bytes = tensor.logical_size.value_or(tensor.physical_size);
  const auto contract = cubulate::gguf::validate_quant_contract(request);
  if (!contract.ok) {
    throw std::runtime_error(options.context + " quant contract failed: " + contract.error);
  }

  const auto encoded =
      read_tensor_encoded_bytes(info, tensor, contract.required_encoded_bytes, options.context);
  const auto* bytes = reinterpret_cast<const std::uint8_t*>(encoded.data());
  const auto cpu_values = cubulate::gguf::dequantize_to_f32(
      tensor.ggml_type, std::span<const std::uint8_t>(bytes, encoded.size()), element_count,
      checked_to_size(element_count, options.context + " element count"));
  if (!cpu_values.ok) {
    throw std::runtime_error(options.context + " CPU weight decode failed: " + cpu_values.error);
  }

  Int8RowwiseWeightReference reference;
  reference.tensor_name = tensor.name;
  reference.ggml_type = tensor.ggml_type;
  reference.dimensions = tensor.dimensions;
  reference.rows = tensor.dimensions[1];
  reference.cols = tensor.dimensions[0];
  reference.element_count = element_count;
  reference.required_encoded_bytes = contract.required_encoded_bytes;
  reference.packed =
      repack_weights_to_int8_rowwise(cpu_values.values, reference.rows, reference.cols);
  return build_device_state_from_reference(reference, options.device_index, "gguf_repacked_cuda",
                                           cache.cache_path, false, options.int8_weight_bits,
                                           options.w6_precision_policy);
}

}  // namespace cubulate::runtime
