#include "cubulate/runtime/cuda_layer_residual.hpp"

#include <limits>
#include <stdexcept>
#include <string>

namespace cubulate::runtime {
namespace {

std::uint64_t checked_multiply_u64(std::uint64_t left, std::uint64_t right, const char* context) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::runtime_error(std::string(context) + " overflow");
  }
  return left * right;
}

std::size_t to_size(std::uint64_t value, const char* context) {
  if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error(std::string(context) + " is too large for this platform");
  }
  return static_cast<std::size_t>(value);
}

void validate_f32_vector_buffer(const cubulate::cuda::DeviceBuffer& buffer, int device_index,
                                std::uint64_t required_bytes, const char* name) {
  if (buffer.device_index() != device_index) {
    throw std::runtime_error(std::string("CUDA layer residual add ") + name +
                             " buffer is on the wrong device");
  }
  if (buffer.size_bytes() < to_size(required_bytes, "CUDA layer residual add buffer bytes")) {
    throw std::runtime_error(std::string("CUDA layer residual add ") + name +
                             " buffer is too small");
  }
}

}  // namespace

CudaLayerResidualAddResult compute_cuda_layer_residual_add(
    const LoadedCudaModel& model, const CudaLayerResidualAddOptions& options,
    const cubulate::cuda::DeviceBuffer& residual, const cubulate::cuda::DeviceBuffer& update,
    cubulate::cuda::DeviceBuffer& output) {
  if (model.options.device_index < 0) {
    throw std::runtime_error("CUDA layer residual add requires a non-negative device index");
  }

  const auto plan = build_layer_execution_plan(model.weight_bindings, options.layer_index);
  const auto contract = build_layer_shape_contract(plan);
  if (!contract.hidden_size_ready || contract.hidden_size == 0) {
    throw std::runtime_error("CUDA layer residual add requires a ready hidden-size contract");
  }

  const auto required_bytes = checked_multiply_u64(contract.hidden_size, sizeof(float),
                                                   "CUDA layer residual add hidden bytes");
  validate_f32_vector_buffer(residual, model.options.device_index, required_bytes, "residual");
  validate_f32_vector_buffer(update, model.options.device_index, required_bytes, "update");
  validate_f32_vector_buffer(output, model.options.device_index, required_bytes, "output");

  CudaLayerResidualAddResult result;
  result.device_index = model.options.device_index;
  result.layer_index = options.layer_index;
  result.hidden_size = contract.hidden_size;
  result.plan = plan;
  result.contract = contract;
  result.add = cubulate::cuda::add_f32_device_into(residual, update, output, contract.hidden_size);
  return result;
}

}  // namespace cubulate::runtime
