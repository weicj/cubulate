#include "cubulate/runtime/cuda_execution_route.hpp"

#include "cubulate/runtime/execution_plan.hpp"

#include <cstddef>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <string_view>

namespace cubulate::runtime {
namespace {

constexpr const char* kInt8KvOperation = "attention.int8_kv";
constexpr const char* kGraphOperation = "runtime.graph_capture";
constexpr const char* kKernelAbi = "cuda-route-v1";

std::string quote(std::string_view value) {
  std::string result;
  result.reserve(value.size() + 2);
  result.push_back('"');
  for (const auto character : value) {
    if (character == '"' || character == '\\') {
      result.push_back('\\');
    }
    result.push_back(character);
  }
  result.push_back('"');
  return result;
}

compute::OpContract make_int8_kv_flash_contract(const compute::PhysicalDevice& device) {
  compute::OpContract contract;
  contract.name = "cuda.int8_kv.flash_mma";
  contract.operation = kInt8KvOperation;
  contract.capability.backend = compute::BackendKind::cuda;
  contract.capability.architecture = device.id.architecture;
  contract.capability.require_int8_dot = true;
  contract.capability.require_tensor_cores = true;
  contract.capability.require_matrix_cores = true;
  contract.capability.require_fp16 = true;
  contract.determinism = compute::KernelDeterminism::deterministic;
  contract.estimated_cost = 0.55;
  contract.priority = 100;
  contract.abi = kKernelAbi;
  return contract;
}

compute::OpContract make_int8_kv_dp4a_contract(const compute::PhysicalDevice& device) {
  compute::OpContract contract;
  contract.name = "cuda.int8_kv.dp4a";
  contract.operation = kInt8KvOperation;
  contract.capability.backend = compute::BackendKind::cuda;
  contract.capability.architecture = device.id.architecture;
  contract.capability.require_int8_dot = true;
  contract.determinism = compute::KernelDeterminism::deterministic;
  contract.estimated_cost = 1.0;
  contract.priority = 50;
  contract.abi = kKernelAbi;
  return contract;
}

compute::OpContract make_int8_kv_scalar_contract(const compute::PhysicalDevice& device) {
  compute::OpContract contract;
  contract.name = "cuda.int8_kv.scalar";
  contract.operation = kInt8KvOperation;
  contract.capability.backend = compute::BackendKind::cuda;
  contract.capability.architecture = device.id.architecture;
  contract.determinism = compute::KernelDeterminism::deterministic;
  contract.estimated_cost = 2.0;
  contract.priority = 1;
  contract.abi = kKernelAbi;
  return contract;
}

compute::OpContract make_graph_contract(const compute::PhysicalDevice& device) {
  compute::OpContract contract;
  contract.name = "cuda.graph.capture";
  contract.operation = kGraphOperation;
  contract.capability.backend = compute::BackendKind::cuda;
  contract.capability.architecture = device.id.architecture;
  contract.capability.require_graph_capture = true;
  contract.determinism = compute::KernelDeterminism::deterministic;
  contract.estimated_cost = 1.0;
  contract.priority = 10;
  contract.abi = kKernelAbi;
  return contract;
}

std::string selection_name(const compute::KernelSelectionResult& selection) {
  return selection.selected.has_value() ? selection.selected->name : std::string{};
}

}  // namespace

bool CudaExecutionRoute::valid() const noexcept {
  return device.validate().ok() && kernels.validate().ok() && int8_kv_attention.found();
}

bool CudaExecutionRoute::flash_mma_available() const noexcept {
  return int8_kv_attention.selected.has_value() &&
         int8_kv_attention.selected->name == "cuda.int8_kv.flash_mma";
}

bool CudaExecutionRoute::graph_capture_available() const noexcept {
  return graph_capture.selected.has_value();
}

std::string CudaExecutionRoute::selected_int8_kv_kernel() const {
  return selection_name(int8_kv_attention);
}

std::string CudaExecutionRoute::selected_graph_kernel() const {
  return selection_name(graph_capture);
}

std::uint64_t CudaExecutionRoute::stable_hash() const noexcept {
  std::string value;
  value.reserve(256);
  value += std::to_string(device.stable_hash());
  value.push_back(':');
  value += std::to_string(kernels.stable_hash());
  value.push_back(':');
  value += selected_int8_kv_kernel();
  value.push_back(':');
  value += selected_graph_kernel();
  return stable_hash64(value);
}

std::string CudaExecutionRoute::debug_json() const {
  std::ostringstream result;
  result << "{\"schema_version\":1,\"device\":" << quote(device.id.debug_string())
         << ",\"architecture\":" << quote(device.id.architecture)
         << ",\"device_hash\":" << device.stable_hash()
         << ",\"kernel_registry_hash\":" << kernels.stable_hash()
         << ",\"int8_kv_kernel\":" << quote(selected_int8_kv_kernel())
         << ",\"graph_kernel\":" << quote(selected_graph_kernel())
         << ",\"flash_mma_available\":" << (flash_mma_available() ? "true" : "false")
         << ",\"graph_capture_available\":"
         << (graph_capture_available() ? "true" : "false") << ",\"stable_hash\":"
         << stable_hash() << '}';
  return result.str();
}

CudaExecutionRoute discover_cuda_execution_route(int device_index) {
  if (device_index < 0) {
    throw std::invalid_argument("CUDA execution route device index must be non-negative");
  }
  const auto devices = compute::discover_cuda_devices();
  const auto index = static_cast<std::size_t>(device_index);
  if (index >= devices.size()) {
    throw std::out_of_range("CUDA execution route device index is outside discovered devices");
  }

  CudaExecutionRoute route;
  route.device = devices[index];
  route.kernels.register_kernel(make_int8_kv_flash_contract(route.device));
  route.kernels.register_kernel(make_int8_kv_dp4a_contract(route.device));
  route.kernels.register_kernel(make_int8_kv_scalar_contract(route.device));
  route.kernels.register_kernel(make_graph_contract(route.device));

  compute::KernelSelectionOptions selection_options;
  selection_options.require_deterministic = true;
  selection_options.required_abi = kKernelAbi;
  route.int8_kv_attention =
      route.kernels.select(kInt8KvOperation, route.device, selection_options);
  route.graph_capture = route.kernels.select(kGraphOperation, route.device, selection_options);
  if (!route.valid()) {
    throw std::runtime_error("CUDA execution route failed validation: " + route.debug_json());
  }
  return route;
}

}  // namespace cubulate::runtime
