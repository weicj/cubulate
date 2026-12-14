#include "cubulate/runtime/cuda_execution_route.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

}  // namespace

int main() {
  try {
    int device_count = 0;
    const auto device_status = cudaGetDeviceCount(&device_count);
    if (device_status == cudaErrorNoDevice || device_count == 0) {
      std::cout << "CUDA execution route test skipped: no CUDA devices\n";
      return 0;
    }
    if (device_status != cudaSuccess) {
      throw std::runtime_error(std::string("cudaGetDeviceCount failed: ") +
                               cudaGetErrorString(device_status));
    }
    const auto devices = cubulate::compute::discover_cuda_devices();
    if (devices.empty()) {
      std::cout << "CUDA execution route test skipped: no CUDA devices\n";
      return 0;
    }

    for (std::size_t index = 0; index < devices.size(); ++index) {
      const auto route = cubulate::runtime::discover_cuda_execution_route(static_cast<int>(index));
      expect(route.valid(), "CUDA execution route is invalid");
      expect(!route.selected_int8_kv_kernel().empty(), "INT8-KV route was not selected");
      expect(!route.selected_graph_kernel().empty(), "graph route was not selected");
      if (devices[index].capabilities.tensor_cores &&
          devices[index].capabilities.matrix_cores &&
          devices[index].capabilities.int8_dot) {
        expect(route.flash_mma_available(),
               "Tensor-Core INT8 device did not select the Flash-MMA route");
      } else {
        expect(!route.flash_mma_available(),
               "non-Tensor-Core device incorrectly selected Flash-MMA");
      }
      std::cout << route.debug_json() << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA execution route test failed: " << error.what() << '\n';
    return 1;
  }
}
