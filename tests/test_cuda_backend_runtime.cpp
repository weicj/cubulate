#include "cubulate/compute/backend_runtime.hpp"

#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace {

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

bool cuda_available() {
  int device_count = 0;
  const auto status = cudaGetDeviceCount(&device_count);
  if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
      status == cudaErrorInitializationError || status == cudaErrorSystemDriverMismatch) {
    std::cout << "CUDA backend runtime test skipped: " << cudaGetErrorString(status) << '\n';
    return false;
  }
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
  if (device_count == 0) {
    std::cout << "CUDA backend runtime test skipped: no CUDA devices\n";
    return false;
  }
  return true;
}

void test_device_discovery_and_native_contract() {
  const auto devices = cubulate::compute::discover_cuda_devices();
  expect(!devices.empty(), "CUDA discovery returned no devices after availability check");
  const auto& device = devices.front();
  expect(device.id.backend == cubulate::compute::BackendKind::cuda,
         "discovered device has the wrong backend kind");
  expect(device.id.architecture.rfind("sm", 0) == 0,
         "discovered CUDA device omitted its architecture");
  expect(device.capabilities.subgroup_size != 0,
         "discovered CUDA device omitted subgroup size");
  expect(device.validate().ok(), "discovered CUDA device failed contract validation");

  auto backend = cubulate::compute::make_cuda_backend(device);
  auto stream = backend->create_stream();
  auto event = backend->create_event();
  auto graph = backend->create_graph("phase1-cuda-contract");
  expect(graph->key() == "phase1-cuda-contract", "CUDA graph key changed");
  expect(!graph->executable(), "metadata-only Phase 1 graph was marked executable");

  cubulate::compute::BufferDesc descriptor;
  descriptor.bytes = 64;
  descriptor.memory_kind = cubulate::compute::MemoryKind::device_local;
  descriptor.device = device.id;
  descriptor.zero_initialized = true;
  descriptor.debug_name = "cuda-contract-buffer";
  auto buffer = backend->allocate(descriptor);

  const std::array<std::uint8_t, 4> input{1, 2, 3, 4};
  backend->upload(*buffer, input.data(), input.size(), 8, *stream);
  backend->record(*event, *stream);
  backend->wait(*event, *stream);
  backend->synchronize(*stream);

  std::array<std::uint8_t, 4> output{};
  backend->download(*buffer, output.data(), output.size(), 8, *stream);
  backend->synchronize(*stream);
  expect(output == input, "CUDA upload/download round trip changed bytes");

  backend->fill(*buffer, 0xa5, cubulate::compute::BufferRange{0, 4}, *stream);
  backend->synchronize(*stream);
  backend->download(*buffer, output.data(), output.size(), 0, *stream);
  backend->synchronize(*stream);
  expect(output == std::array<std::uint8_t, 4>{0xa5, 0xa5, 0xa5, 0xa5},
         "CUDA fill did not write the requested byte");

  backend->begin_graph_capture(*graph, *stream);
  backend->fill(*buffer, 0x3c, cubulate::compute::BufferRange{0, 4}, *stream);
  backend->end_graph_capture(*graph, *stream);
  expect(graph->executable(), "CUDA graph was not executable after capture");
  backend->launch_graph(*graph, *stream);
  backend->synchronize(*stream);
  backend->download(*buffer, output.data(), output.size(), 0, *stream);
  backend->synchronize(*stream);
  expect(output == std::array<std::uint8_t, 4>{0x3c, 0x3c, 0x3c, 0x3c},
         "CUDA graph launch did not replay the captured fill");
}

}  // namespace

int main() {
  try {
    if (!cuda_available()) {
      return 0;
    }
    test_device_discovery_and_native_contract();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA backend runtime test failed: " << error.what() << '\n';
    return 1;
  }
}
