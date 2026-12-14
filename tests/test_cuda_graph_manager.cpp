#include "cubulate/compute/backend_runtime.hpp"
#include "cubulate/runtime/graph_manager.hpp"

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
      status == cudaErrorInitializationError || status == cudaErrorSystemDriverMismatch ||
      device_count == 0) {
    std::cout << "CUDA GraphManager test skipped: " << cudaGetErrorString(status) << '\n';
    return false;
  }
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
  return true;
}

cubulate::runtime::GraphKey make_key(const cubulate::compute::PhysicalDevice& device) {
  cubulate::runtime::GraphKey key;
  key.enabled = true;
  key.model_fingerprint = "cuda-graph-manager-fixture";
  key.execution_plan_hash = "execution-plan-v1";
  key.backend = "cuda";
  key.device_profile = device.id.debug_string();
  key.kernel_abi = "cuda-graph-manager-v1";
  key.quant_profile = "f16";
  key.kv_format_hash = "kv-f16";
  key.token_count = 4;
  key.request_count = 1;
  key.context_bucket = 16;
  key.uniform = true;
  return key;
}

void test_cuda_graph_manager_capture_and_replay() {
  const auto devices = cubulate::compute::discover_cuda_devices();
  expect(!devices.empty(), "CUDA discovery returned no devices");
  const auto& device = devices.front();
  auto backend = cubulate::compute::make_cuda_backend(device);
  auto stream = backend->create_stream();

  cubulate::compute::BufferDesc descriptor;
  descriptor.bytes = 64;
  descriptor.memory_kind = cubulate::compute::MemoryKind::device_local;
  descriptor.device = device.id;
  descriptor.zero_initialized = true;
  descriptor.debug_name = "cuda-graph-manager-buffer";
  auto buffer = backend->allocate(descriptor);

  cubulate::runtime::GraphManager manager(*backend);
  const auto key = make_key(device);
  const auto prepared = manager.prepare(key);
  expect(prepared.should_capture, "CUDA GraphManager did not request capture");

  manager.begin_capture(key, *stream);
  backend->fill(*buffer, 0x3c, cubulate::compute::BufferRange{0, 4}, *stream);
  manager.end_capture(key, *stream);
  expect(manager.find(key)->launchable(), "CUDA GraphManager graph is not launchable");

  manager.launch(key, *stream);
  backend->synchronize(*stream);
  std::array<std::uint8_t, 4> output{};
  backend->download(*buffer, output.data(), output.size(), 0, *stream);
  backend->synchronize(*stream);
  expect(output == std::array<std::uint8_t, 4>{0x3c, 0x3c, 0x3c, 0x3c},
         "CUDA GraphManager replay did not execute the captured fill");
  expect(manager.find(key)->launch_count == 1, "CUDA graph launch count is incorrect");
}

}  // namespace

int main() {
  try {
    if (!cuda_available()) {
      return 0;
    }
    test_cuda_graph_manager_capture_and_replay();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA GraphManager test failed: " << error.what() << '\n';
    return 1;
  }
}
