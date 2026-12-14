#include <iostream>
#include <stdexcept>

#include "cubulate/cuda/device.hpp"

int main() {
  try {
    const auto runtime = cubulate::cuda::query_runtime();
    if (runtime.device_count <= 0) {
      std::cerr << "no CUDA devices found\n";
      return 1;
    }

    const auto result = cubulate::cuda::run_smoke_test(0, 1 << 20);
    if (!result.passed) {
      std::cerr << "CUDA smoke test produced incorrect output\n";
      return 1;
    }

    std::cout << "cuda_runtime_version=" << runtime.cuda_runtime_version
              << " cuda_driver_version=" << runtime.cuda_driver_version
              << " device_count=" << runtime.device_count
              << " smoke_kernel_ms=" << result.kernel_elapsed_ms
              << " smoke_end_to_end_ms=" << result.end_to_end_elapsed_ms << "\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "cuda smoke test failed: " << error.what() << "\n";
    return 1;
  }
}
