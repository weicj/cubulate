#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cubulate::cuda {

class DeviceBuffer;

// Enqueue a tiny device-side scalar write on the per-thread default stream.
// The value is passed by value, avoiding races with reused host staging memory.
void write_u64_device_async(DeviceBuffer& destination, std::uint64_t value);

struct DeviceInfo {
  int index{};
  std::string name;
  int compute_capability_major{};
  int compute_capability_minor{};
  std::uint64_t total_global_memory{};
  std::uint64_t free_global_memory{};
  int multiprocessor_count{};
  int warp_size{};
  int max_threads_per_block{};
  int memory_clock_rate_khz{};
  int memory_bus_width_bits{};
  bool concurrent_kernels{};
  bool unified_addressing{};
  bool managed_memory{};
};

struct RuntimeInfo {
  int cuda_runtime_version{};
  int cuda_driver_version{};
  int device_count{};
  std::vector<DeviceInfo> devices;
};

struct SmokeResult {
  int device_index{};
  std::size_t elements{};
  double kernel_elapsed_ms{};
  double end_to_end_elapsed_ms{};
  bool passed{};
};

struct CudaBenchResult {
  int device_index{};
  std::size_t bytes{};
  std::size_t elements{};
  std::size_t repeat{};
  bool pinned_host{};
  double h2d_ms_avg{};
  double h2d_ms_min{};
  double h2d_ms_max{};
  double d2h_ms_avg{};
  double d2h_ms_min{};
  double d2h_ms_max{};
  double kernel_ms_avg{};
  double kernel_ms_min{};
  double kernel_ms_max{};
  double h2d_gib_per_sec{};
  double d2h_gib_per_sec{};
  bool passed{};
};

struct HostToDeviceCopyResult {
  int device_index{};
  std::size_t bytes{};
  std::size_t destination_offset{};
  double elapsed_ms{};
  double gib_per_sec{};
};

struct HostToDeviceCopyOptions {
  int device_index{};
  bool device_synchronize_after_copy{};
};

RuntimeInfo query_runtime();
SmokeResult run_smoke_test(int device_index, std::size_t elements);
CudaBenchResult run_cuda_bench(int device_index,
                               std::size_t bytes,
                               std::size_t repeat,
                               bool pinned_host);
HostToDeviceCopyResult measure_host_to_device_copy_into(
    DeviceBuffer& destination,
    const void* source,
    std::size_t bytes,
    std::size_t destination_offset,
    HostToDeviceCopyOptions options);
HostToDeviceCopyResult measure_host_to_device_copy(int device_index,
                                                   const void* source,
                                                   std::size_t bytes);

}  // namespace cubulate::cuda
