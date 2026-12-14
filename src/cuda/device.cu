#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "cubulate/cuda/buffer.hpp"
#include "cubulate/cuda/device.hpp"

namespace cubulate::cuda {
namespace {

void check(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(status));
  }
}

std::uint64_t to_u64(std::size_t value) { return static_cast<std::uint64_t>(value); }

__global__ void add_one_kernel(const float* input, float* output, std::size_t count) {
  const auto index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) {
    output[index] = input[index] + 1.0F;
  }
}

__global__ void write_u64_kernel(std::uint64_t* destination, std::uint64_t value) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *destination = value;
  }
}

class DeviceGuard {
 public:
  explicit DeviceGuard(int target_device) {
    check(cudaGetDevice(&previous_device_), "cudaGetDevice");
    if (previous_device_ != target_device) {
      check(cudaSetDevice(target_device), "cudaSetDevice");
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

int current_device() {
  int device_index = 0;
  check(cudaGetDevice(&device_index), "cudaGetDevice");
  return device_index;
}

bool stream_ordered_allocations_supported(int device_index) {
  static std::mutex mutex;
  static std::unordered_map<int, bool> supported_by_device;
  std::lock_guard<std::mutex> lock(mutex);
  if (const auto found = supported_by_device.find(device_index); found != supported_by_device.end()) {
    return found->second;
  }

  int supported = 0;
  const auto status = cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device_index);
  const auto available = status == cudaSuccess && supported != 0;
  supported_by_device.emplace(device_index, available);
  return available;
}

struct TimingStats {
  double total_ms{};
  double min_ms{std::numeric_limits<double>::max()};
  double max_ms{};

  void add(double value) {
    total_ms += value;
    min_ms = std::min(min_ms, value);
    max_ms = std::max(max_ms, value);
  }

  double avg(std::size_t repeat) const { return total_ms / static_cast<double>(repeat); }
};

double elapsed_ms(cudaEvent_t start, cudaEvent_t stop) {
  float ms = 0.0F;
  check(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
  return static_cast<double>(ms);
}

double gib_per_second(std::size_t bytes, double ms) {
  constexpr double kGib = 1024.0 * 1024.0 * 1024.0;
  if (ms <= 0.0) {
    return 0.0;
  }
  return (static_cast<double>(bytes) / kGib) / (ms / 1000.0);
}

}  // namespace

void write_u64_device_async(DeviceBuffer& destination, std::uint64_t value) {
  if (destination.device_index() < 0 || destination.data() == nullptr ||
      destination.size_bytes() < sizeof(std::uint64_t)) {
    throw std::runtime_error("CUDA device u64 write requires an adequately sized device buffer");
  }
  DeviceGuard guard(destination.device_index());
  write_u64_kernel<<<1, 1>>>(static_cast<std::uint64_t*>(destination.data()), value);
  check(cudaGetLastError(), "write_u64_kernel launch");
}

DeviceBuffer::DeviceBuffer(std::size_t bytes) : DeviceBuffer(bytes, current_device()) {}

DeviceBuffer::DeviceBuffer(std::size_t bytes, int device_index)
    : size_bytes_(bytes), device_index_(device_index) {
  if (bytes == 0) {
    throw std::runtime_error("CUDA device buffer size must be greater than zero");
  }
  DeviceGuard guard(device_index_);
  if (stream_ordered_allocations_supported(device_index_)) {
    const auto status = cudaMallocAsync(&data_, bytes, cudaStreamPerThread);
    if (status == cudaSuccess) {
      stream_ordered_allocation_ = true;
      return;
    }
    if (status != cudaErrorNotSupported) {
      check(status, "cudaMallocAsync DeviceBuffer");
    }
  }
  check(cudaMalloc(&data_, bytes), "cudaMalloc DeviceBuffer");
}

DeviceBuffer::~DeviceBuffer() { release(); }

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : data_(other.data_), size_bytes_(other.size_bytes_), device_index_(other.device_index_),
      stream_ordered_allocation_(other.stream_ordered_allocation_) {
  other.data_ = nullptr;
  other.size_bytes_ = 0;
  other.device_index_ = -1;
  other.stream_ordered_allocation_ = false;
}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
  if (this != &other) {
    release();
    data_ = other.data_;
    size_bytes_ = other.size_bytes_;
    device_index_ = other.device_index_;
    stream_ordered_allocation_ = other.stream_ordered_allocation_;
    other.data_ = nullptr;
    other.size_bytes_ = 0;
    other.device_index_ = -1;
    other.stream_ordered_allocation_ = false;
  }
  return *this;
}

void* DeviceBuffer::data() noexcept { return data_; }

const void* DeviceBuffer::data() const noexcept { return data_; }

std::size_t DeviceBuffer::size_bytes() const noexcept { return size_bytes_; }

int DeviceBuffer::device_index() const noexcept { return device_index_; }

void DeviceBuffer::copy_from_host(const void* source, std::size_t bytes) {
  copy_from_host_at_offset(source, bytes, 0);
}

void DeviceBuffer::copy_from_host_at_offset(const void* source, std::size_t bytes,
                                            std::size_t destination_offset) {
  if (bytes == 0) {
    return;
  }
  if (source == nullptr) {
    throw std::runtime_error("host-to-device source pointer cannot be null");
  }
  if (destination_offset > size_bytes_ || bytes > (size_bytes_ - destination_offset)) {
    throw std::runtime_error("host-to-device copy exceeds CUDA device buffer size");
  }

  DeviceGuard guard(device_index_);
  auto* destination_ptr =
      static_cast<void*>(static_cast<unsigned char*>(data_) + destination_offset);
  check(cudaMemcpy(destination_ptr, source, bytes, cudaMemcpyHostToDevice),
        "DeviceBuffer copy_from_host_at_offset");
}

void DeviceBuffer::copy_to_host(void* destination, std::size_t bytes) const {
  if (bytes > size_bytes_) {
    throw std::runtime_error("device-to-host copy exceeds CUDA device buffer size");
  }
  DeviceGuard guard(device_index_);
  check(cudaMemcpy(destination, data_, bytes, cudaMemcpyDeviceToHost), "DeviceBuffer copy_to_host");
}

void DeviceBuffer::copy_from_device(const DeviceBuffer& source, const std::size_t bytes) {
  copy_from_device_at_offset(source, bytes, 0, 0);
}

void DeviceBuffer::copy_from_device_at_offset(const DeviceBuffer& source,
                                              const std::size_t bytes,
                                              const std::size_t source_offset,
                                              const std::size_t destination_offset) {
  if (bytes == 0) {
    return;
  }
  if (source.device_index() != device_index_) {
    throw std::runtime_error("device-to-device copy requires matching CUDA devices");
  }
  if (source_offset > source.size_bytes() || bytes > source.size_bytes() - source_offset ||
      destination_offset > size_bytes_ || bytes > size_bytes_ - destination_offset) {
    throw std::runtime_error("device-to-device copy exceeds CUDA device buffer size");
  }
  DeviceGuard guard(device_index_);
  const auto* source_ptr =
      static_cast<const unsigned char*>(source.data()) + source_offset;
  auto* destination_ptr = static_cast<unsigned char*>(data_) + destination_offset;
  check(cudaMemcpy(destination_ptr, source_ptr, bytes, cudaMemcpyDeviceToDevice),
        "DeviceBuffer copy_from_device_at_offset");
}

void DeviceBuffer::fill_zero() {
  DeviceGuard guard(device_index_);
  check(cudaMemset(data_, 0, size_bytes_), "DeviceBuffer fill_zero");
}

void DeviceBuffer::release() noexcept {
  if (data_ != nullptr) {
    int previous_device = -1;
    const auto got_previous_device = cudaGetDevice(&previous_device) == cudaSuccess;
    const auto selected_target_device = cudaSetDevice(device_index_) == cudaSuccess;
    if (stream_ordered_allocation_ && selected_target_device) {
      (void)cudaFreeAsync(data_, cudaStreamPerThread);
    } else {
      (void)cudaFree(data_);
    }
    if (got_previous_device && selected_target_device) {
      (void)cudaSetDevice(previous_device);
    }
    data_ = nullptr;
    size_bytes_ = 0;
    device_index_ = -1;
    stream_ordered_allocation_ = false;
  }
}

PinnedHostBuffer::PinnedHostBuffer(std::size_t bytes) : size_bytes_(bytes) {
  if (bytes == 0) {
    throw std::runtime_error("CUDA pinned host buffer size must be greater than zero");
  }
  check(cudaMallocHost(&data_, bytes), "cudaMallocHost PinnedHostBuffer");
}

PinnedHostBuffer::~PinnedHostBuffer() { release(); }

PinnedHostBuffer::PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
    : data_(other.data_), size_bytes_(other.size_bytes_) {
  other.data_ = nullptr;
  other.size_bytes_ = 0;
}

PinnedHostBuffer& PinnedHostBuffer::operator=(PinnedHostBuffer&& other) noexcept {
  if (this != &other) {
    release();
    data_ = other.data_;
    size_bytes_ = other.size_bytes_;
    other.data_ = nullptr;
    other.size_bytes_ = 0;
  }
  return *this;
}

void* PinnedHostBuffer::data() noexcept { return data_; }

const void* PinnedHostBuffer::data() const noexcept { return data_; }

std::size_t PinnedHostBuffer::size_bytes() const noexcept { return size_bytes_; }

void PinnedHostBuffer::release() noexcept {
  if (data_ != nullptr) {
    (void)cudaFreeHost(data_);
    data_ = nullptr;
    size_bytes_ = 0;
  }
}

RuntimeInfo query_runtime() {
  RuntimeInfo runtime;
  check(cudaRuntimeGetVersion(&runtime.cuda_runtime_version), "cudaRuntimeGetVersion");
  check(cudaDriverGetVersion(&runtime.cuda_driver_version), "cudaDriverGetVersion");
  check(cudaGetDeviceCount(&runtime.device_count), "cudaGetDeviceCount");

  runtime.devices.reserve(static_cast<std::size_t>(runtime.device_count));
  for (int index = 0; index < runtime.device_count; ++index) {
    DeviceGuard guard(index);

    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, index), "cudaGetDeviceProperties");

    std::size_t free_memory = 0;
    std::size_t total_memory = 0;
    check(cudaMemGetInfo(&free_memory, &total_memory), "cudaMemGetInfo");

    DeviceInfo device;
    device.index = index;
    device.name = props.name;
    device.compute_capability_major = props.major;
    device.compute_capability_minor = props.minor;
    device.total_global_memory = to_u64(total_memory);
    device.free_global_memory = to_u64(free_memory);
    device.multiprocessor_count = props.multiProcessorCount;
    device.warp_size = props.warpSize;
    device.max_threads_per_block = props.maxThreadsPerBlock;
    device.memory_clock_rate_khz = props.memoryClockRate;
    device.memory_bus_width_bits = props.memoryBusWidth;
    device.concurrent_kernels = props.concurrentKernels != 0;
    device.unified_addressing = props.unifiedAddressing != 0;
    device.managed_memory = props.managedMemory != 0;
    runtime.devices.push_back(std::move(device));
  }

  return runtime;
}

SmokeResult run_smoke_test(int device_index, std::size_t elements) {
  if (elements == 0) {
    throw std::runtime_error("CUDA smoke test element count must be greater than zero");
  }

  DeviceGuard guard(device_index);

  std::vector<float> host_input(elements);
  std::vector<float> host_output(elements);
  for (std::size_t i = 0; i < elements; ++i) {
    host_input[i] = static_cast<float>(i % 251);
  }

  float* device_input = nullptr;
  float* device_output = nullptr;
  const auto bytes = elements * sizeof(float);

  const auto end_to_end_start = std::chrono::steady_clock::now();

  check(cudaMalloc(&device_input, bytes), "cudaMalloc input");
  check(cudaMalloc(&device_output, bytes), "cudaMalloc output");
  check(cudaMemcpy(device_input, host_input.data(), bytes, cudaMemcpyHostToDevice),
        "cudaMemcpy host to device");

  cudaEvent_t start_event{};
  cudaEvent_t stop_event{};
  check(cudaEventCreate(&start_event), "cudaEventCreate start");
  check(cudaEventCreate(&stop_event), "cudaEventCreate stop");

  constexpr int kBlockSize = 256;
  const auto grid_size = static_cast<int>((elements + kBlockSize - 1) / kBlockSize);

  check(cudaEventRecord(start_event), "cudaEventRecord start");
  add_one_kernel<<<grid_size, kBlockSize>>>(device_input, device_output, elements);
  check(cudaGetLastError(), "add_one_kernel launch");
  check(cudaEventRecord(stop_event), "cudaEventRecord stop");
  check(cudaEventSynchronize(stop_event), "cudaEventSynchronize stop");

  float kernel_ms = 0.0F;
  check(cudaEventElapsedTime(&kernel_ms, start_event, stop_event), "cudaEventElapsedTime");

  check(cudaMemcpy(host_output.data(), device_output, bytes, cudaMemcpyDeviceToHost),
        "cudaMemcpy device to host");
  check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

  const auto end_to_end_end = std::chrono::steady_clock::now();
  const auto end_to_end_ms =
      std::chrono::duration<double, std::milli>(end_to_end_end - end_to_end_start).count();

  bool passed = true;
  for (std::size_t i = 0; i < elements; ++i) {
    const auto expected = host_input[i] + 1.0F;
    if (std::fabs(host_output[i] - expected) > 0.0001F) {
      passed = false;
      break;
    }
  }

  (void)cudaEventDestroy(start_event);
  (void)cudaEventDestroy(stop_event);
  (void)cudaFree(device_input);
  (void)cudaFree(device_output);

  SmokeResult result;
  result.device_index = device_index;
  result.elements = elements;
  result.kernel_elapsed_ms = kernel_ms;
  result.end_to_end_elapsed_ms = end_to_end_ms;
  result.passed = passed;
  return result;
}

HostToDeviceCopyResult measure_host_to_device_copy(int device_index, const void* source,
                                                   std::size_t bytes) {
  DeviceGuard guard(device_index);
  DeviceBuffer destination(bytes);

  HostToDeviceCopyOptions options;
  options.device_index = device_index;
  options.device_synchronize_after_copy = false;
  return measure_host_to_device_copy_into(destination, source, bytes, 0, options);
}

HostToDeviceCopyResult measure_host_to_device_copy_into(DeviceBuffer& destination,
                                                        const void* source, std::size_t bytes,
                                                        std::size_t destination_offset,
                                                        HostToDeviceCopyOptions options) {
  if (source == nullptr) {
    throw std::runtime_error("host-to-device source pointer cannot be null");
  }
  if (bytes == 0) {
    throw std::runtime_error("host-to-device byte count must be greater than zero");
  }
  if (destination_offset > destination.size_bytes() ||
      bytes > (destination.size_bytes() - destination_offset)) {
    throw std::runtime_error("host-to-device copy exceeds CUDA device buffer size");
  }
  if (destination.device_index() != options.device_index) {
    throw std::runtime_error("host-to-device destination device does not match copy options");
  }

  DeviceGuard guard(options.device_index);

  cudaEvent_t start_event{};
  cudaEvent_t stop_event{};
  check(cudaEventCreate(&start_event), "cudaEventCreate h2d copy start");
  check(cudaEventCreate(&stop_event), "cudaEventCreate h2d copy stop");

  check(cudaEventRecord(start_event), "cudaEventRecord h2d copy start");
  destination.copy_from_host_at_offset(source, bytes, destination_offset);
  check(cudaEventRecord(stop_event), "cudaEventRecord h2d copy stop");
  check(cudaEventSynchronize(stop_event), "cudaEventSynchronize h2d copy");
  if (options.device_synchronize_after_copy) {
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize h2d copy");
  }

  const auto ms = elapsed_ms(start_event, stop_event);
  (void)cudaEventDestroy(start_event);
  (void)cudaEventDestroy(stop_event);

  HostToDeviceCopyResult result;
  result.device_index = options.device_index;
  result.bytes = bytes;
  result.destination_offset = destination_offset;
  result.elapsed_ms = ms;
  result.gib_per_sec = gib_per_second(bytes, ms);
  return result;
}

CudaBenchResult run_cuda_bench(int device_index, std::size_t bytes, std::size_t repeat,
                               bool pinned_host) {
  if (bytes == 0) {
    throw std::runtime_error("CUDA bench byte count must be greater than zero");
  }
  if (repeat == 0) {
    throw std::runtime_error("CUDA bench repeat must be greater than zero");
  }

  DeviceGuard guard(device_index);

  const auto elements = std::max<std::size_t>(1, bytes / sizeof(float));
  const auto float_bytes = elements * sizeof(float);
  std::vector<float> pageable_input;
  std::vector<float> pageable_output;
  std::unique_ptr<PinnedHostBuffer> pinned_input;
  std::unique_ptr<PinnedHostBuffer> pinned_output;
  float* host_input = nullptr;
  float* host_output = nullptr;

  if (pinned_host) {
    pinned_input = std::make_unique<PinnedHostBuffer>(float_bytes);
    pinned_output = std::make_unique<PinnedHostBuffer>(float_bytes);
    host_input = static_cast<float*>(pinned_input->data());
    host_output = static_cast<float*>(pinned_output->data());
  } else {
    pageable_input.resize(elements);
    pageable_output.resize(elements);
    host_input = pageable_input.data();
    host_output = pageable_output.data();
  }

  for (std::size_t i = 0; i < elements; ++i) {
    host_input[i] = static_cast<float>(i % 251);
  }

  DeviceBuffer input(float_bytes);
  DeviceBuffer output(float_bytes);

  cudaEvent_t start_event{};
  cudaEvent_t stop_event{};
  check(cudaEventCreate(&start_event), "cudaEventCreate bench start");
  check(cudaEventCreate(&stop_event), "cudaEventCreate bench stop");

  constexpr int kBlockSize = 256;
  const auto grid_size = static_cast<int>((elements + kBlockSize - 1) / kBlockSize);

  TimingStats h2d;
  TimingStats d2h;
  TimingStats kernel;

  // Warm up the context, memory path, and kernel launch path outside measured repeats.
  input.copy_from_host(host_input, float_bytes);
  add_one_kernel<<<grid_size, kBlockSize>>>(static_cast<const float*>(input.data()),
                                            static_cast<float*>(output.data()), elements);
  check(cudaGetLastError(), "add_one_kernel warmup launch");
  output.copy_to_host(host_output, float_bytes);
  check(cudaDeviceSynchronize(), "cudaDeviceSynchronize warmup");

  for (std::size_t i = 0; i < repeat; ++i) {
    check(cudaEventRecord(start_event), "cudaEventRecord h2d start");
    input.copy_from_host(host_input, float_bytes);
    check(cudaEventRecord(stop_event), "cudaEventRecord h2d stop");
    check(cudaEventSynchronize(stop_event), "cudaEventSynchronize h2d");
    h2d.add(elapsed_ms(start_event, stop_event));

    check(cudaEventRecord(start_event), "cudaEventRecord kernel start");
    add_one_kernel<<<grid_size, kBlockSize>>>(static_cast<const float*>(input.data()),
                                              static_cast<float*>(output.data()), elements);
    check(cudaGetLastError(), "add_one_kernel bench launch");
    check(cudaEventRecord(stop_event), "cudaEventRecord kernel stop");
    check(cudaEventSynchronize(stop_event), "cudaEventSynchronize kernel");
    kernel.add(elapsed_ms(start_event, stop_event));

    check(cudaEventRecord(start_event), "cudaEventRecord d2h start");
    output.copy_to_host(host_output, float_bytes);
    check(cudaEventRecord(stop_event), "cudaEventRecord d2h stop");
    check(cudaEventSynchronize(stop_event), "cudaEventSynchronize d2h");
    d2h.add(elapsed_ms(start_event, stop_event));
  }

  bool passed = true;
  for (std::size_t i = 0; i < elements; ++i) {
    const auto expected = host_input[i] + 1.0F;
    if (std::fabs(host_output[i] - expected) > 0.0001F) {
      passed = false;
      break;
    }
  }

  (void)cudaEventDestroy(start_event);
  (void)cudaEventDestroy(stop_event);

  CudaBenchResult result;
  result.device_index = device_index;
  result.bytes = float_bytes;
  result.elements = elements;
  result.repeat = repeat;
  result.pinned_host = pinned_host;
  result.h2d_ms_avg = h2d.avg(repeat);
  result.h2d_ms_min = h2d.min_ms;
  result.h2d_ms_max = h2d.max_ms;
  result.d2h_ms_avg = d2h.avg(repeat);
  result.d2h_ms_min = d2h.min_ms;
  result.d2h_ms_max = d2h.max_ms;
  result.kernel_ms_avg = kernel.avg(repeat);
  result.kernel_ms_min = kernel.min_ms;
  result.kernel_ms_max = kernel.max_ms;
  result.h2d_gib_per_sec = gib_per_second(float_bytes, result.h2d_ms_avg);
  result.d2h_gib_per_sec = gib_per_second(float_bytes, result.d2h_ms_avg);
  result.passed = passed;
  return result;
}

}  // namespace cubulate::cuda
