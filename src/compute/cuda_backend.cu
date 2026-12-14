#include "cubulate/compute/backend_runtime.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace cubulate::compute {
namespace {

void check_cuda(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(status));
  }
}

class DeviceScope final {
 public:
  explicit DeviceScope(int device) {
    check_cuda(cudaGetDevice(&previous_), "cudaGetDevice");
    if (previous_ != device) {
      check_cuda(cudaSetDevice(device), "cudaSetDevice");
      switched_ = true;
    }
  }

  ~DeviceScope() {
    if (switched_) {
      (void)cudaSetDevice(previous_);
    }
  }

  DeviceScope(const DeviceScope&) = delete;
  DeviceScope& operator=(const DeviceScope&) = delete;

 private:
  int previous_{};
  bool switched_{};
};

bool targets_same_device(const DeviceId& requested, const DeviceId& actual) noexcept {
  if (requested.backend != actual.backend || requested.ordinal != actual.ordinal) {
    return false;
  }
  if (!requested.uuid.empty() && !actual.uuid.empty() && requested.uuid != actual.uuid) {
    return false;
  }
  return requested.architecture.empty() || actual.architecture.empty() ||
         requested.architecture == actual.architecture;
}

std::string version_string(int version) {
  if (version <= 0) {
    return {};
  }
  return std::to_string(version / 1000) + "." + std::to_string((version % 1000) / 10);
}

std::string uuid_string(const cudaUUID_t& uuid, int ordinal) {
  std::ostringstream output;
  output << std::hex << std::setfill('0');
  for (const auto byte : uuid.bytes) {
    output << std::setw(2) << (static_cast<unsigned int>(static_cast<unsigned char>(byte)));
  }
  const auto result = output.str();
  return result.empty() ? "cuda-" + std::to_string(ordinal) : result;
}

int device_attribute(cudaDeviceAttr attribute, int device) noexcept {
  int value = 0;
  if (cudaDeviceGetAttribute(&value, attribute, device) != cudaSuccess) {
    return 0;
  }
  return value;
}

class CudaBuffer final : public Buffer {
 public:
  CudaBuffer(BufferDesc desc, int device) : desc_(std::move(desc)), device_(device) {
    DeviceScope scope(device_);
    check_cuda(cudaMalloc(&data_, static_cast<std::size_t>(desc_.bytes)), "cudaMalloc backend buffer");
    if (desc_.zero_initialized) {
      check_cuda(cudaMemset(data_, 0, static_cast<std::size_t>(desc_.bytes)),
                  "cudaMemset backend buffer");
    }
  }

  ~CudaBuffer() override {
    if (data_ != nullptr) {
      try {
        DeviceScope scope(device_);
        (void)cudaFree(data_);
      } catch (...) {
        // Destructors cannot report CUDA teardown errors.
      }
    }
  }

  CudaBuffer(const CudaBuffer&) = delete;
  CudaBuffer& operator=(const CudaBuffer&) = delete;

  [[nodiscard]] const BufferDesc& desc() const noexcept override { return desc_; }
  [[nodiscard]] std::uintptr_t native_handle() const noexcept override {
    return reinterpret_cast<std::uintptr_t>(data_);
  }
  [[nodiscard]] void* data() const noexcept { return data_; }
  [[nodiscard]] int device_index() const noexcept { return device_; }

 private:
  BufferDesc desc_;
  int device_{};
  void* data_{};
};

class CudaStream final : public Stream {
 public:
  explicit CudaStream(int device) : device_(device) {
    DeviceScope scope(device_);
    check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
               "cudaStreamCreateWithFlags");
  }

  CudaStream(int device, cudaStream_t stream, bool owns_stream)
      : device_(device), stream_(stream), owns_stream_(owns_stream) {
    if (stream_ == nullptr) {
      throw std::invalid_argument("CUDA wrapped stream handle must not be null");
    }
  }

  ~CudaStream() override {
    if (owns_stream_ && stream_ != nullptr) {
      try {
        DeviceScope scope(device_);
        (void)cudaStreamDestroy(stream_);
      } catch (...) {
      }
    }
  }

  CudaStream(const CudaStream&) = delete;
  CudaStream& operator=(const CudaStream&) = delete;

  [[nodiscard]] BackendKind backend_kind() const noexcept override { return BackendKind::cuda; }
  [[nodiscard]] std::uintptr_t native_handle() const noexcept override {
    return reinterpret_cast<std::uintptr_t>(stream_);
  }
  [[nodiscard]] cudaStream_t native_stream() const noexcept { return stream_; }
  [[nodiscard]] int device_index() const noexcept { return device_; }

 private:
  int device_{};
  cudaStream_t stream_{};
  bool owns_stream_{true};
};

class CudaEvent final : public Event {
 public:
  explicit CudaEvent(int device) : device_(device) {
    DeviceScope scope(device_);
    check_cuda(cudaEventCreateWithFlags(&event_, cudaEventDisableTiming),
               "cudaEventCreateWithFlags");
  }

  ~CudaEvent() override {
    if (event_ != nullptr) {
      try {
        DeviceScope scope(device_);
        (void)cudaEventDestroy(event_);
      } catch (...) {
      }
    }
  }

  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;

  [[nodiscard]] BackendKind backend_kind() const noexcept override { return BackendKind::cuda; }
  [[nodiscard]] std::uintptr_t native_handle() const noexcept override {
    return reinterpret_cast<std::uintptr_t>(event_);
  }
  [[nodiscard]] bool complete() const noexcept override {
    const auto status = cudaEventQuery(event_);
    return status == cudaSuccess;
  }
  [[nodiscard]] cudaEvent_t native_event() const noexcept { return event_; }
  [[nodiscard]] int device_index() const noexcept { return device_; }

 private:
  int device_{};
  cudaEvent_t event_{};
};

class CudaGraph final : public Graph {
 public:
  CudaGraph(std::string key, int device) : key_(std::move(key)), device_(device) {}

  ~CudaGraph() override {
    try {
      DeviceScope scope(device_);
      if (exec_ != nullptr) {
        (void)cudaGraphExecDestroy(exec_);
      }
      if (graph_ != nullptr) {
        (void)cudaGraphDestroy(graph_);
      }
    } catch (...) {
    }
  }

  CudaGraph(const CudaGraph&) = delete;
  CudaGraph& operator=(const CudaGraph&) = delete;

  [[nodiscard]] BackendKind backend_kind() const noexcept override { return BackendKind::cuda; }
  [[nodiscard]] std::string_view key() const noexcept override { return key_; }
  [[nodiscard]] bool executable() const noexcept override { return exec_ != nullptr; }

  void begin_capture(cudaStream_t stream) {
    if (capturing_) {
      throw std::logic_error("CUDA graph capture is already active");
    }
    if (exec_ != nullptr || graph_ != nullptr) {
      throw std::logic_error("CUDA graph cannot be captured more than once");
    }
    check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
               "cudaStreamBeginCapture");
    capturing_ = true;
  }

  void end_capture(cudaStream_t stream) {
    if (!capturing_) {
      throw std::logic_error("CUDA graph capture is not active");
    }
    cudaGraph_t captured = nullptr;
    try {
      check_cuda(cudaStreamEndCapture(stream, &captured), "cudaStreamEndCapture");
      if (captured == nullptr) {
        throw std::runtime_error("cudaStreamEndCapture returned no graph");
      }
      cudaGraphExec_t executable = nullptr;
      check_cuda(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0),
                 "cudaGraphInstantiate");
      graph_ = captured;
      exec_ = executable;
      capturing_ = false;
    } catch (...) {
      if (captured != nullptr) {
        (void)cudaGraphDestroy(captured);
      }
      capturing_ = false;
      throw;
    }
  }

  void launch(cudaStream_t stream) const {
    if (exec_ == nullptr) {
      throw std::logic_error("CUDA graph is not executable");
    }
    check_cuda(cudaGraphLaunch(exec_, stream), "cudaGraphLaunch backend graph");
  }

  [[nodiscard]] int device_index() const noexcept { return device_; }

 private:
  std::string key_;
  int device_{};
  cudaGraph_t graph_{};
  cudaGraphExec_t exec_{};
  bool capturing_{};
};

class CudaBackend final : public Backend {
 public:
  explicit CudaBackend(PhysicalDevice device) : device_(std::move(device)) {
    if (device_.id.backend != BackendKind::cuda) {
      throw std::invalid_argument("CUDA backend requires a CUDA device descriptor");
    }
    DeviceScope scope(static_cast<int>(device_.id.ordinal));
  }

  [[nodiscard]] BackendKind kind() const noexcept override { return BackendKind::cuda; }
  [[nodiscard]] const PhysicalDevice& device() const noexcept override { return device_; }

  [[nodiscard]] std::unique_ptr<Buffer> allocate(const BufferDesc& desc) override {
    auto normalized = desc;
    if (normalized.device.backend == BackendKind::unknown) {
      normalized.device = device_.id;
    }
    if (!targets_same_device(normalized.device, device_.id)) {
      throw std::invalid_argument("CUDA allocation targets a different device");
    }
    if (normalized.memory_kind != MemoryKind::device_local) {
      throw std::invalid_argument("Phase 1 CUDA backend only supports device_local buffers");
    }
    const auto report = normalized.validate();
    if (!report.ok()) {
      throw std::invalid_argument("CUDA allocation: " + report.debug_string());
    }
    return std::make_unique<CudaBuffer>(std::move(normalized), static_cast<int>(device_.id.ordinal));
  }

  [[nodiscard]] std::unique_ptr<Stream> create_stream() override {
    return std::make_unique<CudaStream>(static_cast<int>(device_.id.ordinal));
  }

  [[nodiscard]] std::unique_ptr<Stream> wrap_stream(std::uintptr_t native_handle) override {
    if (native_handle == 0) {
      throw std::invalid_argument("CUDA wrapped stream handle must not be zero");
    }
    return std::make_unique<CudaStream>(static_cast<int>(device_.id.ordinal),
                                        reinterpret_cast<cudaStream_t>(native_handle), false);
  }

  [[nodiscard]] std::unique_ptr<Event> create_event() override {
    return std::make_unique<CudaEvent>(static_cast<int>(device_.id.ordinal));
  }

  [[nodiscard]] std::unique_ptr<Graph> create_graph(std::string key) override {
    if (key.empty()) {
      throw std::invalid_argument("CUDA graph key must not be empty");
    }
    return std::make_unique<CudaGraph>(std::move(key), static_cast<int>(device_.id.ordinal));
  }

  void begin_graph_capture(Graph& graph, Stream& stream) override {
    auto& cuda_graph = require_graph(graph);
    auto& cuda_stream = require_stream(stream);
    DeviceScope scope(cuda_stream.device_index());
    cuda_graph.begin_capture(cuda_stream.native_stream());
  }

  void end_graph_capture(Graph& graph, Stream& stream) override {
    auto& cuda_graph = require_graph(graph);
    auto& cuda_stream = require_stream(stream);
    DeviceScope scope(cuda_stream.device_index());
    cuda_graph.end_capture(cuda_stream.native_stream());
  }

  void launch_graph(Graph& graph, Stream& stream) override {
    auto& cuda_graph = require_graph(graph);
    auto& cuda_stream = require_stream(stream);
    DeviceScope scope(cuda_stream.device_index());
    cuda_graph.launch(cuda_stream.native_stream());
  }

  void upload(Buffer& destination, const void* source, std::uint64_t bytes,
              std::uint64_t destination_offset, Stream& stream) override {
    auto& destination_buffer = require_buffer(destination, "CUDA upload destination");
    auto& cuda_stream = require_stream(stream);
    require_pointer(source, bytes, "CUDA upload source");
    require_offset(destination_offset, bytes, destination_buffer.desc(), "CUDA upload");
    DeviceScope scope(destination_buffer.device_index());
    check_cuda(cudaMemcpyAsync(static_cast<char*>(destination_buffer.data()) + destination_offset,
                               source, static_cast<std::size_t>(bytes), cudaMemcpyHostToDevice,
                               cuda_stream.native_stream()),
               "cudaMemcpyAsync host-to-device");
  }

  void download(const Buffer& source, void* destination, std::uint64_t bytes,
                std::uint64_t source_offset, Stream& stream) override {
    const auto& source_buffer = require_buffer(source, "CUDA download source");
    auto& cuda_stream = require_stream(stream);
    require_pointer(destination, bytes, "CUDA download destination");
    require_offset(source_offset, bytes, source_buffer.desc(), "CUDA download");
    DeviceScope scope(source_buffer.device_index());
    check_cuda(cudaMemcpyAsync(destination,
                               static_cast<const char*>(source_buffer.data()) + source_offset,
                               static_cast<std::size_t>(bytes), cudaMemcpyDeviceToHost,
                               cuda_stream.native_stream()),
               "cudaMemcpyAsync device-to-host");
  }

  void copy(Buffer& destination, const Buffer& source, const BufferRange& source_range,
            std::uint64_t destination_offset, Stream& stream) override {
    auto& destination_buffer = require_buffer(destination, "CUDA copy destination");
    const auto& source_buffer = require_buffer(source, "CUDA copy source");
    auto& cuda_stream = require_stream(stream);
    require_range(source_range, source_buffer.desc(), "CUDA copy source range");
    require_offset(destination_offset, source_range.size_bytes, destination_buffer.desc(),
                   "CUDA copy destination");
    if (destination_buffer.device_index() != source_buffer.device_index()) {
      throw std::invalid_argument("Phase 1 CUDA copy requires buffers on the same device");
    }
    DeviceScope scope(destination_buffer.device_index());
    check_cuda(cudaMemcpyAsync(static_cast<char*>(destination_buffer.data()) + destination_offset,
                               static_cast<const char*>(source_buffer.data()) +
                                   source_range.offset_bytes,
                               static_cast<std::size_t>(source_range.size_bytes),
                               cudaMemcpyDeviceToDevice, cuda_stream.native_stream()),
               "cudaMemcpyAsync device-to-device");
  }

  void fill(Buffer& destination, std::uint8_t value, const BufferRange& range,
            Stream& stream) override {
    auto& destination_buffer = require_buffer(destination, "CUDA fill destination");
    auto& cuda_stream = require_stream(stream);
    require_range(range, destination_buffer.desc(), "CUDA fill range");
    DeviceScope scope(destination_buffer.device_index());
    check_cuda(cudaMemsetAsync(static_cast<char*>(destination_buffer.data()) + range.offset_bytes,
                               static_cast<int>(value), static_cast<std::size_t>(range.size_bytes),
                               cuda_stream.native_stream()),
               "cudaMemsetAsync");
  }

  void record(Event& event, Stream& stream) override {
    auto& cuda_event = require_event(event);
    auto& cuda_stream = require_stream(stream);
    require_same_device(cuda_event.device_index(), cuda_stream.device_index(),
                        "CUDA event/stream");
    DeviceScope scope(cuda_event.device_index());
    check_cuda(cudaEventRecord(cuda_event.native_event(), cuda_stream.native_stream()),
               "cudaEventRecord");
  }

  void wait(Event& event, Stream& stream) override {
    auto& cuda_event = require_event(event);
    auto& cuda_stream = require_stream(stream);
    require_same_device(cuda_event.device_index(), cuda_stream.device_index(),
                        "CUDA event/stream");
    DeviceScope scope(cuda_event.device_index());
    check_cuda(cudaStreamWaitEvent(cuda_stream.native_stream(), cuda_event.native_event(), 0),
               "cudaStreamWaitEvent");
  }

  void synchronize(Stream& stream) override {
    auto& cuda_stream = require_stream(stream);
    DeviceScope scope(cuda_stream.device_index());
    check_cuda(cudaStreamSynchronize(cuda_stream.native_stream()), "cudaStreamSynchronize");
  }

 private:
  static void require_pointer(const void* pointer, std::uint64_t bytes, const char* context) {
    if (pointer == nullptr && bytes != 0) {
      throw std::invalid_argument(std::string(context) + " must not be null");
    }
  }

  static void require_offset(std::uint64_t offset, std::uint64_t bytes, const BufferDesc& desc,
                             const char* context) {
    if (offset > desc.bytes || bytes > desc.bytes - offset) {
      throw std::out_of_range(std::string(context) + " exceeds buffer bounds");
    }
  }

  static void require_range(const BufferRange& range, const BufferDesc& desc,
                            const char* context) {
    const auto report = range.validate(desc);
    if (!report.ok()) {
      throw std::out_of_range(std::string(context) + ": " + report.debug_string());
    }
  }

  CudaStream& require_stream(Stream& stream) const {
    auto* cuda_stream = dynamic_cast<CudaStream*>(&stream);
    if (cuda_stream == nullptr) {
      throw std::invalid_argument("CUDA backend received a foreign stream");
    }
    require_same_device(cuda_stream->device_index(), static_cast<int>(device_.id.ordinal),
                        "CUDA stream");
    return *cuda_stream;
  }

  CudaEvent& require_event(Event& event) const {
    auto* cuda_event = dynamic_cast<CudaEvent*>(&event);
    if (cuda_event == nullptr) {
      throw std::invalid_argument("CUDA backend received a foreign event");
    }
    require_same_device(cuda_event->device_index(), static_cast<int>(device_.id.ordinal),
                        "CUDA event");
    return *cuda_event;
  }

  CudaGraph& require_graph(Graph& graph) const {
    auto* cuda_graph = dynamic_cast<CudaGraph*>(&graph);
    if (cuda_graph == nullptr) {
      throw std::invalid_argument("CUDA backend received a foreign graph");
    }
    require_same_device(cuda_graph->device_index(), static_cast<int>(device_.id.ordinal),
                        "CUDA graph");
    return *cuda_graph;
  }

  CudaBuffer& require_buffer(Buffer& buffer, const char* context) const {
    auto* cuda_buffer = dynamic_cast<CudaBuffer*>(&buffer);
    if (cuda_buffer == nullptr) {
      throw std::invalid_argument(std::string(context) + " is not a CUDA buffer");
    }
    require_same_device(cuda_buffer->device_index(), static_cast<int>(device_.id.ordinal),
                        "CUDA buffer");
    return *cuda_buffer;
  }

  const CudaBuffer& require_buffer(const Buffer& buffer, const char* context) const {
    auto* cuda_buffer = dynamic_cast<const CudaBuffer*>(&buffer);
    if (cuda_buffer == nullptr) {
      throw std::invalid_argument(std::string(context) + " is not a CUDA buffer");
    }
    require_same_device(cuda_buffer->device_index(), static_cast<int>(device_.id.ordinal),
                        "CUDA buffer");
    return *cuda_buffer;
  }

  static void require_same_device(int left, int right, const char* context) {
    if (left != right) {
      throw std::invalid_argument(std::string(context) + " belongs to a different device");
    }
  }

  PhysicalDevice device_;
};

}  // namespace

std::vector<PhysicalDevice> discover_cuda_devices() {
  int count = 0;
  check_cuda(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
  int runtime_version = 0;
  int driver_version = 0;
  check_cuda(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion");
  check_cuda(cudaDriverGetVersion(&driver_version), "cudaDriverGetVersion");

  std::vector<PhysicalDevice> devices;
  devices.reserve(static_cast<std::size_t>(count));
  for (int index = 0; index < count; ++index) {
    DeviceScope scope(index);
    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, index), "cudaGetDeviceProperties");

    std::size_t free_memory = 0;
    std::size_t total_memory = 0;
    check_cuda(cudaMemGetInfo(&free_memory, &total_memory), "cudaMemGetInfo");

    // cudaDeviceProp::uuid is available in the CUDA runtime API versions
    // supported by the current build, so discovery does not require a newer
    // cudaDeviceGetUuid entry point.
    const auto uuid_value = uuid_string(properties.uuid, index);
    const auto architecture =
        "sm" + std::to_string(properties.major) + std::to_string(properties.minor);

    HardwareCapabilities capabilities;
    capabilities.global_memory_bytes = static_cast<std::uint64_t>(total_memory);
    capabilities.max_allocation_bytes = capabilities.global_memory_bytes;
    capabilities.max_shared_memory_bytes =
        static_cast<std::uint64_t>(properties.sharedMemPerBlock);
    capabilities.memory_alignment_bytes = 256;
    capabilities.subgroup_size = static_cast<std::uint32_t>(properties.warpSize);
    capabilities.max_workgroup_threads =
        static_cast<std::uint32_t>(properties.maxThreadsPerBlock);
    capabilities.fp16 = properties.major >= 5;
    capabilities.bf16 = properties.major >= 8;
    capabilities.tf32 = properties.major >= 8;
    capabilities.int8_dot = properties.major >= 6;
    capabilities.int4_dot = properties.major >= 7;
    capabilities.tensor_cores = properties.major >= 7;
    capabilities.matrix_cores = capabilities.tensor_cores;
    capabilities.async_alloc = device_attribute(cudaDevAttrMemoryPoolsSupported, index) != 0;
    capabilities.graph_capture = runtime_version >= 10000;
    capabilities.concurrent_kernels = properties.concurrentKernels != 0;
    capabilities.unified_addressing = properties.unifiedAddressing != 0;
    capabilities.managed_memory = properties.managedMemory != 0;
    for (int peer = 0; peer < count; ++peer) {
      if (peer == index) {
        continue;
      }
      int can_access = 0;
      if (cudaDeviceCanAccessPeer(&can_access, index, peer) == cudaSuccess && can_access != 0) {
        capabilities.peer_access = true;
        break;
      }
    }

    PhysicalDevice device;
    device.id = DeviceId{BackendKind::cuda, static_cast<std::uint32_t>(index), uuid_value,
                         architecture};
    device.name = properties.name;
    device.driver_version = version_string(driver_version);
    device.runtime_version = version_string(runtime_version);
    device.capabilities = capabilities;
    device.free_memory_bytes = static_cast<std::uint64_t>(free_memory);
    device.compute_units = static_cast<std::uint32_t>(properties.multiProcessorCount);
    devices.push_back(std::move(device));
  }
  return devices;
}

std::unique_ptr<Backend> make_cuda_backend(PhysicalDevice device) {
  return std::make_unique<CudaBackend>(std::move(device));
}

}  // namespace cubulate::compute
