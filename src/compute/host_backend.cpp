#include "cubulate/compute/backend_runtime.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cubulate::compute {
namespace {

void require_ok(const ValidationReport& report, const char* context) {
  if (!report.ok()) {
    throw std::invalid_argument(std::string(context) + ": " + report.debug_string());
  }
}

void require_range(const BufferRange& range, const BufferDesc& desc, const char* context) {
  require_ok(range.validate(desc), context);
}

void require_offset(std::uint64_t offset, std::uint64_t bytes, const BufferDesc& desc,
                    const char* context) {
  if (offset > desc.bytes || bytes > desc.bytes - offset) {
    throw std::out_of_range(std::string(context) + " exceeds buffer bounds");
  }
}

class HostBuffer final : public Buffer {
 public:
  explicit HostBuffer(BufferDesc desc) : desc_(std::move(desc)), bytes_(to_size(desc_.bytes)) {
    if (desc_.zero_initialized) {
      std::fill(bytes_.begin(), bytes_.end(), std::byte{0});
    }
  }

  [[nodiscard]] const BufferDesc& desc() const noexcept override { return desc_; }
  [[nodiscard]] std::uintptr_t native_handle() const noexcept override {
    return reinterpret_cast<std::uintptr_t>(bytes_.data());
  }

  [[nodiscard]] std::byte* data() noexcept { return bytes_.data(); }
  [[nodiscard]] const std::byte* data() const noexcept { return bytes_.data(); }

 private:
  static std::size_t to_size(std::uint64_t bytes) {
    if (bytes > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
      throw std::length_error("host buffer is too large for this platform");
    }
    return static_cast<std::size_t>(bytes);
  }

  BufferDesc desc_;
  std::vector<std::byte> bytes_;
};

class HostStream final : public Stream {
 public:
  explicit HostStream(std::uintptr_t native_handle = 0) : native_handle_(native_handle) {}

  [[nodiscard]] BackendKind backend_kind() const noexcept override { return BackendKind::cpu; }
  [[nodiscard]] std::uintptr_t native_handle() const noexcept override {
    return native_handle_ != 0 ? native_handle_ : reinterpret_cast<std::uintptr_t>(this);
  }

 private:
  std::uintptr_t native_handle_{};
};

class HostEvent final : public Event {
 public:
  [[nodiscard]] BackendKind backend_kind() const noexcept override { return BackendKind::cpu; }
  [[nodiscard]] std::uintptr_t native_handle() const noexcept override {
    return reinterpret_cast<std::uintptr_t>(this);
  }
  [[nodiscard]] bool complete() const noexcept override { return complete_; }
  void mark_complete() noexcept { complete_ = true; }

 private:
  bool complete_ = false;
};

class HostGraph final : public Graph {
 public:
  explicit HostGraph(std::string key) : key_(std::move(key)) {}

  [[nodiscard]] BackendKind backend_kind() const noexcept override { return BackendKind::cpu; }
  [[nodiscard]] std::string_view key() const noexcept override { return key_; }
  [[nodiscard]] bool executable() const noexcept override { return true; }

 private:
  std::string key_;
};

class HostBackend final : public Backend {
 public:
  explicit HostBackend(PhysicalDevice device) : device_(std::move(device)) {
    if (device_.id.backend == BackendKind::unknown) {
      device_.id = DeviceId{BackendKind::cpu, 0, "host", "generic"};
    }
    if (device_.id.backend != BackendKind::cpu) {
      throw std::invalid_argument("host backend requires a CPU device descriptor");
    }
    if (device_.name.empty()) {
      device_.name = "Cubulate host reference";
    }
    if (device_.capabilities.memory_alignment_bytes == 0) {
      device_.capabilities.memory_alignment_bytes = alignof(std::max_align_t);
    }
  }

  [[nodiscard]] BackendKind kind() const noexcept override { return BackendKind::cpu; }
  [[nodiscard]] const PhysicalDevice& device() const noexcept override { return device_; }

  [[nodiscard]] std::unique_ptr<Buffer> allocate(const BufferDesc& desc) override {
    auto normalized = desc;
    if (normalized.device.backend == BackendKind::unknown) {
      normalized.device = device_.id;
    }
    require_ok(normalized.validate(), "host allocation");
    if (normalized.device != device_.id) {
      throw std::invalid_argument("host allocation targets a different device");
    }
    return std::make_unique<HostBuffer>(std::move(normalized));
  }

  [[nodiscard]] std::unique_ptr<Stream> create_stream() override {
    return std::make_unique<HostStream>();
  }

  [[nodiscard]] std::unique_ptr<Stream> wrap_stream(std::uintptr_t native_handle) override {
    if (native_handle == 0) {
      throw std::invalid_argument("host wrapped stream handle must not be zero");
    }
    return std::make_unique<HostStream>(native_handle);
  }

  [[nodiscard]] std::unique_ptr<Event> create_event() override {
    return std::make_unique<HostEvent>();
  }

  [[nodiscard]] std::unique_ptr<Graph> create_graph(std::string key) override {
    if (key.empty()) {
      throw std::invalid_argument("host graph key must not be empty");
    }
    return std::make_unique<HostGraph>(std::move(key));
  }

  void begin_graph_capture(Graph& graph, Stream& stream) override {
    require_stream(stream);
    require_graph(graph);
  }

  void end_graph_capture(Graph& graph, Stream& stream) override {
    require_stream(stream);
    require_graph(graph);
  }

  void launch_graph(Graph& graph, Stream& stream) override {
    require_stream(stream);
    require_graph(graph);
  }

  void upload(Buffer& destination, const void* source, std::uint64_t bytes,
              std::uint64_t destination_offset, Stream& stream) override {
    require_stream(stream);
    if (source == nullptr && bytes != 0) {
      throw std::invalid_argument("host upload source must not be null");
    }
    auto& destination_buffer = require_buffer(destination, "host upload destination");
    require_offset(destination_offset, bytes, destination_buffer.desc(), "host upload");
    std::memcpy(destination_buffer.data() + destination_offset, source,
                static_cast<std::size_t>(bytes));
  }

  void download(const Buffer& source, void* destination, std::uint64_t bytes,
                std::uint64_t source_offset, Stream& stream) override {
    require_stream(stream);
    if (destination == nullptr && bytes != 0) {
      throw std::invalid_argument("host download destination must not be null");
    }
    const auto& source_buffer = require_buffer(source, "host download source");
    require_offset(source_offset, bytes, source_buffer.desc(), "host download");
    std::memcpy(destination, source_buffer.data() + source_offset, static_cast<std::size_t>(bytes));
  }

  void copy(Buffer& destination, const Buffer& source, const BufferRange& source_range,
            std::uint64_t destination_offset, Stream& stream) override {
    require_stream(stream);
    auto& destination_buffer = require_buffer(destination, "host copy destination");
    const auto& source_buffer = require_buffer(source, "host copy source");
    require_range(source_range, source_buffer.desc(), "host copy source range");
    require_offset(destination_offset, source_range.size_bytes, destination_buffer.desc(),
                  "host copy destination");
    std::memmove(destination_buffer.data() + destination_offset,
                 source_buffer.data() + source_range.offset_bytes,
                 static_cast<std::size_t>(source_range.size_bytes));
  }

  void fill(Buffer& destination, std::uint8_t value, const BufferRange& range,
            Stream& stream) override {
    require_stream(stream);
    auto& destination_buffer = require_buffer(destination, "host fill destination");
    require_range(range, destination_buffer.desc(), "host fill range");
    std::fill_n(destination_buffer.data() + range.offset_bytes,
               static_cast<std::size_t>(range.size_bytes), std::byte{value});
  }

  void record(Event& event, Stream& stream) override {
    require_stream(stream);
    auto* host_event = dynamic_cast<HostEvent*>(&event);
    if (host_event == nullptr) {
      throw std::invalid_argument("host backend cannot record a foreign event");
    }
    host_event->mark_complete();
  }

  void wait(Event& event, Stream& stream) override {
    require_stream(stream);
    auto* host_event = dynamic_cast<HostEvent*>(&event);
    if (host_event == nullptr) {
      throw std::invalid_argument("host backend cannot wait on a foreign event");
    }
    if (!host_event->complete()) {
      throw std::runtime_error("host event has not been recorded");
    }
  }

  void synchronize(Stream& stream) override { require_stream(stream); }

 private:
  static void require_stream(const Stream& stream) {
    if (stream.backend_kind() != BackendKind::cpu) {
      throw std::invalid_argument("host backend received a foreign stream");
    }
  }

  static void require_graph(const Graph& graph) {
    if (graph.backend_kind() != BackendKind::cpu || !graph.executable()) {
      throw std::invalid_argument("host backend received a non-executable graph");
    }
    if (dynamic_cast<const HostGraph*>(&graph) == nullptr) {
      throw std::invalid_argument("host backend received a foreign graph");
    }
  }

  static HostBuffer& require_buffer(Buffer& buffer, const char* context) {
    auto* host_buffer = dynamic_cast<HostBuffer*>(&buffer);
    if (host_buffer == nullptr) {
      throw std::invalid_argument(std::string(context) + " is not a host buffer");
    }
    return *host_buffer;
  }

  static const HostBuffer& require_buffer(const Buffer& buffer, const char* context) {
    auto* host_buffer = dynamic_cast<const HostBuffer*>(&buffer);
    if (host_buffer == nullptr) {
      throw std::invalid_argument(std::string(context) + " is not a host buffer");
    }
    return *host_buffer;
  }

  PhysicalDevice device_;
};

}  // namespace

ValidationReport BufferRange::validate(const BufferDesc& buffer) const {
  ValidationReport report;
  if (offset_bytes > buffer.bytes || size_bytes > buffer.bytes - offset_bytes) {
    report.errors.emplace_back("buffer range exceeds buffer bytes");
  }
  return report;
}

std::unique_ptr<Backend> make_host_backend(PhysicalDevice device) {
  return std::make_unique<HostBackend>(std::move(device));
}

}  // namespace cubulate::compute
