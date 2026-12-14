#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "cubulate/compute/backend.hpp"

namespace cubulate::compute {

struct BufferRange {
  std::uint64_t offset_bytes{};
  std::uint64_t size_bytes{};

  [[nodiscard]] ValidationReport validate(const BufferDesc& buffer) const;
};

class Buffer {
 public:
  virtual ~Buffer() = default;

  [[nodiscard]] virtual const BufferDesc& desc() const noexcept = 0;
  // Native handles remain opaque at this boundary.  A backend may return zero
  // when its allocation has no public integer handle.
  [[nodiscard]] virtual std::uintptr_t native_handle() const noexcept = 0;
};

class Stream {
 public:
  virtual ~Stream() = default;

  [[nodiscard]] virtual BackendKind backend_kind() const noexcept = 0;
  [[nodiscard]] virtual std::uintptr_t native_handle() const noexcept = 0;
};

class Event {
 public:
  virtual ~Event() = default;

  [[nodiscard]] virtual BackendKind backend_kind() const noexcept = 0;
  [[nodiscard]] virtual std::uintptr_t native_handle() const noexcept = 0;
  [[nodiscard]] virtual bool complete() const noexcept = 0;
};

class Graph {
 public:
  virtual ~Graph() = default;

  [[nodiscard]] virtual BackendKind backend_kind() const noexcept = 0;
  [[nodiscard]] virtual std::string_view key() const noexcept = 0;
  [[nodiscard]] virtual bool executable() const noexcept = 0;
};

class Backend {
 public:
  virtual ~Backend() = default;

  [[nodiscard]] virtual BackendKind kind() const noexcept = 0;
  [[nodiscard]] virtual const PhysicalDevice& device() const noexcept = 0;

  [[nodiscard]] virtual std::unique_ptr<Buffer> allocate(const BufferDesc& desc) = 0;
  [[nodiscard]] virtual std::unique_ptr<Stream> create_stream() = 0;
  // Wrap an externally owned native stream without taking ownership of its
  // lifetime. Runtime integrations use this when a legacy executor already
  // submits work to a backend-native stream and graph capture must use the
  // same stream.
  [[nodiscard]] virtual std::unique_ptr<Stream> wrap_stream(std::uintptr_t native_handle) = 0;
  [[nodiscard]] virtual std::unique_ptr<Event> create_event() = 0;
  [[nodiscard]] virtual std::unique_ptr<Graph> create_graph(std::string key) = 0;

  // Graph lifecycle is part of the backend SPI.  The caller owns the
  // operations recorded between begin/end; the backend owns capture,
  // instantiation, and launch details for its native graph implementation.
  virtual void begin_graph_capture(Graph& graph, Stream& stream) = 0;
  virtual void end_graph_capture(Graph& graph, Stream& stream) = 0;
  virtual void launch_graph(Graph& graph, Stream& stream) = 0;

  virtual void upload(Buffer& destination, const void* source, std::uint64_t bytes,
                      std::uint64_t destination_offset, Stream& stream) = 0;
  virtual void download(const Buffer& source, void* destination, std::uint64_t bytes,
                        std::uint64_t source_offset, Stream& stream) = 0;
  virtual void copy(Buffer& destination, const Buffer& source, const BufferRange& source_range,
                    std::uint64_t destination_offset, Stream& stream) = 0;
  virtual void fill(Buffer& destination, std::uint8_t value, const BufferRange& range,
                    Stream& stream) = 0;
  virtual void record(Event& event, Stream& stream) = 0;
  virtual void wait(Event& event, Stream& stream) = 0;
  virtual void synchronize(Stream& stream) = 0;
};

// A deterministic host implementation used by contract tests and CPU-only
// tooling.  It is also the reference for ownership and bounds semantics that
// native CUDA/HIP implementations must preserve.
[[nodiscard]] std::unique_ptr<Backend> make_host_backend(PhysicalDevice device = {});

// CUDA discovery and the native wrapper are compiled only into the CUDA
// backend target.  Keeping the declarations here lets runtime/planner code
// depend on the backend contract without including CUDA headers.
[[nodiscard]] std::vector<PhysicalDevice> discover_cuda_devices();
[[nodiscard]] std::unique_ptr<Backend> make_cuda_backend(PhysicalDevice device);

}  // namespace cubulate::compute
