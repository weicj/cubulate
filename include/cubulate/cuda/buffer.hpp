#pragma once

#include <cstddef>
#include <cstdint>

namespace cubulate::cuda {

class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t bytes);
  DeviceBuffer(std::size_t bytes, int device_index);
  ~DeviceBuffer();

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept;
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

  [[nodiscard]] void* data() noexcept;
  [[nodiscard]] const void* data() const noexcept;
  [[nodiscard]] std::size_t size_bytes() const noexcept;
  [[nodiscard]] int device_index() const noexcept;

  void copy_from_host(const void* source, std::size_t bytes);
  void copy_from_host_at_offset(const void* source, std::size_t bytes,
                                std::size_t destination_offset);
  void copy_to_host(void* destination, std::size_t bytes) const;
  void copy_from_device(const DeviceBuffer& source, std::size_t bytes);
  void copy_from_device_at_offset(const DeviceBuffer& source, std::size_t bytes,
                                  std::size_t source_offset,
                                  std::size_t destination_offset);
  void fill_zero();

 private:
  void release() noexcept;

  void* data_{nullptr};
  std::size_t size_bytes_{};
  int device_index_{-1};
  bool stream_ordered_allocation_{};
};

class PinnedHostBuffer {
 public:
  explicit PinnedHostBuffer(std::size_t bytes);
  ~PinnedHostBuffer();

  PinnedHostBuffer(const PinnedHostBuffer&) = delete;
  PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

  PinnedHostBuffer(PinnedHostBuffer&& other) noexcept;
  PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept;

  [[nodiscard]] void* data() noexcept;
  [[nodiscard]] const void* data() const noexcept;
  [[nodiscard]] std::size_t size_bytes() const noexcept;

 private:
  void release() noexcept;

  void* data_{nullptr};
  std::size_t size_bytes_{};
};

}  // namespace cubulate::cuda
