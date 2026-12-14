#pragma once

#include <cstddef>
#include <memory>

#include "cubulate/cuda/buffer.hpp"

namespace cubulate::runtime {

// Owns a device-to-device copy of one mutable request buffer. It deliberately
// does not retain a raw pointer to the source, so a request may be restored
// only into an explicitly supplied destination with matching geometry/device.
class CudaDeviceBufferSnapshot final {
 public:
  CudaDeviceBufferSnapshot() = default;
  CudaDeviceBufferSnapshot(const cubulate::cuda::DeviceBuffer& source, int device_index);

  CudaDeviceBufferSnapshot(CudaDeviceBufferSnapshot&&) noexcept = default;
  CudaDeviceBufferSnapshot& operator=(CudaDeviceBufferSnapshot&&) noexcept = default;
  CudaDeviceBufferSnapshot(const CudaDeviceBufferSnapshot&) = delete;
  CudaDeviceBufferSnapshot& operator=(const CudaDeviceBufferSnapshot&) = delete;
  ~CudaDeviceBufferSnapshot() = default;

  [[nodiscard]] bool empty() const noexcept { return buffer_ == nullptr; }
  [[nodiscard]] std::size_t size_bytes() const noexcept;
  [[nodiscard]] int device_index() const noexcept;

  void capture(const cubulate::cuda::DeviceBuffer& source);
  void restore(cubulate::cuda::DeviceBuffer& destination) const;

 private:
  std::unique_ptr<cubulate::cuda::DeviceBuffer> buffer_;
};

}  // namespace cubulate::runtime
