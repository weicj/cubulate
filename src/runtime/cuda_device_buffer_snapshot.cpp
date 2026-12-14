#include "cubulate/runtime/cuda_device_buffer_snapshot.hpp"

#include <stdexcept>

namespace cubulate::runtime {

CudaDeviceBufferSnapshot::CudaDeviceBufferSnapshot(
    const cubulate::cuda::DeviceBuffer& source, const int device_index)
    : buffer_(std::make_unique<cubulate::cuda::DeviceBuffer>(source.size_bytes(), device_index)) {
  if (source.device_index() != device_index) {
    throw std::invalid_argument("CUDA snapshot source/device mismatch");
  }
  buffer_->copy_from_device(source, source.size_bytes());
}

std::size_t CudaDeviceBufferSnapshot::size_bytes() const noexcept {
  return buffer_ == nullptr ? 0 : buffer_->size_bytes();
}

int CudaDeviceBufferSnapshot::device_index() const noexcept {
  return buffer_ == nullptr ? -1 : buffer_->device_index();
}

void CudaDeviceBufferSnapshot::capture(const cubulate::cuda::DeviceBuffer& source) {
  if (buffer_ == nullptr || buffer_->size_bytes() != source.size_bytes() ||
      buffer_->device_index() != source.device_index()) {
    buffer_ = std::make_unique<cubulate::cuda::DeviceBuffer>(source.size_bytes(),
                                                          source.device_index());
  }
  buffer_->copy_from_device(source, source.size_bytes());
}

void CudaDeviceBufferSnapshot::restore(cubulate::cuda::DeviceBuffer& destination) const {
  if (buffer_ == nullptr) {
    throw std::invalid_argument("cannot restore an empty CUDA device snapshot");
  }
  if (destination.size_bytes() != buffer_->size_bytes() ||
      destination.device_index() != buffer_->device_index()) {
    throw std::invalid_argument("CUDA snapshot destination geometry/device mismatch");
  }
  destination.copy_from_device(*buffer_, buffer_->size_bytes());
}

}  // namespace cubulate::runtime
