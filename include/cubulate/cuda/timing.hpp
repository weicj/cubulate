#pragma once

namespace cubulate::cuda {

inline thread_local bool g_kernel_timing_enabled = true;

inline bool kernel_timing_enabled() noexcept { return g_kernel_timing_enabled; }

class ScopedKernelTiming final {
 public:
  explicit ScopedKernelTiming(bool enabled) noexcept
      : previous_enabled_(g_kernel_timing_enabled) {
    g_kernel_timing_enabled = enabled;
  }

  ~ScopedKernelTiming() { g_kernel_timing_enabled = previous_enabled_; }

  ScopedKernelTiming(const ScopedKernelTiming&) = delete;
  ScopedKernelTiming& operator=(const ScopedKernelTiming&) = delete;

 private:
  bool previous_enabled_;
};

}  // namespace cubulate::cuda
