#pragma once

#include <cstdint>
#include <map>
#include <vector>

#include "cubulate/runtime/cuda_device_buffer_snapshot.hpp"
#include "cubulate/runtime/cuda_session.hpp"

namespace cubulate::runtime {

// Transaction checkpoint for mutable request execution state. Immutable model
// weights and reusable workspaces are intentionally excluded. The checkpoint
// owns copies of attention KV pages and Qwen hybrid recurrent state, plus the
// scheduler/native frontier metadata needed to restore the request atomically.
class CudaSessionRequestCheckpoint final {
 public:
  CudaSessionRequestCheckpoint() = default;

  void capture(const CudaSessionRequestContext& context);
  void capture(const CudaSessionRequestContext& context,
               const CudaSessionRequestState& state);
  void restore(CudaSessionRequestContext& context) const;
  void restore(CudaSessionRequestContext& context, CudaSessionRequestState& state) const;

  // Validates only the immutable identity/frontier contract without touching
  // device memory. Useful before a backend begins a multi-request transaction.
  void validate_destination(const CudaSessionRequestContext& context) const;
  void validate_destination(const CudaSessionRequestContext& context,
                            const CudaSessionRequestState& state) const;

  [[nodiscard]] bool empty() const noexcept { return !captured_; }
  [[nodiscard]] std::uint64_t sequence_id() const noexcept { return sequence_id_; }
  [[nodiscard]] std::size_t mutable_buffer_count() const noexcept;

 private:
  struct KvLayerCheckpoint {
    std::uint64_t layer_index{};
    CudaDeviceBufferSnapshot key;
    CudaDeviceBufferSnapshot value;
    CudaDeviceBufferSnapshot key_scale;
    CudaDeviceBufferSnapshot value_scale;
  };
  struct HybridLayerCheckpoint {
    std::uint64_t layer_index{};
    CudaDeviceBufferSnapshot conv_state;
    CudaDeviceBufferSnapshot ssm_state;
  };

  bool captured_{};
  std::string request_id_;
  std::uint64_t sequence_id_{};
  std::uint64_t native_kv_identity_{};
  std::uint64_t native_recurrent_identity_{};
  ExecutionContinuationState continuation_;
  std::vector<KvLayerCheckpoint> kv_layers_;
  std::vector<HybridLayerCheckpoint> hybrid_layers_;
};

}  // namespace cubulate::runtime
