#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#include "cubulate/cuda/buffer.hpp"
#include "cubulate/runtime/execution_kv_storage.hpp"
#include "cubulate/runtime/kv_block_allocator.hpp"
#include "cubulate/runtime/kv_cache_plan.hpp"

namespace cubulate::runtime {

// Physical CUDA storage for logical allocator blocks. Paged attention kernels
// consume this layout, while the contiguous session remains the serving path.
struct CudaPagedKvLayer {
  std::size_t layer_index{};
  std::uint64_t kv_head_count{};
  std::uint64_t head_dim{};
  std::uint64_t key_page_bytes{};
  std::uint64_t value_page_bytes{};
  std::uint64_t key_scale_page_bytes{};
  std::uint64_t value_scale_page_bytes{};
  std::unique_ptr<cubulate::cuda::DeviceBuffer> keys;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> values;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> key_scales;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> value_scales;
};

struct CudaPagedKvSequenceTable {
  std::uint64_t sequence_id{};
  std::vector<std::uint32_t> physical_slots;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> device_slots;
};

struct CudaPagedKvDispatch {
  std::uint64_t lease_id{};
  std::uint64_t dispatch_hash{};
  std::vector<CudaPagedKvSequenceTable> sequences;
};

class CudaPagedKvArena final : public ExecutionBatchKvStorage {
 public:
  CudaPagedKvArena(const KvCachePlan& plan, std::size_t block_count,
                   std::uint64_t page_size_tokens, int device_index);

  [[nodiscard]] const CudaPagedKvDispatch& prepare(
      const ExecutionBatchDispatch& dispatch, const KvDispatchLease& lease);
  void prepare_for_execution(const ExecutionBatchDispatch& dispatch,
                             const KvDispatchLease& lease) override {
    (void)prepare(dispatch, lease);
  }
  void commit(const KvDispatchLease& lease) override;
  void rollback(const KvDispatchLease& lease) override;
  void release(std::uint64_t owner_sequence_id, const std::vector<std::uint64_t>& block_ids);

  [[nodiscard]] const std::vector<CudaPagedKvLayer>& layers() const noexcept { return layers_; }
  [[nodiscard]] const CudaPagedKvDispatch* active_dispatch() const noexcept {
    return in_flight_.size() == 1 ? &in_flight_.begin()->second.dispatch : nullptr;
  }
  // Number of prepared physical dispatches whose leases have not yet been
  // finalized.  A multi-request executor may keep disjoint leases in flight
  // concurrently; this is intentionally separate from committed ownership.
  [[nodiscard]] std::size_t in_flight_dispatch_count() const noexcept {
    return in_flight_.size();
  }
  [[nodiscard]] int device_index() const noexcept { return device_index_; }
  [[nodiscard]] std::size_t block_count() const noexcept { return block_count_; }
  [[nodiscard]] std::uint64_t page_size_tokens() const noexcept { return page_size_tokens_; }

 private:
  struct LayerPageBackup {
    std::vector<std::uint8_t> keys;
    std::vector<std::uint8_t> values;
    std::vector<std::uint8_t> key_scales;
    std::vector<std::uint8_t> value_scales;
  };

  struct BlockPageBackup {
    std::uint64_t block_id{};
    std::vector<LayerPageBackup> layers;
  };

  struct InFlightLease {
    CudaPagedKvDispatch dispatch;
    std::vector<std::uint64_t> new_blocks;
    std::map<std::uint64_t, std::uint64_t> new_owners;
    std::vector<BlockPageBackup> existing_backups;
    KvDispatchLease lease;
  };

  void zero_block(std::uint64_t block_id);
  void snapshot_blocks(const std::vector<std::uint64_t>& block_ids,
                       std::vector<BlockPageBackup>& backups);
  void restore_blocks(const std::vector<BlockPageBackup>& backups);

  std::size_t block_count_{};
  std::uint64_t page_size_tokens_{};
  int device_index_{};
  std::uint64_t bytes_per_element_{};
  std::uint64_t key_scale_group_size_{};
  std::vector<CudaPagedKvLayer> layers_;
  std::map<std::uint64_t, std::uint64_t> committed_owners_;
  std::map<std::uint64_t, InFlightLease> in_flight_;
};

}  // namespace cubulate::runtime
