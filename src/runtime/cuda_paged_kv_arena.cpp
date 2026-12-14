#include "cubulate/runtime/cuda_paged_kv_arena.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace cubulate::runtime {
namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::invalid_argument(message);
  }
}

std::size_t checked_mul(std::uint64_t left, std::uint64_t right) {
  if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
    throw std::invalid_argument("CUDA paged KV allocation size overflow");
  }
  return static_cast<std::size_t>(left * right);
}

void check(cudaError_t status, const char* action) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
  }
}

class DeviceGuard {
 public:
  explicit DeviceGuard(int target) {
    check(cudaGetDevice(&previous_), "cudaGetDevice paged KV");
    if (previous_ != target) {
      check(cudaSetDevice(target), "cudaSetDevice paged KV");
      switched_ = true;
    }
  }
  ~DeviceGuard() {
    if (switched_) {
      (void)cudaSetDevice(previous_);
    }
  }
 private:
  int previous_{};
  bool switched_{};
};

std::unique_ptr<cubulate::cuda::DeviceBuffer> allocate_pages(std::uint64_t page_bytes,
                                                           std::size_t count, int device) {
  if (page_bytes == 0) {
    return nullptr;
  }
  auto buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(checked_mul(page_bytes, count), device);
  buffer->fill_zero();
  return buffer;
}

}  // namespace

CudaPagedKvArena::CudaPagedKvArena(const KvCachePlan& plan, std::size_t block_count,
                                   std::uint64_t page_size_tokens, int device_index)
    : block_count_(block_count), page_size_tokens_(page_size_tokens),
      device_index_(device_index), bytes_per_element_(plan.bytes_per_element),
      key_scale_group_size_(plan.int8_key_scale_group_size) {
  require(plan.plan_ready && plan.layers.size() == plan.layer_count,
          "CUDA paged KV requires a complete cache plan");
  require(block_count != 0 && block_count <= std::numeric_limits<std::uint32_t>::max(),
          "CUDA paged KV block count must fit a uint32 device slot");
  require(page_size_tokens != 0 && device_index >= 0,
          "CUDA paged KV requires a page size and CUDA device");
  require(bytes_per_element_ == 1 || bytes_per_element_ == 2 || bytes_per_element_ == 4,
          "CUDA paged KV requires INT8, FP16 or FP32 elements");
  require(bytes_per_element_ == 1 || key_scale_group_size_ == 0,
          "non-INT8 paged KV cannot have key scale grouping");

  layers_.reserve(plan.layers.size());
  for (std::size_t index = 0; index < plan.layers.size(); ++index) {
    const auto& source = plan.layers[index];
    require(source.layer_index == index, "CUDA paged KV layer indices must be ordered");
    CudaPagedKvLayer layer;
    layer.layer_index = index;
    layer.kv_head_count = source.kv_head_count;
    layer.head_dim = source.head_dim;
    if (source.kv_head_count != 0) {
      require(source.head_dim != 0, "CUDA paged KV layer has no head dimension");
      const auto heads = checked_mul(page_size_tokens_, source.kv_head_count);
      const auto elements = checked_mul(heads, source.head_dim);
      layer.key_page_bytes = checked_mul(elements, bytes_per_element_);
      layer.value_page_bytes = layer.key_page_bytes;
      std::uint64_t groups = 0;
      if (bytes_per_element_ == 1) {
        groups = key_scale_group_size_ == 0
                     ? 1
                     : 1 + (source.head_dim - 1) / key_scale_group_size_;
        layer.key_scale_page_bytes = checked_mul(checked_mul(heads, groups), sizeof(float));
        layer.value_scale_page_bytes = checked_mul(heads, sizeof(float));
      }
      const auto context_heads = checked_mul(plan.context_length, source.kv_head_count);
      const auto context_bytes = checked_mul(checked_mul(context_heads, source.head_dim),
                                             bytes_per_element_);
      require(source.int8_key_scale_group_size == key_scale_group_size_ &&
                  source.key_bytes == context_bytes && source.value_bytes == context_bytes &&
                  source.key_scale_bytes == (bytes_per_element_ == 1
                                                 ? checked_mul(checked_mul(context_heads, groups),
                                                               sizeof(float))
                                                 : 0) &&
                  source.value_scale_bytes == (bytes_per_element_ == 1
                                                   ? checked_mul(context_heads, sizeof(float))
                                                   : 0),
              "CUDA paged KV plan scale geometry is inconsistent");
      layer.keys = allocate_pages(layer.key_page_bytes, block_count_, device_index_);
      layer.values = allocate_pages(layer.value_page_bytes, block_count_, device_index_);
      layer.key_scales = allocate_pages(layer.key_scale_page_bytes, block_count_, device_index_);
      layer.value_scales = allocate_pages(layer.value_scale_page_bytes, block_count_, device_index_);
    } else {
      require(source.total_bytes == 0, "non-attention layer has KV storage");
    }
    layers_.push_back(std::move(layer));
  }
}

const CudaPagedKvDispatch& CudaPagedKvArena::prepare(
    const ExecutionBatchDispatch& dispatch, const KvDispatchLease& lease) {
  dispatch.validate();
  lease.validate();
  require(lease.state == KvDispatchLease::State::kPrepared &&
              lease.dispatch_hash == dispatch.hash(),
          "CUDA paged KV lease does not match prepared dispatch");
  require(!in_flight_.contains(lease.lease_id),
          "CUDA paged KV lease is already prepared");
  require(dispatch.placement.backend == "cuda" &&
              dispatch.placement.device_index == device_index_,
          "CUDA paged KV dispatch targets another backend or device");
  const auto& format = dispatch.batch.kv_cache_format;
  const char* dtype = bytes_per_element_ == 1 ? "int8" : bytes_per_element_ == 2 ? "f16" : "f32";
  require(format.layout == "paged_token_major" && format.page_size == page_size_tokens_ &&
              format.key_dtype == dtype && format.value_dtype == dtype &&
              (bytes_per_element_ != 1 || format.scale_dtype == "f32") &&
              format.key_scale_group_size == key_scale_group_size_ &&
              format.value_scale_group_size == 0,
          "CUDA paged KV dispatch format does not match arena layout");
  for (const auto& layer : layers_) {
    require(layer.kv_head_count == 0 ||
                (layer.kv_head_count == format.kv_head_count &&
                 layer.head_dim == format.head_dim),
            "CUDA paged KV layer geometry differs from dispatch format");
  }

  std::vector<std::uint64_t> owners;
  std::vector<std::uint64_t> blocks;
  std::vector<std::uint64_t> newly_allocated;
  std::vector<std::uint64_t> existing;
  std::map<std::uint64_t, std::uint64_t> new_owners;
  InFlightLease pending;
  pending.dispatch.lease_id = lease.lease_id;
  pending.dispatch.dispatch_hash = lease.dispatch_hash;
  for (std::size_t i = 0; i < dispatch.batch.sequences.size(); ++i) {
    const auto& sequence = dispatch.batch.sequences[i];
    const auto& ownership = dispatch.kv_ownership[i];
    owners.push_back(sequence.sequence_id);
    CudaPagedKvSequenceTable table;
    table.sequence_id = sequence.sequence_id;
    for (const auto id : ownership.block_ids) {
      require(id != 0 && id <= block_count_, "CUDA paged KV block id is out of range");
      const bool is_new = std::find(ownership.newly_allocated_block_ids.begin(),
                                    ownership.newly_allocated_block_ids.end(), id) !=
                          ownership.newly_allocated_block_ids.end();
      const auto committed = committed_owners_.find(id);
      require(is_new ? committed == committed_owners_.end()
                     : committed != committed_owners_.end() &&
                           committed->second == sequence.sequence_id,
              "CUDA paged KV block has no valid owner");
      blocks.push_back(id);
      table.physical_slots.push_back(static_cast<std::uint32_t>(id - 1));
      if (is_new) {
        new_owners.emplace(id, sequence.sequence_id);
      }
    }
    for (const auto position : sequence.positions) {
      const auto page_index = position / page_size_tokens_;
      require(page_index < ownership.block_ids.size(),
              "CUDA paged KV write position exceeds the sequence block table");
      const auto page_id = ownership.block_ids[static_cast<std::size_t>(page_index)];
      if (std::find(ownership.newly_allocated_block_ids.begin(),
                    ownership.newly_allocated_block_ids.end(), page_id) ==
          ownership.newly_allocated_block_ids.end()) {
        existing.push_back(page_id);
      }
    }
    newly_allocated.insert(newly_allocated.end(), ownership.newly_allocated_block_ids.begin(),
                           ownership.newly_allocated_block_ids.end());
    pending.dispatch.sequences.push_back(std::move(table));
  }
  require(owners == lease.owner_sequence_ids && blocks == lease.block_ids &&
              newly_allocated == lease.newly_allocated_block_ids,
          "CUDA paged KV lease block or owner list differs from dispatch");
  // Allocate/upload tables before touching pages. The host allocator may
  // immediately reuse a rolled-back lease, so failed page initialization must
  // either be scrubbed or reported as indeterminate to retain the host lease.
  std::vector<BlockPageBackup> backups;
  try {
    snapshot_blocks(existing, backups);
    for (auto& table : pending.dispatch.sequences) {
      table.device_slots = std::make_unique<cubulate::cuda::DeviceBuffer>(
          table.physical_slots.size() * sizeof(std::uint32_t), device_index_);
      table.device_slots->copy_from_host(table.physical_slots.data(),
                                         table.physical_slots.size() * sizeof(std::uint32_t));
    }
    for (const auto id : newly_allocated) {
      zero_block(id);
    }
  } catch (const std::exception& original_error) {
    std::string cleanup_error;
    for (const auto id : newly_allocated) {
      try {
        zero_block(id);
      } catch (const std::exception& error) {
        cleanup_error += "; block " + std::to_string(id) + ": " + error.what();
      }
    }
    if (!cleanup_error.empty()) {
      throw ExecutionBatchKvStorageIndeterminate(
          std::string("CUDA paged KV preparation failed: ") + original_error.what() +
          "; cleanup failed" + cleanup_error);
    }
    throw;
  }
  pending.new_blocks = std::move(newly_allocated);
  pending.new_owners = std::move(new_owners);
  pending.existing_backups = std::move(backups);
  // Keep a private prepared receipt. The allocator finalizes the caller's
  // mutable lease object during commit/rollback; backend cleanup must still
  // validate against the receipt captured at physical preparation time.
  pending.lease = lease;
  const auto [inserted, ok] = in_flight_.emplace(lease.lease_id, std::move(pending));
  require(ok, "CUDA paged KV lease became duplicated during preparation");
  return inserted->second.dispatch;
}

void CudaPagedKvArena::commit(const KvDispatchLease& lease) {
  lease.validate();
  const auto found = in_flight_.find(lease.lease_id);
  require(found != in_flight_.end() && lease.state == KvDispatchLease::State::kCommitted &&
              found->second.dispatch.lease_id == lease.lease_id &&
              found->second.dispatch.dispatch_hash == lease.dispatch_hash &&
              found->second.lease.owner_sequence_ids == lease.owner_sequence_ids &&
              found->second.lease.block_ids == lease.block_ids &&
              found->second.lease.newly_allocated_block_ids == lease.newly_allocated_block_ids,
          "CUDA paged KV commit has no matching finalized lease");
  committed_owners_.merge(found->second.new_owners);
  in_flight_.erase(found);
}

void CudaPagedKvArena::rollback(const KvDispatchLease& lease) {
  // The allocator mutates the caller-owned receipt to kRolledBack after its
  // logical cleanup. Physical rollback must still be allowed to consume that
  // receipt, so validate immutable identity fields without requiring the
  // generic prepared-state invariant here.
  require(lease.schema_version == KvDispatchLease::kCurrentSchemaVersion &&
              lease.lease_id != 0 && lease.dispatch_hash != 0 &&
              !lease.owner_sequence_ids.empty() && !lease.block_ids.empty(),
          "CUDA paged KV rollback receipt is malformed");
  const auto found = in_flight_.find(lease.lease_id);
  if (found == in_flight_.end()) {
    throw std::invalid_argument("CUDA paged KV rollback has no matching prepared lease: missing lease " + std::to_string(lease.lease_id));
  }
  if (found->second.dispatch.dispatch_hash != lease.dispatch_hash) {
    throw std::invalid_argument("CUDA paged KV rollback has no matching prepared lease: hash mismatch " + std::to_string(lease.lease_id));
  }
  if (found->second.lease.owner_sequence_ids != lease.owner_sequence_ids ||
      found->second.lease.block_ids != lease.block_ids ||
      found->second.lease.newly_allocated_block_ids != lease.newly_allocated_block_ids) {
    throw std::invalid_argument("CUDA paged KV rollback has no matching prepared lease: ownership mismatch");
  }
  if (lease.state != KvDispatchLease::State::kPrepared &&
      lease.state != KvDispatchLease::State::kRolledBack) {
    throw std::invalid_argument("CUDA paged KV rollback has no matching prepared lease: state mismatch");
  }
  require(found->second.dispatch.lease_id == lease.lease_id,
          "CUDA paged KV rollback lease id does not match prepared dispatch");
  DeviceGuard guard(device_index_);
  check(cudaDeviceSynchronize(), "cudaDeviceSynchronize paged KV rollback");
  restore_blocks(found->second.existing_backups);
  for (const auto id : found->second.new_blocks) {
    zero_block(id);
  }
  in_flight_.erase(found);
}

void CudaPagedKvArena::release(std::uint64_t owner_sequence_id,
                               const std::vector<std::uint64_t>& block_ids) {
  require(owner_sequence_id != 0 && !block_ids.empty(), "CUDA paged KV release is empty");
  require(std::set<std::uint64_t>(block_ids.begin(), block_ids.end()).size() == block_ids.size(),
          "CUDA paged KV release contains duplicate blocks");
  for (const auto id : block_ids) {
    for (const auto& [lease_id, pending] : in_flight_) {
      (void)lease_id;
      require(std::find(pending.lease.block_ids.begin(), pending.lease.block_ids.end(), id) ==
                  pending.lease.block_ids.end(),
              "CUDA paged KV cannot release blocks during an in-flight lease");
    }
    const auto found = committed_owners_.find(id);
    require(found != committed_owners_.end() && found->second == owner_sequence_id,
            "CUDA paged KV release owner mismatch");
  }
  DeviceGuard guard(device_index_);
  check(cudaDeviceSynchronize(), "cudaDeviceSynchronize paged KV release");
  for (const auto id : block_ids) {
    zero_block(id);
    committed_owners_.erase(id);
  }
}

void CudaPagedKvArena::zero_block(std::uint64_t block_id) {
  DeviceGuard guard(device_index_);
  for (const auto& layer : layers_) {
    const auto zero = [&](const std::unique_ptr<cubulate::cuda::DeviceBuffer>& buffer,
                          std::uint64_t page_bytes) {
      if (buffer) {
        auto* address = static_cast<unsigned char*>(buffer->data()) +
                        checked_mul(block_id - 1, page_bytes);
        check(cudaMemset(address, 0, static_cast<std::size_t>(page_bytes)),
              "cudaMemset paged KV block");
      }
    };
    zero(layer.keys, layer.key_page_bytes);
    zero(layer.values, layer.value_page_bytes);
    zero(layer.key_scales, layer.key_scale_page_bytes);
    zero(layer.value_scales, layer.value_scale_page_bytes);
  }
}

void CudaPagedKvArena::snapshot_blocks(const std::vector<std::uint64_t>& block_ids,
                                       std::vector<BlockPageBackup>& backups) {
  std::set<std::uint64_t> unique_ids(block_ids.begin(), block_ids.end());
  backups.reserve(unique_ids.size());
  DeviceGuard guard(device_index_);
  for (const auto block_id : unique_ids) {
    require(block_id != 0 && block_id <= block_count_,
            "CUDA paged KV snapshot block id is out of range");
    BlockPageBackup backup;
    backup.block_id = block_id;
    backup.layers.reserve(layers_.size());
    for (const auto& layer : layers_) {
      LayerPageBackup page;
      const auto copy_page = [&](const std::unique_ptr<cubulate::cuda::DeviceBuffer>& buffer,
                                 std::uint64_t page_bytes, std::vector<std::uint8_t>& target) {
        if (!buffer || page_bytes == 0) {
          return;
        }
        target.resize(static_cast<std::size_t>(page_bytes));
        const auto offset = checked_mul(block_id - 1, page_bytes);
        check(cudaMemcpy(target.data(),
                         static_cast<const unsigned char*>(buffer->data()) + offset,
                         static_cast<std::size_t>(page_bytes), cudaMemcpyDeviceToHost),
              "cudaMemcpy paged KV snapshot");
      };
      copy_page(layer.keys, layer.key_page_bytes, page.keys);
      copy_page(layer.values, layer.value_page_bytes, page.values);
      copy_page(layer.key_scales, layer.key_scale_page_bytes, page.key_scales);
      copy_page(layer.value_scales, layer.value_scale_page_bytes, page.value_scales);
      backup.layers.push_back(std::move(page));
    }
    backups.push_back(std::move(backup));
  }
}

void CudaPagedKvArena::restore_blocks(const std::vector<BlockPageBackup>& backups) {
  DeviceGuard guard(device_index_);
  for (const auto& backup : backups) {
    require(backup.layers.size() == layers_.size(),
            "CUDA paged KV backup layer count differs from arena");
    for (std::size_t index = 0; index < layers_.size(); ++index) {
      const auto& layer = layers_[index];
      const auto& page = backup.layers[index];
      const auto copy_page = [&](const std::unique_ptr<cubulate::cuda::DeviceBuffer>& buffer,
                                 std::uint64_t page_bytes,
                                 const std::vector<std::uint8_t>& source) {
        if (!buffer || page_bytes == 0) {
          return;
        }
        require(source.size() == static_cast<std::size_t>(page_bytes),
                "CUDA paged KV backup page size differs from arena");
        const auto offset = checked_mul(backup.block_id - 1, page_bytes);
        check(cudaMemcpy(static_cast<unsigned char*>(buffer->data()) + offset, source.data(),
                         static_cast<std::size_t>(page_bytes), cudaMemcpyHostToDevice),
              "cudaMemcpy paged KV restore");
      };
      copy_page(layer.keys, layer.key_page_bytes, page.keys);
      copy_page(layer.values, layer.value_page_bytes, page.values);
      copy_page(layer.key_scales, layer.key_scale_page_bytes, page.key_scales);
      copy_page(layer.value_scales, layer.value_scale_page_bytes, page.value_scales);
    }
  }
}

}  // namespace cubulate::runtime
