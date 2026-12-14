#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "cubulate/runtime/execution_dispatch.hpp"

namespace cubulate::runtime {

// The allocator owns logical KV block ids, not device pointers.  A backend
// materializer may map a committed id to a CUDA/HIP/host allocation without
// changing scheduler or executor contracts.
enum class KvBlockState : std::uint8_t {
  kFree = 0,
  kReserved = 1,
  kCommitted = 2,
};

[[nodiscard]] const char* kv_block_state_name(KvBlockState state) noexcept;

struct KvBlockAllocatorOptions {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::size_t block_count{};
  std::uint64_t block_size_tokens{16};

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
};

struct KvBlockAllocation {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::uint64_t allocation_id{};
  std::uint64_t owner_sequence_id{};
  std::vector<std::uint64_t> block_ids;

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
};

struct KvDispatchLease {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  enum class State : std::uint8_t {
    kPrepared = 0,
    kCommitted = 1,
    kRolledBack = 2,
  };

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::uint64_t lease_id{};
  std::uint64_t dispatch_hash{};
  std::vector<std::uint64_t> owner_sequence_ids;
  std::vector<std::uint64_t> block_ids;
  std::vector<std::uint64_t> newly_allocated_block_ids;
  State state{State::kPrepared};

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
};

// Host-side ownership ledger for paged KV.  Reservation is intentionally
// transactional: reserve() marks blocks as pending, prepare() binds them to
// one immutable ExecutionBatchDispatch, and exactly one of commit()/rollback()
// may finish that lease.  This makes cancellation and executor failure
// observable without giving the executor access to scheduler state.
class KvBlockAllocator {
 public:
  explicit KvBlockAllocator(KvBlockAllocatorOptions options = {});

  [[nodiscard]] const KvBlockAllocatorOptions& options() const noexcept {
    return options_;
  }

  [[nodiscard]] KvBlockAllocation reserve(std::uint64_t owner_sequence_id,
                                           std::size_t block_count);
  [[nodiscard]] KvDispatchLease prepare(const ExecutionBatchDispatch& dispatch);
  // Read-only recovery handle for a lease retained after a backend error.
  // Callers must reconcile physical storage before using it to roll back.
  [[nodiscard]] KvDispatchLease prepared_lease(std::uint64_t lease_id) const;

  // Cancels a reservation that has not yet been attached to a dispatch. This
  // is the scheduler-side counterpart to dispatch rollback.
  void rollback(KvBlockAllocation& allocation);
  void commit(KvDispatchLease& lease);
  void rollback(KvDispatchLease& lease);
  void release(std::uint64_t owner_sequence_id,
               std::vector<std::uint64_t> block_ids = {});

  [[nodiscard]] KvBlockState state(std::uint64_t block_id) const;
  [[nodiscard]] std::uint64_t owner(std::uint64_t block_id) const;
  [[nodiscard]] std::size_t free_block_count() const noexcept;
  [[nodiscard]] std::size_t reserved_block_count() const noexcept;
  [[nodiscard]] std::size_t committed_block_count() const noexcept;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;

  void validate() const;

 private:
  struct BlockRecord {
    KvBlockState state{KvBlockState::kFree};
    std::uint64_t owner_sequence_id{};
    std::uint64_t allocation_id{};
    std::uint64_t lease_id{};
  };

  struct AllocationRecord {
    std::uint64_t owner_sequence_id{};
    std::vector<std::uint64_t> block_ids;
  };

  struct LeaseRecord {
    std::uint64_t dispatch_hash{};
    std::vector<std::uint64_t> owner_sequence_ids;
    std::vector<std::uint64_t> block_ids;
    std::vector<std::uint64_t> newly_allocated_block_ids;
  };

  [[nodiscard]] const BlockRecord& find_block(std::uint64_t block_id) const;
  [[nodiscard]] BlockRecord& mutable_block(std::uint64_t block_id);

  KvBlockAllocatorOptions options_;
  std::map<std::uint64_t, BlockRecord> blocks_;
  std::map<std::uint64_t, AllocationRecord> allocations_;
  std::map<std::uint64_t, LeaseRecord> leases_;
  std::uint64_t next_allocation_id_{1};
  std::uint64_t next_lease_id_{1};
};

[[nodiscard]] const char* kv_dispatch_lease_state_name(KvDispatchLease::State state) noexcept;
[[nodiscard]] std::string to_debug_json(const KvBlockAllocatorOptions& value);
[[nodiscard]] std::string to_debug_json(const KvBlockAllocation& value);
[[nodiscard]] std::string to_debug_json(const KvDispatchLease& value);

}  // namespace cubulate::runtime
