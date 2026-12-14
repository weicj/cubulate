#include "cubulate/runtime/kv_block_allocator.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace cubulate::runtime {
namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::invalid_argument("invalid KV block allocator: " + message);
  }
}

void require_schema(std::uint32_t schema, std::uint32_t current, const char* type) {
  require(schema == current,
          std::string(type) + " schema version is unsupported (expected " +
              std::to_string(current) + ")");
}

bool valid_state(KvBlockState state) noexcept {
  return state == KvBlockState::kFree || state == KvBlockState::kReserved ||
         state == KvBlockState::kCommitted;
}

bool valid_lease_state(KvDispatchLease::State state) noexcept {
  return state == KvDispatchLease::State::kPrepared ||
         state == KvDispatchLease::State::kCommitted ||
         state == KvDispatchLease::State::kRolledBack;
}

std::string quote(std::string_view value) {
  std::string result;
  result.reserve(value.size() + 2);
  result.push_back('"');
  for (const unsigned char character : value) {
    switch (character) {
      case '"':
        result += "\\\"";
        break;
      case '\\':
        result += "\\\\";
        break;
      case '\n':
        result += "\\n";
        break;
      case '\r':
        result += "\\r";
        break;
      case '\t':
        result += "\\t";
        break;
      default:
        result.push_back(static_cast<char>(character));
        break;
    }
  }
  result.push_back('"');
  return result;
}

void append_field(std::string& output, bool& first, std::string_view name,
                  std::string_view value) {
  if (!first) {
    output.push_back(',');
  }
  first = false;
  output += quote(name);
  output.push_back(':');
  output += value;
}

void append_string(std::string& output, bool& first, std::string_view name,
                   std::string_view value) {
  append_field(output, first, name, quote(value));
}

template <typename Integer>
void append_integer(std::string& output, bool& first, std::string_view name, Integer value) {
  append_field(output, first, name, std::to_string(value));
}

template <typename Integer>
std::string integer_array(const std::vector<Integer>& values) {
  std::string result{"["};
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) {
      result.push_back(',');
    }
    result += std::to_string(values[index]);
  }
  result.push_back(']');
  return result;
}

bool contains(const std::vector<std::uint64_t>& values, std::uint64_t value) noexcept {
  return std::find(values.begin(), values.end(), value) != values.end();
}

bool duplicates(const std::vector<std::uint64_t>& values) noexcept {
  for (std::size_t index = 0; index < values.size(); ++index) {
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (values[index] == values[previous]) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace

const char* kv_block_state_name(KvBlockState state) noexcept {
  switch (state) {
    case KvBlockState::kFree:
      return "free";
    case KvBlockState::kReserved:
      return "reserved";
    case KvBlockState::kCommitted:
      return "committed";
  }
  return "unknown";
}

const char* kv_dispatch_lease_state_name(KvDispatchLease::State state) noexcept {
  switch (state) {
    case KvDispatchLease::State::kPrepared:
      return "prepared";
    case KvDispatchLease::State::kCommitted:
      return "committed";
    case KvDispatchLease::State::kRolledBack:
      return "rolled_back";
  }
  return "unknown";
}

void KvBlockAllocatorOptions::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "KvBlockAllocatorOptions");
  require(block_count != 0, "block_count must be greater than zero");
  require(block_size_tokens != 0, "block_size_tokens must be greater than zero");
}

std::string to_debug_json(const KvBlockAllocatorOptions& value) {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "schema_version", value.schema_version);
  append_integer(result, first, "block_count", value.block_count);
  append_integer(result, first, "block_size_tokens", value.block_size_tokens);
  result.push_back('}');
  return result;
}

std::uint64_t KvBlockAllocatorOptions::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string KvBlockAllocatorOptions::debug_json() const { return to_debug_json(*this); }

void KvBlockAllocation::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "KvBlockAllocation");
  require(allocation_id != 0, "allocation_id must be non-zero");
  require(!block_ids.empty(), "allocation must contain at least one block");
  require(!duplicates(block_ids), "allocation block ids must be unique");
}

std::string to_debug_json(const KvBlockAllocation& value) {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "schema_version", value.schema_version);
  append_integer(result, first, "allocation_id", value.allocation_id);
  append_integer(result, first, "owner_sequence_id", value.owner_sequence_id);
  append_field(result, first, "block_ids", integer_array(value.block_ids));
  result.push_back('}');
  return result;
}

std::uint64_t KvBlockAllocation::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string KvBlockAllocation::debug_json() const { return to_debug_json(*this); }

void KvDispatchLease::validate() const {
  require_schema(schema_version, kCurrentSchemaVersion, "KvDispatchLease");
  require(lease_id != 0, "lease_id must be non-zero");
  require(dispatch_hash != 0, "dispatch_hash must be non-zero");
  require(!owner_sequence_ids.empty(), "lease must contain at least one owner");
  require(!block_ids.empty(), "lease must contain at least one block");
  require(!duplicates(owner_sequence_ids), "lease owner sequence ids must be unique");
  require(!duplicates(block_ids), "lease block ids must be unique");
  require(!duplicates(newly_allocated_block_ids),
          "lease newly allocated block ids must be unique");
  for (const auto block_id : newly_allocated_block_ids) {
    require(contains(block_ids, block_id),
            "lease newly allocated block is absent from the block list");
  }
  require(valid_lease_state(state), "lease state is unsupported");
  if (state != State::kPrepared) {
    // A finalized lease is still useful as an audit receipt, but cannot be
    // silently reused for another allocator transition.
    require(dispatch_hash != 0, "finalized lease lost its dispatch identity");
  }
}

std::string to_debug_json(const KvDispatchLease& value) {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "schema_version", value.schema_version);
  append_integer(result, first, "lease_id", value.lease_id);
  append_integer(result, first, "dispatch_hash", value.dispatch_hash);
  append_field(result, first, "owner_sequence_ids", integer_array(value.owner_sequence_ids));
  append_field(result, first, "block_ids", integer_array(value.block_ids));
  append_field(result, first, "newly_allocated_block_ids",
               integer_array(value.newly_allocated_block_ids));
  append_string(result, first, "state", kv_dispatch_lease_state_name(value.state));
  result.push_back('}');
  return result;
}

std::uint64_t KvDispatchLease::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string KvDispatchLease::debug_json() const { return to_debug_json(*this); }

KvBlockAllocator::KvBlockAllocator(KvBlockAllocatorOptions options) : options_(std::move(options)) {
  options_.validate();
  for (std::size_t index = 0; index < options_.block_count; ++index) {
    const auto block_id = static_cast<std::uint64_t>(index) + 1U;
    blocks_.emplace(block_id, BlockRecord{});
  }
}

const KvBlockAllocator::BlockRecord& KvBlockAllocator::find_block(
    std::uint64_t block_id) const {
  const auto found = blocks_.find(block_id);
  if (found == blocks_.end()) {
    throw std::out_of_range("KV block id is outside allocator capacity: " +
                            std::to_string(block_id));
  }
  return found->second;
}

KvBlockAllocator::BlockRecord& KvBlockAllocator::mutable_block(std::uint64_t block_id) {
  const auto found = blocks_.find(block_id);
  if (found == blocks_.end()) {
    throw std::out_of_range("KV block id is outside allocator capacity: " +
                            std::to_string(block_id));
  }
  return found->second;
}

KvBlockAllocation KvBlockAllocator::reserve(std::uint64_t owner_sequence_id,
                                             std::size_t block_count) {
  require(block_count != 0, "reserve block_count must be greater than zero");
  std::vector<std::uint64_t> ids;
  ids.reserve(block_count);
  for (const auto& [block_id, record] : blocks_) {
    if (record.state == KvBlockState::kFree) {
      ids.push_back(block_id);
      if (ids.size() == block_count) {
        break;
      }
    }
  }
  require(ids.size() == block_count, "KV block capacity is exhausted");

  KvBlockAllocation allocation;
  require(next_allocation_id_ != 0, "allocation id space is exhausted");
  allocation.allocation_id = next_allocation_id_++;
  require(!allocations_.contains(allocation.allocation_id), "allocation id already exists");
  allocation.owner_sequence_id = owner_sequence_id;
  allocation.block_ids = ids;
  allocation.validate();
  const auto [allocation_it, inserted] = allocations_.emplace(
      allocation.allocation_id, AllocationRecord{owner_sequence_id, allocation.block_ids});
  require(inserted && allocation_it != allocations_.end(),
          "allocation id already exists");
  for (const auto block_id : ids) {
    auto& record = mutable_block(block_id);
    record.state = KvBlockState::kReserved;
    record.owner_sequence_id = owner_sequence_id;
    record.allocation_id = allocation.allocation_id;
    record.lease_id = 0;
  }
  validate();
  return allocation;
}

KvDispatchLease KvBlockAllocator::prepare(const ExecutionBatchDispatch& dispatch) {
  dispatch.validate();
  require(!dispatch.kv_ownership.empty(), "dispatch must contain KV ownership");

  KvDispatchLease lease;
  require(next_lease_id_ != 0, "lease id space is exhausted");
  lease.lease_id = next_lease_id_++;
  require(!leases_.contains(lease.lease_id), "lease id already exists");
  lease.dispatch_hash = dispatch.hash();
  require(lease.dispatch_hash != 0, "dispatch hash must be non-zero");
  std::set<std::uint64_t> allocation_ids;
  for (const auto& ownership : dispatch.kv_ownership) {
    require(!contains(lease.owner_sequence_ids, ownership.owner_sequence_id),
            "dispatch contains duplicate KV owner sequence ids");
    require(!ownership.block_ids.empty(),
            "allocator dispatch ownership must contain at least one KV block");
    lease.owner_sequence_ids.push_back(ownership.owner_sequence_id);
    for (const auto block_id : ownership.block_ids) {
      require(!contains(lease.block_ids, block_id),
              "dispatch reuses a KV block across sequence owners");
      const auto& record = find_block(block_id);
      require(record.owner_sequence_id == ownership.owner_sequence_id,
              "dispatch KV block owner does not match allocator ledger");
      require(record.state == KvBlockState::kReserved ||
                  record.state == KvBlockState::kCommitted,
              "dispatch references a free KV block");
      require(record.lease_id == 0, "KV block is already attached to another lease");
      allocation_ids.insert(record.allocation_id);
      if (contains(ownership.newly_allocated_block_ids, block_id)) {
        require(record.state == KvBlockState::kReserved,
                "newly allocated KV block is not pending reservation");
        require(ownership.allow_rollback,
                "newly allocated KV blocks require rollback ownership");
        lease.newly_allocated_block_ids.push_back(block_id);
      } else {
        require(record.state == KvBlockState::kCommitted,
                "reserved KV block must be marked newly allocated in dispatch");
      }
      lease.block_ids.push_back(block_id);
    }
  }
  for (const auto allocation_id : allocation_ids) {
    const auto allocation = allocations_.find(allocation_id);
    require(allocation != allocations_.end(), "dispatch references a missing allocation");
    for (const auto block_id : allocation->second.block_ids) {
      const auto& record = find_block(block_id);
      if (record.state == KvBlockState::kReserved) {
        require(contains(lease.block_ids, block_id),
                "dispatch does not cover the complete pending allocation");
        require(contains(lease.newly_allocated_block_ids, block_id),
                "pending allocation block is not marked newly allocated");
      }
    }
  }
  lease.validate();
  const auto [lease_it, inserted] = leases_.emplace(
      lease.lease_id,
      LeaseRecord{lease.dispatch_hash, lease.owner_sequence_ids, lease.block_ids,
                  lease.newly_allocated_block_ids});
  require(inserted && lease_it != leases_.end(), "lease id already exists");
  for (const auto block_id : lease.block_ids) {
    mutable_block(block_id).lease_id = lease.lease_id;
  }
  validate();
  return lease;
}

KvDispatchLease KvBlockAllocator::prepared_lease(std::uint64_t lease_id) const {
  const auto found = leases_.find(lease_id);
  if (found == leases_.end()) {
    throw std::out_of_range("KV prepared lease id is not active: " +
                            std::to_string(lease_id));
  }
  KvDispatchLease lease;
  lease.lease_id = lease_id;
  lease.dispatch_hash = found->second.dispatch_hash;
  lease.owner_sequence_ids = found->second.owner_sequence_ids;
  lease.block_ids = found->second.block_ids;
  lease.newly_allocated_block_ids = found->second.newly_allocated_block_ids;
  lease.validate();
  return lease;
}

void KvBlockAllocator::rollback(KvBlockAllocation& allocation) {
  allocation.validate();
  const auto found = allocations_.find(allocation.allocation_id);
  require(found != allocations_.end(), "allocation is not owned by this allocator");
  require(found->second.owner_sequence_id == allocation.owner_sequence_id,
          "allocation owner does not match reservation owner");
  for (const auto block_id : found->second.block_ids) {
    auto& record = mutable_block(block_id);
    require(record.state == KvBlockState::kReserved,
            "only pending allocation blocks may be rolled back");
    require(record.lease_id == 0, "leased allocation cannot be rolled back directly");
    record = BlockRecord{};
  }
  allocations_.erase(found);
  allocation.allocation_id = 0;
  allocation.block_ids.clear();
  validate();
}

void KvBlockAllocator::commit(KvDispatchLease& lease) {
  lease.validate();
  require(lease.state == KvDispatchLease::State::kPrepared,
          "only a prepared lease can be committed");
  const auto found = leases_.find(lease.lease_id);
  require(found != leases_.end(), "lease is not owned by this allocator");
  require(lease.dispatch_hash == found->second.dispatch_hash,
          "lease dispatch identity does not match allocator ledger");
  require(lease.owner_sequence_ids == found->second.owner_sequence_ids &&
              lease.block_ids == found->second.block_ids &&
              lease.newly_allocated_block_ids == found->second.newly_allocated_block_ids,
          "lease receipt does not match allocator ledger");
  for (const auto block_id : found->second.block_ids) {
    auto& record = mutable_block(block_id);
    require(record.lease_id == lease.lease_id, "lease no longer owns a KV block");
    if (contains(found->second.newly_allocated_block_ids, block_id)) {
      require(record.state == KvBlockState::kReserved,
              "newly allocated KV block is no longer reserved");
      record.state = KvBlockState::kCommitted;
    } else {
      require(record.state == KvBlockState::kCommitted,
              "existing KV block changed state during dispatch");
    }
    record.lease_id = 0;
  }
  leases_.erase(found);
  lease.state = KvDispatchLease::State::kCommitted;
  validate();
}

void KvBlockAllocator::rollback(KvDispatchLease& lease) {
  lease.validate();
  require(lease.state == KvDispatchLease::State::kPrepared,
          "only a prepared lease can be rolled back");
  const auto found = leases_.find(lease.lease_id);
  require(found != leases_.end(), "lease is not owned by this allocator");
  require(lease.dispatch_hash == found->second.dispatch_hash,
          "lease dispatch identity does not match allocator ledger");
  require(lease.owner_sequence_ids == found->second.owner_sequence_ids &&
              lease.block_ids == found->second.block_ids &&
              lease.newly_allocated_block_ids == found->second.newly_allocated_block_ids,
          "lease receipt does not match allocator ledger");
  std::set<std::uint64_t> allocations_to_check;
  for (const auto block_id : found->second.block_ids) {
    auto& record = mutable_block(block_id);
    require(record.lease_id == lease.lease_id, "lease no longer owns a KV block");
    if (contains(found->second.newly_allocated_block_ids, block_id)) {
      require(record.state == KvBlockState::kReserved,
              "newly allocated KV block is no longer reserved");
      allocations_to_check.insert(record.allocation_id);
      record = BlockRecord{};
    } else {
      require(record.state == KvBlockState::kCommitted,
              "existing KV block changed state during rollback");
      record.lease_id = 0;
    }
  }
  leases_.erase(found);
  for (const auto allocation_id : allocations_to_check) {
    const auto allocation = allocations_.find(allocation_id);
    if (allocation == allocations_.end()) {
      continue;
    }
    const auto all_free = std::all_of(
        allocation->second.block_ids.begin(), allocation->second.block_ids.end(),
        [this](std::uint64_t block_id) { return state(block_id) == KvBlockState::kFree; });
    if (all_free) {
      allocations_.erase(allocation);
    }
  }
  lease.state = KvDispatchLease::State::kRolledBack;
  validate();
}

void KvBlockAllocator::release(std::uint64_t owner_sequence_id,
                               std::vector<std::uint64_t> block_ids) {
  if (block_ids.empty()) {
    for (const auto& [block_id, record] : blocks_) {
      if (record.owner_sequence_id == owner_sequence_id) {
        block_ids.push_back(block_id);
      }
    }
  }
  require(!duplicates(block_ids), "release block ids must be unique");
  std::set<std::uint64_t> allocations_to_check;
  for (const auto block_id : block_ids) {
    auto& record = mutable_block(block_id);
    require(record.owner_sequence_id == owner_sequence_id,
            "release owner does not match KV block owner");
    require(record.state == KvBlockState::kCommitted,
            "only committed KV blocks may be released");
    require(record.lease_id == 0, "leased KV block cannot be released");
    allocations_to_check.insert(record.allocation_id);
    record = BlockRecord{};
  }
  for (const auto allocation_id : allocations_to_check) {
    const auto allocation = allocations_.find(allocation_id);
    if (allocation == allocations_.end()) {
      continue;
    }
    const auto all_free = std::all_of(
        allocation->second.block_ids.begin(), allocation->second.block_ids.end(),
        [this](std::uint64_t block_id) { return state(block_id) == KvBlockState::kFree; });
    if (all_free) {
      allocations_.erase(allocation);
    }
  }
  validate();
}

KvBlockState KvBlockAllocator::state(std::uint64_t block_id) const {
  return find_block(block_id).state;
}

std::uint64_t KvBlockAllocator::owner(std::uint64_t block_id) const {
  return find_block(block_id).owner_sequence_id;
}

std::size_t KvBlockAllocator::free_block_count() const noexcept {
  return static_cast<std::size_t>(std::count_if(
      blocks_.begin(), blocks_.end(), [](const auto& entry) {
        return entry.second.state == KvBlockState::kFree;
      }));
}

std::size_t KvBlockAllocator::reserved_block_count() const noexcept {
  return static_cast<std::size_t>(std::count_if(
      blocks_.begin(), blocks_.end(), [](const auto& entry) {
        return entry.second.state == KvBlockState::kReserved;
      }));
}

std::size_t KvBlockAllocator::committed_block_count() const noexcept {
  return static_cast<std::size_t>(std::count_if(
      blocks_.begin(), blocks_.end(), [](const auto& entry) {
        return entry.second.state == KvBlockState::kCommitted;
      }));
}

std::string KvBlockAllocator::debug_json() const {
  std::string result{"{"};
  bool first = true;
  append_field(result, first, "options", options_.debug_json());
  append_integer(result, first, "free_block_count", free_block_count());
  append_integer(result, first, "reserved_block_count", reserved_block_count());
  append_integer(result, first, "committed_block_count", committed_block_count());
  append_integer(result, first, "active_lease_count", leases_.size());
  result.push_back('}');
  return result;
}

std::uint64_t KvBlockAllocator::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

void KvBlockAllocator::validate() const {
  options_.validate();
  require(blocks_.size() == options_.block_count, "allocator block table size is inconsistent");
  for (const auto& [block_id, record] : blocks_) {
    require(block_id != 0, "block id zero is reserved");
    require(valid_state(record.state), "allocator block state is unsupported");
    if (record.state == KvBlockState::kFree) {
      require(record.owner_sequence_id == 0 && record.allocation_id == 0 && record.lease_id == 0,
              "free block retains ownership metadata");
    } else {
      require(record.allocation_id != 0, "owned block is missing allocation id");
      const auto allocation = allocations_.find(record.allocation_id);
      require(allocation != allocations_.end(), "owned block references missing allocation");
      require(allocation->second.owner_sequence_id == record.owner_sequence_id,
              "allocation owner does not match block owner");
      require(contains(allocation->second.block_ids, block_id),
              "allocation does not contain its owned block");
    }
    if (record.lease_id != 0) {
      const auto lease = leases_.find(record.lease_id);
      require(lease != leases_.end(), "leased block references missing lease");
      require(contains(lease->second.block_ids, block_id),
              "lease does not contain its owned block");
    }
  }
  for (const auto& [allocation_id, allocation] : allocations_) {
    require(allocation_id != 0 && !allocation.block_ids.empty(),
            "allocation ledger contains an empty record");
    require(!duplicates(allocation.block_ids), "allocation ledger contains duplicate blocks");
    for (const auto block_id : allocation.block_ids) {
      const auto& record = find_block(block_id);
      require(record.allocation_id == allocation_id,
              "allocation ledger and block record disagree");
    }
  }
  for (const auto& [lease_id, lease] : leases_) {
    require(lease_id != 0 && !lease.block_ids.empty(), "lease ledger contains an empty record");
    require(lease.dispatch_hash != 0, "lease ledger is missing dispatch identity");
    require(!lease.owner_sequence_ids.empty() && !duplicates(lease.owner_sequence_ids),
            "lease ledger contains invalid owners");
    require(!duplicates(lease.block_ids), "lease ledger contains duplicate blocks");
    for (const auto block_id : lease.block_ids) {
      const auto& record = find_block(block_id);
      require(record.lease_id == lease_id, "lease ledger and block record disagree");
    }
  }
}

}  // namespace cubulate::runtime
