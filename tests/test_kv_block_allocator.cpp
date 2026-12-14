#include "cubulate/runtime/kv_block_allocator.hpp"

#include <iostream>
#include <stdexcept>

namespace {

using cubulate::runtime::ExecutionBatchDispatch;
using cubulate::runtime::ExecutionBatchPlan;
using cubulate::runtime::ExecutionPlacement;
using cubulate::runtime::KvBlockAllocator;
using cubulate::runtime::KvBlockAllocatorOptions;
using cubulate::runtime::KvBlockState;
using cubulate::runtime::KvCacheFormat;
using cubulate::runtime::KvOwnership;
using cubulate::runtime::ResidencyMode;
using cubulate::runtime::SequenceBatchPlan;

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <typename Function>
void expect_invalid(Function&& function, const char* message) {
  bool rejected = false;
  try {
    function();
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  expect(rejected, message);
}

ExecutionBatchDispatch make_dispatch(const std::vector<std::uint64_t>& block_ids,
                                     const std::vector<std::uint64_t>& new_blocks,
                                     std::uint64_t sequence_id = 7,
                                     bool allow_rollback = true) {
  SequenceBatchPlan sequence;
  sequence.request_id = "request-" + std::to_string(sequence_id);
  sequence.sequence_id = sequence_id;
  sequence.prompt_token_count = 1;
  sequence.computed_token_count = 0;
  sequence.num_new_tokens = 1;
  sequence.max_model_tokens = 16;
  sequence.token_ids = {11};
  sequence.positions = {0};
  sequence.kv_block_ids = block_ids;
  sequence.newly_allocated_kv_block_ids = new_blocks;

  ExecutionBatchPlan batch;
  batch.step_id = 1;
  batch.token_budget = 1;
  batch.work_kind = cubulate::runtime::BatchWorkKind::kPrefill;
  batch.sequences.push_back(std::move(sequence));
  batch.kv_cache_format.key_dtype = "int8";
  batch.kv_cache_format.value_dtype = "int8";
  batch.kv_cache_format.head_dim = 64;
  batch.kv_cache_format.kv_head_count = 4;
  batch.kv_cache_format.key_scale_group_size = 32;
  batch.kv_cache_format.value_scale_group_size = 32;

  ExecutionPlacement placement;
  placement.backend = "host";
  placement.device_profile = "reference";
  placement.device_index = -1;
  placement.residency_mode = ResidencyMode::kHostPreferred;

  KvOwnership ownership;
  ownership.owner_sequence_id = sequence_id;
  ownership.block_ids = block_ids;
  ownership.newly_allocated_block_ids = new_blocks;
  ownership.write_token_count = 1;
  ownership.allow_rollback = allow_rollback;
  return ExecutionBatchDispatch::from_batch(
      std::move(batch), std::move(placement), {std::move(ownership)}, "reference-v1");
}

void test_reservation_and_commit() {
  KvBlockAllocatorOptions options;
  options.block_count = 3;
  options.block_size_tokens = 16;
  KvBlockAllocator allocator(options);
  const auto allocation = allocator.reserve(7, 2);
  expect(allocation.block_ids == std::vector<std::uint64_t>({1, 2}),
         "allocator did not use deterministic free block order");
  expect(allocator.reserved_block_count() == 2 && allocator.free_block_count() == 1,
         "reservation counters are incorrect");

  auto dispatch = make_dispatch(allocation.block_ids, allocation.block_ids);
  auto lease = allocator.prepare(dispatch);
  expect(lease.block_ids == allocation.block_ids, "lease did not preserve dispatch block ids");
  expect(allocator.reserved_block_count() == 2, "prepare changed reservation state");
  allocator.commit(lease);
  expect(lease.state == cubulate::runtime::KvDispatchLease::State::kCommitted,
         "commit did not finalize lease state");
  expect(allocator.committed_block_count() == 2 && allocator.reserved_block_count() == 0,
         "commit counters are incorrect");
  expect(allocator.state(1) == KvBlockState::kCommitted && allocator.owner(2) == 7,
         "commit lost block ownership");
  allocator.release(7);
  expect(allocator.free_block_count() == 3, "release did not return blocks to the pool");
  allocator.validate();
}

void test_rollback_and_reuse() {
  KvBlockAllocatorOptions options;
  options.block_count = 2;
  KvBlockAllocator allocator(options);
  const auto allocation = allocator.reserve(9, 1);
  auto lease = allocator.prepare(make_dispatch(allocation.block_ids, allocation.block_ids, 9));
  allocator.rollback(lease);
  expect(allocator.free_block_count() == 2 && allocator.reserved_block_count() == 0,
         "rollback did not free pending blocks");
  expect(lease.state == cubulate::runtime::KvDispatchLease::State::kRolledBack,
         "rollback did not finalize lease state");

  const auto reused = allocator.reserve(11, 1);
  expect(reused.block_ids == std::vector<std::uint64_t>({1}),
         "rolled back block was not reusable");
}

void test_unattached_reservation_rollback_and_complete_coverage() {
  KvBlockAllocatorOptions options;
  options.block_count = 3;
  KvBlockAllocator allocator(options);
  auto allocation = allocator.reserve(5, 2);
  auto partial = make_dispatch({allocation.block_ids.front()}, {allocation.block_ids.front()}, 5);
  expect_invalid([&] { (void)allocator.prepare(partial); },
                 "allocator accepted a partial pending allocation");
  allocator.rollback(allocation);
  expect(allocation.block_ids.empty() && allocation.allocation_id == 0,
         "reservation rollback did not clear its receipt");
  expect(allocator.free_block_count() == 3, "reservation rollback leaked blocks");
}

void test_fail_closed_owner_and_double_lease() {
  KvBlockAllocatorOptions options;
  options.block_count = 2;
  KvBlockAllocator allocator(options);
  const auto allocation = allocator.reserve(7, 1);

  auto wrong_owner = make_dispatch(allocation.block_ids, allocation.block_ids, 8);
  expect_invalid([&] { (void)allocator.prepare(wrong_owner); },
                 "allocator accepted a mismatched KV owner");

  auto dispatch = make_dispatch(allocation.block_ids, allocation.block_ids);
  auto lease = allocator.prepare(dispatch);
  expect_invalid([&] { (void)allocator.prepare(dispatch); },
                 "allocator accepted a block already attached to a lease");
  auto tampered = lease;
  tampered.dispatch_hash ^= 1U;
  expect_invalid([&] { allocator.commit(tampered); },
                 "allocator accepted a tampered lease receipt");
  allocator.rollback(lease);

  const auto committed = allocator.reserve(7, 1);
  auto committed_dispatch = make_dispatch(committed.block_ids, committed.block_ids);
  auto committed_lease = allocator.prepare(committed_dispatch);
  allocator.commit(committed_lease);
  auto invalid_new = make_dispatch(committed.block_ids, committed.block_ids);
  invalid_new.kv_ownership.front().allow_rollback = false;
  expect_invalid([&] { (void)allocator.prepare(invalid_new); },
                 "allocator accepted new blocks without rollback ownership");
}

void test_capacity_and_contract_validation() {
  KvBlockAllocatorOptions invalid;
  expect_invalid([&] { KvBlockAllocator broken(invalid); },
                 "zero-capacity allocator was accepted");

  KvBlockAllocatorOptions options;
  options.block_count = 1;
  KvBlockAllocator allocator(options);
  (void)allocator.reserve(1, 1);
  expect_invalid([&] { (void)allocator.reserve(2, 1); },
                 "allocator overcommitted KV capacity");

  auto empty = make_dispatch({}, {});
  expect_invalid([&] { (void)allocator.prepare(empty); },
                 "allocator accepted dispatch without KV blocks");
}

}  // namespace

int main() {
  try {
    test_reservation_and_commit();
    test_rollback_and_reuse();
    test_unattached_reservation_rollback_and_complete_coverage();
    test_fail_closed_owner_and_double_lease();
    test_capacity_and_contract_validation();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "KV block allocator contract test failed: " << error.what() << '\n';
    return 1;
  }
}
