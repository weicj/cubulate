#include "cubulate/runtime/cuda_paged_kv_arena.hpp"
#include "cubulate/runtime/execution_coordinator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "cubulate/cuda/attention.hpp"
#include "cubulate/cuda/softmax.hpp"

namespace {

using namespace cubulate::runtime;

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

template <class Function>
void expect_rejected(Function&& function, const char* message) {
  try {
    function();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error(message);
}

KvCachePlan plan() {
  KvCachePlan result;
  result.plan_ready = true;
  result.context_length = 32;
  result.layer_count = 2;
  result.bytes_per_element = 1;
  result.int8_key_scale_group_size = 2;
  KvCacheLayerPlan attention;
  attention.layer_index = 0;
  attention.kv_head_count = 2;
  attention.head_dim = 4;
  attention.int8_key_scale_group_size = 2;
  attention.key_bytes = 32 * 2 * 4;
  attention.value_bytes = attention.key_bytes;
  attention.key_scale_bytes = 32 * 2 * 2 * sizeof(float);
  attention.value_scale_bytes = 32 * 2 * sizeof(float);
  attention.total_bytes = attention.key_bytes + attention.value_bytes +
                          attention.key_scale_bytes + attention.value_scale_bytes;
  result.layers.push_back(attention);
  KvCacheLayerPlan recurrent;
  recurrent.layer_index = 1;
  result.layers.push_back(recurrent);
  return result;
}

ExecutionBatchDispatch dispatch(const std::vector<KvBlockAllocation>& allocations,
                                std::uint64_t step = 1) {
  ExecutionBatchPlan batch;
  batch.step_id = step;
  batch.token_budget = allocations.size();
  batch.work_kind = BatchWorkKind::kPrefill;
  batch.kv_cache_format.key_dtype = "int8";
  batch.kv_cache_format.value_dtype = "int8";
  batch.kv_cache_format.head_dim = 4;
  batch.kv_cache_format.kv_head_count = 2;
  batch.kv_cache_format.page_size = 2;
  batch.kv_cache_format.key_scale_group_size = 2;
  std::vector<KvOwnership> ownerships;
  for (const auto& allocation : allocations) {
    SequenceBatchPlan sequence;
    sequence.request_id = "request-" + std::to_string(allocation.owner_sequence_id);
    sequence.sequence_id = allocation.owner_sequence_id;
    sequence.prompt_token_count = 1;
    sequence.num_new_tokens = 1;
    sequence.max_model_tokens = 32;
    sequence.token_ids = {11};
    sequence.positions = {0};
    sequence.kv_block_ids = allocation.block_ids;
    sequence.newly_allocated_kv_block_ids = allocation.block_ids;
    batch.sequences.push_back(std::move(sequence));
    KvOwnership ownership;
    ownership.owner_sequence_id = allocation.owner_sequence_id;
    ownership.block_ids = allocation.block_ids;
    ownership.newly_allocated_block_ids = allocation.block_ids;
    ownership.write_token_count = 1;
    ownership.allow_rollback = true;
    ownerships.push_back(std::move(ownership));
  }
  ExecutionPlacement placement;
  placement.backend = "cuda";
  placement.device_index = 0;
  placement.device_profile = "test";
  placement.residency_mode = ResidencyMode::kDeviceOnly;
  return ExecutionBatchDispatch::from_batch(std::move(batch), std::move(placement),
                                             std::move(ownerships), "paged-test-v1");
}

std::vector<std::uint8_t> read_page(const cubulate::cuda::DeviceBuffer& buffer,
                                    std::size_t page_bytes, std::size_t block_id) {
  std::vector<std::uint8_t> all(buffer.size_bytes());
  buffer.copy_to_host(all.data(), all.size());
  return {all.begin() + (block_id - 1) * page_bytes,
          all.begin() + block_id * page_bytes};
}

void test_multi_sequence_and_rollback() {
  KvBlockAllocatorOptions options;
  options.block_count = 3;
  options.block_size_tokens = 2;
  KvBlockAllocator allocator(options);
  CudaPagedKvArena arena(plan(), 3, 2, 0);
  expect(arena.layers().size() == 2 && !arena.layers()[1].keys,
         "non-attention layer allocated KV pages");
  const auto first = allocator.reserve(7, 1);
  const auto second = allocator.reserve(8, 1);
  auto batch = dispatch({first, second});
  auto lease = allocator.prepare(batch);
  const auto& materialized = arena.prepare(batch, lease);
  expect(materialized.sequences.size() == 2, "missing sequence block table");
  for (std::size_t i = 0; i < 2; ++i) {
    const auto& table = materialized.sequences[i];
    expect(table.physical_slots == std::vector<std::uint32_t>({static_cast<std::uint32_t>(i)}),
           "incorrect physical slot");
    std::uint32_t device_slot = 99;
    table.device_slots->copy_to_host(&device_slot, sizeof(device_slot));
    expect(device_slot == i, "device block table upload failed");
  }
  const auto& layer = arena.layers()[0];
  expect(layer.key_page_bytes == 16 && layer.key_scale_page_bytes == 32 &&
             layer.value_scale_page_bytes == 16,
         "INT8 KV page geometry mismatch");
  std::vector<std::uint8_t> written(layer.key_page_bytes, 37);
  std::vector<std::uint8_t> value_written(layer.value_page_bytes, 19);
  std::vector<std::uint8_t> scale_written(layer.key_scale_page_bytes, 23);
  layer.keys->copy_from_host_at_offset(written.data(), written.size(), 0);
  layer.values->copy_from_host_at_offset(value_written.data(), value_written.size(), 0);
  layer.key_scales->copy_from_host_at_offset(scale_written.data(), scale_written.size(), 0);
  expect(read_page(*layer.keys, layer.key_page_bytes, 1) == written,
         "first sequence page write failed");
  const auto second_page = read_page(*layer.keys, layer.key_page_bytes, 2);
  expect(std::all_of(second_page.begin(), second_page.end(),
                     [](std::uint8_t value) { return value == 0; }),
         "second sequence page was changed");
  arena.rollback(lease);
  allocator.rollback(lease);
  const auto rolled_back_page = read_page(*layer.keys, layer.key_page_bytes, 1);
  expect(std::all_of(rolled_back_page.begin(), rolled_back_page.end(),
                     [](std::uint8_t value) { return value == 0; }),
         "rolled back page was not scrubbed");
  const auto rolled_back_value = read_page(*layer.values, layer.value_page_bytes, 1);
  const auto rolled_back_scale = read_page(*layer.key_scales, layer.key_scale_page_bytes, 1);
  expect(std::all_of(rolled_back_value.begin(), rolled_back_value.end(),
                     [](std::uint8_t value) { return value == 0; }) &&
             std::all_of(rolled_back_scale.begin(), rolled_back_scale.end(),
                         [](std::uint8_t value) { return value == 0; }),
         "rolled back value/scale page was not scrubbed");
  const auto reused = allocator.reserve(9, 1);
  expect(reused.block_ids == std::vector<std::uint64_t>({1}),
         "allocator did not reuse rolled back page");
  auto retry = dispatch({reused}, 2);
  auto retry_lease = allocator.prepare(retry);
  (void)arena.prepare(retry, retry_lease);
  allocator.commit(retry_lease);
  arena.commit(retry_lease);
  layer.keys->copy_from_host_at_offset(written.data(), written.size(), 0);
  auto borrowed = dispatch({reused}, 3);
  borrowed.batch.sequences[0].newly_allocated_kv_block_ids.clear();
  borrowed.kv_ownership[0].newly_allocated_block_ids.clear();
  auto borrowed_lease = allocator.prepare(borrowed);
  (void)arena.prepare(borrowed, borrowed_lease);
  expect(read_page(*layer.keys, layer.key_page_bytes, 1) == written,
         "preparing a committed block destroyed its KV content");
  allocator.commit(borrowed_lease);
  arena.commit(borrowed_lease);
  arena.release(9, reused.block_ids);
  allocator.release(9, reused.block_ids);
  const auto released_page = read_page(*layer.keys, layer.key_page_bytes, 1);
  expect(std::all_of(released_page.begin(), released_page.end(),
                     [](std::uint8_t value) { return value == 0; }),
         "released page was not scrubbed");
}

void test_disjoint_leases_can_overlap() {
  KvBlockAllocatorOptions options;
  options.block_count = 3;
  options.block_size_tokens = 2;
  KvBlockAllocator allocator(options);
  CudaPagedKvArena arena(plan(), 3, 2, 0);
  const auto first = allocator.reserve(101, 1);
  const auto second = allocator.reserve(102, 1);
  auto first_batch = dispatch({first}, 11);
  auto second_batch = dispatch({second}, 12);
  auto first_lease = allocator.prepare(first_batch);
  auto second_lease = allocator.prepare(second_batch);
  (void)arena.prepare(first_batch, first_lease);
  (void)arena.prepare(second_batch, second_lease);
  expect(arena.in_flight_dispatch_count() == 2,
         "disjoint paged KV leases were not retained concurrently");
  expect(arena.active_dispatch() == nullptr,
         "single-dispatch compatibility view exposed an ambiguous lease");

  arena.rollback(first_lease);
  allocator.rollback(first_lease);
  expect(arena.in_flight_dispatch_count() == 1,
         "rolling back one lease removed another in-flight dispatch");

  allocator.commit(second_lease);
  arena.commit(second_lease);
  expect(arena.in_flight_dispatch_count() == 0 &&
             allocator.committed_block_count() == 1,
         "committing the surviving lease did not finalize isolated ownership");
  arena.release(102, second.block_ids);
  allocator.release(102, second.block_ids);
}

void test_rejections() {
  CudaPagedKvArena arena(plan(), 2, 2, 0);
  KvBlockAllocatorOptions options;
  options.block_count = 2;
  options.block_size_tokens = 2;
  KvBlockAllocator allocator(options);
  const auto allocation = allocator.reserve(7, 1);
  auto batch = dispatch({allocation});
  auto lease = allocator.prepare(batch);
  auto wrong_device = batch;
  wrong_device.placement.device_index = 1;
  expect_rejected([&] { (void)arena.prepare(wrong_device, lease); },
                  "cross-device dispatch was accepted");
  auto wrong_format = batch;
  wrong_format.batch.kv_cache_format.key_scale_group_size = 1;
  expect_rejected([&] { (void)arena.prepare(wrong_format, lease); },
                  "wrong INT8 scale format was accepted");
  auto wrong_lease = lease;
  wrong_lease.dispatch_hash ^= 1;
  expect_rejected([&] { (void)arena.prepare(batch, wrong_lease); },
                  "tampered lease was accepted");
  (void)arena.prepare(batch, lease);
  expect_rejected([&] { arena.release(7, allocation.block_ids); },
                  "in-flight block was released");
  allocator.commit(lease);
  arena.commit(lease);
  expect_rejected([&] { arena.release(8, allocation.block_ids); },
                  "foreign owner released committed block");
  arena.release(7, allocation.block_ids);
  allocator.release(7, allocation.block_ids);
}

void test_prepare_rejects_without_claiming_physical_ownership() {
  CudaPagedKvArena arena(plan(), 2, 2, 0);
  KvBlockAllocatorOptions options;
  options.block_count = 2;
  options.block_size_tokens = 2;
  KvBlockAllocator allocator(options);
  const auto allocation = allocator.reserve(17, 1);
  auto batch = dispatch({allocation});
  auto lease = allocator.prepare(batch);
  auto invalid = batch;
  invalid.placement.device_index = 1;
  expect_rejected([&] { (void)arena.prepare(invalid, lease); },
                  "invalid physical preparation was accepted");
  expect(arena.active_dispatch() == nullptr,
         "rejected physical preparation retained an active dispatch");
  auto out_of_range = batch;
  out_of_range.batch.sequences.front().positions = {2};
  auto out_of_range_lease = lease;
  out_of_range_lease.dispatch_hash = out_of_range.hash();
  expect_rejected([&] { (void)arena.prepare(out_of_range, out_of_range_lease); },
                  "KV write beyond block table was accepted");
  expect(arena.active_dispatch() == nullptr,
         "out-of-range KV write retained an active dispatch");
  allocator.rollback(lease);
  auto reused = allocator.reserve(18, 1);
  expect(reused.block_ids == allocation.block_ids,
         "rejected physical preparation leaked the logical reservation");
  allocator.rollback(reused);
}

void test_rollback_restores_existing_committed_page() {
  CudaPagedKvArena arena(plan(), 2, 2, 0);
  KvBlockAllocatorOptions options;
  options.block_count = 2;
  options.block_size_tokens = 2;
  KvBlockAllocator allocator(options);
  auto allocation = allocator.reserve(23, 2);
  auto first = dispatch({allocation}, 1);
  auto first_lease = allocator.prepare(first);
  (void)arena.prepare(first, first_lease);
  allocator.commit(first_lease);
  arena.commit(first_lease);

  const auto& layer = arena.layers().front();
  const auto write_page = [&](cubulate::cuda::DeviceBuffer& buffer, std::size_t page_bytes,
                              std::uint8_t value) {
    std::vector<std::uint8_t> data(page_bytes, value);
    buffer.copy_from_host_at_offset(data.data(), data.size(), page_bytes);
  };
  write_page(*layer.keys, layer.key_page_bytes, 41);
  write_page(*layer.values, layer.value_page_bytes, 42);
  write_page(*layer.key_scales, layer.key_scale_page_bytes, 43);
  write_page(*layer.value_scales, layer.value_scale_page_bytes, 44);

  auto continuation = dispatch({allocation}, 2);
  continuation.batch.sequences.front().newly_allocated_kv_block_ids.clear();
  continuation.batch.sequences.front().computed_token_count = 2;
  continuation.batch.sequences.front().prompt_token_count = 3;
  continuation.batch.sequences.front().positions = {2};
  continuation.kv_ownership.front().newly_allocated_block_ids.clear();
  continuation.kv_ownership.front().read_token_count = 2;
  continuation.continuations.front().next_token_position = 2;
  continuation.continuations.front().kv_visible_length = 2;
  continuation.continuations.front().rollback_token_position = 2;
  continuation.continuations.front().rollback_kv_visible_length = 2;
  auto continuation_lease = allocator.prepare(continuation);
  (void)arena.prepare(continuation, continuation_lease);
  write_page(*layer.keys, layer.key_page_bytes, 91);
  write_page(*layer.values, layer.value_page_bytes, 92);
  write_page(*layer.key_scales, layer.key_scale_page_bytes, 93);
  write_page(*layer.value_scales, layer.value_scale_page_bytes, 94);
  arena.rollback(continuation_lease);
  allocator.rollback(continuation_lease);

  const auto expect_page_value = [&](const cubulate::cuda::DeviceBuffer& buffer,
                                     std::size_t page_bytes, std::uint8_t value,
                                     const char* message) {
    const auto page = read_page(buffer, page_bytes, allocation.block_ids.back());
    expect(std::all_of(page.begin(), page.end(), [value](auto byte) {
             return byte == value;
           }), message);
  };
  expect_page_value(*layer.keys, layer.key_page_bytes, 41,
                    "rollback did not restore committed K page");
  expect_page_value(*layer.values, layer.value_page_bytes, 42,
                    "rollback did not restore committed V page");
  expect_page_value(*layer.key_scales, layer.key_scale_page_bytes, 43,
                    "rollback did not restore committed K scale page");
  expect_page_value(*layer.value_scales, layer.value_scale_page_bytes, 44,
                    "rollback did not restore committed V scale page");
  arena.release(23, allocation.block_ids);
  allocator.release(23, allocation.block_ids);
}

void test_paged_attention_matches_contiguous() {
  constexpr std::uint64_t kPageSize = 2;
  constexpr std::uint64_t kContext = 4;
  constexpr std::uint64_t kHeadSize = 4;
  constexpr std::uint64_t kQHeads = 4;
  constexpr std::uint64_t kKvHeads = 2;
  constexpr std::uint64_t kGroups = 2;
  constexpr float kScale = 0.5F;

  KvBlockAllocatorOptions options;
  options.block_count = 2;
  options.block_size_tokens = kPageSize;
  KvBlockAllocator allocator(options);
  CudaPagedKvArena arena(plan(), 2, kPageSize, 0);
  const auto allocation = allocator.reserve(41, 2);
  auto batch = dispatch({allocation}, 9);
  auto lease = allocator.prepare(batch);
  const auto& materialized = arena.prepare(batch, lease);
  const auto& table = materialized.sequences.front();

  const std::size_t query_count = kQHeads * kHeadSize;
  const std::size_t kv_count = kContext * kKvHeads * kHeadSize;
  std::vector<float> query_host(query_count);
  std::vector<float> key_host(kv_count);
  std::vector<float> value_host(kv_count);
  for (std::size_t i = 0; i < query_host.size(); ++i) {
    query_host[i] = static_cast<float>((i % 7) + 1) * 0.07F;
  }
  for (std::size_t i = 0; i < key_host.size(); ++i) {
    key_host[i] = static_cast<float>((i % 11) + 1) * 0.05F;
    value_host[i] = static_cast<float>((i % 13) + 1) * 0.04F - 0.2F;
  }
  cubulate::cuda::DeviceBuffer query(query_host.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer key(key_host.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer value(value_host.size() * sizeof(float), 0);
  query.copy_from_host(query_host.data(), query_host.size() * sizeof(float));
  key.copy_from_host(key_host.data(), key_host.size() * sizeof(float));
  value.copy_from_host(value_host.data(), value_host.size() * sizeof(float));

  cubulate::cuda::DeviceBuffer contiguous_key(kv_count, 0);
  cubulate::cuda::DeviceBuffer contiguous_value(kv_count, 0);
  cubulate::cuda::DeviceBuffer contiguous_key_scales(kContext * kKvHeads * kGroups * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer contiguous_value_scales(kContext * kKvHeads * kGroups * sizeof(float), 0);
  (void)cubulate::cuda::write_f32_to_int8_kv_cache_batched_device_into(
      key, value, contiguous_key, contiguous_value, contiguous_key_scales,
      contiguous_value_scales, 0, kContext, kKvHeads, kHeadSize, kContext, kGroups);

  const auto& layer = arena.layers().front();
  const auto page_key_bytes = static_cast<std::size_t>(layer.key_page_bytes);
  const auto page_value_bytes = static_cast<std::size_t>(layer.value_page_bytes);
  const auto page_key_scale_bytes = static_cast<std::size_t>(layer.key_scale_page_bytes);
  const auto page_value_scale_bytes = static_cast<std::size_t>(layer.value_scale_page_bytes);
  std::vector<std::uint8_t> contiguous_key_host(contiguous_key.size_bytes());
  std::vector<std::uint8_t> contiguous_value_host(contiguous_value.size_bytes());
  std::vector<std::uint8_t> contiguous_key_scales_host(contiguous_key_scales.size_bytes());
  std::vector<std::uint8_t> contiguous_value_scales_host(contiguous_value_scales.size_bytes());
  contiguous_key.copy_to_host(contiguous_key_host.data(), contiguous_key_host.size());
  contiguous_value.copy_to_host(contiguous_value_host.data(), contiguous_value_host.size());
  contiguous_key_scales.copy_to_host(contiguous_key_scales_host.data(),
                                     contiguous_key_scales_host.size());
  contiguous_value_scales.copy_to_host(contiguous_value_scales_host.data(),
                                       contiguous_value_scales_host.size());
  (void)cubulate::cuda::write_f32_to_int8_kv_cache_paged_device_into(
      key, value, *table.device_slots, *layer.keys, *layer.values, *layer.key_scales,
      *layer.value_scales, 0, kContext, kPageSize, table.physical_slots.size(),
      kKvHeads, kHeadSize, kGroups);
  const auto expect_page_bytes = [&](const cubulate::cuda::DeviceBuffer& pages,
                                     const std::vector<std::uint8_t>& contiguous,
                                     std::size_t page_bytes, const char* message) {
    for (std::size_t page = 0; page < 2; ++page) {
      const auto actual = read_page(pages, page_bytes, page + 1);
      const auto begin = contiguous.begin() + static_cast<std::ptrdiff_t>(page * page_bytes);
      expect(std::equal(actual.begin(), actual.end(), begin), message);
    }
  };
  expect_page_bytes(*layer.keys, contiguous_key_host, page_key_bytes,
                    "paged key write differs from contiguous INT8 reference");
  expect_page_bytes(*layer.values, contiguous_value_host, page_value_bytes,
                    "paged value write differs from contiguous INT8 reference");
  expect_page_bytes(*layer.key_scales, contiguous_key_scales_host, page_key_scale_bytes,
                    "paged key scale write differs from contiguous INT8 reference");
  expect_page_bytes(*layer.value_scales, contiguous_value_scales_host, page_value_scale_bytes,
                    "paged value scale write differs from contiguous INT8 reference");

  cubulate::cuda::DeviceBuffer query_quant(query_count, 0);
  cubulate::cuda::DeviceBuffer query_scales(kQHeads * sizeof(float), 0);
  (void)cubulate::cuda::quantize_f32_to_int8_per_head_device_into(
      query, query_quant, query_scales, kQHeads, kHeadSize);
  cubulate::cuda::DeviceBuffer contiguous_scores(kQHeads * kContext * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer contiguous_weights(kQHeads * kContext * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer contiguous_output(query_count * sizeof(float), 0);
  (void)cubulate::cuda::attention_kcache_scores_int8_device_into(
      query, contiguous_key, contiguous_key_scales, query_quant, query_scales,
      contiguous_scores, kHeadSize, kQHeads, kKvHeads, kContext, kScale, kGroups);
  (void)cubulate::cuda::softmax_rows_f32_device_into(contiguous_scores, contiguous_weights, kQHeads,
                                                 kContext);
  (void)cubulate::cuda::attention_values_int8_device_into(
      contiguous_weights, contiguous_value, contiguous_value_scales, contiguous_output,
      kHeadSize, kQHeads, kKvHeads, kContext);

  cubulate::cuda::DeviceBuffer paged_scores(kQHeads * kContext * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer paged_output(query_count * sizeof(float), 0);
  const auto paged_result = cubulate::cuda::attention_causal_f32_int8kv_paged_device_into(
      query, *layer.keys, *layer.values, *layer.key_scales, *layer.value_scales,
      *table.device_slots, paged_scores, paged_output, kPageSize, table.physical_slots.size(),
      kContext, kHeadSize, kQHeads, kKvHeads, kScale, kGroups);
  expect(paged_result.context_length == kContext && paged_result.page_size == kPageSize,
         "paged attention result metadata mismatch");
  std::vector<float> contiguous_output_host(query_count);
  std::vector<float> paged_output_host(query_count);
  contiguous_output.copy_to_host(contiguous_output_host.data(),
                                 contiguous_output_host.size() * sizeof(float));
  paged_output.copy_to_host(paged_output_host.data(), paged_output_host.size() * sizeof(float));
  for (std::size_t i = 0; i < query_count; ++i) {
    expect(std::fabs(contiguous_output_host[i] - paged_output_host[i]) < 1.0e-4F,
           "paged attention output differs from contiguous INT8-KV reference");
  }

  const std::vector<std::uint32_t> reversed_slots{1, 0};
  cubulate::cuda::DeviceBuffer reversed_table(reversed_slots.size() * sizeof(std::uint32_t), 0);
  reversed_table.copy_from_host(reversed_slots.data(), reversed_table.size_bytes());
  (void)cubulate::cuda::write_f32_to_int8_kv_cache_paged_device_into(
      key, value, reversed_table, *layer.keys, *layer.values, *layer.key_scales,
      *layer.value_scales, 0, kContext, kPageSize, reversed_slots.size(),
      kKvHeads, kHeadSize, kGroups);
  (void)cubulate::cuda::attention_causal_f32_int8kv_paged_device_into(
      query, *layer.keys, *layer.values, *layer.key_scales, *layer.value_scales,
      reversed_table, paged_scores, paged_output, kPageSize, reversed_slots.size(),
      kContext, kHeadSize, kQHeads, kKvHeads, kScale, kGroups);
  paged_output.copy_to_host(paged_output_host.data(), paged_output_host.size() * sizeof(float));
  for (std::size_t i = 0; i < query_count; ++i) {
    expect(std::fabs(contiguous_output_host[i] - paged_output_host[i]) < 1.0e-4F,
           "reordered block table changed paged attention output");
  }

  const std::vector<std::uint32_t> invalid_slots{2, 0};
  reversed_table.copy_from_host(invalid_slots.data(), reversed_table.size_bytes());
  bool write_rejected = false;
  bool attention_rejected = false;
  try {
    (void)cubulate::cuda::write_f32_to_int8_kv_cache_paged_device_into(
        key, value, reversed_table, *layer.keys, *layer.values, *layer.key_scales,
        *layer.value_scales, 0, kContext, kPageSize, invalid_slots.size(),
        kKvHeads, kHeadSize, kGroups);
  } catch (const std::runtime_error&) {
    write_rejected = true;
  }
  try {
    (void)cubulate::cuda::attention_causal_f32_int8kv_paged_device_into(
        query, *layer.keys, *layer.values, *layer.key_scales, *layer.value_scales,
        reversed_table, paged_scores, paged_output, kPageSize, invalid_slots.size(),
        kContext, kHeadSize, kQHeads, kKvHeads, kScale, kGroups);
  } catch (const std::runtime_error&) {
    attention_rejected = true;
  }
  expect(write_rejected && attention_rejected,
         "paged kernels accepted an out-of-range physical page id");

  allocator.commit(lease);
  arena.commit(lease);
  arena.release(41, allocation.block_ids);
  allocator.release(41, allocation.block_ids);
}

class PagedAttentionExecutor final : public ExecutionBatchExecutor {
 public:
  explicit PagedAttentionExecutor(CudaPagedKvArena& arena, bool fail_after_write = false)
      : arena_(arena), fail_after_write_(fail_after_write) {}

  ExecutionBatchResult execute(const ExecutionBatchDispatch& batch,
                               const KvDispatchLease& lease) override {
    expect(batch.batch.sequences.size() == 1, "attention fixture expected one sequence");
    const auto* active = arena_.active_dispatch();
    expect(active != nullptr && active->lease_id == lease.lease_id,
           "executor did not receive a prepared physical KV lease");
    const auto& table = active->sequences.front();
    const auto& layer = arena_.layers().front();
    constexpr std::uint64_t kContext = 4;
    constexpr std::uint64_t kKvHeads = 2;
    constexpr std::uint64_t kHeadSize = 4;
    constexpr std::uint64_t kQHeads = 4;
    constexpr std::uint64_t kGroups = 2;
    std::vector<float> key_host(kContext * kKvHeads * kHeadSize);
    std::vector<float> value_host(key_host.size());
    std::vector<float> query_host(kQHeads * kHeadSize);
    for (std::size_t i = 0; i < key_host.size(); ++i) {
      key_host[i] = static_cast<float>((i % 11) + 1) * 0.05F;
      value_host[i] = static_cast<float>((i % 13) + 1) * 0.04F - 0.2F;
    }
    for (std::size_t i = 0; i < query_host.size(); ++i) {
      query_host[i] = static_cast<float>((i % 7) + 1) * 0.07F;
    }
    cubulate::cuda::DeviceBuffer key(key_host.size() * sizeof(float), 0);
    cubulate::cuda::DeviceBuffer value(value_host.size() * sizeof(float), 0);
    cubulate::cuda::DeviceBuffer query(query_host.size() * sizeof(float), 0);
    key.copy_from_host(key_host.data(), key.size_bytes());
    value.copy_from_host(value_host.data(), value.size_bytes());
    query.copy_from_host(query_host.data(), query.size_bytes());
    (void)cubulate::cuda::write_f32_to_int8_kv_cache_paged_device_into(
        key, value, *table.device_slots, *layer.keys, *layer.values,
        *layer.key_scales, *layer.value_scales, 0, kContext, 2,
        table.physical_slots.size(), kKvHeads, kHeadSize, kGroups);
    if (fail_after_write_) {
      throw std::runtime_error("injected failure after paged KV write");
    }

    cubulate::cuda::DeviceBuffer paged_scores(kQHeads * kContext * sizeof(float), 0);
    cubulate::cuda::DeviceBuffer paged_output(query.size_bytes(), 0);
    (void)cubulate::cuda::attention_causal_f32_int8kv_paged_device_into(
        query, *layer.keys, *layer.values, *layer.key_scales, *layer.value_scales,
        *table.device_slots, paged_scores, paged_output, 2, table.physical_slots.size(),
        kContext, kHeadSize, kQHeads, kKvHeads, 0.5F, kGroups);

    cubulate::cuda::DeviceBuffer contiguous_key(key_host.size(), 0);
    cubulate::cuda::DeviceBuffer contiguous_value(value_host.size(), 0);
    cubulate::cuda::DeviceBuffer contiguous_key_scales(
        kContext * kKvHeads * kGroups * sizeof(float), 0);
    cubulate::cuda::DeviceBuffer contiguous_value_scales(
        kContext * kKvHeads * sizeof(float), 0);
    cubulate::cuda::DeviceBuffer query_quant(query_host.size(), 0);
    cubulate::cuda::DeviceBuffer query_scales(kQHeads * sizeof(float), 0);
    cubulate::cuda::DeviceBuffer contiguous_scores(paged_scores.size_bytes(), 0);
    cubulate::cuda::DeviceBuffer contiguous_weights(paged_scores.size_bytes(), 0);
    cubulate::cuda::DeviceBuffer contiguous_output(query.size_bytes(), 0);
    (void)cubulate::cuda::write_f32_to_int8_kv_cache_batched_device_into(
        key, value, contiguous_key, contiguous_value, contiguous_key_scales,
        contiguous_value_scales, 0, kContext, kKvHeads, kHeadSize, kContext, kGroups);
    (void)cubulate::cuda::quantize_f32_to_int8_per_head_device_into(
        query, query_quant, query_scales, kQHeads, kHeadSize);
    (void)cubulate::cuda::attention_kcache_scores_int8_device_into(
        query, contiguous_key, contiguous_key_scales, query_quant, query_scales,
        contiguous_scores, kHeadSize, kQHeads, kKvHeads, kContext, 0.5F, kGroups);
    (void)cubulate::cuda::softmax_rows_f32_device_into(
        contiguous_scores, contiguous_weights, kQHeads, kContext);
    (void)cubulate::cuda::attention_values_int8_device_into(
        contiguous_weights, contiguous_value, contiguous_value_scales,
        contiguous_output, kHeadSize, kQHeads, kKvHeads, kContext);
    std::vector<float> actual(query_host.size());
    std::vector<float> reference(query_host.size());
    paged_output.copy_to_host(actual.data(), paged_output.size_bytes());
    contiguous_output.copy_to_host(reference.data(), contiguous_output.size_bytes());
    for (std::size_t i = 0; i < actual.size(); ++i) {
      expect(std::fabs(actual[i] - reference[i]) < 1.0e-4F,
             "coordinated paged attention differs from contiguous reference");
    }
    ran_attention_ = true;

    ExecutionBatchResult result;
    result.dispatch_id = batch.dispatch_id;
    result.dispatch_hash = batch.hash();
    result.lease_id = lease.lease_id;
    const auto& sequence = batch.batch.sequences.front();
    ExecutionSequenceResult row;
    row.request_id = sequence.request_id;
    row.sequence_id = sequence.sequence_id;
    row.status = ExecutionSequenceStatus::kCommitted;
    row.read_token_count = sequence.computed_token_count;
    row.write_token_count = sequence.num_new_tokens;
    row.committed_token_count = sequence.num_new_tokens;
    result.sequences.push_back(std::move(row));
    return result;
  }

  [[nodiscard]] bool ran_attention() const noexcept { return ran_attention_; }

 private:
  CudaPagedKvArena& arena_;
  bool fail_after_write_{};
  bool ran_attention_{};
};

void test_coordinated_cuda_paged_attention_transaction() {
  KvBlockAllocatorOptions allocator_options;
  allocator_options.block_count = 2;
  allocator_options.block_size_tokens = 2;
  KvBlockAllocator allocator(allocator_options);
  RequestScheduler scheduler;
  CudaPagedKvArena arena(plan(), 2, 2, 0);
  RequestState request;
  request.request_id = "paged-attention";
  request.sequence_id = 42;
  request.progress.prompt_token_count = 4;
  request.progress.max_model_tokens = 32;
  expect(scheduler.admit(request).accepted(), "CUDA coordinator fixture admission failed");
  scheduler.begin_prefill(request.request_id);
  scheduler.schedule_tokens(request.request_id, {11, 12, 13, 14}, {0, 1, 2, 3});

  SchedulerBatchExecutionOptions options;
  options.selection.step_id = 7;
  options.selection.token_budget = 4;
  options.selection.residency_mode = ResidencyMode::kDeviceOnly;
  options.selection.kv_cache_format.key_dtype = "int8";
  options.selection.kv_cache_format.value_dtype = "int8";
  options.selection.kv_cache_format.head_dim = 4;
  options.selection.kv_cache_format.kv_head_count = 2;
  options.selection.kv_cache_format.page_size = 2;
  options.selection.kv_cache_format.key_scale_group_size = 2;
  options.placement.backend = "cuda";
  options.placement.device_index = 0;
  options.placement.device_profile = "test";
  options.placement.residency_mode = ResidencyMode::kDeviceOnly;
  options.selected_kernel_abi = "paged-test-v1";
  options.allow_rollback = true;
  ExecutionBatchCoordinator coordinator(scheduler, allocator, &arena);

  auto allocation = allocator.reserve(42, 2);
  scheduler.set_kv_blocks(request.request_id, allocation.block_ids, allocation.block_ids);
  auto first_dispatch = scheduler.build_execution_batch_dispatch(options);
  PagedAttentionExecutor failing_executor(arena, true);
  const auto failed = coordinator.run(first_dispatch, failing_executor);
  expect(!failed.committed() && allocator.free_block_count() == 2 &&
             arena.active_dispatch() == nullptr,
         "failed CUDA work did not release its physical and logical lease");
  for (const auto block_id : allocation.block_ids) {
    const auto page = read_page(*arena.layers().front().keys,
                                arena.layers().front().key_page_bytes, block_id);
    expect(std::all_of(page.begin(), page.end(), [](auto value) { return value == 0; }),
           "failed CUDA work left dirty paged KV data");
  }

  allocation = allocator.reserve(42, 2);
  scheduler.set_kv_blocks(request.request_id, allocation.block_ids, allocation.block_ids);
  auto retry_dispatch = scheduler.build_execution_batch_dispatch(options);
  PagedAttentionExecutor executor(arena);
  const auto committed = coordinator.run(retry_dispatch, executor);
  expect(committed.committed() && executor.ran_attention() &&
             scheduler.request(request.request_id).progress.computed_token_count == 4 &&
             allocator.committed_block_count() == 2 && arena.active_dispatch() == nullptr,
         "coordinated CUDA paged attention did not commit token and KV progress");
  arena.release(42, allocation.block_ids);
  allocator.release(42, allocation.block_ids);
}

}  // namespace

int main() {
  try {
    test_multi_sequence_and_rollback();
    test_disjoint_leases_can_overlap();
    test_rejections();
    test_prepare_rejects_without_claiming_physical_ownership();
    test_rollback_restores_existing_committed_page();
    test_paged_attention_matches_contiguous();
    test_coordinated_cuda_paged_attention_transaction();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA paged KV arena test failed: " << error.what() << '\n';
    return 1;
  }
}
