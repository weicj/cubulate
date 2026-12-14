#include "cubulate/runtime/request_context_coordinator.hpp"

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace cubulate::runtime;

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

template <typename Function>
void expect_throw(Function&& function, const char* message) {
  bool rejected = false;
  try {
    function();
  } catch (const std::exception&) {
    rejected = true;
  }
  expect(rejected, message);
}

SequenceBatchPlan make_sequence(std::string request_id, std::uint64_t sequence_id,
                                std::uint64_t computed_token_count = 4) {
  SequenceBatchPlan sequence;
  sequence.request_id = std::move(request_id);
  sequence.sequence_id = sequence_id;
  sequence.prompt_token_count = computed_token_count;
  sequence.computed_token_count = computed_token_count;
  sequence.num_new_tokens = 1;
  sequence.max_model_tokens = 32;
  sequence.token_ids = {17};
  sequence.positions = {computed_token_count};
  sequence.kv_block_ids = {sequence_id * 2};
  sequence.newly_allocated_kv_block_ids = {sequence_id * 2};
  sequence.validate();
  return sequence;
}

ExecutionBatchDispatch make_dispatch() {
  ExecutionBatchPlan batch;
  batch.step_id = 9;
  batch.token_budget = 2;
  batch.work_kind = BatchWorkKind::kDecode;
  batch.sequences.push_back(make_sequence("request-a", 41));
  batch.sequences.push_back(make_sequence("request-b", 42));
  batch.kv_cache_format.key_dtype = "int8";
  batch.kv_cache_format.value_dtype = "int8";
  batch.kv_cache_format.head_dim = 64;
  batch.kv_cache_format.kv_head_count = 4;
  batch.kv_cache_format.key_scale_group_size = 32;
  batch.kv_cache_format.value_scale_group_size = 32;
  batch.residency_mode = ResidencyMode::kHostPreferred;

  ExecutionPlacement placement;
  placement.backend = "host";
  placement.device_profile = "reference";
  placement.device_index = -1;
  placement.residency_mode = ResidencyMode::kHostPreferred;

  std::vector<KvOwnership> ownership;
  for (const auto& sequence : batch.sequences) {
    KvOwnership value;
    value.owner_sequence_id = sequence.sequence_id;
    value.block_ids = sequence.kv_block_ids;
    value.newly_allocated_block_ids = sequence.newly_allocated_kv_block_ids;
    value.read_token_count = sequence.computed_token_count;
    value.write_token_count = sequence.num_new_tokens;
    value.allow_rollback = true;
    ownership.push_back(std::move(value));
  }
  return ExecutionBatchDispatch::from_batch(std::move(batch), std::move(placement),
                                            std::move(ownership), "host-reference-v1",
                                            "host_reference", false, true, false, 77);
}

RequestContextSnapshot make_context(const SequenceBatchPlan& sequence,
                                    std::uint64_t graph_identity = 0,
                                    std::uint64_t workspace_identity = 0) {
  RequestContextSnapshot context;
  context.request_id = sequence.request_id;
  context.sequence_id = sequence.sequence_id;
  context.continuation = ExecutionContinuationState::from_sequence(
      sequence, graph_identity, workspace_identity, 0, 0, false, true);
  context.hydrated = false;
  context.validate();
  return context;
}

void add_contexts(HostRequestContextRegistry& registry, const ExecutionBatchDispatch& dispatch) {
  for (const auto& sequence : dispatch.batch.sequences) {
    registry.insert(make_context(sequence));
  }
}

void test_dual_request_hydrate_commit_and_independence() {
  const auto dispatch = make_dispatch();
  HostRequestContextRegistry registry;
  add_contexts(registry, dispatch);
  RequestContextCoordinator coordinator(registry);

  auto transaction = coordinator.hydrate(dispatch);
  expect(transaction.active && transaction.sequence_ids.size() == 2,
         "dual-request hydrate did not create a complete transaction");
  expect(!registry.find(41)->snapshot().hydrated && !registry.find(42)->snapshot().hydrated,
         "hydrate published one request before commit");

  coordinator.commit(transaction);
  const auto first = registry.find(41)->snapshot();
  const auto second = registry.find(42)->snapshot();
  expect(!transaction.active && first.hydrated && second.hydrated,
         "dual-request commit did not publish both contexts");
  expect(first.request_id == "request-a" && second.request_id == "request-b",
         "dual-request commit mixed request identities");
  expect(first.sequence_id != second.sequence_id && first.kv_identity != second.kv_identity,
         "dual-request commit shared context identity");
  expect(first.continuation.workspace_identity == dispatch.continuations[0].workspace_identity &&
             second.continuation.workspace_identity == dispatch.continuations[1].workspace_identity,
         "dispatch workspace identity was not hydrated independently");
  expect(first.debug_json() == first.debug_json(), "context debug JSON is not deterministic");

  // A committed context must release its completed transaction image before
  // accepting the next dispatch. This protects the reusable per-request path
  // from regressing into a permanently committed adapter state.
  auto next_transaction = coordinator.hydrate(dispatch);
  coordinator.commit(next_transaction);
  expect(registry.find(41)->snapshot().context_revision == 2 &&
             registry.find(42)->snapshot().context_revision == 2,
         "committed request context could not be reused for the next dispatch");
}

void test_rollback_keeps_both_contexts_unchanged() {
  const auto dispatch = make_dispatch();
  HostRequestContextRegistry registry;
  add_contexts(registry, dispatch);
  const auto before_first = registry.find(41)->snapshot();
  const auto before_second = registry.find(42)->snapshot();
  RequestContextCoordinator coordinator(registry);
  auto transaction = coordinator.hydrate(dispatch);
  coordinator.rollback(transaction);
  expect(registry.find(41)->snapshot().debug_json() == before_first.debug_json() &&
             registry.find(42)->snapshot().debug_json() == before_second.debug_json(),
         "request context rollback changed a committed snapshot");
  expect_invalid([&] { coordinator.rollback(transaction); },
                 "duplicate request context rollback was accepted");
}

void test_missing_and_stale_contexts_are_rejected() {
  const auto dispatch = make_dispatch();
  HostRequestContextRegistry missing;
  missing.insert(make_context(dispatch.batch.sequences.front()));
  RequestContextCoordinator missing_coordinator(missing);
  expect_invalid([&] { (void)missing_coordinator.hydrate(dispatch); },
                 "missing request context was accepted");

  HostRequestContextRegistry behind;
  behind.insert(make_context(make_sequence("request-a", 41, 3)));
  behind.insert(make_context(dispatch.batch.sequences[1]));
  RequestContextCoordinator behind_coordinator(behind);
  expect_invalid([&] { (void)behind_coordinator.hydrate(dispatch); },
                 "stale-behind request context was accepted");

  HostRequestContextRegistry ahead;
  ahead.insert(make_context(make_sequence("request-a", 41, 5)));
  ahead.insert(make_context(dispatch.batch.sequences[1]));
  RequestContextCoordinator ahead_coordinator(ahead);
  expect_invalid([&] { (void)ahead_coordinator.hydrate(dispatch); },
                 "stale-ahead request context was accepted");
}

void test_identity_and_duplicate_contexts_are_rejected() {
  const auto dispatch = make_dispatch();
  HostRequestContextRegistry wrong_identity;
  wrong_identity.insert(make_context(dispatch.batch.sequences.front(), 999));
  wrong_identity.insert(make_context(dispatch.batch.sequences[1]));
  RequestContextCoordinator wrong_identity_coordinator(wrong_identity);
  expect_invalid([&] { (void)wrong_identity_coordinator.hydrate(dispatch); },
                 "mismatched graph identity was accepted");

  auto wrong_dispatch = dispatch;
  wrong_dispatch.batch.sequences.front().request_id = "request-wrong";
  wrong_dispatch.continuations.front().request_id = "request-wrong";
  wrong_dispatch.validate();
  HostRequestContextRegistry mismatch;
  add_contexts(mismatch, dispatch);
  RequestContextCoordinator mismatch_coordinator(mismatch);
  expect_invalid([&] { (void)mismatch_coordinator.hydrate(wrong_dispatch); },
                 "request/sequence identity mismatch was accepted");

  auto duplicate_dispatch = dispatch;
  duplicate_dispatch.batch.sequences[1].sequence_id =
      duplicate_dispatch.batch.sequences[0].sequence_id;
  duplicate_dispatch.continuations[1].sequence_id = duplicate_dispatch.batch.sequences[0].sequence_id;
  duplicate_dispatch.kv_ownership[1].owner_sequence_id = duplicate_dispatch.batch.sequences[0].sequence_id;
  expect_invalid([&] { (void)duplicate_dispatch.validate(); },
                 "duplicate sequence context was accepted");
}

class TestAdapter final : public RequestContextAdapter {
 public:
  explicit TestAdapter(RequestContextSnapshot state, bool fail_commit = false)
      : state_(std::move(state)), fail_commit_(fail_commit) {}

  RequestContextSnapshot snapshot() const override { return state_; }

  void stage_hydrate(const RequestContextHydration& hydration) override {
    if (pending_) {
      throw std::invalid_argument("test context already staged");
    }
    if (hydration.next.sequence_id != state_.sequence_id ||
        hydration.expected_revision != state_.context_revision) {
      throw std::invalid_argument("test context hydration identity mismatch");
    }
    previous_ = state_;
    staged_ = hydration.next;
    pending_ = true;
  }

  void stage_execution_result(const ExecutionBatchDispatch& dispatch,
                              const ExecutionBatchResult& result) override {
    dispatch.validate();
    result.validate(dispatch);
    if (!pending_) {
      throw std::invalid_argument("test context has no staged state");
    }
  }

  void commit(std::uint64_t, std::uint64_t) override {
    if (!pending_) {
      throw std::invalid_argument("test context has no staged state");
    }
    if (fail_commit_) {
      throw std::runtime_error("injected request context commit failure");
    }
    state_ = staged_;
    ++state_.context_revision;
    committed_ = true;
  }

  void rollback(std::uint64_t, std::uint64_t) override {
    if (!pending_) {
      throw std::invalid_argument("test context has no pending state");
    }
    if (committed_) {
      state_ = previous_;
    }
    pending_ = false;
    committed_ = false;
  }

 private:
  RequestContextSnapshot state_;
  RequestContextSnapshot previous_;
  RequestContextSnapshot staged_;
  bool fail_commit_{};
  bool pending_{};
  bool committed_{};
};

class TestRegistry final : public RequestContextRegistry {
 public:
  TestAdapter& add(RequestContextSnapshot state, bool fail_commit = false) {
    auto adapter = std::make_unique<TestAdapter>(std::move(state), fail_commit);
    auto* result = adapter.get();
    contexts_.push_back(std::move(adapter));
    return *result;
  }

  std::size_t size() const noexcept override { return contexts_.size(); }
  RequestContextAdapter* find(std::uint64_t sequence_id) noexcept override {
    for (const auto& context : contexts_) {
      if (context->snapshot().sequence_id == sequence_id) {
        return context.get();
      }
    }
    return nullptr;
  }
  const RequestContextAdapter* find(std::uint64_t sequence_id) const noexcept override {
    for (const auto& context : contexts_) {
      if (context->snapshot().sequence_id == sequence_id) {
        return context.get();
      }
    }
    return nullptr;
  }
  RequestContextAdapter* at(std::size_t index) noexcept override {
    return index < contexts_.size() ? contexts_[index].get() : nullptr;
  }
  const RequestContextAdapter* at(std::size_t index) const noexcept override {
    return index < contexts_.size() ? contexts_[index].get() : nullptr;
  }

 private:
  std::vector<std::unique_ptr<TestAdapter>> contexts_;
};

void test_commit_failure_rolls_back_all_contexts() {
  const auto dispatch = make_dispatch();
  TestRegistry registry;
  registry.add(make_context(dispatch.batch.sequences[0]));
  registry.add(make_context(dispatch.batch.sequences[1]), true);
  RequestContextCoordinator coordinator(registry);
  auto transaction = coordinator.hydrate(dispatch);
  expect_throw([&] { coordinator.commit(transaction); },
               "injected context commit failure was not propagated");
  expect(!registry.find(41)->snapshot().hydrated && !registry.find(42)->snapshot().hydrated,
         "context commit failure left a partially committed request");
}

}  // namespace

int main() {
  try {
    test_dual_request_hydrate_commit_and_independence();
    test_rollback_keeps_both_contexts_unchanged();
    test_missing_and_stale_contexts_are_rejected();
    test_identity_and_duplicate_contexts_are_rejected();
    test_commit_failure_rolls_back_all_contexts();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Request context coordinator test failed: " << error.what() << '\n';
    return 1;
  }
}
