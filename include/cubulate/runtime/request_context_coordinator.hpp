#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "cubulate/runtime/execution_dispatch.hpp"
#include "cubulate/runtime/execution_result.hpp"

namespace cubulate::runtime {

// A backend-neutral snapshot of one request-owned execution context. Native
// pointers, streams and allocators stay behind RequestContextAdapter.
struct RequestContextSnapshot {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::string request_id;
  std::uint64_t sequence_id{};
  ExecutionContinuationState continuation;
  // This identity is intentionally opaque. A CUDA adapter may use a native
  // KV allocation identity while a host adapter may use a logical KV arena
  // identity.
  std::uint64_t kv_identity{};
  std::uint64_t context_revision{};
  bool hydrated{};

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
};

// A staged context update. The coordinator fills this from one dispatch and
// the adapter may merge in identities already owned by a native context.
struct RequestContextHydration {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::uint64_t dispatch_id{};
  std::uint64_t dispatch_hash{};
  std::uint64_t expected_revision{};
  RequestContextSnapshot next;

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
};

// Per-context adapter SPI. The implementation owns exactly one request
// context and must retain enough pre-transaction state for rollback after a
// successful stage/commit. It must not execute model work.
class RequestContextAdapter {
 public:
  virtual ~RequestContextAdapter() = default;

  [[nodiscard]] virtual RequestContextSnapshot snapshot() const = 0;
  virtual void stage_hydrate(const RequestContextHydration& hydration) = 0;
  // Applies the committed executor receipt to the staged snapshot before it
  // is published. This keeps the request frontier aligned with scheduler
  // token progress instead of committing the pre-execution snapshot.
  virtual void stage_execution_result(const ExecutionBatchDispatch& dispatch,
                                      const ExecutionBatchResult& result) = 0;
  virtual void commit(std::uint64_t dispatch_id, std::uint64_t dispatch_hash) = 0;
  virtual void rollback(std::uint64_t dispatch_id, std::uint64_t dispatch_hash) = 0;
};

// Host-only registry SPI. The index traversal is part of the contract so a
// coordinator can fail closed even if a custom registry contains duplicate
// request identities.
class RequestContextRegistry {
 public:
  virtual ~RequestContextRegistry() = default;

  [[nodiscard]] virtual std::size_t size() const noexcept = 0;
  [[nodiscard]] virtual RequestContextAdapter* find(
      std::uint64_t sequence_id) noexcept = 0;
  [[nodiscard]] virtual const RequestContextAdapter* find(
      std::uint64_t sequence_id) const noexcept = 0;
  [[nodiscard]] virtual RequestContextAdapter* at(std::size_t index) noexcept = 0;
  [[nodiscard]] virtual const RequestContextAdapter* at(
      std::size_t index) const noexcept = 0;
};

// A small host implementation used by contract tests, CPU execution and
// backend bring-up. Production CUDA/HIP adapters can implement the same SPI
// around their native request context without depending on this class.
class HostRequestContextAdapter final : public RequestContextAdapter {
 public:
  explicit HostRequestContextAdapter(RequestContextSnapshot initial);

  [[nodiscard]] RequestContextSnapshot snapshot() const override;
  void stage_hydrate(const RequestContextHydration& hydration) override;
  void stage_execution_result(const ExecutionBatchDispatch& dispatch,
                              const ExecutionBatchResult& result) override;
  void commit(std::uint64_t dispatch_id, std::uint64_t dispatch_hash) override;
  void rollback(std::uint64_t dispatch_id, std::uint64_t dispatch_hash) override;

 private:
  enum class TransactionState : std::uint8_t {
    kIdle = 0,
    kStaged = 1,
    kCommitted = 2,
  };

  struct Pending {
    std::uint64_t dispatch_id{};
    std::uint64_t dispatch_hash{};
    RequestContextSnapshot previous;
    RequestContextSnapshot next;
  };

  RequestContextSnapshot state_;
  Pending pending_;
  TransactionState transaction_state_{TransactionState::kIdle};
};

class HostRequestContextRegistry final : public RequestContextRegistry {
 public:
  HostRequestContextRegistry() = default;
  HostRequestContextRegistry(HostRequestContextRegistry&&) noexcept = default;
  HostRequestContextRegistry& operator=(HostRequestContextRegistry&&) noexcept = default;
  HostRequestContextRegistry(const HostRequestContextRegistry&) = delete;
  HostRequestContextRegistry& operator=(const HostRequestContextRegistry&) = delete;

  HostRequestContextAdapter& insert(RequestContextSnapshot snapshot);
  HostRequestContextAdapter& add(RequestContextSnapshot snapshot) {
    return insert(std::move(snapshot));
  }
  bool erase(std::uint64_t sequence_id) noexcept;
  void clear() noexcept;

  [[nodiscard]] std::size_t size() const noexcept override { return contexts_.size(); }
  [[nodiscard]] RequestContextAdapter* find(
      std::uint64_t sequence_id) noexcept override;
  [[nodiscard]] const RequestContextAdapter* find(
      std::uint64_t sequence_id) const noexcept override;
  [[nodiscard]] RequestContextAdapter* at(std::size_t index) noexcept override;
  [[nodiscard]] const RequestContextAdapter* at(
      std::size_t index) const noexcept override;

 private:
  std::map<std::uint64_t, std::unique_ptr<HostRequestContextAdapter>> contexts_;
};

struct RequestContextTransaction {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::uint64_t dispatch_id{};
  std::uint64_t dispatch_hash{};
  std::vector<std::uint64_t> sequence_ids;
  bool active{};

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
};

// Coordinates request-context identity/frontier checks independently from
// KV allocation, scheduler progress and native model execution.
class RequestContextCoordinator final {
 public:
  explicit RequestContextCoordinator(RequestContextRegistry& registry)
      : registry_(registry) {}

  RequestContextCoordinator(const RequestContextCoordinator&) = delete;
  RequestContextCoordinator& operator=(const RequestContextCoordinator&) = delete;
  ~RequestContextCoordinator();

  [[nodiscard]] RequestContextTransaction hydrate(const ExecutionBatchDispatch& dispatch);
  void commit(RequestContextTransaction& transaction);
  void commit(RequestContextTransaction& transaction,
              const ExecutionBatchDispatch& dispatch,
              const ExecutionBatchResult& result);
  void rollback(RequestContextTransaction& transaction);

 private:
  struct PendingTransaction {
    RequestContextTransaction transaction;
    std::vector<RequestContextAdapter*> adapters;
  };

  RequestContextRegistry& registry_;
  std::unique_ptr<PendingTransaction> pending_;
};

[[nodiscard]] std::string to_debug_json(const RequestContextSnapshot& value);
[[nodiscard]] std::string to_debug_json(const RequestContextHydration& value);
[[nodiscard]] std::string to_debug_json(const RequestContextTransaction& value);

}  // namespace cubulate::runtime
