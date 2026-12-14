#pragma once

#include <stdexcept>

#include "nexa/runtime/execution_dispatch.hpp"
#include "nexa/runtime/kv_block_allocator.hpp"

namespace nexa::runtime {

// A backend raises this when physical KV state cannot be proven safe for
// logical block reuse. The coordinator retains the host lease for recovery.
class ExecutionBatchKvStorageIndeterminate : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Optional device-side KV storage owned by an executor/backend. The host
// allocator remains the source of truth for logical ownership; this interface
// mirrors the same lease without exposing CUDA/HIP types to the core runtime.
class ExecutionBatchKvStorage {
 public:
  virtual ~ExecutionBatchKvStorage() = default;

  // A normal exception must leave pages safe for reuse. If cleanup fails,
  // throw ExecutionBatchKvStorageIndeterminate instead.
  virtual void prepare_for_execution(const ExecutionBatchDispatch& dispatch,
                                     const KvDispatchLease& lease) = 0;

  // The allocator has been committed when this is called.  Coordinators must
  // call physical rollback before logical allocator rollback so the backend
  // can still validate and scrub the prepared lease.
  virtual void commit(const KvDispatchLease& lease) = 0;

  // The allocator lease is still prepared when this is called.
  virtual void rollback(const KvDispatchLease& lease) = 0;
};

}  // namespace nexa::runtime
