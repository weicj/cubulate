#include "cubulate/runtime/cuda_batch_executor.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace cubulate::runtime {
namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::invalid_argument(std::string("invalid CUDA batch executor: ") + message);
  }
}

}  // namespace

void CudaNativeBatchLauncher::validate_dispatch(
    const ExecutionBatchDispatch& dispatch) const {
  const auto expected = expected_plan_identity();
  if (!expected.has_value()) {
    return;
  }

  expected->validate();
  if (!expected->bound()) {
    throw std::invalid_argument(
        "CUDA native batch launcher expected plan identity is unbound");
  }
  if (!dispatch.plan_identity.bound()) {
    throw std::invalid_argument(
        "CUDA native batch dispatch is missing compiled plan identity");
  }

  dispatch.plan_identity.validate();
  if (dispatch.plan_identity.debug_json() != expected->debug_json()) {
    throw std::invalid_argument(
        "CUDA native batch dispatch plan identity does not match launcher artifact");
  }
}

ArtifactValidatedCudaBatchLauncher::ArtifactValidatedCudaBatchLauncher(
    CudaNativeBatchLauncher& delegate, ExecutionArtifact artifact)
    : delegate_(&delegate), artifact_(std::move(artifact)) {
  require(delegate_ != nullptr, "artifact launcher delegate must not be null");
  artifact_.validate();
}

void ArtifactValidatedCudaBatchLauncher::validate_dispatch(
    const ExecutionBatchDispatch& dispatch) const {
  artifact_.validate_dispatch(dispatch);
  delegate_->validate_dispatch(dispatch);
}

std::vector<CudaSessionRequestNativeBinding> ArtifactValidatedCudaBatchLauncher::bind(
    const ExecutionBatchDispatch& dispatch) {
  validate_dispatch(dispatch);
  return delegate_->bind(dispatch);
}

ExecutionBatchResult ArtifactValidatedCudaBatchLauncher::execute(
    const ExecutionBatchDispatch& dispatch, const KvDispatchLease& lease) {
  return delegate_->execute(dispatch, lease);
}

void ArtifactValidatedCudaBatchLauncher::rollback(const ExecutionBatchDispatch& dispatch,
                                                  const KvDispatchLease& lease) {
  delegate_->rollback(dispatch, lease);
}

void ArtifactValidatedCudaBatchLauncher::commit(const ExecutionBatchDispatch& dispatch,
                                                const ExecutionBatchResult& result,
                                                const KvDispatchLease& lease) {
  delegate_->commit(dispatch, result, lease);
}

}  // namespace cubulate::runtime
