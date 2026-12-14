#include "cubulate/runtime/cuda_session_request_checkpoint.hpp"

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <string>

namespace cubulate::runtime {
namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::invalid_argument(std::string("invalid CUDA request checkpoint: ") + message);
  }
}

template <typename Snapshot, typename Buffer>
void capture_if_present(Snapshot& snapshot, const std::unique_ptr<Buffer>& buffer) {
  if (buffer != nullptr) {
    snapshot.capture(*buffer);
  }
}

template <typename Snapshot, typename Buffer>
void restore_if_present(const Snapshot& snapshot, const std::unique_ptr<Buffer>& buffer) {
  if (snapshot.empty()) {
    require(buffer == nullptr, "checkpoint is missing a request buffer");
    return;
  }
  require(buffer != nullptr, "request buffer is missing for a captured checkpoint");
  snapshot.restore(*buffer);
}

template <typename Snapshot, typename Buffer>
void validate_buffer_destination(const Snapshot& snapshot,
                                 const std::unique_ptr<Buffer>& buffer) {
  if (snapshot.empty()) {
    require(buffer == nullptr, "checkpoint is missing a request buffer");
    return;
  }
  require(buffer != nullptr, "request buffer is missing for a captured checkpoint");
  require(snapshot.size_bytes() == buffer->size_bytes() &&
              snapshot.device_index() == buffer->device_index(),
          "checkpoint buffer geometry/device does not match destination");
}

}  // namespace

void CudaSessionRequestCheckpoint::capture(const CudaSessionRequestContext& context) {
  require(context.continuation_state.has_value(), "request continuation is not bound");
  capture(context, *context.continuation_state);
}

void CudaSessionRequestCheckpoint::capture(const CudaSessionRequestContext& context,
                                           const CudaSessionRequestState& state) {
  require(!context.request_id.empty() && context.sequence_id != 0,
          "request context identity is incomplete");
  require(context.native_kv_identity != 0, "request KV identity is not bound");
  state.validate();
  require(state.continuation.request_id == context.request_id &&
              state.continuation.sequence_id == context.sequence_id &&
              state.native_kv_identity == context.native_kv_identity,
          "request state does not own the checkpoint context");

  captured_ = false;
  request_id_ = context.request_id;
  sequence_id_ = context.sequence_id;
  native_kv_identity_ = context.native_kv_identity;
  native_recurrent_identity_ = state.native_recurrent_identity;
  continuation_ = state.snapshot();
  kv_layers_.clear();
  hybrid_layers_.clear();

  kv_layers_.reserve(context.kv_cache.layers.size());
  for (std::size_t index = 0; index < context.kv_cache.layers.size(); ++index) {
    const auto& layer = context.kv_cache.layers[index];
    KvLayerCheckpoint checkpoint;
    checkpoint.layer_index = index;
    capture_if_present(checkpoint.key, layer.key_buffer);
    capture_if_present(checkpoint.value, layer.value_buffer);
    capture_if_present(checkpoint.key_scale, layer.key_scale_buffer);
    capture_if_present(checkpoint.value_scale, layer.value_scale_buffer);
    kv_layers_.push_back(std::move(checkpoint));
  }
  hybrid_layers_.reserve(context.qwen35_hybrid_layers.size());
  for (const auto& [layer_index, state] : context.qwen35_hybrid_layers) {
    HybridLayerCheckpoint checkpoint;
    checkpoint.layer_index = layer_index;
    capture_if_present(checkpoint.conv_state, state.conv_state_buffer);
    capture_if_present(checkpoint.ssm_state, state.ssm_state_buffer);
    hybrid_layers_.push_back(std::move(checkpoint));
  }
  captured_ = true;
}

void CudaSessionRequestCheckpoint::restore(CudaSessionRequestContext& context) const {
  require(context.continuation_state.has_value(), "destination continuation is not bound");
  restore(context, *context.continuation_state);
}

void CudaSessionRequestCheckpoint::restore(CudaSessionRequestContext& context,
                                           CudaSessionRequestState& state) const {
  require(captured_, "cannot restore an empty request checkpoint");
  validate_destination(context, state);
  require(kv_layers_.size() == context.kv_cache.layers.size(),
          "checkpoint KV layer count does not match destination");
  for (const auto& checkpoint : kv_layers_) {
    require(checkpoint.layer_index < context.kv_cache.layers.size(),
            "checkpoint KV layer index is outside destination");
    auto& layer = context.kv_cache.layers[checkpoint.layer_index];
    restore_if_present(checkpoint.key, layer.key_buffer);
    restore_if_present(checkpoint.value, layer.value_buffer);
    restore_if_present(checkpoint.key_scale, layer.key_scale_buffer);
    restore_if_present(checkpoint.value_scale, layer.value_scale_buffer);
  }
  for (const auto& checkpoint : hybrid_layers_) {
    const auto found = context.qwen35_hybrid_layers.find(checkpoint.layer_index);
    require(found != context.qwen35_hybrid_layers.end(),
            "checkpoint hybrid layer is missing from destination");
    restore_if_present(checkpoint.conv_state, found->second.conv_state_buffer);
    restore_if_present(checkpoint.ssm_state, found->second.ssm_state_buffer);
  }
  context.invalidate_graph_captures();
  for (auto layer = context.qwen35_hybrid_layers.begin();
       layer != context.qwen35_hybrid_layers.end();) {
    const bool existed_at_capture = std::any_of(
        hybrid_layers_.begin(), hybrid_layers_.end(),
        [&](const HybridLayerCheckpoint& captured) {
          return captured.layer_index == layer->first;
        });
    layer = existed_at_capture ? std::next(layer)
                               : context.qwen35_hybrid_layers.erase(layer);
  }
  state.commit(continuation_);
}

void CudaSessionRequestCheckpoint::validate_destination(
    const CudaSessionRequestContext& context) const {
  require(context.continuation_state.has_value(), "destination continuation is not bound");
  validate_destination(context, *context.continuation_state);
}

void CudaSessionRequestCheckpoint::validate_destination(
    const CudaSessionRequestContext& context, const CudaSessionRequestState& state) const {
  require(captured_, "cannot validate an empty request checkpoint");
  require(context.request_id == request_id_ && context.sequence_id == sequence_id_,
          "checkpoint request identity does not match destination");
  require(context.native_kv_identity == native_kv_identity_,
          "checkpoint KV identity does not match destination");
  require(state.native_recurrent_identity == native_recurrent_identity_,
          "checkpoint recurrent identity does not match destination");
  require(state.native_kv_identity == native_kv_identity_ &&
              state.continuation.request_id == request_id_ &&
              state.continuation.sequence_id == sequence_id_,
          "checkpoint continuation owner does not match destination");
  require(kv_layers_.size() == context.kv_cache.layers.size(),
          "checkpoint KV layer count does not match destination");
  for (const auto& checkpoint : kv_layers_) {
    require(checkpoint.layer_index < context.kv_cache.layers.size(),
            "checkpoint KV layer index is outside destination");
    const auto& layer = context.kv_cache.layers[checkpoint.layer_index];
    validate_buffer_destination(checkpoint.key, layer.key_buffer);
    validate_buffer_destination(checkpoint.value, layer.value_buffer);
    validate_buffer_destination(checkpoint.key_scale, layer.key_scale_buffer);
    validate_buffer_destination(checkpoint.value_scale, layer.value_scale_buffer);
  }
  for (const auto& checkpoint : hybrid_layers_) {
    const auto found = context.qwen35_hybrid_layers.find(checkpoint.layer_index);
    require(found != context.qwen35_hybrid_layers.end(),
            "checkpoint hybrid layer is missing from destination");
    validate_buffer_destination(checkpoint.conv_state, found->second.conv_state_buffer);
    validate_buffer_destination(checkpoint.ssm_state, found->second.ssm_state_buffer);
  }
}

std::size_t CudaSessionRequestCheckpoint::mutable_buffer_count() const noexcept {
  std::size_t count = 0;
  for (const auto& layer : kv_layers_) {
    count += !layer.key.empty();
    count += !layer.value.empty();
    count += !layer.key_scale.empty();
    count += !layer.value_scale.empty();
  }
  for (const auto& layer : hybrid_layers_) {
    count += !layer.conv_state.empty();
    count += !layer.ssm_state.empty();
  }
  return count;
}

}  // namespace cubulate::runtime
