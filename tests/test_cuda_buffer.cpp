#include <cstddef>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "cubulate/cuda/buffer.hpp"
#include "cubulate/cuda/device.hpp"
#include "cubulate/runtime/cuda_device_buffer_snapshot.hpp"
#include "cubulate/runtime/cuda_session_request_checkpoint.hpp"

namespace {

cubulate::runtime::CudaSessionRequestContext make_checkpoint_context(int device) {
  using namespace cubulate::runtime;
  CudaSessionRequestContext context;
  context.request_id = "snapshot-request";
  context.sequence_id = 7;
  context.shared_binding_hash = 11;
  context.native_context_identity = 12;
  context.native_kv_identity = 13;
  context.kv_cache.options.device_index = device;
  context.kv_cache.plan.plan_ready = true;
  context.kv_cache.plan.context_length = 2;
  context.kv_cache.plan.layer_count = 1;
  context.kv_cache.plan.bytes_per_element = 1;
  context.kv_cache.plan.int8_key_scale_group_size = 2;
  CudaKvCacheLayer layer;
  layer.plan.layer_index = 0;
  layer.plan.key_bytes = 16;
  layer.plan.value_bytes = 16;
  layer.plan.key_scale_bytes = 8;
  layer.plan.value_scale_bytes = 8;
  layer.key_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(16, device);
  layer.value_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(16, device);
  layer.key_scale_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(8, device);
  layer.value_scale_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(8, device);
  context.kv_cache.layers.push_back(std::move(layer));
  ExecutionContinuationState continuation;
  continuation.request_id = context.request_id;
  continuation.sequence_id = context.sequence_id;
  continuation.next_token_position = 1;
  continuation.kv_visible_length = 1;
  continuation.rollback_token_position = 1;
  continuation.rollback_kv_visible_length = 1;
  continuation.recurrent_state_identity = 99;
  continuation.recurrent_state_epoch = 1;
  continuation.initialized = true;
  continuation.rollback_supported = true;
  CudaSessionRequestState state;
  state.hydrate(std::move(continuation), context.native_kv_identity, 99, 0, 0, true);
  context.continuation_state = std::move(state);
  return context;
}

}  // namespace

int main() {
  try {
    constexpr std::size_t kElements = 4096;
    constexpr std::size_t kChunkElements = 257;
    std::vector<float> input(kElements);
    std::vector<float> output(kElements);
    for (std::size_t i = 0; i < kElements; ++i) {
      input[i] = static_cast<float>(i);
    }

    cubulate::cuda::DeviceBuffer buffer(kElements * sizeof(float));
    buffer.copy_from_host(input.data(), kElements * sizeof(float));
    buffer.copy_to_host(output.data(), kElements * sizeof(float));

    for (std::size_t i = 0; i < kElements; ++i) {
      if (input[i] != output[i]) {
        std::cerr << "CUDA DeviceBuffer roundtrip mismatch at " << i << "\n";
        return 1;
      }
    }

    cubulate::cuda::PinnedHostBuffer pinned(kElements * sizeof(float));
    auto* pinned_data = static_cast<float*>(pinned.data());
    for (std::size_t i = 0; i < kElements; ++i) {
      pinned_data[i] = static_cast<float>(kElements - i);
    }
    buffer.copy_from_host(pinned.data(), pinned.size_bytes());
    buffer.copy_to_host(output.data(), kElements * sizeof(float));
    for (std::size_t i = 0; i < kElements; ++i) {
      if (pinned_data[i] != output[i]) {
        std::cerr << "CUDA PinnedHostBuffer roundtrip mismatch at " << i << "\n";
        return 1;
      }
    }

    std::fill(output.begin(), output.end(), 0.0F);
    std::vector<float> expected(kElements, 0.0F);
    if (buffer.device_index() < 0) {
      std::cerr << "CUDA DeviceBuffer did not record a device index\n";
      return 1;
    }
    for (std::size_t start = 0; start < kElements; start += kChunkElements) {
      const auto chunk_elements = std::min(kChunkElements, kElements - start);
      for (std::size_t i = 0; i < chunk_elements; ++i) {
        pinned_data[i] = static_cast<float>(10000 + start + i);
      }
      const auto chunk_bytes = chunk_elements * sizeof(float);
      const auto destination_offset = start * sizeof(float);
      cubulate::cuda::HostToDeviceCopyOptions options;
      options.device_index = buffer.device_index();
      const auto result = cubulate::cuda::measure_host_to_device_copy_into(
          buffer, pinned.data(), chunk_bytes, destination_offset, options);
      if (result.bytes != chunk_bytes || result.destination_offset != destination_offset ||
          result.device_index != options.device_index) {
        std::cerr << "CUDA measure_host_to_device_copy_into metadata mismatch at chunk " << start
                  << "\n";
        return 1;
      }

      for (std::size_t i = 0; i < chunk_elements; ++i) {
        expected[start + i] = pinned_data[i];
      }
    }

    buffer.copy_to_host(output.data(), kElements * sizeof(float));
    for (std::size_t i = 0; i < kElements; ++i) {
      if (expected[i] != output[i]) {
        std::cerr << "CUDA DeviceBuffer offset upload mismatch at " << i << "\n";
        return 1;
      }
    }

    cubulate::cuda::DeviceBuffer snapshot(buffer.size_bytes(), buffer.device_index());
    snapshot.copy_from_device(buffer, buffer.size_bytes());
    buffer.fill_zero();
    buffer.copy_from_device_at_offset(snapshot, kChunkElements * sizeof(float),
                                      kChunkElements * sizeof(float), 0);
    std::fill(output.begin(), output.end(), 0.0F);
    buffer.copy_to_host(output.data(), kElements * sizeof(float));
    for (std::size_t i = 0; i < kChunkElements; ++i) {
      if (output[i] != expected[kChunkElements + i]) {
        std::cerr << "CUDA DeviceBuffer device snapshot restore mismatch at " << i << "\n";
        return 1;
      }
    }
    bool bounds_rejected = false;
    try {
      buffer.copy_from_device_at_offset(snapshot, 2, snapshot.size_bytes(), 0);
    } catch (const std::runtime_error&) {
      bounds_rejected = true;
    }
    if (!bounds_rejected) {
      std::cerr << "CUDA DeviceBuffer accepted an out-of-bounds device copy\n";
      return 1;
    }

    auto checkpoint_context = make_checkpoint_context(buffer.device_index());
    const std::vector<std::uint8_t> key_before(16, 17);
    const std::vector<std::uint8_t> value_before(16, 19);
    const std::vector<std::uint8_t> key_scale_before(8, 23);
    const std::vector<std::uint8_t> value_scale_before(8, 29);
    checkpoint_context.kv_cache.layers[0].key_buffer->copy_from_host(key_before.data(), 16);
    checkpoint_context.kv_cache.layers[0].value_buffer->copy_from_host(value_before.data(), 16);
    checkpoint_context.kv_cache.layers[0].key_scale_buffer->copy_from_host(
        key_scale_before.data(), 8);
    checkpoint_context.kv_cache.layers[0].value_scale_buffer->copy_from_host(
        value_scale_before.data(), 8);
    cubulate::runtime::Qwen35HybridLayerRuntimeState hybrid_state;
    hybrid_state.layer_index = 3;
    hybrid_state.conv_state_buffer =
        std::make_unique<cubulate::cuda::DeviceBuffer>(12, buffer.device_index());
    hybrid_state.ssm_state_buffer =
        std::make_unique<cubulate::cuda::DeviceBuffer>(24, buffer.device_index());
    const std::vector<std::uint8_t> conv_before(12, 31);
    const std::vector<std::uint8_t> ssm_before(24, 37);
    hybrid_state.conv_state_buffer->copy_from_host(conv_before.data(), conv_before.size());
    hybrid_state.ssm_state_buffer->copy_from_host(ssm_before.data(), ssm_before.size());
    checkpoint_context.qwen35_hybrid_layers.emplace(3, std::move(hybrid_state));
    cubulate::runtime::CudaSessionRequestCheckpoint request_checkpoint;
    request_checkpoint.capture(checkpoint_context);
    std::vector<std::uint8_t> changed(16, 41);
    checkpoint_context.kv_cache.layers[0].key_buffer->copy_from_host(changed.data(), 16);
    checkpoint_context.qwen35_hybrid_layers.at(3).conv_state_buffer->fill_zero();
    checkpoint_context.qwen35_hybrid_layers.at(3).ssm_state_buffer->fill_zero();
    request_checkpoint.restore(checkpoint_context);
    std::vector<std::uint8_t> restored(16, 0);
    checkpoint_context.kv_cache.layers[0].key_buffer->copy_to_host(restored.data(), 16);
    std::vector<std::uint8_t> conv_restored(conv_before.size(), 0);
    std::vector<std::uint8_t> ssm_restored(ssm_before.size(), 0);
    checkpoint_context.qwen35_hybrid_layers.at(3).conv_state_buffer->copy_to_host(
        conv_restored.data(), conv_restored.size());
    checkpoint_context.qwen35_hybrid_layers.at(3).ssm_state_buffer->copy_to_host(
        ssm_restored.data(), ssm_restored.size());
    if (restored != key_before || conv_restored != conv_before || ssm_restored != ssm_before ||
        request_checkpoint.mutable_buffer_count() != 6) {
      std::cerr << "CUDA request checkpoint KV/recurrent restore mismatch\n";
      return 1;
    }

    cubulate::runtime::CudaDeviceBufferSnapshot owned_snapshot(buffer, buffer.device_index());
    buffer.fill_zero();
    owned_snapshot.restore(buffer);
    buffer.copy_to_host(output.data(), kElements * sizeof(float));
    for (std::size_t i = 0; i < kElements; ++i) {
      const auto expected_value = i < kChunkElements ? expected[kChunkElements + i] : 0.0F;
      if (output[i] != expected_value) {
        std::cerr << "CUDA owned snapshot restore mismatch at " << i << "\n";
        return 1;
      }
    }

    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA DeviceBuffer test failed: " << error.what() << "\n";
    return 1;
  }
}
