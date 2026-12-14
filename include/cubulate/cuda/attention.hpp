#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "cubulate/cuda/buffer.hpp"

namespace cubulate::cuda {

struct CudaAttentionScoresF32Result {
  int device_index{};
  std::uint64_t head_size{};
  std::uint64_t q_head_count{};
  std::uint64_t kv_head_count{};
  std::size_t score_count{};
  float scale{};
  std::size_t query_bytes{};
  std::size_t key_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
  std::unique_ptr<DeviceBuffer> output;
};

struct CudaAttentionScoresF32IntoResult {
  int device_index{};
  std::uint64_t head_size{};
  std::uint64_t q_head_count{};
  std::uint64_t kv_head_count{};
  std::size_t score_count{};
  float scale{};
  std::size_t query_bytes{};
  std::size_t key_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
};

struct CudaAttentionValuesF32Result {
  int device_index{};
  std::uint64_t head_size{};
  std::uint64_t q_head_count{};
  std::uint64_t kv_head_count{};
  std::uint64_t context_length{};
  std::uint64_t value_cache_bytes_per_element{sizeof(float)};
  std::size_t output_count{};
  std::size_t weights_bytes{};
  std::size_t value_bytes{};
  std::size_t value_scale_bytes{};
  std::size_t output_bytes{};
  bool int8_value_cache_path{};
  double kernel_elapsed_ms{};
  std::unique_ptr<DeviceBuffer> output;
};

struct CudaAttentionValuesF32IntoResult {
  int device_index{};
  std::uint64_t head_size{};
  std::uint64_t q_head_count{};
  std::uint64_t kv_head_count{};
  std::uint64_t context_length{};
  std::uint64_t value_cache_bytes_per_element{sizeof(float)};
  std::size_t output_count{};
  std::size_t weights_bytes{};
  std::size_t value_bytes{};
  std::size_t value_scale_bytes{};
  std::size_t output_bytes{};
  bool int8_value_cache_path{};
  double kernel_elapsed_ms{};
};

// Consumes F32 attention scores and an INT8 V cache. The kernel retains F32
// softmax arithmetic but keeps the normalized weights in shared memory rather
// than materializing a global weight matrix before accumulating V.
struct CudaAttentionSoftmaxValuesInt8FusedIntoResult {
  int device_index{};
  std::uint64_t head_size{};
  std::uint64_t q_head_count{};
  std::uint64_t kv_head_count{};
  std::uint64_t context_length{};
  std::size_t score_bytes{};
  std::size_t value_bytes{};
  std::size_t value_scale_bytes{};
  std::size_t output_bytes{};
  bool fused_softmax_values_path{};
  double kernel_elapsed_ms{};
};

struct CudaAttentionKCacheScoresF32Result {
  int device_index{};
  std::uint64_t head_size{};
  std::uint64_t q_head_count{};
  std::uint64_t kv_head_count{};
  std::uint64_t context_length{};
  std::uint64_t key_cache_bytes_per_element{sizeof(float)};
  std::size_t score_count{};
  float scale{};
  std::size_t query_bytes{};
  std::size_t key_cache_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
  std::unique_ptr<DeviceBuffer> output;
};

struct CudaAttentionKCacheScoresF32IntoResult {
  int device_index{};
  std::uint64_t head_size{};
  std::uint64_t q_head_count{};
  std::uint64_t kv_head_count{};
  std::uint64_t context_length{};
  std::uint64_t key_cache_bytes_per_element{sizeof(float)};
  std::size_t score_count{};
  float scale{};
  std::size_t query_bytes{};
  std::size_t query_quant_bytes{};
  std::size_t query_scale_bytes{};
  std::size_t key_cache_bytes{};
  std::size_t key_scale_bytes{};
  std::size_t output_bytes{};
  bool int8_score_path{};
  bool int8_score_tiled_path{};
  std::uint64_t int8_score_tokens_per_block{};
  double query_quantization_elapsed_ms{};
  double kernel_elapsed_ms{};
};

struct CudaCausalAttentionF32BatchedIntoResult {
  int device_index{};
  std::uint64_t batch{};
  std::uint64_t head_size{};
  std::uint64_t q_head_count{};
  std::uint64_t kv_head_count{};
  std::size_t query_bytes{};
  std::size_t key_bytes{};
  std::size_t value_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
};

// Decode attention over a token-major paged INT8 KV arena. block_table stores
// zero-based physical page ids, while keys/values/scales are laid out as
// [physical_page, page_token, kv_head, head_dim]. The query is one token with
// shape [q_head_count, head_size].
struct CudaPagedAttentionF32IntoResult {
  int device_index{};
  std::uint64_t head_size{};
  std::uint64_t q_head_count{};
  std::uint64_t kv_head_count{};
  std::uint64_t context_length{};
  std::uint64_t page_size{};
  std::uint64_t block_table_length{};
  std::size_t query_bytes{};
  std::size_t key_page_bytes{};
  std::size_t value_page_bytes{};
  std::size_t key_scale_page_bytes{};
  std::size_t value_scale_page_bytes{};
  std::size_t score_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
};

struct CudaQuantizeF32ToInt8PerHeadIntoResult {
  int device_index{};
  std::uint64_t head_count{};
  std::uint64_t head_size{};
  std::size_t input_bytes{};
  std::size_t output_bytes{};
  std::size_t scale_bytes{};
  std::size_t output_offset_bytes{};
  std::size_t scale_offset_elements{};
  double kernel_elapsed_ms{};
};

struct CudaConvertF32ToF16IntoResult {
  int device_index{};
  std::uint64_t element_count{};
  std::size_t input_bytes{};
  std::size_t output_bytes{};
  std::size_t output_offset_bytes{};
  double kernel_elapsed_ms{};
};

struct CudaF16KvCacheWriteDeviceIndexIntoResult {
  int device_index{};
  std::uint64_t element_count{};
  std::uint64_t context_capacity{};
  double kernel_elapsed_ms{};
};

struct CudaInt8KvCacheWriteDeviceIndexIntoResult {
  int device_index{};
  std::uint64_t head_count{};
  std::uint64_t head_size{};
  std::uint64_t context_capacity{};
  double kernel_elapsed_ms{};
};

CudaAttentionScoresF32Result attention_scores_f32_device(const DeviceBuffer& query,
                                                         const DeviceBuffer& key,
                                                         std::uint64_t head_size,
                                                         std::uint64_t q_head_count,
                                                         std::uint64_t kv_head_count, float scale);

CudaAttentionScoresF32IntoResult attention_scores_f32_device_into(
    const DeviceBuffer& query, const DeviceBuffer& key, DeviceBuffer& output,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count, float scale);

CudaAttentionValuesF32Result attention_values_f32_device(
    const DeviceBuffer& weights, const DeviceBuffer& value_cache, std::uint64_t head_size,
    std::uint64_t q_head_count, std::uint64_t kv_head_count, std::uint64_t context_length,
    std::uint64_t value_cache_bytes_per_element = sizeof(float));

CudaAttentionValuesF32Result attention_values_int8_device(
    const DeviceBuffer& weights, const DeviceBuffer& value_cache, const DeviceBuffer& value_scales,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_length);

CudaAttentionValuesF32IntoResult attention_values_f32_device_into(
    const DeviceBuffer& weights, const DeviceBuffer& value_cache, DeviceBuffer& output,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_length, std::uint64_t value_cache_bytes_per_element = sizeof(float));

// Fused causal attention for a fresh prompt. Q/K/V are token-major:
// [batch, heads, head_size]. Each query token attends to keys/values in
// [0, query_token], preserving the scalar prefill semantics while avoiding a
// launch per token.
CudaCausalAttentionF32BatchedIntoResult attention_causal_f32_batched_device_into(
    const DeviceBuffer& query, const DeviceBuffer& key, const DeviceBuffer& value,
    DeviceBuffer& output, std::uint64_t batch, std::uint64_t head_size,
    std::uint64_t q_head_count, std::uint64_t kv_head_count, float scale);

// FP16-KV variant matching the scalar session path: K/V are read after the
// same F32-to-FP16 conversion used by the persistent KV cache.
CudaCausalAttentionF32BatchedIntoResult attention_causal_f32_f16kv_batched_device_into(
    const DeviceBuffer& query, const DeviceBuffer& key_cache, const DeviceBuffer& value_cache,
    DeviceBuffer& output, std::uint64_t batch, std::uint64_t head_size,
    std::uint64_t q_head_count, std::uint64_t kv_head_count, std::uint64_t context_capacity,
    float scale);

// Causal attention for a continuation batch. Existing FP16 KV rows occupy
// [0, prefix_length); current key/value rows are written at
// [prefix_length, prefix_length + batch). Each query row sees the prefix and
// its own causal prefix within the continuation batch.
CudaCausalAttentionF32BatchedIntoResult
attention_causal_f32_f16kv_continuation_batched_device_into(
    const DeviceBuffer& query, const DeviceBuffer& key, const DeviceBuffer& value,
    const DeviceBuffer& key_cache, const DeviceBuffer& value_cache, DeviceBuffer& output,
    std::uint64_t batch, std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, std::uint64_t prefix_length,
    std::uint64_t context_capacity, float scale);

CudaCausalAttentionF32BatchedIntoResult attention_causal_f32_int8kv_batched_device_into(
    const DeviceBuffer& query, const DeviceBuffer& key_cache, const DeviceBuffer& value_cache,
    const DeviceBuffer& key_scales, const DeviceBuffer& value_scales, DeviceBuffer& output,
    std::uint64_t batch, std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, std::uint64_t context_capacity, float scale,
    const DeviceBuffer* query_quant = nullptr, const DeviceBuffer* query_scales = nullptr,
    bool use_flash_mma = false, std::uint64_t key_scale_group_size = 0);

CudaPagedAttentionF32IntoResult attention_causal_f32_int8kv_paged_device_into(
    const DeviceBuffer& query, const DeviceBuffer& key_pages,
    const DeviceBuffer& value_pages, const DeviceBuffer& key_scale_pages,
    const DeviceBuffer& value_scale_pages, const DeviceBuffer& block_table,
    DeviceBuffer& scores, DeviceBuffer& output, std::uint64_t page_size,
    std::uint64_t block_table_length, std::uint64_t context_length,
    std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, float scale,
    std::uint64_t key_scale_group_size = 0);

// INT8 Tensor-Core/MMA score path for Qwen3.5 GQA4. Scratch buffers are
// caller-owned and reused across layers; scores are materialized for one
// Q-head at a time, keeping the peak workspace bounded.
CudaCausalAttentionF32BatchedIntoResult attention_causal_f32_int8kv_mma_batched_device_into(
    const DeviceBuffer& query_quant, const DeviceBuffer& query_scales,
    const DeviceBuffer& key_cache, const DeviceBuffer& value_cache,
    const DeviceBuffer& key_scales, const DeviceBuffer& value_scales, DeviceBuffer& output,
    DeviceBuffer& query_gather, DeviceBuffer& query_scale_gather, DeviceBuffer& key_gather,
    DeviceBuffer& key_scale_gather, DeviceBuffer& score_workspace,
    DeviceBuffer& accumulator_workspace, std::uint64_t batch, std::uint64_t head_size,
    std::uint64_t q_head_count, std::uint64_t kv_head_count, std::uint64_t context_capacity,
    float scale);

CudaAttentionValuesF32IntoResult attention_values_int8_device_into(
    const DeviceBuffer& weights, const DeviceBuffer& value_cache, const DeviceBuffer& value_scales,
    DeviceBuffer& output, std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, std::uint64_t context_length);

// This bounded shared-memory path is deliberately optional. Callers must use
// the existing score -> softmax -> values sequence when it returns false.
[[nodiscard]] bool attention_int8_softmax_values_fused_supported(
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_length) noexcept;

CudaAttentionSoftmaxValuesInt8FusedIntoResult attention_softmax_values_int8_fused_device_into(
    const DeviceBuffer& scores, const DeviceBuffer& value_cache, const DeviceBuffer& value_scales,
    DeviceBuffer& output, std::uint64_t head_size, std::uint64_t q_head_count,
    std::uint64_t kv_head_count, std::uint64_t context_length);

CudaAttentionKCacheScoresF32Result attention_kcache_scores_f32_device(
    const DeviceBuffer& query, const DeviceBuffer& key_cache, std::uint64_t head_size,
    std::uint64_t q_head_count, std::uint64_t kv_head_count, std::uint64_t context_length,
    float scale, std::uint64_t key_cache_bytes_per_element = sizeof(float));

CudaAttentionKCacheScoresF32IntoResult attention_kcache_scores_f32_device_into(
    const DeviceBuffer& query, const DeviceBuffer& key_cache, DeviceBuffer& output,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_length, float scale,
    std::uint64_t key_cache_bytes_per_element = sizeof(float));

// Runs against a fixed F16 KV-cache capacity while reading the active token
// count from visible_context_length_device[0]. Scores past that count are -INF.
CudaAttentionKCacheScoresF32IntoResult
attention_kcache_scores_f16_visible_context_device_into(
    const DeviceBuffer& query, const DeviceBuffer& key_cache,
    const DeviceBuffer& visible_context_length_device, DeviceBuffer& output,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_capacity, float scale);

// Runs against a fixed F16 KV-cache capacity while reading the active token
// count from visible_context_length_device[0].
CudaAttentionValuesF32IntoResult attention_values_f16_visible_context_device_into(
    const DeviceBuffer& weights, const DeviceBuffer& value_cache,
    const DeviceBuffer& visible_context_length_device, DeviceBuffer& output,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_capacity);

// INT8 variants for a fixed score workspace capacity. They only touch active
// KV rows, while inactive score slots become -INF for fixed-width softmax.
CudaAttentionKCacheScoresF32IntoResult
attention_kcache_scores_int8_visible_context_device_into(
    const DeviceBuffer& query, const DeviceBuffer& key_cache, const DeviceBuffer& key_scales,
    DeviceBuffer& query_quant, DeviceBuffer& query_scales,
    const DeviceBuffer& visible_context_length_device, DeviceBuffer& output,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_capacity, float scale, std::uint64_t key_scale_group_size = 0);

CudaAttentionValuesF32IntoResult attention_values_int8_visible_context_device_into(
    const DeviceBuffer& weights, const DeviceBuffer& value_cache, const DeviceBuffer& value_scales,
    const DeviceBuffer& visible_context_length_device, DeviceBuffer& output,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_capacity);

// Converts K and V together to F16 and writes them at
// visible_context_length_device[0] - 1 in fixed-capacity caches.
CudaF16KvCacheWriteDeviceIndexIntoResult write_f32_to_f16_kv_cache_device_index_into(
    const DeviceBuffer& key, const DeviceBuffer& value,
    const DeviceBuffer& visible_context_length_device, DeviceBuffer& key_cache,
    DeviceBuffer& value_cache, std::uint64_t element_count, std::uint64_t context_capacity);

// Batched prompt K/V write into a token-major FP16 cache. start_token is the
// first cache row and the source tensors are token-major [batch, element_count].
CudaF16KvCacheWriteDeviceIndexIntoResult write_f32_to_f16_kv_cache_batched_device_into(
    const DeviceBuffer& key, const DeviceBuffer& value, DeviceBuffer& key_cache,
    DeviceBuffer& value_cache, std::uint64_t start_token, std::uint64_t batch,
    std::uint64_t element_count, std::uint64_t context_capacity);

CudaInt8KvCacheWriteDeviceIndexIntoResult write_f32_to_int8_kv_cache_batched_device_into(
    const DeviceBuffer& key, const DeviceBuffer& value, DeviceBuffer& key_cache,
    DeviceBuffer& value_cache, DeviceBuffer& key_scales, DeviceBuffer& value_scales,
    std::uint64_t start_token, std::uint64_t batch, std::uint64_t head_count,
    std::uint64_t head_size, std::uint64_t context_capacity,
    std::uint64_t key_scale_group_size = 0);

CudaInt8KvCacheWriteDeviceIndexIntoResult write_f32_to_int8_kv_cache_paged_device_into(
    const DeviceBuffer& key, const DeviceBuffer& value,
    const DeviceBuffer& block_table, DeviceBuffer& key_pages,
    DeviceBuffer& value_pages, DeviceBuffer& key_scale_pages,
    DeviceBuffer& value_scale_pages, std::uint64_t start_token,
    std::uint64_t batch, std::uint64_t page_size,
    std::uint64_t block_table_length, std::uint64_t head_count,
    std::uint64_t head_size, std::uint64_t key_scale_group_size = 0);

// Quantizes K and V independently per KV head and writes both at
// visible_context_length_device[0] - 1 in fixed-capacity INT8 caches.
CudaInt8KvCacheWriteDeviceIndexIntoResult write_f32_to_int8_kv_cache_device_index_into(
    const DeviceBuffer& key, const DeviceBuffer& value,
    const DeviceBuffer& visible_context_length_device, DeviceBuffer& key_cache,
    DeviceBuffer& value_cache, DeviceBuffer& key_scales, DeviceBuffer& value_scales,
    std::uint64_t head_count, std::uint64_t head_size, std::uint64_t context_capacity,
    std::uint64_t key_scale_group_size = 0);

CudaQuantizeF32ToInt8PerHeadIntoResult quantize_f32_to_int8_per_head_device_into(
    const DeviceBuffer& input, DeviceBuffer& output, DeviceBuffer& scales, std::uint64_t head_count,
    std::uint64_t head_size, std::size_t output_offset_bytes = 0,
    std::size_t scale_offset_elements = 0);

CudaAttentionKCacheScoresF32IntoResult attention_kcache_scores_int8_device_into(
    const DeviceBuffer& query, const DeviceBuffer& key_cache, const DeviceBuffer& key_scales,
    DeviceBuffer& query_quant, DeviceBuffer& query_scales, DeviceBuffer& output,
    std::uint64_t head_size, std::uint64_t q_head_count, std::uint64_t kv_head_count,
    std::uint64_t context_length, float scale, std::uint64_t key_scale_group_size = 0);

CudaConvertF32ToF16IntoResult convert_f32_to_f16_device_into(const DeviceBuffer& input,
                                                             DeviceBuffer& output,
                                                             std::uint64_t element_count,
                                                             std::size_t output_offset_bytes = 0);

}  // namespace cubulate::cuda
