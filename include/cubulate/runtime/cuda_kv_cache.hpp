#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "cubulate/cuda/buffer.hpp"
#include "cubulate/runtime/kv_cache_plan.hpp"

namespace cubulate::runtime {

struct CudaKvCacheOptions {
  std::string model_path;
  int device_index = 0;
  KvCachePlanOptions plan_options;
};

struct CudaKvCacheLayer {
  KvCacheLayerPlan plan;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> key_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> value_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> key_scale_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> value_scale_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> query_quant_buffer;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> query_scale_buffer;
};

struct CudaKvCacheStats {
  std::uint64_t layer_count{};
  std::uint64_t key_bytes_total{};
  std::uint64_t value_bytes_total{};
  std::uint64_t key_scale_bytes_total{};
  std::uint64_t value_scale_bytes_total{};
  std::uint64_t kv_bytes_total{};
  double allocation_wall_ms{};
};

struct AllocatedCudaKvCache {
  CudaKvCacheOptions options;
  KvCachePlan plan;
  CudaKvCacheStats stats;
  std::vector<CudaKvCacheLayer> layers;
};

struct CudaKvCacheWriteOptions {
  std::uint64_t layer_index{};
  std::uint64_t token_index{};
};

struct CudaKvCacheWriteResult {
  int device_index{-1};
  std::uint64_t layer_index{};
  std::uint64_t token_index{};
  std::uint64_t context_length{};
  std::uint64_t kv_head_count{};
  std::uint64_t head_dim{};
  std::uint64_t bytes_per_element{};
  std::uint64_t key_elements{};
  std::uint64_t value_elements{};
  std::uint64_t key_offset_bytes{};
  std::uint64_t value_offset_bytes{};
  std::uint64_t key_write_bytes{};
  std::uint64_t value_write_bytes{};
  std::uint64_t key_scale_offset_bytes{};
  std::uint64_t value_scale_offset_bytes{};
  std::uint64_t key_scale_write_bytes{};
  std::uint64_t value_scale_write_bytes{};
  double key_copy_ms{};
  double value_copy_ms{};
};

AllocatedCudaKvCache allocate_cuda_kv_cache(const CudaKvCacheOptions& options);

// Preferred session path: consume the already-lowered plan so the allocator
// cannot reopen GGUF and infer a different KV policy from the same model.
AllocatedCudaKvCache allocate_cuda_kv_cache(const CudaKvCacheOptions& options,
                                             const KvCachePlan& plan);

CudaKvCacheWriteResult write_cuda_kv_cache_token(AllocatedCudaKvCache& cache,
                                                 const CudaKvCacheWriteOptions& options,
                                                 const cubulate::cuda::DeviceBuffer& key,
                                                 const cubulate::cuda::DeviceBuffer& value);

}  // namespace cubulate::runtime
