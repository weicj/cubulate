#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cubulate/gguf/types.hpp"
#include "cubulate/model/model_ir.hpp"

namespace cubulate::runtime {

struct KvCachePlanOptions {
  std::uint64_t context_length_override = 0;
  std::uint64_t bytes_per_element = 2;
  std::uint64_t int8_key_scale_group_size = 0;
  // When a ModelSpec carries an explicit KV precision declaration, the
  // semantic model contract is the source of truth unless this compatibility
  // switch is disabled. GGUF-only planning keeps the historical option path.
  bool use_model_quantization = true;
};

struct KvCacheLayerPlan {
  std::size_t layer_index{};
  std::uint64_t kv_head_count{};
  std::uint64_t head_dim{};
  std::uint64_t key_bytes{};
  std::uint64_t value_bytes{};
  std::uint64_t key_scale_bytes{};
  std::uint64_t value_scale_bytes{};
  std::uint64_t int8_key_scale_group_size{};
  std::uint64_t total_bytes{};
};

struct KvCachePlan {
  std::string path;
  std::string architecture;
  bool plan_ready = false;
  std::uint64_t layer_count{};
  std::uint64_t context_length{};
  std::uint64_t model_context_length{};
  std::uint64_t embedding_length{};
  std::uint64_t head_count{};
  std::uint64_t head_dim{};
  std::uint64_t bytes_per_element{};
  std::uint64_t int8_key_scale_group_size{};
  std::uint64_t kv_head_count_total{};
  std::uint64_t key_bytes_total{};
  std::uint64_t value_bytes_total{};
  std::uint64_t key_scale_bytes_total{};
  std::uint64_t value_scale_bytes_total{};
  std::uint64_t kv_bytes_total{};
  std::vector<KvCacheLayerPlan> layers;
};

KvCachePlan build_kv_cache_plan(const gguf::ModelInfo& info, KvCachePlanOptions options = {});

// Preferred planner entrypoint.  The architecture adapter has already
// resolved per-block attention state, so this path does not inspect model
// family metadata or tensor-name conventions.
KvCachePlan build_kv_cache_plan(const cubulate::model::ModelSpec& model,
                                KvCachePlanOptions options = {}, std::string path = {});

}  // namespace cubulate::runtime
