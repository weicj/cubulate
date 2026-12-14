#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "cubulate/cuda/buffer.hpp"
#include "cubulate/model/model_ir.hpp"
#include "cubulate/runtime/model_plan.hpp"
#include "cubulate/runtime/model_execution_contract.hpp"
#include "cubulate/runtime/tensor_catalog.hpp"
#include "cubulate/runtime/cuda_w6_precision_policy.hpp"
#include "cubulate/runtime/weight_binding.hpp"

namespace cubulate::runtime {

struct CudaModelLoadInt8RepackCacheMetadata {
  bool create_if_missing = false;
  bool implicit_auto_path = false;
  bool created = false;
  bool replaced_incompatible = false;
  bool expanded = false;
  bool target_cpu_int8_preview_tensors_selected = false;
  bool target_cuda_session_tensors_selected = false;
  std::size_t created_tensor_count = 0;
  std::size_t expanded_tensor_count = 0;
  std::uint64_t created_bytes = 0;
  std::uint64_t expanded_output_bytes = 0;
  std::uint64_t target_selection_layer_start = 0;
  std::uint64_t target_selection_layer_count = 0;
  std::uint64_t target_selection_layer_end_exclusive = 0;
  std::string incompatible_reason;

  bool attached = false;
  std::string attached_path;
  std::size_t attached_tensor_count = 0;
  std::uint32_t attached_version = 0;
  std::string attached_selection_kind;
  bool attached_selection_cpu_int8_preview_tensors_selected = false;
  bool attached_selection_cuda_session_tensors_selected = false;
  std::uint64_t attached_selection_layer_start = 0;
  std::uint64_t attached_selection_layer_count = 0;
  std::uint64_t attached_selection_layer_end_exclusive = 0;
};

struct CudaModelLoadOptions {
  std::string model_path;
  int device_index = 0;
  std::uint64_t gpu_budget_bytes = 1024ULL * 1024ULL * 1024ULL;
  std::size_t staging_bytes = 64U * 1024U * 1024U;
  std::size_t tensor_limit = static_cast<std::size_t>(-1);
  bool pinned_host = false;
  bool device_synchronize_after_copy = false;
  std::string int8_repack_cache_path;
  bool int8_repack_cache_explicit_request = false;
  bool require_no_execution_gguf_read = false;
  bool int8_repack_cache_required = false;
  std::uint8_t int8_weight_bits{8};
  CudaW6PrecisionPolicy w6_precision_policy;
  // A cache-backed session may still need this narrow compatibility signal
  // because embedding extraction has a dedicated execution path.
  bool cache_only_int8_embedding{};
  // Rank-2 execution weights present in the persisted cache are materialized
  // from their rowwise form instead of reserving raw-GGUF CUDA residency.
  // This is intentionally independent from the embedding-specific flag.
  bool cache_backed_execution_weights{};
  // The session supplies the final KV policy selected for this load. Keeping
  // it here makes the derived execution contract match the allocated cache.
  ModelExecutionContractOptions execution_contract_options{};
  CudaModelLoadInt8RepackCacheMetadata int8_repack_cache_metadata;
};

struct CudaLoadedTensorStats {
  std::size_t chunks{};
  std::uint64_t uploaded_bytes{};
  double read_ms{};
  double h2d_ms{};
};

struct LoadedCudaTensor {
  TensorPlan plan;
  CudaLoadedTensorStats stats;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> buffer;
};

struct CudaModelLoadStats {
  std::size_t considered_tensor_count{};
  std::size_t resident_tensor_count{};
  std::size_t skipped_tensor_count{};
  std::size_t cache_only_raw_tensor_skip_count{};
  std::uint64_t uploaded_bytes_total{};
  std::uint64_t cache_only_raw_tensor_skip_bytes{};
  std::size_t cache_backed_execution_tensor_count{};
  std::uint64_t cache_backed_execution_tensor_bytes{};
  std::size_t chunk_count{};
  double read_ms_total{};
  double h2d_ms_total{};
  double load_wall_ms{};
  double h2d_gib_per_sec{};
};

struct LoadedCudaModel {
  CudaModelLoadOptions options;
  cubulate::gguf::ModelInfo model_info;
  ModelPlan plan;
  // Populated when a registered architecture adapter recognizes the source.
  // The legacy ModelPlan remains available during the migration window.
  std::optional<cubulate::model::ModelSpec> model_spec;
  // Derived once at load time so KV layout and execution quantization cannot
  // drift between loader, planner and executor. Legacy callers may still use
  // model_spec/model_plan while migration is in progress.
  std::optional<ModelExecutionContract> execution_contract;
  TensorCatalog catalog;
  WeightBindingTable weight_bindings;
  CudaModelLoadStats stats;
  std::vector<LoadedCudaTensor> loaded_tensors;
};

// During migration, consumers prefer the validated ModelSpec and fall back to
// the legacy ModelPlan for synthetic/manual test models that have no adapter.
[[nodiscard]] inline std::string_view model_architecture(const LoadedCudaModel& model) noexcept {
  return model.model_spec.has_value() ? std::string_view(model.model_spec->architecture)
                                      : std::string_view(model.plan.architecture);
}

LoadedCudaModel load_model_to_cuda(const CudaModelLoadOptions& options);

}  // namespace cubulate::runtime
