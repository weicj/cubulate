#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "cubulate/gguf/types.hpp"
#include "cubulate/runtime/cuda_int8_attention.hpp"
#include "cubulate/runtime/cuda_int8_ffn.hpp"
#include "cubulate/runtime/cuda_int8_rowwise_weight.hpp"
#include "cubulate/runtime/cuda_layer_ffn_block.hpp"
#include "cubulate/runtime/cuda_layer_shortconv.hpp"
#include "cubulate/runtime/cuda_model_loader.hpp"

namespace cubulate::runtime {

struct CudaLayerBlockRunnerStats {
  std::size_t cached_executor_count{};
  std::size_t executor_create_count{};
  std::size_t executor_hit_count{};
  std::size_t cached_int8_weight_count{};
  std::size_t cached_int8_weight_value_bytes{};
  std::size_t cached_int8_weight_row_scale_bytes{};
  std::size_t cached_int8_weight_total_bytes{};
  std::size_t int8_weight_create_count{};
  std::size_t int8_weight_hit_count{};
};

class CudaLayerBlockRunner {
 public:
  explicit CudaLayerBlockRunner(const LoadedCudaModel& model,
                                const cubulate::gguf::ModelInfo* model_info = nullptr);

  // The session owns the model and can move it after construction. INT8
  // executors own their device states, while the legacy block executors keep a
  // model pointer and must be discarded before the pointer is rebound.
  void rebind(const LoadedCudaModel& model, const cubulate::gguf::ModelInfo* model_info = nullptr);

  [[nodiscard]] const LoadedCudaModel& model() const noexcept;
  [[nodiscard]] CudaLayerBlockRunnerStats stats() const noexcept;

  CudaLayerFfnBlockExecutor& ffn_block_executor(const CudaLayerFfnBlockOptions& options);
  CudaLayerShortconvExecutor& shortconv_executor(const CudaLayerShortconvOptions& options);
  CudaInt8FfnExecutor& int8_ffn_executor(const CudaInt8FfnOptions& options);
  CudaInt8AttentionQkvExecutor& int8_attention_qkv_executor(
      const CudaInt8AttentionQkvOptions& options);
  CudaInt8AttentionOutputExecutor& int8_attention_output_executor(
      const CudaInt8AttentionOutputOptions& options);

  CudaLayerFfnBlockExecutionResult run_ffn_block(const CudaLayerFfnBlockOptions& options,
                                                 const cubulate::cuda::DeviceBuffer& residual_input,
                                                 cubulate::cuda::DeviceBuffer& residual_output);
  CudaLayerShortconvExecutionResult run_shortconv(const CudaLayerShortconvOptions& options,
                                                  const cubulate::cuda::DeviceBuffer& hidden);

 private:
  struct FfnBlockExecutorEntry {
    CudaLayerFfnBlockOptions options;
    std::unique_ptr<CudaLayerFfnBlockExecutor> executor;
  };

  struct ShortconvExecutorEntry {
    CudaLayerShortconvOptions options;
    std::unique_ptr<CudaLayerShortconvExecutor> executor;
  };

  struct Int8FfnExecutorEntry {
    CudaInt8FfnOptions options;
    std::unique_ptr<CudaInt8FfnExecutor> executor;
  };

  struct Int8AttentionQkvExecutorEntry {
    CudaInt8AttentionQkvOptions options;
    std::unique_ptr<CudaInt8AttentionQkvExecutor> executor;
  };

  struct Int8AttentionOutputExecutorEntry {
    CudaInt8AttentionOutputOptions options;
    std::unique_ptr<CudaInt8AttentionOutputExecutor> executor;
  };

  struct Int8WeightCacheKey {
    std::string model_path;
    int device_index{-1};
    std::string tensor_name;
    std::string int8_repack_cache_path;
    bool int8_repack_cache_required{};
    std::uint8_t int8_weight_bits{8};
    CudaW6PrecisionPolicy w6_precision_policy;
  };

  struct Int8WeightCacheEntry {
    Int8WeightCacheKey key;
    std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> state;
  };

  [[nodiscard]] CudaLayerFfnBlockOptions normalized_options(
      const CudaLayerFfnBlockOptions& options) const;
  [[nodiscard]] CudaInt8FfnOptions normalized_options(const CudaInt8FfnOptions& options) const;
  [[nodiscard]] CudaInt8AttentionQkvOptions normalized_options(
      const CudaInt8AttentionQkvOptions& options) const;
  [[nodiscard]] CudaInt8AttentionOutputOptions normalized_options(
      const CudaInt8AttentionOutputOptions& options) const;
  [[nodiscard]] const cubulate::gguf::ModelInfo& model_info();
  [[nodiscard]] std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> int8_weight(
      const Int8WeightCacheKey& key, const std::string& context);

  const LoadedCudaModel* model_{nullptr};
  const cubulate::gguf::ModelInfo* model_info_{nullptr};
  std::unique_ptr<cubulate::gguf::ModelInfo> owned_model_info_;
  std::vector<FfnBlockExecutorEntry> ffn_block_executors_;
  std::vector<ShortconvExecutorEntry> shortconv_executors_;
  std::vector<Int8FfnExecutorEntry> int8_ffn_executors_;
  std::vector<Int8AttentionQkvExecutorEntry> int8_attention_qkv_executors_;
  std::vector<Int8AttentionOutputExecutorEntry> int8_attention_output_executors_;
  std::vector<Int8WeightCacheEntry> int8_weight_cache_;
  CudaLayerBlockRunnerStats stats_;
};

}  // namespace cubulate::runtime
