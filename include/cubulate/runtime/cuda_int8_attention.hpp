#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "cubulate/cuda/activation.hpp"
#include "cubulate/cuda/buffer.hpp"
#include "cubulate/cuda/linear.hpp"
#include "cubulate/runtime/cuda_int8_rowwise_weight.hpp"

namespace cubulate::runtime {

struct CudaInt8AttentionQkvOptions {
  std::string model_path;
  int device_index{};
  std::uint64_t layer_index{};
  std::uint64_t attention_q_effective_size{};
  bool q_projection_packed_gate{};
  std::string q_tensor_name;
  std::string k_tensor_name;
  std::string v_tensor_name;
  std::string int8_repack_cache_path;
  bool int8_repack_cache_required{};
  std::uint8_t int8_weight_bits{8};
  CudaW6PrecisionPolicy w6_precision_policy;
};

struct CudaInt8AttentionOutputOptions {
  std::string model_path;
  int device_index{};
  std::uint64_t layer_index{};
  std::uint64_t attention_q_size{};
  std::string output_tensor_name;
  std::string int8_repack_cache_path;
  bool int8_repack_cache_required{};
  std::uint8_t int8_weight_bits{8};
  CudaW6PrecisionPolicy w6_precision_policy;
};

struct CudaInt8AttentionTensorState {
  std::string tensor_name;
  std::string type_name;
  std::uint32_t ggml_type{};
  std::vector<std::uint64_t> dimensions;
  std::uint64_t rows{};
  std::uint64_t cols{};
  std::uint64_t element_count{};
  std::uint64_t required_encoded_bytes{};
  std::size_t weight_value_bytes{};
  std::size_t row_scale_bytes{};
  float max_abs_weight{};
  std::string source{"gguf_repacked_cuda"};
  std::string int8_repack_cache_path;
  bool int8_repack_cache_used{};
};

struct CudaInt8AttentionBufferState {
  std::string name;
  std::string element_type;
  std::uint64_t element_count{};
  std::size_t allocated_bytes{};
};

struct CudaInt8AttentionQkvExecutionResult {
  int device_index{-1};
  std::string model_path;
  std::uint64_t layer_index{};
  std::uint64_t hidden_size{};
  std::uint64_t attention_q_projection_size{};
  std::uint64_t attention_q_size{};
  bool q_projection_packed_gate{};
  std::uint64_t attention_kv_size{};
  std::string source{"gguf_repacked_cuda"};
  std::string int8_repack_cache_path;
  bool int8_repack_cache_used{};
  std::string execution_format{"ExecW8A8RowwiseSymmetric"};
  CudaInt8AttentionTensorState q;
  CudaInt8AttentionTensorState k;
  CudaInt8AttentionTensorState v;
  CudaInt8AttentionBufferState input_quant_buffer;
  CudaInt8AttentionBufferState q_projection_buffer;
  CudaInt8AttentionBufferState q_output_buffer;
  CudaInt8AttentionBufferState q_gate_output_buffer;
  CudaInt8AttentionBufferState k_output_buffer;
  CudaInt8AttentionBufferState v_output_buffer;
  // True when the input activation was produced directly by RMSNorm rather
  // than by quantizing a materialized F32 norm output.
  bool input_rmsnorm_int8_fused{};
  cubulate::cuda::CudaQuantizeF32ToInt8IntoResult input_quant;
  cubulate::cuda::CudaInt8RowwiseMatvecIntoResult q_projection;
  cubulate::cuda::CudaInt8RowwiseMatvecIntoResult k_projection;
  cubulate::cuda::CudaInt8RowwiseMatvecIntoResult v_projection;
};

struct CudaInt8AttentionOutputExecutionResult {
  int device_index{-1};
  std::string model_path;
  std::uint64_t layer_index{};
  std::uint64_t hidden_size{};
  std::uint64_t attention_q_size{};
  std::string source{"gguf_repacked_cuda"};
  std::string int8_repack_cache_path;
  bool int8_repack_cache_used{};
  std::string execution_format{"ExecW8A8RowwiseSymmetric"};
  CudaInt8AttentionTensorState output;
  CudaInt8AttentionBufferState input_quant_buffer;
  CudaInt8AttentionBufferState output_buffer;
  bool input_rmsnorm_int8_fused{};
  cubulate::cuda::CudaQuantizeF32ToInt8IntoResult input_quant;
  cubulate::cuda::CudaInt8RowwiseMatvecIntoResult output_projection;
};

class CudaInt8AttentionQkvExecutor {
 public:
  explicit CudaInt8AttentionQkvExecutor(const CudaInt8AttentionQkvOptions& options);
  CudaInt8AttentionQkvExecutor(const CudaInt8AttentionQkvOptions& options,
                               std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> q_state,
                               std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> k_state,
                               std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> v_state);

  [[nodiscard]] const CudaInt8AttentionQkvOptions& options() const noexcept;
  [[nodiscard]] int device_index() const noexcept;
  [[nodiscard]] std::uint64_t hidden_size() const noexcept;
  [[nodiscard]] std::uint64_t attention_q_projection_size() const noexcept;
  [[nodiscard]] std::uint64_t attention_q_size() const noexcept;
  [[nodiscard]] bool q_projection_packed_gate() const noexcept;
  [[nodiscard]] std::uint64_t attention_kv_size() const noexcept;
  [[nodiscard]] const std::string& source() const noexcept;
  [[nodiscard]] const std::string& int8_repack_cache_path() const noexcept;
  [[nodiscard]] bool int8_repack_cache_used() const noexcept;
  [[nodiscard]] const std::string& execution_format() const noexcept;
  [[nodiscard]] const CudaInt8AttentionTensorState& q() const noexcept;
  [[nodiscard]] const CudaInt8AttentionTensorState& k() const noexcept;
  [[nodiscard]] const CudaInt8AttentionTensorState& v() const noexcept;
  [[nodiscard]] const CudaInt8RowwiseWeightDeviceState& q_weight_state() const;
  [[nodiscard]] const CudaInt8RowwiseWeightDeviceState& k_weight_state() const;
  [[nodiscard]] const CudaInt8RowwiseWeightDeviceState& v_weight_state() const;
  [[nodiscard]] const cubulate::cuda::DeviceBuffer& input_quant_buffer() const;
  [[nodiscard]] const cubulate::cuda::DeviceBuffer& q_projection_output_buffer() const;
  [[nodiscard]] cubulate::cuda::DeviceBuffer& q_projection_output_buffer_mutable();
  [[nodiscard]] const cubulate::cuda::DeviceBuffer& q_output_buffer() const;
  [[nodiscard]] cubulate::cuda::DeviceBuffer& q_output_buffer_mutable();
  [[nodiscard]] const cubulate::cuda::DeviceBuffer* q_gate_output_buffer() const noexcept;
  [[nodiscard]] cubulate::cuda::DeviceBuffer* q_gate_output_buffer_mutable() noexcept;
  [[nodiscard]] const cubulate::cuda::DeviceBuffer& k_output_buffer() const;
  [[nodiscard]] cubulate::cuda::DeviceBuffer& k_output_buffer_mutable();
  [[nodiscard]] const cubulate::cuda::DeviceBuffer& v_output_buffer() const;

  CudaInt8AttentionQkvExecutionResult run(const cubulate::cuda::DeviceBuffer& input);
  CudaInt8AttentionQkvExecutionResult run_fused_rmsnorm_quantized(
      const cubulate::cuda::DeviceBuffer& input, const cubulate::cuda::DeviceBuffer& norm_weight,
      float epsilon);
  void run_fused_rmsnorm_quantized_fast(const cubulate::cuda::DeviceBuffer& input,
                                        const cubulate::cuda::DeviceBuffer& norm_weight, float epsilon);

 private:
  [[nodiscard]] CudaInt8AttentionQkvExecutionResult make_execution_result() const;
  CudaInt8AttentionQkvExecutionResult run_quantized_input(
      CudaInt8AttentionQkvExecutionResult result, bool use_device_scales);
  void run_quantized_input_device_scale_fast();
  void initialize_from_weights(std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> q_state,
                               std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> k_state,
                               std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> v_state);

  CudaInt8AttentionQkvOptions options_;
  std::string source_{"gguf_repacked_cuda"};
  std::string int8_repack_cache_path_;
  bool int8_repack_cache_used_{};
  std::string execution_format_{"ExecW8A8RowwiseSymmetric"};
  std::uint64_t hidden_size_{};
  std::uint64_t attention_q_projection_size_{};
  std::uint64_t attention_q_size_{};
  bool q_projection_packed_gate_{};
  std::uint64_t attention_kv_size_{};
  CudaInt8AttentionTensorState q_;
  CudaInt8AttentionTensorState k_;
  CudaInt8AttentionTensorState v_;
  std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> q_state_;
  std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> k_state_;
  std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> v_state_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> input_quant_buffer_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> input_quant_partials_buffer_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> input_quant_scale_buffer_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> q_projection_output_buffer_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> q_output_buffer_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> q_gate_output_buffer_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> k_output_buffer_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> v_output_buffer_;
};

class CudaInt8AttentionOutputExecutor {
 public:
  explicit CudaInt8AttentionOutputExecutor(const CudaInt8AttentionOutputOptions& options);
  CudaInt8AttentionOutputExecutor(
      const CudaInt8AttentionOutputOptions& options,
      std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> output_state);

  [[nodiscard]] const CudaInt8AttentionOutputOptions& options() const noexcept;
  [[nodiscard]] int device_index() const noexcept;
  [[nodiscard]] std::uint64_t hidden_size() const noexcept;
  [[nodiscard]] std::uint64_t attention_q_size() const noexcept;
  [[nodiscard]] const std::string& source() const noexcept;
  [[nodiscard]] const std::string& int8_repack_cache_path() const noexcept;
  [[nodiscard]] bool int8_repack_cache_used() const noexcept;
  [[nodiscard]] const std::string& execution_format() const noexcept;
  [[nodiscard]] const CudaInt8AttentionTensorState& output() const noexcept;
  [[nodiscard]] const CudaInt8RowwiseWeightDeviceState& output_weight_state() const;
  [[nodiscard]] const cubulate::cuda::DeviceBuffer& input_quant_buffer() const;
  [[nodiscard]] const cubulate::cuda::DeviceBuffer& output_buffer() const;

  CudaInt8AttentionOutputExecutionResult run(const cubulate::cuda::DeviceBuffer& input);
  CudaInt8AttentionOutputExecutionResult run_fused_rmsnorm_quantized(
      const cubulate::cuda::DeviceBuffer& input, const cubulate::cuda::DeviceBuffer& norm_weight,
      float epsilon);
  void run_fast(const cubulate::cuda::DeviceBuffer& input);
  void run_fused_rmsnorm_quantized_fast(const cubulate::cuda::DeviceBuffer& input,
                                        const cubulate::cuda::DeviceBuffer& norm_weight, float epsilon);

 private:
  [[nodiscard]] CudaInt8AttentionOutputExecutionResult make_execution_result() const;
  CudaInt8AttentionOutputExecutionResult run_quantized_input(
      CudaInt8AttentionOutputExecutionResult result, bool use_device_scales);
  void run_quantized_input_device_scale_fast();
  void initialize_from_weight(std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> output_state);

  CudaInt8AttentionOutputOptions options_;
  std::string source_{"gguf_repacked_cuda"};
  std::string int8_repack_cache_path_;
  bool int8_repack_cache_used_{};
  std::string execution_format_{"ExecW8A8RowwiseSymmetric"};
  std::uint64_t hidden_size_{};
  std::uint64_t attention_q_size_{};
  CudaInt8AttentionTensorState output_;
  std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> output_state_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> input_quant_buffer_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> input_quant_partials_buffer_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> input_quant_scale_buffer_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> output_buffer_;
};

CudaInt8AttentionQkvExecutionResult compute_cuda_int8_attention_qkv(
    const CudaInt8AttentionQkvOptions& options, const cubulate::cuda::DeviceBuffer& input);

CudaInt8AttentionOutputExecutionResult compute_cuda_int8_attention_output_projection(
    const CudaInt8AttentionOutputOptions& options, const cubulate::cuda::DeviceBuffer& input);

}  // namespace cubulate::runtime
