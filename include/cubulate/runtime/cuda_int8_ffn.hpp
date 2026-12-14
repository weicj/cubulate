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

struct CudaInt8FfnOptions {
  std::string model_path;
  int device_index{};
  std::uint64_t layer_index{};
  std::string gate_tensor_name;
  std::string up_tensor_name;
  std::string down_tensor_name;
  std::string int8_repack_cache_path;
  bool int8_repack_cache_required{};
  std::uint8_t int8_weight_bits{8};
  CudaW6PrecisionPolicy w6_precision_policy;
};

struct CudaInt8FfnTensorState {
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
  std::uint8_t requested_weight_bits{8};
  std::uint8_t effective_weight_bits{8};
  std::string quantization_profile{"w8"};
  std::string execution_format{"ExecW8A8RowwiseSymmetric"};
};

// A session owns one of these for token-major prefill. Layers execute serially,
// so sharing the peak-sized buffers avoids per-layer CUDA allocations.
struct CudaInt8FfnBatchedWorkspace {
  int device_index{-1};
  std::uint64_t batch_capacity{};
  std::uint64_t hidden_size_capacity{};
  std::uint64_t intermediate_size_capacity{};
  std::unique_ptr<cubulate::cuda::DeviceBuffer> input_quant;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> input_scales;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> gate_output;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> up_output;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> fused_quant;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> fused_scales;
  // Reused INT32 Tensor Core product storage. The workspace is valid only
  // for serial work on its owning session stream.
  std::unique_ptr<cubulate::cuda::DeviceBuffer> gemm_accumulator;
};

struct CudaInt8FfnBufferState {
  std::string name;
  std::string element_type;
  std::uint64_t element_count{};
  std::size_t allocated_bytes{};
};

struct CudaInt8FfnExecutionResult {
  int device_index{-1};
  std::string model_path;
  std::uint64_t layer_index{};
  std::uint64_t hidden_size{};
  std::uint64_t ffn_intermediate_size{};
  std::string source{"gguf_repacked_cuda"};
  std::string int8_repack_cache_path;
  bool int8_repack_cache_used{};
  std::uint8_t requested_weight_bits{8};
  std::string quantization_profile{"w8"};
  std::string execution_format{"ExecW8A8RowwiseSymmetric"};
  CudaInt8FfnTensorState gate;
  CudaInt8FfnTensorState up;
  CudaInt8FfnTensorState down;
  CudaInt8FfnBufferState input_quant_buffer;
  CudaInt8FfnBufferState gate_output_buffer;
  CudaInt8FfnBufferState up_output_buffer;
  CudaInt8FfnBufferState fused_output_buffer;
  CudaInt8FfnBufferState fused_quant_buffer;
  std::size_t output_buffer_bytes{};
  bool input_rmsnorm_int8_fused{};
  cubulate::cuda::CudaQuantizeF32ToInt8IntoResult input_quant;
  cubulate::cuda::CudaInt8RowwiseMatvecIntoResult gate_projection;
  cubulate::cuda::CudaInt8RowwiseMatvecIntoResult up_projection;
  cubulate::cuda::CudaSiluGateIntoResult fuse;
  cubulate::cuda::CudaQuantizeF32ToInt8IntoResult fused_quant;
  cubulate::cuda::CudaInt8RowwiseMatvecIntoResult down_projection;
};

class CudaInt8FfnExecutor {
 public:
  explicit CudaInt8FfnExecutor(const CudaInt8FfnOptions& options);
  CudaInt8FfnExecutor(const CudaInt8FfnOptions& options,
                      std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> gate_state,
                      std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> up_state,
                      std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> down_state);

  [[nodiscard]] const CudaInt8FfnOptions& options() const noexcept;
  [[nodiscard]] int device_index() const noexcept;
  [[nodiscard]] std::uint64_t hidden_size() const noexcept;
  [[nodiscard]] std::uint64_t ffn_intermediate_size() const noexcept;
  [[nodiscard]] const std::string& source() const noexcept;
  [[nodiscard]] const std::string& int8_repack_cache_path() const noexcept;
  [[nodiscard]] bool int8_repack_cache_used() const noexcept;
  [[nodiscard]] const std::string& execution_format() const noexcept;
  [[nodiscard]] const CudaInt8FfnTensorState& gate() const noexcept;
  [[nodiscard]] const CudaInt8FfnTensorState& up() const noexcept;
  [[nodiscard]] const CudaInt8FfnTensorState& down() const noexcept;
  [[nodiscard]] bool supports_fused_output_residual_add_fast() const noexcept;
  [[nodiscard]] bool supports_fused_gate_up_silu_fast() const noexcept;
  [[nodiscard]] bool gate_up_silu_fusion_used() const noexcept;
  [[nodiscard]] const cubulate::cuda::DeviceBuffer& input_quant_buffer() const;
  [[nodiscard]] const cubulate::cuda::DeviceBuffer& gate_output_buffer() const;
  [[nodiscard]] const cubulate::cuda::DeviceBuffer& up_output_buffer() const;
  [[nodiscard]] const cubulate::cuda::DeviceBuffer& fused_output_buffer() const;
  [[nodiscard]] const cubulate::cuda::DeviceBuffer& fused_quant_buffer() const;

  CudaInt8FfnExecutionResult run(const cubulate::cuda::DeviceBuffer& input,
                                 cubulate::cuda::DeviceBuffer& output);
  CudaInt8FfnExecutionResult run_fused_rmsnorm_quantized(
      const cubulate::cuda::DeviceBuffer& input, const cubulate::cuda::DeviceBuffer& norm_weight,
      float epsilon, cubulate::cuda::DeviceBuffer& output);
  void run_fused_rmsnorm_quantized_fast(const cubulate::cuda::DeviceBuffer& input,
                                        const cubulate::cuda::DeviceBuffer& norm_weight, float epsilon,
                                        cubulate::cuda::DeviceBuffer& output,
                                        bool fuse_gate_up_silu = false);
  // Batch-prefill FFN path. All tensors are token-major and the method keeps
  // the decode executor/workspaces untouched.
  void run_fused_rmsnorm_quantized_batched_fast(
      const cubulate::cuda::DeviceBuffer& input, const cubulate::cuda::DeviceBuffer& norm_weight,
      float epsilon, std::uint64_t batch, cubulate::cuda::DeviceBuffer& output);
  void run_fused_rmsnorm_quantized_batched_fast(
      const cubulate::cuda::DeviceBuffer& input, const cubulate::cuda::DeviceBuffer& norm_weight,
      float epsilon, std::uint64_t batch, cubulate::cuda::DeviceBuffer& output,
      CudaInt8FfnBatchedWorkspace& workspace,
      const cubulate::cuda::DeviceBuffer* packed_gate_up_weight_values = nullptr,
      const cubulate::cuda::DeviceBuffer* packed_gate_up_row_scales = nullptr,
      const cubulate::cuda::DeviceBuffer* fused_residual = nullptr,
      const cubulate::cuda::DeviceBuffer* fused_update = nullptr,
      cubulate::cuda::DeviceBuffer* fused_residual_output = nullptr,
      const cubulate::cuda::DeviceBuffer* final_residual_addend = nullptr,
      const cubulate::cuda::DeviceBuffer* prequantized_input = nullptr,
      const cubulate::cuda::DeviceBuffer* prequantized_input_scales = nullptr);
  [[nodiscard]] const CudaInt8RowwiseWeightDeviceState& gate_weight_state() const;
  [[nodiscard]] const CudaInt8RowwiseWeightDeviceState& up_weight_state() const;
  void run_fused_residual_rmsnorm_quantized_fast(const cubulate::cuda::DeviceBuffer& residual,
                                                 const cubulate::cuda::DeviceBuffer& update,
                                                 cubulate::cuda::DeviceBuffer& residual_output,
                                                 const cubulate::cuda::DeviceBuffer& norm_weight,
                                                 float epsilon, cubulate::cuda::DeviceBuffer& output,
                                                 bool fuse_gate_up_silu = false);
  void run_fused_residual_rmsnorm_quantized_add_fast(
      const cubulate::cuda::DeviceBuffer& residual, const cubulate::cuda::DeviceBuffer& update,
      cubulate::cuda::DeviceBuffer& attention_residual, const cubulate::cuda::DeviceBuffer& norm_weight,
      float epsilon, cubulate::cuda::DeviceBuffer& residual_output,
      bool fuse_gate_up_silu = false);

 private:
  [[nodiscard]] CudaInt8FfnExecutionResult make_execution_result() const;
  CudaInt8FfnExecutionResult run_quantized_input(CudaInt8FfnExecutionResult result,
                                                 bool use_device_scales,
                                                 cubulate::cuda::DeviceBuffer& output);
  void run_quantized_input_device_scale_fast(
      cubulate::cuda::DeviceBuffer& output,
      const cubulate::cuda::DeviceBuffer* residual_addend = nullptr,
      bool fuse_gate_up_silu = false);
  void initialize_from_weights(std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> gate_state,
                               std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> up_state,
                               std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> down_state);

  CudaInt8FfnOptions options_;
  std::string source_{"gguf_repacked_cuda"};
  std::string int8_repack_cache_path_;
  bool int8_repack_cache_used_{};
  std::string execution_format_{"ExecW8A8RowwiseSymmetric"};
  std::uint64_t hidden_size_{};
  std::uint64_t ffn_intermediate_size_{};
  CudaInt8FfnTensorState gate_;
  CudaInt8FfnTensorState up_;
  CudaInt8FfnTensorState down_;
  std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> gate_state_;
  std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> up_state_;
  std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> down_state_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> input_quant_buffer_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> input_quant_partials_buffer_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> input_quant_scale_buffer_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> gate_output_buffer_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> up_output_buffer_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> fused_output_buffer_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> fused_quant_buffer_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> fused_quant_partials_buffer_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> fused_quant_max_abs_buffer_;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> fused_quant_scale_buffer_;
  bool gate_up_silu_fusion_used_{};
};

CudaInt8FfnExecutionResult compute_cuda_int8_ffn(const CudaInt8FfnOptions& options,
                                                 const cubulate::cuda::DeviceBuffer& input,
                                                 cubulate::cuda::DeviceBuffer& output);

}  // namespace cubulate::runtime
