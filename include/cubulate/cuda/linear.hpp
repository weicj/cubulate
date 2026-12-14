#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "cubulate/cuda/buffer.hpp"

namespace cubulate::cuda {

struct CudaKQuantMatvecResult {
  int device_index{};
  std::uint32_t ggml_type{};
  std::uint64_t cols{};
  std::uint64_t rows{};
  std::uint64_t element_count{};
  std::size_t output_count{};
  std::size_t encoded_bytes{};
  std::size_t input_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
  std::unique_ptr<DeviceBuffer> output;
};

struct CudaKQuantMatvecIntoResult {
  int device_index{};
  std::uint32_t ggml_type{};
  std::uint64_t cols{};
  std::uint64_t rows{};
  std::uint64_t element_count{};
  std::size_t output_count{};
  std::size_t encoded_bytes{};
  std::size_t input_bytes{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
};

struct CudaKQuantRowExtractResult {
  int device_index{};
  std::uint32_t ggml_type{};
  std::uint64_t cols{};
  std::uint64_t rows{};
  std::uint64_t row_index{};
  std::uint64_t element_count{};
  std::size_t encoded_bytes{};
  std::size_t output_count{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
  std::unique_ptr<DeviceBuffer> output;
};

struct CudaInt8RowwiseMatvecResult {
  int device_index{};
  std::uint64_t rows{};
  std::uint64_t cols{};
  std::uint64_t element_count{};
  std::size_t output_count{};
  std::size_t weight_value_bytes{};
  std::size_t row_scale_bytes{};
  std::size_t input_bytes{};
  std::size_t output_bytes{};
  float input_scale{1.0F};
  double kernel_elapsed_ms{};
  std::unique_ptr<DeviceBuffer> output;
};

struct CudaInt8RowwiseRepackToInt4IntoResult {
  int device_index{};
  std::uint64_t rows{};
  std::uint64_t cols{};
  std::size_t source_weight_value_bytes{};
  std::size_t source_row_scale_bytes{};
  std::size_t packed_weight_value_bytes{};
  std::size_t packed_row_scale_bytes{};
  double kernel_elapsed_ms{};
};

// Extracts one dequantized F32 row from the canonical rowwise W8 execution
// layout. This is used by cache-backed token embedding lookup without keeping
// a duplicate source-GGUF embedding resident on the device.
struct CudaInt8RowwiseRowExtractResult {
  int device_index{};
  std::uint64_t rows{};
  std::uint64_t cols{};
  std::uint64_t row_index{};
  std::uint64_t element_count{};
  std::size_t weight_value_bytes{};
  std::size_t row_scale_bytes{};
  std::size_t output_count{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
  std::unique_ptr<DeviceBuffer> output;
};

struct CudaInt8RowwiseMatvecIntoResult {
  int device_index{};
  std::uint64_t rows{};
  std::uint64_t cols{};
  std::uint64_t element_count{};
  std::size_t output_count{};
  std::size_t weight_value_bytes{};
  std::size_t row_scale_bytes{};
  std::size_t input_bytes{};
  std::size_t output_bytes{};
  float input_scale{1.0F};
  bool input_scale_device_resident{};
  double kernel_elapsed_ms{};
};

struct CudaInt8RowwiseBatchedRowExtractIntoResult {
  int device_index{};
  std::uint64_t batch{};
  std::uint64_t rows{};
  std::uint64_t cols{};
  std::size_t output_bytes{};
  double kernel_elapsed_ms{};
};

// Batched W8A8 projection for prefill. Inputs are token-major [batch, cols]
// INT8 values and per-token positive scales; output is token-major
// [batch, rows] F32. Weights retain the canonical row-major [rows, cols]
// INT8 rowwise layout and per-output-row scales used by the decode path.
struct CudaInt8RowwiseBatchedMatmulIntoResult {
  int device_index{};
  std::uint64_t batch{};
  std::uint64_t rows{};
  std::uint64_t cols{};
  std::size_t input_bytes{};
  std::size_t output_bytes{};
  bool input_scales_device_resident{};
  double kernel_elapsed_ms{};
};

struct CudaInt8RowwiseDualMatvecIntoResult {
  int device_index{};
  std::uint64_t rows{};
  std::uint64_t cols{};
  std::uint64_t element_count{};
  std::size_t output_count{};
  std::size_t first_weight_value_bytes{};
  std::size_t first_row_scale_bytes{};
  std::size_t second_weight_value_bytes{};
  std::size_t second_row_scale_bytes{};
  std::size_t input_bytes{};
  std::size_t first_output_bytes{};
  std::size_t second_output_bytes{};
  float input_scale{1.0F};
  bool input_scale_device_resident{};
  double kernel_elapsed_ms{};
};

// W8-only FFN candidate: computes the gate/up dual projection, SiLU*up, and
// one non-negative max-abs partial per launch block. The partials are then
// consumed by the activation quantizer without repeating the SiLU reduction.
struct CudaInt8RowwiseDualMatvecSiluIntoResult {
  int device_index{};
  std::uint64_t rows{};
  std::uint64_t cols{};
  std::uint64_t element_count{};
  std::size_t output_count{};
  std::size_t output_bytes{};
  std::size_t input_bytes{};
  std::size_t first_weight_value_bytes{};
  std::size_t second_weight_value_bytes{};
  std::size_t first_row_scale_bytes{};
  std::size_t second_row_scale_bytes{};
  std::size_t partial_count{};
  bool input_scale_device_resident{};
  double kernel_elapsed_ms{};
};

// A forcing variant of the dual W8 matvec for narrow row counts with a wide
// activation. It assigns one warp to each output row instead of leaving a
// single thread to perform the entire dot product. The generic dual helper
// remains the policy owner for all other shapes and for packed W4 weights.
CudaInt8RowwiseDualMatvecIntoResult
int8_rowwise_dual_matvec_f32_device_scale_warp_per_row_into(
    const DeviceBuffer& first_weight_values, const DeviceBuffer& first_row_scales,
    const DeviceBuffer& second_weight_values, const DeviceBuffer& second_row_scales,
    std::uint64_t rows, std::uint64_t cols, const DeviceBuffer& input_values,
    const DeviceBuffer& input_scale_device, DeviceBuffer& first_output, DeviceBuffer& second_output,
    std::size_t output_limit);

struct CudaInt8RowwisePrefixDualMatvecIntoResult {
  int device_index{};
  std::uint64_t first_rows{};
  std::uint64_t second_rows{};
  std::uint64_t cols{};
  std::size_t first_output_count{};
  std::size_t second_output_count{};
  bool input_scale_device_resident{};
  double kernel_elapsed_ms{};
};

// Fuses four rowwise W8 projections that consume one quantized activation
// vector.  The output row ranges must form a prefix chain (first >= second >=
// third >= fourth); this matches the Qwen3.5 hybrid qkv/gate/alpha/beta
// geometry and removes a second projection launch from that hot path.
struct CudaInt8RowwiseQuadPrefixMatvecIntoResult {
  int device_index{};
  std::uint64_t first_rows{};
  std::uint64_t second_rows{};
  std::uint64_t third_rows{};
  std::uint64_t fourth_rows{};
  std::uint64_t cols{};
  bool input_scale_device_resident{};
  double kernel_elapsed_ms{};
};

struct CudaInt8RowwiseQkvMatvecIntoResult {
  int device_index{};
  std::uint64_t q_rows{};
  std::uint64_t kv_rows{};
  std::uint64_t cols{};
  std::uint64_t q_element_count{};
  std::uint64_t kv_element_count{};
  std::size_t q_output_count{};
  std::size_t kv_output_count{};
  bool input_scale_device_resident{};
  double kernel_elapsed_ms{};
};

CudaKQuantMatvecResult f32_matvec_f32_device(const DeviceBuffer& weight,
                                             const std::vector<std::uint64_t>& dimensions,
                                             const DeviceBuffer& input, std::size_t output_limit);

CudaKQuantMatvecIntoResult f32_matvec_f32_device_into(const DeviceBuffer& weight,
                                                      const std::vector<std::uint64_t>& dimensions,
                                                      const DeviceBuffer& input,
                                                      DeviceBuffer& output,
                                                      std::size_t output_limit);

CudaKQuantRowExtractResult f32_extract_row_f32_device(const DeviceBuffer& weight,
                                                      const std::vector<std::uint64_t>& dimensions,
                                                      std::uint64_t row_index);

CudaKQuantMatvecResult kquant_matvec_f32_device(const DeviceBuffer& encoded_weight,
                                                std::uint32_t ggml_type,
                                                const std::vector<std::uint64_t>& dimensions,
                                                const DeviceBuffer& input,
                                                std::size_t output_limit);

CudaKQuantMatvecIntoResult kquant_matvec_f32_device_into(
    const DeviceBuffer& encoded_weight, std::uint32_t ggml_type,
    const std::vector<std::uint64_t>& dimensions, const DeviceBuffer& input, DeviceBuffer& output,
    std::size_t output_limit);

CudaKQuantRowExtractResult kquant_extract_row_f32_device(
    const DeviceBuffer& encoded_weight, std::uint32_t ggml_type,
    const std::vector<std::uint64_t>& dimensions, std::uint64_t row_index);

CudaInt8RowwiseRowExtractResult int8_rowwise_extract_row_f32_device(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales, std::uint64_t rows,
    std::uint64_t cols, std::uint64_t row_index);

CudaInt8RowwiseRowExtractResult int8_rowwise_extract_row_f32_device_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales, std::uint64_t rows,
    std::uint64_t cols, std::uint64_t row_index, DeviceBuffer& output);

// Converts a resident rowwise W8 reference into the interleaved W4 layout
// consumed by the CUDA W4A8 matvec kernels. The destination buffers are
// supplied by the caller so a loader can discard temporary W8 buffers after
// this prepare-time operation.
CudaInt8RowwiseRepackToInt4IntoResult int8_rowwise_repack_to_int4_device_into(
    const DeviceBuffer& source_weight_values, const DeviceBuffer& source_row_scales,
    std::uint64_t rows, std::uint64_t cols, DeviceBuffer& packed_weight_values,
    DeviceBuffer& packed_row_scales);

CudaInt8RowwiseMatvecResult int8_rowwise_matvec_f32_device(const DeviceBuffer& weight_values,
                                                           const DeviceBuffer& row_scales,
                                                           std::uint64_t rows, std::uint64_t cols,
                                                           const DeviceBuffer& input_values,
                                                           float input_scale,
                                                           std::size_t output_limit);

CudaInt8RowwiseMatvecIntoResult int8_rowwise_matvec_f32_device_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales, std::uint64_t rows,
    std::uint64_t cols, const DeviceBuffer& input_values, float input_scale, DeviceBuffer& output,
    std::size_t output_limit);

// Uses the positive F32 scale stored in input_scale_device[0] without a host round trip.
CudaInt8RowwiseMatvecIntoResult int8_rowwise_matvec_f32_device_scale_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales, std::uint64_t rows,
    std::uint64_t cols, const DeviceBuffer& input_values, const DeviceBuffer& input_scale_device,
    DeviceBuffer& output, std::size_t output_limit);

// W8-only variant that adds addend[row] after the rowwise projection. The
// projection and add preserve the existing F32 operation order while removing
// a separate elementwise residual-add launch.
CudaInt8RowwiseMatvecIntoResult int8_rowwise_matvec_f32_device_scale_add_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales, std::uint64_t rows,
    std::uint64_t cols, const DeviceBuffer& input_values, const DeviceBuffer& input_scale_device,
    const DeviceBuffer& addend, DeviceBuffer& output, std::size_t output_limit);

CudaInt8RowwiseBatchedMatmulIntoResult
int8_rowwise_batched_matmul_f32_device_scale_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales,
    std::uint64_t rows, std::uint64_t cols, const DeviceBuffer& input_values,
    const DeviceBuffer& input_scales, std::uint64_t batch, DeviceBuffer& output,
    DeviceBuffer* accumulator_workspace = nullptr);

// W8-only batched projection that postscales the INT32 accumulator and adds
// a token-major F32 residual in the same output pass.
CudaInt8RowwiseBatchedMatmulIntoResult
int8_rowwise_batched_matmul_f32_device_scale_add_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales,
    std::uint64_t rows, std::uint64_t cols, const DeviceBuffer& input_values,
    const DeviceBuffer& input_scales, std::uint64_t batch, const DeviceBuffer& residual,
    DeviceBuffer& output, DeviceBuffer* accumulator_workspace = nullptr);

// Fuses a rowwise W8 projection with residual addition, RMSNorm, and INT8
// activation quantization for a following batched FFN.
CudaInt8RowwiseBatchedMatmulIntoResult
int8_rowwise_batched_matmul_f32_device_scale_add_rmsnorm_quantize_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales,
    std::uint64_t rows, std::uint64_t cols, const DeviceBuffer& input_values,
    const DeviceBuffer& input_scales, std::uint64_t batch, const DeviceBuffer& residual,
    const DeviceBuffer& norm_weight, DeviceBuffer& quantized_output,
    DeviceBuffer& quantized_scales, DeviceBuffer& accumulator_workspace, float epsilon);


// Runs one packed W8A8 prefill projection and scatters contiguous row ranges
// into four token-major output buffers. This is used by Qwen3.5 hybrid
// qkv/gate/alpha/beta prepacking to replace four cuBLAS submissions.
CudaInt8RowwiseBatchedMatmulIntoResult
int8_rowwise_batched_matmul_f32_device_scale_scatter4_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales,
    std::uint64_t rows, std::uint64_t cols, const DeviceBuffer& input_values,
    const DeviceBuffer& input_scales, std::uint64_t batch, std::uint64_t first_rows,
    std::uint64_t second_rows, std::uint64_t third_rows, std::uint64_t fourth_rows,
    DeviceBuffer& first_output, DeviceBuffer& second_output, DeviceBuffer& third_output,
    DeviceBuffer& fourth_output, DeviceBuffer& accumulator_workspace);

// Three-output W8 prefill projection used by standard-attention Q/K/V packing.
CudaInt8RowwiseBatchedMatmulIntoResult
int8_rowwise_batched_matmul_f32_device_scale_scatter3_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales,
    std::uint64_t rows, std::uint64_t cols, const DeviceBuffer& input_values,
    const DeviceBuffer& input_scales, std::uint64_t batch, std::uint64_t first_rows,
    std::uint64_t second_rows, std::uint64_t third_rows, DeviceBuffer& first_output,
    DeviceBuffer& second_output, DeviceBuffer& third_output, DeviceBuffer& accumulator_workspace);

// Two-output form for FFN gate/up projections. The packed matrix is
// [gate_rows, up_rows] and both outputs retain the token-major contract.
CudaInt8RowwiseBatchedMatmulIntoResult
int8_rowwise_batched_matmul_f32_device_scale_scatter2_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales,
    std::uint64_t rows, std::uint64_t cols, const DeviceBuffer& input_values,
    const DeviceBuffer& input_scales, std::uint64_t batch, std::uint64_t first_rows,
    std::uint64_t second_rows, DeviceBuffer& first_output, DeviceBuffer& second_output,
    DeviceBuffer& accumulator_workspace);

// W8-only prefill FFN path. Runs packed gate/up GEMM and directly postscales,
// applies SiLU*up, and quantizes to token-wise INT8 without gate/up F32 output.
CudaInt8RowwiseBatchedMatmulIntoResult
int8_rowwise_batched_matmul_f32_device_scale_scatter2_silu_quantize_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales,
    std::uint64_t rows, std::uint64_t cols, const DeviceBuffer& input_values,
    const DeviceBuffer& input_scales, std::uint64_t batch, std::uint64_t first_rows,
    std::uint64_t second_rows, DeviceBuffer& fused_output, DeviceBuffer& fused_scales,
    DeviceBuffer& accumulator_workspace);

CudaInt8RowwiseBatchedRowExtractIntoResult int8_rowwise_extract_rows_f32_device_into(
    const DeviceBuffer& weight_values, const DeviceBuffer& row_scales,
    std::uint64_t rows, std::uint64_t cols, const DeviceBuffer& row_indices,
    std::uint64_t batch, DeviceBuffer& output);

CudaInt8RowwiseDualMatvecIntoResult int8_rowwise_dual_matvec_f32_device_into(
    const DeviceBuffer& first_weight_values, const DeviceBuffer& first_row_scales,
    const DeviceBuffer& second_weight_values, const DeviceBuffer& second_row_scales,
    std::uint64_t rows, std::uint64_t cols, const DeviceBuffer& input_values, float input_scale,
    DeviceBuffer& first_output, DeviceBuffer& second_output, std::size_t output_limit);

// Uses the positive F32 scale stored in input_scale_device[0] without a host round trip.
CudaInt8RowwiseDualMatvecIntoResult int8_rowwise_dual_matvec_f32_device_scale_into(
    const DeviceBuffer& first_weight_values, const DeviceBuffer& first_row_scales,
    const DeviceBuffer& second_weight_values, const DeviceBuffer& second_row_scales,
    std::uint64_t rows, std::uint64_t cols, const DeviceBuffer& input_values,
    const DeviceBuffer& input_scale_device, DeviceBuffer& first_output, DeviceBuffer& second_output,
    std::size_t output_limit);

// W8-only fused gate/up -> SiLU candidate. Packed W4 buffers are rejected so
// the existing mixed-format FFN path remains the fallback for W6.
CudaInt8RowwiseDualMatvecSiluIntoResult
int8_rowwise_dual_matvec_silu_f32_device_scale_into(
    const DeviceBuffer& first_weight_values, const DeviceBuffer& first_row_scales,
    const DeviceBuffer& second_weight_values, const DeviceBuffer& second_row_scales,
    std::uint64_t rows, std::uint64_t cols, const DeviceBuffer& input_values,
    const DeviceBuffer& input_scale_device, DeviceBuffer& fused_output,
    DeviceBuffer& partials, std::size_t output_limit);

// W8-only fused gate/up -> SiLU candidate that publishes the activation max
// directly to a device scalar. The following quantizer can consume that scalar
// without launching a separate partial-reduction kernel.
CudaInt8RowwiseDualMatvecSiluIntoResult
int8_rowwise_dual_matvec_silu_f32_device_scale_max_abs_into(
    const DeviceBuffer& first_weight_values, const DeviceBuffer& first_row_scales,
    const DeviceBuffer& second_weight_values, const DeviceBuffer& second_row_scales,
    std::uint64_t rows, std::uint64_t cols, const DeviceBuffer& input_values,
    const DeviceBuffer& input_scale_device, DeviceBuffer& fused_output,
    DeviceBuffer& max_abs, std::size_t output_limit);

// Fuses two rowwise projections with a shared activation when the second
// projection covers a prefix of the first projection's rows.
CudaInt8RowwisePrefixDualMatvecIntoResult int8_rowwise_prefix_dual_matvec_f32_device_scale_into(
    const DeviceBuffer& first_weight_values, const DeviceBuffer& first_row_scales,
    std::uint64_t first_rows, const DeviceBuffer& second_weight_values,
    const DeviceBuffer& second_row_scales, std::uint64_t second_rows, std::uint64_t cols,
    const DeviceBuffer& input_values, const DeviceBuffer& input_scale_device,
    DeviceBuffer& first_output, DeviceBuffer& second_output);

// W8-only four-output prefix projection.  Packed W4 buffers are intentionally
// rejected so callers can retain their existing mixed-format fallback.
CudaInt8RowwiseQuadPrefixMatvecIntoResult
int8_rowwise_quad_prefix_matvec_f32_device_scale_into(
    const DeviceBuffer& first_weight_values, const DeviceBuffer& first_row_scales,
    std::uint64_t first_rows, const DeviceBuffer& second_weight_values,
    const DeviceBuffer& second_row_scales, std::uint64_t second_rows,
    const DeviceBuffer& third_weight_values, const DeviceBuffer& third_row_scales,
    std::uint64_t third_rows, const DeviceBuffer& fourth_weight_values,
    const DeviceBuffer& fourth_row_scales, std::uint64_t fourth_rows, std::uint64_t cols,
    const DeviceBuffer& input_values, const DeviceBuffer& input_scale_device,
    DeviceBuffer& first_output, DeviceBuffer& second_output, DeviceBuffer& third_output,
    DeviceBuffer& fourth_output);

// Fuses standard-attention Q and K/V projections when all three weights share
// the same INT8 activation width. Q may have more rows than K and V.
CudaInt8RowwiseQkvMatvecIntoResult int8_rowwise_qkv_matvec_f32_device_scale_into(
    const DeviceBuffer& q_weight_values, const DeviceBuffer& q_row_scales, std::uint64_t q_rows,
    const DeviceBuffer& k_weight_values, const DeviceBuffer& k_row_scales,
    const DeviceBuffer& v_weight_values, const DeviceBuffer& v_row_scales, std::uint64_t kv_rows,
    std::uint64_t cols, const DeviceBuffer& input_values, const DeviceBuffer& input_scale_device,
    DeviceBuffer& q_output, DeviceBuffer& k_output, DeviceBuffer& v_output);

}  // namespace cubulate::cuda
