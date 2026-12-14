#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "cubulate/runtime/cuda_model_loader.hpp"

namespace cubulate::runtime {

enum class CudaSequenceExecutionContractKind {
  LegacyShortconvFfn,
  SessionDecodeStandardBlock,
  SessionDecodeQwen35Hybrid,
  SessionDecodeAutoRoute,
};

const char* cuda_sequence_execution_contract_kind_name(
    CudaSequenceExecutionContractKind kind);

struct CudaSequenceLayerContractDiagnostic {
  std::uint64_t layer_index{};
  std::uint64_t hidden_size{};
  std::uint64_t ffn_intermediate_size{};
  std::uint64_t shortconv_projection_size{};
  std::uint64_t shortconv_channel_size{};
  std::uint64_t shortconv_kernel_size{};
  bool binding_ready{};
  bool hidden_size_ready{};
  bool has_norm{};
  bool norm_shape_ready{};
  bool has_attention{};
  bool attention_shape_ready{};
  bool has_shortconv{};
  bool shortconv_shape_ready{};
  bool has_ffn{};
  bool ffn_shape_ready{};
  CudaSequenceExecutionContractKind execution_contract_kind{
      CudaSequenceExecutionContractKind::LegacyShortconvFfn};
  bool executable{};
  std::string reason;
};

struct CudaSequenceExecutableRangePlan {
  CudaSequenceExecutionContractKind execution_contract_kind{
      CudaSequenceExecutionContractKind::LegacyShortconvFfn};
  std::vector<CudaSequenceLayerContractDiagnostic> layer_contracts;
  std::uint64_t model_block_count{};
  std::uint64_t layer_start{};
  std::uint64_t requested_layer_end_exclusive{};
  std::size_t requested_layer_count{};
  std::size_t executable_layer_count{};
  std::uint64_t executable_layer_end_exclusive{};
  std::optional<std::uint64_t> first_unexecutable_layer_index;
  std::string first_unexecutable_layer_reason;
  bool layer_range_valid{};
  bool all_requested_layers_executable{};
};

struct CudaSequenceLayerCountResolution {
  CudaSequenceExecutionContractKind execution_contract_kind{
      CudaSequenceExecutionContractKind::LegacyShortconvFfn};
  std::string requested_layer_count;
  std::string layer_count_source{"cli"};
  std::size_t resolved_layer_count{};
  CudaSequenceExecutableRangePlan executable_range;
  CudaSequenceExecutableRangePlan layer_contract_range;
};

CudaSequenceLayerContractDiagnostic build_cuda_sequence_layer_contract_diagnostic(
    const LoadedCudaModel& model, std::uint64_t layer_index,
    CudaSequenceExecutionContractKind execution_contract_kind =
        CudaSequenceExecutionContractKind::LegacyShortconvFfn);

CudaSequenceExecutableRangePlan plan_cuda_sequence_executable_range(
    const LoadedCudaModel& model, std::uint64_t layer_start,
    std::size_t requested_layer_count, const std::string& context,
    CudaSequenceExecutionContractKind execution_contract_kind =
        CudaSequenceExecutionContractKind::LegacyShortconvFfn);

CudaSequenceLayerCountResolution resolve_cuda_sequence_layer_count(
    const LoadedCudaModel& model, std::uint64_t layer_start,
    const std::string& requested_layer_count, const std::string& context,
    CudaSequenceExecutionContractKind execution_contract_kind =
        CudaSequenceExecutionContractKind::LegacyShortconvFfn);

}  // namespace cubulate::runtime
