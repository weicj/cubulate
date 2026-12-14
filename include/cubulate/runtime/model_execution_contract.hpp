#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "cubulate/model/model_ir.hpp"
#include "cubulate/runtime/kv_cache_plan.hpp"
#include "cubulate/runtime/quantization_contract.hpp"

namespace cubulate::runtime {

// The execution contract is the single derived input shared by a loader,
// planner and executor.  It deliberately contains no source-format handles,
// CUDA objects, or request state.  A caller can therefore cache and compare it
// without reopening GGUF metadata or re-inferring KV/quantization policy.
struct ModelExecutionContractOptions {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  KvCachePlanOptions kv_cache_options{};
  bool require_supported_quantization{};

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
};

struct ModelExecutionContract {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::string architecture;
  std::uint64_t model_hash{};
  bool quantization_declared{};
  bool quantization_lowering_supported{true};
  std::optional<ExecutionQuantSpec> execution_quantization;
  std::string quantization_identity;
  std::string quantization_diagnostic;
  KvCachePlan kv_cache;

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
};

// Converts a validated ModelSpec into the immutable runtime-facing contract.
// Unsupported source-native quantization remains observable and fail-closed
// when require_supported_quantization is set.
[[nodiscard]] ModelExecutionContract lower_model_execution_contract(
    const cubulate::model::ModelSpec& model,
    ModelExecutionContractOptions options = {},
    std::string path = {});

}  // namespace cubulate::runtime
