#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "cubulate/gguf/types.hpp"

namespace cubulate::runtime {

struct TensorPlan {
  std::string name;
  std::string type_name;
  std::vector<std::uint64_t> dimensions;
  std::uint64_t absolute_offset{};
  std::uint64_t physical_size{};
  std::optional<std::uint64_t> logical_size;
  std::uint64_t padding_size{};
  std::uint64_t planned_size{};
  bool gpu_resident{};
};

struct ModelPlan {
  std::string path;
  std::string architecture;
  std::string model_name;
  std::string block_count_key;
  bool block_count_ready{};
  std::uint64_t block_count{};
  std::uint64_t file_size{};
  std::uint32_t gguf_version{};
  std::uint64_t tensor_data_offset{};
  std::uint64_t metadata_count{};
  std::uint64_t tensor_count{};
  std::uint64_t tensor_bytes_total{};
  std::uint64_t physical_tensor_bytes_total{};
  std::uint64_t logical_tensor_bytes_total{};
  std::size_t unknown_logical_size_tensors{};
  std::uint64_t gpu_budget_bytes{};
  std::uint64_t planned_gpu_bytes{};
  std::uint64_t planned_cpu_bytes{};
  std::size_t planned_gpu_tensor_count{};
  std::vector<TensorPlan> tensors;
};

ModelPlan build_model_plan(const cubulate::gguf::ModelInfo& info, std::uint64_t gpu_budget_bytes);

// Keeps the original model accounting intact while excluding selected tensors
// from raw GGUF CUDA residency.  Cache-backed execution weights use this to
// leave the raw-GPU budget available for tensors that have no execution-cache
// representation, such as Qwen3.5 F32 SSM auxiliaries.
ModelPlan build_model_plan(
    const cubulate::gguf::ModelInfo& info, std::uint64_t gpu_budget_bytes,
    const std::unordered_set<std::string>& raw_gpu_residency_excluded_tensor_names);

}  // namespace cubulate::runtime
