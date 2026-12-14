#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "cubulate/gguf/types.hpp"
#include "cubulate/runtime/model_plan.hpp"

namespace cubulate::runtime {

struct TensorCatalogEntry {
  std::size_t index{};
  std::string name;
  std::string type_name;
  std::vector<std::uint64_t> dimensions;
  std::uint32_t ggml_type{};
  std::uint64_t absolute_offset{};
  std::uint64_t physical_size{};
  std::optional<std::uint64_t> logical_size;
  std::uint64_t padding_size{};
  std::uint64_t planned_size{};
  bool gpu_resident{};
  bool cuda_resident{};
  std::optional<std::uint64_t> layer_index;
  std::string role;
};

struct TensorLayerView {
  std::optional<std::uint64_t> layer_index;
  std::vector<std::size_t> tensor_indices;
  std::uint64_t physical_bytes{};
  std::uint64_t logical_bytes{};
  std::uint64_t planned_bytes{};
  std::uint64_t cuda_resident_bytes{};
  std::size_t cuda_resident_count{};
};

struct TensorCatalog {
  std::string path;
  std::string architecture;
  std::size_t tensor_count{};
  std::size_t named_tensor_count{};
  std::size_t duplicate_name_count{};
  std::size_t layer_count{};
  std::size_t unlayered_tensor_count{};
  std::size_t cuda_resident_tensor_count{};
  std::uint64_t physical_bytes_total{};
  std::uint64_t logical_bytes_total{};
  std::uint64_t planned_bytes_total{};
  std::uint64_t cuda_resident_bytes_total{};
  std::vector<TensorCatalogEntry> tensors;
  std::vector<TensorLayerView> layers;
  std::unordered_map<std::string, std::size_t> name_to_index;
};

TensorCatalog build_tensor_catalog(const cubulate::gguf::ModelInfo& info);
TensorCatalog build_tensor_catalog(const ModelPlan& plan);
TensorCatalog build_tensor_catalog(const ModelPlan& plan,
                                   const std::vector<std::string>& cuda_resident_names);

const TensorCatalogEntry* find_tensor(const TensorCatalog& catalog, const std::string& name);

}  // namespace cubulate::runtime
