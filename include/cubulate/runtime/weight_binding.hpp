#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace cubulate::runtime {

struct LoadedCudaModel;

struct WeightBindingEntry {
  std::size_t catalog_index{};
  std::string name;
  std::string type_name;
  std::vector<std::uint64_t> dimensions;
  std::optional<std::uint64_t> layer_index;
  std::string role;
  std::uint64_t planned_bytes{};
  bool cuda_resident{};
  bool bound{};
  bool cache_backed_execution{};
  std::uint64_t cache_backed_execution_bytes{};
  std::optional<std::size_t> loaded_tensor_index;
  int device_index{-1};
  std::uint64_t buffer_bytes{};
  std::uint64_t uploaded_bytes{};
};

struct WeightBindingTable {
  std::string path;
  std::string architecture;
  bool ready{};
  std::size_t tensor_count{};
  std::size_t cuda_resident_tensor_count{};
  std::size_t bound_weight_count{};
  std::size_t missing_weight_count{};
  std::size_t cache_backed_execution_weight_count{};
  std::uint64_t planned_bytes_total{};
  std::uint64_t bound_bytes_total{};
  std::uint64_t uploaded_bytes_total{};
  std::uint64_t cache_backed_execution_bytes_total{};
  std::vector<WeightBindingEntry> entries;
  std::unordered_map<std::string, std::size_t> name_to_binding;
};

WeightBindingTable build_weight_binding_table(const LoadedCudaModel& model);

const WeightBindingEntry* find_weight_binding(const WeightBindingTable& bindings,
                                              const std::string& name);

std::vector<const WeightBindingEntry*> select_weight_bindings(
    const WeightBindingTable& bindings, std::size_t limit,
    const std::optional<std::uint64_t>& layer_filter, const std::string& tensor_name);

}  // namespace cubulate::runtime
