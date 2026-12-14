#include "cubulate/runtime/weight_binding.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include "cubulate/runtime/cuda_model_loader.hpp"
#include "cubulate/runtime/int8_repack_cache.hpp"

namespace cubulate::runtime {
namespace {

void add_bytes(std::uint64_t& target, std::uint64_t value, const std::string& context) {
  if (value > std::numeric_limits<std::uint64_t>::max() - target) {
    throw std::runtime_error(context + " overflow");
  }
  target += value;
}

}  // namespace

WeightBindingTable build_weight_binding_table(const LoadedCudaModel& model) {
  std::unordered_map<std::string, std::size_t> loaded_by_name;
  loaded_by_name.reserve(model.loaded_tensors.size());
  for (std::size_t i = 0; i < model.loaded_tensors.size(); ++i) {
    const auto& tensor = model.loaded_tensors[i];
    if (!tensor.plan.name.empty()) {
      loaded_by_name.emplace(tensor.plan.name, i);
    }
  }

  WeightBindingTable table;
  table.path = model.catalog.path;
  table.architecture = model.catalog.architecture;
  table.ready = true;
  table.tensor_count = model.catalog.tensor_count;
  table.cuda_resident_tensor_count = model.catalog.cuda_resident_tensor_count;
  table.planned_bytes_total = model.catalog.planned_bytes_total;
  table.entries.reserve(model.catalog.tensors.size());
  table.name_to_binding.reserve(model.catalog.name_to_index.size());

  std::unordered_map<std::string, std::uint64_t> cache_backed_rank2_bytes;
  if (model.options.cache_backed_execution_weights) {
    const auto cache_catalog = inspect_int8_repack_cache_catalog(
        model.model_info, model.options.model_path, model.options.int8_repack_cache_path,
        model.options.int8_repack_cache_required);
    cache_backed_rank2_bytes.reserve(cache_catalog.tensors.size());
    for (const auto& tensor : cache_catalog.tensors) {
      if (tensor.dimensions.size() == 2) {
        cache_backed_rank2_bytes.emplace(tensor.tensor_name, tensor.repacked_total_bytes);
      }
    }
  }

  for (const auto& catalog_entry : model.catalog.tensors) {
    WeightBindingEntry binding;
    binding.catalog_index = catalog_entry.index;
    binding.name = catalog_entry.name;
    binding.type_name = catalog_entry.type_name;
    binding.dimensions = catalog_entry.dimensions;
    binding.layer_index = catalog_entry.layer_index;
    binding.role = catalog_entry.role;
    binding.planned_bytes = catalog_entry.planned_size;
    binding.cuda_resident = catalog_entry.cuda_resident;

    if (const auto cache_backed = cache_backed_rank2_bytes.find(catalog_entry.name);
        cache_backed != cache_backed_rank2_bytes.end()) {
      binding.cache_backed_execution = true;
      binding.cache_backed_execution_bytes = cache_backed->second;
      binding.bound = true;
      ++table.cache_backed_execution_weight_count;
      add_bytes(table.cache_backed_execution_bytes_total, binding.cache_backed_execution_bytes,
                "cache-backed execution weight bytes");
    }

    const auto found = loaded_by_name.find(catalog_entry.name);
    if (found != loaded_by_name.end()) {
      const auto loaded_index = found->second;
      const auto& loaded_tensor = model.loaded_tensors.at(loaded_index);
      binding.bound = binding.bound || loaded_tensor.buffer != nullptr;
      binding.loaded_tensor_index = loaded_index;
      binding.uploaded_bytes = loaded_tensor.stats.uploaded_bytes;
      if (loaded_tensor.buffer != nullptr) {
        binding.device_index = loaded_tensor.buffer->device_index();
        binding.buffer_bytes = static_cast<std::uint64_t>(loaded_tensor.buffer->size_bytes());
      }
      if (loaded_tensor.buffer != nullptr) {
        ++table.bound_weight_count;
        add_bytes(table.bound_bytes_total, binding.buffer_bytes, "bound weight bytes");
        add_bytes(table.uploaded_bytes_total, binding.uploaded_bytes,
                  "bound weight uploaded bytes");
      }
    }

    if (binding.cache_backed_execution &&
        (found == loaded_by_name.end() ||
         model.loaded_tensors.at(found->second).buffer == nullptr)) {
      ++table.bound_weight_count;
    }

    if (catalog_entry.cuda_resident && !binding.bound) {
      ++table.missing_weight_count;
    }

    if (!binding.name.empty()) {
      table.name_to_binding.emplace(binding.name, table.entries.size());
    }
    table.entries.push_back(std::move(binding));
  }

  return table;
}

const WeightBindingEntry* find_weight_binding(const WeightBindingTable& bindings,
                                              const std::string& name) {
  const auto found = bindings.name_to_binding.find(name);
  if (found == bindings.name_to_binding.end()) {
    return nullptr;
  }
  if (found->second >= bindings.entries.size()) {
    return nullptr;
  }
  return &bindings.entries[found->second];
}

std::vector<const WeightBindingEntry*> select_weight_bindings(
    const WeightBindingTable& bindings, std::size_t limit,
    const std::optional<std::uint64_t>& layer_filter, const std::string& tensor_name) {
  std::vector<const WeightBindingEntry*> selected;
  if (!tensor_name.empty()) {
    if (const auto* binding = find_weight_binding(bindings, tensor_name)) {
      selected.push_back(binding);
    }
    return selected;
  }

  selected.reserve(std::min(limit, bindings.entries.size()));
  for (const auto& binding : bindings.entries) {
    if (layer_filter.has_value() &&
        (!binding.layer_index.has_value() || *binding.layer_index != *layer_filter)) {
      continue;
    }
    selected.push_back(&binding);
    if (selected.size() >= limit) {
      break;
    }
  }
  return selected;
}

}  // namespace cubulate::runtime
