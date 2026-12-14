#include "cubulate/runtime/tensor_catalog.hpp"

#include <algorithm>
#include <charconv>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace cubulate::runtime {
namespace {

std::string strip_summary_quotes(const std::string& summary) {
  if (summary.size() >= 2 && summary.front() == '"' && summary.back() == '"') {
    return summary.substr(1, summary.size() - 2);
  }
  return summary;
}

std::string metadata_value(const cubulate::gguf::ModelInfo& info, const std::string& key) {
  for (const auto& entry : info.metadata) {
    if (entry.key == key) {
      return strip_summary_quotes(entry.summary);
    }
  }
  return {};
}

void add_bytes(std::uint64_t& target, std::uint64_t value, const std::string& context) {
  if (value > std::numeric_limits<std::uint64_t>::max() - target) {
    throw std::runtime_error(context + " overflow");
  }
  target += value;
}

std::optional<std::uint64_t> parse_layer_index(std::string_view name) {
  constexpr std::string_view kPrefix = "blk.";
  if (name.rfind(kPrefix, 0) != 0) {
    return std::nullopt;
  }

  name.remove_prefix(kPrefix.size());
  const auto dot = name.find('.');
  if (dot == std::string_view::npos || dot == 0) {
    return std::nullopt;
  }

  std::uint64_t layer_index = 0;
  const auto* begin = name.data();
  const auto* end = name.data() + dot;
  const auto result = std::from_chars(begin, end, layer_index);
  if (result.ec != std::errc{} || result.ptr != end) {
    return std::nullopt;
  }
  return layer_index;
}

std::string parse_role(std::string_view name) {
  const auto layer_index = parse_layer_index(name);
  if (layer_index.has_value()) {
    const auto first_dot = name.find('.');
    if (first_dot == std::string_view::npos) {
      return {};
    }
    const auto second_dot = name.find('.', first_dot + 1);
    if (second_dot == std::string_view::npos || second_dot + 1 >= name.size()) {
      return {};
    }
    return std::string(name.substr(second_dot + 1));
  }

  const auto dot = name.find('.');
  if (dot == std::string_view::npos) {
    return std::string(name);
  }
  return std::string(name.substr(0, dot));
}

TensorCatalogEntry entry_from_tensor(const cubulate::gguf::TensorInfo& tensor, std::size_t index,
                                     bool cuda_resident) {
  TensorCatalogEntry entry;
  entry.index = index;
  entry.name = tensor.name;
  entry.type_name = cubulate::gguf::ggml_type_name(tensor.ggml_type);
  entry.dimensions = tensor.dimensions;
  entry.ggml_type = tensor.ggml_type;
  entry.absolute_offset = tensor.absolute_offset;
  entry.physical_size = tensor.physical_size;
  entry.logical_size = tensor.logical_size;
  entry.padding_size = tensor.padding_size;
  entry.planned_size = tensor.logical_size.value_or(tensor.physical_size);
  entry.gpu_resident = false;
  entry.cuda_resident = cuda_resident;
  entry.layer_index = parse_layer_index(tensor.name);
  entry.role = parse_role(tensor.name);
  return entry;
}

TensorCatalogEntry entry_from_plan(const TensorPlan& tensor, std::size_t index,
                                   bool cuda_resident) {
  TensorCatalogEntry entry;
  entry.index = index;
  entry.name = tensor.name;
  entry.type_name = tensor.type_name;
  entry.dimensions = tensor.dimensions;
  entry.absolute_offset = tensor.absolute_offset;
  entry.physical_size = tensor.physical_size;
  entry.logical_size = tensor.logical_size;
  entry.padding_size = tensor.padding_size;
  entry.planned_size = tensor.planned_size;
  entry.gpu_resident = tensor.gpu_resident;
  entry.cuda_resident = cuda_resident;
  entry.layer_index = parse_layer_index(tensor.name);
  entry.role = parse_role(tensor.name);
  return entry;
}

void finalize_catalog(TensorCatalog& catalog) {
  std::unordered_map<std::uint64_t, std::size_t> layer_to_view;
  std::optional<std::size_t> unlayered_view;

  for (const auto& entry : catalog.tensors) {
    if (!entry.name.empty()) {
      ++catalog.named_tensor_count;
      const auto insert_result = catalog.name_to_index.emplace(entry.name, entry.index);
      if (!insert_result.second) {
        ++catalog.duplicate_name_count;
      }
    }

    add_bytes(catalog.physical_bytes_total, entry.physical_size, "tensor catalog physical bytes");
    add_bytes(catalog.planned_bytes_total, entry.planned_size, "tensor catalog planned bytes");
    if (entry.logical_size.has_value()) {
      add_bytes(catalog.logical_bytes_total, *entry.logical_size, "tensor catalog logical bytes");
    }
    if (entry.cuda_resident) {
      ++catalog.cuda_resident_tensor_count;
      add_bytes(catalog.cuda_resident_bytes_total, entry.planned_size,
                "tensor catalog CUDA resident bytes");
    }

    std::size_t view_index = 0;
    if (entry.layer_index.has_value()) {
      const auto [iterator, inserted] =
          layer_to_view.emplace(*entry.layer_index, catalog.layers.size());
      if (inserted) {
        TensorLayerView view;
        view.layer_index = entry.layer_index;
        catalog.layers.push_back(std::move(view));
      }
      view_index = iterator->second;
    } else {
      ++catalog.unlayered_tensor_count;
      if (!unlayered_view.has_value()) {
        TensorLayerView view;
        view.layer_index = std::nullopt;
        catalog.layers.push_back(std::move(view));
        unlayered_view = catalog.layers.size() - 1;
      }
      view_index = *unlayered_view;
    }

    auto& view = catalog.layers.at(view_index);
    view.tensor_indices.push_back(entry.index);
    add_bytes(view.physical_bytes, entry.physical_size, "tensor layer physical bytes");
    add_bytes(view.planned_bytes, entry.planned_size, "tensor layer planned bytes");
    if (entry.logical_size.has_value()) {
      add_bytes(view.logical_bytes, *entry.logical_size, "tensor layer logical bytes");
    }
    if (entry.cuda_resident) {
      ++view.cuda_resident_count;
      add_bytes(view.cuda_resident_bytes, entry.planned_size, "tensor layer CUDA resident bytes");
    }
  }

  std::sort(catalog.layers.begin(), catalog.layers.end(), [](const auto& left, const auto& right) {
    if (left.layer_index.has_value() != right.layer_index.has_value()) {
      return left.layer_index.has_value();
    }
    if (!left.layer_index.has_value()) {
      return false;
    }
    return *left.layer_index < *right.layer_index;
  });

  catalog.layer_count =
      std::count_if(catalog.layers.begin(), catalog.layers.end(),
                    [](const auto& view) { return view.layer_index.has_value(); });
}

}  // namespace

TensorCatalog build_tensor_catalog(const cubulate::gguf::ModelInfo& info) {
  TensorCatalog catalog;
  catalog.path = info.path.string();
  catalog.architecture = metadata_value(info, "general.architecture");
  catalog.tensor_count = info.tensors.size();
  catalog.tensors.reserve(info.tensors.size());
  catalog.name_to_index.reserve(info.tensors.size());

  for (std::size_t i = 0; i < info.tensors.size(); ++i) {
    catalog.tensors.push_back(entry_from_tensor(info.tensors[i], i, false));
  }

  finalize_catalog(catalog);
  return catalog;
}

TensorCatalog build_tensor_catalog(const ModelPlan& plan) { return build_tensor_catalog(plan, {}); }

TensorCatalog build_tensor_catalog(const ModelPlan& plan,
                                   const std::vector<std::string>& cuda_resident_names) {
  std::unordered_set<std::string> resident_names;
  resident_names.reserve(cuda_resident_names.size());
  for (const auto& name : cuda_resident_names) {
    resident_names.insert(name);
  }

  TensorCatalog catalog;
  catalog.path = plan.path;
  catalog.architecture = plan.architecture;
  catalog.tensor_count = plan.tensors.size();
  catalog.tensors.reserve(plan.tensors.size());
  catalog.name_to_index.reserve(plan.tensors.size());

  for (std::size_t i = 0; i < plan.tensors.size(); ++i) {
    const auto& tensor = plan.tensors[i];
    catalog.tensors.push_back(entry_from_plan(tensor, i, resident_names.contains(tensor.name)));
  }

  finalize_catalog(catalog);
  return catalog;
}

const TensorCatalogEntry* find_tensor(const TensorCatalog& catalog, const std::string& name) {
  const auto found = catalog.name_to_index.find(name);
  if (found == catalog.name_to_index.end()) {
    return nullptr;
  }
  if (found->second >= catalog.tensors.size()) {
    return nullptr;
  }
  return &catalog.tensors[found->second];
}

}  // namespace cubulate::runtime
