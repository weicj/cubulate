#include "cubulate/model/gguf_source_adapter.hpp"

#include <iomanip>
#include <sstream>
#include <string>

namespace cubulate::model {
namespace {

std::string metadata_value(const cubulate::gguf::MetadataEntry& entry) {
  if (entry.value_string.has_value()) {
    return *entry.value_string;
  }
  if (entry.value_uint.has_value()) {
    return std::to_string(*entry.value_uint);
  }
  if (entry.value_int.has_value()) {
    return std::to_string(*entry.value_int);
  }
  if (entry.value_float.has_value()) {
    std::ostringstream output;
    output << std::setprecision(17) << *entry.value_float;
    return output.str();
  }
  if (entry.array_count.has_value()) {
    return std::to_string(*entry.array_count);
  }
  return {};
}

}  // namespace

SourceModelView make_source_model_view(const cubulate::gguf::ModelInfo& info) {
  SourceModelView source;
  source.format = "gguf";
  source.identifier = info.path.string();
  source.metadata.reserve(info.metadata.size());
  for (const auto& entry : info.metadata) {
    SourceMetadataView metadata;
    metadata.key = entry.key;
    metadata.value = metadata_value(entry);
    metadata.integer_values = entry.value_int_array;
    metadata.unsigned_integer_values = entry.value_uint_array;
    source.metadata.push_back(std::move(metadata));
  }

  source.tensors.reserve(info.tensors.size());
  for (const auto& tensor : info.tensors) {
    SourceTensorView view;
    view.name = tensor.name;
    view.dimensions = tensor.dimensions;
    view.data_type = cubulate::gguf::ggml_type_name(tensor.ggml_type);
    source.tensors.push_back(std::move(view));
  }
  return source;
}

}  // namespace cubulate::model
