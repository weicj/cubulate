#include "cubulate/model/model_lowering.hpp"

#include <stdexcept>

namespace cubulate::model {

std::optional<ModelSpec> lower_source_model(const SourceModelView& source) {
  const auto registry = ArchitectureAdapterRegistry::with_builtin_adapters();
  const auto probe = registry.probe(source);
  if (probe.ambiguous) {
    throw std::invalid_argument(
        "source model matched multiple architecture adapters at the winning confidence");
  }
  if (!probe.matched()) {
    return std::nullopt;
  }
  return probe.adapter->build_model_spec(source);
}

}  // namespace cubulate::model
