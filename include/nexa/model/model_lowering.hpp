#pragma once

#include <optional>

#include "nexa/model/architecture_adapter.hpp"

namespace nexa::model {

// Lowers a format-neutral source view through the registered architecture
// adapters. Adapter selection and ambiguity handling live here so loaders,
// planners, and frontends cannot silently develop different model semantics.
[[nodiscard]] std::optional<ModelSpec> lower_source_model(const SourceModelView& source);

}  // namespace nexa::model
