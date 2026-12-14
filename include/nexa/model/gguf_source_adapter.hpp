#pragma once

#include "nexa/gguf/types.hpp"
#include "nexa/model/architecture_adapter.hpp"

namespace nexa::model {

// Converts GGUF's typed metadata/tensor headers into the format-neutral source
// view consumed by architecture adapters.  No model-family or backend logic is
// allowed in this conversion layer.
[[nodiscard]] SourceModelView make_source_model_view(const nexa::gguf::ModelInfo& info);

}  // namespace nexa::model
