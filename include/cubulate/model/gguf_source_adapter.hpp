#pragma once

#include "cubulate/gguf/types.hpp"
#include "cubulate/model/architecture_adapter.hpp"

namespace cubulate::model {

// Converts GGUF's typed metadata/tensor headers into the format-neutral source
// view consumed by architecture adapters.  No model-family or backend logic is
// allowed in this conversion layer.
[[nodiscard]] SourceModelView make_source_model_view(const cubulate::gguf::ModelInfo& info);

}  // namespace cubulate::model
