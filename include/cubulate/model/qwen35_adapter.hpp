#pragma once

#include "cubulate/model/architecture_adapter.hpp"

namespace cubulate::model {

class Qwen35ArchitectureAdapter final : public ArchitectureAdapter {
 public:
  AdapterMatch probe(const SourceModelView& source) const override;
  ModelSpec build_model_spec(const SourceModelView& source) const override;
};

}  // namespace cubulate::model
