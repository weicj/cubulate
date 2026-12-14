#pragma once

#include "nexa/model/architecture_adapter.hpp"

namespace nexa::model {

class Qwen35ArchitectureAdapter final : public ArchitectureAdapter {
 public:
  AdapterMatch probe(const SourceModelView& source) const override;
  ModelSpec build_model_spec(const SourceModelView& source) const override;
};

}  // namespace nexa::model
