#include "cubulate/model/model_compatibility_view.hpp"

#include <string>

namespace cubulate::model {

namespace {

bool ends_with(std::string_view value, std::string_view suffix) noexcept {
  return value.size() >= suffix.size() &&
         value.substr(value.size() - suffix.size()) == suffix;
}

std::uint64_t concrete_dimension(const Shape& shape, const std::size_t dimension) noexcept {
  if (dimension >= shape.dimensions.size() || shape.dimensions[dimension].symbolic) {
    return 0;
  }
  return shape.dimensions[dimension].value;
}

}  // namespace

const TensorBinding* ModelLayerCompatibilityView::tensor(const std::string_view suffix) const
    noexcept {
  if (!valid()) {
    return nullptr;
  }
  for (const auto& binding : block->tensors) {
    if (ends_with(binding.source_name, suffix)) {
      return &binding;
    }
  }
  return nullptr;
}

const StateSlotSpec* ModelLayerCompatibilityView::state(const std::string_view suffix) const
    noexcept {
  if (spec == nullptr) {
    return nullptr;
  }
  const auto prefix = "layer." + std::to_string(index) + ".";
  for (const auto& slot : spec->state.slots) {
    if (slot.name == suffix || slot.name == prefix + std::string(suffix)) {
      return &slot;
    }
  }
  return nullptr;
}

std::uint64_t ModelLayerCompatibilityView::state_dimension(const std::string_view suffix,
                                                            const std::size_t dimension) const
    noexcept {
  const auto* slot = state(suffix);
  return slot == nullptr ? 0 : concrete_dimension(slot->shape, dimension);
}

ModelLayerCompatibilityView ModelSpecCompatibilityView::layer(const std::uint64_t index) const
    noexcept {
  if (spec_ == nullptr || index >= spec_->blocks.size()) {
    return {};
  }
  return {&spec_->blocks[static_cast<std::size_t>(index)], spec_, index};
}

bool ModelSpecCompatibilityView::is_hybrid_layer(const std::uint64_t index) const noexcept {
  return layer(index).is_hybrid();
}

}  // namespace cubulate::model
