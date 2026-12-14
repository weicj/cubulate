#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

#include "cubulate/model/model_ir.hpp"

namespace cubulate::model {

// A read-only compatibility surface for legacy runtime code. It exposes
// semantic block facts from ModelSpec without exposing adapter or source
// format details to the runtime.
struct ModelLayerCompatibilityView {
  const BlockSpec* block = nullptr;
  const ModelSpec* spec = nullptr;
  std::uint64_t index = 0;

  [[nodiscard]] bool valid() const noexcept { return block != nullptr; }
  [[nodiscard]] bool is_hybrid() const noexcept {
    return valid() && block->kind == BlockKind::Hybrid && !block->has_key_value_state;
  }

  // These helpers deliberately expose only typed Model IR objects.  Legacy
  // runtime code can use the source name at the final binding boundary while
  // shape/state decisions stay independent of GGUF metadata keys.
  [[nodiscard]] const TensorBinding* tensor(std::string_view suffix) const noexcept;
  [[nodiscard]] const StateSlotSpec* state(std::string_view suffix) const noexcept;
  [[nodiscard]] std::uint64_t state_dimension(std::string_view suffix,
                                               std::size_t dimension) const noexcept;
};

class ModelSpecCompatibilityView {
 public:
  explicit ModelSpecCompatibilityView(const ModelSpec& spec) noexcept : spec_(&spec) {}

  [[nodiscard]] std::string_view architecture() const noexcept { return spec_->architecture; }
  [[nodiscard]] std::uint64_t layer_count() const noexcept { return spec_->layer_count; }
  [[nodiscard]] ModelLayerCompatibilityView layer(std::uint64_t index) const noexcept;
  [[nodiscard]] bool is_hybrid_layer(std::uint64_t index) const noexcept;

 private:
  const ModelSpec* spec_;
};

}  // namespace cubulate::model
