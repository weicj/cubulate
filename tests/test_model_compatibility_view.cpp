#include "cubulate/model/model_compatibility_view.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace {

using cubulate::model::BlockKind;
using cubulate::model::BlockSpec;
using cubulate::model::DataType;
using cubulate::model::ModelSpec;
using cubulate::model::ModelSpecCompatibilityView;
using cubulate::model::ShapeDim;
using cubulate::model::StateSlotKind;
using cubulate::model::StateSlotSpec;
using cubulate::model::TensorBinding;
using cubulate::model::TensorRole;

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

ModelSpec make_spec() {
  ModelSpec spec;
  spec.architecture = "fixture";
  spec.layer_count = 3;
  spec.state.slots.push_back(StateSlotSpec{
      "layer.0.recurrent", StateSlotKind::Recurrent,
      {{ShapeDim::named("batch"), ShapeDim::constant(4), ShapeDim::constant(128),
        ShapeDim::constant(512)}},
      DataType::F16, false, 0, false, true});
  spec.state.slots.push_back(StateSlotSpec{
      "layer.0.conv", StateSlotKind::Convolution,
      {{ShapeDim::named("batch"), ShapeDim::constant(1024), ShapeDim::constant(4)}},
      DataType::F16, false, 0, false, true});
  spec.blocks = {
      BlockSpec{0, BlockKind::Hybrid, 2, 1, 4, 4, false, {}, {}},
      BlockSpec{1, BlockKind::Attention, 2, 1, 4, 4, true, {}, {}},
      BlockSpec{2, BlockKind::Hybrid, 2, 1, 4, 4, true, {}, {}},
  };
  spec.blocks[0].tensors = {
      TensorBinding{TensorRole::SsmAlpha, "blk.0.ssm_alpha.weight",
                    {{ShapeDim::constant(8), ShapeDim::constant(512)}}, DataType::I8, 0, false},
      TensorBinding{TensorRole::Auxiliary, "blk.0.ssm_a", {{ShapeDim::constant(8)}},
                    DataType::F32, 0, false},
  };
  return spec;
}

void test_view_exposes_semantic_block_facts() {
  const auto spec = make_spec();
  const ModelSpecCompatibilityView view(spec);
  expect(view.architecture() == "fixture", "compatibility view lost architecture");
  expect(view.layer_count() == 3, "compatibility view lost layer count");
  expect(view.layer(0).valid(), "compatibility view rejected valid layer");
  expect(view.is_hybrid_layer(0), "hybrid block was not recognized");
  expect(!view.is_hybrid_layer(1), "attention block was classified as hybrid");
  expect(!view.is_hybrid_layer(2), "KV-backed hybrid block was classified as hybrid");
  expect(!view.layer(3).valid(), "out-of-range layer returned a block");
  expect(!view.is_hybrid_layer(3), "out-of-range layer was classified as hybrid");
  const auto layer = view.layer(0);
  expect(layer.state_dimension("recurrent", 2) == 128,
         "compatibility view lost recurrent state dimension");
  expect(layer.state_dimension("conv", 2) == 4,
         "compatibility view lost convolution state dimension");
  const auto* alpha = layer.tensor("ssm_alpha.weight");
  expect(alpha != nullptr && alpha->source_name == "blk.0.ssm_alpha.weight",
         "compatibility view did not resolve semantic tensor binding");
  const auto* ssm_a = layer.tensor("ssm_a");
  expect(ssm_a != nullptr && ssm_a->dtype == cubulate::model::DataType::F32,
         "compatibility view did not resolve auxiliary tensor binding");
}

}  // namespace

int main() {
  try {
    test_view_exposes_semantic_block_facts();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Model compatibility view test failed: " << error.what() << "\n";
    return 1;
  }
}
