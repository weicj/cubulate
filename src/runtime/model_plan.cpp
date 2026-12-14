#include "cubulate/runtime/model_plan.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace cubulate::runtime {
namespace {

std::string strip_summary_quotes(const std::string& summary) {
  if (summary.size() >= 2 && summary.front() == '"' && summary.back() == '"') {
    return summary.substr(1, summary.size() - 2);
  }
  return summary;
}

std::string metadata_value(const cubulate::gguf::ModelInfo& info, const std::string& key) {
  for (const auto& entry : info.metadata) {
    if (entry.key == key) {
      return strip_summary_quotes(entry.summary);
    }
  }
  return {};
}

std::uint64_t metadata_uint(const cubulate::gguf::ModelInfo& info, const std::string& key) {
  for (const auto& entry : info.metadata) {
    if (entry.key != key) {
      continue;
    }
    if (entry.value_uint.has_value()) {
      return *entry.value_uint;
    }
    if (entry.value_int.has_value() && *entry.value_int >= 0) {
      return static_cast<std::uint64_t>(*entry.value_int);
    }
  }
  return 0;
}

void add_bytes(std::uint64_t& target, std::uint64_t value, const std::string& context) {
  if (value > std::numeric_limits<std::uint64_t>::max() - target) {
    throw std::runtime_error(context + " overflow");
  }
  target += value;
}

int tensor_residency_priority(const std::string& name) {
  using namespace std::literals;
  const std::string_view tensor_name{name};
  if (tensor_name == "token_embd.weight"sv) {
    return 1000;
  }
  if (tensor_name == "output.weight"sv) {
    return 990;
  }
  if (tensor_name == "output_norm.weight"sv) {
    return 980;
  }
  if (tensor_name.ends_with(".attn_output.weight"sv)) {
    return 970;
  }
  if (tensor_name.ends_with(".attn_norm.weight"sv)) {
    return 960;
  }
  if (tensor_name.ends_with(".ffn_norm.weight"sv) ||
      tensor_name.ends_with(".post_attention_norm.weight"sv) ||
      tensor_name.ends_with(".post_ffw_norm.weight"sv)) {
    return 955;
  }
  if (tensor_name.ends_with(".attn_q_norm.weight"sv) ||
      tensor_name.ends_with(".attn_k_norm.weight"sv)) {
    return 950;
  }
  if (tensor_name.ends_with(".attn_q.weight"sv) || tensor_name.ends_with(".attn_k.weight"sv) ||
      tensor_name.ends_with(".attn_v.weight"sv) || tensor_name.ends_with(".attn_qkv.weight"sv) ||
      tensor_name.ends_with(".ffn_gate.weight"sv) || tensor_name.ends_with(".ffn_up.weight"sv) ||
      tensor_name.ends_with(".ffn_down.weight"sv)) {
    return 100;
  }
  return 0;
}

}  // namespace

ModelPlan build_model_plan(const cubulate::gguf::ModelInfo& info, std::uint64_t gpu_budget_bytes) {
  static const std::unordered_set<std::string> kNoExcludedTensorNames;
  return build_model_plan(info, gpu_budget_bytes, kNoExcludedTensorNames);
}

ModelPlan build_model_plan(
    const cubulate::gguf::ModelInfo& info, std::uint64_t gpu_budget_bytes,
    const std::unordered_set<std::string>& raw_gpu_residency_excluded_tensor_names) {
  ModelPlan plan;
  plan.path = info.path.string();
  plan.architecture = metadata_value(info, "general.architecture");
  plan.model_name = metadata_value(info, "general.name");
  if (!plan.architecture.empty()) {
    plan.block_count_key = plan.architecture + ".block_count";
    plan.block_count = metadata_uint(info, plan.block_count_key);
    plan.block_count_ready = plan.block_count != 0;
  }
  plan.file_size = info.file_size;
  plan.gguf_version = info.version;
  plan.tensor_data_offset = info.tensor_data_offset;
  plan.metadata_count = info.metadata_count;
  plan.tensor_count = info.tensor_count;
  plan.gpu_budget_bytes = gpu_budget_bytes;
  plan.tensors.reserve(info.tensors.size());

  for (const auto& tensor : info.tensors) {
    const auto planned_size = tensor.logical_size.value_or(tensor.physical_size);
    add_bytes(plan.tensor_bytes_total, planned_size, "model planned tensor byte total");
    add_bytes(
        plan.physical_tensor_bytes_total, tensor.physical_size, "model physical tensor byte total");
    if (tensor.logical_size.has_value()) {
      add_bytes(plan.logical_tensor_bytes_total,
                *tensor.logical_size,
                "model logical tensor byte total");
    } else {
      ++plan.unknown_logical_size_tensors;
    }

    TensorPlan tensor_plan;
    tensor_plan.name = tensor.name;
    tensor_plan.type_name = cubulate::gguf::ggml_type_name(tensor.ggml_type);
    tensor_plan.dimensions = tensor.dimensions;
    tensor_plan.absolute_offset = tensor.absolute_offset;
    tensor_plan.physical_size = tensor.physical_size;
    tensor_plan.logical_size = tensor.logical_size;
    tensor_plan.padding_size = tensor.padding_size;
    tensor_plan.planned_size = planned_size;
    plan.tensors.push_back(std::move(tensor_plan));
  }

  if (gpu_budget_bytes > 0) {
    std::vector<std::size_t> residency_order(plan.tensors.size());
    std::iota(residency_order.begin(), residency_order.end(), std::size_t{0});
    std::stable_sort(residency_order.begin(), residency_order.end(),
                     [&](const std::size_t left, const std::size_t right) {
                       return tensor_residency_priority(plan.tensors[left].name) >
                              tensor_residency_priority(plan.tensors[right].name);
                     });

    for (const auto tensor_index : residency_order) {
      auto& tensor_plan = plan.tensors[tensor_index];
      if (raw_gpu_residency_excluded_tensor_names.contains(tensor_plan.name)) {
        continue;
      }
      if (tensor_plan.planned_size > gpu_budget_bytes - plan.planned_gpu_bytes) {
        continue;
      }
      tensor_plan.gpu_resident = true;
      plan.planned_gpu_bytes += tensor_plan.planned_size;
      ++plan.planned_gpu_tensor_count;
    }
  }

  plan.planned_cpu_bytes = plan.tensor_bytes_total - plan.planned_gpu_bytes;
  return plan;
}

}  // namespace cubulate::runtime
