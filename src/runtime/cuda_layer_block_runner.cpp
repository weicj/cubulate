#include "cubulate/runtime/cuda_layer_block_runner.hpp"

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "cubulate/gguf/reader.hpp"

namespace cubulate::runtime {
namespace {

LayerExecutionPlan build_model_layer_execution_plan(const LoadedCudaModel& model,
                                                    std::uint64_t layer_index) {
  if (model.model_spec.has_value()) {
    return build_layer_execution_plan(model.weight_bindings, *model.model_spec, layer_index);
  }
  return build_layer_execution_plan(model.weight_bindings, layer_index);
}

std::string default_gate_tensor_name(std::uint64_t layer_index) {
  return "blk." + std::to_string(layer_index) + ".ffn_gate.weight";
}

std::string default_up_tensor_name(std::uint64_t layer_index) {
  return "blk." + std::to_string(layer_index) + ".ffn_up.weight";
}

std::string default_down_tensor_name(std::uint64_t layer_index) {
  return "blk." + std::to_string(layer_index) + ".ffn_down.weight";
}

std::string default_q_tensor_name(std::uint64_t layer_index) {
  return "blk." + std::to_string(layer_index) + ".attn_q.weight";
}

std::string default_k_tensor_name(std::uint64_t layer_index) {
  return "blk." + std::to_string(layer_index) + ".attn_k.weight";
}

std::string default_v_tensor_name(std::uint64_t layer_index) {
  return "blk." + std::to_string(layer_index) + ".attn_v.weight";
}

std::string default_output_tensor_name(std::uint64_t layer_index) {
  return "blk." + std::to_string(layer_index) + ".attn_output.weight";
}

bool same_options(const CudaLayerFfnBlockOptions& left, const CudaLayerFfnBlockOptions& right) {
  return left.layer_index == right.layer_index && left.norm_tensor_name == right.norm_tensor_name &&
         left.epsilon == right.epsilon;
}

bool same_options(const CudaLayerShortconvOptions& left, const CudaLayerShortconvOptions& right) {
  return left.layer_index == right.layer_index;
}

bool same_w6_precision_policy(const CudaW6PrecisionPolicy& left,
                              const CudaW6PrecisionPolicy& right) noexcept {
  return left.name == right.name && left.source == right.source &&
         left.manifest_path == right.manifest_path &&
         left.ffn_gate_up_weight_bits == right.ffn_gate_up_weight_bits &&
         left.ffn_down_weight_bits == right.ffn_down_weight_bits;
}

bool same_options(const CudaInt8FfnOptions& left, const CudaInt8FfnOptions& right) {
  return left.model_path == right.model_path && left.device_index == right.device_index &&
         left.layer_index == right.layer_index && left.gate_tensor_name == right.gate_tensor_name &&
         left.up_tensor_name == right.up_tensor_name &&
         left.down_tensor_name == right.down_tensor_name &&
         left.int8_repack_cache_path == right.int8_repack_cache_path &&
         left.int8_repack_cache_required == right.int8_repack_cache_required &&
         left.int8_weight_bits == right.int8_weight_bits &&
         same_w6_precision_policy(left.w6_precision_policy, right.w6_precision_policy);
}

bool same_options(const CudaInt8AttentionQkvOptions& left,
                  const CudaInt8AttentionQkvOptions& right) {
  return left.model_path == right.model_path && left.device_index == right.device_index &&
         left.layer_index == right.layer_index &&
         left.attention_q_effective_size == right.attention_q_effective_size &&
         left.q_projection_packed_gate == right.q_projection_packed_gate &&
         left.q_tensor_name == right.q_tensor_name && left.k_tensor_name == right.k_tensor_name &&
         left.v_tensor_name == right.v_tensor_name &&
         left.int8_repack_cache_path == right.int8_repack_cache_path &&
         left.int8_repack_cache_required == right.int8_repack_cache_required &&
         left.int8_weight_bits == right.int8_weight_bits &&
         same_w6_precision_policy(left.w6_precision_policy, right.w6_precision_policy);
}

bool same_options(const CudaInt8AttentionOutputOptions& left,
                  const CudaInt8AttentionOutputOptions& right) {
  return left.model_path == right.model_path && left.device_index == right.device_index &&
         left.layer_index == right.layer_index && left.attention_q_size == right.attention_q_size &&
         left.output_tensor_name == right.output_tensor_name &&
         left.int8_repack_cache_path == right.int8_repack_cache_path &&
         left.int8_repack_cache_required == right.int8_repack_cache_required &&
         left.int8_weight_bits == right.int8_weight_bits &&
         same_w6_precision_policy(left.w6_precision_policy, right.w6_precision_policy);
}

}  // namespace

CudaLayerBlockRunner::CudaLayerBlockRunner(const LoadedCudaModel& model,
                                           const cubulate::gguf::ModelInfo* model_info)
    : model_(&model), model_info_(model_info) {
  if (model.options.device_index < 0) {
    throw std::runtime_error("CUDA layer block runner requires a non-negative device index");
  }
}

void CudaLayerBlockRunner::rebind(const LoadedCudaModel& model,
                                  const cubulate::gguf::ModelInfo* model_info) {
  if (model.options.device_index < 0) {
    throw std::runtime_error("CUDA layer block runner requires a non-negative device index");
  }

  // These executors retain a pointer to LoadedCudaModel. The INT8 executors
  // and their weight cache own device state, so they remain valid after the
  // session model moves and preserve session-prepare prewarming.
  ffn_block_executors_.clear();
  shortconv_executors_.clear();
  model_ = &model;
  model_info_ = model_info;
  owned_model_info_.reset();
}

const LoadedCudaModel& CudaLayerBlockRunner::model() const noexcept { return *model_; }

CudaLayerBlockRunnerStats CudaLayerBlockRunner::stats() const noexcept {
  auto stats = stats_;
  stats.cached_executor_count = ffn_block_executors_.size() + shortconv_executors_.size() +
                                int8_ffn_executors_.size() + int8_attention_qkv_executors_.size() +
                                int8_attention_output_executors_.size();
  stats.cached_int8_weight_count = int8_weight_cache_.size();
  stats.cached_int8_weight_value_bytes = 0;
  stats.cached_int8_weight_row_scale_bytes = 0;
  for (const auto& entry : int8_weight_cache_) {
    if (entry.state == nullptr) {
      continue;
    }
    stats.cached_int8_weight_value_bytes += entry.state->weight_value_bytes;
    stats.cached_int8_weight_row_scale_bytes += entry.state->row_scale_bytes;
  }
  stats.cached_int8_weight_total_bytes =
      stats.cached_int8_weight_value_bytes + stats.cached_int8_weight_row_scale_bytes;
  return stats;
}

CudaLayerFfnBlockExecutor& CudaLayerBlockRunner::ffn_block_executor(
    const CudaLayerFfnBlockOptions& options) {
  if (model_ == nullptr) {
    throw std::runtime_error("CUDA layer block runner has no loaded model");
  }
  auto normalized = normalized_options(options);
  for (auto& entry : ffn_block_executors_) {
    if (same_options(entry.options, normalized)) {
      ++stats_.executor_hit_count;
      return *entry.executor;
    }
  }

  FfnBlockExecutorEntry entry;
  entry.options = normalized;
  entry.executor = std::make_unique<CudaLayerFfnBlockExecutor>(*model_, normalized);
  ffn_block_executors_.push_back(std::move(entry));
  ++stats_.executor_create_count;
  return *ffn_block_executors_.back().executor;
}

CudaLayerShortconvExecutor& CudaLayerBlockRunner::shortconv_executor(
    const CudaLayerShortconvOptions& options) {
  if (model_ == nullptr) {
    throw std::runtime_error("CUDA layer block runner has no loaded model");
  }
  for (auto& entry : shortconv_executors_) {
    if (same_options(entry.options, options)) {
      ++stats_.executor_hit_count;
      return *entry.executor;
    }
  }

  ShortconvExecutorEntry entry;
  entry.options = options;
  entry.executor = std::make_unique<CudaLayerShortconvExecutor>(*model_, options);
  shortconv_executors_.push_back(std::move(entry));
  ++stats_.executor_create_count;
  return *shortconv_executors_.back().executor;
}

CudaInt8FfnExecutor& CudaLayerBlockRunner::int8_ffn_executor(const CudaInt8FfnOptions& options) {
  if (model_ == nullptr) {
    throw std::runtime_error("CUDA layer block runner has no loaded model");
  }
  auto normalized = normalized_options(options);
  for (auto& entry : int8_ffn_executors_) {
    if (same_options(entry.options, normalized)) {
      ++stats_.executor_hit_count;
      return *entry.executor;
    }
  }

  Int8FfnExecutorEntry entry;
  entry.options = normalized;
  Int8WeightCacheKey gate_key{normalized.model_path,
                              normalized.device_index,
                              normalized.gate_tensor_name,
                              normalized.int8_repack_cache_path,
                              normalized.int8_repack_cache_required,
                              normalized.int8_weight_bits,
                              normalized.w6_precision_policy};
  Int8WeightCacheKey up_key{normalized.model_path,
                            normalized.device_index,
                            normalized.up_tensor_name,
                            normalized.int8_repack_cache_path,
                            normalized.int8_repack_cache_required,
                            normalized.int8_weight_bits,
                            normalized.w6_precision_policy};
  Int8WeightCacheKey down_key{normalized.model_path,
                              normalized.device_index,
                              normalized.down_tensor_name,
                              normalized.int8_repack_cache_path,
                              normalized.int8_repack_cache_required,
                              normalized.int8_weight_bits,
                              normalized.w6_precision_policy};
  entry.executor = std::make_unique<CudaInt8FfnExecutor>(
      normalized, int8_weight(gate_key, "CUDA INT8 FFN gate"),
      int8_weight(up_key, "CUDA INT8 FFN up"), int8_weight(down_key, "CUDA INT8 FFN down"));
  int8_ffn_executors_.push_back(std::move(entry));
  ++stats_.executor_create_count;
  return *int8_ffn_executors_.back().executor;
}

CudaInt8AttentionQkvExecutor& CudaLayerBlockRunner::int8_attention_qkv_executor(
    const CudaInt8AttentionQkvOptions& options) {
  if (model_ == nullptr) {
    throw std::runtime_error("CUDA layer block runner has no loaded model");
  }
  auto normalized = normalized_options(options);
  for (auto& entry : int8_attention_qkv_executors_) {
    if (same_options(entry.options, normalized)) {
      ++stats_.executor_hit_count;
      return *entry.executor;
    }
  }

  Int8AttentionQkvExecutorEntry entry;
  entry.options = normalized;
  Int8WeightCacheKey q_key{normalized.model_path,
                           normalized.device_index,
                           normalized.q_tensor_name,
                           normalized.int8_repack_cache_path,
                           normalized.int8_repack_cache_required,
                           normalized.int8_weight_bits,
                           normalized.w6_precision_policy};
  Int8WeightCacheKey k_key{normalized.model_path,
                           normalized.device_index,
                           normalized.k_tensor_name,
                           normalized.int8_repack_cache_path,
                           normalized.int8_repack_cache_required,
                           normalized.int8_weight_bits,
                           normalized.w6_precision_policy};
  Int8WeightCacheKey v_key{normalized.model_path,
                           normalized.device_index,
                           normalized.v_tensor_name,
                           normalized.int8_repack_cache_path,
                           normalized.int8_repack_cache_required,
                           normalized.int8_weight_bits,
                           normalized.w6_precision_policy};
  entry.executor = std::make_unique<CudaInt8AttentionQkvExecutor>(
      normalized, int8_weight(q_key, "CUDA INT8 attention Q"),
      int8_weight(k_key, "CUDA INT8 attention K"), int8_weight(v_key, "CUDA INT8 attention V"));
  int8_attention_qkv_executors_.push_back(std::move(entry));
  ++stats_.executor_create_count;
  return *int8_attention_qkv_executors_.back().executor;
}

CudaInt8AttentionOutputExecutor& CudaLayerBlockRunner::int8_attention_output_executor(
    const CudaInt8AttentionOutputOptions& options) {
  if (model_ == nullptr) {
    throw std::runtime_error("CUDA layer block runner has no loaded model");
  }
  auto normalized = normalized_options(options);
  for (auto& entry : int8_attention_output_executors_) {
    if (same_options(entry.options, normalized)) {
      ++stats_.executor_hit_count;
      return *entry.executor;
    }
  }

  Int8AttentionOutputExecutorEntry entry;
  entry.options = normalized;
  Int8WeightCacheKey output_key{normalized.model_path,
                                normalized.device_index,
                                normalized.output_tensor_name,
                                normalized.int8_repack_cache_path,
                                normalized.int8_repack_cache_required,
                                normalized.int8_weight_bits,
                                normalized.w6_precision_policy};
  entry.executor = std::make_unique<CudaInt8AttentionOutputExecutor>(
      normalized, int8_weight(output_key, "CUDA INT8 attention output"));
  int8_attention_output_executors_.push_back(std::move(entry));
  ++stats_.executor_create_count;
  return *int8_attention_output_executors_.back().executor;
}

CudaLayerFfnBlockExecutionResult CudaLayerBlockRunner::run_ffn_block(
    const CudaLayerFfnBlockOptions& options, const cubulate::cuda::DeviceBuffer& residual_input,
    cubulate::cuda::DeviceBuffer& residual_output) {
  return ffn_block_executor(options).run(residual_input, residual_output);
}

CudaLayerShortconvExecutionResult CudaLayerBlockRunner::run_shortconv(
    const CudaLayerShortconvOptions& options, const cubulate::cuda::DeviceBuffer& hidden) {
  return shortconv_executor(options).run(hidden);
}

CudaLayerFfnBlockOptions CudaLayerBlockRunner::normalized_options(
    const CudaLayerFfnBlockOptions& options) const {
  if (options.epsilon <= 0.0F || !std::isfinite(options.epsilon)) {
    throw std::runtime_error(
        "CUDA layer block runner FFN block epsilon must be finite and greater "
        "than zero");
  }

  auto normalized = options;
  if (model_ == nullptr) {
    throw std::runtime_error("CUDA layer block runner has no loaded model");
  }
  const auto plan = build_model_layer_execution_plan(*model_, normalized.layer_index);
  normalized.norm_tensor_name =
      resolve_layer_ffn_norm_tensor_name(plan, normalized.norm_tensor_name);
  return normalized;
}

CudaInt8FfnOptions CudaLayerBlockRunner::normalized_options(
    const CudaInt8FfnOptions& options) const {
  auto normalized = options;
  if (normalized.model_path.empty()) {
    if (model_ == nullptr || model_->plan.path.empty()) {
      throw std::runtime_error("CUDA layer block runner INT8 FFN requires a non-empty model path");
    }
    normalized.model_path = model_->plan.path;
  }
  if (normalized.gate_tensor_name.empty()) {
    normalized.gate_tensor_name = default_gate_tensor_name(normalized.layer_index);
  }
  if (normalized.up_tensor_name.empty()) {
    normalized.up_tensor_name = default_up_tensor_name(normalized.layer_index);
  }
  if (normalized.down_tensor_name.empty()) {
    normalized.down_tensor_name = default_down_tensor_name(normalized.layer_index);
  }
  if (model_ != nullptr) {
    if (normalized.int8_repack_cache_path.empty()) {
      normalized.int8_repack_cache_path = model_->options.int8_repack_cache_path;
    }
    normalized.int8_repack_cache_required =
        normalized.int8_repack_cache_required || model_->options.int8_repack_cache_required;
    normalized.int8_weight_bits = model_->options.int8_weight_bits;
    normalized.w6_precision_policy = model_->options.w6_precision_policy;
  }
  return normalized;
}

CudaInt8AttentionQkvOptions CudaLayerBlockRunner::normalized_options(
    const CudaInt8AttentionQkvOptions& options) const {
  auto normalized = options;
  if (normalized.model_path.empty()) {
    if (model_ == nullptr || model_->plan.path.empty()) {
      throw std::runtime_error(
          "CUDA layer block runner INT8 attention QKV requires a non-empty model path");
    }
    normalized.model_path = model_->plan.path;
  }
  if (normalized.q_tensor_name.empty()) {
    normalized.q_tensor_name = default_q_tensor_name(normalized.layer_index);
  }
  if (normalized.k_tensor_name.empty()) {
    normalized.k_tensor_name = default_k_tensor_name(normalized.layer_index);
  }
  if (normalized.v_tensor_name.empty()) {
    normalized.v_tensor_name = default_v_tensor_name(normalized.layer_index);
  }
  if (model_ != nullptr) {
    if (normalized.int8_repack_cache_path.empty()) {
      normalized.int8_repack_cache_path = model_->options.int8_repack_cache_path;
    }
    normalized.int8_repack_cache_required =
        normalized.int8_repack_cache_required || model_->options.int8_repack_cache_required;
    normalized.int8_weight_bits = model_->options.int8_weight_bits;
    normalized.w6_precision_policy = model_->options.w6_precision_policy;
  }
  return normalized;
}

CudaInt8AttentionOutputOptions CudaLayerBlockRunner::normalized_options(
    const CudaInt8AttentionOutputOptions& options) const {
  auto normalized = options;
  if (normalized.model_path.empty()) {
    if (model_ == nullptr || model_->plan.path.empty()) {
      throw std::runtime_error(
          "CUDA layer block runner INT8 attention output requires a non-empty model path");
    }
    normalized.model_path = model_->plan.path;
  }
  if (normalized.output_tensor_name.empty()) {
    normalized.output_tensor_name = default_output_tensor_name(normalized.layer_index);
  }
  if (model_ != nullptr) {
    if (normalized.int8_repack_cache_path.empty()) {
      normalized.int8_repack_cache_path = model_->options.int8_repack_cache_path;
    }
    normalized.int8_repack_cache_required =
        normalized.int8_repack_cache_required || model_->options.int8_repack_cache_required;
    normalized.int8_weight_bits = model_->options.int8_weight_bits;
    normalized.w6_precision_policy = model_->options.w6_precision_policy;
  }
  return normalized;
}

const cubulate::gguf::ModelInfo& CudaLayerBlockRunner::model_info() {
  if (model_info_ != nullptr && !model_info_->path.empty() && !model_info_->tensors.empty()) {
    return *model_info_;
  }
  if (owned_model_info_ == nullptr) {
    if (model_ == nullptr) {
      throw std::runtime_error("CUDA layer block runner has no loaded model");
    }
    const auto& model_path =
        !model_->plan.path.empty() ? model_->plan.path : model_->options.model_path;
    if (model_path.empty()) {
      throw std::runtime_error(
          "CUDA layer block runner INT8 weight cache requires a non-empty model path");
    }
    cubulate::gguf::Reader reader;
    owned_model_info_ = std::make_unique<cubulate::gguf::ModelInfo>(reader.read(model_path));
  }
  return *owned_model_info_;
}

std::shared_ptr<const CudaInt8RowwiseWeightDeviceState> CudaLayerBlockRunner::int8_weight(
    const Int8WeightCacheKey& key, const std::string& context) {
  for (const auto& entry : int8_weight_cache_) {
    if (entry.key.model_path == key.model_path && entry.key.device_index == key.device_index &&
        entry.key.tensor_name == key.tensor_name &&
        entry.key.int8_repack_cache_path == key.int8_repack_cache_path &&
        entry.key.int8_repack_cache_required == key.int8_repack_cache_required &&
        entry.key.int8_weight_bits == key.int8_weight_bits &&
        same_w6_precision_policy(entry.key.w6_precision_policy, key.w6_precision_policy)) {
      ++stats_.int8_weight_hit_count;
      return entry.state;
    }
  }

  CudaInt8RowwiseWeightLoadOptions options;
  options.model_path = key.model_path;
  options.tensor_name = key.tensor_name;
  options.int8_repack_cache_path = key.int8_repack_cache_path;
  options.int8_repack_cache_required = key.int8_repack_cache_required;
  options.int8_weight_bits = key.int8_weight_bits;
  options.w6_precision_policy = key.w6_precision_policy;
  options.device_index = key.device_index;
  options.context = context;

  Int8WeightCacheEntry entry;
  entry.key = key;
  entry.state = std::make_shared<CudaInt8RowwiseWeightDeviceState>(
      load_cuda_int8_rowwise_weight_device_state(model_info(), options));
  int8_weight_cache_.push_back(entry);
  ++stats_.int8_weight_create_count;
  return int8_weight_cache_.back().state;
}

}  // namespace cubulate::runtime
