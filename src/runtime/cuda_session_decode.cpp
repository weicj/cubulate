#include "cubulate/runtime/cuda_session_decode.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cubulate/cuda/attention.hpp"
#include "cubulate/cuda/activation.hpp"
#include "cubulate/cuda/device.hpp"
#include "cubulate/cuda/linear.hpp"
#include "cubulate/cuda/norm.hpp"
#include "cubulate/cuda/qwen35_hybrid.hpp"
#include "cubulate/cuda/softmax.hpp"
#include "cubulate/cuda/timing.hpp"
#include "cubulate/gguf/quantization.hpp"
#include "cubulate/model/model_compatibility_view.hpp"
#include "cubulate/runtime/cuda_layer_norm.hpp"
#include "cubulate/runtime/cuda_layer_residual.hpp"
#include "cubulate/runtime/cuda_layer_standard_block.hpp"
#include "cubulate/runtime/cuda_logits.hpp"
#include "cubulate/runtime/cuda_sequence_preflight.hpp"
#include "cubulate/runtime/cuda_session_layer_block.hpp"
#include "cubulate/runtime/int8_execution.hpp"
#include "cubulate/runtime/int8_repack_cache.hpp"
#include "cubulate/runtime/layer_execution_plan.hpp"
#include "cubulate/runtime/layer_shape_contract.hpp"

namespace cubulate::runtime {
namespace {

std::uint64_t checked_add_u64(std::uint64_t left, std::uint64_t right, const std::string& context) {
  if (right > std::numeric_limits<std::uint64_t>::max() - left) {
    throw std::runtime_error(context + " overflow");
  }
  return left + right;
}

std::uint64_t checked_multiply_u64(std::uint64_t left, std::uint64_t right,
                                   const std::string& context) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::runtime_error(context + " overflow");
  }
  return left * right;
}

std::size_t to_size(std::uint64_t value, const std::string& context) {
  if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error(context + " is too large for this platform");
  }
  return static_cast<std::size_t>(value);
}

double elapsed_ms_since(const std::chrono::steady_clock::time_point start,
                        const std::chrono::steady_clock::time_point now) {
  return std::chrono::duration<double, std::milli>(now - start).count();
}

void check_cuda(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(status));
  }
}

class ScopedCudaDevice {
 public:
  explicit ScopedCudaDevice(int target_device) {
    check_cuda(cudaGetDevice(&previous_device_), "cudaGetDevice continuation");
    if (previous_device_ != target_device) {
      check_cuda(cudaSetDevice(target_device), "cudaSetDevice continuation");
      switched_ = true;
    }
  }

  ~ScopedCudaDevice() {
    if (switched_) (void)cudaSetDevice(previous_device_);
  }

  ScopedCudaDevice(const ScopedCudaDevice&) = delete;
  ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;

 private:
  int previous_device_{};
  bool switched_{};
};

struct FastDecodeDeviceTiming {
  bool available{};
  double layer_sequence_elapsed_ms{};
  bool layer_breakdown_available{};
  double hybrid_layer_sequence_elapsed_ms{};
  double standard_layer_sequence_elapsed_ms{};
  double logits_projection_elapsed_ms{};
  bool greedy_argmax_timed{};
  double greedy_argmax_elapsed_ms{};
};

// This intentionally times only outer decode boundaries. It never enables the
// per-kernel profiling mode, so the fused asynchronous serving path stays intact.
class FastDecodeTimingEvents {
 public:
  FastDecodeTimingEvents(int device_index, bool enabled, bool layer_breakdown_enabled,
                         std::size_t layer_capacity)
      : enabled_(enabled), layer_breakdown_enabled_(enabled && layer_breakdown_enabled) {
    if (!enabled_) {
      return;
    }
    try {
      check_cuda(cudaGetDevice(&previous_device_), "cudaGetDevice fast decode timing");
      if (previous_device_ != device_index) {
        check_cuda(cudaSetDevice(device_index), "cudaSetDevice fast decode timing");
        switched_device_ = true;
      }
      check_cuda(cudaEventCreate(&layer_start_), "cudaEventCreate fast decode layer start");
      check_cuda(cudaEventCreate(&layer_stop_), "cudaEventCreate fast decode layer stop");
      check_cuda(cudaEventCreate(&logits_start_), "cudaEventCreate fast decode logits start");
      check_cuda(cudaEventCreate(&logits_stop_), "cudaEventCreate fast decode logits stop");
      check_cuda(cudaEventCreate(&selection_stop_), "cudaEventCreate fast decode selection stop");
      if (layer_breakdown_enabled_) {
        layer_segments_.resize(layer_capacity);
        for (auto& segment : layer_segments_) {
          check_cuda(cudaEventCreate(&segment.start), "cudaEventCreate fast decode layer segment start");
          check_cuda(cudaEventCreate(&segment.stop), "cudaEventCreate fast decode layer segment stop");
        }
      }
    } catch (...) {
      destroy_events();
      restore_device();
      throw;
    }
  }

  ~FastDecodeTimingEvents() {
    destroy_events();
    restore_device();
  }

  FastDecodeTimingEvents(const FastDecodeTimingEvents&) = delete;
  FastDecodeTimingEvents& operator=(const FastDecodeTimingEvents&) = delete;

  void begin_layer_sequence() {
    layer_segment_count_ = 0;
    record(layer_start_, "cudaEventRecord fast decode layer start");
  }
  void end_layer_sequence() { record(layer_stop_, "cudaEventRecord fast decode layer stop"); }
  void begin_logits_projection() { record(logits_start_, "cudaEventRecord fast decode logits start"); }
  void end_logits_projection() { record(logits_stop_, "cudaEventRecord fast decode logits stop"); }
  void end_token_selection() {
    record(selection_stop_, "cudaEventRecord fast decode selection stop");
  }

  void begin_layer_segment(bool hybrid) {
    if (!layer_breakdown_enabled_) {
      return;
    }
    if (layer_segment_count_ >= layer_segments_.size()) {
      throw std::runtime_error("fast decode layer timing exceeded the configured layer capacity");
    }
    auto& segment = layer_segments_[layer_segment_count_];
    segment.hybrid = hybrid;
    record(segment.start, "cudaEventRecord fast decode layer segment start");
  }

  void end_layer_segment() {
    if (!layer_breakdown_enabled_) {
      return;
    }
    if (layer_segment_count_ >= layer_segments_.size()) {
      throw std::runtime_error("fast decode layer timing ended without an active layer segment");
    }
    record(layer_segments_[layer_segment_count_].stop,
           "cudaEventRecord fast decode layer segment stop");
    ++layer_segment_count_;
  }

  [[nodiscard]] FastDecodeDeviceTiming finish(bool greedy_argmax_timed) const {
    FastDecodeDeviceTiming result;
    if (!enabled_) {
      return result;
    }
    // The subsequent D2H copy normally establishes this boundary already. Keep
    // the explicit event synchronization so the timing contract stays valid for
    // future selection implementations that do not copy from the default stream.
    check_cuda(cudaEventSynchronize(selection_stop_), "cudaEventSynchronize fast decode selection");
    result.available = true;
    result.layer_sequence_elapsed_ms = elapsed(layer_start_, layer_stop_);
    result.layer_breakdown_available = layer_breakdown_enabled_;
    if (layer_breakdown_enabled_) {
      for (std::size_t index = 0; index < layer_segment_count_; ++index) {
        const auto& segment = layer_segments_[index];
        const auto segment_elapsed_ms = elapsed(segment.start, segment.stop);
        if (segment.hybrid) {
          result.hybrid_layer_sequence_elapsed_ms += segment_elapsed_ms;
        } else {
          result.standard_layer_sequence_elapsed_ms += segment_elapsed_ms;
        }
      }
    }
    result.logits_projection_elapsed_ms = elapsed(logits_start_, logits_stop_);
    result.greedy_argmax_timed = greedy_argmax_timed;
    if (greedy_argmax_timed) {
      result.greedy_argmax_elapsed_ms = elapsed(logits_stop_, selection_stop_);
    }
    return result;
  }

 private:
  struct LayerSegmentEvents {
    cudaEvent_t start{};
    cudaEvent_t stop{};
    bool hybrid{};
  };

  static double elapsed(cudaEvent_t start, cudaEvent_t stop) {
    float elapsed_ms = 0.0F;
    check_cuda(cudaEventElapsedTime(&elapsed_ms, start, stop), "cudaEventElapsedTime fast decode");
    return static_cast<double>(elapsed_ms);
  }

  void record(cudaEvent_t event, const char* context) const {
    if (enabled_) {
      check_cuda(cudaEventRecord(event, cudaStreamPerThread), context);
    }
  }

  void destroy_events() noexcept {
    for (auto& segment : layer_segments_) {
      if (segment.stop != nullptr) {
        (void)cudaEventDestroy(segment.stop);
      }
      if (segment.start != nullptr) {
        (void)cudaEventDestroy(segment.start);
      }
    }
    layer_segments_.clear();
    if (selection_stop_ != nullptr) {
      (void)cudaEventDestroy(selection_stop_);
      selection_stop_ = nullptr;
    }
    if (logits_stop_ != nullptr) {
      (void)cudaEventDestroy(logits_stop_);
      logits_stop_ = nullptr;
    }
    if (logits_start_ != nullptr) {
      (void)cudaEventDestroy(logits_start_);
      logits_start_ = nullptr;
    }
    if (layer_stop_ != nullptr) {
      (void)cudaEventDestroy(layer_stop_);
      layer_stop_ = nullptr;
    }
    if (layer_start_ != nullptr) {
      (void)cudaEventDestroy(layer_start_);
      layer_start_ = nullptr;
    }
  }

  void restore_device() noexcept {
    if (switched_device_) {
      (void)cudaSetDevice(previous_device_);
      switched_device_ = false;
    }
  }

  bool enabled_{};
  bool layer_breakdown_enabled_{};
  std::size_t layer_segment_count_{};
  std::vector<LayerSegmentEvents> layer_segments_;
  int previous_device_{};
  bool switched_device_{};
  cudaEvent_t layer_start_{};
  cudaEvent_t layer_stop_{};
  cudaEvent_t logits_start_{};
  cudaEvent_t logits_stop_{};
  cudaEvent_t selection_stop_{};
};

std::shared_ptr<void> make_cuda_graph_exec_owner(cudaGraphExec_t graph_exec);

void copy_decode_hidden_to_workspace(const cubulate::cuda::DeviceBuffer& source,
                                     cubulate::cuda::DeviceBuffer& destination, std::size_t bytes) {
  if (source.device_index() != destination.device_index() || source.size_bytes() < bytes ||
      destination.size_bytes() < bytes) {
    throw std::runtime_error("CUDA session decode hidden workspace copy has incompatible buffers");
  }
  check_cuda(
      cudaMemcpyAsync(destination.data(), source.data(), bytes, cudaMemcpyDeviceToDevice,
                      cudaStreamPerThread),
      "cudaMemcpyAsync CUDA session decode hidden workspace");
}

void prepare_decode_hidden_workspace(const CudaSessionExecutionView& view,
                                     const cubulate::cuda::DeviceBuffer& hidden,
                                     std::uint64_t hidden_size) {
  view.validate();
  auto& session = view.shared();
  auto& request = view.request();
  const auto hidden_bytes = to_size(
      checked_multiply_u64(hidden_size, sizeof(float), "CUDA session decode hidden workspace"),
      "CUDA session decode hidden workspace");
  const auto needs_allocation = [&](const std::unique_ptr<cubulate::cuda::DeviceBuffer>& buffer) {
    return buffer == nullptr || buffer->device_index() != session.model.options.device_index ||
           buffer->size_bytes() != hidden_bytes;
  };
  if (needs_allocation(request.decode_hidden_input_buffer)) {
    request.decode_hidden_input_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
        hidden_bytes, session.model.options.device_index);
  }
  if (needs_allocation(request.decode_attention_residual_buffer)) {
    request.decode_attention_residual_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
        hidden_bytes, session.model.options.device_index);
  }
  if (needs_allocation(request.decode_residual_a_buffer)) {
    request.decode_residual_a_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
        hidden_bytes, session.model.options.device_index);
  }
  if (needs_allocation(request.decode_residual_b_buffer)) {
    request.decode_residual_b_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
        hidden_bytes, session.model.options.device_index);
  }
  copy_decode_hidden_to_workspace(hidden, *request.decode_hidden_input_buffer, hidden_bytes);
}

void prepare_decode_hidden_workspace(PreparedCudaSession& session,
                                     const cubulate::cuda::DeviceBuffer& hidden,
                                     std::uint64_t hidden_size) {
  prepare_decode_hidden_workspace(
      make_cuda_session_execution_view(session, session.request_context()), hidden, hidden_size);
}

constexpr std::string_view kDefaultOutputTensorName = "output.weight";
constexpr std::string_view kEmbeddingTensorFallbackName = "token_embd.weight";

std::uint64_t metadata_uint(const gguf::ModelInfo& info, const std::string& key,
                            std::uint64_t fallback = 0) {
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
  return fallback;
}

float metadata_float(const gguf::ModelInfo& info, const std::string& key, float fallback) {
  for (const auto& entry : info.metadata) {
    if (entry.key != key) continue;
    if (entry.value_float.has_value()) return static_cast<float>(*entry.value_float);
    if (entry.value_uint.has_value()) return static_cast<float>(*entry.value_uint);
    if (entry.value_int.has_value()) return static_cast<float>(*entry.value_int);
  }
  return fallback;
}

const gguf::TensorInfo* find_tensor_info_if_present(const gguf::ModelInfo& info,
                                                    const std::string& tensor_name) {
  const auto found = std::find_if(info.tensors.begin(), info.tensors.end(),
                                  [&](const auto& tensor) { return tensor.name == tensor_name; });
  return found == info.tensors.end() ? nullptr : &*found;
}

const gguf::TensorInfo& find_tensor_info_or_throw(const gguf::ModelInfo& info,
                                                  const std::string& tensor_name,
                                                  const std::string& context) {
  const auto* found = find_tensor_info_if_present(info, tensor_name);
  if (found == nullptr) {
    throw std::runtime_error(context + " could not find tensor in GGUF: " + tensor_name);
  }
  return *found;
}

const gguf::TensorInfo& find_output_tensor_info_or_throw(const gguf::ModelInfo& info,
                                                         const std::string& tensor_name,
                                                         const std::string& context) {
  if (const auto* tensor = find_tensor_info_if_present(info, tensor_name); tensor != nullptr) {
    return *tensor;
  }
  if (tensor_name == kDefaultOutputTensorName) {
    return find_tensor_info_or_throw(info, std::string(kEmbeddingTensorFallbackName), context);
  }
  throw std::runtime_error(context + " could not find output tensor: " + tensor_name);
}

std::vector<char> read_tensor_encoded_bytes(const gguf::ModelInfo& info,
                                            const gguf::TensorInfo& tensor, std::uint64_t bytes,
                                            const std::string& context) {
  const auto size = to_size(bytes, context + " encoded bytes");
  std::vector<char> data(size);
  std::ifstream input(info.path, std::ios::binary);
  if (!input) {
    throw std::runtime_error(context + " failed to open GGUF: " + info.path.string());
  }
  input.seekg(static_cast<std::streamoff>(tensor.absolute_offset));
  input.read(data.data(), static_cast<std::streamsize>(data.size()));
  if (!input) {
    throw std::runtime_error(context + " failed to read tensor bytes: " + tensor.name);
  }
  return data;
}

std::vector<float> load_f32_tensor_values_from_gguf(const gguf::ModelInfo& info,
                                                    const std::string& tensor_name,
                                                    std::uint64_t expected_count,
                                                    const std::string& context) {
  const auto& tensor = find_tensor_info_or_throw(info, tensor_name, context);
  const auto element_count = gguf::tensor_element_count(tensor.dimensions, tensor.name);
  if (expected_count != 0 && element_count != expected_count) {
    throw std::runtime_error(context + " tensor element count mismatch: " + tensor_name);
  }
  gguf::QuantContractRequest request;
  request.tensor_name = tensor.name;
  request.ggml_type = tensor.ggml_type;
  request.element_count = element_count;
  request.encoded_span_bytes = tensor.logical_size.value_or(tensor.physical_size);
  const auto contract = gguf::validate_quant_contract(request);
  if (!contract.ok) {
    throw std::runtime_error(context + " quant contract failed: " + contract.error);
  }
  const auto encoded =
      read_tensor_encoded_bytes(info, tensor, contract.required_encoded_bytes, context);
  const auto* bytes = reinterpret_cast<const std::uint8_t*>(encoded.data());
  const auto cpu_values = gguf::dequantize_to_f32(
      tensor.ggml_type, std::span<const std::uint8_t>(bytes, encoded.size()), element_count,
      to_size(element_count, context + " output limit"));
  if (!cpu_values.ok) {
    throw std::runtime_error(context + " CPU tensor decode failed: " + cpu_values.error);
  }
  return cpu_values.values;
}

const cubulate::cuda::DeviceBuffer* find_loaded_cuda_buffer_if_present(
    const LoadedCudaModel& model, const std::string& tensor_name) {
  const auto found = std::find_if(
      model.loaded_tensors.begin(), model.loaded_tensors.end(),
      [&](const auto& tensor) { return tensor.plan.name == tensor_name && tensor.buffer != nullptr; });
  return found == model.loaded_tensors.end() ? nullptr : found->buffer.get();
}

const cubulate::cuda::DeviceBuffer& resolve_f32_tensor_buffer(
    const PreparedCudaSession& session, const std::string& tensor_name,
    std::uint64_t expected_count, const std::string& context,
    std::unique_ptr<cubulate::cuda::DeviceBuffer>& owned_buffer) {
  const auto& tensor = find_tensor_info_or_throw(session.model_info, tensor_name, context);
  const auto element_count = gguf::tensor_element_count(tensor.dimensions, tensor.name);
  if (expected_count != 0 && element_count != expected_count) {
    throw std::runtime_error(context + " tensor element count mismatch: " + tensor_name);
  }
  if (tensor.ggml_type != 0) {
    throw std::runtime_error(context + " requires an F32 tensor: " + tensor_name);
  }

  if (const auto* resident = find_loaded_cuda_buffer_if_present(session.model, tensor_name);
      resident != nullptr) {
    const auto required_bytes = to_size(
        checked_multiply_u64(element_count, sizeof(float), context + " tensor bytes"),
        context + " tensor bytes");
    if (resident->size_bytes() < required_bytes) {
      throw std::runtime_error(context + " resident tensor buffer is too small: " + tensor_name);
    }
    return *resident;
  }

  if (session.model.options.require_no_execution_gguf_read) {
    throw std::runtime_error(context + " requires CUDA-resident auxiliary tensor: " + tensor_name);
  }
  const auto values = load_f32_tensor_values_from_gguf(session.model_info, tensor_name,
                                                        expected_count, context);
  owned_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(element_count, sizeof(float), context + " tensor bytes"),
              context + " tensor bytes"),
      session.model.options.device_index);
  owned_buffer->copy_from_host(values.data(), owned_buffer->size_bytes());
  return *owned_buffer;
}

bool is_qwen35_hybrid_layer(const gguf::ModelInfo& info, std::uint64_t layer_index) {
  if (metadata_uint(info, "qwen35.block_count") == 0) {
    return false;
  }
  const auto prefix = "blk." + std::to_string(layer_index) + ".";
  return find_tensor_info_if_present(info, prefix + "attn_qkv.weight") != nullptr &&
         find_tensor_info_if_present(info, prefix + "attn_k.weight") == nullptr &&
         find_tensor_info_if_present(info, prefix + "attn_v.weight") == nullptr;
}

bool is_model_hybrid_layer(const LoadedCudaModel& model, std::uint64_t layer_index) {
  // Recognized architectures expose semantic block topology through ModelSpec.
  // Keep the old tensor-name probe for synthetic/legacy models without an adapter.
  if (model.model_spec.has_value()) {
    const cubulate::model::ModelSpecCompatibilityView view(*model.model_spec);
    return view.is_hybrid_layer(layer_index);
  }
  return is_qwen35_hybrid_layer(model.model_info, layer_index);
}

CudaInt8RowwiseWeightDeviceState load_int8_rowwise_weight_device_state(
    const gguf::ModelInfo& info, const std::string& model_path,
    const std::string& requested_cache_path, bool cache_required, std::uint8_t int8_weight_bits,
    const CudaW6PrecisionPolicy& w6_precision_policy, int device_index,
    const std::string& tensor_name, std::uint64_t expected_rows,
    std::uint64_t expected_cols, const std::string& context) {
  CudaInt8RowwiseWeightLoadOptions options;
  options.model_path = model_path;
  options.tensor_name = tensor_name;
  options.int8_repack_cache_path = requested_cache_path;
  options.int8_repack_cache_required = cache_required;
  options.int8_weight_bits = int8_weight_bits;
  options.w6_precision_policy = w6_precision_policy;
  options.device_index = device_index;
  options.expected_rows = expected_rows;
  options.expected_cols = expected_cols;
  options.context = context;
  return load_cuda_int8_rowwise_weight_device_state(info, options);
}

std::string combined_source(std::string_view first, std::string_view second, std::string_view third,
                            std::string_view fourth, std::string_view fifth) {
  if (first == second && second == third && third == fourth && fourth == fifth) {
    return std::string(first);
  }
  return "mixed_nxi8_cache_gguf_repacked_cuda";
}

std::string first_non_empty_path(std::string_view first, std::string_view second,
                                 std::string_view third, std::string_view fourth,
                                 std::string_view fifth) {
  if (!first.empty()) {
    return std::string(first);
  }
  if (!second.empty()) {
    return std::string(second);
  }
  if (!third.empty()) {
    return std::string(third);
  }
  if (!fourth.empty()) {
    return std::string(fourth);
  }
  return std::string(fifth);
}

struct ExecutionTensorCoverage {
  std::unordered_set<std::string> all;
  std::unordered_set<std::string> cache_backed;
  std::unordered_set<std::string> gguf_fallback;
};

std::vector<std::string> sorted_string_set(const std::unordered_set<std::string>& values) {
  std::vector<std::string> sorted(values.begin(), values.end());
  std::sort(sorted.begin(), sorted.end());
  return sorted;
}

template <typename TensorState>
void add_execution_tensor(ExecutionTensorCoverage& coverage, const TensorState& tensor) {
  if (tensor.tensor_name.empty()) {
    return;
  }
  coverage.all.insert(tensor.tensor_name);
  if (tensor.int8_repack_cache_used || tensor.source == "nxi8_cache_cuda") {
    coverage.cache_backed.insert(tensor.tensor_name);
  } else {
    coverage.gguf_fallback.insert(tensor.tensor_name);
  }
}

void assign_execution_tensor_coverage(CudaSessionGreedyDecodeLayerStep& step,
                                      const ExecutionTensorCoverage& coverage) {
  step.execution_weight_tensor_names = sorted_string_set(coverage.all);
  step.execution_cache_backed_tensor_names = sorted_string_set(coverage.cache_backed);
  step.execution_gguf_fallback_tensor_names = sorted_string_set(coverage.gguf_fallback);
}

void add_output_weight_execution_tensor(CudaSessionGreedyDecodeLayerStep& step,
                                        const CudaHiddenLogitsResult& logits) {
  if (!logits.output_weight_int8_runtime_ready || logits.output_tensor_name.empty()) {
    return;
  }

  ExecutionTensorCoverage coverage;
  coverage.all.insert(step.execution_weight_tensor_names.begin(),
                      step.execution_weight_tensor_names.end());
  coverage.cache_backed.insert(step.execution_cache_backed_tensor_names.begin(),
                               step.execution_cache_backed_tensor_names.end());
  coverage.gguf_fallback.insert(step.execution_gguf_fallback_tensor_names.begin(),
                                step.execution_gguf_fallback_tensor_names.end());

  struct OutputTensorState {
    std::string tensor_name;
    std::string source;
    bool int8_repack_cache_used{};
  };

  OutputTensorState output_state;
  output_state.tensor_name = logits.output_tensor_name;
  output_state.source = logits.output_weight_source;
  output_state.int8_repack_cache_used = logits.output_weight_int8_repack_cache_used;
  add_execution_tensor(coverage, output_state);
  assign_execution_tensor_coverage(step, coverage);
}

void accumulate_execution_tensor_coverage(ExecutionTensorCoverage& coverage,
                                          const CudaSessionGreedyDecodeLayerStep& step) {
  coverage.all.insert(step.execution_weight_tensor_names.begin(),
                      step.execution_weight_tensor_names.end());
  coverage.cache_backed.insert(step.execution_cache_backed_tensor_names.begin(),
                               step.execution_cache_backed_tensor_names.end());
  coverage.gguf_fallback.insert(step.execution_gguf_fallback_tensor_names.begin(),
                                step.execution_gguf_fallback_tensor_names.end());
}

void finalize_execution_tensor_coverage(CudaSessionGreedyDecodeResult& result) {
  ExecutionTensorCoverage coverage;
  for (const auto& step : result.steps) {
    for (const auto& layer : step.layers) {
      accumulate_execution_tensor_coverage(coverage, layer);
    }
  }

  result.execution_weight_tensor_names = sorted_string_set(coverage.all);
  result.execution_cache_backed_tensor_names = sorted_string_set(coverage.cache_backed);
  result.execution_gguf_fallback_tensor_names = sorted_string_set(coverage.gguf_fallback);
  result.execution_weight_tensor_count = result.execution_weight_tensor_names.size();
  result.execution_cache_backed_tensor_count = result.execution_cache_backed_tensor_names.size();
  result.execution_gguf_fallback_tensor_count = result.execution_gguf_fallback_tensor_names.size();
  result.execution_cache_coverage_ratio =
      result.execution_weight_tensor_count == 0
          ? 1.0
          : static_cast<double>(result.execution_cache_backed_tensor_count) /
                static_cast<double>(result.execution_weight_tensor_count);
  result.execution_weights_fully_cache_backed = result.execution_gguf_fallback_tensor_count == 0;
}

const LayerWorkspaceBuffer& find_workspace_buffer_or_throw(const LayerWorkspace& workspace,
                                                           const std::string& name,
                                                           const std::string& context) {
  const auto found = std::find_if(workspace.buffers.begin(), workspace.buffers.end(),
                                  [&](const auto& buffer) { return buffer.name == name; });
  if (found == workspace.buffers.end() || found->buffer == nullptr) {
    throw std::runtime_error(context + " could not find workspace buffer: " + name);
  }
  return *found;
}

Qwen35HybridLayerRuntimeState& resolve_qwen35_hybrid_layer_state(
    PreparedCudaSession& session, CudaSessionRequestContext& request, std::uint64_t layer_index) {
  if (auto found = request.qwen35_hybrid_layers.find(layer_index);
      found != request.qwen35_hybrid_layers.end()) {
    return found->second;
  }

  constexpr const char* kContext = "CUDA session qwen35 hybrid";
  const auto plan = session.model.model_spec.has_value()
                        ? build_layer_execution_plan(session.model.weight_bindings,
                                                     *session.model.model_spec, layer_index)
                        : build_layer_execution_plan(session.model.weight_bindings, layer_index);
  const auto contract = build_layer_shape_contract(plan);
  if (!contract.hidden_size_ready || contract.hidden_size == 0 || !contract.has_norm ||
      !contract.norm_shape_ready || !contract.has_ffn || !contract.ffn_shape_ready) {
    throw std::runtime_error("CUDA session qwen35 hybrid requires ready norm and FFN contracts");
  }

  const auto semantic_layer = session.model.model_spec.has_value()
                                  ? cubulate::model::ModelSpecCompatibilityView(
                                        *session.model.model_spec)
                                        .layer(layer_index)
                                  : cubulate::model::ModelLayerCompatibilityView{};
  auto conv_kernel = semantic_layer.state_dimension("conv", 2);
  auto state_size = semantic_layer.state_dimension("recurrent", 2);
  auto group_count = semantic_layer.state_dimension("recurrent", 1);
  auto inner_size = semantic_layer.state_dimension("recurrent", 3);
  auto time_step_rank = 0ULL;
  if (const auto* alpha = semantic_layer.tensor("ssm_alpha.weight"); alpha != nullptr) {
    if (alpha->shape.dimensions.size() > 1 && !alpha->shape.dimensions[1].symbolic) {
      time_step_rank = alpha->shape.dimensions[1].value;
    }
  }
  // Synthetic fixtures and legacy model plans may not have a lowered state
  // contract yet. Keep the old metadata path only when no adapter-produced
  // ModelSpec exists; an incomplete ModelSpec must fail loudly instead of
  // reintroducing source-format semantics into the executor.
  if (!session.model.model_spec.has_value()) {
    if (conv_kernel == 0) {
      conv_kernel = metadata_uint(session.model_info, "qwen35.ssm.conv_kernel");
    }
    if (state_size == 0) {
      state_size = metadata_uint(session.model_info, "qwen35.ssm.state_size");
    }
    if (group_count == 0) {
      group_count = metadata_uint(session.model_info, "qwen35.ssm.group_count");
    }
    if (time_step_rank == 0) {
      time_step_rank = metadata_uint(session.model_info, "qwen35.ssm.time_step_rank");
    }
    if (inner_size == 0) {
      inner_size = metadata_uint(session.model_info, "qwen35.ssm.inner_size");
    }
  }
  if (conv_kernel == 0 || state_size == 0 || group_count == 0 || time_step_rank == 0 ||
      inner_size == 0) {
    throw std::runtime_error(session.model.model_spec.has_value()
                                 ? "CUDA session qwen35 hybrid ModelSpec missing SSM state contract"
                                 : "CUDA session qwen35 hybrid missing SSM metadata");
  }
  if (inner_size % time_step_rank != 0 || inner_size / time_step_rank != state_size) {
    throw std::runtime_error("CUDA session qwen35 hybrid inner/state metadata mismatch");
  }

  const auto hidden_size = contract.hidden_size;
  const auto qk_rows =
      checked_multiply_u64(group_count, state_size, "CUDA session qwen35 hybrid qk rows");
  const auto conv_channel_count = checked_add_u64(
      inner_size, checked_multiply_u64(2, qk_rows, "CUDA session qwen35 hybrid qkv rows"),
      "CUDA session qwen35 hybrid conv channel count");
  const auto prefix = "blk." + std::to_string(layer_index) + ".";

  Qwen35HybridLayerRuntimeState state;
  state.initialized = true;
  state.layer_index = layer_index;
  state.hidden_size = hidden_size;
  state.conv_kernel = conv_kernel;
  state.state_size = state_size;
  state.group_count = group_count;
  state.time_step_rank = time_step_rank;
  state.inner_size = inner_size;
  state.qk_rows = qk_rows;
  state.conv_channel_count = conv_channel_count;
  const auto tensor_name = [&](std::string_view suffix, std::string fallback) {
    if (const auto* binding = semantic_layer.tensor(suffix); binding != nullptr) {
      return binding->source_name;
    }
    if (session.model.model_spec.has_value()) {
      throw std::runtime_error("CUDA session qwen35 hybrid ModelSpec is missing tensor binding: " +
                               std::string(suffix));
    }
    return fallback;
  };
  if (const auto* attention_norm = find_layer_role_by_role(plan, "attn_norm.weight");
      attention_norm != nullptr) {
    state.attention_norm_tensor_name = attention_norm->name;
  } else {
    state.attention_norm_tensor_name = prefix + "attn_norm.weight";
  }
  state.ffn_norm_tensor_name = resolve_layer_ffn_norm_tensor_name(plan, "");
  state.qkv = load_int8_rowwise_weight_device_state(
      session.model_info, session.model_info.path.string(),
      session.model.options.int8_repack_cache_path,
      session.model.options.int8_repack_cache_required, session.model.options.int8_weight_bits,
      session.model.options.w6_precision_policy, session.model.options.device_index,
      tensor_name("attn_qkv.weight", prefix + "attn_qkv.weight"), conv_channel_count,
      hidden_size, kContext);
  state.attn_gate = load_int8_rowwise_weight_device_state(
      session.model_info, session.model_info.path.string(),
      session.model.options.int8_repack_cache_path,
      session.model.options.int8_repack_cache_required, session.model.options.int8_weight_bits,
      session.model.options.w6_precision_policy, session.model.options.device_index,
      tensor_name("attn_gate.weight", prefix + "attn_gate.weight"), inner_size, hidden_size,
      kContext);
  state.ssm_alpha = load_int8_rowwise_weight_device_state(
      session.model_info, session.model_info.path.string(),
      session.model.options.int8_repack_cache_path,
      session.model.options.int8_repack_cache_required, session.model.options.int8_weight_bits,
      session.model.options.w6_precision_policy, session.model.options.device_index,
      tensor_name("ssm_alpha.weight", prefix + "ssm_alpha.weight"), time_step_rank, hidden_size,
      kContext);
  state.ssm_beta = load_int8_rowwise_weight_device_state(
      session.model_info, session.model_info.path.string(),
      session.model.options.int8_repack_cache_path,
      session.model.options.int8_repack_cache_required, session.model.options.int8_weight_bits,
      session.model.options.w6_precision_policy, session.model.options.device_index,
      tensor_name("ssm_beta.weight", prefix + "ssm_beta.weight"), time_step_rank, hidden_size,
      kContext);
  state.ssm_out = load_int8_rowwise_weight_device_state(
      session.model_info, session.model_info.path.string(),
      session.model.options.int8_repack_cache_path,
      session.model.options.int8_repack_cache_required, session.model.options.int8_weight_bits,
      session.model.options.w6_precision_policy, session.model.options.device_index,
      tensor_name("ssm_out.weight", prefix + "ssm_out.weight"), hidden_size, inner_size,
      kContext);
  state.input_quant_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(hidden_size, kContext), session.model.options.device_index);
  state.input_quant_scale_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      sizeof(float) + sizeof(std::int32_t), session.model.options.device_index);
  state.qkv_output_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(conv_channel_count, sizeof(float), kContext), kContext),
      session.model.options.device_index);
  state.conv_output_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(conv_channel_count, sizeof(float), kContext), kContext),
      session.model.options.device_index);
  state.attn_gate_output_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(inner_size, sizeof(float), kContext), kContext),
      session.model.options.device_index);
  state.ssm_alpha_output_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(time_step_rank, sizeof(float), kContext), kContext),
      session.model.options.device_index);
  state.ssm_beta_output_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(time_step_rank, sizeof(float), kContext), kContext),
      session.model.options.device_index);
  state.ssm_a_buffer = &resolve_f32_tensor_buffer(
      session, tensor_name("ssm_a", prefix + "ssm_a"), time_step_rank, kContext,
      state.owned_ssm_a_buffer);
  state.ssm_dt_bias_buffer = &resolve_f32_tensor_buffer(
      session, tensor_name("ssm_dt.bias", prefix + "ssm_dt.bias"), time_step_rank, kContext,
      state.owned_ssm_dt_bias_buffer);
  state.ssm_norm_buffer = &resolve_f32_tensor_buffer(
      session, tensor_name("ssm_norm.weight", prefix + "ssm_norm.weight"), state_size, kContext,
      state.owned_ssm_norm_buffer);
  state.ssm_conv1d_buffer = &resolve_f32_tensor_buffer(
      session, tensor_name("ssm_conv1d.weight", prefix + "ssm_conv1d.weight"),
      checked_multiply_u64(conv_kernel, conv_channel_count, kContext), kContext,
      state.owned_ssm_conv1d_buffer);
  state.conv_state_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(
          checked_multiply_u64(checked_multiply_u64(conv_kernel - 1, conv_channel_count, kContext),
                               sizeof(float), kContext),
          kContext),
      session.model.options.device_index);
  state.conv_state_buffer->fill_zero();
  state.q_values_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(checked_multiply_u64(time_step_rank, state_size, kContext),
                                   sizeof(float), kContext),
              kContext),
      session.model.options.device_index);
  state.k_values_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(checked_multiply_u64(time_step_rank, state_size, kContext),
                                   sizeof(float), kContext),
              kContext),
      session.model.options.device_index);
  state.v_values_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(checked_multiply_u64(time_step_rank, state_size, kContext),
                                   sizeof(float), kContext),
              kContext),
      session.model.options.device_index);
  state.g_values_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(time_step_rank, sizeof(float), kContext), kContext),
      session.model.options.device_index);
  state.beta_values_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(time_step_rank, sizeof(float), kContext), kContext),
      session.model.options.device_index);
  state.ssm_state_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(
          checked_multiply_u64(
              checked_multiply_u64(
                  time_step_rank, checked_multiply_u64(state_size, state_size, kContext), kContext),
              sizeof(float), kContext),
          kContext),
      session.model.options.device_index);
  state.ssm_state_buffer->fill_zero();
  state.delta_output_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(checked_multiply_u64(time_step_rank, state_size, kContext),
                                   sizeof(float), kContext),
              kContext),
      session.model.options.device_index);
  state.ssm_out_input_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(inner_size, sizeof(float), kContext), kContext),
      session.model.options.device_index);
  state.ssm_out_quant_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(inner_size, kContext), session.model.options.device_index);
  state.ssm_out_quant_partials_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      cubulate::cuda::symmetric_int8_quantize_partial_count(inner_size) * sizeof(float),
      session.model.options.device_index);
  state.ssm_out_quant_scale_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      sizeof(float) + sizeof(std::int32_t), session.model.options.device_index);
  state.ssm_out_output_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(hidden_size, sizeof(float), kContext), kContext),
      session.model.options.device_index);
  state.ffn_output_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(hidden_size, sizeof(float), kContext), kContext),
      session.model.options.device_index);

  auto [it, inserted] = request.qwen35_hybrid_layers.emplace(layer_index, std::move(state));
  (void)inserted;
  return it->second;
}

Qwen35HybridLayerRuntimeState& resolve_qwen35_hybrid_layer_state(
    PreparedCudaSession& session, std::uint64_t layer_index) {
  return resolve_qwen35_hybrid_layer_state(session, session.request_context(), layer_index);
}

Qwen35HybridLayerRuntimeState& resolve_qwen35_hybrid_layer_state(
    const CudaSessionExecutionView& view, std::uint64_t layer_index) {
  view.validate();
  return resolve_qwen35_hybrid_layer_state(view.shared(), view.request(), layer_index);
}

StandardInt8FfnLayerRuntimeState& resolve_standard_int8_ffn_layer_state(
    const CudaSessionExecutionView& view, std::uint64_t layer_index, std::uint64_t hidden_size,
    const std::string& norm_tensor_name, float epsilon) {
  view.validate();
  auto& session = view.shared();
  auto& request = view.request();
  if (session.layer_block_runner == nullptr) {
    throw std::runtime_error("CUDA session standard INT8 FFN requires a layer block runner");
  }
  auto& state = request.standard_int8_ffn_layers[layer_index];
  if (state.hidden_size != hidden_size) {
    state = StandardInt8FfnLayerRuntimeState{};
    state.hidden_size = hidden_size;
  }
  if (state.norm_weight == nullptr || state.norm_weight_tensor_name != norm_tensor_name) {
    CudaLayerRmsNormOptions norm_options;
    norm_options.layer_index = layer_index;
    norm_options.tensor_name = norm_tensor_name;
    norm_options.epsilon = epsilon;
    state.norm_weight =
        &resolve_cuda_layer_rmsnorm_weight(session.model, norm_options, hidden_size);
    state.norm_weight_tensor_name = norm_tensor_name;
  }
  if (state.ffn_executor == nullptr) {
    CudaInt8FfnOptions ffn_options;
    ffn_options.device_index = session.model.options.device_index;
    ffn_options.layer_index = layer_index;
    ffn_options.int8_repack_cache_path = session.model.options.int8_repack_cache_path;
    ffn_options.int8_repack_cache_required = session.model.options.int8_repack_cache_required;
    ffn_options.int8_weight_bits = session.model.options.int8_weight_bits;
    ffn_options.w6_precision_policy = session.model.options.w6_precision_policy;
    state.ffn_executor = &session.layer_block_runner->int8_ffn_executor(ffn_options);
  }
  const auto output_bytes = to_size(
      checked_multiply_u64(hidden_size, sizeof(float), "CUDA session standard INT8 FFN output"),
      "CUDA session standard INT8 FFN output");
  if (state.output_buffer == nullptr || state.output_buffer->size_bytes() != output_bytes) {
    state.output_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
        output_bytes, session.model.options.device_index);
  }
  return state;
}

StandardInt8FfnLayerRuntimeState& resolve_standard_int8_ffn_layer_state(
    PreparedCudaSession& session, std::uint64_t layer_index, std::uint64_t hidden_size,
    const std::string& norm_tensor_name, float epsilon) {
  return resolve_standard_int8_ffn_layer_state(
      make_cuda_session_execution_view(session, session.request_context()), layer_index,
      hidden_size, norm_tensor_name, epsilon);
}

StandardInt8AttentionLayerRuntimeState& initialize_standard_int8_attention_layer_state(
    const CudaSessionExecutionView& view, const CudaLayerAttentionBlockResult& attention_block) {
  view.validate();
  auto& session = view.shared();
  auto& request = view.request();
  if (session.layer_block_runner == nullptr) {
    throw std::runtime_error("CUDA session standard INT8 attention requires a layer block runner");
  }
  auto& state = request.standard_int8_attention_layers[attention_block.layer_index];
  if (state.initialized && state.qkv_executor != nullptr && state.output_executor != nullptr) {
    return state;
  }
  if (attention_block.norm.tensor.tensor_name.empty() ||
      attention_block.attention.output.tensor_name.empty()) {
    throw std::runtime_error("CUDA session standard INT8 attention requires resolved tensor names");
  }
  state.initialized = true;
  state.hidden_size = attention_block.hidden_size;
  state.attention_q_size = attention_block.attention_q_size;
  state.attention_kv_size = attention_block.attention_kv_size;
  state.head_count = attention_block.head_count;
  state.kv_head_count = attention_block.kv_head_count;
  state.head_dim = attention_block.head_dim;
  state.q_projection_packed_gate = attention_block.qkv.attention_q_packed_gate;
  state.norm_weight_tensor_name = attention_block.norm.tensor.tensor_name;

  CudaLayerRmsNormOptions norm_options;
  norm_options.layer_index = attention_block.layer_index;
  norm_options.tensor_name = state.norm_weight_tensor_name;
  state.norm_weight =
      &resolve_cuda_layer_rmsnorm_weight(session.model, norm_options, state.hidden_size);

  const auto tensor_prefix = "blk." + std::to_string(attention_block.layer_index) + ".";
  const auto semantic_layer = session.model.model_spec.has_value()
                                  ? cubulate::model::ModelSpecCompatibilityView(
                                        *session.model.model_spec)
                                        .layer(attention_block.layer_index)
                                  : cubulate::model::ModelLayerCompatibilityView{};
  const auto resolve_norm_tensor_name = [&](std::string_view suffix,
                                            std::string fallback) {
    if (const auto* binding = semantic_layer.tensor(suffix); binding != nullptr) {
      return binding->source_name;
    }
    if (session.model.model_spec.has_value()) {
      return std::string{};
    }
    return fallback;
  };
  const auto q_norm_tensor_name =
      resolve_norm_tensor_name("attn_q_norm.weight", tensor_prefix + "attn_q_norm.weight");
  if (!q_norm_tensor_name.empty() &&
      find_tensor_info_if_present(session.model_info, q_norm_tensor_name) != nullptr) {
    state.q_norm_weight = &resolve_f32_tensor_buffer(
        session, q_norm_tensor_name, state.head_dim, "CUDA session standard attention Q norm",
        state.q_norm_weight_owned_buffer);
    state.q_norm_weight_tensor_name = q_norm_tensor_name;
  }
  const auto k_norm_tensor_name =
      resolve_norm_tensor_name("attn_k_norm.weight", tensor_prefix + "attn_k_norm.weight");
  if (!k_norm_tensor_name.empty() &&
      find_tensor_info_if_present(session.model_info, k_norm_tensor_name) != nullptr) {
    state.k_norm_weight = &resolve_f32_tensor_buffer(
        session, k_norm_tensor_name, state.head_dim, "CUDA session standard attention K norm",
        state.k_norm_weight_owned_buffer);
    state.k_norm_weight_tensor_name = k_norm_tensor_name;
  }
  if (session.model.model_spec.has_value()) {
    // Lowered models carry position-encoding semantics in the format-neutral
    // ModelSpec. Do not consult architecture-specific metadata once the
    // adapter has produced a spec; a present spec with no RoPE means RoPE is
    // intentionally disabled for this architecture.
    if (session.model.model_spec->rope.has_value()) {
      const auto& rope = *session.model.model_spec->rope;
      state.rope_dimension = rope.dimension_count;
      state.rope_frequency_base = static_cast<float>(rope.frequency_base);
      for (std::size_t index = 0; index < rope.dimension_sections.size() && index < 4; ++index) {
        if (rope.dimension_sections[index] >
            static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
          throw std::runtime_error(
              "CUDA session standard attention ModelSpec RoPE section is too large");
        }
        state.rope_sections[index] =
            static_cast<std::uint32_t>(rope.dimension_sections[index]);
      }
    }
  } else {
    // Synthetic/legacy sessions do not have an adapter-produced ModelSpec.
    // Preserve their existing GGUF metadata path during the migration.
    state.rope_dimension = metadata_uint(session.model_info, "qwen35.rope.dimension_count");
    if (state.rope_dimension != 0) {
      state.rope_frequency_base =
          metadata_float(session.model_info, "qwen35.rope.freq_base", 10000000.0F);
      for (const auto& entry : session.model_info.metadata) {
        if (entry.key == "qwen35.rope.dimension_sections" && entry.value_int_array.size() >= 3) {
          for (std::size_t i = 0; i < 4; ++i) {
            state.rope_sections[i] =
                i < entry.value_int_array.size() && entry.value_int_array[i] > 0
                    ? static_cast<std::uint32_t>(entry.value_int_array[i])
                    : 0;
          }
        }
      }
    }
  }
  if (state.rope_dimension != 0 &&
      (state.rope_dimension > state.head_dim || (state.rope_dimension & 1U) != 0U ||
       !std::isfinite(state.rope_frequency_base) || state.rope_frequency_base <= 1.0F)) {
    throw std::runtime_error("CUDA session standard attention RoPE metadata is invalid");
  }

  CudaInt8AttentionQkvOptions qkv_options;
  qkv_options.device_index = session.model.options.device_index;
  qkv_options.layer_index = attention_block.layer_index;
  qkv_options.attention_q_effective_size = state.attention_q_size;
  qkv_options.q_projection_packed_gate = state.q_projection_packed_gate;
  qkv_options.int8_repack_cache_path = session.model.options.int8_repack_cache_path;
  qkv_options.int8_repack_cache_required = session.model.options.int8_repack_cache_required;
  qkv_options.int8_weight_bits = session.model.options.int8_weight_bits;
  qkv_options.w6_precision_policy = session.model.options.w6_precision_policy;
  state.qkv_executor = &session.layer_block_runner->int8_attention_qkv_executor(qkv_options);

  CudaInt8AttentionOutputOptions output_options;
  output_options.device_index = session.model.options.device_index;
  output_options.layer_index = attention_block.layer_index;
  output_options.attention_q_size = state.attention_q_size;
  output_options.output_tensor_name = attention_block.attention.output.tensor_name;
  output_options.int8_repack_cache_path = session.model.options.int8_repack_cache_path;
  output_options.int8_repack_cache_required = session.model.options.int8_repack_cache_required;
  output_options.int8_weight_bits = session.model.options.int8_weight_bits;
  output_options.w6_precision_policy = session.model.options.w6_precision_policy;
  state.output_executor =
      &session.layer_block_runner->int8_attention_output_executor(output_options);

  const auto max_score_count =
      checked_multiply_u64(state.head_count, request.kv_cache.plan.context_length,
                           "CUDA session standard INT8 attention score workspace count");
  const auto score_bytes =
      to_size(checked_multiply_u64(max_score_count, sizeof(float),
                                   "CUDA session standard INT8 attention score workspace bytes"),
              "CUDA session standard INT8 attention score workspace bytes");
  const auto context_bytes =
      to_size(checked_multiply_u64(state.attention_q_size, sizeof(float),
                                   "CUDA session standard INT8 attention context workspace bytes"),
              "CUDA session standard INT8 attention context workspace bytes");
  state.scores_buffer =
      std::make_unique<cubulate::cuda::DeviceBuffer>(score_bytes, session.model.options.device_index);
  state.weights_buffer =
      std::make_unique<cubulate::cuda::DeviceBuffer>(score_bytes, session.model.options.device_index);
  state.context_buffer =
      std::make_unique<cubulate::cuda::DeviceBuffer>(context_bytes, session.model.options.device_index);
  state.visible_context_length_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      sizeof(std::uint64_t), session.model.options.device_index);
  state.visible_context_length_host_buffer =
      std::make_unique<cubulate::cuda::PinnedHostBuffer>(sizeof(std::uint64_t));
  return state;
}

StandardInt8AttentionLayerRuntimeState& initialize_standard_int8_attention_layer_state(
    PreparedCudaSession& session, const CudaLayerAttentionBlockResult& attention_block) {
  return initialize_standard_int8_attention_layer_state(
      make_cuda_session_execution_view(session, session.request_context()), attention_block);
}

float resolve_standard_attention_score_scale(float requested_scale, std::uint64_t head_dim) {
  if (requested_scale == 0.0F) {
    return 1.0F / std::sqrt(static_cast<float>(head_dim));
  }
  if (!std::isfinite(requested_scale) || requested_scale <= 0.0F) {
    throw std::runtime_error(
        "CUDA session standard INT8 attention requires a positive finite score scale");
  }
  return requested_scale;
}

CudaSessionGreedyDecodeLayerStep summarize_standard_int8_attention_fast_layer_step(
    const StandardInt8AttentionLayerRuntimeState& attention_state,
    const CudaInt8FfnExecutor& ffn_executor, std::uint64_t layer_index, std::uint64_t token_index,
    std::uint64_t context_length, std::uint64_t visible_context_length, bool kv_cache_int8,
    bool attention_softmax_values_int8_fused, bool int8_kv_attention_graph_used = false,
    std::uint64_t int8_kv_attention_graph_context_capacity = 0) {
  if (attention_state.qkv_executor == nullptr || attention_state.output_executor == nullptr) {
    throw std::runtime_error("CUDA session standard INT8 attention fast path is not initialized");
  }

  auto& qkv_executor = *attention_state.qkv_executor;
  auto& output_executor = *attention_state.output_executor;
  CudaSessionGreedyDecodeLayerStep step;
  step.layer_index = layer_index;
  step.token_index = token_index;
  step.hidden_size = attention_state.hidden_size;
  step.attention_q_size = attention_state.attention_q_size;
  step.attention_kv_size = attention_state.attention_kv_size;
  step.ffn_intermediate_size = ffn_executor.ffn_intermediate_size();
  step.context_length = context_length;
  step.visible_context_length = visible_context_length;
  step.head_count = attention_state.head_count;
  step.kv_head_count = attention_state.kv_head_count;
  step.head_dim = attention_state.head_dim;
  step.standard_block_ready = true;
  step.attention_block_ready = true;
  step.ffn_block_ready = true;
  step.attention_projected_q_reused = true;
  step.attention_qkv_source = qkv_executor.source();
  step.attention_qkv_int8_runtime_ready = true;
  step.attention_qkv_input_rmsnorm_int8_fused = true;
  step.attention_qkv_int8_repack_cache_used = qkv_executor.int8_repack_cache_used();
  step.attention_qkv_int8_repack_cache_path = qkv_executor.int8_repack_cache_path();
  step.attention_qkv_execution_format = qkv_executor.execution_format();
  step.attention_output_source = output_executor.source();
  step.attention_output_int8_runtime_ready = true;
  step.attention_output_int8_repack_cache_used = output_executor.int8_repack_cache_used();
  step.attention_output_int8_repack_cache_path = output_executor.int8_repack_cache_path();
  step.attention_output_execution_format = output_executor.execution_format();
  step.kv_cache_int8 = kv_cache_int8;
  step.attention_score_int8 = kv_cache_int8;
  step.attention_value_cache_int8 = kv_cache_int8;
  step.attention_softmax_values_int8_fused = attention_softmax_values_int8_fused;
  step.int8_kv_attention_graph_used = int8_kv_attention_graph_used;
  step.int8_kv_attention_graph_context_capacity = int8_kv_attention_graph_context_capacity;
  step.int8_ffn_source = ffn_executor.source();
  step.int8_ffn_input_rmsnorm_int8_fused = true;
  step.int8_ffn_gate_up_silu_fusion_used = ffn_executor.gate_up_silu_fusion_used();
  step.int8_ffn_int8_repack_cache_used = ffn_executor.int8_repack_cache_used();
  step.int8_ffn_int8_repack_cache_path = ffn_executor.int8_repack_cache_path();
  step.int8_ffn_execution_format = ffn_executor.execution_format();
  step.q_projection_execution_count = 1;
  step.k_projection_execution_count = 1;
  step.v_projection_execution_count = 1;

  ExecutionTensorCoverage coverage;
  add_execution_tensor(coverage, qkv_executor.q());
  add_execution_tensor(coverage, qkv_executor.k());
  add_execution_tensor(coverage, qkv_executor.v());
  add_execution_tensor(coverage, output_executor.output());
  add_execution_tensor(coverage, ffn_executor.gate());
  add_execution_tensor(coverage, ffn_executor.up());
  add_execution_tensor(coverage, ffn_executor.down());
  assign_execution_tensor_coverage(step, coverage);
  return step;
}

constexpr std::uint64_t kInt8KvAttentionGraphMinimumVisibleContextLength = 65U;
constexpr std::uint64_t kInt8KvAttentionGraphFirstContextBucket = 128U;

std::uint64_t resolve_int8_kv_attention_graph_context_capacity(
    std::uint64_t visible_context_length, std::uint64_t cache_context_capacity) {
  if (visible_context_length == 0 || visible_context_length > cache_context_capacity) {
    throw std::runtime_error("CUDA session INT8 KV graph visible context is outside cache capacity");
  }

  auto bucket = kInt8KvAttentionGraphFirstContextBucket;
  while (bucket < visible_context_length) {
    if (bucket > std::numeric_limits<std::uint64_t>::max() / 2U) {
      return cache_context_capacity;
    }
    bucket *= 2U;
  }
  return std::min(bucket, cache_context_capacity);
}

bool standard_attention_graph_matches(const StandardInt8AttentionLayerRuntimeState& attention_state,
                                      const StandardInt8FfnLayerRuntimeState& ffn_state,
                                      const CudaKvCacheLayer& cache_layer,
                                      const cubulate::cuda::DeviceBuffer& residual_input,
                                      cubulate::cuda::DeviceBuffer& attention_residual,
                                      cubulate::cuda::DeviceBuffer& residual_output, float epsilon,
                                      float score_scale, std::uint64_t kv_bytes_per_element,
                                      std::uint64_t attention_context_capacity) {
  const auto* key_scales = cache_layer.key_scale_buffer != nullptr
                               ? cache_layer.key_scale_buffer->data()
                               : nullptr;
  const auto* value_scales = cache_layer.value_scale_buffer != nullptr
                                 ? cache_layer.value_scale_buffer->data()
                                 : nullptr;
  return attention_state.decode_graph_exec != nullptr &&
         attention_state.decode_graph_input == residual_input.data() &&
         attention_state.decode_graph_attention_residual == attention_residual.data() &&
         attention_state.decode_graph_output == residual_output.data() &&
         attention_state.decode_graph_ffn_executor == ffn_state.ffn_executor &&
         attention_state.decode_graph_key_cache == cache_layer.key_buffer->data() &&
         attention_state.decode_graph_value_cache == cache_layer.value_buffer->data() &&
         attention_state.decode_graph_key_scales == key_scales &&
         attention_state.decode_graph_value_scales == value_scales &&
         attention_state.decode_graph_kv_bytes_per_element == kv_bytes_per_element &&
         attention_state.decode_graph_attention_context_capacity == attention_context_capacity &&
         attention_state.decode_graph_epsilon == epsilon &&
         attention_state.decode_graph_score_scale == score_scale;
}

void apply_standard_attention_qk_postprocessing(
    const StandardInt8AttentionLayerRuntimeState& attention_state,
    cubulate::cuda::DeviceBuffer& query, cubulate::cuda::DeviceBuffer& key, std::uint64_t batch,
    float epsilon, const cubulate::cuda::DeviceBuffer* visible_context_length = nullptr) {
  if (attention_state.q_norm_weight != nullptr) {
    (void)cubulate::cuda::rms_norm_f32_headwise_inplace_device_into(
        query, *attention_state.q_norm_weight, batch, attention_state.head_count,
        attention_state.head_dim, epsilon);
  }
  if (attention_state.k_norm_weight != nullptr) {
    (void)cubulate::cuda::rms_norm_f32_headwise_inplace_device_into(
        key, *attention_state.k_norm_weight, batch, attention_state.kv_head_count,
        attention_state.head_dim, epsilon);
  }
  if (attention_state.rope_dimension == 0) return;
  if (visible_context_length != nullptr) {
    if (batch != 1) {
      throw std::runtime_error("CUDA visible-context RoPE only supports one token");
    }
    (void)cubulate::cuda::rotary_embedding_f32_inplace_visible_context_device_into(
        query, *visible_context_length, attention_state.head_count, attention_state.head_dim,
        attention_state.rope_dimension, attention_state.rope_frequency_base);
    (void)cubulate::cuda::rotary_embedding_f32_inplace_visible_context_device_into(
        key, *visible_context_length, attention_state.kv_head_count, attention_state.head_dim,
        attention_state.rope_dimension, attention_state.rope_frequency_base);
    return;
  }
  const bool imrope = attention_state.rope_sections[0] != 0 || attention_state.rope_sections[1] != 0 ||
                      attention_state.rope_sections[2] != 0;
  if (imrope) {
    (void)cubulate::cuda::rotary_embedding_f32_inplace_imrope_device_into(
        query, batch, attention_state.head_count, attention_state.head_dim,
        attention_state.rope_dimension, 0, attention_state.rope_frequency_base,
        attention_state.rope_sections);
    (void)cubulate::cuda::rotary_embedding_f32_inplace_imrope_device_into(
        key, batch, attention_state.kv_head_count, attention_state.head_dim,
        attention_state.rope_dimension, 0, attention_state.rope_frequency_base,
        attention_state.rope_sections);
  } else {
    (void)cubulate::cuda::rotary_embedding_f32_inplace_device_into(
        query, batch, attention_state.head_count, attention_state.head_dim,
        attention_state.rope_dimension, 0, attention_state.rope_frequency_base);
    (void)cubulate::cuda::rotary_embedding_f32_inplace_device_into(
        key, batch, attention_state.kv_head_count, attention_state.head_dim,
        attention_state.rope_dimension, 0, attention_state.rope_frequency_base);
  }
}

void split_standard_attention_q_gate_if_needed(
    const StandardInt8AttentionLayerRuntimeState& attention_state,
    const cubulate::cuda::DeviceBuffer& packed_projection, cubulate::cuda::DeviceBuffer& query,
    cubulate::cuda::DeviceBuffer* gate, std::uint64_t batch) {
  if (!attention_state.q_projection_packed_gate) return;
  if (gate == nullptr) {
    throw std::runtime_error("CUDA standard attention packed Q gate workspace is not initialized");
  }
  cubulate::cuda::deinterleave_q_gate_f32_device_into(
      packed_projection, query, *gate, batch, attention_state.head_count, attention_state.head_dim);
}

void execute_standard_int8_attention_f16_graph_body(
    const AllocatedCudaKvCache& kv_cache, const CudaSessionGreedyDecodeOptions& options,
    StandardInt8AttentionLayerRuntimeState& attention_state,
    StandardInt8FfnLayerRuntimeState& ffn_state, const CudaKvCacheLayer& cache_layer,
    const cubulate::cuda::DeviceBuffer& residual_input, cubulate::cuda::DeviceBuffer& attention_residual,
    cubulate::cuda::DeviceBuffer& residual_output, float score_scale) {
  auto& qkv_executor = *attention_state.qkv_executor;
  auto& output_executor = *attention_state.output_executor;
  qkv_executor.run_fused_rmsnorm_quantized_fast(residual_input, *attention_state.norm_weight,
                                                options.epsilon);
  split_standard_attention_q_gate_if_needed(
      attention_state, qkv_executor.q_projection_output_buffer_mutable(),
      qkv_executor.q_output_buffer_mutable(), qkv_executor.q_gate_output_buffer_mutable(), 1);
  apply_standard_attention_qk_postprocessing(
      attention_state, qkv_executor.q_output_buffer_mutable(),
      qkv_executor.k_output_buffer_mutable(), 1, options.epsilon,
      attention_state.visible_context_length_buffer.get());
  const auto kv_elements =
      checked_multiply_u64(attention_state.kv_head_count, attention_state.head_dim,
                           "CUDA session standard graph KV element count");
  (void)cubulate::cuda::write_f32_to_f16_kv_cache_device_index_into(
      qkv_executor.k_output_buffer(), qkv_executor.v_output_buffer(),
      *attention_state.visible_context_length_buffer, *cache_layer.key_buffer,
      *cache_layer.value_buffer, kv_elements, kv_cache.plan.context_length);
  (void)cubulate::cuda::attention_kcache_scores_f16_visible_context_device_into(
      qkv_executor.q_output_buffer(), *cache_layer.key_buffer,
      *attention_state.visible_context_length_buffer, *attention_state.scores_buffer,
      attention_state.head_dim, attention_state.head_count, attention_state.kv_head_count,
      kv_cache.plan.context_length, score_scale);
  (void)cubulate::cuda::softmax_rows_f32_device_into(
      *attention_state.scores_buffer, *attention_state.weights_buffer, attention_state.head_count,
      kv_cache.plan.context_length);
  (void)cubulate::cuda::attention_values_f16_visible_context_device_into(
      *attention_state.weights_buffer, *cache_layer.value_buffer,
      *attention_state.visible_context_length_buffer, *attention_state.context_buffer,
      attention_state.head_dim, attention_state.head_count, attention_state.kv_head_count,
      kv_cache.plan.context_length);
  if (attention_state.q_projection_packed_gate) {
    const auto* q_gate = qkv_executor.q_gate_output_buffer();
    if (q_gate == nullptr) {
      throw std::runtime_error(
          "CUDA session standard graph packed Q gate buffer is not initialized");
    }
    (void)cubulate::cuda::sigmoid_multiply_f32_device_into(*q_gate, *attention_state.context_buffer,
                                                       *attention_state.context_buffer,
                                                       attention_state.attention_q_size);
  }
  output_executor.run_fast(*attention_state.context_buffer);
  ffn_state.ffn_executor->run_fused_residual_rmsnorm_quantized_fast(
      residual_input, output_executor.output_buffer(), attention_residual, *ffn_state.norm_weight,
      options.epsilon, *ffn_state.output_buffer, options.fuse_int8_ffn_gate_up_silu);
  (void)cubulate::cuda::add_f32_device_into(attention_residual, *ffn_state.output_buffer,
                                        residual_output, attention_state.hidden_size);
}

void execute_standard_int8_attention_int8_kv_graph_body(
    const AllocatedCudaKvCache& kv_cache, const CudaSessionGreedyDecodeOptions& options,
    StandardInt8AttentionLayerRuntimeState& attention_state,
    StandardInt8FfnLayerRuntimeState& ffn_state, const CudaKvCacheLayer& cache_layer,
    const cubulate::cuda::DeviceBuffer& residual_input, cubulate::cuda::DeviceBuffer& attention_residual,
    cubulate::cuda::DeviceBuffer& residual_output, float score_scale,
    std::uint64_t attention_context_capacity) {
  if (cache_layer.key_scale_buffer == nullptr || cache_layer.value_scale_buffer == nullptr ||
      cache_layer.query_quant_buffer == nullptr || cache_layer.query_scale_buffer == nullptr) {
    throw std::runtime_error("CUDA session standard INT8 KV graph workspaces are not allocated");
  }

  auto& qkv_executor = *attention_state.qkv_executor;
  auto& output_executor = *attention_state.output_executor;
  qkv_executor.run_fused_rmsnorm_quantized_fast(residual_input, *attention_state.norm_weight,
                                                options.epsilon);
  split_standard_attention_q_gate_if_needed(
      attention_state, qkv_executor.q_projection_output_buffer_mutable(),
      qkv_executor.q_output_buffer_mutable(), qkv_executor.q_gate_output_buffer_mutable(), 1);
  apply_standard_attention_qk_postprocessing(
      attention_state, qkv_executor.q_output_buffer_mutable(),
      qkv_executor.k_output_buffer_mutable(), 1, options.epsilon,
      attention_state.visible_context_length_buffer.get());
  (void)cubulate::cuda::write_f32_to_int8_kv_cache_device_index_into(
      qkv_executor.k_output_buffer(), qkv_executor.v_output_buffer(),
      *attention_state.visible_context_length_buffer, *cache_layer.key_buffer,
      *cache_layer.value_buffer, *cache_layer.key_scale_buffer, *cache_layer.value_scale_buffer,
      attention_state.kv_head_count, attention_state.head_dim, kv_cache.plan.context_length,
      kv_cache.plan.int8_key_scale_group_size);
  (void)cubulate::cuda::attention_kcache_scores_int8_visible_context_device_into(
      qkv_executor.q_output_buffer(), *cache_layer.key_buffer, *cache_layer.key_scale_buffer,
      *cache_layer.query_quant_buffer, *cache_layer.query_scale_buffer,
      *attention_state.visible_context_length_buffer, *attention_state.scores_buffer,
      attention_state.head_dim, attention_state.head_count, attention_state.kv_head_count,
      attention_context_capacity, score_scale, kv_cache.plan.int8_key_scale_group_size);
  (void)cubulate::cuda::softmax_rows_f32_device_into(
      *attention_state.scores_buffer, *attention_state.weights_buffer, attention_state.head_count,
      attention_context_capacity);
  (void)cubulate::cuda::attention_values_int8_visible_context_device_into(
      *attention_state.weights_buffer, *cache_layer.value_buffer, *cache_layer.value_scale_buffer,
      *attention_state.visible_context_length_buffer, *attention_state.context_buffer,
      attention_state.head_dim, attention_state.head_count, attention_state.kv_head_count,
      attention_context_capacity);
  if (attention_state.q_projection_packed_gate) {
    const auto* q_gate = qkv_executor.q_gate_output_buffer();
    if (q_gate == nullptr) {
      throw std::runtime_error(
          "CUDA session standard INT8 KV graph packed Q gate buffer is not initialized");
    }
    (void)cubulate::cuda::sigmoid_multiply_f32_device_into(*q_gate, *attention_state.context_buffer,
                                                       *attention_state.context_buffer,
                                                       attention_state.attention_q_size);
  }
  output_executor.run_fast(*attention_state.context_buffer);
  ffn_state.ffn_executor->run_fused_residual_rmsnorm_quantized_fast(
      residual_input, output_executor.output_buffer(), attention_residual, *ffn_state.norm_weight,
      options.epsilon, *ffn_state.output_buffer, options.fuse_int8_ffn_gate_up_silu);
  (void)cubulate::cuda::add_f32_device_into(attention_residual, *ffn_state.output_buffer,
                                        residual_output, attention_state.hidden_size);
}

CudaSessionGreedyDecodeLayerStep run_standard_int8_attention_ffn_fast(
    const CudaSessionExecutionView& view, const CudaSessionGreedyDecodeOptions& options,
    std::uint64_t layer_index, std::uint64_t token_index,
    const cubulate::cuda::DeviceBuffer& residual_input, cubulate::cuda::DeviceBuffer& attention_residual,
    cubulate::cuda::DeviceBuffer& residual_output,
    StandardInt8AttentionLayerRuntimeState& attention_state) {
  constexpr const char* kContext = "CUDA session standard INT8 attention fast path";
  view.validate();
  auto& session = view.shared();
  auto& request = view.request();
  if (cubulate::cuda::kernel_timing_enabled()) {
    throw std::runtime_error(std::string(kContext) + " requires kernel timing to be disabled");
  }
  if (!attention_state.initialized || attention_state.qkv_executor == nullptr ||
      attention_state.output_executor == nullptr || attention_state.norm_weight == nullptr ||
      attention_state.scores_buffer == nullptr || attention_state.weights_buffer == nullptr ||
      attention_state.context_buffer == nullptr) {
    throw std::runtime_error(std::string(kContext) + " state is not initialized");
  }
  if (layer_index >= request.kv_cache.layers.size() ||
      token_index >= request.kv_cache.plan.context_length) {
    throw std::runtime_error(std::string(kContext) + " layer or token index is outside KV cache");
  }

  auto& cache_layer = request.kv_cache.layers.at(to_size(layer_index, kContext));
  if (cache_layer.key_buffer == nullptr || cache_layer.value_buffer == nullptr) {
    throw std::runtime_error(std::string(kContext) + " KV cache buffers are not allocated");
  }
  if (cache_layer.plan.head_dim != attention_state.head_dim ||
      cache_layer.plan.kv_head_count != attention_state.kv_head_count ||
      request.kv_cache.plan.head_count != attention_state.head_count) {
    throw std::runtime_error(std::string(kContext) +
                             " cached attention geometry does not match KV cache");
  }

  auto& qkv_executor = *attention_state.qkv_executor;
  auto& output_executor = *attention_state.output_executor;
  if (qkv_executor.hidden_size() != attention_state.hidden_size ||
      qkv_executor.attention_q_size() != attention_state.attention_q_size ||
      qkv_executor.attention_kv_size() != attention_state.attention_kv_size ||
      output_executor.hidden_size() != attention_state.hidden_size ||
      output_executor.attention_q_size() != attention_state.attention_q_size) {
    throw std::runtime_error(std::string(kContext) + " executor shape does not match cached state");
  }

  if (request.kv_cache.plan.bytes_per_element == sizeof(std::uint16_t)) {
    auto ffn_state_it = request.standard_int8_ffn_layers.find(layer_index);
    if (ffn_state_it == request.standard_int8_ffn_layers.end() ||
        ffn_state_it->second.ffn_executor == nullptr ||
        ffn_state_it->second.norm_weight == nullptr ||
        (!options.ffn_norm_tensor_name.empty() &&
         ffn_state_it->second.norm_weight_tensor_name != options.ffn_norm_tensor_name)) {
      const auto ffn_plan = build_layer_execution_plan(session.model.weight_bindings, layer_index);
      const auto ffn_norm_tensor_name =
          resolve_layer_ffn_norm_tensor_name(ffn_plan, options.ffn_norm_tensor_name);
      (void)resolve_standard_int8_ffn_layer_state(view, layer_index, attention_state.hidden_size,
                                                  ffn_norm_tensor_name, options.epsilon);
      ffn_state_it = request.standard_int8_ffn_layers.find(layer_index);
    }
    if (ffn_state_it == request.standard_int8_ffn_layers.end() ||
        ffn_state_it->second.output_buffer == nullptr) {
      throw std::runtime_error(std::string(kContext) + " FFN graph state is not initialized");
    }
    auto& ffn_state = ffn_state_it->second;
    if (attention_state.visible_context_length_buffer == nullptr ||
        attention_state.visible_context_length_host_buffer == nullptr) {
      throw std::runtime_error(std::string(kContext) +
                               " visible-context workspaces are not initialized");
    }
    const auto visible_context_length = token_index + 1;
    const auto score_scale =
        resolve_standard_attention_score_scale(options.score_scale, attention_state.head_dim);
    const auto graph_match = standard_attention_graph_matches(
        attention_state, ffn_state, cache_layer, residual_input, attention_residual,
        residual_output, options.epsilon, score_scale, request.kv_cache.plan.bytes_per_element,
        request.kv_cache.plan.context_length);
    if (!graph_match) {
      attention_state.decode_graph_exec.reset();
      cudaGraph_t graph{};
      check_cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal),
                 "cudaStreamBeginCapture standard attention layer");
      execute_standard_int8_attention_f16_graph_body(
          request.kv_cache, options, attention_state, ffn_state, cache_layer, residual_input,
          attention_residual, residual_output, score_scale);
      check_cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph),
                 "cudaStreamEndCapture standard attention layer");
      cudaGraphExec_t graph_exec{};
      check_cuda(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0),
                 "cudaGraphInstantiate standard attention layer");
      check_cuda(cudaGraphDestroy(graph), "cudaGraphDestroy standard attention layer");
      attention_state.decode_graph_exec = make_cuda_graph_exec_owner(graph_exec);
      attention_state.decode_graph_input = residual_input.data();
      attention_state.decode_graph_attention_residual = attention_residual.data();
      attention_state.decode_graph_output = residual_output.data();
      attention_state.decode_graph_ffn_executor = ffn_state.ffn_executor;
      attention_state.decode_graph_key_cache = cache_layer.key_buffer->data();
      attention_state.decode_graph_value_cache = cache_layer.value_buffer->data();
      attention_state.decode_graph_key_scales = nullptr;
      attention_state.decode_graph_value_scales = nullptr;
      attention_state.decode_graph_kv_bytes_per_element = request.kv_cache.plan.bytes_per_element;
      attention_state.decode_graph_attention_context_capacity = request.kv_cache.plan.context_length;
      attention_state.decode_graph_epsilon = options.epsilon;
      attention_state.decode_graph_score_scale = score_scale;
    }
    cubulate::cuda::write_u64_device_async(*attention_state.visible_context_length_buffer,
                                       visible_context_length);
    check_cuda(
        cudaGraphLaunch(static_cast<cudaGraphExec_t>(attention_state.decode_graph_exec.get()),
                        cudaStreamPerThread),
        "cudaGraphLaunch standard attention layer");
    return summarize_standard_int8_attention_fast_layer_step(
        attention_state, *ffn_state.ffn_executor, layer_index, token_index,
        request.kv_cache.plan.context_length, visible_context_length, false, false);
  }

  const auto visible_context_length = token_index + 1;
  const auto score_scale =
      resolve_standard_attention_score_scale(options.score_scale, attention_state.head_dim);
  const auto kv_cache_int8 = request.kv_cache.plan.bytes_per_element == sizeof(std::int8_t);
  constexpr std::uint64_t kFusedInt8AttentionContextVisibleLengthLimit = 64U;
  const auto use_fused_int8_attention_context =
      kv_cache_int8 && options.fuse_int8_attention_context &&
      visible_context_length <= kFusedInt8AttentionContextVisibleLengthLimit &&
      cubulate::cuda::attention_int8_softmax_values_fused_supported(
          attention_state.head_dim, attention_state.head_count, attention_state.kv_head_count,
          visible_context_length);
  const auto use_int8_kv_attention_graph =
      kv_cache_int8 && options.use_int8_kv_attention_graph &&
      visible_context_length >= kInt8KvAttentionGraphMinimumVisibleContextLength;
  if (use_int8_kv_attention_graph) {
    if (cache_layer.key_scale_buffer == nullptr || cache_layer.value_scale_buffer == nullptr ||
        cache_layer.query_quant_buffer == nullptr || cache_layer.query_scale_buffer == nullptr ||
        attention_state.visible_context_length_buffer == nullptr ||
        attention_state.visible_context_length_host_buffer == nullptr) {
      throw std::runtime_error(std::string(kContext) +
                               " INT8 KV graph workspaces are not initialized");
    }

    auto ffn_state_it = request.standard_int8_ffn_layers.find(layer_index);
    if (ffn_state_it == request.standard_int8_ffn_layers.end() ||
        ffn_state_it->second.ffn_executor == nullptr || ffn_state_it->second.norm_weight == nullptr ||
        (!options.ffn_norm_tensor_name.empty() &&
         ffn_state_it->second.norm_weight_tensor_name != options.ffn_norm_tensor_name)) {
      const auto ffn_plan = build_layer_execution_plan(session.model.weight_bindings, layer_index);
      const auto ffn_norm_tensor_name =
          resolve_layer_ffn_norm_tensor_name(ffn_plan, options.ffn_norm_tensor_name);
      (void)resolve_standard_int8_ffn_layer_state(view, layer_index, attention_state.hidden_size,
                                                  ffn_norm_tensor_name, options.epsilon);
      ffn_state_it = request.standard_int8_ffn_layers.find(layer_index);
    }
    if (ffn_state_it == request.standard_int8_ffn_layers.end() ||
        ffn_state_it->second.output_buffer == nullptr) {
      throw std::runtime_error(std::string(kContext) + " INT8 KV graph FFN state is not initialized");
    }
    auto& ffn_state = ffn_state_it->second;
    const auto attention_context_capacity = resolve_int8_kv_attention_graph_context_capacity(
        visible_context_length, request.kv_cache.plan.context_length);
    const auto graph_match = standard_attention_graph_matches(
        attention_state, ffn_state, cache_layer, residual_input, attention_residual,
        residual_output, options.epsilon, score_scale, request.kv_cache.plan.bytes_per_element,
        attention_context_capacity);
    if (!graph_match) {
      attention_state.decode_graph_exec.reset();
      cudaGraph_t graph{};
      check_cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal),
                 "cudaStreamBeginCapture standard INT8 KV attention layer");
      execute_standard_int8_attention_int8_kv_graph_body(
          request.kv_cache, options, attention_state, ffn_state, cache_layer, residual_input,
          attention_residual, residual_output, score_scale, attention_context_capacity);
      check_cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph),
                 "cudaStreamEndCapture standard INT8 KV attention layer");
      cudaGraphExec_t graph_exec{};
      check_cuda(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0),
                 "cudaGraphInstantiate standard INT8 KV attention layer");
      check_cuda(cudaGraphDestroy(graph), "cudaGraphDestroy standard INT8 KV attention layer");
      attention_state.decode_graph_exec = make_cuda_graph_exec_owner(graph_exec);
      attention_state.decode_graph_input = residual_input.data();
      attention_state.decode_graph_attention_residual = attention_residual.data();
      attention_state.decode_graph_output = residual_output.data();
      attention_state.decode_graph_ffn_executor = ffn_state.ffn_executor;
      attention_state.decode_graph_key_cache = cache_layer.key_buffer->data();
      attention_state.decode_graph_value_cache = cache_layer.value_buffer->data();
      attention_state.decode_graph_key_scales = cache_layer.key_scale_buffer->data();
      attention_state.decode_graph_value_scales = cache_layer.value_scale_buffer->data();
      attention_state.decode_graph_kv_bytes_per_element = request.kv_cache.plan.bytes_per_element;
      attention_state.decode_graph_attention_context_capacity = attention_context_capacity;
      attention_state.decode_graph_epsilon = options.epsilon;
      attention_state.decode_graph_score_scale = score_scale;
    }
    cubulate::cuda::write_u64_device_async(*attention_state.visible_context_length_buffer,
                                       visible_context_length);
    check_cuda(
        cudaGraphLaunch(static_cast<cudaGraphExec_t>(attention_state.decode_graph_exec.get()),
                        cudaStreamPerThread),
        "cudaGraphLaunch standard INT8 KV attention layer");
    return summarize_standard_int8_attention_fast_layer_step(
        attention_state, *ffn_state.ffn_executor, layer_index, token_index,
        request.kv_cache.plan.context_length, visible_context_length, true, false, true,
        attention_context_capacity);
  }

  qkv_executor.run_fused_rmsnorm_quantized_fast(residual_input, *attention_state.norm_weight,
                                                options.epsilon);
  split_standard_attention_q_gate_if_needed(
      attention_state, qkv_executor.q_projection_output_buffer_mutable(),
      qkv_executor.q_output_buffer_mutable(), qkv_executor.q_gate_output_buffer_mutable(), 1);
  apply_standard_attention_qk_postprocessing(
      attention_state, qkv_executor.q_output_buffer_mutable(),
      qkv_executor.k_output_buffer_mutable(), 1, options.epsilon,
      attention_state.visible_context_length_buffer.get());

  CudaKvCacheWriteOptions write_options;
  write_options.layer_index = layer_index;
  write_options.token_index = token_index;
  (void)write_cuda_kv_cache_token(request.kv_cache, write_options, qkv_executor.k_output_buffer(),
                                  qkv_executor.v_output_buffer());

  if (kv_cache_int8) {
    if (cache_layer.key_scale_buffer == nullptr || cache_layer.value_scale_buffer == nullptr) {
      throw std::runtime_error(std::string(kContext) +
                               " INT8 KV cache workspaces are not allocated");
    }
    (void)cubulate::cuda::attention_kcache_scores_int8_device_into(
        qkv_executor.q_output_buffer(), *cache_layer.key_buffer, *cache_layer.key_scale_buffer,
        *cache_layer.query_quant_buffer, *cache_layer.query_scale_buffer,
        *attention_state.scores_buffer, attention_state.head_dim, attention_state.head_count,
        attention_state.kv_head_count, visible_context_length, score_scale);
  } else {
    (void)cubulate::cuda::attention_kcache_scores_f32_device_into(
        qkv_executor.q_output_buffer(), *cache_layer.key_buffer, *attention_state.scores_buffer,
        attention_state.head_dim, attention_state.head_count, attention_state.kv_head_count,
        visible_context_length, score_scale, request.kv_cache.plan.bytes_per_element);
  }
  if (use_fused_int8_attention_context) {
    (void)cubulate::cuda::attention_softmax_values_int8_fused_device_into(
        *attention_state.scores_buffer, *cache_layer.value_buffer, *cache_layer.value_scale_buffer,
        *attention_state.context_buffer, attention_state.head_dim, attention_state.head_count,
        attention_state.kv_head_count, visible_context_length);
  } else {
    (void)cubulate::cuda::softmax_rows_f32_device_into(
        *attention_state.scores_buffer, *attention_state.weights_buffer, attention_state.head_count,
        visible_context_length);
    if (kv_cache_int8) {
      (void)cubulate::cuda::attention_values_int8_device_into(
          *attention_state.weights_buffer, *cache_layer.value_buffer,
          *cache_layer.value_scale_buffer, *attention_state.context_buffer,
          attention_state.head_dim, attention_state.head_count, attention_state.kv_head_count,
          visible_context_length);
    } else {
      (void)cubulate::cuda::attention_values_f32_device_into(
          *attention_state.weights_buffer, *cache_layer.value_buffer,
          *attention_state.context_buffer, attention_state.head_dim, attention_state.head_count,
          attention_state.kv_head_count, visible_context_length,
          request.kv_cache.plan.bytes_per_element);
    }
  }
  if (attention_state.q_projection_packed_gate) {
    const auto* q_gate = qkv_executor.q_gate_output_buffer();
    if (q_gate == nullptr) {
      throw std::runtime_error(std::string(kContext) + " packed Q gate buffer is not allocated");
    }
    (void)cubulate::cuda::sigmoid_multiply_f32_device_into(*q_gate, *attention_state.context_buffer,
                                                       *attention_state.context_buffer,
                                                       attention_state.attention_q_size);
  }

  output_executor.run_fast(*attention_state.context_buffer);

  auto ffn_state_it = request.standard_int8_ffn_layers.find(layer_index);
  if (ffn_state_it == request.standard_int8_ffn_layers.end() ||
      ffn_state_it->second.ffn_executor == nullptr || ffn_state_it->second.norm_weight == nullptr ||
      !options.ffn_norm_tensor_name.empty() &&
          ffn_state_it->second.norm_weight_tensor_name != options.ffn_norm_tensor_name) {
    const auto ffn_plan = build_layer_execution_plan(session.model.weight_bindings, layer_index);
    const auto ffn_norm_tensor_name =
        resolve_layer_ffn_norm_tensor_name(ffn_plan, options.ffn_norm_tensor_name);
    (void)resolve_standard_int8_ffn_layer_state(view, layer_index, attention_state.hidden_size,
                                                ffn_norm_tensor_name, options.epsilon);
    ffn_state_it = request.standard_int8_ffn_layers.find(layer_index);
  }
  if (ffn_state_it == request.standard_int8_ffn_layers.end()) {
    throw std::runtime_error(std::string(kContext) + " FFN state was not initialized");
  }
  auto& ffn_state = ffn_state_it->second;
  if (ffn_state.output_buffer == nullptr) {
    throw std::runtime_error(std::string(kContext) + " FFN output workspace is not initialized");
  }
  ffn_state.ffn_executor->run_fused_residual_rmsnorm_quantized_fast(
      residual_input, output_executor.output_buffer(), attention_residual, *ffn_state.norm_weight,
      options.epsilon, *ffn_state.output_buffer, options.fuse_int8_ffn_gate_up_silu);
  (void)cubulate::cuda::add_f32_device_into(attention_residual, *ffn_state.output_buffer,
                                        residual_output, attention_state.hidden_size);
  return summarize_standard_int8_attention_fast_layer_step(
      attention_state, *ffn_state.ffn_executor, layer_index, token_index,
      request.kv_cache.plan.context_length, visible_context_length, kv_cache_int8,
      use_fused_int8_attention_context);
}

std::uint64_t resolve_layer_count(const LoadedCudaModel& model,
                                  const CudaSessionGreedyDecodeOptions& options) {
  if (!model.plan.block_count_ready || model.plan.block_count == 0) {
    throw std::runtime_error("CUDA session greedy decode requires model block_count metadata");
  }
  if (options.layer_start >= model.plan.block_count) {
    throw std::runtime_error("CUDA session greedy decode layer_start is outside model block range");
  }
  if (options.layer_count == 0) {
    return model.plan.block_count - options.layer_start;
  }
  const auto layer_count_u64 = static_cast<std::uint64_t>(options.layer_count);
  if (layer_count_u64 != options.layer_count) {
    throw std::runtime_error("CUDA session greedy decode layer_count is too large");
  }
  return layer_count_u64;
}

void validate_standard_layer_contract(const LoadedCudaModel& model, std::uint64_t layer_index) {
  const auto diagnostic = build_cuda_sequence_layer_contract_diagnostic(
      model, layer_index, CudaSequenceExecutionContractKind::SessionDecodeStandardBlock);
  if (!diagnostic.executable) {
    throw std::runtime_error("CUDA session greedy decode standard-block contract blocked: " +
                             diagnostic.reason);
  }
}

void validate_attention_qkv_int8_ffn_layer_contract(const LoadedCudaModel& model,
                                                    std::uint64_t layer_index) {
  const auto diagnostic = build_cuda_sequence_layer_contract_diagnostic(
      model, layer_index, CudaSequenceExecutionContractKind::SessionDecodeStandardBlock);
  if (!diagnostic.executable) {
    throw std::runtime_error("CUDA session greedy decode INT8 attention+FFN contract blocked: " +
                             diagnostic.reason);
  }
}

void validate_qwen35_hybrid_layer_contract(const LoadedCudaModel& model,
                                           std::uint64_t layer_index) {
  const auto diagnostic = build_cuda_sequence_layer_contract_diagnostic(
      model, layer_index, CudaSequenceExecutionContractKind::SessionDecodeQwen35Hybrid);
  if (!diagnostic.executable) {
    throw std::runtime_error("CUDA session greedy decode qwen35 hybrid contract blocked: " +
                             diagnostic.reason);
  }
}

CudaSessionGreedyDecodeLayerStep summarize_layer_step(const CudaLayerStandardBlockResult& block) {
  CudaSessionGreedyDecodeLayerStep step;
  step.layer_index = block.layer_index;
  step.token_index = block.token_index;
  step.hidden_size = block.hidden_size;
  step.attention_q_size = block.attention_q_size;
  step.attention_kv_size = block.attention_kv_size;
  step.ffn_intermediate_size = block.ffn_intermediate_size;
  step.context_length = block.context_length;
  step.visible_context_length = block.visible_context_length;
  step.head_count = block.head_count;
  step.kv_head_count = block.kv_head_count;
  step.head_dim = block.head_dim;
  step.standard_block_ready = true;
  step.attention_block_ready = true;
  step.ffn_block_ready = true;
  step.attention_projected_q_reused = block.attention.projected_q_reused;
  step.attention_qkv_source = block.attention.qkv_execution.source;
  step.attention_qkv_int8_runtime_ready = block.attention.qkv_execution.int8_runtime_ready;
  step.attention_qkv_input_rmsnorm_int8_fused =
      block.attention.qkv_execution.input_rmsnorm_int8_fused;
  step.attention_qkv_int8_repack_cache_used = block.attention.qkv_execution.int8_repack_cache_used;
  step.attention_qkv_int8_repack_cache_path = block.attention.qkv_execution.int8_repack_cache_path;
  step.attention_qkv_execution_format = block.attention.qkv_execution.execution_format;
  step.attention_output_source = block.attention.attention.output_source;
  step.attention_output_int8_runtime_ready = block.attention.attention.output_int8_runtime_ready;
  step.attention_output_int8_repack_cache_used =
      block.attention.attention.output_int8_repack_cache_used;
  step.attention_output_int8_repack_cache_path =
      block.attention.attention.output_int8_repack_cache_path;
  step.attention_output_execution_format = block.attention.attention.output_execution_format;
  step.kv_cache_int8 = block.attention.kv_cache_int8;
  step.attention_score_int8 = block.attention.attention_score_int8;
  step.attention_value_cache_int8 = block.attention.attention_value_cache_int8;
  step.int8_ffn_source = block.ffn.ffn.source;
  step.int8_ffn_input_rmsnorm_int8_fused = block.ffn.ffn.input_rmsnorm_int8_fused;
  step.int8_ffn_int8_repack_cache_used = block.ffn.ffn.int8_repack_cache_used;
  step.int8_ffn_int8_repack_cache_path = block.ffn.ffn.int8_repack_cache_path;
    step.int8_ffn_execution_format = block.ffn.ffn.execution_format;
    step.int8_ffn_gate_up_silu_fusion_used = false;
  step.q_projection_execution_count = block.attention.q_projection_execution_count;
  step.k_projection_execution_count = block.attention.k_projection_execution_count;
  step.v_projection_execution_count = block.attention.v_projection_execution_count;
  step.attention_q_projection_kernel_elapsed_ms =
      block.attention.qkv.q_projection.kernel_elapsed_ms;
  step.attention_k_projection_kernel_elapsed_ms =
      block.attention.qkv.k_projection.kernel_elapsed_ms;
  step.attention_v_projection_kernel_elapsed_ms =
      block.attention.qkv.v_projection.kernel_elapsed_ms;
  step.attention_output_projection_kernel_elapsed_ms =
      block.attention.attention.output_projection.kernel_elapsed_ms;
  step.ffn_gate_projection_kernel_elapsed_ms = block.ffn.ffn.gate_projection.kernel_elapsed_ms;
  step.ffn_up_projection_kernel_elapsed_ms = block.ffn.ffn.up_projection.kernel_elapsed_ms;
  step.ffn_down_projection_kernel_elapsed_ms = block.ffn.ffn.down_projection.kernel_elapsed_ms;
  ExecutionTensorCoverage coverage;
  add_execution_tensor(coverage, block.attention.qkv.q);
  add_execution_tensor(coverage, block.attention.qkv.k);
  add_execution_tensor(coverage, block.attention.qkv.v);
  add_execution_tensor(coverage, block.attention.attention.output);
  add_execution_tensor(coverage, block.ffn.ffn.gate);
  add_execution_tensor(coverage, block.ffn.ffn.up);
  add_execution_tensor(coverage, block.ffn.ffn.down);
  assign_execution_tensor_coverage(step, coverage);
  return step;
}

CudaSessionGreedyDecodeLayerStep summarize_layer_step(
    const CudaLayerAttentionBlockResult& attention_block,
    const CudaSessionInt8FfnBlockResult* int8_ffn_block,
    const CudaInt8FfnExecutor* int8_ffn_executor) {
  if (int8_ffn_block == nullptr && int8_ffn_executor == nullptr) {
    throw std::runtime_error("CUDA session greedy decode requires an INT8 FFN execution");
  }
  const auto ffn_layer_index = int8_ffn_block != nullptr ? int8_ffn_block->layer_index
                                                         : int8_ffn_executor->options().layer_index;
  const auto ffn_hidden_size =
      int8_ffn_block != nullptr ? int8_ffn_block->hidden_size : int8_ffn_executor->hidden_size();
  if (attention_block.layer_index != ffn_layer_index) {
    throw std::runtime_error(
        "CUDA session greedy decode INT8 FFN layer indices must match attention layer index");
  }
  if (attention_block.hidden_size != ffn_hidden_size) {
    throw std::runtime_error(
        "CUDA session greedy decode INT8 FFN hidden size must match attention hidden size");
  }

  CudaSessionGreedyDecodeLayerStep step;
  step.layer_index = attention_block.layer_index;
  step.token_index = attention_block.token_index;
  step.hidden_size = attention_block.hidden_size;
  step.attention_q_size = attention_block.attention_q_size;
  step.attention_kv_size = attention_block.attention_kv_size;
  step.ffn_intermediate_size = int8_ffn_block != nullptr
                                   ? int8_ffn_block->ffn_intermediate_size
                                   : int8_ffn_executor->ffn_intermediate_size();
  step.context_length = attention_block.context_length;
  step.visible_context_length = attention_block.visible_context_length;
  step.head_count = attention_block.head_count;
  step.kv_head_count = attention_block.kv_head_count;
  step.head_dim = attention_block.head_dim;
  step.standard_block_ready = true;
  step.attention_block_ready = true;
  step.ffn_block_ready = true;
  step.attention_projected_q_reused = attention_block.projected_q_reused;
  step.attention_qkv_source = attention_block.qkv_execution.source;
  step.attention_qkv_int8_runtime_ready = attention_block.qkv_execution.int8_runtime_ready;
  step.attention_qkv_input_rmsnorm_int8_fused =
      attention_block.qkv_execution.input_rmsnorm_int8_fused;
  step.attention_qkv_int8_repack_cache_used = attention_block.qkv_execution.int8_repack_cache_used;
  step.attention_qkv_int8_repack_cache_path = attention_block.qkv_execution.int8_repack_cache_path;
  step.attention_qkv_execution_format = attention_block.qkv_execution.execution_format;
  step.attention_output_source = attention_block.attention.output_source;
  step.attention_output_int8_runtime_ready = attention_block.attention.output_int8_runtime_ready;
  step.attention_output_int8_repack_cache_used =
      attention_block.attention.output_int8_repack_cache_used;
  step.attention_output_int8_repack_cache_path =
      attention_block.attention.output_int8_repack_cache_path;
  step.attention_output_execution_format = attention_block.attention.output_execution_format;
  step.kv_cache_int8 = attention_block.kv_cache_int8;
  step.attention_score_int8 = attention_block.attention_score_int8;
  step.attention_value_cache_int8 = attention_block.attention_value_cache_int8;
  if (int8_ffn_block != nullptr) {
    step.int8_ffn_source = int8_ffn_block->ffn.source;
    step.int8_ffn_input_rmsnorm_int8_fused = int8_ffn_block->ffn.input_rmsnorm_int8_fused;
    step.int8_ffn_int8_repack_cache_used = int8_ffn_block->ffn.int8_repack_cache_used;
    step.int8_ffn_int8_repack_cache_path = int8_ffn_block->ffn.int8_repack_cache_path;
    step.int8_ffn_execution_format = int8_ffn_block->ffn.execution_format;
    step.int8_ffn_gate_up_silu_fusion_used = false;
  } else {
    step.int8_ffn_source = int8_ffn_executor->source();
    step.int8_ffn_input_rmsnorm_int8_fused = true;
    step.int8_ffn_int8_repack_cache_used = int8_ffn_executor->int8_repack_cache_used();
    step.int8_ffn_int8_repack_cache_path = int8_ffn_executor->int8_repack_cache_path();
    step.int8_ffn_execution_format = int8_ffn_executor->execution_format();
    step.int8_ffn_gate_up_silu_fusion_used = int8_ffn_executor->gate_up_silu_fusion_used();
  }
  step.q_projection_execution_count =
      to_size(attention_block.q_projection_execution_count,
              "CUDA session greedy decode INT8 FFN q projection count");
  step.k_projection_execution_count =
      to_size(attention_block.k_projection_execution_count,
              "CUDA session greedy decode INT8 FFN k projection count");
  step.v_projection_execution_count =
      to_size(attention_block.v_projection_execution_count,
              "CUDA session greedy decode INT8 FFN v projection count");
  step.attention_q_projection_kernel_elapsed_ms =
      attention_block.qkv.q_projection.kernel_elapsed_ms;
  step.attention_k_projection_kernel_elapsed_ms =
      attention_block.qkv.k_projection.kernel_elapsed_ms;
  step.attention_v_projection_kernel_elapsed_ms =
      attention_block.qkv.v_projection.kernel_elapsed_ms;
  step.attention_output_projection_kernel_elapsed_ms =
      attention_block.attention.output_projection.kernel_elapsed_ms;
  if (int8_ffn_block != nullptr) {
    step.ffn_gate_projection_kernel_elapsed_ms =
        int8_ffn_block->ffn.gate_projection.kernel_elapsed_ms;
    step.ffn_up_projection_kernel_elapsed_ms = int8_ffn_block->ffn.up_projection.kernel_elapsed_ms;
    step.ffn_down_projection_kernel_elapsed_ms =
        int8_ffn_block->ffn.down_projection.kernel_elapsed_ms;
  }
  ExecutionTensorCoverage coverage;
  add_execution_tensor(coverage, attention_block.qkv.q);
  add_execution_tensor(coverage, attention_block.qkv.k);
  add_execution_tensor(coverage, attention_block.qkv.v);
  add_execution_tensor(coverage, attention_block.attention.output);
  if (int8_ffn_block != nullptr) {
    add_execution_tensor(coverage, int8_ffn_block->ffn.gate);
    add_execution_tensor(coverage, int8_ffn_block->ffn.up);
    add_execution_tensor(coverage, int8_ffn_block->ffn.down);
  } else {
    add_execution_tensor(coverage, int8_ffn_executor->gate());
    add_execution_tensor(coverage, int8_ffn_executor->up());
    add_execution_tensor(coverage, int8_ffn_executor->down());
  }
  assign_execution_tensor_coverage(step, coverage);
  return step;
}

std::string hybrid_execution_format(const Qwen35HybridLayerRuntimeState& state) {
  if (state.qkv.execution_format == state.attn_gate.execution_format &&
      state.qkv.execution_format == state.ssm_alpha.execution_format &&
      state.qkv.execution_format == state.ssm_beta.execution_format &&
      state.qkv.execution_format == state.ssm_out.execution_format) {
    return state.qkv.execution_format;
  }
  return "mixed_execution_formats";
}

struct Qwen35HybridLayerKernelTiming {
  double input_quant_reduction_elapsed_ms{};
  double input_quant_kernel_elapsed_ms{};
  double qkv_projection_kernel_elapsed_ms{};
  double attn_gate_projection_kernel_elapsed_ms{};
  double ssm_alpha_projection_kernel_elapsed_ms{};
  double ssm_beta_projection_kernel_elapsed_ms{};
  double conv_kernel_elapsed_ms{};
  double prepare_kernel_elapsed_ms{};
  double delta_net_kernel_elapsed_ms{};
  double headwise_rms_kernel_elapsed_ms{};
  double final_gate_kernel_elapsed_ms{};
  double ssm_out_quant_reduction_elapsed_ms{};
  double ssm_out_quant_kernel_elapsed_ms{};
  double ssm_out_projection_kernel_elapsed_ms{};

  double total_elapsed_ms() const {
    return input_quant_reduction_elapsed_ms + input_quant_kernel_elapsed_ms +
           qkv_projection_kernel_elapsed_ms + attn_gate_projection_kernel_elapsed_ms +
           ssm_alpha_projection_kernel_elapsed_ms + ssm_beta_projection_kernel_elapsed_ms +
           conv_kernel_elapsed_ms + prepare_kernel_elapsed_ms + delta_net_kernel_elapsed_ms +
           headwise_rms_kernel_elapsed_ms + final_gate_kernel_elapsed_ms +
           ssm_out_quant_reduction_elapsed_ms + ssm_out_quant_kernel_elapsed_ms +
           ssm_out_projection_kernel_elapsed_ms;
  }
};

void assign_qwen35_hybrid_layer_kernel_timing(CudaSessionGreedyDecodeLayerStep& step,
                                              const Qwen35HybridLayerKernelTiming& timing) {
  step.hybrid_input_quant_reduction_elapsed_ms = timing.input_quant_reduction_elapsed_ms;
  step.hybrid_input_quant_kernel_elapsed_ms = timing.input_quant_kernel_elapsed_ms;
  step.hybrid_qkv_projection_kernel_elapsed_ms = timing.qkv_projection_kernel_elapsed_ms;
  step.hybrid_attn_gate_projection_kernel_elapsed_ms =
      timing.attn_gate_projection_kernel_elapsed_ms;
  step.hybrid_ssm_alpha_projection_kernel_elapsed_ms =
      timing.ssm_alpha_projection_kernel_elapsed_ms;
  step.hybrid_ssm_beta_projection_kernel_elapsed_ms = timing.ssm_beta_projection_kernel_elapsed_ms;
  step.hybrid_conv_kernel_elapsed_ms = timing.conv_kernel_elapsed_ms;
  step.hybrid_prepare_kernel_elapsed_ms = timing.prepare_kernel_elapsed_ms;
  step.hybrid_delta_net_kernel_elapsed_ms = timing.delta_net_kernel_elapsed_ms;
  step.hybrid_headwise_rms_kernel_elapsed_ms = timing.headwise_rms_kernel_elapsed_ms;
  step.hybrid_final_gate_kernel_elapsed_ms = timing.final_gate_kernel_elapsed_ms;
  step.hybrid_ssm_out_quant_reduction_elapsed_ms = timing.ssm_out_quant_reduction_elapsed_ms;
  step.hybrid_ssm_out_quant_kernel_elapsed_ms = timing.ssm_out_quant_kernel_elapsed_ms;
  step.hybrid_ssm_out_projection_kernel_elapsed_ms = timing.ssm_out_projection_kernel_elapsed_ms;
  step.hybrid_kernel_elapsed_ms_total = timing.total_elapsed_ms();
}

CudaSessionGreedyDecodeLayerStep summarize_qwen35_hybrid_layer_step(
    const Qwen35HybridLayerRuntimeState& state, const CudaInt8FfnExecutionResult* int8_ffn_ffn,
    const Qwen35HybridLayerKernelTiming& timing, std::uint64_t token_index,
    std::uint64_t context_length, std::uint64_t visible_context_length) {
  CudaSessionGreedyDecodeLayerStep step;
  step.layer_index = state.layer_index;
  step.token_index = token_index;
  step.hidden_size = state.hidden_size;
  step.attention_q_size = state.qk_rows;
  step.attention_kv_size = 0;
  step.ffn_intermediate_size = int8_ffn_ffn != nullptr
                                   ? int8_ffn_ffn->ffn_intermediate_size
                                   : state.ffn_executor->ffn_intermediate_size();
  step.context_length = context_length;
  step.visible_context_length = visible_context_length;
  step.head_count = state.time_step_rank;
  step.kv_head_count = 0;
  step.head_dim = state.state_size;
  step.hybrid_state_update_ready = true;
  step.standard_block_ready = true;
  step.attention_block_ready = true;
  step.ffn_block_ready = true;
  step.attention_qkv_source =
      combined_source(state.qkv.source, state.attn_gate.source, state.ssm_alpha.source,
                      state.ssm_beta.source, state.ssm_out.source);
  step.attention_qkv_int8_runtime_ready = true;
  step.attention_qkv_int8_repack_cache_used =
      state.qkv.int8_repack_cache_used || state.attn_gate.int8_repack_cache_used ||
      state.ssm_alpha.int8_repack_cache_used || state.ssm_beta.int8_repack_cache_used ||
      state.ssm_out.int8_repack_cache_used;
  step.attention_qkv_int8_repack_cache_path = first_non_empty_path(
      state.qkv.int8_repack_cache_path, state.attn_gate.int8_repack_cache_path,
      state.ssm_alpha.int8_repack_cache_path, state.ssm_beta.int8_repack_cache_path,
      state.ssm_out.int8_repack_cache_path);
  step.attention_qkv_execution_format = hybrid_execution_format(state);
  step.q_projection_execution_count = 1;
  step.attention_q_projection_kernel_elapsed_ms = timing.qkv_projection_kernel_elapsed_ms;
  if (int8_ffn_ffn != nullptr) {
    step.ffn_gate_projection_kernel_elapsed_ms = int8_ffn_ffn->gate_projection.kernel_elapsed_ms;
    step.ffn_up_projection_kernel_elapsed_ms = int8_ffn_ffn->up_projection.kernel_elapsed_ms;
    step.ffn_down_projection_kernel_elapsed_ms = int8_ffn_ffn->down_projection.kernel_elapsed_ms;
    step.int8_ffn_source = int8_ffn_ffn->source;
    step.int8_ffn_input_rmsnorm_int8_fused = int8_ffn_ffn->input_rmsnorm_int8_fused;
    step.int8_ffn_int8_repack_cache_used = int8_ffn_ffn->int8_repack_cache_used;
    step.int8_ffn_int8_repack_cache_path = int8_ffn_ffn->int8_repack_cache_path;
    step.int8_ffn_execution_format = int8_ffn_ffn->execution_format;
    step.int8_ffn_gate_up_silu_fusion_used = false;
  } else {
    step.int8_ffn_source = state.ffn_executor->source();
    step.int8_ffn_input_rmsnorm_int8_fused = true;
    step.int8_ffn_int8_repack_cache_used = state.ffn_executor->int8_repack_cache_used();
    step.int8_ffn_int8_repack_cache_path = state.ffn_executor->int8_repack_cache_path();
    step.int8_ffn_execution_format = state.ffn_executor->execution_format();
    step.int8_ffn_gate_up_silu_fusion_used = state.ffn_executor->gate_up_silu_fusion_used();
  }
  ExecutionTensorCoverage coverage;
  add_execution_tensor(coverage, state.qkv);
  add_execution_tensor(coverage, state.attn_gate);
  add_execution_tensor(coverage, state.ssm_alpha);
  add_execution_tensor(coverage, state.ssm_beta);
  add_execution_tensor(coverage, state.ssm_out);
  if (int8_ffn_ffn != nullptr) {
    add_execution_tensor(coverage, int8_ffn_ffn->gate);
    add_execution_tensor(coverage, int8_ffn_ffn->up);
    add_execution_tensor(coverage, int8_ffn_ffn->down);
  } else {
    add_execution_tensor(coverage, state.ffn_executor->gate());
    add_execution_tensor(coverage, state.ffn_executor->up());
    add_execution_tensor(coverage, state.ffn_executor->down());
  }
  assign_execution_tensor_coverage(step, coverage);
  assign_qwen35_hybrid_layer_kernel_timing(step, timing);
  return step;
}

void prepare_qwen35_hybrid_fast_ffn(PreparedCudaSession& session,
                                    Qwen35HybridLayerRuntimeState& state, std::uint64_t layer_index,
                                    const CudaSessionGreedyDecodeOptions& options) {
  if (session.layer_block_runner == nullptr) {
    throw std::runtime_error("CUDA session qwen35 hybrid requires a layer block runner");
  }
  const auto norm_tensor_name = options.ffn_norm_tensor_name.empty() ? state.ffn_norm_tensor_name
                                                                     : options.ffn_norm_tensor_name;
  if (state.ffn_norm_weight == nullptr || state.ffn_norm_weight_tensor_name != norm_tensor_name) {
    CudaLayerRmsNormOptions ffn_norm_options;
    ffn_norm_options.layer_index = layer_index;
    ffn_norm_options.tensor_name = norm_tensor_name;
    ffn_norm_options.epsilon = options.epsilon;
    state.ffn_norm_weight =
        &resolve_cuda_layer_rmsnorm_weight(session.model, ffn_norm_options, state.hidden_size);
    state.ffn_norm_weight_tensor_name = norm_tensor_name;
  }
  if (state.ffn_executor == nullptr) {
    CudaInt8FfnOptions ffn_options;
    ffn_options.device_index = session.model.options.device_index;
    ffn_options.layer_index = layer_index;
    ffn_options.int8_repack_cache_path = session.model.options.int8_repack_cache_path;
    ffn_options.int8_repack_cache_required = session.model.options.int8_repack_cache_required;
    ffn_options.int8_weight_bits = session.model.options.int8_weight_bits;
    ffn_options.w6_precision_policy = session.model.options.w6_precision_policy;
    state.ffn_executor = &session.layer_block_runner->int8_ffn_executor(ffn_options);
  }
  if (state.ffn_output_buffer == nullptr) {
    throw std::runtime_error("CUDA session qwen35 hybrid FFN output workspace is not initialized");
  }
}

void execute_qwen35_hybrid_fast_layer(Qwen35HybridLayerRuntimeState& state,
                                      const CudaSessionGreedyDecodeOptions& options,
                                      const cubulate::cuda::DeviceBuffer& residual_input,
                                      cubulate::cuda::DeviceBuffer& attention_residual,
                                      cubulate::cuda::DeviceBuffer& residual_output) {
  if (state.attention_norm_weight == nullptr || state.ffn_norm_weight == nullptr ||
      state.ffn_executor == nullptr) {
    throw std::runtime_error("CUDA session qwen35 hybrid fast state is not initialized");
  }
  (void)cubulate::cuda::rms_norm_f32_quantize_int8_symmetric_device_scale_into(
      residual_input, *state.attention_norm_weight, *state.input_quant_buffer,
      *state.input_quant_scale_buffer, state.hidden_size, options.epsilon);
  const bool use_quad_projection =
      options.fuse_qwen35_hybrid_projection_quad &&
      state.qkv.effective_weight_bits == 8 && state.attn_gate.effective_weight_bits == 8 &&
      state.ssm_alpha.effective_weight_bits == 8 && state.ssm_beta.effective_weight_bits == 8 &&
      state.qkv.cols == state.attn_gate.cols && state.qkv.cols == state.ssm_alpha.cols &&
      state.qkv.cols == state.ssm_beta.cols && state.qkv.rows >= state.attn_gate.rows &&
      state.attn_gate.rows >= state.ssm_alpha.rows && state.ssm_alpha.rows == state.ssm_beta.rows;
  if (use_quad_projection) {
    (void)cubulate::cuda::int8_rowwise_quad_prefix_matvec_f32_device_scale_into(
        *state.qkv.weight_values, *state.qkv.row_scales, state.qkv.rows,
        *state.attn_gate.weight_values, *state.attn_gate.row_scales, state.attn_gate.rows,
        *state.ssm_alpha.weight_values, *state.ssm_alpha.row_scales, state.ssm_alpha.rows,
        *state.ssm_beta.weight_values, *state.ssm_beta.row_scales, state.ssm_beta.rows,
        state.qkv.cols, *state.input_quant_buffer, *state.input_quant_scale_buffer,
        *state.qkv_output_buffer, *state.attn_gate_output_buffer, *state.ssm_alpha_output_buffer,
        *state.ssm_beta_output_buffer);
  } else if (state.qkv.cols == state.attn_gate.cols && state.qkv.rows >= state.attn_gate.rows) {
    (void)cubulate::cuda::int8_rowwise_prefix_dual_matvec_f32_device_scale_into(
        *state.qkv.weight_values, *state.qkv.row_scales, state.qkv.rows,
        *state.attn_gate.weight_values, *state.attn_gate.row_scales, state.attn_gate.rows,
        state.qkv.cols, *state.input_quant_buffer, *state.input_quant_scale_buffer,
        *state.qkv_output_buffer, *state.attn_gate_output_buffer);
  } else {
    (void)cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
        *state.qkv.weight_values, *state.qkv.row_scales, state.qkv.rows, state.qkv.cols,
        *state.input_quant_buffer, *state.input_quant_scale_buffer, *state.qkv_output_buffer,
        to_size(state.qkv.rows, "CUDA session qwen35 hybrid QKV rows"));
    (void)cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
        *state.attn_gate.weight_values, *state.attn_gate.row_scales, state.attn_gate.rows,
        state.attn_gate.cols, *state.input_quant_buffer, *state.input_quant_scale_buffer,
        *state.attn_gate_output_buffer,
        to_size(state.attn_gate.rows, "CUDA session qwen35 hybrid attention gate rows"));
  }
  if (!use_quad_projection && state.ssm_alpha.rows == state.ssm_beta.rows &&
      state.ssm_alpha.cols == state.ssm_beta.cols) {
    const auto alpha_beta_rows = to_size(state.ssm_alpha.rows, "CUDA session qwen35 hybrid alpha rows");
    const auto use_alpha_beta_warp =
        options.fuse_qwen35_hybrid_alpha_beta_warp &&
        state.ssm_alpha.effective_weight_bits == 8 && state.ssm_beta.effective_weight_bits == 8 &&
        state.ssm_alpha.cols >= 256 && (state.ssm_alpha.cols & 3U) == 0U;
    if (use_alpha_beta_warp) {
      (void)cubulate::cuda::int8_rowwise_dual_matvec_f32_device_scale_warp_per_row_into(
          *state.ssm_alpha.weight_values, *state.ssm_alpha.row_scales,
          *state.ssm_beta.weight_values, *state.ssm_beta.row_scales, state.ssm_alpha.rows,
          state.ssm_alpha.cols, *state.input_quant_buffer, *state.input_quant_scale_buffer,
          *state.ssm_alpha_output_buffer, *state.ssm_beta_output_buffer, alpha_beta_rows);
    } else {
      (void)cubulate::cuda::int8_rowwise_dual_matvec_f32_device_scale_into(
          *state.ssm_alpha.weight_values, *state.ssm_alpha.row_scales, *state.ssm_beta.weight_values,
          *state.ssm_beta.row_scales, state.ssm_alpha.rows, state.ssm_alpha.cols,
          *state.input_quant_buffer, *state.input_quant_scale_buffer, *state.ssm_alpha_output_buffer,
          *state.ssm_beta_output_buffer, alpha_beta_rows);
    }
  } else if (!use_quad_projection) {
    (void)cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
        *state.ssm_alpha.weight_values, *state.ssm_alpha.row_scales, state.ssm_alpha.rows,
        state.ssm_alpha.cols, *state.input_quant_buffer, *state.input_quant_scale_buffer,
        *state.ssm_alpha_output_buffer,
        to_size(state.ssm_alpha.rows, "CUDA session qwen35 hybrid alpha rows"));
    (void)cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
        *state.ssm_beta.weight_values, *state.ssm_beta.row_scales, state.ssm_beta.rows,
        state.ssm_beta.cols, *state.input_quant_buffer, *state.input_quant_scale_buffer,
        *state.ssm_beta_output_buffer,
        to_size(state.ssm_beta.rows, "CUDA session qwen35 hybrid beta rows"));
  }
  // The fused launch is specialized for the production Qwen3.5 geometry. Keep
  // the general path for fixtures and future model variants so graph capture
  // does not fail merely because their SSM shape is different.
  if (options.fuse_qwen35_hybrid_conv_prepare && state.state_size == 128 && state.group_count != 0 &&
      state.time_step_rank == state.group_count * 2) {
    (void)cubulate::cuda::qwen35_conv_prepare_f32_device_into(
        *state.qkv_output_buffer, *state.ssm_conv1d_buffer, *state.conv_state_buffer,
        state.conv_kernel, *state.ssm_alpha_output_buffer, *state.ssm_beta_output_buffer,
        *state.ssm_dt_bias_buffer, *state.ssm_a_buffer, *state.q_values_buffer,
        *state.k_values_buffer, *state.v_values_buffer, *state.g_values_buffer,
        *state.beta_values_buffer, state.state_size, state.group_count, state.time_step_rank,
        options.epsilon);
  } else {
    (void)cubulate::cuda::qwen35_conv_step_f32_device_into(
        *state.qkv_output_buffer, *state.ssm_conv1d_buffer, *state.conv_state_buffer,
        *state.conv_output_buffer, state.conv_kernel, state.conv_channel_count);
    (void)cubulate::cuda::qwen35_prepare_f32_device_into(
        *state.conv_output_buffer, *state.ssm_alpha_output_buffer, *state.ssm_beta_output_buffer,
        *state.ssm_dt_bias_buffer, *state.ssm_a_buffer, *state.q_values_buffer,
        *state.k_values_buffer, *state.v_values_buffer, *state.g_values_buffer,
        *state.beta_values_buffer, state.state_size, state.group_count, state.time_step_rank,
        options.epsilon);
  }
  if (state.state_size == 128) {
    (void)cubulate::cuda::qwen35_gated_delta_net_state128_headwise_rms_f32_device_into(
        *state.q_values_buffer, *state.k_values_buffer, *state.v_values_buffer,
        *state.g_values_buffer, *state.beta_values_buffer, *state.ssm_norm_buffer,
        *state.ssm_state_buffer, *state.ssm_out_input_buffer, state.time_step_rank,
        options.epsilon);
  } else {
    (void)cubulate::cuda::qwen35_gated_delta_net_f32_device_into(
        *state.q_values_buffer, *state.k_values_buffer, *state.v_values_buffer,
        *state.g_values_buffer, *state.beta_values_buffer, *state.ssm_state_buffer,
        *state.delta_output_buffer, state.state_size, state.time_step_rank);
    (void)cubulate::cuda::qwen35_headwise_rms_norm_f32_device_into(
        *state.delta_output_buffer, *state.ssm_norm_buffer, *state.ssm_out_input_buffer,
        state.state_size, state.time_step_rank, options.epsilon);
  }
  (void)cubulate::cuda::silu_gate_quantize_f32_to_int8_symmetric_device_scale_into(
      *state.attn_gate_output_buffer, *state.ssm_out_input_buffer, *state.ssm_out_quant_buffer,
      *state.ssm_out_quant_partials_buffer, *state.ssm_out_quant_scale_buffer, state.inner_size);
  (void)cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
      *state.ssm_out.weight_values, *state.ssm_out.row_scales, state.ssm_out.rows,
      state.ssm_out.cols, *state.ssm_out_quant_buffer, *state.ssm_out_quant_scale_buffer,
      *state.ssm_out_output_buffer,
      to_size(state.ssm_out.rows, "CUDA session qwen35 hybrid out rows"));
  if (options.fuse_qwen35_hybrid_output_residual_add &&
      state.ffn_executor->supports_fused_output_residual_add_fast()) {
    state.ffn_executor->run_fused_residual_rmsnorm_quantized_add_fast(
        residual_input, *state.ssm_out_output_buffer, attention_residual, *state.ffn_norm_weight,
        options.epsilon, residual_output, options.fuse_int8_ffn_gate_up_silu);
  } else {
    state.ffn_executor->run_fused_residual_rmsnorm_quantized_fast(
        residual_input, *state.ssm_out_output_buffer, attention_residual, *state.ffn_norm_weight,
        options.epsilon, *state.ffn_output_buffer, options.fuse_int8_ffn_gate_up_silu);
    (void)cubulate::cuda::add_f32_device_into(attention_residual, *state.ffn_output_buffer,
                                          residual_output, state.hidden_size);
  }
}

GraphKey make_prefill_graph_key(const PreparedCudaSession& session,
                                const CudaSessionGreedyDecodeOptions& options,
                                std::uint64_t layer_count) {
    GraphKey key;
    key.enabled = true;
    key.model_fingerprint = session.model_info.path.string();
    // A graph is valid only for the exact model execution contract and the
    // backend route that produced it.  Keep both identities in the existing
    // execution_plan_hash field so old GraphKey schema consumers remain
    // compatible while KV/quant policy changes force a cache miss.
    const auto execution_contract_hash = session.model.execution_contract.has_value()
                                             ? session.model.execution_contract->hash()
                                             : 0;
    const auto execution_route_hash = session.execution_route != nullptr
                                          ? session.execution_route->stable_hash()
                                          : 0;
    key.execution_plan_hash =
        graph_execution_identity(execution_contract_hash, execution_route_hash);
    key.backend = "cuda";
    key.device_profile = session.execution_route != nullptr
                             ? session.execution_route->device.id.debug_string()
                             : "unknown";
    key.kernel_abi = session.execution_route != nullptr
                         ? session.execution_route->selected_graph_kernel()
                         : "legacy";
    key.quant_profile = "w" +
                        std::to_string(static_cast<unsigned int>(
                            session.model.options.int8_weight_bits)) +
                        "a8";
    if (session.model.options.int8_weight_bits == 6) {
      key.quant_profile += ":" + cuda_w6_precision_policy_cache_key(
                                     session.model.options.w6_precision_policy);
    }
    key.kv_format_hash =
        std::to_string(stable_hash64(std::to_string(session.kv_cache.plan.bytes_per_element) +
                                     ":" + std::to_string(session.kv_cache.plan.head_dim) +
                                     ":" + std::to_string(session.kv_cache.plan.kv_head_count_total) +
                                     ":" + std::to_string(session.kv_cache.plan.context_length)));
    key.token_count = 1;
    key.request_count = 1;
    key.context_bucket = session.kv_cache.plan.context_length;
    key.mtp_draft_length = 0;
    key.uniform = true;
    key.mixed_prefill_decode = false;
    std::string bindings;
    const auto append_pointer = [&](const void* pointer) {
      bindings += std::to_string(reinterpret_cast<std::uintptr_t>(pointer));
      bindings.push_back(';');
    };
    bindings += std::to_string(options.layer_start) + ";" + std::to_string(layer_count) + ";";
    bindings += std::to_string(options.epsilon) + ";" + std::to_string(options.score_scale) + ";";
    bindings += options.ffn_norm_tensor_name + ";";
    bindings += options.fuse_qwen35_hybrid_output_residual_add ? "1;" : "0;";
    bindings += options.fuse_qwen35_hybrid_conv_prepare ? "1;" : "0;";
    bindings += options.fuse_qwen35_hybrid_alpha_beta_warp ? "1;" : "0;";
    bindings += options.fuse_qwen35_hybrid_projection_quad ? "1;" : "0;";
    bindings += options.fuse_int8_ffn_gate_up_silu ? "1;" : "0;";
    bindings += options.use_int8_kv_attention_graph ? "1;" : "0;";
    append_pointer(session.decode_hidden_input_buffer != nullptr
                       ? session.decode_hidden_input_buffer->data()
                       : nullptr);
    append_pointer(session.decode_attention_residual_buffer != nullptr
                       ? session.decode_attention_residual_buffer->data()
                       : nullptr);
    append_pointer(session.decode_residual_a_buffer != nullptr
                       ? session.decode_residual_a_buffer->data()
                       : nullptr);
    append_pointer(session.decode_residual_b_buffer != nullptr
                       ? session.decode_residual_b_buffer->data()
                       : nullptr);
    for (const auto& layer : session.kv_cache.layers) {
      append_pointer(layer.key_buffer != nullptr ? layer.key_buffer->data() : nullptr);
      append_pointer(layer.value_buffer != nullptr ? layer.value_buffer->data() : nullptr);
      append_pointer(layer.key_scale_buffer != nullptr ? layer.key_scale_buffer->data() : nullptr);
      append_pointer(layer.value_scale_buffer != nullptr ? layer.value_scale_buffer->data() : nullptr);
    }
    key.buffer_binding_hash = stable_hash64(bindings);
    return key;
}

bool prefill_layer_sequence_graph_matches(
    const PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options,
    std::uint64_t layer_count) {
  const auto graph_key = make_prefill_graph_key(session, options, layer_count);
  const bool graph_available =
      session.prefill_graph_manager_used && session.graph_manager != nullptr
          ? session.graph_manager->find(graph_key) != nullptr &&
                session.graph_manager->find(graph_key)->launchable()
          : session.prefill_layer_sequence_graph_exec != nullptr;
  return graph_available &&
         session.decode_hidden_input_buffer != nullptr &&
         session.decode_residual_a_buffer != nullptr && session.decode_residual_b_buffer != nullptr &&
         session.prefill_graph_input == session.decode_hidden_input_buffer->data() &&
         session.prefill_graph_layer_start == options.layer_start &&
         session.prefill_graph_layer_count == layer_count &&
         session.prefill_graph_epsilon == options.epsilon &&
         session.prefill_graph_score_scale == options.score_scale &&
         session.prefill_graph_fused_output_residual_add ==
             options.fuse_qwen35_hybrid_output_residual_add &&
         session.prefill_graph_fused_conv_prepare == options.fuse_qwen35_hybrid_conv_prepare &&
         session.prefill_graph_fused_alpha_beta_warp == options.fuse_qwen35_hybrid_alpha_beta_warp &&
         session.prefill_graph_fused_projection_quad ==
             options.fuse_qwen35_hybrid_projection_quad &&
         session.prefill_graph_fused_ffn_gate_up_silu == options.fuse_int8_ffn_gate_up_silu &&
         session.prefill_graph_int8_kv_attention == options.use_int8_kv_attention_graph &&
         session.prefill_graph_key == graph_key;
}

void update_prefill_visible_context_lengths(PreparedCudaSession& session,
                                            std::uint64_t layer_start,
                                            std::uint64_t layer_count,
                                            std::uint64_t visible_context_length) {
  const auto layer_end = checked_add_u64(layer_start, layer_count,
                                         "CUDA session prefill graph layer end");
  for (std::uint64_t layer_index = layer_start; layer_index < layer_end; ++layer_index) {
    if (is_model_hybrid_layer(session.model, layer_index)) {
      continue;
    }
    const auto state_it = session.standard_int8_attention_layers.find(layer_index);
    if (state_it == session.standard_int8_attention_layers.end() ||
        !state_it->second.initialized || state_it->second.visible_context_length_buffer == nullptr ||
        state_it->second.visible_context_length_host_buffer == nullptr) {
      throw std::runtime_error(
          "CUDA session prefill graph standard attention state is not initialized");
    }
    auto& state = state_it->second;
    cubulate::cuda::write_u64_device_async(*state.visible_context_length_buffer,
                                       visible_context_length);
  }
}

void execute_prefill_layer_sequence_graph_body(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options,
    std::uint64_t layer_count, const cubulate::cuda::DeviceBuffer& residual_input,
    cubulate::cuda::DeviceBuffer& residual_a, cubulate::cuda::DeviceBuffer& residual_b) {
  if (session.kv_cache.plan.bytes_per_element != sizeof(std::uint16_t)) {
    throw std::runtime_error(
        "CUDA session prefill graph currently supports only FP16 KV cache");
  }
  const auto layer_end_exclusive =
      checked_add_u64(options.layer_start, layer_count,
                      "CUDA session prefill graph layer range");
  const cubulate::cuda::DeviceBuffer* current = &residual_input;
  cubulate::cuda::DeviceBuffer* next = &residual_a;
  auto& attention_residual = *session.decode_attention_residual_buffer;
  for (std::uint64_t layer_index = options.layer_start; layer_index < layer_end_exclusive;
       ++layer_index) {
    if (is_model_hybrid_layer(session.model, layer_index)) {
      auto state_it = session.qwen35_hybrid_layers.find(layer_index);
      if (state_it == session.qwen35_hybrid_layers.end() || !state_it->second.initialized ||
          state_it->second.ffn_executor == nullptr) {
        throw std::runtime_error(
            "CUDA session prefill graph Qwen3.5 hybrid state is not initialized");
      }
      execute_qwen35_hybrid_fast_layer(state_it->second, options, *current, attention_residual,
                                       *next);
    } else {
      auto attention_it = session.standard_int8_attention_layers.find(layer_index);
      if (attention_it == session.standard_int8_attention_layers.end() ||
          !attention_it->second.initialized || attention_it->second.qkv_executor == nullptr ||
          attention_it->second.output_executor == nullptr) {
        throw std::runtime_error(
            "CUDA session prefill graph standard attention state is not initialized");
      }
      const auto ffn_plan = build_layer_execution_plan(session.model.weight_bindings, layer_index);
      const auto ffn_norm_tensor_name =
          resolve_layer_ffn_norm_tensor_name(ffn_plan, options.ffn_norm_tensor_name);
      auto ffn_it = session.standard_int8_ffn_layers.find(layer_index);
      if (ffn_it == session.standard_int8_ffn_layers.end() || ffn_it->second.ffn_executor == nullptr ||
          ffn_it->second.norm_weight == nullptr || ffn_it->second.output_buffer == nullptr) {
        throw std::runtime_error("CUDA session prefill graph standard FFN state is not initialized");
      }
      if (!options.ffn_norm_tensor_name.empty() &&
          ffn_it->second.norm_weight_tensor_name != ffn_norm_tensor_name) {
        throw std::runtime_error(
            "CUDA session prefill graph FFN norm tensor does not match initialized state");
      }
      if (layer_index >= session.kv_cache.layers.size()) {
        throw std::runtime_error("CUDA session prefill graph layer is outside KV cache");
      }
      const auto score_scale = resolve_standard_attention_score_scale(
          options.score_scale, attention_it->second.head_dim);
      execute_standard_int8_attention_f16_graph_body(
          session.kv_cache, options, attention_it->second, ffn_it->second,
          session.kv_cache.layers.at(to_size(layer_index, "CUDA session prefill graph layer")),
          *current, attention_residual, *next, score_scale);
    }
    current = next;
    next = next == &residual_a ? &residual_b : &residual_a;
  }
}

void capture_prefill_layer_sequence_graph(PreparedCudaSession& session,
                                          const CudaSessionGreedyDecodeOptions& options,
                                          std::uint64_t layer_count) {
  if (prefill_layer_sequence_graph_matches(session, options, layer_count)) {
    return;
  }
  if (session.prefill_layer_sequence_graph_exec != nullptr) {
    session.prefill_layer_sequence_graph_exec.reset();
  }
  session.prefill_graph_manager_used = false;
  session.prefill_graph_key = {};
  session.prefill_graph_failure_reason.clear();
  if (session.decode_hidden_input_buffer == nullptr || session.decode_attention_residual_buffer == nullptr ||
      session.decode_residual_a_buffer == nullptr || session.decode_residual_b_buffer == nullptr) {
    throw std::runtime_error("CUDA session prefill graph decode workspaces are not initialized");
  }
  check_cuda(cudaStreamSynchronize(cudaStreamPerThread),
             "cudaStreamSynchronize CUDA session prefill graph warmup");
  update_prefill_visible_context_lengths(session, options.layer_start, layer_count, 1);
  check_cuda(cudaStreamSynchronize(cudaStreamPerThread),
             "cudaStreamSynchronize CUDA session prefill graph context");

  // Prefer the backend-owned graph lifecycle when it is available. The
  // legacy raw graph below remains the fallback for capture failures and
  // unsupported drivers, preserving the pre-existing execution behavior.
  if (session.graph_manager != nullptr && session.execution_stream != nullptr &&
      session.execution_route != nullptr && session.execution_route->graph_capture_available()) {
    const auto key = make_prefill_graph_key(session, options, layer_count);
    try {
      const auto prepared = session.graph_manager->prepare(key);
      if (prepared.should_capture) {
        bool capture_active = false;
        try {
          session.graph_manager->begin_capture(key, *session.execution_stream);
          capture_active = true;
          execute_prefill_layer_sequence_graph_body(
              session, options, layer_count, *session.decode_hidden_input_buffer,
              *session.decode_residual_a_buffer, *session.decode_residual_b_buffer);
          session.graph_manager->end_capture(key, *session.execution_stream);
          capture_active = false;
        } catch (...) {
          if (capture_active) {
            cudaGraph_t abandoned_graph{};
            (void)cudaStreamEndCapture(cudaStreamPerThread, &abandoned_graph);
            if (abandoned_graph != nullptr) (void)cudaGraphDestroy(abandoned_graph);
          }
          throw;
        }
      }
      const auto* record = session.graph_manager->find(key);
      if (record != nullptr && record->launchable()) {
        session.prefill_graph_manager_used = true;
        session.prefill_graph_key = key;
        session.prefill_graph_input = session.decode_hidden_input_buffer->data();
        session.prefill_graph_output =
            (layer_count & 1U) != 0U ? session.decode_residual_a_buffer->data()
                                     : session.decode_residual_b_buffer->data();
        session.prefill_graph_layer_start = options.layer_start;
        session.prefill_graph_layer_count = layer_count;
        session.prefill_graph_epsilon = options.epsilon;
        session.prefill_graph_score_scale = options.score_scale;
        session.prefill_graph_fused_output_residual_add =
            options.fuse_qwen35_hybrid_output_residual_add;
        session.prefill_graph_fused_conv_prepare = options.fuse_qwen35_hybrid_conv_prepare;
        session.prefill_graph_fused_alpha_beta_warp = options.fuse_qwen35_hybrid_alpha_beta_warp;
        session.prefill_graph_fused_projection_quad = options.fuse_qwen35_hybrid_projection_quad;
        session.prefill_graph_fused_ffn_gate_up_silu = options.fuse_int8_ffn_gate_up_silu;
        session.prefill_graph_int8_kv_attention = options.use_int8_kv_attention_graph;
        return;
      }
    } catch (const std::exception& error) {
      session.prefill_graph_failure_reason = error.what();
      try {
        session.graph_manager->mark_fallback(key, error.what());
      } catch (...) {
      }
      // Fall through to the exact legacy capture path below.
    }
  }

  cudaGraph_t graph{};
  check_cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal),
             "cudaStreamBeginCapture CUDA session prefill layer sequence");
  execute_prefill_layer_sequence_graph_body(
      session, options, layer_count, *session.decode_hidden_input_buffer,
      *session.decode_residual_a_buffer, *session.decode_residual_b_buffer);
  check_cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph),
             "cudaStreamEndCapture CUDA session prefill layer sequence");
  cudaGraphExec_t graph_exec{};
  check_cuda(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0),
             "cudaGraphInstantiate CUDA session prefill layer sequence");
  check_cuda(cudaGraphDestroy(graph), "cudaGraphDestroy CUDA session prefill layer sequence");
  session.prefill_layer_sequence_graph_exec = make_cuda_graph_exec_owner(graph_exec);
  session.prefill_graph_key = make_prefill_graph_key(session, options, layer_count);
  session.prefill_graph_input = session.decode_hidden_input_buffer->data();
  session.prefill_graph_output =
      (layer_count & 1U) != 0U ? session.decode_residual_a_buffer->data()
                               : session.decode_residual_b_buffer->data();
  session.prefill_graph_layer_start = options.layer_start;
  session.prefill_graph_layer_count = layer_count;
  session.prefill_graph_epsilon = options.epsilon;
  session.prefill_graph_score_scale = options.score_scale;
  session.prefill_graph_fused_output_residual_add =
      options.fuse_qwen35_hybrid_output_residual_add;
  session.prefill_graph_fused_conv_prepare = options.fuse_qwen35_hybrid_conv_prepare;
  session.prefill_graph_fused_alpha_beta_warp = options.fuse_qwen35_hybrid_alpha_beta_warp;
  session.prefill_graph_fused_projection_quad = options.fuse_qwen35_hybrid_projection_quad;
  session.prefill_graph_fused_ffn_gate_up_silu = options.fuse_int8_ffn_gate_up_silu;
  session.prefill_graph_int8_kv_attention = options.use_int8_kv_attention_graph;
}

std::shared_ptr<void> make_cuda_graph_exec_owner(cudaGraphExec_t graph_exec) {
  return std::shared_ptr<void>(graph_exec, [](void* value) {
    if (value != nullptr) {
      (void)cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(value));
    }
  });
}

bool qwen35_hybrid_graph_matches(const Qwen35HybridLayerRuntimeState& state,
                                 const cubulate::cuda::DeviceBuffer& residual_input,
                                 cubulate::cuda::DeviceBuffer& attention_residual,
                                 cubulate::cuda::DeviceBuffer& residual_output, float epsilon,
                                 bool fused_output_residual_add, bool fused_conv_prepare,
                                 bool fused_alpha_beta_warp, bool fused_projection_quad,
                                 bool fused_ffn_gate_up_silu) {
  return state.decode_graph_exec != nullptr && state.decode_graph_input == residual_input.data() &&
         state.decode_graph_attention_residual == attention_residual.data() &&
         state.decode_graph_output == residual_output.data() &&
         state.decode_graph_epsilon == epsilon &&
         state.decode_graph_fused_output_residual_add == fused_output_residual_add &&
         state.decode_graph_fused_conv_prepare == fused_conv_prepare &&
         state.decode_graph_fused_alpha_beta_warp == fused_alpha_beta_warp &&
         state.decode_graph_fused_projection_quad == fused_projection_quad &&
         state.decode_graph_fused_ffn_gate_up_silu == fused_ffn_gate_up_silu;
}

CudaSessionGreedyDecodeLayerStep run_qwen35_hybrid_layer_attention_int8_ffn(
    const CudaSessionExecutionView& view, const CudaSessionGreedyDecodeOptions& options,
    std::uint64_t layer_index, std::uint64_t token_index,
    const cubulate::cuda::DeviceBuffer& residual_input, cubulate::cuda::DeviceBuffer& attention_residual,
    cubulate::cuda::DeviceBuffer& residual_output) {
  constexpr const char* kContext = "CUDA session qwen35 hybrid";
  view.validate();
  auto& session = view.shared();
  auto& request = view.request();
  auto& state = resolve_qwen35_hybrid_layer_state(view, layer_index);

  CudaLayerRmsNormOptions attention_norm_options;
  attention_norm_options.layer_index = layer_index;
  attention_norm_options.tensor_name = options.attention_norm_tensor_name.empty()
                                           ? state.attention_norm_tensor_name
                                           : options.attention_norm_tensor_name;
  attention_norm_options.epsilon = options.epsilon;
  const auto use_device_scales = !cubulate::cuda::kernel_timing_enabled();
  float input_quant_scale = 0.0F;
  double input_quant_reduction_elapsed_ms = 0.0;
  double input_quant_kernel_elapsed_ms = 0.0;
  if (use_device_scales) {
    const auto& attention_norm_tensor_name = attention_norm_options.tensor_name;
    if (state.attention_norm_weight == nullptr ||
        state.attention_norm_weight_tensor_name != attention_norm_tensor_name) {
      state.attention_norm_weight = &resolve_cuda_layer_rmsnorm_weight(
          session.model, attention_norm_options, state.hidden_size);
      state.attention_norm_weight_tensor_name = attention_norm_tensor_name;
    }
    prepare_qwen35_hybrid_fast_ffn(session, state, layer_index, options);
    if (!qwen35_hybrid_graph_matches(state, residual_input, attention_residual, residual_output,
                                     options.epsilon,
                                     options.fuse_qwen35_hybrid_output_residual_add,
                                     options.fuse_qwen35_hybrid_conv_prepare,
                                     options.fuse_qwen35_hybrid_alpha_beta_warp,
                                     options.fuse_qwen35_hybrid_projection_quad,
                                     options.fuse_int8_ffn_gate_up_silu)) {
      state.decode_graph_exec.reset();
      cudaGraph_t graph{};
      check_cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal),
                 "cudaStreamBeginCapture Qwen3.5 hybrid layer");
      execute_qwen35_hybrid_fast_layer(state, options, residual_input, attention_residual,
                                       residual_output);
      check_cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph),
                 "cudaStreamEndCapture Qwen3.5 hybrid layer");
      cudaGraphExec_t graph_exec{};
      check_cuda(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0),
                 "cudaGraphInstantiate Qwen3.5 hybrid layer");
      check_cuda(cudaGraphDestroy(graph), "cudaGraphDestroy Qwen3.5 hybrid layer");
      state.decode_graph_exec = make_cuda_graph_exec_owner(graph_exec);
      state.decode_graph_input = residual_input.data();
      state.decode_graph_attention_residual = attention_residual.data();
      state.decode_graph_output = residual_output.data();
      state.decode_graph_epsilon = options.epsilon;
      state.decode_graph_fused_output_residual_add =
          options.fuse_qwen35_hybrid_output_residual_add;
      state.decode_graph_fused_conv_prepare = options.fuse_qwen35_hybrid_conv_prepare;
      state.decode_graph_fused_alpha_beta_warp = options.fuse_qwen35_hybrid_alpha_beta_warp;
      state.decode_graph_fused_projection_quad = options.fuse_qwen35_hybrid_projection_quad;
      state.decode_graph_fused_ffn_gate_up_silu = options.fuse_int8_ffn_gate_up_silu;
    }
    check_cuda(cudaGraphLaunch(static_cast<cudaGraphExec_t>(state.decode_graph_exec.get()),
                               cudaStreamPerThread),
               "cudaGraphLaunch Qwen3.5 hybrid layer");
    return summarize_qwen35_hybrid_layer_step(state, nullptr, Qwen35HybridLayerKernelTiming{},
                                              token_index, request.kv_cache.plan.context_length,
                                              token_index + 1);
  }
  if (use_device_scales) {
    const auto input_quant = cubulate::cuda::rms_norm_f32_quantize_int8_symmetric_device_scale_into(
        residual_input, *state.attention_norm_weight, *state.input_quant_buffer,
        *state.input_quant_scale_buffer, state.hidden_size, options.epsilon);
    input_quant_reduction_elapsed_ms = input_quant.reduction_elapsed_ms;
    input_quant_kernel_elapsed_ms = input_quant.kernel_elapsed_ms;
  } else {
    auto attention_norm =
        compute_cuda_layer_rmsnorm(session.model, attention_norm_options, residual_input);
    const auto& norm_output =
        find_workspace_buffer_or_throw(attention_norm.workspace, "norm_output", kContext);
    const auto input_quant = cubulate::cuda::quantize_f32_to_int8_symmetric_device_into(
        *norm_output.buffer, *state.input_quant_buffer, state.hidden_size);
    input_quant_scale = input_quant.scale;
    input_quant_reduction_elapsed_ms = input_quant.reduction_elapsed_ms;
    input_quant_kernel_elapsed_ms = input_quant.kernel_elapsed_ms;
  }
  const auto qkv_projection =
      use_device_scales
          ? cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
                *state.qkv.weight_values, *state.qkv.row_scales, state.qkv.rows, state.qkv.cols,
                *state.input_quant_buffer, *state.input_quant_scale_buffer,
                *state.qkv_output_buffer, to_size(state.qkv.rows, kContext))
          : cubulate::cuda::int8_rowwise_matvec_f32_device_into(
                *state.qkv.weight_values, *state.qkv.row_scales, state.qkv.rows, state.qkv.cols,
                *state.input_quant_buffer, input_quant_scale, *state.qkv_output_buffer,
                to_size(state.qkv.rows, kContext));
  const auto attn_gate_projection =
      use_device_scales
          ? cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
                *state.attn_gate.weight_values, *state.attn_gate.row_scales, state.attn_gate.rows,
                state.attn_gate.cols, *state.input_quant_buffer, *state.input_quant_scale_buffer,
                *state.attn_gate_output_buffer, to_size(state.attn_gate.rows, kContext))
          : cubulate::cuda::int8_rowwise_matvec_f32_device_into(
                *state.attn_gate.weight_values, *state.attn_gate.row_scales, state.attn_gate.rows,
                state.attn_gate.cols, *state.input_quant_buffer, input_quant_scale,
                *state.attn_gate_output_buffer, to_size(state.attn_gate.rows, kContext));
  double ssm_alpha_projection_kernel_elapsed_ms = 0.0;
  double ssm_beta_projection_kernel_elapsed_ms = 0.0;
  if (state.ssm_alpha.rows == state.ssm_beta.rows && state.ssm_alpha.cols == state.ssm_beta.cols) {
    const auto ssm_alpha_beta_projection =
        use_device_scales
            ? cubulate::cuda::int8_rowwise_dual_matvec_f32_device_scale_into(
                  *state.ssm_alpha.weight_values, *state.ssm_alpha.row_scales,
                  *state.ssm_beta.weight_values, *state.ssm_beta.row_scales, state.ssm_alpha.rows,
                  state.ssm_alpha.cols, *state.input_quant_buffer, *state.input_quant_scale_buffer,
                  *state.ssm_alpha_output_buffer, *state.ssm_beta_output_buffer,
                  to_size(state.ssm_alpha.rows, kContext))
            : cubulate::cuda::int8_rowwise_dual_matvec_f32_device_into(
                  *state.ssm_alpha.weight_values, *state.ssm_alpha.row_scales,
                  *state.ssm_beta.weight_values, *state.ssm_beta.row_scales, state.ssm_alpha.rows,
                  state.ssm_alpha.cols, *state.input_quant_buffer, input_quant_scale,
                  *state.ssm_alpha_output_buffer, *state.ssm_beta_output_buffer,
                  to_size(state.ssm_alpha.rows, kContext));
    const auto shared_kernel_elapsed_ms = ssm_alpha_beta_projection.kernel_elapsed_ms * 0.5;
    ssm_alpha_projection_kernel_elapsed_ms = shared_kernel_elapsed_ms;
    ssm_beta_projection_kernel_elapsed_ms = shared_kernel_elapsed_ms;
  } else {
    const auto ssm_alpha_projection =
        use_device_scales
            ? cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
                  *state.ssm_alpha.weight_values, *state.ssm_alpha.row_scales, state.ssm_alpha.rows,
                  state.ssm_alpha.cols, *state.input_quant_buffer, *state.input_quant_scale_buffer,
                  *state.ssm_alpha_output_buffer, to_size(state.ssm_alpha.rows, kContext))
            : cubulate::cuda::int8_rowwise_matvec_f32_device_into(
                  *state.ssm_alpha.weight_values, *state.ssm_alpha.row_scales, state.ssm_alpha.rows,
                  state.ssm_alpha.cols, *state.input_quant_buffer, input_quant_scale,
                  *state.ssm_alpha_output_buffer, to_size(state.ssm_alpha.rows, kContext));
    const auto ssm_beta_projection =
        use_device_scales
            ? cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
                  *state.ssm_beta.weight_values, *state.ssm_beta.row_scales, state.ssm_beta.rows,
                  state.ssm_beta.cols, *state.input_quant_buffer, *state.input_quant_scale_buffer,
                  *state.ssm_beta_output_buffer, to_size(state.ssm_beta.rows, kContext))
            : cubulate::cuda::int8_rowwise_matvec_f32_device_into(
                  *state.ssm_beta.weight_values, *state.ssm_beta.row_scales, state.ssm_beta.rows,
                  state.ssm_beta.cols, *state.input_quant_buffer, input_quant_scale,
                  *state.ssm_beta_output_buffer, to_size(state.ssm_beta.rows, kContext));
    ssm_alpha_projection_kernel_elapsed_ms = ssm_alpha_projection.kernel_elapsed_ms;
    ssm_beta_projection_kernel_elapsed_ms = ssm_beta_projection.kernel_elapsed_ms;
  }

  const auto conv_step = cubulate::cuda::qwen35_conv_step_f32_device_into(
      *state.qkv_output_buffer, *state.ssm_conv1d_buffer, *state.conv_state_buffer,
      *state.conv_output_buffer, state.conv_kernel, state.conv_channel_count);
  const auto prepare = cubulate::cuda::qwen35_prepare_f32_device_into(
      *state.conv_output_buffer, *state.ssm_alpha_output_buffer, *state.ssm_beta_output_buffer,
      *state.ssm_dt_bias_buffer, *state.ssm_a_buffer, *state.q_values_buffer,
      *state.k_values_buffer, *state.v_values_buffer, *state.g_values_buffer,
      *state.beta_values_buffer, state.state_size, state.group_count, state.time_step_rank,
      options.epsilon);
  const auto delta_net = cubulate::cuda::qwen35_gated_delta_net_f32_device_into(
      *state.q_values_buffer, *state.k_values_buffer, *state.v_values_buffer,
      *state.g_values_buffer, *state.beta_values_buffer, *state.ssm_state_buffer,
      *state.delta_output_buffer, state.state_size, state.time_step_rank);
  const auto headwise_rms = cubulate::cuda::qwen35_headwise_rms_norm_f32_device_into(
      *state.delta_output_buffer, *state.ssm_norm_buffer, *state.ssm_out_input_buffer,
      state.state_size, state.time_step_rank, options.epsilon);
  const auto ssm_out_gate_quant =
      use_device_scales ? cubulate::cuda::silu_gate_quantize_f32_to_int8_symmetric_device_scale_into(
                              *state.attn_gate_output_buffer, *state.ssm_out_input_buffer,
                              *state.ssm_out_quant_buffer, *state.ssm_out_quant_partials_buffer,
                              *state.ssm_out_quant_scale_buffer, state.inner_size)
                        : cubulate::cuda::silu_gate_quantize_f32_to_int8_symmetric_device_into(
                              *state.attn_gate_output_buffer, *state.ssm_out_input_buffer,
                              *state.ssm_out_quant_buffer, state.inner_size);
  const auto ssm_out_projection =
      use_device_scales
          ? cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
                *state.ssm_out.weight_values, *state.ssm_out.row_scales, state.ssm_out.rows,
                state.ssm_out.cols, *state.ssm_out_quant_buffer, *state.ssm_out_quant_scale_buffer,
                *state.ssm_out_output_buffer, to_size(state.ssm_out.rows, kContext))
          : cubulate::cuda::int8_rowwise_matvec_f32_device_into(
                *state.ssm_out.weight_values, *state.ssm_out.row_scales, state.ssm_out.rows,
                state.ssm_out.cols, *state.ssm_out_quant_buffer, ssm_out_gate_quant.scale,
                *state.ssm_out_output_buffer, to_size(state.ssm_out.rows, kContext));

  CudaSessionInt8FfnBlockOptions int8_ffn_options;
  int8_ffn_options.layer_index = layer_index;
  int8_ffn_options.norm_tensor_name = options.ffn_norm_tensor_name.empty()
                                          ? state.ffn_norm_tensor_name
                                          : options.ffn_norm_tensor_name;
  int8_ffn_options.epsilon = options.epsilon;
  CudaInt8FfnExecutionResult int8_ffn_ffn;
  if (use_device_scales) {
    if (session.layer_block_runner == nullptr) {
      throw std::runtime_error("CUDA session qwen35 hybrid requires a layer block runner");
    }
    if (state.ffn_norm_weight == nullptr ||
        state.ffn_norm_weight_tensor_name != int8_ffn_options.norm_tensor_name) {
      CudaLayerRmsNormOptions ffn_norm_options;
      ffn_norm_options.layer_index = layer_index;
      ffn_norm_options.tensor_name = int8_ffn_options.norm_tensor_name;
      ffn_norm_options.epsilon = options.epsilon;
      state.ffn_norm_weight =
          &resolve_cuda_layer_rmsnorm_weight(session.model, ffn_norm_options, state.hidden_size);
      state.ffn_norm_weight_tensor_name = int8_ffn_options.norm_tensor_name;
    }
    if (state.ffn_executor == nullptr) {
      CudaInt8FfnOptions ffn_options;
      ffn_options.device_index = session.model.options.device_index;
      ffn_options.layer_index = layer_index;
      ffn_options.int8_repack_cache_path = session.model.options.int8_repack_cache_path;
      ffn_options.int8_repack_cache_required = session.model.options.int8_repack_cache_required;
      ffn_options.int8_weight_bits = session.model.options.int8_weight_bits;
      ffn_options.w6_precision_policy = session.model.options.w6_precision_policy;
      state.ffn_executor = &session.layer_block_runner->int8_ffn_executor(ffn_options);
    }
    if (state.ffn_output_buffer == nullptr) {
      throw std::runtime_error(std::string(kContext) + " FFN output workspace is not initialized");
    }
    state.ffn_executor->run_fused_residual_rmsnorm_quantized_fast(
        residual_input, *state.ssm_out_output_buffer, attention_residual, *state.ffn_norm_weight,
        options.epsilon, *state.ffn_output_buffer, options.fuse_int8_ffn_gate_up_silu);
    (void)cubulate::cuda::add_f32_device_into(attention_residual, *state.ffn_output_buffer,
                                          residual_output, state.hidden_size);
  } else {
    CudaLayerResidualAddOptions residual_options;
    residual_options.layer_index = layer_index;
    auto hybrid_residual =
        compute_cuda_layer_residual_add(session.model, residual_options, residual_input,
                                        *state.ssm_out_output_buffer, attention_residual);
    if (hybrid_residual.hidden_size != state.hidden_size) {
      throw std::runtime_error("CUDA session qwen35 hybrid residual hidden size mismatch");
    }
    auto int8_ffn_block = compute_cuda_session_int8_ffn_block(
        view, int8_ffn_options, attention_residual, residual_output);
    int8_ffn_ffn = std::move(int8_ffn_block.ffn);
  }
  if ((!use_device_scales && int8_ffn_ffn.hidden_size != state.hidden_size) ||
      (use_device_scales && state.ffn_executor->hidden_size() != state.hidden_size)) {
    throw std::runtime_error("CUDA session qwen35 hybrid FFN hidden size mismatch");
  }
  Qwen35HybridLayerKernelTiming timing;
  timing.input_quant_reduction_elapsed_ms = input_quant_reduction_elapsed_ms;
  timing.input_quant_kernel_elapsed_ms = input_quant_kernel_elapsed_ms;
  timing.qkv_projection_kernel_elapsed_ms = qkv_projection.kernel_elapsed_ms;
  timing.attn_gate_projection_kernel_elapsed_ms = attn_gate_projection.kernel_elapsed_ms;
  timing.ssm_alpha_projection_kernel_elapsed_ms = ssm_alpha_projection_kernel_elapsed_ms;
  timing.ssm_beta_projection_kernel_elapsed_ms = ssm_beta_projection_kernel_elapsed_ms;
  timing.conv_kernel_elapsed_ms = conv_step.kernel_elapsed_ms;
  timing.prepare_kernel_elapsed_ms = prepare.kernel_elapsed_ms;
  timing.delta_net_kernel_elapsed_ms = delta_net.kernel_elapsed_ms;
  timing.headwise_rms_kernel_elapsed_ms = headwise_rms.kernel_elapsed_ms;
  // Preserve the existing timing surface: the fused reduction replaces both
  // final-gate materialization and the later quantize max-abs scan.
  const auto fused_gate_quant_reduction_share = ssm_out_gate_quant.reduction_elapsed_ms * 0.5;
  timing.final_gate_kernel_elapsed_ms = fused_gate_quant_reduction_share;
  timing.ssm_out_quant_reduction_elapsed_ms = fused_gate_quant_reduction_share;
  timing.ssm_out_quant_kernel_elapsed_ms = ssm_out_gate_quant.kernel_elapsed_ms;
  timing.ssm_out_projection_kernel_elapsed_ms = ssm_out_projection.kernel_elapsed_ms;
  return summarize_qwen35_hybrid_layer_step(state, use_device_scales ? nullptr : &int8_ffn_ffn,
                                            timing, token_index,
                                            request.kv_cache.plan.context_length, token_index + 1);
}

CudaSessionGreedyDecodeLayerStep run_qwen35_hybrid_layer_attention_int8_ffn(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options,
    std::uint64_t layer_index, std::uint64_t token_index,
    const cubulate::cuda::DeviceBuffer& residual_input, cubulate::cuda::DeviceBuffer& attention_residual,
    cubulate::cuda::DeviceBuffer& residual_output) {
  return run_qwen35_hybrid_layer_attention_int8_ffn(
      make_cuda_session_execution_view(session, session.request_context()), options, layer_index,
      token_index, residual_input, attention_residual, residual_output);
}

void ensure_qwen35_prefill_workspace(Qwen35HybridLayerRuntimeState& state, std::uint64_t batch,
                                     int device_index) {
  if (batch == 0) throw std::runtime_error("CUDA Qwen3.5 prefill batch must be positive");
  if (state.prefill_batch_capacity >= batch && state.prefill_input_quant_buffer != nullptr) return;
  const auto hidden = state.hidden_size;
  const auto qkv = state.conv_channel_count;
  const auto inner = state.inner_size;
  const auto heads = state.time_step_rank;
  const auto values = state.state_size * heads;
  const auto f32 = [&](std::uint64_t count) {
    return to_size(checked_multiply_u64(count, sizeof(float), "CUDA Qwen3.5 prefill workspace"),
                   "CUDA Qwen3.5 prefill workspace");
  };
  const auto i8 = [&](std::uint64_t count) {
    return to_size(count, "CUDA Qwen3.5 prefill INT8 workspace");
  };
  state.prefill_batch_capacity = batch;
  state.prefill_input_quant_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(i8(batch * hidden), device_index);
  state.prefill_input_scale_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch), device_index);
  state.prefill_qkv_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * qkv), device_index);
  state.prefill_gate_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * inner), device_index);
  state.prefill_alpha_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * heads), device_index);
  state.prefill_beta_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * heads), device_index);
  state.prefill_token_input_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * qkv), device_index);
  state.prefill_token_output_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * qkv), device_index);
  state.prefill_q_values_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * values), device_index);
  state.prefill_k_values_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * values), device_index);
  state.prefill_v_values_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * values), device_index);
  state.prefill_g_values_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * heads), device_index);
  state.prefill_beta_values_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * heads), device_index);
  state.prefill_delta_output_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * inner), device_index);
  state.prefill_delta_net_workspace_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      f32(((batch + 1) / 2) * heads * 6), device_index);
  state.prefill_ssm_out_input_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * inner), device_index);
  state.prefill_ssm_out_quant_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(i8(batch * inner), device_index);
  state.prefill_ssm_out_scale_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch), device_index);
  state.prefill_ssm_out_output_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * hidden), device_index);
  state.prefill_attention_residual_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      f32(batch * hidden), device_index);
  state.prefill_ffn_output_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * hidden), device_index);
}

// Hybrid layers run serially during a prompt replay.  Keeping a complete
// batch workspace on every layer makes long prompts consume one copy per
// layer, although no later layer can read it.  cudaFreeAsync preserves stream
// ordering, so returning these buffers after the layer is safe.
void release_qwen35_prefill_workspace(Qwen35HybridLayerRuntimeState& state) {
  state.prefill_input_quant_buffer.reset();
  state.prefill_input_scale_buffer.reset();
  state.prefill_qkv_buffer.reset();
  state.prefill_gate_buffer.reset();
  state.prefill_alpha_buffer.reset();
  state.prefill_beta_buffer.reset();
  state.prefill_token_input_buffer.reset();
  state.prefill_token_output_buffer.reset();
  state.prefill_q_values_buffer.reset();
  state.prefill_k_values_buffer.reset();
  state.prefill_v_values_buffer.reset();
  state.prefill_g_values_buffer.reset();
  state.prefill_beta_values_buffer.reset();
  state.prefill_delta_output_buffer.reset();
  state.prefill_delta_net_workspace_buffer.reset();
  state.prefill_ssm_out_input_buffer.reset();
  state.prefill_ssm_out_quant_buffer.reset();
  state.prefill_ssm_out_scale_buffer.reset();
  state.prefill_ssm_out_output_buffer.reset();
  state.prefill_attention_residual_buffer.reset();
  state.prefill_ffn_output_buffer.reset();
  state.prefill_batch_capacity = 0;
}

bool qwen35_prefill_workspace_compatible(const Qwen35HybridLayerRuntimeState& lhs,
                                         const Qwen35HybridLayerRuntimeState& rhs) {
  return lhs.hidden_size == rhs.hidden_size &&
         lhs.conv_channel_count == rhs.conv_channel_count &&
         lhs.inner_size == rhs.inner_size &&
         lhs.time_step_rank == rhs.time_step_rank &&
         lhs.state_size == rhs.state_size;
}

// CUDA Graph nodes retain raw device addresses, not their owning C++ objects.
// Qwen3.5 hybrid layers are serialized and use the same token-major geometry,
// so a graph can safely reference one reusable workspace instead of retaining
// a separate 20-buffer workspace for every hybrid layer.
void move_qwen35_prefill_workspace(Qwen35HybridLayerRuntimeState& source,
                                   Qwen35HybridLayerRuntimeState& destination) {
  if (&source == &destination) return;
  if (!qwen35_prefill_workspace_compatible(source, destination)) {
    throw std::runtime_error("CUDA graph Qwen3.5 prefill workspace geometry mismatch");
  }
  release_qwen35_prefill_workspace(destination);
  destination.prefill_batch_capacity = source.prefill_batch_capacity;
  destination.prefill_input_quant_buffer = std::move(source.prefill_input_quant_buffer);
  destination.prefill_input_scale_buffer = std::move(source.prefill_input_scale_buffer);
  destination.prefill_qkv_buffer = std::move(source.prefill_qkv_buffer);
  destination.prefill_gate_buffer = std::move(source.prefill_gate_buffer);
  destination.prefill_alpha_buffer = std::move(source.prefill_alpha_buffer);
  destination.prefill_beta_buffer = std::move(source.prefill_beta_buffer);
  destination.prefill_token_input_buffer = std::move(source.prefill_token_input_buffer);
  destination.prefill_token_output_buffer = std::move(source.prefill_token_output_buffer);
  destination.prefill_q_values_buffer = std::move(source.prefill_q_values_buffer);
  destination.prefill_k_values_buffer = std::move(source.prefill_k_values_buffer);
  destination.prefill_v_values_buffer = std::move(source.prefill_v_values_buffer);
  destination.prefill_g_values_buffer = std::move(source.prefill_g_values_buffer);
  destination.prefill_beta_values_buffer = std::move(source.prefill_beta_values_buffer);
  destination.prefill_delta_output_buffer = std::move(source.prefill_delta_output_buffer);
  destination.prefill_delta_net_workspace_buffer =
      std::move(source.prefill_delta_net_workspace_buffer);
  destination.prefill_ssm_out_input_buffer = std::move(source.prefill_ssm_out_input_buffer);
  destination.prefill_ssm_out_quant_buffer = std::move(source.prefill_ssm_out_quant_buffer);
  destination.prefill_ssm_out_scale_buffer = std::move(source.prefill_ssm_out_scale_buffer);
  destination.prefill_ssm_out_output_buffer = std::move(source.prefill_ssm_out_output_buffer);
  destination.prefill_attention_residual_buffer =
      std::move(source.prefill_attention_residual_buffer);
  destination.prefill_ffn_output_buffer = std::move(source.prefill_ffn_output_buffer);
  source.prefill_batch_capacity = 0;
}

void ensure_qwen35_prefill_projection_pack(Qwen35HybridLayerRuntimeState& state,
                                           int device_index) {
  if (state.prefill_projection_weight_buffer != nullptr &&
      state.prefill_projection_scale_buffer != nullptr) {
    return;
  }
  const auto cols = state.hidden_size;
  const CudaInt8RowwiseWeightDeviceState* weights[] = {
      &state.qkv, &state.attn_gate, &state.ssm_alpha, &state.ssm_beta};
  std::uint64_t rows = 0;
  for (const auto* weight : weights) {
    if (weight->effective_weight_bits != 8 || weight->cols != cols ||
        weight->weight_values == nullptr || weight->row_scales == nullptr) {
      throw std::runtime_error("CUDA Qwen3.5 prefill projection pack requires compatible W8 rows");
    }
    rows = checked_add_u64(rows, weight->rows, "CUDA Qwen3.5 packed projection rows");
  }
  const auto weight_bytes = to_size(checked_multiply_u64(rows, cols,
                                                           "CUDA Qwen3.5 packed projection elements"),
                                    "CUDA Qwen3.5 packed projection bytes");
  const auto scale_bytes = to_size(checked_multiply_u64(rows, sizeof(float),
                                                          "CUDA Qwen3.5 packed projection scales"),
                                   "CUDA Qwen3.5 packed projection scales");
  auto packed_weight = std::make_unique<cubulate::cuda::DeviceBuffer>(weight_bytes, device_index);
  auto packed_scales = std::make_unique<cubulate::cuda::DeviceBuffer>(scale_bytes, device_index);
  std::uint64_t row_offset = 0;
  for (const auto* weight : weights) {
    const auto values_bytes = to_size(checked_multiply_u64(weight->rows, cols,
                                                            "CUDA Qwen3.5 packed source values"),
                                     "CUDA Qwen3.5 packed source values");
    const auto source_scale_bytes = to_size(checked_multiply_u64(
        weight->rows, sizeof(float), "CUDA Qwen3.5 packed source scales"),
        "CUDA Qwen3.5 packed source scales");
    check_cuda(cudaMemcpyAsync(static_cast<unsigned char*>(packed_weight->data()) + row_offset * cols,
                               weight->weight_values->data(), values_bytes,
                               cudaMemcpyDeviceToDevice, cudaStreamPerThread),
               "cudaMemcpyAsync CUDA Qwen3.5 packed projection values");
    check_cuda(cudaMemcpyAsync(static_cast<unsigned char*>(packed_scales->data()) +
                                   row_offset * sizeof(float),
                               weight->row_scales->data(), source_scale_bytes,
                               cudaMemcpyDeviceToDevice, cudaStreamPerThread),
               "cudaMemcpyAsync CUDA Qwen3.5 packed projection scales");
    row_offset = checked_add_u64(row_offset, weight->rows,
                                 "CUDA Qwen3.5 packed projection row offset");
  }
  state.prefill_projection_rows = rows;
  state.prefill_projection_weight_buffer = std::move(packed_weight);
  state.prefill_projection_scale_buffer = std::move(packed_scales);
}

void ensure_qwen35_prefill_ffn_gate_up_pack(Qwen35HybridLayerRuntimeState& state,
                                            int device_index) {
  if (state.prefill_ffn_gate_up_weight_buffer != nullptr &&
      state.prefill_ffn_gate_up_scale_buffer != nullptr) {
    return;
  }
  if (state.ffn_executor == nullptr) {
    throw std::runtime_error("CUDA Qwen3.5 prefill FFN pack requires initialized FFN executor");
  }
  const CudaInt8RowwiseWeightDeviceState* weights[] = {
      &state.ffn_executor->gate_weight_state(), &state.ffn_executor->up_weight_state()};
  const auto cols = state.hidden_size;
  std::uint64_t rows = 0;
  for (const auto* weight : weights) {
    if (weight->effective_weight_bits != 8 || weight->cols != cols ||
        weight->weight_values == nullptr || weight->row_scales == nullptr) {
      throw std::runtime_error("CUDA Qwen3.5 prefill FFN pack requires compatible W8 rows");
    }
    rows = checked_add_u64(rows, weight->rows, "CUDA Qwen3.5 packed FFN rows");
  }
  const auto weight_bytes = to_size(checked_multiply_u64(rows, cols,
                                                           "CUDA Qwen3.5 packed FFN elements"),
                                    "CUDA Qwen3.5 packed FFN bytes");
  const auto scale_bytes = to_size(checked_multiply_u64(rows, sizeof(float),
                                                          "CUDA Qwen3.5 packed FFN scales"),
                                   "CUDA Qwen3.5 packed FFN scales");
  auto packed_weight = std::make_unique<cubulate::cuda::DeviceBuffer>(weight_bytes, device_index);
  auto packed_scales = std::make_unique<cubulate::cuda::DeviceBuffer>(scale_bytes, device_index);
  std::uint64_t row_offset = 0;
  for (const auto* weight : weights) {
    const auto values_bytes = to_size(checked_multiply_u64(weight->rows, cols,
                                                            "CUDA Qwen3.5 packed FFN source values"),
                                     "CUDA Qwen3.5 packed FFN source values");
    const auto source_scale_bytes = to_size(checked_multiply_u64(
        weight->rows, sizeof(float), "CUDA Qwen3.5 packed FFN source scales"),
        "CUDA Qwen3.5 packed FFN source scales");
    check_cuda(cudaMemcpyAsync(static_cast<unsigned char*>(packed_weight->data()) + row_offset * cols,
                               weight->weight_values->data(), values_bytes,
                               cudaMemcpyDeviceToDevice, cudaStreamPerThread),
               "cudaMemcpyAsync CUDA Qwen3.5 packed FFN values");
    check_cuda(cudaMemcpyAsync(static_cast<unsigned char*>(packed_scales->data()) +
                                   row_offset * sizeof(float),
                               weight->row_scales->data(), source_scale_bytes,
                               cudaMemcpyDeviceToDevice, cudaStreamPerThread),
               "cudaMemcpyAsync CUDA Qwen3.5 packed FFN scales");
    row_offset = checked_add_u64(row_offset, weight->rows,
                                 "CUDA Qwen3.5 packed FFN row offset");
  }
  state.prefill_ffn_gate_up_rows = rows;
  state.prefill_ffn_gate_up_weight_buffer = std::move(packed_weight);
  state.prefill_ffn_gate_up_scale_buffer = std::move(packed_scales);
}

void copy_batch_rows(const cubulate::cuda::DeviceBuffer& source, cubulate::cuda::DeviceBuffer& destination,
                     std::uint64_t rows, std::uint64_t width, const char* context) {
  const auto row_bytes = to_size(checked_multiply_u64(width, sizeof(float), context), context);
  check_cuda(cudaMemcpy2DAsync(destination.data(), row_bytes, source.data(), row_bytes, row_bytes,
                               rows, cudaMemcpyDeviceToDevice, cudaStreamPerThread), context);
}

cubulate::cuda::DeviceBuffer& ensure_prefill_gemm_accumulator_workspace(
    PreparedCudaSession& session, std::uint64_t batch, std::uint64_t rows) {
  const auto bytes = to_size(checked_multiply_u64(
      checked_multiply_u64(batch, rows, "CUDA prefill GEMM accumulator elements"), sizeof(std::int32_t),
      "CUDA prefill GEMM accumulator bytes"), "CUDA prefill GEMM accumulator bytes");
  if (session.prefill_gemm_accumulator_buffer == nullptr ||
      session.prefill_gemm_accumulator_buffer->size_bytes() < bytes) {
    session.prefill_gemm_accumulator_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
        bytes, session.model.options.device_index);
  }
  return *session.prefill_gemm_accumulator_buffer;
}

void ensure_prefill_mma_attention_workspace(PreparedCudaSession& session, std::uint64_t batch,
                                            std::uint64_t head_size) {
  const auto q_bytes = to_size(checked_multiply_u64(batch * head_size * 4U, sizeof(std::int8_t),
                                                    "CUDA prefill MMA query gather"),
                               "CUDA prefill MMA query gather");
  const auto q_scale_bytes = to_size(checked_multiply_u64(batch * 4U, sizeof(float),
                                                          "CUDA prefill MMA query scales"),
                                     "CUDA prefill MMA query scales");
  const auto score_count = checked_multiply_u64(batch * 4U, batch, "CUDA prefill MMA score elements");
  const auto score_bytes = to_size(checked_multiply_u64(score_count, sizeof(float),
                                                        "CUDA prefill MMA score workspace"),
                                   "CUDA prefill MMA score workspace");
  const auto accumulator_bytes = to_size(checked_multiply_u64(score_count, sizeof(std::int32_t),
                                                               "CUDA prefill MMA accumulator"),
                                          "CUDA prefill MMA accumulator");
  const auto device_index = session.model.options.device_index;
  auto ensure = [&](std::unique_ptr<cubulate::cuda::DeviceBuffer>& buffer, std::size_t bytes) {
    if (buffer == nullptr || buffer->size_bytes() < bytes)
      buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(bytes, device_index);
  };
  ensure(session.prefill_attention_query_gather_buffer, q_bytes);
  ensure(session.prefill_attention_query_scale_buffer, q_scale_bytes);
  ensure(session.prefill_attention_key_gather_buffer, q_bytes);
  ensure(session.prefill_attention_key_scale_buffer, q_scale_bytes);
  ensure(session.prefill_attention_score_buffer, score_bytes);
  ensure(session.prefill_attention_accumulator_buffer, accumulator_bytes);
}

struct BatchPrefillHybridPhaseTiming {
  double projection_device_elapsed_ms{};
  double conv_prepare_device_elapsed_ms{};
  double delta_net_device_elapsed_ms{};
  double output_ffn_device_elapsed_ms{};
};

struct BatchPrefillStandardPhaseTiming {
  double projection_device_elapsed_ms{};
  double qk_postprocess_device_elapsed_ms{};
  double kv_write_device_elapsed_ms{};
  double attention_device_elapsed_ms{};
  double output_ffn_device_elapsed_ms{};
};

struct BatchPrefillPhaseTiming {
  double hybrid_device_elapsed_ms{};
  double standard_device_elapsed_ms{};
  BatchPrefillHybridPhaseTiming hybrid;
  BatchPrefillStandardPhaseTiming standard;
};

void reset_batch_prefill_state(PreparedCudaSession& session);
std::shared_ptr<void> make_cuda_graph_exec_owner(cudaGraphExec_t graph_exec);

class OptionalCudaPhaseTimer {
 public:
  explicit OptionalCudaPhaseTimer(double* destination) : destination_(destination) {
    if (destination_ == nullptr) return;
    check_cuda(cudaEventCreate(&start_), "cudaEventCreate batch prefill phase start");
    check_cuda(cudaEventCreate(&stop_), "cudaEventCreate batch prefill phase stop");
    check_cuda(cudaEventRecord(start_, cudaStreamPerThread),
               "cudaEventRecord batch prefill phase start");
  }

  ~OptionalCudaPhaseTimer() {
    if (start_ != nullptr) (void)cudaEventDestroy(start_);
    if (stop_ != nullptr) (void)cudaEventDestroy(stop_);
  }

  void finish() {
    if (destination_ == nullptr || finished_) return;
    check_cuda(cudaEventRecord(stop_, cudaStreamPerThread),
               "cudaEventRecord batch prefill phase stop");
    check_cuda(cudaEventSynchronize(stop_), "cudaEventSynchronize batch prefill phase");
    float elapsed_ms = 0.0F;
    check_cuda(cudaEventElapsedTime(&elapsed_ms, start_, stop_),
               "cudaEventElapsedTime batch prefill phase");
    *destination_ += elapsed_ms;
    finished_ = true;
  }

 private:
  double* destination_{};
  cudaEvent_t start_{};
  cudaEvent_t stop_{};
  bool finished_{};
};

void execute_qwen35_hybrid_prefill_batch(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options,
    std::uint64_t layer_index, const cubulate::cuda::DeviceBuffer& residual_input,
    cubulate::cuda::DeviceBuffer& residual_output, std::uint64_t batch,
    BatchPrefillHybridPhaseTiming* phase_timing = nullptr) {
  auto& state = resolve_qwen35_hybrid_layer_state(session, layer_index);
  ensure_qwen35_prefill_workspace(state, batch, session.model.options.device_index);
  if (options.use_qwen35_prefill_projection_pack) {
    ensure_qwen35_prefill_projection_pack(state, session.model.options.device_index);
  }
  if (state.attention_norm_weight == nullptr) {
    CudaLayerRmsNormOptions norm_options;
    norm_options.layer_index = layer_index;
    norm_options.tensor_name = options.attention_norm_tensor_name.empty()
                                   ? state.attention_norm_tensor_name
                                   : options.attention_norm_tensor_name;
    norm_options.epsilon = options.epsilon;
    state.attention_norm_weight = &resolve_cuda_layer_rmsnorm_weight(
        session.model, norm_options, state.hidden_size);
    state.attention_norm_weight_tensor_name = norm_options.tensor_name;
  }
  prepare_qwen35_hybrid_fast_ffn(session, state, layer_index, options);
  if (options.use_qwen35_prefill_ffn_gate_up_pack) {
    ensure_qwen35_prefill_ffn_gate_up_pack(state, session.model.options.device_index);
  }
  if (state.ssm_conv1d_buffer == nullptr ||
      state.ssm_a_buffer == nullptr || state.ssm_dt_bias_buffer == nullptr ||
      state.ssm_norm_buffer == nullptr) {
    throw std::runtime_error("CUDA Qwen3.5 batch state is not initialized");
  }
  OptionalCudaPhaseTimer projection_timer(
      phase_timing == nullptr ? nullptr : &phase_timing->projection_device_elapsed_ms);
  (void)cubulate::cuda::rms_norm_f32_quantize_int8_symmetric_batched_device_scale_into(
      residual_input, *state.attention_norm_weight, *state.prefill_input_quant_buffer,
      *state.prefill_input_scale_buffer, batch, state.hidden_size, options.epsilon);
  const auto project = [&](const CudaInt8RowwiseWeightDeviceState& weight,
                           cubulate::cuda::DeviceBuffer& out) {
    (void)cubulate::cuda::int8_rowwise_batched_matmul_f32_device_scale_into(
        *weight.weight_values, *weight.row_scales, weight.rows, weight.cols,
        *state.prefill_input_quant_buffer, *state.prefill_input_scale_buffer, batch, out,
        &ensure_prefill_gemm_accumulator_workspace(session, batch, weight.rows));
  };
  if (options.use_qwen35_prefill_projection_pack) {
    (void)cubulate::cuda::int8_rowwise_batched_matmul_f32_device_scale_scatter4_into(
        *state.prefill_projection_weight_buffer, *state.prefill_projection_scale_buffer,
        state.prefill_projection_rows, state.hidden_size, *state.prefill_input_quant_buffer,
        *state.prefill_input_scale_buffer, batch, state.qkv.rows, state.attn_gate.rows,
        state.ssm_alpha.rows, state.ssm_beta.rows, *state.prefill_qkv_buffer,
        *state.prefill_gate_buffer, *state.prefill_alpha_buffer, *state.prefill_beta_buffer,
        ensure_prefill_gemm_accumulator_workspace(session, batch, state.prefill_projection_rows));
  } else {
    project(state.qkv, *state.prefill_qkv_buffer);
    project(state.attn_gate, *state.prefill_gate_buffer);
    project(state.ssm_alpha, *state.prefill_alpha_buffer);
    project(state.ssm_beta, *state.prefill_beta_buffer);
  }
  projection_timer.finish();
  OptionalCudaPhaseTimer conv_prepare_timer(
      phase_timing == nullptr ? nullptr : &phase_timing->conv_prepare_device_elapsed_ms);
  (void)cubulate::cuda::qwen35_conv_step_f32_batched_device_into(
      *state.prefill_qkv_buffer, *state.ssm_conv1d_buffer, *state.conv_state_buffer,
      *state.prefill_token_output_buffer, batch, state.conv_kernel, state.conv_channel_count);
  (void)cubulate::cuda::qwen35_prepare_f32_batched_device_into(
      *state.prefill_token_output_buffer, *state.prefill_alpha_buffer, *state.prefill_beta_buffer,
      *state.ssm_dt_bias_buffer, *state.ssm_a_buffer, *state.prefill_q_values_buffer,
      *state.prefill_k_values_buffer, *state.prefill_v_values_buffer,
      *state.prefill_g_values_buffer, *state.prefill_beta_values_buffer, batch,
      state.state_size, state.group_count, state.time_step_rank, options.epsilon);
  conv_prepare_timer.finish();
  OptionalCudaPhaseTimer delta_timer(
      phase_timing == nullptr ? nullptr : &phase_timing->delta_net_device_elapsed_ms);
  if (options.use_qwen35_deltanet_chunk2_prefill) {
    (void)cubulate::cuda::qwen35_gated_delta_net_state128_chunk2_f32_batched_device_into(
        *state.prefill_q_values_buffer, *state.prefill_k_values_buffer,
        *state.prefill_v_values_buffer, *state.prefill_g_values_buffer,
        *state.prefill_beta_values_buffer, *state.ssm_state_buffer,
        *state.prefill_delta_output_buffer, *state.prefill_delta_net_workspace_buffer, batch,
        state.time_step_rank);
    // Fuse headwise RMSNorm with the gated SiLU and INT8 activation bridge so
    // the normalized SSM tensor never makes a separate global-memory round trip.
    (void)cubulate::cuda::qwen35_headwise_rms_silu_quantize_f32_batched_device_into(
        *state.prefill_delta_output_buffer, *state.prefill_gate_buffer, *state.ssm_norm_buffer,
        *state.prefill_ssm_out_quant_buffer, *state.prefill_ssm_out_scale_buffer, batch,
        state.state_size, state.time_step_rank, options.epsilon);
  } else {
    (void)cubulate::cuda::qwen35_gated_delta_net_state128_headwise_rms_f32_batched_device_into(
        *state.prefill_q_values_buffer, *state.prefill_k_values_buffer,
        *state.prefill_v_values_buffer, *state.prefill_g_values_buffer,
        *state.prefill_beta_values_buffer, *state.ssm_norm_buffer, *state.ssm_state_buffer,
        *state.prefill_ssm_out_input_buffer, batch, state.time_step_rank, options.epsilon);
    (void)cubulate::cuda::silu_gate_quantize_f32_to_int8_symmetric_batched_device_scale_into(
        *state.prefill_gate_buffer, *state.prefill_ssm_out_input_buffer,
        *state.prefill_ssm_out_quant_buffer, *state.prefill_ssm_out_scale_buffer, batch,
        state.inner_size);
  }
  delta_timer.finish();
  OptionalCudaPhaseTimer output_ffn_timer(
      phase_timing == nullptr ? nullptr : &phase_timing->output_ffn_device_elapsed_ms);
  // The FFN consumes the post-attention residual (input + SSM output).  Keep
  // that F32 residual materialized here: the previous path only wrote a
  // normalized INT8 input buffer and accidentally fed the original residual
  // into the FFN, dropping the entire SSM branch for batched prefill.
  (void)cubulate::cuda::int8_rowwise_batched_matmul_f32_device_scale_add_into(
      *state.ssm_out.weight_values, *state.ssm_out.row_scales, state.ssm_out.rows,
      state.ssm_out.cols, *state.prefill_ssm_out_quant_buffer, *state.prefill_ssm_out_scale_buffer,
      batch, residual_input, *state.prefill_attention_residual_buffer,
      &ensure_prefill_gemm_accumulator_workspace(session, batch, state.ssm_out.rows));
  state.ffn_executor->run_fused_rmsnorm_quantized_batched_fast(
      *state.prefill_attention_residual_buffer, *state.ffn_norm_weight, options.epsilon, batch,
      residual_output, session.prefill_ffn_workspace,
      options.use_qwen35_prefill_ffn_gate_up_pack
          ? state.prefill_ffn_gate_up_weight_buffer.get()
          : nullptr,
      options.use_qwen35_prefill_ffn_gate_up_pack
          ? state.prefill_ffn_gate_up_scale_buffer.get()
          : nullptr,
      nullptr, nullptr, nullptr, state.prefill_attention_residual_buffer.get(), nullptr,
      nullptr);
  output_ffn_timer.finish();
}

void ensure_standard_prefill_qkv_pack(StandardInt8AttentionLayerRuntimeState& state,
                                      int device_index) {
  if (state.prefill_qkv_weight_buffer != nullptr && state.prefill_qkv_scale_buffer != nullptr)
    return;
  if (state.qkv_executor == nullptr)
    throw std::runtime_error("CUDA standard prefill QKV pack requires initialized executor");
  const CudaInt8RowwiseWeightDeviceState* parts[] = {&state.qkv_executor->q_weight_state(),
                                                     &state.qkv_executor->k_weight_state(),
                                                     &state.qkv_executor->v_weight_state()};
  const auto cols = parts[0]->cols;
  std::uint64_t rows = 0;
  for (const auto* part : parts) {
    if (part->effective_weight_bits != 8 || part->cols != cols || part->weight_values == nullptr ||
        part->row_scales == nullptr)
      throw std::runtime_error("CUDA standard prefill QKV pack requires compatible W8 rows");
    rows = checked_add_u64(rows, part->rows, "CUDA standard packed QKV rows");
  }
  auto packed_weight = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(rows, cols, "CUDA standard packed QKV elements"),
              "CUDA standard packed QKV bytes"), device_index);
  auto packed_scale = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(rows, sizeof(float), "CUDA standard packed QKV scales"),
              "CUDA standard packed QKV scale bytes"), device_index);
  std::uint64_t offset = 0;
  for (const auto* part : parts) {
    const auto value_bytes = to_size(checked_multiply_u64(part->rows, cols,
                                                           "CUDA standard QKV source values"),
                                     "CUDA standard QKV source value bytes");
    const auto scale_bytes = to_size(checked_multiply_u64(part->rows, sizeof(float),
                                                           "CUDA standard QKV source scales"),
                                     "CUDA standard QKV source scale bytes");
    check_cuda(cudaMemcpyAsync(static_cast<unsigned char*>(packed_weight->data()) + offset * cols,
                               part->weight_values->data(), value_bytes, cudaMemcpyDeviceToDevice,
                               cudaStreamPerThread), "CUDA standard packed QKV values");
    check_cuda(cudaMemcpyAsync(static_cast<unsigned char*>(packed_scale->data()) + offset * sizeof(float),
                               part->row_scales->data(), scale_bytes, cudaMemcpyDeviceToDevice,
                               cudaStreamPerThread), "CUDA standard packed QKV scales");
    offset = checked_add_u64(offset, part->rows, "CUDA standard packed QKV row offset");
  }
  state.prefill_qkv_rows = rows;
  state.prefill_qkv_weight_buffer = std::move(packed_weight);
  state.prefill_qkv_scale_buffer = std::move(packed_scale);
}

void ensure_standard_prefill_gate_up_pack(StandardInt8FfnLayerRuntimeState& state,
                                          int device_index) {
  if (state.prefill_gate_up_weight_buffer != nullptr &&
      state.prefill_gate_up_scale_buffer != nullptr)
    return;
  if (state.ffn_executor == nullptr)
    throw std::runtime_error("CUDA standard prefill gate/up pack requires initialized executor");
  const auto& gate = state.ffn_executor->gate_weight_state();
  const auto& up = state.ffn_executor->up_weight_state();
  if (gate.effective_weight_bits != 8 || up.effective_weight_bits != 8 || gate.cols != up.cols ||
      gate.weight_values == nullptr || up.weight_values == nullptr || gate.row_scales == nullptr ||
      up.row_scales == nullptr)
    throw std::runtime_error("CUDA standard prefill gate/up pack requires compatible W8 rows");
  const auto rows = checked_add_u64(gate.rows, up.rows, "CUDA standard packed gate/up rows");
  auto packed_weight = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(rows, gate.cols, "CUDA standard packed gate/up elements"),
              "CUDA standard packed gate/up bytes"), device_index);
  auto packed_scale = std::make_unique<cubulate::cuda::DeviceBuffer>(
      to_size(checked_multiply_u64(rows, sizeof(float), "CUDA standard packed gate/up scales"),
              "CUDA standard packed gate/up scale bytes"), device_index);
  const auto gate_value_bytes = to_size(checked_multiply_u64(gate.rows, gate.cols,
                                                              "CUDA standard gate source values"),
                                        "CUDA standard gate source bytes");
  const auto gate_scale_bytes = to_size(checked_multiply_u64(gate.rows, sizeof(float),
                                                              "CUDA standard gate source scales"),
                                        "CUDA standard gate source scale bytes");
  const auto up_value_bytes = to_size(checked_multiply_u64(up.rows, up.cols,
                                                            "CUDA standard up source values"),
                                      "CUDA standard up source bytes");
  const auto up_scale_bytes = to_size(checked_multiply_u64(up.rows, sizeof(float),
                                                            "CUDA standard up source scales"),
                                      "CUDA standard up source scale bytes");
  check_cuda(cudaMemcpyAsync(packed_weight->data(), gate.weight_values->data(), gate_value_bytes,
                             cudaMemcpyDeviceToDevice, cudaStreamPerThread),
             "CUDA standard packed gate values");
  check_cuda(cudaMemcpyAsync(static_cast<unsigned char*>(packed_weight->data()) + gate.rows * gate.cols,
                             up.weight_values->data(), up_value_bytes, cudaMemcpyDeviceToDevice,
                             cudaStreamPerThread), "CUDA standard packed up values");
  check_cuda(cudaMemcpyAsync(packed_scale->data(), gate.row_scales->data(), gate_scale_bytes,
                             cudaMemcpyDeviceToDevice, cudaStreamPerThread),
             "CUDA standard packed gate scales");
  check_cuda(cudaMemcpyAsync(static_cast<unsigned char*>(packed_scale->data()) + gate.rows * sizeof(float),
                             up.row_scales->data(), up_scale_bytes, cudaMemcpyDeviceToDevice,
                             cudaStreamPerThread), "CUDA standard packed up scales");
  state.prefill_gate_up_rows = rows;
  state.prefill_gate_up_weight_buffer = std::move(packed_weight);
  state.prefill_gate_up_scale_buffer = std::move(packed_scale);
}

void ensure_standard_prefill_workspace(StandardInt8AttentionLayerRuntimeState& state,
                                       std::uint64_t batch, int device_index) {
  if (state.prefill_batch_capacity >= batch && state.prefill_input_quant_buffer != nullptr) return;
  const auto f32 = [&](std::uint64_t count) {
    return to_size(checked_multiply_u64(count, sizeof(float), "CUDA standard prefill workspace"),
                   "CUDA standard prefill workspace");
  };
  const auto i8 = [&](std::uint64_t count) { return to_size(count, "CUDA standard prefill INT8 workspace"); };
  const auto qproj = state.attention_q_size * (state.q_projection_packed_gate ? 2U : 1U);
  state.prefill_batch_capacity = batch;
  state.prefill_input_quant_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(i8(batch * state.hidden_size), device_index);
  state.prefill_input_scale_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch), device_index);
  state.prefill_q_projection_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * qproj), device_index);
  state.prefill_q_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * state.attention_q_size), device_index);
  state.prefill_q_scale_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
      f32(batch * state.head_count), device_index);
  if (state.q_projection_packed_gate) state.prefill_q_gate_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * state.attention_q_size), device_index);
  state.prefill_k_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * state.attention_kv_size), device_index);
  state.prefill_v_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * state.attention_kv_size), device_index);
  state.prefill_context_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * state.attention_q_size), device_index);
  state.prefill_context_quant_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(i8(batch * state.attention_q_size), device_index);
  state.prefill_context_scale_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch), device_index);
  state.prefill_attention_residual_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * state.hidden_size), device_index);
  state.prefill_output_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(f32(batch * state.hidden_size), device_index);
}

void release_standard_prefill_workspace(StandardInt8AttentionLayerRuntimeState& state) {
  state.prefill_input_quant_buffer.reset();
  state.prefill_input_scale_buffer.reset();
  state.prefill_q_projection_buffer.reset();
  state.prefill_q_buffer.reset();
  state.prefill_q_gate_buffer.reset();
  state.prefill_k_buffer.reset();
  state.prefill_v_buffer.reset();
  state.prefill_context_buffer.reset();
  state.prefill_context_quant_buffer.reset();
  state.prefill_context_scale_buffer.reset();
  state.prefill_q_scale_buffer.reset();
  state.prefill_attention_residual_buffer.reset();
  state.prefill_output_buffer.reset();
  state.prefill_batch_capacity = 0;
}

bool standard_prefill_workspace_compatible(const StandardInt8AttentionLayerRuntimeState& lhs,
                                           const StandardInt8AttentionLayerRuntimeState& rhs) {
  return lhs.hidden_size == rhs.hidden_size &&
         lhs.attention_q_size == rhs.attention_q_size &&
         lhs.attention_kv_size == rhs.attention_kv_size &&
         lhs.head_count == rhs.head_count && lhs.kv_head_count == rhs.kv_head_count &&
         lhs.head_dim == rhs.head_dim &&
         lhs.q_projection_packed_gate == rhs.q_projection_packed_gate;
}

void move_standard_prefill_workspace(StandardInt8AttentionLayerRuntimeState& source,
                                     StandardInt8AttentionLayerRuntimeState& destination) {
  if (&source == &destination) return;
  if (!standard_prefill_workspace_compatible(source, destination)) {
    throw std::runtime_error("CUDA graph standard prefill workspace geometry mismatch");
  }
  release_standard_prefill_workspace(destination);
  destination.prefill_batch_capacity = source.prefill_batch_capacity;
  destination.prefill_input_quant_buffer = std::move(source.prefill_input_quant_buffer);
  destination.prefill_input_scale_buffer = std::move(source.prefill_input_scale_buffer);
  destination.prefill_q_projection_buffer = std::move(source.prefill_q_projection_buffer);
  destination.prefill_q_buffer = std::move(source.prefill_q_buffer);
  destination.prefill_q_scale_buffer = std::move(source.prefill_q_scale_buffer);
  destination.prefill_q_gate_buffer = std::move(source.prefill_q_gate_buffer);
  destination.prefill_k_buffer = std::move(source.prefill_k_buffer);
  destination.prefill_v_buffer = std::move(source.prefill_v_buffer);
  destination.prefill_context_buffer = std::move(source.prefill_context_buffer);
  destination.prefill_context_quant_buffer = std::move(source.prefill_context_quant_buffer);
  destination.prefill_context_scale_buffer = std::move(source.prefill_context_scale_buffer);
  destination.prefill_attention_residual_buffer =
      std::move(source.prefill_attention_residual_buffer);
  destination.prefill_output_buffer = std::move(source.prefill_output_buffer);
  source.prefill_batch_capacity = 0;
}

void execute_standard_prefill_batch(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options,
    std::uint64_t layer_index, const cubulate::cuda::DeviceBuffer& residual_input,
    cubulate::cuda::DeviceBuffer& residual_output, std::uint64_t batch,
    BatchPrefillStandardPhaseTiming* phase_timing = nullptr,
    std::uint64_t token_start = 0, std::uint64_t prefix_length = 0) {
  auto attention_it = session.standard_int8_attention_layers.find(layer_index);
  if (attention_it == session.standard_int8_attention_layers.end() ||
      !attention_it->second.initialized || attention_it->second.qkv_executor == nullptr ||
      attention_it->second.output_executor == nullptr || attention_it->second.norm_weight == nullptr) {
    throw std::runtime_error("CUDA standard batch attention state is not initialized");
  }
  auto& state = attention_it->second;
  ensure_standard_prefill_workspace(state, batch, session.model.options.device_index);
  auto ffn_plan = build_layer_execution_plan(session.model.weight_bindings, layer_index);
  const auto norm_name = resolve_layer_ffn_norm_tensor_name(ffn_plan, options.ffn_norm_tensor_name);
  auto& ffn = resolve_standard_int8_ffn_layer_state(session, layer_index, state.hidden_size,
                                                    norm_name, options.epsilon);
  ensure_standard_prefill_gate_up_pack(ffn, session.model.options.device_index);
  auto& qkv = *state.qkv_executor;
  const auto& qw = qkv.q_weight_state();
  const auto& kw = qkv.k_weight_state();
  const auto& vw = qkv.v_weight_state();
  // The packed-QKV candidate is retained for follow-up tuning, but on SM86
  // its fused GEMM currently loses to cuBLAS' three shape-specialized kernels.
  const bool use_packed_qkv = true;
  if (use_packed_qkv) {
    ensure_standard_prefill_qkv_pack(state, session.model.options.device_index);
  }
  OptionalCudaPhaseTimer projection_timer(
      phase_timing == nullptr ? nullptr : &phase_timing->projection_device_elapsed_ms);
  (void)cubulate::cuda::rms_norm_f32_quantize_int8_symmetric_batched_device_scale_into(
      residual_input, *state.norm_weight, *state.prefill_input_quant_buffer,
      *state.prefill_input_scale_buffer, batch, state.hidden_size, options.epsilon);
  if (use_packed_qkv) {
    (void)cubulate::cuda::int8_rowwise_batched_matmul_f32_device_scale_scatter3_into(
        *state.prefill_qkv_weight_buffer, *state.prefill_qkv_scale_buffer, state.prefill_qkv_rows,
        state.hidden_size, *state.prefill_input_quant_buffer, *state.prefill_input_scale_buffer,
        batch, qw.rows, kw.rows, vw.rows, *state.prefill_q_projection_buffer, *state.prefill_k_buffer,
        *state.prefill_v_buffer,
        ensure_prefill_gemm_accumulator_workspace(session, batch, state.prefill_qkv_rows));
  } else {
    (void)cubulate::cuda::int8_rowwise_batched_matmul_f32_device_scale_into(
        *qw.weight_values, *qw.row_scales, qw.rows, qw.cols, *state.prefill_input_quant_buffer,
        *state.prefill_input_scale_buffer, batch, *state.prefill_q_projection_buffer,
        &ensure_prefill_gemm_accumulator_workspace(session, batch, qw.rows));
    (void)cubulate::cuda::int8_rowwise_batched_matmul_f32_device_scale_into(
        *kw.weight_values, *kw.row_scales, kw.rows, kw.cols, *state.prefill_input_quant_buffer,
        *state.prefill_input_scale_buffer, batch, *state.prefill_k_buffer,
        &ensure_prefill_gemm_accumulator_workspace(session, batch, kw.rows));
    (void)cubulate::cuda::int8_rowwise_batched_matmul_f32_device_scale_into(
        *vw.weight_values, *vw.row_scales, vw.rows, vw.cols, *state.prefill_input_quant_buffer,
        *state.prefill_input_scale_buffer, batch, *state.prefill_v_buffer,
        &ensure_prefill_gemm_accumulator_workspace(session, batch, vw.rows));
  }
  projection_timer.finish();
  OptionalCudaPhaseTimer qk_postprocess_timer(
      phase_timing == nullptr ? nullptr : &phase_timing->qk_postprocess_device_elapsed_ms);
  if (state.q_projection_packed_gate) {
    split_standard_attention_q_gate_if_needed(
        state, *state.prefill_q_projection_buffer, *state.prefill_q_buffer,
        state.prefill_q_gate_buffer.get(), batch);
  }
  cubulate::cuda::DeviceBuffer* query = state.q_projection_packed_gate
                                        ? state.prefill_q_buffer.get()
                                        : state.prefill_q_projection_buffer.get();
  apply_standard_attention_qk_postprocessing(
      state, *query, *state.prefill_k_buffer, batch, options.epsilon);
  qk_postprocess_timer.finish();
  if (layer_index >= session.kv_cache.layers.size()) {
    throw std::runtime_error("CUDA standard batch attention layer is outside KV cache");
  }
  auto& cache = session.kv_cache.layers.at(to_size(layer_index, "CUDA standard batch attention layer"));
  if (session.kv_cache.plan.bytes_per_element == sizeof(std::int8_t)) {
    OptionalCudaPhaseTimer kv_write_timer(
        phase_timing == nullptr ? nullptr : &phase_timing->kv_write_device_elapsed_ms);
    (void)cubulate::cuda::quantize_f32_to_int8_per_head_device_into(
        *query, *state.prefill_context_quant_buffer, *state.prefill_q_scale_buffer,
        batch * state.head_count, state.head_dim);
    (void)cubulate::cuda::write_f32_to_int8_kv_cache_batched_device_into(
        *state.prefill_k_buffer, *state.prefill_v_buffer, *cache.key_buffer, *cache.value_buffer,
        *cache.key_scale_buffer, *cache.value_scale_buffer, token_start, batch, state.kv_head_count,
        state.head_dim, session.kv_cache.plan.context_length,
        session.kv_cache.plan.int8_key_scale_group_size);
    kv_write_timer.finish();
    OptionalCudaPhaseTimer attention_timer(
        phase_timing == nullptr ? nullptr : &phase_timing->attention_device_elapsed_ms);
    // The Qwen3.5 GQA4 shape uses the dedicated tiled INT8 FlashAttention
    // kernel. It performs QK WMMA, causal online softmax, and P x V WMMA in
    // one launch without materializing the quadratic score workspace.
    const bool use_flash_mma =
        options.use_int8_kv_mma_attention && session.execution_route != nullptr &&
        session.execution_route->flash_mma_available();
    (void)cubulate::cuda::attention_causal_f32_int8kv_batched_device_into(
        *query, *cache.key_buffer, *cache.value_buffer, *cache.key_scale_buffer,
        *cache.value_scale_buffer, *state.prefill_context_buffer, batch, state.head_dim,
        state.head_count, state.kv_head_count, session.kv_cache.plan.context_length,
        resolve_standard_attention_score_scale(options.score_scale, state.head_dim),
        state.prefill_context_quant_buffer.get(), state.prefill_q_scale_buffer.get(), use_flash_mma,
        session.kv_cache.plan.int8_key_scale_group_size);
    attention_timer.finish();
  } else {
    OptionalCudaPhaseTimer kv_write_timer(
        phase_timing == nullptr ? nullptr : &phase_timing->kv_write_device_elapsed_ms);
    (void)cubulate::cuda::write_f32_to_f16_kv_cache_batched_device_into(
      *state.prefill_k_buffer, *state.prefill_v_buffer, *cache.key_buffer, *cache.value_buffer,
      token_start, batch, state.attention_kv_size, session.kv_cache.plan.context_length);
    kv_write_timer.finish();
    OptionalCudaPhaseTimer attention_timer(
        phase_timing == nullptr ? nullptr : &phase_timing->attention_device_elapsed_ms);
  if (prefix_length != 0 || token_start != 0) {
    (void)cubulate::cuda::attention_causal_f32_f16kv_continuation_batched_device_into(
        *query, *state.prefill_k_buffer, *state.prefill_v_buffer, *cache.key_buffer,
        *cache.value_buffer, *state.prefill_context_buffer, batch, state.head_dim,
        state.head_count, state.kv_head_count, prefix_length,
        session.kv_cache.plan.context_length,
        resolve_standard_attention_score_scale(options.score_scale, state.head_dim));
  } else {
    (void)cubulate::cuda::attention_causal_f32_f16kv_batched_device_into(
        *query, *cache.key_buffer, *cache.value_buffer, *state.prefill_context_buffer, batch,
        state.head_dim, state.head_count, state.kv_head_count,
        session.kv_cache.plan.context_length,
        resolve_standard_attention_score_scale(options.score_scale, state.head_dim));
  }
    attention_timer.finish();
  }
  OptionalCudaPhaseTimer output_ffn_timer(
      phase_timing == nullptr ? nullptr : &phase_timing->output_ffn_device_elapsed_ms);
  if (state.q_projection_packed_gate) {
    (void)cubulate::cuda::sigmoid_multiply_f32_batched_device_into(
        *state.prefill_q_gate_buffer, *state.prefill_context_buffer,
        *state.prefill_context_buffer, batch, state.attention_q_size);
  }
  const auto& ow = state.output_executor->output_weight_state();
  (void)cubulate::cuda::quantize_f32_to_int8_symmetric_batched_device_scale_into(
      *state.prefill_context_buffer, *state.prefill_context_quant_buffer,
      *state.prefill_context_scale_buffer, batch, state.attention_q_size);
  (void)cubulate::cuda::int8_rowwise_batched_matmul_f32_device_scale_add_into(
      *ow.weight_values, *ow.row_scales, ow.rows, ow.cols, *state.prefill_context_quant_buffer,
      *state.prefill_context_scale_buffer, batch, residual_input,
      *state.prefill_attention_residual_buffer,
      &ensure_prefill_gemm_accumulator_workspace(session, batch, ow.rows));
  ffn.ffn_executor->run_fused_rmsnorm_quantized_batched_fast(
      *state.prefill_attention_residual_buffer, *ffn.norm_weight, options.epsilon, batch,
      residual_output, session.prefill_ffn_workspace,
      ffn.prefill_gate_up_weight_buffer.get(), ffn.prefill_gate_up_scale_buffer.get(),
      nullptr, nullptr, nullptr, state.prefill_attention_residual_buffer.get());

  output_ffn_timer.finish();
}

void ensure_session_prefill_workspace(PreparedCudaSession& session, std::uint64_t batch,
                                      std::uint64_t hidden_size) {
  if (session.prefill_batch_capacity >= batch && session.prefill_hidden_input_buffer != nullptr) return;
  const auto bytes = to_size(checked_multiply_u64(batch * hidden_size, sizeof(float),
                                                  "CUDA session batch prefill workspace"),
                             "CUDA session batch prefill workspace");
  session.prefill_batch_capacity = batch;
  session.prefill_hidden_input_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(bytes, session.model.options.device_index);
  session.prefill_residual_a_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(bytes, session.model.options.device_index);
  session.prefill_residual_b_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(bytes, session.model.options.device_index);
  session.prefill_final_hidden_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(bytes, session.model.options.device_index);
}

void build_batch_embeddings(PreparedCudaSession& session,
                            const CudaSessionGreedyDecodeOptions& options,
                            const std::vector<std::int64_t>& prompt_token_ids,
                            std::uint64_t batch, std::uint64_t hidden_size) {
  if (session.layer_block_runner == nullptr) throw std::runtime_error("CUDA batch prefill requires a layer block runner");
  const auto& embedding = find_tensor_info_or_throw(
      session.model_info, options.embedding_tensor_name, "CUDA batch prefill embedding");
  if (embedding.dimensions.size() != 2 || embedding.dimensions[0] != hidden_size)
    throw std::runtime_error("CUDA batch prefill embedding geometry mismatch");
  CudaInt8AttentionOutputOptions embedding_options;
  embedding_options.model_path = session.model.options.model_path;
  embedding_options.device_index = session.model.options.device_index;
  embedding_options.attention_q_size = hidden_size;
  embedding_options.output_tensor_name = embedding.name;
  embedding_options.int8_repack_cache_path = session.model.options.int8_repack_cache_path;
  embedding_options.int8_repack_cache_required = session.model.options.int8_repack_cache_required;
  embedding_options.int8_weight_bits = session.model.options.int8_weight_bits;
  embedding_options.w6_precision_policy = session.model.options.w6_precision_policy;
  auto& executor = session.layer_block_runner->int8_attention_output_executor(embedding_options);
  const auto& weight = executor.output_weight_state();
  if (weight.effective_weight_bits != 8 || weight.weight_values == nullptr || weight.row_scales == nullptr)
    throw std::runtime_error("CUDA batch prefill requires a W8 embedding execution weight");
  cubulate::cuda::DeviceBuffer indices(batch * sizeof(std::uint64_t), session.model.options.device_index);
  std::vector<std::uint64_t> ids(batch);
  for (std::uint64_t i = 0; i < batch; ++i) {
    if (prompt_token_ids[to_size(i, "CUDA batch embedding index")] < 0 ||
        static_cast<std::uint64_t>(prompt_token_ids[to_size(i, "CUDA batch embedding index")]) >= weight.rows)
      throw std::runtime_error("CUDA batch prefill token id is outside embedding rows");
    ids[i] = static_cast<std::uint64_t>(prompt_token_ids[to_size(i, "CUDA batch embedding index")]);
  }
  indices.copy_from_host(ids.data(), indices.size_bytes());
  (void)cubulate::cuda::int8_rowwise_extract_rows_f32_device_into(
      *weight.weight_values, *weight.row_scales, weight.rows, weight.cols, indices, batch,
      *session.prefill_hidden_input_buffer);
}

bool batch_prefill_supported(const PreparedCudaSession& session,
                             const CudaSessionGreedyDecodeOptions& options,
                             std::uint64_t layer_count, std::uint64_t batch) {
  if (!options.use_batch_prefill || batch < 2 ||
      options.cuda_kernel_timing != CudaKernelTimingMode::kOff ||
      // The INT8-KV attention API currently has no continuation prefix
      // parameter. Do not route chunked prompts through it until that
      // contract exists; the scalar path remains the correct fallback.
      session.kv_cache.plan.bytes_per_element != sizeof(std::uint16_t) ||
      session.model.options.int8_weight_bits != 8 || layer_count == 0) return false;
  return true;
}

constexpr std::uint64_t kDefaultPrefillChunkSize = 1024;

std::uint64_t resolve_prefill_chunk_size(const CudaSessionGreedyDecodeOptions& options,
                                         std::uint64_t prompt_tokens) {
  const auto configured = options.prefill_chunk_size == 0
                              ? kDefaultPrefillChunkSize
                              : static_cast<std::uint64_t>(options.prefill_chunk_size);
  if (configured == 0) {
    throw std::runtime_error("CUDA prefill chunk size must be greater than zero");
  }
  return std::min(configured, prompt_tokens);
}

bool batch_prefill_graph_matches(const PreparedCudaSession& session,
                                 const CudaSessionGreedyDecodeOptions& options,
                                 std::uint64_t batch, std::uint64_t layer_count) {
  return session.batch_prefill_layer_sequence_graph_exec != nullptr &&
         session.batch_prefill_graph_input == session.prefill_hidden_input_buffer->data() &&
         session.batch_prefill_graph_batch == batch &&
         session.batch_prefill_graph_layer_start == options.layer_start &&
         session.batch_prefill_graph_layer_count == layer_count &&
         session.batch_prefill_graph_epsilon == options.epsilon &&
         session.batch_prefill_graph_projection_pack == options.use_qwen35_prefill_projection_pack &&
         session.batch_prefill_graph_ffn_gate_up_pack == options.use_qwen35_prefill_ffn_gate_up_pack &&
         session.batch_prefill_graph_deltanet_chunk2 == options.use_qwen35_deltanet_chunk2_prefill &&
         session.batch_prefill_graph_fused_output_residual_add ==
             options.fuse_qwen35_hybrid_output_residual_add &&
         session.batch_prefill_graph_fused_conv_prepare ==
             options.fuse_qwen35_hybrid_conv_prepare &&
         session.batch_prefill_graph_fused_alpha_beta_warp ==
             options.fuse_qwen35_hybrid_alpha_beta_warp &&
         session.batch_prefill_graph_fused_projection_quad ==
             options.fuse_qwen35_hybrid_projection_quad &&
         session.batch_prefill_graph_fused_ffn_gate_up_silu ==
             options.fuse_int8_ffn_gate_up_silu;
}

void execute_batch_prefill_layer_sequence(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options,
    std::uint64_t batch, std::uint64_t layer_count, BatchPrefillPhaseTiming* phase_timing,
    std::uint64_t token_start = 0, std::uint64_t prefix_length = 0) {
  const cubulate::cuda::DeviceBuffer* current = session.prefill_hidden_input_buffer.get();
  cubulate::cuda::DeviceBuffer* next = session.prefill_residual_a_buffer.get();
  const auto layer_end = checked_add_u64(options.layer_start, layer_count,
                                         "CUDA batch prefill graph layer end");
  Qwen35HybridLayerRuntimeState* shared_hybrid_workspace_owner = nullptr;
  StandardInt8AttentionLayerRuntimeState* shared_standard_workspace_owner = nullptr;
  bool share_hybrid_workspace = options.fuse_batch_prefill_layer_sequence_graph;
  if (share_hybrid_workspace) {
    for (std::uint64_t layer = options.layer_start; layer < layer_end; ++layer) {
      if (!is_model_hybrid_layer(session.model, layer)) continue;
      auto& candidate = resolve_qwen35_hybrid_layer_state(session, layer);
      if (shared_hybrid_workspace_owner == nullptr) {
        shared_hybrid_workspace_owner = &candidate;
      } else if (!qwen35_prefill_workspace_compatible(*shared_hybrid_workspace_owner, candidate)) {
        share_hybrid_workspace = false;
        shared_hybrid_workspace_owner = nullptr;
        break;
      }
    }
  }
  for (std::uint64_t layer = options.layer_start; layer < layer_end; ++layer) {
    const auto hybrid = is_model_hybrid_layer(session.model, layer);
    if (hybrid) {
      auto& state = resolve_qwen35_hybrid_layer_state(session, layer);
      const bool moved_shared_workspace =
          share_hybrid_workspace && &state != shared_hybrid_workspace_owner;
      if (moved_shared_workspace) {
        move_qwen35_prefill_workspace(*shared_hybrid_workspace_owner, state);
      }
      execute_qwen35_hybrid_prefill_batch(
          session, options, layer, *current, *next, batch,
          phase_timing == nullptr ? nullptr : &phase_timing->hybrid);
      if (moved_shared_workspace) {
        move_qwen35_prefill_workspace(state, *shared_hybrid_workspace_owner);
      }
    } else {
      if (session.standard_int8_attention_layers.find(layer) ==
          session.standard_int8_attention_layers.end()) {
        const auto plan = build_layer_execution_plan(session.model.weight_bindings, layer);
        const auto contract = build_layer_shape_contract(plan);
        const auto* norm_role = find_layer_role_by_role(plan, "attn_norm.weight");
        const auto* output_role = find_layer_role_by_role(plan, "attn_output.weight");
        if (!contract.attention_shape_ready || !contract.hidden_size_ready || norm_role == nullptr ||
            output_role == nullptr) {
          throw std::runtime_error("CUDA batch prefill graph standard layer contract is incomplete");
        }
        CudaLayerAttentionBlockResult synthetic;
        synthetic.layer_index = layer;
        synthetic.hidden_size = contract.hidden_size;
        synthetic.attention_q_size = contract.attention_q_size;
        synthetic.attention_kv_size = contract.attention_kv_size;
        if (layer >= session.kv_cache.layers.size()) {
          throw std::runtime_error("CUDA batch prefill graph standard layer is outside KV cache");
        }
        synthetic.head_count = session.kv_cache.plan.head_count;
        synthetic.kv_head_count = session.kv_cache.layers.at(to_size(layer, "CUDA batch graph layer")).plan.kv_head_count;
        synthetic.head_dim = session.kv_cache.layers.at(to_size(layer, "CUDA batch graph layer")).plan.head_dim;
        synthetic.qkv.attention_q_projection_size = contract.attention_q_projection_size;
        synthetic.qkv.attention_q_size = contract.attention_q_size;
        synthetic.qkv.attention_q_packed_gate = contract.attention_q_packed_gate;
        synthetic.qkv.attention_kv_size = contract.attention_kv_size;
        synthetic.norm.tensor.tensor_name = norm_role->name;
        synthetic.attention.output.tensor_name = output_role->name;
        (void)initialize_standard_int8_attention_layer_state(session, synthetic);
      }
      auto& state = session.standard_int8_attention_layers.at(layer);
      bool moved_shared_workspace = false;
      if (options.fuse_batch_prefill_layer_sequence_graph) {
        if (shared_standard_workspace_owner == nullptr) {
          shared_standard_workspace_owner = &state;
        } else if (standard_prefill_workspace_compatible(*shared_standard_workspace_owner, state)) {
          moved_shared_workspace = &state != shared_standard_workspace_owner;
          if (moved_shared_workspace) {
            move_standard_prefill_workspace(*shared_standard_workspace_owner, state);
          }
        }
      }
      execute_standard_prefill_batch(
          session, options, layer, *current, *next, batch,
          phase_timing == nullptr ? nullptr : &phase_timing->standard, token_start,
          prefix_length);
      if (moved_shared_workspace) {
        move_standard_prefill_workspace(state, *shared_standard_workspace_owner);
      }
    }
    current = next;
    next = next == session.prefill_residual_a_buffer.get()
               ? session.prefill_residual_b_buffer.get()
               : session.prefill_residual_a_buffer.get();
  }
}

void capture_batch_prefill_layer_sequence_graph(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options,
    std::uint64_t batch, std::uint64_t layer_count) {
  if (session.batch_prefill_layer_sequence_graph_failed) return;
  if (batch_prefill_graph_matches(session, options, batch, layer_count)) return;
  if (session.prefill_hidden_input_buffer == nullptr || session.prefill_residual_a_buffer == nullptr ||
      session.prefill_residual_b_buffer == nullptr) {
    throw std::runtime_error("CUDA batch prefill graph workspaces are not initialized");
  }
  session.batch_prefill_layer_sequence_graph_exec.reset();
  cudaGraph_t graph{};
  cudaGraphExec_t graph_exec{};
  bool capture_active = false;
  try {
    // A non-captured warmup materializes every lazy per-layer buffer and FFN
    // workspace. The graph itself then contains only steady-state operations.
    reset_batch_prefill_state(session);
    execute_batch_prefill_layer_sequence(session, options, batch, layer_count, nullptr);
    check_cuda(cudaStreamSynchronize(cudaStreamPerThread),
               "cudaStreamSynchronize CUDA batch prefill graph warmup");
    reset_batch_prefill_state(session);
    check_cuda(cudaStreamSynchronize(cudaStreamPerThread),
               "cudaStreamSynchronize CUDA batch prefill graph reset");

    check_cuda(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal),
               "cudaStreamBeginCapture CUDA batch prefill layer sequence");
    capture_active = true;
    execute_batch_prefill_layer_sequence(session, options, batch, layer_count, nullptr);
    check_cuda(cudaStreamEndCapture(cudaStreamPerThread, &graph),
               "cudaStreamEndCapture CUDA batch prefill layer sequence");
    capture_active = false;
    check_cuda(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0),
               "cudaGraphInstantiate CUDA batch prefill layer sequence");
    check_cuda(cudaGraphDestroy(graph), "cudaGraphDestroy CUDA batch prefill layer sequence");
    graph = nullptr;
    // Materialize the executable graph on the device while session preparation
    // is still outside request latency. Without an explicit upload, CUDA may
    // defer this work until the first replay, making the first request pay a
    // one-time launch/setup penalty that is invisible to steady-state A/B runs.
    check_cuda(cudaGraphUpload(graph_exec, cudaStreamPerThread),
               "cudaGraphUpload CUDA batch prefill layer sequence");
    check_cuda(cudaStreamSynchronize(cudaStreamPerThread),
               "cudaStreamSynchronize CUDA batch prefill graph upload");
    session.batch_prefill_layer_sequence_graph_exec = make_cuda_graph_exec_owner(graph_exec);
    session.batch_prefill_graph_input = session.prefill_hidden_input_buffer->data();
    session.batch_prefill_graph_output =
        (layer_count & 1U) != 0U ? session.prefill_residual_a_buffer->data()
                                 : session.prefill_residual_b_buffer->data();
    session.batch_prefill_graph_batch = batch;
    session.batch_prefill_graph_layer_start = options.layer_start;
    session.batch_prefill_graph_layer_count = layer_count;
    session.batch_prefill_graph_epsilon = options.epsilon;
    session.batch_prefill_graph_projection_pack = options.use_qwen35_prefill_projection_pack;
    session.batch_prefill_graph_ffn_gate_up_pack = options.use_qwen35_prefill_ffn_gate_up_pack;
    session.batch_prefill_graph_deltanet_chunk2 = options.use_qwen35_deltanet_chunk2_prefill;
    session.batch_prefill_graph_fused_output_residual_add =
        options.fuse_qwen35_hybrid_output_residual_add;
    session.batch_prefill_graph_fused_conv_prepare = options.fuse_qwen35_hybrid_conv_prepare;
    session.batch_prefill_graph_fused_alpha_beta_warp = options.fuse_qwen35_hybrid_alpha_beta_warp;
    session.batch_prefill_graph_fused_projection_quad = options.fuse_qwen35_hybrid_projection_quad;
    session.batch_prefill_graph_fused_ffn_gate_up_silu = options.fuse_int8_ffn_gate_up_silu;
    reset_batch_prefill_state(session);
    check_cuda(cudaStreamSynchronize(cudaStreamPerThread),
               "cudaStreamSynchronize CUDA batch prefill graph final reset");
  } catch (const std::exception& error) {
    if (capture_active) {
      cudaGraph_t abandoned_graph{};
      (void)cudaStreamEndCapture(cudaStreamPerThread, &abandoned_graph);
      if (abandoned_graph != nullptr) (void)cudaGraphDestroy(abandoned_graph);
    }
    if (graph != nullptr) (void)cudaGraphDestroy(graph);
    if (graph_exec != nullptr) (void)cudaGraphExecDestroy(graph_exec);
    session.batch_prefill_layer_sequence_graph_exec.reset();
    session.batch_prefill_graph_input = nullptr;
    session.batch_prefill_graph_output = nullptr;
    for (auto& [layer_index, state] : session.qwen35_hybrid_layers) {
      (void)layer_index;
      release_qwen35_prefill_workspace(state);
    }
    for (auto& [layer_index, state] : session.standard_int8_attention_layers) {
      (void)layer_index;
      release_standard_prefill_workspace(state);
    }
    // Capture may have launched kernels before the allocation failure. Those
    // kernels can already have written recurrent/KV state, so restore the
    // same clean state expected by the streamed fallback path.
    reset_batch_prefill_state(session);
    (void)cudaStreamSynchronize(cudaStreamPerThread);
    (void)cudaGetLastError();
    session.batch_prefill_layer_sequence_graph_failure_reason = error.what();
    session.batch_prefill_layer_sequence_graph_failed = true;
  }
}

void run_batch_prefill(PreparedCudaSession& session,
                       const CudaSessionGreedyDecodeOptions& options,
                       const std::vector<std::int64_t>& prompt_token_ids,
                       std::uint64_t batch, std::uint64_t layer_count,
                       bool* used, BatchPrefillPhaseTiming* phase_timing) {
  *used = false;
  session.batch_prefill_graph_replay_device_elapsed_ms = 0.0;
  const auto& embedding = find_tensor_info_or_throw(
      session.model_info, options.embedding_tensor_name, "CUDA batch prefill embedding");
  if (embedding.dimensions.size() != 2 || embedding.dimensions[0] == 0)
    throw std::runtime_error("CUDA batch prefill embedding dimensions are invalid");
  const auto hidden_size = embedding.dimensions[0];
  if (batch == 0 || prompt_token_ids.size() != to_size(batch, "CUDA batch prefill prompt")) {
    throw std::runtime_error("CUDA batch prefill prompt and batch size do not match");
  }
  const auto chunk_size = resolve_prefill_chunk_size(options, batch);
  // MTP currently consumes the complete prompt hidden matrix to seed its
  // private cache. Keep its established full-window path until MTP gets its
  // own chunked prefix artifact; ordinary target prefill remains streamed.
  const auto effective_chunk_size = options.use_mtp ? batch : chunk_size;
  if (effective_chunk_size != chunk_size) {
    session.batch_prefill_layer_sequence_graph_failure_reason =
        "mtp_requires_full_prompt_hidden_prefix";
  }
  ensure_session_prefill_workspace(session, effective_chunk_size, hidden_size);
  std::vector<std::int64_t> first_chunk(
      prompt_token_ids.begin(),
      prompt_token_ids.begin() + to_size(std::min(batch, effective_chunk_size),
                                         "CUDA batch prefill first chunk"));
  build_batch_embeddings(session, options, first_chunk,
                         static_cast<std::uint64_t>(first_chunk.size()), hidden_size);
  if (effective_chunk_size == batch && options.fuse_batch_prefill_layer_sequence_graph &&
      phase_timing == nullptr) {
    capture_batch_prefill_layer_sequence_graph(session, options, batch, layer_count);
    if (session.batch_prefill_layer_sequence_graph_exec != nullptr) {
      cudaEvent_t graph_start{};
      cudaEvent_t graph_stop{};
      check_cuda(cudaEventCreate(&graph_start), "cudaEventCreate batch prefill graph replay start");
      check_cuda(cudaEventCreate(&graph_stop), "cudaEventCreate batch prefill graph replay stop");
      check_cuda(cudaEventRecord(graph_start, cudaStreamPerThread),
                 "cudaEventRecord batch prefill graph replay start");
      check_cuda(cudaGraphLaunch(
                     static_cast<cudaGraphExec_t>(
                         session.batch_prefill_layer_sequence_graph_exec.get()),
                     cudaStreamPerThread),
                 "cudaGraphLaunch CUDA batch prefill layer sequence");
      check_cuda(cudaEventRecord(graph_stop, cudaStreamPerThread),
                 "cudaEventRecord batch prefill graph replay stop");
      check_cuda(cudaEventSynchronize(graph_stop),
                 "cudaEventSynchronize batch prefill graph replay");
      float graph_elapsed_ms = 0.0F;
      check_cuda(cudaEventElapsedTime(&graph_elapsed_ms, graph_start, graph_stop),
                 "cudaEventElapsedTime batch prefill graph replay");
      (void)cudaEventDestroy(graph_start);
      (void)cudaEventDestroy(graph_stop);
      session.batch_prefill_graph_replay_device_elapsed_ms = graph_elapsed_ms;
      *used = true;
      return;
    }
  }
  const auto layer_end = checked_add_u64(options.layer_start, layer_count,
                                         "CUDA batch prefill layer end");
  const auto run_chunk = [&](std::uint64_t token_start, std::uint64_t chunk_batch) {
    const auto begin = to_size(token_start, "CUDA batch prefill chunk start");
    const auto end = begin + to_size(chunk_batch, "CUDA batch prefill chunk size");
    std::vector<std::int64_t> chunk(prompt_token_ids.begin() + begin,
                                    prompt_token_ids.begin() + end);
    ensure_session_prefill_workspace(session, chunk_batch, hidden_size);
    build_batch_embeddings(session, options, chunk, chunk_batch, hidden_size);
    const cubulate::cuda::DeviceBuffer* current = session.prefill_hidden_input_buffer.get();
    cubulate::cuda::DeviceBuffer* next = session.prefill_residual_a_buffer.get();
    for (std::uint64_t layer = options.layer_start; layer < layer_end; ++layer) {
      const auto hybrid = is_model_hybrid_layer(session.model, layer);
      cudaEvent_t start_event{};
      cudaEvent_t stop_event{};
      if (phase_timing != nullptr) {
        check_cuda(cudaEventCreate(&start_event), "cudaEventCreate batch prefill layer start");
        check_cuda(cudaEventCreate(&stop_event), "cudaEventCreate batch prefill layer stop");
        check_cuda(cudaEventRecord(start_event, cudaStreamPerThread),
                   "cudaEventRecord batch prefill layer start");
      }
      if (hybrid) {
        execute_qwen35_hybrid_prefill_batch(
            session, options, layer, *current, *next, chunk_batch,
            phase_timing == nullptr ? nullptr : &phase_timing->hybrid);
      } else {
        if (session.standard_int8_attention_layers.find(layer) ==
            session.standard_int8_attention_layers.end()) {
          const auto plan = build_layer_execution_plan(session.model.weight_bindings, layer);
          const auto contract = build_layer_shape_contract(plan);
          const auto* norm_role = find_layer_role_by_role(plan, "attn_norm.weight");
          const auto* output_role = find_layer_role_by_role(plan, "attn_output.weight");
          if (!contract.attention_shape_ready || !contract.hidden_size_ready || norm_role == nullptr ||
              output_role == nullptr) {
            throw std::runtime_error("CUDA batch prefill standard layer contract is incomplete");
          }
          CudaLayerAttentionBlockResult synthetic;
          synthetic.layer_index = layer;
          synthetic.hidden_size = contract.hidden_size;
          synthetic.attention_q_size = contract.attention_q_size;
          synthetic.attention_kv_size = contract.attention_kv_size;
          if (layer >= session.kv_cache.layers.size()) {
            throw std::runtime_error("CUDA batch prefill standard layer is outside KV cache");
          }
          synthetic.head_count = session.kv_cache.plan.head_count;
          synthetic.kv_head_count = session.kv_cache.layers.at(to_size(layer, "CUDA batch layer")).plan.kv_head_count;
          synthetic.head_dim = session.kv_cache.layers.at(to_size(layer, "CUDA batch layer")).plan.head_dim;
          synthetic.qkv.attention_q_projection_size = contract.attention_q_projection_size;
          synthetic.qkv.attention_q_size = contract.attention_q_size;
          synthetic.qkv.attention_q_packed_gate = contract.attention_q_packed_gate;
          synthetic.qkv.attention_kv_size = contract.attention_kv_size;
          synthetic.norm.tensor.tensor_name = norm_role->name;
          synthetic.attention.output.tensor_name = output_role->name;
          (void)initialize_standard_int8_attention_layer_state(session, synthetic);
        }
        execute_standard_prefill_batch(
            session, options, layer, *current, *next, chunk_batch,
            phase_timing == nullptr ? nullptr : &phase_timing->standard, token_start,
            token_start);
      }
      if (phase_timing != nullptr) {
        check_cuda(cudaEventRecord(stop_event, cudaStreamPerThread),
                   "cudaEventRecord batch prefill layer stop");
        check_cuda(cudaEventSynchronize(stop_event), "cudaEventSynchronize batch prefill layer");
        float elapsed_ms = 0.0F;
        check_cuda(cudaEventElapsedTime(&elapsed_ms, start_event, stop_event),
                   "cudaEventElapsedTime batch prefill layer");
        if (hybrid) phase_timing->hybrid_device_elapsed_ms += elapsed_ms;
        else phase_timing->standard_device_elapsed_ms += elapsed_ms;
        (void)cudaEventDestroy(start_event);
        (void)cudaEventDestroy(stop_event);
      }
      if (hybrid) {
        release_qwen35_prefill_workspace(session.qwen35_hybrid_layers.at(layer));
      } else {
        release_standard_prefill_workspace(session.standard_int8_attention_layers.at(layer));
      }
      current = next;
      next = (next == session.prefill_residual_a_buffer.get())
                 ? session.prefill_residual_b_buffer.get()
                 : session.prefill_residual_a_buffer.get();
    }
  };
  for (std::uint64_t token_start = 0; token_start < batch;) {
    const auto chunk_batch = std::min(effective_chunk_size, batch - token_start);
    run_chunk(token_start, chunk_batch);
    token_start += chunk_batch;
  }
  *used = true;
}

void reset_batch_prefill_state(PreparedCudaSession& session) {
  for (auto& entry : session.qwen35_hybrid_layers) {
    if (entry.second.conv_state_buffer != nullptr) entry.second.conv_state_buffer->fill_zero();
    if (entry.second.ssm_state_buffer != nullptr) entry.second.ssm_state_buffer->fill_zero();
  }
  for (auto& layer : session.kv_cache.layers) {
    if (layer.key_buffer != nullptr) layer.key_buffer->fill_zero();
    if (layer.value_buffer != nullptr) layer.value_buffer->fill_zero();
  }
}

// MTP keeps its own prompt prefix, so the target's token-major prefill
// workspace and graphs can be returned before allocating the MTP intermediates.
// This is important on 10 GiB devices where a 4k prefix otherwise leaves too
// little headroom for target verification.
void release_session_prefill_workspace_for_mtp(PreparedCudaSession& session) {
  session.batch_prefill_layer_sequence_graph_exec.reset();
  session.batch_prefill_graph_input = nullptr;
  session.batch_prefill_graph_output = nullptr;
  session.batch_prefill_graph_batch = 0;
  // Batch prefill takes precedence over the scalar graph path.  If a caller
  // happened to create the scalar graph as well, discard it before releasing
  // the buffers whose addresses it captured.
  session.prefill_layer_sequence_graph_exec.reset();
  session.prefill_graph_input = nullptr;
  session.prefill_graph_output = nullptr;
  for (auto& [layer_index, state] : session.qwen35_hybrid_layers) {
    (void)layer_index;
    release_qwen35_prefill_workspace(state);
    state.prefill_projection_weight_buffer.reset();
    state.prefill_projection_scale_buffer.reset();
    state.prefill_projection_rows = 0;
    state.prefill_ffn_gate_up_weight_buffer.reset();
    state.prefill_ffn_gate_up_scale_buffer.reset();
    state.prefill_ffn_gate_up_rows = 0;
  }
  for (auto& [layer_index, state] : session.standard_int8_attention_layers) {
    (void)layer_index;
    release_standard_prefill_workspace(state);
    state.prefill_qkv_weight_buffer.reset();
    state.prefill_qkv_scale_buffer.reset();
    state.prefill_qkv_rows = 0;
  }
  for (auto& [layer_index, state] : session.standard_int8_ffn_layers) {
    (void)layer_index;
    state.prefill_gate_up_weight_buffer.reset();
    state.prefill_gate_up_scale_buffer.reset();
    state.prefill_gate_up_rows = 0;
  }
  session.prefill_hidden_input_buffer.reset();
  session.prefill_residual_a_buffer.reset();
  session.prefill_residual_b_buffer.reset();
  session.prefill_final_hidden_buffer.reset();
  session.prefill_batch_capacity = 0;
  session.prefill_gemm_accumulator_buffer.reset();
  session.prefill_attention_query_gather_buffer.reset();
  session.prefill_attention_query_scale_buffer.reset();
  session.prefill_attention_key_gather_buffer.reset();
  session.prefill_attention_key_scale_buffer.reset();
  session.prefill_attention_score_buffer.reset();
  session.prefill_attention_accumulator_buffer.reset();
  session.prefill_ffn_workspace.input_quant.reset();
  session.prefill_ffn_workspace.input_scales.reset();
  session.prefill_ffn_workspace.gate_output.reset();
  session.prefill_ffn_workspace.up_output.reset();
  session.prefill_ffn_workspace.fused_quant.reset();
  session.prefill_ffn_workspace.fused_scales.reset();
  session.prefill_ffn_workspace.gemm_accumulator.reset();
  session.prefill_ffn_workspace.batch_capacity = 0;
  session.prefill_ffn_workspace.hidden_size_capacity = 0;
  session.prefill_ffn_workspace.intermediate_size_capacity = 0;
}

struct StandardSequenceRun {
  CudaEmbeddingHiddenResult hidden;
  std::vector<CudaSessionGreedyDecodeLayerStep> layers;
  const cubulate::cuda::DeviceBuffer* final_hidden_output{};
};

using SequenceRunner = StandardSequenceRun (*)(PreparedCudaSession&,
                                               const CudaSessionGreedyDecodeOptions&, std::uint64_t,
                                               std::uint64_t, std::int64_t, FastDecodeTimingEvents*);

struct HybridVerifySnapshot {
  std::uint64_t layer_index{};
  std::unique_ptr<cubulate::cuda::DeviceBuffer> conv_state;
  std::unique_ptr<cubulate::cuda::DeviceBuffer> ssm_state;
};

struct TargetVerifyBatchRun {
  const cubulate::cuda::DeviceBuffer* final_hidden_output{};
  std::uint64_t hidden_size{};
  std::vector<std::int64_t> next_token_ids;
  std::vector<std::unique_ptr<cubulate::cuda::DeviceBuffer>> row_hidden;
  std::vector<HybridVerifySnapshot> hybrid_snapshot;
};

std::vector<HybridVerifySnapshot> snapshot_hybrid_states(
    PreparedCudaSession& session, int device_index) {
  std::vector<HybridVerifySnapshot> snapshot;
  snapshot.reserve(session.qwen35_hybrid_layers.size());
  for (auto& [layer_index, state] : session.qwen35_hybrid_layers) {
    HybridVerifySnapshot item;
    item.layer_index = layer_index;
    if (state.conv_state_buffer != nullptr) {
      item.conv_state = std::make_unique<cubulate::cuda::DeviceBuffer>(
          state.conv_state_buffer->size_bytes(), device_index);
      check_cuda(cudaMemcpyAsync(item.conv_state->data(), state.conv_state_buffer->data(),
                                 state.conv_state_buffer->size_bytes(), cudaMemcpyDeviceToDevice,
                                 cudaStreamPerThread),
                 "CUDA MTP verify snapshot convolution state");
    }
    if (state.ssm_state_buffer != nullptr) {
      item.ssm_state = std::make_unique<cubulate::cuda::DeviceBuffer>(
          state.ssm_state_buffer->size_bytes(), device_index);
      check_cuda(cudaMemcpyAsync(item.ssm_state->data(), state.ssm_state_buffer->data(),
                                 state.ssm_state_buffer->size_bytes(), cudaMemcpyDeviceToDevice,
                                 cudaStreamPerThread),
                 "CUDA MTP verify snapshot DeltaNet state");
    }
    snapshot.push_back(std::move(item));
  }
  return snapshot;
}

void restore_hybrid_states(PreparedCudaSession& session,
                           const std::vector<HybridVerifySnapshot>& snapshot) {
  for (const auto& item : snapshot) {
    auto it = session.qwen35_hybrid_layers.find(item.layer_index);
    if (it == session.qwen35_hybrid_layers.end()) continue;
    auto& state = it->second;
    if (item.conv_state != nullptr && state.conv_state_buffer != nullptr) {
      check_cuda(cudaMemcpyAsync(state.conv_state_buffer->data(), item.conv_state->data(),
                                 item.conv_state->size_bytes(), cudaMemcpyDeviceToDevice,
                                 cudaStreamPerThread),
                 "CUDA MTP verify restore convolution state");
    }
    if (item.ssm_state != nullptr && state.ssm_state_buffer != nullptr) {
      check_cuda(cudaMemcpyAsync(state.ssm_state_buffer->data(), item.ssm_state->data(),
                                 item.ssm_state->size_bytes(), cudaMemcpyDeviceToDevice,
                                 cudaStreamPerThread),
                 "CUDA MTP verify restore DeltaNet state");
    }
  }
}

TargetVerifyBatchRun run_target_verify_batch(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options,
    const std::vector<std::int64_t>& input_token_ids, std::uint64_t token_start,
    std::uint64_t prefix_length, std::uint64_t layer_count) {
  if (input_token_ids.empty()) {
    throw std::runtime_error("CUDA MTP target verify batch cannot be empty");
  }
  if (session.kv_cache.plan.bytes_per_element != sizeof(std::uint16_t)) {
    throw std::runtime_error(
        "CUDA MTP target verify batch currently requires an FP16 target KV cache");
  }
  if (prefix_length != token_start || prefix_length + input_token_ids.size() >
                                        session.kv_cache.plan.context_length) {
    throw std::runtime_error("CUDA MTP target verify batch context geometry is invalid");
  }
  const auto& embedding = find_tensor_info_or_throw(
      session.model_info, options.embedding_tensor_name, "CUDA MTP verify embedding");
  if (embedding.dimensions.size() != 2 || embedding.dimensions[0] == 0) {
    throw std::runtime_error("CUDA MTP verify embedding dimensions are invalid");
  }
  const auto batch = static_cast<std::uint64_t>(input_token_ids.size());
  const auto hidden_size = embedding.dimensions[0];
  const auto& output_tensor = find_output_tensor_info_or_throw(
      session.model_info, options.output_tensor_name, "CUDA MTP verify output");
  if (output_tensor.dimensions.size() != 2 || output_tensor.dimensions[1] == 0) {
    throw std::runtime_error("CUDA MTP verify output tensor dimensions are invalid");
  }
  const auto vocab_size = to_size(output_tensor.dimensions[1], "CUDA MTP verify vocab size");
  ensure_session_prefill_workspace(session, batch, hidden_size);
  build_batch_embeddings(session, options, input_token_ids, batch, hidden_size);

  TargetVerifyBatchRun run;
  run.hidden_size = hidden_size;
  run.hybrid_snapshot = snapshot_hybrid_states(session, session.model.options.device_index);
  const cubulate::cuda::DeviceBuffer* current = session.prefill_hidden_input_buffer.get();
  cubulate::cuda::DeviceBuffer* next = session.prefill_residual_a_buffer.get();
  const auto layer_end = checked_add_u64(options.layer_start, layer_count,
                                         "CUDA MTP verify layer end");
  for (std::uint64_t layer = options.layer_start; layer < layer_end; ++layer) {
    if (is_model_hybrid_layer(session.model, layer)) {
      execute_qwen35_hybrid_prefill_batch(session, options, layer, *current, *next, batch);
    } else {
      if (session.standard_int8_attention_layers.find(layer) ==
          session.standard_int8_attention_layers.end()) {
        const auto plan = build_layer_execution_plan(session.model.weight_bindings, layer);
        const auto contract = build_layer_shape_contract(plan);
        const auto* norm_role = find_layer_role_by_role(plan, "attn_norm.weight");
        const auto* output_role = find_layer_role_by_role(plan, "attn_output.weight");
        if (!contract.attention_shape_ready || !contract.hidden_size_ready || norm_role == nullptr ||
            output_role == nullptr) {
          throw std::runtime_error("CUDA MTP verify standard layer contract is incomplete");
        }
        CudaLayerAttentionBlockResult synthetic;
        synthetic.layer_index = layer;
        synthetic.hidden_size = contract.hidden_size;
        synthetic.attention_q_size = contract.attention_q_size;
        synthetic.attention_kv_size = contract.attention_kv_size;
        synthetic.head_count = session.kv_cache.plan.head_count;
        synthetic.kv_head_count = session.kv_cache.layers.at(
            to_size(layer, "CUDA MTP verify layer")).plan.kv_head_count;
        synthetic.head_dim = session.kv_cache.layers.at(
            to_size(layer, "CUDA MTP verify layer")).plan.head_dim;
        synthetic.qkv.attention_q_projection_size = contract.attention_q_projection_size;
        synthetic.qkv.attention_q_size = contract.attention_q_size;
        synthetic.qkv.attention_q_packed_gate = contract.attention_q_packed_gate;
        synthetic.qkv.attention_kv_size = contract.attention_kv_size;
        synthetic.norm.tensor.tensor_name = norm_role->name;
        synthetic.attention.output.tensor_name = output_role->name;
        (void)initialize_standard_int8_attention_layer_state(session, synthetic);
      }
      execute_standard_prefill_batch(session, options, layer, *current, *next, batch, nullptr,
                                     token_start, prefix_length);
    }
    current = next;
    next = next == session.prefill_residual_a_buffer.get()
               ? session.prefill_residual_b_buffer.get()
               : session.prefill_residual_a_buffer.get();
  }
  run.final_hidden_output = current;
  if (run.final_hidden_output == nullptr) {
    throw std::runtime_error("CUDA MTP verify batch produced no hidden output");
  }

  // Verify target rows with one batched W8A8 vocabulary projection whenever
  // the output weight is unpacked W8. This avoids launching the full output
  // executor and synchronizing once per draft row. W4/W6 output profiles use
  // the scalar executor below because their packed layouts have no batched
  // rowwise GEMM contract yet.
  auto row_hidden = std::make_unique<cubulate::cuda::DeviceBuffer>(
      static_cast<std::size_t>(hidden_size) * sizeof(float), session.model.options.device_index);
  const auto row_bytes = static_cast<std::size_t>(hidden_size) * sizeof(float);
  run.next_token_ids.reserve(input_token_ids.size());

  bool used_batched_logits = false;
  if (!cubulate::cuda::kernel_timing_enabled() && session.layer_block_runner != nullptr) {
    CudaInt8AttentionOutputOptions output_options;
    output_options.model_path = !session.model.plan.path.empty()
                                    ? session.model.plan.path
                                    : session.model.options.model_path;
    output_options.device_index = session.model.options.device_index;
    // Qwen3.5 ties output.weight to token_embd.weight in GGUF. Reuse the
    // already resolved tensor descriptor rather than the CLI alias.
    output_options.output_tensor_name = output_tensor.name;
    output_options.int8_repack_cache_path = session.model.options.int8_repack_cache_path;
    output_options.int8_repack_cache_required = session.model.options.int8_repack_cache_required;
    output_options.int8_weight_bits = session.model.options.int8_weight_bits;
    output_options.w6_precision_policy = session.model.options.w6_precision_policy;
    auto& output_executor = session.layer_block_runner->int8_attention_output_executor(output_options);
    const auto& output_weight = output_executor.output_weight_state();
    const auto output_rows = output_weight.rows;
    const auto output_cols = output_weight.cols;
    const auto expected_weight_bytes = to_size(
        checked_multiply_u64(output_rows, output_cols, "CUDA MTP batched logits weight elements"),
        "CUDA MTP batched logits weight bytes");
    const bool unpacked_w8 = output_weight.effective_weight_bits == 8 &&
                             output_weight.weight_values != nullptr &&
                             output_weight.weight_values->size_bytes() >= expected_weight_bytes;
    if (unpacked_w8 && output_cols == hidden_size && output_rows != 0) {
      const auto batch = static_cast<std::uint64_t>(input_token_ids.size());
      const auto hidden_elements = to_size(
          checked_multiply_u64(batch, hidden_size, "CUDA MTP batched logits hidden elements"),
          "CUDA MTP batched logits hidden elements");
      const auto logits_elements = to_size(
          checked_multiply_u64(batch, output_rows, "CUDA MTP batched logits output elements"),
          "CUDA MTP batched logits output elements");
      cubulate::cuda::DeviceBuffer normalized_hidden(hidden_elements * sizeof(float),
                                                 session.model.options.device_index);
      cubulate::cuda::DeviceBuffer quantized_hidden(hidden_elements,
                                                session.model.options.device_index);
      cubulate::cuda::DeviceBuffer input_scales(batch * sizeof(float),
                                            session.model.options.device_index);
      cubulate::cuda::DeviceBuffer logits(logits_elements * sizeof(float),
                                      session.model.options.device_index);
      cubulate::cuda::DeviceBuffer accum(logits_elements * sizeof(std::int32_t),
                                     session.model.options.device_index);
      normalize_cuda_output_hidden_batched(session.model, options.output_tensor_name,
                                           *run.final_hidden_output, batch, normalized_hidden);
      (void)cubulate::cuda::quantize_f32_to_int8_symmetric_batched_device_scale_into(
          normalized_hidden, quantized_hidden, input_scales, batch, hidden_size);
      (void)cubulate::cuda::int8_rowwise_batched_matmul_f32_device_scale_into(
          *output_weight.weight_values, *output_weight.row_scales, output_rows, output_cols,
          quantized_hidden, input_scales, batch, logits, &accum);
      const auto row_workspace_bytes = cubulate::cuda::argmax_f32_workspace_bytes(output_rows);
      cubulate::cuda::DeviceBuffer argmax_workspace(
          static_cast<std::size_t>(batch) * row_workspace_bytes,
          session.model.options.device_index);
      cubulate::cuda::DeviceBuffer argmax_output(
          static_cast<std::size_t>(batch) * sizeof(cubulate::cuda::CudaArgmaxF32Value),
          session.model.options.device_index);
      (void)cubulate::cuda::argmax_f32_batched_device_into(
          logits, argmax_workspace, argmax_output, batch, output_rows);
      std::vector<cubulate::cuda::CudaArgmaxF32Value> host_argmax(input_token_ids.size());
      argmax_output.copy_to_host(host_argmax.data(), host_argmax.size() * sizeof(host_argmax[0]));
      for (std::size_t row = 0; row < input_token_ids.size(); ++row) {
        run.next_token_ids.push_back(static_cast<std::int64_t>(host_argmax[row].index));
      }
      if (std::getenv("NEXA_MTP_VERIFY_DEBUG") != nullptr) {
        std::cerr << "MTP verify batch start=" << token_start << " inputs=";
        for (const auto id : input_token_ids) std::cerr << id << ',';
        std::cerr << " targets=";
        for (const auto id : run.next_token_ids) std::cerr << id << ',';
        std::cerr << '\n';
      }
      used_batched_logits = true;
    }
  }
  if (used_batched_logits) return run;

  for (std::size_t row = 0; row < input_token_ids.size(); ++row) {
    check_cuda(cudaMemcpyAsync(
                   row_hidden->data(),
                   static_cast<const unsigned char*>(run.final_hidden_output->data()) +
                       row * row_bytes,
                   row_bytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread),
               "CUDA MTP verify hidden row copy");
    CudaHiddenLogitsOptions logits_options;
    logits_options.output_tensor_name = options.output_tensor_name;
    logits_options.logits_limit = vocab_size;
    logits_options.fuse_input_rmsnorm_int8 = options.fuse_logits_input_rmsnorm_int8;
    auto logits = compute_cuda_hidden_logits_int8_output(
        session.model, logits_options, *row_hidden, session.layer_block_runner.get());
    const auto* output = logits.borrowed_logits_output != nullptr
                             ? logits.borrowed_logits_output
                             : logits.logits.output.get();
    if (output == nullptr) throw std::runtime_error("CUDA MTP verify logits output is missing");
    const auto workspace_bytes = cubulate::cuda::argmax_f32_workspace_bytes(logits.logits.output_count);
    if (session.greedy_argmax_workspace == nullptr ||
        session.greedy_argmax_workspace->size_bytes() < workspace_bytes) {
      session.greedy_argmax_workspace = std::make_unique<cubulate::cuda::DeviceBuffer>(
          workspace_bytes, session.model.options.device_index);
    }
    (void)cubulate::cuda::argmax_f32_device_into(*output, *session.greedy_argmax_workspace,
                                             logits.logits.output_count);
    cubulate::cuda::CudaArgmaxF32Value value{};
    session.greedy_argmax_workspace->copy_to_host(&value, sizeof(value));
    run.next_token_ids.push_back(static_cast<std::int64_t>(value.index));
  }
  return run;
}

// A speculative verify batch is normally only a few draft tokens. Routing a
// 4-row continuation through the prompt-prefill attention kernels makes the
// 4k-prefix case vastly slower than the established scalar decode path. Keep
// verification on that fast path until there is a dedicated small-batch
// continuation kernel with comparable behavior.
TargetVerifyBatchRun run_target_verify_scalar(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options,
    const std::vector<std::int64_t>& input_token_ids, std::uint64_t token_start,
    std::uint64_t prefix_length, std::uint64_t layer_count, SequenceRunner run_sequence) {
  if (input_token_ids.empty()) {
    throw std::runtime_error("CUDA MTP target verify batch cannot be empty");
  }
  if (session.kv_cache.plan.bytes_per_element != sizeof(std::uint16_t)) {
    throw std::runtime_error(
        "CUDA MTP target verification currently requires an FP16 target KV cache");
  }
  if (prefix_length != token_start || prefix_length + input_token_ids.size() >
                                        session.kv_cache.plan.context_length) {
    throw std::runtime_error("CUDA MTP target verify batch context geometry is invalid");
  }

  TargetVerifyBatchRun run;
  run.hybrid_snapshot = snapshot_hybrid_states(session, session.model.options.device_index);
  run.next_token_ids.reserve(input_token_ids.size());
  const auto& output_tensor = find_output_tensor_info_or_throw(
      session.model_info, options.output_tensor_name, "CUDA MTP scalar verify output");
  if (output_tensor.dimensions.size() != 2 || output_tensor.dimensions[1] == 0) {
    throw std::runtime_error("CUDA MTP scalar verify output tensor dimensions are invalid");
  }
  const auto vocab_size = to_size(output_tensor.dimensions[1], "CUDA MTP scalar verify vocab size");
  for (std::size_t row = 0; row < input_token_ids.size(); ++row) {
    auto target = run_sequence(session, options, layer_count,
                               token_start + static_cast<std::uint64_t>(row),
                               input_token_ids[row], nullptr);
    if (target.final_hidden_output == nullptr || target.hidden.hidden_size == 0) {
      throw std::runtime_error("CUDA MTP scalar target verify produced no hidden output");
    }
    const auto row_bytes = static_cast<std::size_t>(target.hidden.hidden_size) * sizeof(float);
    auto saved_hidden = std::make_unique<cubulate::cuda::DeviceBuffer>(
        row_bytes, session.model.options.device_index);
    check_cuda(cudaMemcpyAsync(saved_hidden->data(), target.final_hidden_output->data(), row_bytes,
                               cudaMemcpyDeviceToDevice, cudaStreamPerThread),
               "CUDA MTP scalar target hidden save");
    run.row_hidden.push_back(std::move(saved_hidden));
    CudaHiddenLogitsOptions logits_options;
    logits_options.output_tensor_name = options.output_tensor_name;
    logits_options.logits_limit = vocab_size;
    logits_options.fuse_input_rmsnorm_int8 = options.fuse_logits_input_rmsnorm_int8;
    logits_options.borrow_executor_output = true;
    auto logits = compute_cuda_hidden_logits_int8_output(
        session.model, logits_options, *run.row_hidden.back(), session.layer_block_runner.get());
    const auto* output = logits.borrowed_logits_output != nullptr
                             ? logits.borrowed_logits_output
                             : logits.logits.output.get();
    if (output == nullptr || logits.logits.output_count == 0) {
      throw std::runtime_error("CUDA MTP scalar target verify logits output is missing");
    }
    const auto workspace_bytes = cubulate::cuda::argmax_f32_workspace_bytes(logits.logits.output_count);
    if (session.greedy_argmax_workspace == nullptr ||
        session.greedy_argmax_workspace->size_bytes() < workspace_bytes) {
      session.greedy_argmax_workspace = std::make_unique<cubulate::cuda::DeviceBuffer>(
          workspace_bytes, session.model.options.device_index);
    }
    (void)cubulate::cuda::argmax_f32_device_into(
        *output, *session.greedy_argmax_workspace, logits.logits.output_count);
    cubulate::cuda::CudaArgmaxF32Value value{};
    session.greedy_argmax_workspace->copy_to_host(&value, sizeof(value));
    if (value.index >= logits.logits.output_count) {
      throw std::runtime_error("CUDA MTP scalar target verify argmax is outside logits range");
    }
    run.next_token_ids.push_back(static_cast<std::int64_t>(value.index));
    run.final_hidden_output = run.row_hidden.back().get();
    run.hidden_size = target.hidden.hidden_size;
  }
  return run;
}

StandardSequenceRun run_decode_layer_sequence_graph(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options,
    std::uint64_t layer_count, std::uint64_t token_index, std::int64_t token_id) {
  if (token_id < 0) {
    throw std::runtime_error("CUDA session decode layer graph token id must be non-negative");
  }
  if (token_index >= session.kv_cache.plan.context_length) {
    throw std::runtime_error("CUDA session decode layer graph token index is outside KV context");
  }
  if (session.kv_cache.plan.bytes_per_element != sizeof(std::uint16_t)) {
    throw std::runtime_error("CUDA session decode layer graph requires an FP16 KV cache");
  }

  CudaEmbeddingHiddenOptions hidden_options;
  hidden_options.embedding_tensor_name = options.embedding_tensor_name;
  hidden_options.token_id = static_cast<std::uint64_t>(token_id);
  auto hidden = session.options.cache_only_int8_embedding
                    ? compute_cuda_embedding_hidden_int8(session.model, hidden_options,
                                                         *session.layer_block_runner,
                                                         &session.decode_embedding_buffer)
                    : compute_cuda_embedding_hidden(session.model, hidden_options);
  if (hidden.hidden.output == nullptr) {
    throw std::runtime_error("CUDA session decode layer graph embedding output is missing");
  }
  prepare_decode_hidden_workspace(session, *hidden.hidden.output, hidden.hidden_size);
  if (session.options.cache_only_int8_embedding) {
    session.decode_embedding_buffer = std::move(hidden.hidden.output);
  }

  // Capture identity includes the workspace addresses. A shape-changing
  // embedding implementation can therefore safely refresh this shared graph.
  if (!prefill_layer_sequence_graph_matches(session, options, layer_count)) {
    capture_prefill_layer_sequence_graph(session, options, layer_count);
  }
  if (!session.prefill_graph_manager_used && session.prefill_layer_sequence_graph_exec == nullptr) {
    throw std::runtime_error("CUDA session decode layer graph is not initialized");
  }

  const auto visible_context_length = token_index + 1;
  update_prefill_visible_context_lengths(session, options.layer_start, layer_count,
                                         visible_context_length);
  if (session.prefill_graph_manager_used) {
    session.graph_manager->launch(session.prefill_graph_key, *session.execution_stream);
  } else {
    check_cuda(cudaGraphLaunch(
                   static_cast<cudaGraphExec_t>(session.prefill_layer_sequence_graph_exec.get()),
                   cudaStreamPerThread),
               "cudaGraphLaunch CUDA session decode layer sequence");
  }

  StandardSequenceRun run;
  run.layers.reserve(to_size(layer_count, "CUDA session decode layer graph layer count"));
  const auto layer_end_exclusive = checked_add_u64(options.layer_start, layer_count,
                                                   "CUDA session decode layer graph layer end");
  for (std::uint64_t layer_index = options.layer_start; layer_index < layer_end_exclusive;
       ++layer_index) {
    if (is_model_hybrid_layer(session.model, layer_index)) {
      const auto state_it = session.qwen35_hybrid_layers.find(layer_index);
      if (state_it == session.qwen35_hybrid_layers.end() || !state_it->second.initialized ||
          state_it->second.ffn_executor == nullptr) {
        throw std::runtime_error("CUDA session decode layer graph hybrid state is not initialized");
      }
      run.layers.push_back(summarize_qwen35_hybrid_layer_step(
          state_it->second, nullptr, Qwen35HybridLayerKernelTiming{}, token_index,
          session.kv_cache.plan.context_length, visible_context_length));
      continue;
    }

    const auto attention_it = session.standard_int8_attention_layers.find(layer_index);
    const auto ffn_it = session.standard_int8_ffn_layers.find(layer_index);
    if (attention_it == session.standard_int8_attention_layers.end() ||
        ffn_it == session.standard_int8_ffn_layers.end() || !attention_it->second.initialized ||
        attention_it->second.qkv_executor == nullptr || attention_it->second.output_executor == nullptr ||
        ffn_it->second.ffn_executor == nullptr || ffn_it->second.norm_weight == nullptr ||
        ffn_it->second.output_buffer == nullptr) {
      throw std::runtime_error("CUDA session decode layer graph standard state is not initialized");
    }
    run.layers.push_back(summarize_standard_int8_attention_fast_layer_step(
        attention_it->second, *ffn_it->second.ffn_executor, layer_index, token_index,
        session.kv_cache.plan.context_length, visible_context_length, false, false));
  }

  auto* final_hidden_output = (layer_count & 1U) != 0U ? session.decode_residual_a_buffer.get()
                                                       : session.decode_residual_b_buffer.get();
  if (final_hidden_output == nullptr || session.prefill_graph_output != final_hidden_output->data()) {
    throw std::runtime_error("CUDA session decode layer graph output does not match workspace");
  }
  run.final_hidden_output = final_hidden_output;
  run.hidden = std::move(hidden);
  return run;
}

StandardSequenceRun run_standard_layer_sequence(PreparedCudaSession& session,
                                                const CudaSessionGreedyDecodeOptions& options,
                                                std::uint64_t layer_count,
                                                std::uint64_t token_index, std::int64_t token_id,
                                                FastDecodeTimingEvents* fast_decode_timing) {
  if (token_id < 0) {
    throw std::runtime_error("CUDA session greedy decode token id must be non-negative");
  }
  if (token_index >= session.kv_cache.plan.context_length) {
    throw std::runtime_error("CUDA session greedy decode token index is outside KV context");
  }

  CudaEmbeddingHiddenOptions hidden_options;
  hidden_options.embedding_tensor_name = options.embedding_tensor_name;
  hidden_options.token_id = static_cast<std::uint64_t>(token_id);
  auto hidden = session.options.cache_only_int8_embedding
                    ? compute_cuda_embedding_hidden_int8(session.model, hidden_options,
                                                         *session.layer_block_runner,
                                                         &session.decode_embedding_buffer)
                    : compute_cuda_embedding_hidden(session.model, hidden_options);

  if (hidden.hidden.output == nullptr) {
    throw std::runtime_error("CUDA session greedy decode embedding output is missing");
  }
  prepare_decode_hidden_workspace(session, *hidden.hidden.output, hidden.hidden_size);
  if (session.options.cache_only_int8_embedding) {
    session.decode_embedding_buffer = std::move(hidden.hidden.output);
  }
  auto& attention_residual = *session.decode_attention_residual_buffer;
  auto& residual_a = *session.decode_residual_a_buffer;
  auto& residual_b = *session.decode_residual_b_buffer;
  const cubulate::cuda::DeviceBuffer* current = session.decode_hidden_input_buffer.get();
  cubulate::cuda::DeviceBuffer* next = &residual_a;

  StandardSequenceRun run;
  run.layers.reserve(to_size(layer_count, "CUDA session greedy decode layer count"));
  const auto layer_end_exclusive =
      checked_add_u64(options.layer_start, layer_count, "CUDA session greedy decode layer end");
  for (std::uint64_t layer_index = options.layer_start; layer_index < layer_end_exclusive;
       ++layer_index) {
    const auto layer_start = std::chrono::steady_clock::now();
    const auto hybrid_layer = is_model_hybrid_layer(session.model, layer_index);
    if (fast_decode_timing != nullptr) {
      fast_decode_timing->begin_layer_segment(hybrid_layer);
    }
    if (hybrid_layer) {
      if (session.qwen35_hybrid_layers.find(layer_index) == session.qwen35_hybrid_layers.end()) {
        validate_qwen35_hybrid_layer_contract(session.model, layer_index);
      }
      run.layers.push_back(run_qwen35_hybrid_layer_attention_int8_ffn(
          session, options, layer_index, token_index, *current, attention_residual, *next));
      if (run.layers.back().hidden_size != hidden.hidden_size) {
        throw std::runtime_error(
            "CUDA session greedy decode qwen35 hybrid hidden size must match embedding");
      }
    } else {
      if (session.validated_standard_layers.find(layer_index) ==
          session.validated_standard_layers.end()) {
        validate_standard_layer_contract(session.model, layer_index);
        session.validated_standard_layers.insert(layer_index);
      }

      CudaLayerStandardBlockOptions block_options;
      block_options.layer_index = layer_index;
      block_options.token_index = token_index;
      block_options.attention_norm_tensor_name = options.attention_norm_tensor_name;
      block_options.ffn_norm_tensor_name = options.ffn_norm_tensor_name;
      block_options.epsilon = options.epsilon;
      block_options.score_scale = options.score_scale;
      auto block =
          compute_cuda_layer_standard_block(session.model, session.kv_cache, block_options,
                                            *current, *next, session.layer_block_runner.get());
      if (block.hidden_size != hidden.hidden_size) {
        throw std::runtime_error("CUDA session greedy decode hidden sizes must match");
      }
      run.layers.push_back(summarize_layer_step(block));
    }

    run.layers.back().layer_wall_elapsed_ms =
        elapsed_ms_since(layer_start, std::chrono::steady_clock::now());
    if (fast_decode_timing != nullptr) {
      fast_decode_timing->end_layer_segment();
    }

    current = next;
    next = (next == &residual_a) ? &residual_b : &residual_a;
  }

  if (current == &residual_a) {
    run.final_hidden_output = &residual_a;
  } else if (current == &residual_b) {
    run.final_hidden_output = &residual_b;
  } else {
    throw std::runtime_error("CUDA session greedy decode did not produce a residual output");
  }
  run.hidden = std::move(hidden);
  return run;
}

StandardSequenceRun run_standard_layer_sequence_attention_qkv_int8_ffn(
    const CudaSessionExecutionView& view, const CudaSessionGreedyDecodeOptions& options,
    std::uint64_t layer_count, std::uint64_t token_index, std::int64_t token_id,
    FastDecodeTimingEvents* fast_decode_timing) {
  view.validate();
  auto& session = view.shared();
  auto& request = view.request();
  if (token_id < 0) {
    throw std::runtime_error("CUDA session greedy decode INT8 FFN token id must be non-negative");
  }
  if (token_index >= request.kv_cache.plan.context_length) {
    throw std::runtime_error(
        "CUDA session greedy decode INT8 FFN token index is outside KV context");
  }

  CudaEmbeddingHiddenOptions hidden_options;
  hidden_options.embedding_tensor_name = options.embedding_tensor_name;
  hidden_options.token_id = static_cast<std::uint64_t>(token_id);
  auto hidden = session.options.cache_only_int8_embedding
                    ? compute_cuda_embedding_hidden_int8(session.model, hidden_options,
                                                         *session.layer_block_runner,
                                                         &request.decode_embedding_buffer)
                    : compute_cuda_embedding_hidden(session.model, hidden_options);

  if (hidden.hidden.output == nullptr) {
    throw std::runtime_error("CUDA session greedy decode INT8 FFN embedding output is missing");
  }
  prepare_decode_hidden_workspace(view, *hidden.hidden.output, hidden.hidden_size);
  if (session.options.cache_only_int8_embedding) {
    request.decode_embedding_buffer = std::move(hidden.hidden.output);
  }
  auto& attention_residual = *request.decode_attention_residual_buffer;
  auto& residual_a = *request.decode_residual_a_buffer;
  auto& residual_b = *request.decode_residual_b_buffer;
  const cubulate::cuda::DeviceBuffer* current = request.decode_hidden_input_buffer.get();
  cubulate::cuda::DeviceBuffer* next = &residual_a;

  StandardSequenceRun run;
  run.layers.reserve(to_size(layer_count, "CUDA session greedy decode INT8 FFN layer count"));
  const auto layer_end_exclusive = checked_add_u64(options.layer_start, layer_count,
                                                   "CUDA session greedy decode INT8 FFN layer end");
  for (std::uint64_t layer_index = options.layer_start; layer_index < layer_end_exclusive;
       ++layer_index) {
    const auto layer_start = std::chrono::steady_clock::now();
    const auto hybrid_layer = is_model_hybrid_layer(session.model, layer_index);
    if (fast_decode_timing != nullptr) {
      fast_decode_timing->begin_layer_segment(hybrid_layer);
    }
    if (hybrid_layer) {
      if (request.qwen35_hybrid_layers.find(layer_index) == request.qwen35_hybrid_layers.end()) {
        validate_qwen35_hybrid_layer_contract(session.model, layer_index);
      }
      run.layers.push_back(run_qwen35_hybrid_layer_attention_int8_ffn(
          view, options, layer_index, token_index, *current, attention_residual, *next));
      if (run.layers.back().hidden_size != hidden.hidden_size) {
        throw std::runtime_error(
            "CUDA session greedy decode qwen35 hybrid hidden size must match embedding");
      }
    } else {
      if (request.validated_standard_layers.find(layer_index) ==
          request.validated_standard_layers.end()) {
        validate_attention_qkv_int8_ffn_layer_contract(session.model, layer_index);
        request.validated_standard_layers.insert(layer_index);
      }

      auto attention_state = request.standard_int8_attention_layers.find(layer_index);
      const auto run_fast_attention =
          !cubulate::cuda::kernel_timing_enabled() &&
          attention_state != request.standard_int8_attention_layers.end() &&
          attention_state->second.initialized && attention_state->second.qkv_executor != nullptr &&
          attention_state->second.output_executor != nullptr;
      if (run_fast_attention) {
        run.layers.push_back(run_standard_int8_attention_ffn_fast(
            view, options, layer_index, token_index, *current, attention_residual, *next,
            attention_state->second));
        if (run.layers.back().hidden_size != hidden.hidden_size) {
          throw std::runtime_error(
              "CUDA session greedy decode INT8 FFN fast attention hidden size must match "
              "embedding");
        }
      } else {
        CudaLayerAttentionBlockOptions attention_options;
        attention_options.layer_index = layer_index;
        attention_options.token_index = token_index;
        attention_options.norm_tensor_name = options.attention_norm_tensor_name;
        attention_options.epsilon = options.epsilon;
        attention_options.score_scale = options.score_scale;
        auto attention_block = compute_cuda_session_attention_block_int8_qkv(
            view, attention_options, *current, attention_residual);
        if (attention_block.hidden_size != hidden.hidden_size) {
          throw std::runtime_error(
              "CUDA session greedy decode INT8 FFN attention hidden size must match embedding");
        }

        if (!cubulate::cuda::kernel_timing_enabled()) {
          (void)initialize_standard_int8_attention_layer_state(view, attention_block);
        }

        CudaSessionInt8FfnBlockOptions int8_ffn_options;
        int8_ffn_options.layer_index = layer_index;
        const auto ffn_plan =
            build_layer_execution_plan(session.model.weight_bindings, layer_index);
        int8_ffn_options.norm_tensor_name =
            resolve_layer_ffn_norm_tensor_name(ffn_plan, options.ffn_norm_tensor_name);
        int8_ffn_options.epsilon = options.epsilon;
        if (!cubulate::cuda::kernel_timing_enabled()) {
          auto& ffn_state = resolve_standard_int8_ffn_layer_state(
              view, layer_index, attention_block.hidden_size, int8_ffn_options.norm_tensor_name,
              options.epsilon);
          if (ffn_state.output_buffer == nullptr) {
            throw std::runtime_error(
                "CUDA session greedy decode INT8 FFN output workspace is not initialized");
          }
          ffn_state.ffn_executor->run_fused_rmsnorm_quantized_fast(
              attention_residual, *ffn_state.norm_weight, options.epsilon,
              *ffn_state.output_buffer, options.fuse_int8_ffn_gate_up_silu);
          (void)cubulate::cuda::add_f32_device_into(attention_residual, *ffn_state.output_buffer, *next,
                                                attention_block.hidden_size);
          if (ffn_state.ffn_executor->hidden_size() != attention_block.hidden_size ||
              attention_block.hidden_size != hidden.hidden_size) {
            throw std::runtime_error(
                "CUDA session greedy decode INT8 FFN hidden sizes must match across attention and "
                "FFN");
          }
          run.layers.push_back(
              summarize_layer_step(attention_block, nullptr, ffn_state.ffn_executor));
        } else {
          auto int8_ffn_block = compute_cuda_session_int8_ffn_block(
              view, int8_ffn_options, attention_residual, *next);
          if (int8_ffn_block.hidden_size != attention_block.hidden_size ||
              int8_ffn_block.hidden_size != hidden.hidden_size) {
            throw std::runtime_error(
                "CUDA session greedy decode INT8 FFN hidden sizes must match across attention and "
                "FFN");
          }
          run.layers.push_back(summarize_layer_step(attention_block, &int8_ffn_block, nullptr));
        }
      }
    }

    run.layers.back().layer_wall_elapsed_ms =
        elapsed_ms_since(layer_start, std::chrono::steady_clock::now());
    if (fast_decode_timing != nullptr) {
      fast_decode_timing->end_layer_segment();
    }

    current = next;
    next = (next == &residual_a) ? &residual_b : &residual_a;
  }

  if (current == &residual_a) {
    run.final_hidden_output = &residual_a;
  } else if (current == &residual_b) {
    run.final_hidden_output = &residual_b;
  } else {
    throw std::runtime_error(
        "CUDA session greedy decode INT8 FFN did not produce a residual output");
  }
  run.hidden = std::move(hidden);
  return run;
}

StandardSequenceRun run_standard_layer_sequence_attention_qkv_int8_ffn(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options,
    std::uint64_t layer_count, std::uint64_t token_index, std::int64_t token_id,
    FastDecodeTimingEvents* fast_decode_timing) {
  return run_standard_layer_sequence_attention_qkv_int8_ffn(
      make_cuda_session_execution_view(session, session.request_context()), options, layer_count,
      token_index, token_id, fast_decode_timing);
}

std::size_t argmax_logits(const std::vector<float>& logits) {
  if (logits.empty()) {
    throw std::runtime_error("CUDA session greedy decode produced no logits");
  }
  std::size_t top_index = 0;
  float top_value = logits.front();
  for (std::size_t i = 1; i < logits.size(); ++i) {
    if (logits[i] > top_value) {
      top_value = logits[i];
      top_index = i;
    }
  }
  return top_index;
}

bool contains_token_id(const std::vector<std::int64_t>& token_ids, std::int64_t token_id) {
  return std::find(token_ids.begin(), token_ids.end(), token_id) != token_ids.end();
}

struct SampledTokenSelection {
  std::size_t token_index{};
  float token_logit{};
  bool sampled{};
};

SampledTokenSelection select_next_token(const std::vector<float>& logits,
                                        const CudaSessionGreedyDecodeOptions& options,
                                        std::mt19937_64* rng) {
  const auto top_index = argmax_logits(logits);
  SampledTokenSelection selection;
  selection.token_index = top_index;
  selection.token_logit = logits[top_index];
  selection.sampled = false;

  if (!options.sampling_enabled) {
    return selection;
  }
  if (rng == nullptr) {
    throw std::runtime_error("CUDA session greedy decode sampling requires RNG state");
  }
  if (options.top_p <= 0.0F || options.top_p > 1.0F) {
    throw std::runtime_error("CUDA session greedy decode top_p must be in (0, 1]");
  }
  if (logits.empty()) {
    throw std::runtime_error("CUDA session greedy decode sampling requires logits");
  }
  const float effective_temperature = options.temperature > 0.0F ? options.temperature : 1.0F;

  const float max_logit = logits[top_index];
  std::vector<std::size_t> ordered_indices(logits.size());
  std::iota(ordered_indices.begin(), ordered_indices.end(), std::size_t{0});
  std::stable_sort(ordered_indices.begin(), ordered_indices.end(),
                   [&](const std::size_t left, const std::size_t right) {
                     return logits[left] > logits[right];
                   });

  std::vector<double> weights;
  weights.reserve(logits.size());
  double total_weight = 0.0;
  for (const auto index : ordered_indices) {
    const double scaled = static_cast<double>((logits[index] - max_logit) / effective_temperature);
    const double weight = std::exp(scaled);
    weights.push_back(weight);
    total_weight += weight;
  }
  if (!(total_weight > 0.0)) {
    return selection;
  }

  std::size_t cutoff = weights.size();
  if (options.top_p < 1.0F) {
    double cumulative = 0.0;
    cutoff = 0;
    for (; cutoff < weights.size(); ++cutoff) {
      cumulative += weights[cutoff] / total_weight;
      if (cumulative >= static_cast<double>(options.top_p)) {
        ++cutoff;
        break;
      }
    }
    if (cutoff == 0) {
      cutoff = 1;
    } else if (cutoff > weights.size()) {
      cutoff = weights.size();
    }
  }

  double truncated_total = 0.0;
  for (std::size_t i = 0; i < cutoff; ++i) {
    truncated_total += weights[i];
  }
  if (!(truncated_total > 0.0)) {
    return selection;
  }

  std::uniform_real_distribution<double> distribution(0.0, truncated_total);
  const double draw = distribution(*rng);
  double cumulative = 0.0;
  std::size_t selected_ordered_index = 0;
  for (; selected_ordered_index < cutoff; ++selected_ordered_index) {
    cumulative += weights[selected_ordered_index];
    if (draw <= cumulative) {
      break;
    }
  }
  if (selected_ordered_index >= cutoff) {
    selected_ordered_index = cutoff - 1;
  }

  selection.token_index = ordered_indices[selected_ordered_index];
  selection.token_logit = logits[selection.token_index];
  selection.sampled = true;
  return selection;
}

bool matches_token_suffix(const std::vector<std::int64_t>& generated_token_ids,
                          const std::vector<std::int64_t>& stop_token_sequence) {
  if (stop_token_sequence.empty() || stop_token_sequence.size() > generated_token_ids.size()) {
    return false;
  }
  return std::equal(stop_token_sequence.rbegin(), stop_token_sequence.rend(),
                    generated_token_ids.rbegin());
}

const std::vector<std::int64_t>* find_matching_stop_token_sequence(
    const std::vector<std::vector<std::int64_t>>& stop_token_sequences,
    const std::vector<std::int64_t>& generated_token_ids) {
  for (const auto& stop_token_sequence : stop_token_sequences) {
    if (matches_token_suffix(generated_token_ids, stop_token_sequence)) {
      return &stop_token_sequence;
    }
  }
  return nullptr;
}

}  // namespace

void prewarm_cuda_session_qwen35_hybrid_layers(PreparedCudaSession& session) {
  if (!session.stats.int8_ffn_prewarm_enabled || session.stats.int8_ffn_prewarm_layer_count == 0) {
    return;
  }

  const auto layer_start = session.stats.int8_ffn_prewarm_layer_start;
  const auto layer_end = layer_start + session.stats.int8_ffn_prewarm_layer_count;
  const auto prewarm_start = std::chrono::steady_clock::now();
  for (std::uint64_t layer_index = layer_start; layer_index < layer_end; ++layer_index) {
    if (!is_model_hybrid_layer(session.model, layer_index)) {
      continue;
    }

    const bool already_initialized =
        session.qwen35_hybrid_layers.find(layer_index) != session.qwen35_hybrid_layers.end();
    if (!already_initialized) {
      validate_qwen35_hybrid_layer_contract(session.model, layer_index);
    }
    const auto& state = resolve_qwen35_hybrid_layer_state(session, layer_index);
    if (already_initialized) {
      continue;
    }

    ++session.stats.int8_hybrid_prewarm_layer_count;
    session.stats.int8_hybrid_prewarm_weight_count += 5;
    session.stats.int8_hybrid_prewarm_weight_bytes +=
        state.qkv.weight_value_bytes + state.qkv.row_scale_bytes +
        state.attn_gate.weight_value_bytes + state.attn_gate.row_scale_bytes +
        state.ssm_alpha.weight_value_bytes + state.ssm_alpha.row_scale_bytes +
        state.ssm_beta.weight_value_bytes + state.ssm_beta.row_scale_bytes +
        state.ssm_out.weight_value_bytes + state.ssm_out.row_scale_bytes;
  }
  const auto prewarm_end = std::chrono::steady_clock::now();
  session.stats.int8_hybrid_prewarm_wall_ms = elapsed_ms_since(prewarm_start, prewarm_end);
}

namespace {

CudaSessionContinuationStepResult compute_cuda_session_continuation_step_legacy(
    const CudaSessionExecutionView& view, const CudaSessionGreedyDecodeOptions& options,
    const std::uint64_t token_index, const std::int64_t token_id) {
  view.validate();
  auto& session = view.shared();
  auto& request = view.request();
  const auto step_start = std::chrono::steady_clock::now();
  if (token_id < 0) {
    throw std::runtime_error("CUDA session continuation token id must be non-negative");
  }
  if (token_index >= request.kv_cache.plan.context_length) {
    throw std::runtime_error("CUDA session continuation token index is outside KV context");
  }
  if (options.epsilon <= 0.0F) {
    throw std::runtime_error("CUDA session continuation epsilon must be greater than zero");
  }
  if (options.embedding_tensor_name.empty() || options.output_tensor_name.empty() ||
      session.layer_block_runner == nullptr) {
    throw std::runtime_error(
        "CUDA session continuation requires prepared embedding, output, and runner");
  }
  if (options.sampling_enabled || options.use_mtp) {
    throw std::runtime_error(
        "CUDA session continuation currently supports greedy target decode only");
  }
  if (request.kv_cache.plan.bytes_per_element != 1 &&
      request.kv_cache.plan.bytes_per_element != 2 &&
      request.kv_cache.plan.bytes_per_element != 4) {
    throw std::runtime_error("CUDA session continuation KV element width is unsupported");
  }
  const auto& output_tensor = find_output_tensor_info_or_throw(
      session.model_info, options.output_tensor_name, "CUDA session continuation output");
  if (output_tensor.dimensions.size() != 2 || output_tensor.dimensions[0] == 0 ||
      output_tensor.dimensions[1] == 0) {
    throw std::runtime_error("CUDA session continuation output tensor must be non-empty rank-2");
  }
  ScopedCudaDevice device(session.model.options.device_index);

  const auto layer_count = resolve_layer_count(session.model, options);
  const auto layer_end_exclusive = checked_add_u64(
      options.layer_start, layer_count, "CUDA session continuation layer range");
  if (layer_end_exclusive > session.model.plan.block_count) {
    throw std::runtime_error("CUDA session continuation layer range exceeds model block_count");
  }

  // This is deliberately the scalar sequence runner, not the prompt API. It
  // consumes the already resident KV/recurrent state at token_index and does
  // exactly one new-token write.
  auto sequence = run_standard_layer_sequence_attention_qkv_int8_ffn(
      view, options, layer_count, token_index, token_id, nullptr);
  if (sequence.final_hidden_output == nullptr || sequence.hidden.hidden_size == 0) {
    throw std::runtime_error("CUDA session continuation produced no final hidden state");
  }

  CudaHiddenLogitsOptions logits_options;
  logits_options.output_tensor_name = options.output_tensor_name;
  logits_options.logits_limit = std::numeric_limits<std::size_t>::max();
  logits_options.fuse_input_rmsnorm_int8 = options.fuse_logits_input_rmsnorm_int8;
  logits_options.borrow_executor_output = options.reuse_logits_output_buffer;
  const auto logits = compute_cuda_hidden_logits_int8_output(
      session.model, logits_options, *sequence.final_hidden_output,
      session.layer_block_runner.get());
  const auto* logits_output = logits.borrowed_logits_output != nullptr
                                  ? logits.borrowed_logits_output
                                  : logits.logits.output.get();
  if (logits_output == nullptr || logits.logits.output_count == 0) {
    throw std::runtime_error("CUDA session continuation produced no logits");
  }
  if (request.greedy_argmax_workspace == nullptr ||
      request.greedy_argmax_workspace->size_bytes() <
          cubulate::cuda::argmax_f32_workspace_bytes(logits.logits.output_count)) {
    request.greedy_argmax_workspace = std::make_unique<cubulate::cuda::DeviceBuffer>(
        cubulate::cuda::argmax_f32_workspace_bytes(logits.logits.output_count),
        logits_output->device_index());
  }
  (void)cubulate::cuda::argmax_f32_device_into(
      *logits_output, *request.greedy_argmax_workspace, logits.logits.output_count);
  cubulate::cuda::CudaArgmaxF32Value argmax_value;
  request.greedy_argmax_workspace->copy_to_host(&argmax_value, sizeof(argmax_value));
  if (argmax_value.index >= logits.logits.output_count) {
    throw std::runtime_error("CUDA session continuation argmax is outside logits range");
  }
  if (argmax_value.index > static_cast<std::uint64_t>(
                               std::numeric_limits<std::int64_t>::max())) {
    throw std::runtime_error("CUDA session continuation argmax exceeds token id range");
  }
  check_cuda(cudaStreamSynchronize(cudaStreamPerThread),
             "cudaStreamSynchronize CUDA session continuation");

  CudaSessionContinuationStepResult result;
  result.token_index = token_index;
  result.input_token_id = token_id;
  result.next_token_id = static_cast<std::int64_t>(argmax_value.index);
  result.hidden_size = sequence.hidden.hidden_size;
  result.vocab_size = logits.vocab_size;
  result.wall_elapsed_ms = elapsed_ms_since(step_start, std::chrono::steady_clock::now());
  return result;
}

}  // namespace

CudaSessionContinuationStepResult compute_cuda_session_continuation_step(
    const CudaSessionExecutionView& view, const CudaSessionGreedyDecodeOptions& options,
    const std::uint64_t token_index, const std::int64_t token_id) {
  view.validate();
  return compute_cuda_session_continuation_step_legacy(view, options, token_index, token_id);
}

CudaSessionContinuationStepResult compute_cuda_session_continuation_step(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options,
    const std::uint64_t token_index, const std::int64_t token_id) {
  return compute_cuda_session_continuation_step(
      make_cuda_session_execution_view(session, session.request_context()), options, token_index,
      token_id);
}

void prefill_cuda_session_request(
    const CudaSessionExecutionView& view, const CudaSessionGreedyDecodeOptions& options,
    const std::vector<std::int64_t>& prompt_token_ids) {
  view.validate();
  if (prompt_token_ids.empty()) {
    throw std::invalid_argument("CUDA request prefill requires at least one prompt token");
  }
  if (options.epsilon <= 0.0F) {
    throw std::invalid_argument("CUDA request prefill epsilon must be greater than zero");
  }
  auto& session = view.shared();
  auto& request = view.request();
  if (request.kv_cache.plan.context_length < prompt_token_ids.size()) {
    throw std::runtime_error("CUDA request prefill prompt exceeds KV context length");
  }
  if (request.kv_cache.plan.bytes_per_element != sizeof(float) &&
      request.kv_cache.plan.bytes_per_element != sizeof(std::uint16_t) &&
      request.kv_cache.plan.bytes_per_element != sizeof(std::int8_t)) {
    throw std::runtime_error("CUDA request prefill KV element width is unsupported");
  }
  const auto layer_count = resolve_layer_count(session.model, options);
  const auto layer_end = checked_add_u64(options.layer_start, layer_count,
                                         "CUDA request prefill layer range");
  if (layer_end > session.model.plan.block_count) {
    throw std::runtime_error("CUDA request prefill layer range exceeds model block count");
  }
  for (std::size_t token_index = 0; token_index < prompt_token_ids.size(); ++token_index) {
    (void)run_standard_layer_sequence_attention_qkv_int8_ffn(
        view, options, layer_count, static_cast<std::uint64_t>(token_index),
        prompt_token_ids[token_index], nullptr);
  }
  if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) {
    throw std::runtime_error("cudaStreamSynchronize CUDA request prefill");
  }
}

ContinuationBatchExecutor make_cuda_session_continuation_executor_impl(
    PreparedCudaSession& session, CudaSessionGreedyDecodeOptions options,
    CudaSessionRequestState* request_state, ExecutionContinuationRollbackFn native_rollback) {
  if (!native_rollback) {
    throw std::invalid_argument(
        "CUDA session continuation requires a native recurrent/KV rollback callback");
  }
  if (session.shared_binding.has_value()) {
    session.shared_binding->validate();
    if (session.execution_route == nullptr ||
        session.shared_binding->execution_route_hash != session.execution_route->stable_hash() ||
        session.shared_binding->device_index != session.model.options.device_index ||
        session.shared_binding->model_path != session.model.options.model_path) {
      throw std::invalid_argument(
          "CUDA session continuation shared binding does not match prepared session");
    }
  }
  return ContinuationBatchExecutor(
      [&session, options, request_state](const ExecutionBatchDispatch& dispatch,
                                         const std::size_t index,
                                         const ExecutionContinuationState& current) {
        validate_single_token_continuation_dispatch(
            dispatch, index, current, "cuda", session.model.options.device_index);
        if (request_state != nullptr) {
          request_state->validate();
          const auto bound = request_state->snapshot();
          if (bound.request_id != current.request_id ||
              bound.sequence_id != current.sequence_id ||
              bound.next_token_position != current.next_token_position ||
              bound.kv_visible_length != current.kv_visible_length ||
              bound.graph_identity != current.graph_identity ||
              bound.workspace_identity != current.workspace_identity ||
              bound.recurrent_state_identity != current.recurrent_state_identity ||
              bound.recurrent_state_epoch != current.recurrent_state_epoch) {
            throw std::invalid_argument(
                "CUDA session continuation request state is stale or belongs to another sequence");
          }
        }
        const auto& sequence = dispatch.batch.sequences.front();
        const auto& ownership = dispatch.kv_ownership.front();
        const auto& kv_format = dispatch.batch.kv_cache_format;
        const auto expected_dtype = session.kv_cache.plan.bytes_per_element == 1
                                        ? "int8"
                                        : session.kv_cache.plan.bytes_per_element == 2 ? "f16"
                                                                                       : "f32";
        if (kv_format.layout != "contiguous_token_major" ||
            kv_format.key_dtype != expected_dtype ||
            kv_format.value_dtype != expected_dtype ||
            (session.kv_cache.plan.bytes_per_element == 1 &&
             (kv_format.key_scale_group_size !=
                  session.kv_cache.plan.int8_key_scale_group_size ||
              kv_format.value_scale_group_size != 0))) {
          throw std::invalid_argument(
              "CUDA session continuation KV format does not match contiguous session storage");
        }
        for (const auto& layer : session.kv_cache.plan.layers) {
          if (layer.kv_head_count != 0 &&
              (layer.kv_head_count != kv_format.kv_head_count ||
               layer.head_dim != kv_format.head_dim)) {
            throw std::invalid_argument(
                "CUDA session continuation KV layer geometry does not match dispatch");
          }
        }
        if (ownership.write_token_count != 1) {
          throw std::invalid_argument("CUDA session continuation requires one KV write");
        }
        if (current.recurrent_state_identity == 0 && current.recurrent_state_epoch == 0) {
          throw std::invalid_argument("CUDA session continuation recurrent state is not bound");
        }

        const auto step = compute_cuda_session_continuation_step(
            session, options, current.next_token_position, sequence.token_ids.front());
        ExecutionContinuationStep result;
        result.result.request_id = sequence.request_id;
        result.result.sequence_id = sequence.sequence_id;
        result.result.status = ExecutionSequenceStatus::kCommitted;
        result.result.read_token_count = ownership.read_token_count;
        result.result.write_token_count = ownership.write_token_count;
        result.result.committed_token_count = ownership.write_token_count;
        result.result.generated_token_ids = {step.next_token_id};
        result.next_state = current;
        result.next_state.next_token_position += ownership.write_token_count;
        result.next_state.kv_visible_length += ownership.write_token_count;
        result.next_state.rollback_token_position = current.next_token_position;
        result.next_state.rollback_kv_visible_length = current.kv_visible_length;
        if (result.next_state.recurrent_state_epoch ==
            std::numeric_limits<std::uint64_t>::max()) {
          throw std::overflow_error("CUDA session continuation recurrent epoch overflow");
        }
        ++result.next_state.recurrent_state_epoch;
        return result;
      },
      std::move(native_rollback),
      request_state == nullptr
          ? ExecutionContinuationCommitFn{}
          : [request_state](const ExecutionContinuationState& next_state) {
              request_state->commit(next_state);
            });
}

ContinuationBatchExecutor make_cuda_session_continuation_executor(
    PreparedCudaSession& session, CudaSessionGreedyDecodeOptions options,
    ExecutionContinuationRollbackFn native_rollback) {
  return make_cuda_session_continuation_executor_impl(
      session, std::move(options), nullptr, std::move(native_rollback));
}

ContinuationBatchExecutor make_cuda_session_continuation_executor(
    PreparedCudaSession& session, CudaSessionGreedyDecodeOptions options,
    CudaSessionRequestState& request_state, ExecutionContinuationRollbackFn native_rollback) {
  request_state.validate();
  return make_cuda_session_continuation_executor_impl(
      session, std::move(options), &request_state, std::move(native_rollback));
}

CudaSessionGreedyDecodeResult compute_cuda_session_greedy_decode_impl(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options,
    const std::vector<std::int64_t>& prompt_token_ids, SequenceRunner run_sequence) {
  const bool hybrid_kernel_timing_active =
      cuda_kernel_timing_includes_hybrid_layer_timing(options.cuda_kernel_timing);
  const bool fast_decode_timing_active =
      cuda_kernel_timing_includes_fast_decode_timing(options.cuda_kernel_timing);
  const bool kernel_timing_active = cuda_kernel_timing_mode_active(options.cuda_kernel_timing);
  cubulate::cuda::ScopedKernelTiming timing_scope(hybrid_kernel_timing_active);
  if (prompt_token_ids.empty()) {
    throw std::runtime_error(
        "CUDA session greedy decode requires at least one encoded prompt token");
  }
  if (options.max_new_tokens == 0) {
    throw std::runtime_error("CUDA session greedy decode max_new_tokens must be greater than zero");
  }
  if (options.embedding_tensor_name.empty()) {
    throw std::runtime_error(
        "CUDA session greedy decode requires a non-empty embedding tensor name");
  }
  if (options.output_tensor_name.empty()) {
    throw std::runtime_error("CUDA session greedy decode requires a non-empty output tensor name");
  }
  if (options.epsilon <= 0.0F) {
    throw std::runtime_error("CUDA session greedy decode epsilon must be greater than zero");
  }
  if (options.sampling_enabled) {
    if (options.top_p <= 0.0F || options.top_p > 1.0F) {
      throw std::runtime_error(
          "CUDA session greedy decode sampling top_p must be in the range (0, 1]");
    }
  }
  if (session.kv_cache.plan.bytes_per_element != sizeof(float) &&
      session.kv_cache.plan.bytes_per_element != 2 &&
      session.kv_cache.plan.bytes_per_element != sizeof(std::int8_t)) {
    throw std::runtime_error(
        "CUDA session greedy decode currently supports only KV cache bytes_per_element=1, 2, or 4");
  }

  const auto selected_prompt_token_index =
      options.prompt_token_index == kCudaSessionDecodeLastPromptToken ? prompt_token_ids.size() - 1
                                                                      : options.prompt_token_index;
  if (selected_prompt_token_index >= prompt_token_ids.size()) {
    throw std::runtime_error("CUDA session greedy decode prompt_token_index is out of range");
  }

  const auto max_new_tokens_u64 = static_cast<std::uint64_t>(options.max_new_tokens);
  if (max_new_tokens_u64 != options.max_new_tokens) {
    throw std::runtime_error("CUDA session greedy decode max_new_tokens is too large");
  }
  const auto final_token_index =
      checked_add_u64(static_cast<std::uint64_t>(selected_prompt_token_index),
                      max_new_tokens_u64 - 1, "CUDA session greedy decode token range");
  if (final_token_index >= session.kv_cache.plan.context_length) {
    throw std::runtime_error("CUDA session greedy decode token range exceeds KV context length");
  }

  const auto layer_count = resolve_layer_count(session.model, options);
  const auto layer_end_exclusive =
      checked_add_u64(options.layer_start, layer_count, "CUDA session greedy decode layer range");
  if (layer_end_exclusive > session.model.plan.block_count) {
    throw std::runtime_error("CUDA session greedy decode layer range exceeds model block_count");
  }

  const bool fast_decode_layer_timing_active =
      cuda_kernel_timing_includes_fast_decode_layer_timing(options.cuda_kernel_timing);
  FastDecodeTimingEvents fast_decode_timing(session.model.options.device_index,
                                             fast_decode_timing_active,
                                             fast_decode_layer_timing_active,
                                             to_size(layer_count, "CUDA session fast decode layer count"));

  const auto& output_tensor = find_output_tensor_info_or_throw(
      session.model_info, options.output_tensor_name, "CUDA session greedy decode output");
  if (output_tensor.dimensions.size() != 2 || output_tensor.dimensions[1] == 0) {
    throw std::runtime_error("CUDA session greedy decode output tensor must be rank-2");
  }
  const auto full_logits_limit =
      to_size(output_tensor.dimensions[1], "CUDA session greedy decode vocab rows");
  for (const auto stop_token_id : options.stop_token_ids) {
    if (stop_token_id < 0) {
      throw std::runtime_error("CUDA session greedy decode stop token id must be non-negative");
    }
    if (static_cast<std::uint64_t>(stop_token_id) >= output_tensor.dimensions[1]) {
      throw std::runtime_error(
          "CUDA session greedy decode stop token id is outside output vocabulary range");
    }
  }
  for (const auto& stop_token_sequence : options.stop_token_sequences) {
    if (stop_token_sequence.empty()) {
      throw std::runtime_error(
          "CUDA session greedy decode stop token sequence must contain at least one token");
    }
    for (const auto stop_token_id : stop_token_sequence) {
      if (stop_token_id < 0) {
        throw std::runtime_error(
            "CUDA session greedy decode stop token sequence id must be non-negative");
      }
      if (static_cast<std::uint64_t>(stop_token_id) >= output_tensor.dimensions[1]) {
        throw std::runtime_error(
            "CUDA session greedy decode stop token sequence id is outside output vocabulary range");
      }
    }
  }

  // Prepare lazy executors and optional W8 packing outside the prompt-replay
  // clock. The state is reset below, so this warm-up cannot affect output.
  const bool layer_sequence_graph_supported =
      (options.cuda_kernel_timing == CudaKernelTimingMode::kOff ||
       options.cuda_kernel_timing == CudaKernelTimingMode::kFastDecodeV1) &&
      session.kv_cache.plan.bytes_per_element == sizeof(std::uint16_t);
  const bool prefill_graph_eligible = options.fuse_prefill_layer_sequence_graph &&
                                      layer_sequence_graph_supported &&
                                      selected_prompt_token_index > 0;
  const bool decode_graph_can_initialize_during_prefill =
      options.fuse_decode_layer_sequence_graph && layer_sequence_graph_supported &&
      selected_prompt_token_index > 0;
  const bool batch_prefill_eligible = batch_prefill_supported(
      session, options, layer_count, static_cast<std::uint64_t>(selected_prompt_token_index));
  bool batch_prefill_prepared = false;
  if (batch_prefill_eligible && !options.cancellation_requested) {
    (void)run_sequence(session, options, layer_count, 0, prompt_token_ids[0], nullptr);
    for (auto& [layer_index, state] : session.standard_int8_ffn_layers) {
      (void)layer_index;
      ensure_standard_prefill_gate_up_pack(state, session.model.options.device_index);
    }
    if (options.use_qwen35_prefill_projection_pack || options.use_qwen35_prefill_ffn_gate_up_pack) {
      for (auto& [layer_index, state] : session.qwen35_hybrid_layers) {
        (void)layer_index;
        if (options.use_qwen35_prefill_projection_pack) {
          ensure_qwen35_prefill_projection_pack(state, session.model.options.device_index);
        }
        if (options.use_qwen35_prefill_ffn_gate_up_pack) {
          ensure_qwen35_prefill_ffn_gate_up_pack(state, session.model.options.device_index);
        }
      }
      check_cuda(cudaStreamSynchronize(cudaStreamPerThread),
                 "cudaStreamSynchronize CUDA Qwen3.5 prefill pack warm-up");
    }
    reset_batch_prefill_state(session);
    batch_prefill_prepared = true;

    // Capture the fixed-shape batch graph before request timing starts. Graph
    // warmup and instantiation are preparation work; charging them to
    // prefill_wall_ms makes a one-shot benchmark report a setup cost instead
    // of the steady-state replay that a serving session actually uses.
    const auto graph_chunk_size = resolve_prefill_chunk_size(
        options, static_cast<std::uint64_t>(selected_prompt_token_index));
    if (options.fuse_batch_prefill_layer_sequence_graph &&
        (options.use_mtp ||
         static_cast<std::uint64_t>(selected_prompt_token_index) <= graph_chunk_size) &&
        !options.profile_batch_prefill_phases && !options.cancellation_requested) {
      const auto graph_prepare_start = std::chrono::steady_clock::now();
      const auto& embedding = find_tensor_info_or_throw(
          session.model_info, options.embedding_tensor_name,
          "CUDA batch prefill graph embedding");
      if (embedding.dimensions.size() != 2 || embedding.dimensions[0] == 0) {
        throw std::runtime_error("CUDA batch prefill graph embedding dimensions are invalid");
      }
      const auto graph_batch = static_cast<std::uint64_t>(selected_prompt_token_index);
      ensure_session_prefill_workspace(session, graph_batch, embedding.dimensions[0]);
      std::vector<std::int64_t> graph_prompt(
          prompt_token_ids.begin(), prompt_token_ids.begin() + selected_prompt_token_index);
      build_batch_embeddings(session, options, graph_prompt, graph_batch, embedding.dimensions[0]);
      capture_batch_prefill_layer_sequence_graph(session, options, graph_batch, layer_count);
      reset_batch_prefill_state(session);
      check_cuda(cudaStreamSynchronize(cudaStreamPerThread),
                 "cudaStreamSynchronize CUDA batch prefill graph preparation");
      session.batch_prefill_graph_prepare_wall_ms =
          elapsed_ms_since(graph_prepare_start, std::chrono::steady_clock::now());
    } else if (options.fuse_batch_prefill_layer_sequence_graph &&
               static_cast<std::uint64_t>(selected_prompt_token_index) > graph_chunk_size) {
      session.batch_prefill_layer_sequence_graph_failure_reason =
          "prompt_exceeds_prefill_chunk_size_streamed_fallback";
    }
  }

  // Keep request timeout accounting independent from the phase-specific wall
  // clocks below. Prefill is the actual token-major replay, after preparation.
  const auto request_start = std::chrono::steady_clock::now();

  bool timeout_exceeded_before_decode_loop = false;
  bool cancellation_observed_before_decode_loop = false;
  const auto control_stop_requested = [&](const std::chrono::steady_clock::time_point now,
                                          bool* timeout_exceeded_out,
                                          bool* cancellation_observed_out) -> bool {
    const bool timeout_exceeded =
        options.timeout_ms_available &&
        elapsed_ms_since(request_start, now) >= static_cast<double>(options.timeout_ms);
    const bool cancellation_observed = options.cancellation_requested;
    if (timeout_exceeded_out != nullptr) {
      *timeout_exceeded_out = timeout_exceeded;
    }
    if (cancellation_observed_out != nullptr) {
      *cancellation_observed_out = cancellation_observed;
    }
    return cancellation_observed || timeout_exceeded;
  };

  bool prefill_graph_used = false;
  bool batch_prefill_used = false;
  bool decode_layer_sequence_graph_used = false;
  if (batch_prefill_eligible) {
    if (!control_stop_requested(std::chrono::steady_clock::now(),
                                &timeout_exceeded_before_decode_loop,
                                &cancellation_observed_before_decode_loop)) {
      if (!batch_prefill_prepared) {
        throw std::runtime_error("CUDA batch prefill was not prepared before request timing");
      }
      std::vector<std::int64_t> batch_prompt(
          prompt_token_ids.begin(), prompt_token_ids.begin() + selected_prompt_token_index);
      BatchPrefillPhaseTiming batch_phase_timing;
      run_batch_prefill(session, options, batch_prompt,
                        static_cast<std::uint64_t>(selected_prompt_token_index), layer_count,
                        &batch_prefill_used,
                        options.profile_batch_prefill_phases ? &batch_phase_timing : nullptr);
      session.batch_prefill_hybrid_device_elapsed_ms = batch_phase_timing.hybrid_device_elapsed_ms;
      session.batch_prefill_standard_device_elapsed_ms = batch_phase_timing.standard_device_elapsed_ms;
      session.batch_prefill_hybrid_projection_device_elapsed_ms =
          batch_phase_timing.hybrid.projection_device_elapsed_ms;
      session.batch_prefill_hybrid_conv_prepare_device_elapsed_ms =
          batch_phase_timing.hybrid.conv_prepare_device_elapsed_ms;
      session.batch_prefill_hybrid_delta_net_device_elapsed_ms =
          batch_phase_timing.hybrid.delta_net_device_elapsed_ms;
      session.batch_prefill_hybrid_output_ffn_device_elapsed_ms =
          batch_phase_timing.hybrid.output_ffn_device_elapsed_ms;
      session.batch_prefill_standard_projection_device_elapsed_ms =
          batch_phase_timing.standard.projection_device_elapsed_ms;
      session.batch_prefill_standard_qk_postprocess_device_elapsed_ms =
          batch_phase_timing.standard.qk_postprocess_device_elapsed_ms;
      session.batch_prefill_standard_kv_write_device_elapsed_ms =
          batch_phase_timing.standard.kv_write_device_elapsed_ms;
      session.batch_prefill_standard_attention_device_elapsed_ms =
          batch_phase_timing.standard.attention_device_elapsed_ms;
      session.batch_prefill_standard_output_ffn_device_elapsed_ms =
          batch_phase_timing.standard.output_ffn_device_elapsed_ms;
    }
  } else if (prefill_graph_eligible || decode_graph_can_initialize_during_prefill) {
    if (!control_stop_requested(std::chrono::steady_clock::now(),
                                &timeout_exceeded_before_decode_loop,
                                &cancellation_observed_before_decode_loop)) {
      // The first prompt token initializes recurrent state, KV state, and all
      // persistent executors. The captured graph starts from that state.
      run_sequence(session, options, layer_count, 0, prompt_token_ids[0], nullptr);
      if ((prefill_graph_eligible && selected_prompt_token_index > 1) ||
          decode_graph_can_initialize_during_prefill) {
        capture_prefill_layer_sequence_graph(session, options, layer_count);
      }
      if (selected_prompt_token_index > 1) {
        if (prefill_graph_eligible) {
          for (std::size_t index = 1; index < selected_prompt_token_index; ++index) {
            if (control_stop_requested(std::chrono::steady_clock::now(),
                                       &timeout_exceeded_before_decode_loop,
                                       &cancellation_observed_before_decode_loop)) {
              break;
            }
            CudaEmbeddingHiddenOptions hidden_options;
            hidden_options.embedding_tensor_name = options.embedding_tensor_name;
            hidden_options.token_id = static_cast<std::uint64_t>(prompt_token_ids[index]);
            auto hidden = session.options.cache_only_int8_embedding
                              ? compute_cuda_embedding_hidden_int8(session.model, hidden_options,
                                                                   *session.layer_block_runner,
                                                                   &session.decode_embedding_buffer)
                              : compute_cuda_embedding_hidden(session.model, hidden_options);
            if (hidden.hidden.output == nullptr) {
              throw std::runtime_error(
                  "CUDA session prefill graph embedding output is missing");
            }
            prepare_decode_hidden_workspace(session, *hidden.hidden.output, hidden.hidden_size);
            if (session.options.cache_only_int8_embedding) {
              session.decode_embedding_buffer = std::move(hidden.hidden.output);
            }
            update_prefill_visible_context_lengths(
                session, options.layer_start, layer_count,
                static_cast<std::uint64_t>(index + 1));
            if (session.prefill_graph_manager_used) {
              session.graph_manager->launch(session.prefill_graph_key, *session.execution_stream);
            } else {
              check_cuda(cudaGraphLaunch(
                             static_cast<cudaGraphExec_t>(
                                 session.prefill_layer_sequence_graph_exec.get()),
                             cudaStreamPerThread),
                         "cudaGraphLaunch CUDA session prefill layer sequence");
            }
            prefill_graph_used = true;
          }
        } else {
          for (std::size_t index = 1; index < selected_prompt_token_index; ++index) {
            if (control_stop_requested(std::chrono::steady_clock::now(),
                                       &timeout_exceeded_before_decode_loop,
                                       &cancellation_observed_before_decode_loop)) {
              break;
            }
            run_sequence(session, options, layer_count, static_cast<std::uint64_t>(index),
                         prompt_token_ids[index], nullptr);
          }
        }
      }
    }
  } else {
    for (std::size_t index = 0; index < selected_prompt_token_index; ++index) {
      if (control_stop_requested(std::chrono::steady_clock::now(),
                                 &timeout_exceeded_before_decode_loop,
                                 &cancellation_observed_before_decode_loop)) {
        break;
      }
      run_sequence(session, options, layer_count, static_cast<std::uint64_t>(index),
                   prompt_token_ids[index], nullptr);
    }
  }

  // All layer work is enqueued asynchronously on the per-thread CUDA stream.
  // Synchronizing once at the phase boundary makes this a real prompt replay
  // measurement while retaining the same submission path used by serving.
  check_cuda(cudaStreamSynchronize(cudaStreamPerThread),
             "cudaStreamSynchronize CUDA session prefill");
  const auto prefill_end = std::chrono::steady_clock::now();
  const auto prefill_start = request_start;
  const auto prefill_wall_ms = elapsed_ms_since(prefill_start, prefill_end);
  const bool batch_prefill_graph_was_available =
      session.batch_prefill_layer_sequence_graph_exec != nullptr;
  const auto decode_start = std::chrono::steady_clock::now();
  (void)control_stop_requested(prefill_end, &timeout_exceeded_before_decode_loop,
                                &cancellation_observed_before_decode_loop);

  CudaSessionGreedyDecodeResult result;
  result.prompt_token_ids = prompt_token_ids;
  result.prompt_token_index = selected_prompt_token_index;
  result.initial_token_id = prompt_token_ids[selected_prompt_token_index];
  result.layer_start = options.layer_start;
  result.layer_end_exclusive = layer_end_exclusive;
  result.layer_count = to_size(layer_count, "CUDA session greedy decode layer count");
  result.max_new_tokens = options.max_new_tokens;
  result.prefill_token_count = selected_prompt_token_index;
  const auto reported_chunk_size = options.use_mtp
                                       ? static_cast<std::uint64_t>(selected_prompt_token_index)
                                       : resolve_prefill_chunk_size(
                                             options, static_cast<std::uint64_t>(selected_prompt_token_index));
  result.prefill_chunk_size = to_size(reported_chunk_size, "CUDA session prefill chunk size");
  result.prefill_chunk_count = result.prefill_chunk_size == 0
                                   ? 0
                                   : (result.prefill_token_count + result.prefill_chunk_size - 1) /
                                         result.prefill_chunk_size;
  result.prefill_wall_ms = prefill_wall_ms;
  result.context_length = session.kv_cache.plan.context_length;
  result.stop_token_ids = options.stop_token_ids;
  result.stop_token_sequences = options.stop_token_sequences;
  result.sampling_enabled = options.sampling_enabled;
  result.temperature = options.temperature;
  result.top_p = options.top_p;
  result.seed_present = options.seed.has_value();
  result.seed = options.seed.value_or(0);
  result.timeout_requested = options.timeout_ms_available;
  result.timeout_exceeded = timeout_exceeded_before_decode_loop;
  result.cancellation_requested = options.cancellation_requested;
  result.cancellation_observed = cancellation_observed_before_decode_loop;
  result.logits_input_rmsnorm_int8_fusion_requested = options.fuse_logits_input_rmsnorm_int8;
  result.logits_output_buffer_reuse_requested = options.reuse_logits_output_buffer;
  result.mtp_enabled = options.use_mtp && session.mtp_head.loaded;
  if (options.use_mtp && !session.mtp_head.loaded) {
    throw std::runtime_error("MTP requested but --mtp-model was not loaded");
  }
  if (options.use_mtp && session.kv_cache.plan.bytes_per_element != sizeof(std::uint16_t)) {
    throw std::runtime_error(
        "CUDA MTP target verification currently requires an FP16 target KV cache");
  }
  if (result.mtp_enabled) {
    reset_cuda_mtp_head(session.mtp_head);
    // Prompt-prefix rows use (token[p], h_nextn[p-1]). At decode time the
    // sampled target successor is the MTP seed, paired with h_nextn[p].
    // Keep that current target hidden in a dedicated one-row buffer.
    const auto& embedding_info = find_tensor_info_or_throw(
        session.model_info, options.embedding_tensor_name, "CUDA MTP target hidden");
    if (embedding_info.dimensions.empty() || embedding_info.dimensions[0] == 0) {
      throw std::runtime_error("CUDA MTP target hidden dimensions are invalid");
    }
    const auto mtp_hidden_bytes =
        static_cast<std::size_t>(embedding_info.dimensions[0]) * sizeof(float);
    const auto mtp_device = session.model.options.device_index;
    if (session.mtp_head.target_hidden_buffer == nullptr ||
        session.mtp_head.target_hidden_buffer->size_bytes() < mtp_hidden_bytes ||
        session.mtp_head.target_hidden_buffer->device_index() != mtp_device) {
      session.mtp_head.target_hidden_buffer =
          std::make_unique<cubulate::cuda::DeviceBuffer>(mtp_hidden_bytes, mtp_device);
    }
    session.mtp_head.target_hidden_buffer->fill_zero();
    // Batch prefill leaves the complete target hidden matrix in the same
    // ping-pong buffer selected by layer parity.  Seed the MTP private KV
    // cache before the first decode token so draft attention sees the prompt
    // prefix instead of starting from an empty history.  The MTP first pass
    // shifts target inputs by one: row i is (token[i + 1], h[i]).
    if (batch_prefill_used && selected_prompt_token_index != 0 &&
        session.prefill_hidden_input_buffer != nullptr) {
      const auto* target_hidden = (layer_count & 1U) != 0U
                                      ? session.prefill_residual_a_buffer.get()
                                      : session.prefill_residual_b_buffer.get();
      if (target_hidden == nullptr) {
        throw std::runtime_error("MTP prefill target hidden buffer is missing");
      }
      if (session.prefill_final_hidden_buffer == nullptr) {
        throw std::runtime_error("MTP prefill normalized hidden buffer is missing");
      }
      normalize_cuda_output_hidden_batched(
          session.model, options.output_tensor_name, *target_hidden,
          static_cast<std::uint64_t>(selected_prompt_token_index),
          *session.prefill_final_hidden_buffer);
      const auto hidden_bytes = target_hidden->size_bytes() /
                                static_cast<std::size_t>(selected_prompt_token_index);
      const auto prefix_bytes = hidden_bytes * static_cast<std::size_t>(selected_prompt_token_index);
      if (session.mtp_head.prefix_embeddings == nullptr ||
          session.mtp_head.prefix_embeddings->size_bytes() < prefix_bytes ||
          session.mtp_head.prefix_embeddings->device_index() != mtp_device) {
        session.mtp_head.prefix_embeddings =
            std::make_unique<cubulate::cuda::DeviceBuffer>(prefix_bytes, mtp_device);
      }
      if (session.mtp_head.prefix_target_hidden == nullptr ||
          session.mtp_head.prefix_target_hidden->size_bytes() < prefix_bytes ||
          session.mtp_head.prefix_target_hidden->device_index() != mtp_device) {
        session.mtp_head.prefix_target_hidden =
            std::make_unique<cubulate::cuda::DeviceBuffer>(prefix_bytes, mtp_device);
      }
      // Rebuild the shifted embedding rows from token[1..p].  The target
      // prefill workspace contains token[0..p-1], so copying it directly
      // would pair every MTP row with the preceding target token.
      std::vector<std::int64_t> shifted_prompt;
      shifted_prompt.reserve(selected_prompt_token_index);
      for (std::size_t row = 0; row < selected_prompt_token_index; ++row) {
        shifted_prompt.push_back(prompt_token_ids[row + 1]);
      }
      build_batch_embeddings(session, options, shifted_prompt,
                             static_cast<std::uint64_t>(selected_prompt_token_index),
                             embedding_info.dimensions[0]);
      check_cuda(cudaMemcpyAsync(
                     session.mtp_head.prefix_embeddings->data(),
                     session.prefill_hidden_input_buffer->data(), prefix_bytes,
                     cudaMemcpyDeviceToDevice, cudaStreamPerThread),
                 "CUDA MTP shifted prompt embedding ownership copy");
      check_cuda(cudaMemcpyAsync(
                     session.mtp_head.prefix_target_hidden->data(),
                     session.prefill_final_hidden_buffer->data(),
                     prefix_bytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread),
                 "CUDA MTP prompt hidden ownership copy");
      check_cuda(cudaMemcpyAsync(
                     session.mtp_head.target_hidden_buffer->data(),
                     static_cast<const unsigned char*>(session.prefill_final_hidden_buffer->data()) +
                         (selected_prompt_token_index - 1) * hidden_bytes,
                     hidden_bytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread),
                 "CUDA MTP initial target hidden copy");
      check_cuda(cudaStreamSynchronize(cudaStreamPerThread),
                 "cudaStreamSynchronize CUDA MTP prefix ownership copies");
      release_session_prefill_workspace_for_mtp(session);
      prefill_cuda_mtp_head(
          session.mtp_head, *session.mtp_head.prefix_embeddings,
          *session.mtp_head.prefix_target_hidden,
          static_cast<std::uint64_t>(selected_prompt_token_index), 0, mtp_device);
    }
  }
  result.int8_attention_context_fusion_requested = options.fuse_int8_attention_context;
  result.qwen35_hybrid_output_residual_add_fusion_requested =
      options.fuse_qwen35_hybrid_output_residual_add;
  result.qwen35_hybrid_conv_prepare_fusion_requested = options.fuse_qwen35_hybrid_conv_prepare;
  result.qwen35_hybrid_alpha_beta_warp_requested = options.fuse_qwen35_hybrid_alpha_beta_warp;
  result.qwen35_hybrid_projection_quad_fusion_requested =
      options.fuse_qwen35_hybrid_projection_quad;
  result.int8_ffn_gate_up_silu_fusion_requested = options.fuse_int8_ffn_gate_up_silu;
  result.prefill_layer_sequence_graph_requested = options.fuse_prefill_layer_sequence_graph;
  result.prefill_layer_sequence_graph_available =
      session.prefill_graph_manager_used || session.prefill_layer_sequence_graph_exec != nullptr;
  result.prefill_layer_sequence_graph_used = prefill_graph_used;
  result.prefill_layer_sequence_graph_backend =
      session.prefill_graph_manager_used ? "graph_manager"
                                         : (session.prefill_layer_sequence_graph_exec != nullptr
                                                ? "legacy"
                                                : "fallback");
  result.prefill_layer_sequence_graph_failure_reason = session.prefill_graph_failure_reason;
  result.prefill_batch_requested = options.use_batch_prefill;
  result.prefill_batch_used = batch_prefill_used;
  result.batch_prefill_layer_sequence_graph_requested =
      options.fuse_batch_prefill_layer_sequence_graph;
  result.batch_prefill_layer_sequence_graph_available = batch_prefill_graph_was_available;
  result.batch_prefill_layer_sequence_graph_used =
      options.fuse_batch_prefill_layer_sequence_graph && batch_prefill_used &&
      batch_prefill_graph_was_available;
  result.batch_prefill_layer_sequence_graph_prepare_wall_ms =
      session.batch_prefill_graph_prepare_wall_ms;
  result.batch_prefill_layer_sequence_graph_replay_device_elapsed_ms =
      session.batch_prefill_graph_replay_device_elapsed_ms;
  result.batch_prefill_layer_sequence_graph_failure_reason =
      session.batch_prefill_layer_sequence_graph_failure_reason;
  result.qwen35_deltanet_chunk2_prefill_requested = options.use_qwen35_deltanet_chunk2_prefill;
  result.qwen35_prefill_projection_pack_requested = options.use_qwen35_prefill_projection_pack;
  result.qwen35_prefill_ffn_gate_up_pack_requested = options.use_qwen35_prefill_ffn_gate_up_pack;
  result.batch_prefill_phase_timing_requested = options.profile_batch_prefill_phases;
  result.batch_prefill_hybrid_device_elapsed_ms = session.batch_prefill_hybrid_device_elapsed_ms;
  result.batch_prefill_standard_device_elapsed_ms = session.batch_prefill_standard_device_elapsed_ms;
  result.batch_prefill_hybrid_projection_device_elapsed_ms =
      session.batch_prefill_hybrid_projection_device_elapsed_ms;
  result.batch_prefill_hybrid_conv_prepare_device_elapsed_ms =
      session.batch_prefill_hybrid_conv_prepare_device_elapsed_ms;
  result.batch_prefill_hybrid_delta_net_device_elapsed_ms =
      session.batch_prefill_hybrid_delta_net_device_elapsed_ms;
  result.batch_prefill_hybrid_output_ffn_device_elapsed_ms =
      session.batch_prefill_hybrid_output_ffn_device_elapsed_ms;
  result.batch_prefill_standard_projection_device_elapsed_ms =
      session.batch_prefill_standard_projection_device_elapsed_ms;
  result.batch_prefill_standard_qk_postprocess_device_elapsed_ms =
      session.batch_prefill_standard_qk_postprocess_device_elapsed_ms;
  result.batch_prefill_standard_kv_write_device_elapsed_ms =
      session.batch_prefill_standard_kv_write_device_elapsed_ms;
  result.batch_prefill_standard_attention_device_elapsed_ms =
      session.batch_prefill_standard_attention_device_elapsed_ms;
  result.batch_prefill_standard_output_ffn_device_elapsed_ms =
      session.batch_prefill_standard_output_ffn_device_elapsed_ms;
  result.decode_layer_sequence_graph_requested = options.fuse_decode_layer_sequence_graph;
  result.decode_layer_sequence_graph_available =
      layer_sequence_graph_supported &&
      (session.prefill_graph_manager_used || session.prefill_layer_sequence_graph_exec != nullptr);
  result.decode_layer_sequence_graph_used = decode_layer_sequence_graph_used;
  result.int8_kv_attention_graph_requested = options.use_int8_kv_attention_graph;
  if (session.execution_route != nullptr) {
    result.execution_route_device_profile = session.stats.execution_route_device_profile;
    result.execution_route_int8_kv_kernel = session.stats.execution_route_int8_kv_kernel;
    result.execution_route_graph_kernel = session.stats.execution_route_graph_kernel;
    result.execution_route_flash_mma_available =
        session.stats.execution_route_flash_mma_available;
    result.execution_route_graph_capture_available =
        session.stats.execution_route_graph_capture_available;
    result.execution_contract_hash = session.stats.execution_contract_hash;
    result.execution_route_hash = session.stats.execution_route_hash;
  }
  result.cuda_kernel_timing_requested = options.cuda_kernel_timing;
  result.cuda_kernel_timing_active = kernel_timing_active;
  result.steps.reserve(options.max_new_tokens);
  result.generated_token_ids.reserve(options.max_new_tokens);

  std::mt19937_64 sampling_rng;
  if (options.sampling_enabled) {
    sampling_rng.seed(options.seed.value_or(0));
  }

  const auto apply_runtime_control_stop =
      [&](const std::chrono::steady_clock::time_point now) -> bool {
    bool timeout_exceeded = false;
    bool cancellation_observed = false;
    (void)control_stop_requested(now, &timeout_exceeded, &cancellation_observed);
    result.timeout_exceeded = result.timeout_exceeded || timeout_exceeded;
    result.cancellation_observed = result.cancellation_observed || cancellation_observed;
    if (cancellation_observed) {
      result.stop_reason = "request_cancelled";
      result.interrupted_decode_on_cancel_signal = true;
      return true;
    }
    if (timeout_exceeded) {
      result.stop_reason = "request_timeout";
      result.interrupted_decode_on_deadline = true;
      return true;
    }
    return false;
  };

  auto current_token_id = result.initial_token_id;
  std::vector<std::int64_t> pending_mtp_drafts;
  // Candidates that have already been verified by a target batch. These rows
  // can be emitted without replaying the target one token at a time.
  std::vector<std::int64_t> verified_mtp_tokens;

  const auto predict_mtp_token = [&](const cubulate::cuda::DeviceBuffer& hidden) -> std::int64_t {
    CudaHiddenLogitsOptions mtp_logits_options;
    mtp_logits_options.output_tensor_name = options.output_tensor_name;
    mtp_logits_options.logits_limit = full_logits_limit;
    mtp_logits_options.fuse_input_rmsnorm_int8 = false;
    mtp_logits_options.skip_output_norm = true;
    // MTP immediately consumes the projection on device for argmax.  The
    // executor-owned output buffer is stable across calls, so do not allocate
    // and copy a full vocabulary row for every draft token.
    mtp_logits_options.borrow_executor_output = true;
    auto mtp_logits = compute_cuda_hidden_logits_int8_output(
        session.model, mtp_logits_options, hidden, session.layer_block_runner.get());
    const auto* mtp_output = mtp_logits.borrowed_logits_output != nullptr
                                 ? mtp_logits.borrowed_logits_output
                                 : mtp_logits.logits.output.get();
    if (mtp_output == nullptr) throw std::runtime_error("MTP logits output is missing");
    const auto workspace_bytes = cubulate::cuda::argmax_f32_workspace_bytes(full_logits_limit);
    if (session.mtp_head.argmax_workspace == nullptr ||
        session.mtp_head.argmax_workspace->size_bytes() < workspace_bytes) {
      session.mtp_head.argmax_workspace = std::make_unique<cubulate::cuda::DeviceBuffer>(
          workspace_bytes, session.model.options.device_index);
    }
    (void)cubulate::cuda::argmax_f32_device_into(
        *mtp_output, *session.mtp_head.argmax_workspace, full_logits_limit);
    cubulate::cuda::CudaArgmaxF32Value value{};
    session.mtp_head.argmax_workspace->copy_to_host(&value, sizeof(value));
    return static_cast<std::int64_t>(value.index);
  };
  if (apply_runtime_control_stop(std::chrono::steady_clock::now())) {
    const auto decode_end = std::chrono::steady_clock::now();
    result.decode_wall_ms = elapsed_ms_since(decode_start, decode_end);
    result.decode_ready = true;
    result.stopped_early = options.max_new_tokens > 0;
    finalize_execution_tensor_coverage(result);
    return result;
  }
  for (std::size_t step_index = 0; step_index < options.max_new_tokens; ++step_index) {
    const auto step_start = std::chrono::steady_clock::now();
    const auto token_index = checked_add_u64(
        static_cast<std::uint64_t>(selected_prompt_token_index),
        static_cast<std::uint64_t>(step_index), "CUDA session greedy decode step token index");
    bool reused_mtp_token = false;
    if (result.mtp_enabled && !options.sampling_enabled && verified_mtp_tokens.empty() &&
        !pending_mtp_drafts.empty() &&
        session.kv_cache.plan.bytes_per_element == sizeof(std::uint16_t)) {
      const auto verify_count = std::min<std::size_t>(
          pending_mtp_drafts.size(), options.max_new_tokens - step_index);
      if (verify_count != 0) {
        std::vector<std::int64_t> verify_inputs;
        verify_inputs.reserve(verify_count);
        verify_inputs.push_back(current_token_id);
        for (std::size_t index = 1; index < verify_count; ++index) {
          verify_inputs.push_back(pending_mtp_drafts[index - 1]);
        }
        const auto verify_start = std::chrono::steady_clock::now();
        // Batch verification is the production MTP path.  It is materially
        // faster on the Qwen3.5 W8A8 lane, while mismatch replay below falls
        // back to the scalar target path to preserve exact token/state parity.
        // Keep an explicit scalar escape hatch for diagnostics and rollback.
        const bool use_mtp_verify_batch = std::getenv("NEXA_MTP_VERIFY_SCALAR") == nullptr;
        auto verify = use_mtp_verify_batch
                          ? run_target_verify_batch(session, options, verify_inputs, token_index,
                                                    token_index, layer_count)
                          : run_target_verify_scalar(session, options, verify_inputs, token_index,
                                                     token_index, layer_count, run_sequence);
        result.mtp_verify_wall_ms +=
            elapsed_ms_since(verify_start, std::chrono::steady_clock::now());
        const auto mtp_device = session.model.options.device_index;
        std::size_t mismatch = verify_count;
        for (std::size_t index = 0; index < verify_count; ++index) {
          if (verify.next_token_ids[index] != pending_mtp_drafts[index]) {
            mismatch = index;
            break;
          }
        }
        const auto preserve_verify_hidden = [&](std::size_t row) {
          if (verify.final_hidden_output == nullptr || verify.hidden_size == 0 ||
              row >= verify.next_token_ids.size()) {
            return;
          }
          const auto row_bytes = static_cast<std::size_t>(verify.hidden_size) * sizeof(float);
          const auto* source_hidden = verify.final_hidden_output;
          std::size_t source_offset = row * row_bytes;
          if (!verify.row_hidden.empty()) {
            if (row >= verify.row_hidden.size() || verify.row_hidden[row] == nullptr) return;
            source_hidden = verify.row_hidden[row].get();
            source_offset = 0;
          }
          check_cuda(cudaMemcpyAsync(
                         session.decode_attention_residual_buffer->data(),
                         static_cast<const unsigned char*>(source_hidden->data()) + source_offset,
                         row_bytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread),
                     "CUDA MTP verified target hidden copy");
          normalize_cuda_output_hidden(
              session.model, options.output_tensor_name,
              *session.decode_attention_residual_buffer,
              *session.mtp_head.target_hidden_buffer);
        };
        const auto append_verified_mtp_rows = [&](std::size_t count,
                                                   const std::vector<std::int64_t>& row_tokens) {
          if (count > row_tokens.size()) {
            throw std::runtime_error("MTP verified row token count exceeds candidates");
          }
          for (std::size_t row = 0; row < count; ++row) {
            const auto expected_cache_token =
                checked_add_u64(token_index, static_cast<std::uint64_t>(row),
                                "CUDA MTP verified cache token index");
            if (session.mtp_head.cache_tokens != expected_cache_token) {
              throw std::runtime_error(
                  "CUDA MTP cache lost alignment with the verified target prefix");
            }
            if (verify.final_hidden_output == nullptr || verify.hidden_size == 0) return;
            const auto row_bytes = static_cast<std::size_t>(verify.hidden_size) * sizeof(float);
            const auto* source_hidden = verify.final_hidden_output;
            std::size_t source_offset = row * row_bytes;
            if (!verify.row_hidden.empty()) {
              if (row >= verify.row_hidden.size() || verify.row_hidden[row] == nullptr) return;
              source_hidden = verify.row_hidden[row].get();
              source_offset = 0;
            }
            check_cuda(cudaMemcpyAsync(
                           session.decode_attention_residual_buffer->data(),
                           static_cast<const unsigned char*>(source_hidden->data()) + source_offset,
                           row_bytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread),
                       "CUDA MTP verified hidden row staging");
            normalize_cuda_output_hidden(
                session.model, options.output_tensor_name,
                *session.decode_attention_residual_buffer,
                *session.mtp_head.target_hidden_buffer);
            CudaEmbeddingHiddenOptions embedding_options;
            embedding_options.embedding_tensor_name = options.embedding_tensor_name;
            embedding_options.token_id = static_cast<std::uint64_t>(row_tokens[row]);
            auto embedding_result = session.options.cache_only_int8_embedding
                                         ? compute_cuda_embedding_hidden_int8(
                                               session.model, embedding_options,
                                               *session.layer_block_runner,
                                               &session.decode_embedding_buffer)
                                         : compute_cuda_embedding_hidden(
                                               session.model, embedding_options);
            const auto* embedding = embedding_result.hidden.output != nullptr
                                        ? embedding_result.hidden.output.get()
                                        : session.decode_embedding_buffer.get();
            if (embedding == nullptr) {
              throw std::runtime_error("CUDA MTP verified embedding is missing");
            }
            run_cuda_mtp_head(session.mtp_head, *embedding,
                              *session.mtp_head.target_hidden_buffer,
                              expected_cache_token, mtp_device);
          }
        };
        if (mismatch == verify_count) {
          // The last verified target row is h_nextn for the final input row.
          // Preserve it as the hidden paired with the next token after the
          // verified prefix.  This keeps the MTP carry aligned when verified
          // candidates are emitted without a scalar target pass.
          append_verified_mtp_rows(verify_count, pending_mtp_drafts);
          preserve_verify_hidden(verify_count - 1);
          verified_mtp_tokens.assign(pending_mtp_drafts.begin(),
                                     pending_mtp_drafts.begin() + verify_count);
          pending_mtp_drafts.erase(pending_mtp_drafts.begin(),
                                   pending_mtp_drafts.begin() + verify_count);
          result.mtp_accepted_token_count += verify_count;
        } else {
          // The verification batch has advanced both the standard KV cache and
          // the recurrent Qwen3.5 state.  Restore the pre-batch state first,
          // then replay only the rows before the mismatch.  Those rows are
          // authoritative accepted candidates and must remain reflected in
          // the target state before their tokens are emitted from the queue.
          const auto accepted_count = mismatch;
          const auto accepted_candidates =
              std::vector<std::int64_t>(pending_mtp_drafts.begin(),
                                        pending_mtp_drafts.begin() + accepted_count);
          restore_hybrid_states(session, verify.hybrid_snapshot);
          check_cuda(cudaStreamSynchronize(cudaStreamPerThread),
                     "cudaStreamSynchronize CUDA MTP verify rollback");
          pending_mtp_drafts.clear();
          if (session.mtp_head.cache_tokens > token_index) {
            truncate_cuda_mtp_head(session.mtp_head, token_index);
          }
          if (accepted_count != 0) {
            std::vector<std::int64_t> replay_inputs;
            replay_inputs.reserve(accepted_count);
            for (std::size_t index = 0; index < accepted_count; ++index) {
              replay_inputs.push_back(verify_inputs[index]);
            }
            // Batch arithmetic is optimized for throughput and may differ by
            // a few ulps from the scalar decode path. After a mismatch, use
            // the authoritative scalar target replay so the committed KV and
            // recurrent state remain token-exact. The all-accepted path above
            // still avoids this replay entirely.
            verify = run_target_verify_scalar(session, options, replay_inputs, token_index,
                                              token_index, layer_count, run_sequence);
            append_verified_mtp_rows(accepted_count, accepted_candidates);
            verified_mtp_tokens = accepted_candidates;
            preserve_verify_hidden(accepted_count - 1);
            result.mtp_accepted_token_count += accepted_count;
          }
        }
      }
    }

    StandardSequenceRun standard_sequence;
    CudaHiddenLogitsResult logits;
    const cubulate::cuda::DeviceBuffer* logits_output = nullptr;
    SampledTokenSelection sampled_token;
    std::size_t top_logit_index = 0;
    float top_logit = 0.0F;
    std::int64_t next_token_id = 0;
    auto layer_sequence_end = step_start;
    if (!verified_mtp_tokens.empty()) {
      reused_mtp_token = true;
      next_token_id = verified_mtp_tokens.front();
      verified_mtp_tokens.erase(verified_mtp_tokens.begin());
      top_logit_index = static_cast<std::size_t>(next_token_id);
    } else {
      fast_decode_timing.begin_layer_sequence();
      const bool decode_layer_sequence_graph_ready =
          options.fuse_decode_layer_sequence_graph && layer_sequence_graph_supported &&
          prefill_layer_sequence_graph_matches(session, options, layer_count);
      standard_sequence = decode_layer_sequence_graph_ready
                              ? run_decode_layer_sequence_graph(session, options, layer_count,
                                                                token_index, current_token_id)
                              : run_sequence(session, options, layer_count, token_index,
                                             current_token_id,
                                             fast_decode_layer_timing_active ? &fast_decode_timing
                                                                             : nullptr);
      decode_layer_sequence_graph_used = decode_layer_sequence_graph_used ||
                                         decode_layer_sequence_graph_ready;
      fast_decode_timing.end_layer_sequence();
      layer_sequence_end = std::chrono::steady_clock::now();

      CudaHiddenLogitsOptions logits_options;
      logits_options.output_tensor_name = options.output_tensor_name;
      logits_options.logits_limit = full_logits_limit;
      logits_options.fuse_input_rmsnorm_int8 = options.fuse_logits_input_rmsnorm_int8;
      logits_options.borrow_executor_output = options.reuse_logits_output_buffer;
      fast_decode_timing.begin_logits_projection();
      logits = compute_cuda_hidden_logits_int8_output(
          session.model, logits_options, *standard_sequence.final_hidden_output,
          session.layer_block_runner.get());
      fast_decode_timing.end_logits_projection();
      if (logits.hidden_size != standard_sequence.hidden.hidden_size) {
        throw std::runtime_error("CUDA session greedy decode logits hidden size must match");
      }
      logits_output = logits.borrowed_logits_output != nullptr
                          ? logits.borrowed_logits_output
                          : logits.logits.output.get();
      if (logits_output == nullptr) {
        throw std::runtime_error("CUDA session greedy decode logits output is missing");
      }

      if (options.sampling_enabled) {
        std::vector<float> host_logits(logits.logits.output_count);
        fast_decode_timing.end_token_selection();
        logits_output->copy_to_host(host_logits.data(), logits.logits.output_bytes);
        sampled_token = select_next_token(host_logits, options, &sampling_rng);
        top_logit_index = argmax_logits(host_logits);
        top_logit = host_logits[top_logit_index];
      } else {
        const auto workspace_bytes =
            cubulate::cuda::argmax_f32_workspace_bytes(logits.logits.output_count);
        if (session.greedy_argmax_workspace == nullptr ||
            session.greedy_argmax_workspace->size_bytes() < workspace_bytes) {
          session.greedy_argmax_workspace = std::make_unique<cubulate::cuda::DeviceBuffer>(
              workspace_bytes, logits_output->device_index());
        }
        (void)cubulate::cuda::argmax_f32_device_into(
            *logits_output, *session.greedy_argmax_workspace, logits.logits.output_count);
        fast_decode_timing.end_token_selection();
        cubulate::cuda::CudaArgmaxF32Value argmax_value;
        session.greedy_argmax_workspace->copy_to_host(&argmax_value, sizeof(argmax_value));
        if (argmax_value.index >= logits.logits.output_count) {
          throw std::runtime_error(
              "CUDA session greedy decode argmax index is outside logits range");
        }
        top_logit_index = to_size(argmax_value.index, "CUDA session greedy decode argmax index");
        top_logit = argmax_value.value;
        sampled_token.token_index = top_logit_index;
        sampled_token.token_logit = top_logit;
      }
      next_token_id = static_cast<std::int64_t>(sampled_token.token_index);
    }
    const auto next_token_index = static_cast<std::size_t>(next_token_id);
    if (result.mtp_enabled && !options.sampling_enabled && !reused_mtp_token &&
        standard_sequence.final_hidden_output != nullptr) {
      const auto t0 = std::chrono::steady_clock::now();
      // The target row at token_index predicts next_token_id. MTP consumes
      // that newly selected token together with h_nextn(token_index), then
      // predicts the following token(s). Capture the normalized target hidden
      // before launching the recursive draft chain.
      if (session.decode_embedding_buffer != nullptr) {
        // MTP consumes target h_nextn, which is the main model's output-normed
        // hidden. The MTP block applies its own pre-FC hidden norm as well.
        normalize_cuda_output_hidden(
            session.model, options.output_tensor_name,
            *standard_sequence.final_hidden_output,
            *session.decode_attention_residual_buffer);
        const auto mtp_device = session.model.options.device_index;
        const auto hidden_bytes = standard_sequence.final_hidden_output->size_bytes();
        if (session.mtp_head.target_hidden_buffer == nullptr ||
            session.mtp_head.target_hidden_buffer->size_bytes() < hidden_bytes ||
            session.mtp_head.target_hidden_buffer->device_index() != mtp_device) {
          session.mtp_head.target_hidden_buffer =
              std::make_unique<cubulate::cuda::DeviceBuffer>(hidden_bytes, mtp_device);
        }
        check_cuda(cudaMemcpyAsync(
                       session.mtp_head.target_hidden_buffer->data(),
                       session.decode_attention_residual_buffer->data(), hidden_bytes,
                       cudaMemcpyDeviceToDevice, cudaStreamPerThread),
                   "CUDA MTP current target hidden copy");

        const auto current_position = token_index;
        const auto prefix_rows = to_size(current_position, "MTP prefix token index");
        bool need_new_mtp_chain = pending_mtp_drafts.empty();
        if (!pending_mtp_drafts.empty()) {
          const auto verified = pending_mtp_drafts.front();
          pending_mtp_drafts.erase(pending_mtp_drafts.begin());
          if (verified == next_token_id) {
            ++result.mtp_accepted_token_count;
          } else {
            pending_mtp_drafts.clear();
            if (session.mtp_head.cache_tokens > prefix_rows) {
              truncate_cuda_mtp_head(session.mtp_head, prefix_rows);
            }
            need_new_mtp_chain = true;
          }
        }

        if (need_new_mtp_chain) {
          if (session.mtp_head.cache_tokens > prefix_rows) {
            truncate_cuda_mtp_head(session.mtp_head, prefix_rows);
          }
          // Qwen3.5 MTP starts from the target bonus token and the target
          // hidden at the current position: (token[p+1], h[p]).  Its first
          // logits therefore predict token[p+2].  The private MTP cache has
          // prompt rows through p-1, so this seed is appended at position p.
          if (session.mtp_head.cache_tokens == prefix_rows) {
            CudaEmbeddingHiddenOptions boundary_options;
            boundary_options.embedding_tensor_name = options.embedding_tensor_name;
            boundary_options.token_id = static_cast<std::uint64_t>(next_token_id);
            auto boundary_embedding = session.options.cache_only_int8_embedding
                                         ? compute_cuda_embedding_hidden_int8(
                                               session.model, boundary_options,
                                               *session.layer_block_runner,
                                               &session.decode_embedding_buffer)
                                         : compute_cuda_embedding_hidden(
                                               session.model, boundary_options);
            const auto* boundary_buffer = boundary_embedding.hidden.output != nullptr
                                              ? boundary_embedding.hidden.output.get()
                                              : session.decode_embedding_buffer.get();
            if (boundary_buffer == nullptr) {
              throw std::runtime_error("CUDA MTP boundary embedding output is missing");
            }
            run_cuda_mtp_head(session.mtp_head, *boundary_buffer,
                              *session.mtp_head.target_hidden_buffer, token_index, mtp_device);
          }
          const auto draft_length = std::max<std::size_t>(1, options.mtp_draft_length);
          const cubulate::cuda::DeviceBuffer* chain_hidden =
              session.mtp_head.hidden_buffer.get();
          const auto seed_prediction = predict_mtp_token(*chain_hidden);
          const bool mtp_debug = std::getenv("NEXA_MTP_DEBUG") != nullptr;
          if (mtp_debug) {
            std::cerr << "MTP seed pos=" << token_index << " current=" << current_token_id
                      << " target=" << next_token_id << " draft=" << seed_prediction
                      << " cache=" << session.mtp_head.cache_tokens << '\n';
          }
          ++result.mtp_draft_token_count;
          result.mtp_draft_token_ids.push_back(seed_prediction);
          pending_mtp_drafts.push_back(seed_prediction);
          auto chain_token_id = seed_prediction;
          for (std::size_t draft_index = 0;
               draft_index + 1 < draft_length; ++draft_index) {
            CudaEmbeddingHiddenOptions mtp_embedding_options;
            mtp_embedding_options.embedding_tensor_name = options.embedding_tensor_name;
            mtp_embedding_options.token_id = static_cast<std::uint64_t>(chain_token_id);
            auto embedding_result = session.options.cache_only_int8_embedding
                                         ? compute_cuda_embedding_hidden_int8(
                                               session.model, mtp_embedding_options,
                                               *session.layer_block_runner,
                                               &session.decode_embedding_buffer)
                                         : compute_cuda_embedding_hidden(
                                               session.model, mtp_embedding_options);
            const auto* chain_embedding = embedding_result.hidden.output != nullptr
                                               ? embedding_result.hidden.output.get()
                                               : session.decode_embedding_buffer.get();
            if (chain_embedding == nullptr) {
              throw std::runtime_error("CUDA MTP draft embedding output is missing");
            }
            // Frozen-KV MTP keeps the committed target position for every
            // recurrent draft step. Draft tokens are not target-committed
            // positions, so advancing RoPE here shifts the chain and rapidly
            // destroys acceptance on long repetitive sequences.
            run_cuda_mtp_head(session.mtp_head, *chain_embedding, *chain_hidden,
                              token_index, mtp_device, true);
            const auto draft = predict_mtp_token(*session.mtp_head.hidden_buffer);
            if (mtp_debug) {
              std::cerr << "MTP draft pos=" << token_index << " i=" << (draft_index + 1)
                        << " input=" << chain_token_id << " draft=" << draft
                        << " cache=" << session.mtp_head.cache_tokens << '\n';
            }
            ++result.mtp_draft_token_count;
            result.mtp_draft_token_ids.push_back(draft);
            pending_mtp_drafts.push_back(draft);
            chain_token_id = draft;
            chain_hidden = session.mtp_head.hidden_buffer.get();
          }
        }
        // Carry h[p] for the next seed.  This is deliberately after drafting:
        // the current chain uses the target hidden captured before it began.
        check_cuda(cudaMemcpyAsync(
                       session.mtp_head.target_hidden_buffer->data(),
                       session.decode_attention_residual_buffer->data(),
                       session.decode_attention_residual_buffer->size_bytes(),
                       cudaMemcpyDeviceToDevice, cudaStreamPerThread),
                   "CUDA MTP next target hidden copy");
        result.mtp_draft_wall_ms += elapsed_ms_since(t0, std::chrono::steady_clock::now());
      }
    }
    FastDecodeDeviceTiming fast_device_timing{};
    if (!reused_mtp_token) {
      fast_device_timing = fast_decode_timing.finish(!options.sampling_enabled);
    }

    CudaSessionGreedyDecodeStep step;
    if (reused_mtp_token && !result.steps.empty()) {
      // Preserve response metadata for a target-batch row without copying the
      // previous row's layer-detail payload into the reused token.
      step = result.steps.back();
      step.layers.clear();
    }
    step.step_index = step_index;
    step.token_index = token_index;
    step.input_token_id = current_token_id;
    step.next_token_id = next_token_id;
    step.top_logit_index = top_logit_index;
    step.top_logit = top_logit;
    step.sampled = sampled_token.sampled;
    step.sampled_token_index = next_token_index;
    step.sampled_token_logit = sampled_token.token_logit;
    step.hidden_size = reused_mtp_token ? result.hidden_size : logits.hidden_size;
    step.vocab_size = reused_mtp_token ? result.vocab_size : standard_sequence.hidden.vocab_size;
    step.logits_rows = reused_mtp_token ? 1 : logits.logits_rows;
    step.logits_output_count = reused_mtp_token ? 0 : logits.logits.output_count;
    step.logits_output_bytes = reused_mtp_token ? 0 : logits.logits.output_bytes;
    step.wall_elapsed_ms = elapsed_ms_since(step_start, std::chrono::steady_clock::now());
    step.layer_sequence_enqueue_elapsed_ms = elapsed_ms_since(step_start, layer_sequence_end);
    step.logits_and_sampling_elapsed_ms =
        step.wall_elapsed_ms - step.layer_sequence_enqueue_elapsed_ms;
    step.logits_projection_kernel_elapsed_ms = reused_mtp_token ? 0.0 : logits.logits.kernel_elapsed_ms;
    step.fast_decode_device_timing_available = fast_device_timing.available;
    step.layer_sequence_device_elapsed_ms = fast_device_timing.layer_sequence_elapsed_ms;
    step.fast_decode_layer_breakdown_available = fast_device_timing.layer_breakdown_available;
    step.hybrid_layer_sequence_device_elapsed_ms =
        fast_device_timing.hybrid_layer_sequence_elapsed_ms;
    step.standard_layer_sequence_device_elapsed_ms =
        fast_device_timing.standard_layer_sequence_elapsed_ms;
    step.logits_projection_device_elapsed_ms = fast_device_timing.logits_projection_elapsed_ms;
    step.greedy_argmax_device_timed = fast_device_timing.greedy_argmax_timed;
    step.greedy_argmax_device_elapsed_ms = fast_device_timing.greedy_argmax_elapsed_ms;
    step.logits_output_buffer_reused = !reused_mtp_token && logits.borrowed_logits_output != nullptr;
    if (!reused_mtp_token) {
      step.output_weight_source = logits.output_weight_source;
      step.output_weight_int8_runtime_ready = logits.output_weight_int8_runtime_ready;
      step.output_weight_input_rmsnorm_int8_fused = logits.output_weight_input_rmsnorm_int8_fused;
      step.output_weight_int8_repack_cache_used = logits.output_weight_int8_repack_cache_used;
      step.output_weight_int8_repack_cache_path = logits.output_weight_int8_repack_cache_path;
      step.output_weight_execution_format = logits.output_weight_execution_format;
    }
    step.context_length = session.kv_cache.plan.context_length;
    step.visible_context_length = token_index + 1;
    step.standard_block_ready = !reused_mtp_token && !standard_sequence.layers.empty();
    step.runtime_logits_ready = true;
    step.layers = std::move(standard_sequence.layers);
    if (!step.layers.empty()) {
      add_output_weight_execution_tensor(step.layers.back(), logits);
    }

    result.hidden_size = step.hidden_size;
    result.vocab_size = step.vocab_size;
    result.logits_rows = step.logits_rows;
    result.generated_token_ids.push_back(next_token_id);
    const auto* matched_stop_token_sequence =
        find_matching_stop_token_sequence(options.stop_token_sequences, result.generated_token_ids);
    step.stop_triggered = contains_token_id(options.stop_token_ids, next_token_id) ||
                          matched_stop_token_sequence != nullptr;
    result.steps.push_back(std::move(step));
    if (step_index == 0) {
      result.prompt_evaluation_wall_ms =
          elapsed_ms_since(prefill_start, std::chrono::steady_clock::now());
      result.prompt_evaluation_completed = true;
    }
    if (result.steps.back().stop_triggered) {
      result.stop_reason = "stop_token";
      result.stop_token_id = next_token_id;
      result.stop_step_index = step_index;
      if (matched_stop_token_sequence != nullptr) {
        result.stop_token_sequence = *matched_stop_token_sequence;
      } else {
        result.stop_token_sequence = {next_token_id};
      }
      break;
    }
    current_token_id = next_token_id;
    if (apply_runtime_control_stop(std::chrono::steady_clock::now())) {
      break;
    }
    if (options.fuse_decode_layer_sequence_graph && layer_sequence_graph_supported &&
        !prefill_layer_sequence_graph_matches(session, options, layer_count) && step_index == 0 &&
        step_index + 1 < options.max_new_tokens) {
      // A one-token prompt has no prefill state to capture from. Its first
      // decode token establishes the same persistent state for later tokens.
      capture_prefill_layer_sequence_graph(session, options, layer_count);
    }
  }

  const auto decode_end = std::chrono::steady_clock::now();
  result.decode_wall_ms = elapsed_ms_since(decode_start, decode_end);
  if (result.stop_reason.empty()) {
    result.stop_reason = "max_new_tokens";
  }
  result.stopped_early = result.stop_reason != "max_new_tokens" &&
                         result.generated_token_ids.size() < options.max_new_tokens;
  result.decode_ready = !result.stop_reason.empty();
  if (result.mtp_draft_token_count != 0) {
    result.mtp_acceptance_rate = static_cast<double>(result.mtp_accepted_token_count) /
                                 static_cast<double>(result.mtp_draft_token_count);
  }
  result.prefill_layer_sequence_graph_available =
      session.prefill_graph_manager_used || session.prefill_layer_sequence_graph_exec != nullptr;
  result.decode_layer_sequence_graph_available =
      layer_sequence_graph_supported &&
      (session.prefill_graph_manager_used || session.prefill_layer_sequence_graph_exec != nullptr);
  result.decode_layer_sequence_graph_used = decode_layer_sequence_graph_used;
  finalize_execution_tensor_coverage(result);
  return result;
}

CudaSessionGreedyDecodeResult compute_cuda_session_greedy_decode(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options,
    const std::vector<std::int64_t>& prompt_token_ids) {
  // The generic decode entrypoint is the production INT8 lane. The fast
  // sequence preserves the standard-block contract while reusing persistent
  // QKV/attention/FFN executors and CUDA graphs between decode tokens.
  return compute_cuda_session_greedy_decode_impl(
      session, options, prompt_token_ids, run_standard_layer_sequence_attention_qkv_int8_ffn);
}

CudaSessionGreedyDecodeResult compute_cuda_session_greedy_decode(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options) {
  return compute_cuda_session_greedy_decode(session, options, session.encoded_prompt.token_ids);
}

CudaSessionGreedyDecodeResult compute_cuda_session_greedy_decode_attention_qkv_int8_ffn(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options,
    const std::vector<std::int64_t>& prompt_token_ids) {
  return compute_cuda_session_greedy_decode_impl(
      session, options, prompt_token_ids, run_standard_layer_sequence_attention_qkv_int8_ffn);
}

CudaSessionGreedyDecodeResult compute_cuda_session_greedy_decode_attention_qkv_int8_ffn(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options) {
  return compute_cuda_session_greedy_decode_attention_qkv_int8_ffn(
      session, options, session.encoded_prompt.token_ids);
}

CudaSessionGreedyDecodeResult compute_cuda_session_greedy_decode_attention_f32_int8_ffn(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options,
    const std::vector<std::int64_t>& prompt_token_ids) {
  return compute_cuda_session_greedy_decode_attention_qkv_int8_ffn(session, options,
                                                                   prompt_token_ids);
}

CudaSessionGreedyDecodeResult compute_cuda_session_greedy_decode_attention_f32_int8_ffn(
    PreparedCudaSession& session, const CudaSessionGreedyDecodeOptions& options) {
  return compute_cuda_session_greedy_decode_attention_qkv_int8_ffn(
      session, options, session.encoded_prompt.token_ids);
}

}  // namespace cubulate::runtime
