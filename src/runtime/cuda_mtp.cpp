#include "cubulate/runtime/cuda_mtp.hpp"

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <regex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "cubulate/cuda/activation.hpp"
#include "cubulate/cuda/attention.hpp"
#include "cubulate/cuda/linear.hpp"
#include "cubulate/cuda/norm.hpp"
#include "cubulate/cuda/softmax.hpp"

namespace cubulate::runtime {
namespace {
struct View { std::vector<std::uint64_t> shape; std::size_t begin{}, end{}; };

std::vector<std::uint64_t> shape_of(const std::string& s) {
  std::vector<std::uint64_t> out;
  std::size_t p = 0;
  while (p < s.size()) {
    const auto q = s.find(',', p);
    out.push_back(std::stoull(s.substr(p, q == std::string::npos ? std::string::npos : q - p)));
    if (q == std::string::npos) break;
    p = q + 1;
  }
  return out;
}

std::vector<float> read_bf16(const std::vector<char>& file, std::size_t base, const View& view) {
  std::size_t count = 1;
  for (const auto d : view.shape) count *= static_cast<std::size_t>(d);
  if (view.end < view.begin || view.end - view.begin != count * 2 || base + view.end > file.size())
    throw std::runtime_error("invalid MTP tensor range");
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto lo = static_cast<std::uint8_t>(file[base + view.begin + i * 2]);
    const auto hi = static_cast<std::uint8_t>(file[base + view.begin + i * 2 + 1]);
    out[i] = std::bit_cast<float>(static_cast<std::uint32_t>(lo | (hi << 8)) << 16);
  }
  return out;
}

void check_cuda(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

void check_cublas(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + " failed");
}

cublasHandle_t mtp_cublas_handle() {
  static cublasHandle_t handle = [] {
    cublasHandle_t created{};
    check_cublas(cublasCreate(&created), "cublasCreate MTP");
    return created;
  }();
  return handle;
}

class DeviceGuard {
 public:
  explicit DeviceGuard(int device) : device_(device) {
    check_cuda(cudaGetDevice(&previous_), "cudaGetDevice");
    if (previous_ != device_) { check_cuda(cudaSetDevice(device_), "cudaSetDevice"); switched_ = true; }
  }
  ~DeviceGuard() { if (switched_) (void)cudaSetDevice(previous_); }
 private:
  int device_, previous_{}; bool switched_{};
};

std::unique_ptr<cubulate::cuda::DeviceBuffer> upload(const std::vector<float>& values, int device) {
  auto buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(values.size() * sizeof(float), device);
  buffer->copy_from_host(values.data(), values.size() * sizeof(float));
  return buffer;
}

CudaMtpQuantizedWeight quantize_weight_rows(const std::vector<float>& values,
                                            const View& view, int device) {
  if (view.shape.size() != 2 || view.shape[0] == 0 || view.shape[1] == 0 ||
      values.size() != static_cast<std::size_t>(view.shape[0] * view.shape[1])) {
    throw std::runtime_error("invalid MTP linear weight shape");
  }
  const auto rows = view.shape[0];
  const auto cols = view.shape[1];
  std::vector<std::int8_t> quantized(values.size());
  std::vector<float> scales(static_cast<std::size_t>(rows));
  for (std::uint64_t row = 0; row < rows; ++row) {
    const auto begin = values.begin() + static_cast<std::ptrdiff_t>(row * cols);
    const auto end = begin + static_cast<std::ptrdiff_t>(cols);
    float max_abs = 0.0F;
    for (auto it = begin; it != end; ++it) max_abs = std::max(max_abs, std::abs(*it));
    const float scale = max_abs == 0.0F ? 1.0F : max_abs / 127.0F;
    scales[static_cast<std::size_t>(row)] = scale;
    for (std::uint64_t col = 0; col < cols; ++col) {
      const float rounded = std::round(values[static_cast<std::size_t>(row * cols + col)] / scale);
      quantized[static_cast<std::size_t>(row * cols + col)] = static_cast<std::int8_t>(
          std::max(-127.0F, std::min(127.0F, rounded)));
    }
  }
  CudaMtpQuantizedWeight result;
  result.rows = rows;
  result.cols = cols;
  result.values = std::make_unique<cubulate::cuda::DeviceBuffer>(quantized.size(), device);
  result.row_scales = upload(scales, device);
  result.values->copy_from_host(quantized.data(), quantized.size());
  return result;
}

void quantize_weight_if_linear(CudaMtpHeadRuntimeState& st, int index,
                               const std::vector<float>& values, const View& view, int device) {
  CudaMtpQuantizedWeight* destination = nullptr;
  switch (index) {
    case 0: destination = &st.fc_int8; break;
    case 4: destination = &st.q_proj_int8; break;
    case 5: destination = &st.k_proj_int8; break;
    case 6: destination = &st.v_proj_int8; break;
    case 9: destination = &st.o_proj_int8; break;
    case 11: destination = &st.gate_proj_int8; break;
    case 12: destination = &st.up_proj_int8; break;
    case 13: destination = &st.down_proj_int8; break;
    default: break;
  }
  if (destination != nullptr) *destination = quantize_weight_rows(values, view, device);
}

void copy_device(const cubulate::cuda::DeviceBuffer& src, cubulate::cuda::DeviceBuffer& dst,
                 std::size_t bytes, int device) {
  if (src.size_bytes() < bytes || dst.size_bytes() < bytes) throw std::runtime_error("MTP device copy is out of bounds");
  DeviceGuard guard(device);
  check_cuda(cudaMemcpyAsync(dst.data(), src.data(), bytes, cudaMemcpyDeviceToDevice,
                             cudaStreamPerThread), "MTP device copy");
}


void matmul_rows(const cubulate::cuda::DeviceBuffer& weight, std::uint64_t rows,
                 std::uint64_t cols, const cubulate::cuda::DeviceBuffer& input,
                 std::uint64_t batch, cubulate::cuda::DeviceBuffer& output, int device) {
  DeviceGuard guard(device);
  auto handle = mtp_cublas_handle();
  check_cublas(cublasSetStream(handle, cudaStreamPerThread), "cublasSetStream MTP");
  constexpr float alpha = 1.0F, beta = 0.0F;
  // Row-major W[rows, cols] and X[batch, cols] are respectively column-major
  // W^T[cols, rows] and X^T[cols, batch].  The column-major C is Y^T.
  check_cublas(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                           static_cast<int>(rows), static_cast<int>(batch),
                           static_cast<int>(cols), &alpha,
                           static_cast<const float*>(weight.data()), static_cast<int>(cols),
                           static_cast<const float*>(input.data()), static_cast<int>(cols),
                           &beta, static_cast<float*>(output.data()), static_cast<int>(rows)),
               "cublasSgemm MTP");
}

std::size_t count(const std::vector<std::uint64_t>& shape) {
  std::size_t n = 1; for (const auto d : shape) n *= static_cast<std::size_t>(d); return n;
}
}

void load_cuda_mtp_head(CudaMtpHeadRuntimeState& st, const std::string& path, int dev,
                        std::uint64_t rd, float rb) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("failed to open MTP safetensors: " + path);
  in.seekg(0, std::ios::end); const auto file_size = static_cast<std::size_t>(in.tellg()); in.seekg(0);
  std::vector<char> file(file_size); in.read(file.data(), static_cast<std::streamsize>(file_size));
  if (file_size < 8) throw std::runtime_error("truncated MTP safetensors");
  std::uint64_t header_size{}; std::memcpy(&header_size, file.data(), 8);
  if (header_size > file_size - 8) throw std::runtime_error("invalid MTP safetensors header");
  const std::string header(file.data() + 8, static_cast<std::size_t>(header_size));
  std::unordered_map<std::string, View> tensors;
  const std::regex re(R"(\"([^\"]+)\":\{\"dtype\":\"BF16\",\"shape\":\[([^\]]*)\],\"data_offsets\":\[(\d+),(\d+)\]\})");
  for (std::sregex_iterator i(header.begin(), header.end(), re), e; i != e; ++i) {
    View view; view.shape = shape_of((*i)[2]); view.begin = std::stoull((*i)[3]); view.end = std::stoull((*i)[4]);
    tensors.emplace((*i)[1], std::move(view));
  }
  const char* names[] = {"mtp.fc.weight", "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight",
      "mtp.layers.0.input_layernorm.weight", "mtp.layers.0.self_attn.q_proj.weight", "mtp.layers.0.self_attn.k_proj.weight",
      "mtp.layers.0.self_attn.v_proj.weight", "mtp.layers.0.self_attn.q_norm.weight", "mtp.layers.0.self_attn.k_norm.weight",
      "mtp.layers.0.self_attn.o_proj.weight", "mtp.layers.0.post_attention_layernorm.weight", "mtp.layers.0.mlp.gate_proj.weight",
      "mtp.layers.0.mlp.up_proj.weight", "mtp.layers.0.mlp.down_proj.weight", "mtp.norm.weight"};
  std::unique_ptr<cubulate::cuda::DeviceBuffer>* outputs[] = {&st.fc, &st.pre_fc_norm_embedding, &st.pre_fc_norm_hidden,
      &st.input_layernorm, &st.q_proj, &st.k_proj, &st.v_proj, &st.q_norm, &st.k_norm, &st.o_proj,
      &st.post_attention_layernorm, &st.gate_proj, &st.up_proj, &st.down_proj, &st.norm};
  std::vector<std::size_t> sizes;
  for (int i = 0; i < 15; ++i) {
    const auto it = tensors.find(names[i]);
    if (it == tensors.end()) throw std::runtime_error(std::string("MTP tensor missing: ") + names[i]);
    auto values = read_bf16(file, 8 + static_cast<std::size_t>(header_size), it->second);
    // Qwen3.5 uses GemmaRMSNorm semantics: checkpoint values are residual
    // weights and the effective multiplier is (1 + weight). Materialize that
    // effective multiplier once so the existing CUDA RMSNorm kernels can be
    // shared without a model-specific branch.
    if (i == 1 || i == 2 || i == 3 || i == 7 || i == 8 || i == 10 || i == 14) {
      for (auto& value : values) value += 1.0F;
    }
    if (i == 1) st.hidden_size = values.size();
    *outputs[i] = upload(values, dev);
    quantize_weight_if_linear(st, i, values, it->second, dev);
  }
  st.rope_dimension = rd ? rd : 64; st.rope_frequency_base = rb; st.model_path = path; st.loaded = true;
  reset_cuda_mtp_head(st);
}

void reset_cuda_mtp_head(CudaMtpHeadRuntimeState& st) {
  st.cache_tokens = 0;
  if (st.key_cache) st.key_cache->fill_zero();
  if (st.value_cache) st.value_cache->fill_zero();
}

void truncate_cuda_mtp_head(CudaMtpHeadRuntimeState& st, std::size_t token_count) {
  if (token_count > st.cache_tokens) {
    throw std::runtime_error("MTP cache truncate extends the current history");
  }
  st.cache_tokens = token_count;
}

void run_cuda_mtp_head(CudaMtpHeadRuntimeState& st, const cubulate::cuda::DeviceBuffer& embedding,
                       const cubulate::cuda::DeviceBuffer& target_hidden, std::uint64_t position,
                       int dev, bool reuse_cache) {
  if (!st.loaded) throw std::runtime_error("MTP head is not loaded");
  const auto h = st.hidden_size, q = st.head_count * st.head_dim, kv = st.kv_head_count * st.head_dim;
  const auto intermediate = st.gate_proj->size_bytes() / sizeof(float) / h;
  auto make = [&](std::unique_ptr<cubulate::cuda::DeviceBuffer>& p, std::size_t elements) {
    if (!p || p->size_bytes() < elements * sizeof(float) || p->device_index() != dev)
      p = std::make_unique<cubulate::cuda::DeviceBuffer>(elements * sizeof(float), dev);
  };
  make(st.embedding_norm, h); make(st.hidden_norm, h); make(st.concat, 2 * h); make(st.fc_output, h);
  // MTP attention has its own logical sequence.  The target token's absolute
  // position is used only for RoPE; cache slots start at zero for each request.
  if (reuse_cache && st.cache_tokens == 0) {
    throw std::runtime_error("MTP cache reuse requested with an empty history");
  }
  // Frozen-KV recurrent steps query the same committed history.  Their draft
  // token must not become another causal KV row: reuse the final slot without
  // changing its contents or the visible sequence length.
  const auto cache_slot = reuse_cache
                              ? static_cast<std::uint64_t>(st.cache_tokens - 1)
                              : static_cast<std::uint64_t>(st.cache_tokens);
  const auto visible_tokens = reuse_cache ? static_cast<std::uint64_t>(st.cache_tokens)
                                          : cache_slot + 1;
  make(st.residual, h); make(st.input_norm, h); make(st.qkv_q, 2 * q); make(st.qkv_k, kv); make(st.qkv_v, kv);
  make(st.query, q); make(st.q_gate, q); make(st.scores, st.head_count * visible_tokens);
  make(st.weights, st.head_count * visible_tokens); make(st.context, q); make(st.projected, h);
  make(st.post_norm, h); make(st.gate, intermediate); make(st.up, intermediate); make(st.silu, intermediate);
  make(st.down, h); make(st.output, h); make(st.hidden_buffer, h);
  const bool use_int8 = std::getenv("NEXA_MTP_F32") == nullptr && st.fc_int8.ready() &&
                        st.q_proj_int8.ready() && st.k_proj_int8.ready() &&
                        st.v_proj_int8.ready() && st.o_proj_int8.ready() &&
                        st.gate_proj_int8.ready() && st.up_proj_int8.ready() &&
                        st.down_proj_int8.ready();
  const auto quantize_activation = [&](const cubulate::cuda::DeviceBuffer& input,
                                       std::uint64_t width) {
    const auto quant_bytes = static_cast<std::size_t>(width);
    if (st.activation_quant == nullptr || st.activation_quant->size_bytes() < quant_bytes ||
        st.activation_quant->device_index() != dev) {
      st.activation_quant = std::make_unique<cubulate::cuda::DeviceBuffer>(quant_bytes, dev);
    }
    const auto partial_count = cubulate::cuda::symmetric_int8_quantize_partial_count(width);
    if (st.activation_partials == nullptr ||
        st.activation_partials->size_bytes() < partial_count * sizeof(float) ||
        st.activation_partials->device_index() != dev) {
      st.activation_partials = std::make_unique<cubulate::cuda::DeviceBuffer>(
          partial_count * sizeof(float), dev);
    }
    if (st.activation_scale == nullptr || st.activation_scale->size_bytes() < 16 ||
        st.activation_scale->device_index() != dev) {
      st.activation_scale = std::make_unique<cubulate::cuda::DeviceBuffer>(16, dev);
    }
    (void)cubulate::cuda::quantize_f32_to_int8_symmetric_device_scale_into(
        input, *st.activation_quant, *st.activation_partials, *st.activation_scale, width);
  };
  const auto int8_matvec_quantized = [&](const CudaMtpQuantizedWeight& weight,
                                         cubulate::cuda::DeviceBuffer& output) {
    (void)cubulate::cuda::int8_rowwise_matvec_f32_device_scale_into(
        *weight.values, *weight.row_scales, weight.rows, weight.cols, *st.activation_quant,
        *st.activation_scale, output, static_cast<std::size_t>(weight.rows));
  };
  if (!st.key_cache || !st.value_cache || st.context_capacity <= cache_slot) {
    std::uint64_t capacity = st.context_capacity ? st.context_capacity : 4096;
    while (capacity <= cache_slot) capacity *= 2;
    auto key = std::make_unique<cubulate::cuda::DeviceBuffer>(capacity * kv * sizeof(float), dev);
    auto value = std::make_unique<cubulate::cuda::DeviceBuffer>(capacity * kv * sizeof(float), dev);
    if (st.key_cache && st.cache_tokens != 0) {
      copy_device(*st.key_cache, *key, st.cache_tokens * kv * sizeof(float), dev);
      copy_device(*st.value_cache, *value, st.cache_tokens * kv * sizeof(float), dev);
    }
    st.key_cache = std::move(key); st.value_cache = std::move(value); st.context_capacity = capacity;
  }
  (void)cubulate::cuda::rms_norm_f32_device_into(embedding, *st.pre_fc_norm_embedding, *st.embedding_norm, h, 1e-6F);
  (void)cubulate::cuda::rms_norm_f32_device_into(target_hidden, *st.pre_fc_norm_hidden, *st.hidden_norm, h, 1e-6F);
  copy_device(*st.embedding_norm, *st.concat, h * sizeof(float), dev);
  DeviceGuard guard(dev);
  check_cuda(cudaMemcpyAsync(static_cast<char*>(st.concat->data()) + h * sizeof(float), st.hidden_norm->data(),
                             h * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread), "MTP concat copy");
  if (use_int8) {
    quantize_activation(*st.concat, st.fc_int8.cols);
    int8_matvec_quantized(st.fc_int8, *st.fc_output);
  }
  else (void)cubulate::cuda::f32_matvec_f32_device_into(*st.fc, {2 * h, h}, *st.concat, *st.fc_output, h);
  copy_device(*st.fc_output, *st.residual, h * sizeof(float), dev);
  (void)cubulate::cuda::rms_norm_f32_device_into(*st.fc_output, *st.input_layernorm, *st.input_norm, h, 1e-6F);
  if (use_int8) {
    quantize_activation(*st.input_norm, st.q_proj_int8.cols);
    int8_matvec_quantized(st.q_proj_int8, *st.qkv_q);
    int8_matvec_quantized(st.k_proj_int8, *st.qkv_k);
    int8_matvec_quantized(st.v_proj_int8, *st.qkv_v);
  } else {
    (void)cubulate::cuda::f32_matvec_f32_device_into(*st.q_proj, {h, 2 * q}, *st.input_norm, *st.qkv_q, 2 * q);
    (void)cubulate::cuda::f32_matvec_f32_device_into(*st.k_proj, {h, kv}, *st.input_norm, *st.qkv_k, kv);
    (void)cubulate::cuda::f32_matvec_f32_device_into(*st.v_proj, {h, kv}, *st.input_norm, *st.qkv_v, kv);
  }
  cubulate::cuda::deinterleave_q_gate_f32_device_into(
      *st.qkv_q, *st.query, *st.q_gate, 1, st.head_count, st.head_dim);
  (void)cubulate::cuda::rms_norm_f32_headwise_inplace_device_into(*st.query, *st.q_norm, 1, st.head_count, st.head_dim, 1e-6F);
  (void)cubulate::cuda::rms_norm_f32_headwise_inplace_device_into(*st.qkv_k, *st.k_norm, 1, st.kv_head_count, st.head_dim, 1e-6F);
  (void)cubulate::cuda::rotary_embedding_f32_inplace_imrope_device_into(
      *st.query, 1, st.head_count, st.head_dim, st.rope_dimension, position,
      st.rope_frequency_base, st.rope_sections);
  (void)cubulate::cuda::rotary_embedding_f32_inplace_imrope_device_into(
      *st.qkv_k, 1, st.kv_head_count, st.head_dim, st.rope_dimension, position,
      st.rope_frequency_base, st.rope_sections);
  if (!reuse_cache) {
    check_cuda(cudaMemcpyAsync(static_cast<char*>(st.key_cache->data()) + cache_slot * kv * sizeof(float), st.qkv_k->data(), kv * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread), "MTP key cache write");
    check_cuda(cudaMemcpyAsync(static_cast<char*>(st.value_cache->data()) + cache_slot * kv * sizeof(float), st.qkv_v->data(), kv * sizeof(float), cudaMemcpyDeviceToDevice, cudaStreamPerThread), "MTP value cache write");
  }
  (void)cubulate::cuda::attention_kcache_scores_f32_device_into(*st.query, *st.key_cache, *st.scores, st.head_dim, st.head_count, st.kv_head_count, visible_tokens, 1.0F / std::sqrt(static_cast<float>(st.head_dim)), sizeof(float));
  (void)cubulate::cuda::softmax_rows_f32_device_into(*st.scores, *st.weights, st.head_count, visible_tokens);
  (void)cubulate::cuda::attention_values_f32_device_into(*st.weights, *st.value_cache, *st.context, st.head_dim, st.head_count, st.kv_head_count, visible_tokens, sizeof(float));
  (void)cubulate::cuda::sigmoid_multiply_f32_device_into(*st.q_gate, *st.context, *st.context, q);
  if (use_int8) {
    quantize_activation(*st.context, st.o_proj_int8.cols);
    int8_matvec_quantized(st.o_proj_int8, *st.projected);
  } else {
    (void)cubulate::cuda::f32_matvec_f32_device_into(*st.o_proj, {q, h}, *st.context, *st.projected, h);
  }
  (void)cubulate::cuda::add_f32_device_into(*st.residual, *st.projected, *st.output, h);
  (void)cubulate::cuda::rms_norm_f32_device_into(*st.output, *st.post_attention_layernorm, *st.post_norm, h, 1e-6F);
  if (use_int8) {
    quantize_activation(*st.post_norm, st.gate_proj_int8.cols);
    int8_matvec_quantized(st.gate_proj_int8, *st.gate);
    int8_matvec_quantized(st.up_proj_int8, *st.up);
  } else {
    (void)cubulate::cuda::f32_matvec_f32_device_into(*st.gate_proj, {h, intermediate}, *st.post_norm, *st.gate, intermediate);
    (void)cubulate::cuda::f32_matvec_f32_device_into(*st.up_proj, {h, intermediate}, *st.post_norm, *st.up, intermediate);
  }
  (void)cubulate::cuda::silu_gate_f32_device_into(*st.gate, *st.up, *st.silu, intermediate);
  if (use_int8) {
    quantize_activation(*st.silu, st.down_proj_int8.cols);
    int8_matvec_quantized(st.down_proj_int8, *st.down);
  }
  else (void)cubulate::cuda::f32_matvec_f32_device_into(*st.down_proj, {intermediate, h}, *st.silu, *st.down, h);
  (void)cubulate::cuda::add_f32_device_into(*st.output, *st.down, *st.output, h);
  (void)cubulate::cuda::rms_norm_f32_device_into(*st.output, *st.norm, *st.hidden_buffer, h, 1e-6F);
  if (!reuse_cache) ++st.cache_tokens;
}

void prefill_cuda_mtp_head(CudaMtpHeadRuntimeState& st,
                           const cubulate::cuda::DeviceBuffer& embeddings,
                           const cubulate::cuda::DeviceBuffer& target_hidden,
                           std::uint64_t batch, std::uint64_t position_start, int dev) {
  if (batch == 0) return;
  const auto bytes = static_cast<std::size_t>(st.hidden_size) * sizeof(float);
  if (embeddings.size_bytes() < bytes * static_cast<std::size_t>(batch) ||
      target_hidden.size_bytes() < bytes * static_cast<std::size_t>(batch)) {
    throw std::runtime_error("MTP prefill input is smaller than batch*hidden_size");
  }
  if (!st.loaded) throw std::runtime_error("MTP head is not loaded");
  if (st.cache_tokens != 0) reset_cuda_mtp_head(st);
  const auto h = st.hidden_size, q = st.head_count * st.head_dim, kv = st.kv_head_count * st.head_dim;

  // A full 4k prompt can coexist with the target model only on a tight
  // 10-GiB device when the MTP prefix does not allocate every intermediate for
  // all rows at once. Reuse the normal one-row CUDA path for long prefixes;
  // this preserves exact causal KV semantics while bounding temporary memory.
  // The target prefill workspace is released by the session before this
  // function is called, leaving enough headroom for a 4k batched prefix on
  // the 10-GiB CMP 90HX. Keep a finite cap so much longer prompts retain the
  // bounded scalar fallback.
  constexpr std::uint64_t kBatchedPrefixMax = 8192;
  if (batch > kBatchedPrefixMax) {
    const auto row_bytes = static_cast<std::size_t>(h) * sizeof(float);
    cubulate::cuda::DeviceBuffer row_embedding(row_bytes, dev);
    cubulate::cuda::DeviceBuffer row_target_hidden(row_bytes, dev);
    const auto capacity = std::max<std::uint64_t>(batch + 256, 4096);
    st.context_capacity = capacity;
    st.key_cache = std::make_unique<cubulate::cuda::DeviceBuffer>(
        static_cast<std::size_t>(capacity * kv) * sizeof(float), dev);
    st.value_cache = std::make_unique<cubulate::cuda::DeviceBuffer>(
        static_cast<std::size_t>(capacity * kv) * sizeof(float), dev);
    st.scores = std::make_unique<cubulate::cuda::DeviceBuffer>(
        static_cast<std::size_t>(st.head_count * capacity) * sizeof(float), dev);
    st.weights = std::make_unique<cubulate::cuda::DeviceBuffer>(
        static_cast<std::size_t>(st.head_count * capacity) * sizeof(float), dev);
    for (std::uint64_t row = 0; row < batch; ++row) {
      DeviceGuard guard(dev);
      check_cuda(cudaMemcpyAsync(
                     row_embedding.data(),
                     static_cast<const unsigned char*>(embeddings.data()) + row * row_bytes,
                     row_bytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread),
                 "MTP scalar prefix embedding copy");
      check_cuda(cudaMemcpyAsync(
                     row_target_hidden.data(),
                     static_cast<const unsigned char*>(target_hidden.data()) + row * row_bytes,
                     row_bytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread),
                 "MTP scalar prefix hidden copy");
      run_cuda_mtp_head(st, row_embedding, row_target_hidden, position_start + row, dev);
    }
    return;
  }
  const auto intermediate = st.gate_proj->size_bytes() / sizeof(float) / h;
  auto make = [&](std::unique_ptr<cubulate::cuda::DeviceBuffer>& p, std::size_t elements) {
    if (!p || p->size_bytes() < elements * sizeof(float) || p->device_index() != dev)
      p = std::make_unique<cubulate::cuda::DeviceBuffer>(elements * sizeof(float), dev);
  };
  make(st.embedding_norm, batch * h); make(st.hidden_norm, batch * h); make(st.concat, batch * 2 * h);
  make(st.fc_output, batch * h); make(st.residual, batch * h); make(st.input_norm, batch * h);
  make(st.qkv_q, batch * 2 * q); make(st.qkv_k, batch * kv); make(st.qkv_v, batch * kv);
  make(st.query, batch * q); make(st.q_gate, batch * q); make(st.context, batch * q);
  make(st.projected, batch * h); make(st.post_norm, batch * h);
  make(st.gate, batch * intermediate); make(st.up, batch * intermediate);
  make(st.silu, batch * intermediate); make(st.down, batch * h);
  make(st.output, batch * h); make(st.hidden_buffer, h);
  const auto required_capacity = batch + 256;
  if (!st.key_cache || !st.value_cache || st.context_capacity < required_capacity) {
    // Reserve a small decode runway in addition to the prompt prefix. This
    // avoids a second large allocation on the first generated tokens while
    // keeping the MTP cache bounded on 10 GiB devices.
    std::uint64_t capacity = st.context_capacity ? st.context_capacity : (batch + 256);
    while (capacity < required_capacity) capacity *= 2;
    st.key_cache = std::make_unique<cubulate::cuda::DeviceBuffer>(capacity * kv * sizeof(float), dev);
    st.value_cache = std::make_unique<cubulate::cuda::DeviceBuffer>(capacity * kv * sizeof(float), dev);
    st.context_capacity = capacity;
  }
  (void)cubulate::cuda::rms_norm_f32_batched_device_into(
      embeddings,
      *st.pre_fc_norm_embedding, *st.embedding_norm, batch, h, 1e-6F);
  (void)cubulate::cuda::rms_norm_f32_batched_device_into(
      target_hidden, *st.pre_fc_norm_hidden, *st.hidden_norm, batch, h, 1e-6F);
  {
    DeviceGuard guard(dev);
    check_cuda(cudaMemcpy2DAsync(st.concat->data(), 2 * bytes, st.embedding_norm->data(), bytes,
                                 bytes, batch, cudaMemcpyDeviceToDevice, cudaStreamPerThread),
               "MTP batched concat embedding copy");
    check_cuda(cudaMemcpy2DAsync(static_cast<char*>(st.concat->data()) + bytes, 2 * bytes,
                                 st.hidden_norm->data(), bytes, bytes, batch,
                                 cudaMemcpyDeviceToDevice, cudaStreamPerThread),
               "MTP batched concat hidden copy");
  }
  matmul_rows(*st.fc, h, 2 * h, *st.concat, batch, *st.fc_output, dev);
  copy_device(*st.fc_output, *st.residual, static_cast<std::size_t>(batch) * bytes, dev);
  (void)cubulate::cuda::rms_norm_f32_batched_device_into(
      *st.fc_output, *st.input_layernorm, *st.input_norm, batch, h, 1e-6F);
  matmul_rows(*st.q_proj, 2 * q, h, *st.input_norm, batch, *st.qkv_q, dev);
  matmul_rows(*st.k_proj, kv, h, *st.input_norm, batch, *st.qkv_k, dev);
  matmul_rows(*st.v_proj, kv, h, *st.input_norm, batch, *st.qkv_v, dev);
  cubulate::cuda::deinterleave_q_gate_f32_device_into(
      *st.qkv_q, *st.query, *st.q_gate, batch, st.head_count, st.head_dim);
  (void)cubulate::cuda::rms_norm_f32_headwise_inplace_device_into(
      *st.query, *st.q_norm, batch, st.head_count, st.head_dim, 1e-6F);
  (void)cubulate::cuda::rms_norm_f32_headwise_inplace_device_into(
      *st.qkv_k, *st.k_norm, batch, st.kv_head_count, st.head_dim, 1e-6F);
  (void)cubulate::cuda::rotary_embedding_f32_inplace_imrope_device_into(
      *st.query, batch, st.head_count, st.head_dim, st.rope_dimension, position_start,
      st.rope_frequency_base, st.rope_sections);
  (void)cubulate::cuda::rotary_embedding_f32_inplace_imrope_device_into(
      *st.qkv_k, batch, st.kv_head_count, st.head_dim, st.rope_dimension, position_start,
      st.rope_frequency_base, st.rope_sections);
  copy_device(*st.qkv_k, *st.key_cache, static_cast<std::size_t>(batch * kv) * sizeof(float), dev);
  copy_device(*st.qkv_v, *st.value_cache, static_cast<std::size_t>(batch * kv) * sizeof(float), dev);
  (void)cubulate::cuda::attention_causal_f32_batched_device_into(
      *st.query, *st.qkv_k, *st.qkv_v, *st.context, batch, st.head_dim, st.head_count,
      st.kv_head_count, 1.0F / std::sqrt(static_cast<float>(st.head_dim)));
  (void)cubulate::cuda::sigmoid_multiply_f32_batched_device_into(
      *st.q_gate, *st.context, *st.context, batch, q);
  matmul_rows(*st.o_proj, h, q, *st.context, batch, *st.projected, dev);
  // Reuse the residual buffer after the attention projection; this keeps the
  // peak MTP prompt workspace bounded on 10 GiB devices.
  (void)cubulate::cuda::add_f32_batched_device_into(
      *st.residual, *st.projected, *st.residual, batch, h);
  (void)cubulate::cuda::rms_norm_f32_batched_device_into(
      *st.residual, *st.post_attention_layernorm, *st.post_norm, batch, h, 1e-6F);
  matmul_rows(*st.gate_proj, intermediate, h, *st.post_norm, batch, *st.gate, dev);
  matmul_rows(*st.up_proj, intermediate, h, *st.post_norm, batch, *st.up, dev);
  (void)cubulate::cuda::silu_gate_f32_batched_device_into(
      *st.gate, *st.up, *st.gate, batch, intermediate);
  matmul_rows(*st.down_proj, h, intermediate, *st.gate, batch, *st.down, dev);
  (void)cubulate::cuda::add_f32_batched_device_into(*st.residual, *st.down, *st.output, batch, h);
  (void)cubulate::cuda::rms_norm_f32_batched_device_into(*st.output, *st.norm, *st.output, batch, h, 1e-6F);
  {
    DeviceGuard guard(dev);
    check_cuda(cudaMemcpyAsync(st.hidden_buffer->data(),
                               static_cast<const char*>(st.output->data()) +
                                   static_cast<std::size_t>(batch - 1) * bytes,
                               bytes, cudaMemcpyDeviceToDevice, cudaStreamPerThread),
               "MTP batched final hidden copy");
  }
  st.cache_tokens = static_cast<std::size_t>(batch);
}
}  // namespace cubulate::runtime
