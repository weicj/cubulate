#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cubulate/cuda/timing.hpp"
#include "cubulate/gguf/reader.hpp"
#include "cubulate/gguf/quantization.hpp"
#include "cubulate/runtime/cuda_session_layer_block.hpp"

namespace {

void write_le_u16(std::vector<std::uint8_t>& bytes, std::size_t offset, std::uint16_t value) {
  bytes.at(offset) = static_cast<std::uint8_t>(value & 0xFFU);
  bytes.at(offset + 1) = static_cast<std::uint8_t>((value >> 8U) & 0xFFU);
}

void expect(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void expect_throws(const char* label, const auto& callable) {
  try {
    callable();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error(std::string("expected failure: ") + label);
}

std::vector<std::uint8_t> repeat_block(const std::vector<std::uint8_t>& block, std::size_t repeat) {
  std::vector<std::uint8_t> bytes(block.size() * repeat);
  for (std::size_t i = 0; i < repeat; ++i) {
    std::copy(block.begin(), block.end(),
              bytes.begin() + static_cast<std::ptrdiff_t>(i * block.size()));
  }
  return bytes;
}

std::vector<std::uint8_t> q4_k_sample_block() {
  std::vector<std::uint8_t> bytes(144);
  write_le_u16(bytes, 0, 0x3C00);
  write_le_u16(bytes, 2, 0x0000);
  bytes[4] = 1;
  bytes[16] = 0x01;
  bytes[17] = 0x02;
  bytes[18] = 0x03;
  bytes[19] = 0x04;
  return bytes;
}

std::vector<std::uint8_t> q5_k_sample_block() {
  std::vector<std::uint8_t> bytes(176);
  write_le_u16(bytes, 0, 0x3C00);
  write_le_u16(bytes, 2, 0x0000);
  bytes[4] = 1;
  bytes[16] = 0x01;
  bytes[48] = 0x01;
  bytes[49] = 0x02;
  bytes[50] = 0x03;
  bytes[51] = 0x04;
  return bytes;
}

std::vector<std::uint8_t> q6_k_sample_block() {
  std::vector<std::uint8_t> bytes(210);
  bytes[0] = 0x10;
  bytes[1] = 0x2F;
  bytes[32] = 0x13;
  bytes[64] = 0x52;
  bytes[96] = 0x80;
  bytes[128] = 0x4B;
  bytes[192] = 2;
  bytes[194] = 3;
  bytes[196] = static_cast<std::uint8_t>(-1);
  bytes[198] = 4;
  write_le_u16(bytes, 208, 0x3C00);
  return bytes;
}

std::vector<float> make_conv_weight(std::size_t hidden_size, std::size_t kernel_size) {
  std::vector<float> weight(hidden_size * kernel_size);
  for (std::size_t channel = 0; channel < hidden_size; ++channel) {
    for (std::size_t k = 0; k < kernel_size; ++k) {
      weight[channel * kernel_size + k] = static_cast<float>((channel + 1) * (k + 1)) * 0.03125F;
    }
  }
  return weight;
}

std::vector<std::uint8_t> float_bytes(const std::vector<float>& values) {
  std::vector<std::uint8_t> bytes(values.size() * sizeof(float));
  const auto* raw = reinterpret_cast<const std::uint8_t*>(values.data());
  std::copy(raw, raw + bytes.size(), bytes.begin());
  return bytes;
}

template <typename T>
void write_pod(std::ostream& output, T value) {
  output.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

void write_string(std::ostream& output, const std::string& value) {
  write_pod<std::uint64_t>(output, value.size());
  output.write(value.data(), static_cast<std::streamsize>(value.size()));
}

void write_alignment_padding(std::ostream& output, std::uint64_t alignment) {
  const auto position = static_cast<std::uint64_t>(output.tellp());
  const auto remainder = position % alignment;
  if (remainder == 0) {
    return;
  }
  const auto padding = alignment - remainder;
  for (std::uint64_t i = 0; i < padding; ++i) {
    output.put('\0');
  }
}

std::filesystem::path unique_temp_path(const std::string& stem) {
  const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
  return std::filesystem::temp_directory_path() / (stem + "_" + std::to_string(now) + ".gguf");
}

struct TensorFixtureSpec {
  std::string name;
  std::uint32_t ggml_type{};
  std::vector<std::uint64_t> dimensions;
  std::vector<std::uint8_t> payload;
};

struct ScopedFixtureFile {
  std::filesystem::path path;

  ScopedFixtureFile() = default;
  explicit ScopedFixtureFile(std::filesystem::path value) : path(std::move(value)) {}
  ScopedFixtureFile(const ScopedFixtureFile&) = delete;
  ScopedFixtureFile& operator=(const ScopedFixtureFile&) = delete;
  ScopedFixtureFile(ScopedFixtureFile&& other) noexcept : path(std::move(other.path)) {}
  ScopedFixtureFile& operator=(ScopedFixtureFile&& other) noexcept {
    if (this != &other) {
      cleanup();
      path = std::move(other.path);
    }
    return *this;
  }
  ~ScopedFixtureFile() { cleanup(); }

 private:
  void cleanup() noexcept {
    if (path.empty()) {
      return;
    }
    std::error_code error;
    std::filesystem::remove(path, error);
  }
};

TensorFixtureSpec make_int8_ffn_tensor_spec(const std::string& name, std::uint32_t ggml_type,
                                            std::vector<std::uint64_t> dimensions) {
  TensorFixtureSpec spec;
  spec.name = name;
  spec.ggml_type = ggml_type;
  spec.dimensions = std::move(dimensions);
  const auto element_count = cubulate::gguf::tensor_element_count(spec.dimensions, spec.name);
  switch (ggml_type) {
    case 12:
      spec.payload = repeat_block(q4_k_sample_block(), static_cast<std::size_t>(element_count / 256));
      break;
    case 13:
      spec.payload = repeat_block(q5_k_sample_block(), static_cast<std::size_t>(element_count / 256));
      break;
    case 14:
      spec.payload = repeat_block(q6_k_sample_block(), static_cast<std::size_t>(element_count / 256));
      break;
    default:
      throw std::runtime_error("unsupported INT8 FFN fixture tensor type");
  }
  return spec;
}

void write_metadata_string(std::ostream& output, const std::string& key, const std::string& value) {
  write_string(output, key);
  write_pod<std::uint32_t>(output, 8);
  write_string(output, value);
}

void write_metadata_u32(std::ostream& output, const std::string& key, std::uint32_t value) {
  write_string(output, key);
  write_pod<std::uint32_t>(output, 4);
  write_pod<std::uint32_t>(output, value);
}

void write_tensor_info(std::ostream& output, const TensorFixtureSpec& tensor,
                       std::uint64_t data_offset) {
  write_string(output, tensor.name);
  write_pod<std::uint32_t>(output, static_cast<std::uint32_t>(tensor.dimensions.size()));
  for (const auto dimension : tensor.dimensions) {
    write_pod<std::uint64_t>(output, dimension);
  }
  write_pod<std::uint32_t>(output, tensor.ggml_type);
  write_pod<std::uint64_t>(output, data_offset);
}

ScopedFixtureFile write_int8_ffn_fixture(const std::string& stem) {
  const auto path = unique_temp_path(stem);
  std::ofstream output(path, std::ios::binary);
  if (!output) {
    throw std::runtime_error("failed to create temporary INT8 FFN fixture");
  }

  const std::vector<TensorFixtureSpec> tensors{
      make_int8_ffn_tensor_spec("blk.0.attn_q.weight", 13, {64, 16}),
      make_int8_ffn_tensor_spec("blk.0.attn_k.weight", 13, {64, 8}),
      make_int8_ffn_tensor_spec("blk.0.attn_v.weight", 13, {64, 8}),
      make_int8_ffn_tensor_spec("blk.0.attn_output.weight", 13, {16, 64}),
      make_int8_ffn_tensor_spec("blk.0.ffn_gate.weight", 13, {64, 8}),
      make_int8_ffn_tensor_spec("blk.0.ffn_up.weight", 14, {64, 8}),
      make_int8_ffn_tensor_spec("blk.0.ffn_down.weight", 12, {8, 64}),
      make_int8_ffn_tensor_spec("output.weight", 14, {64, 8}),
  };

  output.write("GGUF", 4);
  write_pod<std::uint32_t>(output, 3);
  write_pod<std::uint64_t>(output, tensors.size());
  write_pod<std::uint64_t>(output, 3);
  write_metadata_string(output, "general.architecture", "fixture");
  write_metadata_u32(output, "general.alignment", 64);
  write_metadata_u32(output, "fixture.block_count", 1);

  std::uint64_t data_offset = 0;
  for (const auto& tensor : tensors) {
    write_tensor_info(output, tensor, data_offset);
    data_offset += tensor.payload.size();
  }

  write_alignment_padding(output, 64);
  for (const auto& tensor : tensors) {
    output.write(reinterpret_cast<const char*>(tensor.payload.data()),
                 static_cast<std::streamsize>(tensor.payload.size()));
  }

  return ScopedFixtureFile(path);
}

cubulate::runtime::LoadedCudaTensor make_tensor(const std::string& name, const std::string& type_name,
                                            const std::vector<std::uint64_t>& dimensions,
                                            const std::vector<std::uint8_t>& encoded) {
  cubulate::runtime::LoadedCudaTensor tensor;
  tensor.plan.name = name;
  tensor.plan.type_name = type_name;
  tensor.plan.dimensions = dimensions;
  tensor.plan.planned_size = encoded.size();
  tensor.plan.physical_size = encoded.size();
  tensor.plan.logical_size = encoded.size();
  tensor.plan.gpu_resident = true;
  tensor.stats.uploaded_bytes = encoded.size();
  tensor.buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(encoded.size(), 0);
  tensor.buffer->copy_from_host(encoded.data(), encoded.size());
  return tensor;
}

cubulate::runtime::LoadedCudaTensor make_f32_tensor(const std::string& name,
                                                const std::vector<float>& values) {
  cubulate::runtime::LoadedCudaTensor tensor;
  tensor.plan.name = name;
  tensor.plan.type_name = "F32";
  tensor.plan.dimensions = {static_cast<std::uint64_t>(values.size())};
  tensor.plan.planned_size = values.size() * sizeof(float);
  tensor.plan.physical_size = tensor.plan.planned_size;
  tensor.plan.logical_size = tensor.plan.planned_size;
  tensor.plan.gpu_resident = true;
  tensor.stats.uploaded_bytes = tensor.plan.planned_size;
  tensor.buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(tensor.plan.planned_size, 0);
  tensor.buffer->copy_from_host(values.data(), tensor.plan.planned_size);
  return tensor;
}

void add_binding(cubulate::runtime::LoadedCudaModel& model, std::size_t loaded_index,
                 std::size_t catalog_index, std::uint64_t layer_index, const std::string& role) {
  const auto& tensor = model.loaded_tensors.at(loaded_index);
  cubulate::runtime::WeightBindingEntry binding;
  binding.catalog_index = catalog_index;
  binding.name = tensor.plan.name;
  binding.type_name = tensor.plan.type_name;
  binding.dimensions = tensor.plan.dimensions;
  binding.layer_index = layer_index;
  binding.role = role;
  binding.planned_bytes = tensor.plan.planned_size;
  binding.cuda_resident = true;
  binding.bound = true;
  binding.loaded_tensor_index = loaded_index;
  binding.device_index = 0;
  binding.buffer_bytes = tensor.buffer->size_bytes();
  binding.uploaded_bytes = tensor.stats.uploaded_bytes;
  model.weight_bindings.entries.push_back(binding);
  model.weight_bindings.name_to_binding.emplace(binding.name,
                                                model.weight_bindings.entries.size() - 1);
  ++model.weight_bindings.bound_weight_count;
}

cubulate::runtime::LoadedCudaModel make_loaded_model(std::size_t layer_count = 1,
                                                 bool use_post_attention_norm = false) {
  cubulate::runtime::LoadedCudaModel model;
  model.options.device_index = 0;
  model.plan.architecture = "lfm2";
  model.plan.block_count_key = "lfm2.block_count";
  model.plan.block_count = layer_count;
  model.plan.block_count_ready = layer_count != 0;
  std::vector<float> attn_norm(64, 1.0F);
  std::vector<float> ffn_norm(64);
  std::vector<float> post_attention_norm(64);
  for (std::size_t i = 0; i < ffn_norm.size(); ++i) {
    ffn_norm[i] = 1.25F - static_cast<float>(i % 9) * 0.03125F;
    post_attention_norm[i] = 1.0F + static_cast<float>((i + 1) % 5) * 0.03125F;
  }

  model.loaded_tensors.push_back(
      make_tensor("token_embd.weight", "Q5_K", {64, 8}, repeat_block(q5_k_sample_block(), 2)));
  for (std::size_t layer_index = 0; layer_index < layer_count; ++layer_index) {
    const auto prefix = "blk." + std::to_string(layer_index) + ".";
    model.loaded_tensors.push_back(make_f32_tensor(prefix + "attn_norm.weight", attn_norm));
    model.loaded_tensors.push_back(make_tensor(prefix + "attn_q.weight", "Q5_K", {64, 16},
                                               repeat_block(q5_k_sample_block(), 4)));
    model.loaded_tensors.push_back(make_tensor(prefix + "attn_k.weight", "Q5_K", {64, 8},
                                               repeat_block(q5_k_sample_block(), 2)));
    model.loaded_tensors.push_back(make_tensor(prefix + "attn_v.weight", "Q5_K", {64, 8},
                                               repeat_block(q5_k_sample_block(), 2)));
    model.loaded_tensors.push_back(make_tensor(prefix + "attn_output.weight", "Q5_K", {16, 64},
                                               repeat_block(q5_k_sample_block(), 4)));
    if (use_post_attention_norm) {
      model.loaded_tensors.push_back(
          make_f32_tensor(prefix + "post_attention_norm.weight", post_attention_norm));
    } else {
      model.loaded_tensors.push_back(make_f32_tensor(prefix + "ffn_norm.weight", ffn_norm));
    }
    model.loaded_tensors.push_back(make_tensor(prefix + "ffn_gate.weight", "Q5_K", {64, 8},
                                               repeat_block(q5_k_sample_block(), 2)));
    model.loaded_tensors.push_back(make_tensor(prefix + "ffn_up.weight", "Q6_K", {64, 8},
                                               repeat_block(q6_k_sample_block(), 2)));
    model.loaded_tensors.push_back(make_tensor(prefix + "ffn_down.weight", "Q4_K", {8, 64},
                                               repeat_block(q4_k_sample_block(), 2)));
    model.loaded_tensors.push_back(make_tensor(prefix + "shortconv.in_proj.weight", "Q5_K",
                                               {64, 192},
                                               repeat_block(q5_k_sample_block(), 48)));
    model.loaded_tensors.push_back(make_tensor(prefix + "shortconv.conv.weight", "F32", {3, 64},
                                               float_bytes(make_conv_weight(64, 3))));
    model.loaded_tensors.push_back(make_tensor(prefix + "shortconv.out_proj.weight", "Q5_K",
                                               {64, 64},
                                               repeat_block(q5_k_sample_block(), 16)));
  }
  model.loaded_tensors.push_back(
      make_tensor("output.weight", "Q6_K", {64, 8}, repeat_block(q6_k_sample_block(), 2)));

  std::size_t catalog_index = 0;
  std::size_t loaded_index = 1;
  for (std::uint64_t layer_index = 0; layer_index < layer_count; ++layer_index) {
    add_binding(model, loaded_index++, catalog_index++, layer_index, "attn_norm.weight");
    add_binding(model, loaded_index++, catalog_index++, layer_index, "attn_q.weight");
    add_binding(model, loaded_index++, catalog_index++, layer_index, "attn_k.weight");
    add_binding(model, loaded_index++, catalog_index++, layer_index, "attn_v.weight");
    add_binding(model, loaded_index++, catalog_index++, layer_index, "attn_output.weight");
    add_binding(model, loaded_index++, catalog_index++, layer_index,
                use_post_attention_norm ? "post_attention_norm.weight" : "ffn_norm.weight");
    add_binding(model, loaded_index++, catalog_index++, layer_index, "ffn_gate.weight");
    add_binding(model, loaded_index++, catalog_index++, layer_index, "ffn_up.weight");
    add_binding(model, loaded_index++, catalog_index++, layer_index, "ffn_down.weight");
    add_binding(model, loaded_index++, catalog_index++, layer_index, "shortconv.in_proj.weight");
    add_binding(model, loaded_index++, catalog_index++, layer_index, "shortconv.conv.weight");
    add_binding(model, loaded_index++, catalog_index++, layer_index, "shortconv.out_proj.weight");
  }
  return model;
}

cubulate::runtime::AllocatedCudaKvCache make_kv_cache(std::size_t layer_count = 1,
                                                  std::uint64_t bytes_per_element =
                                                      sizeof(float)) {
  cubulate::runtime::AllocatedCudaKvCache cache;
  cache.options.device_index = 0;
  cache.plan.plan_ready = true;
  cache.plan.layer_count = layer_count;
  cache.plan.context_length = 4;
  cache.plan.model_context_length = 4;
  cache.plan.embedding_length = 16;
  cache.plan.head_count = 4;
  cache.plan.head_dim = 4;
  cache.plan.bytes_per_element = bytes_per_element;

  for (std::size_t layer_index = 0; layer_index < layer_count; ++layer_index) {
    cubulate::runtime::CudaKvCacheLayer layer;
    layer.plan.layer_index = static_cast<std::uint64_t>(layer_index);
    layer.plan.kv_head_count = 2;
    layer.plan.head_dim = cache.plan.head_dim;
    layer.plan.key_bytes = 4 * 8 * bytes_per_element;
    layer.plan.value_bytes = 4 * 8 * bytes_per_element;
    layer.plan.total_bytes = layer.plan.key_bytes + layer.plan.value_bytes;
    layer.key_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
        static_cast<std::size_t>(layer.plan.key_bytes), 0);
    layer.value_buffer = std::make_unique<cubulate::cuda::DeviceBuffer>(
        static_cast<std::size_t>(layer.plan.value_bytes), 0);
    layer.key_buffer->fill_zero();
    layer.value_buffer->fill_zero();

    cache.plan.layers.push_back(layer.plan);
    cache.plan.kv_head_count_total += layer.plan.kv_head_count;
    cache.plan.key_bytes_total += layer.plan.key_bytes;
    cache.plan.value_bytes_total += layer.plan.value_bytes;
    cache.plan.kv_bytes_total += layer.plan.total_bytes;
    cache.stats.key_bytes_total += layer.plan.key_bytes;
    cache.stats.value_bytes_total += layer.plan.value_bytes;
    cache.stats.kv_bytes_total += layer.plan.total_bytes;
    cache.layers.push_back(std::move(layer));
  }
  cache.stats.layer_count = layer_count;
  return cache;
}

cubulate::cuda::DeviceBuffer make_residual(std::size_t hidden_size) {
  std::vector<float> input(hidden_size);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>((i % 17) + 1) / 17.0F;
  }
  cubulate::cuda::DeviceBuffer buffer(input.size() * sizeof(float), 0);
  buffer.copy_from_host(input.data(), input.size() * sizeof(float));
  return buffer;
}

cubulate::runtime::PreparedCudaSession make_session_with_options(
    std::size_t layer_count, std::uint64_t bytes_per_element, bool use_post_attention_norm) {
  cubulate::runtime::PreparedCudaSession session;
  session.model = make_loaded_model(layer_count, use_post_attention_norm);
  session.options.load_options.device_index = 0;
  session.kv_cache = make_kv_cache(layer_count, bytes_per_element);
  session.encoded_prompt.token_ids = {7};
  session.encoded_prompt.prompt_bytes = 5;
  session.encoded_prompt.encoding_kind = "test";
  session.layer_block_runner = std::make_unique<cubulate::runtime::CudaLayerBlockRunner>(session.model);
  return session;
}

cubulate::runtime::PreparedCudaSession make_session(std::size_t layer_count = 1,
                                                std::uint64_t bytes_per_element =
                                                    sizeof(float)) {
  return make_session_with_options(layer_count, bytes_per_element, false);
}

cubulate::runtime::PreparedCudaSession make_session_with_post_attention_norm(
    std::size_t layer_count = 1, std::uint64_t bytes_per_element = sizeof(float)) {
  return make_session_with_options(layer_count, bytes_per_element, true);
}

struct SessionWithInt8Fixture {
  ScopedFixtureFile fixture;
  cubulate::runtime::PreparedCudaSession session;
};

SessionWithInt8Fixture make_session_with_int8_fixture(std::size_t layer_count = 1,
                                                      std::uint64_t bytes_per_element =
                                                          sizeof(float)) {
  SessionWithInt8Fixture result;
  result.fixture = write_int8_ffn_fixture("nexallm_cuda_session_int8_ffn");
  result.session = make_session(layer_count, bytes_per_element);
  result.session.options.model_path = result.fixture.path.string();
  result.session.model.plan.path = result.fixture.path.string();
  cubulate::gguf::Reader reader;
  result.session.model.catalog = cubulate::runtime::build_tensor_catalog(reader.read(result.fixture.path));
  return result;
}

SessionWithInt8Fixture make_session_with_post_attention_norm_int8_fixture(
    std::size_t layer_count = 1, std::uint64_t bytes_per_element = sizeof(float)) {
  SessionWithInt8Fixture result;
  result.fixture = write_int8_ffn_fixture("nexallm_cuda_session_int8_ffn");
  result.session = make_session_with_post_attention_norm(layer_count, bytes_per_element);
  result.session.options.model_path = result.fixture.path.string();
  result.session.model.plan.path = result.fixture.path.string();
  cubulate::gguf::Reader reader;
  result.session.model.catalog = cubulate::runtime::build_tensor_catalog(reader.read(result.fixture.path));
  return result;
}

void test_session_runner_reuses_int8_attention_output_weights_across_executor_variants() {
  auto scoped = make_session_with_int8_fixture();
  auto& runner = *scoped.session.layer_block_runner;

  cubulate::runtime::CudaInt8AttentionOutputOptions first_options;
  first_options.layer_index = 0;
  auto& first_executor = runner.int8_attention_output_executor(first_options);
  expect(first_executor.attention_q_size() == 16, "unexpected INT8 attention output q size");

  const auto first_stats = runner.stats();
  expect(first_stats.cached_executor_count == 1, "expected one cached INT8 attention output executor");
  expect(first_stats.executor_create_count == 1, "expected one INT8 attention output executor create");
  expect(first_stats.executor_hit_count == 0, "unexpected first INT8 attention output executor hit");
  expect(first_stats.cached_int8_weight_count == 1, "expected one cached INT8 attention output weight");
  expect(first_stats.int8_weight_create_count == 1, "expected one INT8 attention output weight create");
  expect(first_stats.int8_weight_hit_count == 0, "unexpected first INT8 attention output weight hit");

  cubulate::runtime::CudaInt8AttentionOutputOptions second_options = first_options;
  second_options.attention_q_size = 16;
  auto& second_executor = runner.int8_attention_output_executor(second_options);
  expect(&first_executor != &second_executor,
         "expected a distinct INT8 attention output executor variant");

  const auto second_stats = runner.stats();
  expect(second_stats.cached_executor_count == 2,
         "expected two cached INT8 attention output executors");
  expect(second_stats.executor_create_count == 2,
         "expected two INT8 attention output executor creates");
  expect(second_stats.executor_hit_count == 0,
         "unexpected INT8 attention output executor cache hit");
  expect(second_stats.cached_int8_weight_count == 1,
         "expected one cached INT8 attention output weight after reuse");
  expect(second_stats.int8_weight_create_count == 1,
         "expected stable INT8 attention output weight create count");
  expect(second_stats.int8_weight_hit_count == 1,
         "expected one INT8 attention output weight cache hit");
}

void test_session_runner_reuses_int8_attention_qkv_weights_across_executor_variants() {
  auto scoped = make_session_with_int8_fixture();
  auto& runner = *scoped.session.layer_block_runner;

  cubulate::runtime::CudaInt8AttentionQkvOptions first_options;
  first_options.layer_index = 0;
  auto& first_executor = runner.int8_attention_qkv_executor(first_options);
  expect(first_executor.attention_q_size() == 16, "unexpected INT8 attention QKV q size");
  expect(first_executor.attention_kv_size() == 8, "unexpected INT8 attention QKV kv size");

  const auto first_stats = runner.stats();
  expect(first_stats.cached_executor_count == 1, "expected one cached INT8 attention QKV executor");
  expect(first_stats.executor_create_count == 1, "expected one INT8 attention QKV executor create");
  expect(first_stats.executor_hit_count == 0, "unexpected first INT8 attention QKV executor hit");
  expect(first_stats.cached_int8_weight_count == 3, "expected three cached INT8 attention QKV weights");
  expect(first_stats.int8_weight_create_count == 3, "expected three INT8 attention QKV weight creates");
  expect(first_stats.int8_weight_hit_count == 0, "unexpected first INT8 attention QKV weight hit");

  cubulate::runtime::CudaInt8AttentionQkvOptions second_options = first_options;
  second_options.attention_q_effective_size = 16;
  auto& second_executor = runner.int8_attention_qkv_executor(second_options);
  expect(&first_executor != &second_executor,
         "expected a distinct INT8 attention QKV executor variant");

  const auto second_stats = runner.stats();
  expect(second_stats.cached_executor_count == 2,
         "expected two cached INT8 attention QKV executors");
  expect(second_stats.executor_create_count == 2,
         "expected two INT8 attention QKV executor creates");
  expect(second_stats.executor_hit_count == 0,
         "unexpected INT8 attention QKV executor cache hit");
  expect(second_stats.cached_int8_weight_count == 3,
         "expected three cached INT8 attention QKV weights after reuse");
  expect(second_stats.int8_weight_create_count == 3,
         "expected stable INT8 attention QKV weight create count");
  expect(second_stats.int8_weight_hit_count == 3,
         "expected three INT8 attention QKV weight cache hits");
}

void test_session_ffn_block_uses_runner_cache() {
  auto session = make_session();
  auto residual = make_residual(64);
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);

  cubulate::runtime::CudaSessionFfnBlockOptions options;
  options.block_options.layer_index = 0;

  const auto first =
      cubulate::runtime::compute_cuda_session_ffn_block(session, options, residual, output);
  expect(first.block.hidden_size == 64, "unexpected hidden size");
  expect(first.block.ffn_intermediate_size == 8, "unexpected intermediate size");
  expect(first.block.workspace_allocation_count == 1, "expected one workspace allocation");
  expect(first.runner_stats.cached_executor_count == 1, "expected one cached executor");
  expect(first.runner_stats.executor_create_count == 1, "expected one executor create");
  expect(first.runner_stats.executor_hit_count == 0, "unexpected first cache hit");

  const auto second =
      cubulate::runtime::compute_cuda_session_ffn_block(session, options, residual, output);
  expect(second.block.workspace_allocation_count == 1, "workspace should stay allocated once");
  expect(second.runner_stats.cached_executor_count == 1, "cache size should remain one");
  expect(second.runner_stats.executor_create_count == 1, "runner should not create again");
  expect(second.runner_stats.executor_hit_count == 1, "expected one cache hit");
}

void test_session_ffn_block_validation_errors() {
  auto session = make_session();
  auto residual = make_residual(64);
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);
  cubulate::runtime::CudaSessionFfnBlockOptions options;
  options.block_options.layer_index = 0;

  session.encoded_prompt.token_ids.clear();
  expect_throws("missing prompt tokens", [&]() {
    (void)cubulate::runtime::compute_cuda_session_ffn_block(session, options, residual, output);
  });

  session = make_session();
  session.layer_block_runner.reset();
  expect_throws("missing layer runner", [&]() {
    (void)cubulate::runtime::compute_cuda_session_ffn_block(session, options, residual, output);
  });
}

void test_session_token_ffn_block_uses_prompt_embedding() {
  auto session = make_session();
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);

  cubulate::runtime::CudaSessionTokenFfnBlockOptions options;
  options.ffn_block_options.block_options.layer_index = 0;

  const auto first = cubulate::runtime::compute_cuda_session_token_ffn_block(session, options, output);
  expect(first.prompt_token_index == 0, "unexpected prompt token index");
  expect(first.prompt_token_id == 7, "unexpected prompt token id");
  expect(first.hidden.embedding_tensor_name == "token_embd.weight", "unexpected embedding tensor");
  expect(first.hidden.token_id == 7, "unexpected hidden token id");
  expect(first.hidden.hidden_size == 64, "unexpected hidden size");
  expect(first.hidden.vocab_size == 8, "unexpected vocab size");
  expect(first.hidden.hidden.output_count == 64, "unexpected hidden output count");
  expect(first.ffn_block.block.hidden_size == 64, "unexpected block hidden size");
  expect(first.ffn_block.runner_stats.cached_executor_count == 1, "expected cached executor");
  expect(first.ffn_block.runner_stats.executor_create_count == 1, "expected executor create");
  expect(first.ffn_block.runner_stats.executor_hit_count == 0, "unexpected first cache hit");

  const auto second = cubulate::runtime::compute_cuda_session_token_ffn_block(session, options, output);
  expect(second.ffn_block.block.workspace_allocation_count == 1, "workspace should be reused");
  expect(second.ffn_block.runner_stats.cached_executor_count == 1, "cache size should remain one");
  expect(second.ffn_block.runner_stats.executor_create_count == 1,
         "runner should not create again");
  expect(second.ffn_block.runner_stats.executor_hit_count == 1, "expected one cache hit");
}

void test_session_token_ffn_block_validation_errors() {
  auto session = make_session();
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);
  cubulate::runtime::CudaSessionTokenFfnBlockOptions options;
  options.ffn_block_options.block_options.layer_index = 0;
  options.prompt_token_index = 1;
  expect_throws("bad prompt token index", [&]() {
    (void)cubulate::runtime::compute_cuda_session_token_ffn_block(session, options, output);
  });

  session = make_session();
  options.prompt_token_index = 0;
  options.embedding_tensor_name = "missing.weight";
  expect_throws("missing embedding", [&]() {
    (void)cubulate::runtime::compute_cuda_session_token_ffn_block(session, options, output);
  });
}

void test_session_shortconv_uses_runner_cache() {
  auto session = make_session();
  auto hidden = make_residual(64);

  cubulate::runtime::CudaSessionShortconvOptions options;
  options.shortconv_options.layer_index = 0;

  const auto first = cubulate::runtime::compute_cuda_session_shortconv(session, options, hidden);
  expect(first.shortconv.hidden_size == 64, "unexpected shortconv hidden size");
  expect(first.shortconv.shortconv_kernel_size == 3, "unexpected shortconv kernel");
  expect(first.shortconv.workspace_allocation_count == 1,
         "expected one shortconv workspace allocation");
  expect(first.shortconv.state_reset_count == 1, "expected initial shortconv state reset");
  expect(first.runner_stats.cached_executor_count == 1, "expected one cached shortconv executor");
  expect(first.runner_stats.executor_create_count == 1, "expected one shortconv executor create");
  expect(first.runner_stats.executor_hit_count == 0, "unexpected first shortconv cache hit");

  const auto second = cubulate::runtime::compute_cuda_session_shortconv(session, options, hidden);
  expect(second.shortconv.workspace_allocation_count == 1,
         "shortconv workspace should stay allocated once");
  expect(second.shortconv.state_reset_count == 1, "rolling shortconv should not reset state");
  expect(second.runner_stats.cached_executor_count == 1, "shortconv cache size should remain one");
  expect(second.runner_stats.executor_create_count == 1,
         "runner should not create shortconv again");
  expect(second.runner_stats.executor_hit_count == 1, "expected one shortconv cache hit");
}

void test_session_token_shortconv_uses_prompt_embedding_and_state() {
  auto session = make_session();

  cubulate::runtime::CudaSessionTokenShortconvOptions options;
  options.shortconv_options.shortconv_options.layer_index = 0;
  options.reset_state_before_run = true;

  const auto first = cubulate::runtime::compute_cuda_session_token_shortconv(session, options);
  expect(first.prompt_token_index == 0, "unexpected shortconv prompt token index");
  expect(first.prompt_token_id == 7, "unexpected shortconv prompt token id");
  expect(first.hidden.embedding_tensor_name == "token_embd.weight",
         "unexpected shortconv embedding tensor");
  expect(first.hidden.token_id == 7, "unexpected shortconv hidden token id");
  expect(first.hidden.hidden_size == 64, "unexpected shortconv hidden size");
  expect(first.hidden.vocab_size == 8, "unexpected shortconv vocab size");
  expect(first.hidden.hidden.output_count == 64, "unexpected shortconv hidden output count");
  expect(first.shortconv.shortconv.hidden_size == 64, "unexpected token shortconv hidden size");
  expect(first.shortconv.shortconv.shortconv_projection_size == 192,
         "unexpected token shortconv projection");
  expect(first.shortconv.shortconv.shortconv_kernel_size == 3,
         "unexpected token shortconv kernel");
  expect(first.shortconv.shortconv.workspace_allocation_count == 1,
         "expected token shortconv workspace allocation");
  expect(first.shortconv.shortconv.state_reset_count == 2,
         "explicit first reset should follow constructor reset");
  expect(first.shortconv.runner_stats.cached_executor_count == 1,
         "expected cached shortconv executor");
  expect(first.shortconv.runner_stats.executor_create_count == 1,
         "expected shortconv executor create");
  expect(first.shortconv.runner_stats.executor_hit_count == 0,
         "unexpected first token shortconv cache hit");

  options.reset_state_before_run = false;
  const auto rolling = cubulate::runtime::compute_cuda_session_token_shortconv(session, options);
  expect(rolling.shortconv.shortconv.workspace_allocation_count == 1,
         "token shortconv workspace should be reused");
  expect(rolling.shortconv.shortconv.state_reset_count == 2,
         "rolling token shortconv should not reset state");
  expect(rolling.shortconv.runner_stats.cached_executor_count == 1,
         "token shortconv cache size should remain one");
  expect(rolling.shortconv.runner_stats.executor_create_count == 1,
         "runner should not create token shortconv again");
  expect(rolling.shortconv.runner_stats.executor_hit_count == 1,
         "expected one token shortconv cache hit");

  options.reset_state_before_run = true;
  const auto reset = cubulate::runtime::compute_cuda_session_token_shortconv(session, options);
  expect(reset.shortconv.shortconv.workspace_allocation_count == 1,
         "reset token shortconv should keep workspace");
  expect(reset.shortconv.shortconv.state_reset_count == 3,
         "reset token shortconv should increment reset count");
  expect(reset.shortconv.runner_stats.executor_hit_count == 2,
         "expected second token shortconv cache hit");
}

void test_session_token_shortconv_validation_errors() {
  auto session = make_session();
  cubulate::runtime::CudaSessionTokenShortconvOptions options;
  options.shortconv_options.shortconv_options.layer_index = 0;
  options.prompt_token_index = 1;
  expect_throws("bad shortconv prompt token index", [&]() {
    (void)cubulate::runtime::compute_cuda_session_token_shortconv(session, options);
  });

  session = make_session();
  options.prompt_token_index = 0;
  options.embedding_tensor_name = "missing.weight";
  expect_throws("missing shortconv embedding", [&]() {
    (void)cubulate::runtime::compute_cuda_session_token_shortconv(session, options);
  });

  session = make_session();
  options.embedding_tensor_name = "token_embd.weight";
  session.layer_block_runner.reset();
  expect_throws("missing shortconv runner", [&]() {
    (void)cubulate::runtime::compute_cuda_session_token_shortconv(session, options);
  });
}

void test_session_token_ffn_logits_projects_block_output() {
  auto session = make_session();
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);

  cubulate::runtime::CudaSessionTokenFfnLogitsOptions options;
  options.token_ffn_options.ffn_block_options.block_options.layer_index = 0;
  options.logits_options.logits_limit = 4;

  const auto first = cubulate::runtime::compute_cuda_session_token_ffn_logits(session, options, output);
  expect(first.token_ffn.prompt_token_index == 0, "unexpected prompt token index");
  expect(first.token_ffn.prompt_token_id == 7, "unexpected prompt token id");
  expect(first.token_ffn.hidden.hidden_size == 64, "unexpected hidden size");
  expect(first.token_ffn.ffn_block.block.hidden_size == 64, "unexpected block hidden size");
  expect(first.logits.output_tensor_name == "output.weight", "unexpected output tensor");
  expect(first.logits.hidden_size == 64, "unexpected logits hidden size");
  expect(first.logits.logits_rows == 8, "unexpected logits rows");
  expect(first.logits.logits.output_count == 4, "unexpected logits output count");
  expect(first.token_ffn.ffn_block.runner_stats.cached_executor_count == 1,
         "expected cached executor");
  expect(first.token_ffn.ffn_block.runner_stats.executor_create_count == 1,
         "expected executor create");
  expect(first.token_ffn.ffn_block.runner_stats.executor_hit_count == 0,
         "unexpected first cache hit");

  const auto second =
      cubulate::runtime::compute_cuda_session_token_ffn_logits(session, options, output);
  expect(second.token_ffn.ffn_block.block.workspace_allocation_count == 1,
         "workspace should be reused");
  expect(second.token_ffn.ffn_block.runner_stats.cached_executor_count == 1,
         "cache size should remain one");
  expect(second.token_ffn.ffn_block.runner_stats.executor_create_count == 1,
         "runner should not create again");
  expect(second.token_ffn.ffn_block.runner_stats.executor_hit_count == 1, "expected one cache hit");
}

void test_session_token_ffn_logits_validation_errors() {
  auto session = make_session();
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);
  cubulate::runtime::CudaSessionTokenFfnLogitsOptions options;
  options.token_ffn_options.ffn_block_options.block_options.layer_index = 0;
  options.logits_options.output_tensor_name = "missing.weight";
  expect_throws("missing output tensor", [&]() {
    (void)cubulate::runtime::compute_cuda_session_token_ffn_logits(session, options, output);
  });

  session = make_session();
  options.logits_options.output_tensor_name = "output.weight";
  options.logits_options.logits_limit = 0;
  expect_throws("bad logits limit", [&]() {
    (void)cubulate::runtime::compute_cuda_session_token_ffn_logits(session, options, output);
  });
}

void test_session_token_standard_block_int8_ffn_logits_projects_block_output() {
  auto scoped = make_session_with_int8_fixture();
  auto& session = scoped.session;
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);
  cubulate::runtime::CudaSessionTokenStandardBlockInt8FfnLogitsOptions options;
  options.token_standard_int8_ffn_options.attention_block_options.layer_index = 0;
  options.token_standard_int8_ffn_options.attention_block_options.score_scale = 0.5F;
  options.token_standard_int8_ffn_options.int8_ffn_options.layer_index = 0;
  options.logits_options.logits_limit = 4;

  const auto result = cubulate::runtime::compute_cuda_session_token_standard_block_int8_ffn_logits(
      session, options, output);
  expect(result.token_standard_int8_ffn.prompt_token_index == 0,
         "unexpected INT8 standard prompt token index");
  expect(result.token_standard_int8_ffn.prompt_token_id == 7,
         "unexpected INT8 standard prompt token id");
  expect(result.token_standard_int8_ffn.hidden.hidden_size == 64,
         "unexpected INT8 standard hidden size");
  expect(result.token_standard_int8_ffn.attention_block.hidden_size == 64,
         "unexpected INT8 standard attention hidden size");
  expect(result.token_standard_int8_ffn.attention_block.visible_context_length == 1,
         "unexpected INT8 standard visible context length");
  expect(result.token_standard_int8_ffn.attention_block.projected_q_reused,
         "expected INT8 standard projected Q reuse");
  expect(result.token_standard_int8_ffn.attention_block.qkv_execution.source ==
             "gguf_repacked_cuda",
         "unexpected INT8 standard attention QKV source");
  expect(result.token_standard_int8_ffn.attention_block.qkv_execution.int8_runtime_ready,
         "expected INT8 standard attention QKV runtime readiness");
  expect(result.token_standard_int8_ffn.attention_block.qkv_execution.execution_format ==
             "ExecW8A8RowwiseSymmetric",
         "unexpected INT8 standard attention QKV execution format");
  expect(result.token_standard_int8_ffn.int8_ffn_block.hidden_size == 64,
         "unexpected INT8 standard FFN hidden size");
  expect(result.token_standard_int8_ffn.int8_ffn_block.ffn_intermediate_size == 8,
         "unexpected INT8 standard FFN width");
  expect(result.logits.output_tensor_name == "output.weight", "unexpected INT8 standard output");
  expect(result.logits.output_weight_source == "gguf_repacked_cuda",
         "unexpected INT8 standard output-weight source");
  expect(result.logits.output_weight_int8_runtime_ready,
         "expected INT8 standard output-weight runtime readiness");
  expect(result.logits.output_weight_execution_format == "ExecW8A8RowwiseSymmetric",
         "unexpected INT8 standard output-weight execution format");
  expect(result.logits.hidden_size == 64, "unexpected INT8 standard logits hidden size");
  expect(result.logits.logits_rows == 8, "unexpected INT8 standard logits rows");
  expect(result.logits.logits.output_count == 4, "unexpected INT8 standard logits count");
  const auto first_runner_stats = session.layer_block_runner->stats();
  expect(first_runner_stats.cached_executor_count == 4,
         "expected INT8 standard cached executor count");
  expect(first_runner_stats.executor_create_count == 4,
         "expected INT8 standard executor create count");
  expect(first_runner_stats.executor_hit_count == 0,
         "unexpected first INT8 standard executor hit count");

  (void)cubulate::runtime::compute_cuda_session_token_standard_block_int8_ffn_logits(
      session, options, output);
  const auto second_runner_stats = session.layer_block_runner->stats();
  expect(second_runner_stats.cached_executor_count == 4,
         "expected stable INT8 standard cached executor count");
  expect(second_runner_stats.executor_create_count == 4,
         "expected stable INT8 standard executor create count");
  expect(second_runner_stats.executor_hit_count == 4,
         "expected four INT8 standard executor cache hits");
}

void test_session_token_standard_block_int8_ffn_logits_fuses_rmsnorm_inputs() {
  auto baseline_scoped = make_session_with_int8_fixture();
  auto scoped = make_session_with_int8_fixture();
  auto& session = scoped.session;
  cubulate::cuda::DeviceBuffer baseline_output(64 * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);
  cubulate::runtime::CudaSessionTokenStandardBlockInt8FfnLogitsOptions options;
  options.token_standard_int8_ffn_options.attention_block_options.layer_index = 0;
  options.token_standard_int8_ffn_options.attention_block_options.score_scale = 0.5F;
  options.token_standard_int8_ffn_options.int8_ffn_options.layer_index = 0;
  options.logits_options.logits_limit = 4;

  {
    cubulate::cuda::ScopedKernelTiming timing(true);
    (void)cubulate::runtime::compute_cuda_session_token_standard_block_int8_ffn_logits(
        baseline_scoped.session, options, baseline_output);
  }
  cubulate::runtime::CudaSessionTokenStandardBlockInt8FfnLogitsResult result;
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    result = cubulate::runtime::compute_cuda_session_token_standard_block_int8_ffn_logits(
        session, options, output);
  }
  const auto& attention = result.token_standard_int8_ffn.attention_block;
  const auto& ffn = result.token_standard_int8_ffn.int8_ffn_block;
  expect(attention.qkv_execution.input_rmsnorm_int8_fused,
         "expected standard attention input RMSNorm fusion");
  expect(!attention.norm.f32_output_materialized,
         "fused standard attention must not materialize F32 norm output");
  expect(ffn.ffn.input_rmsnorm_int8_fused,
         "expected standard INT8 FFN input RMSNorm fusion");
  expect(ffn.norm.fused_int8_activation,
         "expected standard FFN norm result to record fused INT8 activation");
  expect(!ffn.norm.f32_output_materialized,
         "fused standard FFN must not materialize F32 norm output");
  expect(ffn.norm.workspace.buffers.empty(),
         "fused standard FFN must not allocate a F32 norm workspace");
  expect(result.logits.output_weight_int8_runtime_ready,
         "expected fused standard INT8 FFN logits runtime readiness");

  std::vector<float> baseline_values(64);
  std::vector<float> fused_values(64);
  baseline_output.copy_to_host(baseline_values.data(), baseline_values.size() * sizeof(float));
  output.copy_to_host(fused_values.data(), fused_values.size() * sizeof(float));
  for (std::size_t i = 0; i < baseline_values.size(); ++i) {
    expect(std::fabs(baseline_values[i] - fused_values[i]) <= 0.0001F,
           "fused standard block final hidden mismatch");
  }
}

void test_session_token_standard_block_int8_ffn_logits_f16_projects_block_output() {
  auto scoped = make_session_with_int8_fixture(1, 2);
  auto& session = scoped.session;
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);
  cubulate::runtime::CudaSessionTokenStandardBlockInt8FfnLogitsOptions options;
  options.token_standard_int8_ffn_options.attention_block_options.layer_index = 0;
  options.token_standard_int8_ffn_options.attention_block_options.score_scale = 0.5F;
  options.token_standard_int8_ffn_options.int8_ffn_options.layer_index = 0;
  options.logits_options.logits_limit = 4;

  const auto result = cubulate::runtime::compute_cuda_session_token_standard_block_int8_ffn_logits(
      session, options, output);
  expect(result.token_standard_int8_ffn.attention_block.kv_write.bytes_per_element == 2,
         "unexpected FP16 INT8 standard bytes_per_element");
  expect(result.token_standard_int8_ffn.attention_block.qkv_execution.source ==
             "gguf_repacked_cuda",
         "unexpected FP16 INT8 standard attention QKV source");
  expect(result.token_standard_int8_ffn.attention_block.qkv_execution.int8_runtime_ready,
         "expected FP16 INT8 standard attention QKV runtime readiness");
  expect(result.token_standard_int8_ffn.attention_block.qkv_execution.execution_format ==
             "ExecW8A8RowwiseSymmetric",
         "unexpected FP16 INT8 standard attention QKV execution format");
  expect(result.token_standard_int8_ffn.attention_block.kv_write.key_write_bytes == 16,
         "unexpected FP16 INT8 standard key write bytes");
  expect(result.token_standard_int8_ffn.attention_block.kv_write.value_write_bytes == 16,
         "unexpected FP16 INT8 standard value write bytes");
  expect(result.token_standard_int8_ffn.attention_block.attention.context.scores.scores_step
             .key_cache_bytes_per_element == 2,
         "unexpected FP16 INT8 standard score cache bytes_per_element");
  expect(result.token_standard_int8_ffn.attention_block.attention.context.values_step
             .value_cache_bytes_per_element == 2,
         "unexpected FP16 INT8 standard value cache bytes_per_element");
  expect(result.logits.logits.output_count == 4, "unexpected FP16 INT8 standard logits count");
}

void test_session_token_standard_block_int8_ffn_logits_validation_errors() {
  auto session = make_session();
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);
  cubulate::runtime::CudaSessionTokenStandardBlockInt8FfnLogitsOptions options;
  options.token_standard_int8_ffn_options.attention_block_options.layer_index = 0;
  options.token_standard_int8_ffn_options.int8_ffn_options.layer_index = 0;
  options.logits_options.logits_limit = 4;
  expect_throws("missing INT8 model path", [&]() {
    (void)cubulate::runtime::compute_cuda_session_token_standard_block_int8_ffn_logits(
        session, options, output);
  });

  auto scoped = make_session_with_int8_fixture();
  auto& valid_session = scoped.session;
  options.token_standard_int8_ffn_options.prompt_token_index = 1;
  expect_throws("bad INT8 standard prompt token index", [&]() {
    (void)cubulate::runtime::compute_cuda_session_token_standard_block_int8_ffn_logits(
        valid_session, options, output);
  });
}

void test_session_int8_ffn_block_uses_post_attention_norm_fallback() {
  auto scoped = make_session_with_post_attention_norm_int8_fixture();
  auto& session = scoped.session;
  auto residual = make_residual(64);
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);

  cubulate::runtime::CudaSessionInt8FfnBlockOptions options;
  options.layer_index = 0;

  const auto fallback =
      cubulate::runtime::compute_cuda_session_int8_ffn_block(session, options, residual, output);
  expect(fallback.norm.tensor.tensor_name == "blk.0.post_attention_norm.weight",
         "unexpected INT8 fallback norm tensor");
  expect(fallback.norm.tensor.role == "post_attention_norm.weight",
         "unexpected INT8 fallback norm role");

  options.norm_tensor_name = "blk.0.ffn_norm.weight";
  const auto explicit_default =
      cubulate::runtime::compute_cuda_session_int8_ffn_block(session, options, residual, output);
  expect(explicit_default.norm.tensor.tensor_name == "blk.0.post_attention_norm.weight",
         "unexpected explicit INT8 fallback norm tensor");
}

void test_session_prefill_standard_block_int8_ffn_logits_projects_sequence() {
  auto scoped = make_session_with_int8_fixture();
  auto& session = scoped.session;
  session.encoded_prompt.token_ids = {7, 7, 7};
  session.stats.token_count = session.encoded_prompt.token_ids.size();
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);

  cubulate::runtime::CudaSessionPrefillStandardBlockInt8FfnLogitsOptions options;
  options.attention_block_options.layer_index = 0;
  options.attention_block_options.score_scale = 0.5F;
  options.int8_ffn_options.layer_index = 0;
  options.logits_options.logits_limit = 4;

  const auto result = cubulate::runtime::compute_cuda_session_prefill_standard_block_int8_ffn_logits(
      session, options, output);
  expect(result.prefill_ready, "expected INT8 prefill readiness");
  expect(result.prefill_token_count == 3, "unexpected INT8 prefill token count");
  expect(result.context_length == 4, "unexpected INT8 prefill context length");
  expect(result.visible_context_length == 3, "unexpected INT8 prefill visible context length");
  expect(result.steps.size() == 3, "unexpected INT8 prefill step count");
  for (std::size_t i = 0; i < result.steps.size(); ++i) {
    const auto& step = result.steps[i].step;
    expect(step.token_standard_int8_ffn.prompt_token_index == i,
           "unexpected INT8 prefill prompt token index");
    expect(step.token_standard_int8_ffn.prompt_token_id == 7,
           "unexpected INT8 prefill prompt token id");
    expect(step.token_standard_int8_ffn.attention_block.visible_context_length == i + 1,
           "unexpected INT8 prefill per-step visible context length");
    expect(step.token_standard_int8_ffn.attention_block.qkv_execution.source ==
               "gguf_repacked_cuda",
           "unexpected INT8 prefill attention QKV source");
    expect(step.token_standard_int8_ffn.attention_block.qkv_execution.int8_runtime_ready,
           "expected INT8 prefill attention QKV runtime readiness");
    expect(step.token_standard_int8_ffn.attention_block.qkv_execution.execution_format ==
               "ExecW8A8RowwiseSymmetric",
           "unexpected INT8 prefill attention QKV execution format");
    expect(step.logits.output_weight_source == "gguf_repacked_cuda",
           "unexpected INT8 prefill output-weight source");
    expect(step.logits.output_weight_int8_runtime_ready,
           "expected INT8 prefill output-weight runtime readiness");
    expect(step.logits.output_weight_execution_format == "ExecW8A8RowwiseSymmetric",
           "unexpected INT8 prefill output-weight execution format");
    expect(step.token_standard_int8_ffn.attention_block.attention.context.scores.scores_step
               .score_count == (i + 1) * 4,
           "unexpected INT8 prefill per-step score count");
    expect(step.logits.logits.output_count == 4, "unexpected INT8 prefill logits count");
    expect(result.steps[i].final_hidden_values.size() == 64,
           "unexpected INT8 prefill final hidden size");
  }
  const auto runner_stats = session.layer_block_runner->stats();
  expect(runner_stats.cached_executor_count == 4,
         "expected INT8 prefill cached executor count");
  expect(runner_stats.executor_create_count == 4,
         "expected INT8 prefill executor create count");
  expect(runner_stats.executor_hit_count == 8,
         "expected INT8 prefill executor cache hits");
}

void test_session_prefill_standard_block_int8_ffn_logits_f16_projects_sequence() {
  auto scoped = make_session_with_int8_fixture(1, 2);
  auto& session = scoped.session;
  session.encoded_prompt.token_ids = {7, 7, 7};
  session.stats.token_count = session.encoded_prompt.token_ids.size();
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);

  cubulate::runtime::CudaSessionPrefillStandardBlockInt8FfnLogitsOptions options;
  options.attention_block_options.layer_index = 0;
  options.attention_block_options.score_scale = 0.5F;
  options.int8_ffn_options.layer_index = 0;
  options.logits_options.logits_limit = 4;

  const auto result = cubulate::runtime::compute_cuda_session_prefill_standard_block_int8_ffn_logits(
      session, options, output);
  expect(result.steps.size() == 3, "unexpected FP16 INT8 prefill step count");
  const auto& last_step = result.steps.back().step.token_standard_int8_ffn.attention_block;
  expect(last_step.kv_write.bytes_per_element == 2,
         "unexpected FP16 INT8 prefill bytes_per_element");
  expect(last_step.qkv_execution.source == "gguf_repacked_cuda",
         "unexpected FP16 INT8 prefill attention QKV source");
  expect(last_step.qkv_execution.int8_runtime_ready,
         "expected FP16 INT8 prefill attention QKV runtime readiness");
  expect(last_step.qkv_execution.execution_format == "ExecW8A8RowwiseSymmetric",
         "unexpected FP16 INT8 prefill attention QKV execution format");
  expect(last_step.kv_write.key_write_bytes == 16, "unexpected FP16 INT8 prefill key write bytes");
  expect(last_step.kv_write.value_write_bytes == 16,
         "unexpected FP16 INT8 prefill value write bytes");
  expect(last_step.attention.context.scores.scores_step.key_cache_bytes_per_element == 2,
         "unexpected FP16 INT8 prefill score cache bytes_per_element");
  expect(last_step.attention.context.values_step.value_cache_bytes_per_element == 2,
         "unexpected FP16 INT8 prefill value cache bytes_per_element");
}

void test_session_prefill_standard_block_int8_ffn_logits_validation_errors() {
  auto session = make_session();
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);
  cubulate::runtime::CudaSessionPrefillStandardBlockInt8FfnLogitsOptions options;
  options.attention_block_options.layer_index = 0;
  options.int8_ffn_options.layer_index = 0;
  options.logits_options.logits_limit = 4;
  expect_throws("missing INT8 prefill model path", [&]() {
    (void)cubulate::runtime::compute_cuda_session_prefill_standard_block_int8_ffn_logits(
        session, options, output);
  });

  auto scoped = make_session_with_int8_fixture();
  auto& valid_session = scoped.session;
  valid_session.encoded_prompt.token_ids.clear();
  expect_throws("missing INT8 prefill prompt tokens", [&]() {
    (void)cubulate::runtime::compute_cuda_session_prefill_standard_block_int8_ffn_logits(
        valid_session, options, output);
  });

  valid_session.encoded_prompt.token_ids = {7, 7, 7};
  valid_session.stats.token_count = valid_session.encoded_prompt.token_ids.size();
  options.prefill_token_count = 4;
  expect_throws("oversize INT8 prefill token count", [&]() {
    (void)cubulate::runtime::compute_cuda_session_prefill_standard_block_int8_ffn_logits(
        valid_session, options, output);
  });

  valid_session.encoded_prompt.token_ids = {7, 7, 7, 7, 7};
  valid_session.stats.token_count = valid_session.encoded_prompt.token_ids.size();
  options.prefill_token_count = 0;
  expect_throws("INT8 prefill context overflow", [&]() {
    (void)cubulate::runtime::compute_cuda_session_prefill_standard_block_int8_ffn_logits(
        valid_session, options, output);
  });
}

void test_session_token_standard_block_logits_projects_block_output() {
  auto session = make_session();
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);
  cubulate::runtime::CudaSessionTokenStandardBlockLogitsOptions options;
  options.token_standard_options.block_options.layer_index = 0;
  options.token_standard_options.block_options.score_scale = 0.5F;
  options.logits_options.logits_limit = 4;

  const auto result =
      cubulate::runtime::compute_cuda_session_token_standard_block_logits(session, options, output);
  expect(result.token_standard.prompt_token_index == 0, "unexpected standard prompt token index");
  expect(result.token_standard.prompt_token_id == 7, "unexpected standard prompt token id");
  expect(result.token_standard.hidden.hidden_size == 64, "unexpected standard hidden size");
  expect(result.token_standard.standard_block.hidden_size == 64,
         "unexpected standard block hidden size");
  expect(result.token_standard.standard_block.context_length == 4,
         "unexpected standard block context length");
  expect(result.token_standard.standard_block.visible_context_length == 1,
         "unexpected standard block visible context length");
  expect(result.token_standard.standard_block.attention.projected_q_reused,
         "expected standard block projected Q reuse");
  expect(result.token_standard.standard_block.attention.qkv_execution.source ==
             "cuda_resident_kquant_f32",
         "unexpected legacy session standard block attention QKV source");
  expect(!result.token_standard.standard_block.attention.qkv_execution.int8_runtime_ready,
         "legacy session standard block must not claim INT8 QKV runtime readiness");
  expect(result.token_standard.standard_block.attention.attention.context.scores.scores_step
             .score_count == 4,
         "unexpected standard block causal score count");
  expect(result.token_standard.standard_block.ffn_intermediate_size == 8,
         "unexpected standard block FFN width");
  expect(result.logits.output_tensor_name == "output.weight", "unexpected standard output tensor");
  expect(result.logits.hidden_size == 64, "unexpected standard logits hidden size");
  expect(result.logits.logits_rows == 8, "unexpected standard logits rows");
  expect(result.logits.logits.output_count == 4, "unexpected standard logits count");
}

void test_session_token_standard_block_logits_f16_projects_block_output() {
  auto session = make_session(1, 2);
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);
  cubulate::runtime::CudaSessionTokenStandardBlockLogitsOptions options;
  options.token_standard_options.block_options.layer_index = 0;
  options.token_standard_options.block_options.score_scale = 0.5F;
  options.logits_options.logits_limit = 4;

  const auto result =
      cubulate::runtime::compute_cuda_session_token_standard_block_logits(session, options, output);
  expect(result.token_standard.standard_block.attention.kv_write.bytes_per_element == 2,
         "unexpected FP16 session standard bytes_per_element");
  expect(result.token_standard.standard_block.attention.qkv_execution.source ==
             "cuda_resident_kquant_f32",
         "unexpected FP16 legacy session standard block attention QKV source");
  expect(!result.token_standard.standard_block.attention.qkv_execution.int8_runtime_ready,
         "FP16 legacy session standard block must not claim INT8 QKV runtime readiness");
  expect(result.token_standard.standard_block.attention.kv_write.key_write_bytes == 16,
         "unexpected FP16 session standard key write bytes");
  expect(result.token_standard.standard_block.attention.kv_write.value_write_bytes == 16,
         "unexpected FP16 session standard value write bytes");
  expect(result.token_standard.standard_block.attention.attention.context.scores.scores_step
             .key_cache_bytes_per_element == 2,
         "unexpected FP16 session standard score cache bytes_per_element");
  expect(result.token_standard.standard_block.attention.attention.context.values_step
             .value_cache_bytes_per_element == 2,
         "unexpected FP16 session standard value cache bytes_per_element");
  expect(result.token_standard.standard_block.visible_context_length == 1,
         "unexpected FP16 session standard visible context length");
  expect(result.logits.logits.output_count == 4, "unexpected FP16 standard logits count");
}

void test_session_token_standard_block_logits_int8_qkv_projects_block_output() {
  auto scoped = make_session_with_int8_fixture();
  auto& session = scoped.session;
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);
  cubulate::runtime::CudaSessionTokenStandardBlockLogitsOptions options;
  options.token_standard_options.block_options.layer_index = 0;
  options.token_standard_options.block_options.score_scale = 0.5F;
  options.logits_options.logits_limit = 4;

  const auto result =
      cubulate::runtime::compute_cuda_session_token_standard_block_logits(session, options, output);
  expect(result.token_standard.standard_block.attention.qkv_execution.source ==
             "gguf_repacked_cuda",
         "unexpected INT8 session standard block attention QKV source");
  expect(result.token_standard.standard_block.attention.qkv_execution.int8_runtime_ready,
         "expected INT8 session standard block attention QKV runtime readiness");
  expect(result.token_standard.standard_block.attention.qkv_execution.execution_format ==
             "ExecW8A8RowwiseSymmetric",
         "unexpected INT8 session standard block attention QKV execution format");
  expect(result.token_standard.standard_block.attention.attention.output_int8_runtime_ready,
         "expected INT8 session standard block attention output runtime readiness");
  expect(result.token_standard.standard_block.ffn.ffn.int8_runtime_ready,
         "expected INT8 session standard block FFN runtime readiness");
  expect(result.logits.output_weight_int8_runtime_ready,
         "expected INT8 session standard block logits runtime readiness");
}

void test_session_token_standard_block_logits_int8_qkv_fuses_attention_rmsnorm() {
  auto scoped = make_session_with_int8_fixture();
  auto& session = scoped.session;
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);
  cubulate::runtime::CudaSessionTokenStandardBlockLogitsOptions options;
  options.token_standard_options.block_options.layer_index = 0;
  options.token_standard_options.block_options.score_scale = 0.5F;
  options.logits_options.logits_limit = 4;

  cubulate::runtime::CudaSessionTokenStandardBlockLogitsResult result;
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    result = cubulate::runtime::compute_cuda_session_token_standard_block_logits(session, options, output);
  }
  const auto& attention = result.token_standard.standard_block.attention;
  expect(attention.qkv_execution.input_rmsnorm_int8_fused,
         "expected standard INT8 attention to fuse RMSNorm into activation quantization");
  expect(attention.norm.fused_int8_activation,
         "expected standard attention norm result to record fused INT8 activation");
  expect(!attention.norm.f32_output_materialized,
         "fused standard attention must not materialize a F32 norm output");
  expect(attention.norm.workspace.buffers.empty(),
         "fused standard attention must not allocate a F32 norm workspace");
  const auto& ffn = result.token_standard.standard_block.ffn;
  expect(ffn.ffn.input_rmsnorm_int8_fused,
         "expected standard INT8 FFN to fuse RMSNorm into activation quantization");
  expect(ffn.norm.fused_int8_activation,
         "expected standard FFN norm result to record fused INT8 activation");
  expect(!ffn.norm.f32_output_materialized,
         "fused standard FFN must not materialize a F32 norm output");
  expect(ffn.norm.workspace.buffers.empty(),
         "fused standard FFN must not allocate a F32 norm workspace");
  expect(result.logits.output_weight_int8_runtime_ready,
         "expected fused standard block logits runtime readiness");
}

void test_session_token_standard_block_logits_validation_errors() {
  auto session = make_session();
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);
  cubulate::runtime::CudaSessionTokenStandardBlockLogitsOptions options;
  options.token_standard_options.block_options.layer_index = 0;
  options.token_standard_options.prompt_token_index = 1;
  expect_throws("bad standard prompt token index", [&]() {
    (void)cubulate::runtime::compute_cuda_session_token_standard_block_logits(session, options, output);
  });

  session = make_session();
  options.token_standard_options.prompt_token_index = 0;
  options.logits_options.output_tensor_name = "missing.weight";
  expect_throws("missing standard output tensor", [&]() {
    (void)cubulate::runtime::compute_cuda_session_token_standard_block_logits(session, options, output);
  });
}

void test_session_token_shortconv_logits_projects_block_output() {
  auto session = make_session();
  cubulate::runtime::CudaSessionTokenShortconvLogitsOptions options;
  options.token_shortconv_options.shortconv_options.shortconv_options.layer_index = 0;
  options.logits_options.logits_limit = 4;

  const auto first = cubulate::runtime::compute_cuda_session_token_shortconv_logits(session, options);
  expect(first.token_shortconv.prompt_token_index == 0, "unexpected prompt token index");
  expect(first.token_shortconv.prompt_token_id == 7, "unexpected prompt token id");
  expect(first.token_shortconv.shortconv.shortconv.hidden_size == 64, "unexpected hidden size");
  expect(first.logits.output_tensor_name == "output.weight", "unexpected output tensor");
  expect(first.logits.hidden_size == 64, "unexpected logits hidden size");
  expect(first.logits.logits_rows == 8, "unexpected logits rows");
  expect(first.logits.logits.output_count == 4, "unexpected logits output count");
  expect(first.token_shortconv.shortconv.shortconv.workspace_allocation_count == 1,
         "expected one shortconv workspace allocation");
  expect(first.token_shortconv.shortconv.runner_stats.cached_executor_count == 1,
         "expected cached executor");
  expect(first.token_shortconv.shortconv.runner_stats.executor_create_count == 1,
         "expected executor create");
  expect(first.token_shortconv.shortconv.runner_stats.executor_hit_count == 0,
         "unexpected first cache hit");

  const auto second = cubulate::runtime::compute_cuda_session_token_shortconv_logits(session, options);
  expect(second.token_shortconv.shortconv.shortconv.workspace_allocation_count == 1,
         "shortconv workspace should be reused");
  expect(second.token_shortconv.shortconv.runner_stats.cached_executor_count == 1,
         "cache size should remain one");
  expect(second.token_shortconv.shortconv.runner_stats.executor_create_count == 1,
         "runner should not create again");
  expect(second.token_shortconv.shortconv.runner_stats.executor_hit_count == 1,
         "expected one cache hit");
}

void test_session_token_shortconv_logits_validation_errors() {
  auto session = make_session();
  cubulate::runtime::CudaSessionTokenShortconvLogitsOptions options;
  options.token_shortconv_options.shortconv_options.shortconv_options.layer_index = 0;
  options.logits_options.output_tensor_name = "missing.weight";
  expect_throws("missing output tensor", [&]() {
    (void)cubulate::runtime::compute_cuda_session_token_shortconv_logits(session, options);
  });

  session = make_session();
  options.logits_options.output_tensor_name = "output.weight";
  options.logits_options.logits_limit = 0;
  expect_throws("bad logits limit", [&]() {
    (void)cubulate::runtime::compute_cuda_session_token_shortconv_logits(session, options);
  });
}

void test_session_token_shortconv_ffn_logits_projects_block_output() {
  auto session = make_session();
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);
  cubulate::runtime::CudaSessionTokenShortconvFfnLogitsOptions options;
  options.token_shortconv_options.shortconv_options.shortconv_options.layer_index = 0;
  options.ffn_block_options.block_options.layer_index = 0;
  options.logits_options.logits_limit = 4;

  const auto first =
      cubulate::runtime::compute_cuda_session_token_shortconv_ffn_logits(session, options, output);
  expect(first.token_shortconv.prompt_token_index == 0, "unexpected prompt token index");
  expect(first.token_shortconv.prompt_token_id == 7, "unexpected prompt token id");
  expect(first.token_shortconv.shortconv.shortconv.hidden_size == 64, "unexpected shortconv hidden");
  expect(first.ffn_block.block.hidden_size == 64, "unexpected ffn hidden");
  expect(first.ffn_block.block.ffn_intermediate_size == 8, "unexpected ffn intermediate");
  expect(first.logits.output_tensor_name == "output.weight", "unexpected output tensor");
  expect(first.logits.hidden_size == 64, "unexpected logits hidden size");
  expect(first.logits.logits_rows == 8, "unexpected logits rows");
  expect(first.logits.logits.output_count == 4, "unexpected logits output count");
  expect(first.ffn_block.runner_stats.cached_executor_count == 2,
         "expected cached shortconv+ffn executors");
  expect(first.ffn_block.runner_stats.executor_create_count == 2, "expected two executor creates");
  expect(first.ffn_block.runner_stats.executor_hit_count == 0, "unexpected first cache hit");

  const auto second =
      cubulate::runtime::compute_cuda_session_token_shortconv_ffn_logits(session, options, output);
  expect(second.ffn_block.runner_stats.cached_executor_count == 2,
         "cache size should remain two executors");
  expect(second.ffn_block.runner_stats.executor_create_count == 2,
         "runner should not create executors again");
  expect(second.ffn_block.runner_stats.executor_hit_count >= 2, "expected cache hits on second run");
}

void test_session_token_shortconv_ffn_logits_validation_errors() {
  auto session = make_session();
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);
  cubulate::runtime::CudaSessionTokenShortconvFfnLogitsOptions options;
  options.token_shortconv_options.shortconv_options.shortconv_options.layer_index = 0;
  options.ffn_block_options.block_options.layer_index = 0;
  options.logits_options.output_tensor_name = "missing.weight";
  expect_throws("missing output tensor", [&]() {
    (void)cubulate::runtime::compute_cuda_session_token_shortconv_ffn_logits(session, options, output);
  });

  session = make_session();
  options.logits_options.output_tensor_name = "output.weight";
  options.logits_options.logits_limit = 0;
  expect_throws("bad logits limit", [&]() {
    (void)cubulate::runtime::compute_cuda_session_token_shortconv_ffn_logits(session, options, output);
  });
}

void test_session_token_layer_pipeline_wraps_composed_path() {
  auto session = make_session();
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);
  cubulate::runtime::CudaSessionTokenLayerPipelineOptions options;
  options.shortconv_ffn_logits_options.token_shortconv_options.shortconv_options
      .shortconv_options.layer_index = 0;
  options.shortconv_ffn_logits_options.ffn_block_options.block_options.layer_index = 0;
  options.shortconv_ffn_logits_options.logits_options.logits_limit = 4;

  const auto first =
      cubulate::runtime::compute_cuda_session_token_layer_pipeline(session, options, output);
  expect(first.layer_pipeline_ready, "expected layer pipeline readiness");
  expect(first.layer_index == 0, "unexpected pipeline layer index");
  expect(first.stage_count == 4, "unexpected pipeline stage count");
  expect(first.shortconv_ffn_logits.token_shortconv.prompt_token_id == 7,
         "unexpected pipeline prompt token id");
  expect(first.shortconv_ffn_logits.token_shortconv.shortconv.shortconv.hidden_size == 64,
         "unexpected pipeline shortconv hidden");
  expect(first.shortconv_ffn_logits.ffn_block.block.hidden_size == 64,
         "unexpected pipeline ffn hidden");
  expect(first.shortconv_ffn_logits.logits.logits.output_count == 4,
         "unexpected pipeline logits count");
  expect(first.shortconv_ffn_logits.ffn_block.runner_stats.cached_executor_count == 2,
         "expected pipeline cached shortconv+ffn executors");
  expect(first.shortconv_ffn_logits.ffn_block.runner_stats.executor_create_count == 2,
         "expected pipeline executor creates");
  expect(first.shortconv_ffn_logits.ffn_block.runner_stats.executor_hit_count == 0,
         "unexpected first pipeline cache hit");

  const auto second =
      cubulate::runtime::compute_cuda_session_token_layer_pipeline(session, options, output);
  expect(second.layer_pipeline_ready, "expected second pipeline readiness");
  expect(second.shortconv_ffn_logits.ffn_block.runner_stats.cached_executor_count == 2,
         "pipeline cache size should remain two executors");
  expect(second.shortconv_ffn_logits.ffn_block.runner_stats.executor_create_count == 2,
         "pipeline runner should not create executors again");
  expect(second.shortconv_ffn_logits.ffn_block.runner_stats.executor_hit_count >= 2,
         "expected pipeline cache hits on second run");
}

void test_session_token_layer_pipeline_validation_errors() {
  auto session = make_session();
  cubulate::cuda::DeviceBuffer output(64 * sizeof(float), 0);
  cubulate::runtime::CudaSessionTokenLayerPipelineOptions options;
  options.shortconv_ffn_logits_options.token_shortconv_options.shortconv_options
      .shortconv_options.layer_index = 0;
  options.shortconv_ffn_logits_options.ffn_block_options.block_options.layer_index = 1;
  expect_throws("mismatched pipeline layer indices", [&]() {
    (void)cubulate::runtime::compute_cuda_session_token_layer_pipeline(session, options, output);
  });
}

void test_session_token_layer_sequence_pipeline_runs_contiguous_layers() {
  auto session = make_session(2);
  cubulate::runtime::CudaSessionTokenLayerSequencePipelineOptions options;
  options.layer_start = 0;
  options.layer_count = 2;
  options.layer_pipeline_options.shortconv_ffn_logits_options.token_shortconv_options
      .shortconv_options.shortconv_options.layer_index = 0;
  options.layer_pipeline_options.shortconv_ffn_logits_options.ffn_block_options.block_options
      .layer_index = 0;
  options.layer_pipeline_options.shortconv_ffn_logits_options.logits_options.logits_limit = 4;

  const auto first =
      cubulate::runtime::compute_cuda_session_token_layer_sequence_pipeline(session, options);
  expect(first.layer_sequence_pipeline_ready, "expected layer sequence readiness");
  expect(first.prompt_token_index == 0, "unexpected sequence prompt token index");
  expect(first.prompt_token_id == 7, "unexpected sequence prompt token id");
  expect(first.layer_start == 0, "unexpected sequence layer start");
  expect(first.layer_end_exclusive == 2, "unexpected sequence layer end");
  expect(first.layer_count == 2, "unexpected sequence layer count");
  expect(first.layers.size() == 2, "unexpected sequence result count");
  expect(first.per_layer_stage_count == 3, "unexpected sequence per-layer stage count");
  expect(first.total_stage_count == 7, "unexpected sequence total stage count");
  expect(first.hidden.hidden_size == 64, "unexpected sequence hidden size");
  expect(first.logits.logits.output_count == 4, "unexpected sequence logits count");
  for (std::size_t i = 0; i < first.layers.size(); ++i) {
    expect(first.layers[i].layer_pipeline_ready, "expected sequence layer readiness");
    expect(first.layers[i].layer_index == i, "unexpected sequence layer index");
    expect(first.layers[i].stage_count == 3, "unexpected sequence layer stage count");
    expect(first.layers[i].shortconv.shortconv.hidden_size == 64,
           "unexpected sequence shortconv hidden");
    expect(first.layers[i].ffn_block.block.hidden_size == 64,
           "unexpected sequence ffn hidden");
  }
  expect(first.layers[1].ffn_block.runner_stats.cached_executor_count == 4,
         "expected two layer shortconv+ffn executors");
  expect(first.layers[1].ffn_block.runner_stats.executor_create_count == 4,
         "expected four sequence executor creates");
  expect(first.layers[1].ffn_block.runner_stats.executor_hit_count == 0,
         "unexpected first sequence cache hit");

  const auto second =
      cubulate::runtime::compute_cuda_session_token_layer_sequence_pipeline(session, options);
  expect(second.layer_sequence_pipeline_ready, "expected second sequence readiness");
  expect(second.layers.size() == 2, "unexpected second sequence result count");
  expect(second.layers[1].ffn_block.runner_stats.cached_executor_count == 4,
         "sequence cache size should remain four executors");
  expect(second.layers[1].ffn_block.runner_stats.executor_create_count == 4,
         "sequence runner should not create executors again");
  expect(second.layers[1].ffn_block.runner_stats.executor_hit_count >= 4,
         "expected sequence cache hits on second run");

  auto tail_session = make_session(2);
  options.layer_start = 1;
  options.layer_count = 1;
  options.layer_pipeline_options.shortconv_ffn_logits_options.token_shortconv_options
      .shortconv_options.shortconv_options.layer_index = 1;
  options.layer_pipeline_options.shortconv_ffn_logits_options.ffn_block_options.block_options
      .layer_index = 1;
  const auto tail =
      cubulate::runtime::compute_cuda_session_token_layer_sequence_pipeline(tail_session, options);
  expect(tail.layer_sequence_pipeline_ready, "expected tail sequence readiness");
  expect(tail.layer_range_valid, "expected tail sequence valid range");
  expect(tail.model_block_count == 2, "unexpected sequence model block count");
  expect(tail.layer_start == 1, "unexpected tail sequence layer start");
  expect(tail.layer_end_exclusive == 2, "unexpected tail sequence layer end");
  expect(tail.layer_count == 1, "unexpected tail sequence layer count");
  expect(tail.layers.size() == 1, "unexpected tail sequence result count");
  expect(tail.layers[0].layer_index == 1, "unexpected tail layer index");
  expect(tail.total_stage_count == 4, "unexpected tail sequence stage count");
}

void test_session_token_layer_sequence_pipeline_validation_errors() {
  auto session = make_session(1);
  cubulate::runtime::CudaSessionTokenLayerSequencePipelineOptions options;
  options.layer_start = 0;
  options.layer_count = 0;
  expect_throws("zero sequence layer count", [&]() {
    (void)cubulate::runtime::compute_cuda_session_token_layer_sequence_pipeline(session, options);
  });

  options.layer_count = 2;
  expect_throws("oversize sequence layer range", [&]() {
    (void)cubulate::runtime::compute_cuda_session_token_layer_sequence_pipeline(session, options);
  });

  options.layer_start = 1;
  options.layer_count = 1;
  expect_throws("sequence layer start outside model range", [&]() {
    (void)cubulate::runtime::compute_cuda_session_token_layer_sequence_pipeline(session, options);
  });

  auto missing_block_count_session = make_session(1);
  missing_block_count_session.model.plan.block_count = 0;
  missing_block_count_session.model.plan.block_count_ready = false;
  options.layer_start = 0;
  options.layer_count = 1;
  expect_throws("missing sequence model block_count", [&]() {
    (void)cubulate::runtime::compute_cuda_session_token_layer_sequence_pipeline(
        missing_block_count_session, options);
  });
}

}  // namespace

int main(int argc, char** argv) {
  try {
    struct NamedTest {
      const char* name;
      void (*run)();
    };

    const std::array<NamedTest, 32> tests{{
        {"test_session_runner_reuses_int8_attention_output_weights_across_executor_variants",
         test_session_runner_reuses_int8_attention_output_weights_across_executor_variants},
        {"test_session_runner_reuses_int8_attention_qkv_weights_across_executor_variants",
         test_session_runner_reuses_int8_attention_qkv_weights_across_executor_variants},
        {"test_session_ffn_block_uses_runner_cache",
         test_session_ffn_block_uses_runner_cache},
        {"test_session_ffn_block_validation_errors",
         test_session_ffn_block_validation_errors},
        {"test_session_token_ffn_block_uses_prompt_embedding",
         test_session_token_ffn_block_uses_prompt_embedding},
        {"test_session_token_ffn_block_validation_errors",
         test_session_token_ffn_block_validation_errors},
        {"test_session_shortconv_uses_runner_cache", test_session_shortconv_uses_runner_cache},
        {"test_session_token_shortconv_uses_prompt_embedding_and_state",
         test_session_token_shortconv_uses_prompt_embedding_and_state},
        {"test_session_token_shortconv_validation_errors",
         test_session_token_shortconv_validation_errors},
        {"test_session_token_ffn_logits_projects_block_output",
         test_session_token_ffn_logits_projects_block_output},
        {"test_session_token_ffn_logits_validation_errors",
         test_session_token_ffn_logits_validation_errors},
        {"test_session_token_standard_block_int8_ffn_logits_projects_block_output",
         test_session_token_standard_block_int8_ffn_logits_projects_block_output},
        {"test_session_token_standard_block_int8_ffn_logits_fuses_rmsnorm_inputs",
         test_session_token_standard_block_int8_ffn_logits_fuses_rmsnorm_inputs},
        {"test_session_token_standard_block_int8_ffn_logits_f16_projects_block_output",
         test_session_token_standard_block_int8_ffn_logits_f16_projects_block_output},
        {"test_session_token_standard_block_int8_ffn_logits_validation_errors",
         test_session_token_standard_block_int8_ffn_logits_validation_errors},
        {"test_session_int8_ffn_block_uses_post_attention_norm_fallback",
         test_session_int8_ffn_block_uses_post_attention_norm_fallback},
        {"test_session_prefill_standard_block_int8_ffn_logits_projects_sequence",
         test_session_prefill_standard_block_int8_ffn_logits_projects_sequence},
        {"test_session_prefill_standard_block_int8_ffn_logits_f16_projects_sequence",
         test_session_prefill_standard_block_int8_ffn_logits_f16_projects_sequence},
        {"test_session_prefill_standard_block_int8_ffn_logits_validation_errors",
         test_session_prefill_standard_block_int8_ffn_logits_validation_errors},
        {"test_session_token_standard_block_logits_projects_block_output",
         test_session_token_standard_block_logits_projects_block_output},
        {"test_session_token_standard_block_logits_f16_projects_block_output",
         test_session_token_standard_block_logits_f16_projects_block_output},
        {"test_session_token_standard_block_logits_int8_qkv_projects_block_output",
         test_session_token_standard_block_logits_int8_qkv_projects_block_output},
        {"test_session_token_standard_block_logits_int8_qkv_fuses_attention_rmsnorm",
         test_session_token_standard_block_logits_int8_qkv_fuses_attention_rmsnorm},
        {"test_session_token_standard_block_logits_validation_errors",
         test_session_token_standard_block_logits_validation_errors},
        {"test_session_token_shortconv_logits_projects_block_output",
         test_session_token_shortconv_logits_projects_block_output},
        {"test_session_token_shortconv_logits_validation_errors",
         test_session_token_shortconv_logits_validation_errors},
        {"test_session_token_shortconv_ffn_logits_projects_block_output",
         test_session_token_shortconv_ffn_logits_projects_block_output},
        {"test_session_token_shortconv_ffn_logits_validation_errors",
         test_session_token_shortconv_ffn_logits_validation_errors},
        {"test_session_token_layer_pipeline_wraps_composed_path",
         test_session_token_layer_pipeline_wraps_composed_path},
        {"test_session_token_layer_pipeline_validation_errors",
         test_session_token_layer_pipeline_validation_errors},
        {"test_session_token_layer_sequence_pipeline_runs_contiguous_layers",
         test_session_token_layer_sequence_pipeline_runs_contiguous_layers},
        {"test_session_token_layer_sequence_pipeline_validation_errors",
         test_session_token_layer_sequence_pipeline_validation_errors},
    }};

    auto matches_requested_filter = [&](const char* name) {
      if (argc <= 1) {
        return true;
      }
      for (int index = 1; index < argc; ++index) {
        const std::string filter = argv[index];
        if (filter == name || std::string(name).find(filter) != std::string::npos) {
          return true;
        }
      }
      return false;
    };

    bool ran_any = false;
    for (const auto& test : tests) {
      if (!matches_requested_filter(test.name)) {
        continue;
      }
      ran_any = true;
      test.run();
    }

    if (!ran_any) {
      throw std::runtime_error("no CUDA session layer block tests matched the requested filter");
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA session layer block test failed: " << error.what() << "\n";
    return 1;
  }
}
