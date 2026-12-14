#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cubulate/cuda/buffer.hpp"
#include "cubulate/cuda/timing.hpp"
#include "cubulate/gguf/quantization.hpp"
#include "cubulate/gguf/reader.hpp"
#include "cubulate/runtime/cuda_int8_attention.hpp"
#include "cubulate/runtime/int8_execution.hpp"

namespace {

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

std::vector<std::uint8_t> f32_payload(std::uint64_t element_count) {
  std::vector<float> values(static_cast<std::size_t>(element_count));
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<float>((i % 17) + 1) / 17.0F;
  }
  std::vector<std::uint8_t> bytes(values.size() * sizeof(float));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return bytes;
}

std::vector<std::uint8_t> opaque_payload(std::uint32_t ggml_type, std::uint64_t element_count) {
  const auto layout = cubulate::gguf::ggml_type_layout(ggml_type);
  if (!layout.has_value()) {
    throw std::runtime_error("unsupported opaque fixture tensor type");
  }
  const auto block_count = (element_count + layout->block_size - 1) / layout->block_size;
  return std::vector<std::uint8_t>(static_cast<std::size_t>(block_count * layout->type_size));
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

TensorFixtureSpec make_tensor_spec(const std::string& name, std::uint32_t ggml_type,
                                   std::vector<std::uint64_t> dimensions) {
  TensorFixtureSpec spec;
  spec.name = name;
  spec.ggml_type = ggml_type;
  spec.dimensions = std::move(dimensions);
  const auto element_count = cubulate::gguf::tensor_element_count(spec.dimensions, spec.name);
  switch (ggml_type) {
    case 12:
      spec.payload =
          repeat_block(q4_k_sample_block(), static_cast<std::size_t>(element_count / 256));
      break;
    case 13:
      spec.payload =
          repeat_block(q5_k_sample_block(), static_cast<std::size_t>(element_count / 256));
      break;
    case 14:
      spec.payload =
          repeat_block(q6_k_sample_block(), static_cast<std::size_t>(element_count / 256));
      break;
    case 0:
      spec.payload = f32_payload(element_count);
      break;
    default:
      spec.payload = opaque_payload(ggml_type, element_count);
      break;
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

ScopedFixtureFile write_attention_fixture(const std::string& stem, const TensorFixtureSpec& q,
                                          const TensorFixtureSpec& k, const TensorFixtureSpec& v) {
  const auto path = unique_temp_path(stem);
  std::ofstream output(path, std::ios::binary);
  if (!output) {
    throw std::runtime_error("failed to create temporary attention fixture");
  }

  const std::vector<TensorFixtureSpec> tensors{q, k, v};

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

std::vector<float> make_hidden_input(std::size_t hidden_size) {
  std::vector<float> input(hidden_size);
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>((i % 17) + 1) / 17.0F;
  }
  return input;
}

std::vector<float> cpu_rms_norm(const std::vector<float>& input, const std::vector<float>& weight,
                                float epsilon) {
  expect(input.size() == weight.size(), "RMSNorm reference shape mismatch");
  float sum = 0.0F;
  for (const auto value : input) {
    sum += value * value;
  }
  const auto inv_rms = std::sqrt(1.0F / (sum / static_cast<float>(input.size()) + epsilon));
  std::vector<float> output(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    output[i] = input[i] * inv_rms * weight[i];
  }
  return output;
}

const cubulate::gguf::TensorInfo& find_tensor_or_throw(const cubulate::gguf::ModelInfo& info,
                                                   const std::string& tensor_name,
                                                   const std::string& context) {
  const auto found = std::find_if(info.tensors.begin(), info.tensors.end(),
                                  [&](const auto& tensor) { return tensor.name == tensor_name; });
  if (found == info.tensors.end()) {
    throw std::runtime_error(context + " missing tensor: " + tensor_name);
  }
  return *found;
}

std::vector<std::uint8_t> read_tensor_bytes(const cubulate::gguf::ModelInfo& info,
                                            const cubulate::gguf::TensorInfo& tensor,
                                            std::uint64_t bytes) {
  std::vector<std::uint8_t> encoded(static_cast<std::size_t>(bytes));
  std::ifstream input(info.path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("failed to open GGUF fixture");
  }
  input.seekg(static_cast<std::streamoff>(tensor.absolute_offset));
  input.read(reinterpret_cast<char*>(encoded.data()), static_cast<std::streamsize>(encoded.size()));
  if (!input) {
    throw std::runtime_error("failed to read tensor bytes");
  }
  return encoded;
}

struct CpuInt8Tensor {
  cubulate::runtime::Int8WeightMatrix packed;
  std::uint64_t required_encoded_bytes{};
};

CpuInt8Tensor load_cpu_int8_tensor(const cubulate::gguf::ModelInfo& info,
                                   const std::string& tensor_name, const std::string& context) {
  const auto& tensor = find_tensor_or_throw(info, tensor_name, context);
  const auto element_count = cubulate::gguf::tensor_element_count(tensor.dimensions, tensor.name);
  cubulate::gguf::QuantContractRequest request;
  request.tensor_name = tensor.name;
  request.ggml_type = tensor.ggml_type;
  request.element_count = element_count;
  request.encoded_span_bytes = tensor.logical_size.value_or(tensor.physical_size);
  const auto contract = cubulate::gguf::validate_quant_contract(request);
  if (!contract.ok) {
    throw std::runtime_error(context + " quant contract failed");
  }

  const auto encoded = read_tensor_bytes(info, tensor, contract.required_encoded_bytes);
  const auto dequantized = cubulate::gguf::dequantize_to_f32(tensor.ggml_type, encoded, element_count,
                                                         static_cast<std::size_t>(element_count));
  if (!dequantized.ok) {
    throw std::runtime_error(context + " dequantize failed: " + dequantized.error);
  }

  CpuInt8Tensor result;
  result.required_encoded_bytes = contract.required_encoded_bytes;
  result.packed = cubulate::runtime::repack_weights_to_int8_rowwise(
      dequantized.values, tensor.dimensions[1], tensor.dimensions[0]);
  return result;
}

std::pair<std::size_t, float> compare_f32(std::span<const float> actual,
                                          std::span<const float> expected, float tolerance) {
  std::size_t mismatch_count = 0;
  float max_abs_error = 0.0F;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const auto error = std::fabs(actual[i] - expected[i]);
    max_abs_error = std::max(max_abs_error, error);
    if (error > tolerance) {
      ++mismatch_count;
    }
  }
  return {mismatch_count, max_abs_error};
}

void test_executor_success() {
  auto model = write_attention_fixture("nexallm_cuda_int8_attention",
                                       make_tensor_spec("blk.0.attn_q.weight", 13, {64, 16}),
                                       make_tensor_spec("blk.0.attn_k.weight", 14, {64, 8}),
                                       make_tensor_spec("blk.0.attn_v.weight", 12, {64, 8}));

  cubulate::runtime::CudaInt8AttentionQkvOptions options;
  options.model_path = model.path.string();
  options.device_index = 0;
  options.layer_index = 0;

  cubulate::runtime::CudaInt8AttentionQkvExecutor executor(options);
  expect(executor.device_index() == 0, "unexpected device index");
  expect(executor.hidden_size() == 64, "unexpected hidden size");
  expect(executor.attention_q_size() == 16, "unexpected q size");
  expect(executor.attention_kv_size() == 8, "unexpected kv size");
  expect(executor.execution_format() == "ExecW8A8RowwiseSymmetric", "unexpected execution format");
  expect(executor.q().required_encoded_bytes == 704, "unexpected q bytes");
  expect(executor.k().required_encoded_bytes == 420, "unexpected k bytes");
  expect(executor.v().required_encoded_bytes == 288, "unexpected v bytes");
  expect(executor.input_quant_buffer().size_bytes() == 64, "unexpected input quant buffer size");
  expect(executor.q_output_buffer().size_bytes() == 64, "unexpected q output buffer size");
  expect(executor.k_output_buffer().size_bytes() == 32, "unexpected k output buffer size");
  expect(executor.v_output_buffer().size_bytes() == 32, "unexpected v output buffer size");

  cubulate::gguf::Reader reader;
  const auto info = reader.read(model.path.string());
  const auto q_cpu = load_cpu_int8_tensor(info, "blk.0.attn_q.weight", "q cpu reference");
  const auto k_cpu = load_cpu_int8_tensor(info, "blk.0.attn_k.weight", "k cpu reference");
  const auto v_cpu = load_cpu_int8_tensor(info, "blk.0.attn_v.weight", "v cpu reference");

  const auto hidden = make_hidden_input(64);
  const auto input_activation = cubulate::runtime::quantize_activation_to_int8(hidden);
  const auto q_result = cubulate::runtime::matvec_int8_rowwise(q_cpu.packed, input_activation, 16);
  const auto k_result = cubulate::runtime::matvec_int8_rowwise(k_cpu.packed, input_activation, 8);
  const auto v_result = cubulate::runtime::matvec_int8_rowwise(v_cpu.packed, input_activation, 8);

  cubulate::cuda::DeviceBuffer hidden_buffer(hidden.size() * sizeof(float), 0);
  hidden_buffer.copy_from_host(hidden.data(), hidden.size() * sizeof(float));

  const auto execution = executor.run(hidden_buffer);
  expect(execution.hidden_size == 64, "unexpected execution hidden size");
  expect(execution.attention_q_size == 16, "unexpected execution q size");
  expect(execution.attention_kv_size == 8, "unexpected execution kv size");
  expect(execution.execution_format == "ExecW8A8RowwiseSymmetric",
         "unexpected execution result format");
  expect(execution.input_quant.output_bytes == 64, "unexpected input quant bytes");
  expect(execution.q_projection.output_bytes == 64, "unexpected q output bytes");
  expect(execution.k_projection.output_bytes == 32, "unexpected k output bytes");
  expect(execution.v_projection.output_bytes == 32, "unexpected v output bytes");
  expect(execution.k_projection.kernel_elapsed_ms > 0.0, "expected positive k kernel timing");
  expect(execution.v_projection.kernel_elapsed_ms > 0.0, "expected positive v kernel timing");

  std::vector<std::int8_t> input_quant_cuda(64);
  executor.input_quant_buffer().copy_to_host(input_quant_cuda.data(),
                                             execution.input_quant.output_bytes);
  expect(input_quant_cuda == input_activation.values, "input quant mismatch");
  expect(std::fabs(execution.input_quant.scale - input_activation.scale) <= 0.000001F,
         "unexpected input scale");
  expect(std::fabs(execution.input_quant.max_abs - input_activation.max_abs) <= 0.000001F,
         "unexpected input max abs");

  std::vector<float> q_cuda(q_result.output.size());
  executor.q_output_buffer().copy_to_host(q_cuda.data(), execution.q_projection.output_bytes);
  const auto q_compare = compare_f32(q_cuda, q_result.output, 0.000001F);
  expect(q_compare.first == 0, "q projection mismatch");

  std::vector<float> k_cuda(k_result.output.size());
  executor.k_output_buffer().copy_to_host(k_cuda.data(), execution.k_projection.output_bytes);
  const auto k_compare = compare_f32(k_cuda, k_result.output, 0.000001F);
  expect(k_compare.first == 0, "k projection mismatch");

  std::vector<float> v_cuda(v_result.output.size());
  executor.v_output_buffer().copy_to_host(v_cuda.data(), execution.v_projection.output_bytes);
  const auto v_compare = compare_f32(v_cuda, v_result.output, 0.000001F);
  expect(v_compare.first == 0, "v projection mismatch");

  cubulate::runtime::CudaInt8AttentionQkvExecutionResult fast_execution;
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    fast_execution = executor.run(hidden_buffer);
  }
  expect(fast_execution.input_quant.scale_device_resident,
         "fast attention input scale should remain device resident");
  expect(fast_execution.q_projection.input_scale_device_resident,
         "fast attention Q should consume a device scale");
  expect(fast_execution.k_projection.input_scale_device_resident,
         "fast attention K should consume a device scale");
  expect(fast_execution.v_projection.input_scale_device_resident,
         "fast attention V should consume a device scale");
  executor.q_output_buffer().copy_to_host(q_cuda.data(), fast_execution.q_projection.output_bytes);
  executor.k_output_buffer().copy_to_host(k_cuda.data(), fast_execution.k_projection.output_bytes);
  executor.v_output_buffer().copy_to_host(v_cuda.data(), fast_execution.v_projection.output_bytes);
  expect(compare_f32(q_cuda, q_result.output, 0.00001F).first == 0,
         "fast attention Q projection mismatch");
  expect(compare_f32(k_cuda, k_result.output, 0.00001F).first == 0,
         "fast attention K projection mismatch");
  expect(compare_f32(v_cuda, v_result.output, 0.00001F).first == 0,
         "fast attention V projection mismatch");
}

void test_executor_success_f32_source() {
  auto model = write_attention_fixture("nexallm_cuda_int8_attention_f32",
                                       make_tensor_spec("blk.0.attn_q.weight", 0, {64, 16}),
                                       make_tensor_spec("blk.0.attn_k.weight", 0, {64, 8}),
                                       make_tensor_spec("blk.0.attn_v.weight", 0, {64, 8}));

  cubulate::runtime::CudaInt8AttentionQkvOptions options;
  options.model_path = model.path.string();
  options.device_index = 0;
  options.layer_index = 0;

  cubulate::runtime::CudaInt8AttentionQkvExecutor executor(options);
  expect(executor.q().ggml_type == 0, "unexpected F32 q type");
  expect(executor.k().ggml_type == 0, "unexpected F32 k type");
  expect(executor.v().ggml_type == 0, "unexpected F32 v type");
  expect(executor.q().required_encoded_bytes == 64U * 16U * sizeof(float),
         "unexpected F32 q bytes");
  expect(executor.k().required_encoded_bytes == 64U * 8U * sizeof(float), "unexpected F32 k bytes");
  expect(executor.v().required_encoded_bytes == 64U * 8U * sizeof(float), "unexpected F32 v bytes");

  cubulate::gguf::Reader reader;
  const auto info = reader.read(model.path.string());
  const auto q_cpu = load_cpu_int8_tensor(info, "blk.0.attn_q.weight", "q cpu reference");
  const auto k_cpu = load_cpu_int8_tensor(info, "blk.0.attn_k.weight", "k cpu reference");
  const auto v_cpu = load_cpu_int8_tensor(info, "blk.0.attn_v.weight", "v cpu reference");

  const auto hidden = make_hidden_input(64);
  const auto input_activation = cubulate::runtime::quantize_activation_to_int8(hidden);
  const auto q_result = cubulate::runtime::matvec_int8_rowwise(q_cpu.packed, input_activation, 16);
  const auto k_result = cubulate::runtime::matvec_int8_rowwise(k_cpu.packed, input_activation, 8);
  const auto v_result = cubulate::runtime::matvec_int8_rowwise(v_cpu.packed, input_activation, 8);

  cubulate::cuda::DeviceBuffer hidden_buffer(hidden.size() * sizeof(float), 0);
  hidden_buffer.copy_from_host(hidden.data(), hidden.size() * sizeof(float));
  const auto execution = executor.run(hidden_buffer);
  expect(execution.execution_format == "ExecW8A8RowwiseSymmetric",
         "unexpected F32 execution format");
  expect(execution.k_projection.kernel_elapsed_ms > 0.0, "expected positive F32 k timing");
  expect(execution.v_projection.kernel_elapsed_ms > 0.0, "expected positive F32 v timing");

  std::vector<float> q_cuda(q_result.output.size());
  executor.q_output_buffer().copy_to_host(q_cuda.data(), execution.q_projection.output_bytes);
  expect(compare_f32(q_cuda, q_result.output, 0.000001F).first == 0, "F32 q projection mismatch");

  std::vector<float> k_cuda(k_result.output.size());
  executor.k_output_buffer().copy_to_host(k_cuda.data(), execution.k_projection.output_bytes);
  expect(compare_f32(k_cuda, k_result.output, 0.000001F).first == 0, "F32 k projection mismatch");

  std::vector<float> v_cuda(v_result.output.size());
  executor.v_output_buffer().copy_to_host(v_cuda.data(), execution.v_projection.output_bytes);
  expect(compare_f32(v_cuda, v_result.output, 0.000001F).first == 0, "F32 v projection mismatch");
}

void test_executor_fused_rmsnorm_quantized_input() {
  auto model = write_attention_fixture("nexallm_cuda_int8_attention_fused_rmsnorm",
                                       make_tensor_spec("blk.0.attn_q.weight", 13, {64, 16}),
                                       make_tensor_spec("blk.0.attn_k.weight", 14, {64, 8}),
                                       make_tensor_spec("blk.0.attn_v.weight", 12, {64, 8}));

  cubulate::runtime::CudaInt8AttentionQkvOptions options;
  options.model_path = model.path.string();
  options.device_index = 0;
  options.layer_index = 0;
  cubulate::runtime::CudaInt8AttentionQkvExecutor executor(options);

  cubulate::gguf::Reader reader;
  const auto info = reader.read(model.path.string());
  const auto q_cpu = load_cpu_int8_tensor(info, "blk.0.attn_q.weight", "fused Q reference");
  const auto k_cpu = load_cpu_int8_tensor(info, "blk.0.attn_k.weight", "fused K reference");
  const auto v_cpu = load_cpu_int8_tensor(info, "blk.0.attn_v.weight", "fused V reference");

  const auto input = make_hidden_input(64);
  std::vector<float> norm_weight(input.size());
  for (std::size_t i = 0; i < norm_weight.size(); ++i) {
    norm_weight[i] = 0.75F + static_cast<float>(i % 9) * 0.0625F;
  }
  constexpr float kEpsilon = 1e-5F;
  const auto norm_reference = cpu_rms_norm(input, norm_weight, kEpsilon);
  const auto activation_reference = cubulate::runtime::quantize_activation_to_int8(norm_reference);
  const auto q_reference =
      cubulate::runtime::matvec_int8_rowwise(q_cpu.packed, activation_reference, 16);
  const auto k_reference =
      cubulate::runtime::matvec_int8_rowwise(k_cpu.packed, activation_reference, 8);
  const auto v_reference =
      cubulate::runtime::matvec_int8_rowwise(v_cpu.packed, activation_reference, 8);

  cubulate::cuda::DeviceBuffer input_buffer(input.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer norm_weight_buffer(norm_weight.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer norm_reference_buffer(norm_reference.size() * sizeof(float), 0);
  input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));
  norm_weight_buffer.copy_from_host(norm_weight.data(), norm_weight.size() * sizeof(float));
  norm_reference_buffer.copy_from_host(norm_reference.data(),
                                       norm_reference.size() * sizeof(float));

  cubulate::runtime::CudaInt8AttentionQkvExecutionResult unfused_execution;
  cubulate::runtime::CudaInt8AttentionQkvExecutionResult fused_execution;
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    unfused_execution = executor.run(norm_reference_buffer);
    fused_execution =
        executor.run_fused_rmsnorm_quantized(input_buffer, norm_weight_buffer, kEpsilon);
  }
  expect(fused_execution.input_rmsnorm_int8_fused,
         "expected fused RMSNorm INT8 attention execution");
  expect(fused_execution.input_quant.scale_device_resident,
         "expected fused RMSNorm scale to remain device resident");
  expect(fused_execution.q_projection.input_scale_device_resident,
         "expected fused Q projection to consume a device scale");
  expect(fused_execution.k_projection.input_scale_device_resident,
         "expected fused K projection to consume a device scale");
  expect(fused_execution.v_projection.input_scale_device_resident,
         "expected fused V projection to consume a device scale");

  std::vector<std::int8_t> input_quant_cuda(input.size());
  executor.input_quant_buffer().copy_to_host(input_quant_cuda.data(), input_quant_cuda.size());
  expect(input_quant_cuda == activation_reference.values,
         "fused RMSNorm INT8 activation mismatch against CPU reference");

  std::vector<float> q_cuda(q_reference.output.size());
  std::vector<float> k_cuda(k_reference.output.size());
  std::vector<float> v_cuda(v_reference.output.size());
  executor.q_output_buffer().copy_to_host(q_cuda.data(), fused_execution.q_projection.output_bytes);
  executor.k_output_buffer().copy_to_host(k_cuda.data(), fused_execution.k_projection.output_bytes);
  executor.v_output_buffer().copy_to_host(v_cuda.data(), fused_execution.v_projection.output_bytes);
  expect(compare_f32(q_cuda, q_reference.output, 0.00001F).first == 0,
         "fused RMSNorm Q projection mismatch");
  expect(compare_f32(k_cuda, k_reference.output, 0.00001F).first == 0,
         "fused RMSNorm K projection mismatch");
  expect(compare_f32(v_cuda, v_reference.output, 0.00001F).first == 0,
         "fused RMSNorm V projection mismatch");

  std::vector<float> unfused_q(q_reference.output.size());
  // The executor output buffers now contain the fused result, so run the established
  // F32-norm plus INT8 path once more and compare both execution routes directly.
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    unfused_execution = executor.run(norm_reference_buffer);
  }
  executor.q_output_buffer().copy_to_host(unfused_q.data(),
                                          unfused_execution.q_projection.output_bytes);
  expect(compare_f32(unfused_q, q_cuda, 0.00001F).first == 0,
         "fused RMSNorm and materialized-norm Q projections differ");

  expect_throws("fused RMSNorm timing mode", [&]() {
    (void)executor.run_fused_rmsnorm_quantized(input_buffer, norm_weight_buffer, kEpsilon);
  });
}

void test_output_executor_fused_rmsnorm_quantized_input() {
  auto model = write_attention_fixture("nexallm_cuda_int8_attention_output_fused_rmsnorm",
                                       make_tensor_spec("output.weight", 13, {64, 16}),
                                       make_tensor_spec("unused_k.weight", 14, {64, 8}),
                                       make_tensor_spec("unused_v.weight", 12, {64, 8}));

  cubulate::runtime::CudaInt8AttentionOutputOptions options;
  options.model_path = model.path.string();
  options.device_index = 0;
  options.attention_q_size = 64;
  options.output_tensor_name = "output.weight";
  cubulate::runtime::CudaInt8AttentionOutputExecutor executor(options);

  cubulate::gguf::Reader reader;
  const auto info = reader.read(model.path.string());
  const auto output_cpu =
      load_cpu_int8_tensor(info, "output.weight", "fused output projection reference");
  const auto input = make_hidden_input(64);
  std::vector<float> norm_weight(input.size());
  for (std::size_t i = 0; i < norm_weight.size(); ++i) {
    norm_weight[i] = 0.75F + static_cast<float>(i % 9) * 0.0625F;
  }
  constexpr float kEpsilon = 1e-5F;
  const auto norm_reference = cpu_rms_norm(input, norm_weight, kEpsilon);
  const auto activation_reference = cubulate::runtime::quantize_activation_to_int8(norm_reference);
  const auto output_reference =
      cubulate::runtime::matvec_int8_rowwise(output_cpu.packed, activation_reference, 16);

  cubulate::cuda::DeviceBuffer input_buffer(input.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer norm_weight_buffer(norm_weight.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer norm_reference_buffer(norm_reference.size() * sizeof(float), 0);
  input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));
  norm_weight_buffer.copy_from_host(norm_weight.data(), norm_weight.size() * sizeof(float));
  norm_reference_buffer.copy_from_host(norm_reference.data(),
                                       norm_reference.size() * sizeof(float));

  cubulate::runtime::CudaInt8AttentionOutputExecutionResult unfused_execution;
  cubulate::runtime::CudaInt8AttentionOutputExecutionResult fused_execution;
  std::vector<float> unfused_output(output_reference.output.size());
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    unfused_execution = executor.run(norm_reference_buffer);
  }
  executor.output_buffer().copy_to_host(unfused_output.data(),
                                        unfused_execution.output_projection.output_bytes);
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    fused_execution =
        executor.run_fused_rmsnorm_quantized(input_buffer, norm_weight_buffer, kEpsilon);
  }
  expect(fused_execution.input_rmsnorm_int8_fused, "expected fused RMSNorm INT8 output execution");
  expect(fused_execution.input_quant.scale_device_resident,
         "expected fused RMSNorm output scale to remain device resident");
  expect(fused_execution.output_projection.input_scale_device_resident,
         "expected fused output projection to consume a device scale");

  std::vector<std::int8_t> input_quant_cuda(input.size());
  executor.input_quant_buffer().copy_to_host(input_quant_cuda.data(), input_quant_cuda.size());
  expect(input_quant_cuda == activation_reference.values,
         "fused RMSNorm INT8 output activation mismatch against CPU reference");

  std::vector<float> fused_output(output_reference.output.size());
  executor.output_buffer().copy_to_host(fused_output.data(),
                                        fused_execution.output_projection.output_bytes);
  expect(compare_f32(fused_output, output_reference.output, 0.00001F).first == 0,
         "fused RMSNorm output projection mismatch");
  expect(compare_f32(fused_output, unfused_output, 0.00001F).first == 0,
         "fused RMSNorm and materialized-norm output projections differ");

  expect_throws("fused RMSNorm output timing mode", [&]() {
    (void)executor.run_fused_rmsnorm_quantized(input_buffer, norm_weight_buffer, kEpsilon);
  });
}

void test_constructor_validation_errors() {
  {
    cubulate::runtime::CudaInt8AttentionQkvOptions options;
    options.device_index = 0;
    expect_throws("empty model path",
                  [&]() { (void)cubulate::runtime::CudaInt8AttentionQkvExecutor(options); });
  }
  {
    auto model = write_attention_fixture("nexallm_cuda_int8_attention_bad_hidden",
                                         make_tensor_spec("blk.0.attn_q.weight", 13, {64, 16}),
                                         make_tensor_spec("blk.0.attn_k.weight", 14, {32, 8}),
                                         make_tensor_spec("blk.0.attn_v.weight", 12, {64, 8}));
    cubulate::runtime::CudaInt8AttentionQkvOptions options;
    options.model_path = model.path.string();
    options.device_index = 0;
    expect_throws("bad hidden shape",
                  [&]() { (void)cubulate::runtime::CudaInt8AttentionQkvExecutor(options); });
  }
  {
    auto model = write_attention_fixture("nexallm_cuda_int8_attention_bad_type",
                                         make_tensor_spec("blk.0.attn_q.weight", 10, {64, 16}),
                                         make_tensor_spec("blk.0.attn_k.weight", 14, {64, 8}),
                                         make_tensor_spec("blk.0.attn_v.weight", 12, {64, 8}));
    cubulate::runtime::CudaInt8AttentionQkvOptions options;
    options.model_path = model.path.string();
    options.device_index = 0;
    expect_throws("unsupported q type",
                  [&]() { (void)cubulate::runtime::CudaInt8AttentionQkvExecutor(options); });
  }
}

void test_run_validation_errors() {
  auto model = write_attention_fixture("nexallm_cuda_int8_attention_run",
                                       make_tensor_spec("blk.0.attn_q.weight", 13, {64, 16}),
                                       make_tensor_spec("blk.0.attn_k.weight", 14, {64, 8}),
                                       make_tensor_spec("blk.0.attn_v.weight", 12, {64, 8}));

  cubulate::runtime::CudaInt8AttentionQkvOptions options;
  options.model_path = model.path.string();
  options.device_index = 0;
  cubulate::runtime::CudaInt8AttentionQkvExecutor executor(options);

  const auto hidden = make_hidden_input(64);
  cubulate::cuda::DeviceBuffer valid_hidden(hidden.size() * sizeof(float), 0);
  valid_hidden.copy_from_host(hidden.data(), hidden.size() * sizeof(float));
  (void)valid_hidden;

  {
    cubulate::cuda::DeviceBuffer small_hidden((hidden.size() - 1) * sizeof(float), 0);
    expect_throws("small input buffer", [&]() { (void)executor.run(small_hidden); });
  }
}

}  // namespace

int main() {
  try {
    test_executor_success();
    test_executor_success_f32_source();
    test_executor_fused_rmsnorm_quantized_input();
    test_output_executor_fused_rmsnorm_quantized_input();
    test_constructor_validation_errors();
    test_run_validation_errors();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA INT8 attention runtime test failed: " << error.what() << "\n";
    return 1;
  }
}
