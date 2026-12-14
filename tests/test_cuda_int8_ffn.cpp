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
#include "cubulate/runtime/cuda_int8_ffn.hpp"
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

ScopedFixtureFile write_ffn_fixture(const std::string& stem, const TensorFixtureSpec& gate,
                                    const TensorFixtureSpec& up, const TensorFixtureSpec& down) {
  const auto path = unique_temp_path(stem);
  std::ofstream output(path, std::ios::binary);
  if (!output) {
    throw std::runtime_error("failed to create temporary FFN fixture");
  }

  const std::vector<TensorFixtureSpec> tensors{gate, up, down};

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

std::vector<float> silu_gate_reference(std::span<const float> gate, std::span<const float> up) {
  std::vector<float> output(gate.size());
  for (std::size_t i = 0; i < gate.size(); ++i) {
    const auto value = gate[i];
    output[i] = (value / (1.0F + std::exp(-value))) * up[i];
  }
  return output;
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
  auto model = write_ffn_fixture("nexallm_cuda_int8_ffn",
                                 make_tensor_spec("blk.0.ffn_gate.weight", 13, {64, 8}),
                                 make_tensor_spec("blk.0.ffn_up.weight", 14, {64, 8}),
                                 make_tensor_spec("blk.0.ffn_down.weight", 12, {8, 64}));

  cubulate::runtime::CudaInt8FfnOptions options;
  options.model_path = model.path.string();
  options.device_index = 0;
  options.layer_index = 0;

  cubulate::runtime::CudaInt8FfnExecutor executor(options);
  expect(executor.device_index() == 0, "unexpected device index");
  expect(executor.hidden_size() == 64, "unexpected hidden size");
  expect(executor.ffn_intermediate_size() == 8, "unexpected intermediate size");
  expect(executor.execution_format() == "ExecW8A8RowwiseSymmetric", "unexpected execution format");
  expect(executor.gate().required_encoded_bytes == 352, "unexpected gate bytes");
  expect(executor.up().required_encoded_bytes == 420, "unexpected up bytes");
  expect(executor.down().required_encoded_bytes == 288, "unexpected down bytes");
  expect(executor.input_quant_buffer().size_bytes() == 64, "unexpected input quant buffer size");
  expect(executor.gate_output_buffer().size_bytes() == 32, "unexpected gate output buffer size");
  expect(executor.up_output_buffer().size_bytes() == 32, "unexpected up output buffer size");
  expect(executor.fused_output_buffer().size_bytes() == 32, "unexpected fused output buffer size");
  expect(executor.fused_quant_buffer().size_bytes() == 8, "unexpected fused quant buffer size");

  cubulate::gguf::Reader reader;
  const auto info = reader.read(model.path.string());
  const auto gate_cpu = load_cpu_int8_tensor(info, "blk.0.ffn_gate.weight", "gate cpu reference");
  const auto up_cpu = load_cpu_int8_tensor(info, "blk.0.ffn_up.weight", "up cpu reference");
  const auto down_cpu = load_cpu_int8_tensor(info, "blk.0.ffn_down.weight", "down cpu reference");

  const auto hidden = make_hidden_input(64);
  const auto input_activation = cubulate::runtime::quantize_activation_to_int8(hidden);
  const auto gate_result = cubulate::runtime::matvec_int8_rowwise(gate_cpu.packed, input_activation, 8);
  const auto up_result = cubulate::runtime::matvec_int8_rowwise(up_cpu.packed, input_activation, 8);
  const auto fused_cpu = silu_gate_reference(gate_result.output, up_result.output);
  const auto fused_activation = cubulate::runtime::quantize_activation_to_int8(fused_cpu);
  const auto down_result =
      cubulate::runtime::matvec_int8_rowwise(down_cpu.packed, fused_activation, 64);

  cubulate::cuda::DeviceBuffer hidden_buffer(hidden.size() * sizeof(float), 0);
  hidden_buffer.copy_from_host(hidden.data(), hidden.size() * sizeof(float));
  cubulate::cuda::DeviceBuffer output_buffer(down_result.output.size() * sizeof(float), 0);

  const auto execution = executor.run(hidden_buffer, output_buffer);
  expect(execution.hidden_size == 64, "unexpected execution hidden size");
  expect(execution.ffn_intermediate_size == 8, "unexpected execution intermediate size");
  expect(execution.execution_format == "ExecW8A8RowwiseSymmetric",
         "unexpected execution result format");
  expect(execution.input_quant.output_bytes == 64, "unexpected input quant bytes");
  expect(execution.gate_projection.output_bytes == 32, "unexpected gate output bytes");
  expect(execution.up_projection.output_bytes == 32, "unexpected up output bytes");
  expect(execution.fuse.output_bytes == 32, "unexpected fuse output bytes");
  expect(execution.fused_quant.output_bytes == 8, "unexpected fused quant bytes");
  expect(execution.down_projection.output_bytes == 256, "unexpected output bytes");
  expect(execution.output_buffer_bytes == 256, "unexpected output buffer bytes");

  std::vector<std::int8_t> input_quant_cuda(64);
  executor.input_quant_buffer().copy_to_host(input_quant_cuda.data(),
                                             execution.input_quant.output_bytes);
  expect(input_quant_cuda == input_activation.values, "input quant mismatch");
  expect(std::fabs(execution.input_quant.scale - input_activation.scale) <= 0.000001F,
         "unexpected input scale");
  expect(std::fabs(execution.input_quant.max_abs - input_activation.max_abs) <= 0.000001F,
         "unexpected input max abs");

  std::vector<float> gate_cuda(gate_result.output.size());
  executor.gate_output_buffer().copy_to_host(gate_cuda.data(),
                                             execution.gate_projection.output_bytes);
  const auto gate_compare = compare_f32(gate_cuda, gate_result.output, 0.000001F);
  expect(gate_compare.first == 0, "gate projection mismatch");

  std::vector<float> up_cuda(up_result.output.size());
  executor.up_output_buffer().copy_to_host(up_cuda.data(), execution.up_projection.output_bytes);
  const auto up_compare = compare_f32(up_cuda, up_result.output, 0.000001F);
  expect(up_compare.first == 0, "up projection mismatch");

  std::vector<float> fused_cuda(fused_cpu.size());
  executor.fused_output_buffer().copy_to_host(fused_cuda.data(), execution.fuse.output_bytes);
  const auto fused_compare = compare_f32(fused_cuda, fused_cpu, 0.00001F);
  expect(fused_compare.first == 0, "fused output mismatch");
  expect(std::fabs(execution.fused_quant.scale - fused_activation.scale) <= 0.00001F,
         "unexpected fused scale");
  expect(std::fabs(execution.fused_quant.max_abs - fused_activation.max_abs) <= 0.00001F,
         "unexpected fused max abs");

  std::vector<float> output_cuda(down_result.output.size());
  output_buffer.copy_to_host(output_cuda.data(), execution.down_projection.output_bytes);
  const auto output_compare = compare_f32(output_cuda, down_result.output, 0.0001F);
  expect(output_compare.first == 0, "output mismatch");

  cubulate::runtime::CudaInt8FfnExecutionResult fast_execution;
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    fast_execution = executor.run(hidden_buffer, output_buffer);
  }
  expect(fast_execution.input_quant.scale_device_resident,
         "fast FFN input scale should remain device resident");
  expect(fast_execution.fused_quant.scale_device_resident,
         "fast FFN fused scale should remain device resident");
  expect(fast_execution.gate_projection.input_scale_device_resident,
         "fast FFN gate projection should consume a device scale");
  expect(fast_execution.up_projection.input_scale_device_resident,
         "fast FFN up projection should consume a device scale");
  expect(fast_execution.down_projection.input_scale_device_resident,
         "fast FFN down projection should consume a device scale");
  output_buffer.copy_to_host(output_cuda.data(), fast_execution.down_projection.output_bytes);
  expect(compare_f32(output_cuda, down_result.output, 0.0001F).first == 0,
         "fast FFN output mismatch");
}

void test_executor_success_f32_source() {
  auto model = write_ffn_fixture("nexallm_cuda_int8_ffn_f32",
                                 make_tensor_spec("blk.0.ffn_gate.weight", 0, {64, 8}),
                                 make_tensor_spec("blk.0.ffn_up.weight", 0, {64, 8}),
                                 make_tensor_spec("blk.0.ffn_down.weight", 0, {8, 64}));

  cubulate::runtime::CudaInt8FfnOptions options;
  options.model_path = model.path.string();
  options.device_index = 0;
  options.layer_index = 0;

  cubulate::runtime::CudaInt8FfnExecutor executor(options);
  expect(executor.gate().ggml_type == 0, "unexpected F32 gate type");
  expect(executor.up().ggml_type == 0, "unexpected F32 up type");
  expect(executor.down().ggml_type == 0, "unexpected F32 down type");
  expect(executor.gate().required_encoded_bytes == 64U * 8U * sizeof(float),
         "unexpected F32 gate bytes");
  expect(executor.up().required_encoded_bytes == 64U * 8U * sizeof(float),
         "unexpected F32 up bytes");
  expect(executor.down().required_encoded_bytes == 8U * 64U * sizeof(float),
         "unexpected F32 down bytes");

  cubulate::gguf::Reader reader;
  const auto info = reader.read(model.path.string());
  const auto gate_cpu = load_cpu_int8_tensor(info, "blk.0.ffn_gate.weight", "gate cpu reference");
  const auto up_cpu = load_cpu_int8_tensor(info, "blk.0.ffn_up.weight", "up cpu reference");
  const auto down_cpu = load_cpu_int8_tensor(info, "blk.0.ffn_down.weight", "down cpu reference");

  const auto hidden = make_hidden_input(64);
  const auto input_activation = cubulate::runtime::quantize_activation_to_int8(hidden);
  const auto gate_result = cubulate::runtime::matvec_int8_rowwise(gate_cpu.packed, input_activation, 8);
  const auto up_result = cubulate::runtime::matvec_int8_rowwise(up_cpu.packed, input_activation, 8);
  const auto fused_cpu = silu_gate_reference(gate_result.output, up_result.output);
  const auto fused_activation = cubulate::runtime::quantize_activation_to_int8(fused_cpu);
  const auto down_result =
      cubulate::runtime::matvec_int8_rowwise(down_cpu.packed, fused_activation, 64);

  cubulate::cuda::DeviceBuffer hidden_buffer(hidden.size() * sizeof(float), 0);
  hidden_buffer.copy_from_host(hidden.data(), hidden.size() * sizeof(float));
  cubulate::cuda::DeviceBuffer output_buffer(down_result.output.size() * sizeof(float), 0);
  const auto execution = executor.run(hidden_buffer, output_buffer);
  expect(execution.execution_format == "ExecW8A8RowwiseSymmetric",
         "unexpected F32 FFN execution format");

  std::vector<float> output_cuda(down_result.output.size());
  output_buffer.copy_to_host(output_cuda.data(), execution.down_projection.output_bytes);
  expect(compare_f32(output_cuda, down_result.output, 0.0001F).first == 0,
         "F32 FFN output mismatch");
}

void test_executor_balanced_w6_profile() {
  auto model = write_ffn_fixture("nexallm_cuda_int8_ffn_balanced_w6",
                                 make_tensor_spec("blk.0.ffn_gate.weight", 13, {64, 8}),
                                 make_tensor_spec("blk.0.ffn_up.weight", 14, {64, 8}),
                                 make_tensor_spec("blk.0.ffn_down.weight", 12, {8, 64}));

  cubulate::runtime::CudaInt8FfnOptions options;
  options.model_path = model.path.string();
  options.device_index = 0;
  options.layer_index = 0;
  options.int8_weight_bits = 6;

  cubulate::runtime::CudaInt8FfnExecutor executor(options);
  expect(executor.execution_format() == "MixedW4W8A8RowwiseSymmetric",
         "unexpected balanced W6 execution format");
  expect(executor.gate().requested_weight_bits == 6, "unexpected balanced W6 gate request");
  expect(executor.gate().effective_weight_bits == 4, "balanced W6 gate should use W4");
  expect(executor.up().effective_weight_bits == 4, "balanced W6 up should use W4");
  expect(executor.down().effective_weight_bits == 8, "balanced W6 down should use W8");
  expect(executor.gate().quantization_profile == "balanced-w6",
         "unexpected balanced W6 profile name");
  expect(executor.gate().execution_format == "ExecW4A8RowwiseSymmetric",
         "unexpected balanced W6 gate format");
  expect(executor.down().execution_format == "ExecW8A8RowwiseSymmetric",
         "unexpected balanced W6 down format");
  expect(executor.gate().weight_value_bytes == 256, "balanced W6 gate was not packed to W4");
  expect(executor.up().weight_value_bytes == 256, "balanced W6 up was not packed to W4");
  expect(executor.down().weight_value_bytes == 512, "balanced W6 down was not kept at W8");

  cubulate::gguf::Reader reader;
  const auto info = reader.read(model.path.string());
  const auto gate_w8 = load_cpu_int8_tensor(info, "blk.0.ffn_gate.weight", "balanced W6 gate");
  const auto up_w8 = load_cpu_int8_tensor(info, "blk.0.ffn_up.weight", "balanced W6 up");
  const auto down_w8 = load_cpu_int8_tensor(info, "blk.0.ffn_down.weight", "balanced W6 down");
  const auto gate_w4 = cubulate::runtime::repack_int8_rowwise_weights_to_int4(gate_w8.packed);
  const auto up_w4 = cubulate::runtime::repack_int8_rowwise_weights_to_int4(up_w8.packed);

  const auto hidden = make_hidden_input(64);
  const auto input_activation = cubulate::runtime::quantize_activation_to_int8(hidden);
  const auto gate_reference = cubulate::runtime::matvec_int8_rowwise(gate_w4, input_activation, 8);
  const auto up_reference = cubulate::runtime::matvec_int8_rowwise(up_w4, input_activation, 8);
  const auto fused_reference = silu_gate_reference(gate_reference.output, up_reference.output);
  const auto fused_activation = cubulate::runtime::quantize_activation_to_int8(fused_reference);
  const auto output_reference =
      cubulate::runtime::matvec_int8_rowwise(down_w8.packed, fused_activation, 64);

  cubulate::cuda::DeviceBuffer input_buffer(hidden.size() * sizeof(float), 0);
  input_buffer.copy_from_host(hidden.data(), hidden.size() * sizeof(float));
  cubulate::cuda::DeviceBuffer output_buffer(output_reference.output.size() * sizeof(float), 0);
  const auto execution = executor.run(input_buffer, output_buffer);
  expect(execution.requested_weight_bits == 6, "unexpected balanced W6 result request");
  expect(execution.quantization_profile == "balanced-w6", "unexpected balanced W6 result profile");
  expect(execution.execution_format == "MixedW4W8A8RowwiseSymmetric",
         "unexpected balanced W6 result format");

  std::vector<float> gate_cuda(gate_reference.output.size());
  executor.gate_output_buffer().copy_to_host(gate_cuda.data(),
                                             execution.gate_projection.output_bytes);
  expect(compare_f32(gate_cuda, gate_reference.output, 0.0001F).first == 0,
         "balanced W6 gate output mismatch");
  std::vector<float> up_cuda(up_reference.output.size());
  executor.up_output_buffer().copy_to_host(up_cuda.data(), execution.up_projection.output_bytes);
  expect(compare_f32(up_cuda, up_reference.output, 0.0001F).first == 0,
         "balanced W6 up output mismatch");
  std::vector<float> output_cuda(output_reference.output.size());
  output_buffer.copy_to_host(output_cuda.data(), execution.down_projection.output_bytes);
  expect(compare_f32(output_cuda, output_reference.output, 0.0001F).first == 0,
         "balanced W6 output mismatch");

  cubulate::runtime::CudaInt8FfnExecutionResult fast_execution;
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    fast_execution = executor.run(input_buffer, output_buffer);
  }
  expect(fast_execution.gate_projection.input_scale_device_resident,
         "balanced W6 gate should consume a device scale");
  expect(fast_execution.down_projection.input_scale_device_resident,
         "balanced W6 down should consume a device scale");
  output_buffer.copy_to_host(output_cuda.data(), fast_execution.down_projection.output_bytes);
  expect(compare_f32(output_cuda, output_reference.output, 0.0001F).first == 0,
         "balanced W6 fast output mismatch");
}

void test_executor_fused_rmsnorm_quantized_input() {
  auto model = write_ffn_fixture("nexallm_cuda_int8_ffn_fused_rmsnorm",
                                 make_tensor_spec("blk.0.ffn_gate.weight", 13, {64, 8}),
                                 make_tensor_spec("blk.0.ffn_up.weight", 14, {64, 8}),
                                 make_tensor_spec("blk.0.ffn_down.weight", 12, {8, 64}));

  cubulate::runtime::CudaInt8FfnOptions options;
  options.model_path = model.path.string();
  options.device_index = 0;
  options.layer_index = 0;
  cubulate::runtime::CudaInt8FfnExecutor executor(options);

  cubulate::gguf::Reader reader;
  const auto info = reader.read(model.path.string());
  const auto gate_cpu = load_cpu_int8_tensor(info, "blk.0.ffn_gate.weight", "fused gate reference");
  const auto up_cpu = load_cpu_int8_tensor(info, "blk.0.ffn_up.weight", "fused up reference");
  const auto down_cpu = load_cpu_int8_tensor(info, "blk.0.ffn_down.weight", "fused down reference");

  const auto input = make_hidden_input(64);
  std::vector<float> norm_weight(input.size());
  for (std::size_t i = 0; i < norm_weight.size(); ++i) {
    norm_weight[i] = 0.75F + static_cast<float>(i % 9) * 0.0625F;
  }
  constexpr float kEpsilon = 1e-5F;
  const auto norm_reference = cpu_rms_norm(input, norm_weight, kEpsilon);
  const auto input_activation = cubulate::runtime::quantize_activation_to_int8(norm_reference);
  const auto gate_reference =
      cubulate::runtime::matvec_int8_rowwise(gate_cpu.packed, input_activation, 8);
  const auto up_reference = cubulate::runtime::matvec_int8_rowwise(up_cpu.packed, input_activation, 8);
  const auto fused_reference = silu_gate_reference(gate_reference.output, up_reference.output);
  const auto fused_activation = cubulate::runtime::quantize_activation_to_int8(fused_reference);
  const auto output_reference =
      cubulate::runtime::matvec_int8_rowwise(down_cpu.packed, fused_activation, 64);

  cubulate::cuda::DeviceBuffer input_buffer(input.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer norm_weight_buffer(norm_weight.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer norm_reference_buffer(norm_reference.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer output_buffer(output_reference.output.size() * sizeof(float), 0);
  input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));
  norm_weight_buffer.copy_from_host(norm_weight.data(), norm_weight.size() * sizeof(float));
  norm_reference_buffer.copy_from_host(norm_reference.data(),
                                       norm_reference.size() * sizeof(float));

  cubulate::runtime::CudaInt8FfnExecutionResult fused_execution;
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    fused_execution = executor.run_fused_rmsnorm_quantized(input_buffer, norm_weight_buffer,
                                                           kEpsilon, output_buffer);
  }
  expect(fused_execution.input_rmsnorm_int8_fused, "expected fused RMSNorm INT8 FFN execution");
  expect(fused_execution.input_quant.scale_device_resident,
         "expected fused RMSNorm FFN scale to remain device resident");
  expect(fused_execution.gate_projection.input_scale_device_resident,
         "expected fused gate projection to consume a device scale");
  expect(fused_execution.up_projection.input_scale_device_resident,
         "expected fused up projection to consume a device scale");

  std::vector<std::int8_t> input_quant_cuda(input.size());
  executor.input_quant_buffer().copy_to_host(input_quant_cuda.data(), input_quant_cuda.size());
  expect(input_quant_cuda == input_activation.values,
         "fused RMSNorm FFN INT8 activation mismatch against CPU reference");

  std::vector<float> output_cuda(output_reference.output.size());
  output_buffer.copy_to_host(output_cuda.data(), fused_execution.down_projection.output_bytes);
  expect(compare_f32(output_cuda, output_reference.output, 0.0001F).first == 0,
         "fused RMSNorm FFN output mismatch");

  cubulate::runtime::CudaInt8FfnExecutionResult unfused_execution;
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    unfused_execution = executor.run(norm_reference_buffer, output_buffer);
  }
  std::vector<float> unfused_output(output_reference.output.size());
  output_buffer.copy_to_host(unfused_output.data(), unfused_execution.down_projection.output_bytes);
  expect(compare_f32(unfused_output, output_cuda, 0.0001F).first == 0,
         "fused RMSNorm and materialized-norm FFN outputs differ");

  std::vector<float> update(input.size());
  std::vector<float> attention_residual_reference(input.size());
  for (std::size_t index = 0; index < input.size(); ++index) {
    update[index] = static_cast<float>(static_cast<int>(index % 13U) - 6) * 0.03125F;
    attention_residual_reference[index] = input[index] + update[index];
  }
  const auto residual_norm_reference =
      cpu_rms_norm(attention_residual_reference, norm_weight, kEpsilon);
  const auto residual_activation =
      cubulate::runtime::quantize_activation_to_int8(residual_norm_reference);
  const auto residual_gate =
      cubulate::runtime::matvec_int8_rowwise(gate_cpu.packed, residual_activation, 8);
  const auto residual_up =
      cubulate::runtime::matvec_int8_rowwise(up_cpu.packed, residual_activation, 8);
  const auto residual_fused = silu_gate_reference(residual_gate.output, residual_up.output);
  const auto residual_fused_activation =
      cubulate::runtime::quantize_activation_to_int8(residual_fused);
  const auto residual_ffn =
      cubulate::runtime::matvec_int8_rowwise(down_cpu.packed, residual_fused_activation, 64);
  std::vector<float> final_reference(input.size());
  for (std::size_t index = 0; index < final_reference.size(); ++index) {
    final_reference[index] = attention_residual_reference[index] + residual_ffn.output[index];
  }

  cubulate::cuda::DeviceBuffer update_buffer(update.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer attention_residual_buffer(input.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer final_output_buffer(input.size() * sizeof(float), 0);
  update_buffer.copy_from_host(update.data(), update.size() * sizeof(float));
  expect(executor.supports_fused_output_residual_add_fast(),
         "W8 FFN should support fused output residual add");
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    executor.run_fused_residual_rmsnorm_quantized_add_fast(
        input_buffer, update_buffer, attention_residual_buffer, norm_weight_buffer, kEpsilon,
        final_output_buffer);
  }
  std::vector<float> attention_residual_cuda(input.size());
  std::vector<float> final_output_cuda(input.size());
  attention_residual_buffer.copy_to_host(attention_residual_cuda.data(),
                                         attention_residual_cuda.size() * sizeof(float));
  final_output_buffer.copy_to_host(final_output_cuda.data(),
                                   final_output_cuda.size() * sizeof(float));
  expect(compare_f32(attention_residual_cuda, attention_residual_reference, 0.000001F).first == 0,
         "fused output residual attention state mismatch");
  expect(compare_f32(final_output_cuda, final_reference, 0.0001F).first == 0,
         "fused output residual FFN output mismatch");

  expect_throws("fused RMSNorm FFN timing mode", [&]() {
    (void)executor.run_fused_rmsnorm_quantized(input_buffer, norm_weight_buffer, kEpsilon,
                                               output_buffer);
  });
}

void test_executor_batched_prefill_ffn() {
  auto model = write_ffn_fixture("nexallm_cuda_int8_ffn_batched",
                                 make_tensor_spec("blk.0.ffn_gate.weight", 13, {64, 8}),
                                 make_tensor_spec("blk.0.ffn_up.weight", 14, {64, 8}),
                                 make_tensor_spec("blk.0.ffn_down.weight", 12, {8, 64}));
  cubulate::runtime::CudaInt8FfnOptions options;
  options.model_path = model.path.string();
  options.device_index = 0;
  options.layer_index = 0;
  cubulate::runtime::CudaInt8FfnExecutor executor(options);
  constexpr std::uint64_t kBatch = 4;
  constexpr std::uint64_t kHidden = 64;
  std::vector<float> norm_weight(kHidden);
  for (std::uint64_t col = 0; col < kHidden; ++col) {
    norm_weight[static_cast<std::size_t>(col)] =
        0.75F + static_cast<float>(col % 7U) * 0.0625F;
  }
  std::vector<float> input(static_cast<std::size_t>(kBatch * kHidden));
  for (std::size_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<float>(static_cast<int>(i % 23U) - 11) * 0.03125F;
  }
  cubulate::cuda::DeviceBuffer input_buffer(input.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer norm_buffer(norm_weight.size() * sizeof(float), 0);
  cubulate::cuda::DeviceBuffer output_buffer(input.size() * sizeof(float), 0);
  input_buffer.copy_from_host(input.data(), input.size() * sizeof(float));
  norm_buffer.copy_from_host(norm_weight.data(), norm_weight.size() * sizeof(float));
  {
    cubulate::cuda::ScopedKernelTiming timing(false);
    executor.run_fused_rmsnorm_quantized_batched_fast(input_buffer, norm_buffer, 1e-5F, kBatch,
                                                      output_buffer);
  }
  std::vector<float> actual(input.size());
  output_buffer.copy_to_host(actual.data(), actual.size() * sizeof(float));
  for (std::uint64_t token = 0; token < kBatch; ++token) {
    std::vector<float> row(static_cast<std::size_t>(kHidden));
    std::copy_n(input.begin() + static_cast<std::ptrdiff_t>(token * kHidden),
                static_cast<std::ptrdiff_t>(kHidden), row.begin());
    cubulate::cuda::DeviceBuffer row_buffer(row.size() * sizeof(float), 0);
    cubulate::cuda::DeviceBuffer row_output(row.size() * sizeof(float), 0);
    row_buffer.copy_from_host(row.data(), row.size() * sizeof(float));
    {
      cubulate::cuda::ScopedKernelTiming timing(false);
      executor.run_fused_rmsnorm_quantized_fast(row_buffer, norm_buffer, 1e-5F, row_output);
    }
    std::vector<float> expected(row.size());
    row_output.copy_to_host(expected.data(), expected.size() * sizeof(float));
    for (std::uint64_t col = 0; col < kHidden; ++col) {
      const auto index = static_cast<std::size_t>(token * kHidden + col);
      if (std::fabs(actual[index] - expected[static_cast<std::size_t>(col)]) > 0.0002F) {
        throw std::runtime_error("batched INT8 FFN output mismatch");
      }
    }
  }
}

void test_constructor_validation_errors() {
  {
    cubulate::runtime::CudaInt8FfnOptions options;
    options.device_index = 0;
    expect_throws("empty model path", [&]() { (void)cubulate::runtime::CudaInt8FfnExecutor(options); });
  }
  {
    auto model = write_ffn_fixture("nexallm_cuda_int8_ffn_bad_shape",
                                   make_tensor_spec("blk.0.ffn_gate.weight", 13, {64, 8}),
                                   make_tensor_spec("blk.0.ffn_up.weight", 14, {64, 8}),
                                   make_tensor_spec("blk.0.ffn_down.weight", 12, {64, 8}));
    cubulate::runtime::CudaInt8FfnOptions options;
    options.model_path = model.path.string();
    options.device_index = 0;
    expect_throws("bad down shape", [&]() { (void)cubulate::runtime::CudaInt8FfnExecutor(options); });
  }
  {
    auto model = write_ffn_fixture("nexallm_cuda_int8_ffn_bad_type",
                                   make_tensor_spec("blk.0.ffn_gate.weight", 10, {64, 8}),
                                   make_tensor_spec("blk.0.ffn_up.weight", 14, {64, 8}),
                                   make_tensor_spec("blk.0.ffn_down.weight", 12, {8, 64}));
    cubulate::runtime::CudaInt8FfnOptions options;
    options.model_path = model.path.string();
    options.device_index = 0;
    expect_throws("unsupported gate type",
                  [&]() { (void)cubulate::runtime::CudaInt8FfnExecutor(options); });
  }
}

void test_run_validation_errors() {
  auto model = write_ffn_fixture("nexallm_cuda_int8_ffn_run",
                                 make_tensor_spec("blk.0.ffn_gate.weight", 13, {64, 8}),
                                 make_tensor_spec("blk.0.ffn_up.weight", 14, {64, 8}),
                                 make_tensor_spec("blk.0.ffn_down.weight", 12, {8, 64}));

  cubulate::runtime::CudaInt8FfnOptions options;
  options.model_path = model.path.string();
  options.device_index = 0;
  cubulate::runtime::CudaInt8FfnExecutor executor(options);

  const auto hidden = make_hidden_input(64);
  cubulate::cuda::DeviceBuffer valid_hidden(hidden.size() * sizeof(float), 0);
  valid_hidden.copy_from_host(hidden.data(), hidden.size() * sizeof(float));
  cubulate::cuda::DeviceBuffer valid_output(hidden.size() * sizeof(float), 0);

  {
    cubulate::cuda::DeviceBuffer small_hidden((hidden.size() - 1) * sizeof(float), 0);
    expect_throws("small input buffer", [&]() { (void)executor.run(small_hidden, valid_output); });
  }
  {
    cubulate::cuda::DeviceBuffer small_output((hidden.size() - 1) * sizeof(float), 0);
    expect_throws("small output buffer", [&]() { (void)executor.run(valid_hidden, small_output); });
  }
}

}  // namespace

int main() {
  try {
    test_executor_success();
    test_executor_success_f32_source();
    test_executor_balanced_w6_profile();
    test_executor_fused_rmsnorm_quantized_input();
    test_executor_batched_prefill_ffn();
    test_constructor_validation_errors();
    test_run_validation_errors();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "CUDA INT8 FFN runtime test failed: " << error.what() << "\n";
    return 1;
  }
}
