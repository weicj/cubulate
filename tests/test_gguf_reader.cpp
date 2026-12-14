#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include "cubulate/gguf/quantization.hpp"
#include "cubulate/gguf/reader.hpp"
#include "cubulate/runtime/kv_cache_plan.hpp"
#include "cubulate/runtime/model_plan.hpp"
#include "cubulate/runtime/tensor_catalog.hpp"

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

void expect(bool condition, const std::string& message);

std::filesystem::path write_minimal_gguf(
    const std::string& chat_template = "{{ bos_token }}{{ messages }}",
    const std::string& chat_template_key = "tokenizer.chat_template") {
  const auto path = unique_temp_path("nexallm_minimal_test");
  std::ofstream output(path, std::ios::binary);
  if (!output) {
    throw std::runtime_error("failed to create temporary test GGUF");
  }

  output.write("GGUF", 4);
  write_pod<std::uint32_t>(output, 3);   // version
  write_pod<std::uint64_t>(output, 1);   // tensor count
  write_pod<std::uint64_t>(output, 17);  // metadata count

  write_string(output, "general.architecture");
  write_pod<std::uint32_t>(output, 8);  // string
  write_string(output, "llama");

  write_string(output, "general.alignment");
  write_pod<std::uint32_t>(output, 4);  // uint32
  write_pod<std::uint32_t>(output, 64);

  write_string(output, "general.context_length");
  write_pod<std::uint32_t>(output, 4);  // uint32
  write_pod<std::uint32_t>(output, 4096);

  write_string(output, "llama.block_count");
  write_pod<std::uint32_t>(output, 4);  // uint32
  write_pod<std::uint32_t>(output, 2);

  write_string(output, "llama.context_length");
  write_pod<std::uint32_t>(output, 4);  // uint32
  write_pod<std::uint32_t>(output, 4096);

  write_string(output, "llama.embedding_length");
  write_pod<std::uint32_t>(output, 4);  // uint32
  write_pod<std::uint32_t>(output, 1024);

  write_string(output, "llama.attention.head_count");
  write_pod<std::uint32_t>(output, 4);  // uint32
  write_pod<std::uint32_t>(output, 16);

  write_string(output, "llama.attention.head_count_kv");
  write_pod<std::uint32_t>(output, 9);  // array
  write_pod<std::uint32_t>(output, 5);  // int32
  write_pod<std::uint64_t>(output, 2);
  write_pod<std::int32_t>(output, 8);
  write_pod<std::int32_t>(output, 0);

  write_string(output, "tokenizer.ggml.model");
  write_pod<std::uint32_t>(output, 8);  // string
  write_string(output, "gpt2");

  write_string(output, "tokenizer.ggml.type");
  write_pod<std::uint32_t>(output, 8);  // string
  write_string(output, "bpe");

  write_string(output, "tokenizer.ggml.tokens");
  write_pod<std::uint32_t>(output, 9);  // array
  write_pod<std::uint32_t>(output, 8);  // string
  write_pod<std::uint64_t>(output, 26);
  write_string(output, "<s>");
  write_string(output, "</s>");
  write_string(output, "h");
  write_string(output, "e");
  write_string(output, "l");
  write_string(output, "o");
  write_string(output, "he");
  write_string(output, "hel");
  write_string(output, "hell");
  write_string(output, "hello");
  write_string(output, std::string("\xC4\xA0", 2));
  write_string(output, "<");
  write_string(output, ">");
  write_string(output, "|");
  write_string(output, "_");
  write_string(output, "i");
  write_string(output, "m");
  write_string(output, "s");
  write_string(output, "t");
  write_string(output, "a");
  write_string(output, "r");
  write_string(output, "u");
  write_string(output, "n");
  write_string(output, "d");
  write_string(output, "f");
  write_string(output, std::string("\xC4\x8A", 2));

  write_string(output, "tokenizer.ggml.merges");
  write_pod<std::uint32_t>(output, 9);  // array
  write_pod<std::uint32_t>(output, 8);  // string
  write_pod<std::uint64_t>(output, 4);
  write_string(output, "h e");
  write_string(output, "he l");
  write_string(output, "hel l");
  write_string(output, "hell o");

  write_string(output, "tokenizer.ggml.bos_token_id");
  write_pod<std::uint32_t>(output, 4);  // uint32
  write_pod<std::uint32_t>(output, 0);

  write_string(output, "tokenizer.ggml.eos_token_id");
  write_pod<std::uint32_t>(output, 4);  // uint32
  write_pod<std::uint32_t>(output, 1);

  write_string(output, "tokenizer.ggml.unk_token_id");
  write_pod<std::uint32_t>(output, 4);  // uint32
  write_pod<std::uint32_t>(output, 0);

  write_string(output, "tokenizer.ggml.pad_token_id");
  write_pod<std::uint32_t>(output, 4);  // uint32
  write_pod<std::uint32_t>(output, 3);

  write_string(output, chat_template_key);
  write_pod<std::uint32_t>(output, 8);  // string
  write_string(output, chat_template);

  write_string(output, "blk.0.attn_q.weight");
  write_pod<std::uint32_t>(output, 1);  // dimensions
  write_pod<std::uint64_t>(output, 1024);
  write_pod<std::uint32_t>(output, 0);  // F32
  write_pod<std::uint64_t>(output, 0);

  write_alignment_padding(output, 64);

  std::array<char, 4096> tensor_data{};
  for (std::size_t i = 0; i < tensor_data.size(); ++i) {
    tensor_data[i] = static_cast<char>(i % 251);
  }
  output.write(tensor_data.data(), static_cast<std::streamsize>(tensor_data.size()));

  return path;
}

std::filesystem::path write_tokenizer_only_gguf(const std::string& stem,
                                                const std::string& chat_template_key,
                                                const std::string& chat_template) {
  const auto path = unique_temp_path(stem);
  std::ofstream output(path, std::ios::binary);
  if (!output) {
    throw std::runtime_error("failed to create temporary tokenizer GGUF");
  }

  output.write("GGUF", 4);
  write_pod<std::uint32_t>(output, 3);
  write_pod<std::uint64_t>(output, 1);
  write_pod<std::uint64_t>(output, 2);

  write_string(output, "general.alignment");
  write_pod<std::uint32_t>(output, 4);
  write_pod<std::uint32_t>(output, 64);

  write_string(output, chat_template_key);
  write_pod<std::uint32_t>(output, 8);
  write_string(output, chat_template);

  write_string(output, "template.weight");
  write_pod<std::uint32_t>(output, 1);
  write_pod<std::uint64_t>(output, 1);
  write_pod<std::uint32_t>(output, 0);
  write_pod<std::uint64_t>(output, 0);

  write_alignment_padding(output, 64);
  std::array<char, 4> tensor_data{};
  output.write(tensor_data.data(), static_cast<std::streamsize>(tensor_data.size()));
  return path;
}

void expect_chat_template_family(const std::string& label, const std::string& chat_template_key,
                                 const std::string& chat_template,
                                 const std::string& expected_family, bool expected_present = true) {
  const auto path = write_tokenizer_only_gguf(label, chat_template_key, chat_template);
  cubulate::gguf::Reader reader;
  const auto info = reader.read(path);
  expect(info.tokenizer.metadata_present, label + " should report tokenizer metadata");
  expect(info.tokenizer.chat_template_present == expected_present,
         label + " had unexpected chat-template presence");
  expect(info.tokenizer.chat_template == chat_template, label + " should retain template text");
  expect(info.tokenizer.chat_template_family == expected_family,
         label + " had unexpected chat-template family");
  std::filesystem::remove(path);
}

std::filesystem::path write_truncated_tensor_gguf() {
  const auto path = unique_temp_path("nexallm_truncated_tensor_test");
  std::ofstream output(path, std::ios::binary);
  if (!output) {
    throw std::runtime_error("failed to create temporary truncated GGUF");
  }

  output.write("GGUF", 4);
  write_pod<std::uint32_t>(output, 3);
  write_pod<std::uint64_t>(output, 1);
  write_pod<std::uint64_t>(output, 1);

  write_string(output, "general.alignment");
  write_pod<std::uint32_t>(output, 4);
  write_pod<std::uint32_t>(output, 64);

  write_string(output, "bad.weight");
  write_pod<std::uint32_t>(output, 1);
  write_pod<std::uint64_t>(output, 1024);
  write_pod<std::uint32_t>(output, 0);
  write_pod<std::uint64_t>(output, 0);

  write_alignment_padding(output, 64);
  std::array<char, 16> tensor_data{};
  output.write(tensor_data.data(), static_cast<std::streamsize>(tensor_data.size()));
  return path;
}

std::filesystem::path write_padded_tensor_gguf() {
  const auto path = unique_temp_path("nexallm_padded_tensor_test");
  std::ofstream output(path, std::ios::binary);
  if (!output) {
    throw std::runtime_error("failed to create temporary padded GGUF");
  }

  output.write("GGUF", 4);
  write_pod<std::uint32_t>(output, 3);
  write_pod<std::uint64_t>(output, 1);
  write_pod<std::uint64_t>(output, 1);

  write_string(output, "general.alignment");
  write_pod<std::uint32_t>(output, 4);
  write_pod<std::uint32_t>(output, 64);

  write_string(output, "padded.weight");
  write_pod<std::uint32_t>(output, 1);
  write_pod<std::uint64_t>(output, 1024);
  write_pod<std::uint32_t>(output, 0);
  write_pod<std::uint64_t>(output, 0);

  write_alignment_padding(output, 64);
  std::array<char, 4160> tensor_data{};
  output.write(tensor_data.data(), static_cast<std::streamsize>(tensor_data.size()));
  return path;
}

std::filesystem::path write_invalid_magic_file() {
  const auto path = unique_temp_path("nexallm_invalid_test");
  std::ofstream output(path, std::ios::binary);
  output.write("NOPE", 4);
  return path;
}

void expect(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

cubulate::gguf::MetadataEntry string_metadata(const std::string& key, const std::string& value) {
  cubulate::gguf::MetadataEntry entry;
  entry.key = key;
  entry.type = cubulate::gguf::MetadataType::String;
  entry.type_name = "string";
  entry.value_string = value;
  return entry;
}

cubulate::gguf::MetadataEntry uint_metadata(const std::string& key, std::uint64_t value) {
  cubulate::gguf::MetadataEntry entry;
  entry.key = key;
  entry.type = cubulate::gguf::MetadataType::UInt64;
  entry.type_name = "uint64";
  entry.value_uint = value;
  entry.value_int = static_cast<std::int64_t>(value);
  return entry;
}

cubulate::gguf::ModelInfo scalar_kv_model_info() {
  cubulate::gguf::ModelInfo info;
  info.path = "scalar_kv_metadata.gguf";
  info.metadata = {
      string_metadata("general.architecture", "llama"),
      uint_metadata("llama.block_count", 3),
      uint_metadata("llama.context_length", 256),
      uint_metadata("llama.embedding_length", 1024),
      uint_metadata("llama.attention.head_count", 16),
      uint_metadata("llama.attention.head_count_kv", 4),
  };
  return info;
}

cubulate::gguf::ModelInfo key_length_kv_model_info() {
  cubulate::gguf::ModelInfo info;
  info.path = "key_length_kv_metadata.gguf";
  info.metadata = {
      string_metadata("general.architecture", "gemma4"),
      uint_metadata("gemma4.block_count", 2),
      uint_metadata("gemma4.context_length", 512),
      uint_metadata("gemma4.embedding_length", 2560),
      uint_metadata("gemma4.attention.head_count", 8),
      uint_metadata("gemma4.attention.head_count_kv", 2),
      uint_metadata("gemma4.attention.key_length", 512),
      uint_metadata("gemma4.attention.value_length", 512),
  };
  return info;
}

cubulate::gguf::TensorInfo tensor_info(const std::string& name, std::vector<std::uint64_t> dimensions,
                                   std::uint64_t planned_size) {
  cubulate::gguf::TensorInfo tensor;
  tensor.name = name;
  tensor.dimensions = std::move(dimensions);
  tensor.ggml_type = 0;
  tensor.physical_size = planned_size;
  tensor.logical_size = planned_size;
  return tensor;
}

cubulate::gguf::ModelInfo qwen35_mixed_residency_model_info() {
  cubulate::gguf::ModelInfo info;
  info.path = "qwen35_mixed_residency.gguf";
  info.metadata = {
      string_metadata("general.architecture", "qwen35"),
      uint_metadata("qwen35.block_count", 4),
  };
  info.tensors = {
      tensor_info("token_embd.weight", {64, 16}, 4096),
      tensor_info("blk.0.attn_qkv.weight", {64, 96}, 24576),
      tensor_info("blk.1.attn_qkv.weight", {64, 96}, 24576),
      tensor_info("blk.2.attn_qkv.weight", {64, 96}, 24576),
      tensor_info("blk.3.attn_norm.weight", {64}, 256),
      tensor_info("blk.3.post_attention_norm.weight", {64}, 256),
      tensor_info("blk.3.attn_q_norm.weight", {16}, 64),
      tensor_info("blk.3.attn_k_norm.weight", {16}, 64),
      tensor_info("blk.3.attn_q.weight", {64, 128}, 32768),
      tensor_info("blk.3.attn_k.weight", {64, 32}, 8192),
      tensor_info("blk.3.attn_v.weight", {64, 32}, 8192),
      tensor_info("blk.3.attn_output.weight", {64, 64}, 16384),
      tensor_info("blk.3.ffn_gate.weight", {64, 8}, 2048),
      tensor_info("blk.3.ffn_up.weight", {64, 8}, 2048),
      tensor_info("blk.3.ffn_down.weight", {8, 64}, 2048),
      tensor_info("output.weight", {64, 16}, 4096),
  };
  return info;
}

void write_le_u16(std::vector<std::uint8_t>& bytes, std::size_t offset, std::uint16_t value) {
  bytes.at(offset) = static_cast<std::uint8_t>(value & 0xFFU);
  bytes.at(offset + 1) = static_cast<std::uint8_t>((value >> 8U) & 0xFFU);
}

void run_quantization_contract_tests() {
  const auto f32 = cubulate::gguf::ggml_type_layout(0);
  expect(f32.has_value(), "expected F32 layout");
  expect(f32->name == "F32", "unexpected F32 layout name");
  expect(f32->block_size == 1, "unexpected F32 block size");
  expect(f32->type_size == 4, "unexpected F32 type size");
  expect(!f32->quantized, "F32 should not be quantized");
  expect(f32->dequantize_supported, "F32 dequant contract should be supported");

  const auto q4k = cubulate::gguf::ggml_type_layout(12);
  expect(q4k.has_value(), "expected Q4_K layout");
  expect(q4k->name == "Q4_K", "unexpected Q4_K layout name");
  expect(q4k->block_size == 256, "unexpected Q4_K block size");
  expect(q4k->type_size == 144, "unexpected Q4_K type size");
  expect(q4k->quantized, "Q4_K should be marked quantized");
  expect(q4k->dequantize_supported, "Q4_K dequant reference should be implemented");

  expect(cubulate::gguf::tensor_element_count({2, 3, 4}, "shape.weight") == 24,
         "unexpected tensor element count");
  expect(cubulate::gguf::logical_tensor_size(12, {257}, "q4k.tail").value() == 288,
         "unexpected Q4_K tail logical size");
  expect(cubulate::gguf::logical_tensor_size(13, {256}, "q5k").value() == 176,
         "unexpected Q5_K logical size");
  expect(cubulate::gguf::logical_tensor_size(14, {512}, "q6k").value() == 420,
         "unexpected Q6_K logical size");
  expect(!cubulate::gguf::logical_tensor_size(16, {256}, "iq2").has_value(),
         "IQ2_XXS should not have a logical size contract yet");

  cubulate::gguf::QuantContractRequest request;
  request.tensor_name = "blk.0.ffn_gate.weight";
  request.ggml_type = 12;
  request.element_count = 257;
  request.encoded_span_bytes = 288;
  const auto contract = cubulate::gguf::validate_quant_contract(request);
  expect(contract.ok, "Q4_K dequant operation should be implemented");
  expect(contract.supported_type, "Q4_K contract should know the type");
  expect(contract.supported_operation, "Q4_K dequant operation should be supported");
  expect(contract.block_count == 2, "unexpected Q4_K contract block count");
  expect(contract.required_encoded_bytes == 288, "unexpected Q4_K required bytes");
  expect(contract.produced_bytes == 1028, "unexpected Q4_K produced bytes");
  expect(contract.tail_elements == 1, "unexpected Q4_K tail elements");

  request.encoded_span_bytes = 287;
  const auto short_contract = cubulate::gguf::validate_quant_contract(request);
  expect(!short_contract.ok, "short Q4_K encoded span should fail");
  expect(short_contract.error.find("encoded span") != std::string::npos,
         "expected encoded span diagnostic");

  request.ggml_type = 2;
  request.element_count = 32;
  request.encoded_span_bytes = 18;
  const auto q4_0_contract = cubulate::gguf::validate_quant_contract(request);
  expect(q4_0_contract.ok, "Q4_0 dequant contract should pass");
  expect(q4_0_contract.supported_operation, "Q4_0 dequant should be implemented");
  expect(q4_0_contract.required_encoded_bytes == 18, "unexpected Q4_0 required bytes");

  std::vector<std::uint8_t> f32_bytes(8);
  const float first = 1.5F;
  const float second = -2.0F;
  std::memcpy(f32_bytes.data(), &first, sizeof(first));
  std::memcpy(f32_bytes.data() + sizeof(first), &second, sizeof(second));
  const auto f32_dequant = cubulate::gguf::dequantize_to_f32(0, f32_bytes, 2, 2);
  expect(f32_dequant.ok, "expected F32 dequant to pass");
  expect(f32_dequant.values.size() == 2, "unexpected F32 dequant output count");
  expect(f32_dequant.values.at(0) == 1.5F, "unexpected F32 dequant[0]");
  expect(f32_dequant.values.at(1) == -2.0F, "unexpected F32 dequant[1]");

  std::vector<std::uint8_t> q4_0_bytes(18);
  q4_0_bytes[0] = 0x00;
  q4_0_bytes[1] = 0x3C;  // fp16 1.0
  q4_0_bytes[2] = 0x80;
  q4_0_bytes[3] = 0xF8;
  q4_0_bytes[4] = 0x88;
  q4_0_bytes[5] = 0x88;
  const auto q4_0_dequant = cubulate::gguf::dequantize_to_f32(2, q4_0_bytes, 32, 4);
  expect(q4_0_dequant.ok, "expected Q4_0 dequant to pass");
  expect(q4_0_dequant.values.size() == 4, "unexpected Q4_0 dequant output count");
  expect(q4_0_dequant.values.at(0) == -8.0F, "unexpected Q4_0 dequant[0]");
  expect(q4_0_dequant.values.at(1) == 0.0F, "unexpected Q4_0 dequant[1]");
  expect(q4_0_dequant.values.at(2) == 0.0F, "unexpected Q4_0 dequant[2]");
  expect(q4_0_dequant.values.at(3) == 0.0F, "unexpected Q4_0 dequant[3]");

  std::vector<std::uint8_t> q4_k_bytes(144);
  write_le_u16(q4_k_bytes, 0, 0x3C00);  // fp16 1.0
  write_le_u16(q4_k_bytes, 2, 0x0000);  // fp16 0.0
  q4_k_bytes[4] = 1;
  q4_k_bytes[16] = 0x01;
  q4_k_bytes[17] = 0x02;
  q4_k_bytes[18] = 0x03;
  q4_k_bytes[19] = 0x04;
  const auto q4_k_dequant = cubulate::gguf::dequantize_to_f32(12, q4_k_bytes, 256, 4);
  expect(q4_k_dequant.ok, "expected Q4_K dequant to pass");
  expect(q4_k_dequant.values.size() == 4, "unexpected Q4_K dequant output count");
  expect(q4_k_dequant.values.at(0) == 1.0F, "unexpected Q4_K dequant[0]");
  expect(q4_k_dequant.values.at(1) == 2.0F, "unexpected Q4_K dequant[1]");
  expect(q4_k_dequant.values.at(2) == 3.0F, "unexpected Q4_K dequant[2]");
  expect(q4_k_dequant.values.at(3) == 4.0F, "unexpected Q4_K dequant[3]");

  std::vector<std::uint8_t> q5_k_bytes(176);
  write_le_u16(q5_k_bytes, 0, 0x3C00);  // fp16 1.0
  write_le_u16(q5_k_bytes, 2, 0x0000);  // fp16 0.0
  q5_k_bytes[4] = 1;
  q5_k_bytes[16] = 0x01;
  q5_k_bytes[48] = 0x01;
  q5_k_bytes[49] = 0x02;
  q5_k_bytes[50] = 0x03;
  q5_k_bytes[51] = 0x04;
  const auto q5_k_dequant = cubulate::gguf::dequantize_to_f32(13, q5_k_bytes, 256, 4);
  expect(q5_k_dequant.ok, "expected Q5_K dequant to pass");
  expect(q5_k_dequant.values.size() == 4, "unexpected Q5_K dequant output count");
  expect(q5_k_dequant.values.at(0) == 17.0F, "unexpected Q5_K dequant[0]");
  expect(q5_k_dequant.values.at(1) == 2.0F, "unexpected Q5_K dequant[1]");
  expect(q5_k_dequant.values.at(2) == 3.0F, "unexpected Q5_K dequant[2]");
  expect(q5_k_dequant.values.at(3) == 4.0F, "unexpected Q5_K dequant[3]");

  std::vector<std::uint8_t> q6_k_bytes(210);
  q6_k_bytes[0] = 0x10;
  q6_k_bytes[1] = 0x2F;
  q6_k_bytes[32] = 0x13;
  q6_k_bytes[64] = 0x52;
  q6_k_bytes[96] = 0x80;
  q6_k_bytes[128] = 0x4B;
  q6_k_bytes[192] = 2;
  q6_k_bytes[194] = 3;
  q6_k_bytes[196] = -1;
  q6_k_bytes[198] = 4;
  write_le_u16(q6_k_bytes, 208, 0x3C00);  // fp16 1.0
  const auto q6_k_dequant = cubulate::gguf::dequantize_to_f32(14, q6_k_bytes, 256, 4);
  expect(q6_k_dequant.ok, "expected Q6_K dequant to pass");
  expect(q6_k_dequant.values.size() == 4, "unexpected Q6_K dequant output count");
  expect(q6_k_dequant.values.at(0) == 32.0F, "unexpected Q6_K dequant[0]");
  expect(q6_k_dequant.values.at(1) == -34.0F, "unexpected Q6_K dequant[1]");
  expect(q6_k_dequant.values.at(2) == -64.0F, "unexpected Q6_K dequant[2]");
  expect(q6_k_dequant.values.at(3) == -64.0F, "unexpected Q6_K dequant[3]");
}

}  // namespace

void run_tokenizer_encoder_tests();

int main() {
  try {
    run_quantization_contract_tests();

    const auto path = write_minimal_gguf();
    cubulate::gguf::Reader reader;
    const auto info = reader.read(path);

    expect(info.version == 3, "expected GGUF version 3");
    expect(info.metadata_count == 17, "expected seventeen metadata entries");
    expect(info.tensor_count == 1, "expected one tensor");
    expect(info.alignment == 64, "expected alignment metadata");
    expect(info.tensor_data_offset % 64 == 0, "expected aligned tensor data offset");
    expect(info.metadata.at(0).key == "general.architecture", "unexpected first metadata key");
    expect(info.metadata.at(0).summary == "\"llama\"", "unexpected architecture metadata");
    expect(info.metadata.at(10).summary ==
               "array<string>[26] = [\"<s>\", \"</s>\", \"h\", \"e\", \"l\", \"o\", \"he\", "
               "\"hel\", ...]",
           "unexpected array metadata summary");
    expect(info.metadata.at(7).value_int_array.size() == 2,
           "expected llama head_count_kv integer array");
    expect(info.metadata.at(7).value_int_array.at(0) == 8, "unexpected llama head_count_kv[0]");
    expect(info.metadata.at(8).value_string.has_value(), "expected tokenizer model string value");
    expect(*info.metadata.at(8).value_string == "gpt2", "unexpected tokenizer model value");
    expect(info.metadata.at(10).array_count.has_value(), "expected tokenizer token array count");
    expect(*info.metadata.at(10).array_count == 26, "unexpected tokenizer token array count");
    expect(info.metadata.at(12).value_uint.has_value(), "expected bos token uint value");
    expect(*info.metadata.at(12).value_uint == 0, "unexpected bos token uint value");
    expect(info.tensors.at(0).name == "blk.0.attn_q.weight", "unexpected tensor name");
    expect(info.tensors.at(0).dimensions.size() == 1, "unexpected tensor rank");
    expect(info.tensors.at(0).dimensions.at(0) == 1024, "unexpected tensor dimension");
    expect(info.tensors.at(0).absolute_offset == info.tensor_data_offset,
           "unexpected tensor absolute offset");
    expect(info.tensors.at(0).physical_size == 4096, "unexpected tensor physical size");
    expect(info.tensors.at(0).logical_size.has_value() && *info.tensors.at(0).logical_size == 4096,
           "unexpected tensor logical size");
    expect(info.tensors.at(0).padding_size == 0, "unexpected tensor padding size");
    expect(cubulate::gguf::ggml_type_name(info.tensors.at(0).ggml_type) == "F32",
           "unexpected tensor type name");
    expect(info.tokenizer.metadata_present, "expected tokenizer metadata to be detected");
    expect(info.tokenizer.model == "gpt2", "unexpected tokenizer model");
    expect(info.tokenizer.type == "bpe", "unexpected tokenizer type");
    expect(info.tokenizer.tokens_count.has_value() && *info.tokenizer.tokens_count == 26,
           "unexpected tokenizer token count");
    expect(info.tokenizer.merges_count.has_value() && *info.tokenizer.merges_count == 4,
           "unexpected tokenizer merges count");
    expect(info.tokenizer.tokens.size() == 26, "unexpected tokenizer token vector size");
    expect(info.tokenizer.tokens.at(0) == "<s>", "unexpected tokenizer token[0]");
    expect(info.tokenizer.tokens.at(1) == "</s>", "unexpected tokenizer token[1]");
    expect(info.tokenizer.tokens.at(9) == "hello", "unexpected tokenizer token[9]");
    expect(info.tokenizer.merges.size() == 4, "unexpected tokenizer merges vector size");
    expect(info.tokenizer.merges.at(0) == "h e", "unexpected tokenizer merge[0]");
    expect(info.tokenizer.merges.at(3) == "hell o", "unexpected tokenizer merge[3]");
    expect(info.tokenizer.bos_token_id.has_value() && *info.tokenizer.bos_token_id == 0,
           "unexpected bos token id");
    expect(info.tokenizer.eos_token_id.has_value() && *info.tokenizer.eos_token_id == 1,
           "unexpected eos token id");
    expect(info.tokenizer.unk_token_id.has_value() && *info.tokenizer.unk_token_id == 0,
           "unexpected unk token id");
    expect(info.tokenizer.pad_token_id.has_value() && *info.tokenizer.pad_token_id == 3,
           "unexpected pad token id");
    expect(info.tokenizer.chat_template_present, "expected chat template metadata flag");
    expect(info.tokenizer.chat_template == "{{ bos_token }}{{ messages }}",
           "unexpected chat template metadata");
    expect(info.tokenizer.chat_template_family == "messages_placeholder",
           "unexpected chat template family");
    expect_chat_template_family("nexallm_qwen_chatml_template_test", "tokenizer.chat_template",
                                "<|im_start|>{{ messages }}<|im_end|>", "qwen_chatml");
    expect_chat_template_family("nexallm_gemma_turn_template_test", "tokenizer.chat_template",
                                "<start_of_turn>user\n{{ messages }}<end_of_turn>", "gemma_turns");
    expect_chat_template_family("nexallm_ggml_chat_template_alias_test",
                                "tokenizer.ggml.chat_template", "{{ bos_token }}{{ messages }}",
                                "messages_placeholder");
    expect_chat_template_family("nexallm_empty_chat_template_test", "tokenizer.chat_template", "",
                                "none", false);

    cubulate::runtime::KvCachePlanOptions kv_options;
    kv_options.context_length_override = 128;
    kv_options.bytes_per_element = 2;
    const auto kv_plan = cubulate::runtime::build_kv_cache_plan(info, kv_options);
    expect(kv_plan.plan_ready, "expected KV cache plan to be ready");
    expect(kv_plan.architecture == "llama", "unexpected KV cache architecture");
    expect(kv_plan.layer_count == 2, "unexpected KV cache layer count");
    expect(kv_plan.context_length == 128, "unexpected KV cache context length");
    expect(kv_plan.model_context_length == 4096, "unexpected KV cache model context length");
    expect(kv_plan.embedding_length == 1024, "unexpected KV cache embedding length");
    expect(kv_plan.head_count == 16, "unexpected KV cache head count");
    expect(kv_plan.head_dim == 64, "unexpected KV cache head dimension");
    expect(kv_plan.bytes_per_element == 2, "unexpected KV cache bytes per element");
    expect(kv_plan.layers.size() == 2, "unexpected KV cache layer plan count");
    expect(kv_plan.layers.at(0).kv_head_count == 8, "unexpected KV cache layer 0 KV heads");
    expect(kv_plan.layers.at(0).key_bytes == 131072, "unexpected KV cache layer 0 key bytes");
    expect(kv_plan.layers.at(0).value_bytes == 131072, "unexpected KV cache layer 0 value bytes");
    expect(kv_plan.layers.at(0).total_bytes == 262144, "unexpected KV cache layer 0 total bytes");
    expect(kv_plan.layers.at(1).kv_head_count == 16, "unexpected KV cache layer 1 KV heads");
    expect(kv_plan.layers.at(1).key_bytes == 262144, "unexpected KV cache layer 1 key bytes");
    expect(kv_plan.layers.at(1).value_bytes == 262144, "unexpected KV cache layer 1 value bytes");
    expect(kv_plan.layers.at(1).total_bytes == 524288, "unexpected KV cache layer 1 total bytes");
    expect(kv_plan.kv_head_count_total == 24, "unexpected KV cache total KV heads");
    expect(kv_plan.key_bytes_total == 393216, "unexpected KV cache total key bytes");
    expect(kv_plan.value_bytes_total == 393216, "unexpected KV cache total value bytes");
    expect(kv_plan.kv_bytes_total == 786432, "unexpected KV cache total bytes");

    cubulate::runtime::KvCachePlanOptions scalar_kv_options;
    scalar_kv_options.context_length_override = 128;
    scalar_kv_options.bytes_per_element = 2;
    const auto scalar_kv_plan =
        cubulate::runtime::build_kv_cache_plan(scalar_kv_model_info(), scalar_kv_options);
    expect(scalar_kv_plan.plan_ready, "expected scalar KV cache plan to be ready");
    expect(scalar_kv_plan.layer_count == 3, "unexpected scalar KV cache layer count");
    expect(scalar_kv_plan.context_length == 128, "unexpected scalar KV cache context length");
    expect(scalar_kv_plan.model_context_length == 256,
           "unexpected scalar KV cache model context length");
    expect(scalar_kv_plan.layers.size() == 3, "unexpected scalar KV cache layer plan count");
    expect(scalar_kv_plan.layers.at(0).kv_head_count == 4,
           "unexpected scalar KV cache layer 0 KV heads");
    expect(scalar_kv_plan.layers.at(1).kv_head_count == 4,
           "unexpected scalar KV cache layer 1 KV heads");
    expect(scalar_kv_plan.layers.at(2).kv_head_count == 4,
           "unexpected scalar KV cache layer 2 KV heads");
    expect(scalar_kv_plan.kv_head_count_total == 12, "unexpected scalar KV cache total KV heads");
    expect(scalar_kv_plan.key_bytes_total == 196608, "unexpected scalar KV cache total key bytes");
    expect(scalar_kv_plan.value_bytes_total == 196608,
           "unexpected scalar KV cache total value bytes");
    expect(scalar_kv_plan.kv_bytes_total == 393216, "unexpected scalar KV cache total bytes");

    cubulate::runtime::KvCachePlanOptions key_length_kv_options;
    key_length_kv_options.context_length_override = 128;
    key_length_kv_options.bytes_per_element = 4;
    const auto key_length_kv_plan =
        cubulate::runtime::build_kv_cache_plan(key_length_kv_model_info(), key_length_kv_options);
    expect(key_length_kv_plan.plan_ready, "expected key-length KV cache plan to be ready");
    expect(key_length_kv_plan.head_count == 8, "unexpected key-length KV cache head count");
    expect(key_length_kv_plan.head_dim == 256, "unexpected key-length KV cache head dimension");
    expect(key_length_kv_plan.layers.size() == 2,
           "unexpected key-length KV cache layer plan count");
    expect(key_length_kv_plan.layers.at(0).kv_head_count == 2,
           "unexpected key-length KV cache layer 0 KV heads");
    expect(key_length_kv_plan.layers.at(0).key_bytes == 262144,
           "unexpected key-length KV cache layer 0 key bytes");
    expect(key_length_kv_plan.layers.at(0).value_bytes == 262144,
           "unexpected key-length KV cache layer 0 value bytes");
    expect(key_length_kv_plan.kv_bytes_total == 1048576,
           "unexpected key-length KV cache total bytes");

    const auto invalid_path = write_invalid_magic_file();
    bool rejected_invalid_magic = false;
    try {
      (void)reader.read(invalid_path);
    } catch (const std::exception&) {
      rejected_invalid_magic = true;
    }
    expect(rejected_invalid_magic, "expected invalid magic to be rejected");

    const auto truncated_path = write_truncated_tensor_gguf();
    bool rejected_truncated_tensor = false;
    try {
      (void)reader.read(truncated_path);
    } catch (const std::exception&) {
      rejected_truncated_tensor = true;
    }
    expect(rejected_truncated_tensor, "expected truncated tensor span to be rejected");

    const auto padded_path = write_padded_tensor_gguf();
    const auto padded_info = reader.read(padded_path);
    expect(padded_info.tensors.at(0).physical_size == 4160,
           "unexpected padded tensor physical size");
    expect(padded_info.tensors.at(0).logical_size.has_value() &&
               *padded_info.tensors.at(0).logical_size == 4096,
           "unexpected padded tensor logical size");
    expect(padded_info.tensors.at(0).padding_size == 64, "unexpected padded tensor padding size");
    const auto padded_plan = cubulate::runtime::build_model_plan(padded_info, 4096);
    expect(padded_plan.planned_gpu_tensor_count == 1,
           "expected logical-size planning to fit padded tensor in GPU budget");
    expect(padded_plan.planned_gpu_bytes == 4096, "unexpected planned GPU bytes for padded tensor");

    const auto catalog = cubulate::runtime::build_tensor_catalog(info);
    expect(catalog.tensor_count == 1, "unexpected tensor catalog count");
    expect(catalog.named_tensor_count == 1, "unexpected tensor catalog named count");
    expect(catalog.duplicate_name_count == 0, "unexpected duplicate tensor name count");
    expect(catalog.layer_count == 1, "unexpected tensor catalog layer count");
    expect(catalog.unlayered_tensor_count == 0, "unexpected unlayered tensor count");
    expect(catalog.physical_bytes_total == 4096, "unexpected catalog physical bytes");
    expect(catalog.logical_bytes_total == 4096, "unexpected catalog logical bytes");
    expect(catalog.planned_bytes_total == 4096, "unexpected catalog planned bytes");
    expect(catalog.cuda_resident_tensor_count == 0, "unexpected catalog CUDA resident count");
    expect(catalog.layers.size() == 1, "unexpected tensor catalog layer view count");
    expect(catalog.layers.at(0).layer_index.has_value() && *catalog.layers.at(0).layer_index == 0,
           "unexpected tensor catalog layer index");
    expect(catalog.layers.at(0).tensor_indices.size() == 1,
           "unexpected tensor catalog layer tensor count");
    const auto* q_tensor = cubulate::runtime::find_tensor(catalog, "blk.0.attn_q.weight");
    expect(q_tensor != nullptr, "expected tensor lookup by name");
    expect(q_tensor->index == 0, "unexpected looked-up tensor index");
    expect(q_tensor->layer_index.has_value() && *q_tensor->layer_index == 0,
           "unexpected looked-up tensor layer index");
    expect(q_tensor->role == "attn_q.weight", "unexpected looked-up tensor role");
    expect(cubulate::runtime::find_tensor(catalog, "missing.weight") == nullptr,
           "unexpected lookup hit for missing tensor");

    const auto model_plan = cubulate::runtime::build_model_plan(info, 4096);
    expect(model_plan.architecture == "llama", "unexpected model plan architecture");
    expect(model_plan.block_count_key == "llama.block_count",
           "unexpected model plan block_count key");
    expect(model_plan.block_count_ready, "expected model plan block_count readiness");
    expect(model_plan.block_count == 2, "unexpected model plan block_count");
    const auto loaded_catalog =
        cubulate::runtime::build_tensor_catalog(model_plan, {"blk.0.attn_q.weight"});
    expect(loaded_catalog.cuda_resident_tensor_count == 1,
           "unexpected CUDA resident tensor catalog count");
    expect(loaded_catalog.cuda_resident_bytes_total == 4096,
           "unexpected CUDA resident tensor catalog bytes");
    expect(loaded_catalog.layers.at(0).cuda_resident_count == 1,
           "unexpected CUDA resident tensor layer count");

    const auto qwen35_plan =
        cubulate::runtime::build_model_plan(qwen35_mixed_residency_model_info(), 65536);
    const auto tensor_resident = [&](const std::string& name) {
      const auto found =
          std::find_if(qwen35_plan.tensors.begin(), qwen35_plan.tensors.end(),
                       [&](const auto& tensor) { return tensor.name == name; });
      expect(found != qwen35_plan.tensors.end(),
             "expected tensor in qwen35 residency plan: " + name);
      return found->gpu_resident;
    };
    expect(tensor_resident("token_embd.weight"),
           "expected token_embd.weight to stay resident under constrained budget");
    expect(tensor_resident("blk.3.attn_output.weight"),
           "expected attn_output.weight to stay resident under constrained budget");
    expect(tensor_resident("output.weight"),
           "expected output.weight to stay resident under constrained budget");
    expect(!tensor_resident("blk.1.attn_qkv.weight"),
           "expected lower-priority early-layer QKV tensor to be evicted under constrained budget");

    std::filesystem::remove(path);
    std::filesystem::remove(invalid_path);
    std::filesystem::remove(truncated_path);
    std::filesystem::remove(padded_path);
    run_tokenizer_encoder_tests();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "test failed: " << error.what() << "\n";
    return 1;
  }
}
