#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace cubulate::gguf {

enum class MetadataType : std::uint32_t {
  UInt8 = 0,
  Int8 = 1,
  UInt16 = 2,
  Int16 = 3,
  UInt32 = 4,
  Int32 = 5,
  Float32 = 6,
  Bool = 7,
  String = 8,
  Array = 9,
  UInt64 = 10,
  Int64 = 11,
  Float64 = 12,
};

struct MetadataEntry {
  std::string key;
  MetadataType type{};
  std::string type_name;
  std::string summary;
  std::optional<std::string> value_string;
  std::optional<std::uint64_t> value_uint;
  std::optional<std::int64_t> value_int;
  std::optional<double> value_float;
  std::optional<std::uint64_t> array_count;
  std::optional<MetadataType> array_element_type;
  std::vector<std::int64_t> value_int_array;
  std::vector<std::uint64_t> value_uint_array;
};

struct TensorInfo {
  std::string name;
  std::vector<std::uint64_t> dimensions;
  std::uint32_t ggml_type{};
  std::uint64_t offset{};
  std::uint64_t absolute_offset{};
  std::uint64_t physical_size{};
  std::optional<std::uint64_t> logical_size;
  std::uint64_t padding_size{};
};

struct TokenizerInfo {
  bool metadata_present = false;
  std::string model;
  std::string type;
  std::optional<std::uint64_t> tokens_count;
  std::optional<std::uint64_t> merges_count;
  std::vector<std::string> tokens;
  std::vector<std::string> merges;
  std::optional<std::int64_t> bos_token_id;
  std::optional<std::int64_t> eos_token_id;
  std::optional<std::int64_t> unk_token_id;
  std::optional<std::int64_t> pad_token_id;
  bool chat_template_present = false;
  std::string chat_template;
  std::string chat_template_family{"none"};
};

struct ModelInfo {
  std::filesystem::path path;
  std::uint64_t file_size{};
  std::uint32_t version{};
  std::uint64_t alignment{32};
  std::uint64_t tensor_data_offset{};
  std::uint64_t tensor_count{};
  std::uint64_t metadata_count{};
  std::vector<MetadataEntry> metadata;
  std::vector<TensorInfo> tensors;
  TokenizerInfo tokenizer;
};

struct ReaderOptions {
  std::size_t max_array_preview = 8;
  std::size_t max_string_preview = 120;
};

std::string metadata_type_name(MetadataType type);
std::string ggml_type_name(std::uint32_t type);

}  // namespace cubulate::gguf
