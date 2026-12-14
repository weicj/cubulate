#include "cubulate/gguf/reader.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "cubulate/gguf/quantization.hpp"

namespace cubulate::gguf {
namespace {

constexpr std::array<char, 4> kMagic = {'G', 'G', 'U', 'F'};
constexpr std::uint64_t kDefaultAlignment = 32;

static_assert(sizeof(bool) == 1, "GGUF bool metadata is encoded as one byte");

template <typename T>
T read_pod(std::istream& input) {
  static_assert(std::is_trivially_copyable_v<T>);
  T value{};
  input.read(reinterpret_cast<char*>(&value), sizeof(T));
  if (!input) {
    throw std::runtime_error("unexpected end of file while reading GGUF data");
  }
  return value;
}

std::string read_string(std::istream& input) {
  const auto size = read_pod<std::uint64_t>(input);
  if (size > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error("GGUF string is too large for this platform");
  }

  std::string value(static_cast<std::size_t>(size), '\0');
  if (!value.empty()) {
    input.read(value.data(), static_cast<std::streamsize>(value.size()));
    if (!input) {
      throw std::runtime_error("unexpected end of file while reading GGUF string");
    }
  }
  return value;
}

std::string truncate_for_summary(const std::string& value, std::size_t limit) {
  if (value.size() <= limit) {
    return value;
  }
  return value.substr(0, limit) + "...";
}

template <typename T>
std::string scalar_to_string(T value) {
  if constexpr (std::is_same_v<T, bool>) {
    return value ? "true" : "false";
  } else if constexpr (std::is_floating_point_v<T>) {
    std::ostringstream out;
    out << std::setprecision(8) << value;
    return out.str();
  } else if constexpr (std::is_same_v<T, std::uint8_t> || std::is_same_v<T, std::int8_t>) {
    return std::to_string(static_cast<int>(value));
  } else {
    return std::to_string(value);
  }
}

struct ParsedMetadataValue {
  std::string summary;
  std::optional<std::string> string_value;
  std::vector<std::string> string_array_values;
  std::vector<std::int64_t> integer_array_values;
  std::vector<std::uint64_t> unsigned_integer_array_values;
  std::optional<std::int64_t> integer_value;
  std::optional<std::uint64_t> unsigned_integer_value;
  std::optional<double> floating_value;
  std::optional<std::uint64_t> array_count;
  std::optional<MetadataType> array_element_type;
};

template <typename T>
void assign_integer_value(ParsedMetadataValue& value, T numeric_value) {
  if constexpr (std::is_signed_v<T>) {
    value.integer_value = static_cast<std::int64_t>(numeric_value);
  } else {
    if constexpr (sizeof(T) < sizeof(std::int64_t)) {
      value.integer_value = static_cast<std::int64_t>(numeric_value);
    } else if (numeric_value <= static_cast<std::make_unsigned_t<std::int64_t>>(
                                    std::numeric_limits<std::int64_t>::max())) {
      value.integer_value = static_cast<std::int64_t>(numeric_value);
    }
  }
}

template <typename T>
void assign_unsigned_integer_value(ParsedMetadataValue& value, T numeric_value) {
  if constexpr (std::is_unsigned_v<T>) {
    value.unsigned_integer_value = static_cast<std::uint64_t>(numeric_value);
  } else if (numeric_value >= 0) {
    value.unsigned_integer_value = static_cast<std::uint64_t>(numeric_value);
  }
}

ParsedMetadataValue read_scalar_value(std::istream& input, MetadataType type,
                                      const ReaderOptions& options) {
  ParsedMetadataValue value;
  switch (type) {
    case MetadataType::UInt8: {
      const auto raw = read_pod<std::uint8_t>(input);
      value.summary = scalar_to_string(raw);
      assign_integer_value(value, raw);
      assign_unsigned_integer_value(value, raw);
      return value;
    }
    case MetadataType::Int8: {
      const auto raw = read_pod<std::int8_t>(input);
      value.summary = scalar_to_string(raw);
      assign_integer_value(value, raw);
      assign_unsigned_integer_value(value, raw);
      return value;
    }
    case MetadataType::UInt16: {
      const auto raw = read_pod<std::uint16_t>(input);
      value.summary = scalar_to_string(raw);
      assign_integer_value(value, raw);
      assign_unsigned_integer_value(value, raw);
      return value;
    }
    case MetadataType::Int16: {
      const auto raw = read_pod<std::int16_t>(input);
      value.summary = scalar_to_string(raw);
      assign_integer_value(value, raw);
      assign_unsigned_integer_value(value, raw);
      return value;
    }
    case MetadataType::UInt32: {
      const auto raw = read_pod<std::uint32_t>(input);
      value.summary = scalar_to_string(raw);
      assign_integer_value(value, raw);
      assign_unsigned_integer_value(value, raw);
      return value;
    }
    case MetadataType::Int32: {
      const auto raw = read_pod<std::int32_t>(input);
      value.summary = scalar_to_string(raw);
      assign_integer_value(value, raw);
      assign_unsigned_integer_value(value, raw);
      return value;
    }
    case MetadataType::Float32: {
      const auto raw = read_pod<float>(input);
      value.summary = scalar_to_string(raw);
      value.floating_value = static_cast<double>(raw);
      return value;
    }
    case MetadataType::Bool:
      value.summary = scalar_to_string(read_pod<bool>(input));
      return value;
    case MetadataType::String: {
      const auto raw = read_string(input);
      value.string_value = raw;
      value.summary = "\"" + truncate_for_summary(raw, options.max_string_preview) + "\"";
      return value;
    }
    case MetadataType::UInt64: {
      const auto raw = read_pod<std::uint64_t>(input);
      value.summary = scalar_to_string(raw);
      assign_integer_value(value, raw);
      assign_unsigned_integer_value(value, raw);
      return value;
    }
    case MetadataType::Int64: {
      const auto raw = read_pod<std::int64_t>(input);
      value.summary = scalar_to_string(raw);
      assign_integer_value(value, raw);
      assign_unsigned_integer_value(value, raw);
      return value;
    }
    case MetadataType::Float64: {
      const auto raw = read_pod<double>(input);
      value.summary = scalar_to_string(raw);
      value.floating_value = raw;
      return value;
    }
    case MetadataType::Array:
      throw std::runtime_error("nested metadata arrays are not supported");
  }

  throw std::runtime_error("unknown GGUF metadata type");
}

void skip_scalar(std::istream& input, MetadataType type) {
  switch (type) {
    case MetadataType::UInt8:
    case MetadataType::Int8:
    case MetadataType::Bool:
      (void)read_pod<std::uint8_t>(input);
      return;
    case MetadataType::UInt16:
    case MetadataType::Int16:
      (void)read_pod<std::uint16_t>(input);
      return;
    case MetadataType::UInt32:
    case MetadataType::Int32:
    case MetadataType::Float32:
      (void)read_pod<std::uint32_t>(input);
      return;
    case MetadataType::UInt64:
    case MetadataType::Int64:
    case MetadataType::Float64:
      (void)read_pod<std::uint64_t>(input);
      return;
    case MetadataType::String:
      (void)read_string(input);
      return;
    case MetadataType::Array:
      throw std::runtime_error("nested metadata arrays are not supported");
  }
}

MetadataType read_metadata_type(std::istream& input) {
  const auto raw = read_pod<std::uint32_t>(input);
  if (raw > static_cast<std::uint32_t>(MetadataType::Float64)) {
    throw std::runtime_error("unknown GGUF metadata type id: " + std::to_string(raw));
  }
  return static_cast<MetadataType>(raw);
}

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
  if (alignment == 0) {
    throw std::runtime_error("GGUF alignment cannot be zero");
  }
  const auto remainder = value % alignment;
  if (remainder == 0) {
    return value;
  }
  return value + (alignment - remainder);
}

std::uint64_t checked_stream_offset(std::istream& input) {
  const auto position = input.tellg();
  if (position < 0) {
    throw std::runtime_error("failed to read GGUF stream position");
  }
  return static_cast<std::uint64_t>(position);
}

bool is_tokenizer_metadata_key(const std::string& key) { return key.rfind("tokenizer.", 0) == 0; }

std::string classify_chat_template_family(const std::string& value) {
  if (value.empty()) {
    return "none";
  }
  if (value.find("<|im_start|>") != std::string::npos ||
      value.find("<|im_end|>") != std::string::npos) {
    return "qwen_chatml";
  }
  if (value.find("<start_of_turn>") != std::string::npos ||
      value.find("<end_of_turn>") != std::string::npos) {
    return "gemma_turns";
  }
  if (value.find("{{ messages }}") != std::string::npos) {
    return "messages_placeholder";
  }
  if (value.find("messages") != std::string::npos) {
    return "jinja_messages";
  }
  return "unknown";
}

void assign_token_id(std::optional<std::int64_t>& token_id, const ParsedMetadataValue& value) {
  if (value.integer_value.has_value()) {
    token_id = value.integer_value;
  }
}

void update_tokenizer_info(TokenizerInfo& tokenizer, const std::string& key,
                           const ParsedMetadataValue& value) {
  if (is_tokenizer_metadata_key(key)) {
    tokenizer.metadata_present = true;
  }

  if (key == "tokenizer.ggml.model") {
    if (value.string_value.has_value()) {
      tokenizer.model = *value.string_value;
    }
    return;
  }

  if (key == "tokenizer.ggml.type") {
    if (value.string_value.has_value()) {
      tokenizer.type = *value.string_value;
    }
    return;
  }

  if (key == "tokenizer.ggml.pre") {
    if (tokenizer.type.empty() && value.string_value.has_value()) {
      tokenizer.type = *value.string_value;
    }
    return;
  }

  if (key == "tokenizer.ggml.tokens") {
    if (value.array_count.has_value()) {
      tokenizer.tokens_count = *value.array_count;
    }
    tokenizer.tokens = value.string_array_values;
    return;
  }

  if (key == "tokenizer.ggml.merges") {
    if (value.array_count.has_value()) {
      tokenizer.merges_count = *value.array_count;
    }
    tokenizer.merges = value.string_array_values;
    return;
  }

  if (key == "tokenizer.ggml.bos_token_id") {
    assign_token_id(tokenizer.bos_token_id, value);
    return;
  }
  if (key == "tokenizer.ggml.eos_token_id") {
    assign_token_id(tokenizer.eos_token_id, value);
    return;
  }
  if (key == "tokenizer.ggml.unk_token_id") {
    assign_token_id(tokenizer.unk_token_id, value);
    return;
  }
  if (key == "tokenizer.ggml.padding_token_id" || key == "tokenizer.ggml.pad_token_id") {
    assign_token_id(tokenizer.pad_token_id, value);
    return;
  }
  if ((key == "tokenizer.chat_template" || key == "tokenizer.ggml.chat_template") &&
      value.string_value.has_value()) {
    tokenizer.chat_template_present = !value.string_value->empty();
    tokenizer.chat_template = *value.string_value;
    tokenizer.chat_template_family = classify_chat_template_family(tokenizer.chat_template);
  }
}

bool should_capture_tokenizer_string_array(const std::string& key, MetadataType element_type) {
  return element_type == MetadataType::String &&
         (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges");
}

bool should_capture_integer_array(const std::string& key, MetadataType element_type) {
  const bool integer_type =
      element_type == MetadataType::UInt8 || element_type == MetadataType::Int8 ||
      element_type == MetadataType::UInt16 || element_type == MetadataType::Int16 ||
      element_type == MetadataType::UInt32 || element_type == MetadataType::Int32 ||
      element_type == MetadataType::UInt64 || element_type == MetadataType::Int64;
  return integer_type && key.find(".attention.head_count_kv") != std::string::npos;
}

ParsedMetadataValue read_array_value(std::istream& input, const std::string& key,
                                     const ReaderOptions& options) {
  ParsedMetadataValue value;
  const auto element_type = read_metadata_type(input);
  if (element_type == MetadataType::Array) {
    throw std::runtime_error("nested GGUF metadata arrays are not supported");
  }

  const auto count = read_pod<std::uint64_t>(input);
  value.array_element_type = element_type;
  value.array_count = count;

  std::ostringstream out;
  out << "array<" << metadata_type_name(element_type) << ">[" << count << "]";
  const bool capture_all = should_capture_tokenizer_string_array(key, element_type);
  const bool capture_integer_array = should_capture_integer_array(key, element_type);
  if (capture_all) {
    value.string_array_values.reserve(static_cast<std::size_t>(count));
  }
  if (capture_integer_array) {
    value.integer_array_values.reserve(static_cast<std::size_t>(count));
    value.unsigned_integer_array_values.reserve(static_cast<std::size_t>(count));
  }

  const auto preview_count =
      std::min<std::uint64_t>(count, static_cast<std::uint64_t>(options.max_array_preview));
  if (preview_count > 0) {
    out << " = [";
    for (std::uint64_t i = 0; i < preview_count; ++i) {
      if (i != 0) {
        out << ", ";
      }
      const auto scalar = read_scalar_value(input, element_type, options);
      out << scalar.summary;
      if (capture_all && scalar.string_value.has_value()) {
        value.string_array_values.push_back(*scalar.string_value);
      }
      if (capture_integer_array) {
        if (scalar.integer_value.has_value()) {
          value.integer_array_values.push_back(*scalar.integer_value);
        }
        if (scalar.unsigned_integer_value.has_value()) {
          value.unsigned_integer_array_values.push_back(*scalar.unsigned_integer_value);
        }
      }
    }
    if (preview_count < count) {
      out << ", ...";
    }
    out << "]";
  }

  for (std::uint64_t i = preview_count; i < count; ++i) {
    if (!capture_all && !capture_integer_array) {
      skip_scalar(input, element_type);
      continue;
    }
    const auto scalar = read_scalar_value(input, element_type, options);
    if (scalar.string_value.has_value()) {
      value.string_array_values.push_back(*scalar.string_value);
    }
    if (capture_integer_array) {
      if (scalar.integer_value.has_value()) {
        value.integer_array_values.push_back(*scalar.integer_value);
      }
      if (scalar.unsigned_integer_value.has_value()) {
        value.unsigned_integer_array_values.push_back(*scalar.unsigned_integer_value);
      }
    }
  }

  value.summary = out.str();
  return value;
}

ParsedMetadataValue read_metadata_value(std::istream& input, const std::string& key,
                                        MetadataType type, const ReaderOptions& options) {
  if (type == MetadataType::Array) {
    return read_array_value(input, key, options);
  }
  return read_scalar_value(input, type, options);
}

}  // namespace

std::string metadata_type_name(MetadataType type) {
  switch (type) {
    case MetadataType::UInt8:
      return "uint8";
    case MetadataType::Int8:
      return "int8";
    case MetadataType::UInt16:
      return "uint16";
    case MetadataType::Int16:
      return "int16";
    case MetadataType::UInt32:
      return "uint32";
    case MetadataType::Int32:
      return "int32";
    case MetadataType::Float32:
      return "float32";
    case MetadataType::Bool:
      return "bool";
    case MetadataType::String:
      return "string";
    case MetadataType::Array:
      return "array";
    case MetadataType::UInt64:
      return "uint64";
    case MetadataType::Int64:
      return "int64";
    case MetadataType::Float64:
      return "float64";
  }
  return "unknown";
}

std::string ggml_type_name(std::uint32_t type) {
  switch (type) {
    case 0:
      return "F32";
    case 1:
      return "F16";
    case 2:
      return "Q4_0";
    case 3:
      return "Q4_1";
    case 6:
      return "Q5_0";
    case 7:
      return "Q5_1";
    case 8:
      return "Q8_0";
    case 9:
      return "Q8_1";
    case 10:
      return "Q2_K";
    case 11:
      return "Q3_K";
    case 12:
      return "Q4_K";
    case 13:
      return "Q5_K";
    case 14:
      return "Q6_K";
    case 15:
      return "Q8_K";
    case 16:
      return "IQ2_XXS";
    case 17:
      return "IQ2_XS";
    case 18:
      return "IQ3_XXS";
    case 19:
      return "IQ1_S";
    case 20:
      return "IQ4_NL";
    case 21:
      return "IQ3_S";
    case 22:
      return "IQ2_S";
    case 23:
      return "IQ4_XS";
    case 24:
      return "I8";
    case 25:
      return "I16";
    case 26:
      return "I32";
    case 27:
      return "I64";
    case 28:
      return "F64";
    case 29:
      return "IQ1_M";
    case 30:
      return "BF16";
    default:
      return "UNKNOWN(" + std::to_string(type) + ")";
  }
}

Reader::Reader(ReaderOptions options) : options_(options) {}

ModelInfo Reader::read(const std::filesystem::path& path) const {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("failed to open GGUF file: " + path.string());
  }

  ModelInfo info;
  info.path = path;
  info.file_size = std::filesystem::file_size(path);

  std::array<char, 4> magic{};
  input.read(magic.data(), static_cast<std::streamsize>(magic.size()));
  if (!input || magic != kMagic) {
    throw std::runtime_error("not a GGUF file: invalid magic");
  }

  info.version = read_pod<std::uint32_t>(input);
  if (info.version < 2 || info.version > 3) {
    throw std::runtime_error("unsupported GGUF version: " + std::to_string(info.version));
  }
  info.tensor_count = read_pod<std::uint64_t>(input);
  info.metadata_count = read_pod<std::uint64_t>(input);
  info.alignment = kDefaultAlignment;

  info.metadata.reserve(
      static_cast<std::size_t>(std::min<std::uint64_t>(info.metadata_count, 4096)));
  for (std::uint64_t i = 0; i < info.metadata_count; ++i) {
    MetadataEntry entry;
    entry.key = read_string(input);
    entry.type = read_metadata_type(input);
    entry.type_name = metadata_type_name(entry.type);
    const auto parsed_value = read_metadata_value(input, entry.key, entry.type, options_);
    entry.summary = parsed_value.summary;
    entry.value_string = parsed_value.string_value;
    entry.value_uint = parsed_value.unsigned_integer_value;
    entry.value_int = parsed_value.integer_value;
    entry.value_float = parsed_value.floating_value;
    entry.array_count = parsed_value.array_count;
    entry.array_element_type = parsed_value.array_element_type;
    entry.value_int_array = parsed_value.integer_array_values;
    entry.value_uint_array = parsed_value.unsigned_integer_array_values;
    if (entry.key == "general.alignment") {
      if (parsed_value.integer_value.has_value() && *parsed_value.integer_value > 0) {
        info.alignment = static_cast<std::uint64_t>(*parsed_value.integer_value);
      }
    }
    update_tokenizer_info(info.tokenizer, entry.key, parsed_value);
    info.metadata.push_back(std::move(entry));
  }

  info.tensors.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(info.tensor_count, 4096)));
  for (std::uint64_t i = 0; i < info.tensor_count; ++i) {
    TensorInfo tensor;
    tensor.name = read_string(input);
    const auto dimension_count = read_pod<std::uint32_t>(input);
    if (dimension_count > 8) {
      throw std::runtime_error("unsupported GGUF tensor dimension count: " +
                               std::to_string(dimension_count));
    }
    tensor.dimensions.reserve(dimension_count);
    for (std::uint32_t j = 0; j < dimension_count; ++j) {
      tensor.dimensions.push_back(read_pod<std::uint64_t>(input));
    }
    tensor.ggml_type = read_pod<std::uint32_t>(input);
    tensor.offset = read_pod<std::uint64_t>(input);
    info.tensors.push_back(std::move(tensor));
  }

  info.tensor_data_offset = align_up(checked_stream_offset(input), info.alignment);
  for (auto& tensor : info.tensors) {
    if (tensor.offset > std::numeric_limits<std::uint64_t>::max() - info.tensor_data_offset) {
      throw std::runtime_error("GGUF tensor offset overflow for tensor: " + tensor.name);
    }
    tensor.absolute_offset = info.tensor_data_offset + tensor.offset;
  }

  std::vector<std::size_t> tensor_order(info.tensors.size());
  std::iota(tensor_order.begin(), tensor_order.end(), 0);
  std::sort(tensor_order.begin(), tensor_order.end(), [&info](std::size_t left, std::size_t right) {
    return info.tensors[left].absolute_offset < info.tensors[right].absolute_offset;
  });
  for (std::size_t order_index = 0; order_index < tensor_order.size(); ++order_index) {
    auto& tensor = info.tensors[tensor_order[order_index]];
    if (tensor.absolute_offset > info.file_size) {
      throw std::runtime_error("GGUF tensor offset exceeds file size for tensor: " + tensor.name);
    }
    const auto next_offset = order_index + 1 < tensor_order.size()
                                 ? info.tensors[tensor_order[order_index + 1]].absolute_offset
                                 : info.file_size;
    if (next_offset < tensor.absolute_offset) {
      throw std::runtime_error("GGUF tensor offsets are not monotonic near tensor: " + tensor.name);
    }
    tensor.physical_size = next_offset - tensor.absolute_offset;
    if (tensor.physical_size == 0) {
      throw std::runtime_error("GGUF tensor has zero physical span: " + tensor.name);
    }
    tensor.logical_size = logical_tensor_size(tensor.ggml_type, tensor.dimensions, tensor.name);
    if (tensor.logical_size.has_value()) {
      if (tensor.physical_size < *tensor.logical_size) {
        throw std::runtime_error("GGUF tensor physical span is smaller than logical size: " +
                                 tensor.name);
      }
      tensor.padding_size = tensor.physical_size - *tensor.logical_size;
    }
  }

  return info;
}

}  // namespace cubulate::gguf
