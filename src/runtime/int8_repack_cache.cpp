#include "cubulate/runtime/int8_repack_cache.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/stat.h>
#endif

namespace cubulate::runtime {
namespace {

constexpr std::array<char, 8> kInt8RepackCacheMagic{{'N', 'X', 'I', '8', 'C', '0', '0', '1'}};
constexpr std::uint32_t kInt8RepackCacheVersion = 3;

class Fnv1a64Hasher {
 public:
  void update_string(std::string_view value) {
    update_pod(static_cast<std::uint64_t>(value.size()));
    for (const auto byte : value) {
      digest_ ^= static_cast<std::uint64_t>(static_cast<unsigned char>(byte));
      digest_ *= kPrime;
    }
  }

  template <typename T>
  void update_pod(const T& value) {
    static_assert(std::is_trivially_copyable_v<T>);
    const auto* bytes = reinterpret_cast<const unsigned char*>(&value);
    for (std::size_t index = 0; index < sizeof(T); ++index) {
      digest_ ^= static_cast<std::uint64_t>(bytes[index]);
      digest_ *= kPrime;
    }
  }

  void update_bool(bool value) { update_pod(static_cast<std::uint8_t>(value ? 1U : 0U)); }

  template <typename T>
  void update_vector_pod(const std::vector<T>& values) {
    update_pod(static_cast<std::uint64_t>(values.size()));
    for (const auto& value : values) {
      update_pod(value);
    }
  }

  void update_vector_string(const std::vector<std::string>& values) {
    update_pod(static_cast<std::uint64_t>(values.size()));
    for (const auto& value : values) {
      update_string(value);
    }
  }

  [[nodiscard]] std::uint64_t digest() const noexcept { return digest_; }

 private:
  static constexpr std::uint64_t kOffset = 14695981039346656037ULL;
  static constexpr std::uint64_t kPrime = 1099511628211ULL;
  std::uint64_t digest_{kOffset};
};

template <typename T>
T read_binary_value(std::istream& input, const std::string& context) {
  T value{};
  input.read(reinterpret_cast<char*>(&value), sizeof(T));
  if (!input) {
    throw std::runtime_error(context + " read failed");
  }
  return value;
}

void read_binary_bytes(std::istream& input, char* data, std::size_t size,
                       const std::string& context) {
  input.read(data, static_cast<std::streamsize>(size));
  if (!input) {
    throw std::runtime_error(context + " read failed");
  }
}

std::size_t checked_size_from_u64(std::uint64_t value, const std::string& context) {
  if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error(context + " is too large for this platform");
  }
  return static_cast<std::size_t>(value);
}

std::streamoff checked_streamoff_from_u64(std::uint64_t value, const std::string& context) {
  if (value > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max())) {
    throw std::runtime_error(context + " is too large for streamoff");
  }
  return static_cast<std::streamoff>(value);
}

std::uint64_t checked_multiply_u64(std::uint64_t left, std::uint64_t right,
                                   const std::string& context) {
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw std::runtime_error(context + " overflow");
  }
  return left * right;
}

std::uint64_t checked_add_u64(std::uint64_t left, std::uint64_t right,
                              const std::string& context) {
  if (right > std::numeric_limits<std::uint64_t>::max() - left) {
    throw std::runtime_error(context + " overflow");
  }
  return left + right;
}

std::string read_binary_string(std::istream& input, const std::string& context) {
  const auto size = read_binary_value<std::uint64_t>(input, context + " length");
  std::string value(checked_size_from_u64(size, context + " size"), '\0');
  if (!value.empty()) {
    read_binary_bytes(input, value.data(), value.size(), context);
  }
  return value;
}

template <typename T>
void update_optional_pod_hash(Fnv1a64Hasher& hasher, const std::optional<T>& value) {
  hasher.update_bool(value.has_value());
  if (value.has_value()) {
    hasher.update_pod(*value);
  }
}

void update_optional_string_hash(Fnv1a64Hasher& hasher,
                                 const std::optional<std::string>& value) {
  hasher.update_bool(value.has_value());
  if (value.has_value()) {
    hasher.update_string(*value);
  }
}

void update_optional_metadata_type_hash(
    Fnv1a64Hasher& hasher, const std::optional<cubulate::gguf::MetadataType>& value) {
  hasher.update_bool(value.has_value());
  if (value.has_value()) {
    const auto encoded = static_cast<std::underlying_type_t<cubulate::gguf::MetadataType>>(*value);
    hasher.update_pod(encoded);
  }
}

std::string format_fnv1a64_digest(std::uint64_t digest) {
  std::ostringstream output;
  output << "fnv1a64:" << std::hex << std::nouppercase << std::setfill('0') << std::setw(16)
         << digest;
  return output.str();
}

bool same_or_equivalent_path(const std::filesystem::path& left,
                             const std::filesystem::path& right) {
  std::error_code left_error;
  std::error_code right_error;
  const auto normalized_left = std::filesystem::weakly_canonical(left, left_error);
  const auto normalized_right = std::filesystem::weakly_canonical(right, right_error);
  if (!left_error && !right_error) {
    return normalized_left == normalized_right;
  }
  return left == right;
}

std::string normalize_path_key(const std::filesystem::path& path) {
  std::error_code error;
  const auto normalized = std::filesystem::weakly_canonical(path, error);
  return error ? path.lexically_normal().string() : normalized.string();
}

struct Int8RepackCacheTensorIndexRecord {
  std::string name;
  std::uint32_t ggml_type{};
  std::uint64_t rows{};
  std::uint64_t cols{};
  std::uint64_t element_count{};
  std::uint64_t required_encoded_bytes{};
  std::uint64_t encoded_span_bytes{};
  std::uint64_t repacked_value_bytes{};
  std::uint64_t repacked_row_scale_count{};
  std::uint64_t repacked_row_scale_bytes{};
  std::uint64_t repacked_total_bytes{};
  std::uint64_t zero_row_count{};
  float max_abs_weight{};
  float mean_abs_error{};
  float max_abs_error{};
  std::uint64_t values_file_offset{};
  std::uint64_t row_scales_file_offset{};
};

struct Int8RepackCacheFileIdentity {
  bool valid{};
  std::uintmax_t file_size{};
  std::filesystem::file_time_type write_time{};
#if defined(__unix__) || defined(__APPLE__)
  std::uint64_t device{};
  std::uint64_t inode{};
#endif
};

Int8RepackCacheFileIdentity read_int8_repack_cache_file_identity(
    const std::filesystem::path& path) {
  Int8RepackCacheFileIdentity identity;
  std::error_code size_error;
  identity.file_size = std::filesystem::file_size(path, size_error);
  std::error_code time_error;
  identity.write_time = std::filesystem::last_write_time(path, time_error);
#if defined(__unix__) || defined(__APPLE__)
  struct stat file_stat {};
  if (::stat(path.c_str(), &file_stat) != 0) {
    return identity;
  }
  identity.device = static_cast<std::uint64_t>(file_stat.st_dev);
  identity.inode = static_cast<std::uint64_t>(file_stat.st_ino);
#endif
  identity.valid = !size_error && !time_error;
  return identity;
}

bool same_int8_repack_cache_file_identity(const Int8RepackCacheFileIdentity& left,
                                          const Int8RepackCacheFileIdentity& right) {
  if (!left.valid || !right.valid || left.file_size != right.file_size ||
      left.write_time != right.write_time) {
    return false;
  }
#if defined(__unix__) || defined(__APPLE__)
  return left.device == right.device && left.inode == right.inode;
#else
  return true;
#endif
}

struct SharedInt8RepackCache {
  std::filesystem::path path;
  Int8RepackCacheFileIdentity identity;
  std::uint32_t version{kInt8RepackCacheVersion};
  std::string source_model_path;
  std::string source_model_contract_fingerprint_algorithm{"fnv1a64"};
  std::string source_model_contract_fingerprint;
  std::string execution_format{"ExecW8A8RowwiseSymmetric"};
  Int8RepackCacheSelectionMetadata selection;
  std::vector<Int8RepackCacheTensorIndexRecord> tensors;
  std::unordered_map<std::string, std::size_t> tensor_indices;
  std::unordered_map<std::string, std::shared_ptr<const Int8RowwiseWeightReference>> loaded_tensors;
  std::unordered_map<std::string, std::string> compatibility_by_model_path;
  std::mutex mutex;
};

std::mutex g_int8_repack_cache_registry_mutex;
std::unordered_map<std::string, std::shared_ptr<SharedInt8RepackCache>>
    g_int8_repack_cache_registry;

std::shared_ptr<SharedInt8RepackCache> read_int8_repack_cache_index(
    const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("int8-repack-cache could not open cache file");
  }

  std::array<char, kInt8RepackCacheMagic.size()> magic{};
  read_binary_bytes(input, magic.data(), magic.size(), "int8-repack-cache magic");
  if (magic != kInt8RepackCacheMagic) {
    throw std::runtime_error("int8-repack-cache invalid cache magic");
  }

  auto cache = std::make_shared<SharedInt8RepackCache>();
  cache->path = path;
  cache->identity = read_int8_repack_cache_file_identity(path);
  if (!cache->identity.valid) {
    throw std::runtime_error("int8-repack-cache could not stat cache file");
  }
  cache->version = read_binary_value<std::uint32_t>(input, "int8-repack-cache version");
  if (cache->version == 0 || cache->version > kInt8RepackCacheVersion) {
    throw std::runtime_error("int8-repack-cache unsupported cache version");
  }
  cache->source_model_path = read_binary_string(input, "int8-repack-cache source model path");
  if (cache->version >= 2) {
    cache->source_model_contract_fingerprint_algorithm = read_binary_string(
        input, "int8-repack-cache source model contract fingerprint algorithm");
    cache->source_model_contract_fingerprint = read_binary_string(
        input, "int8-repack-cache source model contract fingerprint");
  }
  cache->execution_format = read_binary_string(input, "int8-repack-cache execution format");
  if (cache->version >= 3) {
    cache->selection.selection_kind =
        read_binary_string(input, "int8-repack-cache selection kind");
    cache->selection.layer_start =
        read_binary_value<std::uint64_t>(input, "int8-repack-cache selection layer start");
    cache->selection.layer_count =
        read_binary_value<std::uint64_t>(input, "int8-repack-cache selection layer count");
    cache->selection.layer_end_exclusive = read_binary_value<std::uint64_t>(
        input, "int8-repack-cache selection layer end exclusive");
  }

  const auto tensor_count = read_binary_value<std::uint64_t>(input, "int8-repack-cache tensor count");
  cache->tensors.reserve(checked_size_from_u64(tensor_count, "int8-repack-cache tensor count"));
  cache->tensor_indices.reserve(checked_size_from_u64(tensor_count, "int8-repack-cache tensor count"));
  for (std::uint64_t index = 0; index < tensor_count; ++index) {
    Int8RepackCacheTensorIndexRecord tensor;
    tensor.name = read_binary_string(input, "int8-repack-cache tensor name");
    tensor.ggml_type = read_binary_value<std::uint32_t>(input, "int8-repack-cache ggml type");
    tensor.rows = read_binary_value<std::uint64_t>(input, "int8-repack-cache rows");
    tensor.cols = read_binary_value<std::uint64_t>(input, "int8-repack-cache cols");
    tensor.element_count =
        read_binary_value<std::uint64_t>(input, "int8-repack-cache element count");
    tensor.required_encoded_bytes =
        read_binary_value<std::uint64_t>(input, "int8-repack-cache required encoded bytes");
    tensor.encoded_span_bytes =
        read_binary_value<std::uint64_t>(input, "int8-repack-cache encoded span bytes");
    tensor.repacked_value_bytes =
        read_binary_value<std::uint64_t>(input, "int8-repack-cache repacked value bytes");
    tensor.repacked_row_scale_count =
        read_binary_value<std::uint64_t>(input, "int8-repack-cache row scale count");
    tensor.repacked_row_scale_bytes =
        read_binary_value<std::uint64_t>(input, "int8-repack-cache row scale bytes");
    tensor.repacked_total_bytes =
        read_binary_value<std::uint64_t>(input, "int8-repack-cache total bytes");
    tensor.zero_row_count =
        read_binary_value<std::uint64_t>(input, "int8-repack-cache zero row count");
    tensor.max_abs_weight =
        read_binary_value<float>(input, "int8-repack-cache max abs weight");
    tensor.mean_abs_error =
        read_binary_value<float>(input, "int8-repack-cache mean abs error");
    tensor.max_abs_error =
        read_binary_value<float>(input, "int8-repack-cache max abs error");

    const auto value_count =
        read_binary_value<std::uint64_t>(input, "int8-repack-cache values count");
    tensor.values_file_offset =
        static_cast<std::uint64_t>(input.tellg());
    input.seekg(checked_streamoff_from_u64(value_count, "int8-repack-cache values count"),
                std::ios::cur);
    if (!input) {
      throw std::runtime_error("int8-repack-cache values seek failed");
    }

    const auto row_scale_count =
        read_binary_value<std::uint64_t>(input, "int8-repack-cache row scales count");
    tensor.row_scales_file_offset =
        static_cast<std::uint64_t>(input.tellg());
    const auto row_scale_bytes = checked_multiply_u64(
        row_scale_count, sizeof(float), "int8-repack-cache row scales byte count");
    input.seekg(checked_streamoff_from_u64(row_scale_bytes, "int8-repack-cache row scales bytes"),
                std::ios::cur);
    if (!input) {
      throw std::runtime_error("int8-repack-cache row scales seek failed");
    }

    if (tensor.repacked_value_bytes != value_count) {
      throw std::runtime_error("int8-repack-cache repacked value byte count mismatch");
    }
    if (tensor.repacked_row_scale_count != row_scale_count) {
      throw std::runtime_error("int8-repack-cache row scale count mismatch");
    }
    if (tensor.element_count !=
        checked_multiply_u64(tensor.rows, tensor.cols, "int8-repack-cache element count")) {
      throw std::runtime_error("int8-repack-cache element count mismatch");
    }
    if (tensor.repacked_row_scale_bytes != row_scale_bytes) {
      throw std::runtime_error("int8-repack-cache row scale byte count mismatch");
    }
    if (tensor.repacked_total_bytes !=
        checked_add_u64(tensor.repacked_value_bytes, tensor.repacked_row_scale_bytes,
                        "int8-repack-cache total bytes")) {
      throw std::runtime_error("int8-repack-cache total byte count mismatch");
    }

    const auto inserted = cache->tensor_indices.emplace(tensor.name, cache->tensors.size());
    if (!inserted.second) {
      throw std::runtime_error("int8-repack-cache duplicate tensor name");
    }
    cache->tensors.push_back(std::move(tensor));
  }

  const auto final_identity = read_int8_repack_cache_file_identity(path);
  if (!same_int8_repack_cache_file_identity(cache->identity, final_identity)) {
    throw std::runtime_error("int8-repack-cache changed while loading index; retry required");
  }

  return cache;
}

std::shared_ptr<SharedInt8RepackCache> get_or_load_int8_repack_cache(
    const std::filesystem::path& path) {
  const auto key = normalize_path_key(path);
  const auto identity = read_int8_repack_cache_file_identity(path);
  if (!identity.valid) {
    throw std::runtime_error("int8-repack-cache could not stat cache file");
  }
  {
    std::lock_guard<std::mutex> lock(g_int8_repack_cache_registry_mutex);
    if (const auto found = g_int8_repack_cache_registry.find(key);
        found != g_int8_repack_cache_registry.end()) {
      if (same_int8_repack_cache_file_identity(found->second->identity, identity)) {
        return found->second;
      }
      g_int8_repack_cache_registry.erase(found);
    }
  }

  auto cache = read_int8_repack_cache_index(path);
  std::lock_guard<std::mutex> lock(g_int8_repack_cache_registry_mutex);
  const auto [found, inserted] = g_int8_repack_cache_registry.emplace(key, std::move(cache));
  return found->second;
}

std::string validate_int8_repack_cache_attach_compatibility(
    const SharedInt8RepackCache& cache, const cubulate::gguf::ModelInfo& info,
    const std::string& model_path) {
  if (cache.execution_format != "ExecW8A8RowwiseSymmetric") {
    return "int8-repack-cache execution format mismatch";
  }

  if (cache.version >= 2) {
    if (cache.source_model_contract_fingerprint_algorithm != "fnv1a64") {
      return "int8-repack-cache source model contract fingerprint algorithm mismatch";
    }
    if (cache.source_model_contract_fingerprint.empty()) {
      return "int8-repack-cache source model contract fingerprint is missing";
    }
    if (build_int8_repack_cache_model_contract_fingerprint(info) !=
        cache.source_model_contract_fingerprint) {
      return "int8-repack-cache source model contract fingerprint mismatch";
    }
  } else if (!same_or_equivalent_path(cache.source_model_path, model_path)) {
    return "int8-repack-cache source model path mismatch";
  }

  std::unordered_map<std::string, const cubulate::gguf::TensorInfo*> tensor_lookup;
  tensor_lookup.reserve(info.tensors.size());
  for (const auto& tensor : info.tensors) {
    tensor_lookup.emplace(tensor.name, &tensor);
  }

  std::unordered_set<std::string> seen_tensor_names;
  seen_tensor_names.reserve(cache.tensors.size());
  for (const auto& tensor : cache.tensors) {
    const auto found = tensor_lookup.find(tensor.name);
    if (found == tensor_lookup.end()) {
      return "int8-repack-cache attach could not find selected tensor in GGUF";
    }
    const auto& source = *found->second;
    if (source.dimensions.size() != 2) {
      return "int8-repack-cache attach requires rank-2 GGUF tensor";
    }
    if (source.ggml_type != tensor.ggml_type) {
      return "int8-repack-cache attach GGML type mismatch";
    }
    if (source.dimensions[0] != tensor.cols || source.dimensions[1] != tensor.rows) {
      return "int8-repack-cache attach tensor shape mismatch";
    }
    if (!seen_tensor_names.insert(tensor.name).second) {
      return "int8-repack-cache attach duplicate tensor name";
    }
  }

  return {};
}

std::shared_ptr<const Int8RowwiseWeightReference> load_int8_repack_cache_tensor(
    SharedInt8RepackCache& cache, const std::string& tensor_name) {
  std::lock_guard<std::mutex> lock(cache.mutex);
  if (const auto found = cache.loaded_tensors.find(tensor_name); found != cache.loaded_tensors.end()) {
    return found->second;
  }

  const auto found_index = cache.tensor_indices.find(tensor_name);
  if (found_index == cache.tensor_indices.end()) {
    return nullptr;
  }
  const auto& record = cache.tensors.at(found_index->second);

  const auto current_identity = read_int8_repack_cache_file_identity(cache.path);
  if (!same_int8_repack_cache_file_identity(cache.identity, current_identity)) {
    throw std::runtime_error("int8-repack-cache changed while attached; reload is required");
  }

  std::ifstream input(cache.path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("int8-repack-cache could not reopen cache file");
  }
  const auto opened_identity = read_int8_repack_cache_file_identity(cache.path);
  if (!same_int8_repack_cache_file_identity(cache.identity, opened_identity)) {
    throw std::runtime_error("int8-repack-cache changed while opening tensor; reload is required");
  }

  auto reference = std::make_shared<Int8RowwiseWeightReference>();
  reference->tensor_name = record.name;
  reference->ggml_type = record.ggml_type;
  reference->dimensions = {record.cols, record.rows};
  reference->rows = record.rows;
  reference->cols = record.cols;
  reference->element_count = record.element_count;
  reference->required_encoded_bytes = record.required_encoded_bytes;
  reference->packed.format = cache.execution_format;
  reference->packed.rows = record.rows;
  reference->packed.cols = record.cols;
  reference->packed.max_abs_weight = record.max_abs_weight;
  reference->packed.values.resize(
      checked_size_from_u64(record.repacked_value_bytes, "int8-repack-cache values bytes"));
  reference->packed.row_scales.resize(checked_size_from_u64(record.repacked_row_scale_count,
                                                            "int8-repack-cache row scales"));

  input.seekg(checked_streamoff_from_u64(record.values_file_offset,
                                         "int8-repack-cache values file offset"));
  if (!reference->packed.values.empty()) {
    read_binary_bytes(input, reinterpret_cast<char*>(reference->packed.values.data()),
                      reference->packed.values.size(), "int8-repack-cache values");
  }
  input.seekg(checked_streamoff_from_u64(record.row_scales_file_offset,
                                         "int8-repack-cache row scales file offset"));
  if (!reference->packed.row_scales.empty()) {
    read_binary_bytes(input, reinterpret_cast<char*>(reference->packed.row_scales.data()),
                      reference->packed.row_scales.size() * sizeof(float),
                      "int8-repack-cache row scales");
  }

  cache.loaded_tensors.emplace(tensor_name, reference);
  return reference;
}

}  // namespace

std::string build_int8_repack_cache_model_contract_fingerprint(const cubulate::gguf::ModelInfo& info) {
  Fnv1a64Hasher hasher;
  hasher.update_string("nexallm_int8_repack_cache_model_contract_v1");
  hasher.update_pod(info.version);
  hasher.update_pod(info.alignment);
  hasher.update_pod(info.tensor_data_offset);
  hasher.update_pod(info.tensor_count);
  hasher.update_pod(info.metadata_count);

  hasher.update_pod(static_cast<std::uint64_t>(info.metadata.size()));
  for (const auto& entry : info.metadata) {
    hasher.update_string(entry.key);
    hasher.update_pod(static_cast<std::uint32_t>(entry.type));
    hasher.update_string(entry.type_name);
    hasher.update_string(entry.summary);
    update_optional_string_hash(hasher, entry.value_string);
    update_optional_pod_hash(hasher, entry.value_uint);
    update_optional_pod_hash(hasher, entry.value_int);
    update_optional_pod_hash(hasher, entry.array_count);
    update_optional_metadata_type_hash(hasher, entry.array_element_type);
    hasher.update_vector_pod(entry.value_int_array);
    hasher.update_vector_pod(entry.value_uint_array);
  }

  hasher.update_bool(info.tokenizer.metadata_present);
  hasher.update_string(info.tokenizer.model);
  hasher.update_string(info.tokenizer.type);
  update_optional_pod_hash(hasher, info.tokenizer.tokens_count);
  update_optional_pod_hash(hasher, info.tokenizer.merges_count);
  hasher.update_vector_string(info.tokenizer.tokens);
  hasher.update_vector_string(info.tokenizer.merges);
  update_optional_pod_hash(hasher, info.tokenizer.bos_token_id);
  update_optional_pod_hash(hasher, info.tokenizer.eos_token_id);
  update_optional_pod_hash(hasher, info.tokenizer.unk_token_id);
  update_optional_pod_hash(hasher, info.tokenizer.pad_token_id);
  hasher.update_bool(info.tokenizer.chat_template_present);
  hasher.update_string(info.tokenizer.chat_template);
  hasher.update_string(info.tokenizer.chat_template_family);

  hasher.update_pod(static_cast<std::uint64_t>(info.tensors.size()));
  for (const auto& tensor : info.tensors) {
    hasher.update_string(tensor.name);
    hasher.update_vector_pod(tensor.dimensions);
    hasher.update_pod(tensor.ggml_type);
    hasher.update_pod(tensor.physical_size);
    update_optional_pod_hash(hasher, tensor.logical_size);
    hasher.update_pod(tensor.padding_size);
  }

  return format_fnv1a64_digest(hasher.digest());
}

std::filesystem::path resolve_int8_repack_cache_path_request(
    const std::string& requested_path, const std::filesystem::path& model_path) {
  if (requested_path.empty()) {
    return {};
  }
  if (requested_path != "auto") {
    return std::filesystem::path(requested_path);
  }
  if (model_path.empty() || model_path.filename().empty()) {
    return {};
  }
  auto resolved = model_path;
  if (resolved.has_extension()) {
    resolved.replace_extension(".nxi8");
  } else {
    resolved += ".nxi8";
  }
  return resolved;
}

std::filesystem::path resolve_existing_int8_repack_cache_auto_path(
    const std::filesystem::path& model_path) {
  const auto resolved = resolve_int8_repack_cache_path_request("auto", model_path);
  if (resolved.empty() || !std::filesystem::exists(resolved)) {
    return {};
  }
  return resolved;
}

Int8RepackCacheCatalog inspect_int8_repack_cache_catalog(
    const cubulate::gguf::ModelInfo& info, const std::string& model_path,
    const std::string& requested_cache_path, bool cache_required) {
  Int8RepackCacheCatalog result;
  const auto resolved_path = requested_cache_path.empty()
                                 ? resolve_existing_int8_repack_cache_auto_path(model_path)
                                 : resolve_int8_repack_cache_path_request(requested_cache_path,
                                                                          model_path);
  if (resolved_path.empty()) {
    if (cache_required) {
      throw std::runtime_error("int8-repack-cache was required but no cache path could be resolved");
    }
    return result;
  }
  if (!std::filesystem::exists(resolved_path)) {
    if (cache_required) {
      throw std::runtime_error("int8-repack-cache path does not exist: " + resolved_path.string());
    }
    result.cache_path = resolved_path.string();
    return result;
  }

  auto cache = get_or_load_int8_repack_cache(resolved_path);
  const auto model_path_key = normalize_path_key(model_path);
  std::string incompatible_reason;
  bool compatibility_cached = false;
  {
    std::lock_guard<std::mutex> lock(cache->mutex);
    const auto found = cache->compatibility_by_model_path.find(model_path_key);
    if (found != cache->compatibility_by_model_path.end()) {
      incompatible_reason = found->second;
      compatibility_cached = true;
    }
  }
  if (!compatibility_cached) {
    const auto validated_reason =
        validate_int8_repack_cache_attach_compatibility(*cache, info, model_path);
    std::lock_guard<std::mutex> lock(cache->mutex);
    const auto [found, inserted] =
        cache->compatibility_by_model_path.emplace(model_path_key, validated_reason);
    incompatible_reason = inserted ? validated_reason : found->second;
  }
  if (!incompatible_reason.empty()) {
    if (cache_required) {
      throw std::runtime_error(incompatible_reason);
    }
    result.cache_path = resolved_path.string();
    result.incompatible_reason = incompatible_reason;
    return result;
  }

  result.attached = true;
  result.cache_path = resolved_path.string();
  result.tensors.reserve(cache->tensors.size());
  for (const auto& tensor : cache->tensors) {
    Int8RepackCacheTensorDescriptor descriptor;
    descriptor.tensor_name = tensor.name;
    descriptor.ggml_type = tensor.ggml_type;
    descriptor.dimensions = {tensor.cols, tensor.rows};
    descriptor.repacked_total_bytes = tensor.repacked_total_bytes;
    result.tensors.push_back(std::move(descriptor));
  }
  return result;
}

Int8RepackCacheTensorLoadResult load_int8_rowwise_weight_reference_from_repack_cache(
    const cubulate::gguf::ModelInfo& info, const std::string& model_path,
    const std::string& requested_cache_path, bool cache_required,
    const std::string& tensor_name) {
  Int8RepackCacheTensorLoadResult result;
  const auto resolved_path = requested_cache_path.empty()
                                 ? resolve_existing_int8_repack_cache_auto_path(model_path)
                                 : resolve_int8_repack_cache_path_request(requested_cache_path,
                                                                          model_path);
  if (resolved_path.empty()) {
    if (cache_required) {
      throw std::runtime_error("int8-repack-cache was required but no cache path could be resolved");
    }
    return result;
  }

  if (!std::filesystem::exists(resolved_path)) {
    if (cache_required) {
      throw std::runtime_error("int8-repack-cache path does not exist: " + resolved_path.string());
    }
    return result;
  }

  auto cache = get_or_load_int8_repack_cache(resolved_path);
  const auto model_path_key = normalize_path_key(model_path);
  std::string incompatible_reason;
  bool compatibility_cached = false;
  {
    std::lock_guard<std::mutex> lock(cache->mutex);
    const auto found = cache->compatibility_by_model_path.find(model_path_key);
    if (found != cache->compatibility_by_model_path.end()) {
      incompatible_reason = found->second;
      compatibility_cached = true;
    }
  }
  if (!compatibility_cached) {
    const auto validated_reason =
        validate_int8_repack_cache_attach_compatibility(*cache, info, model_path);
    std::lock_guard<std::mutex> lock(cache->mutex);
    const auto [found, inserted] =
        cache->compatibility_by_model_path.emplace(model_path_key, validated_reason);
    incompatible_reason = inserted ? validated_reason : found->second;
  }
  if (!incompatible_reason.empty()) {
    if (cache_required) {
      throw std::runtime_error(incompatible_reason);
    }
    result.cache_path = resolved_path.string();
    result.incompatible_reason = incompatible_reason;
    return result;
  }

  auto reference = load_int8_repack_cache_tensor(*cache, tensor_name);
  if (reference == nullptr) {
    if (cache_required) {
      throw std::runtime_error("int8-repack-cache is missing required tensor: " + tensor_name);
    }
    result.cache_path = resolved_path.string();
    return result;
  }

  result.source = "nxi8_cache_cuda";
  result.cache_path = resolved_path.string();
  result.reference = std::move(reference);
  return result;
}

}  // namespace cubulate::runtime
