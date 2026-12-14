#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "cubulate/gguf/types.hpp"
#include "cubulate/runtime/int8_execution.hpp"

namespace cubulate::runtime {

struct Int8RowwiseWeightReference {
  std::string tensor_name;
  std::uint32_t ggml_type{};
  std::vector<std::uint64_t> dimensions;
  std::uint64_t rows{};
  std::uint64_t cols{};
  std::uint64_t element_count{};
  std::uint64_t required_encoded_bytes{};
  Int8WeightMatrix packed;
};

struct Int8RepackCacheSelectionMetadata {
  std::string selection_kind;
  std::uint64_t layer_start{};
  std::uint64_t layer_count{};
  std::uint64_t layer_end_exclusive{};
};

struct Int8RepackCacheTensorLoadResult {
  std::string source{"gguf_repacked_cuda"};
  std::string cache_path;
  std::string incompatible_reason;
  std::shared_ptr<const Int8RowwiseWeightReference> reference;
};

// Index-only metadata for a persisted execution tensor.  This deliberately
// excludes payload data so callers can plan cache-backed residency without
// materializing every W8 matrix on the host.
struct Int8RepackCacheTensorDescriptor {
  std::string tensor_name;
  std::uint32_t ggml_type{};
  std::vector<std::uint64_t> dimensions;
  std::uint64_t repacked_total_bytes{};
};

struct Int8RepackCacheCatalog {
  bool attached{};
  std::string cache_path;
  std::string incompatible_reason;
  std::vector<Int8RepackCacheTensorDescriptor> tensors;
};

std::string build_int8_repack_cache_model_contract_fingerprint(const cubulate::gguf::ModelInfo& info);

std::filesystem::path resolve_int8_repack_cache_path_request(
    const std::string& requested_path, const std::filesystem::path& model_path);

std::filesystem::path resolve_existing_int8_repack_cache_auto_path(
    const std::filesystem::path& model_path);

// Reads and validates only the persisted cache index.  A non-required missing
// or incompatible cache is reported as an unattached catalog; required cache
// requests retain the existing fail-fast behavior.
Int8RepackCacheCatalog inspect_int8_repack_cache_catalog(
    const cubulate::gguf::ModelInfo& info, const std::string& model_path,
    const std::string& requested_cache_path, bool cache_required);

Int8RepackCacheTensorLoadResult load_int8_rowwise_weight_reference_from_repack_cache(
    const cubulate::gguf::ModelInfo& info, const std::string& model_path,
    const std::string& requested_cache_path, bool cache_required,
    const std::string& tensor_name);

}  // namespace cubulate::runtime
