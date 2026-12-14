#include "cubulate/runtime/cuda_w6_precision_policy.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace cubulate::runtime {
namespace {

constexpr std::string_view kManifestHeader = "nexallm-cuda-w6-policy";
constexpr std::string_view kManifestVersion = "1";

std::string trim(std::string value) {
  const auto first = std::find_if_not(value.begin(), value.end(), [](unsigned char ch) {
    return std::isspace(ch) != 0;
  });
  const auto last = std::find_if_not(value.rbegin(), value.rend(), [](unsigned char ch) {
    return std::isspace(ch) != 0;
  }).base();
  if (first >= last) {
    return {};
  }
  return {first, last};
}

bool is_policy_name(std::string_view value) {
  if (value.empty() || value.size() > 64) {
    return false;
  }
  return std::all_of(value.begin(), value.end(), [](unsigned char ch) {
    return std::isalnum(ch) != 0 || ch == '-' || ch == '_' || ch == '.';
  });
}

std::uint8_t parse_weight_bits(const std::string& value, const std::string& context) {
  if (value == "4") {
    return 4;
  }
  if (value == "8") {
    return 8;
  }
  throw std::runtime_error(context + " must be 4 or 8");
}

bool ends_with(std::string_view value, std::string_view suffix) {
  return value.size() >= suffix.size() && value.substr(value.size() - suffix.size()) == suffix;
}

}  // namespace

CudaW6PrecisionPolicy default_cuda_w6_precision_policy() {
  return CudaW6PrecisionPolicy{};
}

void validate_cuda_w6_precision_policy(const CudaW6PrecisionPolicy& policy,
                                       const std::string& context) {
  if (!is_policy_name(policy.name)) {
    throw std::runtime_error(context + " has an invalid policy name");
  }
  if (policy.source != "builtin" && policy.source != "manifest") {
    throw std::runtime_error(context + " has an invalid policy source");
  }
  if (policy.source == "builtin" && !policy.manifest_path.empty()) {
    throw std::runtime_error(context + " builtin policy cannot have a manifest path");
  }
  if (policy.source == "manifest" && policy.manifest_path.empty()) {
    throw std::runtime_error(context + " manifest policy requires a manifest path");
  }
  if (policy.ffn_gate_up_weight_bits != 4 && policy.ffn_gate_up_weight_bits != 8) {
    throw std::runtime_error(context + " ffn_gate_up_weight_bits must be 4 or 8");
  }
  if (policy.ffn_down_weight_bits != 4 && policy.ffn_down_weight_bits != 8) {
    throw std::runtime_error(context + " ffn_down_weight_bits must be 4 or 8");
  }
}

CudaW6PrecisionPolicy load_cuda_w6_precision_policy(const std::filesystem::path& manifest_path) {
  if (manifest_path.empty()) {
    throw std::runtime_error("CUDA W6 precision policy manifest path cannot be empty");
  }
  std::ifstream input(manifest_path);
  if (!input) {
    throw std::runtime_error("failed to open CUDA W6 precision policy manifest: " +
                             manifest_path.string());
  }

  CudaW6PrecisionPolicy policy;
  policy.source = "manifest";
  policy.manifest_path = std::filesystem::absolute(manifest_path).lexically_normal().string();
  bool header_seen = false;
  bool name_seen = false;
  bool gate_up_seen = false;
  bool down_seen = false;
  std::string line;
  std::size_t line_number = 0;
  while (std::getline(input, line)) {
    ++line_number;
    const auto comment = line.find('#');
    if (comment != std::string::npos) {
      line.erase(comment);
    }
    line = trim(std::move(line));
    if (line.empty()) {
      continue;
    }

    std::istringstream fields(line);
    std::string key;
    std::string value;
    std::string extra;
    fields >> key >> value >> extra;
    const auto location = "CUDA W6 precision policy manifest line " +
                          std::to_string(line_number);
    if (key.empty() || value.empty() || !extra.empty()) {
      throw std::runtime_error(location + " must contain exactly two fields");
    }
    if (!header_seen) {
      if (key != kManifestHeader || value != kManifestVersion) {
        throw std::runtime_error(location + " must be 'nexallm-cuda-w6-policy 1'");
      }
      header_seen = true;
      continue;
    }
    if (key == "name") {
      if (name_seen) {
        throw std::runtime_error(location + " repeats name");
      }
      if (!is_policy_name(value)) {
        throw std::runtime_error(location + " has an invalid name");
      }
      policy.name = value;
      name_seen = true;
      continue;
    }
    if (key == "ffn_gate_up_bits") {
      if (gate_up_seen) {
        throw std::runtime_error(location + " repeats ffn_gate_up_bits");
      }
      policy.ffn_gate_up_weight_bits = parse_weight_bits(value, location + " ffn_gate_up_bits");
      gate_up_seen = true;
      continue;
    }
    if (key == "ffn_down_bits") {
      if (down_seen) {
        throw std::runtime_error(location + " repeats ffn_down_bits");
      }
      policy.ffn_down_weight_bits = parse_weight_bits(value, location + " ffn_down_bits");
      down_seen = true;
      continue;
    }
    throw std::runtime_error(location + " has an unknown field: " + key);
  }

  if (!header_seen || !name_seen || !gate_up_seen || !down_seen) {
    throw std::runtime_error(
        "CUDA W6 precision policy manifest requires header, name, ffn_gate_up_bits, and ffn_down_bits");
  }
  validate_cuda_w6_precision_policy(policy, "CUDA W6 precision policy manifest");
  return policy;
}

bool cuda_w6_precision_policy_is_builtin(const CudaW6PrecisionPolicy& policy) noexcept {
  return policy.source == "builtin";
}

const char* cuda_w6_precision_policy_profile_name(const CudaW6PrecisionPolicy& policy) noexcept {
  return cuda_w6_precision_policy_is_builtin(policy) ? "balanced-w6" : "manifest-w6";
}

std::string cuda_w6_precision_policy_cache_key(const CudaW6PrecisionPolicy& policy) {
  validate_cuda_w6_precision_policy(policy, "CUDA W6 precision policy cache key");
  return policy.source + ":" + policy.name + ":" +
         std::to_string(static_cast<unsigned int>(policy.ffn_gate_up_weight_bits)) + ":" +
         std::to_string(static_cast<unsigned int>(policy.ffn_down_weight_bits)) + ":" +
         policy.manifest_path;
}

std::uint8_t resolve_cuda_w6_precision_policy_weight_bits(const CudaW6PrecisionPolicy& policy,
                                                           const std::string& tensor_name) {
  validate_cuda_w6_precision_policy(policy, "CUDA W6 precision policy resolution");
  if (ends_with(tensor_name, ".ffn_gate.weight") ||
      ends_with(tensor_name, ".ffn_up.weight") || tensor_name == "ffn_gate.weight" ||
      tensor_name == "ffn_up.weight") {
    return policy.ffn_gate_up_weight_bits;
  }
  if (ends_with(tensor_name, ".ffn_down.weight") || tensor_name == "ffn_down.weight") {
    return policy.ffn_down_weight_bits;
  }
  return 8;
}

}  // namespace cubulate::runtime
