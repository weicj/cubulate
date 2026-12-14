#include "cubulate/compute/kernel_registry.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace cubulate::compute {
namespace {

constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

class StableHasher final {
 public:
  void add_byte(std::uint8_t value) noexcept {
    value_ ^= value;
    value_ *= kFnvPrime;
  }
  void add_bool(bool value) noexcept { add_byte(value ? 1U : 0U); }
  void add_u32(std::uint32_t value) noexcept {
    for (int shift = 0; shift < 32; shift += 8) {
      add_byte(static_cast<std::uint8_t>((value >> shift) & 0xffU));
    }
  }
  void add_u64(std::uint64_t value) noexcept {
    for (int shift = 0; shift < 64; shift += 8) {
      add_byte(static_cast<std::uint8_t>((value >> shift) & 0xffU));
    }
  }
  void add_string(std::string_view value) noexcept {
    add_u64(static_cast<std::uint64_t>(value.size()));
    for (const auto character : value) {
      add_byte(static_cast<std::uint8_t>(character));
    }
  }
  [[nodiscard]] std::uint64_t finish() const noexcept { return value_; }

 private:
  std::uint64_t value_{kFnvOffset};
};

void append_report(ValidationReport& destination, const char* prefix,
                   const ValidationReport& source) {
  for (const auto& error : source.errors) {
    destination.errors.emplace_back(std::string(prefix) + error);
  }
  for (const auto& warning : source.warnings) {
    destination.warnings.emplace_back(std::string(prefix) + warning);
  }
}

void add_predicate_to_hash(StableHasher& hasher,
                           const KernelCapabilityPredicate& predicate) noexcept {
  hasher.add_byte(static_cast<std::uint8_t>(predicate.backend));
  hasher.add_string(predicate.architecture);
  hasher.add_u64(predicate.min_global_memory_bytes);
  hasher.add_u32(predicate.min_compute_units);
  hasher.add_u32(predicate.min_subgroup_size);
  hasher.add_u32(predicate.max_subgroup_size);
  hasher.add_bool(predicate.require_fp16);
  hasher.add_bool(predicate.require_bf16);
  hasher.add_bool(predicate.require_tf32);
  hasher.add_bool(predicate.require_int8_dot);
  hasher.add_bool(predicate.require_int4_dot);
  hasher.add_bool(predicate.require_tensor_cores);
  hasher.add_bool(predicate.require_matrix_cores);
  hasher.add_bool(predicate.require_async_alloc);
  hasher.add_bool(predicate.require_graph_capture);
  hasher.add_bool(predicate.require_concurrent_kernels);
  hasher.add_bool(predicate.require_unified_addressing);
  hasher.add_bool(predicate.require_managed_memory);
  hasher.add_bool(predicate.require_peer_access);
}

void add_contract_to_hash(StableHasher& hasher, const OpContract& contract) noexcept {
  hasher.add_string(contract.name);
  hasher.add_string(contract.operation);
  add_predicate_to_hash(hasher, contract.capability);
  hasher.add_byte(static_cast<std::uint8_t>(contract.determinism));
  hasher.add_u64(std::bit_cast<std::uint64_t>(contract.estimated_cost));
  hasher.add_u32(contract.priority);
  hasher.add_string(contract.abi);
}

std::string bool_string(bool value) { return value ? "true" : "false"; }

std::string capability_mismatch_reason(const KernelCapabilityPredicate& predicate,
                                       const PhysicalDevice& device) {
  if (!device.id.valid()) {
    return "device id has an unknown backend";
  }
  if (predicate.backend != BackendKind::unknown && predicate.backend != device.id.backend) {
    return "backend mismatch (requires " + std::string(backend_kind_name(predicate.backend)) +
           ")";
  }
  if (!predicate.architecture.empty() && predicate.architecture != device.id.architecture) {
    return "architecture mismatch (requires " + predicate.architecture + ")";
  }
  const auto& capabilities = device.capabilities;
  if (predicate.min_global_memory_bytes != 0 &&
      capabilities.global_memory_bytes < predicate.min_global_memory_bytes) {
    return "global memory limit is too small";
  }
  if (predicate.min_compute_units != 0 && device.compute_units < predicate.min_compute_units) {
    return "compute unit count is too small";
  }
  if (predicate.min_subgroup_size != 0 &&
      capabilities.subgroup_size < predicate.min_subgroup_size) {
    return "subgroup size is too small";
  }
  if (predicate.max_subgroup_size != 0 && capabilities.subgroup_size > predicate.max_subgroup_size) {
    return "subgroup size is too large";
  }
  if (predicate.require_fp16 && !capabilities.fp16) {
    return "FP16 is unavailable";
  }
  if (predicate.require_bf16 && !capabilities.bf16) {
    return "BF16 is unavailable";
  }
  if (predicate.require_tf32 && !capabilities.tf32) {
    return "TF32 is unavailable";
  }
  if (predicate.require_int8_dot && !capabilities.int8_dot) {
    return "INT8 dot product is unavailable";
  }
  if (predicate.require_int4_dot && !capabilities.int4_dot) {
    return "INT4 dot product is unavailable";
  }
  if (predicate.require_tensor_cores && !capabilities.tensor_cores) {
    return "tensor cores are unavailable";
  }
  if (predicate.require_matrix_cores && !capabilities.matrix_cores) {
    return "matrix cores are unavailable";
  }
  if (predicate.require_async_alloc && !capabilities.async_alloc) {
    return "asynchronous allocation is unavailable";
  }
  if (predicate.require_graph_capture && !capabilities.graph_capture) {
    return "graph capture is unavailable";
  }
  if (predicate.require_concurrent_kernels && !capabilities.concurrent_kernels) {
    return "concurrent kernels are unavailable";
  }
  if (predicate.require_unified_addressing && !capabilities.unified_addressing) {
    return "unified addressing is unavailable";
  }
  if (predicate.require_managed_memory && !capabilities.managed_memory) {
    return "managed memory is unavailable";
  }
  if (predicate.require_peer_access && !capabilities.peer_access) {
    return "peer access is unavailable";
  }
  return {};
}

bool contract_less(const OpContract& left, const OpContract& right) noexcept {
  return std::tie(left.operation, left.name, left.priority, left.estimated_cost, left.abi) <
         std::tie(right.operation, right.name, right.priority, right.estimated_cost, right.abi);
}

}  // namespace

std::string_view kernel_determinism_name(KernelDeterminism value) noexcept {
  switch (value) {
    case KernelDeterminism::deterministic:
      return "deterministic";
    case KernelDeterminism::nondeterministic:
      return "nondeterministic";
  }
  return "unknown";
}

ValidationReport KernelCapabilityPredicate::validate() const {
  ValidationReport report;
  if (min_subgroup_size != 0 && max_subgroup_size != 0 &&
      min_subgroup_size > max_subgroup_size) {
    report.errors.emplace_back("min_subgroup_size exceeds max_subgroup_size");
  }
  if (backend == BackendKind::unknown) {
    report.warnings.emplace_back("backend predicate is a wildcard");
  }
  if (architecture.empty()) {
    report.warnings.emplace_back("architecture predicate is a wildcard");
  }
  return report;
}

bool KernelCapabilityPredicate::matches(const PhysicalDevice& device) const noexcept {
  return capability_mismatch_reason(*this, device).empty();
}

std::uint64_t KernelCapabilityPredicate::stable_hash() const noexcept {
  StableHasher hasher;
  add_predicate_to_hash(hasher, *this);
  return hasher.finish();
}

std::string KernelCapabilityPredicate::debug_dump() const {
  std::ostringstream output;
  output << "backend=" << backend_kind_name(backend) << " architecture=" << architecture << '\n'
         << "min_global_memory_bytes=" << min_global_memory_bytes
         << " min_compute_units=" << min_compute_units
         << " min_subgroup_size=" << min_subgroup_size
         << " max_subgroup_size=" << max_subgroup_size << '\n'
         << "require_fp16=" << bool_string(require_fp16)
         << " require_bf16=" << bool_string(require_bf16)
         << " require_tf32=" << bool_string(require_tf32)
         << " require_int8_dot=" << bool_string(require_int8_dot)
         << " require_int4_dot=" << bool_string(require_int4_dot) << '\n'
         << "require_tensor_cores=" << bool_string(require_tensor_cores)
         << " require_matrix_cores=" << bool_string(require_matrix_cores)
         << " require_async_alloc=" << bool_string(require_async_alloc)
         << " require_graph_capture=" << bool_string(require_graph_capture) << '\n'
         << "require_concurrent_kernels=" << bool_string(require_concurrent_kernels)
         << " require_unified_addressing=" << bool_string(require_unified_addressing)
         << " require_managed_memory=" << bool_string(require_managed_memory)
         << " require_peer_access=" << bool_string(require_peer_access) << '\n'
         << "stable_hash=" << stable_hash() << '\n'
         << "validation:\n";
  const auto report = validate();
  if (report.errors.empty() && report.warnings.empty()) {
    output << "ok\n";
  } else {
    output << report.debug_string();
  }
  return output.str();
}

ValidationReport OpContract::validate() const {
  ValidationReport report = capability.validate();
  if (name.empty()) {
    report.errors.emplace_back("kernel name must not be empty");
  }
  if (operation.empty()) {
    report.errors.emplace_back("kernel operation must not be empty");
  }
  if (!std::isfinite(estimated_cost) || estimated_cost < 0.0) {
    report.errors.emplace_back("estimated_cost must be finite and non-negative");
  }
  if (abi.empty()) {
    report.errors.emplace_back("kernel ABI must not be empty");
  }
  return report;
}

bool OpContract::matches(const PhysicalDevice& device, bool require_deterministic,
                         std::string_view required_abi) const noexcept {
  return (!require_deterministic || determinism == KernelDeterminism::deterministic) &&
         (required_abi.empty() || abi == required_abi) && capability.matches(device);
}

std::uint64_t OpContract::stable_hash() const noexcept {
  StableHasher hasher;
  add_contract_to_hash(hasher, *this);
  return hasher.finish();
}

std::string OpContract::debug_dump() const {
  std::ostringstream output;
  output << "name=" << name << " operation=" << operation
         << " determinism=" << kernel_determinism_name(determinism)
         << " estimated_cost=" << estimated_cost << " priority=" << priority << " abi=" << abi
         << " stable_hash=" << stable_hash() << '\n'
         << "capability:\n"
         << capability.debug_dump()
         << "validation:\n";
  const auto report = validate();
  if (report.errors.empty() && report.warnings.empty()) {
    output << "ok\n";
  } else {
    output << report.debug_string();
  }
  return output.str();
}

ValidationReport KernelSelectionOptions::validate() const {
  ValidationReport report;
  if (required_abi.empty()) {
    report.warnings.emplace_back("required ABI is a wildcard");
  }
  return report;
}

std::string KernelCandidateDiagnostic::debug_dump() const {
  std::ostringstream output;
  output << "name=" << name << " eligible=" << bool_string(eligible)
         << " estimated_cost=" << estimated_cost << " priority=" << priority;
  if (!reason.empty()) {
    output << " reason=" << reason;
  }
  output << '\n';
  return output.str();
}

std::string KernelSelectionResult::debug_dump() const {
  std::ostringstream output;
  output << "selected=" << (selected.has_value() ? selected->name : "none") << '\n';
  for (const auto& candidate : candidates) {
    output << candidate.debug_dump();
  }
  return output.str();
}

void KernelRegistry::register_kernel(OpContract contract) {
  const auto report = contract.validate();
  if (!report.ok()) {
    throw std::invalid_argument("cannot register invalid kernel contract: " +
                                report.debug_string());
  }
  if (std::any_of(contracts_.begin(), contracts_.end(),
                  [&](const OpContract& current) { return current.name == contract.name; })) {
    throw std::invalid_argument("kernel contract is already registered: " + contract.name);
  }
  contracts_.push_back(std::move(contract));
}

void KernelRegistry::clear() noexcept { contracts_.clear(); }

ValidationReport KernelRegistry::validate() const {
  ValidationReport report;
  for (std::size_t index = 0; index < contracts_.size(); ++index) {
    append_report(report, ("kernel[" + std::to_string(index) + "]: ").c_str(),
                  contracts_[index].validate());
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (contracts_[previous].name == contracts_[index].name) {
        report.errors.push_back("kernel[" + std::to_string(index) + "]: duplicate kernel name");
      }
    }
  }
  if (contracts_.empty()) {
    report.warnings.emplace_back("kernel registry is empty");
  }
  return report;
}

KernelSelectionResult KernelRegistry::select(std::string_view operation_name,
                                             const PhysicalDevice& device,
                                             const KernelSelectionOptions& options) const {
  if (operation_name.empty()) {
    throw std::invalid_argument("kernel selection operation name must not be empty");
  }
  const auto options_report = options.validate();
  if (!options_report.ok()) {
    throw std::invalid_argument("invalid kernel selection options: " +
                                options_report.debug_string());
  }
  const auto registry_report = validate();
  if (!registry_report.ok()) {
    throw std::invalid_argument("cannot select from invalid kernel registry: " +
                                registry_report.debug_string());
  }
  const auto device_report = device.validate();
  if (!device_report.ok()) {
    throw std::invalid_argument("cannot select for invalid device: " +
                                device_report.debug_string());
  }

  KernelSelectionResult result;
  for (const auto& contract : contracts_) {
    if (contract.operation != operation_name) {
      continue;
    }
    KernelCandidateDiagnostic diagnostic;
    diagnostic.name = contract.name;
    diagnostic.estimated_cost = contract.estimated_cost;
    diagnostic.priority = contract.priority;
    if (options.require_deterministic &&
        contract.determinism != KernelDeterminism::deterministic) {
      diagnostic.reason = "kernel is nondeterministic";
    } else if (!options.required_abi.empty() && contract.abi != options.required_abi) {
      diagnostic.reason = "ABI mismatch (requires " + options.required_abi + ")";
    } else {
      diagnostic.reason = capability_mismatch_reason(contract.capability, device);
    }
    diagnostic.eligible = diagnostic.reason.empty();
    result.candidates.push_back(std::move(diagnostic));
  }

  std::vector<const OpContract*> eligible;
  for (const auto& contract : contracts_) {
    if (contract.operation == operation_name &&
        contract.matches(device, options.require_deterministic, options.required_abi)) {
      eligible.push_back(&contract);
    }
  }
  if (!eligible.empty()) {
    std::sort(eligible.begin(), eligible.end(), [](const OpContract* left, const OpContract* right) {
      if (left->priority != right->priority) {
        return left->priority > right->priority;
      }
      if (left->estimated_cost != right->estimated_cost) {
        return left->estimated_cost < right->estimated_cost;
      }
      return std::tie(left->abi, left->name) < std::tie(right->abi, right->name);
    });
    result.selected = *eligible.front();
    for (auto& candidate : result.candidates) {
      if (candidate.name == result.selected->name) {
        candidate.eligible = true;
        candidate.reason = "selected";
      }
    }
  }
  return result;
}

std::uint64_t KernelRegistry::stable_hash() const noexcept {
  std::vector<const OpContract*> sorted;
  sorted.reserve(contracts_.size());
  for (const auto& contract : contracts_) {
    sorted.push_back(&contract);
  }
  std::sort(sorted.begin(), sorted.end(), [](const OpContract* left, const OpContract* right) {
    return contract_less(*left, *right);
  });
  StableHasher hasher;
  hasher.add_u64(static_cast<std::uint64_t>(sorted.size()));
  for (const auto* contract : sorted) {
    add_contract_to_hash(hasher, *contract);
  }
  return hasher.finish();
}

std::string KernelRegistry::debug_dump() const {
  std::vector<const OpContract*> sorted;
  sorted.reserve(contracts_.size());
  for (const auto& contract : contracts_) {
    sorted.push_back(&contract);
  }
  std::sort(sorted.begin(), sorted.end(), [](const OpContract* left, const OpContract* right) {
    return contract_less(*left, *right);
  });
  std::ostringstream output;
  output << "kernels=" << sorted.size() << " stable_hash=" << stable_hash() << '\n';
  for (const auto* contract : sorted) {
    output << contract->debug_dump();
  }
  output << "validation:\n";
  const auto report = validate();
  if (report.errors.empty() && report.warnings.empty()) {
    output << "ok\n";
  } else {
    output << report.debug_string();
  }
  return output.str();
}

}  // namespace cubulate::compute
