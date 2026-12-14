#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "cubulate/model/model_ir.hpp"

namespace cubulate::model {

// A format-neutral input view.  Source adapters such as GGUF or ONNX can
// populate this without making the architecture layer depend on their reader.
struct SourceTensorView {
  std::string name;
  std::vector<std::uint64_t> dimensions;
  std::string data_type;
};

struct SourceMetadataView {
  std::string key;
  std::string value;
  // Arrays are kept typed where the source format exposes integer arrays.
  // This avoids making architecture adapters parse presentation strings.
  std::vector<std::int64_t> integer_values;
  std::vector<std::uint64_t> unsigned_integer_values;
};

struct SourceModelView {
  std::string format;
  std::string identifier;
  std::vector<SourceMetadataView> metadata;
  std::vector<SourceTensorView> tensors;
};

struct AdapterMatch {
  std::string family;
  std::string revision;
  std::uint32_t confidence = 0;
  std::vector<std::string> reasons;

  bool matched() const noexcept { return confidence > 0 && !family.empty(); }
};

class ArchitectureAdapter {
 public:
  virtual ~ArchitectureAdapter() = default;

  virtual AdapterMatch probe(const SourceModelView& source) const = 0;
  virtual ModelSpec build_model_spec(const SourceModelView& source) const = 0;
};

struct AdapterProbeResult {
  const ArchitectureAdapter* adapter = nullptr;
  AdapterMatch match;
  // A source that matches multiple adapters at the winning confidence is not
  // safe to lower implicitly.  Callers must resolve the ambiguity explicitly.
  bool ambiguous = false;
  std::vector<AdapterMatch> tied_matches;

  bool matched() const noexcept {
    return !ambiguous && adapter != nullptr && match.matched();
  }
};

class ArchitectureAdapterRegistry {
 public:
  // Constructs the adapters shipped by Cubulate. Callers may still build a
  // private registry when testing or embedding additional adapters.
  [[nodiscard]] static ArchitectureAdapterRegistry with_builtin_adapters();

  void register_adapter(std::shared_ptr<const ArchitectureAdapter> adapter);

  AdapterProbeResult probe(const SourceModelView& source) const;

  std::size_t size() const noexcept { return adapters_.size(); }

 private:
  std::vector<std::shared_ptr<const ArchitectureAdapter>> adapters_;
};

}  // namespace cubulate::model
