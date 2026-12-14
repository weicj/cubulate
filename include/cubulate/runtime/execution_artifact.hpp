#pragma once

#include <cstdint>
#include <string>

#include "cubulate/runtime/execution_dispatch.hpp"

namespace cubulate::runtime {

// Immutable description of the native artifact selected for one execution
// route. The payload, graph handles and allocator state stay in the backend;
// this value is the auditable admission contract shared by scheduler and
// launcher.
struct ExecutionArtifact {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  ExecutionPlanIdentity identity;
  ExecutionPlacement placement;
  std::uint64_t workspace_capacity_bytes{};
  std::uint64_t staging_capacity_bytes{};
  bool graph_ready{};

  void validate() const;
  void validate_dispatch(const ExecutionBatchDispatch& dispatch) const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
  [[nodiscard]] std::string debug_string() const { return debug_json(); }
};

[[nodiscard]] std::string to_debug_json(const ExecutionArtifact& value);

}  // namespace cubulate::runtime
