#include "cubulate/runtime/execution_artifact.hpp"

#include <limits>
#include <stdexcept>
#include <string>

namespace cubulate::runtime {
namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::invalid_argument("invalid execution artifact: " + message);
  }
}

void append_field(std::string& output, bool& first, const char* name,
                  const std::string& value) {
  if (!first) {
    output.push_back(',');
  }
  first = false;
  output.push_back('"');
  output += name;
  output += "\":";
  output += value;
}

void append_integer(std::string& output, bool& first, const char* name,
                    std::uint64_t value) {
  append_field(output, first, name, std::to_string(value));
}

void append_bool(std::string& output, bool& first, const char* name, bool value) {
  append_field(output, first, name, value ? "true" : "false");
}

}  // namespace

void ExecutionArtifact::validate() const {
  require(schema_version == kCurrentSchemaVersion,
          "unsupported execution artifact schema version");
  identity.validate();
  require(identity.bound(), "execution artifact identity must be bound");
  placement.validate();
  identity.validate_against(placement, identity.kernel_abi, identity.route);
  require(workspace_capacity_bytes >= placement.workspace_bytes,
          "artifact workspace capacity is smaller than placement requirement");
  require(staging_capacity_bytes >= placement.staging_bytes,
          "artifact staging capacity is smaller than placement requirement");
  if (graph_ready) {
    require(!identity.route.empty(), "graph-ready artifact has no execution route");
  }
}

void ExecutionArtifact::validate_dispatch(const ExecutionBatchDispatch& dispatch) const {
  validate();
  dispatch.validate();
  require(dispatch.plan_identity.bound(),
          "dispatch must carry a plan identity for artifact admission");
  require(dispatch.plan_identity.debug_json() == identity.debug_json(),
          "dispatch plan identity does not match the loaded execution artifact");
  require(dispatch.placement.hash() == placement.hash(),
          "dispatch placement does not match the loaded execution artifact");
  require(dispatch.placement.workspace_bytes <= workspace_capacity_bytes,
          "dispatch workspace requirement exceeds artifact capacity");
  require(dispatch.placement.staging_bytes <= staging_capacity_bytes,
          "dispatch staging requirement exceeds artifact capacity");
  if (dispatch.graph_required) {
    require(graph_ready, "dispatch requires a graph but the artifact is not graph-ready");
  }
}

std::uint64_t ExecutionArtifact::hash() const noexcept {
  try {
    return stable_hash64(debug_json());
  } catch (...) {
    return 0;
  }
}

std::string to_debug_json(const ExecutionArtifact& value) {
  std::string result{"{"};
  bool first = true;
  append_integer(result, first, "schema_version", value.schema_version);
  append_field(result, first, "identity", value.identity.debug_json());
  append_field(result, first, "placement", value.placement.debug_json());
  append_integer(result, first, "workspace_capacity_bytes", value.workspace_capacity_bytes);
  append_integer(result, first, "staging_capacity_bytes", value.staging_capacity_bytes);
  append_bool(result, first, "graph_ready", value.graph_ready);
  result.push_back('}');
  return result;
}

std::string ExecutionArtifact::debug_json() const { return to_debug_json(*this); }

}  // namespace cubulate::runtime
