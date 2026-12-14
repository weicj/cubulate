#pragma once

#include <cstdint>
#include <string>

namespace cubulate::runtime {

// Host-only prefill resource contract for one prompt window.  This is a
// planning value object: it owns no buffers and has no CUDA/GGUF/session
// dependency.  A backend may use it to admit a chunk before allocating or
// launching work.
struct PrefillWorkspacePlan {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::string backend{"host"};
  std::string route{"host_prefill"};

  std::uint64_t prompt_token_count{};
  std::uint64_t chunk_size{};
  std::uint64_t max_activation_tokens{};
  std::uint64_t workspace_bytes{};
  std::uint64_t kv_reservation_tokens{};
  std::uint64_t kv_reservation_bytes{};
  std::uint64_t token_start{};
  std::uint64_t prefix_length{};

  bool workspace_ready{};
  bool kv_reservation_ready{};
  bool graph_eligible{};
  bool fallback_used{};
  bool out_of_memory{};
  std::string fallback_reason;
  std::string fallback_route;
  std::string oom_reason;

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
  [[nodiscard]] std::string debug_string() const { return debug_json(); }
};

// Chunk metadata layered on one validated host prefill workspace contract.
// The base object describes the exact token window and resource reservation;
// these fields describe its position in the complete chunked prompt.
struct ChunkedPrefillPlan : PrefillWorkspacePlan {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t chunk_schema_version{kCurrentSchemaVersion};
  std::uint64_t chunk_index{};
  std::uint64_t chunk_count{};
  bool final_chunk{};

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
  [[nodiscard]] std::string debug_string() const { return debug_json(); }
};

[[nodiscard]] std::string to_debug_json(const PrefillWorkspacePlan& value);
[[nodiscard]] std::string to_debug_json(const ChunkedPrefillPlan& value);

}  // namespace cubulate::runtime
