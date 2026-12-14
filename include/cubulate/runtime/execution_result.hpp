#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "cubulate/runtime/execution_dispatch.hpp"

namespace cubulate::runtime {

// An executor result is deliberately per sequence. A batch can be retried or
// canceled without publishing output for sequences that did not commit.
enum class ExecutionSequenceStatus : std::uint8_t {
  kCommitted = 0,
  kRetryable = 1,
  kCanceled = 2,
  kFailed = 3,
};

[[nodiscard]] const char* execution_sequence_status_name(
    ExecutionSequenceStatus status) noexcept;

struct ExecutionSequenceResult {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::string request_id;
  std::uint64_t sequence_id{};
  ExecutionSequenceStatus status{ExecutionSequenceStatus::kFailed};
  std::uint64_t read_token_count{};
  std::uint64_t write_token_count{};
  std::uint64_t committed_token_count{};
  // Optional until all backends publish token IDs. When present it must cover
  // every committed token in this sequence result.
  std::vector<std::int64_t> generated_token_ids;
  std::string diagnostic;

  void validate() const;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
};

// Immutable executor receipt for one ExecutionBatchDispatch. The receipt is
// validated against the dispatch before a scheduler may commit token progress.
struct ExecutionBatchResult {
  static constexpr std::uint32_t kCurrentSchemaVersion = 1;

  std::uint32_t schema_version{kCurrentSchemaVersion};
  std::uint64_t dispatch_id{};
  std::uint64_t dispatch_hash{};
  std::uint64_t lease_id{};
  std::vector<ExecutionSequenceResult> sequences;

  void validate(const ExecutionBatchDispatch& dispatch) const;
  [[nodiscard]] bool all_committed() const noexcept;
  [[nodiscard]] std::uint64_t hash() const noexcept;
  [[nodiscard]] std::string debug_json() const;
};

[[nodiscard]] std::string to_debug_json(const ExecutionSequenceResult& value);
[[nodiscard]] std::string to_debug_json(const ExecutionBatchResult& value);

}  // namespace cubulate::runtime
