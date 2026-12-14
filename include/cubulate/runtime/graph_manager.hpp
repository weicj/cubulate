#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "cubulate/compute/backend_runtime.hpp"
#include "cubulate/runtime/execution_plan.hpp"

namespace cubulate::runtime {

// Graph capture is deliberately a runtime concern.  A graph key describes an
// immutable execution shape, while this state machine records whether that
// shape has been warmed, captured, or explicitly downgraded to eager execution.
enum class GraphLifecycleState : std::uint8_t {
  kMissing = 0,
  kWarmup,
  kCapturing,
  kReady,
  kFallback,
  kInvalidated,
};

[[nodiscard]] std::string_view graph_lifecycle_state_name(GraphLifecycleState state) noexcept;

struct GraphPrepareResult {
  GraphLifecycleState state{GraphLifecycleState::kMissing};
  bool cache_hit{};
  bool should_capture{};
  bool should_fallback{};
  std::string reason;
};

struct GraphRecord {
  GraphKey key;
  GraphLifecycleState state{GraphLifecycleState::kMissing};
  std::uint64_t capture_attempts{};
  std::uint64_t launch_count{};
  std::string failure_reason;
  std::unique_ptr<compute::Graph> graph;

  [[nodiscard]] bool launchable() const noexcept {
    return state == GraphLifecycleState::kReady && graph != nullptr && graph->executable();
  }
};

class GraphManager final {
 public:
  explicit GraphManager(compute::Backend& backend) : backend_(&backend) {}

  // Creates a backend graph on the first request for a key.  The returned
  // warmup/capture decision is data only; the manager never calls CUDA APIs.
  [[nodiscard]] GraphPrepareResult prepare(const GraphKey& key);

  // The no-stream overloads preserve the state-only contract used by planners
  // and legacy executors.  The stream overloads below additionally bind the
  // lifecycle to the backend's native capture/launch implementation.
  void begin_capture(const GraphKey& key);
  void begin_capture(const GraphKey& key, compute::Stream& stream);
  void end_capture(const GraphKey& key, compute::Stream& stream);
  void mark_ready(const GraphKey& key);
  void mark_fallback(const GraphKey& key, std::string reason);
  void record_launch(const GraphKey& key);
  void launch(const GraphKey& key, compute::Stream& stream);
  void invalidate(const GraphKey& key);
  void invalidate_all() noexcept;

  [[nodiscard]] const GraphRecord* find(const GraphKey& key) const noexcept;
  [[nodiscard]] GraphRecord* find(const GraphKey& key) noexcept;
  [[nodiscard]] std::size_t size() const noexcept { return records_.size(); }
  [[nodiscard]] std::string debug_json() const;

 private:
  struct KeyHash {
    [[nodiscard]] std::size_t operator()(const GraphKey& key) const noexcept {
      return static_cast<std::size_t>(key.hash());
    }
  };

  using RecordMap = std::unordered_map<GraphKey, GraphRecord, KeyHash>;

  GraphRecord& require_record(const GraphKey& key);
  const GraphRecord& require_record(const GraphKey& key) const;

  compute::Backend* backend_{};
  RecordMap records_;
};

}  // namespace cubulate::runtime
