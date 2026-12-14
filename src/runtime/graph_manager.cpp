#include "cubulate/runtime/graph_manager.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace cubulate::runtime {
namespace {

const char* state_name(const GraphLifecycleState state) noexcept {
  switch (state) {
    case GraphLifecycleState::kMissing:
      return "missing";
    case GraphLifecycleState::kWarmup:
      return "warmup";
    case GraphLifecycleState::kCapturing:
      return "capturing";
    case GraphLifecycleState::kReady:
      return "ready";
    case GraphLifecycleState::kFallback:
      return "fallback";
    case GraphLifecycleState::kInvalidated:
      return "invalidated";
  }
  return "unknown";
}

std::string quote(std::string_view value) {
  std::string result;
  result.reserve(value.size() + 2);
  result.push_back('"');
  for (const unsigned char character : value) {
    if (character == '"' || character == '\\') {
      result.push_back('\\');
    }
    result.push_back(static_cast<char>(character));
  }
  result.push_back('"');
  return result;
}

void require_enabled(const GraphKey& key) {
  key.validate();
  if (!key.enabled) {
    throw std::invalid_argument("graph manager requires an enabled GraphKey");
  }
}

}  // namespace

std::string_view graph_lifecycle_state_name(const GraphLifecycleState state) noexcept {
  return state_name(state);
}

GraphPrepareResult GraphManager::prepare(const GraphKey& key) {
  require_enabled(key);
  if (auto* existing = find(key); existing != nullptr) {
    GraphPrepareResult result;
    result.state = existing->state;
    result.cache_hit = true;
    result.should_capture = existing->state == GraphLifecycleState::kWarmup;
    result.should_fallback = existing->state == GraphLifecycleState::kFallback ||
                             existing->state == GraphLifecycleState::kInvalidated;
    result.reason = existing->failure_reason;
    return result;
  }

  if (backend_ == nullptr) {
    throw std::logic_error("graph manager has no backend");
  }

  GraphRecord record;
  record.key = key;
  record.state = GraphLifecycleState::kWarmup;
  record.graph = backend_->create_graph(std::to_string(key.hash()));
  if (record.graph == nullptr) {
    record.state = GraphLifecycleState::kFallback;
    record.failure_reason = "backend returned no graph object";
  }
  const auto [inserted, ok] = records_.emplace(key, std::move(record));
  if (!ok) {
    throw std::logic_error("graph manager failed to insert a new graph record");
  }

  GraphPrepareResult result;
  result.state = inserted->second.state;
  result.should_capture = inserted->second.state == GraphLifecycleState::kWarmup;
  result.should_fallback = inserted->second.state == GraphLifecycleState::kFallback;
  result.reason = inserted->second.failure_reason;
  return result;
}

void GraphManager::begin_capture(const GraphKey& key) {
  require_enabled(key);
  auto& record = require_record(key);
  if (record.state != GraphLifecycleState::kWarmup) {
    throw std::logic_error("graph manager capture can only begin from warmup");
  }
  if (record.graph == nullptr) {
    mark_fallback(key, "capture requested without a backend graph");
    return;
  }
  record.state = GraphLifecycleState::kCapturing;
  ++record.capture_attempts;
}

void GraphManager::begin_capture(const GraphKey& key, compute::Stream& stream) {
  begin_capture(key);
  auto& record = require_record(key);
  try {
    if (backend_ == nullptr || record.graph == nullptr) {
      throw std::logic_error("graph manager has no backend graph to capture");
    }
    backend_->begin_graph_capture(*record.graph, stream);
  } catch (const std::exception& error) {
    record.state = GraphLifecycleState::kFallback;
    record.failure_reason = error.what();
    throw;
  }
}

void GraphManager::end_capture(const GraphKey& key, compute::Stream& stream) {
  require_enabled(key);
  auto& record = require_record(key);
  if (record.state != GraphLifecycleState::kCapturing) {
    throw std::logic_error("graph manager end capture requires capturing state");
  }
  try {
    if (backend_ == nullptr || record.graph == nullptr) {
      throw std::logic_error("graph manager has no backend graph to finalize");
    }
    backend_->end_graph_capture(*record.graph, stream);
    mark_ready(key);
  } catch (const std::exception& error) {
    record.state = GraphLifecycleState::kFallback;
    record.failure_reason = error.what();
    throw;
  }
}

void GraphManager::mark_ready(const GraphKey& key) {
  require_enabled(key);
  auto& record = require_record(key);
  if (record.state != GraphLifecycleState::kCapturing) {
    throw std::logic_error("graph manager ready transition requires capturing state");
  }
  if (record.graph == nullptr || !record.graph->executable()) {
    mark_fallback(key, "backend graph is not executable");
    return;
  }
  record.state = GraphLifecycleState::kReady;
  record.failure_reason.clear();
}

void GraphManager::mark_fallback(const GraphKey& key, std::string reason) {
  require_enabled(key);
  auto& record = require_record(key);
  record.state = GraphLifecycleState::kFallback;
  record.failure_reason = std::move(reason);
}

void GraphManager::record_launch(const GraphKey& key) {
  require_enabled(key);
  auto& record = require_record(key);
  if (!record.launchable()) {
    throw std::logic_error("graph manager launch requested for a non-ready graph");
  }
  ++record.launch_count;
}

void GraphManager::launch(const GraphKey& key, compute::Stream& stream) {
  require_enabled(key);
  auto& record = require_record(key);
  if (!record.launchable()) {
    throw std::logic_error("graph manager launch requested for a non-ready graph");
  }
  try {
    if (backend_ == nullptr || record.graph == nullptr) {
      throw std::logic_error("graph manager has no backend graph to launch");
    }
    backend_->launch_graph(*record.graph, stream);
    ++record.launch_count;
  } catch (const std::exception& error) {
    record.state = GraphLifecycleState::kFallback;
    record.failure_reason = error.what();
    throw;
  }
}

void GraphManager::invalidate(const GraphKey& key) {
  require_enabled(key);
  auto& record = require_record(key);
  record.state = GraphLifecycleState::kInvalidated;
  record.graph.reset();
  record.failure_reason = "graph invalidated by execution-plan or device change";
}

void GraphManager::invalidate_all() noexcept {
  for (auto& entry : records_) {
    entry.second.state = GraphLifecycleState::kInvalidated;
    entry.second.graph.reset();
    entry.second.failure_reason = "all graphs invalidated";
  }
}

const GraphRecord* GraphManager::find(const GraphKey& key) const noexcept {
  const auto found = records_.find(key);
  return found == records_.end() ? nullptr : &found->second;
}

GraphRecord* GraphManager::find(const GraphKey& key) noexcept {
  const auto found = records_.find(key);
  return found == records_.end() ? nullptr : &found->second;
}

std::string GraphManager::debug_json() const {
  std::vector<const GraphRecord*> records;
  records.reserve(records_.size());
  for (const auto& entry : records_) {
    records.push_back(&entry.second);
  }
  std::sort(records.begin(), records.end(), [](const auto* left, const auto* right) {
    return left->key.hash() < right->key.hash();
  });

  std::string result{"{\"schema_version\":1,\"graphs\":["};
  for (std::size_t index = 0; index < records.size(); ++index) {
    if (index != 0) {
      result.push_back(',');
    }
    const auto& record = *records[index];
    result += "{\"key_hash\":" + std::to_string(record.key.hash());
    result += ",\"state\":" + quote(state_name(record.state));
    result += ",\"capture_attempts\":" + std::to_string(record.capture_attempts);
    result += ",\"launch_count\":" + std::to_string(record.launch_count);
    result += ",\"failure_reason\":" + quote(record.failure_reason) + '}';
  }
  result += "]}";
  return result;
}

GraphRecord& GraphManager::require_record(const GraphKey& key) {
  if (auto* record = find(key); record != nullptr) {
    return *record;
  }
  throw std::out_of_range("graph manager does not contain the requested GraphKey");
}

const GraphRecord& GraphManager::require_record(const GraphKey& key) const {
  if (const auto* record = find(key); record != nullptr) {
    return *record;
  }
  throw std::out_of_range("graph manager does not contain the requested GraphKey");
}

}  // namespace cubulate::runtime
