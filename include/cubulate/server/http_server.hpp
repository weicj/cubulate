#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cubulate::runtime {
struct PreparedCudaSession;
}  // namespace cubulate::runtime

namespace cubulate::server {

struct RuntimeLoadState {
  bool requested{false};
  bool loaded{false};
  std::string backend;
  int device_index{-1};
  std::uint64_t gpu_budget_bytes{};
  std::uint64_t staging_bytes{};
  bool pinned_host{false};
  bool device_synchronize_after_copy{false};
  std::uint64_t planned_gpu_bytes{};
  std::uint64_t planned_cpu_bytes{};
  std::uint64_t uploaded_bytes_total{};
  std::uint64_t considered_tensor_count{};
  std::uint64_t resident_tensor_count{};
  std::uint64_t skipped_tensor_count{};
  std::uint64_t chunk_count{};
  double read_ms_total{};
  double h2d_ms_total{};
  double h2d_gib_per_sec{};
  double load_wall_ms{};
};

struct RuntimeKvCacheState {
  bool requested{false};
  bool allocated{false};
  std::string backend;
  int device_index{-1};
  std::uint64_t layer_count{};
  std::uint64_t context_length{};
  std::uint64_t model_context_length{};
  std::uint64_t embedding_length{};
  std::uint64_t head_count{};
  std::uint64_t head_dim{};
  std::uint64_t bytes_per_element{};
  std::uint64_t kv_head_count_total{};
  std::uint64_t key_bytes_total{};
  std::uint64_t value_bytes_total{};
  std::uint64_t kv_bytes_total{};
  double allocation_wall_ms{};
};

struct RuntimeSessionState {
  bool requested{false};
  bool prepared{false};
  std::string backend;
  int device_index{-1};
  std::uint64_t prompt_bytes{};
  std::uint64_t token_count{};
  std::uint64_t resident_tensor_count{};
  std::uint64_t uploaded_bytes_total{};
  std::uint64_t kv_layer_count{};
  std::uint64_t kv_bytes_total{};
  bool layer_block_runner_ready{false};
  std::uint64_t layer_block_runner_cached_executor_count{};
  std::uint64_t layer_block_runner_executor_create_count{};
  std::uint64_t layer_block_runner_executor_hit_count{};
  std::uint64_t layer_block_runner_cached_int8_weight_count{};
  std::uint64_t layer_block_runner_int8_weight_create_count{};
  std::uint64_t layer_block_runner_int8_weight_hit_count{};
  bool require_no_execution_gguf_read{false};
  bool cache_only_int8_embedding{false};
  std::uint64_t cache_only_raw_tensor_skip_count{};
  std::uint64_t cache_only_raw_tensor_skip_bytes{};
  bool persisted_int8_repack_cache_explicit_request{false};
  bool persisted_int8_repack_cache_create_if_missing{false};
  bool persisted_int8_repack_cache_implicit_auto_path{false};
  bool persisted_int8_repack_cache_created{false};
  std::uint64_t persisted_int8_repack_cache_created_tensor_count{};
  std::uint64_t persisted_int8_repack_cache_created_bytes{};
  bool persisted_int8_repack_cache_expanded{false};
  std::uint64_t persisted_int8_repack_cache_expanded_tensor_count{};
  std::uint64_t persisted_int8_repack_cache_expanded_output_bytes{};
  bool persisted_int8_repack_cache_replaced_incompatible{false};
  bool persisted_int8_repack_cache_target_cpu_int8_preview_tensors_selected{false};
  bool persisted_int8_repack_cache_target_cuda_session_tensors_selected{false};
  std::uint64_t persisted_int8_repack_cache_target_selection_layer_start{};
  std::uint64_t persisted_int8_repack_cache_target_selection_layer_count{};
  std::uint64_t persisted_int8_repack_cache_target_selection_layer_end_exclusive{};
  bool persisted_int8_repack_cache_loaded{false};
  std::string persisted_int8_repack_cache_path;
  std::uint64_t persisted_int8_repack_cache_tensor_count{};
  std::uint64_t persisted_int8_repack_cache_version{};
  std::string persisted_int8_repack_cache_selection_kind;
  bool persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected{false};
  bool persisted_int8_repack_cache_selection_cuda_session_tensors_selected{false};
  std::uint64_t persisted_int8_repack_cache_selection_layer_start{};
  std::uint64_t persisted_int8_repack_cache_selection_layer_count{};
  std::uint64_t persisted_int8_repack_cache_selection_layer_end_exclusive{};
  std::string persisted_int8_repack_cache_incompatible_reason;
  double prepare_wall_ms{};
};

struct RuntimeTensorCatalogState {
  bool requested{false};
  bool ready{false};
  std::string backend;
  std::size_t tensor_count{};
  std::size_t named_tensor_count{};
  std::size_t duplicate_name_count{};
  std::size_t layer_count{};
  std::size_t unlayered_tensor_count{};
  std::size_t cuda_resident_tensor_count{};
  std::uint64_t physical_bytes_total{};
  std::uint64_t logical_bytes_total{};
  std::uint64_t planned_bytes_total{};
  std::uint64_t cuda_resident_bytes_total{};
};

struct RuntimeWeightBindingsState {
  bool requested{false};
  bool ready{false};
  std::string backend;
  std::size_t tensor_count{};
  std::size_t cuda_resident_tensor_count{};
  std::size_t bound_weight_count{};
  std::size_t missing_weight_count{};
  std::uint64_t planned_bytes_total{};
  std::uint64_t bound_bytes_total{};
  std::uint64_t uploaded_bytes_total{};
};

struct RuntimeQuantContractState {
  bool requested{false};
  bool ready{false};
  std::string backend;
  std::size_t tensor_count{};
  std::size_t known_type_count{};
  std::size_t contract_ok_count{};
  std::size_t dequant_supported_count{};
  std::size_t quantized_count{};
  std::uint64_t required_encoded_bytes_total{};
  std::uint64_t layout_known_bytes_total{};
  std::uint64_t dequant_ready_bytes_total{};
};

struct RuntimeSequencePreflightState {
  bool requested{false};
  bool preflight_ready{false};
  std::string backend;
  std::string source;
  std::string operation;
  std::string execution_contract_kind;
  int device_index{-1};
  std::string file;
  std::string architecture;
  bool model_loaded{false};
  std::uint64_t model_block_count{};
  std::string model_block_count_key;
  bool model_block_count_ready{false};
  std::uint64_t layer_start{};
  std::string requested_layer_count;
  std::string layer_count_source;
  std::uint64_t resolved_layer_count{};
  std::uint64_t layer_count{};
  std::uint64_t layer_end_exclusive{};
  bool layer_range_valid{false};
  std::uint64_t scan_layer_count{};
  std::uint64_t scan_layer_end_exclusive{};
  std::uint64_t executable_layer_count{};
  std::uint64_t executable_layer_end_exclusive{};
  bool executable_layer_range_ready{false};
  bool all_scanned_layers_executable{false};
  std::optional<std::uint64_t> first_unexecutable_layer_index;
  std::string first_unexecutable_layer_reason;
  std::uint64_t layer_contract_count{};
  std::uint64_t resident_tensor_count{};
  std::uint64_t bound_weight_count{};
  std::uint64_t missing_weight_count{};
  std::uint64_t uploaded_bytes_total{};
  double load_wall_ms{};
  double preflight_wall_ms{};
};

struct ServerGenerationPolicy {
  std::string mode{"disabled"};
  std::string source{"serve_default"};
  bool experimental_openai_generation_requested{false};
  bool shadow_openai_generation_requested{false};
  bool public_generation_enabled{false};
  bool openai_compatible_generation{false};
  bool public_non_streaming_response_enabled{false};
  bool streaming_enabled{false};
  bool sampling_enabled{false};
  bool timeout_enforcement_enabled{false};
  bool stop_sequence_enabled{false};
  std::uint64_t max_stop_sequence_count{};
  bool multi_choice_enabled{false};
  std::uint64_t max_choice_count{1};
  bool cancellation_enabled{false};
};

struct ServeOptions {
  std::string host{"127.0.0.1"};
  std::uint16_t port{8080};
  std::string model_path;
  bool require_model{false};
  ServerGenerationPolicy server_generation_policy;
  RuntimeLoadState runtime_load;
  RuntimeKvCacheState runtime_kv_cache;
  RuntimeSessionState runtime_session;
  RuntimeTensorCatalogState runtime_tensor_catalog;
  RuntimeWeightBindingsState runtime_weight_bindings;
  RuntimeQuantContractState runtime_quant_contract;
  RuntimeSequencePreflightState runtime_sequence_preflight;
};

struct CudaSessionGreedyDecodeDiagnosticRequest {
  std::uint64_t layer_start{};
  std::size_t layer_count{1};
  std::size_t max_new_tokens{1};
  std::optional<std::size_t> prompt_token_index;
  bool prompt_token_index_last{false};
  std::vector<std::int64_t> request_prompt_token_ids;
  std::string embedding_tensor_name{"token_embd.weight"};
  std::string output_tensor_name{"output.weight"};
  std::string attention_norm_tensor_name;
  std::string ffn_norm_tensor_name;
  std::vector<std::int64_t> stop_token_ids;
  std::vector<std::vector<std::int64_t>> stop_token_sequences;
  float epsilon{1e-5F};
  float score_scale{};
  bool sampling_enabled{};
  float temperature{};
  float top_p{1.0F};
  bool seed_present{};
  std::uint64_t seed{};
  bool timeout_ms_present{};
  std::uint64_t timeout_ms{};
  bool cancel_request_present{};
  bool cancel_request{};
};

struct ServeRuntimeContext {
  std::shared_ptr<cubulate::runtime::PreparedCudaSession> cuda_session;
  std::shared_ptr<std::atomic_bool> openai_generation_single_flight_active;
  std::function<std::string(const CudaSessionGreedyDecodeDiagnosticRequest&)>
      cuda_session_greedy_decode_diagnostic;
};

int run_http_server(const ServeOptions& options, ServeRuntimeContext runtime_context = {});

}  // namespace cubulate::server
