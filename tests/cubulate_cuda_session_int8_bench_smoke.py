#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import session_greedy_decode_smoke
import session_token_standard_block_logits_smoke


SINGLE_LAYER_TOPOLOGY_SIGNATURE = "layers=1;hybrid=none;full=0;kv=0"
RUNNER_EXECUTOR_COUNT = session_greedy_decode_smoke.RUNNER_EXECUTOR_COUNT
RUNNER_INT8_WEIGHT_COUNT = len(session_greedy_decode_smoke.EXECUTION_WEIGHT_TENSOR_NAMES)
CUDA_SESSION_CACHE_TENSOR_COUNT = session_greedy_decode_smoke.CUDA_SESSION_CACHE_TENSOR_COUNT
# The bench harness defaults to hybrid-layer timing. Its prefill replay
# touches the complete cached runner once more than the fast timing-off smoke.
RUNNER_EXECUTOR_HITS_WITH_HYBRID_TIMING = (
    session_greedy_decode_smoke.expected_runner_executor_hits(2) + RUNNER_EXECUTOR_COUNT
)
HYBRID_TIMING_FIELDS = [
    "hybrid_input_quant_reduction_elapsed_ms",
    "hybrid_input_quant_kernel_elapsed_ms",
    "hybrid_qkv_projection_kernel_elapsed_ms",
    "hybrid_attn_gate_projection_kernel_elapsed_ms",
    "hybrid_ssm_alpha_projection_kernel_elapsed_ms",
    "hybrid_ssm_beta_projection_kernel_elapsed_ms",
    "hybrid_conv_kernel_elapsed_ms",
    "hybrid_prepare_kernel_elapsed_ms",
    "hybrid_delta_net_kernel_elapsed_ms",
    "hybrid_headwise_rms_kernel_elapsed_ms",
    "hybrid_final_gate_kernel_elapsed_ms",
    "hybrid_ssm_out_quant_reduction_elapsed_ms",
    "hybrid_ssm_out_quant_kernel_elapsed_ms",
    "hybrid_ssm_out_projection_kernel_elapsed_ms",
    "hybrid_kernel_elapsed_ms_total",
]


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def numeric(payload: dict[str, object], field: str) -> float:
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return float(value)
    raise AssertionError(f"expected numeric field {field}")


def assert_metric_block(payload: dict[str, object], field: str) -> None:
    metric = payload.get(field)
    expect(isinstance(metric, dict), f"expected metric object for {field}")
    expect(numeric(metric, "avg") >= 0.0, f"expected non-negative avg for {field}")
    expect(numeric(metric, "min") >= 0.0, f"expected non-negative min for {field}")
    expect(numeric(metric, "max") >= 0.0, f"expected non-negative max for {field}")


def expected_execution_coverage(
    expected_cache_used: bool,
) -> tuple[list[str], list[str], list[str], float]:
    expected_all = session_greedy_decode_smoke.EXECUTION_WEIGHT_TENSOR_NAMES.copy()
    expected_cache_backed = expected_all.copy() if expected_cache_used else []
    expected_gguf_fallback = [] if expected_cache_used else expected_all.copy()
    expected_ratio = 1.0 if expected_cache_used else 0.0
    return expected_all, expected_cache_backed, expected_gguf_fallback, expected_ratio


def expected_precision_policy(bytes_per_element: int) -> dict[str, str]:
    return session_greedy_decode_smoke.expected_precision_policy(bytes_per_element)


def assert_cache_profile(
    payload: dict[str, object],
    *,
    expected_cache_used: bool,
    expected_cache_path: str | None,
) -> None:
    cache_profile = payload.get("cache_profile")
    expect(isinstance(cache_profile, dict), "expected cache_profile")
    expect(
        cache_profile["consistent_across_runs"] is True,
        "expected stable cache profile across runs",
    )
    expect(
        cache_profile["loaded_all_runs"] is expected_cache_used,
        "unexpected cache loaded_all_runs",
    )
    expect(
        cache_profile["persisted_int8_repack_cache_path"] == expected_cache_path,
        "unexpected cache profile path",
    )
    if expected_cache_used:
        expect(
            int(cache_profile["persisted_int8_repack_cache_tensor_count"])
            == CUDA_SESSION_CACHE_TENSOR_COUNT,
            "unexpected cached tensor count",
        )
        expect(
            int(cache_profile["persisted_int8_repack_cache_version"]) == 3,
            "unexpected cached version",
        )
        expect(
            cache_profile["persisted_int8_repack_cache_selection_kind"]
            == "cuda_session_layer_range",
            "unexpected cached selection kind",
        )
        expect(
            cache_profile["persisted_int8_repack_cache_selection_cuda_session_tensors_selected"]
            is True,
            "expected cached CUDA session selection flag",
        )
        expect(
            int(cache_profile["persisted_int8_repack_cache_selection_layer_start"]) == 0,
            "unexpected cached selection layer start",
        )
        expect(
            int(cache_profile["persisted_int8_repack_cache_selection_layer_count"]) == 1,
            "unexpected cached selection layer count",
        )
        expect(
            int(cache_profile["persisted_int8_repack_cache_selection_layer_end_exclusive"]) == 1,
            "unexpected cached selection layer end",
        )
        expect(
            int(cache_profile["persisted_int8_repack_cache_selected_tensor_count"])
            == CUDA_SESSION_CACHE_TENSOR_COUNT,
            "unexpected cached selected tensor count",
        )
        expect(
            int(cache_profile["persisted_int8_repack_cache_output_bytes"]) > 0,
            "expected positive cached output bytes",
        )
        expect(
            int(cache_profile["persisted_int8_repack_cache_repacked_total_bytes_total"]) > 0,
            "expected positive cached repacked bytes",
        )
        expect(
            float(cache_profile["persisted_int8_repack_cache_weighted_mean_abs_error"]) >= 0.0,
            "expected non-negative cached mean abs error",
        )
        expect(
            float(cache_profile["persisted_int8_repack_cache_max_abs_error"]) >= 0.0,
            "expected non-negative cached max abs error",
        )
    else:
        expect(
            int(cache_profile["persisted_int8_repack_cache_tensor_count"]) == 0,
            "unexpected default cache tensor count",
        )
        expect(
            int(cache_profile["persisted_int8_repack_cache_version"]) == 0,
            "unexpected default cache version",
        )
        expect(
            cache_profile["persisted_int8_repack_cache_selection_kind"] is None,
            "default cache selection kind should be absent",
        )
        expect(
            cache_profile["persisted_int8_repack_cache_selection_cuda_session_tensors_selected"]
            is False,
            "default cache selection flag should be false",
        )
        expect(
            int(cache_profile["persisted_int8_repack_cache_selected_tensor_count"]) == 0,
            "default selected tensor count should be zero",
        )
        expect(
            int(cache_profile["persisted_int8_repack_cache_output_bytes"]) == 0,
            "default cache output bytes should be zero",
        )
        expect(
            cache_profile["persisted_int8_repack_cache_weighted_mean_abs_error"] is None,
            "default cache mean abs error should be absent",
        )
        expect(
            cache_profile["persisted_int8_repack_cache_max_abs_error"] is None,
            "default cache max abs error should be absent",
        )


def assert_step_layer_profiles(
    payload: dict[str, object], expected_source: str, expected_cache_used: bool, expected_cache_path: str | None
) -> None:
    source_profile = payload.get("source_profile")
    expect(isinstance(source_profile, dict), "expected source_profile")
    expect(
        source_profile["consistent_across_runs"] is True,
        "expected stable layer source profile",
    )
    step_layer_profiles = source_profile.get("step_layer_profiles")
    expect(isinstance(step_layer_profiles, list) and len(step_layer_profiles) == 2, "expected two decode step profiles")
    for step_index, step_profile in enumerate(step_layer_profiles):
        expect(isinstance(step_profile, dict), "expected step layer profile object")
        expect(int(step_profile["step_index"]) == step_index, "unexpected step profile index")
        expect(int(step_profile["token_index"]) == step_index + 1, "unexpected step profile token index")
        layers = step_profile.get("layers")
        expect(isinstance(layers, list) and len(layers) == 1, "expected one layer profile per step")
        layer = layers[0]
        expect(layer["attention_qkv_source"] == expected_source, "unexpected attention source")
        expect(
            layer["attention_qkv_int8_runtime_ready"] is True,
            "expected attention INT8 runtime readiness",
        )
        expect(
            layer["attention_qkv_int8_repack_cache_used"] is expected_cache_used,
            "unexpected attention cache usage",
        )
        expect(
            layer["attention_qkv_int8_repack_cache_path"] == expected_cache_path,
            "unexpected attention cache path",
        )
        expect(
            layer["attention_qkv_execution_format"] == "ExecW8A8RowwiseSymmetric",
            "unexpected attention execution format",
        )
        expect(int(layer["attention_q_size"]) > 0, "expected non-empty attention q payload")
        expect(int(layer["attention_kv_size"]) > 0, "expected non-empty attention kv payload")
        expect(int(layer["head_count"]) > 0, "expected positive head count")
        expect(int(layer["kv_head_count"]) > 0, "expected positive kv head count")
        expect(int(layer["head_dim"]) > 0, "expected positive head dimension")
        expect(
            layer["hybrid_state_update_ready"] is False,
            "single-layer standard attention fixture must stay non-hybrid",
        )
        expect(layer["int8_ffn_source"] == expected_source, "unexpected FFN source")
        expect(
            layer["int8_ffn_int8_repack_cache_used"] is expected_cache_used,
            "unexpected FFN cache usage",
        )
        expect(
            layer["int8_ffn_int8_repack_cache_path"] == expected_cache_path,
            "unexpected FFN cache path",
        )
        expect(
            layer["int8_ffn_execution_format"] == "ExecW8A8RowwiseSymmetric",
            "unexpected FFN execution format",
        )
        for field in HYBRID_TIMING_FIELDS:
            expect(
                numeric(layer, field) == 0.0,
                f"standard bench fixture should report zero {field}",
            )


def assert_layer_topology(source_profile: dict[str, object]) -> None:
    topology = source_profile.get("layer_topology")
    expect(isinstance(topology, dict), "expected layer_topology")
    expect(
        topology["topology_consistent_across_steps"] is True,
        "expected stable layer topology across decode steps",
    )
    expect(topology["signature"] == SINGLE_LAYER_TOPOLOGY_SIGNATURE, "unexpected topology signature")
    expect(int(topology["layers_per_step"]) == 1, "unexpected layer count per step")
    expect(int(topology["hybrid_layer_count"]) == 0, "unexpected hybrid layer count")
    expect(
        int(topology["full_attention_layer_count"]) == 1,
        "unexpected full-attention layer count",
    )
    expect(
        int(topology["attention_kv_active_layer_count"]) == 1,
        "unexpected kv-active layer count",
    )
    expect(topology["hybrid_layer_indices"] == [], "unexpected hybrid layer indices")
    expect(
        topology["full_attention_layer_indices"] == [0],
        "unexpected full-attention layer indices",
    )
    expect(
        topology["attention_kv_active_layer_indices"] == [0],
        "unexpected kv-active layer indices",
    )


def assert_hybrid_kernel_profile(source_profile: dict[str, object]) -> None:
    hybrid_kernel_profile = source_profile.get("hybrid_kernel_profile")
    expect(isinstance(hybrid_kernel_profile, dict), "expected hybrid_kernel_profile")
    expect(
        hybrid_kernel_profile["available"] is False,
        "single-layer standard fixture should not expose hybrid kernel timings",
    )
    expect(
        int(hybrid_kernel_profile["entry_count"]) == 0,
        "single-layer standard fixture should have zero hybrid timing entries",
    )
    expect(
        hybrid_kernel_profile["timing_fields"] == HYBRID_TIMING_FIELDS,
        "unexpected hybrid timing field list",
    )
    expect(hybrid_kernel_profile["per_layer"] == [], "expected empty hybrid timing layer list")


def assert_payload(
    payload: dict[str, object],
    scoreboard_path: Path,
    *,
    expected_source: str,
    expected_cache_used: bool,
    expected_cache_path: str | None,
) -> None:
    expected_all, expected_cache_backed, expected_gguf_fallback, expected_ratio = (
        expected_execution_coverage(expected_cache_used)
    )
    precision_policy = expected_precision_policy(2)
    expect(payload["operation"] == "cuda_session_int8_bench", "unexpected operation")
    expect(payload["repeat"] == 2, "unexpected repeat count")
    expect(payload["passed_all_runs"] is True, "expected passing runs")
    expect(payload["decode_ready_all_runs"] is True, "expected decode readiness")
    expect(
        payload["session_layer_runner_ready_all_runs"] is True,
        "expected layer runner readiness",
    )
    expect(payload["int8_mainline_ready_all_runs"] is True, "expected INT8 mainline readiness")
    expect(
        payload["int8_kv_score_ready_all_runs"] is True,
        "expected stable KV/score precision-path reporting",
    )
    scoreboard = payload.get("scoreboard")
    expect(isinstance(scoreboard, dict), "expected scoreboard block")
    expect(
        scoreboard["operation"] == "cuda_session_int8_scoreboard",
        "unexpected scoreboard operation",
    )
    expect(scoreboard["quality_gate"]["passed_all_runs"] is True, "expected scoreboard pass")
    expect(
        scoreboard["quality_gate"]["session_layer_runner_ready_all_runs"] is True,
        "expected scoreboard layer runner readiness",
    )
    expect(
        scoreboard["quality_gate"]["int8_mainline_ready_all_runs"] is True,
        "expected scoreboard INT8 mainline readiness",
    )
    expect(
        scoreboard["quality_gate"]["int8_kv_score_ready_all_runs"] is True,
        "expected scoreboard KV/score precision-path reporting",
    )
    expect(
        scoreboard["quality_gate"]["precision_policy_consistent"] is True,
        "expected scoreboard precision-policy consistency",
    )
    expect(
        scoreboard["quality_gate"]["cuda_kernel_timing_consistent"] is True,
        "expected stable CUDA timing selection",
    )
    expect(
        scoreboard["quality_gate"]["logits_hot_path_consistent"] is True,
        "expected scoreboard logits hot-path consistency",
    )
    expect(
        scoreboard["quality_gate"]["qwen35_hybrid_output_residual_add_fusion_consistent"]
        is True,
        "expected stable Qwen3.5 hybrid output residual-add fusion request",
    )
    expect(
        scoreboard["quality_gate"]["qwen35_hybrid_projection_quad_fusion_consistent"]
        is True,
        "expected stable Qwen3.5 hybrid projection quad fusion request",
    )
    expect(
        scoreboard["quality_gate"]["decode_layer_sequence_graph_consistent"] is True,
        "expected stable decode layer graph telemetry",
    )
    expect(
        scoreboard["quality_gate"]["runner_profile_consistent"] is True,
        "expected scoreboard consistent runner profile",
    )
    expect(
        scoreboard["quality_gate"]["layer_profiles_consistent"] is True,
        "expected scoreboard consistent layer profiles",
    )
    expect(
        scoreboard["quality_gate"]["layer_topology_consistent"] is True,
        "expected scoreboard consistent layer topology",
    )
    expect(
        scoreboard["quality_gate"]["execution_coverage_consistent"] is True,
        "expected scoreboard consistent execution coverage",
    )
    expect(
        scoreboard["quality_gate"]["generated_token_ids_consistent"] is True,
        "expected scoreboard stable generated token ids",
    )
    scoreboard_cache_profile = scoreboard.get("cache_profile")
    expect(isinstance(scoreboard_cache_profile, dict), "expected scoreboard cache_profile")
    precision_policy_profile = payload.get("precision_policy_profile")
    expect(
        isinstance(precision_policy_profile, dict),
        "expected precision_policy_profile",
    )
    expect(
        scoreboard.get("precision_policy_profile") == precision_policy_profile,
        "scoreboard precision policy profile mismatch",
    )
    expect(
        precision_policy_profile["consistent_across_runs"] is True,
        "expected stable precision policy across runs",
    )
    for field, expected_value in precision_policy.items():
        expect(
            precision_policy_profile[field] == expected_value,
            f"unexpected precision policy profile {field}",
        )
        expect(
            scoreboard["scenario"][field] == expected_value,
            f"unexpected scoreboard scenario {field}",
        )
    expect(
        scoreboard["scenario"]["logits_input_rmsnorm_int8_fusion_requested"] is True,
        "expected default logits RMSNorm fusion request",
    )
    expect(
        scoreboard["scenario"]["logits_output_buffer_reuse_requested"] is True,
        "expected default logits output buffer reuse request",
    )
    expect(
        scoreboard["scenario"]["qwen35_hybrid_output_residual_add_fusion_requested"]
        is True,
        "expected default Qwen3.5 hybrid output residual-add fusion request",
    )
    expect(
        scoreboard["scenario"]["qwen35_hybrid_projection_quad_fusion_requested"] is True,
        "expected default Qwen3.5 hybrid projection quad fusion request",
    )
    expect(
        scoreboard["scenario"]["decode_layer_sequence_graph_requested"] is False,
        "decode layer graph must remain opt-in",
    )
    expect(
        scoreboard["scenario"]["decode_layer_sequence_graph_available"] is False,
        "hybrid timing must not capture the serving graph",
    )
    expect(
        scoreboard["scenario"]["decode_layer_sequence_graph_used"] is False,
        "hybrid timing must not use the serving graph",
    )
    runner_profile = payload.get("runner_profile")
    expect(isinstance(runner_profile, dict), "expected runner_profile")
    expect(
        scoreboard.get("runner_profile") == runner_profile,
        "scoreboard runner profile mismatch",
    )
    expect(
        runner_profile["consistent_across_runs"] is True,
        "expected stable runner profile across runs",
    )
    expect(
        int(runner_profile["runner_cached_executor_count"]) == RUNNER_EXECUTOR_COUNT,
        "unexpected runner cached executor count",
    )
    expect(
        int(runner_profile["runner_executor_create_count"]) == RUNNER_EXECUTOR_COUNT,
        "unexpected runner executor create count",
    )
    expect(
        int(runner_profile["runner_executor_hit_count"])
        == RUNNER_EXECUTOR_HITS_WITH_HYBRID_TIMING,
        "unexpected runner executor hit count",
    )
    expect(
        int(runner_profile["runner_cached_int8_weight_count"]) == RUNNER_INT8_WEIGHT_COUNT,
        "unexpected runner cached INT8 weight count",
    )
    expect(
        int(runner_profile["runner_int8_weight_create_count"]) == RUNNER_INT8_WEIGHT_COUNT,
        "unexpected runner INT8 weight create count",
    )
    expect(
        int(runner_profile["runner_int8_weight_hit_count"]) == 0,
        "unexpected runner INT8 weight hit count",
    )
    execution_coverage_profile = payload.get("execution_coverage_profile")
    expect(isinstance(execution_coverage_profile, dict), "expected execution_coverage_profile")
    expect(
        scoreboard.get("execution_coverage_profile") == execution_coverage_profile,
        "scoreboard execution coverage profile mismatch",
    )
    expect(
        payload["precision_policy_consistent_all_runs"] is True,
        "expected top-level precision-policy consistency",
    )
    expect(
        payload["generated_token_ids_consistent_all_runs"] is True,
        "expected top-level generated token-id stability",
    )
    expect(
        payload["generated_token_ids"] == [0, 0],
        "unexpected top-level generated token ids",
    )
    expect(
        payload["execution_weights_fully_cache_backed_all_runs"] is expected_cache_used,
        "unexpected top-level execution full-cache coverage",
    )
    expect(
        payload["execution_weight_tensor_names"] == expected_all,
        "unexpected top-level execution tensor names",
    )
    expect(
        payload["execution_cache_backed_tensor_names"] == expected_cache_backed,
        "unexpected top-level cache-backed tensor names",
    )
    expect(
        payload["execution_gguf_fallback_tensor_names"] == expected_gguf_fallback,
        "unexpected top-level GGUF fallback tensor names",
    )
    expect(
        execution_coverage_profile["consistent_across_runs"] is True,
        "expected consistent execution coverage profile",
    )
    expect(
        execution_coverage_profile["execution_weights_fully_cache_backed_all_runs"]
        is expected_cache_used,
        "unexpected execution coverage profile full-cache flag",
    )
    expect(
        int(execution_coverage_profile["execution_weight_tensor_count"]) == len(expected_all),
        "unexpected execution coverage profile tensor count",
    )
    expect(
        int(execution_coverage_profile["execution_cache_backed_tensor_count"])
        == len(expected_cache_backed),
        "unexpected execution coverage profile cache-backed count",
    )
    expect(
        int(execution_coverage_profile["execution_gguf_fallback_tensor_count"])
        == len(expected_gguf_fallback),
        "unexpected execution coverage profile fallback count",
    )
    expect(
        abs(float(execution_coverage_profile["execution_cache_coverage_ratio"]) - expected_ratio)
        < 1e-6,
        "unexpected execution coverage profile ratio",
    )
    expect(
        execution_coverage_profile["execution_weight_tensor_names"] == expected_all,
        "unexpected execution coverage profile tensor names",
    )
    expect(
        execution_coverage_profile["execution_cache_backed_tensor_names"]
        == expected_cache_backed,
        "unexpected execution coverage profile cache-backed names",
    )
    expect(
        execution_coverage_profile["execution_gguf_fallback_tensor_names"]
        == expected_gguf_fallback,
        "unexpected execution coverage profile fallback names",
    )
    source_profile = payload.get("source_profile")
    expect(isinstance(source_profile, dict), "expected source_profile")
    logits_hot_path_profile = source_profile.get("logits_hot_path_profile")
    expect(isinstance(logits_hot_path_profile, dict), "expected logits hot-path profile")
    expect(
        int(logits_hot_path_profile["step_count"]) == 2,
        "unexpected logits hot-path step count",
    )
    expect(
        logits_hot_path_profile["output_buffer_reused_all_steps"] is True,
        "expected logits workspace reuse on every step",
    )
    assert_cache_profile(
        payload,
        expected_cache_used=expected_cache_used,
        expected_cache_path=expected_cache_path,
    )
    expect(scoreboard_cache_profile == payload["cache_profile"], "scoreboard cache profile mismatch")
    assert_layer_topology(source_profile)
    assert_hybrid_kernel_profile(source_profile)
    assert_step_layer_profiles(
        payload,
        expected_source=expected_source,
        expected_cache_used=expected_cache_used,
        expected_cache_path=expected_cache_path,
    )
    metrics = payload.get("metrics")
    expect(isinstance(metrics, dict), "expected metrics block")
    for field in (
        "wall_elapsed_ms",
        "prepare_wall_ms",
        "prefill_wall_ms",
        "decode_wall_ms",
        "prefill_plus_decode_wall_ms",
        "prepare_plus_decode_wall_ms",
        "reported_prefill_tokens_per_second",
        "reported_decode_tokens_per_second",
        "reported_generated_tokens_per_second",
        "reported_total_tokens_per_second",
        "end_to_end_generated_tokens_per_second",
        "end_to_end_total_tokens_per_second",
        "execution_cache_coverage_ratio",
    ):
        assert_metric_block(metrics, field)
    expect(
        int(metrics["steady_state_warmup_step_count_per_run"]) == 1,
        "expected one excluded warmup decode step per run",
    )
    expect(
        int(metrics["steady_state_step_count"]) == 2,
        "expected one steady-state decode step per repeat",
    )
    assert_metric_block(metrics, "steady_state_step_wall_elapsed_ms")
    expect(
        numeric(metrics, "steady_state_tokens_per_second") >= 0.0,
        "expected non-negative steady-state tokens/s",
    )
    expect(
        abs(numeric(metrics["execution_cache_coverage_ratio"], "avg") - expected_ratio) < 1e-6,
        "unexpected execution coverage avg",
    )
    expect(
        abs(numeric(metrics["execution_cache_coverage_ratio"], "min") - expected_ratio) < 1e-6,
        "unexpected execution coverage min",
    )
    expect(
        abs(numeric(metrics["execution_cache_coverage_ratio"], "max") - expected_ratio) < 1e-6,
        "unexpected execution coverage max",
    )
    runs = payload.get("runs")
    expect(isinstance(runs, list) and len(runs) == 2, "expected two run entries")
    for run in runs:
        expect(run["decode_ready"] is True, "expected per-run decode readiness")
        expect(run["inference_ready"] is True, "expected per-run inference readiness")
        expect(
            run["logits_input_rmsnorm_int8_fusion_requested"] is True,
            "expected per-run default logits RMSNorm fusion request",
        )
        expect(
            run["logits_output_buffer_reuse_requested"] is True,
            "expected per-run default logits output buffer reuse request",
        )
        expect(
            run["qwen35_hybrid_output_residual_add_fusion_requested"] is True,
            "expected per-run default Qwen3.5 hybrid output residual-add fusion request",
        )
        expect(
            run["qwen35_hybrid_projection_quad_fusion_requested"] is True,
            "expected per-run default Qwen3.5 hybrid projection quad fusion request",
        )
        expect(
            run["decode_layer_sequence_graph_requested"] is False,
            "decode layer graph must remain opt-in per run",
        )
        expect(
            run["decode_layer_sequence_graph_available"] is False,
            "hybrid timing must not expose decode graph availability",
        )
        expect(
            run["decode_layer_sequence_graph_used"] is False,
            "hybrid timing must not use the decode graph",
        )
        expect(run["session_layer_runner_ready"] is True, "expected per-run layer runner")
        expect(int(run["generated_token_count"]) == 2, "unexpected generated token count")
        expect(run["generated_token_ids"] == [0, 0], "unexpected per-run generated token ids")
        expect(int(run["step_count"]) == 2, "unexpected step count")
        expect(int(run["layer_count"]) == 1, "unexpected layer count")
        expect(int(run["bytes_per_element"]) == 2, "unexpected bytes per element")
        expect(int(run["kv_bytes_total"]) == 128, "unexpected kv bytes total")
        for field, expected_value in precision_policy.items():
            expect(run[field] == expected_value, f"unexpected per-run {field}")
        expect(
            int(run["runner_cached_executor_count"]) == RUNNER_EXECUTOR_COUNT,
            "unexpected per-run cached executor count",
        )
        expect(
            int(run["runner_executor_create_count"]) == RUNNER_EXECUTOR_COUNT,
            "unexpected per-run executor create count",
        )
        expect(
            int(run["runner_executor_hit_count"])
            == RUNNER_EXECUTOR_HITS_WITH_HYBRID_TIMING,
            "unexpected per-run executor hit count",
        )
        expect(
            int(run["runner_cached_int8_weight_count"]) == RUNNER_INT8_WEIGHT_COUNT,
            "unexpected per-run cached INT8 weight count",
        )
        expect(
            int(run["runner_int8_weight_create_count"]) == RUNNER_INT8_WEIGHT_COUNT,
            "unexpected per-run INT8 weight create count",
        )
        expect(
            int(run["runner_int8_weight_hit_count"]) == 0,
            "unexpected per-run INT8 weight hit count",
        )
        expect(
            run["reported_prefill_tokens_per_second"] >= 0.0,
            "expected non-negative reported prefill tokens/s",
        )
        expect(
            numeric(run, "prefill_wall_ms") >= 0.0,
            "expected non-negative per-run prefill wall time",
        )
        expect(
            run["reported_decode_tokens_per_second"] >= 0.0,
            "expected non-negative reported decode tokens/s",
        )
        decode_step_timing_profile = run.get("decode_step_timing_profile")
        expect(
            isinstance(decode_step_timing_profile, dict),
            "expected per-run decode step timing profile",
        )
        expect(
            int(decode_step_timing_profile["steady_state_warmup_step_count"]) == 1,
            "expected per-run one-step warmup exclusion",
        )
        expect(
            int(decode_step_timing_profile["steady_state_step_count"]) == 1,
            "expected per-run one steady-state step",
        )
        steady_state_metric = decode_step_timing_profile.get(
            "steady_state_step_wall_elapsed_ms"
        )
        expect(
            isinstance(steady_state_metric, dict),
            "expected per-run steady-state step metric",
        )
        expect(
            numeric(steady_state_metric, "avg") >= 0.0,
            "expected non-negative per-run steady-state step average",
        )
        expect(
            numeric(steady_state_metric, "min") >= 0.0,
            "expected non-negative per-run steady-state step minimum",
        )
        expect(
            numeric(steady_state_metric, "max") >= 0.0,
            "expected non-negative per-run steady-state step maximum",
        )
        expect(
            run["reported_generated_tokens_per_second"] >= 0.0,
            "expected non-negative reported generated tokens/s",
        )
        expect(
            run["end_to_end_generated_tokens_per_second"] >= 0.0,
            "expected non-negative end-to-end generated tokens/s",
        )
        expect(
            run["execution_weights_fully_cache_backed"] is expected_cache_used,
            "unexpected per-run execution full-cache flag",
        )
        expect(
            int(run["execution_weight_tensor_count"]) == len(expected_all),
            "unexpected per-run execution tensor count",
        )
        expect(
            int(run["execution_cache_backed_tensor_count"]) == len(expected_cache_backed),
            "unexpected per-run execution cache-backed count",
        )
        expect(
            int(run["execution_gguf_fallback_tensor_count"]) == len(expected_gguf_fallback),
            "unexpected per-run execution fallback count",
        )
        expect(
            abs(float(run["execution_cache_coverage_ratio"]) - expected_ratio) < 1e-6,
            "unexpected per-run execution coverage ratio",
        )
        expect(
            run["execution_weight_tensor_names"] == expected_all,
            "unexpected per-run execution tensor names",
        )
        expect(
            run["execution_cache_backed_tensor_names"] == expected_cache_backed,
            "unexpected per-run cache-backed tensor names",
        )
        expect(
            run["execution_gguf_fallback_tensor_names"] == expected_gguf_fallback,
            "unexpected per-run fallback tensor names",
        )
    expect(scoreboard_path.exists(), "expected scoreboard output file")
    scoreboard_file_payload = json.loads(scoreboard_path.read_text(encoding="utf-8"))
    expect(scoreboard_file_payload == scoreboard, "scoreboard output mismatch")


def main() -> int:
    if len(sys.argv) < 4:
        print(
            "usage: cubulate_cuda_session_int8_bench_smoke.py <bench.py> <cubulate> <fixture.gguf> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    bench_script = Path(sys.argv[1])
    binary = Path(sys.argv[2])
    fixture = Path(sys.argv[3])
    extra_args = sys.argv[4:]

    default_cache_path = fixture.with_suffix(".nxi8")
    explicit_cache_path = fixture.with_suffix(".bench_cache.nxi8")
    scoreboard_path = fixture.with_suffix(".cuda_session_int8_scoreboard.json")
    cached_scoreboard_path = fixture.with_suffix(".cuda_session_int8_cache_scoreboard.json")

    default_cache_path.unlink(missing_ok=True)
    explicit_cache_path.unlink(missing_ok=True)
    scoreboard_path.unlink(missing_ok=True)
    cached_scoreboard_path.unlink(missing_ok=True)

    session_token_standard_block_logits_smoke.write_session_token_standard_block_logits_fixture(
        fixture
    )
    session_greedy_decode_smoke.build_explicit_cache(
        str(binary),
        fixture,
        explicit_cache_path,
        ["--cuda-session-tensors", "--layer-start", "0", "--layer-count", "1"],
    )

    base_args = [
        "python3",
        str(bench_script),
        str(binary),
        str(fixture),
        "--repeat",
        "2",
        "--scoreboard-out",
        str(scoreboard_path),
        "--",
        *extra_args,
        "--prompt",
        "hello",
        "--context-length",
        "4",
        "--gpu-budget-bytes",
        "65536",
        "--staging-bytes",
        "512",
        "--tensor-limit",
        "11",
        "--pinned",
        "--add-bos",
        "--add-eos",
        "--layer-start",
        "0",
        "--layer-count",
        "1",
        "--prompt-token-index",
        "1",
        "--max-new-tokens",
        "2",
        "--bytes-per-element",
        "2",
    ]

    completed = subprocess.run(
        base_args,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    payload = json.loads(completed.stdout)
    expect(completed.stderr == "", completed.stderr)
    assert_payload(
        payload,
        scoreboard_path,
        expected_source="gguf_repacked_cuda",
        expected_cache_used=False,
        expected_cache_path=None,
    )

    cached_args = [
        "python3",
        str(bench_script),
        str(binary),
        str(fixture),
        "--repeat",
        "2",
        "--scoreboard-out",
        str(cached_scoreboard_path),
        "--",
        *extra_args,
        "--prompt",
        "hello",
        "--context-length",
        "4",
        "--gpu-budget-bytes",
        "65536",
        "--staging-bytes",
        "512",
        "--tensor-limit",
        "11",
        "--pinned",
        "--add-bos",
        "--add-eos",
        "--layer-start",
        "0",
        "--layer-count",
        "1",
        "--prompt-token-index",
        "1",
        "--max-new-tokens",
        "2",
        "--bytes-per-element",
        "2",
        "--int8-repack-cache",
        str(explicit_cache_path),
    ]
    cached_completed = subprocess.run(
        cached_args,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    cached_payload = json.loads(cached_completed.stdout)
    expect(cached_completed.stderr == "", cached_completed.stderr)
    assert_payload(
        cached_payload,
        cached_scoreboard_path,
        expected_source="nxi8_cache_cuda",
        expected_cache_used=True,
        expected_cache_path=str(explicit_cache_path),
    )

    relative_args = [
        "python3",
        str(bench_script),
        binary.name,
        fixture.name,
        "--repeat",
        "1",
        "--",
        *extra_args,
        "--prompt",
        "hello",
        "--context-length",
        "4",
        "--gpu-budget-bytes",
        "65536",
        "--staging-bytes",
        "512",
        "--tensor-limit",
        "11",
        "--pinned",
        "--add-bos",
        "--add-eos",
        "--layer-start",
        "0",
        "--layer-count",
        "1",
        "--prompt-token-index",
        "1",
        "--max-new-tokens",
        "2",
        "--bytes-per-element",
        "2",
    ]
    relative_completed = subprocess.run(
        relative_args,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=fixture.parent,
    )
    relative_payload = json.loads(relative_completed.stdout)
    expect(relative_completed.stderr == "", relative_completed.stderr)
    expect(relative_payload["binary"] == str(binary.resolve()), "relative binary path was not resolved")
    expect(relative_payload["model"] == str(fixture.resolve()), "relative model path was not resolved")
    expect(relative_payload["passed_all_runs"] is True, "relative-path bench should pass")

    default_cache_path.unlink(missing_ok=True)
    explicit_cache_path.unlink(missing_ok=True)
    scoreboard_path.unlink(missing_ok=True)
    cached_scoreboard_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"cubulate cuda session int8 bench smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
