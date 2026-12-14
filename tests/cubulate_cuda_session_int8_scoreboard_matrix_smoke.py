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
RUNNER_EXECUTOR_HITS_WITH_HYBRID_TIMING = (
    session_greedy_decode_smoke.expected_runner_executor_hits(2) + RUNNER_EXECUTOR_COUNT
)


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def numeric(payload: dict[str, object], field: str) -> float:
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return float(value)
    raise AssertionError(f"expected numeric field {field}")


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


def main() -> int:
    if len(sys.argv) < 5:
        print(
            "usage: cubulate_cuda_session_int8_scoreboard_matrix_smoke.py "
            "<matrix.py> <cubulate> <fixture.gguf> <bench.py> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    matrix_script = Path(sys.argv[1])
    binary = Path(sys.argv[2])
    fixture = Path(sys.argv[3])
    bench_script = Path(sys.argv[4])
    extra_args = sys.argv[5:]

    default_cache_path = fixture.with_suffix(".nxi8")
    explicit_cache_path = fixture.with_suffix(".matrix_cache.nxi8")
    prompt_path = fixture.with_suffix(".prompt.txt")
    scenarios_path = fixture.with_suffix(".cuda_session_int8_matrix_cases.json")
    matrix_json_path = fixture.with_suffix(".cuda_session_int8_matrix.json")
    matrix_md_path = fixture.with_suffix(".cuda_session_int8_matrix.md")

    for path in (
        default_cache_path,
        explicit_cache_path,
        prompt_path,
        scenarios_path,
        matrix_json_path,
        matrix_md_path,
    ):
        path.unlink(missing_ok=True)

    session_token_standard_block_logits_smoke.write_session_token_standard_block_logits_fixture(
        fixture
    )
    session_greedy_decode_smoke.build_explicit_cache(
        str(binary),
        fixture,
        explicit_cache_path,
        ["--cuda-session-tensors", "--layer-start", "0", "--layer-count", "1"],
    )
    prompt_path.write_text("hello\n", encoding="utf-8")

    scenarios = {
        "baseline_case": "gguf_repacked_cuda",
        "repeat": 2,
        "prompt_file": str(prompt_path),
        "shared_run_args": [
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
        ],
        "cases": [
            {
                "name": "gguf_repacked_cuda",
                "description": "Default GGUF repack-backed CUDA INT8 decode path",
                "run_args": [],
            },
            {
                "name": "nxi8_cache_cuda",
                "description": "Explicit persisted .nxi8-backed CUDA INT8 decode path",
                "run_args": [
                    "--int8-repack-cache",
                    str(explicit_cache_path),
                ],
            },
        ],
    }
    scenarios_path.write_text(
        json.dumps(scenarios, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            "python3",
            str(matrix_script),
            str(binary),
            str(fixture),
            str(scenarios_path),
            "--bench-script",
            str(bench_script),
            "--out-json",
            str(matrix_json_path),
            "--out-md",
            str(matrix_md_path),
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(completed.stdout == "", completed.stdout)
    expect(completed.stderr == "", completed.stderr)

    payload = json.loads(matrix_json_path.read_text(encoding="utf-8"))
    expect(
        payload["operation"] == "cuda_session_int8_scoreboard_matrix",
        "unexpected matrix operation",
    )
    expect(payload["baseline_case"] == "gguf_repacked_cuda", "unexpected baseline case")
    expect(payload["case_count"] == 2, "unexpected case count")

    rows = payload.get("rows")
    expect(isinstance(rows, list) and len(rows) == 2, "expected two summary rows")
    rows_by_name = {row["case_name"]: row for row in rows}
    precision_policy = expected_precision_policy(2)

    default_row = rows_by_name["gguf_repacked_cuda"]
    default_expected_all, default_expected_cache_backed, default_expected_gguf_fallback, default_expected_ratio = expected_execution_coverage(
        False
    )
    expect(
        default_row["attention_qkv_source"] == "gguf_repacked_cuda",
        "unexpected default attention source",
    )
    expect(
        default_row["attention_qkv_cache_used"] is False,
        "default row should not use attention cache",
    )
    expect(
        default_row["attention_qkv_cache_path"] is None,
        "default row should not report attention cache path",
    )
    expect(default_row["cache_loaded_all_runs"] is False, "default row should not load cache")
    expect(default_row["cache_selection_kind"] is None, "default row should not expose cache kind")
    expect(int(default_row["cache_tensor_count"]) == 0, "unexpected default cache tensor count")
    expect(
        int(default_row["cache_selected_tensor_count"]) == 0,
        "unexpected default selected tensor count",
    )
    expect(int(default_row["cache_output_bytes"]) == 0, "unexpected default cache bytes")
    expect(
        default_row["int8_ffn_source"] == "gguf_repacked_cuda",
        "unexpected default FFN source",
    )
    expect(
        default_row["int8_ffn_cache_used"] is False,
        "default row should not use FFN cache",
    )
    expect(
        default_row["int8_ffn_cache_path"] is None,
        "default row should not report FFN cache path",
    )
    expect(
        default_row["execution_coverage_consistent"] is True,
        "default row should keep execution coverage stable",
    )
    expect(
        default_row["runner_profile_consistent"] is True,
        "default row should keep runner profile stable",
    )
    expect(
        int(default_row["runner_cached_executor_count"]) == RUNNER_EXECUTOR_COUNT,
        "unexpected default runner cached executor count",
    )
    expect(
        int(default_row["runner_executor_create_count"]) == RUNNER_EXECUTOR_COUNT,
        "unexpected default runner executor create count",
    )
    expect(
        int(default_row["runner_executor_hit_count"])
        == RUNNER_EXECUTOR_HITS_WITH_HYBRID_TIMING,
        "unexpected default runner executor hit count",
    )
    expect(
        int(default_row["runner_cached_int8_weight_count"]) == RUNNER_INT8_WEIGHT_COUNT,
        "unexpected default runner cached INT8 weight count",
    )
    expect(
        int(default_row["runner_int8_weight_create_count"]) == RUNNER_INT8_WEIGHT_COUNT,
        "unexpected default runner INT8 weight create count",
    )
    expect(
        int(default_row["runner_int8_weight_hit_count"]) == 0,
        "unexpected default runner INT8 weight hit count",
    )
    expect(
        default_row["execution_weights_fully_cache_backed_all_runs"] is False,
        "default row should not be fully cache-backed at execution time",
    )
    expect(
        int(default_row["execution_weight_tensor_count"]) == len(default_expected_all),
        "unexpected default execution tensor count",
    )
    expect(
        int(default_row["execution_cache_backed_tensor_count"])
        == len(default_expected_cache_backed),
        "unexpected default execution cache-backed count",
    )
    expect(
        int(default_row["execution_gguf_fallback_tensor_count"])
        == len(default_expected_gguf_fallback),
        "unexpected default execution fallback count",
    )
    expect(
        abs(numeric(default_row, "execution_cache_coverage_ratio_avg") - default_expected_ratio)
        < 1e-6,
        "unexpected default execution coverage ratio",
    )

    cached_row = rows_by_name["nxi8_cache_cuda"]
    cached_expected_all, cached_expected_cache_backed, cached_expected_gguf_fallback, cached_expected_ratio = expected_execution_coverage(
        True
    )
    expect(
        cached_row["attention_qkv_source"] == "nxi8_cache_cuda",
        "unexpected cached attention source",
    )
    expect(
        cached_row["attention_qkv_cache_used"] is True,
        "cached row should use attention cache",
    )
    expect(
        cached_row["attention_qkv_cache_path"] == str(explicit_cache_path),
        "unexpected cached attention cache path",
    )
    expect(cached_row["cache_loaded_all_runs"] is True, "cached row should load cache")
    expect(
        cached_row["cache_selection_kind"] == "cuda_session_layer_range",
        "unexpected cached selection kind",
    )
    expect(
        int(cached_row["cache_tensor_count"])
        == CUDA_SESSION_CACHE_TENSOR_COUNT,
        "unexpected cached tensor count",
    )
    expect(
        int(cached_row["cache_selected_tensor_count"])
        == CUDA_SESSION_CACHE_TENSOR_COUNT,
        "unexpected cached selected tensor count",
    )
    expect(int(cached_row["cache_output_bytes"]) > 0, "expected positive cached output bytes")
    expect(
        cached_row["int8_ffn_source"] == "nxi8_cache_cuda",
        "unexpected cached FFN source",
    )
    expect(
        cached_row["int8_ffn_cache_used"] is True,
        "cached row should use FFN cache",
    )
    expect(
        cached_row["int8_ffn_cache_path"] == str(explicit_cache_path),
        "unexpected cached FFN cache path",
    )
    expect(
        cached_row["execution_coverage_consistent"] is True,
        "cached row should keep execution coverage stable",
    )
    expect(
        cached_row["runner_profile_consistent"] is True,
        "cached row should keep runner profile stable",
    )
    expect(
        int(cached_row["runner_cached_executor_count"]) == RUNNER_EXECUTOR_COUNT,
        "unexpected cached runner cached executor count",
    )
    expect(
        int(cached_row["runner_executor_create_count"]) == RUNNER_EXECUTOR_COUNT,
        "unexpected cached runner executor create count",
    )
    expect(
        int(cached_row["runner_executor_hit_count"])
        == RUNNER_EXECUTOR_HITS_WITH_HYBRID_TIMING,
        "unexpected cached runner executor hit count",
    )
    expect(
        int(cached_row["runner_cached_int8_weight_count"]) == RUNNER_INT8_WEIGHT_COUNT,
        "unexpected cached runner cached INT8 weight count",
    )
    expect(
        int(cached_row["runner_int8_weight_create_count"]) == RUNNER_INT8_WEIGHT_COUNT,
        "unexpected cached runner INT8 weight create count",
    )
    expect(
        int(cached_row["runner_int8_weight_hit_count"]) == 0,
        "unexpected cached runner INT8 weight hit count",
    )
    expect(
        cached_row["execution_weights_fully_cache_backed_all_runs"] is True,
        "cached row should be fully cache-backed at execution time",
    )
    expect(
        int(cached_row["execution_weight_tensor_count"]) == len(cached_expected_all),
        "unexpected cached execution tensor count",
    )
    expect(
        int(cached_row["execution_cache_backed_tensor_count"])
        == len(cached_expected_cache_backed),
        "unexpected cached execution cache-backed count",
    )
    expect(
        int(cached_row["execution_gguf_fallback_tensor_count"])
        == len(cached_expected_gguf_fallback),
        "unexpected cached execution fallback count",
    )
    expect(
        abs(numeric(cached_row, "execution_cache_coverage_ratio_avg") - cached_expected_ratio)
        < 1e-6,
        "unexpected cached execution coverage ratio",
    )

    for row in (default_row, cached_row):
        expect(int(row["bytes_per_element"]) == 2, "unexpected kv bytes-per-element")
        expect(int(row["kv_bytes_total"]) == 128, "unexpected kv bytes total")
        expect(row["precision_policy_consistent"] is True, "expected precision-policy consistency")
        for field, expected_value in precision_policy.items():
            expect(row[field] == expected_value, f"unexpected row {field}")
        expect(
            row["layer_topology_signature"] == SINGLE_LAYER_TOPOLOGY_SIGNATURE,
            "unexpected topology signature",
        )
        expect(
            row["layer_topology_consistent"] is True,
            "expected consistent layer topology",
        )
        expect(int(row["hybrid_layer_count"]) == 0, "unexpected hybrid layer count")
        expect(
            int(row["full_attention_layer_count"]) == 1,
            "unexpected full-attention layer count",
        )
        expect(
            int(row["attention_kv_active_layer_count"]) == 1,
            "unexpected kv-active layer count",
        )
        expect(row["hybrid_layer_indices"] == [], "unexpected hybrid layer indices")
        expect(
            row["full_attention_layer_indices"] == [0],
            "unexpected full-attention layer indices",
        )
        expect(
            row["attention_kv_active_layer_indices"] == [0],
            "unexpected kv-active layer indices",
        )

    for row in rows:
        for field in (
            "prepare_wall_ms_avg",
            "decode_wall_ms_avg",
            "prefill_tokens_per_second_avg",
            "decode_tokens_per_second_avg",
            "reported_generated_tokens_per_second_avg",
            "end_to_end_generated_tokens_per_second_avg",
            "wall_elapsed_ms_avg",
        ):
            expect(numeric(row, field) >= 0.0, f"expected non-negative {field}")

    cases = payload.get("cases")
    expect(isinstance(cases, list) and len(cases) == 2, "expected two case entries")
    cases_by_name = {case["case_name"]: case for case in cases}

    default_case = cases_by_name["gguf_repacked_cuda"]
    expect(
        default_case["prompt_file"] == str(prompt_path),
        "expected prompt-file evidence on default case",
    )
    expect(
        default_case["quality_gate"]["passed_all_runs"] is True,
        "expected default case to pass all runs",
    )
    expect(
        default_case["quality_gate"]["int8_mainline_ready_all_runs"] is True,
        "expected default case INT8 readiness",
    )
    expect(
        default_case["quality_gate"]["precision_policy_consistent"] is True,
        "expected default case precision-policy consistency",
    )
    expect(
        default_case["quality_gate"]["layer_topology_consistent"] is True,
        "expected default case stable topology",
    )
    expect(
        default_case["quality_gate"]["runner_profile_consistent"] is True,
        "expected default case stable runner profile",
    )
    expect(
        default_case["quality_gate"]["execution_coverage_consistent"] is True,
        "expected default case stable execution coverage",
    )
    default_runner_profile = default_case.get("runner_profile")
    expect(isinstance(default_runner_profile, dict), "expected default case runner_profile")
    expect(
        default_runner_profile["consistent_across_runs"] is True,
        "expected default runner profile consistency",
    )
    expect(
        int(default_runner_profile["runner_cached_int8_weight_count"]) == RUNNER_INT8_WEIGHT_COUNT,
        "unexpected default runner profile INT8 weight count",
    )
    expect(
        isinstance(default_case["benchmark_runs"], list)
        and len(default_case["benchmark_runs"]) == 2,
        "expected default benchmark run evidence",
    )
    default_topology = default_case["source_profile"]["layer_topology"]
    expect(
        default_topology["signature"] == SINGLE_LAYER_TOPOLOGY_SIGNATURE,
        "unexpected default source-profile topology",
    )
    default_execution_coverage_profile = default_case.get("execution_coverage_profile")
    expect(
        isinstance(default_execution_coverage_profile, dict),
        "expected default case execution_coverage_profile",
    )
    expect(
        default_execution_coverage_profile["consistent_across_runs"] is True,
        "expected default execution coverage consistency",
    )
    expect(
        default_execution_coverage_profile["execution_weights_fully_cache_backed_all_runs"]
        is False,
        "default execution coverage should not be fully cache-backed",
    )
    expect(
        int(default_execution_coverage_profile["execution_weight_tensor_count"])
        == len(default_expected_all),
        "unexpected default execution coverage tensor count",
    )
    expect(
        int(default_execution_coverage_profile["execution_cache_backed_tensor_count"])
        == len(default_expected_cache_backed),
        "unexpected default execution coverage cache-backed count",
    )
    expect(
        int(default_execution_coverage_profile["execution_gguf_fallback_tensor_count"])
        == len(default_expected_gguf_fallback),
        "unexpected default execution coverage fallback count",
    )
    expect(
        abs(
            float(default_execution_coverage_profile["execution_cache_coverage_ratio"])
            - default_expected_ratio
        )
        < 1e-6,
        "unexpected default execution coverage ratio profile",
    )
    expect(
        default_execution_coverage_profile["execution_weight_tensor_names"]
        == default_expected_all,
        "unexpected default execution coverage tensor names",
    )
    expect(
        default_execution_coverage_profile["execution_cache_backed_tensor_names"]
        == default_expected_cache_backed,
        "unexpected default execution coverage cache-backed tensor names",
    )
    expect(
        default_execution_coverage_profile["execution_gguf_fallback_tensor_names"]
        == default_expected_gguf_fallback,
        "unexpected default execution coverage fallback tensor names",
    )

    cached_case = cases_by_name["nxi8_cache_cuda"]
    expect(
        cached_case["quality_gate"]["passed_all_runs"] is True,
        "expected cached case to pass all runs",
    )
    expect(
        cached_case["quality_gate"]["int8_mainline_ready_all_runs"] is True,
        "expected cached case INT8 readiness",
    )
    expect(
        cached_case["quality_gate"]["precision_policy_consistent"] is True,
        "expected cached case precision-policy consistency",
    )
    expect(
        cached_case["quality_gate"]["layer_topology_consistent"] is True,
        "expected cached case stable topology",
    )
    expect(
        cached_case["quality_gate"]["runner_profile_consistent"] is True,
        "expected cached case stable runner profile",
    )
    expect(
        cached_case["quality_gate"]["execution_coverage_consistent"] is True,
        "expected cached case stable execution coverage",
    )
    source_profile = cached_case.get("source_profile")
    expect(isinstance(source_profile, dict), "expected cached case source_profile")
    runner_profile = cached_case.get("runner_profile")
    expect(isinstance(runner_profile, dict), "expected cached case runner_profile")
    cache_profile = cached_case.get("cache_profile")
    expect(isinstance(cache_profile, dict), "expected cached case cache_profile")
    execution_coverage_profile = cached_case.get("execution_coverage_profile")
    expect(
        isinstance(execution_coverage_profile, dict),
        "expected cached case execution_coverage_profile",
    )
    expect(
        source_profile["layer_topology"]["signature"] == SINGLE_LAYER_TOPOLOGY_SIGNATURE,
        "unexpected cached source-profile topology",
    )
    expect(cache_profile["loaded_all_runs"] is True, "expected cached case cache load")
    expect(
        cache_profile["persisted_int8_repack_cache_selection_kind"] == "cuda_session_layer_range",
        "unexpected cached case selection kind",
    )
    expect(
        int(cache_profile["persisted_int8_repack_cache_tensor_count"])
        == CUDA_SESSION_CACHE_TENSOR_COUNT,
        "unexpected cached case tensor count",
    )
    expect(
        int(cache_profile["persisted_int8_repack_cache_selected_tensor_count"])
        == CUDA_SESSION_CACHE_TENSOR_COUNT,
        "unexpected cached case selected tensor count",
    )
    expect(
        int(cache_profile["persisted_int8_repack_cache_output_bytes"]) > 0,
        "expected positive cached case output bytes",
    )
    step_layer_profiles = source_profile.get("step_layer_profiles")
    expect(
        isinstance(step_layer_profiles, list) and len(step_layer_profiles) == 2,
        "expected cached case step layer profiles",
    )
    first_cached_layer = step_layer_profiles[0]["layers"][0]
    expect(
        first_cached_layer["attention_qkv_source"] == "nxi8_cache_cuda",
        "unexpected cached case attention source profile",
    )
    expect(
        first_cached_layer["int8_ffn_source"] == "nxi8_cache_cuda",
        "unexpected cached case FFN source profile",
    )
    expect(
        runner_profile["consistent_across_runs"] is True,
        "expected cached runner profile consistency",
    )
    expect(
        int(runner_profile["runner_cached_int8_weight_count"]) == RUNNER_INT8_WEIGHT_COUNT,
        "unexpected cached runner profile INT8 weight count",
    )
    expect(
        execution_coverage_profile["consistent_across_runs"] is True,
        "expected cached execution coverage consistency",
    )
    expect(
        execution_coverage_profile["execution_weights_fully_cache_backed_all_runs"] is True,
        "cached execution coverage should be fully cache-backed",
    )
    expect(
        int(execution_coverage_profile["execution_weight_tensor_count"])
        == len(cached_expected_all),
        "unexpected cached execution coverage tensor count",
    )
    expect(
        int(execution_coverage_profile["execution_cache_backed_tensor_count"])
        == len(cached_expected_cache_backed),
        "unexpected cached execution coverage cache-backed count",
    )
    expect(
        int(execution_coverage_profile["execution_gguf_fallback_tensor_count"])
        == len(cached_expected_gguf_fallback),
        "unexpected cached execution coverage fallback count",
    )
    expect(
        abs(float(execution_coverage_profile["execution_cache_coverage_ratio"]) - cached_expected_ratio)
        < 1e-6,
        "unexpected cached execution coverage ratio profile",
    )
    expect(
        execution_coverage_profile["execution_weight_tensor_names"] == cached_expected_all,
        "unexpected cached execution coverage tensor names",
    )
    expect(
        execution_coverage_profile["execution_cache_backed_tensor_names"]
        == cached_expected_cache_backed,
        "unexpected cached execution coverage cache-backed tensor names",
    )
    expect(
        execution_coverage_profile["execution_gguf_fallback_tensor_names"]
        == cached_expected_gguf_fallback,
        "unexpected cached execution coverage fallback tensor names",
    )

    markdown = matrix_md_path.read_text(encoding="utf-8")
    expect("# Cubulate CUDA Session INT8 Scoreboard Matrix" in markdown, "missing markdown title")
    expect("| case | attention src |" in markdown, "missing markdown table")
    expect("gguf_repacked_cuda" in markdown, "missing default markdown row")
    expect("nxi8_cache_cuda" in markdown, "missing cached markdown row")
    expect("cache kind" in markdown, "missing cache kind markdown column")
    expect("runner w8 cache" in markdown, "missing runner INT8 weight markdown column")
    expect("kv bpe" in markdown, "missing kv bpe markdown column")
    expect("kv bytes" in markdown, "missing kv bytes markdown column")
    expect("exec cov" in markdown, "missing execution coverage markdown column")
    expect("exec fallback" in markdown, "missing execution fallback markdown column")
    expect("cuda_session_layer_range" in markdown, "missing cached selection kind in markdown")
    expect(SINGLE_LAYER_TOPOLOGY_SIGNATURE in markdown, "missing topology markdown evidence")

    for path in (
        default_cache_path,
        explicit_cache_path,
        prompt_path,
        scenarios_path,
        matrix_json_path,
        matrix_md_path,
        fixture,
    ):
        path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(
            f"cubulate cuda session int8 scoreboard matrix smoke failed: {error}",
            file=sys.stderr,
        )
        raise SystemExit(1)
