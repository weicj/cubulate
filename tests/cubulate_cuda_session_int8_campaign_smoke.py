#!/usr/bin/env python3

from __future__ import annotations

import json
import shutil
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
    if len(sys.argv) < 6:
        print(
            "usage: cubulate_cuda_session_int8_campaign_smoke.py "
            "<campaign.py> <matrix.py> <cubulate> <fixture.gguf> <bench.py> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    campaign_script = Path(sys.argv[1])
    matrix_script = Path(sys.argv[2])
    binary = Path(sys.argv[3])
    fixture = Path(sys.argv[4])
    bench_script = Path(sys.argv[5])
    extra_args = sys.argv[6:]

    default_cache_path = fixture.with_suffix(".nxi8")
    explicit_cache_path = fixture.with_suffix(".campaign_cache.nxi8")
    prompt_path = fixture.with_suffix(".campaign.prompt.txt")
    campaign_path = fixture.with_suffix(".cuda_session_int8_campaign.json")
    out_dir = fixture.parent / f"{fixture.stem}.cuda_session_int8_campaign_out"
    out_json = out_dir / "campaign.json"
    out_md = out_dir / "campaign.md"

    for path in (
        default_cache_path,
        explicit_cache_path,
        prompt_path,
        campaign_path,
        fixture,
    ):
        path.unlink(missing_ok=True)
    shutil.rmtree(out_dir, ignore_errors=True)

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

    campaign = {
        "name": "fixture_cuda_session_int8_campaign",
        "notes": "Smoke campaign over default GGUF repack and explicit .nxi8 GPU INT8 decode paths",
        "matrix": {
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
        },
        "expectations": {
            "required_case_names": ["gguf_repacked_cuda", "nxi8_cache_cuda"],
            "require_quality_gate_all_cases": True,
            "require_int8_mainline_ready_all_cases": True,
            "require_layer_profiles_consistent_all_cases": True,
            "require_layer_topology_consistent_all_cases": True,
            "require_execution_coverage_consistent_all_cases": True,
            "require_runner_profile_consistent_all_cases": True,
            "require_precision_policy_consistent_all_cases": True,
            "case_thresholds": {
                "gguf_repacked_cuda": {
                    "min_prefill_tokens_per_second": 0.0,
                    "min_decode_tokens_per_second": 0.0,
                    "min_reported_generated_tokens_per_second": 0.0,
                    "min_end_to_end_generated_tokens_per_second": 0.0,
                    "max_prepare_wall_ms": 60000.0,
                    "max_decode_wall_ms": 60000.0,
                    "max_wall_elapsed_ms": 60000.0,
                    "require_quality_gate": True,
                    "require_int8_mainline_ready": True,
                    "require_layer_topology_consistent": True,
                    "require_execution_coverage_consistent": True,
                    "require_precision_policy_consistent": True,
                    "require_attention_qkv_source": "gguf_repacked_cuda",
                    "require_int8_ffn_source": "gguf_repacked_cuda",
                    "require_weight_execution_policy": "selective_int8_rowwise",
                    "require_activation_execution_policy": "selective_int8",
                    "require_attention_core_precision": "f32",
                    "require_kv_cache_precision": "f16",
                    "require_precision_policy_summary": (
                        "weights=selective_int8_rowwise;"
                        "activations=selective_int8;"
                        "attention_core=f32;"
                        "kv=f16"
                    ),
                    "require_attention_qkv_cache_used": False,
                    "require_int8_ffn_cache_used": False,
                    "require_attention_qkv_cache_path_present": False,
                    "require_int8_ffn_cache_path_present": False,
                    "require_cache_loaded_all_runs": False,
                    "require_cache_tensor_count": 0,
                    "require_cache_selected_tensor_count": 0,
                    "require_cache_output_bytes": 0,
                    "require_execution_weights_fully_cache_backed": False,
                    "require_execution_weight_tensor_count": len(
                        session_greedy_decode_smoke.EXECUTION_WEIGHT_TENSOR_NAMES
                    ),
                    "require_execution_cache_backed_tensor_count": 0,
                    "require_execution_gguf_fallback_tensor_count": len(
                        session_greedy_decode_smoke.EXECUTION_WEIGHT_TENSOR_NAMES
                    ),
                    "min_execution_cache_coverage_ratio": 0.0,
                    "require_runner_profile_consistent": True,
                    "require_runner_cached_executor_count": RUNNER_EXECUTOR_COUNT,
                    "require_runner_executor_create_count": RUNNER_EXECUTOR_COUNT,
                    "require_runner_executor_hit_count": RUNNER_EXECUTOR_HITS_WITH_HYBRID_TIMING,
                    "require_runner_cached_int8_weight_count": RUNNER_INT8_WEIGHT_COUNT,
                    "require_runner_int8_weight_create_count": RUNNER_INT8_WEIGHT_COUNT,
                    "require_runner_int8_weight_hit_count": 0,
                    "require_bytes_per_element": 2,
                    "require_kv_bytes_total": 128,
                    "require_layer_topology_consistent_row": True,
                    "require_layer_topology_signature": SINGLE_LAYER_TOPOLOGY_SIGNATURE,
                    "require_hybrid_layer_count": 0,
                    "require_full_attention_layer_count": 1,
                    "require_attention_kv_active_layer_count": 1,
                },
                "nxi8_cache_cuda": {
                    "min_prefill_tokens_per_second_delta_pct": -100.0,
                    "min_decode_tokens_per_second_delta_pct": -100.0,
                    "min_prepare_wall_ms_delta_pct": -100.0,
                    "min_decode_wall_ms_delta_pct": -100.0,
                    "min_reported_generated_tokens_per_second_delta_pct": -100.0,
                    "min_end_to_end_generated_tokens_per_second_delta_pct": -100.0,
                    "min_wall_elapsed_ms_delta_pct": -100.0,
                    "require_quality_gate": True,
                    "require_int8_mainline_ready": True,
                    "require_layer_topology_consistent": True,
                    "require_execution_coverage_consistent": True,
                    "require_precision_policy_consistent": True,
                    "require_attention_qkv_source": "nxi8_cache_cuda",
                    "require_int8_ffn_source": "nxi8_cache_cuda",
                    "require_weight_execution_policy": "selective_int8_rowwise",
                    "require_activation_execution_policy": "selective_int8",
                    "require_attention_core_precision": "f32",
                    "require_kv_cache_precision": "f16",
                    "require_precision_policy_summary": (
                        "weights=selective_int8_rowwise;"
                        "activations=selective_int8;"
                        "attention_core=f32;"
                        "kv=f16"
                    ),
                    "require_attention_qkv_cache_used": True,
                    "require_int8_ffn_cache_used": True,
                    "require_attention_qkv_cache_path_present": True,
                    "require_int8_ffn_cache_path_present": True,
                    "require_cache_loaded_all_runs": True,
                    "require_cache_selection_kind": "cuda_session_layer_range",
                    "require_cache_tensor_count": CUDA_SESSION_CACHE_TENSOR_COUNT,
                    "require_cache_selected_tensor_count": CUDA_SESSION_CACHE_TENSOR_COUNT,
                    "require_execution_weights_fully_cache_backed": True,
                    "require_execution_weight_tensor_count": len(
                        session_greedy_decode_smoke.EXECUTION_WEIGHT_TENSOR_NAMES
                    ),
                    "require_execution_cache_backed_tensor_count": len(
                        session_greedy_decode_smoke.EXECUTION_WEIGHT_TENSOR_NAMES
                    ),
                    "require_execution_gguf_fallback_tensor_count": 0,
                    "min_execution_cache_coverage_ratio": 1.0,
                    "require_runner_profile_consistent": True,
                    "require_runner_cached_executor_count": RUNNER_EXECUTOR_COUNT,
                    "require_runner_executor_create_count": RUNNER_EXECUTOR_COUNT,
                    "require_runner_executor_hit_count": RUNNER_EXECUTOR_HITS_WITH_HYBRID_TIMING,
                    "require_runner_cached_int8_weight_count": RUNNER_INT8_WEIGHT_COUNT,
                    "require_runner_int8_weight_create_count": RUNNER_INT8_WEIGHT_COUNT,
                    "require_runner_int8_weight_hit_count": 0,
                    "require_bytes_per_element": 2,
                    "require_kv_bytes_total": 128,
                    "require_cache_selection_layer_start": 0,
                    "require_cache_selection_layer_count": 1,
                    "require_cache_selection_layer_end_exclusive": 1,
                    "require_layer_topology_consistent_row": True,
                    "require_layer_topology_signature": SINGLE_LAYER_TOPOLOGY_SIGNATURE,
                    "require_hybrid_layer_count": 0,
                    "require_full_attention_layer_count": 1,
                    "require_attention_kv_active_layer_count": 1,
                },
            },
        },
    }
    campaign_path.write_text(
        json.dumps(campaign, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    completed = subprocess.run(
        [
            "python3",
            str(campaign_script),
            str(binary),
            str(fixture),
            str(campaign_path),
            "--matrix-script",
            str(matrix_script),
            "--bench-script",
            str(bench_script),
            "--out-dir",
            str(out_dir),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(completed.stdout == "", completed.stdout)
    expect(completed.stderr == "", completed.stderr)

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    expect(payload["operation"] == "cuda_session_int8_campaign", "unexpected campaign operation")
    expect(
        payload["campaign_name"] == "fixture_cuda_session_int8_campaign",
        "unexpected campaign name",
    )
    matrix = payload.get("matrix")
    expect(isinstance(matrix, dict), "expected embedded matrix result")
    expect(
        matrix["operation"] == "cuda_session_int8_scoreboard_matrix",
        "unexpected matrix operation",
    )
    expect(matrix["baseline_case"] == "gguf_repacked_cuda", "unexpected baseline case")
    expect(matrix["case_count"] == 2, "unexpected case count")

    rows = matrix.get("rows")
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
        default_row["layer_topology_signature"] == SINGLE_LAYER_TOPOLOGY_SIGNATURE,
        "unexpected default topology signature",
    )
    expect(
        default_row["layer_topology_consistent"] is True,
        "expected default row topology consistency",
    )
    expect(int(default_row["hybrid_layer_count"]) == 0, "unexpected default hybrid count")
    expect(
        int(default_row["full_attention_layer_count"]) == 1,
        "unexpected default full-attention count",
    )
    expect(
        int(default_row["attention_kv_active_layer_count"]) == 1,
        "unexpected default kv-active count",
    )
    expect(
        default_row["execution_coverage_consistent"] is True,
        "expected default execution coverage consistency",
    )
    expect(
        default_row["runner_profile_consistent"] is True,
        "expected default runner profile consistency",
    )
    expect(
        int(default_row["runner_cached_executor_count"]) == RUNNER_EXECUTOR_COUNT,
        "unexpected default runner cached executor count",
    )
    expect(
        int(default_row["runner_cached_int8_weight_count"]) == RUNNER_INT8_WEIGHT_COUNT,
        "unexpected default runner cached INT8 weight count",
    )
    expect(int(default_row["bytes_per_element"]) == 2, "unexpected default kv bytes-per-element")
    expect(int(default_row["kv_bytes_total"]) == 128, "unexpected default kv bytes total")
    expect(
        default_row["precision_policy_consistent"] is True,
        "expected default precision-policy consistency",
    )
    for field, expected_value in precision_policy.items():
        expect(default_row[field] == expected_value, f"unexpected default row {field}")
    expect(
        default_row["execution_weights_fully_cache_backed_all_runs"] is False,
        "default row should not be execution-cache-backed",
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
        abs(float(default_row["execution_cache_coverage_ratio_avg"]) - default_expected_ratio)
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
        cached_row["attention_qkv_cache_path"] == str(explicit_cache_path),
        "unexpected cached attention cache path",
    )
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
        cached_row["layer_topology_signature"] == SINGLE_LAYER_TOPOLOGY_SIGNATURE,
        "unexpected cached topology signature",
    )
    expect(
        cached_row["layer_topology_consistent"] is True,
        "expected cached row topology consistency",
    )
    expect(int(cached_row["hybrid_layer_count"]) == 0, "unexpected cached hybrid count")
    expect(
        int(cached_row["full_attention_layer_count"]) == 1,
        "unexpected cached full-attention count",
    )
    expect(
        int(cached_row["attention_kv_active_layer_count"]) == 1,
        "unexpected cached kv-active count",
    )
    expect(
        cached_row["execution_coverage_consistent"] is True,
        "expected cached execution coverage consistency",
    )
    expect(
        cached_row["runner_profile_consistent"] is True,
        "expected cached runner profile consistency",
    )
    expect(
        int(cached_row["runner_cached_executor_count"]) == RUNNER_EXECUTOR_COUNT,
        "unexpected cached runner cached executor count",
    )
    expect(
        int(cached_row["runner_cached_int8_weight_count"]) == RUNNER_INT8_WEIGHT_COUNT,
        "unexpected cached runner cached INT8 weight count",
    )
    expect(int(cached_row["bytes_per_element"]) == 2, "unexpected cached kv bytes-per-element")
    expect(int(cached_row["kv_bytes_total"]) == 128, "unexpected cached kv bytes total")
    expect(
        cached_row["precision_policy_consistent"] is True,
        "expected cached precision-policy consistency",
    )
    for field, expected_value in precision_policy.items():
        expect(cached_row[field] == expected_value, f"unexpected cached row {field}")
    expect(
        cached_row["execution_weights_fully_cache_backed_all_runs"] is True,
        "cached row should be execution-cache-backed",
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
        abs(float(cached_row["execution_cache_coverage_ratio_avg"]) - cached_expected_ratio)
        < 1e-6,
        "unexpected cached execution coverage ratio",
    )

    cases = matrix.get("cases")
    expect(isinstance(cases, list) and len(cases) == 2, "expected two case entries")
    cases_by_name = {case["case_name"]: case for case in cases}
    expect(
        cases_by_name["gguf_repacked_cuda"]["prompt_file"] == str(prompt_path),
        "expected prompt-file evidence on default case",
    )
    expect(
        cases_by_name["gguf_repacked_cuda"]["shared_run_args"][:2]
        == ["--context-length", "4"],
        "expected shared run args evidence on default case",
    )
    expect(
        cases_by_name["nxi8_cache_cuda"]["quality_gate"]["passed_all_runs"] is True,
        "expected cached case to pass all runs",
    )
    cached_case_cache_profile = cases_by_name["nxi8_cache_cuda"].get("cache_profile")
    expect(
        isinstance(cached_case_cache_profile, dict),
        "expected cached case cache_profile",
    )
    expect(
        cached_case_cache_profile["persisted_int8_repack_cache_selection_kind"]
        == "cuda_session_layer_range",
        "unexpected cached case selection kind",
    )
    expect(
        int(cached_case_cache_profile["persisted_int8_repack_cache_tensor_count"])
        == CUDA_SESSION_CACHE_TENSOR_COUNT,
        "unexpected cached case tensor count",
    )
    expect(
        int(cached_case_cache_profile["persisted_int8_repack_cache_selected_tensor_count"])
        == CUDA_SESSION_CACHE_TENSOR_COUNT,
        "unexpected cached case selected tensor count",
    )
    expect(
        cases_by_name["nxi8_cache_cuda"]["quality_gate"]["int8_mainline_ready_all_runs"]
        is True,
        "expected cached case INT8 readiness",
    )
    expect(
        cases_by_name["gguf_repacked_cuda"]["quality_gate"]["precision_policy_consistent"]
        is True,
        "expected default case precision-policy consistency",
    )
    expect(
        cases_by_name["nxi8_cache_cuda"]["quality_gate"]["precision_policy_consistent"]
        is True,
        "expected cached case precision-policy consistency",
    )
    expect(
        cases_by_name["gguf_repacked_cuda"]["quality_gate"]["runner_profile_consistent"] is True,
        "expected default case stable runner profile",
    )
    expect(
        cases_by_name["nxi8_cache_cuda"]["quality_gate"]["runner_profile_consistent"] is True,
        "expected cached case stable runner profile",
    )
    expect(
        cases_by_name["gguf_repacked_cuda"]["quality_gate"]["execution_coverage_consistent"]
        is True,
        "expected default case stable execution coverage",
    )
    expect(
        cases_by_name["nxi8_cache_cuda"]["quality_gate"]["execution_coverage_consistent"]
        is True,
        "expected cached case stable execution coverage",
    )
    expect(
        cases_by_name["gguf_repacked_cuda"]["quality_gate"]["layer_topology_consistent"] is True,
        "expected default case stable topology",
    )
    expect(
        cases_by_name["nxi8_cache_cuda"]["quality_gate"]["layer_topology_consistent"] is True,
        "expected cached case stable topology",
    )
    expect(
        cases_by_name["gguf_repacked_cuda"]["source_profile"]["layer_topology"]["signature"]
        == SINGLE_LAYER_TOPOLOGY_SIGNATURE,
        "unexpected default case topology profile",
    )
    expect(
        cases_by_name["nxi8_cache_cuda"]["source_profile"]["layer_topology"]["signature"]
        == SINGLE_LAYER_TOPOLOGY_SIGNATURE,
        "unexpected cached case topology profile",
    )
    default_execution_coverage_profile = cases_by_name["gguf_repacked_cuda"].get(
        "execution_coverage_profile"
    )
    expect(
        isinstance(default_execution_coverage_profile, dict),
        "expected default case execution coverage profile",
    )
    expect(
        default_execution_coverage_profile["execution_weights_fully_cache_backed_all_runs"]
        is False,
        "default execution profile should show GGUF fallback",
    )
    expect(
        default_execution_coverage_profile["execution_weight_tensor_names"]
        == default_expected_all,
        "unexpected default execution profile tensor names",
    )
    expect(
        default_execution_coverage_profile["execution_cache_backed_tensor_names"]
        == default_expected_cache_backed,
        "unexpected default execution profile cache-backed names",
    )
    expect(
        default_execution_coverage_profile["execution_gguf_fallback_tensor_names"]
        == default_expected_gguf_fallback,
        "unexpected default execution profile fallback names",
    )
    cached_execution_coverage_profile = cases_by_name["nxi8_cache_cuda"].get(
        "execution_coverage_profile"
    )
    expect(
        isinstance(cached_execution_coverage_profile, dict),
        "expected cached case execution coverage profile",
    )
    expect(
        cached_execution_coverage_profile["execution_weights_fully_cache_backed_all_runs"]
        is True,
        "cached execution profile should be fully cache-backed",
    )
    expect(
        cached_execution_coverage_profile["execution_weight_tensor_names"]
        == cached_expected_all,
        "unexpected cached execution profile tensor names",
    )
    expect(
        cached_execution_coverage_profile["execution_cache_backed_tensor_names"]
        == cached_expected_cache_backed,
        "unexpected cached execution profile cache-backed names",
    )
    expect(
        cached_execution_coverage_profile["execution_gguf_fallback_tensor_names"]
        == cached_expected_gguf_fallback,
        "unexpected cached execution profile fallback names",
    )

    gate = payload.get("gate")
    expect(isinstance(gate, dict), "expected gate summary")
    expect(gate["check_count"] >= 18, "expected multiple gate checks")
    expect(gate["failed_check_count"] == 0, "expected passing gate")
    expect(gate["passed_all_checks"] is True, "expected passing campaign gate")
    checks = gate.get("checks")
    expect(isinstance(checks, list) and len(checks) > 0, "expected gate check details")
    topology_checks = [
        check
        for check in checks
        if check.get("metric")
        in {
            "layer_topology_consistent",
            "require_layer_topology_consistent",
            "require_layer_topology_consistent_row",
            "require_layer_topology_signature",
            "require_hybrid_layer_count",
            "require_full_attention_layer_count",
            "require_attention_kv_active_layer_count",
        }
    ]
    expect(topology_checks, "expected explicit topology gate checks")
    expect(
        all(check["passed"] is True for check in topology_checks),
        "expected topology gate checks to pass",
    )
    execution_checks = [
        check
        for check in checks
        if check.get("metric")
        in {
            "precision_policy_consistent",
            "require_precision_policy_consistent",
            "require_weight_execution_policy",
            "require_activation_execution_policy",
            "require_attention_core_precision",
            "require_kv_cache_precision",
            "require_precision_policy_summary",
            "execution_coverage_consistent",
            "require_execution_coverage_consistent",
            "require_execution_weights_fully_cache_backed",
            "require_execution_weight_tensor_count",
            "require_execution_cache_backed_tensor_count",
            "require_execution_gguf_fallback_tensor_count",
            "min_execution_cache_coverage_ratio",
            "require_bytes_per_element",
            "require_kv_bytes_total",
        }
    ]
    expect(execution_checks, "expected explicit execution coverage gate checks")
    expect(
        all(check["passed"] is True for check in execution_checks),
        "expected execution coverage gate checks to pass",
    )
    runner_checks = [
        check
        for check in checks
        if check.get("metric")
        in {
            "runner_profile_consistent",
            "require_runner_profile_consistent",
            "require_runner_cached_executor_count",
            "require_runner_executor_create_count",
            "require_runner_executor_hit_count",
            "require_runner_cached_int8_weight_count",
            "require_runner_int8_weight_create_count",
            "require_runner_int8_weight_hit_count",
        }
    ]
    expect(runner_checks, "expected explicit runner-profile gate checks")
    expect(
        all(check["passed"] is True for check in runner_checks),
        "expected runner-profile gate checks to pass",
    )

    expect((out_dir / "campaign.input.json").exists(), "missing campaign input copy")
    expect((out_dir / "matrix_scenarios.json").exists(), "missing matrix scenarios")
    expect((out_dir / "matrix.json").exists(), "missing matrix json")
    expect((out_dir / "matrix.md").exists(), "missing matrix markdown")

    markdown = out_md.read_text(encoding="utf-8")
    expect("# Cubulate CUDA Session INT8 Campaign" in markdown, "missing markdown title")
    expect("## Cubulate Matrix" in markdown, "missing matrix section")
    expect("## Gate" in markdown, "missing gate section")
    expect("gguf_repacked_cuda" in markdown, "missing default campaign row")
    expect("nxi8_cache_cuda" in markdown, "missing cached campaign row")
    expect("cache kind" in markdown, "missing cache kind column")
    expect("runner w8 cache" in markdown, "missing runner INT8 weight column")
    expect("kv bpe" in markdown, "missing kv bpe column")
    expect("kv bytes" in markdown, "missing kv bytes column")
    expect("exec cov" in markdown, "missing execution coverage column")
    expect("cuda_session_layer_range" in markdown, "missing cached selection kind")
    expect(SINGLE_LAYER_TOPOLOGY_SIGNATURE in markdown, "missing topology campaign evidence")

    for path in (
        default_cache_path,
        explicit_cache_path,
        prompt_path,
        campaign_path,
        fixture,
    ):
        path.unlink(missing_ok=True)
    shutil.rmtree(out_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"cubulate cuda session int8 campaign smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
