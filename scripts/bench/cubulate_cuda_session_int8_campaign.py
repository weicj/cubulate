#!/usr/bin/env python3
"""Run a reproducible Cubulate CUDA session INT8 benchmark campaign."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    expect(isinstance(data, dict), f"{path} must contain a JSON object")
    return data


def numeric(value: Any, label: str) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    raise RuntimeError(f"expected numeric value for {label}")


def maybe_numeric(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def fmt(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.4g}"


def normalize_campaign(config: dict[str, Any]) -> dict[str, Any]:
    name = config.get("name", "nexallm_cuda_session_int8_campaign")
    expect(isinstance(name, str) and name, "campaign name must be a non-empty string")
    notes = config.get("notes", "")
    expect(isinstance(notes, str), "campaign notes must be a string when present")

    matrix = config.get("matrix")
    expect(isinstance(matrix, dict), "campaign must define a matrix object")
    cases = matrix.get("cases")
    expect(isinstance(cases, list) and cases, "campaign matrix must define non-empty cases")
    if "repeat" in matrix:
        expect(
            isinstance(matrix["repeat"], int) and matrix["repeat"] > 0,
            "campaign matrix repeat must be a positive integer",
        )
    if "baseline_case" in matrix:
        expect(
            isinstance(matrix["baseline_case"], str) and matrix["baseline_case"],
            "campaign matrix baseline_case must be a non-empty string",
        )

    expectations = config.get("expectations", {})
    expect(isinstance(expectations, dict), "expectations must be an object when present")
    required_case_names = expectations.get("required_case_names", [])
    expect(isinstance(required_case_names, list), "required_case_names must be a list")
    for index, item in enumerate(required_case_names):
        expect(
            isinstance(item, str) and item,
            f"required_case_names[{index}] must be a non-empty string",
        )
    case_thresholds = expectations.get("case_thresholds", {})
    expect(isinstance(case_thresholds, dict), "case_thresholds must be an object when present")
    for case_name, thresholds in case_thresholds.items():
        expect(isinstance(case_name, str) and case_name, "case_thresholds keys must be non-empty strings")
        expect(isinstance(thresholds, dict), f"case_thresholds.{case_name} must be an object")

    return {
        "name": name,
        "notes": notes,
        "matrix": matrix,
        "expectations": expectations,
    }


def add_check(
    checks: list[dict[str, Any]],
    passed: bool,
    kind: str,
    target: str,
    metric: str,
    expected: Any,
    actual: Any,
    details: str,
) -> None:
    checks.append(
        {
            "passed": passed,
            "kind": kind,
            "target": target,
            "metric": metric,
            "expected": expected,
            "actual": actual,
            "details": details,
        }
    )


def evaluate_expectations(expectations: dict[str, Any], matrix_result: dict[str, Any]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    rows = matrix_result.get("rows", [])
    cases = matrix_result.get("cases", [])
    expect(isinstance(rows, list), "matrix rows must be a list")
    expect(isinstance(cases, list), "matrix cases must be a list")
    rows_by_name = {
        row["case_name"]: row for row in rows if isinstance(row, dict) and isinstance(row.get("case_name"), str)
    }
    cases_by_name = {
        case["case_name"]: case
        for case in cases
        if isinstance(case, dict) and isinstance(case.get("case_name"), str)
    }

    for case_name in expectations.get("required_case_names", []):
        add_check(
            checks,
            case_name in rows_by_name,
            "required_case",
            case_name,
            "presence",
            True,
            case_name in rows_by_name,
            "required matrix case must be present",
        )

    if expectations.get("require_quality_gate_all_cases") is True:
        for case_name, case in cases_by_name.items():
            passed = case.get("quality_gate", {}).get("passed_all_runs") is True
            add_check(
                checks,
                passed,
                "matrix_quality_gate",
                case_name,
                "passed_all_runs",
                True,
                case.get("quality_gate", {}).get("passed_all_runs"),
                "all matrix cases must pass quality gate",
            )

    if expectations.get("require_int8_mainline_ready_all_cases") is True:
        for case_name, case in cases_by_name.items():
            passed = case.get("quality_gate", {}).get("int8_mainline_ready_all_runs") is True
            add_check(
                checks,
                passed,
                "matrix_int8_mainline_gate",
                case_name,
                "int8_mainline_ready_all_runs",
                True,
                case.get("quality_gate", {}).get("int8_mainline_ready_all_runs"),
                "all matrix cases must stay on the current GPU INT8 mainline",
            )

    if expectations.get("require_layer_profiles_consistent_all_cases") is True:
        for case_name, case in cases_by_name.items():
            passed = case.get("quality_gate", {}).get("layer_profiles_consistent") is True
            add_check(
                checks,
                passed,
                "matrix_layer_profile_gate",
                case_name,
                "layer_profiles_consistent",
                True,
                case.get("quality_gate", {}).get("layer_profiles_consistent"),
                "all matrix cases must keep stable per-layer source profiles across runs",
            )

    if expectations.get("require_layer_topology_consistent_all_cases") is True:
        for case_name, case in cases_by_name.items():
            passed = case.get("quality_gate", {}).get("layer_topology_consistent") is True
            add_check(
                checks,
                passed,
                "matrix_layer_topology_gate",
                case_name,
                "layer_topology_consistent",
                True,
                case.get("quality_gate", {}).get("layer_topology_consistent"),
                "all matrix cases must keep stable hybrid/full-attention topology across runs",
            )

    if expectations.get("require_execution_coverage_consistent_all_cases") is True:
        for case_name, case in cases_by_name.items():
            passed = case.get("quality_gate", {}).get("execution_coverage_consistent") is True
            add_check(
                checks,
                passed,
                "matrix_execution_coverage_gate",
                case_name,
                "execution_coverage_consistent",
                True,
                case.get("quality_gate", {}).get("execution_coverage_consistent"),
                "all matrix cases must keep stable execution coverage across runs",
            )

    if expectations.get("require_runner_profile_consistent_all_cases") is True:
        for case_name, case in cases_by_name.items():
            passed = case.get("quality_gate", {}).get("runner_profile_consistent") is True
            add_check(
                checks,
                passed,
                "matrix_runner_profile_gate",
                case_name,
                "runner_profile_consistent",
                True,
                case.get("quality_gate", {}).get("runner_profile_consistent"),
                "all matrix cases must keep stable runner cache profiles across runs",
            )

    if expectations.get("require_precision_policy_consistent_all_cases") is True:
        for case_name, case in cases_by_name.items():
            passed = case.get("quality_gate", {}).get("precision_policy_consistent") is True
            add_check(
                checks,
                passed,
                "matrix_precision_policy_gate",
                case_name,
                "precision_policy_consistent",
                True,
                case.get("quality_gate", {}).get("precision_policy_consistent"),
                "all matrix cases must keep one explicit precision policy across runs",
            )

    for case_name, thresholds in expectations.get("case_thresholds", {}).items():
        expect(isinstance(thresholds, dict), f"case_thresholds.{case_name} must be an object")
        row = rows_by_name.get(case_name)
        case = cases_by_name.get(case_name)
        add_check(
            checks,
            row is not None and case is not None,
            "case_threshold",
            case_name,
            "presence",
            True,
            row is not None and case is not None,
            "case thresholds require the named case to exist",
        )
        if row is None or case is None:
            continue

        numeric_threshold_map = {
            "min_prefill_tokens_per_second": (
                "prefill_tokens_per_second_avg",
                ">=",
            ),
            "min_decode_tokens_per_second": (
                "decode_tokens_per_second_avg",
                ">=",
            ),
            "min_reported_generated_tokens_per_second": (
                "reported_generated_tokens_per_second_avg",
                ">=",
            ),
            "min_end_to_end_generated_tokens_per_second": (
                "end_to_end_generated_tokens_per_second_avg",
                ">=",
            ),
            "max_prepare_wall_ms": ("prepare_wall_ms_avg", "<="),
            "max_decode_wall_ms": ("decode_wall_ms_avg", "<="),
            "max_wall_elapsed_ms": ("wall_elapsed_ms_avg", "<="),
            "min_prepare_wall_ms_delta_pct": ("prepare_wall_ms_delta_pct", ">="),
            "min_decode_wall_ms_delta_pct": ("decode_wall_ms_delta_pct", ">="),
            "min_prefill_tokens_per_second_delta_pct": (
                "prefill_tokens_per_second_delta_pct",
                ">=",
            ),
            "min_decode_tokens_per_second_delta_pct": (
                "decode_tokens_per_second_delta_pct",
                ">=",
            ),
            "min_reported_generated_tokens_per_second_delta_pct": (
                "reported_generated_tokens_per_second_delta_pct",
                ">=",
            ),
            "min_end_to_end_generated_tokens_per_second_delta_pct": (
                "end_to_end_generated_tokens_per_second_delta_pct",
                ">=",
            ),
            "min_wall_elapsed_ms_delta_pct": ("wall_elapsed_ms_delta_pct", ">="),
            "min_execution_cache_coverage_ratio": (
                "execution_cache_coverage_ratio_avg",
                ">=",
            ),
        }
        for key, (row_key, relation) in numeric_threshold_map.items():
            if key not in thresholds:
                continue
            expected_value = numeric(thresholds[key], f"{case_name}.{key}")
            actual = maybe_numeric(row.get(row_key))
            if relation == ">=":
                passed = actual is not None and actual >= expected_value
            else:
                passed = actual is not None and actual <= expected_value
            add_check(
                checks,
                passed,
                "case_threshold",
                case_name,
                key,
                expected_value,
                actual,
                f"case metric {row_key} must satisfy {relation} threshold",
            )

        bool_gate_threshold_map = {
            "require_quality_gate": "passed_all_runs",
            "require_int8_mainline_ready": "int8_mainline_ready_all_runs",
            "require_layer_profiles_consistent": "layer_profiles_consistent",
            "require_layer_topology_consistent": "layer_topology_consistent",
            "require_execution_coverage_consistent": "execution_coverage_consistent",
            "require_runner_profile_consistent": "runner_profile_consistent",
            "require_precision_policy_consistent": "precision_policy_consistent",
        }
        for key, gate_key in bool_gate_threshold_map.items():
            if key not in thresholds:
                continue
            expect(
                isinstance(thresholds[key], bool),
                f"{case_name}.{key} must be boolean",
            )
            actual = case.get("quality_gate", {}).get(gate_key)
            expected_value = thresholds[key]
            add_check(
                checks,
                actual is expected_value,
                "case_threshold",
                case_name,
                key,
                expected_value,
                actual,
                f"case quality gate {gate_key} must match requested expectation",
            )

        string_row_threshold_map = {
            "require_attention_qkv_source": "attention_qkv_source",
            "require_int8_ffn_source": "int8_ffn_source",
            "require_layer_topology_signature": "layer_topology_signature",
            "require_cache_selection_kind": "cache_selection_kind",
            "require_weight_execution_policy": "weight_execution_policy",
            "require_activation_execution_policy": "activation_execution_policy",
            "require_attention_core_precision": "attention_core_precision",
            "require_kv_cache_precision": "kv_cache_precision",
            "require_precision_policy_summary": "precision_policy_summary",
        }
        for key, row_key in string_row_threshold_map.items():
            if key not in thresholds:
                continue
            expect(
                isinstance(thresholds[key], str) and thresholds[key],
                f"{case_name}.{key} must be a non-empty string",
            )
            actual = row.get(row_key)
            expected_value = thresholds[key]
            add_check(
                checks,
                actual == expected_value,
                "case_threshold",
                case_name,
                key,
                expected_value,
                actual,
                f"case row field {row_key} must match requested source identity",
            )

        bool_row_threshold_map = {
            "require_attention_qkv_cache_used": "attention_qkv_cache_used",
            "require_int8_ffn_cache_used": "int8_ffn_cache_used",
            "require_layer_topology_consistent_row": "layer_topology_consistent",
            "require_cache_loaded_all_runs": "cache_loaded_all_runs",
            "require_execution_weights_fully_cache_backed": (
                "execution_weights_fully_cache_backed_all_runs"
            ),
        }
        for key, row_key in bool_row_threshold_map.items():
            if key not in thresholds:
                continue
            expect(
                isinstance(thresholds[key], bool),
                f"{case_name}.{key} must be boolean",
            )
            actual = row.get(row_key)
            expected_value = thresholds[key]
            add_check(
                checks,
                actual is expected_value,
                "case_threshold",
                case_name,
                key,
                expected_value,
                actual,
                f"case row field {row_key} must match requested cache-usage expectation",
            )

        derived_bool_row_threshold_map = {
            "require_runner_cached_int8_weight_count_positive": (
                lambda current_row: isinstance(
                    current_row.get("runner_cached_int8_weight_count"), (int, float)
                )
                and int(current_row["runner_cached_int8_weight_count"]) > 0
            ),
            "require_runner_int8_weight_create_matches_cached_count": (
                lambda current_row: isinstance(
                    current_row.get("runner_cached_int8_weight_count"), (int, float)
                )
                and isinstance(
                    current_row.get("runner_int8_weight_create_count"), (int, float)
                )
                and int(current_row["runner_int8_weight_create_count"])
                == int(current_row["runner_cached_int8_weight_count"])
            ),
        }
        for key, predicate in derived_bool_row_threshold_map.items():
            if key not in thresholds:
                continue
            expect(
                isinstance(thresholds[key], bool),
                f"{case_name}.{key} must be boolean",
            )
            actual = predicate(row)
            expected_value = thresholds[key]
            add_check(
                checks,
                actual is expected_value,
                "case_threshold",
                case_name,
                key,
                expected_value,
                actual,
                f"case row must satisfy requested derived runner profile invariant {key}",
            )

        path_presence_threshold_map = {
            "require_attention_qkv_cache_path_present": "attention_qkv_cache_path",
            "require_int8_ffn_cache_path_present": "int8_ffn_cache_path",
        }
        for key, row_key in path_presence_threshold_map.items():
            if key not in thresholds:
                continue
            expect(
                isinstance(thresholds[key], bool),
                f"{case_name}.{key} must be boolean",
            )
            actual = row.get(row_key) is not None
            expected_value = thresholds[key]
            add_check(
                checks,
                actual is expected_value,
                "case_threshold",
                case_name,
                key,
                expected_value,
                actual,
                f"case row field {row_key} presence must match requested expectation",
            )

        integer_row_threshold_map = {
            "require_hybrid_layer_count": "hybrid_layer_count",
            "require_full_attention_layer_count": "full_attention_layer_count",
            "require_attention_kv_active_layer_count": "attention_kv_active_layer_count",
            "require_bytes_per_element": "bytes_per_element",
            "require_kv_bytes_total": "kv_bytes_total",
            "require_cache_tensor_count": "cache_tensor_count",
            "require_cache_selected_tensor_count": "cache_selected_tensor_count",
            "require_cache_output_bytes": "cache_output_bytes",
            "require_cache_selection_layer_start": "cache_selection_layer_start",
            "require_cache_selection_layer_count": "cache_selection_layer_count",
            "require_cache_selection_layer_end_exclusive": "cache_selection_layer_end_exclusive",
            "require_execution_weight_tensor_count": "execution_weight_tensor_count",
            "require_execution_cache_backed_tensor_count": (
                "execution_cache_backed_tensor_count"
            ),
            "require_execution_gguf_fallback_tensor_count": (
                "execution_gguf_fallback_tensor_count"
            ),
            "require_runner_cached_executor_count": "runner_cached_executor_count",
            "require_runner_executor_create_count": "runner_executor_create_count",
            "require_runner_executor_hit_count": "runner_executor_hit_count",
            "require_runner_cached_int8_weight_count": "runner_cached_int8_weight_count",
            "require_runner_int8_weight_create_count": "runner_int8_weight_create_count",
            "require_runner_int8_weight_hit_count": "runner_int8_weight_hit_count",
        }
        for key, row_key in integer_row_threshold_map.items():
            if key not in thresholds:
                continue
            expected_value = int(numeric(thresholds[key], f"{case_name}.{key}"))
            actual = row.get(row_key)
            passed = isinstance(actual, (int, float)) and int(actual) == expected_value
            add_check(
                checks,
                passed,
                "case_threshold",
                case_name,
                key,
                expected_value,
                actual,
                f"case row field {row_key} must match requested topology count",
            )

    passed_check_count = sum(1 for check in checks if check["passed"] is True)
    return {
        "check_count": len(checks),
        "passed_check_count": passed_check_count,
        "failed_check_count": len(checks) - passed_check_count,
        "passed_all_checks": all(check["passed"] is True for check in checks),
        "checks": checks,
    }


def write_markdown(
    result: dict[str, Any],
    matrix_result: dict[str, Any],
    gate: dict[str, Any],
    out: Path,
) -> None:
    lines = [
        f"# Cubulate CUDA Session INT8 Campaign - {result['campaign_name']}",
        "",
        f"- model: `{result['model']['path']}`",
        f"- baseline case: `{matrix_result['baseline_case']}`",
        f"- matrix case count: `{matrix_result['case_count']}`",
        f"- gate: `{gate['passed_check_count']}/{gate['check_count']}` checks passed",
    ]
    notes = result.get("notes")
    if isinstance(notes, str) and notes:
        lines.append(f"- notes: {notes}")
    lines.extend(
        [
            "",
            "## Cubulate Matrix",
            "",
            "| case | attention src | attention cache | ffn src | ffn cache | cache kind | cache tensors | cache bytes | runner exec | runner exec hit | runner w8 cache | runner w8 create | runner w8 hit | kv bpe | kv bytes | kv prec | attn core | w policy | act policy | policy | exec full-cache | exec cov | exec cache | exec fallback | prepare ms | decode ms | prefill tok/s | decode tok/s | generated tok/s | e2e generated tok/s | passed | int8-ready |",
            "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for row in matrix_result.get("rows", []):
        lines.append(
            f"| {row['case_name']} | {row['attention_qkv_source']} | {row['attention_qkv_cache_used']} | "
            f"{row['int8_ffn_source']} | {row['int8_ffn_cache_used']} | "
            f"{row.get('cache_selection_kind')} | {fmt(maybe_numeric(row.get('cache_tensor_count')))} | "
            f"{fmt(maybe_numeric(row.get('cache_output_bytes')))} | "
            f"{fmt(maybe_numeric(row.get('runner_cached_executor_count')))} | "
            f"{fmt(maybe_numeric(row.get('runner_executor_hit_count')))} | "
            f"{fmt(maybe_numeric(row.get('runner_cached_int8_weight_count')))} | "
            f"{fmt(maybe_numeric(row.get('runner_int8_weight_create_count')))} | "
            f"{fmt(maybe_numeric(row.get('runner_int8_weight_hit_count')))} | "
            f"{fmt(maybe_numeric(row.get('bytes_per_element')))} | "
            f"{fmt(maybe_numeric(row.get('kv_bytes_total')))} | "
            f"{row.get('kv_cache_precision')} | "
            f"{row.get('attention_core_precision')} | "
            f"{row.get('weight_execution_policy')} | "
            f"{row.get('activation_execution_policy')} | "
            f"{row.get('precision_policy_summary')} | "
            f"{row.get('execution_weights_fully_cache_backed_all_runs')} | "
            f"{fmt(maybe_numeric(row.get('execution_cache_coverage_ratio_avg')))} | "
            f"{fmt(maybe_numeric(row.get('execution_cache_backed_tensor_count')))} | "
            f"{fmt(maybe_numeric(row.get('execution_gguf_fallback_tensor_count')))} | "
            f"{fmt(maybe_numeric(row.get('prepare_wall_ms_avg')))} | "
            f"{fmt(maybe_numeric(row.get('decode_wall_ms_avg')))} | "
            f"{fmt(maybe_numeric(row.get('prefill_tokens_per_second_avg')))} | "
            f"{fmt(maybe_numeric(row.get('decode_tokens_per_second_avg')))} | "
            f"{fmt(maybe_numeric(row.get('reported_generated_tokens_per_second_avg')))} | "
            f"{fmt(maybe_numeric(row.get('end_to_end_generated_tokens_per_second_avg')))} | "
            f"{row.get('passed_all_runs')} | {row.get('int8_mainline_ready_all_runs')} |"
        )

    lines.extend(
        [
            "",
            "## Gate",
            "",
            f"- passed_all_checks: `{gate['passed_all_checks']}`",
            f"- passed/failed: `{gate['passed_check_count']}` / `{gate['failed_check_count']}`",
        ]
    )
    for check in gate.get("checks", []):
        lines.append(
            f"- `{check['kind']}` `{check['target']}` `{check['metric']}`: "
            f"`actual={check['actual']}` `expected={check['expected']}` `passed={check['passed']}`"
        )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--matrix-script", type=Path)
    parser.add_argument("--bench-script", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--out-md", type=Path)
    args = parser.parse_args()

    matrix_script = args.matrix_script
    if matrix_script is None:
        matrix_script = Path(__file__).with_name("cubulate_cuda_session_int8_scoreboard_matrix.py")
    expect(matrix_script.exists(), f"matrix script does not exist: {matrix_script}")
    if args.bench_script is not None:
        expect(args.bench_script.exists(), f"bench script does not exist: {args.bench_script}")

    config = normalize_campaign(load_json(args.campaign))
    out_dir = args.out_dir
    if out_dir is None:
        out_dir = args.campaign.with_suffix(".campaign")
    out_dir.mkdir(parents=True, exist_ok=True)

    scenario_path = out_dir / "matrix_scenarios.json"
    matrix_json_path = out_dir / "matrix.json"
    matrix_md_path = out_dir / "matrix.md"
    out_json = args.out_json or (out_dir / "campaign.json")
    out_md = args.out_md or (out_dir / "campaign.md")
    input_copy_path = out_dir / "campaign.input.json"

    matrix_config = {
        key: value
        for key, value in config["matrix"].items()
        if key in {"baseline_case", "repeat", "cases", "shared_run_args", "prompt_file"}
    }
    scenario_path.write_text(
        json.dumps(matrix_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    input_copy_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    matrix_command = [
        "python3",
        str(matrix_script),
        str(args.binary),
        str(args.model),
        str(scenario_path),
        "--out-json",
        str(matrix_json_path),
        "--out-md",
        str(matrix_md_path),
    ]
    if args.bench_script is not None:
        matrix_command.extend(["--bench-script", str(args.bench_script)])
    completed = subprocess.run(
        matrix_command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(completed.stdout == "", completed.stdout)
    expect(completed.stderr == "", completed.stderr)

    matrix_result = load_json(matrix_json_path)
    gate = evaluate_expectations(config["expectations"], matrix_result)
    result = {
        "engine": "Cubulate",
        "operation": "cuda_session_int8_campaign",
        "binary": str(args.binary),
        "model": {
            "path": str(args.model),
            "name": args.model.name,
        },
        "campaign_file": str(args.campaign),
        "campaign_name": config["name"],
        "notes": config["notes"],
        "out_dir": str(out_dir),
        "artifacts": {
            "campaign_input": str(input_copy_path),
            "matrix_scenarios": str(scenario_path),
            "matrix_json": str(matrix_json_path),
            "matrix_markdown": str(matrix_md_path),
            "campaign_json": str(out_json),
            "campaign_markdown": str(out_md),
        },
        "commands": {
            "matrix": matrix_command,
        },
        "matrix": matrix_result,
        "gate": gate,
    }

    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(result, matrix_result, gate, out_md)
    if args.out_json is None:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if gate["passed_all_checks"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"cubulate cuda session int8 campaign failed: {error}", file=sys.stderr)
        raise SystemExit(2)
