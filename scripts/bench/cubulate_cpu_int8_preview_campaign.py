#!/usr/bin/env python3
"""Run a reproducible Cubulate CPU INT8 preview benchmark campaign."""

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


def delta_pct(value: float | None, base: float | None, higher_is_better: bool = True) -> float | None:
    if value is None or base in (None, 0):
        return None
    raw = (value - base) / base * 100.0
    return raw if higher_is_better else -raw


def fmt(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.4g}"


def fmt_pct(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:+.2f}%"


def normalize_campaign(config: dict[str, Any]) -> dict[str, Any]:
    name = config.get("name", "nexallm_cpu_int8_preview_campaign")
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

    comparison = config.get("llamacpp_comparison")
    if comparison is None:
        normalized_comparison = None
    else:
        expect(isinstance(comparison, dict), "llamacpp_comparison must be an object")
        case_name = comparison.get("case_name")
        if case_name is not None:
            expect(
                isinstance(case_name, str) and case_name,
                "llamacpp_comparison.case_name must be a non-empty string",
            )
        summaries = comparison.get("summaries", [])
        expect(isinstance(summaries, list), "llamacpp_comparison.summaries must be a list")
        normalized_summaries: list[dict[str, str]] = []
        for index, item in enumerate(summaries):
            expect(isinstance(item, dict), f"llamacpp_comparison.summaries[{index}] must be an object")
            summary_name = item.get("name")
            expect(
                isinstance(summary_name, str) and summary_name,
                f"llamacpp_comparison.summaries[{index}].name must be a non-empty string",
            )
            summary_path = item.get("path")
            expect(
                isinstance(summary_path, str) and summary_path,
                f"llamacpp_comparison.summaries[{index}].path must be a non-empty string",
            )
            normalized_summaries.append({"name": summary_name, "path": summary_path})
        normalized_comparison = {
            "case_name": case_name,
            "summaries": normalized_summaries,
        }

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
    comparison_thresholds = expectations.get("llamacpp_comparisons", [])
    expect(isinstance(comparison_thresholds, list), "llamacpp_comparisons must be a list when present")

    for case_name, thresholds in case_thresholds.items():
        expect(isinstance(case_name, str) and case_name, "case_thresholds keys must be non-empty strings")
        expect(isinstance(thresholds, dict), f"case_thresholds.{case_name} must be an object")
    for index, threshold in enumerate(comparison_thresholds):
        expect(isinstance(threshold, dict), f"llamacpp_comparisons[{index}] must be an object")

    return {
        "name": name,
        "notes": notes,
        "matrix": matrix,
        "llamacpp_comparison": normalized_comparison,
        "expectations": expectations,
    }


def metric_from_llamacpp(summary: dict[str, Any], key: str) -> float | None:
    value = summary.get("summary", {}).get(key, {}).get("median")
    return maybe_numeric(value)


def build_llamacpp_comparison_rows(
    compare_case: str,
    matrix_rows_by_name: dict[str, dict[str, Any]],
    summaries: list[dict[str, str]],
) -> list[dict[str, Any]]:
    row = matrix_rows_by_name.get(compare_case)
    expect(row is not None, f"matrix case not found for llama.cpp comparison: {compare_case}")
    nexallm_prefill = maybe_numeric(row.get("prefill_tokens_per_second_avg"))
    nexallm_decode = maybe_numeric(row.get("decode_tokens_per_second_avg"))
    nexallm_wall_s = None
    wall_ms = maybe_numeric(row.get("wall_elapsed_ms_avg"))
    if wall_ms is not None:
        nexallm_wall_s = wall_ms / 1000.0

    rows: list[dict[str, Any]] = []
    for item in summaries:
        path = Path(item["path"])
        summary = load_json(path)
        llama_prefill = metric_from_llamacpp(summary, "prompt_tps")
        llama_decode = metric_from_llamacpp(summary, "decode_tps")
        llama_wall_s = metric_from_llamacpp(summary, "wall_s")
        rows.append(
            {
                "summary_name": item["name"],
                "summary_path": str(path),
                "case_name": compare_case,
                "nexallm_prefill_tokens_per_second_avg": nexallm_prefill,
                "llamacpp_prompt_tokens_per_second_median": llama_prefill,
                "prefill_delta_pct": delta_pct(nexallm_prefill, llama_prefill, True),
                "nexallm_decode_tokens_per_second_avg": nexallm_decode,
                "llamacpp_decode_tokens_per_second_median": llama_decode,
                "decode_delta_pct": delta_pct(nexallm_decode, llama_decode, True),
                "nexallm_wall_elapsed_s_avg": nexallm_wall_s,
                "llamacpp_wall_s_median": llama_wall_s,
                "wall_delta_pct": delta_pct(nexallm_wall_s, llama_wall_s, False),
                "llamacpp_log_scan_patterns": summary.get("log_scan", {}).get("patterns", {}),
            }
        )
    return rows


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


def evaluate_expectations(
    expectations: dict[str, Any],
    matrix_result: dict[str, Any],
    comparison_rows: list[dict[str, Any]],
) -> dict[str, Any]:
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

    if expectations.get("require_cache_backed_all_cases") is True:
        for case_name, case in cases_by_name.items():
            passed = case.get("quality_gate", {}).get("cache_backed_all_runs") is True
            add_check(
                checks,
                passed,
                "matrix_cache_gate",
                case_name,
                "cache_backed_all_runs",
                True,
                case.get("quality_gate", {}).get("cache_backed_all_runs"),
                "all matrix cases must stay fully cache-backed",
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

        threshold_map = {
            "min_prefill_tokens_per_second": ("prefill_tokens_per_second_avg", ">="),
            "min_decode_tokens_per_second": ("decode_tokens_per_second_avg", ">="),
            "min_generated_tokens_per_second": ("generated_tokens_per_second_avg", ">="),
            "max_wall_elapsed_ms": ("wall_elapsed_ms_avg", "<="),
        }
        for key, (row_key, relation) in threshold_map.items():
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

        if "require_quality_gate" in thresholds:
            expect(
                isinstance(thresholds["require_quality_gate"], bool),
                f"{case_name}.require_quality_gate must be boolean",
            )
            actual = case.get("quality_gate", {}).get("passed_all_runs")
            expected_value = thresholds["require_quality_gate"]
            add_check(
                checks,
                actual is expected_value,
                "case_threshold",
                case_name,
                "require_quality_gate",
                expected_value,
                actual,
                "case quality gate must match requested expectation",
            )

        if "require_cache_backed" in thresholds:
            expect(
                isinstance(thresholds["require_cache_backed"], bool),
                f"{case_name}.require_cache_backed must be boolean",
            )
            actual = case.get("quality_gate", {}).get("cache_backed_all_runs")
            expected_value = thresholds["require_cache_backed"]
            add_check(
                checks,
                actual is expected_value,
                "case_threshold",
                case_name,
                "require_cache_backed",
                expected_value,
                actual,
                "case cache-backed gate must match requested expectation",
            )

    comparison_lookup = {
        (row["summary_name"], row["case_name"]): row
        for row in comparison_rows
        if isinstance(row, dict)
        and isinstance(row.get("summary_name"), str)
        and isinstance(row.get("case_name"), str)
    }
    for index, threshold in enumerate(expectations.get("llamacpp_comparisons", [])):
        summary_name = threshold.get("summary_name")
        expect(
            isinstance(summary_name, str) and summary_name,
            f"llamacpp_comparisons[{index}].summary_name must be a non-empty string",
        )
        case_name = threshold.get("case_name", matrix_result.get("baseline_case"))
        expect(
            isinstance(case_name, str) and case_name,
            f"llamacpp_comparisons[{index}].case_name must be a non-empty string when present",
        )
        row = comparison_lookup.get((summary_name, case_name))
        add_check(
            checks,
            row is not None,
            "llamacpp_comparison",
            f"{case_name}:{summary_name}",
            "presence",
            True,
            row is not None,
            "llama.cpp comparison row must be present",
        )
        if row is None:
            continue
        for key, row_key in (
            ("min_prefill_delta_pct", "prefill_delta_pct"),
            ("min_decode_delta_pct", "decode_delta_pct"),
            ("min_wall_delta_pct", "wall_delta_pct"),
        ):
            if key not in threshold:
                continue
            expected_value = numeric(threshold[key], f"llamacpp_comparisons[{index}].{key}")
            actual = maybe_numeric(row.get(row_key))
            passed = actual is not None and actual >= expected_value
            add_check(
                checks,
                passed,
                "llamacpp_comparison",
                f"{case_name}:{summary_name}",
                key,
                expected_value,
                actual,
                f"comparison metric {row_key} must stay above the requested floor",
            )

    passed_check_count = sum(1 for check in checks if check["passed"] is True)
    result = {
        "check_count": len(checks),
        "passed_check_count": passed_check_count,
        "failed_check_count": len(checks) - passed_check_count,
        "passed_all_checks": all(check["passed"] is True for check in checks),
        "checks": checks,
    }
    return result


def write_markdown(
    result: dict[str, Any],
    matrix_result: dict[str, Any],
    comparison_rows: list[dict[str, Any]],
    gate: dict[str, Any],
    out: Path,
) -> None:
    lines = [
        f"# Cubulate CPU INT8 Preview Campaign - {result['campaign_name']}",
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
            "| case | cache kind | cache tensors | prefill tok/s | decode tok/s | generated tok/s | wall ms | passed | cache-backed |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for row in matrix_result.get("rows", []):
        lines.append(
            f"| {row['case_name']} | {row['cache_selection_kind']} | {row['cache_tensor_count']} | "
            f"{fmt(maybe_numeric(row.get('prefill_tokens_per_second_avg')))} | "
            f"{fmt(maybe_numeric(row.get('decode_tokens_per_second_avg')))} | "
            f"{fmt(maybe_numeric(row.get('generated_tokens_per_second_avg')))} | "
            f"{fmt(maybe_numeric(row.get('wall_elapsed_ms_avg')))} | "
            f"{row.get('passed_all_runs')} | {row.get('cache_backed_all_runs')} |"
        )

    if comparison_rows:
        lines.extend(
            [
                "",
                "## llama.cpp Comparison",
                "",
                "| case | llama.cpp summary | Cubulate prefill tok/s | llama prefill tok/s | prefill delta | Cubulate decode tok/s | llama decode tok/s | decode delta | Cubulate wall s | llama wall s | wall delta |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in comparison_rows:
            lines.append(
                f"| {row['case_name']} | {row['summary_name']} | "
                f"{fmt(maybe_numeric(row.get('nexallm_prefill_tokens_per_second_avg')))} | "
                f"{fmt(maybe_numeric(row.get('llamacpp_prompt_tokens_per_second_median')))} | "
                f"{fmt_pct(maybe_numeric(row.get('prefill_delta_pct')))} | "
                f"{fmt(maybe_numeric(row.get('nexallm_decode_tokens_per_second_avg')))} | "
                f"{fmt(maybe_numeric(row.get('llamacpp_decode_tokens_per_second_median')))} | "
                f"{fmt_pct(maybe_numeric(row.get('decode_delta_pct')))} | "
                f"{fmt(maybe_numeric(row.get('nexallm_wall_elapsed_s_avg')))} | "
                f"{fmt(maybe_numeric(row.get('llamacpp_wall_s_median')))} | "
                f"{fmt_pct(maybe_numeric(row.get('wall_delta_pct')))} |"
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
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--out-md", type=Path)
    args = parser.parse_args()

    matrix_script = args.matrix_script
    if matrix_script is None:
        matrix_script = Path(__file__).with_name("cubulate_cpu_int8_preview_scoreboard_matrix.py")
    expect(matrix_script.exists(), f"matrix script does not exist: {matrix_script}")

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
    rows = matrix_result.get("rows")
    expect(isinstance(rows, list), "matrix result must expose rows")
    rows_by_name = {
        row["case_name"]: row for row in rows if isinstance(row, dict) and isinstance(row.get("case_name"), str)
    }

    comparison_config = config["llamacpp_comparison"]
    comparison_rows: list[dict[str, Any]] = []
    if comparison_config is not None and comparison_config["summaries"]:
        compare_case = comparison_config["case_name"] or matrix_result.get("baseline_case")
        expect(
            isinstance(compare_case, str) and compare_case,
            "llamacpp comparison case must resolve to a non-empty string",
        )
        comparison_rows = build_llamacpp_comparison_rows(
            compare_case,
            rows_by_name,
            comparison_config["summaries"],
        )

    gate = evaluate_expectations(config["expectations"], matrix_result, comparison_rows)
    result = {
        "engine": "Cubulate",
        "operation": "cpu_int8_preview_campaign",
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
        "llamacpp_comparisons": {
            "row_count": len(comparison_rows),
            "rows": comparison_rows,
        },
        "gate": gate,
    }

    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(result, matrix_result, comparison_rows, gate, out_md)
    if args.out_json is None:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if gate["passed_all_checks"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"cubulate cpu int8 preview campaign failed: {error}", file=sys.stderr)
        raise SystemExit(2)
