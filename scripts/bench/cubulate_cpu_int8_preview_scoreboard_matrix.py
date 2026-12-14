#!/usr/bin/env python3
"""Run a case matrix over Cubulate CPU INT8 preview bench summaries."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    expect(isinstance(data, dict), f"{path} must contain a JSON object")
    return data


def normalize_args(label: str, value: Any) -> list[str]:
    expect(isinstance(value, list), f"{label} must be a list")
    normalized: list[str] = []
    for index, item in enumerate(value):
        expect(isinstance(item, str), f"{label}[{index}] must be a string")
        normalized.append(item)
    return normalized


def normalize_prompt_file(label: str, value: Any) -> str | None:
    if value is None:
        return None
    expect(isinstance(value, str) and value, f"{label} must be a non-empty string")
    path = Path(value)
    expect(path.exists(), f"{label} does not exist: {path}")
    return value


def metric_avg(case: dict[str, Any], key: str) -> float | None:
    value = case.get("metrics", {}).get(key, {}).get("avg")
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


def normalize_case(
    index: int,
    case: dict[str, Any],
    default_repeat: int,
    shared_run_args: list[str],
    default_prompt_file: str | None,
) -> dict[str, Any]:
    expect(isinstance(case, dict), f"cases[{index}] must be an object")
    name = case.get("name")
    expect(isinstance(name, str) and name, f"cases[{index}].name must be a non-empty string")
    description = case.get("description", "")
    expect(
        isinstance(description, str),
        f"cases[{index}].description must be a string when present",
    )
    repeat = case.get("repeat", default_repeat)
    expect(isinstance(repeat, int) and repeat > 0, f"cases[{index}].repeat must be > 0")
    run_args = normalize_args(f"cases[{index}].run_args", case.get("run_args", []))
    allow_execution_gguf_read = case.get("allow_execution_gguf_read", False)
    expect(
        isinstance(allow_execution_gguf_read, bool),
        f"cases[{index}].allow_execution_gguf_read must be boolean",
    )
    reference_parity = case.get("reference_parity", False)
    expect(
        isinstance(reference_parity, bool),
        f"cases[{index}].reference_parity must be boolean",
    )
    prompt_file = normalize_prompt_file(
        f"cases[{index}].prompt_file",
        case.get("prompt_file", default_prompt_file),
    )
    return {
        "name": name,
        "description": description,
        "repeat": repeat,
        "run_args": [*shared_run_args, *run_args],
        "shared_run_args": shared_run_args,
        "prompt_file": prompt_file,
        "allow_execution_gguf_read": allow_execution_gguf_read,
        "reference_parity": reference_parity,
    }


def run_case(bench_script: Path, binary: Path, model: Path, case: dict[str, Any]) -> dict[str, Any]:
    command = [
        "python3",
        str(bench_script),
        str(binary),
        str(model),
        "--repeat",
        str(case["repeat"]),
    ]
    if case["prompt_file"] is not None:
        command.extend(["--prompt-file", str(case["prompt_file"])])
    if case["allow_execution_gguf_read"]:
        command.append("--allow-execution-gguf-read")
    if case["reference_parity"]:
        command.append("--reference-parity")
    command.extend(["--", *case["run_args"]])

    completed = subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(completed.stderr == "", completed.stderr)
    payload = json.loads(completed.stdout)
    expect(isinstance(payload, dict), "bench result must be a JSON object")
    expect(payload.get("operation") == "cpu_int8_preview_bench", "unexpected bench operation")
    scoreboard = payload.get("scoreboard")
    expect(isinstance(scoreboard, dict), "bench result must expose scoreboard")
    cache_profile = payload.get("cache_profile")
    expect(isinstance(cache_profile, dict), "bench result must expose cache_profile")
    quality_gate = scoreboard.get("quality_gate")
    expect(isinstance(quality_gate, dict), "scoreboard must expose quality_gate")
    metrics = scoreboard.get("metrics")
    expect(isinstance(metrics, dict), "scoreboard must expose metrics")
    return {
        "case_name": case["name"],
        "description": case["description"],
        "repeat": case["repeat"],
        "prompt_file": case["prompt_file"],
        "shared_run_args": case["shared_run_args"],
        "run_args": case["run_args"],
        "allow_execution_gguf_read": case["allow_execution_gguf_read"],
        "reference_parity": case["reference_parity"],
        "command": command,
        "quality_gate": quality_gate,
        "cache_profile": cache_profile,
        "metrics": metrics,
        "execution_weight_tensor_names": payload.get("execution_weight_tensor_names"),
        "execution_cache_backed_tensor_names": payload.get("execution_cache_backed_tensor_names"),
        "execution_gguf_fallback_tensor_names": payload.get("execution_gguf_fallback_tensor_names"),
        "benchmark_runs": payload.get("runs"),
        "scoreboard": scoreboard,
    }


def build_rows(cases: list[dict[str, Any]], baseline: dict[str, Any]) -> list[dict[str, Any]]:
    base_prefill_tps = metric_avg(baseline, "prefill_tokens_per_second")
    base_decode_tps = metric_avg(baseline, "decode_tokens_per_second")
    base_generated_tps = metric_avg(baseline, "generated_tokens_per_second")
    base_wall_ms = metric_avg(baseline, "wall_elapsed_ms")
    rows: list[dict[str, Any]] = []
    for case in cases:
        prefill_tps = metric_avg(case, "prefill_tokens_per_second")
        decode_tps = metric_avg(case, "decode_tokens_per_second")
        generated_tps = metric_avg(case, "generated_tokens_per_second")
        wall_ms = metric_avg(case, "wall_elapsed_ms")
        cache_profile = case["cache_profile"]
        rows.append(
            {
                "case_name": case["case_name"],
                "cache_selection_kind": cache_profile.get(
                    "persisted_int8_repack_cache_selection_kind"
                ),
                "cache_tensor_count": cache_profile.get(
                    "persisted_int8_repack_cache_tensor_count"
                ),
                "prefill_tokens_per_second_avg": prefill_tps,
                "decode_tokens_per_second_avg": decode_tps,
                "generated_tokens_per_second_avg": generated_tps,
                "wall_elapsed_ms_avg": wall_ms,
                "prefill_tokens_per_second_delta_pct": delta_pct(
                    prefill_tps, base_prefill_tps, True
                ),
                "decode_tokens_per_second_delta_pct": delta_pct(
                    decode_tps, base_decode_tps, True
                ),
                "generated_tokens_per_second_delta_pct": delta_pct(
                    generated_tps, base_generated_tps, True
                ),
                "wall_elapsed_ms_delta_pct": delta_pct(wall_ms, base_wall_ms, False),
                "passed_all_runs": case["quality_gate"].get("passed_all_runs"),
                "cache_backed_all_runs": case["quality_gate"].get("cache_backed_all_runs"),
            }
        )
    return rows


def write_markdown(rows: list[dict[str, Any]], baseline_case: str, out: Path) -> None:
    lines = [
        "# Cubulate CPU INT8 Preview Scoreboard Matrix",
        "",
        "| case | cache kind | cache tensors | prefill tok/s | decode tok/s | generated tok/s | wall ms | prefill delta | decode delta | generated delta | wall delta |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['case_name']} | {row['cache_selection_kind']} | {row['cache_tensor_count']} | "
            f"{fmt(row['prefill_tokens_per_second_avg'])} | {fmt(row['decode_tokens_per_second_avg'])} | "
            f"{fmt(row['generated_tokens_per_second_avg'])} | {fmt(row['wall_elapsed_ms_avg'])} | "
            f"{fmt_pct(row['prefill_tokens_per_second_delta_pct'])} | "
            f"{fmt_pct(row['decode_tokens_per_second_delta_pct'])} | "
            f"{fmt_pct(row['generated_tokens_per_second_delta_pct'])} | "
            f"{fmt_pct(row['wall_elapsed_ms_delta_pct'])} |"
        )
    lines.append("")
    lines.append(f"Baseline case: `{baseline_case}`.")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("scenarios", type=Path)
    parser.add_argument("--bench-script", type=Path)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--baseline-case", type=str)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--out-md", type=Path)
    args = parser.parse_args()

    expect(args.repeat > 0, "--repeat must be greater than zero")
    bench_script = args.bench_script
    if bench_script is None:
        bench_script = Path(__file__).with_name("cubulate_cpu_int8_preview_bench.py")
    expect(bench_script.exists(), f"bench script does not exist: {bench_script}")

    config = load_json(args.scenarios)
    cases_value = config.get("cases")
    expect(isinstance(cases_value, list) and cases_value, "scenarios must define non-empty cases")
    default_repeat_value = config.get("repeat", args.repeat)
    expect(
        isinstance(default_repeat_value, int) and default_repeat_value > 0,
        "scenario repeat must be a positive integer",
    )
    shared_run_args = normalize_args("shared_run_args", config.get("shared_run_args", []))
    default_prompt_file = normalize_prompt_file("prompt_file", config.get("prompt_file"))

    normalized_cases = [
        normalize_case(
            index,
            case,
            default_repeat_value,
            shared_run_args,
            default_prompt_file,
        )
        for index, case in enumerate(cases_value)
    ]
    case_names = [case["name"] for case in normalized_cases]
    expect(len(set(case_names)) == len(case_names), "scenario case names must be unique")

    baseline_case = args.baseline_case or config.get("baseline_case") or normalized_cases[0]["name"]
    expect(isinstance(baseline_case, str) and baseline_case, "baseline case must be non-empty")

    case_results = [run_case(bench_script, args.binary, args.model, case) for case in normalized_cases]
    baseline = next((case for case in case_results if case["case_name"] == baseline_case), None)
    expect(baseline is not None, f"baseline case not found: {baseline_case}")
    rows = build_rows(case_results, baseline)

    result = {
        "engine": "Cubulate",
        "operation": "cpu_int8_preview_scoreboard_matrix",
        "binary": str(args.binary),
        "model": {
            "path": str(args.model),
            "name": args.model.name,
        },
        "scenario_file": str(args.scenarios),
        "baseline_case": baseline_case,
        "case_count": len(case_results),
        "rows": rows,
        "cases": case_results,
    }

    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out_json:
        args.out_json.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    if args.out_md:
        write_markdown(rows, baseline_case, args.out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
