#!/usr/bin/env python3
"""Run a case matrix over Cubulate CUDA session INT8 bench summaries."""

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


def maybe_numeric(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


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
    }


def first_step_first_layer(source_profile: dict[str, Any]) -> dict[str, Any]:
    profiles = source_profile.get("step_layer_profiles")
    expect(
        isinstance(profiles, list) and len(profiles) > 0,
        "source_profile must expose step_layer_profiles",
    )
    first_step = profiles[0]
    expect(isinstance(first_step, dict), "expected first step profile object")
    layers = first_step.get("layers")
    expect(isinstance(layers, list) and len(layers) > 0, "expected layer profiles on first step")
    first_layer = layers[0]
    expect(isinstance(first_layer, dict), "expected first layer profile object")
    return first_layer


def layer_topology(source_profile: dict[str, Any]) -> dict[str, Any]:
    topology = source_profile.get("layer_topology")
    expect(isinstance(topology, dict), "expected layer_topology on source_profile")
    return topology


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
    expect(payload.get("operation") == "cuda_session_int8_bench", "unexpected bench operation")
    scoreboard = payload.get("scoreboard")
    expect(isinstance(scoreboard, dict), "bench result must expose scoreboard")
    quality_gate = scoreboard.get("quality_gate")
    expect(isinstance(quality_gate, dict), "scoreboard must expose quality_gate")
    metrics = scoreboard.get("metrics")
    expect(isinstance(metrics, dict), "scoreboard must expose metrics")
    source_profile = payload.get("source_profile")
    expect(isinstance(source_profile, dict), "bench result must expose source_profile")
    cache_profile = payload.get("cache_profile")
    expect(isinstance(cache_profile, dict), "bench result must expose cache_profile")
    runner_profile = payload.get("runner_profile")
    expect(isinstance(runner_profile, dict), "bench result must expose runner_profile")
    execution_coverage_profile = payload.get("execution_coverage_profile")
    expect(
        isinstance(execution_coverage_profile, dict),
        "bench result must expose execution_coverage_profile",
    )
    precision_policy_profile = payload.get("precision_policy_profile")
    expect(
        isinstance(precision_policy_profile, dict),
        "bench result must expose precision_policy_profile",
    )
    return {
        "case_name": case["name"],
        "description": case["description"],
        "repeat": case["repeat"],
        "prompt_file": case["prompt_file"],
        "shared_run_args": case["shared_run_args"],
        "run_args": case["run_args"],
        "command": command,
        "quality_gate": quality_gate,
        "runner_profile": runner_profile,
        "cache_profile": cache_profile,
        "execution_coverage_profile": execution_coverage_profile,
        "precision_policy_profile": precision_policy_profile,
        "source_profile": source_profile,
        "metrics": metrics,
        "benchmark_runs": payload.get("runs"),
        "scoreboard": scoreboard,
    }


def build_rows(cases: list[dict[str, Any]], baseline: dict[str, Any]) -> list[dict[str, Any]]:
    base_prepare_ms = metric_avg(baseline, "prepare_wall_ms")
    base_decode_ms = metric_avg(baseline, "decode_wall_ms")
    base_prefill_tps = metric_avg(baseline, "reported_prefill_tokens_per_second")
    base_decode_tps = metric_avg(baseline, "reported_decode_tokens_per_second")
    base_reported_generated_tps = metric_avg(baseline, "reported_generated_tokens_per_second")
    base_end_to_end_generated_tps = metric_avg(
        baseline, "end_to_end_generated_tokens_per_second"
    )
    base_wall_ms = metric_avg(baseline, "wall_elapsed_ms")
    rows: list[dict[str, Any]] = []
    for case in cases:
        first_layer = first_step_first_layer(case["source_profile"])
        topology = layer_topology(case["source_profile"])
        scenario = case["scoreboard"].get("scenario", {})
        expect(isinstance(scenario, dict), "scoreboard must expose scenario")
        prepare_ms = metric_avg(case, "prepare_wall_ms")
        decode_ms = metric_avg(case, "decode_wall_ms")
        prefill_tps = metric_avg(case, "reported_prefill_tokens_per_second")
        decode_tps = metric_avg(case, "reported_decode_tokens_per_second")
        reported_generated_tps = metric_avg(case, "reported_generated_tokens_per_second")
        end_to_end_generated_tps = metric_avg(
            case, "end_to_end_generated_tokens_per_second"
        )
        wall_ms = metric_avg(case, "wall_elapsed_ms")
        runner_profile = case["runner_profile"]
        cache_profile = case["cache_profile"]
        execution_coverage_profile = case["execution_coverage_profile"]
        precision_policy_profile = case["precision_policy_profile"]
        rows.append(
            {
                "case_name": case["case_name"],
                "attention_qkv_source": first_layer.get("attention_qkv_source"),
                "attention_qkv_cache_used": first_layer.get(
                    "attention_qkv_int8_repack_cache_used"
                ),
                "attention_qkv_cache_path": first_layer.get(
                    "attention_qkv_int8_repack_cache_path"
                ),
                "int8_ffn_source": first_layer.get("int8_ffn_source"),
                "int8_ffn_cache_used": first_layer.get("int8_ffn_int8_repack_cache_used"),
                "int8_ffn_cache_path": first_layer.get("int8_ffn_int8_repack_cache_path"),
                "cache_loaded_all_runs": cache_profile.get("loaded_all_runs"),
                "cache_selection_kind": cache_profile.get(
                    "persisted_int8_repack_cache_selection_kind"
                ),
                "cache_tensor_count": cache_profile.get(
                    "persisted_int8_repack_cache_tensor_count"
                ),
                "cache_selected_tensor_count": cache_profile.get(
                    "persisted_int8_repack_cache_selected_tensor_count"
                ),
                "cache_output_bytes": cache_profile.get(
                    "persisted_int8_repack_cache_output_bytes"
                ),
                "cache_selection_layer_start": cache_profile.get(
                    "persisted_int8_repack_cache_selection_layer_start"
                ),
                "cache_selection_layer_count": cache_profile.get(
                    "persisted_int8_repack_cache_selection_layer_count"
                ),
                "cache_selection_layer_end_exclusive": cache_profile.get(
                    "persisted_int8_repack_cache_selection_layer_end_exclusive"
                ),
                "runner_profile_consistent": case["quality_gate"].get(
                    "runner_profile_consistent"
                ),
                "runner_cached_executor_count": runner_profile.get(
                    "runner_cached_executor_count"
                ),
                "runner_executor_create_count": runner_profile.get(
                    "runner_executor_create_count"
                ),
                "runner_executor_hit_count": runner_profile.get("runner_executor_hit_count"),
                "runner_cached_int8_weight_count": runner_profile.get(
                    "runner_cached_int8_weight_count"
                ),
                "runner_int8_weight_create_count": runner_profile.get(
                    "runner_int8_weight_create_count"
                ),
                "runner_int8_weight_hit_count": runner_profile.get(
                    "runner_int8_weight_hit_count"
                ),
                "execution_coverage_consistent": case["quality_gate"].get(
                    "execution_coverage_consistent"
                ),
                "execution_weights_fully_cache_backed_all_runs": execution_coverage_profile.get(
                    "execution_weights_fully_cache_backed_all_runs"
                ),
                "execution_weight_tensor_count": execution_coverage_profile.get(
                    "execution_weight_tensor_count"
                ),
                "execution_cache_backed_tensor_count": execution_coverage_profile.get(
                    "execution_cache_backed_tensor_count"
                ),
                "execution_gguf_fallback_tensor_count": execution_coverage_profile.get(
                    "execution_gguf_fallback_tensor_count"
                ),
                "execution_cache_coverage_ratio_avg": metric_avg(
                    case, "execution_cache_coverage_ratio"
                ),
                "bytes_per_element": scenario.get("bytes_per_element"),
                "kv_bytes_total": scenario.get("kv_bytes_total"),
                "precision_policy_consistent": case["quality_gate"].get(
                    "precision_policy_consistent"
                ),
                "weight_execution_policy": precision_policy_profile.get(
                    "weight_execution_policy"
                ),
                "activation_execution_policy": precision_policy_profile.get(
                    "activation_execution_policy"
                ),
                "attention_core_precision": precision_policy_profile.get(
                    "attention_core_precision"
                ),
                "kv_cache_precision": precision_policy_profile.get("kv_cache_precision"),
                "precision_policy_summary": precision_policy_profile.get(
                    "precision_policy_summary"
                ),
                "layer_topology_signature": topology.get("signature"),
                "layer_topology_consistent": topology.get("topology_consistent_across_steps"),
                "hybrid_layer_count": topology.get("hybrid_layer_count"),
                "full_attention_layer_count": topology.get("full_attention_layer_count"),
                "attention_kv_active_layer_count": topology.get(
                    "attention_kv_active_layer_count"
                ),
                "hybrid_layer_indices": topology.get("hybrid_layer_indices"),
                "full_attention_layer_indices": topology.get("full_attention_layer_indices"),
                "attention_kv_active_layer_indices": topology.get(
                    "attention_kv_active_layer_indices"
                ),
                "prepare_wall_ms_avg": prepare_ms,
                "decode_wall_ms_avg": decode_ms,
                "prefill_tokens_per_second_avg": prefill_tps,
                "decode_tokens_per_second_avg": decode_tps,
                "reported_generated_tokens_per_second_avg": reported_generated_tps,
                "end_to_end_generated_tokens_per_second_avg": end_to_end_generated_tps,
                "wall_elapsed_ms_avg": wall_ms,
                "prepare_wall_ms_delta_pct": delta_pct(prepare_ms, base_prepare_ms, False),
                "decode_wall_ms_delta_pct": delta_pct(decode_ms, base_decode_ms, False),
                "prefill_tokens_per_second_delta_pct": delta_pct(
                    prefill_tps, base_prefill_tps, True
                ),
                "decode_tokens_per_second_delta_pct": delta_pct(
                    decode_tps, base_decode_tps, True
                ),
                "reported_generated_tokens_per_second_delta_pct": delta_pct(
                    reported_generated_tps, base_reported_generated_tps, True
                ),
                "end_to_end_generated_tokens_per_second_delta_pct": delta_pct(
                    end_to_end_generated_tps, base_end_to_end_generated_tps, True
                ),
                "wall_elapsed_ms_delta_pct": delta_pct(wall_ms, base_wall_ms, False),
                "passed_all_runs": case["quality_gate"].get("passed_all_runs"),
                "int8_mainline_ready_all_runs": case["quality_gate"].get(
                    "int8_mainline_ready_all_runs"
                ),
            }
        )
    return rows


def write_markdown(rows: list[dict[str, Any]], baseline_case: str, out: Path) -> None:
    lines = [
        "# Cubulate CUDA Session INT8 Scoreboard Matrix",
        "",
        "| case | attention src | attention cache | ffn src | ffn cache | cache kind | cache tensors | cache bytes | runner exec | runner exec hit | runner w8 cache | runner w8 create | runner w8 hit | kv bpe | kv bytes | kv prec | attn core | w policy | act policy | policy | exec full-cache | exec cov | exec cache | exec fallback | topology | prepare ms | decode ms | prefill tok/s | decode tok/s | generated tok/s | e2e generated tok/s | prepare delta | decode delta | prefill delta | decode tok/s delta | generated delta | e2e generated delta | wall delta |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['case_name']} | {row['attention_qkv_source']} | {row['attention_qkv_cache_used']} | "
            f"{row['int8_ffn_source']} | {row['int8_ffn_cache_used']} | "
            f"{row['cache_selection_kind']} | {fmt(maybe_numeric(row.get('cache_tensor_count')))} | "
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
            f"{row['execution_weights_fully_cache_backed_all_runs']} | "
            f"{fmt(maybe_numeric(row.get('execution_cache_coverage_ratio_avg')))} | "
            f"{fmt(maybe_numeric(row.get('execution_cache_backed_tensor_count')))} | "
            f"{fmt(maybe_numeric(row.get('execution_gguf_fallback_tensor_count')))} | "
            f"{row['layer_topology_signature']} | "
            f"{fmt(row['prepare_wall_ms_avg'])} | {fmt(row['decode_wall_ms_avg'])} | "
            f"{fmt(row['prefill_tokens_per_second_avg'])} | "
            f"{fmt(row['decode_tokens_per_second_avg'])} | "
            f"{fmt(row['reported_generated_tokens_per_second_avg'])} | "
            f"{fmt(row['end_to_end_generated_tokens_per_second_avg'])} | "
            f"{fmt_pct(row['prepare_wall_ms_delta_pct'])} | "
            f"{fmt_pct(row['decode_wall_ms_delta_pct'])} | "
            f"{fmt_pct(row['prefill_tokens_per_second_delta_pct'])} | "
            f"{fmt_pct(row['decode_tokens_per_second_delta_pct'])} | "
            f"{fmt_pct(row['reported_generated_tokens_per_second_delta_pct'])} | "
            f"{fmt_pct(row['end_to_end_generated_tokens_per_second_delta_pct'])} | "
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
        bench_script = Path(__file__).with_name("cubulate_cuda_session_int8_bench.py")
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
        "operation": "cuda_session_int8_scoreboard_matrix",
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
