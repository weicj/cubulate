#!/usr/bin/env python3
"""Run reproducible Cubulate CUDA session experiments on the local CMP 90HX."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


PROFILE_NAME = "local_cmp_90hx_sm86_unlocked_v1"
EXPECTED_GPU_INDEX = 0
EXPECTED_GPU_NAME = "NVIDIA CMP 90HX"
EXPECTED_COMPUTE_CAPABILITY = 8.6
MIN_MEMORY_MIB = 10240.0
MIN_POWER_LIMIT_W = 250.0
DEFAULT_MIN_MATERIAL_SPEEDUP_PCT = 1.0


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def numeric(value: Any, field: str) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            pass
    raise RuntimeError(f"expected numeric {field}, got {value!r}")


def integer(value: Any, field: str) -> int:
    return int(numeric(value, field))


def summarize(values: list[float]) -> dict[str, Any] | None:
    if not values:
        return None
    return {
        "avg": statistics.fmean(values),
        "min": min(values),
        "max": max(values),
        "values": values,
    }


def all_equal(values: list[Any]) -> bool:
    if not values:
        return True
    first = values[0]
    return all(value == first for value in values[1:])


def has_flag(args: list[str], flag: str) -> bool:
    return flag in args or any(item.startswith(f"{flag}=") for item in args)


def option_value(args: list[str], flag: str) -> str | None:
    for index, item in enumerate(args):
        if item == flag:
            if index + 1 >= len(args):
                raise RuntimeError(f"{flag} requires a value")
            return args[index + 1]
        prefix = f"{flag}="
        if item.startswith(prefix):
            return item[len(prefix) :]
    return None


def ensure_option(args: list[str], flag: str, value: str) -> None:
    actual = option_value(args, flag)
    if actual is None:
        args.extend([flag, value])
        return
    expect(actual == value, f"{flag} must be {value!r} for the 90HX profile, got {actual!r}")


def read_json_object(path: Path, label: str) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    expect(isinstance(data, dict), f"{label} must contain a JSON object: {path}")
    return data


def parse_nvidia_smi_csv(text: str) -> dict[str, Any]:
    rows = list(csv.reader(text.splitlines()))
    expect(len(rows) == 1, f"expected exactly one GPU row from nvidia-smi, got {len(rows)}")
    row = [value.strip() for value in rows[0]]
    fields = (
        "index",
        "name",
        "uuid",
        "compute_capability",
        "driver_version",
        "memory_total_mib",
        "power_limit_w",
        "power_default_limit_w",
        "power_max_limit_w",
    )
    expect(len(row) == len(fields), f"unexpected nvidia-smi field count: {len(row)}")
    return dict(zip(fields, row, strict=True))


def capture_hardware(args: argparse.Namespace) -> dict[str, Any]:
    if args.hardware_json is not None:
        hardware = read_json_object(args.hardware_json, "--hardware-json")
        if isinstance(hardware.get("hardware"), dict):
            hardware = hardware["hardware"]
        hardware = dict(hardware)
        hardware["source"] = "hardware_json"
        hardware["hardware_json_path"] = str(args.hardware_json)
        return hardware

    fields = (
        "index,name,uuid,compute_cap,driver_version,memory.total,power.limit,"
        "power.default_limit,power.max_limit"
    )
    command = [
        str(args.nvidia_smi),
        "--id=0",
        f"--query-gpu={fields}",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(completed.stderr == "", completed.stderr)
    hardware = parse_nvidia_smi_csv(completed.stdout)
    hardware["source"] = "nvidia_smi"
    hardware["nvidia_smi_command"] = command
    return hardware


def validate_hardware(hardware: dict[str, Any]) -> dict[str, Any]:
    required = (
        "index",
        "name",
        "uuid",
        "compute_capability",
        "driver_version",
        "memory_total_mib",
        "power_limit_w",
        "power_default_limit_w",
        "power_max_limit_w",
    )
    for field in required:
        expect(field in hardware, f"90HX hardware record is missing {field}")

    index = integer(hardware["index"], "hardware.index")
    name = str(hardware["name"]).strip()
    compute_capability = numeric(hardware["compute_capability"], "hardware.compute_capability")
    memory_total_mib = numeric(hardware["memory_total_mib"], "hardware.memory_total_mib")
    power_limit_w = numeric(hardware["power_limit_w"], "hardware.power_limit_w")
    power_default_limit_w = numeric(
        hardware["power_default_limit_w"], "hardware.power_default_limit_w"
    )
    power_max_limit_w = numeric(hardware["power_max_limit_w"], "hardware.power_max_limit_w")

    expect(index == EXPECTED_GPU_INDEX, f"expected physical GPU 0, got GPU {index}")
    expect(name == EXPECTED_GPU_NAME, f"expected {EXPECTED_GPU_NAME!r}, got {name!r}")
    expect(
        abs(compute_capability - EXPECTED_COMPUTE_CAPABILITY) < 0.01,
        f"expected compute capability {EXPECTED_COMPUTE_CAPABILITY}, got {compute_capability}",
    )
    expect(
        memory_total_mib >= MIN_MEMORY_MIB,
        f"expected at least {MIN_MEMORY_MIB:g} MiB, got {memory_total_mib:g} MiB",
    )
    for field, value in (
        ("power_limit_w", power_limit_w),
        ("power_default_limit_w", power_default_limit_w),
        ("power_max_limit_w", power_max_limit_w),
    ):
        expect(
            value >= MIN_POWER_LIMIT_W,
            f"expected unlocked {MIN_POWER_LIMIT_W:g} W {field}, got {value:g} W",
        )

    normalized = dict(hardware)
    normalized.update(
        {
            "index": index,
            "name": name,
            "compute_capability": compute_capability,
            "memory_total_mib": memory_total_mib,
            "power_limit_w": power_limit_w,
            "power_default_limit_w": power_default_limit_w,
            "power_max_limit_w": power_max_limit_w,
        }
    )
    return normalized


def parse_cmake_cache(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("//") or line.startswith("#") or "=" not in line:
            continue
        key_with_type, value = line.split("=", 1)
        key = key_with_type.split(":", 1)[0]
        result[key] = value
    return result


def validate_build(binary: Path) -> dict[str, Any]:
    cache_path = binary.parent / "CMakeCache.txt"
    expect(cache_path.is_file(), f"expected sibling CMakeCache.txt for binary: {cache_path}")
    cache = parse_cmake_cache(cache_path)
    cuda_enabled = cache.get("CUBULATE_ENABLE_CUDA", cache.get("NEXALLM_ENABLE_CUDA"))
    architectures = cache.get("CMAKE_CUDA_ARCHITECTURES", "")
    expect(cuda_enabled == "ON", f"90HX profile requires CUDA-enabled build, got {cuda_enabled!r}")
    architecture_tokens = [token for token in re.split(r"[;,\\s]+", architectures) if token]
    sm86_present = any(re.fullmatch(r"86(?:-real)?", token) for token in architecture_tokens)
    expect(
        sm86_present,
        f"90HX profile requires CMAKE_CUDA_ARCHITECTURES to include sm_86, got {architectures!r}",
    )
    return {
        "binary": str(binary),
        "cmake_cache_path": str(cache_path),
        "cuda_enabled": True,
        "cmake_cuda_architectures": architectures,
        "sm86_present": True,
    }


def normalize_run_args(args: argparse.Namespace, run_args: list[str]) -> list[str]:
    normalized = list(run_args)
    ensure_option(normalized, "--device", "0")
    ensure_option(normalized, "--cuda-kernel-timing", "off")
    if not has_flag(normalized, "--require-no-execution-gguf-read"):
        normalized.append("--require-no-execution-gguf-read")
    return normalized


def validate_output_add_run_args(run_args: list[str]) -> None:
    expect(
        not has_flag(run_args, "--no-qwen35-hybrid-output-residual-add-fusion"),
        "the A/B profile owns --no-qwen35-hybrid-output-residual-add-fusion",
    )
    ensure_option(run_args, "--cuda-int8-weight-bits", "8")
    ensure_option(run_args, "--bytes-per-element", "2")
    expect(
        has_flag(run_args, "--int8-repack-cache"),
        "the output-residual-add A/B profile requires an explicit --int8-repack-cache",
    )
    max_new_tokens = option_value(run_args, "--max-new-tokens")
    expect(max_new_tokens is not None, "the output-residual-add A/B profile requires --max-new-tokens")
    expect(
        integer(max_new_tokens, "--max-new-tokens") >= 2,
        "the output-residual-add A/B profile requires at least two generated tokens",
    )


def validate_projection_quad_run_args(run_args: list[str]) -> None:
    expect(
        not has_flag(run_args, "--no-qwen35-hybrid-projection-quad-fusion"),
        "the projection-quad A/B profile owns --no-qwen35-hybrid-projection-quad-fusion",
    )
    ensure_option(run_args, "--cuda-int8-weight-bits", "8")
    ensure_option(run_args, "--bytes-per-element", "2")
    expect(
        has_flag(run_args, "--int8-repack-cache"),
        "the projection-quad A/B profile requires an explicit --int8-repack-cache",
    )
    max_new_tokens = option_value(run_args, "--max-new-tokens")
    expect(max_new_tokens is not None, "the projection-quad A/B profile requires --max-new-tokens")
    expect(
        integer(max_new_tokens, "--max-new-tokens") >= 2,
        "the projection-quad A/B profile requires at least two generated tokens",
    )


def validate_decode_layer_sequence_graph_run_args(run_args: list[str]) -> None:
    expect(
        not has_flag(run_args, "--no-decode-layer-sequence-graph"),
        "the decode-layer-graph A/B profile owns --no-decode-layer-sequence-graph",
    )
    ensure_option(run_args, "--cuda-int8-weight-bits", "8")
    ensure_option(run_args, "--bytes-per-element", "2")
    expect(
        has_flag(run_args, "--int8-repack-cache"),
        "the decode-layer-graph A/B profile requires an explicit --int8-repack-cache",
    )
    max_new_tokens = option_value(run_args, "--max-new-tokens")
    expect(max_new_tokens is not None, "the decode-layer-graph A/B profile requires --max-new-tokens")
    expect(
        integer(max_new_tokens, "--max-new-tokens") >= 2,
        "the decode-layer-graph A/B profile requires at least two generated tokens",
    )
    prompt_token_index = option_value(run_args, "--prompt-token-index")
    expect(
        prompt_token_index is not None and integer(prompt_token_index, "--prompt-token-index") > 0,
        "the decode-layer-graph A/B profile requires an initialized prompt token",
    )


def validate_alpha_beta_warp_run_args(run_args: list[str]) -> None:
    expect(
        not has_flag(run_args, "--no-qwen35-hybrid-alpha-beta-warp"),
        "the alpha-beta warp A/B profile owns --no-qwen35-hybrid-alpha-beta-warp",
    )
    ensure_option(run_args, "--cuda-int8-weight-bits", "8")
    ensure_option(run_args, "--bytes-per-element", "2")
    expect(
        has_flag(run_args, "--int8-repack-cache"),
        "the alpha-beta warp A/B profile requires an explicit --int8-repack-cache",
    )
    max_new_tokens = option_value(run_args, "--max-new-tokens")
    expect(max_new_tokens is not None, "the alpha-beta warp A/B profile requires --max-new-tokens")
    expect(
        integer(max_new_tokens, "--max-new-tokens") >= 2,
        "the alpha-beta warp A/B profile requires at least two generated tokens",
    )


def validate_int8_ffn_gate_up_silu_run_args(run_args: list[str]) -> None:
    expect(
        not has_flag(run_args, "--int8-ffn-gate-up-silu-fusion"),
        "the INT8 FFN gate/up SiLU A/B profile owns --int8-ffn-gate-up-silu-fusion",
    )
    expect(
        not has_flag(run_args, "--no-int8-ffn-gate-up-silu-fusion"),
        "the INT8 FFN gate/up SiLU A/B profile owns --no-int8-ffn-gate-up-silu-fusion",
    )
    ensure_option(run_args, "--cuda-int8-weight-bits", "8")
    ensure_option(run_args, "--bytes-per-element", "2")
    expect(
        has_flag(run_args, "--int8-repack-cache"),
        "the INT8 FFN gate/up SiLU A/B profile requires an explicit --int8-repack-cache",
    )
    max_new_tokens = option_value(run_args, "--max-new-tokens")
    expect(
        max_new_tokens is not None,
        "the INT8 FFN gate/up SiLU A/B profile requires --max-new-tokens",
    )
    expect(
        integer(max_new_tokens, "--max-new-tokens") >= 2,
        "the INT8 FFN gate/up SiLU A/B profile requires at least two generated tokens",
    )


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_bench_result(path: Path) -> dict[str, Any]:
    payload = read_json_object(path, "bench result")
    expect(payload.get("operation") == "cuda_session_int8_bench", "unexpected bench operation")
    scoreboard = payload.get("scoreboard")
    expect(isinstance(scoreboard, dict), "bench result must contain a scoreboard")
    return payload


def run_bench(
    *,
    args: argparse.Namespace,
    output_path: Path,
    scoreboard_path: Path,
    run_args: list[str],
) -> dict[str, Any]:
    command = [
        sys.executable,
        str(args.bench_script),
        str(args.binary),
        str(args.model),
        "--repeat",
        "1",
        "--out-json",
        str(output_path),
        "--scoreboard-out",
        str(scoreboard_path),
        "--",
        *run_args,
    ]
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = "0"
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=environment,
    )
    expect(completed.stdout == "", completed.stdout)
    expect(completed.stderr == "", completed.stderr)
    payload = read_bench_result(output_path)
    payload["profile_launch_wall_elapsed_ms"] = (time.perf_counter() - started) * 1000.0
    return {
        "bench_result_path": str(output_path),
        "scoreboard_path": str(scoreboard_path),
        "command": command,
        "cuda_visible_devices": environment["CUDA_VISIBLE_DEVICES"],
        "profile_launch_wall_elapsed_ms": payload["profile_launch_wall_elapsed_ms"],
        "payload": payload,
    }


def summarize_arm(
    samples: list[dict[str, Any]],
    expected_fusion_requested: bool,
    *,
    fusion_field: str,
    feature_used_field: str | None = None,
) -> dict[str, Any]:
    summaries: list[dict[str, Any]] = []
    steady_values: list[float] = []
    prefill_values: list[float] = []
    decode_values: list[float] = []
    generated_token_ids: list[list[int] | None] = []
    cache_signatures: list[tuple[Any, ...]] = []
    layer_topology_signatures: list[str] = []
    all_quality_passed = True
    all_full_cache_backed = True
    all_timing_off = True
    all_fusion_matches = True
    all_feature_used_matches = True

    for sample in samples:
        payload = sample["payload"]
        scoreboard = payload["scoreboard"]
        scenario = scoreboard.get("scenario")
        quality_gate = scoreboard.get("quality_gate")
        metrics = scoreboard.get("metrics")
        cache_profile = payload.get("cache_profile")
        source_profile = payload.get("source_profile")
        expect(isinstance(scenario, dict), "bench scoreboard scenario must be an object")
        expect(isinstance(quality_gate, dict), "bench quality gate must be an object")
        expect(isinstance(metrics, dict), "bench metrics must be an object")
        expect(isinstance(cache_profile, dict), "bench cache profile must be an object")
        expect(isinstance(source_profile, dict), "bench source profile must be an object")
        layer_topology = source_profile.get("layer_topology")
        expect(isinstance(layer_topology, dict), "bench layer topology must be an object")
        layer_topology_signature = layer_topology.get("signature")
        expect(
            isinstance(layer_topology_signature, str) and layer_topology_signature,
            "bench layer topology must expose a non-empty signature",
        )
        expect(
            layer_topology.get("topology_consistent_across_steps") is True,
            "bench layer topology must stay consistent across decode steps",
        )
        layer_topology_signatures.append(layer_topology_signature)

        step_metric = metrics.get("steady_state_step_wall_elapsed_ms")
        expect(isinstance(step_metric, dict), "bench must expose steady-state step wall metric")
        sample_steady_values = step_metric.get("values")
        expect(
            isinstance(sample_steady_values, list) and sample_steady_values,
            "bench must expose non-empty steady-state step values",
        )
        steady_values.extend(numeric(value, "steady-state step wall") for value in sample_steady_values)
        for values, field in ((prefill_values, "prefill_wall_ms"), (decode_values, "decode_wall_ms")):
            metric = metrics.get(field)
            if isinstance(metric, dict) and isinstance(metric.get("avg"), (int, float)):
                values.append(float(metric["avg"]))

        ids = payload.get("generated_token_ids")
        expect(isinstance(ids, list) and all(isinstance(item, int) for item in ids), "invalid IDs")
        generated_token_ids.append([int(item) for item in ids])
        cache_signatures.append(
            (
                cache_profile.get("persisted_int8_repack_cache_path"),
                cache_profile.get("persisted_int8_repack_cache_version"),
                cache_profile.get("persisted_int8_repack_cache_tensor_count"),
                cache_profile.get("persisted_int8_repack_cache_selection_kind"),
                cache_profile.get("persisted_int8_repack_cache_selection_layer_start"),
                cache_profile.get("persisted_int8_repack_cache_selection_layer_count"),
                cache_profile.get("persisted_int8_repack_cache_selection_layer_end_exclusive"),
            )
        )
        fusion_consistency_field = fusion_field.replace("_requested", "_consistent")
        feature_used_consistency_field = (
            feature_used_field.replace("_used", "_consistent")
            if feature_used_field is not None
            else None
        )
        quality_passed = (
            quality_gate.get("passed_all_runs") is True
            and quality_gate.get("generated_token_ids_consistent") is True
            and quality_gate.get("execution_coverage_consistent") is True
            and quality_gate.get("layer_topology_consistent") is True
            and quality_gate.get(fusion_consistency_field) is True
            and (
                feature_used_consistency_field is None
                or quality_gate.get(feature_used_consistency_field) is True
            )
        )
        full_cache_backed = (
            payload.get("execution_weights_fully_cache_backed_all_runs") is True
            and cache_profile.get("loaded_all_runs") is True
            and numeric(
                payload.get("execution_coverage_profile", {}).get("execution_cache_coverage_ratio"),
                "execution cache coverage ratio",
            )
            == 1.0
        )
        timing_off = (
            scenario.get("cuda_kernel_timing_requested") in (None, "off")
            and all(run.get("cuda_kernel_timing_requested") == "off" for run in payload["runs"])
        )
        fusion_matches = (
            scenario.get(fusion_field) is expected_fusion_requested
            and all(
                run.get(fusion_field) is expected_fusion_requested
                for run in payload["runs"]
            )
        )
        feature_used_matches = feature_used_field is None or (
            scenario.get(feature_used_field) is expected_fusion_requested
            and all(
                run.get(feature_used_field) is expected_fusion_requested
                for run in payload["runs"]
            )
        )
        all_quality_passed = all_quality_passed and quality_passed
        all_full_cache_backed = all_full_cache_backed and full_cache_backed
        all_timing_off = all_timing_off and timing_off
        all_fusion_matches = all_fusion_matches and fusion_matches
        all_feature_used_matches = all_feature_used_matches and feature_used_matches
        summaries.append(
            {
                "bench_result_path": sample["bench_result_path"],
                "scoreboard_path": sample["scoreboard_path"],
                "profile_launch_wall_elapsed_ms": sample["profile_launch_wall_elapsed_ms"],
                "generated_token_ids": ids,
                "layer_topology_signature": layer_topology_signature,
                "quality_passed": quality_passed,
                "full_cache_backed": full_cache_backed,
                "timing_off": timing_off,
                "fusion_requested_matches_arm": fusion_matches,
                "feature_used_matches_arm": feature_used_matches,
            }
        )

    stable_ids = generated_token_ids[0] if all_equal(generated_token_ids) else None
    return {
        "sample_count": len(samples),
        "samples": summaries,
        "generated_token_ids_consistent_across_samples": all_equal(generated_token_ids),
        "generated_token_ids": stable_ids,
        "cache_signature_consistent_across_samples": all_equal(cache_signatures),
        "cache_signature": list(cache_signatures[0]) if cache_signatures else None,
        "layer_topology_signature_consistent_across_samples": all_equal(
            layer_topology_signatures
        ),
        "layer_topology_signature": (
            layer_topology_signatures[0] if all_equal(layer_topology_signatures) else None
        ),
        "quality_passed_all_samples": all_quality_passed,
        "fully_cache_backed_all_samples": all_full_cache_backed,
        "timing_off_all_samples": all_timing_off,
        "fusion_requested_matches_arm_all_samples": all_fusion_matches,
        "feature_used_matches_arm_all_samples": all_feature_used_matches,
        "steady_state_step_wall_elapsed_ms": summarize(steady_values),
        "prefill_wall_ms": summarize(prefill_values),
        "decode_wall_ms": summarize(decode_values),
        "steady_state_tokens_per_second": (
            (len(steady_values) * 1000.0) / sum(steady_values) if steady_values else 0.0
        ),
    }


def arm_is_quality_valid(arm: dict[str, Any]) -> bool:
    return (
        arm["sample_count"] > 0
        and arm["generated_token_ids_consistent_across_samples"] is True
        and arm["cache_signature_consistent_across_samples"] is True
        and arm["layer_topology_signature_consistent_across_samples"] is True
        and arm["quality_passed_all_samples"] is True
        and arm["fully_cache_backed_all_samples"] is True
        and arm["timing_off_all_samples"] is True
        and arm["fusion_requested_matches_arm_all_samples"] is True
        and arm["feature_used_matches_arm_all_samples"] is True
        and isinstance(arm["steady_state_step_wall_elapsed_ms"], dict)
    )


def output_add_ab_result(
    args: argparse.Namespace,
    hardware: dict[str, Any],
    build: dict[str, Any],
    run_args: list[str],
    *,
    fusion_field: str = "qwen35_hybrid_output_residual_add_fusion_requested",
    disable_flag: str = "--no-qwen35-hybrid-output-residual-add-fusion",
    operation: str = "cuda_session_90hx_output_residual_add_ab",
    candidate_name: str = "qwen35_hybrid_output_residual_add_fusion",
    feature_used_field: str | None = None,
    enable_flag: str | None = None,
) -> dict[str, Any]:
    expect(args.out_json is not None, "the output-add A/B profile requires --out-json")
    out_dir = args.out_dir or args.out_json.with_suffix("").with_name(
        args.out_json.stem + "_runs"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    samples: dict[str, list[dict[str, Any]]] = {"fusion_on": [], "fusion_off": []}
    schedule: list[dict[str, Any]] = []
    ordinal = 0
    for repeat_index in range(args.repeat):
        for arm_name, fusion_requested in (("fusion_on", True), ("fusion_off", False)):
            ordinal += 1
            arm_args = list(run_args)
            if fusion_requested and enable_flag is not None and not has_flag(arm_args, enable_flag):
                arm_args.append(enable_flag)
            if not fusion_requested:
                arm_args.append(disable_flag)
            output_path = out_dir / f"{ordinal:02d}_{arm_name}.json"
            scoreboard_path = out_dir / f"{ordinal:02d}_{arm_name}.scoreboard.json"
            sample = run_bench(
                args=args,
                output_path=output_path,
                scoreboard_path=scoreboard_path,
                run_args=arm_args,
            )
            samples[arm_name].append(sample)
            schedule.append(
                {
                    "ordinal": ordinal,
                    "repeat_index": repeat_index,
                    "arm": arm_name,
                    "fusion_requested": fusion_requested,
                    "bench_result_path": str(output_path),
                }
            )

    fusion_on = summarize_arm(
        samples["fusion_on"], True, fusion_field=fusion_field, feature_used_field=feature_used_field
    )
    fusion_off = summarize_arm(
        samples["fusion_off"], False, fusion_field=fusion_field, feature_used_field=feature_used_field
    )
    on_wall_metric = fusion_on["steady_state_step_wall_elapsed_ms"]
    off_wall_metric = fusion_off["steady_state_step_wall_elapsed_ms"]
    expect(isinstance(on_wall_metric, dict), "fusion-on steady metric is absent")
    expect(isinstance(off_wall_metric, dict), "fusion-off steady metric is absent")
    on_wall_ms = numeric(on_wall_metric["avg"], "fusion-on steady wall")
    off_wall_ms = numeric(off_wall_metric["avg"], "fusion-off steady wall")
    speedup_ms_per_token = off_wall_ms - on_wall_ms
    speedup_pct = (speedup_ms_per_token / off_wall_ms * 100.0) if off_wall_ms > 0.0 else 0.0
    cross_arm_ids_equal = fusion_on["generated_token_ids"] == fusion_off["generated_token_ids"]
    same_cache_signature = fusion_on["cache_signature"] == fusion_off["cache_signature"]
    same_layer_topology_signature = (
        fusion_on["layer_topology_signature"] == fusion_off["layer_topology_signature"]
    )
    quality_valid = (
        arm_is_quality_valid(fusion_on)
        and arm_is_quality_valid(fusion_off)
        and cross_arm_ids_equal
        and same_cache_signature
        and same_layer_topology_signature
    )
    material_speedup = speedup_pct >= args.min_material_speedup_pct
    promotion_eligible = quality_valid and material_speedup
    on_prefill = fusion_on.get("prefill_wall_ms")
    off_prefill = fusion_off.get("prefill_wall_ms")
    on_decode = fusion_on.get("decode_wall_ms")
    off_decode = fusion_off.get("decode_wall_ms")
    prefill_speedup_pct = None
    decode_wall_speedup_pct = None
    if isinstance(on_prefill, dict) and isinstance(off_prefill, dict):
        off_value = numeric(off_prefill["avg"], "fusion-off prefill")
        if off_value > 0.0:
            prefill_speedup_pct = (off_value - numeric(on_prefill["avg"], "fusion-on prefill")) / off_value * 100.0
    if isinstance(on_decode, dict) and isinstance(off_decode, dict):
        off_value = numeric(off_decode["avg"], "fusion-off decode")
        if off_value > 0.0:
            decode_wall_speedup_pct = (off_value - numeric(on_decode["avg"], "fusion-on decode")) / off_value * 100.0
    return {
        "engine": "Cubulate",
        "operation": operation,
        "profile": {
            "name": PROFILE_NAME,
            "cuda_visible_devices": "0",
            "logical_cuda_device": 0,
            "physical_gpu_index": EXPECTED_GPU_INDEX,
        },
        "hardware": hardware,
        "build": build,
        "model": str(args.model),
        "experiment": {
            "repeat_per_arm": args.repeat,
            "run_args": run_args,
            "timing_mode": "off",
            "min_material_speedup_pct": args.min_material_speedup_pct,
            "candidate_arm": "fusion_on",
            "control_arm": "fusion_off",
            "candidate_name": candidate_name,
            "candidate_fusion_field": fusion_field,
            "candidate_used_field": feature_used_field,
            "candidate_disable_flag": disable_flag,
        },
        "schedule": schedule,
        "arms": {"fusion_on": fusion_on, "fusion_off": fusion_off},
        "comparison": {
            "fusion_on_minus_fusion_off_steady_state_ms_per_token": on_wall_ms - off_wall_ms,
            "fusion_on_speedup_ms_per_token": speedup_ms_per_token,
            "fusion_on_speedup_pct": speedup_pct,
            "fusion_on_prefill_speedup_pct": prefill_speedup_pct,
            "fusion_on_decode_wall_speedup_pct": decode_wall_speedup_pct,
            "cross_arm_generated_token_ids_equal": cross_arm_ids_equal,
            "same_cache_signature": same_cache_signature,
            "same_layer_topology_signature": same_layer_topology_signature,
            "quality_valid": quality_valid,
            "material_speedup": material_speedup,
            "promotion_eligible": promotion_eligible,
            "promotion_blocker": (
                None
                if promotion_eligible
                else "performance_below_material_threshold"
                if quality_valid
                else "quality_or_environment_contract_failed"
            ),
        },
    }


def projection_quad_ab_result(
    args: argparse.Namespace, hardware: dict[str, Any], build: dict[str, Any], run_args: list[str]
) -> dict[str, Any]:
    return output_add_ab_result(
        args,
        hardware,
        build,
        run_args,
        fusion_field="qwen35_hybrid_projection_quad_fusion_requested",
        disable_flag="--no-qwen35-hybrid-projection-quad-fusion",
        operation="cuda_session_90hx_projection_quad_ab",
        candidate_name="qwen35_hybrid_projection_quad_fusion",
    )


def decode_layer_sequence_graph_ab_result(
    args: argparse.Namespace, hardware: dict[str, Any], build: dict[str, Any], run_args: list[str]
) -> dict[str, Any]:
    return output_add_ab_result(
        args,
        hardware,
        build,
        run_args,
        fusion_field="decode_layer_sequence_graph_requested",
        feature_used_field="decode_layer_sequence_graph_used",
        enable_flag="--decode-layer-sequence-graph",
        disable_flag="--no-decode-layer-sequence-graph",
        operation="cuda_session_90hx_decode_layer_sequence_graph_ab",
        candidate_name="decode_layer_sequence_graph",
    )


def alpha_beta_warp_ab_result(
    args: argparse.Namespace, hardware: dict[str, Any], build: dict[str, Any], run_args: list[str]
) -> dict[str, Any]:
    return output_add_ab_result(
        args,
        hardware,
        build,
        run_args,
        fusion_field="qwen35_hybrid_alpha_beta_warp_requested",
        disable_flag="--no-qwen35-hybrid-alpha-beta-warp",
        operation="cuda_session_90hx_alpha_beta_warp_ab",
        candidate_name="qwen35_hybrid_alpha_beta_warp",
    )


def int8_ffn_gate_up_silu_ab_result(
    args: argparse.Namespace, hardware: dict[str, Any], build: dict[str, Any], run_args: list[str]
) -> dict[str, Any]:
    return output_add_ab_result(
        args,
        hardware,
        build,
        run_args,
        fusion_field="int8_ffn_gate_up_silu_fusion_requested",
        feature_used_field="int8_ffn_gate_up_silu_fusion_used",
        enable_flag="--int8-ffn-gate-up-silu-fusion",
        disable_flag="--no-int8-ffn-gate-up-silu-fusion",
        operation="cuda_session_90hx_int8_ffn_gate_up_silu_ab",
        candidate_name="int8_ffn_gate_up_silu_fusion",
    )


def single_result(
    args: argparse.Namespace, hardware: dict[str, Any], build: dict[str, Any], run_args: list[str]
) -> dict[str, Any]:
    expect(args.out_json is not None, "the single-run profile requires --out-json")
    out_dir = args.out_dir or args.out_json.with_suffix("").with_name(
        args.out_json.stem + "_runs"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / "single.json"
    scoreboard_path = out_dir / "single.scoreboard.json"
    sample = run_bench(
        args=args,
        output_path=output_path,
        scoreboard_path=scoreboard_path,
        run_args=run_args,
    )
    return {
        "engine": "Cubulate",
        "operation": "cuda_session_90hx_profile",
        "profile": {
            "name": PROFILE_NAME,
            "cuda_visible_devices": "0",
            "logical_cuda_device": 0,
            "physical_gpu_index": EXPECTED_GPU_INDEX,
        },
        "hardware": hardware,
        "build": build,
        "model": str(args.model),
        "experiment": {"run_args": run_args, "timing_mode": "off"},
        "bench_result_path": sample["bench_result_path"],
        "scoreboard_path": sample["scoreboard_path"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--mode",
        choices=(
            "single",
            "qwen35-hybrid-output-residual-add-ab",
            "qwen35-hybrid-projection-quad-ab",
            "qwen35-hybrid-alpha-beta-warp-ab",
            "decode-layer-sequence-graph-ab",
            "int8-ffn-gate-up-silu-ab",
        ),
        default="single",
    )
    parser.add_argument("--bench-script", type=Path)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--hardware-json", type=Path)
    parser.add_argument("--nvidia-smi", type=Path, default=Path("nvidia-smi"))
    parser.add_argument(
        "--min-material-speedup-pct",
        type=float,
        default=DEFAULT_MIN_MATERIAL_SPEEDUP_PCT,
    )
    parser.add_argument("--validate-only", action="store_true")
    args, run_args = parser.parse_known_args()

    args.binary = args.binary.resolve()
    args.model = args.model.resolve()
    if args.bench_script is None:
        args.bench_script = Path(__file__).with_name("cubulate_cuda_session_int8_bench.py")
    args.bench_script = args.bench_script.resolve()
    if args.out_json is not None:
        args.out_json = args.out_json.resolve()
    if args.out_dir is not None:
        args.out_dir = args.out_dir.resolve()
    if args.hardware_json is not None:
        args.hardware_json = args.hardware_json.resolve()

    expect(args.binary.is_file(), f"binary does not exist: {args.binary}")
    expect(args.model.is_file(), f"model does not exist: {args.model}")
    expect(args.repeat > 0, "--repeat must be greater than zero")
    expect(
        args.min_material_speedup_pct >= 0.0,
        "--min-material-speedup-pct must be non-negative",
    )
    if not args.validate_only:
        expect(args.bench_script.is_file(), f"bench script does not exist: {args.bench_script}")

    run_args = list(run_args)
    if run_args and run_args[0] == "--":
        run_args = run_args[1:]
    run_args = normalize_run_args(args, run_args)

    hardware = validate_hardware(capture_hardware(args))
    build = validate_build(args.binary)
    if args.validate_only:
        result = {
            "engine": "Cubulate",
            "operation": "cuda_session_90hx_profile_validation",
            "profile": {
                "name": PROFILE_NAME,
                "cuda_visible_devices": "0",
                "logical_cuda_device": 0,
                "physical_gpu_index": EXPECTED_GPU_INDEX,
            },
            "hardware": hardware,
            "build": build,
            "normalized_run_args": run_args,
            "validated": True,
        }
    elif args.mode == "qwen35-hybrid-output-residual-add-ab":
        validate_output_add_run_args(run_args)
        result = output_add_ab_result(args, hardware, build, run_args)
    elif args.mode == "qwen35-hybrid-projection-quad-ab":
        validate_projection_quad_run_args(run_args)
        result = projection_quad_ab_result(args, hardware, build, run_args)
    elif args.mode == "qwen35-hybrid-alpha-beta-warp-ab":
        validate_alpha_beta_warp_run_args(run_args)
        result = alpha_beta_warp_ab_result(args, hardware, build, run_args)
    elif args.mode == "int8-ffn-gate-up-silu-ab":
        validate_int8_ffn_gate_up_silu_run_args(run_args)
        result = int8_ffn_gate_up_silu_ab_result(args, hardware, build, run_args)
    elif args.mode == "decode-layer-sequence-graph-ab":
        validate_decode_layer_sequence_graph_run_args(run_args)
        result = decode_layer_sequence_graph_ab_result(args, hardware, build, run_args)
    else:
        result = single_result(args, hardware, build, run_args)

    if args.out_json is not None:
        write_json(args.out_json, result)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"90HX CUDA session profile failed: {error}", file=sys.stderr)
        raise SystemExit(1)
