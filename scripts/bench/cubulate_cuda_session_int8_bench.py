#!/usr/bin/env python3
"""Repeat and summarize Cubulate CUDA session INT8 greedy-decode runs."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any


HYBRID_TIMING_FIELDS = (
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
)

LOGITS_TIMING_FIELD = "logits_projection_kernel_elapsed_ms"
STEP_TIMING_FIELD = "wall_elapsed_ms"
LAYER_SEQUENCE_TIMING_FIELD = "layer_sequence_enqueue_elapsed_ms"
LOGITS_AND_SAMPLING_TIMING_FIELD = "logits_and_sampling_elapsed_ms"
# The first generated token includes one-time decode-path effects. Keep the
# serving wall metric intact, but expose a separate steady-state metric for
# controlled same-model A/B work.
STEADY_STATE_WARMUP_STEP_COUNT = 1
FAST_DECODE_TIMING_SCHEMA = "fast_decode_v1"
FAST_DECODE_LAYER_TIMING_SCHEMA = "fast_decode_v2"
HYBRID_LAYER_TIMING_SCHEMA = "hybrid_layer_v1"
PROJECTION_TIMING_FIELDS = (
    "attention_q_projection_kernel_elapsed_ms",
    "attention_k_projection_kernel_elapsed_ms",
    "attention_v_projection_kernel_elapsed_ms",
    "attention_output_projection_kernel_elapsed_ms",
    "ffn_gate_projection_kernel_elapsed_ms",
    "ffn_up_projection_kernel_elapsed_ms",
    "ffn_down_projection_kernel_elapsed_ms",
)


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def has_flag(args: list[str], flag: str) -> bool:
    return flag in args


def read_prompt(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise RuntimeError(f"--prompt-file must contain non-empty text: {path}")
    return text.rstrip("\r\n")


def integer(payload: dict[str, Any], field: str) -> int:
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return int(value)
    raise RuntimeError(f"expected integer-like field {field}")


def numeric(payload: dict[str, Any], field: str) -> float:
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return float(value)
    raise RuntimeError(f"expected numeric field {field}")


def string(payload: dict[str, Any], field: str) -> str:
    value = payload.get(field)
    if isinstance(value, str) and value:
        return value
    raise RuntimeError(f"expected non-empty string field {field}")


def integer_list(payload: dict[str, Any], field: str) -> list[int]:
    value = payload.get(field)
    if not isinstance(value, list):
        raise RuntimeError(f"expected {field} to be a list of integer IDs")
    if not all(isinstance(item, int) for item in value):
        raise RuntimeError(f"expected {field} to contain only integer IDs")
    return [int(item) for item in value]


def summarize(values: list[float]) -> dict[str, Any]:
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


def layer_profile_signature(step_layer_profiles: list[dict[str, Any]]) -> str:
    """Compare execution topology and precision without volatile CUDA event timings."""
    timing_fields = set(PROJECTION_TIMING_FIELDS) | set(HYBRID_TIMING_FIELDS)
    normalized_steps: list[dict[str, Any]] = []
    for step in step_layer_profiles:
        layers = step.get("layers")
        expect(isinstance(layers, list), "expected layers on step profile")
        normalized_steps.append(
            {
                "step_index": step.get("step_index"),
                "token_index": step.get("token_index"),
                "layers": [
                    {field: value for field, value in layer.items() if field not in timing_fields}
                    for layer in layers
                ],
            }
        )
    return json.dumps(normalized_steps, sort_keys=True, ensure_ascii=False)


def safe_tokens_per_second(token_count: int, elapsed_ms: float) -> float:
    if token_count <= 0 or elapsed_ms <= 0.0:
        return 0.0
    return (float(token_count) * 1000.0) / elapsed_ms


def inspect_int8_repack_cache(binary: Path, cache_path: str) -> dict[str, Any]:
    completed = subprocess.run(
        [
            str(binary),
            "int8-repack-cache-inspect",
            cache_path,
            "--json",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(completed.stderr == "", completed.stderr)
    payload = json.loads(completed.stdout)
    expect(isinstance(payload, dict), "cache inspect result must be a JSON object")
    expect(payload.get("cache_ready") is True, "expected cache_ready=true from cache inspect")
    expect(payload.get("output_exists") is True, "expected cache inspect output_exists=true")
    return payload


def extract_step_layer_profiles(payload: dict[str, Any]) -> list[dict[str, Any]]:
    steps = payload.get("steps")
    expect(isinstance(steps, list) and len(steps) > 0, "expected non-empty decode steps")
    timing_active = payload.get("cuda_kernel_timing_schema") == HYBRID_LAYER_TIMING_SCHEMA
    extracted: list[dict[str, Any]] = []
    for step in steps:
        expect(isinstance(step, dict), "expected decode step object")
        layers = step.get("layers")
        expect(isinstance(layers, list) and len(layers) > 0, "expected layer summaries")
        step_layers: list[dict[str, Any]] = []
        for layer in layers:
            expect(isinstance(layer, dict), "expected layer summary object")
            layer_profile = {
                "layer_index": integer(layer, "layer_index"),
                "token_index": integer(layer, "token_index"),
                "attention_q_size": integer(layer, "attention_q_size"),
                "attention_kv_size": integer(layer, "attention_kv_size"),
                "head_count": integer(layer, "head_count"),
                "kv_head_count": integer(layer, "kv_head_count"),
                "head_dim": integer(layer, "head_dim"),
                "hybrid_state_update_ready": layer.get("hybrid_state_update_ready"),
                "kv_cache_int8": layer.get("kv_cache_int8"),
                "attention_score_int8": layer.get("attention_score_int8"),
                "attention_value_cache_int8": layer.get("attention_value_cache_int8"),
                "attention_qkv_source": layer.get("attention_qkv_source"),
                "attention_qkv_int8_runtime_ready": layer.get(
                    "attention_qkv_int8_runtime_ready"
                ),
                "attention_qkv_input_rmsnorm_int8_fused": layer.get(
                    "attention_qkv_input_rmsnorm_int8_fused"
                )
                is True,
                "attention_qkv_int8_repack_cache_used": layer.get(
                    "attention_qkv_int8_repack_cache_used"
                ),
                "attention_qkv_int8_repack_cache_path": layer.get(
                    "attention_qkv_int8_repack_cache_path"
                ),
                "attention_qkv_execution_format": layer.get(
                    "attention_qkv_execution_format"
                ),
                "int8_ffn_source": layer.get("int8_ffn_source"),
                "int8_ffn_input_rmsnorm_int8_fused": layer.get(
                    "int8_ffn_input_rmsnorm_int8_fused"
                )
                is True,
                "int8_ffn_int8_repack_cache_used": layer.get(
                    "int8_ffn_int8_repack_cache_used"
                ),
                "int8_ffn_int8_repack_cache_path": layer.get(
                    "int8_ffn_int8_repack_cache_path"
                ),
                "int8_ffn_gate_up_silu_fusion_used": layer.get(
                    "int8_ffn_gate_up_silu_fusion_used"
                ),
                "int8_ffn_execution_format": layer.get("int8_ffn_execution_format"),
            }
            if timing_active:
                for field in PROJECTION_TIMING_FIELDS:
                    layer_profile[field] = numeric(layer, field)
                for field in HYBRID_TIMING_FIELDS:
                    layer_profile[field] = numeric(layer, field)
            step_layers.append(layer_profile)
        extracted.append(
            {
                "step_index": integer(step, "step_index"),
                "token_index": integer(step, "token_index"),
                "layers": step_layers,
            }
        )
    return extracted


def build_logits_timing_profile(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("cuda_kernel_timing_schema") != HYBRID_LAYER_TIMING_SCHEMA:
        return {"available": False, "step_count": 0, "kernel_elapsed_ms": None}
    steps = payload.get("steps")
    expect(isinstance(steps, list) and steps, "expected non-empty decode steps")
    elapsed_ms = [numeric(step, LOGITS_TIMING_FIELD) for step in steps]
    return {
        "available": True,
        "step_count": len(elapsed_ms),
        "kernel_elapsed_ms": summarize(elapsed_ms),
    }


def build_fast_decode_timing_profile(payload: dict[str, Any]) -> dict[str, Any]:
    timing_schema = payload.get("cuda_kernel_timing_schema")
    if timing_schema not in (FAST_DECODE_TIMING_SCHEMA, FAST_DECODE_LAYER_TIMING_SCHEMA):
        return {
            "available": False,
            "step_count": 0,
            "layer_sequence_device_elapsed_ms": None,
            "logits_projection_device_elapsed_ms": None,
            "greedy_argmax_device_elapsed_ms": None,
        }
    steps = payload.get("steps")
    expect(isinstance(steps, list) and steps, "expected non-empty decode steps")
    expect(
        all(step.get("fast_decode_device_timing_available") is True for step in steps),
        "fast decode timing schema requires device timing on every step",
    )
    layer_elapsed_ms = [numeric(step, "layer_sequence_device_elapsed_ms") for step in steps]
    logits_elapsed_ms = [numeric(step, "logits_projection_device_elapsed_ms") for step in steps]
    greedy_argmax_timed = [step.get("greedy_argmax_device_timed") is True for step in steps]
    greedy_argmax_elapsed_ms = [
        numeric(step, "greedy_argmax_device_elapsed_ms") for step in steps
    ]
    profile = {
        "available": True,
        "schema": timing_schema,
        "step_count": len(steps),
        "layer_sequence_device_elapsed_ms": summarize(layer_elapsed_ms),
        "logits_projection_device_elapsed_ms": summarize(logits_elapsed_ms),
        "greedy_argmax_device_timed_all_steps": bool(greedy_argmax_timed)
        and all(greedy_argmax_timed),
        "greedy_argmax_device_elapsed_ms": summarize(greedy_argmax_elapsed_ms)
        if all(greedy_argmax_timed)
        else None,
    }
    if timing_schema == FAST_DECODE_LAYER_TIMING_SCHEMA:
        expect(
            all(step.get("fast_decode_layer_breakdown_available") is True for step in steps),
            "fast decode v2 requires a layer category breakdown on every step",
        )
        profile["hybrid_layer_sequence_device_elapsed_ms"] = summarize(
            [numeric(step, "hybrid_layer_sequence_device_elapsed_ms") for step in steps]
        )
        profile["standard_layer_sequence_device_elapsed_ms"] = summarize(
            [numeric(step, "standard_layer_sequence_device_elapsed_ms") for step in steps]
        )
    return profile


def build_logits_hot_path_profile(payload: dict[str, Any]) -> dict[str, Any]:
    steps = payload.get("steps")
    expect(isinstance(steps, list) and steps, "expected non-empty decode steps")
    fused = [step.get("output_weight_input_rmsnorm_int8_fused") is True for step in steps]
    reused = [step.get("logits_output_buffer_reused") is True for step in steps]
    return {
        "step_count": len(steps),
        "input_rmsnorm_int8_fused_step_count": sum(fused),
        "input_rmsnorm_int8_fused_all_steps": bool(fused) and all(fused),
        "output_buffer_reused_step_count": sum(reused),
        "output_buffer_reused_all_steps": bool(reused) and all(reused),
    }


def build_decode_step_timing_profile(payload: dict[str, Any]) -> dict[str, Any]:
    steps = payload.get("steps")
    expect(isinstance(steps, list) and steps, "expected non-empty decode steps")
    elapsed_ms = [numeric(step, STEP_TIMING_FIELD) for step in steps]
    layer_sequence_elapsed_ms = [numeric(step, LAYER_SEQUENCE_TIMING_FIELD) for step in steps]
    logits_and_sampling_elapsed_ms = [
        numeric(step, LOGITS_AND_SAMPLING_TIMING_FIELD) for step in steps
    ]
    steady_state_elapsed_ms = elapsed_ms[STEADY_STATE_WARMUP_STEP_COUNT:]
    return {
        "step_count": len(elapsed_ms),
        "wall_elapsed_ms": summarize(elapsed_ms),
        "per_step_wall_elapsed_ms": elapsed_ms,
        "steady_state_warmup_step_count": min(
            STEADY_STATE_WARMUP_STEP_COUNT, len(elapsed_ms)
        ),
        "steady_state_step_count": len(steady_state_elapsed_ms),
        "steady_state_per_step_wall_elapsed_ms": steady_state_elapsed_ms,
        "steady_state_step_wall_elapsed_ms": summarize(steady_state_elapsed_ms)
        if steady_state_elapsed_ms
        else None,
        "steady_state_tokens_per_second": safe_tokens_per_second(
            len(steady_state_elapsed_ms), sum(steady_state_elapsed_ms)
        ),
        "layer_sequence_enqueue_elapsed_ms": summarize(layer_sequence_elapsed_ms),
        "logits_and_sampling_elapsed_ms": summarize(logits_and_sampling_elapsed_ms),
    }


def build_layer_host_timing_profile(payload: dict[str, Any]) -> dict[str, Any]:
    steps = payload.get("steps")
    expect(isinstance(steps, list) and steps, "expected non-empty decode steps")
    by_layer: dict[int, list[float]] = {}
    for step in steps:
        layers = step.get("layers")
        expect(isinstance(layers, list) and layers, "expected non-empty decode layer summaries")
        for layer in layers:
            layer_index = integer(layer, "layer_index")
            by_layer.setdefault(layer_index, []).append(numeric(layer, "layer_wall_elapsed_ms"))
    return {
        "step_count": len(steps),
        "per_layer": [
            {
                "layer_index": layer_index,
                "sample_count": len(samples),
                "layer_wall_elapsed_ms": summarize(samples),
            }
            for layer_index, samples in sorted(by_layer.items())
        ],
    }


def build_layer_topology(step_layer_profiles: list[dict[str, Any]]) -> dict[str, Any]:
    expect(step_layer_profiles, "expected non-empty step layer profiles")

    def topology_signature_for_step(step: dict[str, Any]) -> list[dict[str, Any]]:
        layers = step.get("layers")
        expect(isinstance(layers, list) and layers, "expected layers on step profile")
        return [
            {
                "layer_index": int(layer["layer_index"]),
                "hybrid_state_update_ready": layer.get("hybrid_state_update_ready") is True,
                "attention_kv_size": int(layer["attention_kv_size"]),
                "kv_head_count": int(layer["kv_head_count"]),
            }
            for layer in layers
        ]

    step_signatures = [topology_signature_for_step(step) for step in step_layer_profiles]
    first_signature = step_signatures[0]
    consistent_across_steps = all(signature == first_signature for signature in step_signatures[1:])

    hybrid_layer_indices = [
        layer["layer_index"] for layer in first_signature if layer["hybrid_state_update_ready"] is True
    ]
    full_attention_layer_indices = [
        layer["layer_index"] for layer in first_signature if layer["hybrid_state_update_ready"] is False
    ]
    attention_kv_active_layer_indices = [
        layer["layer_index"] for layer in first_signature if layer["attention_kv_size"] > 0
    ]

    def fmt_indices(indices: list[int]) -> str:
        if not indices:
            return "none"
        return ",".join(str(index) for index in indices)

    return {
        "layers_per_step": len(first_signature),
        "hybrid_layer_count": len(hybrid_layer_indices),
        "full_attention_layer_count": len(full_attention_layer_indices),
        "attention_kv_active_layer_count": len(attention_kv_active_layer_indices),
        "hybrid_layer_indices": hybrid_layer_indices,
        "full_attention_layer_indices": full_attention_layer_indices,
        "attention_kv_active_layer_indices": attention_kv_active_layer_indices,
        "topology_consistent_across_steps": consistent_across_steps,
        "signature": (
            f"layers={len(first_signature)};"
            f"hybrid={fmt_indices(hybrid_layer_indices)};"
            f"full={fmt_indices(full_attention_layer_indices)};"
            f"kv={fmt_indices(attention_kv_active_layer_indices)}"
        ),
    }


def build_standard_attention_rmsnorm_fusion_profile(
    step_layer_profiles: list[dict[str, Any]]
) -> dict[str, Any]:
    standard_layers: dict[int, list[bool]] = {}
    for step in step_layer_profiles:
        layers = step.get("layers")
        expect(isinstance(layers, list), "expected layers on step profile")
        for layer in layers:
            if layer.get("hybrid_state_update_ready") is True:
                continue
            layer_index = integer(layer, "layer_index")
            standard_layers.setdefault(layer_index, []).append(
                layer.get("attention_qkv_input_rmsnorm_int8_fused") is True
            )

    per_layer = [
        {
            "layer_index": layer_index,
            "sample_count": len(samples),
            "fused_sample_count": sum(samples),
            "fused_all_samples": all(samples),
        }
        for layer_index, samples in sorted(standard_layers.items())
    ]
    return {
        "standard_attention_layer_count": len(standard_layers),
        "fused_standard_attention_layer_count": sum(
            entry["fused_all_samples"] is True for entry in per_layer
        ),
        "fused_all_standard_attention_layers": bool(per_layer)
        and all(entry["fused_all_samples"] is True for entry in per_layer),
        "per_layer": per_layer,
    }


def build_int8_ffn_rmsnorm_fusion_profile(
    step_layer_profiles: list[dict[str, Any]]
) -> dict[str, Any]:
    layer_samples: dict[int, list[bool]] = {}
    for step in step_layer_profiles:
        layers = step.get("layers")
        expect(isinstance(layers, list), "expected layers on step profile")
        for layer in layers:
            layer_index = integer(layer, "layer_index")
            layer_samples.setdefault(layer_index, []).append(
                layer.get("int8_ffn_input_rmsnorm_int8_fused") is True
            )

    per_layer = [
        {
            "layer_index": layer_index,
            "sample_count": len(samples),
            "fused_sample_count": sum(samples),
            "fused_all_samples": all(samples),
        }
        for layer_index, samples in sorted(layer_samples.items())
    ]
    return {
        "int8_ffn_layer_count": len(layer_samples),
        "fused_int8_ffn_layer_count": sum(
            entry["fused_all_samples"] is True for entry in per_layer
        ),
        "fused_all_int8_ffn_layers": bool(per_layer)
        and all(entry["fused_all_samples"] is True for entry in per_layer),
        "per_layer": per_layer,
    }


def build_int8_ffn_gate_up_silu_fusion_profile(
    step_layer_profiles: list[dict[str, Any]]
) -> dict[str, Any]:
    """Summarize actual gate/up + SiLU fusion use across every reported FFN layer."""
    layer_samples: dict[int, list[bool]] = {}
    for step in step_layer_profiles:
        layers = step.get("layers")
        expect(isinstance(layers, list), "expected layers on step profile")
        for layer in layers:
            layer_index = integer(layer, "layer_index")
            value = layer.get("int8_ffn_gate_up_silu_fusion_used")
            expect(isinstance(value, bool), "expected boolean int8 FFN gate/up SiLU use")
            layer_samples.setdefault(layer_index, []).append(value)

    per_layer = [
        {
            "layer_index": layer_index,
            "sample_count": len(samples),
            "fused_sample_count": sum(samples),
            "fused_all_samples": all(samples),
        }
        for layer_index, samples in sorted(layer_samples.items())
    ]
    return {
        "int8_ffn_layer_count": len(layer_samples),
        "fused_int8_ffn_gate_up_silu_layer_count": sum(
            entry["fused_all_samples"] is True for entry in per_layer
        ),
        "fused_all_int8_ffn_gate_up_silu_layers": bool(per_layer)
        and all(entry["fused_all_samples"] is True for entry in per_layer),
        "per_layer": per_layer,
    }


def build_hybrid_kernel_profile(step_layer_profiles: list[dict[str, Any]]) -> dict[str, Any]:
    expect(step_layer_profiles, "expected non-empty step layer profiles")
    layer_buckets: dict[int, list[dict[str, Any]]] = {}
    entry_count = 0
    for step in step_layer_profiles:
        layers = step.get("layers")
        expect(isinstance(layers, list), "expected layers on step profile")
        for layer in layers:
            if layer.get("hybrid_state_update_ready") is not True:
                continue
            if any(field not in layer for field in HYBRID_TIMING_FIELDS):
                return {
                    "available": False,
                    "entry_count": 0,
                    "timing_fields": list(HYBRID_TIMING_FIELDS),
                    "per_layer": [],
                }
            expect(isinstance(layer.get("layer_index"), int), "expected hybrid layer_index")
            layer_index = int(layer["layer_index"])
            layer_buckets.setdefault(layer_index, []).append(layer)
            entry_count += 1

    if not layer_buckets:
        return {
            "available": False,
            "entry_count": 0,
            "timing_fields": list(HYBRID_TIMING_FIELDS),
            "per_layer": [],
        }

    per_layer = []
    for layer_index in sorted(layer_buckets):
        samples = layer_buckets[layer_index]
        layer_profile: dict[str, Any] = {
            "layer_index": layer_index,
            "sample_count": len(samples),
            "token_indices": [int(sample["token_index"]) for sample in samples],
        }
        for field in HYBRID_TIMING_FIELDS:
            layer_profile[field] = summarize([float(sample[field]) for sample in samples])
        per_layer.append(layer_profile)
    return {
        "available": True,
        "entry_count": entry_count,
        "timing_fields": list(HYBRID_TIMING_FIELDS),
        "per_layer": per_layer,
    }


def expected_int8_execution_formats(
    requested_weight_bits: int,
    requested_weight_profile: str,
    w6_policy_active: bool,
    w6_gate_up_bits: int | None,
    w6_down_bits: int | None,
) -> tuple[str, str] | None:
    expected_profiles = {
        4: (
            "w4",
            "ExecW4A8RowwiseSymmetric",
            "ExecW4A8RowwiseSymmetric",
        ),
        8: (
            "w8",
            "ExecW8A8RowwiseSymmetric",
            "ExecW8A8RowwiseSymmetric",
        ),
    }
    if requested_weight_bits == 6:
        if (
            requested_weight_profile not in ("balanced-w6", "manifest-w6")
            or not w6_policy_active
            or w6_gate_up_bits not in (4, 8)
            or w6_down_bits not in (4, 8)
        ):
            return None
        if w6_gate_up_bits == w6_down_bits == 4:
            return "ExecW8A8RowwiseSymmetric", "ExecW4A8RowwiseSymmetric"
        if w6_gate_up_bits == w6_down_bits == 8:
            return "ExecW8A8RowwiseSymmetric", "ExecW8A8RowwiseSymmetric"
        return "ExecW8A8RowwiseSymmetric", "MixedW4W8A8RowwiseSymmetric"

    expected = expected_profiles.get(requested_weight_bits)
    if expected is None or requested_weight_profile != expected[0]:
        return None
    return expected[1], expected[2]


def step_layer_profiles_int8_ready(
    step_layer_profiles: list[dict[str, Any]],
    requested_weight_bits: int,
    requested_weight_profile: str,
    w6_policy_active: bool,
    w6_gate_up_bits: int | None,
    w6_down_bits: int | None,
) -> bool:
    expected_formats = expected_int8_execution_formats(
        requested_weight_bits,
        requested_weight_profile,
        w6_policy_active,
        w6_gate_up_bits,
        w6_down_bits,
    )
    if expected_formats is None:
        return False
    expected_attention_format, expected_ffn_format = expected_formats
    for step in step_layer_profiles:
        layers = step.get("layers")
        if not isinstance(layers, list):
            return False
        for layer in layers:
            if layer["attention_qkv_source"] not in ("gguf_repacked_cuda", "nxi8_cache_cuda"):
                return False
            if layer["attention_qkv_int8_runtime_ready"] is not True:
                return False
            if layer["attention_qkv_execution_format"] != expected_attention_format:
                return False
            if layer["int8_ffn_source"] not in ("gguf_repacked_cuda", "nxi8_cache_cuda"):
                return False
            if layer["int8_ffn_execution_format"] != expected_ffn_format:
                return False
    return True


def step_layer_profiles_int8_kv_score_ready(
    step_layer_profiles: list[dict[str, Any]], expect_int8_kv: bool
) -> bool:
    for step in step_layer_profiles:
        layers = step.get("layers")
        if not isinstance(layers, list):
            return False
        for layer in layers:
            has_kv = int(layer["attention_kv_size"]) > 0
            expected = expect_int8_kv and has_kv
            if layer.get("kv_cache_int8") is not expected:
                return False
            if layer.get("attention_score_int8") is not expected:
                return False
            if layer.get("attention_value_cache_int8") is not expected:
                return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--command", default="cuda-session-greedy-decode")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--scoreboard-out", type=Path)
    args, run_args = parser.parse_known_args()

    args.binary = args.binary.resolve()
    args.model = args.model.resolve()
    if args.out_json is not None:
        args.out_json = args.out_json.resolve()
    if args.scoreboard_out is not None:
        args.scoreboard_out = args.scoreboard_out.resolve()

    expect(args.binary.is_file(), f"binary does not exist: {args.binary}")
    expect(args.model.is_file(), f"model does not exist: {args.model}")
    expect(args.repeat > 0, "--repeat must be greater than zero")
    expect(
        args.command in ("cuda-session-greedy-decode", "cuda-session-greedy-decode-int8-ffn"),
        "--command must be cuda-session-greedy-decode or cuda-session-greedy-decode-int8-ffn",
    )

    run_args = list(run_args)
    if run_args and run_args[0] == "--":
        run_args = run_args[1:]

    expect(
        not (args.prompt_file is not None and has_flag(run_args, "--prompt")),
        "bench prompt-file cannot be combined with command-side --prompt",
    )
    if not has_flag(run_args, "--cuda-kernel-timing"):
        run_args.extend(["--cuda-kernel-timing", "hybrid-layer-v1"])

    command = [str(args.binary), args.command, str(args.model), *run_args]
    if args.prompt_file is not None:
        command.extend(["--prompt", read_prompt(args.prompt_file)])

    runs: list[dict[str, Any]] = []
    for index in range(args.repeat):
        wall_start = time.perf_counter()
        completed = subprocess.run(
            command,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        wall_elapsed_ms = (time.perf_counter() - wall_start) * 1000.0
        expect(completed.stderr == "", completed.stderr)
        payload = json.loads(completed.stdout)
        expect(isinstance(payload, dict), "JSON root must be an object")
        expect(payload.get("decode_ready") is True, "expected decode_ready=true")
        expect(payload.get("session_prepared") is True, "expected session_prepared=true")
        step_layer_profiles = extract_step_layer_profiles(payload)
        generated_token_count = integer(payload, "generated_token_count")
        prefill_token_count = integer(payload, "prefill_token_count")
        prefill_wall_ms = numeric(payload, "prefill_wall_ms")
        prompt_evaluation_wall_ms = numeric(payload, "prompt_evaluation_wall_ms")
        decode_wall_ms = numeric(payload, "decode_wall_ms")
        prepare_wall_ms = numeric(payload, "prepare_wall_ms")
        run_result = {
            "index": index,
            "source": payload.get("source"),
            "operation": payload.get("operation"),
            "wall_elapsed_ms": wall_elapsed_ms,
            "prepare_wall_ms": prepare_wall_ms,
            "prefill_wall_ms": prefill_wall_ms,
            "prompt_evaluation_wall_ms": prompt_evaluation_wall_ms,
            "decode_wall_ms": decode_wall_ms,
            "prefill_batch_used": payload.get("prefill_batch_used") is True,
            "prefill_batch_requested": payload.get("prefill_batch_requested") is True,
            "prefill_plus_decode_wall_ms": prefill_wall_ms + decode_wall_ms,
            "prepare_plus_decode_wall_ms": prepare_wall_ms + prefill_wall_ms + decode_wall_ms,
            "decode_ready": payload.get("decode_ready"),
            "inference_ready": payload.get("inference_ready"),
            "cuda_kernel_timing_requested": payload.get("cuda_kernel_timing_requested"),
            "cuda_kernel_timing_active": payload.get("cuda_kernel_timing_active"),
            "cuda_kernel_timing_schema": payload.get("cuda_kernel_timing_schema"),
            "logits_input_rmsnorm_int8_fusion_requested": payload.get(
                "logits_input_rmsnorm_int8_fusion_requested"
            )
            is True,
            "logits_output_buffer_reuse_requested": payload.get(
                "logits_output_buffer_reuse_requested"
            )
            is True,
            "qwen35_hybrid_output_residual_add_fusion_requested": payload.get(
                "qwen35_hybrid_output_residual_add_fusion_requested"
            )
            is True,
            "qwen35_hybrid_conv_prepare_fusion_requested": payload.get(
                "qwen35_hybrid_conv_prepare_fusion_requested"
            )
            is True,
            "qwen35_hybrid_alpha_beta_warp_requested": payload.get(
                "qwen35_hybrid_alpha_beta_warp_requested"
            )
            is True,
            "qwen35_hybrid_projection_quad_fusion_requested": payload.get(
                "qwen35_hybrid_projection_quad_fusion_requested"
            )
            is True,
            "decode_layer_sequence_graph_requested": payload.get(
                "decode_layer_sequence_graph_requested"
            )
            is True,
            "decode_layer_sequence_graph_available": payload.get(
                "decode_layer_sequence_graph_available"
            )
            is True,
            "decode_layer_sequence_graph_used": payload.get("decode_layer_sequence_graph_used")
            is True,
            "int8_ffn_gate_up_silu_fusion_requested": payload.get(
                "int8_ffn_gate_up_silu_fusion_requested"
            )
            is True,
            "int8_ffn_gate_up_silu_fusion_used": bool(step_layer_profiles)
            and all(
                layer.get("int8_ffn_gate_up_silu_fusion_used") is True
                for step in step_layer_profiles
                for layer in step["layers"]
            ),
            "session_layer_runner_ready": payload.get("session_layer_runner_ready"),
            "model_uploaded_bytes_total": integer(payload, "model_uploaded_bytes_total"),
            "runner_cached_executor_count": integer(payload, "runner_cached_executor_count"),
            "runner_executor_create_count": integer(payload, "runner_executor_create_count"),
            "runner_executor_hit_count": integer(payload, "runner_executor_hit_count"),
            "runner_cached_int8_weight_count": integer(
                payload, "runner_cached_int8_weight_count"
            ),
            "runner_cached_int8_weight_value_bytes": integer(
                payload, "runner_cached_int8_weight_value_bytes"
            ),
            "runner_cached_int8_weight_row_scale_bytes": integer(
                payload, "runner_cached_int8_weight_row_scale_bytes"
            ),
            "runner_cached_int8_weight_total_bytes": integer(
                payload, "runner_cached_int8_weight_total_bytes"
            ),
            "runner_int8_weight_create_count": integer(
                payload, "runner_int8_weight_create_count"
            ),
            "runner_int8_weight_hit_count": integer(payload, "runner_int8_weight_hit_count"),
            "prefill_token_count": prefill_token_count,
            "generated_token_count": generated_token_count,
            "prompt_token_index": integer(payload, "prompt_token_index"),
            "max_new_tokens": integer(payload, "max_new_tokens"),
            "step_count": integer(payload, "step_count"),
            "layer_start": integer(payload, "layer_start"),
            "layer_count": integer(payload, "layer_count"),
            "layer_end_exclusive": integer(payload, "layer_end_exclusive"),
            "layers_per_step": integer(payload, "layers_per_step"),
            "bytes_per_element": integer(payload, "bytes_per_element"),
            "context_length": integer(payload, "context_length"),
            "kv_bytes_total": integer(payload, "kv_bytes_total"),
            "cuda_int8_weight_bits": integer(payload, "cuda_int8_weight_bits"),
            "cuda_int8_weight_profile": string(payload, "cuda_int8_weight_profile"),
            "cuda_w6_policy_active": payload.get("cuda_w6_policy_active") is True,
            "cuda_w6_policy_name": payload.get("cuda_w6_policy_name"),
            "cuda_w6_policy_source": payload.get("cuda_w6_policy_source"),
            "cuda_w6_policy_manifest_path": payload.get("cuda_w6_policy_manifest_path"),
            "cuda_w6_policy_ffn_gate_up_effective_bits": (
                integer(payload, "cuda_w6_policy_ffn_gate_up_effective_bits")
                if payload.get("cuda_w6_policy_active") is True
                else None
            ),
            "cuda_w6_policy_ffn_down_effective_bits": (
                integer(payload, "cuda_w6_policy_ffn_down_effective_bits")
                if payload.get("cuda_w6_policy_active") is True
                else None
            ),
            "weight_execution_policy": string(payload, "weight_execution_policy"),
            "activation_execution_policy": string(payload, "activation_execution_policy"),
            "attention_core_precision": string(payload, "attention_core_precision"),
            "kv_cache_precision": string(payload, "kv_cache_precision"),
            "precision_policy_summary": string(payload, "precision_policy_summary"),
            "generated_token_ids": integer_list(payload, "generated_token_ids"),
            "persisted_int8_repack_cache_loaded": payload.get(
                "persisted_int8_repack_cache_loaded"
            ),
            "persisted_int8_repack_cache_path": payload.get(
                "persisted_int8_repack_cache_path"
            ),
            "persisted_int8_repack_cache_tensor_count": integer(
                payload, "persisted_int8_repack_cache_tensor_count"
            ),
            "persisted_int8_repack_cache_version": integer(
                payload, "persisted_int8_repack_cache_version"
            ),
            "persisted_int8_repack_cache_selection_kind": payload.get(
                "persisted_int8_repack_cache_selection_kind"
            ),
            "persisted_int8_repack_cache_selection_cuda_session_tensors_selected": payload.get(
                "persisted_int8_repack_cache_selection_cuda_session_tensors_selected"
            ),
            "persisted_int8_repack_cache_selection_layer_start": integer(
                payload, "persisted_int8_repack_cache_selection_layer_start"
            ),
            "persisted_int8_repack_cache_selection_layer_count": integer(
                payload, "persisted_int8_repack_cache_selection_layer_count"
            ),
            "persisted_int8_repack_cache_selection_layer_end_exclusive": integer(
                payload, "persisted_int8_repack_cache_selection_layer_end_exclusive"
            ),
            "execution_weights_fully_cache_backed": payload.get(
                "execution_weights_fully_cache_backed"
            ),
            "execution_weight_tensor_count": integer(payload, "execution_weight_tensor_count"),
            "execution_cache_backed_tensor_count": integer(
                payload, "execution_cache_backed_tensor_count"
            ),
            "execution_gguf_fallback_tensor_count": integer(
                payload, "execution_gguf_fallback_tensor_count"
            ),
            "execution_cache_coverage_ratio": numeric(payload, "execution_cache_coverage_ratio"),
            "execution_weight_tensor_names": payload.get("execution_weight_tensor_names"),
            "execution_cache_backed_tensor_names": payload.get(
                "execution_cache_backed_tensor_names"
            ),
            "execution_gguf_fallback_tensor_names": payload.get(
                "execution_gguf_fallback_tensor_names"
            ),
            "step_layer_profiles": step_layer_profiles,
            "logits_timing_profile": build_logits_timing_profile(payload),
            "fast_decode_timing_profile": build_fast_decode_timing_profile(payload),
            "logits_hot_path_profile": build_logits_hot_path_profile(payload),
            "decode_step_timing_profile": build_decode_step_timing_profile(payload),
            "layer_host_timing_profile": build_layer_host_timing_profile(payload),
            "reported_prefill_tokens_per_second": safe_tokens_per_second(
                prefill_token_count, prefill_wall_ms
            ),
            "reported_decode_tokens_per_second": safe_tokens_per_second(
                generated_token_count, decode_wall_ms
            ),
            "reported_generated_tokens_per_second": safe_tokens_per_second(
                generated_token_count, decode_wall_ms
            ),
            "reported_total_tokens_per_second": safe_tokens_per_second(
                prefill_token_count + generated_token_count, prefill_wall_ms + decode_wall_ms
            ),
            "end_to_end_generated_tokens_per_second": safe_tokens_per_second(
                generated_token_count, wall_elapsed_ms
            ),
            "end_to_end_total_tokens_per_second": safe_tokens_per_second(
                prefill_token_count + generated_token_count, wall_elapsed_ms
            ),
        }
        runs.append(run_result)

    layer_signatures = [layer_profile_signature(run["step_layer_profiles"]) for run in runs]
    runner_signatures = [
        (
            run["runner_cached_executor_count"],
            run["runner_executor_create_count"],
            run["runner_executor_hit_count"],
            run["runner_cached_int8_weight_count"],
            run["runner_cached_int8_weight_value_bytes"],
            run["runner_cached_int8_weight_row_scale_bytes"],
            run["runner_cached_int8_weight_total_bytes"],
            run["model_uploaded_bytes_total"],
            run["runner_int8_weight_create_count"],
            run["runner_int8_weight_hit_count"],
        )
        for run in runs
    ]
    cache_signatures = [
        (
            run["persisted_int8_repack_cache_loaded"],
            run["persisted_int8_repack_cache_path"],
            run["persisted_int8_repack_cache_tensor_count"],
            run["persisted_int8_repack_cache_version"],
            run["persisted_int8_repack_cache_selection_kind"],
            run["persisted_int8_repack_cache_selection_cuda_session_tensors_selected"],
            run["persisted_int8_repack_cache_selection_layer_start"],
            run["persisted_int8_repack_cache_selection_layer_count"],
            run["persisted_int8_repack_cache_selection_layer_end_exclusive"],
        )
        for run in runs
    ]
    execution_coverage_signatures = [
        (
            run["execution_weights_fully_cache_backed"],
            run["execution_weight_tensor_count"],
            run["execution_cache_backed_tensor_count"],
            run["execution_gguf_fallback_tensor_count"],
            run["execution_cache_coverage_ratio"],
            json.dumps(run["execution_weight_tensor_names"], ensure_ascii=False),
            json.dumps(run["execution_cache_backed_tensor_names"], ensure_ascii=False),
            json.dumps(run["execution_gguf_fallback_tensor_names"], ensure_ascii=False),
        )
        for run in runs
    ]
    precision_policy_signatures = [
        (
            run["cuda_int8_weight_bits"],
            run["cuda_int8_weight_profile"],
            run["cuda_w6_policy_active"],
            run["cuda_w6_policy_name"],
            run["cuda_w6_policy_source"],
            run["cuda_w6_policy_manifest_path"],
            run["cuda_w6_policy_ffn_gate_up_effective_bits"],
            run["cuda_w6_policy_ffn_down_effective_bits"],
            run["weight_execution_policy"],
            run["activation_execution_policy"],
            run["attention_core_precision"],
            run["kv_cache_precision"],
            run["precision_policy_summary"],
        )
        for run in runs
    ]
    logits_hot_path_signatures = [
        (
            run["logits_input_rmsnorm_int8_fusion_requested"],
            run["logits_output_buffer_reuse_requested"],
            json.dumps(run["logits_hot_path_profile"], sort_keys=True),
        )
        for run in runs
    ]
    cuda_timing_signatures = [
        (
            run["cuda_kernel_timing_requested"],
            run["cuda_kernel_timing_active"],
            run["cuda_kernel_timing_schema"],
        )
        for run in runs
    ]
    qwen35_hybrid_output_residual_add_fusion_signatures = [
        run["qwen35_hybrid_output_residual_add_fusion_requested"] for run in runs
    ]
    qwen35_hybrid_conv_prepare_fusion_signatures = [
        run["qwen35_hybrid_conv_prepare_fusion_requested"] for run in runs
    ]
    qwen35_hybrid_alpha_beta_warp_signatures = [
        run["qwen35_hybrid_alpha_beta_warp_requested"] for run in runs
    ]
    qwen35_hybrid_projection_quad_fusion_signatures = [
        run["qwen35_hybrid_projection_quad_fusion_requested"] for run in runs
    ]
    decode_layer_sequence_graph_signatures = [
        (
            run["decode_layer_sequence_graph_requested"],
            run["decode_layer_sequence_graph_available"],
            run["decode_layer_sequence_graph_used"],
        )
        for run in runs
    ]
    int8_ffn_gate_up_silu_fusion_signatures = [
        (
            run["int8_ffn_gate_up_silu_fusion_requested"],
            run["int8_ffn_gate_up_silu_fusion_used"],
        )
        for run in runs
    ]
    generated_token_id_signatures = [
        tuple(int(token_id) for token_id in run["generated_token_ids"]) for run in runs
    ]
    generated_token_ids_consistent = all_equal(generated_token_id_signatures)
    prefill_batch_used_signatures = [run["prefill_batch_used"] for run in runs]
    prefill_batch_requested_signatures = [run["prefill_batch_requested"] for run in runs]
    stable_generated_token_ids = (
        list(runs[0]["generated_token_ids"]) if generated_token_ids_consistent else None
    )
    layer_topology = build_layer_topology(runs[0]["step_layer_profiles"])
    standard_attention_rmsnorm_fusion_profile = build_standard_attention_rmsnorm_fusion_profile(
        runs[0]["step_layer_profiles"]
    )
    int8_ffn_rmsnorm_fusion_profile = build_int8_ffn_rmsnorm_fusion_profile(
        runs[0]["step_layer_profiles"]
    )
    int8_ffn_gate_up_silu_fusion_profile = build_int8_ffn_gate_up_silu_fusion_profile(
        runs[0]["step_layer_profiles"]
    )
    hybrid_kernel_profile = build_hybrid_kernel_profile(runs[0]["step_layer_profiles"])
    runner_profile = {
        "consistent_across_runs": all_equal(runner_signatures),
        "runner_cached_executor_count": runs[0]["runner_cached_executor_count"],
        "runner_executor_create_count": runs[0]["runner_executor_create_count"],
        "runner_executor_hit_count": runs[0]["runner_executor_hit_count"],
        "runner_cached_int8_weight_count": runs[0]["runner_cached_int8_weight_count"],
        "runner_cached_int8_weight_value_bytes": runs[0][
            "runner_cached_int8_weight_value_bytes"
        ],
        "runner_cached_int8_weight_row_scale_bytes": runs[0][
            "runner_cached_int8_weight_row_scale_bytes"
        ],
        "runner_cached_int8_weight_total_bytes": runs[0]["runner_cached_int8_weight_total_bytes"],
        "runner_int8_weight_create_count": runs[0]["runner_int8_weight_create_count"],
        "runner_int8_weight_hit_count": runs[0]["runner_int8_weight_hit_count"],
    }
    device_weight_memory_profile = {
        "consistent_across_runs": all_equal(
            [
                (
                    run["model_uploaded_bytes_total"],
                    run["runner_cached_int8_weight_total_bytes"],
                )
                for run in runs
            ]
        ),
        "model_uploaded_bytes_total": runs[0]["model_uploaded_bytes_total"],
        "cached_rowwise_execution_weight_bytes": runs[0][
            "runner_cached_int8_weight_total_bytes"
        ],
        "model_uploaded_plus_cached_rowwise_execution_weight_bytes": runs[0][
            "model_uploaded_bytes_total"
        ]
        + runs[0]["runner_cached_int8_weight_total_bytes"],
    }
    source_profile = {
        "consistent_across_runs": all_equal(layer_signatures),
        "step_layer_profiles": runs[0]["step_layer_profiles"],
        "layer_topology": layer_topology,
        "standard_attention_rmsnorm_fusion_profile": standard_attention_rmsnorm_fusion_profile,
        "int8_ffn_rmsnorm_fusion_profile": int8_ffn_rmsnorm_fusion_profile,
        "int8_ffn_gate_up_silu_fusion_profile": int8_ffn_gate_up_silu_fusion_profile,
        "hybrid_kernel_profile": hybrid_kernel_profile,
        "logits_timing_profile": runs[0]["logits_timing_profile"],
        "fast_decode_timing_profile": runs[0]["fast_decode_timing_profile"],
        "logits_hot_path_profile": runs[0]["logits_hot_path_profile"],
        "decode_step_timing_profile": runs[0]["decode_step_timing_profile"],
        "layer_host_timing_profile": runs[0]["layer_host_timing_profile"],
    }
    precision_policy_profile = {
        "consistent_across_runs": all_equal(precision_policy_signatures),
        "cuda_int8_weight_bits": runs[0]["cuda_int8_weight_bits"],
        "cuda_int8_weight_profile": runs[0]["cuda_int8_weight_profile"],
        "cuda_w6_policy_active": runs[0]["cuda_w6_policy_active"],
        "cuda_w6_policy_name": runs[0]["cuda_w6_policy_name"],
        "cuda_w6_policy_source": runs[0]["cuda_w6_policy_source"],
        "cuda_w6_policy_manifest_path": runs[0]["cuda_w6_policy_manifest_path"],
        "cuda_w6_policy_ffn_gate_up_effective_bits": runs[0][
            "cuda_w6_policy_ffn_gate_up_effective_bits"
        ],
        "cuda_w6_policy_ffn_down_effective_bits": runs[0][
            "cuda_w6_policy_ffn_down_effective_bits"
        ],
        "weight_execution_policy": runs[0]["weight_execution_policy"],
        "activation_execution_policy": runs[0]["activation_execution_policy"],
        "attention_core_precision": runs[0]["attention_core_precision"],
        "kv_cache_precision": runs[0]["kv_cache_precision"],
        "precision_policy_summary": runs[0]["precision_policy_summary"],
    }
    expected_formats = expected_int8_execution_formats(
        precision_policy_profile["cuda_int8_weight_bits"],
        precision_policy_profile["cuda_int8_weight_profile"],
        precision_policy_profile["cuda_w6_policy_active"],
        precision_policy_profile["cuda_w6_policy_ffn_gate_up_effective_bits"],
        precision_policy_profile["cuda_w6_policy_ffn_down_effective_bits"],
    )
    precision_policy_profile["expected_attention_qkv_execution_format"] = (
        expected_formats[0] if expected_formats is not None else None
    )
    precision_policy_profile["expected_int8_ffn_execution_format"] = (
        expected_formats[1] if expected_formats is not None else None
    )
    cache_profile = {
        "loaded_all_runs": all(
            run["persisted_int8_repack_cache_loaded"] is True for run in runs
        ),
        "consistent_across_runs": all_equal(cache_signatures),
        "persisted_int8_repack_cache_path": runs[0]["persisted_int8_repack_cache_path"],
        "persisted_int8_repack_cache_tensor_count": runs[0][
            "persisted_int8_repack_cache_tensor_count"
        ],
        "persisted_int8_repack_cache_version": runs[0][
            "persisted_int8_repack_cache_version"
        ],
        "persisted_int8_repack_cache_selection_kind": runs[0][
            "persisted_int8_repack_cache_selection_kind"
        ],
        "persisted_int8_repack_cache_selection_cuda_session_tensors_selected": runs[0][
            "persisted_int8_repack_cache_selection_cuda_session_tensors_selected"
        ],
        "persisted_int8_repack_cache_selection_layer_start": runs[0][
            "persisted_int8_repack_cache_selection_layer_start"
        ],
        "persisted_int8_repack_cache_selection_layer_count": runs[0][
            "persisted_int8_repack_cache_selection_layer_count"
        ],
        "persisted_int8_repack_cache_selection_layer_end_exclusive": runs[0][
            "persisted_int8_repack_cache_selection_layer_end_exclusive"
        ],
        "persisted_int8_repack_cache_output_bytes": 0,
        "persisted_int8_repack_cache_selected_tensor_count": 0,
        "persisted_int8_repack_cache_repacked_value_bytes_total": 0,
        "persisted_int8_repack_cache_repacked_row_scale_bytes_total": 0,
        "persisted_int8_repack_cache_repacked_total_bytes_total": 0,
        "persisted_int8_repack_cache_weighted_mean_abs_error": None,
        "persisted_int8_repack_cache_max_abs_error": None,
    }
    if (
        cache_profile["loaded_all_runs"] is True
        and cache_profile["consistent_across_runs"] is True
        and isinstance(cache_profile["persisted_int8_repack_cache_path"], str)
        and cache_profile["persisted_int8_repack_cache_path"]
    ):
        inspect = inspect_int8_repack_cache(
            args.binary, cache_profile["persisted_int8_repack_cache_path"]
        )
        cache_profile.update(
            {
                "persisted_int8_repack_cache_output_bytes": integer(inspect, "output_bytes"),
                "persisted_int8_repack_cache_selected_tensor_count": integer(
                    inspect, "selected_tensor_count"
                ),
                "persisted_int8_repack_cache_repacked_value_bytes_total": integer(
                    inspect, "repacked_value_bytes_total"
                ),
                "persisted_int8_repack_cache_repacked_row_scale_bytes_total": integer(
                    inspect, "repacked_row_scale_bytes_total"
                ),
                "persisted_int8_repack_cache_repacked_total_bytes_total": integer(
                    inspect, "repacked_total_bytes_total"
                ),
                "persisted_int8_repack_cache_weighted_mean_abs_error": numeric(
                    inspect, "weighted_mean_abs_error"
                ),
                "persisted_int8_repack_cache_max_abs_error": numeric(
                    inspect, "max_abs_error"
                ),
            }
        )
    execution_coverage_profile = {
        "consistent_across_runs": all_equal(execution_coverage_signatures),
        "execution_weights_fully_cache_backed_all_runs": all(
            run["execution_weights_fully_cache_backed"] is True for run in runs
        ),
        "execution_weight_tensor_count": runs[0]["execution_weight_tensor_count"],
        "execution_cache_backed_tensor_count": runs[0][
            "execution_cache_backed_tensor_count"
        ],
        "execution_gguf_fallback_tensor_count": runs[0][
            "execution_gguf_fallback_tensor_count"
        ],
        "execution_cache_coverage_ratio": runs[0]["execution_cache_coverage_ratio"],
        "execution_weight_tensor_names": runs[0]["execution_weight_tensor_names"],
        "execution_cache_backed_tensor_names": runs[0][
            "execution_cache_backed_tensor_names"
        ],
        "execution_gguf_fallback_tensor_names": runs[0][
            "execution_gguf_fallback_tensor_names"
        ],
    }
    metrics = {
        "wall_elapsed_ms": summarize([float(run["wall_elapsed_ms"]) for run in runs]),
        "prepare_wall_ms": summarize([float(run["prepare_wall_ms"]) for run in runs]),
        "prefill_wall_ms": summarize([float(run["prefill_wall_ms"]) for run in runs]),
        "prompt_evaluation_wall_ms": summarize(
            [float(run["prompt_evaluation_wall_ms"]) for run in runs]
        ),
        "decode_wall_ms": summarize([float(run["decode_wall_ms"]) for run in runs]),
        "prefill_plus_decode_wall_ms": summarize(
            [float(run["prefill_plus_decode_wall_ms"]) for run in runs]
        ),
        "prepare_plus_decode_wall_ms": summarize(
            [float(run["prepare_plus_decode_wall_ms"]) for run in runs]
        ),
        "reported_prefill_tokens_per_second": summarize(
            [float(run["reported_prefill_tokens_per_second"]) for run in runs]
        ),
        "reported_decode_tokens_per_second": summarize(
            [float(run["reported_decode_tokens_per_second"]) for run in runs]
        ),
        "reported_generated_tokens_per_second": summarize(
            [float(run["reported_generated_tokens_per_second"]) for run in runs]
        ),
        "reported_total_tokens_per_second": summarize(
            [float(run["reported_total_tokens_per_second"]) for run in runs]
        ),
        "end_to_end_generated_tokens_per_second": summarize(
            [float(run["end_to_end_generated_tokens_per_second"]) for run in runs]
        ),
        "end_to_end_total_tokens_per_second": summarize(
            [float(run["end_to_end_total_tokens_per_second"]) for run in runs]
        ),
        "execution_cache_coverage_ratio": summarize(
            [float(run["execution_cache_coverage_ratio"]) for run in runs]
        ),
    }
    steady_state_step_wall_elapsed_ms = [
        value
        for run in runs
        for value in run["decode_step_timing_profile"][
            "steady_state_per_step_wall_elapsed_ms"
        ]
    ]
    metrics.update(
        {
            "steady_state_warmup_step_count_per_run": STEADY_STATE_WARMUP_STEP_COUNT,
            "steady_state_step_count": len(steady_state_step_wall_elapsed_ms),
            "steady_state_step_wall_elapsed_ms": summarize(steady_state_step_wall_elapsed_ms)
            if steady_state_step_wall_elapsed_ms
            else None,
            "steady_state_tokens_per_second": safe_tokens_per_second(
                len(steady_state_step_wall_elapsed_ms),
                sum(steady_state_step_wall_elapsed_ms),
            ),
        }
    )
    scoreboard = {
        "engine": "Cubulate",
        "operation": "cuda_session_int8_scoreboard",
        "binary": str(args.binary),
        "model": {
            "path": str(args.model),
            "name": args.model.name,
        },
        "scenario": {
            "command": args.command,
            "source": runs[0]["source"],
            "operation": runs[0]["operation"],
            "repeat": args.repeat,
            "cuda_kernel_timing_requested": runs[0]["cuda_kernel_timing_requested"],
            "cuda_kernel_timing_active": runs[0]["cuda_kernel_timing_active"],
            "cuda_kernel_timing_schema": runs[0]["cuda_kernel_timing_schema"],
            "layer_start": runs[0]["layer_start"],
            "layer_count": runs[0]["layer_count"],
            "layer_end_exclusive": runs[0]["layer_end_exclusive"],
            "layers_per_step": runs[0]["layers_per_step"],
            "context_length": runs[0]["context_length"],
            "bytes_per_element": runs[0]["bytes_per_element"],
            "kv_bytes_total": runs[0]["kv_bytes_total"],
            "cuda_int8_weight_bits": precision_policy_profile["cuda_int8_weight_bits"],
            "cuda_int8_weight_profile": precision_policy_profile["cuda_int8_weight_profile"],
            "cuda_w6_policy_active": precision_policy_profile["cuda_w6_policy_active"],
            "cuda_w6_policy_name": precision_policy_profile["cuda_w6_policy_name"],
            "cuda_w6_policy_source": precision_policy_profile["cuda_w6_policy_source"],
            "cuda_w6_policy_manifest_path": precision_policy_profile[
                "cuda_w6_policy_manifest_path"
            ],
            "cuda_w6_policy_ffn_gate_up_effective_bits": precision_policy_profile[
                "cuda_w6_policy_ffn_gate_up_effective_bits"
            ],
            "cuda_w6_policy_ffn_down_effective_bits": precision_policy_profile[
                "cuda_w6_policy_ffn_down_effective_bits"
            ],
            "weight_execution_policy": precision_policy_profile[
                "weight_execution_policy"
            ],
            "activation_execution_policy": precision_policy_profile[
                "activation_execution_policy"
            ],
            "attention_core_precision": precision_policy_profile[
                "attention_core_precision"
            ],
            "kv_cache_precision": precision_policy_profile["kv_cache_precision"],
            "precision_policy_summary": precision_policy_profile[
                "precision_policy_summary"
            ],
            "logits_input_rmsnorm_int8_fusion_requested": runs[0][
                "logits_input_rmsnorm_int8_fusion_requested"
            ],
            "logits_output_buffer_reuse_requested": runs[0][
                "logits_output_buffer_reuse_requested"
            ],
            "qwen35_hybrid_output_residual_add_fusion_requested": runs[0][
                "qwen35_hybrid_output_residual_add_fusion_requested"
            ],
            "qwen35_hybrid_conv_prepare_fusion_requested": runs[0][
                "qwen35_hybrid_conv_prepare_fusion_requested"
            ],
            "qwen35_hybrid_alpha_beta_warp_requested": runs[0][
                "qwen35_hybrid_alpha_beta_warp_requested"
            ],
            "qwen35_hybrid_projection_quad_fusion_requested": runs[0][
                "qwen35_hybrid_projection_quad_fusion_requested"
            ],
            "decode_layer_sequence_graph_requested": runs[0][
                "decode_layer_sequence_graph_requested"
            ],
            "decode_layer_sequence_graph_available": runs[0][
                "decode_layer_sequence_graph_available"
            ],
            "decode_layer_sequence_graph_used": runs[0]["decode_layer_sequence_graph_used"],
            "int8_ffn_gate_up_silu_fusion_requested": runs[0][
                "int8_ffn_gate_up_silu_fusion_requested"
            ],
            "int8_ffn_gate_up_silu_fusion_used": runs[0][
                "int8_ffn_gate_up_silu_fusion_used"
            ],
            "prefill_token_count": runs[0]["prefill_token_count"],
            "prompt_token_index": runs[0]["prompt_token_index"],
            "max_new_tokens": runs[0]["max_new_tokens"],
            "generated_token_count": runs[0]["generated_token_count"],
            "step_count": runs[0]["step_count"],
        },
        "quality_gate": {
            "passed_all_runs": all(
                run["decode_ready"] is True and run["inference_ready"] is True for run in runs
            ),
            "session_layer_runner_ready_all_runs": all(
                run["session_layer_runner_ready"] is True for run in runs
            ),
            "int8_mainline_ready_all_runs": all(
                step_layer_profiles_int8_ready(
                    run["step_layer_profiles"],
                    run["cuda_int8_weight_bits"],
                    run["cuda_int8_weight_profile"],
                    run["cuda_w6_policy_active"],
                    run["cuda_w6_policy_ffn_gate_up_effective_bits"],
                    run["cuda_w6_policy_ffn_down_effective_bits"],
                )
                for run in runs
            ),
            "int8_kv_score_ready_all_runs": all(
                step_layer_profiles_int8_kv_score_ready(
                    run["step_layer_profiles"], run["bytes_per_element"] == 1
                )
                for run in runs
            ),
            "precision_policy_consistent": precision_policy_profile[
                "consistent_across_runs"
            ],
            "cuda_kernel_timing_consistent": all_equal(cuda_timing_signatures),
            "logits_hot_path_consistent": all_equal(logits_hot_path_signatures),
            "qwen35_hybrid_output_residual_add_fusion_consistent": all_equal(
                qwen35_hybrid_output_residual_add_fusion_signatures
            ),
            "qwen35_hybrid_conv_prepare_fusion_consistent": all_equal(
                qwen35_hybrid_conv_prepare_fusion_signatures
            ),
            "qwen35_hybrid_alpha_beta_warp_consistent": all_equal(
                qwen35_hybrid_alpha_beta_warp_signatures
            ),
            "qwen35_hybrid_projection_quad_fusion_consistent": all_equal(
                qwen35_hybrid_projection_quad_fusion_signatures
            ),
            "decode_layer_sequence_graph_consistent": all_equal(
                decode_layer_sequence_graph_signatures
            ),
            "int8_ffn_gate_up_silu_fusion_consistent": all_equal(
                int8_ffn_gate_up_silu_fusion_signatures
            ),
            "runner_profile_consistent": runner_profile["consistent_across_runs"],
            "layer_profiles_consistent": source_profile["consistent_across_runs"],
            "layer_topology_consistent": layer_topology["topology_consistent_across_steps"],
            "execution_coverage_consistent": execution_coverage_profile[
                "consistent_across_runs"
            ],
            "generated_token_ids_consistent": generated_token_ids_consistent,
            "prefill_batch_used_consistent": all_equal(prefill_batch_used_signatures),
            "prefill_batch_used": prefill_batch_used_signatures[0],
            "prefill_batch_requested_consistent": all_equal(prefill_batch_requested_signatures),
            "prefill_batch_requested": prefill_batch_requested_signatures[0],
        },
        "precision_policy_profile": precision_policy_profile,
        "logits_hot_path_profile": source_profile["logits_hot_path_profile"],
        "runner_profile": runner_profile,
        "device_weight_memory_profile": device_weight_memory_profile,
        "cache_profile": cache_profile,
        "execution_coverage_profile": execution_coverage_profile,
        "source_profile": source_profile,
        "metrics": metrics,
    }
    result = {
        "engine": "Cubulate",
        "operation": "cuda_session_int8_bench",
        "binary": str(args.binary),
        "model": str(args.model),
        "repeat": args.repeat,
        "command": command,
        "passed_all_runs": scoreboard["quality_gate"]["passed_all_runs"],
        "decode_ready_all_runs": all(run["decode_ready"] is True for run in runs),
        "session_layer_runner_ready_all_runs": scoreboard["quality_gate"][
            "session_layer_runner_ready_all_runs"
        ],
        "int8_mainline_ready_all_runs": scoreboard["quality_gate"][
            "int8_mainline_ready_all_runs"
        ],
        "int8_kv_score_ready_all_runs": scoreboard["quality_gate"][
            "int8_kv_score_ready_all_runs"
        ],
        "precision_policy_consistent_all_runs": scoreboard["quality_gate"][
            "precision_policy_consistent"
        ],
        "qwen35_hybrid_output_residual_add_fusion_consistent_all_runs": scoreboard[
            "quality_gate"
        ]["qwen35_hybrid_output_residual_add_fusion_consistent"],
        "qwen35_hybrid_conv_prepare_fusion_consistent_all_runs": scoreboard["quality_gate"][
            "qwen35_hybrid_conv_prepare_fusion_consistent"
        ],
        "qwen35_hybrid_projection_quad_fusion_consistent_all_runs": scoreboard["quality_gate"][
            "qwen35_hybrid_projection_quad_fusion_consistent"
        ],
        "decode_layer_sequence_graph_consistent_all_runs": scoreboard["quality_gate"][
            "decode_layer_sequence_graph_consistent"
        ],
        "int8_ffn_gate_up_silu_fusion_consistent_all_runs": scoreboard["quality_gate"][
            "int8_ffn_gate_up_silu_fusion_consistent"
        ],
        "generated_token_ids_consistent_all_runs": scoreboard["quality_gate"][
            "generated_token_ids_consistent"
        ],
        "prefill_batch_used_consistent_all_runs": scoreboard["quality_gate"][
            "prefill_batch_used_consistent"
        ],
        "prefill_batch_used": scoreboard["quality_gate"]["prefill_batch_used"],
        "prefill_batch_requested_consistent_all_runs": scoreboard["quality_gate"][
            "prefill_batch_requested_consistent"
        ],
        "generated_token_ids": stable_generated_token_ids,
        "execution_weights_fully_cache_backed_all_runs": execution_coverage_profile[
            "execution_weights_fully_cache_backed_all_runs"
        ],
        "execution_weight_tensor_names": execution_coverage_profile[
            "execution_weight_tensor_names"
        ],
        "execution_cache_backed_tensor_names": execution_coverage_profile[
            "execution_cache_backed_tensor_names"
        ],
        "execution_gguf_fallback_tensor_names": execution_coverage_profile[
            "execution_gguf_fallback_tensor_names"
        ],
        "precision_policy_profile": precision_policy_profile,
        "runner_profile": runner_profile,
        "device_weight_memory_profile": device_weight_memory_profile,
        "cache_profile": cache_profile,
        "execution_coverage_profile": execution_coverage_profile,
        "source_profile": source_profile,
        "metrics": metrics,
        "scoreboard": scoreboard,
        "runs": runs,
    }

    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out_json:
        args.out_json.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    if args.scoreboard_out:
        args.scoreboard_out.write_text(
            json.dumps(scoreboard, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
