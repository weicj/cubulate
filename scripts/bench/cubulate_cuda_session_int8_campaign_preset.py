#!/usr/bin/env python3
"""Materialize a reusable Cubulate CUDA session INT8 campaign config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


FULL_ATTENTION_LAYER3_TOPOLOGY_SIGNATURE = "layers=1;hybrid=none;full=3;kv=3"
QWEN35_MIXED_TOPOLOGY_SIGNATURE = "layers=4;hybrid=0,1,2;full=3;kv=3"
FULL_ATTENTION_EXECUTION_WEIGHT_TENSOR_COUNT = 8
QWEN35_MIXED_EXECUTION_WEIGHT_TENSOR_COUNT = 24 + FULL_ATTENTION_EXECUTION_WEIGHT_TENSOR_COUNT


PRESETS: dict[str, dict[str, Any]] = {
    "qwen35_9b_q4_k_m_sm75_l3_ctx32_tg4_proof": {
        "name": "qwen35_9b_q4_k_m_sm75_l3_ctx32_tg4_proof",
        "notes": (
            "Proof-grade GPU INT8 campaign for the currently documented Qwen3.5 9B "
            "Q4_K_M / RTX 2080 Ti lane. It stays scoped to the current single-layer "
            "full-attention slice (`layer_start=3`, `layer_count=1`) so the hybrid "
            "CUDA INT8 mainline can be validated on a real GGUF with the current "
            "default FP16 KV residency (`bytes_per_element=2`) without pretending "
            "that the full-model W8A8 target has already landed."
        ),
        "repeat": 1,
        "layer_start": 3,
        "layer_count": "1",
        "context_length": 32,
        "max_new_tokens": 4,
        "gpu_budget_bytes": 10737418240,
        "staging_bytes": 67108864,
        "bytes_per_element": 2,
        "tensor_limit": None,
        "pinned": True,
        "add_bos": False,
        "add_eos": True,
        "default_prompt_token_index": None,
        "execution_weight_tensor_count": FULL_ATTENTION_EXECUTION_WEIGHT_TENSOR_COUNT,
        "kv_elements_per_token_total": 64,
        "baseline_case_thresholds": {
            "min_prefill_tokens_per_second": 0.05,
            "min_decode_tokens_per_second": 0.05,
            "max_wall_elapsed_ms": 60000.0,
            "require_quality_gate": True,
            "require_int8_mainline_ready": True,
            "require_layer_topology_consistent": True,
            "require_attention_qkv_source": "gguf_repacked_cuda",
            "require_int8_ffn_source": "gguf_repacked_cuda",
            "require_attention_qkv_cache_used": False,
            "require_int8_ffn_cache_used": False,
            "require_layer_topology_signature": FULL_ATTENTION_LAYER3_TOPOLOGY_SIGNATURE,
            "require_hybrid_layer_count": 0,
            "require_full_attention_layer_count": 1,
            "require_attention_kv_active_layer_count": 1,
        },
        "cache_case_thresholds": {
            "min_prefill_tokens_per_second": 0.05,
            "min_decode_tokens_per_second": 0.05,
            "max_wall_elapsed_ms": 60000.0,
            "require_quality_gate": True,
            "require_int8_mainline_ready": True,
            "require_layer_topology_consistent": True,
            "require_attention_qkv_source": "nxi8_cache_cuda",
            "require_int8_ffn_source": "nxi8_cache_cuda",
            "require_attention_qkv_cache_used": True,
            "require_int8_ffn_cache_used": True,
            "require_attention_qkv_cache_path_present": True,
            "require_int8_ffn_cache_path_present": True,
            "require_layer_topology_signature": FULL_ATTENTION_LAYER3_TOPOLOGY_SIGNATURE,
            "require_hybrid_layer_count": 0,
            "require_full_attention_layer_count": 1,
            "require_attention_kv_active_layer_count": 1,
        },
    },
    "qwen35_9b_q4_k_m_sm75_pp4095_tg128_target": {
        "name": "qwen35_9b_q4_k_m_sm75_pp4095_tg128_target",
        "notes": (
            "Target-grade GPU INT8 campaign for the documented first main target: "
            "Qwen3.5 9B Q4_K_M on RTX 2080 Ti / SM75 at PP4095 / TG128. These gates "
            "mirror the masterplan's intended prefill/decode/wall goals for the GPU "
            "mainline, but the preset stays scoped to the currently runnable "
            "full-attention slice (`layer_start=3`, `layer_count=1`) on the current "
            "default FP16 KV lane as a proxy lane. "
            "It is an engineering target, not a claim that the current hybrid CUDA "
            "INT8 path already satisfies the full-model benchmark."
        ),
        "repeat": 3,
        "layer_start": 3,
        "layer_count": "1",
        "context_length": 4096,
        "max_new_tokens": 128,
        "gpu_budget_bytes": 10737418240,
        "staging_bytes": 67108864,
        "bytes_per_element": 2,
        "tensor_limit": None,
        "pinned": True,
        "add_bos": False,
        "add_eos": True,
        "default_prompt_token_index": None,
        "execution_weight_tensor_count": FULL_ATTENTION_EXECUTION_WEIGHT_TENSOR_COUNT,
        "kv_elements_per_token_total": 64,
        "baseline_case_thresholds": {
            "min_prefill_tokens_per_second": 3500.0,
            "min_decode_tokens_per_second": 65.0,
            "max_wall_elapsed_ms": 3000.0,
            "require_quality_gate": True,
            "require_int8_mainline_ready": True,
            "require_layer_topology_consistent": True,
            "require_attention_qkv_source": "gguf_repacked_cuda",
            "require_int8_ffn_source": "gguf_repacked_cuda",
            "require_attention_qkv_cache_used": False,
            "require_int8_ffn_cache_used": False,
            "require_layer_topology_signature": FULL_ATTENTION_LAYER3_TOPOLOGY_SIGNATURE,
            "require_hybrid_layer_count": 0,
            "require_full_attention_layer_count": 1,
            "require_attention_kv_active_layer_count": 1,
        },
        "cache_case_thresholds": {
            "min_prefill_tokens_per_second": 3500.0,
            "min_decode_tokens_per_second": 65.0,
            "max_wall_elapsed_ms": 3000.0,
            "require_quality_gate": True,
            "require_int8_mainline_ready": True,
            "require_layer_topology_consistent": True,
            "require_attention_qkv_source": "nxi8_cache_cuda",
            "require_int8_ffn_source": "nxi8_cache_cuda",
            "require_attention_qkv_cache_used": True,
            "require_int8_ffn_cache_used": True,
            "require_attention_qkv_cache_path_present": True,
            "require_int8_ffn_cache_path_present": True,
            "require_layer_topology_signature": FULL_ATTENTION_LAYER3_TOPOLOGY_SIGNATURE,
            "require_hybrid_layer_count": 0,
            "require_full_attention_layer_count": 1,
            "require_attention_kv_active_layer_count": 1,
            "min_prefill_tokens_per_second_delta_pct": 0.0,
            "min_decode_tokens_per_second_delta_pct": 0.0,
            "min_wall_elapsed_ms_delta_pct": 0.0,
        },
    },
    "qwen35_2b_q4_k_m_mixed_l0_4_ctx32_tg2_proof": {
        "name": "qwen35_2b_q4_k_m_mixed_l0_4_ctx32_tg2_proof",
        "notes": (
            "Proof-grade GPU INT8 campaign for the current Qwen3.5 2B Q4_K_M mixed "
            "lane. It stays on the verified first four-layer slice "
            "(`layer_start=0`, `layer_count=4`) so the hybrid layers `0..2` and "
            "the trailing full-attention layer `3` remain visible in every "
            "scoreboard, matrix, and campaign artifact while following the current "
            "default FP16 KV lane."
        ),
        "repeat": 1,
        "layer_start": 0,
        "layer_count": "4",
        "context_length": 32,
        "max_new_tokens": 2,
        "gpu_budget_bytes": 10737418240,
        "staging_bytes": 67108864,
        "bytes_per_element": 2,
        "tensor_limit": None,
        "pinned": True,
        "add_bos": False,
        "add_eos": True,
        "default_prompt_token_index": 1,
        "execution_weight_tensor_count": QWEN35_MIXED_EXECUTION_WEIGHT_TENSOR_COUNT,
        "kv_elements_per_token_total": 64,
        "baseline_case_thresholds": {
            "min_prefill_tokens_per_second": 0.05,
            "min_decode_tokens_per_second": 0.05,
            "max_wall_elapsed_ms": 60000.0,
            "require_quality_gate": True,
            "require_int8_mainline_ready": True,
            "require_layer_topology_consistent": True,
            "require_attention_qkv_source": "gguf_repacked_cuda",
            "require_int8_ffn_source": "gguf_repacked_cuda",
            "require_attention_qkv_cache_used": False,
            "require_int8_ffn_cache_used": False,
            "require_layer_topology_signature": QWEN35_MIXED_TOPOLOGY_SIGNATURE,
            "require_hybrid_layer_count": 3,
            "require_full_attention_layer_count": 1,
            "require_attention_kv_active_layer_count": 1,
        },
        "cache_case_thresholds": {
            "min_prefill_tokens_per_second": 0.05,
            "min_decode_tokens_per_second": 0.05,
            "max_wall_elapsed_ms": 60000.0,
            "require_quality_gate": True,
            "require_int8_mainline_ready": True,
            "require_layer_topology_consistent": True,
            "require_attention_qkv_source": "nxi8_cache_cuda",
            "require_int8_ffn_source": "nxi8_cache_cuda",
            "require_attention_qkv_cache_used": True,
            "require_int8_ffn_cache_used": True,
            "require_attention_qkv_cache_path_present": True,
            "require_int8_ffn_cache_path_present": True,
            "require_layer_topology_signature": QWEN35_MIXED_TOPOLOGY_SIGNATURE,
            "require_hybrid_layer_count": 3,
            "require_full_attention_layer_count": 1,
            "require_attention_kv_active_layer_count": 1,
        },
    },
    "qwen35_2b_q4_k_m_mixed_l0_4_ctx32_tg2_kv16_proof": {
        "name": "qwen35_2b_q4_k_m_mixed_l0_4_ctx32_tg2_kv16_proof",
        "notes": (
            "Proof-grade GPU INT8 campaign for the current Qwen3.5 2B Q4_K_M mixed "
            "lane with FP16 KV residency (`bytes_per_element=2`). It keeps the same "
            "verified first four-layer slice as the generic mixed proof lane, but keeps "
            "KV16 explicit in the preset name so downstream automation can still select "
            "that lane unambiguously."
        ),
        "repeat": 1,
        "layer_start": 0,
        "layer_count": "4",
        "context_length": 32,
        "max_new_tokens": 2,
        "gpu_budget_bytes": 10737418240,
        "staging_bytes": 67108864,
        "bytes_per_element": 2,
        "tensor_limit": None,
        "pinned": True,
        "add_bos": False,
        "add_eos": True,
        "default_prompt_token_index": 1,
        "execution_weight_tensor_count": QWEN35_MIXED_EXECUTION_WEIGHT_TENSOR_COUNT,
        "kv_elements_per_token_total": 64,
        "baseline_case_thresholds": {
            "min_prefill_tokens_per_second": 0.05,
            "min_decode_tokens_per_second": 0.05,
            "max_wall_elapsed_ms": 60000.0,
            "require_quality_gate": True,
            "require_int8_mainline_ready": True,
            "require_layer_topology_consistent": True,
            "require_attention_qkv_source": "gguf_repacked_cuda",
            "require_int8_ffn_source": "gguf_repacked_cuda",
            "require_attention_qkv_cache_used": False,
            "require_int8_ffn_cache_used": False,
            "require_layer_topology_signature": QWEN35_MIXED_TOPOLOGY_SIGNATURE,
            "require_hybrid_layer_count": 3,
            "require_full_attention_layer_count": 1,
            "require_attention_kv_active_layer_count": 1,
        },
        "cache_case_thresholds": {
            "min_prefill_tokens_per_second": 0.05,
            "min_decode_tokens_per_second": 0.05,
            "max_wall_elapsed_ms": 60000.0,
            "require_quality_gate": True,
            "require_int8_mainline_ready": True,
            "require_layer_topology_consistent": True,
            "require_attention_qkv_source": "nxi8_cache_cuda",
            "require_int8_ffn_source": "nxi8_cache_cuda",
            "require_attention_qkv_cache_used": True,
            "require_int8_ffn_cache_used": True,
            "require_attention_qkv_cache_path_present": True,
            "require_int8_ffn_cache_path_present": True,
            "require_layer_topology_signature": QWEN35_MIXED_TOPOLOGY_SIGNATURE,
            "require_hybrid_layer_count": 3,
            "require_full_attention_layer_count": 1,
            "require_attention_kv_active_layer_count": 1,
        },
    },
}


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def default_explicit_cache_path(model: Path, out: Path) -> Path:
    return out.parent / f"{model.stem}.cuda_session_int8.explicit.nxi8"


def default_cache_plan_out(out: Path) -> Path:
    return out.parent / f"{out.stem}.cache-build.plan.json"


def default_hygiene_plan_out(out: Path) -> Path:
    return out.parent / f"{out.stem}.baseline-hygiene.plan.json"


def build_shared_run_args(preset: dict[str, Any], args: argparse.Namespace) -> list[str]:
    run_args = [
        "--layer-start",
        str(args.layer_start),
        "--layer-count",
        args.layer_count,
        "--context-length",
        str(args.context_length),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--gpu-budget-bytes",
        str(args.gpu_budget_bytes),
        "--staging-bytes",
        str(args.staging_bytes),
        "--bytes-per-element",
        str(args.bytes_per_element),
    ]
    if args.tensor_limit is not None:
        run_args.extend(["--tensor-limit", str(args.tensor_limit)])
    if args.prompt_token_index is not None:
        run_args.extend(["--prompt-token-index", str(args.prompt_token_index)])
    if args.pinned:
        run_args.append("--pinned")
    if args.add_bos:
        run_args.append("--add-bos")
    if args.add_eos:
        run_args.append("--add-eos")
    return run_args


def expected_kv_bytes_total(preset: dict[str, Any], args: argparse.Namespace) -> int:
    return int(preset["kv_elements_per_token_total"]) * int(args.context_length) * int(
        args.bytes_per_element
    )


def apply_runtime_contract_thresholds(
    thresholds: dict[str, Any],
    *,
    cache_backed: bool,
    execution_weight_tensor_count: int,
    bytes_per_element: int,
    kv_bytes_total: int,
) -> None:
    kv_cache_precision = "f16" if bytes_per_element == 2 else "f32"
    thresholds["require_execution_coverage_consistent"] = True
    thresholds["require_runner_profile_consistent"] = True
    thresholds["require_precision_policy_consistent"] = True
    thresholds["require_execution_weights_fully_cache_backed"] = cache_backed
    thresholds["require_execution_weight_tensor_count"] = execution_weight_tensor_count
    thresholds["require_execution_cache_backed_tensor_count"] = (
        execution_weight_tensor_count if cache_backed else 0
    )
    thresholds["require_execution_gguf_fallback_tensor_count"] = (
        0 if cache_backed else execution_weight_tensor_count
    )
    thresholds["min_execution_cache_coverage_ratio"] = 1.0 if cache_backed else 0.0
    thresholds["require_runner_cached_int8_weight_count_positive"] = True
    thresholds["require_runner_int8_weight_create_matches_cached_count"] = True
    thresholds["require_runner_int8_weight_hit_count"] = 0
    thresholds["require_bytes_per_element"] = bytes_per_element
    thresholds["require_kv_bytes_total"] = kv_bytes_total
    thresholds["require_weight_execution_policy"] = "selective_int8_rowwise"
    thresholds["require_activation_execution_policy"] = "selective_int8"
    thresholds["require_attention_core_precision"] = "f32"
    thresholds["require_kv_cache_precision"] = kv_cache_precision
    thresholds["require_precision_policy_summary"] = (
        "weights=selective_int8_rowwise;"
        "activations=selective_int8;"
        "attention_core=f32;"
        f"kv={kv_cache_precision}"
    )


def build_expectations(
    preset: dict[str, Any],
    include_cached_case: bool,
    args: argparse.Namespace,
) -> dict[str, Any]:
    execution_weight_tensor_count = int(preset["execution_weight_tensor_count"])
    kv_bytes_total = expected_kv_bytes_total(preset, args)
    required_case_names = ["gguf_repacked_cuda"]
    baseline_thresholds = dict(preset["baseline_case_thresholds"])
    apply_runtime_contract_thresholds(
        baseline_thresholds,
        cache_backed=False,
        execution_weight_tensor_count=execution_weight_tensor_count,
        bytes_per_element=int(args.bytes_per_element),
        kv_bytes_total=kv_bytes_total,
    )
    case_thresholds: dict[str, Any] = {
        "gguf_repacked_cuda": baseline_thresholds,
    }
    if include_cached_case:
        required_case_names.append("nxi8_cache_cuda")
        cached_thresholds = dict(preset["cache_case_thresholds"])
        apply_runtime_contract_thresholds(
            cached_thresholds,
            cache_backed=True,
            execution_weight_tensor_count=execution_weight_tensor_count,
            bytes_per_element=int(args.bytes_per_element),
            kv_bytes_total=kv_bytes_total,
        )
        case_thresholds["nxi8_cache_cuda"] = cached_thresholds
    return {
        "required_case_names": required_case_names,
        "require_quality_gate_all_cases": True,
        "require_int8_mainline_ready_all_cases": True,
        "require_layer_profiles_consistent_all_cases": True,
        "require_layer_topology_consistent_all_cases": True,
        "require_execution_coverage_consistent_all_cases": True,
        "require_runner_profile_consistent_all_cases": True,
        "require_precision_policy_consistent_all_cases": True,
        "case_thresholds": case_thresholds,
    }


def build_cache_plan(args: argparse.Namespace, explicit_cache: Path) -> dict[str, Any]:
    return {
        "kind": "nexallm_int8_repack_cache_build_plan",
        "notes": (
            "Build the explicit .nxi8 cache before running the cached GPU INT8 campaign "
            "case if you want the benchmark to measure steady-state cache-backed decode "
            "instead of first-run cache creation."
        ),
        "output_cache_path": str(explicit_cache),
        "command": [
            "cubulate",
            "int8-repack-cache-build",
            str(args.model),
            str(explicit_cache),
            "--cuda-session-tensors",
            "--layer-start",
            str(args.layer_start),
            "--layer-count",
            str(args.layer_count),
            "--json",
        ],
    }


def build_baseline_hygiene_plan(args: argparse.Namespace) -> dict[str, Any]:
    model_local_cache = args.model.with_suffix(".nxi8")
    return {
        "kind": "nexallm_model_local_cache_hygiene_plan",
        "notes": (
            "The baseline gguf_repacked_cuda case omits --int8-repack-cache, but the CLI "
            "will still auto-attach a compatible model-local .nxi8 file when one exists "
            "next to the model. Remove or rename that file first if you need a true "
            "no-cache baseline."
        ),
        "model_local_cache_path": str(model_local_cache),
        "baseline_case_name": "gguf_repacked_cuda",
        "remove_command": ["rm", "-f", str(model_local_cache)],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("prompt_file", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default="qwen35_9b_q4_k_m_sm75_l3_ctx32_tg4_proof",
    )
    parser.add_argument("--explicit-cache", type=Path)
    parser.add_argument("--cache-plan-out", type=Path)
    parser.add_argument("--baseline-hygiene-plan-out", type=Path)
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--layer-start", type=int)
    parser.add_argument("--layer-count")
    parser.add_argument("--context-length", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--prompt-token-index", type=int)
    parser.add_argument("--gpu-budget-bytes", type=int)
    parser.add_argument("--staging-bytes", type=int)
    parser.add_argument("--bytes-per-element", type=int)
    parser.add_argument("--tensor-limit", type=int)
    parser.add_argument("--min-prefill-tps", type=float)
    parser.add_argument("--min-decode-tps", type=float)
    parser.add_argument("--max-wall-ms", type=float)
    parser.add_argument("--include-explicit-cache-case", action="store_true", default=True)
    parser.add_argument(
        "--no-include-explicit-cache-case",
        dest="include_explicit_cache_case",
        action="store_false",
    )
    parser.add_argument("--pinned", action="store_true")
    parser.add_argument("--no-pinned", dest="pinned", action="store_false")
    parser.add_argument("--add-bos", action="store_true")
    parser.add_argument("--no-add-bos", dest="add_bos", action="store_false")
    parser.add_argument("--add-eos", action="store_true")
    parser.add_argument("--no-add-eos", dest="add_eos", action="store_false")
    parser.set_defaults(pinned=None, add_bos=None, add_eos=None)
    args = parser.parse_args()

    preset = dict(PRESETS[args.preset])
    expect(args.model.exists(), f"model does not exist: {args.model}")
    expect(args.prompt_file.exists(), f"prompt file does not exist: {args.prompt_file}")

    repeat = args.repeat if args.repeat is not None else int(preset["repeat"])
    expect(repeat > 0, "--repeat must be greater than zero")
    layer_start = args.layer_start if args.layer_start is not None else int(preset["layer_start"])
    expect(layer_start >= 0, "--layer-start must be non-negative")
    layer_count = args.layer_count if args.layer_count is not None else str(preset["layer_count"])
    expect(layer_count, "--layer-count must be non-empty")
    context_length = (
        args.context_length if args.context_length is not None else int(preset["context_length"])
    )
    expect(context_length > 0, "--context-length must be greater than zero")
    max_new_tokens = (
        args.max_new_tokens
        if args.max_new_tokens is not None
        else int(preset["max_new_tokens"])
    )
    expect(max_new_tokens > 0, "--max-new-tokens must be greater than zero")
    prompt_token_index = (
        args.prompt_token_index
        if args.prompt_token_index is not None
        else preset["default_prompt_token_index"]
    )
    if prompt_token_index is not None:
        expect(prompt_token_index >= 0, "--prompt-token-index must be non-negative")
    gpu_budget_bytes = (
        args.gpu_budget_bytes
        if args.gpu_budget_bytes is not None
        else int(preset["gpu_budget_bytes"])
    )
    expect(gpu_budget_bytes > 0, "--gpu-budget-bytes must be greater than zero")
    staging_bytes = (
        args.staging_bytes
        if args.staging_bytes is not None
        else int(preset["staging_bytes"])
    )
    expect(staging_bytes > 0, "--staging-bytes must be greater than zero")
    bytes_per_element = (
        args.bytes_per_element
        if args.bytes_per_element is not None
        else int(preset["bytes_per_element"])
    )
    expect(bytes_per_element > 0, "--bytes-per-element must be greater than zero")
    tensor_limit = args.tensor_limit if args.tensor_limit is not None else preset["tensor_limit"]
    if tensor_limit is not None:
        expect(tensor_limit > 0, "--tensor-limit must be greater than zero")
    pinned = args.pinned if args.pinned is not None else bool(preset["pinned"])
    add_bos = args.add_bos if args.add_bos is not None else bool(preset["add_bos"])
    add_eos = args.add_eos if args.add_eos is not None else bool(preset["add_eos"])

    args.repeat = repeat
    args.layer_start = layer_start
    args.layer_count = layer_count
    args.context_length = context_length
    args.max_new_tokens = max_new_tokens
    args.prompt_token_index = prompt_token_index
    args.gpu_budget_bytes = gpu_budget_bytes
    args.staging_bytes = staging_bytes
    args.bytes_per_element = bytes_per_element
    args.tensor_limit = tensor_limit
    args.pinned = pinned
    args.add_bos = add_bos
    args.add_eos = add_eos

    explicit_cache = args.explicit_cache or default_explicit_cache_path(args.model, args.out)
    cases: list[dict[str, Any]] = [
        {
            "name": "gguf_repacked_cuda",
            "description": "Default GGUF repack-backed CUDA INT8 decode path",
            "run_args": [],
        }
    ]
    if args.include_explicit_cache_case:
        cases.append(
            {
                "name": "nxi8_cache_cuda",
                "description": "Explicit persisted .nxi8-backed CUDA INT8 decode path",
                "run_args": [
                    "--int8-repack-cache",
                    str(explicit_cache),
                ],
            }
        )

    expectations = build_expectations(preset, args.include_explicit_cache_case, args)
    baseline_thresholds = expectations["case_thresholds"]["gguf_repacked_cuda"]
    if args.min_prefill_tps is not None:
        baseline_thresholds["min_prefill_tokens_per_second"] = args.min_prefill_tps
        if args.include_explicit_cache_case:
            expectations["case_thresholds"]["nxi8_cache_cuda"]["min_prefill_tokens_per_second"] = (
                args.min_prefill_tps
            )
    if args.min_decode_tps is not None:
        baseline_thresholds["min_decode_tokens_per_second"] = args.min_decode_tps
        if args.include_explicit_cache_case:
            expectations["case_thresholds"]["nxi8_cache_cuda"]["min_decode_tokens_per_second"] = (
                args.min_decode_tps
            )
    if args.max_wall_ms is not None:
        baseline_thresholds["max_wall_elapsed_ms"] = args.max_wall_ms
        if args.include_explicit_cache_case:
            expectations["case_thresholds"]["nxi8_cache_cuda"]["max_wall_elapsed_ms"] = (
                args.max_wall_ms
            )

    cache_plan = build_cache_plan(args, explicit_cache)
    baseline_hygiene_plan = build_baseline_hygiene_plan(args)
    payload = {
        "name": preset["name"],
        "notes": preset["notes"],
        "cache_build_plan": cache_plan,
        "baseline_hygiene_plan": baseline_hygiene_plan,
        "matrix": {
            "baseline_case": "gguf_repacked_cuda",
            "repeat": repeat,
            "prompt_file": str(args.prompt_file),
            "shared_run_args": build_shared_run_args(preset, args),
            "cases": cases,
        },
        "expectations": expectations,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    cache_plan_out = args.cache_plan_out or default_cache_plan_out(args.out)
    baseline_hygiene_plan_out = (
        args.baseline_hygiene_plan_out or default_hygiene_plan_out(args.out)
    )
    cache_plan_out.write_text(
        json.dumps(cache_plan, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    baseline_hygiene_plan_out.write_text(
        json.dumps(baseline_hygiene_plan, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"preset": args.preset, "out": str(args.out)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
