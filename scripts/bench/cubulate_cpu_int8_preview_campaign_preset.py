#!/usr/bin/env python3
"""Materialize a reusable Cubulate CPU INT8 preview campaign config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


PRESETS: dict[str, dict[str, Any]] = {
    "qwen35_9b_q4_k_m_sm75_pp4095_tg128": {
        "name": "qwen35_9b_q4_k_m_sm75_pp4095_tg128",
        "notes": (
            "Target campaign for the documented Qwen3.5 9B Q4_K_M / SM75 lane. "
            "It stages full-model and targeted preview caches for the current "
            "qwen35 full-attention preview slice and keeps the documented "
            "prefill/decode/wall targets in the campaign gate."
        ),
        "repeat": 3,
        "layer_start": 3,
        "layer_count": "1",
        "context_length": 4608,
        "max_new_tokens": 128,
        "add_bos": False,
        "add_eos": True,
        "full_model_case_thresholds": {
            "min_prefill_tokens_per_second": 3500.0,
            "min_decode_tokens_per_second": 65.0,
            "max_wall_elapsed_ms": 3000.0,
        },
        "llamacpp_reference_scope": "preview_slice_vs_full_model_reference",
        "llamacpp_reference_notes": (
            "This preset still targets one qwen35 preview slice, so a llama.cpp "
            "summary is a full-model reference line rather than a strictly "
            "equivalent layer-slice execution comparison."
        ),
    },
    "qwen35_2b_q4_k_m_mixed_l0_4_ctx32_tg2": {
        "name": "qwen35_2b_q4_k_m_mixed_l0_4_ctx32_tg2",
        "notes": (
            "Proof-grade campaign for the documented Qwen3.5 2B Q4_K_M mixed "
            "preview lane. It stages full-model and targeted preview caches for "
            "the current layer-0..3 hybrid/full-attention slice and keeps the "
            "gate aligned with the existing real-model execution proof instead "
            "of an aspirational future throughput target."
        ),
        "repeat": 1,
        "layer_start": 0,
        "layer_count": "4",
        "context_length": 32,
        "max_new_tokens": 2,
        "add_bos": False,
        "add_eos": True,
        "full_model_case_thresholds": {
            "min_prefill_tokens_per_second": 0.05,
            "min_decode_tokens_per_second": 0.05,
            "max_wall_elapsed_ms": 60000.0,
        },
        "targeted_preview_case_thresholds": {
            "min_prefill_tokens_per_second": 0.05,
            "min_decode_tokens_per_second": 0.05,
            "max_wall_elapsed_ms": 60000.0,
            "require_quality_gate": True,
            "require_cache_backed": True,
        },
        "llamacpp_reference_scope": "preview_slice_vs_full_model_reference",
        "llamacpp_reference_notes": (
            "This preset proves one qwen35 mixed preview slice. A llama.cpp "
            "summary can still be attached as a reproducible full-model "
            "reference, but it is not an apples-to-apples layer-slice match."
        ),
    },
}


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def parse_summary(item: str) -> dict[str, str]:
    name, sep, path = item.partition("=")
    if not sep or not name or not path:
        raise RuntimeError(f"--llamacpp-summary expects NAME=PATH, got {item!r}")
    return {"name": name, "path": path}


def default_cache_path(model: Path, out: Path, suffix: str) -> Path:
    return out.parent / f"{model.stem}{suffix}"


def default_llamacpp_summary_path(out: Path) -> Path:
    return default_llamacpp_out_dir(out) / "summary.json"


def default_llamacpp_out_dir(out: Path) -> Path:
    return out.parent / f"{out.stem}.llamacpp_out"


def default_llamacpp_plan_out(out: Path) -> Path:
    return out.parent / f"{out.stem}.llamacpp.plan.json"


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
    ]
    if args.prompt_token_index is not None:
        run_args.extend(["--prompt-token-index", str(args.prompt_token_index)])
    if args.add_bos:
        run_args.append("--add-bos")
    if args.add_eos:
        run_args.append("--add-eos")
    return run_args


def build_expectations(
    preset: dict[str, Any],
    include_targeted: bool,
) -> dict[str, Any]:
    required_case_names = ["full_model_cache"]
    case_thresholds: dict[str, Any] = {
        "full_model_cache": dict(preset["full_model_case_thresholds"]),
    }
    if include_targeted:
        required_case_names.append("targeted_preview_cache")
        targeted_thresholds = {
            "require_quality_gate": True,
            "require_cache_backed": True,
        }
        targeted_thresholds.update(dict(preset.get("targeted_preview_case_thresholds", {})))
        case_thresholds["targeted_preview_cache"] = targeted_thresholds
    return {
        "required_case_names": required_case_names,
        "require_quality_gate_all_cases": True,
        "require_cache_backed_all_cases": True,
        "case_thresholds": case_thresholds,
        "llamacpp_comparisons": [],
    }


def build_llamacpp_reference(
    preset: dict[str, Any],
    args: argparse.Namespace,
    summary_name: str,
    summary_path: Path,
) -> dict[str, Any]:
    llamacpp_out_dir = args.llamacpp_out_dir or default_llamacpp_out_dir(args.out)
    command = [
        "python3",
        "scripts/bench/llamacpp_server_harness.py",
        "--model",
        str(args.model),
        "--prompt-file",
        str(args.prompt_file),
        "--n-predict",
        str(args.max_new_tokens),
        "--repeat",
        str(args.llamacpp_repeat if args.llamacpp_repeat is not None else args.repeat),
        "--name",
        args.llamacpp_name or f"{preset['name']}_llamacpp_reference",
        "--out-dir",
        str(llamacpp_out_dir),
    ]
    optional_pairs: list[tuple[str, Any]] = [
        ("--server", args.llamacpp_server),
        ("--ctx", args.llamacpp_ctx),
        ("--batch", args.llamacpp_batch),
        ("--ubatch", args.llamacpp_ubatch),
        ("--flash-attn", args.llamacpp_flash_attn),
        ("--repack", args.llamacpp_repack),
        ("--cache-type-k", args.llamacpp_cache_type_k),
        ("--cache-type-v", args.llamacpp_cache_type_v),
    ]
    for flag, value in optional_pairs:
        if value is not None:
            command.extend([flag, str(value)])

    return {
        "kind": "llamacpp_server_harness_plan",
        "comparison_scope": preset["llamacpp_reference_scope"],
        "notes": preset["llamacpp_reference_notes"],
        "compare_case_name": "full_model_cache",
        "summary_name": summary_name,
        "summary_path": str(summary_path),
        "summary_arg": f"{summary_name}={summary_path}",
        "command": command,
        "expected_summary_metrics": ["prompt_tps", "decode_tps", "wall_s"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("prompt_file", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default="qwen35_9b_q4_k_m_sm75_pp4095_tg128",
    )
    parser.add_argument("--full-cache", type=Path)
    parser.add_argument("--targeted-cache", type=Path)
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--layer-start", type=int)
    parser.add_argument("--layer-count")
    parser.add_argument("--context-length", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--prompt-token-index", type=int)
    parser.add_argument("--min-prefill-tps", type=float)
    parser.add_argument("--min-decode-tps", type=float)
    parser.add_argument("--max-wall-ms", type=float)
    parser.add_argument("--min-prefill-delta-pct", type=float)
    parser.add_argument("--min-decode-delta-pct", type=float)
    parser.add_argument("--min-wall-delta-pct", type=float)
    parser.add_argument("--llamacpp-summary", action="append", default=[])
    parser.add_argument("--llamacpp-plan-out", type=Path)
    parser.add_argument("--llamacpp-server", type=Path)
    parser.add_argument("--llamacpp-out-dir", type=Path)
    parser.add_argument("--llamacpp-name")
    parser.add_argument("--llamacpp-ctx", type=int)
    parser.add_argument("--llamacpp-batch", type=int)
    parser.add_argument("--llamacpp-ubatch", type=int)
    parser.add_argument("--llamacpp-repeat", type=int)
    parser.add_argument("--llamacpp-flash-attn", choices=["on", "off", "auto"])
    parser.add_argument("--llamacpp-repack", choices=["default", "on", "off"])
    parser.add_argument("--llamacpp-cache-type-k")
    parser.add_argument("--llamacpp-cache-type-v")
    parser.add_argument("--include-targeted-preview-cache", action="store_true", default=True)
    parser.add_argument(
        "--no-include-targeted-preview-cache",
        dest="include_targeted_preview_cache",
        action="store_false",
    )
    parser.add_argument("--add-bos", action="store_true")
    parser.add_argument("--no-add-bos", dest="add_bos", action="store_false")
    parser.add_argument("--add-eos", action="store_true")
    parser.add_argument("--no-add-eos", dest="add_eos", action="store_false")
    parser.set_defaults(add_bos=None, add_eos=None)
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
    if args.prompt_token_index is not None:
        expect(args.prompt_token_index >= 0, "--prompt-token-index must be non-negative")
    add_bos = args.add_bos if args.add_bos is not None else bool(preset["add_bos"])
    add_eos = args.add_eos if args.add_eos is not None else bool(preset["add_eos"])

    args.repeat = repeat
    args.layer_start = layer_start
    args.layer_count = layer_count
    args.context_length = context_length
    args.max_new_tokens = max_new_tokens
    args.add_bos = add_bos
    args.add_eos = add_eos

    full_cache = args.full_cache or default_cache_path(args.model, args.out, ".full.nxi8")
    targeted_cache = args.targeted_cache or default_cache_path(args.model, args.out, ".targeted.nxi8")

    cases: list[dict[str, Any]] = [
        {
            "name": "full_model_cache",
            "description": "Prebuilt full-model cache attachment",
            "run_args": [
                "--int8-repack-cache",
                str(full_cache),
            ],
        }
    ]
    if args.include_targeted_preview_cache:
        cases.append(
            {
                "name": "targeted_preview_cache",
                "description": "Runtime-aware targeted preview cache create-if-missing",
                "run_args": [
                    "--int8-repack-cache",
                    str(targeted_cache),
                    "--int8-repack-cache-create-if-missing",
                ],
            }
        )

    expectations = build_expectations(preset, args.include_targeted_preview_cache)
    full_model_thresholds = expectations["case_thresholds"]["full_model_cache"]
    if args.min_prefill_tps is not None:
        full_model_thresholds["min_prefill_tokens_per_second"] = args.min_prefill_tps
    if args.min_decode_tps is not None:
        full_model_thresholds["min_decode_tokens_per_second"] = args.min_decode_tps
    if args.max_wall_ms is not None:
        full_model_thresholds["max_wall_elapsed_ms"] = args.max_wall_ms
    comparisons = [parse_summary(item) for item in args.llamacpp_summary]
    if comparisons:
        if any(
            value is not None
            for value in (
                args.min_prefill_delta_pct,
                args.min_decode_delta_pct,
                args.min_wall_delta_pct,
            )
        ):
            comparison_expectations = []
            for item in comparisons:
                threshold = {
                    "summary_name": item["name"],
                    "case_name": "full_model_cache",
                }
                if args.min_prefill_delta_pct is not None:
                    threshold["min_prefill_delta_pct"] = args.min_prefill_delta_pct
                if args.min_decode_delta_pct is not None:
                    threshold["min_decode_delta_pct"] = args.min_decode_delta_pct
                if args.min_wall_delta_pct is not None:
                    threshold["min_wall_delta_pct"] = args.min_wall_delta_pct
                comparison_expectations.append(threshold)
            expectations["llamacpp_comparisons"] = comparison_expectations
        llamacpp_summary_name = comparisons[0]["name"]
        llamacpp_summary_path = Path(comparisons[0]["path"])
    else:
        llamacpp_summary_name = "llamacpp_reference"
        llamacpp_summary_path = default_llamacpp_summary_path(args.out)

    llamacpp_reference = build_llamacpp_reference(
        preset,
        args,
        llamacpp_summary_name,
        llamacpp_summary_path,
    )

    payload = {
        "name": preset["name"],
        "notes": preset["notes"],
        "matrix": {
            "baseline_case": "full_model_cache",
            "repeat": repeat,
            "prompt_file": str(args.prompt_file),
            "shared_run_args": build_shared_run_args(preset, args),
            "cases": cases,
        },
        "llamacpp_comparison": {
            "case_name": "full_model_cache",
            "summaries": comparisons,
        }
        if comparisons
        else None,
        "llamacpp_reference": llamacpp_reference,
        "expectations": expectations,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    llamacpp_plan_out = args.llamacpp_plan_out or default_llamacpp_plan_out(args.out)
    llamacpp_plan_out.write_text(
        json.dumps(llamacpp_reference, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"preset": args.preset, "out": str(args.out)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
