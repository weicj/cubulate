#!/usr/bin/env python3
"""Quality and performance A/B gate for the CUDA batch-prefill path."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
from pathlib import Path
from typing import Any


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def read_prompt(path: Path) -> str:
    prompt = path.read_text(encoding="utf-8").rstrip("\r\n")
    expect(bool(prompt.strip()), f"prompt file is empty: {path}")
    return prompt


def run_once(
    binary: Path,
    model: Path,
    cache: Path,
    prompt: str,
    common: list[str],
    scalar: bool,
) -> dict[str, Any]:
    args = [str(binary), "cuda-session-greedy-decode", str(model), *common]
    args.extend(["--int8-repack-cache", str(cache), "--prompt", prompt])
    if scalar:
        args.extend(["--no-batch-prefill", "--no-prefill-layer-sequence-graph"])
    completed = subprocess.run(
        args,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
    )
    expect(completed.stderr == "", completed.stderr)
    payload = json.loads(completed.stdout)
    expect(payload.get("decode_ready") is True, "decode_ready must be true")
    expect(payload.get("inference_ready") is True, "inference_ready must be true")
    expect(payload.get("execution_weights_fully_cache_backed") is True,
           "A/B requires fully cache-backed execution weights")
    expect(payload.get("generated_token_count", 0) > 0, "A/B requires generated tokens")
    expect(isinstance(payload.get("generated_token_ids"), list),
           "generated_token_ids must be a list")
    expect(isinstance(payload.get("steps"), list) and payload["steps"],
           "A/B requires decode steps")
    expected_batch_used = not scalar
    expect(payload.get("prefill_batch_used") is expected_batch_used,
           f"prefill_batch_used mismatch for {'scalar' if scalar else 'batch'} arm")
    expect(payload.get("decode_layer_sequence_graph_used") is True,
           "A/B requires the same decode graph path")
    return payload


def compare_quality(batch: dict[str, Any], scalar: dict[str, Any], tolerance: float) -> dict[str, Any]:
    batch_ids = batch["generated_token_ids"]
    scalar_ids = scalar["generated_token_ids"]
    expect(batch_ids == scalar_ids, "batch/scalar generated token IDs differ")
    expect(len(batch["steps"]) == len(scalar["steps"]), "batch/scalar step counts differ")
    top_index_equal = True
    max_top_logit_delta = 0.0
    for batch_step, scalar_step in zip(batch["steps"], scalar["steps"], strict=True):
        top_index_equal = top_index_equal and (
            batch_step.get("top_logit_index") == scalar_step.get("top_logit_index")
        )
        max_top_logit_delta = max(
            max_top_logit_delta,
            abs(float(batch_step.get("top_logit", 0.0)) - float(scalar_step.get("top_logit", 0.0))),
        )
    expect(top_index_equal, "batch/scalar top-logit token indices differ")
    expect(max_top_logit_delta <= tolerance,
           f"batch/scalar top-logit delta exceeds tolerance: {max_top_logit_delta}")
    return {
        "generated_token_ids_equal": True,
        "top_logit_indices_equal": top_index_equal,
        "max_top_logit_delta": max_top_logit_delta,
        "generated_token_count": len(batch_ids),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--top-logit-tolerance", type=float, default=1e-4)
    parser.add_argument("--max-decode-regression-pct", type=float, default=10.0)
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()
    expect(args.repeat > 0, "--repeat must be positive")
    expect(args.max_new_tokens > 0, "--max-new-tokens must be positive")
    expect(args.context_length > args.max_new_tokens, "context must fit generation")
    expect(args.max_decode_regression_pct >= 0.0, "decode regression threshold must be non-negative")
    for path in (args.binary, args.model, args.cache, args.prompt_file):
        expect(path.is_file(), f"file does not exist: {path}")

    prompt = read_prompt(args.prompt_file)
    common = [
        "--device", "0", "--context-length", str(args.context_length),
        # The session CLI's historical default is a one-layer slice.  A prefill
        # comparison must explicitly resolve the complete executable model.
        "--layer-count", "auto",
        "--bytes-per-element", "2", "--max-new-tokens", str(args.max_new_tokens),
        "--temperature", "0", "--top-p", "1", "--seed", "1234", "--no-eos-stop",
        "--require-no-execution-gguf-read", "--decode-layer-sequence-graph",
        "--cuda-kernel-timing", "off",
    ]

    # Warm both arms so the unlocked 90HX reaches its normal P0 clock before
    # collecting the measured samples. Warmup output is still checked.
    run_once(args.binary, args.model, args.cache, prompt, common, scalar=False)
    run_once(args.binary, args.model, args.cache, prompt, common, scalar=True)

    samples: list[dict[str, Any]] = []
    for repeat_index in range(args.repeat):
        batch = run_once(args.binary, args.model, args.cache, prompt, common, scalar=False)
        scalar = run_once(args.binary, args.model, args.cache, prompt, common, scalar=True)
        quality = compare_quality(batch, scalar, args.top_logit_tolerance)
        samples.append({
            "repeat": repeat_index,
            "quality": quality,
            "batch": {
                "prefill_wall_ms": float(batch["prefill_wall_ms"]),
                "decode_wall_ms": float(batch["decode_wall_ms"]),
                "prefill_batch_used": batch["prefill_batch_used"],
                "generated_token_ids": batch["generated_token_ids"],
            },
            "scalar": {
                "prefill_wall_ms": float(scalar["prefill_wall_ms"]),
                "decode_wall_ms": float(scalar["decode_wall_ms"]),
                "prefill_batch_used": scalar["prefill_batch_used"],
                "generated_token_ids": scalar["generated_token_ids"],
            },
        })

    batch_prefill = [sample["batch"]["prefill_wall_ms"] for sample in samples]
    scalar_prefill = [sample["scalar"]["prefill_wall_ms"] for sample in samples]
    batch_decode = [sample["batch"]["decode_wall_ms"] for sample in samples]
    scalar_decode = [sample["scalar"]["decode_wall_ms"] for sample in samples]
    batch_prefill_median = statistics.median(batch_prefill)
    scalar_prefill_median = statistics.median(scalar_prefill)
    batch_decode_median = statistics.median(batch_decode)
    scalar_decode_median = statistics.median(scalar_decode)
    # The scalar arm is a semantic control, not a production target. Require
    # decode to remain bounded against its paired scalar measurement while the
    # batch arm retains the serving decode graph.
    result = {
        "engine": "Cubulate",
        "operation": "cuda_session_batch_prefill_ab",
        "binary": str(args.binary.resolve()),
        "model": str(args.model.resolve()),
        "cache": str(args.cache.resolve()),
        "repeat": args.repeat,
        "warmup_per_arm": 1,
        "samples": samples,
        "quality_gate": {
            "passed": all(sample["quality"]["generated_token_ids_equal"] and
                           sample["quality"]["top_logit_indices_equal"] and
                           sample["quality"]["max_top_logit_delta"] <= args.top_logit_tolerance
                           for sample in samples),
            "generated_token_ids_consistent": all(
                sample["batch"]["generated_token_ids"] == samples[0]["batch"]["generated_token_ids"]
                for sample in samples
            ),
            "decode_no_regression": False,
        },
        "metrics": {
            "batch_prefill_wall_ms": {"median": batch_prefill_median, "values": batch_prefill},
            "scalar_prefill_wall_ms": {"median": scalar_prefill_median, "values": scalar_prefill},
            "batch_decode_wall_ms": {"median": batch_decode_median, "values": batch_decode},
            "scalar_decode_wall_ms": {"median": scalar_decode_median, "values": scalar_decode},
            "prefill_speedup": scalar_prefill_median / batch_prefill_median,
            "decode_ratio_batch_over_scalar": batch_decode_median / scalar_decode_median,
        },
    }
    result["quality_gate"]["decode_no_regression"] = (
        result["metrics"]["decode_ratio_batch_over_scalar"]
        <= 1.0 + args.max_decode_regression_pct / 100.0
    )
    result["quality_gate"]["passed"] = result["quality_gate"]["passed"] and (
        result["quality_gate"]["generated_token_ids_consistent"] and
        result["quality_gate"]["decode_no_regression"]
    )
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out_json:
        args.out_json.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
