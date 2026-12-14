#!/usr/bin/env python3
"""Prove direct CUDA session prepare honors a cache-backed layer range."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import run_cpu_int8_preview_multilayer_smoke


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def numeric(payload: dict[str, object], field: str) -> int | float:
    value = payload.get(field)
    if isinstance(value, int | float):
        return value
    raise RuntimeError(f"expected numeric {field}")


def run_json(command: list[str]) -> dict[str, object]:
    completed = subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.returncode != 0:
        if completed.stdout:
            print(completed.stdout.rstrip(), file=sys.stderr)
        if completed.stderr:
            print(completed.stderr.rstrip(), file=sys.stderr)
        raise RuntimeError(f"command failed: {completed.returncode}")
    payload = json.loads(completed.stdout)
    expect(isinstance(payload, dict), "expected a JSON object")
    return payload


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: cuda_session_prewarm_range_smoke.py <cubulate> <model.gguf>",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    model = Path(sys.argv[2])
    cache = model.with_suffix(".nxi8")
    model.unlink(missing_ok=True)
    cache.unlink(missing_ok=True)
    run_cpu_int8_preview_multilayer_smoke.write_fixture(model)

    try:
        built = run_json(
            [
                str(binary),
                "int8-repack-cache-build",
                str(model),
                str(cache),
                "--cuda-session-tensors",
                "--layer-start",
                "1",
                "--layer-count",
                "1",
                "--json",
            ]
        )
        expect(built["cache_ready"] is True, "targeted cache build failed")
        expect(built["cuda_session_tensors_selected"] is True, "expected CUDA selection")
        expect(numeric(built, "selection_layer_start") == 1, "bad cache layer start")
        expect(numeric(built, "selection_layer_count") == 1, "bad cache layer count")
        expect(
            numeric(built, "selected_tensor_count") == 9,
            "targeted cache must contain one layer, embedding, and logits",
        )

        prepared = run_json(
            [
                str(binary),
                "cuda-session-prepare",
                str(model),
                "--prompt",
                "hello",
                "--add-bos",
                "--add-eos",
                "--context-length",
                "4",
                "--bytes-per-element",
                "4",
                "--gpu-budget-bytes",
                "262144",
                "--staging-bytes",
                "4096",
                "--pinned",
                "--cuda-int8-weight-bits",
                "6",
                "--int8-repack-cache",
                str(cache),
                "--require-no-execution-gguf-read",
                "--layer-start",
                "1",
                "--layer-count",
                "1",
            ]
        )
        expect(prepared["session_prepared"] is True, "session prepare failed")
        expect(prepared["cache_only_int8_embedding"] is True, "cache-only embedding must be enabled")
        expect(
            numeric(prepared, "cache_only_raw_tensor_skip_count") == 1,
            "cache-only prepare must skip the raw embedding",
        )
        expect(numeric(prepared, "cuda_int8_weight_bits") == 6, "lost W6 profile")
        expect(prepared["cuda_int8_weight_profile"] == "balanced-w6", "bad W6 profile")
        expect(prepared["int8_ffn_prewarm_enabled"] is True, "prewarm must be enabled")
        expect(numeric(prepared, "int8_ffn_prewarm_layer_start") == 1, "bad prewarm start")
        expect(numeric(prepared, "int8_ffn_prewarm_layer_count") == 1, "bad prewarm count")
        expect(numeric(prepared, "int8_ffn_prewarm_executor_count") == 1, "wrong FFN count")
        expect(numeric(prepared, "int8_attention_prewarm_layer_count") == 1, "wrong attention count")
        expect(prepared["int8_output_prewarm_enabled"] is True, "logits projection was not prewarmed")
        expect(
            numeric(prepared, "layer_block_runner_cached_executor_count") == 4,
            "expected only logits plus one standard layer's executors",
        )
        expect(
            numeric(prepared, "layer_block_runner_cached_int8_weight_count") == 8,
            "expected only targeted cache-backed execution weights",
        )
        return 0
    finally:
        cache.unlink(missing_ok=True)
        model.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"CUDA session prewarm range smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
