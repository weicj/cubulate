#!/usr/bin/env python3
import json
import subprocess
import sys
from pathlib import Path

from session_token_standard_block_logits_smoke import (
    write_session_token_standard_block_logits_fixture,
)


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def numeric(payload: dict, field: str) -> int | float:
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return value
    raise RuntimeError(f"expected numeric {field}")


def run_json(command: list[str]) -> dict:
    result = subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout.rstrip(), file=sys.stderr)
        if result.stderr:
            print(result.stderr.rstrip(), file=sys.stderr)
        raise RuntimeError(f"command failed: {result.returncode}")
    return json.loads(result.stdout)


def common_session_args(model: Path, cache: Path, weight_bits: int = 6) -> list[str]:
    return [
        str(model),
        "--prompt",
        "hello",
        "--context-length",
        "4",
        "--gpu-budget-bytes",
        "65536",
        "--staging-bytes",
        "512",
        "--tensor-limit",
        "11",
        "--pinned",
        "--add-bos",
        "--add-eos",
        "--bytes-per-element",
        "4",
        "--cuda-int8-weight-bits",
        str(weight_bits),
        "--int8-repack-cache",
        str(cache),
        "--require-no-execution-gguf-read",
    ]


def assert_prewarm(payload: dict, prefix: str = "") -> None:
    expect(payload["int8_ffn_prewarm_enabled"] is True, "W6 prewarm must be enabled")
    expect(numeric(payload, "int8_ffn_prewarm_layer_start") == 0, "bad prewarm start")
    expect(numeric(payload, "int8_ffn_prewarm_layer_count") == 1, "bad prewarm layer count")
    expect(numeric(payload, "int8_ffn_prewarm_executor_count") == 1, "bad prewarm executor count")
    expect(numeric(payload, "int8_ffn_prewarm_weight_count") == 3, "bad prewarm weight count")
    expect(numeric(payload, "int8_ffn_prewarm_weight_bytes") > 0, "expected prewarmed bytes")
    expect(numeric(payload, "int8_ffn_prewarm_wall_ms") >= 0, "bad prewarm duration")
    expect(
        numeric(payload, f"{prefix}cached_executor_count") >= 1,
        "prewarmed FFN executor was not retained",
    )
    expect(
        numeric(payload, f"{prefix}cached_int8_weight_count") >= 3,
        "prewarmed FFN weights were not retained",
    )


def assert_cache_only_embedding(payload: dict) -> None:
    expect(payload["cache_only_int8_embedding"] is True, "cache-only embedding must be enabled")
    expect(
        numeric(payload, "cache_only_raw_tensor_skip_count") == 1,
        "cache-only path must skip exactly one raw tensor",
    )
    expect(
        numeric(payload, "cache_only_raw_tensor_skip_bytes") > 0,
        "cache-only path must report skipped raw embedding bytes",
    )


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: cuda_session_w6_prewarm_smoke.py <cubulate> <model.gguf> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    cache = model.parent / f"{model.stem}.w6_prewarm.nxi8"
    cache.unlink(missing_ok=True)
    write_session_token_standard_block_logits_fixture(model)

    try:
        cache_build = run_json(
            [
                binary,
                "int8-repack-cache-build",
                str(model),
                str(cache),
                "--cuda-session-tensors",
                "--layer-start",
                "0",
                "--layer-count",
                "1",
                "--json",
            ]
        )
        expect(cache_build["cache_ready"] is True, "cache build must succeed")

        prepared = run_json(
            [binary, "cuda-session-prepare", *common_session_args(model, cache)]
        )
        expect(prepared["session_prepared"] is True, "session prepare failed")
        expect(numeric(prepared, "cuda_int8_weight_bits") == 6, "bad W6 profile bits")
        expect(prepared["cuda_int8_weight_profile"] == "balanced-w6", "bad W6 profile")
        assert_cache_only_embedding(prepared)
        assert_prewarm(prepared, "layer_block_runner_")
        expect(prepared["int8_output_prewarm_enabled"] is True, "output prewarm must be enabled")
        expect(
            numeric(prepared, "int8_output_prewarm_weight_count") == 1,
            "prepare must materialize the output projection",
        )
        expect(
            numeric(prepared, "layer_block_runner_cached_executor_count") == 4,
            "prepare must materialize FFN, logits, QKV, and attention-output executors",
        )
        expect(
            numeric(prepared, "layer_block_runner_cached_int8_weight_count") == 8,
            "prepare must materialize every standard-block execution weight",
        )

        decoded = run_json(
            [
                binary,
                "cuda-session-greedy-decode",
                *common_session_args(model, cache),
                "--layer-start",
                "0",
                "--layer-count",
                "1",
                "--prompt-token-index",
                "1",
                "--max-new-tokens",
                "1",
            ]
        )
        expect(decoded["decode_ready"] is True, "decode failed")
        expect(numeric(decoded, "cuda_int8_weight_bits") == 6, "decode lost W6 bits")
        expect(decoded["cuda_int8_weight_profile"] == "balanced-w6", "decode lost W6 profile")
        assert_cache_only_embedding(decoded)
        assert_prewarm(decoded, "runner_")
        expect(
            decoded["execution_weights_fully_cache_backed"] is True,
            "W6 decode should remain cache backed",
        )
        expect(
            numeric(decoded, "execution_gguf_fallback_tensor_count") == 0,
            "W6 decode unexpectedly read execution GGUF weights",
        )
        expect(decoded["steps"], "expected a decode step")
        layers = decoded["steps"][0].get("layers")
        expect(isinstance(layers, list) and len(layers) == 1, "expected one decoded layer")
        expect(
            layers[0]["int8_ffn_execution_format"] == "MixedW4W8A8RowwiseSymmetric",
            "W6 FFN did not retain the mixed execution format",
        )

        w8_decoded = run_json(
            [
                binary,
                "cuda-session-greedy-decode",
                *common_session_args(model, cache, weight_bits=8),
                "--layer-start",
                "0",
                "--layer-count",
                "1",
                "--prompt-token-index",
                "1",
                "--max-new-tokens",
                "1",
            ]
        )
        expect(w8_decoded["decode_ready"] is True, "W8 decode failed")
        expect(numeric(w8_decoded, "cuda_int8_weight_bits") == 8, "decode lost W8 bits")
        assert_cache_only_embedding(w8_decoded)
        expect(
            w8_decoded["execution_weights_fully_cache_backed"] is True,
            "W8 decode should remain cache backed",
        )

        w4_decoded = run_json(
            [
                binary,
                "cuda-session-greedy-decode",
                *common_session_args(model, cache, weight_bits=4),
                "--layer-start",
                "0",
                "--layer-count",
                "1",
                "--prompt-token-index",
                "1",
                "--max-new-tokens",
                "1",
            ]
        )
        expect(w4_decoded["decode_ready"] is True, "W4 decode failed")
        expect(numeric(w4_decoded, "cuda_int8_weight_bits") == 4, "decode lost W4 bits")
        expect(
            w4_decoded["cache_only_int8_embedding"] is False,
            "W4 must retain the raw embedding path",
        )
        expect(
            numeric(w4_decoded, "cache_only_raw_tensor_skip_count") == 0,
            "W4 must not skip the raw embedding",
        )
        return 0
    finally:
        cache.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"CUDA session W6 prewarm smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
