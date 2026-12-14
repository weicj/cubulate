#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import int8_session_token_standard_block_logits_smoke


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def numeric(payload: dict[str, object], field: str) -> int:
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return int(value)
    raise AssertionError(f"expected numeric field {field}")


def run_json(command: list[str]) -> dict[str, object]:
    completed = subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    parsed = json.loads(completed.stdout)
    expect(isinstance(parsed, dict), "JSON root must be an object")
    return parsed


def run_text(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: run_cpu_int8_preview_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    cache_path = fixture.with_suffix(".nxi8")
    int8_session_token_standard_block_logits_smoke.write_fixture(fixture, score_active=True)

    build_payload = run_json(
        [
            str(binary),
            "int8-repack-cache-build",
            str(fixture),
            str(cache_path),
            *extra_args,
            "--json",
        ]
    )
    expect(build_payload["cache_ready"] is True, "cache build must succeed")

    base = [
        str(binary),
        "run",
        str(fixture),
        *extra_args,
        "--runtime-session",
        "cpu-int8-preview",
        "--int8-repack-cache",
        str(cache_path),
        "--prompt",
        "hello",
        "--add-bos",
        "--add-eos",
        "--layer-start",
        "0",
        "--layer-count",
        "1",
        "--context-length",
        "4",
        "--prompt-token-index",
        "1",
        "--max-new-tokens",
        "2",
    ]

    text = run_text(base)
    expect("Cubulate run" in text.stdout, text.stdout)
    expect("runtime_session_backend: cpu-int8-preview" in text.stdout, text.stdout)
    expect("decode_ready: true" in text.stdout, text.stdout)
    expect("inference_ready: false" in text.stdout, text.stdout)
    expect("generated_token_count: 2" in text.stdout, text.stdout)
    expect("stop_reason: max_new_tokens" in text.stdout, text.stdout)
    expect("persisted_int8_repack_cache_loaded: true" in text.stdout, text.stdout)
    expect(text.stderr == "", text.stderr)

    payload = run_json([*base, "--json"])
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is False, "CPU preview should report no CUDA")
    expect(payload["source"] == "cli_run", "unexpected source")
    expect(payload["operation"] == "run", "unexpected operation")
    expect(payload["runtime_session_backend"] == "cpu-int8-preview", "unexpected backend")
    expect(payload["session_prepared"] is True, "expected prepared preview session")
    expect(payload["decode_ready"] is True, "expected decode readiness")
    expect(payload["inference_ready"] is False, "must not claim full inference")
    expect(payload["execution_preview"] is True, "expected execution preview flag")
    expect(payload["full_model_inference"] is False, "preview must not claim full model inference")
    expect(payload["prompt_contract_accepted"] is True, "expected prompt contract")
    expect(payload["encoding_ready"] is True, "expected encoding readiness")
    expect(payload["encoding_kind"] == "preliminary_byte_bpe", "unexpected encoding kind")
    expect(payload["encoding_preliminary"] is True, "expected preliminary encoding")
    expect(payload["token_ids"] == [0, 9, 1], "unexpected token ids")
    expect(payload["generated_token_ids"] == [0, 0], "unexpected generated token ids")
    expect(payload["generated_token_count"] == 2, "unexpected generated token count")
    expect(payload["step_count"] == 2, "unexpected step count")
    expect(payload["stop_reason"] == "max_new_tokens", "unexpected stop reason")
    expect(payload["stopped_early"] is False, "unexpected early stop")
    expect(
        numeric(payload, "prefill_elapsed_ms") >= 0,
        "expected non-negative prefill timing",
    )
    expect(
        numeric(payload, "decode_elapsed_ms_total") >= 0,
        "expected non-negative decode timing",
    )
    expect(
        numeric(payload, "execution_elapsed_ms_total") >= numeric(payload, "prefill_elapsed_ms"),
        "execution timing should dominate prefill timing",
    )
    expect(
        numeric(payload, "decode_timed_step_count") == 1,
        "expected one timed continuation decode step",
    )
    expect(
        numeric(payload, "decode_generated_token_count") == 1,
        "expected one continuation decode token",
    )
    expect(
        numeric(payload, "prefill_tokens_per_second") >= 0,
        "expected non-negative prefill throughput",
    )
    expect(
        numeric(payload, "decode_tokens_per_second") >= 0,
        "expected non-negative decode throughput",
    )
    expect(
        numeric(payload, "generated_tokens_per_second") >= 0,
        "expected non-negative end-to-end throughput",
    )
    expect(payload["layer_start"] == 0, "unexpected layer start")
    expect(payload["layer_count"] == 1, "unexpected layer count")
    expect(payload["layer_end_exclusive"] == 1, "unexpected layer end")
    expect(payload["context_length"] == 4, "unexpected context length")
    expect(payload["hidden_size"] == 64, "unexpected hidden size")
    expect(payload["vocab_size"] == 16, "unexpected vocab size")
    expect(payload["logits_rows"] == 16, "unexpected logits rows")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["persisted_int8_repack_cache_loaded"] is True, "expected attached cache")
    expect(
        payload["persisted_int8_repack_cache_path"] == str(cache_path),
        "unexpected cache path",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_tensor_count") == 9,
        "unexpected persisted cache tensor count",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_hit_count") == 9,
        "expected persisted cache hits",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_miss_count") == 0,
        "unexpected persisted cache misses",
    )
    expect(
        numeric(payload, "int8_weight_cache_hit_count") == 9,
        "unexpected execution weight hit count",
    )
    expect(
        numeric(payload, "int8_weight_cache_miss_count") == 0,
        "unexpected execution weight miss count",
    )
    expect(
        numeric(payload, "reference_int8_weight_cache_hit_count") == 0,
        "unexpected reference hit count",
    )
    expect(
        numeric(payload, "reference_int8_weight_cache_miss_count") == 9,
        "unexpected reference miss count",
    )
    expect(
        numeric(payload, "encoded_execution_int8_weight_tensor_read_count") == 0,
        "execution path should not read GGUF encoded INT8 tensors",
    )
    expect(
        numeric(payload, "encoded_reference_int8_weight_tensor_read_count") == 9,
        "reference path should read GGUF encoded INT8 tensors",
    )
    expect(
        numeric(payload, "encoded_f32_tensor_read_count") == 2,
        "expected two F32 norm reads",
    )
    expect(
        numeric(payload, "cached_int8_weight_tensor_count") == 9,
        "unexpected cached execution tensor count",
    )
    expect(
        numeric(payload, "cached_f32_tensor_count") == 2,
        "unexpected cached F32 tensor count",
    )
    expect(
        numeric(payload, "cached_kv_plan_count") == 1,
        "unexpected cached KV plan count",
    )

    cache_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"run cpu int8 preview smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
