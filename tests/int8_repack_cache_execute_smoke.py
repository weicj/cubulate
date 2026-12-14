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
    raise AssertionError(f"expected numeric {field}, got {type(value).__name__}")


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


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: int8_repack_cache_execute_smoke.py <cubulate> <fixture.gguf> [extra args...]",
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
    expect(build_payload["output_exists"] is True, "cache output must exist")
    expect(numeric(build_payload, "written_tensor_count") == 9, "unexpected written tensor count")

    payload = run_json(
        [
            str(binary),
            "int8-session-greedy-decode-smoke",
            str(fixture),
            *extra_args,
            "--int8-repack-cache",
            str(cache_path),
            "--prompt",
            "hello",
            "--add-bos",
            "--add-eos",
            "--layer",
            "0",
            "--context-length",
            "4",
            "--prompt-token-index",
            "1",
            "--max-new-tokens",
            "2",
        ]
    )

    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["source"] == "cpu_reference", "unexpected source")
    expect(payload["operation"] == "int8_session_greedy_decode_smoke", "unexpected operation")
    expect(payload["execution_format"] == "ExecW8A8RowwiseSymmetric", "unexpected format")
    expect(payload["token_ids"] == [0, 9, 1], "unexpected token ids")
    expect(payload["generated_token_ids"] == [0, 0], "unexpected generated tokens")
    expect(payload["passed"] is True, "cache-backed decode should pass")
    expect(payload["inference_ready"] is False, "smoke must not claim inference")
    expect(payload["persisted_int8_repack_cache_loaded"] is True, "cache should be attached")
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
        "expected all execution weights to come from persisted cache",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_miss_count") == 0,
        "unexpected persisted cache miss count",
    )
    expect(
        numeric(payload, "int8_weight_cache_hit_count") == 9,
        "execution weight cache should be preloaded from artifact",
    )
    expect(
        numeric(payload, "int8_weight_cache_miss_count") == 0,
        "artifact-backed execution should not repack from GGUF",
    )
    expect(
        numeric(payload, "reference_int8_weight_cache_hit_count") == 0,
        "reference weights should be first-touch misses",
    )
    expect(
        numeric(payload, "reference_int8_weight_cache_miss_count") == 9,
        "reference path should still load original GGUF weights",
    )
    expect(numeric(payload, "encoded_tensor_read_count") == 11, "unexpected total GGUF reads")
    expect(
        numeric(payload, "encoded_execution_int8_weight_tensor_read_count") == 0,
        "execution path should not read encoded GGUF weights",
    )
    expect(
        numeric(payload, "encoded_reference_int8_weight_tensor_read_count") == 9,
        "reference path should read 9 encoded GGUF weights",
    )
    expect(
        numeric(payload, "encoded_f32_tensor_read_count") == 2,
        "expected two F32 norm tensor reads",
    )
    expect(
        numeric(payload, "cached_int8_weight_tensor_count") == 9,
        "unexpected execution weight cache size",
    )
    expect(
        numeric(payload, "cached_f32_tensor_count") == 2,
        "unexpected F32 tensor cache size",
    )
    expect(numeric(payload, "cached_kv_plan_count") == 1, "unexpected KV plan cache size")

    cache_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"int8 repack cache execute smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
