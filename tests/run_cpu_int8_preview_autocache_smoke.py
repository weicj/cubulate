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
    payload = json.loads(completed.stdout)
    expect(isinstance(payload, dict), "JSON root must be an object")
    expect(completed.stderr == "", completed.stderr)
    return payload


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: run_cpu_int8_preview_autocache_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    cache_path = fixture.with_suffix(".nxi8")
    cache_path.unlink(missing_ok=True)
    int8_session_token_standard_block_logits_smoke.write_fixture(fixture, score_active=True)

    command = [
        str(binary),
        "run",
        str(fixture),
        *extra_args,
        "--runtime-session",
        "cpu-int8-preview",
        "--int8-repack-cache",
        str(cache_path),
        "--int8-repack-cache-create-if-missing",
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
        "--json",
    ]

    first = run_json(command)
    expect(first["runtime_session_backend"] == "cpu-int8-preview", "unexpected backend")
    expect(first["decode_ready"] is True, "expected first run to pass")
    expect(first["passed"] is True, "expected first run to pass")
    expect(first["execution_preview"] is True, "expected preview boundary")
    expect(first["full_model_inference"] is False, "must remain preview-only")
    expect(first["inference_ready"] is False, "must not claim full inference")
    expect(
        first["persisted_int8_repack_cache_create_if_missing"] is True,
        "expected create-if-missing flag to be echoed",
    )
    expect(
        first["persisted_int8_repack_cache_loaded"] is True,
        "first run should attach the created cache",
    )
    expect(
        first["persisted_int8_repack_cache_created"] is True,
        "first run should materialize a cache",
    )
    expect(
        first["persisted_int8_repack_cache_created_path"] == str(cache_path),
        "unexpected created cache path",
    )
    expect(
        numeric(first, "persisted_int8_repack_cache_created_tensor_count") == 9,
        "unexpected created tensor count",
    )
    expect(
        numeric(first, "persisted_int8_repack_cache_created_bytes") > 0,
        "expected non-empty created cache",
    )
    expect(cache_path.exists(), "expected cache file to exist after first run")
    expect(
        numeric(first, "encoded_execution_int8_weight_tensor_read_count") == 0,
        "first run should execute from the created cache",
    )
    expect(
        numeric(first, "persisted_int8_repack_cache_hit_count") == 9,
        "first run should attach and hit the created cache",
    )

    second = run_json(command)
    expect(second["decode_ready"] is True, "expected second run to pass")
    expect(second["passed"] is True, "expected second run to pass")
    expect(
        second["persisted_int8_repack_cache_loaded"] is True,
        "second run should attach the created cache",
    )
    expect(
        second["persisted_int8_repack_cache_path"] == str(cache_path),
        "unexpected attached cache path",
    )
    expect(
        second["persisted_int8_repack_cache_created"] is False,
        "second run should reuse, not recreate",
    )
    expect(
        numeric(second, "persisted_int8_repack_cache_tensor_count") == 9,
        "unexpected attached cache tensor count",
    )
    expect(
        numeric(second, "persisted_int8_repack_cache_hit_count") == 9,
        "expected second-run execution weights to come from the cache",
    )
    expect(
        numeric(second, "persisted_int8_repack_cache_miss_count") == 0,
        "unexpected persisted cache miss count",
    )
    expect(
        numeric(second, "encoded_execution_int8_weight_tensor_read_count") == 0,
        "second run should avoid GGUF execution-weight reads",
    )

    cache_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"run cpu int8 preview autocache smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
