#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import run_cpu_int8_preview_multilayer_smoke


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
            "usage: run_cpu_int8_preview_auto_cache_path_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    cache_path = fixture.with_suffix(".nxi8")
    cache_path.unlink(missing_ok=True)
    run_cpu_int8_preview_multilayer_smoke.write_fixture(fixture)

    command = [
        str(binary),
        "run",
        str(fixture),
        *extra_args,
        "--runtime-session",
        "cpu-int8-preview",
        "--int8-repack-cache",
        "auto",
        "--int8-repack-cache-create-if-missing",
        "--no-reference-parity",
        "--prompt",
        "hello",
        "--add-bos",
        "--add-eos",
        "--layer-start",
        "0",
        "--layer-count",
        "auto",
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
    expect(first["decode_ready"] is True, "expected execution to complete")
    expect(first["execution_completed"] is True, "expected completed execution")
    expect(first["execution_preview"] is True, "expected preview boundary")
    expect(first["inference_ready"] is False, "preview must not claim inference readiness")
    expect(first["full_model_inference"] is False, "preview must not claim full inference")
    expect(first["reference_parity_enabled"] is False, "reference parity must be disabled")
    expect(first["reference_parity_checked"] is False, "reference parity must not be checked")
    expect(first["persisted_int8_repack_cache_create_if_missing"] is True, "expected create flag")
    expect(first["persisted_int8_repack_cache_loaded"] is True, "first run should attach cache")
    expect(first["persisted_int8_repack_cache_created"] is True, "first run should create cache")
    expect(
        first["persisted_int8_repack_cache_created_path"] == str(cache_path),
        "unexpected created cache path",
    )
    expect(numeric(first, "persisted_int8_repack_cache_created_tensor_count") == 16, "unexpected tensor count")
    expect(numeric(first, "persisted_int8_repack_cache_created_bytes") > 0, "expected non-empty cache")
    expect(cache_path.exists(), "expected auto cache path to exist")
    expect(numeric(first, "persisted_int8_repack_cache_hit_count") == 16, "expected cache hits on first run")
    expect(numeric(first, "encoded_execution_int8_weight_tensor_read_count") == 0, "first run should execute from attached cache")
    expect(numeric(first, "encoded_reference_int8_weight_tensor_read_count") == 0, "no-reference path must avoid reference reads")

    second = run_json(command)
    expect(second["decode_ready"] is True, "expected second run to complete")
    expect(second["execution_completed"] is True, "expected second run execution completion")
    expect(second["passed"] is True, "expected second run pass")
    expect(second["persisted_int8_repack_cache_loaded"] is True, "second run should attach auto cache")
    expect(
        second["persisted_int8_repack_cache_path"] == str(cache_path),
        "unexpected attached auto cache path",
    )
    expect(second["persisted_int8_repack_cache_created"] is False, "second run should reuse cache")
    expect(numeric(second, "persisted_int8_repack_cache_tensor_count") == 16, "unexpected cache tensor count")
    expect(numeric(second, "persisted_int8_repack_cache_hit_count") == 16, "expected cache hits")
    expect(numeric(second, "persisted_int8_repack_cache_miss_count") == 0, "unexpected cache misses")
    expect(numeric(second, "encoded_execution_int8_weight_tensor_read_count") == 0, "second run should avoid GGUF execution reads")
    expect(numeric(second, "encoded_reference_int8_weight_tensor_read_count") == 0, "no-reference path must avoid reference reads")
    expect(numeric(second, "reference_int8_weight_cache_miss_count") == 0, "no-reference path must not resolve reference cache")

    cache_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"run cpu int8 preview auto cache path smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
