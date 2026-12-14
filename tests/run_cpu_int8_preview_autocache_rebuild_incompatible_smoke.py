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
            "usage: run_cpu_int8_preview_autocache_rebuild_incompatible_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    cache_path = fixture.with_suffix(".nxi8")
    cache_path.unlink(missing_ok=True)
    run_cpu_int8_preview_multilayer_smoke.write_fixture(fixture, alignment=64)

    command = [
        str(binary),
        "run",
        str(fixture),
        *extra_args,
        "--runtime-session",
        "cpu-int8-preview",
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
    expect(first["decode_ready"] is True, "expected first run completion")
    expect(first["passed"] is True, "expected first run pass")
    expect(
        first["persisted_int8_repack_cache_create_if_missing"] is True,
        "expected create-if-missing echo",
    )
    expect(
        first["persisted_int8_repack_cache_implicit_auto_path"] is True,
        "expected implicit auto cache path",
    )
    expect(first["persisted_int8_repack_cache_loaded"] is True, "first run should attach cache")
    expect(first["persisted_int8_repack_cache_created"] is True, "first run should create cache")
    expect(
        first["persisted_int8_repack_cache_replaced_incompatible"] is False,
        "fresh cache should not report incompatible replacement",
    )
    expect(
        first["persisted_int8_repack_cache_incompatible_reason"] is None,
        "fresh cache should not report incompatible reason",
    )
    expect(
        first["persisted_int8_repack_cache_created_path"] == str(cache_path),
        "unexpected created cache path",
    )
    expect(numeric(first, "persisted_int8_repack_cache_created_tensor_count") == 16, "unexpected tensor count")
    expect(numeric(first, "persisted_int8_repack_cache_created_bytes") > 0, "expected non-empty cache")
    expect(cache_path.exists(), "expected cache file after first run")
    expect(numeric(first, "persisted_int8_repack_cache_hit_count") == 16, "expected cache hits")
    expect(
        numeric(first, "encoded_execution_int8_weight_tensor_read_count") == 0,
        "first run should execute from attached cache",
    )

    run_cpu_int8_preview_multilayer_smoke.write_fixture(fixture, alignment=32)

    second = run_json(command)
    expect(second["runtime_session_backend"] == "cpu-int8-preview", "unexpected backend")
    expect(second["decode_ready"] is True, "expected second run completion")
    expect(second["passed"] is True, "expected second run pass")
    expect(second["persisted_int8_repack_cache_loaded"] is True, "second run should attach cache")
    expect(
        second["persisted_int8_repack_cache_created"] is True,
        "incompatible cache should be rebuilt before attach",
    )
    expect(
        second["persisted_int8_repack_cache_replaced_incompatible"] is True,
        "rebuild should report incompatible replacement",
    )
    expect(
        second["persisted_int8_repack_cache_incompatible_reason"]
        == "int8-repack-cache source model contract fingerprint mismatch",
        "unexpected incompatible reason",
    )
    expect(
        second["persisted_int8_repack_cache_created_path"] == str(cache_path),
        "unexpected rebuilt cache path",
    )
    expect(
        second["persisted_int8_repack_cache_path"] == str(cache_path),
        "unexpected attached cache path",
    )
    expect(numeric(second, "persisted_int8_repack_cache_tensor_count") == 16, "unexpected tensor count")
    expect(numeric(second, "persisted_int8_repack_cache_hit_count") == 16, "expected cache hits")
    expect(numeric(second, "persisted_int8_repack_cache_miss_count") == 0, "unexpected cache misses")
    expect(
        numeric(second, "encoded_execution_int8_weight_tensor_read_count") == 0,
        "rebuilt cache should still avoid GGUF execution-weight reads",
    )
    expect(
        numeric(second, "encoded_reference_int8_weight_tensor_read_count") == 0,
        "no-reference parity path must avoid reference reads",
    )

    cache_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(
            f"run cpu int8 preview autocache rebuild incompatible smoke failed: {error}",
            file=sys.stderr,
        )
        raise SystemExit(1)
