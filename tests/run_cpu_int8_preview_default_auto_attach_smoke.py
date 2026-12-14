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
            "usage: run_cpu_int8_preview_default_auto_attach_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    cache_path = fixture.with_suffix(".nxi8")
    cache_path.unlink(missing_ok=True)
    run_cpu_int8_preview_multilayer_smoke.write_fixture(fixture)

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

    payload = run_json(
        [
            str(binary),
            "run",
            str(fixture),
            *extra_args,
            "--runtime-session",
            "cpu-int8-preview",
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
    )

    expect(payload["runtime_session_backend"] == "cpu-int8-preview", "unexpected backend")
    expect(payload["decode_ready"] is True, "expected run completion")
    expect(payload["execution_completed"] is True, "expected completed execution")
    expect(payload["reference_parity_enabled"] is False, "reference parity must be disabled")
    expect(payload["reference_parity_checked"] is False, "reference parity must not be checked")
    expect(
        payload["persisted_int8_repack_cache_implicit_auto_path"] is True,
        "expected implicit auto attach",
    )
    expect(payload["persisted_int8_repack_cache_loaded"] is True, "expected auto-attached cache")
    expect(
        payload["persisted_int8_repack_cache_path"] == str(cache_path),
        "unexpected attached cache path",
    )
    expect(numeric(payload, "persisted_int8_repack_cache_version") == 3, "unexpected cache version")
    expect(
        payload["persisted_int8_repack_cache_selection_kind"] == "full_model",
        "unexpected auto-attached cache selection kind",
    )
    expect(
        payload["persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected"] is False,
        "full-model cache should not report preview-only selection",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_selection_layer_start") == 0,
        "unexpected attached cache layer start",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_selection_layer_count") == 0,
        "unexpected attached cache layer count",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_selection_layer_end_exclusive") == 0,
        "unexpected attached cache layer end",
    )
    expect(numeric(payload, "persisted_int8_repack_cache_tensor_count") == 16, "unexpected tensor count")
    expect(numeric(payload, "persisted_int8_repack_cache_hit_count") == 16, "expected cache hits")
    expect(numeric(payload, "persisted_int8_repack_cache_miss_count") == 0, "unexpected cache misses")
    expect(
        numeric(payload, "encoded_execution_int8_weight_tensor_read_count") == 0,
        "execution path should use attached cache",
    )
    expect(
        numeric(payload, "encoded_reference_int8_weight_tensor_read_count") == 0,
        "no-reference path must avoid reference reads",
    )

    cache_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"run cpu int8 preview default auto attach smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
