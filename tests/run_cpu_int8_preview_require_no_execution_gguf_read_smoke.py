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
            "usage: run_cpu_int8_preview_require_no_execution_gguf_read_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    cache_path = fixture.with_suffix(".nxi8")
    cache_path.unlink(missing_ok=True)
    run_cpu_int8_preview_multilayer_smoke.write_fixture(fixture)

    preview_command = [
        str(binary),
        "run",
        str(fixture),
        *extra_args,
        "--runtime-session",
        "cpu-int8-preview",
        "--int8-repack-cache",
        str(cache_path),
        "--require-no-execution-gguf-read",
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
    expect(build_payload["cache_ready"] is True, "full cache build must succeed")

    success = run_json(preview_command)
    expect(success["runtime_session_backend"] == "cpu-int8-preview", "unexpected backend")
    expect(success["require_no_execution_gguf_read"] is True, "expected requirement echo")
    expect(
        success["execution_weights_fully_cache_backed"] is True,
        "expected fully cache-backed execution",
    )
    expect(success["persisted_int8_repack_cache_loaded"] is True, "expected attached cache")
    expect(success["decode_ready"] is True, "expected decode readiness")
    expect(success["passed"] is True, "expected pass")
    expect(numeric(success, "persisted_int8_repack_cache_hit_count") == 16, "expected cache hits")
    expect(
        numeric(success, "encoded_execution_int8_weight_tensor_read_count") == 0,
        "full cache should avoid GGUF execution reads",
    )

    partial_build = run_json(
        [
            str(binary),
            "int8-repack-cache-build",
            str(fixture),
            str(cache_path),
            *extra_args,
            "--tensor-limit",
            "4",
            "--json",
        ]
    )
    expect(partial_build["cache_ready"] is True, "partial cache build must succeed")
    partial_written_tensor_count = numeric(partial_build, "written_tensor_count")
    expect(
        0 < partial_written_tensor_count < numeric(success, "persisted_int8_repack_cache_tensor_count"),
        "expected a partial cache artifact",
    )

    partial = subprocess.run(
        preview_command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(partial.returncode != 0, "partial cache should fail under no-GGUF-read requirement")
    expect(
        "requires cache-backed INT8 execution weights" in partial.stderr,
        partial.stderr,
    )

    cache_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(
            f"run cpu int8 preview require no execution GGUF read smoke failed: {error}",
            file=sys.stderr,
        )
        raise SystemExit(1)
