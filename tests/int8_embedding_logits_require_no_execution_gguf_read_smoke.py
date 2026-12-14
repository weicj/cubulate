#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import int8_embedding_logits_smoke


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
            "usage: int8_embedding_logits_require_no_execution_gguf_read_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    cache_path = fixture.with_suffix(".nxi8")
    cache_path.unlink(missing_ok=True)
    int8_embedding_logits_smoke.write_fixture(fixture)

    missing_cache = subprocess.run(
        [
            str(binary),
            "int8-embedding-logits-smoke",
            str(fixture),
            *extra_args,
            "--require-no-execution-gguf-read",
            "--token-id",
            "3",
            "--logits-limit",
            "5",
        ],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(missing_cache.returncode != 0, "missing cache should fail under no-GGUF-read requirement")
    expect(
        "requires cache-backed INT8 execution weights" in missing_cache.stderr,
        missing_cache.stderr,
    )

    payload = run_json(
        [
            str(binary),
            "int8-embedding-logits-smoke",
            str(fixture),
            *extra_args,
            "--int8-repack-cache",
            "auto",
            "--int8-repack-cache-create-if-missing",
            "--require-no-execution-gguf-read",
            "--token-id",
            "3",
            "--logits-limit",
            "5",
        ]
    )
    expect(payload["operation"] == "int8_embedding_logits_smoke", "unexpected operation")
    expect(payload["require_no_execution_gguf_read"] is True, "expected requirement echo")
    expect(
        payload["execution_weights_fully_cache_backed"] is True,
        "expected cache-backed execution",
    )
    expect(payload["persisted_int8_repack_cache_loaded"] is True, "expected attached cache")
    expect(
        payload["persisted_int8_repack_cache_path"] == str(cache_path),
        "unexpected attached cache path",
    )
    expect(numeric(payload, "persisted_int8_repack_cache_hit_count") == 2, "expected cache hits")
    expect(
        numeric(payload, "encoded_execution_int8_weight_tensor_read_count") == 0,
        "execution path should avoid GGUF reads",
    )
    expect(payload["passed"] is True, "expected pass")

    cache_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(
            f"int8 embedding logits require no execution GGUF read smoke failed: {error}",
            file=sys.stderr,
        )
        raise SystemExit(1)
