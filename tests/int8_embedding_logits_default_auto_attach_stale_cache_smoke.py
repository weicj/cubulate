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
            "usage: int8_embedding_logits_default_auto_attach_stale_cache_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    cache_path = fixture.with_suffix(".nxi8")
    cache_path.unlink(missing_ok=True)
    int8_embedding_logits_smoke.write_fixture(fixture, alignment=64)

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
    expect(cache_path.exists(), "expected built cache file")

    int8_embedding_logits_smoke.write_fixture(fixture, alignment=32)

    payload = run_json(
        [
            str(binary),
            "int8-embedding-logits-smoke",
            str(fixture),
            *extra_args,
            "--token-id",
            "3",
            "--logits-limit",
            "5",
        ]
    )
    expect(payload["operation"] == "int8_embedding_logits_smoke", "unexpected operation")
    expect(
        payload["persisted_int8_repack_cache_loaded"] is False,
        "stale implicit auto cache must be skipped",
    )
    expect(
        payload["persisted_int8_repack_cache_path"] is None,
        "stale implicit auto cache must not remain attached",
    )
    expect(numeric(payload, "persisted_int8_repack_cache_tensor_count") == 0, "unexpected tensor count")
    expect(numeric(payload, "persisted_int8_repack_cache_hit_count") == 0, "unexpected cache hits")
    expect(numeric(payload, "persisted_int8_repack_cache_miss_count") == 0, "unexpected cache misses")
    expect(
        numeric(payload, "encoded_execution_int8_weight_tensor_read_count") == 2,
        "execution weights should fall back to GGUF after stale cache skip",
    )
    expect(
        numeric(payload, "encoded_reference_int8_weight_tensor_read_count") == 0,
        "fallback path should reuse execution weights when no persisted cache is attached",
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
            f"int8 embedding logits default auto attach stale cache smoke failed: {error}",
            file=sys.stderr,
        )
        raise SystemExit(1)
