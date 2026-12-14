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
            "usage: run_cpu_int8_preview_partial_cache_diagnostics_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    cache_path = fixture.with_suffix(".nxi8")
    cache_path.unlink(missing_ok=True)
    run_cpu_int8_preview_multilayer_smoke.write_fixture(fixture)

    build = run_json(
        [
            str(binary),
            "int8-repack-cache-build",
            str(fixture),
            str(cache_path),
            *extra_args,
            "--tensor-limit",
            "6",
            "--json",
        ]
    )
    expect(build["cache_ready"] is True, "partial cache build must succeed")
    expect(numeric(build, "written_tensor_count") == 4, "unexpected written tensor count")

    payload = run_json(
        [
            str(binary),
            "run",
            str(fixture),
            *extra_args,
            "--runtime-session",
            "cpu-int8-preview",
            "--int8-repack-cache",
            str(cache_path),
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
    expect(payload["decode_ready"] is True, "expected preview completion")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["persisted_int8_repack_cache_loaded"] is True, "expected attached cache")
    expect(
        payload["execution_weights_fully_cache_backed"] is False,
        "partial cache should not report full coverage",
    )
    expect(numeric(payload, "execution_weight_tensor_count") == 16, "unexpected execution tensor count")
    expect(
        numeric(payload, "execution_cache_backed_tensor_count") == 4,
        "unexpected cache-backed tensor count",
    )
    expect(
        numeric(payload, "execution_gguf_fallback_tensor_count") == 12,
        "unexpected fallback tensor count",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_hit_count") == 4,
        "unexpected persisted cache hit count",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_miss_count") == 12,
        "unexpected persisted cache miss count",
    )
    expect(
        numeric(payload, "encoded_execution_int8_weight_tensor_read_count") == 12,
        "unexpected execution fallback read count",
    )
    expect(
        payload["execution_cache_backed_tensor_names"]
        == [
            "blk.0.attn_k.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_v.weight",
            "token_embd.weight",
        ],
        "unexpected cache-backed tensor names",
    )
    expect(
        payload["execution_gguf_fallback_tensor_names"]
        == [
            "blk.0.attn_output.weight",
            "blk.0.ffn_down.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.1.attn_k.weight",
            "blk.1.attn_output.weight",
            "blk.1.attn_q.weight",
            "blk.1.attn_v.weight",
            "blk.1.ffn_down.weight",
            "blk.1.ffn_gate.weight",
            "blk.1.ffn_up.weight",
            "output.weight",
        ],
        "unexpected fallback tensor names",
    )

    cache_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(
            f"run cpu int8 preview partial cache diagnostics smoke failed: {error}",
            file=sys.stderr,
        )
        raise SystemExit(1)
