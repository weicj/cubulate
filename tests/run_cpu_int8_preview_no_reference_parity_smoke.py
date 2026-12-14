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
            "usage: run_cpu_int8_preview_no_reference_parity_smoke.py <cubulate> <fixture.gguf> [extra args...]",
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
    expect(payload["session_prepared"] is True, "expected prepared preview session")
    expect(payload["decode_ready"] is True, "expected execution to complete")
    expect(payload["execution_completed"] is True, "expected completed execution")
    expect(payload["execution_preview"] is True, "expected preview boundary")
    expect(payload["full_model_inference"] is False, "preview must not claim full inference")
    expect(payload["inference_ready"] is False, "preview must not claim inference readiness")
    expect(payload["reference_parity_enabled"] is False, "reference parity must be disabled")
    expect(payload["reference_parity_checked"] is False, "reference parity must not be checked")
    expect(payload["generated_token_count"] == 2, "unexpected generated token count")
    expect(payload["step_count"] == 2, "unexpected step count")
    expect(payload["layer_count"] == 2, "unexpected layer count")
    expect(payload["prefill_step_count"] == 2, "unexpected prefill step count")
    expect(numeric(payload, "prefill_score_active_step_count") > 0, "prefill must activate scores")
    expect(numeric(payload, "decode_score_active_step_count") > 0, "decode must activate scores")
    expect(numeric(payload, "prefill_key_cache_value_count") == 32, "unexpected key cache values")
    expect(numeric(payload, "prefill_value_cache_value_count") == 32, "unexpected value cache values")
    expect(payload["mismatch_count"] == 0, "no-reference path must not synthesize mismatches")
    expect(payload["prefill_mismatch_count"] == 0, "unexpected prefill mismatch count")
    expect(payload["decode_mismatch_count"] == 0, "unexpected decode mismatch count")
    expect(payload["max_abs_error"] == 0, "no-reference path must not synthesize error")
    expect(payload["passed"] is True, "expected command pass")
    expect(payload["persisted_int8_repack_cache_loaded"] is True, "expected attached cache")
    expect(
        payload["persisted_int8_repack_cache_path"] == str(cache_path),
        "unexpected cache path",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_tensor_count") == 16,
        "unexpected persisted cache tensor count",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_hit_count") == 16,
        "expected persisted cache hits",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_miss_count") == 0,
        "unexpected persisted cache misses",
    )
    expect(
        numeric(payload, "reference_int8_weight_cache_hit_count") == 0,
        "no-reference path must not hit reference INT8 cache",
    )
    expect(
        numeric(payload, "reference_int8_weight_cache_miss_count") == 0,
        "no-reference path must not miss reference INT8 cache",
    )
    expect(
        numeric(payload, "encoded_execution_int8_weight_tensor_read_count") == 0,
        "execution path should consume persisted INT8 weights",
    )
    expect(
        numeric(payload, "encoded_reference_int8_weight_tensor_read_count") == 0,
        "no-reference path must not read encoded reference INT8 tensors",
    )
    expect(
        numeric(payload, "encoded_f32_tensor_read_count") == 4,
        "expected four F32 norm reads",
    )

    cache_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"run cpu int8 preview no-reference parity smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
