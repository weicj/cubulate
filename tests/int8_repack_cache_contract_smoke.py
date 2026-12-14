#!/usr/bin/env python3

from __future__ import annotations

import json
import shutil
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
            "usage: int8_repack_cache_contract_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    cache_path = fixture.with_suffix(".nxi8")
    relocated_fixture = fixture.with_name(f"{fixture.stem}_relocated{fixture.suffix}")
    cache_path.unlink(missing_ok=True)
    relocated_fixture.unlink(missing_ok=True)

    int8_session_token_standard_block_logits_smoke.write_fixture(fixture)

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
    expect(int(numeric(build_payload, "cache_version")) == 3, "unexpected cache version")
    expect(
        build_payload["source_model_contract_fingerprint_algorithm"] == "fnv1a64",
        "unexpected contract fingerprint algorithm",
    )
    expect(
        isinstance(build_payload["source_model_contract_fingerprint"], str)
        and build_payload["source_model_contract_fingerprint"].startswith("fnv1a64:"),
        "unexpected contract fingerprint",
    )

    shutil.copyfile(fixture, relocated_fixture)
    relocated_payload = run_json(
        [
            str(binary),
            "int8-embedding-logits-smoke",
            str(relocated_fixture),
            *extra_args,
            "--int8-repack-cache",
            str(cache_path),
            "--token-id",
            "3",
            "--logits-limit",
            "5",
        ]
    )
    expect(relocated_payload["passed"] is True, "relocated model should still pass")
    expect(
        relocated_payload["persisted_int8_repack_cache_loaded"] is True,
        "relocated identical model should attach the cache",
    )
    expect(
        relocated_payload["persisted_int8_repack_cache_path"] == str(cache_path),
        "unexpected relocated cache path",
    )
    expect(
        numeric(relocated_payload, "persisted_int8_repack_cache_tensor_count") == 9,
        "unexpected relocated cache tensor count",
    )
    expect(
        numeric(relocated_payload, "persisted_int8_repack_cache_hit_count") == 2,
        "expected relocated execution weights to come from the cache",
    )
    expect(
        numeric(relocated_payload, "encoded_execution_int8_weight_tensor_read_count") == 0,
        "relocated identical model should avoid GGUF execution-weight reads",
    )

    int8_session_token_standard_block_logits_smoke.write_fixture(fixture, head_count=8)
    mismatch = subprocess.run(
        [
            str(binary),
            "int8-embedding-logits-smoke",
            str(fixture),
            *extra_args,
            "--int8-repack-cache",
            str(cache_path),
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
    expect(mismatch.returncode != 0, "changed model contract should fail cache attach")
    expect(
        "int8-repack-cache source model contract fingerprint mismatch" in mismatch.stderr,
        f"unexpected mismatch error: {mismatch.stderr}",
    )

    cache_path.unlink(missing_ok=True)
    relocated_fixture.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"int8 repack cache contract smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
