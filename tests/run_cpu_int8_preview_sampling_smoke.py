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
            "usage: run_cpu_int8_preview_sampling_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    cache_path = fixture.with_suffix(".nxi8")
    int8_session_token_standard_block_logits_smoke.write_fixture(fixture, score_active=True)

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

    command = [
        str(binary),
        "run",
        str(fixture),
        *extra_args,
        "--runtime-session",
        "cpu-int8-preview",
        "--int8-repack-cache",
        str(cache_path),
        "--prompt",
        "hello",
        "--add-bos",
        "--add-eos",
        "--layer-start",
        "0",
        "--layer-count",
        "1",
        "--context-length",
        "5",
        "--prompt-token-index",
        "1",
        "--max-new-tokens",
        "3",
        "--temperature",
        "100",
        "--top-p",
        "1.0",
        "--seed",
        "7",
        "--json",
    ]

    first = run_json(command)
    second = run_json(command)

    expect(first["runtime_session_backend"] == "cpu-int8-preview", "unexpected backend")
    expect(first["session_prepared"] is True, "expected prepared session")
    expect(first["execution_preview"] is True, "expected preview surface")
    expect(first["full_model_inference"] is False, "must not claim full inference")
    expect(first["inference_ready"] is False, "must remain preview-only")
    expect(first["sampling_enabled"] is True, "expected sampling to be enabled")
    expect(first["temperature"] == 100, "unexpected temperature")
    expect(first["top_p"] == 1, "unexpected top_p")
    expect(first["seed_present"] is True, "expected explicit seed")
    expect(first["seed"] == 7, "unexpected seed")
    expect(first["generated_token_count"] == 3, "unexpected generated token count")
    expect(first["step_count"] == 3, "unexpected step count")
    expect(first["decode_ready"] is True, "expected parity-preserving preview")
    expect(first["passed"] is True, "expected pass")
    expect(first["generated_token_ids"] == second["generated_token_ids"], "sampling must be reproducible")

    first_steps = first.get("steps")
    second_steps = second.get("steps")
    expect(isinstance(first_steps, list) and isinstance(second_steps, list), "expected steps arrays")
    expect(len(first_steps) == 3 and len(second_steps) == 3, "unexpected steps length")

    for left, right in zip(first_steps, second_steps):
        expect(left["sampled"] is True, "step should report sampled=true")
        expect(left["sampled_token_index"] == left["next_token_id"], "sampled token must match next token")
        expect(
            left["sampled_token_index"] == right["sampled_token_index"],
            "seeded sampling must be reproducible",
        )

    expect(
        any(step["sampled_token_index"] != step["top_logit_index"] for step in first_steps),
        "expected at least one sampled step to differ from greedy argmax",
    )

    cache_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"run cpu int8 preview sampling smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
