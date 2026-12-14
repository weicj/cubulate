#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import session_token_ffn_logits_smoke


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: int8_session_token_ffn_logits_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    session_token_ffn_logits_smoke.write_session_token_ffn_logits_fixture(fixture)

    completed = subprocess.run(
        [
            str(binary),
            "int8-session-token-ffn-logits-smoke",
            str(fixture),
            *extra_args,
            "--prompt",
            "hello",
            "--add-bos",
            "--add-eos",
            "--layer",
            "0",
            "--prompt-token-index",
            "1",
            "--logits-limit",
            "4",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    payload = json.loads(completed.stdout)
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["source"] == "cpu_reference", "unexpected source")
    expect(payload["operation"] == "int8_session_token_ffn_logits_smoke", "unexpected operation")
    expect(payload["execution_format"] == "ExecW8A8RowwiseSymmetric", "unexpected format")
    expect(payload["token_ids"] == [0, 9, 1], "unexpected token ids")
    expect(payload["prompt_token_index"] == 1, "unexpected token index")
    expect(payload["prompt_token_id"] == 9, "unexpected token id")
    expect(payload["embedding_tensor_name"] == "token_embd.weight", "unexpected embedding tensor")
    expect(payload["gate_tensor_name"] == "blk.0.ffn_gate.weight", "unexpected gate tensor")
    expect(payload["up_tensor_name"] == "blk.0.ffn_up.weight", "unexpected up tensor")
    expect(payload["down_tensor_name"] == "blk.0.ffn_down.weight", "unexpected down tensor")
    expect(payload["output_tensor_name"] == "output.weight", "unexpected output tensor")
    expect(payload["hidden_size"] == 64, "unexpected hidden size")
    expect(payload["ffn_intermediate_size"] == 8, "unexpected intermediate size")
    expect(payload["vocab_size"] == 16, "unexpected vocab size")
    expect(payload["logits_output_count"] == 4, "unexpected logits count")
    expect(payload["passed"] is True, "expected INT8 session smoke pass")
    expect(payload["inference_ready"] is False, "must not claim inference")

    repeated = subprocess.run(
        [
            str(binary),
            "int8-session-token-ffn-logits-smoke",
            str(fixture),
            *extra_args,
            "--prompt",
            "hello",
            "--add-bos",
            "--add-eos",
            "--layer",
            "0",
            "--prompt-token-index",
            "1",
            "--logits-limit",
            "6",
            "--repeat",
            "3",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    repeated_payload = json.loads(repeated.stdout)
    expect(repeated_payload["repeat"] == 3, "unexpected repeat count")
    expect(repeated_payload["logits_output_count"] == 6, "unexpected repeated logits count")
    expect(repeated_payload["passed"] is True, "expected repeated INT8 session smoke pass")

    invalid = subprocess.run(
        [
            str(binary),
            "int8-session-token-ffn-logits-smoke",
            str(fixture),
            *extra_args,
            "--prompt",
            "hello",
            "--add-bos",
            "--add-eos",
            "--layer",
            "0",
            "--prompt-token-index",
            "99",
        ],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(invalid.returncode != 0, "out-of-range prompt token should fail")
    expect("prompt token index is out of range" in invalid.stderr, "unexpected prompt-token error")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"int8 session token ffn logits smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
