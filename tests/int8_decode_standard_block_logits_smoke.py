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


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: int8_decode_standard_block_logits_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    int8_session_token_standard_block_logits_smoke.write_fixture(fixture, score_active=True)

    completed = subprocess.run(
        [
            str(binary),
            "int8-decode-standard-block-logits-smoke",
            str(fixture),
            *extra_args,
            "--prompt",
            "hello",
            "--add-bos",
            "--add-eos",
            "--decode-token-id",
            "9",
            "--decode-token-id",
            "1",
            "--layer",
            "0",
            "--context-length",
            "5",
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
    expect(payload["operation"] == "int8_decode_standard_block_logits_smoke", "unexpected operation")
    expect(payload["execution_format"] == "ExecW8A8RowwiseSymmetric", "unexpected format")
    expect(payload["prompt_token_ids"] == [0, 9, 1], "unexpected prompt token ids")
    expect(payload["decode_token_ids"] == [9, 1], "unexpected decode token ids")
    expect(payload["prompt_token_count"] == 3, "unexpected prompt token count")
    expect(payload["decode_token_count"] == 2, "unexpected decode token count")
    expect(payload["context_length"] == 5, "unexpected context length")
    expect(payload["prefill_visible_context_length"] == 3, "unexpected prefill context")
    expect(payload["decode_visible_context_length"] == 5, "unexpected decode-visible context")
    expect(payload["prefill_step_count"] == 3, "unexpected prefill step count")
    expect(payload["decode_step_count"] == 2, "unexpected decode step count")
    expect(payload["score_active_step_count"] == 2, "all decode steps should be score-active")
    expect(payload["score_nonzero_counts"] == [16, 20], "unexpected decode score nonzero counts")
    expect(payload["weight_nonuniform_counts"] == [16, 20], "unexpected decode weight nonuniform counts")
    expect(payload["attention_output_nonzero_counts"] == [16, 16], "unexpected attention output counts")
    expect(payload["prefill_key_cache_value_count"] == 24, "unexpected prefill key cache size")
    expect(payload["prefill_value_cache_value_count"] == 24, "unexpected prefill value cache size")
    expect(payload["decode_key_cache_value_count"] == 40, "unexpected decode key cache size")
    expect(payload["decode_value_cache_value_count"] == 40, "unexpected decode value cache size")
    expect(payload["attention_scores_mismatch_count"] == 0, "attention score parity failed")
    expect(payload["attention_weights_mismatch_count"] == 0, "attention weight parity failed")
    expect(payload["final_hidden_mismatch_count"] == 0, "final hidden parity failed")
    expect(payload["logits_mismatch_count"] == 0, "logits parity failed")
    expect(payload["mismatch_count"] == 0, "expected no mismatch")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["inference_ready"] is False, "must not claim inference")

    invalid = subprocess.run(
        [
            str(binary),
            "int8-decode-standard-block-logits-smoke",
            str(fixture),
            *extra_args,
            "--prompt",
            "hello",
            "--add-bos",
            "--add-eos",
            "--decode-token-id",
            "9",
            "--decode-token-id",
            "1",
            "--layer",
            "0",
            "--context-length",
            "4",
            "--logits-limit",
            "4",
        ],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(invalid.returncode != 0, "undersized context should fail")
    expect(
        "prompt+decode token count exceeds context length" in invalid.stderr,
        "unexpected undersized-context error",
    )

    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"int8 decode standard block logits smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
