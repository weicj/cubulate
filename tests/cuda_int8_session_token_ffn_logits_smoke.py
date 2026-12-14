#!/usr/bin/env python3

import json
import subprocess
import sys
from pathlib import Path

import session_token_ffn_logits_smoke


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def run_json(command: list[str]) -> tuple[int, dict]:
    completed = subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.returncode != 0:
        if completed.stdout:
            print(completed.stdout.rstrip(), file=sys.stderr)
        if completed.stderr:
            print(completed.stderr.rstrip(), file=sys.stderr)
        raise RuntimeError(f"command failed: {completed.returncode}")
    return completed.returncode, json.loads(completed.stdout)


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: cuda_int8_session_token_ffn_logits_smoke.py <cubulate> <fixture.gguf> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    session_token_ffn_logits_smoke.write_session_token_ffn_logits_fixture(fixture)

    rc, payload = run_json(
        [
            str(binary),
            "cuda-session-token-int8-ffn-logits-smoke",
            str(fixture),
            *extra_args,
            "--layer",
            "0",
            "--prompt-token-index",
            "1",
            "--logits-limit",
            "4",
        ]
    )
    expect(rc == 0, "CUDA INT8 session token FFN logits smoke should pass")
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == "cuda_session_int8_logits_int8", "unexpected source")
    expect(payload["operation"] == "session_token_int8_ffn_logits_smoke", "unexpected operation")
    expect(payload["session_prepared"] is True, "expected prepared session")
    expect(payload["runtime_logits_ready"] is True, "expected logits runtime")
    expect(payload["int8_ffn_runtime_ready"] is True, "expected INT8 FFN runtime")
    expect(payload["output_weight_source"] == "gguf_repacked_cuda", "unexpected output weight source")
    expect(
        payload["output_weight_int8_repack_cache_used"] is False,
        "unexpected output weight cache usage",
    )
    expect(
        payload["output_weight_int8_repack_cache_path"] is None,
        "unexpected output weight cache path",
    )
    expect(
        payload["output_weight_int8_runtime_ready"] is True,
        "expected INT8 output weight runtime",
    )
    expect(
        payload["output_weight_execution_format"] == "ExecW8A8RowwiseSymmetric",
        "unexpected output weight format",
    )
    expect(payload["execution_format"] == "ExecW8A8RowwiseSymmetric", "unexpected format")
    expect(payload["token_ids"] == [0, 9, 1], "unexpected token ids")
    expect(payload["prompt_token_index"] == 1, "unexpected prompt token index")
    expect(payload["prompt_token_id"] == 9, "unexpected prompt token id")
    expect(payload["embedding_tensor_name"] == "token_embd.weight", "unexpected embedding tensor")
    expect(payload["norm_tensor_name"] == "blk.0.ffn_norm.weight", "unexpected norm tensor")
    expect(payload["gate_tensor_name"] == "blk.0.ffn_gate.weight", "unexpected gate tensor")
    expect(payload["up_tensor_name"] == "blk.0.ffn_up.weight", "unexpected up tensor")
    expect(payload["down_tensor_name"] == "blk.0.ffn_down.weight", "unexpected down tensor")
    expect(payload["output_tensor_name"] == "output.weight", "unexpected output tensor")
    expect(payload["hidden_size"] == 64, "unexpected hidden size")
    expect(payload["ffn_intermediate_size"] == 8, "unexpected intermediate size")
    expect(payload["vocab_size"] == 16, "unexpected vocab size")
    expect(payload["logits_output_count"] == 4, "unexpected logits output count")
    expect(payload["residual_mismatch_count"] == 0, "expected residual parity")
    expect(payload["logits_mismatch_count"] == 0, "expected logits parity")
    expect(payload["mismatch_count"] == 0, "expected total parity")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["inference_ready"] is False, "must not claim inference")

    rc, repeated = run_json(
        [
            str(binary),
            "cuda-session-token-int8-ffn-logits-smoke",
            str(fixture),
            *extra_args,
            "--layer",
            "0",
            "--prompt-token-index",
            "1",
            "--logits-limit",
            "6",
            "--repeat",
            "3",
        ]
    )
    expect(rc == 0, "repeated CUDA INT8 session token FFN logits smoke should pass")
    expect(repeated["repeat"] == 3, "unexpected repeat count")
    expect(repeated["logits_output_count"] == 6, "unexpected repeated logits count")
    expect(repeated["passed"] is True, "expected repeated pass")

    rc, token0 = run_json(
        [
            str(binary),
            "cuda-session-token-int8-ffn-logits-smoke",
            str(fixture),
            *extra_args,
            "--layer",
            "0",
            "--prompt-token-index",
            "0",
            "--logits-limit",
            "4",
        ]
    )
    expect(rc == 0, "token0 CUDA INT8 session token FFN logits smoke should pass")
    expect(token0["prompt_token_index"] == 0, "unexpected token0 prompt token index")
    expect(token0["prompt_token_id"] == 0, "unexpected token0 prompt token id")
    expect(token0["residual_mismatch_count"] == 0, "expected token0 residual parity")
    expect(token0["logits_mismatch_count"] == 0, "expected token0 logits parity")
    expect(token0["mismatch_count"] == 0, "expected token0 total parity")
    expect(token0["passed"] is True, "expected token0 pass")

    invalid = subprocess.run(
        [
            str(binary),
            "cuda-session-token-int8-ffn-logits-smoke",
            str(fixture),
            *extra_args,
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
    expect(
        "prompt_token_index is out of range" in invalid.stderr,
        "unexpected prompt-token error",
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"cuda INT8 session token FFN logits smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
