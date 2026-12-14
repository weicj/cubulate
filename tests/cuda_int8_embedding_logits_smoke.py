#!/usr/bin/env python3
import json
import subprocess
import sys
from pathlib import Path

import cuda_embedding_logits_smoke


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: cuda_int8_embedding_logits_smoke.py <cubulate> <fixture.gguf>", file=sys.stderr)
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    cuda_embedding_logits_smoke.write_fixture(fixture)

    completed = subprocess.run(
        [
            str(binary),
            "cuda-int8-embedding-logits-smoke",
            str(fixture),
            "--token-id",
            "3",
            "--logits-limit",
            "5",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    payload = json.loads(completed.stdout)
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == "gguf_repacked_cuda", "unexpected source")
    expect(payload["operation"] == "int8_embedding_logits_smoke", "unexpected operation")
    expect(payload["execution_format"] == "ExecW8A8RowwiseSymmetric", "unexpected execution format")
    expect(payload["orientation"] == "rows=dimensions[1],cols=dimensions[0]", "bad orientation")
    expect(payload["embedding_tensor_name"] == "token_embd.weight", "unexpected embedding tensor")
    expect(payload["embedding_type"] == "Q5_K", "unexpected embedding type")
    expect(payload["embedding_dimensions"] == [64, 8], "unexpected embedding dims")
    expect(payload["output_tensor_name"] == "output.weight", "unexpected output tensor")
    expect(payload["output_type"] == "Q6_K", "unexpected output type")
    expect(payload["output_dimensions"] == [64, 8], "unexpected output dims")
    expect(payload["token_id"] == 3, "unexpected token id")
    expect(payload["hidden_size"] == 64, "unexpected hidden size")
    expect(payload["vocab_size"] == 8, "unexpected vocab size")
    expect(payload["logits_rows"] == 8, "unexpected logits rows")
    expect(payload["hidden_output_count"] == 64, "unexpected hidden count")
    expect(payload["logits_output_count"] == 5, "unexpected logits output count")
    expect(payload["logits_output_bytes"] == 20, "unexpected logits output bytes")
    expect(payload["repacked_output_weight_value_bytes"] == 512, "unexpected output weight bytes")
    expect(payload["repacked_output_row_scale_bytes"] == 32, "unexpected row scale bytes")
    expect(payload["quantized_input_bytes"] == 64, "unexpected input bytes")
    expect(payload["mismatch_count"] == 0, "expected GPU/CPU parity")
    expect(payload["max_abs_error"] <= 1e-6, "unexpected numeric drift")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["inference_ready"] is False, "smoke must not claim inference")

    clamp_completed = subprocess.run(
        [
            str(binary),
            "cuda-int8-embedding-logits-smoke",
            str(fixture),
            "--token-id",
            "7",
            "--logits-limit",
            "999",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    clamp_payload = json.loads(clamp_completed.stdout)
    expect(clamp_payload["token_id"] == 7, "unexpected clamp token id")
    expect(clamp_payload["logits_output_count"] == 8, "logits should clamp to row count")
    expect(clamp_payload["passed"] is True, "expected clamped pass")

    invalid = subprocess.run(
        [
            str(binary),
            "cuda-int8-embedding-logits-smoke",
            str(fixture),
            "--token-id",
            "8",
            "--logits-limit",
            "5",
        ],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(invalid.returncode != 0, "out-of-range token should fail")
    expect("token_id is outside embedding rows" in invalid.stderr, "unexpected token error")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"cuda int8 embedding logits smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
