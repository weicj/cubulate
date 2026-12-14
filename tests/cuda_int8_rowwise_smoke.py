#!/usr/bin/env python3
import json
import subprocess
import sys
from pathlib import Path

import cuda_linear_smoke


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def run_payload(binary: Path, fixture: Path, tensor_name: str, mode: str, tensor_type: str) -> dict:
    args = [
        str(binary),
        "cuda-int8-rowwise-matvec-smoke",
        str(fixture),
        "--tensor-name",
        tensor_name,
        "--vector-mode",
        mode,
        "--output-limit",
        "8",
    ]
    if mode == "onehot":
        args.extend(["--onehot-index", "3"])
    completed = subprocess.run(
        args,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    payload = json.loads(completed.stdout)
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == "gguf_repacked_cuda", "unexpected source")
    expect(payload["operation"] == "int8_rowwise_matvec_f32", "unexpected operation")
    expect(payload["execution_format"] == "ExecW8A8RowwiseSymmetric", "unexpected execution format")
    expect(payload["orientation"] == "rows=dimensions[1],cols=dimensions[0]", "bad orientation")
    expect(payload["tensor_name"] == tensor_name, "unexpected tensor name")
    expect(payload["type"] == tensor_type, "unexpected tensor type")
    expect(payload["dimensions"] == [64, 8], "unexpected dimensions")
    expect(payload["rows"] == 8, "unexpected rows")
    expect(payload["cols"] == 64, "unexpected cols")
    expect(payload["input_count"] == 64, "unexpected input count")
    expect(payload["output_count"] == 8, "unexpected output count")
    expect(payload["repacked_weight_value_bytes"] == 512, "unexpected weight bytes")
    expect(payload["repacked_row_scale_bytes"] == 32, "unexpected row scale bytes")
    expect(payload["quantized_input_bytes"] == 64, "unexpected input bytes")
    expect(payload["output_bytes"] == 32, "unexpected output bytes")
    expect(payload["mismatch_count"] == 0, "expected GPU/CPU parity")
    expect(payload["max_abs_error"] <= 1e-6, "unexpected numeric drift")
    expect(payload["passed"] is True, "expected INT8 rowwise smoke pass")
    expect(payload["inference_ready"] is False, "smoke must not claim inference")
    return payload


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: cuda_int8_rowwise_smoke.py <cubulate> <fixture.gguf>", file=sys.stderr)
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    cuda_linear_smoke.write_k_quant_fixture(fixture)

    expected = {
        "blk.0.q4_k.linear": "Q4_K",
        "blk.0.q5_k.linear": "Q5_K",
        "blk.0.q6_k.linear": "Q6_K",
    }
    for tensor_name, tensor_type in expected.items():
        run_payload(binary, fixture, tensor_name, "ramp", tensor_type)
        run_payload(binary, fixture, tensor_name, "onehot", tensor_type)

    default_completed = subprocess.run(
        [
            str(binary),
            "cuda-int8-rowwise-matvec-smoke",
            str(fixture),
            "--vector-mode",
            "ramp",
            "--output-limit",
            "2",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    default_payload = json.loads(default_completed.stdout)
    expect(default_payload["tensor_name"] == "blk.0.q4_k.linear", "unexpected default tensor")
    expect(default_payload["type"] == "Q4_K", "unexpected default tensor type")
    expect(default_payload["output_count"] == 2, "unexpected limited output count")
    expect(default_payload["passed"] is True, "expected default INT8 rowwise pass")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"cuda int8 rowwise smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
