#!/usr/bin/env python3
import json
import struct
import subprocess
import sys
from pathlib import Path


def write_string(handle, value: str) -> None:
    data = value.encode("utf-8")
    handle.write(struct.pack("<Q", len(data)))
    handle.write(data)


def write_padding(handle, alignment: int) -> None:
    position = handle.tell()
    padding = (-position) % alignment
    handle.write(b"\0" * padding)


def q6_k_sample_block() -> bytes:
    data = bytearray(210)
    data[0] = 0x10
    data[1] = 0x2F
    data[32] = 0x13
    data[64] = 0x52
    data[96] = 0x80
    data[128] = 0x4B
    data[192] = 2
    data[194] = 3
    data[196] = 255
    data[198] = 4
    data[208:210] = struct.pack("<H", 0x3C00)
    return bytes(data)


def q4_k_sample_block() -> bytes:
    data = bytearray(144)
    data[0:2] = struct.pack("<H", 0x3C00)
    data[2:4] = struct.pack("<H", 0x0000)
    data[4] = 1
    data[16] = 0x01
    data[17] = 0x02
    data[18] = 0x03
    data[19] = 0x04
    return bytes(data)


def q5_k_sample_block() -> bytes:
    data = bytearray(176)
    data[0:2] = struct.pack("<H", 0x3C00)
    data[2:4] = struct.pack("<H", 0x0000)
    data[4] = 1
    data[16] = 0x01
    data[48] = 0x01
    data[49] = 0x02
    data[50] = 0x03
    data[51] = 0x04
    return bytes(data)


def write_tensor_info(handle, name: str, ggml_type: int, dims: list[int], data_offset: int) -> None:
    write_string(handle, name)
    handle.write(struct.pack("<I", len(dims)))
    for dim in dims:
        handle.write(struct.pack("<Q", dim))
    handle.write(struct.pack("<I", ggml_type))
    handle.write(struct.pack("<Q", data_offset))


def write_k_quant_fixture(path: Path) -> None:
    q4 = q4_k_sample_block() * 2
    q5 = q5_k_sample_block() * 2
    q6 = q6_k_sample_block() * 2
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, 3, 1))

        write_string(handle, "general.alignment")
        handle.write(struct.pack("<I", 4))  # uint32
        handle.write(struct.pack("<I", 64))

        dims = [64, 8]
        write_tensor_info(handle, "blk.0.q4_k.linear", 12, dims, 0)
        write_tensor_info(handle, "blk.0.q5_k.linear", 13, dims, len(q4))
        write_tensor_info(handle, "blk.0.q6_k.linear", 14, dims, len(q4) + len(q5))

        write_padding(handle, 64)
        handle.write(q4)
        handle.write(q5)
        handle.write(q6)


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def run_payload(binary: Path, fixture: Path, tensor_name: str, mode: str, tensor_type: str) -> dict:
    args = [
        str(binary),
        "cuda-kquant-matvec-smoke",
        str(fixture),
        "--tensor-name",
        tensor_name,
        "--vector-mode",
        mode,
        "--output-limit",
        "8",
        "--gpu-budget-bytes",
        "2048",
        "--staging-bytes",
        "64",
        "--tensor-limit",
        "3",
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
    expect(payload["source"] == "cuda_resident", "unexpected source")
    expect(payload["operation"] == "kquant_matvec_f32", "unexpected operation")
    expect(payload["orientation"] == "rows=dimensions[1],cols=dimensions[0]", "bad orientation")
    expect(payload["tensor_name"] == tensor_name, "unexpected tensor name")
    expect(payload["type"] == tensor_type, "unexpected tensor type")
    expect(payload["dimensions"] == [64, 8], "unexpected dimensions")
    expect(payload["rows"] == 8, "unexpected rows")
    expect(payload["cols"] == 64, "unexpected cols")
    expect(payload["input_count"] == 64, "unexpected input count")
    expect(payload["output_count"] == 8, "unexpected output count")
    expect(payload["output_bytes"] == 32, "unexpected output bytes")
    expect(payload["mismatch_count"] == 0, "expected GPU/CPU parity")
    expect(payload["max_abs_error"] == 0, "expected exact fixture parity")
    expect(payload["passed"] is True, "expected matvec pass")
    expect(payload["inference_ready"] is False, "matvec smoke must not claim inference")
    return payload


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: cuda_linear_smoke.py <cubulate> <fixture.gguf>", file=sys.stderr)
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    write_k_quant_fixture(fixture)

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
            "cuda-kquant-matvec-smoke",
            str(fixture),
            "--vector-mode",
            "ramp",
            "--output-limit",
            "2",
            "--gpu-budget-bytes",
            "2048",
            "--staging-bytes",
            "64",
            "--tensor-limit",
            "3",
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
    expect(default_payload["passed"] is True, "expected default matvec pass")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"cuda linear smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
