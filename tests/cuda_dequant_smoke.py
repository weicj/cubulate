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


def write_tensor_info(handle, name: str, ggml_type: int, data_offset: int) -> None:
    write_string(handle, name)
    handle.write(struct.pack("<I", 1))
    handle.write(struct.pack("<Q", 256))
    handle.write(struct.pack("<I", ggml_type))
    handle.write(struct.pack("<Q", data_offset))


def write_k_quant_fixture(path: Path) -> None:
    q4 = q4_k_sample_block()
    q5 = q5_k_sample_block()
    q6 = q6_k_sample_block()
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, 3, 1))

        write_string(handle, "general.alignment")
        handle.write(struct.pack("<I", 4))  # uint32
        handle.write(struct.pack("<I", 64))

        write_tensor_info(handle, "blk.0.q4_k.weight", 12, 0)
        write_tensor_info(handle, "blk.0.q5_k.weight", 13, len(q4))
        write_tensor_info(handle, "blk.0.q6_k.weight", 14, len(q4) + len(q5))

        write_padding(handle, 64)
        handle.write(q4)
        handle.write(q5)
        handle.write(q6)


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: cuda_dequant_smoke.py <cubulate> <fixture.gguf>", file=sys.stderr)
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    write_k_quant_fixture(fixture)

    expected = {
        "blk.0.q4_k.weight": "Q4_K",
        "blk.0.q5_k.weight": "Q5_K",
        "blk.0.q6_k.weight": "Q6_K",
    }
    for tensor_name, tensor_type in expected.items():
        for command in ("cuda-dequant-smoke", "cuda-resident-dequant-smoke"):
            args = [
                str(binary),
                command,
                str(fixture),
                "--tensor-name",
                tensor_name,
                "--sample",
                "256",
            ]
            if command == "cuda-resident-dequant-smoke":
                args.extend(
                    [
                        "--gpu-budget-bytes",
                        "1024",
                        "--staging-bytes",
                        "64",
                        "--tensor-limit",
                        "3",
                    ]
                )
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
            expect(payload["tensor_name"] == tensor_name, "unexpected tensor name")
            expect(payload["type"] == tensor_type, "unexpected tensor type")
            expect(payload["sample_count"] == 256, "unexpected sample count")
            expect(payload["mismatch_count"] == 0, "expected GPU/CPU parity")
            expect(payload["max_abs_error"] == 0, "expected exact fixture parity")
            expect(payload["passed"] is True, "expected dequant smoke pass")
            expect(payload["inference_ready"] is False, "dequant smoke must not claim inference")
            if command == "cuda-resident-dequant-smoke":
                expect(payload["source"] == "cuda_resident", "unexpected resident source")
                expect(payload["resident_buffer_bytes"] > 0, "missing resident buffer")
                expect(payload["output_bytes"] == 1024, "unexpected resident output bytes")

    default_completed = subprocess.run(
        [
            str(binary),
            "cuda-dequant-smoke",
            str(fixture),
            "--sample",
            "4",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    default_payload = json.loads(default_completed.stdout)
    expect(default_payload["tensor_name"] == "blk.0.q4_k.weight", "unexpected default tensor")
    expect(default_payload["type"] == "Q4_K", "unexpected default tensor type")
    expect(default_payload["passed"] is True, "expected default dequant smoke pass")

    default_resident = subprocess.run(
        [
            str(binary),
            "cuda-resident-dequant-smoke",
            str(fixture),
            "--sample",
            "4",
            "--gpu-budget-bytes",
            "1024",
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
    default_resident_payload = json.loads(default_resident.stdout)
    expect(
        default_resident_payload["tensor_name"] == "blk.0.q4_k.weight",
        "unexpected default resident tensor",
    )
    expect(default_resident_payload["type"] == "Q4_K", "unexpected default resident tensor type")
    expect(default_resident_payload["source"] == "cuda_resident", "unexpected resident source")
    expect(default_resident_payload["passed"] is True, "expected default resident dequant pass")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"cuda dequant smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
