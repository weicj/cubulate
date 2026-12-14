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


def write_tensor_info(handle, name: str, ggml_type: int, dims: list[int], data_offset: int) -> None:
    write_string(handle, name)
    handle.write(struct.pack("<I", len(dims)))
    for dim in dims:
        handle.write(struct.pack("<Q", dim))
    handle.write(struct.pack("<I", ggml_type))
    handle.write(struct.pack("<Q", data_offset))


def write_fixture(path: Path) -> None:
    embedding = q5_k_sample_block() * 2
    output = q6_k_sample_block() * 2
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, 2, 1))

        write_string(handle, "general.alignment")
        handle.write(struct.pack("<I", 4))  # uint32
        handle.write(struct.pack("<I", 64))

        dims = [64, 8]
        write_tensor_info(handle, "token_embd.weight", 13, dims, 0)
        write_tensor_info(handle, "output.weight", 14, dims, len(embedding))

        write_padding(handle, 64)
        handle.write(embedding)
        handle.write(output)


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: cuda_embedding_logits_smoke.py <cubulate> <fixture.gguf>", file=sys.stderr)
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    write_fixture(fixture)

    completed = subprocess.run(
        [
            str(binary),
            "cuda-embedding-logits-smoke",
            str(fixture),
            "--token-id",
            "3",
            "--logits-limit",
            "5",
            "--gpu-budget-bytes",
            "2048",
            "--staging-bytes",
            "64",
            "--tensor-limit",
            "2",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    payload = json.loads(completed.stdout)
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == "cuda_resident", "unexpected source")
    expect(payload["operation"] == "embedding_logits_smoke", "unexpected operation")
    expect(payload["runtime_logits_ready"] is True, "runtime logits API should be ready")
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
    expect(payload["hidden_output_count"] == 64, "unexpected hidden output count")
    expect(payload["hidden_output_bytes"] == 256, "unexpected hidden output bytes")
    expect(payload["logits_output_count"] == 5, "unexpected logits output count")
    expect(payload["logits_output_bytes"] == 20, "unexpected logits output bytes")
    expect(payload["mismatch_count"] == 0, "expected GPU/CPU parity")
    expect(payload["max_abs_error"] == 0, "expected exact fixture parity")
    expect(payload["passed"] is True, "expected embedding logits pass")
    expect(payload["inference_ready"] is False, "smoke must not claim inference")

    clamp_completed = subprocess.run(
        [
            str(binary),
            "cuda-embedding-logits-smoke",
            str(fixture),
            "--token-id",
            "7",
            "--logits-limit",
            "999",
            "--gpu-budget-bytes",
            "2048",
            "--staging-bytes",
            "64",
            "--tensor-limit",
            "2",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    clamp_payload = json.loads(clamp_completed.stdout)
    expect(clamp_payload["runtime_logits_ready"] is True, "runtime logits API should be ready")
    expect(clamp_payload["token_id"] == 7, "unexpected clamp token id")
    expect(clamp_payload["logits_rows"] == 8, "unexpected clamp logits rows")
    expect(clamp_payload["logits_output_count"] == 8, "logits should clamp to row count")
    expect(clamp_payload["mismatch_count"] == 0, "expected clamped GPU/CPU parity")
    expect(clamp_payload["passed"] is True, "expected clamped pass")

    invalid = subprocess.run(
        [
            str(binary),
            "cuda-embedding-logits-smoke",
            str(fixture),
            "--token-id",
            "8",
            "--logits-limit",
            "5",
            "--gpu-budget-bytes",
            "2048",
            "--staging-bytes",
            "64",
            "--tensor-limit",
            "2",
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
        print(f"cuda embedding logits smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
