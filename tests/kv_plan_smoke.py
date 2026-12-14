#!/usr/bin/env python3
import json
import struct
import subprocess
import sys
from pathlib import Path

import session_token_ffn_block_smoke


def expect(condition, message):
    if not condition:
        raise RuntimeError(message)


def f32_payload(count: int) -> bytes:
    return b"\0" * (count * 4)


def write_fixture(path: Path, alignment: int = 64) -> None:
    hidden = 1024
    layer0_kv_rows = 512
    layer1_kv_rows = 1024
    tensors: list[tuple[str, int, list[int], bytes]] = [
        ("blk.0.attn_k.weight", 0, [hidden, layer0_kv_rows], f32_payload(hidden * layer0_kv_rows)),
        ("blk.1.attn_k.weight", 0, [hidden, layer1_kv_rows], f32_payload(hidden * layer1_kv_rows)),
    ]

    metadata_count = 8
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, len(tensors), metadata_count))
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "general.architecture", 8, "llama")
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "general.alignment", 4, alignment)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "general.context_length", 4, 4096)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "llama.block_count", 4, 2)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "llama.context_length", 4, 4096)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "llama.embedding_length", 4, hidden)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "llama.attention.head_count", 4, 16)
        session_token_ffn_block_smoke.write_i32_array_metadata(
            handle, "llama.attention.head_count_kv", [8, 0]
        )

        offset = 0
        for name, ggml_type, dims, payload in tensors:
            session_token_ffn_block_smoke.write_tensor_info(handle, name, ggml_type, dims, offset)
            offset += len(payload)

        session_token_ffn_block_smoke.write_padding(handle, alignment)
        for _, _, _, payload in tensors:
            handle.write(payload)


def main():
    if len(sys.argv) != 4:
        print("usage: kv_plan_smoke.py <fixture-writer> <cubulate> <fixture.gguf>", file=sys.stderr)
        return 2

    fixture_writer = Path(sys.argv[1])
    cubulate = Path(sys.argv[2])
    fixture = Path(sys.argv[3])

    expect(fixture_writer.exists(), "fixture writer executable must exist")
    write_fixture(fixture)
    result = subprocess.run(
        [
            str(cubulate),
            "kv-plan",
            str(fixture),
            "--context-length",
            "128",
            "--bytes-per-element",
            "4",
            "--json",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    payload = json.loads(result.stdout)

    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["plan_ready"] is True, "expected plan_ready=true")
    expect(payload["architecture"] == "llama", "unexpected architecture")
    expect(payload["layer_count"] == 2, "unexpected layer_count")
    expect(payload["context_length"] == 128, "unexpected context_length")
    expect(payload["model_context_length"] == 4096, "unexpected model_context_length")
    expect(payload["embedding_length"] == 1024, "unexpected embedding_length")
    expect(payload["head_count"] == 16, "unexpected head_count")
    expect(payload["head_dim"] == 64, "unexpected head_dim")
    expect(payload["bytes_per_element"] == 4, "unexpected bytes_per_element")
    expect(payload["kv_head_count_total"] == 24, "unexpected kv_head_count_total")
    expect(payload["key_bytes_total"] == 786432, "unexpected key_bytes_total")
    expect(payload["value_bytes_total"] == 786432, "unexpected value_bytes_total")
    expect(payload["kv_bytes_total"] == 1572864, "unexpected kv_bytes_total")
    expect(payload["kv_head_count_per_layer"] == [8, 16], "unexpected kv_head_count_per_layer")
    expect(len(payload["layers"]) == 2, "unexpected layer detail count")
    expect(payload["layers"][0]["kv_head_count"] == 8, "unexpected layer 0 kv heads")
    expect(payload["layers"][0]["key_bytes"] == 262144, "unexpected layer 0 key bytes")
    expect(payload["layers"][0]["value_bytes"] == 262144, "unexpected layer 0 value bytes")
    expect(payload["layers"][0]["total_bytes"] == 524288, "unexpected layer 0 total bytes")
    expect(payload["layers"][1]["kv_head_count"] == 16, "unexpected layer 1 kv heads")
    expect(payload["layers"][1]["key_bytes"] == 524288, "unexpected layer 1 key bytes")
    expect(payload["layers"][1]["value_bytes"] == 524288, "unexpected layer 1 value bytes")
    expect(payload["layers"][1]["total_bytes"] == 1048576, "unexpected layer 1 total bytes")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"kv-plan smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
