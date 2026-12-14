#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import run_cpu_int8_preview_qwen35_full_attention_smoke


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def numeric(payload: dict[str, object], field: str) -> int:
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return int(value)
    raise AssertionError(f"expected numeric field {field}")


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: qwen35_cuda_kv_alloc_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]

    fixture.unlink(missing_ok=True)
    run_cpu_int8_preview_qwen35_full_attention_smoke.write_fixture(fixture)

    completed = subprocess.run(
        [
            str(binary),
            "cuda-kv-alloc",
            str(fixture),
            "--context-length",
            "4",
            "--bytes-per-element",
            "4",
            *extra_args,
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(completed.stderr == "", completed.stderr)
    payload = json.loads(completed.stdout)

    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["allocated"] is True, "expected allocated=true")
    expect(Path(payload["file"]).resolve() == fixture.resolve(), "unexpected fixture path")
    expect(payload["architecture"] == "qwen35", "unexpected architecture")
    expect(numeric(payload, "layer_count") == 4, "unexpected layer count")
    expect(numeric(payload, "context_length") == 4, "unexpected context length")
    expect(numeric(payload, "bytes_per_element") == 4, "unexpected bytes per element")
    expect(numeric(payload, "kv_head_count_total") == 2, "unexpected total KV heads")
    expect(numeric(payload, "key_bytes_total") == 512, "unexpected total key bytes")
    expect(numeric(payload, "value_bytes_total") == 512, "unexpected total value bytes")
    expect(numeric(payload, "kv_bytes_total") == 1024, "unexpected total KV bytes")
    expect(payload["inference_ready"] is False, "inference_ready must stay false")

    layers = payload.get("layers")
    expect(isinstance(layers, list) and len(layers) == 4, "expected four KV layers")
    for layer_index in range(3):
        layer = layers[layer_index]
        expect(layer["layer_index"] == layer_index, "unexpected hybrid layer index")
        expect(layer["kv_head_count"] == 0, "hybrid layer should expose zero KV heads")
        expect(layer["key_bytes"] == 0, "hybrid layer should expose zero key bytes")
        expect(layer["value_bytes"] == 0, "hybrid layer should expose zero value bytes")
        expect(
            layer["key_buffer_bytes"] == 0,
            "hybrid layer should not allocate a key buffer",
        )
        expect(
            layer["value_buffer_bytes"] == 0,
            "hybrid layer should not allocate a value buffer",
        )

    full_attention = layers[3]
    expect(full_attention["layer_index"] == 3, "unexpected full-attention layer index")
    expect(full_attention["kv_head_count"] == 2, "bad full-attention KV head count")
    expect(full_attention["key_bytes"] == 512, "bad full-attention key bytes")
    expect(full_attention["value_bytes"] == 512, "bad full-attention value bytes")
    expect(
        full_attention["key_buffer_bytes"] == full_attention["key_bytes"],
        "full-attention key buffer must match plan bytes",
    )
    expect(
        full_attention["value_buffer_bytes"] == full_attention["value_bytes"],
        "full-attention value buffer must match plan bytes",
    )

    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"qwen35 CUDA KV alloc smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
