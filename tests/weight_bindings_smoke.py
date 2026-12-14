#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def numeric(payload: dict[str, object], field: str) -> float:
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return float(value)
    raise RuntimeError(f"expected numeric {field}, got {type(value).__name__}")


def run_json(command: list[str]) -> dict[str, object]:
    result = subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    payload = json.loads(result.stdout)
    expect(isinstance(payload, dict), "JSON root must be an object")
    return payload


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: weight_bindings_smoke.py <nexallm-binary> <model.gguf> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = sys.argv[2]
    extra_args = sys.argv[3:]

    summary = run_json([binary, "cuda-bind-weights", model, *extra_args])
    expect(summary["engine"] == "Cubulate", "unexpected engine")
    expect(summary["cuda_built"] is True, "expected CUDA build flag")
    expect(summary["weight_bindings_ready"] is True, "expected bindings to be ready")
    expect(Path(str(summary["file"])).resolve() == Path(model).resolve(), "unexpected model path")
    expect(int(numeric(summary, "tensor_count")) == 2, "unexpected tensor count")
    expect(int(numeric(summary, "cuda_resident_tensor_count")) == 2, "unexpected resident count")
    expect(int(numeric(summary, "bound_weight_count")) == 2, "unexpected bound count")
    expect(int(numeric(summary, "missing_weight_count")) == 0, "unexpected missing count")
    expect(int(numeric(summary, "bound_bytes_total")) == 8192, "unexpected bound bytes")
    expect(int(numeric(summary, "uploaded_bytes_total")) == 8192, "unexpected uploaded bytes")
    expect(summary["inference_ready"] is False, "inference_ready must remain false")
    bindings = summary.get("bindings")
    expect(isinstance(bindings, list), "bindings must be a list")
    expect(len(bindings) == 2, "expected two selected bindings")
    for index, binding in enumerate(bindings):
        expect(isinstance(binding, dict), f"binding {index} must be an object")
        expect(binding["bound"] is True, f"binding {index} should be bound")
        expect(binding["cuda_resident"] is True, f"binding {index} should be CUDA resident")
        expect(int(numeric(binding, "buffer_bytes")) == 4096, f"binding {index} buffer bytes")
        expect(int(numeric(binding, "uploaded_bytes")) == 4096, f"binding {index} uploaded bytes")
        expect(int(numeric(binding, "device_index")) >= 0, f"binding {index} device index")

    by_name = run_json([
        binary,
        "cuda-bind-weights",
        model,
        *extra_args,
        "--tensor-name",
        "blk.0.attn_k.weight",
    ])
    expect(int(numeric(by_name, "selected_binding_count")) == 1, "expected one named binding")
    selected = by_name["bindings"][0]
    expect(selected["catalog_index"] == 1, "unexpected catalog index")
    expect(selected["name"] == "blk.0.attn_k.weight", "unexpected binding name")
    expect(selected["role"] == "attn_k.weight", "unexpected binding role")
    expect(selected["loaded_tensor_index"] == 1, "unexpected loaded tensor index")

    by_layer = run_json([binary, "cuda-bind-weights", model, *extra_args, "--layer", "0"])
    expect(int(numeric(by_layer, "selected_binding_count")) == 2, "expected layer bindings")
    expect(
        [item["name"] for item in by_layer["bindings"]]
        == ["blk.0.attn_q.weight", "blk.0.attn_k.weight"],
        "unexpected layer binding order",
    )

    print("weight-bindings smoke: bound_weight_count=2 bound_bytes_total=8192")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"weight-bindings smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
