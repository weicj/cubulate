#!/usr/bin/env python3
import json
import subprocess
import sys
from pathlib import Path


def expect(condition, message):
    if not condition:
        raise RuntimeError(message)


def run_json(command):
    result = subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return json.loads(result.stdout)


def main():
    if len(sys.argv) != 4:
        print("usage: tensor_catalog_smoke.py <fixture-writer> <cubulate> <fixture.gguf>", file=sys.stderr)
        return 2

    fixture_writer = Path(sys.argv[1])
    cubulate = Path(sys.argv[2])
    fixture = Path(sys.argv[3])
    subprocess.run([str(fixture_writer), str(fixture)], check=True)

    summary = run_json([str(cubulate), "tensor-catalog", str(fixture), "--json"])
    expect(summary["engine"] == "Cubulate", "unexpected engine")
    expect(summary["catalog_ready"] is True, "expected catalog_ready=true")
    expect(summary["tensor_count"] == 2, "unexpected tensor_count")
    expect(summary["named_tensor_count"] == 2, "unexpected named_tensor_count")
    expect(summary["duplicate_name_count"] == 0, "unexpected duplicate_name_count")
    expect(summary["layer_count"] == 1, "unexpected layer_count")
    expect(summary["unlayered_tensor_count"] == 0, "unexpected unlayered_tensor_count")
    expect(summary["physical_bytes_total"] == 8192, "unexpected physical_bytes_total")
    expect(summary["logical_bytes_total"] == 8192, "unexpected logical_bytes_total")
    expect(summary["planned_bytes_total"] == 8192, "unexpected planned_bytes_total")
    expect(summary["cuda_resident_tensor_count"] == 0, "unexpected cuda resident count")
    expect(len(summary["layers"]) == 1, "unexpected layer summary count")
    expect(summary["layers"][0]["layer_index"] == 0, "unexpected layer index")
    expect(summary["layers"][0]["tensor_count"] == 2, "unexpected layer tensor count")
    expect(summary["selected_tensor_count"] == 2, "unexpected selected tensor count")

    by_name = run_json([
        str(cubulate),
        "tensor-catalog",
        str(fixture),
        "--tensor-name",
        "blk.0.attn_k.weight",
        "--json",
    ])
    expect(by_name["selected_tensor_count"] == 1, "expected one selected tensor")
    tensor = by_name["tensors"][0]
    expect(tensor["index"] == 1, "unexpected tensor index")
    expect(tensor["name"] == "blk.0.attn_k.weight", "unexpected tensor name")
    expect(tensor["layer_index"] == 0, "unexpected tensor layer index")
    expect(tensor["role"] == "attn_k.weight", "unexpected tensor role")
    expect(tensor["type"] == "F32", "unexpected tensor type")
    expect(tensor["physical_size"] == 4096, "unexpected tensor physical size")

    layer = run_json([str(cubulate), "tensor-catalog", str(fixture), "--layer", "0", "--json"])
    expect(layer["selected_tensor_count"] == 2, "expected both layer tensors")
    expect([item["name"] for item in layer["tensors"]] == [
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
    ], "unexpected layer tensor order")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"tensor-catalog smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
