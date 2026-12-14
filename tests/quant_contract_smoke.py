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
    completed = subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    parsed = json.loads(completed.stdout)
    expect(isinstance(parsed, dict), "JSON root must be an object")
    return parsed


def run_json_allow_failure(command: list[str]) -> tuple[int, dict[str, object]]:
    completed = subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    parsed = json.loads(completed.stdout)
    expect(isinstance(parsed, dict), "JSON root must be an object")
    return completed.returncode, parsed


def main() -> int:
    if len(sys.argv) != 4:
        print(
            "usage: quant_contract_smoke.py <fixture-writer> <cubulate> <fixture.gguf>",
            file=sys.stderr,
        )
        return 2

    fixture_writer = Path(sys.argv[1])
    cubulate = Path(sys.argv[2])
    fixture = Path(sys.argv[3])
    subprocess.run([str(fixture_writer), str(fixture)], check=True)

    payload = run_json([
        str(cubulate),
        "quant-contract",
        str(fixture),
        "--json",
        "--dequant-sample",
        "4",
    ])
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["quant_contract_ready"] is True, "expected quant contract ready")
    expect(payload["inference_ready"] is False, "quant contract should not advertise inference readiness")
    expect(int(numeric(payload, "tensor_count")) == 2, "unexpected tensor count")
    expect(int(numeric(payload, "selected_tensor_count")) == 2, "unexpected selected count")
    expect(int(numeric(payload, "known_type_count")) == 2, "unexpected known type count")
    expect(int(numeric(payload, "contract_ok_count")) == 2, "unexpected contract ok count")
    expect(int(numeric(payload, "dequant_supported_count")) == 2, "unexpected dequant count")
    expect(int(numeric(payload, "quantized_count")) == 0, "unexpected quantized count")
    expect(int(numeric(payload, "required_encoded_bytes_total")) == 8192, "unexpected bytes")
    expect(int(numeric(payload, "layout_known_bytes_total")) == 8192, "unexpected known layout bytes")
    expect(int(numeric(payload, "dequant_ready_bytes_total")) == 8192, "unexpected dequant-ready bytes")

    tensors = payload["tensors"]
    expect(isinstance(tensors, list) and len(tensors) == 2, "unexpected tensor list")
    first = tensors[0]
    expect(first["type"] == "F32", "unexpected fixture tensor type")
    expect(first["contract_ok"] is True, "expected F32 contract to pass")
    expect(first["supported_operation"] is True, "expected F32 dequant support")
    expect(first["layout"]["block_size"] == 1, "unexpected F32 block size")
    expect(first["layout"]["type_size"] == 4, "unexpected F32 type size")
    expect(first["dequant_sample_ready"] is True, "expected F32 sample")
    expect(first["dequant_sample_count"] == 4, "unexpected sample count")

    by_name = run_json([
        str(cubulate),
        "quant-contract",
        str(fixture),
        "--tensor-name",
        "blk.0.attn_k.weight",
        "--json",
    ])
    expect(int(numeric(by_name, "selected_tensor_count")) == 1, "expected named tensor")
    expect(by_name["tensors"][0]["name"] == "blk.0.attn_k.weight", "unexpected named tensor")

    code, missing = run_json_allow_failure([
        str(cubulate),
        "quant-contract",
        str(fixture),
        "--tensor-name",
        "missing.weight",
        "--json",
    ])
    expect(code != 0, "missing tensor lookup should fail")
    expect(missing["quant_contract_ready"] is False, "missing tensor should not be ready")
    expect(missing["tensor_name_found"] is False, "missing tensor should report not found")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"quant-contract smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
