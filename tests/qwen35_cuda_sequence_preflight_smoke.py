#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import run_cpu_int8_preview_qwen35_mixed_multilayer_smoke


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def numeric(payload: dict[str, object], field: str) -> int:
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return int(value)
    raise RuntimeError(f"expected numeric field {field}")


def run_json(command: list[str]) -> dict[str, object]:
    completed = subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.returncode != 0:
        if completed.stdout:
            print(completed.stdout.rstrip(), file=sys.stderr)
        if completed.stderr:
            print(completed.stderr.rstrip(), file=sys.stderr)
        raise RuntimeError(f"command failed: {completed.returncode}")
    payload = json.loads(completed.stdout)
    expect(isinstance(payload, dict), "JSON root must be an object")
    expect(completed.stderr == "", completed.stderr)
    return payload


def assert_layer(
    contract: dict[str, object],
    *,
    expected_layer_index: int,
    expected_contract_kind: str,
) -> None:
    expect(numeric(contract, "layer_index") == expected_layer_index, "bad contract layer index")
    expect(
        contract["execution_contract_kind"] == expected_contract_kind,
        "bad per-layer contract kind",
    )
    expect(contract["executable"] is True, "expected executable contract layer")
    expect(contract["reason"] == "", "expected empty contract reason")
    expect(contract["binding_ready"] is True, "expected ready bindings")
    expect(contract["hidden_size_ready"] is True, "expected hidden size readiness")
    expect(numeric(contract, "hidden_size") == 64, "bad hidden size")
    expect(contract["has_norm"] is True, "expected norm")
    expect(contract["norm_shape_ready"] is True, "expected norm readiness")
    expect(contract["has_attention"] is True, "expected attention")
    expect(contract["attention_shape_ready"] is True, "expected attention readiness")
    expect(contract["has_shortconv"] is False, "hybrid and standard blocks should not expose shortconv")
    expect(contract["has_ffn"] is True, "expected FFN")
    expect(contract["ffn_shape_ready"] is True, "expected FFN readiness")
    expect(numeric(contract, "ffn_intermediate_size") == 8, "bad FFN intermediate size")


def assert_payload(
    payload: dict[str, object],
    model: Path,
    *,
    layer_start: int,
    requested_layer_count: str,
    resolved_layer_count: int,
    expected_layer_kinds: list[str],
) -> None:
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == "cuda_model_load", "unexpected source")
    expect(
        payload["operation"] == "session_token_layer_sequence_preflight",
        "unexpected operation",
    )
    expect(
        payload["execution_contract_kind"] == "session_decode_autoroute",
        "unexpected execution contract kind",
    )
    expect(payload["preflight_ready"] is True, "expected ready preflight")
    expect(payload["model_loaded"] is True, "expected model load")
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(payload["architecture"] == "qwen35", "unexpected architecture")
    expect(numeric(payload, "model_block_count") == 4, "unexpected model block count")
    expect(payload["model_block_count_key"] == "qwen35.block_count", "bad block count key")
    expect(payload["requested_layer_count"] == requested_layer_count, "bad requested layer count")
    expect(numeric(payload, "resolved_layer_count") == resolved_layer_count, "bad resolved layer count")
    expect(numeric(payload, "layer_start") == layer_start, "bad layer start")
    expect(numeric(payload, "layer_count") == resolved_layer_count, "bad layer count")
    expect(
        numeric(payload, "layer_end_exclusive") == layer_start + resolved_layer_count,
        "bad layer end",
    )
    expect(payload["layer_range_valid"] is True, "expected valid layer range")
    expect(numeric(payload, "executable_layer_count") == resolved_layer_count, "bad executable count")
    expect(
        numeric(payload, "executable_layer_end_exclusive") == layer_start + resolved_layer_count,
        "bad executable end",
    )
    expect(payload["executable_layer_range_ready"] is True, "expected executable range")
    expect(payload["first_unexecutable_layer_index"] is None, "unexpected blocked layer")
    expect(payload["first_unexecutable_layer_reason"] == "", "unexpected blocked reason")

    layer_contracts = payload["layer_contracts"]
    expect(layer_contracts["schema"] == "sequence_executable_range_v1", "bad contract schema")
    expect(
        layer_contracts["execution_contract_kind"] == "session_decode_autoroute",
        "bad contract kind",
    )
    expect(numeric(layer_contracts, "layer_start") == layer_start, "bad contract start")
    expect(
        numeric(layer_contracts, "scan_layer_count") == resolved_layer_count,
        "bad contract scan count",
    )
    expect(
        numeric(layer_contracts, "resolved_layer_count") == resolved_layer_count,
        "bad contract resolved count",
    )
    expect(layer_contracts["all_scanned_layers_executable"] is True, "expected executable scan")
    expect(
        numeric(layer_contracts, "layer_contract_count") == resolved_layer_count,
        "bad contract count",
    )
    layers = layer_contracts["layers"]
    expect(isinstance(layers, list), "expected contract layers list")
    expect(len(layers) == resolved_layer_count, "expected one contract layer per requested layer")
    for offset, expected_contract_kind in enumerate(expected_layer_kinds):
      assert_layer(
          layers[offset],
          expected_layer_index=layer_start + offset,
          expected_contract_kind=expected_contract_kind,
      )

    expect(numeric(payload, "resident_tensor_count") > 0, "expected resident tensors")
    expect(numeric(payload, "bound_weight_count") > 0, "expected bound weights")
    expect(numeric(payload, "uploaded_bytes_total") > 0, "expected uploaded bytes")


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: qwen35_cuda_sequence_preflight_smoke.py <cubulate> <model.gguf> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    run_cpu_int8_preview_qwen35_mixed_multilayer_smoke.write_fixture(model)

    mixed_base = [
        binary,
        "cuda-session-token-layer-sequence-preflight",
        str(model),
        *extra_args,
        "--layer-start",
        "0",
    ]
    mixed_expected_layer_kinds = [
        "session_decode_qwen35_hybrid",
        "session_decode_qwen35_hybrid",
        "session_decode_qwen35_hybrid",
        "session_decode_standard_block",
    ]

    explicit_mixed_payload = run_json([*mixed_base, "--layer-count", "4"])
    assert_payload(
        explicit_mixed_payload,
        model,
        layer_start=0,
        requested_layer_count="4",
        resolved_layer_count=4,
        expected_layer_kinds=mixed_expected_layer_kinds,
    )

    ready_mixed_payload = run_json([*mixed_base, "--layer-count", "ready"])
    assert_payload(
        ready_mixed_payload,
        model,
        layer_start=0,
        requested_layer_count="ready",
        resolved_layer_count=4,
        expected_layer_kinds=mixed_expected_layer_kinds,
    )

    tail_base = [
        binary,
        "cuda-session-token-layer-sequence-preflight",
        str(model),
        *extra_args,
        "--layer-start",
        "3",
    ]
    tail_expected_layer_kinds = ["session_decode_standard_block"]

    explicit_tail_payload = run_json([*tail_base, "--layer-count", "1"])
    assert_payload(
        explicit_tail_payload,
        model,
        layer_start=3,
        requested_layer_count="1",
        resolved_layer_count=1,
        expected_layer_kinds=tail_expected_layer_kinds,
    )

    ready_tail_payload = run_json([*tail_base, "--layer-count", "ready"])
    assert_payload(
        ready_tail_payload,
        model,
        layer_start=3,
        requested_layer_count="ready",
        resolved_layer_count=1,
        expected_layer_kinds=tail_expected_layer_kinds,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"qwen35 CUDA sequence preflight smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
