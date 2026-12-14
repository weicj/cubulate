#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import run_cpu_int8_preview_qwen35_mixed_multilayer_smoke


EXPECTED_TENSOR_NAMES = [
    "token_embd.weight",
    "blk.0.attn_qkv.weight",
    "blk.0.attn_gate.weight",
    "blk.0.ssm_alpha.weight",
    "blk.0.ssm_beta.weight",
    "blk.0.ssm_out.weight",
    "blk.0.ffn_gate.weight",
    "blk.0.ffn_up.weight",
    "blk.0.ffn_down.weight",
    "blk.1.attn_qkv.weight",
    "blk.1.attn_gate.weight",
    "blk.1.ssm_alpha.weight",
    "blk.1.ssm_beta.weight",
    "blk.1.ssm_out.weight",
    "blk.1.ffn_gate.weight",
    "blk.1.ffn_up.weight",
    "blk.1.ffn_down.weight",
    "blk.2.attn_qkv.weight",
    "blk.2.attn_gate.weight",
    "blk.2.ssm_alpha.weight",
    "blk.2.ssm_beta.weight",
    "blk.2.ssm_out.weight",
    "blk.2.ffn_gate.weight",
    "blk.2.ffn_up.weight",
    "blk.2.ffn_down.weight",
    "blk.3.attn_q.weight",
    "blk.3.attn_k.weight",
    "blk.3.attn_v.weight",
    "blk.3.attn_output.weight",
    "blk.3.ffn_gate.weight",
    "blk.3.ffn_up.weight",
    "blk.3.ffn_down.weight",
    "output.weight",
]


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def numeric(payload: dict[str, object], field: str) -> int:
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return int(value)
    raise AssertionError(f"expected numeric field {field}")


def run_json(command: list[str]) -> dict[str, object]:
    completed = subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(completed.stderr == "", completed.stderr)
    payload = json.loads(completed.stdout)
    expect(isinstance(payload, dict), "JSON root must be an object")
    return payload


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: int8_repack_cache_build_cuda_session_tensors_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    cache_path = fixture.with_suffix(".nxi8")
    cache_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    run_cpu_int8_preview_qwen35_mixed_multilayer_smoke.write_fixture(fixture)

    build = run_json(
        [
            str(binary),
            "int8-repack-cache-build",
            str(fixture),
            str(cache_path),
            *extra_args,
            "--cuda-session-tensors",
            "--layer-start",
            "0",
            "--layer-count",
            "4",
            "--json",
        ]
    )
    expect(build["cache_ready"] is True, "targeted CUDA cache build must succeed")
    expect(
        build["cache_selection_kind"] == "cuda_session_layer_range",
        "bad cache selection kind",
    )
    expect(
        build["cache_cuda_session_tensors_selected"] is True,
        "expected CUDA-targeted cache metadata",
    )
    expect(
        build["cuda_session_tensors_selected"] is True,
        "expected CUDA-targeted tensor selection",
    )
    expect(numeric(build, "cache_selection_layer_start") == 0, "bad cache layer start")
    expect(numeric(build, "cache_selection_layer_count") == 4, "bad cache layer count")
    expect(
        numeric(build, "cache_selection_layer_end_exclusive") == 4,
        "bad cache layer end",
    )
    expect(numeric(build, "selection_layer_start") == 0, "unexpected selection layer start")
    expect(numeric(build, "selection_layer_count") == 4, "unexpected selection layer count")
    expect(
        numeric(build, "selection_layer_end_exclusive") == 4,
        "unexpected selection layer end",
    )
    expect(
        numeric(build, "selected_tensor_count") == len(EXPECTED_TENSOR_NAMES),
        "unexpected selected tensor count",
    )
    expect(
        numeric(build, "written_tensor_count") == len(EXPECTED_TENSOR_NAMES),
        "unexpected written tensor count",
    )
    expect(
        [tensor["name"] for tensor in build["tensors"]] == EXPECTED_TENSOR_NAMES,
        "unexpected CUDA-targeted tensor names",
    )
    built_names = {tensor["name"] for tensor in build["tensors"]}
    expect("token_embd.weight" in built_names, "embedding tensor must be cached")
    expect("output.weight" in built_names, "output tensor must be cached")
    expect(
        "blk.3.attn_output.weight" in built_names,
        "attention output tensor must be cached",
    )

    inspect = run_json(
        [
            str(binary),
            "int8-repack-cache-inspect",
            str(cache_path),
            *extra_args,
            "--json",
        ]
    )
    expect(inspect["cache_ready"] is True, "inspect must succeed")
    expect(
        inspect["cache_selection_kind"] == "cuda_session_layer_range",
        "inspect should preserve targeted selection kind",
    )
    expect(
        inspect["cache_cuda_session_tensors_selected"] is True,
        "inspect should preserve CUDA-targeted selection",
    )
    expect(numeric(inspect, "cache_selection_layer_start") == 0, "inspect bad layer start")
    expect(numeric(inspect, "cache_selection_layer_count") == 4, "inspect bad layer count")
    expect(
        numeric(inspect, "cache_selection_layer_end_exclusive") == 4,
        "inspect bad layer end",
    )
    expect(
        numeric(inspect, "selected_tensor_count") == len(EXPECTED_TENSOR_NAMES),
        "inspect bad selected tensor count",
    )
    expect(
        [tensor["name"] for tensor in inspect["tensors"]] == EXPECTED_TENSOR_NAMES,
        "inspect should preserve CUDA-targeted tensor names",
    )

    cache_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(
            f"int8 repack cache build cuda session tensors smoke failed: {error}",
            file=sys.stderr,
        )
        raise SystemExit(1)
