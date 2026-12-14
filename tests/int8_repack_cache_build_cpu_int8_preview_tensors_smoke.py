#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import run_cpu_int8_preview_multilayer_smoke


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
    payload = json.loads(completed.stdout)
    expect(isinstance(payload, dict), "JSON root must be an object")
    expect(completed.stderr == "", completed.stderr)
    return payload


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: int8_repack_cache_build_cpu_int8_preview_tensors_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    cache_path = fixture.with_suffix(".nxi8")
    cache_path.unlink(missing_ok=True)
    run_cpu_int8_preview_multilayer_smoke.write_fixture(fixture)

    build = run_json(
        [
            str(binary),
            "int8-repack-cache-build",
            str(fixture),
            str(cache_path),
            *extra_args,
            "--cpu-int8-preview-tensors",
            "--layer-start",
            "1",
            "--layer-count",
            "1",
            "--json",
        ]
    )
    expect(build["cache_ready"] is True, "targeted cache build must succeed")
    expect(build["cache_selection_kind"] == "cpu_int8_preview_layer_range", "bad cache selection kind")
    expect(
        build["cache_cpu_int8_preview_tensors_selected"] is True,
        "expected targeted cache metadata",
    )
    expect(numeric(build, "cache_selection_layer_start") == 1, "bad cache layer start")
    expect(numeric(build, "cache_selection_layer_count") == 1, "bad cache layer count")
    expect(
        numeric(build, "cache_selection_layer_end_exclusive") == 2,
        "bad cache layer end",
    )
    expect(
        build["cpu_int8_preview_tensors_selected"] is True,
        "expected targeted preview tensor selection",
    )
    expect(numeric(build, "selection_layer_start") == 1, "unexpected selection layer start")
    expect(numeric(build, "selection_layer_count") == 1, "unexpected selection layer count")
    expect(
        numeric(build, "selection_layer_end_exclusive") == 2,
        "unexpected selection layer end",
    )
    expect(numeric(build, "selected_tensor_count") == 9, "unexpected selected tensor count")
    expect(numeric(build, "written_tensor_count") == 9, "unexpected written tensor count")
    expect(
        [tensor["name"] for tensor in build["tensors"]]
        == [
            "token_embd.weight",
            "blk.1.attn_q.weight",
            "blk.1.attn_k.weight",
            "blk.1.attn_v.weight",
            "blk.1.attn_output.weight",
            "blk.1.ffn_gate.weight",
            "blk.1.ffn_up.weight",
            "blk.1.ffn_down.weight",
            "output.weight",
        ],
        "unexpected targeted tensor names",
    )

    preview = run_json(
        [
            str(binary),
            "run",
            str(fixture),
            *extra_args,
            "--runtime-session",
            "cpu-int8-preview",
            "--int8-repack-cache",
            str(cache_path),
            "--require-no-execution-gguf-read",
            "--no-reference-parity",
            "--prompt",
            "hello",
            "--add-bos",
            "--add-eos",
            "--layer-start",
            "1",
            "--layer-count",
            "1",
            "--context-length",
            "4",
            "--prompt-token-index",
            "1",
            "--max-new-tokens",
            "2",
            "--json",
        ]
    )
    expect(preview["runtime_session_backend"] == "cpu-int8-preview", "unexpected backend")
    expect(preview["decode_ready"] is True, "expected preview completion")
    expect(preview["passed"] is True, "expected pass")
    expect(preview["persisted_int8_repack_cache_loaded"] is True, "expected attached cache")
    expect(numeric(preview, "persisted_int8_repack_cache_version") == 3, "unexpected cache version")
    expect(
        preview["persisted_int8_repack_cache_selection_kind"] == "cpu_int8_preview_layer_range",
        "unexpected attached cache selection kind",
    )
    expect(
        preview["persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected"] is True,
        "attached cache should report preview layer-range selection",
    )
    expect(
        numeric(preview, "persisted_int8_repack_cache_selection_layer_start") == 1,
        "unexpected attached cache layer start",
    )
    expect(
        numeric(preview, "persisted_int8_repack_cache_selection_layer_count") == 1,
        "unexpected attached cache layer count",
    )
    expect(
        numeric(preview, "persisted_int8_repack_cache_selection_layer_end_exclusive") == 2,
        "unexpected attached cache layer end",
    )
    expect(preview["execution_weights_fully_cache_backed"] is True, "expected full cache coverage")
    expect(numeric(preview, "execution_weight_tensor_count") == 9, "unexpected execution tensor count")
    expect(
        numeric(preview, "execution_cache_backed_tensor_count") == 9,
        "unexpected cache-backed tensor count",
    )
    expect(
        numeric(preview, "execution_gguf_fallback_tensor_count") == 0,
        "unexpected fallback tensor count",
    )
    expect(
        numeric(preview, "persisted_int8_repack_cache_hit_count") == 9,
        "unexpected cache hit count",
    )
    expect(
        numeric(preview, "encoded_execution_int8_weight_tensor_read_count") == 0,
        "targeted cache should avoid GGUF execution reads",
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
        inspect["cache_selection_kind"] == "cpu_int8_preview_layer_range",
        "inspect should preserve targeted selection kind",
    )
    expect(
        inspect["cache_cpu_int8_preview_tensors_selected"] is True,
        "inspect should preserve preview selection",
    )
    expect(numeric(inspect, "cache_selection_layer_start") == 1, "inspect bad layer start")
    expect(numeric(inspect, "cache_selection_layer_count") == 1, "inspect bad layer count")
    expect(
        numeric(inspect, "cache_selection_layer_end_exclusive") == 2,
        "inspect bad layer end",
    )

    cache_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(
            f"int8 repack cache build cpu int8 preview tensors smoke failed: {error}",
            file=sys.stderr,
        )
        raise SystemExit(1)
