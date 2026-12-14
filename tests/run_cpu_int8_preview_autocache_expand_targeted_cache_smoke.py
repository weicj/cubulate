#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import run_cpu_int8_preview_autocache_targeted_build_smoke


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
            "usage: run_cpu_int8_preview_autocache_expand_targeted_cache_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    cache_path = fixture.with_suffix(".nxi8")
    cache_path.unlink(missing_ok=True)
    run_cpu_int8_preview_autocache_targeted_build_smoke.write_fixture(fixture)

    build = run_json(
        [
            str(binary),
            "int8-repack-cache-build",
            str(fixture),
            str(cache_path),
            *extra_args,
            "--cpu-int8-preview-tensors",
            "--layer-start",
            "0",
            "--layer-count",
            "1",
            "--json",
        ]
    )
    expect(build["cache_ready"] is True, "partial targeted cache build must succeed")
    expect(numeric(build, "written_tensor_count") == 9, "unexpected partial cache tensor count")

    run = run_json(
        [
            str(binary),
            "run",
            str(fixture),
            *extra_args,
            "--runtime-session",
            "cpu-int8-preview",
            "--int8-repack-cache",
            str(cache_path),
            "--int8-repack-cache-create-if-missing",
            "--require-no-execution-gguf-read",
            "--no-reference-parity",
            "--prompt",
            "hello",
            "--add-bos",
            "--add-eos",
            "--layer-start",
            "0",
            "--layer-count",
            "auto",
            "--context-length",
            "4",
            "--prompt-token-index",
            "1",
            "--max-new-tokens",
            "2",
            "--json",
        ]
    )
    expect(run["runtime_session_backend"] == "cpu-int8-preview", "unexpected backend")
    expect(run["decode_ready"] is True, "expected expanded run completion")
    expect(run["passed"] is True, "expected expanded run pass")
    expect(run["persisted_int8_repack_cache_loaded"] is True, "expected attached cache")
    expect(numeric(run, "persisted_int8_repack_cache_version") == 3, "unexpected cache version")
    expect(
        run["persisted_int8_repack_cache_selection_kind"] == "cpu_int8_preview_layer_range",
        "unexpected attached cache selection kind",
    )
    expect(
        run["persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected"] is True,
        "expanded cache should report preview selection metadata",
    )
    expect(
        numeric(run, "persisted_int8_repack_cache_selection_layer_start") == 0,
        "unexpected attached cache layer start",
    )
    expect(
        numeric(run, "persisted_int8_repack_cache_selection_layer_count") == 2,
        "unexpected attached cache layer count",
    )
    expect(
        numeric(run, "persisted_int8_repack_cache_selection_layer_end_exclusive") == 2,
        "unexpected attached cache layer end",
    )
    expect(run["persisted_int8_repack_cache_created"] is False, "cache should be expanded, not recreated")
    expect(run["persisted_int8_repack_cache_expanded"] is True, "expected existing cache expansion")
    expect(
        run["persisted_int8_repack_cache_target_cpu_int8_preview_tensors_selected"] is True,
        "expected targeted preview selection",
    )
    expect(
        numeric(run, "persisted_int8_repack_cache_target_selection_layer_start") == 0,
        "unexpected target layer start",
    )
    expect(
        numeric(run, "persisted_int8_repack_cache_target_selection_layer_count") == 2,
        "unexpected target layer count",
    )
    expect(
        numeric(run, "persisted_int8_repack_cache_target_selection_layer_end_exclusive") == 2,
        "unexpected target layer end",
    )
    expect(
        numeric(run, "persisted_int8_repack_cache_expanded_tensor_count") == 7,
        "expected seven newly added execution tensors",
    )
    expect(
        numeric(run, "persisted_int8_repack_cache_expanded_output_bytes") > 0,
        "expected non-empty expanded cache output",
    )
    expect(
        numeric(run, "persisted_int8_repack_cache_tensor_count") == 16,
        "expected expanded cache tensor count",
    )
    expect(
        numeric(run, "execution_weight_tensor_count") == 16,
        "unexpected execution tensor count",
    )
    expect(
        numeric(run, "execution_cache_backed_tensor_count") == 16,
        "expected fully cache-backed expanded run",
    )
    expect(
        numeric(run, "execution_gguf_fallback_tensor_count") == 0,
        "expanded run should not fall back to GGUF",
    )
    expect(
        numeric(run, "persisted_int8_repack_cache_hit_count") == 16,
        "unexpected cache hit count",
    )
    expect(
        numeric(run, "encoded_execution_int8_weight_tensor_read_count") == 0,
        "expanded run should avoid GGUF execution reads",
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
    expect(inspect["cache_ready"] is True, "cache inspect must succeed")
    expect(
        inspect["cache_selection_kind"] == "cpu_int8_preview_layer_range",
        "expanded cache should preserve preview layer-range metadata",
    )
    expect(
        inspect["cache_cpu_int8_preview_tensors_selected"] is True,
        "expanded cache should preserve preview selection metadata",
    )
    expect(
        numeric(inspect, "cache_selection_layer_start") == 0,
        "unexpected expanded cache layer start",
    )
    expect(
        numeric(inspect, "cache_selection_layer_count") == 2,
        "unexpected expanded cache layer count",
    )
    expect(
        numeric(inspect, "cache_selection_layer_end_exclusive") == 2,
        "unexpected expanded cache layer end",
    )
    expect(numeric(inspect, "tensor_count") == 16, "unexpected expanded cache tensor count")
    expect(
        "debug_extra.weight" not in [tensor["name"] for tensor in inspect["tensors"]],
        "expanded cache should not include unused extra tensor",
    )

    cache_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(
            f"run cpu int8 preview autocache expand targeted cache smoke failed: {error}",
            file=sys.stderr,
        )
        raise SystemExit(1)
