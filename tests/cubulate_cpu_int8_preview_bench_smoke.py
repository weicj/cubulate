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


def numeric(payload: dict[str, object], field: str) -> float:
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return float(value)
    raise AssertionError(f"expected numeric field {field}")


def main() -> int:
    if len(sys.argv) < 4:
        print(
            "usage: cubulate_cpu_int8_preview_bench_smoke.py <bench.py> <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    bench_script = Path(sys.argv[1])
    binary = Path(sys.argv[2])
    fixture = Path(sys.argv[3])
    extra_args = sys.argv[4:]
    cache_path = fixture.with_suffix(".nxi8")
    scoreboard_path = fixture.with_suffix(".bench_scoreboard.json")
    cache_path.unlink(missing_ok=True)
    scoreboard_path.unlink(missing_ok=True)
    run_cpu_int8_preview_multilayer_smoke.write_fixture(fixture)

    build = subprocess.run(
        [
            str(binary),
            "int8-repack-cache-build",
            str(fixture),
            str(cache_path),
            *extra_args,
            "--json",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    build_payload = json.loads(build.stdout)
    expect(build_payload["cache_ready"] is True, "cache build must succeed")
    expect(build.stderr == "", build.stderr)

    completed = subprocess.run(
        [
            "python3",
            str(bench_script),
            str(binary),
            str(fixture),
            "--repeat",
            "2",
            "--scoreboard-out",
            str(scoreboard_path),
            "--",
            "--int8-repack-cache",
            str(cache_path),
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
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    payload = json.loads(completed.stdout)
    expect(payload["operation"] == "cpu_int8_preview_bench", "unexpected operation")
    expect(payload["repeat"] == 2, "unexpected repeat count")
    expect(payload["require_no_execution_gguf_read"] is True, "expected default cache-backed gate")
    expect(payload["reference_parity_enabled"] is False, "bench should default to execution-only")
    expect(payload["cache_backed_all_runs"] is True, "expected cache-backed runs")
    expect(payload["passed_all_runs"] is True, "expected successful runs")
    expect(len(payload["runs"]) == 2, "unexpected run count")
    cache_profile = payload.get("cache_profile")
    expect(isinstance(cache_profile, dict), "expected cache_profile")
    expect(cache_profile["loaded_all_runs"] is True, "expected cache attachment on all runs")
    expect(cache_profile["consistent_across_runs"] is True, "expected stable cache profile")
    expect(
        cache_profile["persisted_int8_repack_cache_selection_kind"] == "full_model",
        "unexpected bench cache selection kind",
    )
    expect(
        cache_profile["persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected"]
        is False,
        "full-model bench cache should not report preview-only selection",
    )
    scoreboard = payload.get("scoreboard")
    expect(isinstance(scoreboard, dict), "expected scoreboard block")
    expect(scoreboard["operation"] == "cpu_int8_preview_scoreboard", "bad scoreboard op")
    expect(scoreboard["quality_gate"]["passed_all_runs"] is True, "expected passing scoreboard")
    expect(
        scoreboard["cache_profile"]["persisted_int8_repack_cache_selection_kind"] == "full_model",
        "unexpected scoreboard cache selection kind",
    )
    expect(
        payload["execution_gguf_fallback_tensor_names"] == [],
        "full cache bench should not report GGUF fallback tensors",
    )
    expect(
        payload["runs"][0]["persisted_int8_repack_cache_loaded"] is True,
        "expected persisted cache attachment",
    )
    expect(
        numeric(payload["runs"][0], "persisted_int8_repack_cache_version") == 3,
        "unexpected bench run cache version",
    )
    expect(
        payload["runs"][0]["persisted_int8_repack_cache_selection_kind"] == "full_model",
        "unexpected bench run cache selection kind",
    )
    expect(
        payload["runs"][0]["execution_weights_fully_cache_backed"] is True,
        "expected cache-backed execution",
    )
    expect(
        numeric(payload["runs"][0], "execution_gguf_fallback_tensor_count") == 0,
        "full cache bench should not report execution fallback tensors",
    )
    metrics = payload["metrics"]
    for key in (
        "wall_elapsed_ms",
        "prefill_elapsed_ms",
        "decode_elapsed_ms_total",
        "execution_elapsed_ms_total",
        "prefill_tokens_per_second",
        "decode_tokens_per_second",
        "generated_tokens_per_second",
        "execution_cache_coverage_ratio",
    ):
        metric = metrics.get(key)
        expect(isinstance(metric, dict), f"expected metric object for {key}")
        expect(numeric(metric, "avg") >= 0.0, f"expected non-negative avg for {key}")
        expect(numeric(metric, "min") >= 0.0, f"expected non-negative min for {key}")
        expect(numeric(metric, "max") >= 0.0, f"expected non-negative max for {key}")

    expect(scoreboard_path.exists(), "expected scoreboard output file")
    scoreboard_file_payload = json.loads(scoreboard_path.read_text(encoding="utf-8"))
    expect(scoreboard_file_payload == scoreboard, "scoreboard output mismatch")
    expect(completed.stderr == "", completed.stderr)
    cache_path.unlink(missing_ok=True)
    scoreboard_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"cubulate cpu int8 preview bench smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
