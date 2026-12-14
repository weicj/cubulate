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


def numeric(payload: dict[str, object], field: str) -> float:
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return float(value)
    raise AssertionError(f"expected numeric field {field}")


def main() -> int:
    if len(sys.argv) < 5:
        print(
            "usage: cubulate_cpu_int8_preview_scoreboard_matrix_smoke.py <matrix.py> <cubulate> <fixture.gguf> <bench.py> [extra args...]",
            file=sys.stderr,
        )
        return 2

    matrix_script = Path(sys.argv[1])
    binary = Path(sys.argv[2])
    fixture = Path(sys.argv[3])
    bench_script = Path(sys.argv[4])
    extra_args = sys.argv[5:]
    full_cache_path = fixture.with_suffix(".full.nxi8")
    targeted_cache_path = fixture.with_suffix(".targeted.nxi8")
    prompt_path = fixture.with_suffix(".prompt.txt")
    scenarios_path = fixture.with_suffix(".scoreboard_cases.json")
    matrix_json_path = fixture.with_suffix(".scoreboard_matrix.json")
    matrix_md_path = fixture.with_suffix(".scoreboard_matrix.md")

    for path in (
        full_cache_path,
        targeted_cache_path,
        prompt_path,
        scenarios_path,
        matrix_json_path,
        matrix_md_path,
    ):
        path.unlink(missing_ok=True)

    run_cpu_int8_preview_autocache_targeted_build_smoke.write_fixture(fixture)

    build = subprocess.run(
        [
            str(binary),
            "int8-repack-cache-build",
            str(fixture),
            str(full_cache_path),
            *extra_args,
            "--json",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    build_payload = json.loads(build.stdout)
    expect(build_payload["cache_ready"] is True, "full cache build must succeed")
    expect(build.stderr == "", build.stderr)
    prompt_path.write_text("hello\n", encoding="utf-8")

    scenarios = {
        "baseline_case": "full_model_cache",
        "repeat": 2,
        "prompt_file": str(prompt_path),
        "shared_run_args": [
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
        "cases": [
            {
                "name": "full_model_cache",
                "description": "Prebuilt full-model cache attachment",
                "run_args": [
                    "--int8-repack-cache",
                    str(full_cache_path),
                ],
            },
            {
                "name": "targeted_preview_cache",
                "description": "Runtime-aware targeted cache creation and reuse",
                "run_args": [
                    "--int8-repack-cache",
                    str(targeted_cache_path),
                    "--int8-repack-cache-create-if-missing",
                ],
            },
        ],
    }
    scenarios_path.write_text(json.dumps(scenarios, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    completed = subprocess.run(
        [
            "python3",
            str(matrix_script),
            str(binary),
            str(fixture),
            str(scenarios_path),
            "--bench-script",
            str(bench_script),
            "--out-json",
            str(matrix_json_path),
            "--out-md",
            str(matrix_md_path),
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(completed.stdout == "", completed.stdout)
    expect(completed.stderr == "", completed.stderr)

    payload = json.loads(matrix_json_path.read_text(encoding="utf-8"))
    expect(
        payload["operation"] == "cpu_int8_preview_scoreboard_matrix",
        "unexpected matrix operation",
    )
    expect(payload["baseline_case"] == "full_model_cache", "unexpected baseline case")
    expect(payload["case_count"] == 2, "unexpected case count")
    rows = payload.get("rows")
    expect(isinstance(rows, list) and len(rows) == 2, "expected two summary rows")
    rows_by_name = {row["case_name"]: row for row in rows}
    expect(
        rows_by_name["full_model_cache"]["cache_selection_kind"] == "full_model",
        "unexpected full-model cache kind",
    )
    expect(
        rows_by_name["targeted_preview_cache"]["cache_selection_kind"]
        == "cpu_int8_preview_layer_range",
        "unexpected targeted cache kind",
    )
    expect(
        rows_by_name["targeted_preview_cache"]["cache_tensor_count"] == 16,
        "unexpected targeted cache tensor count",
    )
    cases = payload.get("cases")
    expect(isinstance(cases, list) and len(cases) == 2, "expected two case entries")
    cases_by_name = {case["case_name"]: case for case in cases}
    expect(
        cases_by_name["full_model_cache"]["prompt_file"] == str(prompt_path),
        "expected prompt-file evidence on full-model case",
    )
    expect(
        cases_by_name["full_model_cache"]["shared_run_args"][:2] == ["--add-bos", "--add-eos"],
        "expected shared run args evidence on full-model case",
    )
    targeted_case = cases_by_name["targeted_preview_cache"]
    expect(
        targeted_case["quality_gate"]["passed_all_runs"] is True,
        "expected targeted case to pass all runs",
    )
    expect(
        targeted_case["cache_profile"]["persisted_int8_repack_cache_selection_kind"]
        == "cpu_int8_preview_layer_range",
        "unexpected targeted case cache profile kind",
    )
    expect(
        numeric(
            targeted_case["cache_profile"],
            "persisted_int8_repack_cache_selection_layer_count",
        )
        == 2,
        "unexpected targeted case layer count",
    )
    expect(
        isinstance(targeted_case["benchmark_runs"], list)
        and len(targeted_case["benchmark_runs"]) == 2,
        "expected benchmark run evidence",
    )

    markdown = matrix_md_path.read_text(encoding="utf-8")
    expect("# Cubulate CPU INT8 Preview Scoreboard Matrix" in markdown, "missing markdown title")
    expect("| case | cache kind |" in markdown, "missing markdown table")
    expect("full_model_cache" in markdown, "missing full-model markdown row")
    expect("targeted_preview_cache" in markdown, "missing targeted markdown row")

    for path in (
        full_cache_path,
        targeted_cache_path,
        prompt_path,
        scenarios_path,
        matrix_json_path,
        matrix_md_path,
        fixture,
    ):
        path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(
            f"cubulate cpu int8 preview scoreboard matrix smoke failed: {error}",
            file=sys.stderr,
        )
        raise SystemExit(1)
