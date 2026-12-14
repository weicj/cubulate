#!/usr/bin/env python3

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import run_cpu_int8_preview_autocache_targeted_build_smoke


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> int:
    if len(sys.argv) < 6:
        print(
            "usage: cubulate_cpu_int8_preview_campaign_smoke.py <campaign.py> <matrix.py> <cubulate> <fixture.gguf> <bench.py> [extra args...]",
            file=sys.stderr,
        )
        return 2

    campaign_script = Path(sys.argv[1])
    matrix_script = Path(sys.argv[2])
    binary = Path(sys.argv[3])
    fixture = Path(sys.argv[4])
    bench_script = Path(sys.argv[5])
    extra_args = sys.argv[6:]

    full_cache_path = fixture.with_suffix(".campaign.full.nxi8")
    targeted_cache_path = fixture.with_suffix(".campaign.targeted.nxi8")
    prompt_path = fixture.with_suffix(".campaign.prompt.txt")
    fake_llama_summary = fixture.with_suffix(".llamacpp.summary.json")
    campaign_path = fixture.with_suffix(".campaign.json")
    out_dir = fixture.parent / f"{fixture.stem}.campaign_out"
    out_json = out_dir / "campaign.json"
    out_md = out_dir / "campaign.md"

    for path in (
        full_cache_path,
        targeted_cache_path,
        prompt_path,
        fake_llama_summary,
        campaign_path,
        fixture,
    ):
        path.unlink(missing_ok=True)
    shutil.rmtree(out_dir, ignore_errors=True)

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

    fake_llama_summary.write_text(
        json.dumps(
            {
                "case_name": "llama_cpp_slow",
                "summary": {
                    "prompt_tps": {"median": 1.0},
                    "decode_tps": {"median": 1.0},
                    "wall_s": {"median": 120.0},
                },
                "log_scan": {"patterns": {}},
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    campaign = {
        "name": "fixture_preview_campaign",
        "notes": "Smoke campaign over full and targeted preview caches",
        "matrix": {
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
        },
        "llamacpp_comparison": {
            "case_name": "full_model_cache",
            "summaries": [
                {
                    "name": "llama_cpp_slow",
                    "path": str(fake_llama_summary),
                }
            ],
        },
        "expectations": {
            "required_case_names": ["full_model_cache", "targeted_preview_cache"],
            "require_quality_gate_all_cases": True,
            "require_cache_backed_all_cases": True,
            "case_thresholds": {
                "full_model_cache": {
                    "min_prefill_tokens_per_second": 0.0,
                    "min_decode_tokens_per_second": 0.0,
                    "min_generated_tokens_per_second": 0.0,
                    "max_wall_elapsed_ms": 60000.0,
                },
                "targeted_preview_cache": {
                    "require_quality_gate": True,
                    "require_cache_backed": True,
                },
            },
            "llamacpp_comparisons": [
                {
                    "summary_name": "llama_cpp_slow",
                    "case_name": "full_model_cache",
                    "min_prefill_delta_pct": 0.0,
                    "min_decode_delta_pct": 0.0,
                    "min_wall_delta_pct": 0.0,
                }
            ],
        },
    }
    campaign_path.write_text(json.dumps(campaign, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    completed = subprocess.run(
        [
            "python3",
            str(campaign_script),
            str(binary),
            str(fixture),
            str(campaign_path),
            "--matrix-script",
            str(matrix_script),
            "--out-dir",
            str(out_dir),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(completed.stdout == "", completed.stdout)
    expect(completed.stderr == "", completed.stderr)

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    expect(payload["operation"] == "cpu_int8_preview_campaign", "unexpected campaign operation")
    expect(payload["campaign_name"] == "fixture_preview_campaign", "unexpected campaign name")
    matrix = payload.get("matrix")
    expect(isinstance(matrix, dict), "expected embedded matrix result")
    expect(matrix["operation"] == "cpu_int8_preview_scoreboard_matrix", "unexpected matrix operation")
    expect(matrix["case_count"] == 2, "unexpected case count")
    matrix_cases = matrix.get("cases")
    expect(isinstance(matrix_cases, list) and len(matrix_cases) == 2, "expected embedded cases")
    expect(
        matrix_cases[0]["prompt_file"] == str(prompt_path),
        "expected campaign prompt-file passthrough",
    )
    expect(
        matrix_cases[0]["shared_run_args"][:2] == ["--add-bos", "--add-eos"],
        "expected campaign shared run args passthrough",
    )

    comparisons = payload.get("llamacpp_comparisons", {})
    expect(comparisons["row_count"] == 1, "expected one llama.cpp comparison row")
    comparison_rows = comparisons.get("rows")
    expect(isinstance(comparison_rows, list) and len(comparison_rows) == 1, "bad comparison rows")
    comparison_row = comparison_rows[0]
    expect(comparison_row["summary_name"] == "llama_cpp_slow", "unexpected comparison name")
    expect(comparison_row["case_name"] == "full_model_cache", "unexpected comparison case")

    gate = payload.get("gate")
    expect(isinstance(gate, dict), "expected gate summary")
    expect(gate["check_count"] >= 8, "expected multiple gate checks")
    expect(gate["failed_check_count"] == 0, "expected passing gate")
    expect(gate["passed_all_checks"] is True, "expected passing campaign gate")

    expect((out_dir / "campaign.input.json").exists(), "missing campaign input copy")
    expect((out_dir / "matrix_scenarios.json").exists(), "missing matrix scenarios")
    expect((out_dir / "matrix.json").exists(), "missing matrix json")
    expect((out_dir / "matrix.md").exists(), "missing matrix markdown")

    markdown = out_md.read_text(encoding="utf-8")
    expect("# Cubulate CPU INT8 Preview Campaign" in markdown, "missing markdown title")
    expect("## Cubulate Matrix" in markdown, "missing matrix section")
    expect("## llama.cpp Comparison" in markdown, "missing comparison section")
    expect("llama_cpp_slow" in markdown, "missing comparison row")

    for path in (
        full_cache_path,
        targeted_cache_path,
        prompt_path,
        fake_llama_summary,
        campaign_path,
        fixture,
    ):
        path.unlink(missing_ok=True)
    shutil.rmtree(out_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"cubulate cpu int8 preview campaign smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
