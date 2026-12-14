#!/usr/bin/env python3

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import run_cpu_int8_preview_qwen35_full_attention_smoke
import run_cpu_int8_preview_qwen35_mixed_multilayer_smoke


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def run_preset_case(
    preset_script: Path,
    campaign_script: Path,
    matrix_script: Path,
    binary: Path,
    fixture_base: Path,
    preset_name: str,
    fixture_writer,
    expected_shared_run_args_prefix: list[str],
) -> None:
    fixture = fixture_base.with_name(f"{fixture_base.stem}.{preset_name}{fixture_base.suffix}")
    prompt_path = fixture.with_suffix(".preset.prompt.txt")
    full_cache_path = fixture.with_suffix(".preset.full.nxi8")
    targeted_cache_path = fixture.with_suffix(".preset.targeted.nxi8")
    fake_llama_summary = fixture.with_suffix(".preset.llamacpp.summary.json")
    campaign_path = fixture.with_suffix(".preset.campaign.json")
    llamacpp_plan_path = fixture.with_suffix(".preset.llamacpp.plan.json")
    out_dir = fixture.parent / f"{fixture.stem}.preset_campaign_out"
    out_json = out_dir / "campaign.json"
    out_md = out_dir / "campaign.md"

    for path in (
        prompt_path,
        full_cache_path,
        targeted_cache_path,
        fake_llama_summary,
        campaign_path,
        llamacpp_plan_path,
        fixture,
    ):
        path.unlink(missing_ok=True)
    shutil.rmtree(out_dir, ignore_errors=True)

    fixture_writer(fixture)
    prompt_path.write_text("hello\n", encoding="utf-8")

    build = subprocess.run(
        [
            str(binary),
            "int8-repack-cache-build",
            str(fixture),
            str(full_cache_path),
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

    generated = subprocess.run(
        [
            "python3",
            str(preset_script),
            str(fixture),
            str(prompt_path),
            str(campaign_path),
            "--preset",
            preset_name,
            "--full-cache",
            str(full_cache_path),
            "--targeted-cache",
            str(targeted_cache_path),
            "--llamacpp-plan-out",
            str(llamacpp_plan_path),
            "--repeat",
            "2",
            "--context-length",
            "4",
            "--max-new-tokens",
            "2",
            "--prompt-token-index",
            "1",
            "--min-prefill-tps",
            "1000000",
            "--llamacpp-summary",
            f"llama_cpp_slow={fake_llama_summary}",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(generated.stderr == "", generated.stderr)

    config = json.loads(campaign_path.read_text(encoding="utf-8"))
    expect(config["matrix"]["prompt_file"] == str(prompt_path), "expected preset prompt file")
    expect(config["matrix"]["repeat"] == 2, "unexpected preset repeat")
    expect(
        config["matrix"]["shared_run_args"][:4] == expected_shared_run_args_prefix,
        "unexpected shared run args",
    )
    expect(
        "--prompt-token-index" in config["matrix"]["shared_run_args"],
        "expected prompt token index override in shared run args",
    )
    expect("--add-bos" not in config["matrix"]["shared_run_args"], "qwen35 preset must stay eos-only")
    expect("--add-eos" in config["matrix"]["shared_run_args"], "expected eos marker in shared run args")
    expect(len(config["matrix"]["cases"]) == 2, "expected two preset cases")
    expect(
        config["expectations"]["case_thresholds"]["full_model_cache"]["min_prefill_tokens_per_second"]
        == 1000000.0,
        "unexpected preset prefill threshold",
    )
    expect(
        config["expectations"]["llamacpp_comparisons"] == [],
        "expected llama.cpp comparison to be report-only by default",
    )
    reference = config.get("llamacpp_reference")
    expect(isinstance(reference, dict), "expected embedded llama.cpp reference plan")
    expect(
        reference["comparison_scope"] == "preview_slice_vs_full_model_reference",
        "unexpected llama.cpp comparison scope",
    )
    expect(reference["summary_arg"] == f"llama_cpp_slow={fake_llama_summary}", "bad summary arg")
    expect(reference["compare_case_name"] == "full_model_cache", "bad compare case name")
    expect(
        "--prompt-file" in reference["command"] and str(prompt_path) in reference["command"],
        "expected prompt-file passthrough in llama.cpp plan",
    )
    expect(
        "--n-predict" in reference["command"] and "2" in reference["command"],
        "expected n-predict passthrough in llama.cpp plan",
    )
    expect(
        "--repeat" in reference["command"]
        and reference["command"][reference["command"].index("--repeat") + 1] == "2",
        "expected explicit repeat passthrough in llama.cpp plan",
    )
    plan_payload = json.loads(llamacpp_plan_path.read_text(encoding="utf-8"))
    expect(plan_payload["summary_arg"] == reference["summary_arg"], "plan file must match embedded reference")

    default_campaign_path = fixture.with_suffix(".preset.default_repeat.campaign.json")
    default_llamacpp_plan_path = fixture.with_suffix(".preset.default_repeat.llamacpp.plan.json")
    for path in (default_campaign_path, default_llamacpp_plan_path):
        path.unlink(missing_ok=True)

    generated_default_repeat = subprocess.run(
        [
            "python3",
            str(preset_script),
            str(fixture),
            str(prompt_path),
            str(default_campaign_path),
            "--preset",
            preset_name,
            "--full-cache",
            str(full_cache_path),
            "--targeted-cache",
            str(targeted_cache_path),
            "--llamacpp-plan-out",
            str(default_llamacpp_plan_path),
            "--context-length",
            "4",
            "--max-new-tokens",
            "2",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(generated_default_repeat.stderr == "", generated_default_repeat.stderr)
    default_config = json.loads(default_campaign_path.read_text(encoding="utf-8"))
    default_reference = default_config.get("llamacpp_reference")
    expect(isinstance(default_reference, dict), "expected default-repeat llama.cpp reference plan")
    expect(
        "--repeat" in default_reference["command"],
        "expected repeat flag in default-repeat llama.cpp plan",
    )
    expect(
        default_reference["command"][default_reference["command"].index("--repeat") + 1]
        == str(default_config["matrix"]["repeat"]),
        "expected preset default repeat in llama.cpp plan",
    )
    default_out_dir = Path(default_reference["command"][default_reference["command"].index("--out-dir") + 1])
    expect(
        default_reference["summary_path"] == str(default_out_dir / "summary.json"),
        "expected default summary path to point at harness summary.json",
    )
    expect(
        default_reference["summary_arg"]
        == f"{default_reference['summary_name']}={default_reference['summary_path']}",
        "expected summary arg to match default summary path",
    )

    delta_campaign_path = fixture.with_suffix(".preset.delta_gate.campaign.json")
    delta_llamacpp_plan_path = fixture.with_suffix(".preset.delta_gate.llamacpp.plan.json")
    for path in (delta_campaign_path, delta_llamacpp_plan_path):
        path.unlink(missing_ok=True)
    generated_delta_gate = subprocess.run(
        [
            "python3",
            str(preset_script),
            str(fixture),
            str(prompt_path),
            str(delta_campaign_path),
            "--preset",
            preset_name,
            "--full-cache",
            str(full_cache_path),
            "--targeted-cache",
            str(targeted_cache_path),
            "--llamacpp-plan-out",
            str(delta_llamacpp_plan_path),
            "--context-length",
            "4",
            "--max-new-tokens",
            "2",
            "--llamacpp-summary",
            f"llama_cpp_slow={fake_llama_summary}",
            "--min-prefill-delta-pct",
            "-10",
            "--min-decode-delta-pct",
            "-10",
            "--min-wall-delta-pct",
            "-10",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(generated_delta_gate.stderr == "", generated_delta_gate.stderr)
    delta_config = json.loads(delta_campaign_path.read_text(encoding="utf-8"))
    delta_expectations = delta_config["expectations"]["llamacpp_comparisons"]
    expect(len(delta_expectations) == 1, "expected explicit llama.cpp delta gate")
    expect(
        delta_expectations[0]["summary_name"] == "llama_cpp_slow",
        "expected explicit delta gate summary name",
    )
    expect(
        delta_expectations[0]["min_prefill_delta_pct"] == -10.0,
        "expected explicit prefill delta threshold",
    )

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
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(completed.returncode == 1, f"expected threshold gate failure, got {completed.returncode}")
    expect(completed.stderr == "", completed.stderr)

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    expect(payload["operation"] == "cpu_int8_preview_campaign", "unexpected campaign operation")
    expect(payload["campaign_name"] == preset_name, "bad preset name")
    expect(payload["gate"]["failed_check_count"] >= 1, "expected failing target thresholds on fixture")
    expect(payload["gate"]["passed_all_checks"] is False, "fixture should not satisfy qwen target")
    expect(payload["llamacpp_comparisons"]["row_count"] == 1, "expected preset llama compare row")
    markdown = out_md.read_text(encoding="utf-8")
    expect("## Gate" in markdown, "missing gate section")

    for path in (
        prompt_path,
        full_cache_path,
        targeted_cache_path,
        fake_llama_summary,
        campaign_path,
        llamacpp_plan_path,
        default_campaign_path,
        default_llamacpp_plan_path,
        delta_campaign_path,
        delta_llamacpp_plan_path,
        fixture,
    ):
        path.unlink(missing_ok=True)
    shutil.rmtree(out_dir, ignore_errors=True)


def main() -> int:
    if len(sys.argv) < 7:
        print(
            "usage: cubulate_cpu_int8_preview_campaign_preset_smoke.py <preset.py> <campaign.py> <matrix.py> <cubulate> <fixture.gguf> <bench.py> [extra args...]",
            file=sys.stderr,
        )
        return 2

    preset_script = Path(sys.argv[1])
    campaign_script = Path(sys.argv[2])
    matrix_script = Path(sys.argv[3])
    binary = Path(sys.argv[4])
    fixture_base = Path(sys.argv[5])
    _bench_script = Path(sys.argv[6])

    run_preset_case(
        preset_script,
        campaign_script,
        matrix_script,
        binary,
        fixture_base,
        "qwen35_9b_q4_k_m_sm75_pp4095_tg128",
        run_cpu_int8_preview_qwen35_full_attention_smoke.write_fixture,
        ["--layer-start", "3", "--layer-count", "1"],
    )
    run_preset_case(
        preset_script,
        campaign_script,
        matrix_script,
        binary,
        fixture_base,
        "qwen35_2b_q4_k_m_mixed_l0_4_ctx32_tg2",
        run_cpu_int8_preview_qwen35_mixed_multilayer_smoke.write_fixture,
        ["--layer-start", "0", "--layer-count", "4"],
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"cubulate cpu int8 preview campaign preset smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
