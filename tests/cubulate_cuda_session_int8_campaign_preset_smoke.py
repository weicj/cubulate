#!/usr/bin/env python3

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

import run_cpu_int8_preview_qwen35_full_attention_smoke
import run_cpu_int8_preview_qwen35_mixed_multilayer_smoke
import session_greedy_decode_smoke


FULL_ATTENTION_LAYER3_TOPOLOGY_SIGNATURE = "layers=1;hybrid=none;full=3;kv=3"
QWEN35_MIXED_TOPOLOGY_SIGNATURE = "layers=4;hybrid=0,1,2;full=3;kv=3"
SINGLE_LAYER_EXECUTION_WEIGHT_TENSOR_COUNT = len(
    session_greedy_decode_smoke.EXECUTION_WEIGHT_TENSOR_NAMES
)
QWEN35_MIXED_EXECUTION_WEIGHT_TENSOR_COUNT = 24 + SINGLE_LAYER_EXECUTION_WEIGHT_TENSOR_COUNT


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def expected_precision_policy(bytes_per_element: int) -> dict[str, str]:
    return session_greedy_decode_smoke.expected_precision_policy(bytes_per_element)


FixtureWriter = Callable[[Path], None]


def assert_preset_topology_expectations(
    config: dict[str, object],
    expected_topology_signature: str,
    expected_hybrid_layer_count: int,
    expected_full_attention_layer_count: int,
    expected_attention_kv_active_layer_count: int,
) -> None:
    expectations = config.get("expectations")
    expect(isinstance(expectations, dict), "expected preset expectations")
    expect(
        expectations["require_layer_topology_consistent_all_cases"] is True,
        "preset must require stable layer topology across cases",
    )
    case_thresholds = expectations.get("case_thresholds")
    expect(isinstance(case_thresholds, dict), "expected preset case thresholds")
    for case_name in ("gguf_repacked_cuda", "nxi8_cache_cuda"):
        thresholds = case_thresholds.get(case_name)
        expect(isinstance(thresholds, dict), f"expected thresholds for {case_name}")
        expect(
            thresholds["require_layer_topology_consistent"] is True,
            f"{case_name} must require stable per-case topology",
        )
        expect(
            thresholds["require_layer_topology_signature"] == expected_topology_signature,
            f"unexpected topology signature requirement for {case_name}",
        )
        expect(
            int(thresholds["require_hybrid_layer_count"]) == expected_hybrid_layer_count,
            f"unexpected hybrid layer count requirement for {case_name}",
        )
        expect(
            int(thresholds["require_full_attention_layer_count"])
            == expected_full_attention_layer_count,
            f"unexpected full-attention layer count requirement for {case_name}",
        )
        expect(
            int(thresholds["require_attention_kv_active_layer_count"])
            == expected_attention_kv_active_layer_count,
            f"unexpected kv-active layer count requirement for {case_name}",
        )


def assert_preset_runtime_contract_expectations(
    config: dict[str, object],
    expected_execution_weight_tensor_count: int,
    expected_bytes_per_element: int,
    expected_kv_bytes_total: int,
) -> None:
    expectations = config.get("expectations")
    expect(isinstance(expectations, dict), "expected preset expectations")
    expect(
        expectations["require_execution_coverage_consistent_all_cases"] is True,
        "preset must require stable execution coverage across cases",
    )
    expect(
        expectations["require_runner_profile_consistent_all_cases"] is True,
        "preset must require stable runner profiles across cases",
    )
    expect(
        expectations["require_precision_policy_consistent_all_cases"] is True,
        "preset must require stable precision policy across cases",
    )
    case_thresholds = expectations.get("case_thresholds")
    expect(isinstance(case_thresholds, dict), "expected preset case thresholds")
    precision_policy = expected_precision_policy(expected_bytes_per_element)
    for case_name, cache_backed in (
        ("gguf_repacked_cuda", False),
        ("nxi8_cache_cuda", True),
    ):
        thresholds = case_thresholds.get(case_name)
        expect(isinstance(thresholds, dict), f"expected thresholds for {case_name}")
        expect(
            thresholds["require_execution_coverage_consistent"] is True,
            f"{case_name} must require stable per-case execution coverage",
        )
        expect(
            thresholds["require_runner_profile_consistent"] is True,
            f"{case_name} must require stable per-case runner profile",
        )
        expect(
            thresholds["require_execution_weights_fully_cache_backed"] is cache_backed,
            f"unexpected execution cache-backed requirement for {case_name}",
        )
        expect(
            int(thresholds["require_execution_weight_tensor_count"])
            == expected_execution_weight_tensor_count,
            f"unexpected execution tensor count requirement for {case_name}",
        )
        expect(
            int(thresholds["require_execution_cache_backed_tensor_count"])
            == (expected_execution_weight_tensor_count if cache_backed else 0),
            f"unexpected execution cache-backed tensor count requirement for {case_name}",
        )
        expect(
            int(thresholds["require_execution_gguf_fallback_tensor_count"])
            == (0 if cache_backed else expected_execution_weight_tensor_count),
            f"unexpected execution fallback tensor count requirement for {case_name}",
        )
        expect(
            float(thresholds["min_execution_cache_coverage_ratio"])
            == (1.0 if cache_backed else 0.0),
            f"unexpected execution cache coverage ratio requirement for {case_name}",
        )
        expect(
            thresholds["require_runner_cached_int8_weight_count_positive"] is True,
            f"unexpected runner cached INT8 weight positivity requirement for {case_name}",
        )
        expect(
            thresholds["require_runner_int8_weight_create_matches_cached_count"] is True,
            f"unexpected runner INT8 weight create-match requirement for {case_name}",
        )
        expect(
            int(thresholds["require_runner_int8_weight_hit_count"]) == 0,
            f"unexpected runner INT8 weight hit count requirement for {case_name}",
        )
        expect(
            int(thresholds["require_bytes_per_element"]) == expected_bytes_per_element,
            f"unexpected bytes_per_element requirement for {case_name}",
        )
        expect(
            int(thresholds["require_kv_bytes_total"]) == expected_kv_bytes_total,
            f"unexpected kv_bytes_total requirement for {case_name}",
        )
        expect(
            thresholds["require_precision_policy_consistent"] is True,
            f"unexpected precision-policy consistency requirement for {case_name}",
        )
        for field, expected_value in precision_policy.items():
            threshold_key = f"require_{field}"
            expect(
                thresholds[threshold_key] == expected_value,
                f"unexpected {threshold_key} requirement for {case_name}",
            )


def assert_execution_topology(
    payload: dict[str, object],
    expected_topology_signature: str,
    expected_hybrid_layer_count: int,
    expected_full_attention_layer_count: int,
    expected_attention_kv_active_layer_count: int,
    expected_execution_weight_tensor_count: int,
    expected_bytes_per_element: int,
    expected_kv_bytes_total: int,
) -> None:
    matrix = payload.get("matrix")
    expect(isinstance(matrix, dict), "expected embedded matrix")
    rows = matrix.get("rows")
    expect(isinstance(rows, list) and len(rows) == 2, "expected two matrix rows")
    rows_by_name = {row["case_name"]: row for row in rows}
    cases = matrix.get("cases")
    expect(isinstance(cases, list) and len(cases) == 2, "expected two matrix cases")
    cases_by_name = {case["case_name"]: case for case in cases}
    precision_policy = expected_precision_policy(expected_bytes_per_element)

    for case_name in ("gguf_repacked_cuda", "nxi8_cache_cuda"):
        row = rows_by_name[case_name]
        case = cases_by_name[case_name]
        runner_profile = case.get("runner_profile")
        expect(
            isinstance(runner_profile, dict),
            f"expected runner profile for {case_name}",
        )
        expect(
            row["layer_topology_signature"] == expected_topology_signature,
            f"unexpected row topology signature for {case_name}",
        )
        expect(
            row["layer_topology_consistent"] is True,
            f"expected consistent row topology for {case_name}",
        )
        expect(
            int(row["hybrid_layer_count"]) == expected_hybrid_layer_count,
            f"unexpected hybrid layer count for {case_name}",
        )
        expect(
            int(row["full_attention_layer_count"]) == expected_full_attention_layer_count,
            f"unexpected full-attention layer count for {case_name}",
        )
        expect(
            int(row["attention_kv_active_layer_count"])
            == expected_attention_kv_active_layer_count,
            f"unexpected kv-active layer count for {case_name}",
        )
        expect(
            int(row["bytes_per_element"]) == expected_bytes_per_element,
            f"unexpected row bytes_per_element for {case_name}",
        )
        expect(
            int(row["kv_bytes_total"]) == expected_kv_bytes_total,
            f"unexpected row kv_bytes_total for {case_name}",
        )
        expect(
            row["precision_policy_consistent"] is True,
            f"expected precision-policy consistency for {case_name}",
        )
        for field, expected_value in precision_policy.items():
            expect(row[field] == expected_value, f"unexpected row {field} for {case_name}")
        expect(
            row["execution_coverage_consistent"] is True,
            f"expected stable row execution coverage for {case_name}",
        )
        expect(
            row["runner_profile_consistent"] is True,
            f"expected stable row runner profile for {case_name}",
        )
        expect(
            int(row["runner_cached_executor_count"]) > 0,
            f"expected positive row runner cached executor count for {case_name}",
        )
        expect(
            int(row["runner_executor_create_count"]) > 0,
            f"expected positive row runner executor create count for {case_name}",
        )
        expect(
            int(row["runner_executor_hit_count"]) >= 0,
            f"expected non-negative row runner executor hit count for {case_name}",
        )
        expect(
            int(runner_profile["runner_cached_executor_count"]) > 0,
            f"expected positive runner profile cached executor count for {case_name}",
        )
        expect(
            int(runner_profile["runner_executor_create_count"]) > 0,
            f"expected positive runner profile executor create count for {case_name}",
        )
        expect(
            int(runner_profile["runner_executor_hit_count"]) >= 0,
            f"expected non-negative runner profile executor hit count for {case_name}",
        )
        expect(
            int(row["runner_cached_int8_weight_count"]) > 0,
            f"expected positive row runner cached INT8 weight count for {case_name}",
        )
        expect(
            int(row["runner_int8_weight_create_count"])
            == int(row["runner_cached_int8_weight_count"]),
            f"expected row runner INT8 weight create count to match cached count for {case_name}",
        )
        expect(
            int(row["runner_int8_weight_hit_count"]) == 0,
            f"unexpected row runner INT8 weight hit count for {case_name}",
        )
        expect(
            row["execution_weights_fully_cache_backed_all_runs"] is (case_name == "nxi8_cache_cuda"),
            f"unexpected row execution coverage full-cache state for {case_name}",
        )
        expect(
            int(row["execution_weight_tensor_count"]) == expected_execution_weight_tensor_count,
            f"unexpected row execution tensor count for {case_name}",
        )
        expect(
            int(row["execution_cache_backed_tensor_count"])
            == (expected_execution_weight_tensor_count if case_name == "nxi8_cache_cuda" else 0),
            f"unexpected row execution cache-backed count for {case_name}",
        )
        expect(
            int(row["execution_gguf_fallback_tensor_count"])
            == (0 if case_name == "nxi8_cache_cuda" else expected_execution_weight_tensor_count),
            f"unexpected row execution fallback count for {case_name}",
        )
        expect(
            case["quality_gate"]["layer_topology_consistent"] is True,
            f"expected case topology consistency for {case_name}",
        )
        expect(
            case["quality_gate"]["execution_coverage_consistent"] is True,
            f"expected case execution coverage consistency for {case_name}",
        )
        expect(
            case["quality_gate"]["precision_policy_consistent"] is True,
            f"expected case precision-policy consistency for {case_name}",
        )
        expect(
            case["quality_gate"]["runner_profile_consistent"] is True,
            f"expected case runner profile consistency for {case_name}",
        )
        expect(
            case["source_profile"]["layer_topology"]["signature"] == expected_topology_signature,
            f"unexpected source-profile topology for {case_name}",
        )
        expect(
            runner_profile["consistent_across_runs"] is True,
            f"expected runner profile consistency block for {case_name}",
        )
        expect(
            int(runner_profile["runner_cached_int8_weight_count"]) > 0,
            f"expected positive runner profile INT8 weight count for {case_name}",
        )
        expect(
            int(runner_profile["runner_int8_weight_create_count"])
            == int(runner_profile["runner_cached_int8_weight_count"]),
            f"expected runner profile INT8 weight create count to match cached count for {case_name}",
        )
        expect(
            int(runner_profile["runner_int8_weight_hit_count"]) == 0,
            f"unexpected runner profile INT8 weight hit count for {case_name}",
        )
        execution_coverage_profile = case.get("execution_coverage_profile")
        expect(
            isinstance(execution_coverage_profile, dict),
            f"expected execution coverage profile for {case_name}",
        )
        expect(
            execution_coverage_profile["execution_weights_fully_cache_backed_all_runs"]
            is (case_name == "nxi8_cache_cuda"),
            f"unexpected case execution full-cache profile for {case_name}",
        )
        expect(
            int(execution_coverage_profile["execution_weight_tensor_count"])
            == expected_execution_weight_tensor_count,
            f"unexpected case execution tensor count profile for {case_name}",
        )
        expect(
            int(execution_coverage_profile["execution_cache_backed_tensor_count"])
            == (expected_execution_weight_tensor_count if case_name == "nxi8_cache_cuda" else 0),
            f"unexpected case execution cache-backed profile for {case_name}",
        )
        expect(
            int(execution_coverage_profile["execution_gguf_fallback_tensor_count"])
            == (0 if case_name == "nxi8_cache_cuda" else expected_execution_weight_tensor_count),
            f"unexpected case execution fallback profile for {case_name}",
        )

    gate = payload.get("gate")
    expect(isinstance(gate, dict), "expected gate block")
    checks = gate.get("checks")
    expect(isinstance(checks, list) and len(checks) > 0, "expected gate checks")
    topology_checks = [
        check
        for check in checks
        if check.get("metric")
        in {
            "layer_topology_consistent",
            "require_layer_topology_consistent",
            "require_layer_topology_signature",
            "require_hybrid_layer_count",
            "require_full_attention_layer_count",
            "require_attention_kv_active_layer_count",
        }
    ]
    expect(topology_checks, "expected topology gate checks")
    expect(
        all(check["passed"] is True for check in topology_checks),
        "expected topology gate checks to pass",
    )
    runtime_contract_checks = [
        check
        for check in checks
        if check.get("metric")
        in {
            "precision_policy_consistent",
            "require_precision_policy_consistent",
            "require_weight_execution_policy",
            "require_activation_execution_policy",
            "require_attention_core_precision",
            "require_kv_cache_precision",
            "require_precision_policy_summary",
            "execution_coverage_consistent",
            "require_execution_coverage_consistent",
            "require_execution_weights_fully_cache_backed",
            "require_execution_weight_tensor_count",
            "require_execution_cache_backed_tensor_count",
            "require_execution_gguf_fallback_tensor_count",
            "min_execution_cache_coverage_ratio",
            "runner_profile_consistent",
            "require_runner_profile_consistent",
            "require_runner_cached_int8_weight_count_positive",
            "require_runner_int8_weight_create_matches_cached_count",
            "require_runner_int8_weight_hit_count",
            "require_bytes_per_element",
            "require_kv_bytes_total",
        }
    ]
    expect(runtime_contract_checks, "expected runtime-contract gate checks")
    expect(
        all(check["passed"] is True for check in runtime_contract_checks),
        "expected runtime-contract gate checks to pass",
    )


def run_preset_case(
    preset_script: Path,
    campaign_script: Path,
    matrix_script: Path,
    bench_script: Path,
    binary: Path,
    fixture_base: Path,
    preset_name: str,
    generation_fixture_writer: FixtureWriter,
    execution_fixture_writer: FixtureWriter,
    expected_shared_run_args_prefix: list[str],
    execution_shared_run_args: list[str],
    explicit_cache_build_args: list[str],
    expected_topology_signature: str,
    expected_hybrid_layer_count: int,
    expected_full_attention_layer_count: int,
    expected_attention_kv_active_layer_count: int,
    expected_execution_weight_tensor_count: int,
    expected_bytes_per_element: int,
    expected_kv_bytes_total: int,
    validate_execution_campaign: bool,
) -> None:
    fixture = fixture_base.with_name(f"{fixture_base.stem}.{preset_name}{fixture_base.suffix}")
    prompt_path = fixture.with_suffix(".preset.prompt.txt")
    explicit_cache_path = fixture.with_suffix(".preset.explicit.nxi8")
    campaign_path = fixture.with_suffix(".preset.campaign.json")
    cache_plan_path = fixture.with_suffix(".preset.cache-build.plan.json")
    baseline_hygiene_plan_path = fixture.with_suffix(".preset.baseline-hygiene.plan.json")
    out_dir = fixture.parent / f"{fixture.stem}.preset_campaign_out"
    out_json = out_dir / "campaign.json"
    out_md = out_dir / "campaign.md"
    execution_fixture = fixture.with_suffix(".preset.execution.gguf")
    execution_prompt_path = execution_fixture.with_suffix(".prompt.txt")
    execution_explicit_cache_path = execution_fixture.with_suffix(".explicit.nxi8")
    execution_campaign_path = execution_fixture.with_suffix(".campaign.json")
    execution_out_dir = execution_fixture.parent / f"{execution_fixture.stem}.campaign_out"
    execution_out_json = execution_out_dir / "campaign.json"
    execution_out_md = execution_out_dir / "campaign.md"

    for path in (
        prompt_path,
        explicit_cache_path,
        campaign_path,
        cache_plan_path,
        baseline_hygiene_plan_path,
        fixture,
        execution_prompt_path,
        execution_explicit_cache_path,
        execution_campaign_path,
        execution_fixture,
    ):
        path.unlink(missing_ok=True)
    shutil.rmtree(out_dir, ignore_errors=True)
    shutil.rmtree(execution_out_dir, ignore_errors=True)

    generation_fixture_writer(fixture)
    prompt_path.write_text("hello\n", encoding="utf-8")

    generated = subprocess.run(
        [
            "python3",
            str(preset_script),
            str(fixture),
            str(prompt_path),
            str(campaign_path),
            "--preset",
            preset_name,
            "--explicit-cache",
            str(explicit_cache_path),
            "--cache-plan-out",
            str(cache_plan_path),
            "--baseline-hygiene-plan-out",
            str(baseline_hygiene_plan_path),
            "--repeat",
            "2",
            "--context-length",
            "4",
            "--max-new-tokens",
            "2",
            "--prompt-token-index",
            "1",
            "--gpu-budget-bytes",
            "65536",
            "--staging-bytes",
            "512",
            "--min-prefill-tps",
            "1000000",
            "--min-decode-tps",
            "1000000",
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
        config["matrix"]["shared_run_args"][: len(expected_shared_run_args_prefix)]
        == expected_shared_run_args_prefix,
        "unexpected shared run args",
    )
    expect(
        "--prompt-token-index" in config["matrix"]["shared_run_args"],
        "expected prompt token index override",
    )
    expect("--add-bos" not in config["matrix"]["shared_run_args"], "preset should stay eos-only")
    expect("--add-eos" in config["matrix"]["shared_run_args"], "expected eos marker")
    expect("--pinned" in config["matrix"]["shared_run_args"], "expected pinned flag")
    expect(len(config["matrix"]["cases"]) == 2, "expected two preset cases")
    expect(
        config["expectations"]["case_thresholds"]["gguf_repacked_cuda"]["min_prefill_tokens_per_second"]
        == 1000000.0,
        "unexpected preset prefill threshold override",
    )
    expect(
        config["expectations"]["case_thresholds"]["gguf_repacked_cuda"]["min_decode_tokens_per_second"]
        == 1000000.0,
        "unexpected preset decode threshold override",
    )
    assert_preset_topology_expectations(
        config,
        expected_topology_signature,
        expected_hybrid_layer_count,
        expected_full_attention_layer_count,
        expected_attention_kv_active_layer_count,
    )
    assert_preset_runtime_contract_expectations(
        config,
        expected_execution_weight_tensor_count,
        expected_bytes_per_element,
        expected_kv_bytes_total,
    )

    cache_plan = config.get("cache_build_plan")
    expect(isinstance(cache_plan, dict), "expected embedded cache build plan")
    expect(
        cache_plan["output_cache_path"] == str(explicit_cache_path),
        "unexpected cache build output path",
    )
    expect(
        cache_plan["command"][:3] == ["cubulate", "int8-repack-cache-build", str(fixture)],
        "unexpected cache build command prefix",
    )
    expect(
        "--cuda-session-tensors" in cache_plan["command"],
        "expected CUDA-targeted cache plan",
    )
    expect(
        cache_plan["command"][4:]
        == [*explicit_cache_build_args, "--json"],
        "unexpected cache build command args",
    )
    file_cache_plan = json.loads(cache_plan_path.read_text(encoding="utf-8"))
    expect(file_cache_plan == cache_plan, "cache build plan file must match embedded plan")

    hygiene_plan = config.get("baseline_hygiene_plan")
    expect(isinstance(hygiene_plan, dict), "expected embedded baseline hygiene plan")
    expect(
        hygiene_plan["model_local_cache_path"] == str(fixture.with_suffix(".nxi8")),
        "unexpected model-local cache path",
    )
    file_hygiene_plan = json.loads(baseline_hygiene_plan_path.read_text(encoding="utf-8"))
    expect(file_hygiene_plan == hygiene_plan, "hygiene plan file must match embedded plan")

    if not validate_execution_campaign:
        for path in (
            prompt_path,
            explicit_cache_path,
            campaign_path,
            cache_plan_path,
            baseline_hygiene_plan_path,
            fixture,
        ):
            path.unlink(missing_ok=True)
        shutil.rmtree(out_dir, ignore_errors=True)
        return

    execution_fixture_writer(execution_fixture)
    execution_prompt_path.write_text("hello\n", encoding="utf-8")
    execution_config = json.loads(json.dumps(config))
    execution_config["matrix"]["prompt_file"] = str(execution_prompt_path)
    execution_config["matrix"]["shared_run_args"] = list(execution_shared_run_args)
    for case in execution_config["matrix"]["cases"]:
        if case["name"] == "nxi8_cache_cuda":
            case["run_args"] = [
                "--int8-repack-cache",
                str(execution_explicit_cache_path),
            ]
    execution_campaign_path.write_text(
        json.dumps(execution_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    session_greedy_decode_smoke.build_explicit_cache(
        str(binary),
        execution_fixture,
        execution_explicit_cache_path,
        explicit_cache_build_args,
    )
    completed = subprocess.run(
        [
            "python3",
            str(campaign_script),
            str(binary),
            str(execution_fixture),
            str(execution_campaign_path),
            "--matrix-script",
            str(matrix_script),
            "--bench-script",
            str(bench_script),
            "--out-dir",
            str(execution_out_dir),
            "--out-json",
            str(execution_out_json),
            "--out-md",
            str(execution_out_md),
        ],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(completed.returncode == 1, f"expected threshold gate failure, got {completed.returncode}")
    expect(completed.stderr == "", completed.stderr)

    payload = json.loads(execution_out_json.read_text(encoding="utf-8"))
    expect(payload["operation"] == "cuda_session_int8_campaign", "unexpected campaign operation")
    expect(payload["campaign_name"] == preset_name, "bad preset name")
    expect(payload["gate"]["failed_check_count"] >= 1, "expected failing target thresholds on fixture")
    expect(payload["gate"]["passed_all_checks"] is False, "fixture should not satisfy target thresholds")
    assert_execution_topology(
        payload,
        expected_topology_signature,
        expected_hybrid_layer_count,
        expected_full_attention_layer_count,
        expected_attention_kv_active_layer_count,
        expected_execution_weight_tensor_count,
        expected_bytes_per_element,
        expected_kv_bytes_total,
    )
    markdown = execution_out_md.read_text(encoding="utf-8")
    expect("## Gate" in markdown, "missing gate section")
    expect(expected_topology_signature in markdown, "missing topology evidence in markdown")
    expect("kv bpe" in markdown, "missing kv bpe markdown evidence")
    expect("kv bytes" in markdown, "missing kv bytes markdown evidence")
    expect("exec cov" in markdown, "missing execution coverage markdown evidence")

    for path in (
        prompt_path,
        explicit_cache_path,
        campaign_path,
        cache_plan_path,
        baseline_hygiene_plan_path,
        fixture,
        execution_prompt_path,
        execution_explicit_cache_path,
        execution_campaign_path,
        execution_fixture,
    ):
        path.unlink(missing_ok=True)
    shutil.rmtree(out_dir, ignore_errors=True)
    shutil.rmtree(execution_out_dir, ignore_errors=True)


def main() -> int:
    if len(sys.argv) < 7:
        print(
            "usage: cubulate_cuda_session_int8_campaign_preset_smoke.py "
            "<preset.py> <campaign.py> <matrix.py> <cubulate> <fixture.gguf> <bench.py> [extra args...]",
            file=sys.stderr,
        )
        return 2

    preset_script = Path(sys.argv[1])
    campaign_script = Path(sys.argv[2])
    matrix_script = Path(sys.argv[3])
    binary = Path(sys.argv[4])
    fixture_base = Path(sys.argv[5])
    bench_script = Path(sys.argv[6])

    run_preset_case(
        preset_script,
        campaign_script,
        matrix_script,
        bench_script,
        binary,
        fixture_base,
        "qwen35_9b_q4_k_m_sm75_l3_ctx32_tg4_proof",
        run_cpu_int8_preview_qwen35_full_attention_smoke.write_fixture,
        run_cpu_int8_preview_qwen35_full_attention_smoke.write_fixture,
        [
            "--layer-start",
            "3",
            "--layer-count",
            "1",
            "--context-length",
            "4",
        ],
        [
            "--layer-start",
            "3",
            "--layer-count",
            "1",
            "--context-length",
            "4",
            "--max-new-tokens",
            "2",
            "--gpu-budget-bytes",
            "262144",
            "--staging-bytes",
            "4096",
            "--bytes-per-element",
            "2",
            "--prompt-token-index",
            "1",
            "--pinned",
            "--add-eos",
        ],
        ["--cuda-session-tensors", "--layer-start", "3", "--layer-count", "1"],
        FULL_ATTENTION_LAYER3_TOPOLOGY_SIGNATURE,
        0,
        1,
        1,
        SINGLE_LAYER_EXECUTION_WEIGHT_TENSOR_COUNT,
        2,
        512,
        True,
    )
    run_preset_case(
        preset_script,
        campaign_script,
        matrix_script,
        bench_script,
        binary,
        fixture_base,
        "qwen35_9b_q4_k_m_sm75_pp4095_tg128_target",
        run_cpu_int8_preview_qwen35_full_attention_smoke.write_fixture,
        run_cpu_int8_preview_qwen35_full_attention_smoke.write_fixture,
        [
            "--layer-start",
            "3",
            "--layer-count",
            "1",
            "--context-length",
            "4",
        ],
        [
            "--layer-start",
            "3",
            "--layer-count",
            "1",
            "--context-length",
            "4",
            "--max-new-tokens",
            "2",
            "--gpu-budget-bytes",
            "262144",
            "--staging-bytes",
            "4096",
            "--bytes-per-element",
            "2",
            "--prompt-token-index",
            "1",
            "--pinned",
            "--add-eos",
        ],
        ["--cuda-session-tensors", "--layer-start", "3", "--layer-count", "1"],
        FULL_ATTENTION_LAYER3_TOPOLOGY_SIGNATURE,
        0,
        1,
        1,
        SINGLE_LAYER_EXECUTION_WEIGHT_TENSOR_COUNT,
        2,
        512,
        True,
    )
    run_preset_case(
        preset_script,
        campaign_script,
        matrix_script,
        bench_script,
        binary,
        fixture_base,
        "qwen35_2b_q4_k_m_mixed_l0_4_ctx32_tg2_proof",
        run_cpu_int8_preview_qwen35_mixed_multilayer_smoke.write_fixture,
        run_cpu_int8_preview_qwen35_mixed_multilayer_smoke.write_fixture,
        [
            "--layer-start",
            "0",
            "--layer-count",
            "4",
            "--context-length",
            "4",
        ],
        [
            "--layer-start",
            "0",
            "--layer-count",
            "auto",
            "--context-length",
            "4",
            "--max-new-tokens",
            "2",
            "--gpu-budget-bytes",
            "262144",
            "--staging-bytes",
            "4096",
            "--bytes-per-element",
            "2",
            "--prompt-token-index",
            "1",
            "--pinned",
            "--add-bos",
            "--add-eos",
        ],
        ["--cuda-session-tensors", "--layer-start", "0", "--layer-count", "4"],
        QWEN35_MIXED_TOPOLOGY_SIGNATURE,
        3,
        1,
        1,
        QWEN35_MIXED_EXECUTION_WEIGHT_TENSOR_COUNT,
        2,
        512,
        True,
    )
    run_preset_case(
        preset_script,
        campaign_script,
        matrix_script,
        bench_script,
        binary,
        fixture_base,
        "qwen35_2b_q4_k_m_mixed_l0_4_ctx32_tg2_kv16_proof",
        run_cpu_int8_preview_qwen35_mixed_multilayer_smoke.write_fixture,
        run_cpu_int8_preview_qwen35_mixed_multilayer_smoke.write_fixture,
        [
            "--layer-start",
            "0",
            "--layer-count",
            "4",
            "--context-length",
            "4",
        ],
        [
            "--layer-start",
            "0",
            "--layer-count",
            "auto",
            "--context-length",
            "4",
            "--max-new-tokens",
            "2",
            "--gpu-budget-bytes",
            "262144",
            "--staging-bytes",
            "4096",
            "--bytes-per-element",
            "2",
            "--prompt-token-index",
            "1",
            "--pinned",
            "--add-bos",
            "--add-eos",
        ],
        ["--cuda-session-tensors", "--layer-start", "0", "--layer-count", "4"],
        QWEN35_MIXED_TOPOLOGY_SIGNATURE,
        3,
        1,
        1,
        QWEN35_MIXED_EXECUTION_WEIGHT_TENSOR_COUNT,
        2,
        512,
        True,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"cubulate cuda session int8 campaign preset smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
