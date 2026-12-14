#!/usr/bin/env python3
import json
import subprocess
import sys
from pathlib import Path

from session_greedy_decode_smoke import build_explicit_cache
from session_token_standard_block_logits_smoke import (
    write_session_token_standard_block_logits_fixture,
)


FORMATS = {
    4: ("w4", "ExecW4A8RowwiseSymmetric", "ExecW4A8RowwiseSymmetric"),
    6: ("balanced-w6", "ExecW8A8RowwiseSymmetric", "MixedW4W8A8RowwiseSymmetric"),
    8: ("w8", "ExecW8A8RowwiseSymmetric", "ExecW8A8RowwiseSymmetric"),
}
MANIFEST_W6_FORMAT = (
    "manifest-w6",
    "ExecW8A8RowwiseSymmetric",
    "ExecW4A8RowwiseSymmetric",
)


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def numeric(payload: dict, field: str) -> int | float:
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return value
    raise RuntimeError(f"expected numeric {field}")


def run_json(command: list[str]) -> dict:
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
    return json.loads(completed.stdout)


def run_profile(
    bench: Path,
    binary: Path,
    model: Path,
    cache: Path,
    weight_bits: int,
    policy: Path | None = None,
) -> dict:
    command = [
        sys.executable,
        str(bench),
        str(binary),
        str(model),
        "--repeat",
        "2",
        "--",
        "--prompt",
        "hello",
        "--context-length",
        "4",
        "--gpu-budget-bytes",
        "65536",
        "--staging-bytes",
        "512",
        "--tensor-limit",
        "11",
        "--pinned",
        "--add-bos",
        "--add-eos",
        "--layer-start",
        "0",
        "--layer-count",
        "1",
        "--prompt-token-index",
        "1",
        "--max-new-tokens",
        "2",
        "--bytes-per-element",
        "2",
        "--cuda-kernel-timing",
        "off",
        "--cuda-int8-weight-bits",
        str(weight_bits),
        "--int8-repack-cache",
        str(cache),
        "--require-no-execution-gguf-read",
    ]
    if policy is not None:
        command.extend(["--cuda-w6-policy", str(policy)])
    return run_json(command)


def assert_profile(
    payload: dict,
    weight_bits: int,
    expected_format: tuple[str, str, str] | None = None,
    policy: Path | None = None,
) -> int:
    profile, attention_format, ffn_format = expected_format or FORMATS[weight_bits]
    expect(payload["decode_ready_all_runs"] is True, f"{profile} decode is not ready")
    expect(payload["passed_all_runs"] is True, f"{profile} quality gate failed")
    expect(
        payload["int8_mainline_ready_all_runs"] is True,
        f"{profile} must satisfy its requested execution profile",
    )
    expect(
        payload["execution_weights_fully_cache_backed_all_runs"] is True,
        f"{profile} must stay cache backed",
    )
    expect(
        payload["generated_token_ids_consistent_all_runs"] is True,
        f"{profile} generated IDs are not deterministic across repeats",
    )

    precision = payload.get("precision_policy_profile")
    expect(isinstance(precision, dict), "expected precision policy profile")
    expect(numeric(precision, "cuda_int8_weight_bits") == weight_bits, "wrong requested bits")
    expect(precision["cuda_int8_weight_profile"] == profile, "wrong requested profile")
    if policy is not None:
        expect(precision["cuda_w6_policy_active"] is True, "manifest W6 policy is inactive")
        expect(precision["cuda_w6_policy_source"] == "manifest", "wrong W6 policy source")
        expect(precision["cuda_w6_policy_name"] == "all-ffn-w4", "wrong W6 policy name")
        expect(
            precision["cuda_w6_policy_manifest_path"] == str(policy.resolve()),
            "wrong W6 policy path",
        )
        expect(
            numeric(precision, "cuda_w6_policy_ffn_gate_up_effective_bits") == 4,
            "wrong manifest gate/up bits",
        )
        expect(
            numeric(precision, "cuda_w6_policy_ffn_down_effective_bits") == 4,
            "wrong manifest down bits",
        )
    expect(
        precision["expected_attention_qkv_execution_format"] == attention_format,
        "wrong expected attention format",
    )
    expect(
        precision["expected_int8_ffn_execution_format"] == ffn_format,
        "wrong expected FFN format",
    )

    coverage = payload.get("execution_coverage_profile")
    expect(isinstance(coverage, dict), "expected execution coverage profile")
    expect(numeric(coverage, "execution_cache_coverage_ratio") == 1.0, "incomplete cache")
    expect(
        numeric(coverage, "execution_gguf_fallback_tensor_count") == 0,
        "unexpected execution GGUF fallback",
    )

    source = payload.get("source_profile")
    expect(isinstance(source, dict), "expected source profile")
    steps = source.get("step_layer_profiles")
    expect(isinstance(steps, list) and steps, "expected step layer profiles")
    for step in steps:
        layers = step.get("layers")
        expect(isinstance(layers, list) and layers, "expected layer profile")
        for layer in layers:
            expect(
                layer["attention_qkv_execution_format"] == attention_format,
                "unexpected attention execution format",
            )
            expect(
                layer["int8_ffn_execution_format"] == ffn_format,
                "unexpected FFN execution format",
            )

    runner = payload.get("runner_profile")
    expect(isinstance(runner, dict), "expected runner profile")
    cached_bytes = numeric(runner, "runner_cached_int8_weight_total_bytes")
    expect(cached_bytes > 0, "expected cached execution weights")
    return int(cached_bytes)


def main() -> int:
    if len(sys.argv) != 4:
        print(
            "usage: cuda_session_w4_w6_profile_bench_smoke.py <bench.py> <cubulate> <model.gguf>",
            file=sys.stderr,
        )
        return 2

    bench = Path(sys.argv[1])
    binary = Path(sys.argv[2])
    model = Path(sys.argv[3])
    cache = model.with_suffix(".w4_w6_profile_bench.nxi8")
    policy = model.with_suffix(".w4_w6_profile_bench.policy")
    cache.unlink(missing_ok=True)
    policy.unlink(missing_ok=True)
    write_session_token_standard_block_logits_fixture(model)

    try:
        build_explicit_cache(
            str(binary),
            model,
            cache,
            ["--cuda-session-tensors", "--layer-start", "0", "--layer-count", "1"],
        )
        cached_bytes = {
            bits: assert_profile(run_profile(bench, binary, model, cache, bits), bits)
            for bits in (8, 6, 4)
        }
        policy.write_text(
            "\n".join(
                [
                    "nexallm-cuda-w6-policy 1",
                    "name all-ffn-w4",
                    "ffn_gate_up_bits 4",
                    "ffn_down_bits 4",
                    "",
                ]
            ),
            encoding="ascii",
        )
        manifest_w6_bytes = assert_profile(
            run_profile(bench, binary, model, cache, 6, policy),
            6,
            MANIFEST_W6_FORMAT,
            policy,
        )
        expect(
            cached_bytes[4] < manifest_w6_bytes < cached_bytes[6] < cached_bytes[8],
            "W4/manifest-W6/balanced-W6/W8 cached execution bytes must be strictly ordered",
        )
        return 0
    finally:
        cache.unlink(missing_ok=True)
        policy.unlink(missing_ok=True)
        model.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"CUDA W4/W6 profile bench smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
