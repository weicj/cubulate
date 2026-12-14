#!/usr/bin/env python3
import json
import subprocess
import sys
from pathlib import Path

from session_token_standard_block_logits_smoke import (
    write_session_token_standard_block_logits_fixture,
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


def decode_command(binary: str, model: Path, cache: Path, policy: Path | None) -> list[str]:
    command = [
        binary,
        "cuda-session-greedy-decode",
        str(model),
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
        "--bytes-per-element",
        "4",
        "--cuda-int8-weight-bits",
        "6",
        "--int8-repack-cache",
        str(cache),
        "--require-no-execution-gguf-read",
        "--layer-start",
        "0",
        "--layer-count",
        "1",
        "--prompt-token-index",
        "1",
        "--max-new-tokens",
        "1",
    ]
    if policy is not None:
        command.extend(["--cuda-w6-policy", str(policy)])
    return command


def assert_w6_policy(payload: dict, *, manifest: bool, policy: Path | None) -> None:
    expect(payload["decode_ready"] is True, "W6 decode is not ready")
    expect(numeric(payload, "cuda_int8_weight_bits") == 6, "W6 bits were lost")
    expect(payload["cuda_w6_policy_active"] is True, "W6 policy should be active")
    expect(
        payload["cuda_w6_policy_source"] == ("manifest" if manifest else "builtin"),
        "unexpected W6 policy source",
    )
    expect(
        payload["cuda_int8_weight_profile"] == ("manifest-w6" if manifest else "balanced-w6"),
        "unexpected W6 policy profile",
    )
    expect(numeric(payload, "cuda_w6_policy_ffn_gate_up_effective_bits") == 4,
           "gate/up policy bits were lost")
    expect(
        numeric(payload, "cuda_w6_policy_ffn_down_effective_bits") == (4 if manifest else 8),
        "down policy bits were lost",
    )
    if policy is None:
        expect(payload["cuda_w6_policy_manifest_path"] is None, "builtin policy has a manifest path")
    else:
        expect(
            payload["cuda_w6_policy_manifest_path"] == str(policy.resolve()),
            "manifest path was not retained",
        )
    expect(payload["execution_weights_fully_cache_backed"] is True, "W6 decode lost cache coverage")
    expect(numeric(payload, "execution_gguf_fallback_tensor_count") == 0,
           "W6 decode fell back to GGUF")
    layers = payload.get("steps", [{}])[0].get("layers")
    expect(isinstance(layers, list) and len(layers) == 1, "expected one decoded layer")
    expect(
        layers[0]["attention_qkv_execution_format"] == "ExecW8A8RowwiseSymmetric",
        "W6 manifest must keep attention at W8",
    )
    expect(
        layers[0]["int8_ffn_execution_format"]
        == ("ExecW4A8RowwiseSymmetric" if manifest else "MixedW4W8A8RowwiseSymmetric"),
        "W6 manifest did not select the expected FFN execution format",
    )


def main() -> int:
    if len(sys.argv) != 3:
        print(
            "usage: cuda_session_w6_policy_manifest_smoke.py <cubulate> <model.gguf>",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    cache = model.with_suffix(".w6_policy_manifest.nxi8")
    policy = model.with_suffix(".w6_policy_manifest.txt")
    cache.unlink(missing_ok=True)
    policy.unlink(missing_ok=True)
    write_session_token_standard_block_logits_fixture(model)

    try:
        cache_payload = run_json(
            [
                binary,
                "int8-repack-cache-build",
                str(model),
                str(cache),
                "--cuda-session-tensors",
                "--layer-start",
                "0",
                "--layer-count",
                "1",
                "--json",
            ]
        )
        expect(cache_payload["cache_ready"] is True, "cache build failed")

        default_payload = run_json(decode_command(binary, model, cache, None))
        assert_w6_policy(default_payload, manifest=False, policy=None)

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
        manifest_payload = run_json(decode_command(binary, model, cache, policy))
        assert_w6_policy(manifest_payload, manifest=True, policy=policy)
        expect(
            numeric(manifest_payload, "runner_cached_int8_weight_total_bytes")
            < numeric(default_payload, "runner_cached_int8_weight_total_bytes"),
            "all-W4 FFN manifest did not reduce cached execution bytes",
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
        print(f"CUDA W6 policy manifest smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
