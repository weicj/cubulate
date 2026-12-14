#!/usr/bin/env python3
"""Real-model Qwen3.5 single-head MTP regression check.

This test is intentionally invoked explicitly because the model, sidecar and
repack cache are too large for the fixture-only CTest suite.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def run_json(command: list[str]) -> dict[str, object]:
    completed = subprocess.run(command, check=True, text=True, capture_output=True)
    if completed.stderr:
        raise RuntimeError(f"unexpected stderr: {completed.stderr}")
    payload = json.loads(completed.stdout)
    if not isinstance(payload, dict):
        raise RuntimeError("decode output must be a JSON object")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("mtp_model", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--prompt", default="The quick brown fox jumps over the lazy dog.")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--mtp-draft-length", type=int, default=4)
    parser.add_argument("--context-length", type=int, default=256)
    args = parser.parse_args()

    common = [
        str(args.model),
        "--prompt",
        args.prompt,
        "--device",
        "0",
        "--context-length",
        str(args.context_length),
        "--bytes-per-element",
        "2",
        "--gpu-budget-bytes",
        "9000000000",
        "--staging-bytes",
        "1000000000",
        "--int8-repack-cache",
        str(args.cache),
        "--require-no-execution-gguf-read",
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--layer-count",
        "auto",
        "--json",
    ]
    off = run_json([str(args.binary), "cuda-session-greedy-decode", *common])
    on = run_json(
        [
            str(args.binary),
            "cuda-session-greedy-decode",
            *common,
            "--mtp-model",
            str(args.mtp_model),
            "--use-mtp",
            "--mtp-draft-length",
            str(args.mtp_draft_length),
        ]
    )

    if on.get("layer_count") != 32:
        raise RuntimeError(f"MTP test must use all 32 target layers: {on.get('layer_count')}")
    if on.get("generated_token_ids") != off.get("generated_token_ids"):
        raise RuntimeError("MTP on/off generated token IDs differ")
    drafts = int(on.get("mtp_draft_token_count", 0))
    accepted = int(on.get("mtp_accepted_token_count", 0))
    if drafts <= 0 or accepted <= 0 or accepted > drafts:
        raise RuntimeError(f"invalid MTP acceptance: {accepted}/{drafts}")
    if float(on.get("mtp_acceptance_rate", 0.0)) <= 0.0:
        raise RuntimeError("MTP acceptance rate must be positive")

    int8_kv_common = list(common)
    bytes_index = int8_kv_common.index("--bytes-per-element") + 1
    int8_kv_common[bytes_index] = "1"
    rejected = subprocess.run(
        [
            str(args.binary),
            "cuda-session-greedy-decode",
            *int8_kv_common,
            "--mtp-model",
            str(args.mtp_model),
            "--use-mtp",
        ],
        check=False,
        text=True,
        capture_output=True,
    )
    error_text = f"{rejected.stdout}\n{rejected.stderr}"
    if rejected.returncode == 0 or "requires an FP16 target KV cache" not in error_text:
        raise RuntimeError("INT8-KV MTP must be rejected explicitly")

    print(
        json.dumps(
            {
                "layer_count": on["layer_count"],
                "generated_token_ids_equal": True,
                "mtp_draft_token_count": drafts,
                "mtp_accepted_token_count": accepted,
                "mtp_acceptance_rate": on["mtp_acceptance_rate"],
                "decode_wall_ms": on.get("decode_wall_ms"),
                "mtp_verify_wall_ms": on.get("mtp_verify_wall_ms"),
                "mtp_draft_wall_ms": on.get("mtp_draft_wall_ms"),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
