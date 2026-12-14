#!/usr/bin/env python3
"""Small real-model W8A8 quality regression for the CUDA ``run`` entrypoint.

The test intentionally uses natural-language prompts and the model's ChatML
framing. It is separate from throughput probes, which use raw repeated text.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def run(binary: Path, model: Path, cache: Path, prompt: str, max_tokens: int) -> dict:
    command = [
        str(binary),
        "run",
        str(model),
        "--prompt",
        prompt,
        "--chat-template",
        "auto",
        "--device",
        "0",
        "--context-length",
        "1024",
        "--bytes-per-element",
        "2",
        "--gpu-budget-bytes",
        "9000000000",
        "--staging-bytes",
        "1000000000",
        "--int8-repack-cache",
        str(cache),
        "--require-no-execution-gguf-read",
        "--max-new-tokens",
        str(max_tokens),
        "--json",
    ]
    completed = subprocess.run(command, check=True, text=True, capture_output=True, timeout=180)
    payload = json.loads(completed.stdout)
    if not isinstance(payload, dict):
        raise RuntimeError("decode result is not an object")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()

    cases = [
        ("What is the capital of France? Answer in one word.", "Paris", 256),
        ("What is 2 + 2? Answer with the number only.", "4", 256),
        ("What is the chemical symbol for water? Answer with the symbol only.", "H2O", 256),
        (
            "If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? "
            "Answer yes or no.",
            "yes",
            256,
        ),
        # Qwen may emit a lengthy reasoning trace before the final integer.
        ("Compute 10 factorial. Give the exact integer.", "3628800", 768),
        ("Write Python code defining square(x) that returns x*x.", "return", 256),
    ]
    for prompt, expected, max_tokens in cases:
        first = run(args.binary, args.model, args.cache, prompt, max_tokens)
        second = run(args.binary, args.model, args.cache, prompt, max_tokens)
        if first.get("generated_token_ids") != second.get("generated_token_ids"):
            raise RuntimeError(f"non-deterministic token IDs for prompt: {prompt}")
        text = str(first.get("generated_text", ""))
        if first.get("stop_reason") != "stop_token":
            raise RuntimeError(
                f"generation did not reach a stop token for prompt: {prompt} "
                f"(reason={first.get('stop_reason')!r})"
            )
        # Do not accept an answer that appears only inside the reasoning trace.
        final_text = text.split("</think>", 1)[-1].strip()
        if "</think>" not in text or not final_text:
            raise RuntimeError(f"missing closed final answer for prompt: {prompt}")
        # Permit typographic equivalents used in otherwise correct answers.
        normalized_text = (
            final_text.lower().replace("₂", "2").replace(",", "").replace(" ", "")
        )
        normalized_expected = expected.lower().replace(",", "").replace(" ", "")
        if normalized_expected not in normalized_text:
            raise RuntimeError(f"missing expected answer {expected!r}: {text!r}")
        if first.get("token_count", 0) <= 0 or first.get("encoding_kind") != "preliminary_byte_bpe":
            raise RuntimeError("ChatML prompt was not encoded by the runtime")
        if first.get("kv_cache_precision") != "f16":
            raise RuntimeError("quality smoke must run on the certified FP16-KV path")
    print(json.dumps({"cases": len(cases), "deterministic": True, "passed": True}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
