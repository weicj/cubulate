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


def run_json(command: list[str]) -> dict:
    result = subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout.rstrip(), file=sys.stderr)
        if result.stderr:
            print(result.stderr.rstrip(), file=sys.stderr)
        raise RuntimeError(f"command failed: {result.returncode}")
    return json.loads(result.stdout)


def run_failure(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def decode_layers(payload: dict) -> list[dict]:
    layers = [layer for step in payload["steps"] for layer in step["layers"]]
    expect(len(layers) == payload["generated_token_count"], "unexpected decode layer count")
    return layers


def main() -> int:
    if len(sys.argv) != 3:
        print(
            "usage: cuda_session_int8_kv_attention_graph_smoke.py <cubulate> <model.gguf>",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    cache = model.with_suffix(".nxi8")
    cache.unlink(missing_ok=True)
    write_session_token_standard_block_logits_fixture(model)
    try:
        cache_build = run_json(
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
        expect(cache_build["cache_ready"] is True, "expected INT8 execution cache")

        base = [
            binary,
            "cuda-session-greedy-decode-int8-ffn",
            str(model),
            "--prompt",
            "hello",
            "--context-length",
            "128",
            "--bytes-per-element",
            "1",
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
            "80",
            "--no-eos-stop",
            "--int8-repack-cache",
            str(cache),
            "--require-no-execution-gguf-read",
        ]
        enabled = run_json([*base, "--int8-kv-attention-graph"])
        default = run_json(base)
        disabled = run_json([*base, "--no-int8-kv-attention-graph"])

        expect(enabled["int8_kv_attention_graph_requested"] is True, "graph should be requested")
        expect(
            default["int8_kv_attention_graph_requested"] is False,
            "INT8 KV graph must remain opt-in",
        )
        expect(
            disabled["int8_kv_attention_graph_requested"] is False,
            "disabled graph request was not recorded",
        )
        expect(
            enabled["generated_token_ids"] == disabled["generated_token_ids"],
            "INT8 KV graph changed generated token IDs",
        )
        expect(
            enabled["generated_token_ids"] == default["generated_token_ids"],
            "default INT8 KV path changed generated token IDs",
        )
        expect(enabled["execution_gguf_fallback_tensor_count"] == 0, "unexpected GGUF fallback")
        expect(
            enabled["execution_weights_fully_cache_backed"] is True,
            "expected fully cache-backed graph execution",
        )

        enabled_layers = decode_layers(enabled)
        default_layers = decode_layers(default)
        disabled_layers = decode_layers(disabled)
        graph_layers = [
            layer for layer in enabled_layers if layer["int8_kv_attention_graph_used"]
        ]
        expect(graph_layers, "INT8 KV graph never activated")
        expect(
            all(layer["visible_context_length"] > 64 for layer in graph_layers),
            "INT8 KV graph activated below the bounded threshold",
        )
        expect(
            all(
                layer["int8_kv_attention_graph_context_capacity"] == 128
                for layer in graph_layers
            ),
            "unexpected INT8 KV graph context bucket",
        )
        expect(
            all(
                not layer["int8_kv_attention_graph_used"]
                for layer in enabled_layers
                if layer["visible_context_length"] <= 64
            ),
            "short-context fused path unexpectedly used the graph",
        )
        expect(
            all(
                layer["attention_softmax_values_int8_fused"]
                for layer in enabled_layers
                if layer["visible_context_length"] <= 64
            ),
            "short-context INT8 fused path regressed",
        )
        expect(
            all(
                not layer["int8_kv_attention_graph_used"]
                for layer in default_layers
            ),
            "default INT8 KV graph was unexpectedly used",
        )
        expect(
            all(
                not layer["int8_kv_attention_graph_used"]
                for layer in disabled_layers
            ),
            "disabled INT8 KV graph was still used",
        )
        conflict = run_failure(
            [
                *base,
                "--int8-kv-attention-graph",
                "--no-int8-kv-attention-graph",
            ]
        )
        expect(conflict.returncode != 0, "conflicting INT8 KV graph options should fail")
        expect("conflict" in conflict.stderr.lower(), conflict.stderr)
    finally:
        cache.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"CUDA session INT8 KV attention graph smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
