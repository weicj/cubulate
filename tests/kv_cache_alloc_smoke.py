#!/usr/bin/env python3
import json
import subprocess
import sys
from pathlib import Path

import session_token_standard_block_logits_smoke


def expect(condition, message):
    if not condition:
        raise RuntimeError(message)


def numeric(payload, field):
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return value
    raise RuntimeError(f"expected numeric {field}")


def option_value(args: list[str], flag: str, fallback: str) -> str:
    if flag not in args:
        return fallback
    index = args.index(flag)
    if index + 1 >= len(args):
        raise RuntimeError(f"{flag} requires a value")
    return args[index + 1]


def main():
    if len(sys.argv) < 3:
        print("usage: kv_cache_alloc_smoke.py <cubulate> <model.gguf> [args...]", file=sys.stderr)
        return 2

    binary = sys.argv[1]
    model = sys.argv[2]
    extra_args = sys.argv[3:]
    write_standard_block_fixture = "--write-standard-block-fixture" in extra_args
    if write_standard_block_fixture:
        extra_args = [arg for arg in extra_args if arg != "--write-standard-block-fixture"]
        session_token_standard_block_logits_smoke.write_session_token_standard_block_logits_fixture(
            Path(model), vocab=32
        )
    expected_architecture = option_value(extra_args, "--expect-architecture", "llama")
    expected_layer_count = int(option_value(extra_args, "--expect-layer-count", "2"))
    expected_context_length = int(option_value(extra_args, "--expect-context-length", "128"))
    expected_model_context_length = int(
        option_value(extra_args, "--expect-model-context-length", "4096")
    )
    expected_bytes_per_element = int(option_value(extra_args, "--expect-bytes-per-element", "2"))
    expected_kv_head_count_total = int(
        option_value(extra_args, "--expect-kv-head-count-total", "24")
    )
    expected_key_bytes_total = int(option_value(extra_args, "--expect-key-bytes-total", "393216"))
    expected_value_bytes_total = int(
        option_value(extra_args, "--expect-value-bytes-total", "393216")
    )
    expected_kv_bytes_total = int(option_value(extra_args, "--expect-kv-bytes-total", "786432"))
    expected_layer_entry_count = int(
        option_value(extra_args, "--expect-layer-entry-count", str(expected_layer_count))
    )
    for flag in (
        "--expect-architecture",
        "--expect-layer-count",
        "--expect-context-length",
        "--expect-model-context-length",
        "--expect-bytes-per-element",
        "--expect-kv-head-count-total",
        "--expect-key-bytes-total",
        "--expect-value-bytes-total",
        "--expect-kv-bytes-total",
        "--expect-layer-entry-count",
    ):
        if flag in extra_args:
            index = extra_args.index(flag)
            del extra_args[index : index + 2]
    result = subprocess.run(
        [binary, "cuda-kv-alloc", model, *extra_args],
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
        return result.returncode

    payload = json.loads(result.stdout)
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected cuda_built=true")
    expect(payload["allocated"] is True, "expected allocated=true")
    expect(Path(payload["file"]).resolve() == Path(model).resolve(), "unexpected file path")
    expect(payload["architecture"] == expected_architecture, "unexpected fixture architecture")
    expect(numeric(payload, "layer_count") == expected_layer_count, "unexpected layer_count")
    expect(
        numeric(payload, "context_length") == expected_context_length,
        "unexpected context_length",
    )
    expect(
        numeric(payload, "model_context_length") == expected_model_context_length,
        "unexpected model_context_length",
    )
    expect(
        numeric(payload, "bytes_per_element") == expected_bytes_per_element,
        "unexpected bytes_per_element",
    )
    expect(
        numeric(payload, "kv_head_count_total") == expected_kv_head_count_total,
        "unexpected kv_head_count_total",
    )
    expect(numeric(payload, "key_bytes_total") == expected_key_bytes_total, "unexpected key_bytes_total")
    expect(
        numeric(payload, "value_bytes_total") == expected_value_bytes_total,
        "unexpected value_bytes_total",
    )
    expect(numeric(payload, "kv_bytes_total") == expected_kv_bytes_total, "unexpected kv_bytes_total")
    expect(numeric(payload, "allocation_wall_ms") >= 0, "allocation_wall_ms must be non-negative")
    layers = payload.get("layers")
    expect(isinstance(layers, list) and len(layers) == expected_layer_entry_count, "unexpected layer list")
    for index, layer in enumerate(layers):
        expect(
            layer["key_buffer_bytes"] == layer["key_bytes"],
            f"layer {index} key buffer mismatch",
        )
        expect(
            layer["value_buffer_bytes"] == layer["value_bytes"],
            f"layer {index} value buffer mismatch",
        )
    expect(payload["inference_ready"] is False, "inference_ready must remain false")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"KV cache allocation smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
