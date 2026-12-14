#!/usr/bin/env python3

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import int8_session_token_standard_block_logits_smoke
import session_token_ffn_block_smoke


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def numeric(payload: dict[str, object], field: str) -> int:
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return int(value)
    raise AssertionError(f"expected numeric field {field}")


def run_json(command: list[str]) -> dict[str, object]:
    completed = subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    payload = json.loads(completed.stdout)
    expect(isinstance(payload, dict), "JSON root must be an object")
    expect(completed.stderr == "", completed.stderr)
    return payload


def f32_payload(values: list[float]) -> bytes:
    return int8_session_token_standard_block_logits_smoke.f32_payload(values)


def sparse_row_major(rows: int, cols: int, entries: list[tuple[int, int, float]]) -> list[float]:
    return int8_session_token_standard_block_logits_smoke.sparse_row_major(rows, cols, entries)


def write_fixture(path: Path, alignment: int = 64) -> None:
    hidden = 64
    q_size = 16
    kv_size = 8
    intermediate = 8
    vocab = 16
    layer_count = 2
    tokens = [
        "<s>",
        "</s>",
        "h",
        "e",
        "l",
        "o",
        "he",
        "hel",
        "hell",
        "hello",
        "\u0120",
    ]
    merges = ["h e", "he l", "hel l", "hell o"]

    embedding_entries: list[tuple[int, int, float]] = []
    for index, value in enumerate(
        [0.02, -0.01, 0.005, -0.0025, 0.00125, -0.000625, 0.0003125, -0.00015625]
    ):
        embedding_entries.append((0, index, value))
    for index, value in enumerate(
        [-0.018, 0.009, -0.0045, 0.00225, -0.001125, 0.0005625, -0.00028125, 0.000140625]
    ):
        embedding_entries.append((1, index, value))
    for index, value in enumerate(
        [0.032, -0.016, 0.008, -0.004, 0.002, -0.001, 0.0005, -0.00025]
    ):
        embedding_entries.append((9, index, value))

    tensors: list[tuple[str, int, list[int], bytes]] = [
        (
            "token_embd.weight",
            0,
            [hidden, vocab],
            f32_payload(sparse_row_major(vocab, hidden, embedding_entries)),
        )
    ]

    for layer_index, layer_scale in enumerate((1.0, 0.625)):
        prefix = f"blk.{layer_index}."
        q_entries = [
            (
                row,
                row % 8,
                layer_scale * [0.8, -0.7, 0.6, -0.5, 0.4, -0.3, 0.2, -0.1][row % 8],
            )
            for row in range(q_size)
        ]
        k_entries = [
            (row, row, layer_scale * [0.9, -0.8, 0.7, -0.6, 0.5, -0.4, 0.3, -0.2][row])
            for row in range(kv_size)
        ]
        v_entries = [(row, row, layer_scale * (0.01 + row * 0.002)) for row in range(kv_size)]
        attention_output_entries = [(row, row, layer_scale * 0.05) for row in range(q_size)]
        gate_entries = [
            (row, row, layer_scale * (0.04 + row * 0.005)) for row in range(intermediate)
        ]
        up_entries = [
            (row, row, layer_scale * (0.03 + row * 0.004)) for row in range(intermediate)
        ]
        down_entries = [
            (row, row, layer_scale * (0.02 + row * 0.003)) for row in range(intermediate)
        ]
        tensors.extend(
            [
                (f"{prefix}attn_norm.weight", 0, [hidden], f32_payload([1.0] * hidden)),
                (
                    f"{prefix}ffn_norm.weight",
                    0,
                    [hidden],
                    f32_payload([1.0 + ((i + layer_index) % 7) * 0.03125 for i in range(hidden)]),
                ),
                (
                    f"{prefix}attn_q.weight",
                    0,
                    [hidden, q_size],
                    f32_payload(sparse_row_major(q_size, hidden, q_entries)),
                ),
                (
                    f"{prefix}attn_k.weight",
                    0,
                    [hidden, kv_size],
                    f32_payload(sparse_row_major(kv_size, hidden, k_entries)),
                ),
                (
                    f"{prefix}attn_v.weight",
                    0,
                    [hidden, kv_size],
                    f32_payload(sparse_row_major(kv_size, hidden, v_entries)),
                ),
                (
                    f"{prefix}attn_output.weight",
                    0,
                    [q_size, hidden],
                    f32_payload(sparse_row_major(hidden, q_size, attention_output_entries)),
                ),
                (
                    f"{prefix}ffn_gate.weight",
                    0,
                    [hidden, intermediate],
                    f32_payload(sparse_row_major(intermediate, hidden, gate_entries)),
                ),
                (
                    f"{prefix}ffn_up.weight",
                    0,
                    [hidden, intermediate],
                    f32_payload(sparse_row_major(intermediate, hidden, up_entries)),
                ),
                (
                    f"{prefix}ffn_down.weight",
                    0,
                    [intermediate, hidden],
                    f32_payload(sparse_row_major(hidden, intermediate, down_entries)),
                ),
            ]
        )

    output_entries = [(row, row, 0.025 + row * 0.003) for row in range(8)]
    tensors.append(
        (
            "output.weight",
            0,
            [hidden, vocab],
            f32_payload(sparse_row_major(vocab, hidden, output_entries)),
        )
    )
    tensors.append(
        (
            "debug_extra.weight",
            0,
            [hidden, 4],
            f32_payload(
                sparse_row_major(
                    4,
                    hidden,
                    [(0, 0, 0.125), (1, 1, -0.25), (2, 2, 0.375), (3, 3, -0.5)],
                )
            ),
        )
    )

    metadata_count = 17
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, len(tensors), metadata_count))
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "general.architecture", 8, "lfm2")
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "general.alignment", 4, alignment)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "general.context_length", 4, 4096)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "lfm2.block_count", 4, layer_count)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "lfm2.context_length", 4, 4096)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "lfm2.embedding_length", 4, q_size)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "lfm2.attention.head_count", 4, 4)
        session_token_ffn_block_smoke.write_i32_array_metadata(
            handle, "lfm2.attention.head_count_kv", [2, 2]
        )
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "tokenizer.ggml.model", 8, "gpt2")
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "tokenizer.ggml.type", 8, "bpe")
        session_token_ffn_block_smoke.write_string_array_metadata(handle, "tokenizer.ggml.tokens", tokens)
        session_token_ffn_block_smoke.write_string_array_metadata(handle, "tokenizer.ggml.merges", merges)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "tokenizer.ggml.bos_token_id", 4, 0)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "tokenizer.ggml.eos_token_id", 4, 1)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "tokenizer.ggml.unk_token_id", 4, 0)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "tokenizer.ggml.pad_token_id", 4, 3)
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "tokenizer.chat_template", 8, "{{ bos_token }}{{ messages }}"
        )

        offset = 0
        for name, ggml_type, dims, payload in tensors:
            session_token_ffn_block_smoke.write_tensor_info(handle, name, ggml_type, dims, offset)
            offset += len(payload)

        session_token_ffn_block_smoke.write_padding(handle, alignment)
        for _, _, _, payload in tensors:
            handle.write(payload)


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: run_cpu_int8_preview_autocache_targeted_build_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    cache_path = fixture.with_suffix(".nxi8")
    cache_path.unlink(missing_ok=True)
    write_fixture(fixture)

    command = [
        str(binary),
        "run",
        str(fixture),
        *extra_args,
        "--runtime-session",
        "cpu-int8-preview",
        "--int8-repack-cache",
        "auto",
        "--int8-repack-cache-create-if-missing",
        "--no-reference-parity",
        "--prompt",
        "hello",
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
        "--json",
    ]

    first = run_json(command)
    expect(first["runtime_session_backend"] == "cpu-int8-preview", "unexpected backend")
    expect(first["decode_ready"] is True, "expected first run completion")
    expect(first["passed"] is True, "expected first run pass")
    expect(first["persisted_int8_repack_cache_loaded"] is True, "expected attached cache")
    expect(numeric(first, "persisted_int8_repack_cache_version") == 3, "unexpected cache version")
    expect(
        first["persisted_int8_repack_cache_selection_kind"] == "cpu_int8_preview_layer_range",
        "unexpected first-run attached cache selection kind",
    )
    expect(
        first["persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected"] is True,
        "expected first-run preview selection metadata",
    )
    expect(
        numeric(first, "persisted_int8_repack_cache_selection_layer_start") == 0,
        "unexpected first-run attached layer start",
    )
    expect(
        numeric(first, "persisted_int8_repack_cache_selection_layer_count") == 2,
        "unexpected first-run attached layer count",
    )
    expect(
        numeric(first, "persisted_int8_repack_cache_selection_layer_end_exclusive") == 2,
        "unexpected first-run attached layer end",
    )
    expect(first["persisted_int8_repack_cache_created"] is True, "first run should create cache")
    expect(
        first["persisted_int8_repack_cache_created_path"] == str(cache_path),
        "unexpected created cache path",
    )
    expect(
        first["persisted_int8_repack_cache_created_cpu_int8_preview_tensors_selected"] is True,
        "expected runtime-aware targeted cache build",
    )
    expect(
        numeric(first, "persisted_int8_repack_cache_created_selection_layer_start") == 0,
        "unexpected selection layer start",
    )
    expect(
        numeric(first, "persisted_int8_repack_cache_created_selection_layer_count") == 2,
        "unexpected selection layer count",
    )
    expect(
        numeric(first, "persisted_int8_repack_cache_created_selection_layer_end_exclusive") == 2,
        "unexpected selection layer end",
    )
    expect(
        numeric(first, "persisted_int8_repack_cache_created_tensor_count") == 16,
        "targeted preview cache should exclude extra repackable tensors",
    )
    expect(
        numeric(first, "persisted_int8_repack_cache_created_bytes") > 0,
        "expected non-empty cache",
    )
    expect(
        numeric(first, "execution_weight_tensor_count") == 16,
        "unexpected execution tensor count",
    )
    expect(
        numeric(first, "execution_cache_backed_tensor_count") == 16,
        "expected full execution cache coverage",
    )
    expect(
        numeric(first, "encoded_execution_int8_weight_tensor_read_count") == 0,
        "first run should execute from attached cache",
    )
    expect(
        numeric(first, "persisted_int8_repack_cache_hit_count") == 16,
        "unexpected cache hit count",
    )

    inspect = run_json(
        [
            str(binary),
            "int8-repack-cache-inspect",
            str(cache_path),
            *extra_args,
            "--json",
        ]
    )
    expect(inspect["cache_ready"] is True, "cache inspect must succeed")
    expect(numeric(inspect, "tensor_count") == 16, "unexpected cache tensor count")
    expect(
        "debug_extra.weight" not in [tensor["name"] for tensor in inspect["tensors"]],
        "targeted cache should not persist unused extra tensors",
    )

    second = run_json(command)
    expect(second["decode_ready"] is True, "expected second run completion")
    expect(second["passed"] is True, "expected second run pass")
    expect(second["persisted_int8_repack_cache_loaded"] is True, "second run should attach cache")
    expect(numeric(second, "persisted_int8_repack_cache_version") == 3, "unexpected reused cache version")
    expect(
        second["persisted_int8_repack_cache_selection_kind"] == "cpu_int8_preview_layer_range",
        "unexpected reused cache selection kind",
    )
    expect(
        second["persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected"] is True,
        "expected reused preview selection metadata",
    )
    expect(
        numeric(second, "persisted_int8_repack_cache_selection_layer_start") == 0,
        "unexpected reused cache layer start",
    )
    expect(
        numeric(second, "persisted_int8_repack_cache_selection_layer_count") == 2,
        "unexpected reused cache layer count",
    )
    expect(
        numeric(second, "persisted_int8_repack_cache_selection_layer_end_exclusive") == 2,
        "unexpected reused cache layer end",
    )
    expect(
        second["persisted_int8_repack_cache_created"] is False,
        "second run should reuse cache",
    )
    expect(
        numeric(second, "persisted_int8_repack_cache_tensor_count") == 16,
        "unexpected reused cache tensor count",
    )
    expect(
        numeric(second, "persisted_int8_repack_cache_hit_count") == 16,
        "unexpected reused cache hit count",
    )
    expect(
        numeric(second, "encoded_execution_int8_weight_tensor_read_count") == 0,
        "second run should avoid GGUF execution reads",
    )

    cache_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(
            f"run cpu int8 preview autocache targeted build smoke failed: {error}",
            file=sys.stderr,
        )
        raise SystemExit(1)
