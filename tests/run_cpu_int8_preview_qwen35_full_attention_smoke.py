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
    head_count = 4
    kv_head_count = 2
    head_dim = hidden // head_count
    q_effective_rows = head_count * head_dim
    q_packed_rows = q_effective_rows * 2
    kv_rows = kv_head_count * head_dim
    intermediate = 8
    vocab = 16
    layer_count = 4
    full_attention_interval = 4
    hybrid_qkv_rows = 96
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

    for layer_index, layer_scale in enumerate((1.0, 0.875, 0.75)):
        qkv_entries = [
            (
                row,
                (row + layer_index) % 8,
                layer_scale * [0.08, -0.07, 0.06, -0.05, 0.04, -0.03, 0.02, -0.01][row % 8],
            )
            for row in range(hybrid_qkv_rows)
        ]
        tensors.append(
            (
                f"blk.{layer_index}.attn_qkv.weight",
                0,
                [hidden, hybrid_qkv_rows],
                f32_payload(sparse_row_major(hybrid_qkv_rows, hidden, qkv_entries)),
            )
        )

    q_entries = [
        (row, row % 8, [0.11, -0.1, 0.09, -0.08, 0.07, -0.06, 0.05, -0.04][row % 8])
        for row in range(q_effective_rows)
    ]
    q_gate_entries = [
        (
            row + q_effective_rows,
            (row + 1) % 8,
            [0.18, -0.16, 0.14, -0.12, 0.1, -0.08, 0.06, -0.04][row % 8],
        )
        for row in range(q_effective_rows)
    ]
    k_entries = [
        (row, row % 8, [0.13, -0.12, 0.11, -0.1, 0.09, -0.08, 0.07, -0.06][row % 8])
        for row in range(kv_rows)
    ]
    v_entries = [(row, row % 8, 0.015 + row * 0.0015) for row in range(kv_rows)]
    attention_output_entries = [(row, row, 0.05 + (row % 4) * 0.005) for row in range(hidden)]
    gate_entries = [(row, row, 0.045 + row * 0.004) for row in range(intermediate)]
    up_entries = [(row, row, 0.035 + row * 0.0035) for row in range(intermediate)]
    down_entries = [(row, row, 0.025 + row * 0.0025) for row in range(intermediate)]
    tensors.extend(
        [
            ("blk.3.attn_norm.weight", 0, [hidden], f32_payload([1.0] * hidden)),
            (
                "blk.3.post_attention_norm.weight",
                0,
                [hidden],
                f32_payload([1.0 + (i % 5) * 0.03125 for i in range(hidden)]),
            ),
            (
                "blk.3.attn_q_norm.weight",
                0,
                [head_dim],
                f32_payload([1.0 + i * 0.0625 for i in range(head_dim)]),
            ),
            (
                "blk.3.attn_k_norm.weight",
                0,
                [head_dim],
                f32_payload([1.0 + ((i + 1) % 4) * 0.0625 for i in range(head_dim)]),
            ),
            (
                "blk.3.attn_q.weight",
                0,
                [hidden, q_packed_rows],
                f32_payload(sparse_row_major(q_packed_rows, hidden, [*q_entries, *q_gate_entries])),
            ),
            (
                "blk.3.attn_k.weight",
                0,
                [hidden, kv_rows],
                f32_payload(sparse_row_major(kv_rows, hidden, k_entries)),
            ),
            (
                "blk.3.attn_v.weight",
                0,
                [hidden, kv_rows],
                f32_payload(sparse_row_major(kv_rows, hidden, v_entries)),
            ),
            (
                "blk.3.attn_output.weight",
                0,
                [q_effective_rows, hidden],
                f32_payload(sparse_row_major(hidden, q_effective_rows, attention_output_entries)),
            ),
            (
                "blk.3.ffn_gate.weight",
                0,
                [hidden, intermediate],
                f32_payload(sparse_row_major(intermediate, hidden, gate_entries)),
            ),
            (
                "blk.3.ffn_up.weight",
                0,
                [hidden, intermediate],
                f32_payload(sparse_row_major(intermediate, hidden, up_entries)),
            ),
            (
                "blk.3.ffn_down.weight",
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

    metadata_count = 18
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, len(tensors), metadata_count))
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "general.architecture", 8, "qwen35"
        )
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "general.alignment", 4, alignment)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "general.context_length", 4, 4096)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "qwen35.block_count", 4, layer_count)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "qwen35.context_length", 4, 4096)
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "qwen35.embedding_length", 4, hidden
        )
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "qwen35.attention.head_count", 4, head_count
        )
        session_token_ffn_block_smoke.write_i32_array_metadata(
            handle, "qwen35.attention.head_count_kv", [0, 0, 0, kv_head_count]
        )
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "qwen35.full_attention_interval", 4, full_attention_interval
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
            "usage: run_cpu_int8_preview_qwen35_full_attention_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    cache_path = fixture.with_suffix(".nxi8")
    cache_path.unlink(missing_ok=True)
    write_fixture(fixture)

    kv_plan = run_json(
        [
            str(binary),
            "kv-plan",
            str(fixture),
            "--context-length",
            "4",
            "--bytes-per-element",
            "4",
            "--json",
        ]
    )
    expect(kv_plan["architecture"] == "qwen35", "unexpected architecture")
    expect(kv_plan["plan_ready"] is True, "kv-plan should succeed")
    expect(kv_plan["layer_count"] == 4, "unexpected layer count")
    expect(kv_plan["head_count"] == 4, "unexpected head count")
    expect(kv_plan["head_dim"] == 16, "unexpected head dimension")
    expect(kv_plan["kv_head_count_per_layer"] == [0, 0, 0, 2], "unexpected KV head map")
    expect(kv_plan["layers"][0]["kv_head_count"] == 0, "hybrid layer 0 should have no KV")
    expect(kv_plan["layers"][1]["total_bytes"] == 0, "hybrid layer 1 should have no KV bytes")
    expect(kv_plan["layers"][2]["value_bytes"] == 0, "hybrid layer 2 should have no value bytes")
    expect(kv_plan["layers"][3]["kv_head_count"] == 2, "full-attention layer should keep KV")
    expect(kv_plan["layers"][3]["total_bytes"] == 1024, "unexpected layer 3 KV bytes")

    payload = run_json(
        [
            str(binary),
            "run",
            str(fixture),
            *extra_args,
            "--runtime-session",
            "cpu-int8-preview",
            "--int8-repack-cache",
            str(cache_path),
            "--int8-repack-cache-create-if-missing",
            "--prompt",
            "hello",
            "--add-bos",
            "--add-eos",
            "--layer-start",
            "3",
            "--layer-count",
            "1",
            "--context-length",
            "4",
            "--prompt-token-index",
            "1",
            "--max-new-tokens",
            "2",
            "--json",
        ]
    )

    expect(payload["runtime_session_backend"] == "cpu-int8-preview", "unexpected backend")
    expect(payload["architecture"] == "qwen35", "unexpected architecture")
    expect(payload["session_prepared"] is True, "expected prepared preview session")
    expect(payload["decode_ready"] is True, "expected decode readiness")
    expect(payload["execution_completed"] is True, "expected completed execution")
    expect(payload["inference_ready"] is False, "must not claim full inference")
    expect(payload["execution_preview"] is True, "expected preview boundary")
    expect(payload["full_model_inference"] is False, "preview must not claim full inference")
    expect(payload["reference_parity_enabled"] is True, "expected parity-enabled default path")
    expect(payload["reference_parity_checked"] is True, "expected parity checks")
    expect(payload["token_ids"] == [0, 9, 1], "unexpected token ids")
    expect(payload["generated_token_count"] == 2, "unexpected generated token count")
    expect(payload["step_count"] == 2, "unexpected step count")
    expect(payload["layer_start"] == 3, "unexpected layer start")
    expect(payload["layer_count"] == 1, "unexpected layer count")
    expect(payload["layer_end_exclusive"] == 4, "unexpected layer end")
    expect(payload["hidden_size"] == 64, "unexpected hidden size")
    expect(payload["prefill_step_count"] == 2, "unexpected prefill step count")
    expect(
        numeric(payload, "prefill_score_active_step_count") > 0,
        "packed Q||gate path should activate attention scores",
    )
    expect(numeric(payload, "prefill_key_cache_value_count") > 0, "expected non-empty KV cache")
    expect(payload["mismatch_count"] == 0, "unexpected total mismatch count")
    expect(payload["prefill_mismatch_count"] == 0, "unexpected prefill mismatch count")
    expect(payload["decode_mismatch_count"] == 0, "unexpected decode mismatch count")
    expect(payload["passed"] is True, "expected command pass")
    expect(payload["persisted_int8_repack_cache_loaded"] is True, "expected attached cache")
    expect(
        payload["persisted_int8_repack_cache_selection_kind"] == "cpu_int8_preview_layer_range",
        "expected runtime-aware targeted cache selection",
    )
    expect(
        payload["persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected"] is True,
        "expected preview selection metadata",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_selection_layer_start") == 3,
        "unexpected attached cache layer start",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_selection_layer_count") == 1,
        "unexpected attached cache layer count",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_selection_layer_end_exclusive") == 4,
        "unexpected attached cache layer end",
    )
    expect(payload["persisted_int8_repack_cache_created"] is True, "first run should create cache")
    expect(
        payload["persisted_int8_repack_cache_created_cpu_int8_preview_tensors_selected"] is True,
        "expected runtime-aware cache build",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_created_selection_layer_start") == 3,
        "unexpected created cache layer start",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_created_selection_layer_count") == 1,
        "unexpected created cache layer count",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_created_selection_layer_end_exclusive") == 4,
        "unexpected created cache layer end",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_created_tensor_count") == 9,
        "targeted cache should contain only embedding/output plus layer-3 execution weights",
    )
    expect(
        numeric(payload, "execution_weight_tensor_count") == 9,
        "unexpected execution weight tensor count",
    )
    expect(
        numeric(payload, "execution_cache_backed_tensor_count") == 9,
        "expected full cache coverage for selected weights",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_hit_count") == 9,
        "unexpected persisted cache hit count",
    )
    expect(
        numeric(payload, "int8_weight_cache_hit_count") == 9,
        "unexpected execution weight cache hits",
    )
    expect(
        numeric(payload, "int8_weight_cache_miss_count") == 0,
        "unexpected execution weight cache misses",
    )
    expect(
        numeric(payload, "reference_int8_weight_cache_hit_count") == 0,
        "unexpected reference cache hits",
    )
    expect(
        numeric(payload, "reference_int8_weight_cache_miss_count") == 9,
        "unexpected reference cache misses",
    )
    expect(
        numeric(payload, "encoded_execution_int8_weight_tensor_read_count") == 0,
        "execution path should consume cached weights",
    )
    expect(
        numeric(payload, "encoded_reference_int8_weight_tensor_read_count") == 9,
        "reference path should still materialize GGUF INT8 tensors",
    )
    expect(
        numeric(payload, "encoded_f32_tensor_read_count") == 4,
        "expected attn norm, post_attention_norm, q_norm, and k_norm reads",
    )
    expect(
        numeric(payload, "cached_f32_tensor_count") == 4,
        "unexpected cached F32 tensor count",
    )

    inspect = run_json(
        [
            str(binary),
            "int8-repack-cache-inspect",
            str(cache_path),
            "--json",
        ]
    )
    expect(inspect["cache_ready"] is True, "cache inspect must succeed")
    expect(numeric(inspect, "tensor_count") == 9, "unexpected targeted cache tensor count")
    tensor_names = [tensor["name"] for tensor in inspect["tensors"]]
    expect(
        "blk.0.attn_qkv.weight" not in tensor_names
        and "blk.1.attn_qkv.weight" not in tensor_names
        and "blk.2.attn_qkv.weight" not in tensor_names,
        "targeted cache should exclude qwen35 hybrid-layer QKV stubs",
    )
    expect("blk.3.attn_q.weight" in tensor_names, "targeted cache should include packed Q||gate")
    expect(
        "blk.3.post_attention_norm.weight" not in tensor_names,
        "F32 norm fallback tensors must not be persisted as INT8 weights",
    )

    cache_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"run cpu int8 preview qwen35 full attention smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
