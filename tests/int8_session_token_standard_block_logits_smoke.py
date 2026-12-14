#!/usr/bin/env python3

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import cuda_linear_smoke
import session_token_ffn_block_smoke


def f32_payload(values: list[float]) -> bytes:
    return b"".join(struct.pack("<f", value) for value in values)


def sparse_row_major(rows: int, cols: int, entries: list[tuple[int, int, float]]) -> list[float]:
    values = [0.0] * (rows * cols)
    for row, col, value in entries:
        values[row * cols + col] = value
    return values


def write_fixture(path: Path, *, score_active: bool = False, head_count: int = 4) -> None:
    hidden = 64
    q_size = 16
    kv_size = 8
    intermediate = 8
    vocab = 16
    vocab_block_repeats = hidden * vocab // 256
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
    if score_active:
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
        q_entries = [
            (row, row % 8, [0.8, -0.7, 0.6, -0.5, 0.4, -0.3, 0.2, -0.1][row % 8])
            for row in range(q_size)
        ]
        k_entries = [(row, row, [0.9, -0.8, 0.7, -0.6, 0.5, -0.4, 0.3, -0.2][row]) for row in range(kv_size)]
        v_entries = [(row, row, 0.01 + row * 0.002) for row in range(kv_size)]
        attention_output_entries = [(row, row, 0.05) for row in range(q_size)]
        gate_entries = [(row, row, 0.04 + row * 0.005) for row in range(intermediate)]
        up_entries = [(row, row, 0.03 + row * 0.004) for row in range(intermediate)]
        down_entries = [(row, row, 0.02 + row * 0.003) for row in range(intermediate)]
        output_entries = [(row, row, 0.025 + row * 0.003) for row in range(8)]
        tensors: list[tuple[str, int, list[int], bytes]] = [
            (
                "token_embd.weight",
                0,
                [hidden, vocab],
                f32_payload(sparse_row_major(vocab, hidden, embedding_entries)),
            ),
            ("blk.0.attn_norm.weight", 0, [hidden], f32_payload([1.0] * hidden)),
            (
                "blk.0.ffn_norm.weight",
                0,
                [hidden],
                f32_payload([1.0 + (i % 7) * 0.03125 for i in range(hidden)]),
            ),
            (
                "blk.0.attn_q.weight",
                0,
                [hidden, q_size],
                f32_payload(sparse_row_major(q_size, hidden, q_entries)),
            ),
            (
                "blk.0.attn_k.weight",
                0,
                [hidden, kv_size],
                f32_payload(sparse_row_major(kv_size, hidden, k_entries)),
            ),
            (
                "blk.0.attn_v.weight",
                0,
                [hidden, kv_size],
                f32_payload(sparse_row_major(kv_size, hidden, v_entries)),
            ),
            (
                "blk.0.attn_output.weight",
                0,
                [q_size, hidden],
                f32_payload(sparse_row_major(hidden, q_size, attention_output_entries)),
            ),
            (
                "blk.0.ffn_gate.weight",
                0,
                [hidden, intermediate],
                f32_payload(sparse_row_major(intermediate, hidden, gate_entries)),
            ),
            (
                "blk.0.ffn_up.weight",
                0,
                [hidden, intermediate],
                f32_payload(sparse_row_major(intermediate, hidden, up_entries)),
            ),
            (
                "blk.0.ffn_down.weight",
                0,
                [intermediate, hidden],
                f32_payload(sparse_row_major(hidden, intermediate, down_entries)),
            ),
            (
                "output.weight",
                0,
                [hidden, vocab],
                f32_payload(sparse_row_major(vocab, hidden, output_entries)),
            ),
        ]
    else:
        tensors = [
            (
                "token_embd.weight",
                13,
                [hidden, vocab],
                cuda_linear_smoke.q5_k_sample_block() * vocab_block_repeats,
            ),
            ("blk.0.attn_norm.weight", 0, [hidden], f32_payload([1.0] * hidden)),
            (
                "blk.0.ffn_norm.weight",
                0,
                [hidden],
                f32_payload([1.0 + (i % 7) * 0.03125 for i in range(hidden)]),
            ),
            ("blk.0.attn_q.weight", 0, [hidden, q_size], f32_payload([0.0] * (hidden * q_size))),
            ("blk.0.attn_k.weight", 0, [hidden, kv_size], f32_payload([0.0] * (hidden * kv_size))),
            (
                "blk.0.attn_v.weight",
                0,
                [hidden, kv_size],
                f32_payload(
                    sparse_row_major(
                        kv_size,
                        hidden,
                        [(row, row, 0.001) for row in range(kv_size)],
                    )
                ),
            ),
            (
                "blk.0.attn_output.weight",
                0,
                [q_size, hidden],
                f32_payload(
                    sparse_row_major(
                        hidden,
                        q_size,
                        [(row, row, 0.01) for row in range(q_size)],
                    )
                ),
            ),
            (
                "blk.0.ffn_gate.weight",
                13,
                [hidden, intermediate],
                cuda_linear_smoke.q5_k_sample_block() * 2,
            ),
            (
                "blk.0.ffn_up.weight",
                14,
                [hidden, intermediate],
                cuda_linear_smoke.q6_k_sample_block() * 2,
            ),
            (
                "blk.0.ffn_down.weight",
                12,
                [intermediate, hidden],
                cuda_linear_smoke.q4_k_sample_block() * 2,
            ),
            (
                "output.weight",
                14,
                [hidden, vocab],
                cuda_linear_smoke.q6_k_sample_block() * vocab_block_repeats,
            ),
        ]

    alignment = 64
    metadata_count = 17
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, len(tensors), metadata_count))
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "general.architecture", 8, "lfm2")
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "general.alignment", 4, alignment)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "general.context_length", 4, 4096)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "lfm2.block_count", 4, 1)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "lfm2.context_length", 4, 4096)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "lfm2.embedding_length", 4, q_size)
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "lfm2.attention.head_count", 4, head_count
        )
        session_token_ffn_block_smoke.write_i32_array_metadata(
            handle, "lfm2.attention.head_count_kv", [2]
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


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: int8_session_token_standard_block_logits_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    write_fixture(fixture)

    completed = subprocess.run(
        [
            str(binary),
            "int8-session-token-standard-block-logits-smoke",
            str(fixture),
            *extra_args,
            "--prompt",
            "hello",
            "--add-bos",
            "--add-eos",
            "--layer",
            "0",
            "--context-length",
            "4",
            "--prompt-token-index",
            "1",
            "--logits-limit",
            "4",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    payload = json.loads(completed.stdout)
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["source"] == "cpu_reference", "unexpected source")
    expect(
        payload["operation"] == "int8_session_token_standard_block_logits_smoke",
        "unexpected operation",
    )
    expect(payload["execution_format"] == "ExecW8A8RowwiseSymmetric", "unexpected format")
    expect(payload["token_ids"] == [0, 9, 1], "unexpected token ids")
    expect(payload["prompt_token_index"] == 1, "unexpected token index")
    expect(payload["prompt_token_id"] == 9, "unexpected token id")
    expect(payload["context_length"] == 4, "unexpected context length")
    expect(payload["visible_context_length"] == 2, "unexpected visible context")
    expect(payload["attention_q_size"] == 16, "unexpected q size")
    expect(payload["attention_kv_size"] == 8, "unexpected kv size")
    expect(payload["head_count"] == 4, "unexpected head count")
    expect(payload["head_dim"] == 4, "unexpected head dim")
    expect(payload["kv_head_count"] == 2, "unexpected kv heads")
    expect(payload["model_read_count"] == 1, "expected a single model read")
    expect(payload["int8_weight_cache_hit_count"] == 0, "unexpected int8 cache hit count")
    expect(payload["int8_weight_cache_miss_count"] == 9, "unexpected int8 cache miss count")
    expect(payload["f32_tensor_cache_hit_count"] == 0, "unexpected f32 cache hit count")
    expect(payload["f32_tensor_cache_miss_count"] == 2, "unexpected f32 cache miss count")
    expect(payload["kv_plan_cache_hit_count"] == 0, "unexpected kv-plan cache hit count")
    expect(payload["kv_plan_cache_miss_count"] == 1, "unexpected kv-plan cache miss count")
    expect(payload["encoded_tensor_read_count"] == 11, "unexpected encoded tensor read count")
    expect(
        payload["encoded_tensor_bytes_read_total"] > 0,
        "expected non-zero encoded tensor bytes read",
    )
    expect(
        payload["cached_int8_weight_tensor_count"] == 9,
        "unexpected cached int8 tensor count",
    )
    expect(payload["cached_f32_tensor_count"] == 2, "unexpected cached f32 tensor count")
    expect(payload["cached_kv_plan_count"] == 1, "unexpected cached kv-plan count")
    expect(payload["score_cols"] == 2, "unexpected score cols")
    expect(payload["attention_scores_nonzero_count"] == 0, "control scores should stay neutral")
    expect(
        payload["attention_weights_nonuniform_count"] == 0,
        "control attention weights should remain uniform",
    )
    expect(payload["attention_scores_mismatch_count"] == 0, "control score parity failed")
    expect(payload["attention_weights_mismatch_count"] == 0, "control weight parity failed")
    expect(payload["attention_context_output_count"] == 16, "unexpected attention context count")
    expect(payload["attention_output_count"] == 64, "unexpected attention output count")
    expect(payload["attention_output_nonzero_count"] > 0, "attention contribution should be non-zero")
    expect(payload["attention_output_max_abs"] > 0, "attention output max abs should be non-zero")
    expect(payload["final_hidden_mismatch_count"] == 0, "final hidden parity failed")
    expect(payload["logits_mismatch_count"] == 0, "logits parity failed")
    expect(payload["mismatch_count"] == 0, "expected no mismatch")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["inference_ready"] is False, "must not claim inference")

    repeated = subprocess.run(
        [
            str(binary),
            "int8-session-token-standard-block-logits-smoke",
            str(fixture),
            *extra_args,
            "--prompt",
            "hello",
            "--add-bos",
            "--add-eos",
            "--layer",
            "0",
            "--context-length",
            "4",
            "--prompt-token-index",
            "1",
            "--logits-limit",
            "6",
            "--repeat",
            "3",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    repeated_payload = json.loads(repeated.stdout)
    expect(repeated_payload["repeat"] == 3, "unexpected repeat")
    expect(repeated_payload["logits_output_count"] == 6, "unexpected repeated logits count")
    expect(repeated_payload["passed"] is True, "expected repeated pass")

    score_active_fixture = fixture.with_name(f"{fixture.stem}_score_active{fixture.suffix}")
    write_fixture(score_active_fixture, score_active=True)
    score_active = subprocess.run(
        [
            str(binary),
            "int8-session-token-standard-block-logits-smoke",
            str(score_active_fixture),
            *extra_args,
            "--prompt",
            "hello",
            "--add-bos",
            "--add-eos",
            "--layer",
            "0",
            "--context-length",
            "4",
            "--prompt-token-index",
            "1",
            "--logits-limit",
            "4",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    score_active_payload = json.loads(score_active.stdout)
    expect(
        score_active_payload["attention_scores_nonzero_count"] > 0,
        "score-active fixture should produce non-zero attention scores",
    )
    expect(
        score_active_payload["attention_scores_max_abs"] > 0,
        "score-active fixture should produce non-zero score magnitude",
    )
    expect(
        score_active_payload["attention_weights_nonuniform_count"] > 0,
        "score-active fixture should break uniform attention weights",
    )
    expect(
        score_active_payload["attention_weights_max_deviation_from_uniform"] > 0,
        "score-active fixture should move softmax away from uniform",
    )
    expect(
        score_active_payload["attention_scores_mismatch_count"] == 0,
        "score-active attention score parity failed",
    )
    expect(
        score_active_payload["attention_weights_mismatch_count"] == 0,
        "score-active attention weight parity failed",
    )
    expect(
        score_active_payload["final_hidden_mismatch_count"] == 0,
        "score-active final hidden parity failed",
    )
    expect(
        score_active_payload["logits_mismatch_count"] == 0,
        "score-active logits parity failed",
    )
    expect(score_active_payload["mismatch_count"] == 0, "score-active fixture should pass")
    score_active_fixture.unlink(missing_ok=True)

    invalid = subprocess.run(
        [
            str(binary),
            "int8-session-token-standard-block-logits-smoke",
            str(fixture),
            *extra_args,
            "--prompt",
            "hello",
            "--add-bos",
            "--add-eos",
            "--layer",
            "0",
            "--context-length",
            "1",
            "--prompt-token-index",
            "1",
        ],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(invalid.returncode != 0, "invalid context should fail")
    expect(
        "prompt token index is outside context length" in invalid.stderr,
        "unexpected context-length error",
    )
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"int8 session token standard block logits smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
