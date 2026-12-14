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
    parsed = json.loads(completed.stdout)
    expect(isinstance(parsed, dict), "JSON root must be an object")
    return parsed


def run_text(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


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
        ("token_embd.weight", 0, [hidden, vocab], f32_payload(sparse_row_major(vocab, hidden, embedding_entries)))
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
        ("output.weight", 0, [hidden, vocab], f32_payload(sparse_row_major(vocab, hidden, output_entries)))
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
            "usage: run_cpu_int8_preview_multilayer_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    cache_path = fixture.with_suffix(".nxi8")
    write_fixture(fixture)

    build_payload = run_json(
        [
            str(binary),
            "int8-repack-cache-build",
            str(fixture),
            str(cache_path),
            *extra_args,
            "--json",
        ]
    )
    expect(build_payload["cache_ready"] is True, "cache build must succeed")

    base = [
        str(binary),
        "run",
        str(fixture),
        *extra_args,
        "--runtime-session",
        "cpu-int8-preview",
        "--int8-repack-cache",
        str(cache_path),
        "--prompt",
        "hello",
        "--add-bos",
        "--add-eos",
        "--layer-start",
        "0",
        "--layer-count",
        "2",
        "--context-length",
        "4",
        "--prompt-token-index",
        "1",
        "--max-new-tokens",
        "2",
    ]

    text = run_text(base)
    expect("Cubulate run" in text.stdout, text.stdout)
    expect("runtime_session_backend: cpu-int8-preview" in text.stdout, text.stdout)
    expect("decode_ready: true" in text.stdout, text.stdout)
    expect("inference_ready: false" in text.stdout, text.stdout)
    expect("execution_preview: true" in text.stdout, text.stdout)
    expect("layer_count: 2" in text.stdout, text.stdout)
    expect("layer_end_exclusive: 2" in text.stdout, text.stdout)
    expect("generated_token_count: 2" in text.stdout, text.stdout)
    expect("persisted_int8_repack_cache_loaded: true" in text.stdout, text.stdout)
    expect(text.stderr == "", text.stderr)

    json_base = list(base)
    json_base[json_base.index("--layer-count") + 1] = "auto"
    payload = run_json([*json_base, "--json"])
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is False, "CPU preview should report no CUDA")
    expect(payload["source"] == "cli_run", "unexpected source")
    expect(payload["operation"] == "run", "unexpected operation")
    expect(payload["runtime_session_backend"] == "cpu-int8-preview", "unexpected backend")
    expect(payload["session_prepared"] is True, "expected prepared preview session")
    expect(payload["decode_ready"] is True, "expected decode readiness")
    expect(payload["execution_completed"] is True, "expected completed execution")
    expect(payload["inference_ready"] is False, "must not claim full inference")
    expect(payload["execution_preview"] is True, "expected execution preview flag")
    expect(payload["full_model_inference"] is False, "preview must not claim full model inference")
    expect(payload["reference_parity_enabled"] is True, "default path must keep parity enabled")
    expect(payload["reference_parity_checked"] is True, "default path must check parity")
    expect(payload["prompt_contract_accepted"] is True, "expected prompt contract")
    expect(payload["encoding_ready"] is True, "expected encoding readiness")
    expect(payload["encoding_kind"] == "preliminary_byte_bpe", "unexpected encoding kind")
    expect(payload["encoding_preliminary"] is True, "expected preliminary encoding")
    expect(payload["token_ids"] == [0, 9, 1], "unexpected token ids")
    expect(payload["generated_token_count"] == 2, "unexpected generated token count")
    expect(payload["step_count"] == 2, "unexpected step count")
    expect(payload["stop_reason"] == "max_new_tokens", "unexpected stop reason")
    expect(payload["stopped_early"] is False, "unexpected early stop")
    expect(payload["layer_start"] == 0, "unexpected layer start")
    expect(payload["layer_count"] == 2, "unexpected layer count")
    expect(payload["layer_end_exclusive"] == 2, "unexpected layer end")
    expect(payload["context_length"] == 4, "unexpected context length")
    expect(payload["hidden_size"] == 64, "unexpected hidden size")
    expect(payload["vocab_size"] == 16, "unexpected vocab size")
    expect(payload["logits_rows"] == 16, "unexpected logits rows")
    expect(payload["prefill_step_count"] == 2, "unexpected prefill step count")
    expect(numeric(payload, "prefill_score_active_step_count") > 0, "prefill must activate scores")
    expect(numeric(payload, "decode_score_active_step_count") > 0, "decode must activate scores")
    expect(numeric(payload, "prefill_key_cache_value_count") == 32, "unexpected key cache values")
    expect(
        numeric(payload, "prefill_value_cache_value_count") == 32,
        "unexpected value cache values",
    )
    expect(payload["mismatch_count"] == 0, "unexpected total mismatch count")
    expect(payload["prefill_mismatch_count"] == 0, "unexpected prefill mismatch count")
    expect(payload["decode_mismatch_count"] == 0, "unexpected decode mismatch count")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["persisted_int8_repack_cache_loaded"] is True, "expected attached cache")
    expect(
        payload["persisted_int8_repack_cache_path"] == str(cache_path),
        "unexpected cache path",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_tensor_count") == 16,
        "unexpected persisted cache tensor count",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_hit_count") == 16,
        "expected persisted cache hits",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_miss_count") == 0,
        "unexpected persisted cache misses",
    )
    expect(
        numeric(payload, "int8_weight_cache_hit_count") == 16,
        "unexpected execution weight hit count",
    )
    expect(
        numeric(payload, "int8_weight_cache_miss_count") == 0,
        "unexpected execution weight miss count",
    )
    expect(
        numeric(payload, "reference_int8_weight_cache_hit_count") == 0,
        "unexpected reference hit count",
    )
    expect(
        numeric(payload, "reference_int8_weight_cache_miss_count") == 16,
        "unexpected reference miss count",
    )
    expect(
        numeric(payload, "encoded_execution_int8_weight_tensor_read_count") == 0,
        "execution path should not read GGUF encoded INT8 tensors",
    )
    expect(
        numeric(payload, "encoded_reference_int8_weight_tensor_read_count") == 16,
        "reference path should read GGUF encoded INT8 tensors",
    )
    expect(
        numeric(payload, "encoded_f32_tensor_read_count") == 4,
        "expected four F32 norm reads",
    )
    expect(
        numeric(payload, "cached_int8_weight_tensor_count") == 16,
        "unexpected cached execution tensor count",
    )
    expect(
        numeric(payload, "cached_f32_tensor_count") == 4,
        "unexpected cached F32 tensor count",
    )
    expect(
        numeric(payload, "cached_kv_plan_count") == 1,
        "unexpected cached KV plan count",
    )

    cache_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"run cpu int8 preview multilayer smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
