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
    conv_kernel = 4
    state_size = 4
    group_count = 4
    time_step_rank = 8
    inner_size = state_size * time_step_rank
    qk_rows = group_count * state_size
    conv_channel_count = inner_size + 2 * qk_rows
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
        prefix = f"blk.{layer_index}."
        qkv_entries = [
            (
                row,
                (row + layer_index) % 8,
                layer_scale * [0.08, -0.07, 0.06, -0.05, 0.04, -0.03, 0.02, -0.01][row % 8],
            )
            for row in range(conv_channel_count)
        ]
        attn_gate_entries = [
            (
                row,
                (row + layer_index + 1) % 8,
                layer_scale
                * [0.045, -0.04, 0.035, -0.03, 0.025, -0.02, 0.015, -0.01][row % 8],
            )
            for row in range(inner_size)
        ]
        ssm_alpha_entries = [
            (
                row,
                (row + layer_index + 2) % 8,
                layer_scale
                * [0.03, -0.025, 0.02, -0.015, 0.01, -0.008, 0.006, -0.004][row % 8],
            )
            for row in range(time_step_rank)
        ]
        ssm_beta_entries = [
            (
                row,
                (row + layer_index + 3) % 8,
                layer_scale
                * [0.028, -0.024, 0.019, -0.014, 0.011, -0.009, 0.007, -0.005][row % 8],
            )
            for row in range(time_step_rank)
        ]
        ssm_out_entries = [
            (row, (row + layer_index) % inner_size, layer_scale * (0.032 + (row % 4) * 0.003))
            for row in range(hidden)
        ]
        gate_entries = [
            (row, row, layer_scale * (0.04 + row * 0.004)) for row in range(intermediate)
        ]
        up_entries = [
            (row, row, layer_scale * (0.03 + row * 0.0035)) for row in range(intermediate)
        ]
        down_entries = [
            (row, row, layer_scale * (0.02 + row * 0.003)) for row in range(intermediate)
        ]
        conv_entries: list[tuple[int, int, float]] = []
        for channel in range(conv_channel_count):
            for tap in range(conv_kernel):
                conv_entries.append(
                    (
                        channel,
                        tap,
                        layer_scale
                        * [0.05, -0.015, 0.01, -0.005][tap]
                        * (1.0 + ((channel + layer_index) % 3) * 0.1),
                    )
                )

        tensors.extend(
            [
                (f"{prefix}attn_norm.weight", 0, [hidden], f32_payload([1.0] * hidden)),
                (
                    f"{prefix}post_attention_norm.weight",
                    0,
                    [hidden],
                    f32_payload(
                        [1.0 + ((i + layer_index) % 5) * 0.03125 for i in range(hidden)]
                    ),
                ),
                (
                    f"{prefix}attn_qkv.weight",
                    0,
                    [hidden, conv_channel_count],
                    f32_payload(sparse_row_major(conv_channel_count, hidden, qkv_entries)),
                ),
                (
                    f"{prefix}attn_gate.weight",
                    0,
                    [hidden, inner_size],
                    f32_payload(sparse_row_major(inner_size, hidden, attn_gate_entries)),
                ),
                (
                    f"{prefix}ssm_alpha.weight",
                    0,
                    [hidden, time_step_rank],
                    f32_payload(sparse_row_major(time_step_rank, hidden, ssm_alpha_entries)),
                ),
                (
                    f"{prefix}ssm_beta.weight",
                    0,
                    [hidden, time_step_rank],
                    f32_payload(sparse_row_major(time_step_rank, hidden, ssm_beta_entries)),
                ),
                (
                    f"{prefix}ssm_out.weight",
                    0,
                    [inner_size, hidden],
                    f32_payload(sparse_row_major(hidden, inner_size, ssm_out_entries)),
                ),
                (
                    f"{prefix}ssm_a",
                    0,
                    [time_step_rank],
                    f32_payload(
                        [
                            layer_scale * value
                            for value in (-0.08, -0.075, -0.07, -0.065, -0.06, -0.055, -0.05, -0.045)
                        ]
                    ),
                ),
                (
                    f"{prefix}ssm_dt.bias",
                    0,
                    [time_step_rank],
                    f32_payload(
                        [
                            layer_scale * value
                            for value in (0.01, -0.008, 0.006, -0.004, 0.003, -0.002, 0.0015, -0.001)
                        ]
                    ),
                ),
                (
                    f"{prefix}ssm_norm.weight",
                    0,
                    [state_size],
                    f32_payload([1.0, 1.0625, 0.9375, 1.03125]),
                ),
                (
                    f"{prefix}ssm_conv1d.weight",
                    0,
                    [conv_kernel, conv_channel_count],
                    f32_payload(sparse_row_major(conv_channel_count, conv_kernel, conv_entries)),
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
            (
                "output.weight",
                0,
                [hidden, vocab],
                f32_payload(
                    sparse_row_major(vocab, hidden, [(row, row, 0.025 + row * 0.003) for row in range(8)])
                ),
            ),
        ]
    )

    metadata_count = 23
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
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "qwen35.ssm.conv_kernel", 4, conv_kernel
        )
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "qwen35.ssm.state_size", 4, state_size
        )
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "qwen35.ssm.group_count", 4, group_count
        )
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "qwen35.ssm.time_step_rank", 4, time_step_rank
        )
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "qwen35.ssm.inner_size", 4, inner_size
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
            "usage: run_cpu_int8_preview_qwen35_mixed_multilayer_smoke.py <cubulate> <fixture.gguf> [extra args...]",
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
    expect(kv_plan["layers"][0]["total_bytes"] == 0, "hybrid layer 0 should have no KV bytes")
    expect(kv_plan["layers"][1]["total_bytes"] == 0, "hybrid layer 1 should have no KV bytes")
    expect(kv_plan["layers"][2]["total_bytes"] == 0, "hybrid layer 2 should have no KV bytes")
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
    expect(payload["layer_start"] == 0, "unexpected layer start")
    expect(payload["layer_count"] == 4, "unexpected layer count")
    expect(payload["layer_end_exclusive"] == 4, "unexpected layer end")
    expect(payload["hidden_size"] == 64, "unexpected hidden size")
    expect(payload["prefill_step_count"] == 2, "unexpected prefill step count")
    expect(
        numeric(payload, "prefill_score_active_step_count") > 0,
        "mixed lane should activate scores through the full-attention layer",
    )
    expect(
        numeric(payload, "decode_score_active_step_count") > 0,
        "mixed decode should activate scores through the full-attention layer",
    )
    expect(
        numeric(payload, "prefill_key_cache_value_count") == 64,
        "only the trailing full-attention layer should contribute KV values",
    )
    expect(
        numeric(payload, "prefill_value_cache_value_count") == 64,
        "only the trailing full-attention layer should contribute value cache entries",
    )
    expect(payload["mismatch_count"] == 0, "unexpected total mismatch count")
    expect(payload["prefill_mismatch_count"] == 0, "unexpected prefill mismatch count")
    expect(payload["decode_mismatch_count"] == 0, "unexpected decode mismatch count")
    expect(payload["passed"] is True, "expected command pass")
    expect(payload["persisted_int8_repack_cache_loaded"] is True, "expected attached cache")
    expect(numeric(payload, "persisted_int8_repack_cache_version") == 3, "unexpected cache version")
    expect(
        payload["persisted_int8_repack_cache_selection_kind"] == "cpu_int8_preview_layer_range",
        "expected runtime-aware targeted cache selection",
    )
    expect(
        payload["persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected"] is True,
        "expected preview selection metadata",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_selection_layer_start") == 0,
        "unexpected attached cache layer start",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_selection_layer_count") == 4,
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
        numeric(payload, "persisted_int8_repack_cache_created_selection_layer_start") == 0,
        "unexpected created cache layer start",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_created_selection_layer_count") == 4,
        "unexpected created cache layer count",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_created_selection_layer_end_exclusive") == 4,
        "unexpected created cache layer end",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_created_tensor_count") == 33,
        "targeted cache should contain the mixed execution tensor slice plus embedding/output",
    )
    expect(
        numeric(payload, "execution_weight_tensor_count") == 33,
        "unexpected execution weight tensor count",
    )
    expect(
        numeric(payload, "execution_cache_backed_tensor_count") == 33,
        "expected full cache coverage for the mixed slice",
    )
    expect(
        numeric(payload, "persisted_int8_repack_cache_hit_count") == 33,
        "unexpected persisted cache hit count",
    )
    expect(
        numeric(payload, "int8_weight_cache_hit_count") == 33,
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
        numeric(payload, "reference_int8_weight_cache_miss_count") == 33,
        "unexpected reference cache misses",
    )
    expect(
        numeric(payload, "encoded_execution_int8_weight_tensor_read_count") == 0,
        "execution path should consume cached weights",
    )
    expect(
        numeric(payload, "encoded_reference_int8_weight_tensor_read_count") == 33,
        "reference path should still materialize GGUF INT8 tensors",
    )
    expect(
        numeric(payload, "encoded_f32_tensor_read_count") == 22,
        "expected hybrid/full-attention F32 tensor reads",
    )
    expect(
        numeric(payload, "cached_f32_tensor_count") == 22,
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
    expect(numeric(inspect, "tensor_count") == 33, "unexpected targeted cache tensor count")
    tensor_names = [tensor["name"] for tensor in inspect["tensors"]]
    expect("blk.0.attn_qkv.weight" in tensor_names, "cache should include layer-0 hybrid qkv")
    expect("blk.1.ssm_out.weight" in tensor_names, "cache should include layer-1 hybrid output")
    expect("blk.2.ffn_up.weight" in tensor_names, "cache should include layer-2 hybrid FFN")
    expect("blk.3.attn_q.weight" in tensor_names, "cache should include layer-3 packed Q||gate")
    expect("blk.3.attn_v.weight" in tensor_names, "cache should include layer-3 V projection")
    expect("blk.0.ssm_conv1d.weight" not in tensor_names, "F32 conv tensor must not be cached as INT8")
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
        print(
            f"run cpu int8 preview qwen35 mixed multilayer smoke failed: {error}",
            file=sys.stderr,
        )
        raise SystemExit(1)
