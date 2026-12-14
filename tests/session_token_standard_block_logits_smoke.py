#!/usr/bin/env python3
import json
import struct
import subprocess
import sys
from pathlib import Path

import cuda_linear_smoke
import session_token_ffn_block_smoke


def expect(condition, message):
    if not condition:
        raise RuntimeError(message)


def numeric(payload, field):
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return int(value)
    raise RuntimeError(f"expected numeric {field}")


def run_json(command):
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


def run_failure(command):
    return subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def tolerance(bytes_per_element: int, fp32: float, fp16: float) -> float:
    return fp16 if bytes_per_element == 2 else fp32


def without_option(args: list[str], flag: str) -> list[str]:
    filtered: list[str] = []
    skip = False
    for value in args:
        if skip:
            skip = False
            continue
        if value == flag:
            skip = True
            continue
        filtered.append(value)
    return filtered


def write_session_token_standard_block_logits_fixture(
    path: Path,
    vocab: int = 16,
    *,
    layer_count: int = 1,
    metadata_layer_count: int | None = None,
) -> None:
    hidden = 64
    q_size = 16
    kv_size = 8
    intermediate = 8
    if hidden * vocab % 256 != 0:
        raise ValueError("fixture vocab must keep quantized tensor elements block-aligned")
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
        "<",
        ">",
        "|",
        "_",
        "i",
        "m",
        "s",
        "t",
        "a",
        "r",
        "u",
        "n",
        "d",
        "y",
        "f",
        "\u010a",
        "{",
        "}",
        "\"",
        ":",
        ",",
    ]
    merges = ["h e", "he l", "hel l", "hell o"]
    tensors = [
        (
            "token_embd.weight",
            13,
            [hidden, vocab],
            cuda_linear_smoke.q5_k_sample_block() * vocab_block_repeats,
        )
    ]
    for layer_index in range(layer_count):
        prefix = f"blk.{layer_index}."
        tensors.extend(
            [
                (
                    f"{prefix}attn_norm.weight",
                    0,
                    [hidden],
                    session_token_ffn_block_smoke.f32_payload([1.0] * hidden),
                ),
                (
                    f"{prefix}ffn_norm.weight",
                    0,
                    [hidden],
                    session_token_ffn_block_smoke.f32_payload(
                        [1.0 + ((i + layer_index) % 7) * 0.03125 for i in range(hidden)]
                    ),
                ),
                (
                    f"{prefix}attn_q.weight",
                    13,
                    [hidden, q_size],
                    cuda_linear_smoke.q5_k_sample_block() * 4,
                ),
                (
                    f"{prefix}attn_k.weight",
                    13,
                    [hidden, kv_size],
                    cuda_linear_smoke.q5_k_sample_block() * 2,
                ),
                (
                    f"{prefix}attn_v.weight",
                    13,
                    [hidden, kv_size],
                    cuda_linear_smoke.q5_k_sample_block() * 2,
                ),
                (
                    f"{prefix}attn_output.weight",
                    13,
                    [q_size, hidden],
                    cuda_linear_smoke.q5_k_sample_block() * 4,
                ),
                (
                    f"{prefix}ffn_gate.weight",
                    13,
                    [hidden, intermediate],
                    cuda_linear_smoke.q5_k_sample_block() * 2,
                ),
                (
                    f"{prefix}ffn_up.weight",
                    14,
                    [hidden, intermediate],
                    cuda_linear_smoke.q6_k_sample_block() * 2,
                ),
                (
                    f"{prefix}ffn_down.weight",
                    12,
                    [intermediate, hidden],
                    cuda_linear_smoke.q4_k_sample_block() * 2,
                ),
            ]
        )
    tensors.append(
        (
            "output.weight",
            14,
            [hidden, vocab],
            cuda_linear_smoke.q6_k_sample_block() * vocab_block_repeats,
        )
    )

    alignment = 64
    metadata_count = 17
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, len(tensors), metadata_count))
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "general.architecture", 8, "lfm2")
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "general.alignment", 4, alignment)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "general.context_length", 4, 4096)
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle,
            "lfm2.block_count",
            4,
            layer_count if metadata_layer_count is None else metadata_layer_count,
        )
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "lfm2.context_length", 4, 4096)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "lfm2.embedding_length", 4, q_size)
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "lfm2.attention.head_count", 4, 4)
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


def assert_payload(
    payload: dict,
    model: Path,
    repeat: int,
    logits_limit: int,
    bytes_per_element: int,
) -> None:
    kv_bytes_total = 64 * bytes_per_element
    write_bytes = 8 * bytes_per_element
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == "cuda_session", "unexpected source")
    expect(
        payload["operation"] == "session_token_standard_block_logits_smoke",
        "unexpected operation",
    )
    expect(payload["session_prepared"] is True, "expected prepared session")
    expect(payload["session_layer_runner_ready"] is True, "expected layer runner")
    expect(payload["standard_block_ready"] is True, "expected standard block")
    expect(payload["attention_block_ready"] is True, "expected attention block")
    expect(payload["ffn_block_ready"] is True, "expected FFN block")
    expect(payload["runtime_logits_ready"] is True, "expected logits runtime")
    expect(payload["attention_projected_q_reused"] is True, "expected Q reuse")
    expect(numeric(payload, "q_projection_execution_count") == 1, "bad Q projection count")
    expect(numeric(payload, "k_projection_execution_count") == 1, "bad K projection count")
    expect(numeric(payload, "v_projection_execution_count") == 1, "bad V projection count")
    expect(payload["attention_qkv_source"] == "gguf_repacked_cuda", "unexpected QKV source")
    expect(
        payload["attention_qkv_int8_repack_cache_used"] is False,
        "unexpected QKV cache usage",
    )
    expect(payload["attention_qkv_int8_repack_cache_path"] is None, "unexpected QKV cache path")
    expect(
        payload["attention_qkv_int8_runtime_ready"] is True,
        "expected QKV INT8 runtime readiness",
    )
    expect(
        payload["attention_qkv_execution_format"] == "ExecW8A8RowwiseSymmetric",
        "unexpected QKV execution format",
    )
    expect(payload["attention_output_source"] == "gguf_repacked_cuda", "unexpected output source")
    expect(
        payload["attention_output_int8_repack_cache_used"] is False,
        "unexpected output cache usage",
    )
    expect(payload["attention_output_int8_repack_cache_path"] is None, "unexpected output cache path")
    expect(
        payload["attention_output_int8_runtime_ready"] is True,
        "expected output INT8 runtime readiness",
    )
    expect(
        payload["attention_output_execution_format"] == "ExecW8A8RowwiseSymmetric",
        "unexpected output execution format",
    )
    expect(payload["ffn_int8_runtime_ready"] is True, "expected FFN INT8 runtime readiness")
    expect(payload["ffn_source"] == "gguf_repacked_cuda", "unexpected FFN source")
    expect(payload["ffn_int8_repack_cache_used"] is False, "unexpected FFN cache usage")
    expect(payload["ffn_int8_repack_cache_path"] is None, "unexpected FFN cache path")
    expect(
        payload["ffn_execution_format"] == "ExecW8A8RowwiseSymmetric",
        "unexpected FFN execution format",
    )
    expect(payload["output_weight_source"] == "gguf_repacked_cuda", "unexpected output weight source")
    expect(
        payload["output_weight_int8_repack_cache_used"] is False,
        "unexpected output weight cache usage",
    )
    expect(
        payload["output_weight_int8_repack_cache_path"] is None,
        "unexpected output weight cache path",
    )
    expect(
        payload["output_weight_int8_runtime_ready"] is True,
        "expected output weight INT8 runtime readiness",
    )
    expect(
        payload["output_weight_execution_format"] == "ExecW8A8RowwiseSymmetric",
        "unexpected output weight execution format",
    )
    expect(payload["attention_execution_ready"] is False, "must not claim attention execution")
    expect(payload["inference_ready"] is False, "must not claim inference")
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(numeric(payload, "prompt_bytes") == 5, "unexpected prompt bytes")
    expect(payload["token_ids"] == [0, 9, 1], "unexpected token ids")
    expect(numeric(payload, "token_count") == 3, "unexpected token count")
    expect(numeric(payload, "prompt_token_index") == 1, "unexpected prompt token index")
    expect(numeric(payload, "prompt_token_id") == 9, "unexpected prompt token id")
    expect(numeric(payload, "kv_layer_count") == 1, "unexpected KV layer count")
    expect(numeric(payload, "kv_bytes_total") == kv_bytes_total, "unexpected KV bytes")
    expect(numeric(payload, "layer_index") == 0, "unexpected layer")
    expect(numeric(payload, "context_length") == 4, "unexpected context length")
    expect(numeric(payload, "visible_context_length") == 2, "unexpected visible context")
    expect(payload["layer_execution_plan_ready"] is True, "expected ready plan")
    expect(payload["layer_shape_contract_ready"] is True, "expected ready contract")
    expect(numeric(payload, "hidden_size") == 64, "unexpected hidden")
    expect(numeric(payload, "vocab_size") == 16, "unexpected vocab")
    expect(numeric(payload, "logits_rows") == 16, "unexpected logits rows")
    expect(numeric(payload, "attention_q_size") == 16, "unexpected Q size")
    expect(numeric(payload, "attention_kv_size") == 8, "unexpected KV size")
    expect(numeric(payload, "ffn_intermediate_size") == 8, "unexpected FFN width")
    expect(numeric(payload, "head_count") == 4, "unexpected head count")
    expect(numeric(payload, "head_dim") == 4, "unexpected head dim")
    expect(numeric(payload, "kv_head_count") == 2, "unexpected KV heads")
    expect(numeric(payload, "score_count") == 8, "unexpected score count")
    expect(numeric(payload, "score_cols") == 2, "unexpected score cols")
    expect(
        numeric(payload, "bytes_per_element") == bytes_per_element,
        "unexpected bytes per element",
    )
    expect(payload["embedding_tensor_name"] == "token_embd.weight", "unexpected embedding")
    expect(payload["attention_norm_tensor_name"] == "blk.0.attn_norm.weight", "bad attn norm")
    expect(payload["ffn_norm_tensor_name"] == "blk.0.ffn_norm.weight", "bad ffn norm")
    expect(payload["output_tensor_name"] == "output.weight", "unexpected output")
    expect(numeric(payload, "key_write_bytes") == write_bytes, "unexpected key write")
    expect(numeric(payload, "value_write_bytes") == write_bytes, "unexpected value write")
    expect(numeric(payload, "repeat") == repeat, "unexpected repeat")
    expect(payload["input_source"] == "prompt_embedding", "unexpected input source")
    expect(numeric(payload, "input_count") == 64, "unexpected input count")
    expect(numeric(payload, "input_bytes") == 256, "unexpected input bytes")
    expect(numeric(payload, "standard_output_count") == 64, "unexpected output count")
    expect(numeric(payload, "standard_output_bytes") == 256, "unexpected output bytes")
    expect(numeric(payload, "logits_output_count") == logits_limit, "unexpected logits count")
    expect(numeric(payload, "logits_output_bytes") == logits_limit * 4, "bad logits bytes")
    expect(numeric(payload, "resident_tensor_count") >= 11, "unexpected resident count")
    expect(numeric(payload, "bound_weight_count") >= 9, "unexpected bound count")
    expect(payload["final_hidden_mismatch_count"] == 0, "final hidden mismatch")
    expect(payload["logits_mismatch_count"] == 0, "logits mismatch")
    expect(payload["mismatch_count"] == 0, "unexpected mismatch count")
    expect(
        payload["max_abs_error"] <= tolerance(bytes_per_element, 0.002, 0.003),
        "max error too high",
    )
    expect(payload["passed"] is True, "expected pass")


def main():
    if len(sys.argv) < 3:
        print(
            "usage: session_token_standard_block_logits_smoke.py <cubulate> <model.gguf> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    write_session_token_standard_block_logits_fixture(model)

    clean_extra_args = without_option(extra_args, "--bytes-per-element")
    base_common = [
        binary,
        "cuda-session-token-standard-block-logits-smoke",
        str(model),
        *clean_extra_args,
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
    ]
    for bytes_per_element in (4, 2):
        base = [*base_common, "--bytes-per-element", str(bytes_per_element)]

        first = run_json(base)
        assert_payload(first, model, 1, 4, bytes_per_element)

        repeated = run_json([*base, "--repeat", "2"])
        assert_payload(repeated, model, 2, 4, bytes_per_element)

    bad_prompt = run_failure(
        [
            binary,
            "cuda-session-token-standard-block-logits-smoke",
            str(model),
            *clean_extra_args,
            "--prompt",
            "hello",
            "--add-bos",
            "--add-eos",
            "--bytes-per-element",
            "4",
            "--layer",
            "0",
            "--context-length",
            "4",
            "--prompt-token-index",
            "3",
        ]
    )
    expect(bad_prompt.returncode != 0, "bad prompt index should fail")
    expect("prompt" in bad_prompt.stderr, "unexpected prompt index error")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"session token standard block logits smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
