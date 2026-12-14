#!/usr/bin/env python3
import json
import struct
import subprocess
import sys
from pathlib import Path

import cuda_linear_smoke
import session_token_ffn_block_smoke


def write_session_token_ffn_logits_fixture(path: Path) -> None:
    hidden = 64
    vocab = 16
    intermediate = 8
    tokens = ["<s>", "</s>", "h", "e", "l", "o", "he", "hel", "hell", "hello", "\u0120"]
    merges = ["h e", "he l", "hel l", "hell o"]
    tensors = [
        ("token_embd.weight", 13, [hidden, vocab], cuda_linear_smoke.q5_k_sample_block() * 4),
        (
            "blk.0.ffn_norm.weight",
            0,
            [hidden],
            session_token_ffn_block_smoke.f32_payload(
                [1.0 + (i % 7) * 0.03125 for i in range(hidden)]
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
        ("output.weight", 14, [hidden, vocab], cuda_linear_smoke.q6_k_sample_block() * 4),
    ]

    alignment = 64
    metadata_count = 17
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, len(tensors), metadata_count))
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "general.architecture", 8, "llama"
        )
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "general.alignment", 4, alignment
        )
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "general.context_length", 4, 4096
        )
        session_token_ffn_block_smoke.write_scalar_metadata(handle, "llama.block_count", 4, 1)
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "llama.context_length", 4, 4096
        )
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "llama.embedding_length", 4, hidden
        )
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "llama.attention.head_count", 4, 16
        )
        session_token_ffn_block_smoke.write_i32_array_metadata(
            handle, "llama.attention.head_count_kv", [8]
        )
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "tokenizer.ggml.model", 8, "gpt2"
        )
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "tokenizer.ggml.type", 8, "bpe"
        )
        session_token_ffn_block_smoke.write_string_array_metadata(
            handle, "tokenizer.ggml.tokens", tokens
        )
        session_token_ffn_block_smoke.write_string_array_metadata(
            handle, "tokenizer.ggml.merges", merges
        )
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "tokenizer.ggml.bos_token_id", 4, 0
        )
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "tokenizer.ggml.eos_token_id", 4, 1
        )
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "tokenizer.ggml.unk_token_id", 4, 0
        )
        session_token_ffn_block_smoke.write_scalar_metadata(
            handle, "tokenizer.ggml.pad_token_id", 4, 3
        )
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


def expect(condition, message):
    if not condition:
        raise RuntimeError(message)


def numeric(payload, field):
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return int(value)
    raise RuntimeError(f"expected numeric {field}")


def run_json(command, check=True):
    result = subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if check and result.returncode != 0:
        if result.stdout:
            print(result.stdout.rstrip(), file=sys.stderr)
        if result.stderr:
            print(result.stderr.rstrip(), file=sys.stderr)
        raise RuntimeError(f"command failed: {result.returncode}")
    return result.returncode, json.loads(result.stdout)


def run_failure(command):
    return subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def assert_payload(payload: dict, model: Path, repeat: int, logits_limit: int) -> None:
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == "cuda_session", "unexpected source")
    expect(payload["operation"] == "session_token_ffn_logits_smoke", "unexpected operation")
    expect(payload["session_prepared"] is True, "expected prepared session")
    expect(payload["session_layer_runner_ready"] is True, "expected session layer runner")
    expect(payload["runtime_logits_ready"] is True, "expected logits runtime")
    expect(payload["orientation"] == "rows=dimensions[1],cols=dimensions[0]", "bad orientation")
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(numeric(payload, "prompt_bytes") == 5, "unexpected prompt bytes")
    expect(payload["token_ids"] == [0, 9, 1], "unexpected token ids")
    expect(numeric(payload, "token_count") == 3, "unexpected token count")
    expect(numeric(payload, "prompt_token_index") == 1, "unexpected prompt token index")
    expect(numeric(payload, "prompt_token_id") == 9, "unexpected prompt token id")
    expect(payload["encoding_kind"] == "preliminary_byte_bpe", "unexpected encoding kind")
    expect(payload["encoding_preliminary"] is True, "expected preliminary encoding")
    expect(numeric(payload, "kv_layer_count") == 1, "unexpected KV layer count")
    expect(numeric(payload, "kv_bytes_total") == 16384, "unexpected KV bytes")
    expect(payload["embedding_tensor_name"] == "token_embd.weight", "unexpected embedding tensor")
    expect(payload["embedding_type"] == "Q5_K", "unexpected embedding type")
    expect(numeric(payload, "embedding_ggml_type") == 13, "unexpected embedding ggml type")
    expect(payload["embedding_dimensions"] == [64, 16], "unexpected embedding dimensions")
    expect(numeric(payload, "embedding_required_encoded_bytes") == 704, "bad embedding bytes")
    expect(payload["output_tensor_name"] == "output.weight", "unexpected output tensor")
    expect(payload["output_type"] == "Q6_K", "unexpected output type")
    expect(numeric(payload, "output_ggml_type") == 14, "unexpected output ggml type")
    expect(payload["output_dimensions"] == [64, 16], "unexpected output dimensions")
    expect(numeric(payload, "output_required_encoded_bytes") == 840, "bad output bytes")
    expect(numeric(payload, "layer_index") == 0, "unexpected layer")
    expect(payload["layer_execution_plan_ready"] is True, "expected ready plan")
    expect(payload["layer_shape_contract_ready"] is True, "expected ready contract")
    expect(numeric(payload, "hidden_size") == 64, "unexpected hidden")
    expect(numeric(payload, "vocab_size") == 16, "unexpected vocab")
    expect(numeric(payload, "logits_rows") == 16, "unexpected logits rows")
    expect(numeric(payload, "ffn_intermediate_size") == 8, "unexpected intermediate")
    expect(payload["norm_tensor_name"] == "blk.0.ffn_norm.weight", "unexpected norm tensor")
    expect(payload["norm_role"] == "ffn_norm.weight", "unexpected norm role")
    expect(payload["workspace_reuse_enabled"] is True, "expected reusable workspace")
    expect(numeric(payload, "workspace_allocation_count") == 1, "workspace should allocate once")
    expect(numeric(payload, "runner_cached_executor_count") == 1, "unexpected cached executor count")
    expect(numeric(payload, "runner_executor_create_count") == 1, "unexpected executor create count")
    expect(
        numeric(payload, "runner_executor_hit_count") == max(0, repeat - 1),
        "unexpected executor hit count",
    )
    expect(numeric(payload, "repeat") == repeat, "unexpected repeat")
    expect(payload["input_source"] == "prompt_embedding", "unexpected input source")
    expect(numeric(payload, "input_count") == 64, "unexpected input count")
    expect(numeric(payload, "input_bytes") == 256, "unexpected input bytes")
    expect(numeric(payload, "residual_output_count") == 64, "unexpected residual count")
    expect(numeric(payload, "residual_output_bytes") == 256, "unexpected residual bytes")
    expect(numeric(payload, "logits_output_count") == logits_limit, "unexpected logits count")
    expect(numeric(payload, "logits_output_bytes") == logits_limit * 4, "unexpected logits bytes")
    expect(numeric(payload, "resident_tensor_count") >= 6, "unexpected resident count")
    expect(numeric(payload, "bound_weight_count") >= 5, "unexpected bound count")
    expect(numeric(payload, "prepare_wall_ms") >= 0, "prepare_wall_ms must be non-negative")
    expect(payload["residual_mismatch_count"] == 0, "residual parity failed")
    expect(payload["logits_mismatch_count"] == 0, "logits parity failed")
    expect(payload["residual_max_abs_error"] <= 0.001, "residual error too high")
    expect(payload["logits_max_abs_error"] <= 0.001, "logits error too high")
    expect(payload["mismatch_count"] == 0, "expected full parity")
    expect(payload["max_abs_error"] <= 0.001, "max error too high")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["inference_ready"] is False, "must not claim inference")


def main():
    if len(sys.argv) < 3:
        print(
            "usage: session_token_ffn_logits_smoke.py <cubulate> <model.gguf> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]

    write_session_token_ffn_logits_fixture(model)

    rc, first = run_json(
        [
            binary,
            "cuda-session-token-ffn-logits-smoke",
            str(model),
            *extra_args,
            "--layer",
            "0",
            "--prompt-token-index",
            "1",
            "--logits-limit",
            "4",
        ]
    )
    expect(rc == 0, "session token FFN logits smoke should pass")
    assert_payload(first, model, 1, 4)

    rc, repeated = run_json(
        [
            binary,
            "cuda-session-token-ffn-logits-smoke",
            str(model),
            *extra_args,
            "--layer",
            "0",
            "--prompt-token-index",
            "1",
            "--logits-limit",
            "6",
            "--repeat",
            "3",
        ]
    )
    expect(rc == 0, "repeated session token FFN logits smoke should pass")
    assert_payload(repeated, model, 3, 6)

    bad_limit = run_failure(
        [
            binary,
            "cuda-session-token-ffn-logits-smoke",
            str(model),
            *extra_args,
            "--layer",
            "0",
            "--prompt-token-index",
            "1",
            "--logits-limit",
            "0",
        ]
    )
    expect(bad_limit.returncode != 0, "bad logits limit should fail")
    expect("logits-limit" in bad_limit.stderr, "unexpected logits-limit error")

    missing_output = run_failure(
        [
            binary,
            "cuda-session-token-ffn-logits-smoke",
            str(model),
            *extra_args,
            "--layer",
            "0",
            "--prompt-token-index",
            "1",
            "--output-tensor",
            "missing.weight",
        ]
    )
    expect(missing_output.returncode != 0, "missing output should fail")
    expect("missing.weight" in missing_output.stderr, "unexpected missing output error")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"session token FFN logits smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
