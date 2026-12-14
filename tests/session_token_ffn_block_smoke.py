#!/usr/bin/env python3
import json
import struct
import subprocess
import sys
from pathlib import Path

import cuda_linear_smoke


def write_string(handle, value: str) -> None:
    data = value.encode("utf-8")
    handle.write(struct.pack("<Q", len(data)))
    handle.write(data)


def write_padding(handle, alignment: int) -> None:
    position = handle.tell()
    padding = (-position) % alignment
    handle.write(b"\0" * padding)


def write_scalar_metadata(handle, key: str, value_type: int, value: int | str) -> None:
    write_string(handle, key)
    handle.write(struct.pack("<I", value_type))
    if value_type == 4:
        handle.write(struct.pack("<I", int(value)))
    elif value_type == 8:
        write_string(handle, str(value))
    else:
        raise ValueError(f"unsupported metadata type: {value_type}")


def write_i32_array_metadata(handle, key: str, values: list[int]) -> None:
    write_string(handle, key)
    handle.write(struct.pack("<I", 9))
    handle.write(struct.pack("<I", 5))
    handle.write(struct.pack("<Q", len(values)))
    for value in values:
        handle.write(struct.pack("<i", value))


def write_string_array_metadata(handle, key: str, values: list[str]) -> None:
    write_string(handle, key)
    handle.write(struct.pack("<I", 9))
    handle.write(struct.pack("<I", 8))
    handle.write(struct.pack("<Q", len(values)))
    for value in values:
        write_string(handle, value)


def write_tensor_info(handle, name: str, ggml_type: int, dims: list[int], data_offset: int) -> None:
    write_string(handle, name)
    handle.write(struct.pack("<I", len(dims)))
    for dim in dims:
        handle.write(struct.pack("<Q", dim))
    handle.write(struct.pack("<I", ggml_type))
    handle.write(struct.pack("<Q", data_offset))


def f32_payload(values: list[float]) -> bytes:
    return b"".join(struct.pack("<f", value) for value in values)


def write_session_token_ffn_block_fixture(path: Path) -> None:
    hidden = 64
    intermediate = 8
    vocab = 16
    tokens = ["<s>", "</s>", "h", "e", "l", "o", "he", "hel", "hell", "hello", "\u0120"]
    merges = ["h e", "he l", "hel l", "hell o"]
    tensors: list[tuple[str, int, list[int], bytes]] = [
        ("token_embd.weight", 13, [hidden, vocab], cuda_linear_smoke.q5_k_sample_block() * 4),
        (
            "blk.0.ffn_norm.weight",
            0,
            [hidden],
            f32_payload([1.0 + (i % 7) * 0.03125 for i in range(hidden)]),
        ),
        ("blk.0.ffn_gate.weight", 13, [hidden, intermediate], cuda_linear_smoke.q5_k_sample_block() * 2),
        ("blk.0.ffn_up.weight", 14, [hidden, intermediate], cuda_linear_smoke.q6_k_sample_block() * 2),
        ("blk.0.ffn_down.weight", 12, [intermediate, hidden], cuda_linear_smoke.q4_k_sample_block() * 2),
    ]

    alignment = 64
    metadata_count = 17
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, len(tensors), metadata_count))
        write_scalar_metadata(handle, "general.architecture", 8, "llama")
        write_scalar_metadata(handle, "general.alignment", 4, alignment)
        write_scalar_metadata(handle, "general.context_length", 4, 4096)
        write_scalar_metadata(handle, "llama.block_count", 4, 1)
        write_scalar_metadata(handle, "llama.context_length", 4, 4096)
        write_scalar_metadata(handle, "llama.embedding_length", 4, hidden)
        write_scalar_metadata(handle, "llama.attention.head_count", 4, 16)
        write_i32_array_metadata(handle, "llama.attention.head_count_kv", [8])
        write_scalar_metadata(handle, "tokenizer.ggml.model", 8, "gpt2")
        write_scalar_metadata(handle, "tokenizer.ggml.type", 8, "bpe")
        write_string_array_metadata(handle, "tokenizer.ggml.tokens", tokens)
        write_string_array_metadata(handle, "tokenizer.ggml.merges", merges)
        write_scalar_metadata(handle, "tokenizer.ggml.bos_token_id", 4, 0)
        write_scalar_metadata(handle, "tokenizer.ggml.eos_token_id", 4, 1)
        write_scalar_metadata(handle, "tokenizer.ggml.unk_token_id", 4, 0)
        write_scalar_metadata(handle, "tokenizer.ggml.pad_token_id", 4, 3)
        write_scalar_metadata(handle, "tokenizer.chat_template", 8, "{{ bos_token }}{{ messages }}")

        offset = 0
        for name, ggml_type, dims, payload in tensors:
            write_tensor_info(handle, name, ggml_type, dims, offset)
            offset += len(payload)

        write_padding(handle, alignment)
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


def assert_payload(payload: dict, model: Path, repeat: int) -> None:
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == "cuda_session", "unexpected source")
    expect(payload["operation"] == "session_token_ffn_block_smoke", "unexpected operation")
    expect(payload["session_prepared"] is True, "expected prepared session")
    expect(payload["session_layer_runner_ready"] is True, "expected session layer runner")
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(numeric(payload, "prompt_bytes") == 5, "unexpected prompt bytes")
    expect(payload["token_ids"] == [0, 9, 1], "unexpected token ids")
    expect(numeric(payload, "token_count") == 3, "unexpected token count")
    expect(payload["encoding_kind"] == "preliminary_byte_bpe", "unexpected encoding kind")
    expect(payload["encoding_preliminary"] is True, "expected preliminary encoding")
    expect(numeric(payload, "kv_layer_count") == 1, "unexpected KV layer count")
    expect(numeric(payload, "kv_bytes_total") == 16384, "unexpected KV bytes")
    expect(numeric(payload, "prompt_token_index") == 1, "unexpected prompt token index")
    expect(numeric(payload, "prompt_token_id") == 9, "unexpected prompt token id")
    expect(payload["embedding_tensor_name"] == "token_embd.weight", "unexpected embedding tensor")
    expect(payload["embedding_type"] == "Q5_K", "unexpected embedding type")
    expect(numeric(payload, "embedding_ggml_type") == 13, "unexpected embedding ggml type")
    expect(payload["embedding_dimensions"] == [64, 16], "unexpected embedding dimensions")
    expect(numeric(payload, "embedding_resident_buffer_bytes") >= 704, "unexpected embedding bytes")
    expect(numeric(payload, "embedding_required_encoded_bytes") == 704, "bad embedding required bytes")
    expect(numeric(payload, "layer_index") == 0, "unexpected layer")
    expect(payload["layer_execution_plan_ready"] is True, "expected ready plan")
    expect(payload["layer_shape_contract_ready"] is True, "expected ready contract")
    expect(numeric(payload, "hidden_size") == 64, "unexpected hidden")
    expect(numeric(payload, "ffn_intermediate_size") == 8, "unexpected intermediate")
    expect(payload["norm_tensor_name"] == "blk.0.ffn_norm.weight", "unexpected norm tensor")
    expect(payload["norm_role"] == "ffn_norm.weight", "unexpected norm role")
    expect(payload["norm_output_workspace_buffer_name"] == "norm_output", "bad norm workspace")
    expect(payload["ffn_output_workspace_buffer_name"] == "ffn_output", "bad ffn workspace")
    expect(payload["workspace_reuse_enabled"] is True, "expected reusable workspace path")
    expect(numeric(payload, "workspace_allocation_count") == 1, "workspace should allocate once")
    expect(numeric(payload, "workspace_buffer_count") >= 5, "unexpected workspace buffer count")
    expect(numeric(payload, "workspace_planned_bytes_total") >= 864, "unexpected planned workspace bytes")
    expect(numeric(payload, "workspace_allocated_bytes_total") >= 864, "unexpected allocated workspace bytes")
    expect(numeric(payload, "workspace_max_buffer_bytes") >= 256, "unexpected max workspace bytes")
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
    expect(numeric(payload, "norm_output_bytes") == 256, "unexpected norm bytes")
    expect(numeric(payload, "ffn_output_bytes") == 256, "unexpected ffn bytes")
    expect(numeric(payload, "residual_output_bytes") == 256, "unexpected residual bytes")
    expect(numeric(payload, "resident_tensor_count") >= 5, "unexpected resident count")
    expect(numeric(payload, "bound_weight_count") >= 5, "unexpected bound count")
    expect(numeric(payload, "prepare_wall_ms") >= 0, "prepare_wall_ms must be non-negative")
    expect(payload["input_mismatch_count"] == 0, "input hidden parity failed")
    expect(payload["norm_mismatch_count"] == 0, "norm parity failed")
    expect(payload["ffn_mismatch_count"] == 0, "ffn parity failed")
    expect(payload["output_mismatch_count"] == 0, "output parity failed")
    expect(payload["input_max_abs_error"] <= 0.0001, "input error too high")
    expect(payload["norm_max_abs_error"] <= 0.00001, "norm error too high")
    expect(payload["ffn_max_abs_error"] <= 0.001, "ffn error too high")
    expect(payload["output_max_abs_error"] <= 0.001, "output error too high")
    expect(payload["mismatch_count"] == 0, "expected full parity")
    expect(payload["max_abs_error"] <= 0.001, "max error too high")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["inference_ready"] is False, "must not claim inference")


def main():
    if len(sys.argv) < 3:
        print("usage: session_token_ffn_block_smoke.py <cubulate> <model.gguf> [cuda args...]", file=sys.stderr)
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    write_session_token_ffn_block_fixture(model)

    rc, ramp = run_json(
        [
            binary,
            "cuda-session-token-ffn-block-smoke",
            str(model),
            *extra_args,
            "--layer",
            "0",
            "--prompt-token-index",
            "1",
        ]
    )
    expect(rc == 0, "session token FFN block smoke should pass")
    assert_payload(ramp, model, 1)

    rc, repeated = run_json(
        [
            binary,
            "cuda-session-token-ffn-block-smoke",
            str(model),
            *extra_args,
            "--layer",
            "0",
            "--prompt-token-index",
            "1",
            "--repeat",
            "3",
        ]
    )
    expect(rc == 0, "repeated session token FFN block smoke should pass")
    assert_payload(repeated, model, 3)

    bad_epsilon = run_failure(
        [
            binary,
            "cuda-session-token-ffn-block-smoke",
            str(model),
            *extra_args,
            "--layer",
            "0",
            "--prompt-token-index",
            "1",
            "--epsilon",
            "0",
        ]
    )
    expect(bad_epsilon.returncode != 0, "bad epsilon should fail")
    expect("epsilon" in bad_epsilon.stderr, "unexpected epsilon error")

    bad_repeat = run_failure(
        [
            binary,
            "cuda-session-token-ffn-block-smoke",
            str(model),
            *extra_args,
            "--layer",
            "0",
            "--prompt-token-index",
            "1",
            "--repeat",
            "0",
        ]
    )
    expect(bad_repeat.returncode != 0, "bad repeat should fail")
    expect("repeat" in bad_repeat.stderr, "unexpected repeat error")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"session token FFN block smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
