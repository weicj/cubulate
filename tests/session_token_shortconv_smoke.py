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


def write_session_token_shortconv_fixture(path: Path) -> None:
    hidden = 64
    kernel = 3
    vocab = 16
    tokens = ["<s>", "</s>", "h", "e", "l", "o", "he", "hel", "hell", "hello", "\u0120"]
    merges = ["h e", "he l", "hel l", "hell o"]
    conv_values = [
        ((channel + 1) * (slot + 1)) * 0.03125
        for channel in range(hidden)
        for slot in range(kernel)
    ]
    tensors: list[tuple[str, int, list[int], bytes]] = [
        ("token_embd.weight", 13, [hidden, vocab], cuda_linear_smoke.q5_k_sample_block() * 4),
        (
            "blk.0.shortconv.in_proj.weight",
            13,
            [hidden, hidden * 3],
            cuda_linear_smoke.q5_k_sample_block() * 48,
        ),
        ("blk.0.shortconv.conv.weight", 0, [kernel, hidden], f32_payload(conv_values)),
        (
            "blk.0.shortconv.out_proj.weight",
            13,
            [hidden, hidden],
            cuda_linear_smoke.q5_k_sample_block() * 16,
        ),
    ]

    alignment = 64
    metadata_count = 18
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, len(tensors), metadata_count))
        write_scalar_metadata(handle, "general.architecture", 8, "lfm2")
        write_scalar_metadata(handle, "general.alignment", 4, alignment)
        write_scalar_metadata(handle, "general.context_length", 4, 4096)
        write_scalar_metadata(handle, "lfm2.block_count", 4, 1)
        write_scalar_metadata(handle, "lfm2.context_length", 4, 4096)
        write_scalar_metadata(handle, "lfm2.embedding_length", 4, hidden)
        write_scalar_metadata(handle, "lfm2.attention.head_count", 4, 16)
        write_i32_array_metadata(handle, "lfm2.attention.head_count_kv", [8])
        write_scalar_metadata(handle, "lfm2.shortconv.l_cache", 4, kernel)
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


def assert_payload(payload: dict, model: Path, repeat: int, state_mode: str) -> None:
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == "cuda_session", "unexpected source")
    expect(payload["operation"] == "session_token_shortconv_smoke", "unexpected operation")
    expect(payload["session_prepared"] is True, "expected prepared session")
    expect(payload["session_layer_runner_ready"] is True, "expected session layer runner")
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(payload["architecture"] == "lfm2", "unexpected architecture")
    expect(numeric(payload, "prompt_bytes") == 5, "unexpected prompt bytes")
    expect(payload["token_ids"] == [0, 9, 1], "unexpected token ids")
    expect(numeric(payload, "token_count") == 3, "unexpected token count")
    expect(numeric(payload, "prompt_token_index") == 1, "unexpected prompt token index")
    expect(numeric(payload, "prompt_token_id") == 9, "unexpected prompt token id")
    expect(payload["encoding_kind"] == "preliminary_byte_bpe", "unexpected encoding kind")
    expect(payload["encoding_preliminary"] is True, "expected preliminary encoding")
    expect(numeric(payload, "kv_layer_count") == 1, "unexpected KV layer count")
    expect(numeric(payload, "kv_bytes_total") == 16384, "unexpected KV bytes")
    expect(payload["embedding_tensor_name"] == "token_embd.weight", "bad embedding tensor")
    expect(payload["embedding_type"] == "Q5_K", "bad embedding type")
    expect(numeric(payload, "embedding_ggml_type") == 13, "bad embedding ggml type")
    expect(payload["embedding_dimensions"] == [64, 16], "bad embedding dims")
    expect(numeric(payload, "embedding_required_encoded_bytes") == 704, "bad embedding bytes")
    expect(numeric(payload, "layer_index") == 0, "unexpected layer")
    expect(payload["layer_execution_plan_ready"] is True, "expected ready plan")
    expect(payload["layer_shape_contract_ready"] is True, "expected ready contract")
    expect(payload["workspace_ready"] is True, "expected ready workspace")
    expect(payload["has_shortconv"] is True, "expected shortconv")
    expect(payload["shortconv_shape_ready"] is True, "expected shortconv shape")
    expect(numeric(payload, "hidden_size") == 64, "unexpected hidden")
    expect(numeric(payload, "vocab_size") == 16, "unexpected vocab")
    expect(numeric(payload, "shortconv_projection_size") == 192, "unexpected projection")
    expect(numeric(payload, "shortconv_kernel_size") == 3, "unexpected kernel")
    expect(numeric(payload, "shortconv_channel_size") == 64, "unexpected channel")
    expect(numeric(payload, "shortconv_state_size") == 192, "unexpected state size")
    expect(payload["input_source"] == "prompt_embedding", "unexpected input source")
    expect(numeric(payload, "repeat") == repeat, "unexpected repeat")
    expect(payload["state_mode"] == state_mode, "unexpected state mode")
    expect(payload["workspace_reuse_enabled"] is True, "expected workspace reuse")
    expect(numeric(payload, "workspace_allocation_count") == 1, "workspace should allocate once")
    expected_resets = repeat if state_mode == "reset" else 1
    expect(numeric(payload, "state_reset_count") == expected_resets, "unexpected state resets")
    expect(numeric(payload, "workspace_buffer_count") >= 4, "unexpected workspace buffer count")
    expect(numeric(payload, "workspace_planned_bytes_total") >= 2048, "bad planned workspace bytes")
    expect(numeric(payload, "workspace_allocated_bytes_total") >= 2048, "bad allocated workspace bytes")
    expect(numeric(payload, "workspace_max_buffer_bytes") >= 768, "bad max workspace bytes")
    expect(numeric(payload, "runner_cached_executor_count") == 1, "unexpected cached executor count")
    expect(numeric(payload, "runner_executor_create_count") == 1, "unexpected executor create count")
    expect(numeric(payload, "runner_executor_hit_count") == max(0, repeat - 1), "unexpected hit count")
    expect(numeric(payload, "input_count") == 64, "unexpected input count")
    expect(numeric(payload, "input_bytes") == 256, "unexpected input bytes")
    expect(payload["in_proj_tensor_name"] == "blk.0.shortconv.in_proj.weight", "bad in_proj")
    expect(payload["in_proj_role"] == "shortconv.in_proj.weight", "bad in_proj role")
    expect(payload["in_proj_type"] == "Q5_K", "bad in_proj type")
    expect(payload["in_proj_dimensions"] == [64, 192], "bad in_proj dims")
    expect(numeric(payload, "in_proj_required_encoded_bytes") == 8448, "bad in_proj bytes")
    expect(payload["conv_tensor_name"] == "blk.0.shortconv.conv.weight", "bad conv")
    expect(payload["conv_role"] == "shortconv.conv.weight", "bad conv role")
    expect(payload["conv_type"] == "F32", "bad conv type")
    expect(payload["conv_dimensions"] == [3, 64], "bad conv dims")
    expect(numeric(payload, "conv_required_bytes") == 768, "bad conv bytes")
    expect(payload["out_proj_tensor_name"] == "blk.0.shortconv.out_proj.weight", "bad out_proj")
    expect(payload["out_proj_role"] == "shortconv.out_proj.weight", "bad out_proj role")
    expect(payload["out_proj_type"] == "Q5_K", "bad out_proj type")
    expect(payload["out_proj_dimensions"] == [64, 64], "bad out_proj dims")
    expect(numeric(payload, "out_proj_required_encoded_bytes") == 2816, "bad out_proj bytes")
    expect(payload["projection_workspace_buffer_name"] == "shortconv_projection", "bad proj ws")
    expect(numeric(payload, "projection_workspace_bytes") == 768, "bad proj ws bytes")
    expect(payload["state_workspace_buffer_name"] == "shortconv_state", "bad state ws")
    expect(numeric(payload, "state_workspace_bytes") == 768, "bad state ws bytes")
    expect(payload["conv_output_workspace_buffer_name"] == "shortconv_output", "bad conv ws")
    expect(numeric(payload, "conv_output_workspace_bytes") == 256, "bad conv ws bytes")
    expect(payload["output_workspace_buffer_name"] == "residual", "bad output ws")
    expect(numeric(payload, "output_workspace_bytes") == 256, "bad output ws bytes")
    expect(numeric(payload, "projection_output_bytes") == 768, "bad projection bytes")
    expect(numeric(payload, "conv_output_bytes") == 256, "bad conv output bytes")
    expect(numeric(payload, "output_bytes") == 256, "bad output bytes")
    expect(numeric(payload, "resident_tensor_count") >= 4, "unexpected resident count")
    expect(numeric(payload, "bound_weight_count") >= 3, "unexpected bound count")
    expect(numeric(payload, "prepare_wall_ms") >= 0, "prepare_wall_ms must be non-negative")
    expect(payload["input_mismatch_count"] == 0, "input parity failed")
    expect(payload["projection_mismatch_count"] == 0, "projection parity failed")
    expect(payload["state_mismatch_count"] == 0, "state parity failed")
    expect(payload["conv_mismatch_count"] == 0, "conv parity failed")
    expect(payload["output_mismatch_count"] == 0, "output parity failed")
    expect(payload["input_max_abs_error"] <= 0.0001, "input error too high")
    expect(payload["projection_max_abs_error"] <= 0.0001, "projection error too high")
    expect(payload["state_max_abs_error"] <= 0.0001, "state error too high")
    expect(payload["conv_max_abs_error"] <= 0.0001, "conv error too high")
    expect(payload["output_max_abs_error"] <= 0.0001, "output error too high")
    expect(payload["mismatch_count"] == 0, "expected full parity")
    expect(payload["max_abs_error"] <= 0.0001, "max error too high")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["inference_ready"] is False, "must not claim inference")


def main():
    if len(sys.argv) < 3:
        print("usage: session_token_shortconv_smoke.py <cubulate> <model.gguf> [cuda args...]", file=sys.stderr)
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    write_session_token_shortconv_fixture(model)

    base = [
        binary,
        "cuda-session-token-shortconv-smoke",
        str(model),
        *extra_args,
        "--layer",
        "0",
        "--prompt-token-index",
        "1",
    ]
    rc, single = run_json(base)
    expect(rc == 0, "single session token shortconv smoke should pass")
    assert_payload(single, model, repeat=1, state_mode="reset")

    rc, rolling = run_json([*base, "--repeat", "4", "--state-mode", "rolling"])
    expect(rc == 0, "rolling session token shortconv smoke should pass")
    assert_payload(rolling, model, repeat=4, state_mode="rolling")

    rc, reset = run_json([*base, "--repeat", "2", "--state-mode", "reset"])
    expect(rc == 0, "reset session token shortconv smoke should pass")
    assert_payload(reset, model, repeat=2, state_mode="reset")

    bad_repeat = run_failure([*base, "--repeat", "0"])
    expect(bad_repeat.returncode != 0, "bad repeat should fail")
    expect("repeat" in bad_repeat.stderr, "unexpected repeat error")

    bad_index = run_failure(
        [
            binary,
            "cuda-session-token-shortconv-smoke",
            str(model),
            *extra_args,
            "--layer",
            "0",
            "--prompt-token-index",
            "99",
        ]
    )
    expect(bad_index.returncode != 0, "bad prompt index should fail")
    expect("prompt_token_index" in bad_index.stderr, "unexpected prompt index error")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"session token shortconv smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
