#!/usr/bin/env python3
import json
import struct
import subprocess
import sys
from pathlib import Path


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


def q5_k_sample_block() -> bytes:
    data = bytearray(176)
    data[0:2] = struct.pack("<H", 0x3C00)
    data[2:4] = struct.pack("<H", 0x0000)
    data[4] = 1
    data[16] = 0x01
    data[48] = 0x01
    data[49] = 0x02
    data[50] = 0x03
    data[51] = 0x04
    return bytes(data)


def q6_k_sample_block() -> bytes:
    data = bytearray(210)
    data[0] = 0x10
    data[1] = 0x2F
    data[32] = 0x13
    data[64] = 0x52
    data[96] = 0x80
    data[128] = 0x4B
    data[192] = 2
    data[194] = 3
    data[196] = 255
    data[198] = 4
    data[208:210] = struct.pack("<H", 0x3C00)
    return bytes(data)


def write_tensor_info(handle, name: str, ggml_type: int, dims: list[int], data_offset: int) -> None:
    write_string(handle, name)
    handle.write(struct.pack("<I", len(dims)))
    for dim in dims:
        handle.write(struct.pack("<Q", dim))
    handle.write(struct.pack("<I", ggml_type))
    handle.write(struct.pack("<Q", data_offset))


def write_session_logits_fixture(path: Path) -> None:
    embedding = q5_k_sample_block() * 4
    output = q6_k_sample_block() * 4
    tokens = ["<s>", "</s>", "h", "e", "l", "o", "he", "hel", "hell", "hello", "\u0120"]
    merges = ["h e", "he l", "hel l", "hell o"]

    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, 2, 17))

        write_scalar_metadata(handle, "general.architecture", 8, "llama")
        write_scalar_metadata(handle, "general.alignment", 4, 64)
        write_scalar_metadata(handle, "general.context_length", 4, 4096)
        write_scalar_metadata(handle, "llama.block_count", 4, 2)
        write_scalar_metadata(handle, "llama.context_length", 4, 4096)
        write_scalar_metadata(handle, "llama.embedding_length", 4, 64)
        write_scalar_metadata(handle, "llama.attention.head_count", 4, 16)
        write_i32_array_metadata(handle, "llama.attention.head_count_kv", [8, 0])
        write_scalar_metadata(handle, "tokenizer.ggml.model", 8, "gpt2")
        write_scalar_metadata(handle, "tokenizer.ggml.type", 8, "bpe")
        write_string_array_metadata(handle, "tokenizer.ggml.tokens", tokens)
        write_string_array_metadata(handle, "tokenizer.ggml.merges", merges)
        write_scalar_metadata(handle, "tokenizer.ggml.bos_token_id", 4, 0)
        write_scalar_metadata(handle, "tokenizer.ggml.eos_token_id", 4, 1)
        write_scalar_metadata(handle, "tokenizer.ggml.unk_token_id", 4, 0)
        write_scalar_metadata(handle, "tokenizer.ggml.pad_token_id", 4, 3)
        write_scalar_metadata(handle, "tokenizer.chat_template", 8, "{{ bos_token }}{{ messages }}")

        dims = [64, 16]
        write_tensor_info(handle, "token_embd.weight", 13, dims, 0)
        write_tensor_info(handle, "output.weight", 14, dims, len(embedding))

        write_padding(handle, 64)
        handle.write(embedding)
        handle.write(output)


def expect(condition, message):
    if not condition:
        raise RuntimeError(message)


def numeric(payload, field):
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return value
    raise RuntimeError(f"expected numeric {field}")


def without_option(args: list[str], option: str) -> list[str]:
    filtered: list[str] = []
    index = 0
    while index < len(args):
        if args[index] == option:
            index += 2
            continue
        filtered.append(args[index])
        index += 1
    return filtered


def main():
    if len(sys.argv) < 3:
        print("usage: session_logits_smoke.py <cubulate> <model.gguf> [args...]", file=sys.stderr)
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    write_session_logits_fixture(model)
    result = subprocess.run(
        [binary, "cuda-session-logits-smoke", str(model), *extra_args],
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
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == "cuda_session", "unexpected source")
    expect(payload["operation"] == "session_logits_smoke", "unexpected operation")
    expect(payload["session_prepared"] is True, "expected prepared session")
    expect(payload["runtime_logits_ready"] is True, "expected runtime logits readiness")
    expect(payload["orientation"] == "rows=dimensions[1],cols=dimensions[0]", "bad orientation")
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected file path")
    expect(numeric(payload, "prompt_bytes") == 5, "unexpected prompt_bytes")
    expect(payload["token_ids"] == [0, 9, 1], "unexpected token ids")
    expect(numeric(payload, "token_count") == 3, "unexpected token_count")
    expect(numeric(payload, "prompt_token_index") == 1, "unexpected prompt_token_index")
    expect(numeric(payload, "prompt_token_id") == 9, "unexpected prompt_token_id")
    expect(numeric(payload, "token_id") == 9, "unexpected runtime token_id")
    expect(payload["encoding_kind"] == "preliminary_byte_bpe", "unexpected encoding kind")
    expect(payload["encoding_preliminary"] is True, "expected preliminary encoding")
    expect(payload["embedding_tensor_name"] == "token_embd.weight", "unexpected embedding tensor")
    expect(payload["output_tensor_name"] == "output.weight", "unexpected output tensor")
    expect(numeric(payload, "hidden_output_count") == numeric(payload, "hidden_size"), "bad hidden")
    expect(numeric(payload, "logits_output_count") == 4, "unexpected logits count")
    expect(numeric(payload, "logits_output_bytes") == 16, "unexpected logits bytes")
    expect(numeric(payload, "kv_layer_count") == 2, "unexpected KV layer count")
    expect(numeric(payload, "kv_bytes_total") == 49152, "unexpected KV bytes")
    expect(numeric(payload, "prepare_wall_ms") >= 0, "prepare_wall_ms must be non-negative")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["inference_ready"] is False, "must not claim inference")

    invalid_args = without_option(extra_args, "--prompt-token-index")
    invalid = subprocess.run(
        [
            binary,
            "cuda-session-logits-smoke",
            str(model),
            *invalid_args,
            "--prompt-token-index",
            "3",
        ],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(invalid.returncode != 0, "out-of-range prompt token index should fail")
    expect("prompt_token_index is out of range" in invalid.stderr, invalid.stderr)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"session logits smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
