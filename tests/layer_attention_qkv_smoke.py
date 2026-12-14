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


def write_metadata_string(handle, key: str, value: str) -> None:
    write_string(handle, key)
    handle.write(struct.pack("<I", 8))
    write_string(handle, value)


def write_metadata_u32(handle, key: str, value: int) -> None:
    write_string(handle, key)
    handle.write(struct.pack("<I", 4))
    handle.write(struct.pack("<I", value))


def write_tensor_info(handle, name: str, ggml_type: int, dims: list[int], data_offset: int) -> None:
    write_string(handle, name)
    handle.write(struct.pack("<I", len(dims)))
    for dim in dims:
        handle.write(struct.pack("<Q", dim))
    handle.write(struct.pack("<I", ggml_type))
    handle.write(struct.pack("<Q", data_offset))


def f32_payload(values: list[float]) -> bytes:
    return b"".join(struct.pack("<f", value) for value in values)


def write_attention_qkv_fixture(path: Path) -> None:
    hidden = 64
    q_size = 16
    kv_size = 8
    tensors: list[tuple[str, int, list[int], bytes]] = [
        ("blk.0.attn_norm.weight", 0, [hidden], f32_payload([1.0] * hidden)),
        ("blk.0.attn_q_norm.weight", 0, [q_size], f32_payload([1.0] * q_size)),
        ("blk.0.attn_k_norm.weight", 0, [kv_size], f32_payload([1.0] * kv_size)),
        ("blk.0.attn_q.weight", 13, [hidden, q_size], cuda_linear_smoke.q5_k_sample_block() * 4),
        ("blk.0.attn_k.weight", 13, [hidden, kv_size], cuda_linear_smoke.q5_k_sample_block() * 2),
        ("blk.0.attn_v.weight", 13, [hidden, kv_size], cuda_linear_smoke.q5_k_sample_block() * 2),
        (
            "blk.0.attn_output.weight",
            13,
            [q_size, hidden],
            cuda_linear_smoke.q5_k_sample_block() * 4,
        ),
    ]

    alignment = 64
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, len(tensors), 4))
        write_metadata_string(handle, "general.architecture", "lfm2")
        write_metadata_u32(handle, "general.alignment", alignment)
        write_metadata_u32(handle, "general.context_length", 128)
        write_metadata_u32(handle, "lfm2.block_count", 1)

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
    result = subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return result.returncode, result.stdout, result.stderr


def assert_payload(payload: dict, model: Path, vector_mode: str) -> None:
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == "cuda_resident_to_layer_workspace", "unexpected source")
    expect(payload["operation"] == "cuda_layer_attention_qkv_smoke", "unexpected operation")
    expect(payload["attention_execution_ready"] is False, "must not claim attention execution")
    expect(payload["attention_scores_ready"] is False, "must not claim attention scores")
    expect(payload["kv_writes_ready"] is False, "must not claim KV writes")
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(numeric(payload, "layer_index") == 0, "unexpected layer")
    expect(payload["layer_execution_plan_ready"] is True, "expected ready plan")
    expect(payload["layer_shape_contract_ready"] is True, "expected ready shape contract")
    expect(payload["workspace_ready"] is True, "expected ready workspace")
    expect(payload["has_attention"] is True, "expected attention")
    expect(payload["attention_shape_ready"] is True, "expected attention shape")
    expect(numeric(payload, "hidden_size") == 64, "unexpected hidden")
    expect(numeric(payload, "attention_q_size") == 16, "unexpected q size")
    expect(numeric(payload, "attention_kv_size") == 8, "unexpected kv size")
    expect(payload["vector_mode"] == vector_mode, "unexpected vector mode")
    expect(numeric(payload, "input_count") == 64, "unexpected input count")
    expect(numeric(payload, "input_bytes") == 256, "unexpected input bytes")

    expect(payload["q_tensor_name"] == "blk.0.attn_q.weight", "unexpected q tensor")
    expect(payload["q_role"] == "attn_q.weight", "unexpected q role")
    expect(payload["q_type"] == "Q5_K", "unexpected q type")
    expect(numeric(payload, "q_ggml_type") == 13, "unexpected q ggml type")
    expect(payload["q_dimensions"] == [64, 16], "unexpected q dims")
    expect(numeric(payload, "q_resident_buffer_bytes") == 704, "unexpected q resident bytes")
    expect(numeric(payload, "q_required_encoded_bytes") == 704, "unexpected q encoded bytes")
    expect(payload["q_workspace_buffer_name"] == "attention_q", "unexpected q workspace")
    expect(numeric(payload, "q_workspace_bytes") == 64, "unexpected q workspace bytes")
    expect(numeric(payload, "q_output_bytes") == 64, "unexpected q output bytes")

    expect(payload["k_tensor_name"] == "blk.0.attn_k.weight", "unexpected k tensor")
    expect(payload["k_role"] == "attn_k.weight", "unexpected k role")
    expect(payload["k_type"] == "Q5_K", "unexpected k type")
    expect(numeric(payload, "k_ggml_type") == 13, "unexpected k ggml type")
    expect(payload["k_dimensions"] == [64, 8], "unexpected k dims")
    expect(numeric(payload, "k_resident_buffer_bytes") == 352, "unexpected k resident bytes")
    expect(numeric(payload, "k_required_encoded_bytes") == 352, "unexpected k encoded bytes")
    expect(payload["k_workspace_buffer_name"] == "attention_k", "unexpected k workspace")
    expect(numeric(payload, "k_workspace_bytes") == 32, "unexpected k workspace bytes")
    expect(numeric(payload, "k_output_bytes") == 32, "unexpected k output bytes")

    expect(payload["v_tensor_name"] == "blk.0.attn_v.weight", "unexpected v tensor")
    expect(payload["v_role"] == "attn_v.weight", "unexpected v role")
    expect(payload["v_type"] == "Q5_K", "unexpected v type")
    expect(numeric(payload, "v_ggml_type") == 13, "unexpected v ggml type")
    expect(payload["v_dimensions"] == [64, 8], "unexpected v dims")
    expect(numeric(payload, "v_resident_buffer_bytes") == 352, "unexpected v resident bytes")
    expect(numeric(payload, "v_required_encoded_bytes") == 352, "unexpected v encoded bytes")
    expect(payload["v_workspace_buffer_name"] == "attention_v", "unexpected v workspace")
    expect(numeric(payload, "v_workspace_bytes") == 32, "unexpected v workspace bytes")
    expect(numeric(payload, "v_output_bytes") == 32, "unexpected v output bytes")

    expect(payload["q_mismatch_count"] == 0, "q parity failed")
    expect(payload["k_mismatch_count"] == 0, "k parity failed")
    expect(payload["v_mismatch_count"] == 0, "v parity failed")
    expect(payload["q_max_abs_error"] <= 0.0001, "q error too high")
    expect(payload["k_max_abs_error"] <= 0.0001, "k error too high")
    expect(payload["v_max_abs_error"] <= 0.0001, "v error too high")
    expect(payload["mismatch_count"] == 0, "expected full parity")
    expect(payload["max_abs_error"] <= 0.0001, "max error too high")
    expect(payload["resident_tensor_count"] == 7, "unexpected resident tensor count")
    expect(payload["bound_weight_count"] == 7, "unexpected bound weight count")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["inference_ready"] is False, "must not claim inference")


def main():
    if len(sys.argv) < 3:
        print(
            "usage: layer_attention_qkv_smoke.py <cubulate> <model.gguf> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    write_attention_qkv_fixture(model)

    rc, ramp = run_json(
        [binary, "cuda-layer-attention-qkv-smoke", str(model), *extra_args, "--layer", "0"]
    )
    expect(rc == 0, "ramp attention QKV smoke should pass")
    assert_payload(ramp, model, "ramp")

    rc, onehot = run_json(
        [
            binary,
            "cuda-layer-attention-qkv-smoke",
            str(model),
            *extra_args,
            "--layer",
            "0",
            "--vector-mode",
            "onehot",
            "--onehot-index",
            "3",
        ]
    )
    expect(rc == 0, "onehot attention QKV smoke should pass")
    assert_payload(onehot, model, "onehot")
    expect(numeric(onehot, "onehot_index") == 3, "unexpected onehot index")

    rc, stdout, stderr = run_failure(
        [
            binary,
            "cuda-layer-attention-qkv-smoke",
            str(model),
            *extra_args,
            "--layer",
            "0",
            "--vector-mode",
            "onehot",
            "--onehot-index",
            "64",
        ]
    )
    expect(rc != 0, "bad onehot index should fail")
    expect(stdout == "", "bad onehot index should not emit success JSON")
    expect("onehot-index" in stderr, "unexpected onehot error")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"layer attention qkv smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
