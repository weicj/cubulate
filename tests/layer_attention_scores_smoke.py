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


def write_metadata_i32_array(handle, key: str, values: list[int]) -> None:
    write_string(handle, key)
    handle.write(struct.pack("<I", 9))
    handle.write(struct.pack("<I", 5))
    handle.write(struct.pack("<Q", len(values)))
    for value in values:
        handle.write(struct.pack("<i", value))


def write_tensor_info(handle, name: str, ggml_type: int, dims: list[int], data_offset: int) -> None:
    write_string(handle, name)
    handle.write(struct.pack("<I", len(dims)))
    for dim in dims:
        handle.write(struct.pack("<Q", dim))
    handle.write(struct.pack("<I", ggml_type))
    handle.write(struct.pack("<Q", data_offset))


def f32_payload(values: list[float]) -> bytes:
    return b"".join(struct.pack("<f", value) for value in values)


def write_attention_scores_fixture(path: Path) -> None:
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
    metadata_count = 8
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, len(tensors), metadata_count))
        write_metadata_string(handle, "general.architecture", "lfm2")
        write_metadata_u32(handle, "general.alignment", alignment)
        write_metadata_u32(handle, "general.context_length", 128)
        write_metadata_u32(handle, "lfm2.block_count", 1)
        write_metadata_u32(handle, "lfm2.context_length", 128)
        write_metadata_u32(handle, "lfm2.embedding_length", q_size)
        write_metadata_u32(handle, "lfm2.attention.head_count", 4)
        write_metadata_i32_array(handle, "lfm2.attention.head_count_kv", [2])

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
    expect(payload["source"] == "cuda_resident_attention_qk_scores", "unexpected source")
    expect(payload["operation"] == "cuda_layer_attention_scores_smoke", "unexpected operation")
    expect(payload["attention_scores_ready"] is True, "expected scores readiness")
    expect(payload["attention_execution_ready"] is False, "must not claim attention execution")
    expect(payload["kv_writes_ready"] is False, "must not claim KV writes")
    expect(payload["inference_ready"] is False, "must not claim inference")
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
    expect(numeric(payload, "head_count") == 4, "unexpected head count")
    expect(numeric(payload, "head_dim") == 4, "unexpected head dim")
    expect(numeric(payload, "kv_head_count") == 2, "unexpected kv head count")
    expect(numeric(payload, "q_heads_per_kv_head") == 2, "unexpected GQA grouping")
    expect(abs(float(payload["score_scale"]) - 0.5) <= 0.000001, "unexpected score scale")
    expect(numeric(payload, "score_count") == 4, "unexpected score count")
    expect(payload["vector_mode"] == vector_mode, "unexpected vector mode")
    expect(numeric(payload, "input_count") == 64, "unexpected input count")
    expect(numeric(payload, "input_bytes") == 256, "unexpected input bytes")

    expect(payload["q_tensor_name"] == "blk.0.attn_q.weight", "unexpected q tensor")
    expect(payload["q_type"] == "Q5_K", "unexpected q type")
    expect(payload["q_dimensions"] == [64, 16], "unexpected q dims")
    expect(payload["q_workspace_buffer_name"] == "attention_q", "unexpected q workspace")
    expect(numeric(payload, "q_workspace_bytes") == 64, "unexpected q workspace bytes")
    expect(numeric(payload, "q_output_bytes") == 64, "unexpected q output bytes")

    expect(payload["k_tensor_name"] == "blk.0.attn_k.weight", "unexpected k tensor")
    expect(payload["k_type"] == "Q5_K", "unexpected k type")
    expect(payload["k_dimensions"] == [64, 8], "unexpected k dims")
    expect(payload["k_workspace_buffer_name"] == "attention_k", "unexpected k workspace")
    expect(numeric(payload, "k_workspace_bytes") == 32, "unexpected k workspace bytes")
    expect(numeric(payload, "k_output_bytes") == 32, "unexpected k output bytes")

    expect(payload["attention_scores_buffer_name"] == "attention_scores", "unexpected score buffer")
    expect(numeric(payload, "attention_scores_buffer_bytes") == 16, "unexpected score bytes")
    expect(numeric(payload, "attention_scores_output_bytes") == 16, "unexpected score output bytes")
    expect(payload["attention_scores_mismatch_count"] == 0, "score parity failed")
    expect(payload["attention_scores_max_abs_error"] <= 0.0001, "score error too high")
    expect(payload["resident_tensor_count"] == 7, "unexpected resident tensor count")
    expect(payload["bound_weight_count"] == 7, "unexpected bound weight count")
    expect(payload["passed"] is True, "expected pass")


def main():
    if len(sys.argv) < 3:
        print(
            "usage: layer_attention_scores_smoke.py <cubulate> <model.gguf> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    write_attention_scores_fixture(model)

    rc, ramp = run_json(
        [binary, "cuda-layer-attention-scores-smoke", str(model), *extra_args, "--layer", "0"]
    )
    expect(rc == 0, "ramp attention scores smoke should pass")
    assert_payload(ramp, model, "ramp")

    rc, onehot = run_json(
        [
            binary,
            "cuda-layer-attention-scores-smoke",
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
    expect(rc == 0, "onehot attention scores smoke should pass")
    assert_payload(onehot, model, "onehot")
    expect(numeric(onehot, "onehot_index") == 3, "unexpected onehot index")

    rc, stdout, stderr = run_failure(
        [
            binary,
            "cuda-layer-attention-scores-smoke",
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
        print(f"layer attention scores smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
