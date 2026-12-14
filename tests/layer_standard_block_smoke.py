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


def write_standard_block_fixture(path: Path) -> None:
    hidden = 64
    q_size = 16
    kv_size = 8
    intermediate = 8
    tensors: list[tuple[str, int, list[int], bytes]] = [
        ("blk.0.attn_norm.weight", 0, [hidden], f32_payload([1.0] * hidden)),
        (
            "blk.0.ffn_norm.weight",
            0,
            [hidden],
            f32_payload([1.0 + (i % 7) * 0.03125 for i in range(hidden)]),
        ),
        ("blk.0.attn_q.weight", 13, [hidden, q_size], cuda_linear_smoke.q5_k_sample_block() * 4),
        ("blk.0.attn_k.weight", 13, [hidden, kv_size], cuda_linear_smoke.q5_k_sample_block() * 2),
        ("blk.0.attn_v.weight", 13, [hidden, kv_size], cuda_linear_smoke.q5_k_sample_block() * 2),
        (
            "blk.0.attn_output.weight",
            13,
            [q_size, hidden],
            cuda_linear_smoke.q5_k_sample_block() * 4,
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


def assert_payload(
    payload: dict,
    model: Path,
    vector_mode: str,
    token_index: int,
    bytes_per_element: int,
) -> None:
    visible_context_length = token_index + 1
    write_bytes = 8 * bytes_per_element
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == "cuda_resident_standard_transformer_layer", "unexpected source")
    expect(payload["operation"] == "cuda_layer_standard_block_smoke", "unexpected operation")
    expect(payload["standard_block_ready"] is True, "expected standard block readiness")
    expect(payload["attention_block_ready"] is True, "expected attention block readiness")
    expect(payload["ffn_block_ready"] is True, "expected FFN block readiness")
    expect(payload["attention_projected_q_reused"] is True, "expected projected Q reuse")
    expect(numeric(payload, "q_projection_execution_count") == 1, "unexpected Q projection count")
    expect(numeric(payload, "k_projection_execution_count") == 1, "unexpected K projection count")
    expect(numeric(payload, "v_projection_execution_count") == 1, "unexpected V projection count")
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
    expect(payload["attention_execution_ready"] is False, "must not claim attention execution")
    expect(payload["inference_ready"] is False, "must not claim inference")
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(numeric(payload, "layer_index") == 0, "unexpected layer")
    expect(numeric(payload, "token_index") == token_index, "unexpected token")
    expect(numeric(payload, "context_length") == 4, "unexpected context")
    expect(numeric(payload, "visible_context_length") == visible_context_length, "bad visible context")
    expect(payload["layer_execution_plan_ready"] is True, "expected ready plan")
    expect(payload["layer_shape_contract_ready"] is True, "expected ready contract")
    expect(payload["has_norm"] is True, "expected norm")
    expect(payload["has_attention"] is True, "expected attention")
    expect(payload["has_ffn"] is True, "expected ffn")
    expect(numeric(payload, "hidden_size") == 64, "unexpected hidden")
    expect(numeric(payload, "attention_q_size") == 16, "unexpected q size")
    expect(numeric(payload, "attention_kv_size") == 8, "unexpected kv size")
    expect(numeric(payload, "ffn_intermediate_size") == 8, "unexpected ffn size")
    expect(numeric(payload, "head_count") == 4, "unexpected head count")
    expect(numeric(payload, "head_dim") == 4, "unexpected head dim")
    expect(numeric(payload, "kv_head_count") == 2, "unexpected kv heads")
    expect(numeric(payload, "q_heads_per_kv_head") == 2, "unexpected GQA grouping")
    expect(abs(float(payload["score_scale"]) - 0.5) <= 0.000001, "unexpected score scale")
    expect(
        numeric(payload, "bytes_per_element") == bytes_per_element,
        "unexpected bytes per element",
    )
    expect(payload["vector_mode"] == vector_mode, "unexpected vector mode")
    expect(numeric(payload, "input_count") == 64, "unexpected input count")
    expect(payload["attention_norm_tensor_name"] == "blk.0.attn_norm.weight", "bad attn norm")
    expect(payload["ffn_norm_tensor_name"] == "blk.0.ffn_norm.weight", "bad ffn norm")
    expect(payload["attention_output_tensor_name"] == "blk.0.attn_output.weight", "bad attn out")
    expect(payload["ffn_gate_tensor_name"] == "blk.0.ffn_gate.weight", "bad gate")
    expect(payload["ffn_up_tensor_name"] == "blk.0.ffn_up.weight", "bad up")
    expect(payload["ffn_down_tensor_name"] == "blk.0.ffn_down.weight", "bad down")
    expect(numeric(payload, "key_write_bytes") == write_bytes, "bad key write")
    expect(numeric(payload, "value_write_bytes") == write_bytes, "bad value write")
    expect(numeric(payload, "score_count") == 4 * visible_context_length, "bad score count")
    expect(numeric(payload, "attention_residual_output_bytes") == 256, "bad attn residual bytes")
    expect(numeric(payload, "ffn_output_bytes") == 256, "bad ffn bytes")
    expect(numeric(payload, "standard_output_bytes") == 256, "bad output bytes")
    expect(payload["attention_scores_mismatch_count"] == 0, "scores mismatch")
    expect(payload["attention_weights_mismatch_count"] == 0, "weights mismatch")
    expect(payload["attention_weights_row_sum_mismatch_count"] == 0, "row sum mismatch")
    expect(payload["attention_context_mismatch_count"] == 0, "context mismatch")
    expect(payload["attention_output_mismatch_count"] == 0, "attention output mismatch")
    expect(payload["attention_residual_mismatch_count"] == 0, "attention residual mismatch")
    expect(payload["ffn_norm_mismatch_count"] == 0, "ffn norm mismatch")
    expect(payload["ffn_output_mismatch_count"] == 0, "ffn output mismatch")
    expect(payload["output_mismatch_count"] == 0, "final output mismatch")
    expect(payload["mismatch_count"] == 0, "unexpected mismatch count")
    expect(
        payload["max_abs_error"] <= tolerance(bytes_per_element, 0.003, 0.003),
        "max error too high",
    )
    expect(payload["resident_tensor_count"] == 9, "unexpected resident tensor count")
    expect(payload["bound_weight_count"] == 9, "unexpected bound weight count")
    expect(payload["passed"] is True, "expected pass")


def main():
    if len(sys.argv) < 3:
        print("usage: layer_standard_block_smoke.py <cubulate> <model.gguf> [cuda args...]", file=sys.stderr)
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    write_standard_block_fixture(model)

    base_common = [
        binary,
        "cuda-layer-standard-block-smoke",
        str(model),
        *extra_args,
        "--layer",
        "0",
        "--context-length",
        "4",
    ]
    for bytes_per_element in (4, 2):
        base = [*base_common, "--bytes-per-element", str(bytes_per_element)]

        ramp = run_json([*base, "--token-index", "2"])
        assert_payload(ramp, model, "ramp", 2, bytes_per_element)

        onehot = run_json(
            [
                *base,
                "--token-index",
                "3",
                "--vector-mode",
                "onehot",
                "--onehot-index",
                "3",
            ]
        )
        assert_payload(onehot, model, "onehot", 3, bytes_per_element)
        expect(numeric(onehot, "onehot_index") == 3, "unexpected onehot index")

    bad_token = run_failure([*base_common, "--bytes-per-element", "4", "--token-index", "4"])
    expect(bad_token.returncode != 0, "bad token index should fail")
    expect("token-index" in bad_token.stderr, "unexpected token-index error")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"layer standard block smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
