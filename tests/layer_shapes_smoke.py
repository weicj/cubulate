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


def tensor_bytes(ggml_type: int, dims: list[int]) -> int:
    elements = 1
    for dim in dims:
        elements *= dim
    if ggml_type == 0:
        return elements * 4
    raise ValueError(f"unsupported fixture type {ggml_type}")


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


def write_shape_fixture(path: Path) -> None:
    tensors: list[tuple[str, int, list[int]]] = [
        ("blk.0.attn_norm.weight", 0, [16]),
        ("blk.0.ffn_down.weight", 0, [32, 16]),
        ("blk.0.ffn_gate.weight", 0, [16, 32]),
        ("blk.0.ffn_norm.weight", 0, [16]),
        ("blk.0.ffn_up.weight", 0, [16, 32]),
        ("blk.0.shortconv.conv.weight", 0, [3, 16]),
        ("blk.0.shortconv.in_proj.weight", 0, [16, 48]),
        ("blk.0.shortconv.out_proj.weight", 0, [16, 16]),
        ("blk.1.attn_k.weight", 0, [16, 8]),
        ("blk.1.attn_k_norm.weight", 0, [8]),
        ("blk.1.attn_norm.weight", 0, [16]),
        ("blk.1.attn_output.weight", 0, [16, 16]),
        ("blk.1.attn_q.weight", 0, [16, 16]),
        ("blk.1.attn_q_norm.weight", 0, [16]),
        ("blk.1.attn_v.weight", 0, [16, 8]),
        ("blk.1.inp_gate.weight", 0, [16, 4]),
        ("blk.1.layer_output_scale.weight", 0, [1]),
        ("blk.1.post_attention_norm.weight", 0, [16]),
        ("blk.1.post_ffw_norm.weight", 0, [16]),
        ("blk.1.post_norm.weight", 0, [16]),
        ("blk.1.proj.weight", 0, [4, 16]),
        ("blk.2.ffn_down.weight", 0, [31, 16]),
        ("blk.2.ffn_gate.weight", 0, [16, 32]),
        ("blk.2.ffn_norm.weight", 0, [16]),
        ("blk.2.ffn_up.weight", 0, [16, 31]),
        ("blk.3.ffn_down.weight", 0, [32, 16]),
        ("blk.3.ffn_gate.weight", 0, [16, 32]),
        ("blk.3.ffn_norm.weight", 0, [16]),
        ("blk.3.ffn_up.weight", 0, [16, 32]),
        ("blk.3.mistyped_norm.weight", 0, [16]),
    ]
    alignment = 64
    metadata_count = 4
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, len(tensors), metadata_count))
        write_metadata_string(handle, "general.architecture", "lfm2")
        write_metadata_u32(handle, "general.alignment", alignment)
        write_metadata_u32(handle, "general.context_length", 128)
        write_metadata_u32(handle, "lfm2.block_count", 4)

        offset = 0
        payloads: list[bytes] = []
        for name, ggml_type, dims in tensors:
            write_tensor_info(handle, name, ggml_type, dims, offset)
            size = tensor_bytes(ggml_type, dims)
            payloads.append(bytes((index + len(name)) % 251 for index in range(size)))
            offset += size

        write_padding(handle, alignment)
        for payload in payloads:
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


def subgraph(payload: dict, name: str) -> dict:
    for item in payload["subgraphs"]:
        if item["name"] == name:
            return item
    raise RuntimeError(f"missing subgraph {name}")


def assert_common(payload: dict, model: Path, layer: int) -> None:
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["operation"] == "cuda_layer_shape_contract", "unexpected operation")
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(numeric(payload, "layer_index") == layer, "unexpected layer index")
    expect(payload["inference_ready"] is False, "must not claim inference")


def main():
    if len(sys.argv) < 3:
        print("usage: layer_shapes_smoke.py <cubulate> <model.gguf> [cuda args...]", file=sys.stderr)
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    write_shape_fixture(model)

    rc, lfm2 = run_json([binary, "cuda-layer-shapes", str(model), *extra_args, "--layer", "0"])
    expect(rc == 0, "layer 0 should pass")
    assert_common(lfm2, model, 0)
    expect(lfm2["layer_shape_contract_ready"] is True, "expected ready layer 0 contract")
    expect(lfm2["binding_ready"] is True, "expected layer 0 bindings")
    expect(lfm2["hidden_size_ready"] is True, "expected hidden size")
    expect(numeric(lfm2, "hidden_size") == 16, "unexpected hidden")
    expect(lfm2["has_attention"] is False, "layer 0 should not require attention")
    expect(lfm2["has_ffn"] is True, "expected ffn")
    expect(lfm2["ffn_shape_ready"] is True, "expected ffn shape")
    expect(numeric(lfm2, "ffn_intermediate_size") == 32, "unexpected ffn intermediate")
    expect(lfm2["has_shortconv"] is True, "expected shortconv")
    expect(lfm2["shortconv_shape_ready"] is True, "expected shortconv shape")
    expect(numeric(lfm2, "shortconv_projection_size") == 48, "unexpected shortconv width")
    expect(numeric(lfm2, "shortconv_channel_size") == 16, "unexpected shortconv channel")
    expect(numeric(lfm2, "shortconv_kernel_size") == 3, "unexpected shortconv kernel")
    expect(numeric(lfm2, "shortconv_state_size") == 48, "unexpected shortconv state")
    expect(lfm2["has_norm"] is True, "expected norms")
    expect(lfm2["norm_shape_ready"] is True, "expected norm shape")
    expect(numeric(lfm2, "unknown_role_count") == 0, "unexpected unknown roles")
    expect(numeric(lfm2, "issue_count") == 0, "unexpected issues")
    expect(numeric(lfm2, "temp_buffer_bytes_total") == 1024, "unexpected temp bytes")
    expect(numeric(lfm2, "max_temp_buffer_bytes") == 192, "unexpected max temp bytes")
    expect([item["name"] for item in lfm2["temp_buffers"]] == [
        "residual",
        "norm_output",
        "shortconv_projection",
        "shortconv_state",
        "shortconv_output",
        "ffn_gate",
        "ffn_up",
        "ffn_fused",
        "ffn_output",
    ], "unexpected temp buffers")
    expect(subgraph(lfm2, "attention")["present"] is False, "unexpected attention subgraph")
    expect(subgraph(lfm2, "shortconv")["shape_ready"] is True, "shortconv subgraph")
    expect(subgraph(lfm2, "ffn")["shape_ready"] is True, "ffn subgraph")

    rc, attention = run_json(
        [binary, "cuda-layer-shapes", str(model), *extra_args, "--layer", "1"]
    )
    expect(rc == 0, "layer 1 should pass")
    assert_common(attention, model, 1)
    expect(attention["layer_shape_contract_ready"] is True, "expected ready attention contract")
    expect(attention["has_attention"] is True, "expected attention")
    expect(attention["attention_shape_ready"] is True, "expected attention shape")
    expect(numeric(attention, "attention_q_size") == 16, "unexpected q size")
    expect(numeric(attention, "attention_kv_size") == 8, "unexpected kv size")
    expect(subgraph(attention, "attention")["roles"] == [
        "attn_k.weight",
        "attn_output.weight",
        "attn_q.weight",
        "attn_v.weight",
    ], "unexpected attention roles")
    expect(attention["norm_shape_ready"] is True, "q/k norm roles should be accepted")
    expect(numeric(attention, "unknown_role_count") == 0, "unexpected attention unknown role")

    rc, bad = run_json(
        [binary, "cuda-layer-shapes", str(model), *extra_args, "--layer", "2"],
        check=False,
    )
    expect(rc != 0, "bad layer should fail")
    assert_common(bad, model, 2)
    expect(bad["layer_shape_contract_ready"] is False, "bad layer should not be ready")
    expect(bad["ffn_shape_ready"] is False, "bad ffn shape should fail")
    codes = [issue["code"] for issue in bad["issues"]]
    expect("intermediate_width_mismatch" in codes, "expected intermediate mismatch")

    rc, unknown_norm = run_json(
        [binary, "cuda-layer-shapes", str(model), *extra_args, "--layer", "3"],
        check=False,
    )
    expect(rc != 0, "unknown norm layer should fail")
    assert_common(unknown_norm, model, 3)
    expect(
        unknown_norm["layer_shape_contract_ready"] is False,
        "unknown norm layer should not be ready",
    )
    expect(numeric(unknown_norm, "unknown_role_count") == 1, "expected one unknown norm role")
    expect(
        unknown_norm["unknown_roles"] == ["mistyped_norm.weight"],
        "unexpected unknown norm role",
    )
    unknown_codes = [issue["code"] for issue in unknown_norm["issues"]]
    expect("unknown_role_shape" in unknown_codes, "expected unknown role shape issue")

    rc, missing = run_json(
        [binary, "cuda-layer-shapes", str(model), *extra_args, "--layer", "9"],
        check=False,
    )
    expect(rc != 0, "missing layer should fail")
    assert_common(missing, model, 9)
    expect(missing["layer_execution_plan_ready"] is False, "missing plan should not be ready")
    expect(missing["layer_shape_contract_ready"] is False, "missing shape should not be ready")
    expect(numeric(missing, "hidden_size") == 0, "missing hidden should be zero")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"layer shapes smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
