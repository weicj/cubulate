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


def write_metadata_string(handle, key: str, value: str) -> None:
    write_string(handle, key)
    handle.write(struct.pack("<I", 8))
    write_string(handle, value)


def write_metadata_u32(handle, key: str, value: int) -> None:
    write_string(handle, key)
    handle.write(struct.pack("<I", 4))
    handle.write(struct.pack("<I", value))


def write_tensor_info(handle, name: str, dims: list[int], data_offset: int) -> None:
    write_string(handle, name)
    handle.write(struct.pack("<I", len(dims)))
    for dim in dims:
        handle.write(struct.pack("<Q", dim))
    handle.write(struct.pack("<I", 0))  # F32
    handle.write(struct.pack("<Q", data_offset))


def f32_payload(values: list[float]) -> bytes:
    return b"".join(struct.pack("<f", value) for value in values)


def write_layer_norm_fixture(path: Path) -> None:
    tensors: list[tuple[str, list[int], bytes]] = [
        (
            "blk.0.attn_norm.weight",
            [8],
            f32_payload([0.75, 0.8125, 0.875, 0.9375, 1.0, 1.0625, 1.125, 1.1875]),
        ),
        (
            "blk.0.ffn_norm.weight",
            [8],
            f32_payload([1.25, 1.1875, 1.125, 1.0625, 1.0, 0.9375, 0.875, 0.8125]),
        ),
        ("blk.1.attn_norm.weight", [4], f32_payload([0.5, 0.625, 0.75, 0.875])),
    ]
    alignment = 64
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, len(tensors), 3))
        write_metadata_string(handle, "general.architecture", "fixture")
        write_metadata_u32(handle, "general.alignment", alignment)
        write_metadata_u32(handle, "fixture.block_count", 2)

        offset = 0
        for name, dims, payload in tensors:
            write_tensor_info(handle, name, dims, offset)
            offset += len(payload)

        write_padding(handle, alignment)
        for _, _, payload in tensors:
            handle.write(payload)


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def run_payload(binary: Path, model: Path, args: list[str]) -> dict:
    completed = subprocess.run(
        [str(binary), "cuda-layer-rmsnorm-smoke", str(model), *args],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return json.loads(completed.stdout)


def assert_layer_payload(
    payload: dict,
    model: Path,
    layer: int,
    tensor_name: str,
    role: str,
    width: int,
    candidate_count: int,
) -> None:
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(
        payload["source"] == "cuda_resident_to_layer_workspace",
        "unexpected source",
    )
    expect(payload["operation"] == "cuda_layer_rmsnorm_smoke", "unexpected operation")
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(payload["layer_index"] == layer, "unexpected layer")
    expect(payload["layer_execution_plan_ready"] is True, "expected ready plan")
    expect(payload["layer_shape_contract_ready"] is True, "expected ready shape contract")
    expect(payload["workspace_ready"] is True, "expected ready workspace")
    expect(payload["hidden_size"] == width, "unexpected hidden size")
    expect(payload["selected_norm_candidate_count"] == candidate_count, "unexpected candidates")
    expect(payload["tensor_name"] == tensor_name, "unexpected tensor")
    expect(payload["role"] == role, "unexpected role")
    expect(payload["type"] == "F32", "unexpected type")
    expect(payload["ggml_type"] == 0, "unexpected GGML type")
    expect(payload["dimensions"] == [width], "unexpected dimensions")
    expect(payload["loaded_tensor_index"] >= 0, "missing loaded tensor index")
    expect(payload["workspace_buffer_name"] == "norm_output", "unexpected workspace buffer")
    expect(payload["workspace_output_element_count"] == width, "unexpected workspace elements")
    expect(payload["workspace_output_bytes"] == width * 4, "unexpected workspace bytes")
    expect(payload["width"] == width, "unexpected width")
    expect(payload["input_bytes"] == width * 4, "unexpected input bytes")
    expect(payload["weight_bytes"] == width * 4, "unexpected weight bytes")
    expect(payload["resident_buffer_bytes"] == width * 4, "unexpected resident bytes")
    expect(payload["required_encoded_bytes"] == width * 4, "unexpected encoded bytes")
    expect(payload["output_bytes"] == width * 4, "unexpected output bytes")
    expect(payload["resident_tensor_count"] >= candidate_count, "unexpected resident count")
    expect(payload["bound_weight_count"] >= candidate_count, "unexpected bound count")
    expect(payload["mismatch_count"] == 0, "expected CUDA/CPU parity")
    expect(payload["max_abs_error"] <= 0.00001, "unexpected error")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["inference_ready"] is False, "must not claim inference")


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: layer_rmsnorm_smoke.py <cubulate> <model.gguf> [cuda args...]", file=sys.stderr)
        return 2

    binary = Path(sys.argv[1])
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    write_layer_norm_fixture(model)

    default = run_payload(binary, model, [*extra_args, "--layer", "0", "--epsilon", "0.00001"])
    assert_layer_payload(
        default,
        model,
        0,
        "blk.0.attn_norm.weight",
        "attn_norm.weight",
        8,
        2,
    )

    explicit = run_payload(
        binary,
        model,
        [
            *extra_args,
            "--layer",
            "0",
            "--tensor-name",
            "blk.0.ffn_norm.weight",
            "--epsilon",
            "0.00001",
        ],
    )
    assert_layer_payload(explicit, model, 0, "blk.0.ffn_norm.weight", "ffn_norm.weight", 8, 2)

    layer1 = run_payload(binary, model, [*extra_args, "--layer", "1", "--epsilon", "0.00001"])
    assert_layer_payload(layer1, model, 1, "blk.1.attn_norm.weight", "attn_norm.weight", 4, 1)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"layer rmsnorm smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
