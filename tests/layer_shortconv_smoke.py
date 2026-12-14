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


def write_shortconv_fixture(path: Path) -> None:
    hidden = 64
    kernel = 3
    conv_values = [
        ((channel + 1) * (slot + 1)) * 0.03125
        for channel in range(hidden)
        for slot in range(kernel)
    ]
    tensors: list[tuple[str, int, list[int], bytes]] = [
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
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, len(tensors), 4))
        write_metadata_string(handle, "general.architecture", "lfm2")
        write_metadata_u32(handle, "general.alignment", alignment)
        write_metadata_u32(handle, "lfm2.block_count", 1)
        write_metadata_u32(handle, "lfm2.shortconv.l_cache", kernel)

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


def assert_payload(
    payload: dict, model: Path, vector_mode: str, repeat: int = 1, state_mode: str = "reset"
) -> None:
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == "cuda_layer_runtime", "unexpected source")
    expect(payload["operation"] == "cuda_layer_shortconv_smoke", "unexpected operation")
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(numeric(payload, "layer_index") == 0, "unexpected layer")
    expect(payload["layer_execution_plan_ready"] is True, "expected ready plan")
    expect(payload["layer_shape_contract_ready"] is True, "expected ready shape contract")
    expect(payload["workspace_ready"] is True, "expected ready workspace")
    expect(payload["has_shortconv"] is True, "expected shortconv")
    expect(payload["shortconv_shape_ready"] is True, "expected shortconv shape")
    expect(numeric(payload, "hidden_size") == 64, "unexpected hidden size")
    expect(numeric(payload, "shortconv_projection_size") == 192, "unexpected projection")
    expect(numeric(payload, "shortconv_kernel_size") == 3, "unexpected kernel")
    expect(numeric(payload, "shortconv_channel_size") == 64, "unexpected channels")
    expect(numeric(payload, "shortconv_state_size") == 192, "unexpected state")
    expect(payload["vector_mode"] == vector_mode, "unexpected vector mode")
    expect(numeric(payload, "repeat") == repeat, "unexpected repeat")
    expect(payload["state_mode"] == state_mode, "unexpected state mode")
    expect(payload["workspace_reuse_enabled"] is True, "expected workspace reuse")
    expect(numeric(payload, "workspace_allocation_count") == 1, "unexpected workspace allocations")
    expected_resets = repeat if state_mode == "reset" else 1
    expect(numeric(payload, "state_reset_count") == expected_resets, "unexpected state resets")
    expect(numeric(payload, "input_count") == 64, "unexpected input count")
    expect(numeric(payload, "input_bytes") == 256, "unexpected input bytes")
    expect(payload["in_proj_tensor_name"] == "blk.0.shortconv.in_proj.weight", "bad in_proj")
    expect(payload["in_proj_type"] == "Q5_K", "bad in_proj type")
    expect(payload["in_proj_dimensions"] == [64, 192], "bad in_proj dims")
    expect(numeric(payload, "in_proj_required_encoded_bytes") == 8448, "bad in_proj bytes")
    expect(payload["conv_tensor_name"] == "blk.0.shortconv.conv.weight", "bad conv")
    expect(payload["conv_type"] == "F32", "bad conv type")
    expect(payload["conv_dimensions"] == [3, 64], "bad conv dims")
    expect(numeric(payload, "conv_required_bytes") == 768, "bad conv bytes")
    expect(payload["out_proj_tensor_name"] == "blk.0.shortconv.out_proj.weight", "bad out_proj")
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
    expect(numeric(payload, "projection_output_bytes") == 768, "bad projection output bytes")
    expect(numeric(payload, "conv_output_bytes") == 256, "bad conv output bytes")
    expect(numeric(payload, "output_bytes") == 256, "bad output bytes")
    expect(payload["projection_mismatch_count"] == 0, "projection parity failed")
    expect(payload["state_mismatch_count"] == 0, "state parity failed")
    expect(payload["conv_mismatch_count"] == 0, "conv parity failed")
    expect(payload["output_mismatch_count"] == 0, "output parity failed")
    expect(payload["mismatch_count"] == 0, "expected full parity")
    expect(payload["max_abs_error"] <= 0.0001, "max error too high")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["inference_ready"] is False, "must not claim inference")


def main():
    if len(sys.argv) < 3:
        print("usage: layer_shortconv_smoke.py <cubulate> <model.gguf> [cuda args...]", file=sys.stderr)
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    write_shortconv_fixture(model)

    rc, ramp = run_json([binary, "cuda-layer-shortconv-smoke", str(model), *extra_args, "--layer", "0"])
    expect(rc == 0, "ramp shortconv smoke should pass")
    assert_payload(ramp, model, "ramp")

    rc, onehot = run_json(
        [
            binary,
            "cuda-layer-shortconv-smoke",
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
    expect(rc == 0, "onehot shortconv smoke should pass")
    assert_payload(onehot, model, "onehot")
    expect(numeric(onehot, "onehot_index") == 3, "unexpected onehot index")

    rc, rolling = run_json(
        [
            binary,
            "cuda-layer-shortconv-smoke",
            str(model),
            *extra_args,
            "--layer",
            "0",
            "--repeat",
            "4",
            "--state-mode",
            "rolling",
        ]
    )
    expect(rc == 0, "rolling shortconv smoke should pass")
    assert_payload(rolling, model, "ramp", repeat=4, state_mode="rolling")

    rc, reset = run_json(
        [
            binary,
            "cuda-layer-shortconv-smoke",
            str(model),
            *extra_args,
            "--layer",
            "0",
            "--repeat",
            "2",
            "--state-mode",
            "reset",
        ]
    )
    expect(rc == 0, "reset shortconv smoke should pass")
    assert_payload(reset, model, "ramp", repeat=2, state_mode="reset")

    rc, stdout, stderr = run_failure(
        [
            binary,
            "cuda-layer-shortconv-smoke",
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
        print(f"layer shortconv smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
