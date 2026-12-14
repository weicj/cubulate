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


def write_ffn_fixture(path: Path) -> None:
    hidden = 64
    intermediate = 8
    tensors: list[tuple[str, int, list[int], bytes]] = [
        ("blk.0.ffn_gate.weight", 13, [hidden, intermediate], cuda_linear_smoke.q5_k_sample_block() * 2),
        ("blk.0.ffn_up.weight", 14, [hidden, intermediate], cuda_linear_smoke.q6_k_sample_block() * 2),
        ("blk.0.ffn_down.weight", 12, [intermediate, hidden], cuda_linear_smoke.q4_k_sample_block() * 2),
    ]

    alignment = 64
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, len(tensors), 3))
        write_metadata_string(handle, "general.architecture", "fixture")
        write_metadata_u32(handle, "general.alignment", alignment)
        write_metadata_u32(handle, "fixture.block_count", 1)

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
    expect(payload["operation"] == "cuda_layer_ffn_smoke", "unexpected operation")
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(numeric(payload, "layer_index") == 0, "unexpected layer")
    expect(payload["layer_execution_plan_ready"] is True, "expected ready plan")
    expect(payload["layer_shape_contract_ready"] is True, "expected ready shape contract")
    expect(payload["workspace_ready"] is True, "expected ready workspace")
    expect(payload["has_ffn"] is True, "expected FFN")
    expect(payload["ffn_shape_ready"] is True, "expected FFN shape")
    expect(numeric(payload, "hidden_size") == 64, "unexpected hidden size")
    expect(numeric(payload, "ffn_intermediate_size") == 8, "unexpected intermediate")
    expect(payload["vector_mode"] == vector_mode, "unexpected vector mode")
    expect(numeric(payload, "input_count") == 64, "unexpected input count")
    expect(numeric(payload, "input_bytes") == 256, "unexpected input bytes")
    expect(payload["gate_tensor_name"] == "blk.0.ffn_gate.weight", "unexpected gate tensor")
    expect(payload["gate_role"] == "ffn_gate.weight", "unexpected gate role")
    expect(payload["gate_type"] == "Q5_K", "unexpected gate type")
    expect(numeric(payload, "gate_ggml_type") == 13, "unexpected gate ggml type")
    expect(payload["gate_dimensions"] == [64, 8], "unexpected gate dimensions")
    expect(numeric(payload, "gate_resident_buffer_bytes") == 352, "unexpected gate bytes")
    expect(numeric(payload, "gate_required_encoded_bytes") == 352, "unexpected gate encoded")
    expect(payload["gate_workspace_buffer_name"] == "ffn_gate", "unexpected gate workspace")
    expect(numeric(payload, "gate_workspace_bytes") == 32, "unexpected gate workspace bytes")
    expect(numeric(payload, "gate_output_bytes") == 32, "unexpected gate output bytes")
    expect(payload["up_tensor_name"] == "blk.0.ffn_up.weight", "unexpected up tensor")
    expect(payload["up_role"] == "ffn_up.weight", "unexpected up role")
    expect(payload["up_type"] == "Q6_K", "unexpected up type")
    expect(numeric(payload, "up_ggml_type") == 14, "unexpected up ggml type")
    expect(payload["up_dimensions"] == [64, 8], "unexpected up dimensions")
    expect(numeric(payload, "up_resident_buffer_bytes") == 420, "unexpected up bytes")
    expect(numeric(payload, "up_required_encoded_bytes") == 420, "unexpected up encoded")
    expect(payload["up_workspace_buffer_name"] == "ffn_up", "unexpected up workspace")
    expect(numeric(payload, "up_workspace_bytes") == 32, "unexpected up workspace bytes")
    expect(numeric(payload, "up_output_bytes") == 32, "unexpected up output bytes")
    expect(payload["fused_workspace_buffer_name"] == "ffn_fused", "unexpected fused workspace")
    expect(numeric(payload, "fused_workspace_bytes") == 32, "unexpected fused workspace bytes")
    expect(numeric(payload, "fused_output_bytes") == 32, "unexpected fused output bytes")
    expect(payload["down_tensor_name"] == "blk.0.ffn_down.weight", "unexpected down tensor")
    expect(payload["down_role"] == "ffn_down.weight", "unexpected down role")
    expect(payload["down_type"] == "Q4_K", "unexpected down type")
    expect(numeric(payload, "down_ggml_type") == 12, "unexpected down ggml type")
    expect(payload["down_dimensions"] == [8, 64], "unexpected down dimensions")
    expect(numeric(payload, "down_resident_buffer_bytes") == 288, "unexpected down bytes")
    expect(numeric(payload, "down_required_encoded_bytes") == 288, "unexpected down encoded")
    expect(payload["output_workspace_buffer_name"] == "ffn_output", "unexpected output workspace")
    expect(numeric(payload, "output_workspace_bytes") == 256, "unexpected output workspace bytes")
    expect(numeric(payload, "output_bytes") == 256, "unexpected output bytes")
    expect(payload["gate_mismatch_count"] == 0, "gate parity failed")
    expect(payload["up_mismatch_count"] == 0, "up parity failed")
    expect(payload["fused_mismatch_count"] == 0, "fused parity failed")
    expect(payload["output_mismatch_count"] == 0, "output parity failed")
    expect(payload["gate_max_abs_error"] <= 0.0001, "gate error too high")
    expect(payload["up_max_abs_error"] <= 0.0001, "up error too high")
    expect(payload["fused_max_abs_error"] <= 0.0001, "fused error too high")
    expect(payload["output_max_abs_error"] <= 0.0001, "output error too high")
    expect(payload["mismatch_count"] == 0, "expected full parity")
    expect(payload["max_abs_error"] <= 0.0001, "max error too high")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["inference_ready"] is False, "must not claim inference")


def main():
    if len(sys.argv) < 3:
        print("usage: layer_ffn_smoke.py <cubulate> <model.gguf> [cuda args...]", file=sys.stderr)
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    write_ffn_fixture(model)

    rc, ramp = run_json([binary, "cuda-layer-ffn-smoke", str(model), *extra_args, "--layer", "0"])
    expect(rc == 0, "ramp FFN smoke should pass")
    assert_payload(ramp, model, "ramp")

    rc, onehot = run_json(
        [
            binary,
            "cuda-layer-ffn-smoke",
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
    expect(rc == 0, "onehot FFN smoke should pass")
    assert_payload(onehot, model, "onehot")
    expect(numeric(onehot, "onehot_index") == 3, "unexpected onehot index")

    rc, stdout, stderr = run_failure(
        [
            binary,
            "cuda-layer-ffn-smoke",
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
        print(f"layer ffn smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
