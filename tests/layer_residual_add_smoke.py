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
    handle.write(struct.pack("<I", 0))
    handle.write(struct.pack("<Q", data_offset))


def f32_payload(values: list[float]) -> bytes:
    return b"".join(struct.pack("<f", value) for value in values)


def write_residual_fixture(path: Path) -> None:
    tensors: list[tuple[str, list[int], bytes]] = [
        (
            "blk.0.ffn_norm.weight",
            [8],
            f32_payload([1.0, 0.9375, 0.875, 0.8125, 0.75, 0.6875, 0.625, 0.5625]),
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


def assert_payload(payload: dict, model: Path, layer: int, width: int, in_place: bool) -> None:
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == "cuda_layer_runtime", "unexpected source")
    expect(payload["operation"] == "cuda_layer_residual_add_smoke", "unexpected operation")
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(numeric(payload, "layer_index") == layer, "unexpected layer")
    expect(payload["layer_execution_plan_ready"] is True, "expected ready plan")
    expect(payload["layer_shape_contract_ready"] is True, "expected ready contract")
    expect(payload["hidden_size_ready"] is True, "expected hidden size")
    expect(numeric(payload, "hidden_size") == width, "unexpected hidden width")
    expect(payload["has_norm"] is True, "expected norm-backed fixture")
    expect(payload["has_ffn"] is False, "fixture should not require FFN")
    expect(numeric(payload, "residual_bytes") == width * 4, "unexpected residual bytes")
    expect(numeric(payload, "update_bytes") == width * 4, "unexpected update bytes")
    expect(numeric(payload, "output_bytes") == width * 4, "unexpected output bytes")
    expect(payload["in_place"] is in_place, "unexpected in-place flag")
    expect(numeric(payload, "resident_tensor_count") >= 1, "expected resident tensor")
    expect(numeric(payload, "bound_weight_count") >= 1, "expected bound weight")
    expect(payload["mismatch_count"] == 0, "expected CPU/CUDA parity")
    expect(payload["max_abs_error"] <= 0.00001, "max error too high")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["inference_ready"] is False, "must not claim inference")


def main():
    if len(sys.argv) < 3:
        print(
            "usage: layer_residual_add_smoke.py <cubulate> <model.gguf> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    write_residual_fixture(model)

    rc, normal = run_json(
        [binary, "cuda-layer-residual-add-smoke", str(model), *extra_args, "--layer", "0"]
    )
    expect(rc == 0, "residual add should pass")
    assert_payload(normal, model, 0, 8, False)

    rc, inplace = run_json(
        [
            binary,
            "cuda-layer-residual-add-smoke",
            str(model),
            *extra_args,
            "--layer",
            "1",
            "--in-place",
        ]
    )
    expect(rc == 0, "in-place residual add should pass")
    assert_payload(inplace, model, 1, 4, True)

    missing = run_failure(
        [binary, "cuda-layer-residual-add-smoke", str(model), *extra_args, "--layer", "9"],
    )
    expect(missing.returncode != 0, "missing layer should fail")
    expect(missing.stdout == "", "missing layer should not emit success JSON")
    expect("ready hidden size" in missing.stderr, "unexpected missing-layer error")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"layer residual add smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
