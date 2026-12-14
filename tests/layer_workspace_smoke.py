#!/usr/bin/env python3
import json
import subprocess
import sys
from pathlib import Path

import layer_shapes_smoke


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


def assert_common(payload: dict, model: Path, layer: int) -> None:
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["operation"] == "cuda_layer_workspace", "unexpected operation")
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(numeric(payload, "layer_index") == layer, "unexpected layer index")
    expect(numeric(payload, "device_index") >= 0, "unexpected device")
    expect(payload["requested"] is True, "workspace should be requested")
    expect(payload["inference_ready"] is False, "must not claim inference")


def assert_buffer_totals(payload: dict) -> None:
    buffers = payload["buffers"]
    expect(numeric(payload, "buffer_count") == len(buffers), "buffer count mismatch")
    planned = sum(numeric(buffer, "planned_bytes") for buffer in buffers)
    allocated = sum(numeric(buffer, "allocated_bytes") for buffer in buffers)
    expect(planned == numeric(payload, "planned_bytes_total"), "planned byte total mismatch")
    expect(allocated == numeric(payload, "allocated_bytes_total"), "allocated byte total mismatch")
    if buffers:
        expect(
            max(numeric(buffer, "allocated_bytes") for buffer in buffers)
            == numeric(payload, "max_buffer_bytes"),
            "max buffer mismatch",
        )
    for buffer in buffers:
        expect(buffer["element_type"] == "F32", "unexpected workspace dtype")
        expect(numeric(buffer, "planned_bytes") > 0, "empty planned buffer")
        expect(numeric(buffer, "allocated_bytes") == numeric(buffer, "planned_bytes"), "bad alloc")
        expect(numeric(buffer, "device_index") == numeric(payload, "device_index"), "bad device")


def main():
    if len(sys.argv) < 3:
        print(
            "usage: layer_workspace_smoke.py <cubulate> <model.gguf> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    layer_shapes_smoke.write_shape_fixture(model)

    rc, ready = run_json(
        [binary, "cuda-layer-workspace", str(model), *extra_args, "--layer", "0"]
    )
    expect(rc == 0, "ready layer should pass")
    assert_common(ready, model, 0)
    expect(ready["layer_execution_plan_ready"] is True, "expected plan ready")
    expect(ready["layer_shape_contract_ready"] is True, "expected shape ready")
    expect(ready["allocated"] is True, "expected allocation")
    expect(ready["workspace_ready"] is True, "expected workspace ready")
    expect(numeric(ready, "hidden_size") == 16, "unexpected hidden size")
    expect(numeric(ready, "buffer_count") == 9, "unexpected buffer count")
    expect(numeric(ready, "planned_bytes_total") == 1024, "unexpected planned bytes")
    expect(numeric(ready, "allocated_bytes_total") == 1024, "unexpected allocated bytes")
    expect(numeric(ready, "max_buffer_bytes") == 192, "unexpected max bytes")
    expect([buffer["name"] for buffer in ready["buffers"]] == [
        "residual",
        "norm_output",
        "shortconv_projection",
        "shortconv_state",
        "shortconv_output",
        "ffn_gate",
        "ffn_up",
        "ffn_fused",
        "ffn_output",
    ], "unexpected workspace buffers")
    assert_buffer_totals(ready)

    rc, bad = run_json(
        [binary, "cuda-layer-workspace", str(model), *extra_args, "--layer", "2"],
        check=False,
    )
    expect(rc != 0, "bad shape layer should fail")
    assert_common(bad, model, 2)
    expect(bad["allocated"] is True, "bad layer still allocates planned buffers")
    expect(bad["layer_shape_contract_ready"] is False, "bad shape should not be ready")
    expect(bad["workspace_ready"] is False, "bad shape should not claim workspace readiness")
    assert_buffer_totals(bad)

    rc, missing = run_json(
        [binary, "cuda-layer-workspace", str(model), *extra_args, "--layer", "9"],
        check=False,
    )
    expect(rc != 0, "missing layer should fail")
    assert_common(missing, model, 9)
    expect(missing["layer_execution_plan_ready"] is False, "missing plan should not be ready")
    expect(missing["layer_shape_contract_ready"] is False, "missing shape should not be ready")
    expect(missing["allocated"] is True, "empty workspace allocation should be complete")
    expect(missing["workspace_ready"] is False, "missing layer should not be workspace ready")
    expect(numeric(missing, "buffer_count") == 0, "missing layer buffers")
    expect(numeric(missing, "allocated_bytes_total") == 0, "missing allocation bytes")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"layer workspace smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
