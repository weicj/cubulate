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


def run_failure(command):
    result = subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return result.returncode, result.stdout, result.stderr


def assert_common(payload: dict, model: Path, layer: int, width: int) -> None:
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == "cuda_layer_workspace", "unexpected source")
    expect(payload["operation"] == "cuda_layer_ffn_fuse_smoke", "unexpected operation")
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(numeric(payload, "layer_index") == layer, "unexpected layer")
    expect(payload["layer_execution_plan_ready"] is True, "expected ready plan")
    expect(payload["layer_shape_contract_ready"] is True, "expected ready shape contract")
    expect(payload["workspace_ready"] is True, "expected ready workspace")
    expect(payload["has_ffn"] is True, "expected FFN")
    expect(payload["ffn_shape_ready"] is True, "expected FFN shape readiness")
    expect(numeric(payload, "ffn_intermediate_size") == width, "unexpected FFN width")
    expect(payload["gate_workspace_buffer_name"] == "ffn_gate", "unexpected gate buffer")
    expect(payload["up_workspace_buffer_name"] == "ffn_up", "unexpected up buffer")
    expect(payload["fused_workspace_buffer_name"] == "ffn_fused", "unexpected fused buffer")
    expect(numeric(payload, "gate_workspace_element_count") == width, "bad gate elements")
    expect(numeric(payload, "up_workspace_element_count") == width, "bad up elements")
    expect(numeric(payload, "fused_workspace_element_count") == width, "bad fused elements")
    expect(numeric(payload, "gate_workspace_bytes") == width * 4, "bad gate bytes")
    expect(numeric(payload, "up_workspace_bytes") == width * 4, "bad up bytes")
    expect(numeric(payload, "fused_workspace_bytes") == width * 4, "bad fused bytes")
    expect(numeric(payload, "width") == width, "unexpected width")
    expect(numeric(payload, "gate_bytes") == width * 4, "bad gate input bytes")
    expect(numeric(payload, "up_bytes") == width * 4, "bad up input bytes")
    expect(numeric(payload, "output_bytes") == width * 4, "bad output bytes")
    expect(numeric(payload, "resident_tensor_count") >= 4, "unexpected resident tensor count")
    expect(numeric(payload, "bound_weight_count") >= 4, "unexpected bound weight count")
    expect(payload["mismatch_count"] == 0, "expected CUDA/CPU parity")
    expect(payload["max_abs_error"] <= 0.00001, "unexpected error")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["inference_ready"] is False, "must not claim inference")


def main():
    if len(sys.argv) < 3:
        print(
            "usage: layer_ffn_fuse_smoke.py <cubulate> <model.gguf> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    layer_shapes_smoke.write_shape_fixture(model)

    rc, ready = run_json(
        [binary, "cuda-layer-ffn-fuse-smoke", str(model), *extra_args, "--layer", "0"]
    )
    expect(rc == 0, "layer 0 FFN fuse should pass")
    assert_common(ready, model, 0, 32)

    rc, stdout, stderr = run_failure(
        [binary, "cuda-layer-ffn-fuse-smoke", str(model), *extra_args, "--layer", "2"],
    )
    expect(rc != 0, "bad FFN shape layer should fail")
    expect(stdout == "", "bad FFN shape should not emit success JSON")
    expect("ready layer workspace" in stderr or "ready FFN shape" in stderr, "unexpected error")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"layer ffn fuse smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
