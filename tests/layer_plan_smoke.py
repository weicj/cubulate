#!/usr/bin/env python3
import json
import subprocess
import sys
from pathlib import Path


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
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return json.loads(result.stdout)


def without_option(args: list[str], option: str) -> list[str]:
    filtered: list[str] = []
    index = 0
    while index < len(args):
        if args[index] == option:
            index += 2
            continue
        filtered.append(args[index])
        index += 1
    return filtered


def main():
    if len(sys.argv) < 3:
        print("usage: layer_plan_smoke.py <cubulate> <model.gguf> [cuda args...]", file=sys.stderr)
        return 2

    binary = sys.argv[1]
    model = sys.argv[2]
    extra_args = sys.argv[3:]

    payload = run_json([binary, "cuda-layer-plan", model, *extra_args])
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["operation"] == "cuda_layer_execution_plan", "unexpected operation")
    expect(Path(payload["file"]).resolve() == Path(model).resolve(), "unexpected model path")
    expect(numeric(payload, "layer_index") == 0, "unexpected layer index")
    expect(payload["layer_execution_plan_ready"] is True, "expected ready layer plan")
    expect(numeric(payload, "role_count") == 2, "unexpected role count")
    expect(numeric(payload, "bound_role_count") == 2, "unexpected bound role count")
    expect(numeric(payload, "unbound_role_count") == 0, "unexpected unbound role count")
    expect(numeric(payload, "cuda_resident_role_count") == 2, "unexpected resident role count")
    expect(numeric(payload, "planned_bytes_total") == 8192, "unexpected planned bytes")
    expect(numeric(payload, "bound_bytes_total") == 8192, "unexpected bound bytes")
    expect(numeric(payload, "uploaded_bytes_total") == 8192, "unexpected uploaded bytes")
    expect(payload["has_attention"] is True, "expected attention roles")
    expect(payload["has_ffn"] is False, "did not expect ffn roles")
    expect(payload["has_shortconv"] is False, "did not expect shortconv roles")
    roles = payload["roles"]
    expect(isinstance(roles, list), "roles should be a list")
    expect([role["name"] for role in roles] == [
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
    ], "unexpected role order")
    for role in roles:
        expect(role["group"] == "attention", "unexpected role group")
        expect(role["type"] == "F32", "unexpected role type")
        expect(role["dimensions"] == [1024], "unexpected role dimensions")
        expect(role["cuda_resident"] is True, "expected resident role")
        expect(role["bound"] is True, "expected bound role")
        expect(role["loaded_tensor_index"] in [0, 1], "unexpected loaded tensor index")
        expect(role["device_index"] >= 0, "unexpected device index")
        expect(role["buffer_bytes"] == 4096, "unexpected buffer bytes")
        expect(role["uploaded_bytes"] == 4096, "unexpected uploaded bytes")
    expect(payload["inference_ready"] is False, "must not claim inference")

    missing_args = without_option(extra_args, "--layer")
    missing = subprocess.run(
        [binary, "cuda-layer-plan", model, *missing_args, "--layer", "9"],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(missing.returncode != 0, "missing layer should fail")
    missing_payload = json.loads(missing.stdout)
    expect(missing_payload["layer_execution_plan_ready"] is False, "missing layer should not be ready")
    expect(missing_payload["role_count"] == 0, "missing layer role count")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"layer plan smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
