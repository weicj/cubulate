#!/usr/bin/env python3
import json
import subprocess
import sys
from pathlib import Path

import layer_attention_scores_smoke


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


def tolerance(bytes_per_element: int, fp32: float, fp16: float) -> float:
    if bytes_per_element == 1:
        return 0.02
    return fp16 if bytes_per_element == 2 else fp32


def assert_payload(
    payload: dict,
    model: Path,
    vector_mode: str,
    token_index: int,
    bytes_per_element: int,
) -> None:
    write_bytes = 8 * bytes_per_element
    buffer_bytes = 32 * bytes_per_element
    kv_cache_bytes_total = 128 if bytes_per_element == 1 else 64 * bytes_per_element
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == "cuda_resident_attention_kv_cache_write", "unexpected source")
    expect(payload["operation"] == "cuda_layer_attention_kv_write_smoke", "unexpected operation")
    expect(payload["attention_scores_ready"] is False, "must not claim scores in KV write smoke")
    expect(payload["kv_cache_int8"] == (bytes_per_element == 1), "unexpected KV INT8 path")
    expect(payload["attention_execution_ready"] is False, "must not claim attention execution")
    expect(payload["kv_writes_ready"] is True, "expected KV write readiness")
    expect(payload["inference_ready"] is False, "must not claim inference")
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(numeric(payload, "layer_index") == 0, "unexpected layer")
    expect(numeric(payload, "token_index") == token_index, "unexpected token index")
    expect(numeric(payload, "context_length") == 4, "unexpected context length")
    expect(numeric(payload, "visible_context_length") == token_index + 1, "unexpected visible context length")
    expect(payload["layer_execution_plan_ready"] is True, "expected ready plan")
    expect(payload["layer_shape_contract_ready"] is True, "expected ready shape contract")
    expect(payload["workspace_ready"] is True, "expected ready workspace")
    expect(payload["has_attention"] is True, "expected attention")
    expect(payload["attention_shape_ready"] is True, "expected attention shape")
    expect(numeric(payload, "hidden_size") == 64, "unexpected hidden")
    expect(numeric(payload, "attention_q_size") == 16, "unexpected q size")
    expect(numeric(payload, "attention_kv_size") == 8, "unexpected kv size")
    expect(payload["kv_cache_allocated"] is True, "expected KV cache allocation")
    expect(numeric(payload, "kv_cache_layer_count") == 1, "unexpected KV cache layer count")
    expect(
        numeric(payload, "kv_cache_bytes_total") == kv_cache_bytes_total,
        "unexpected KV cache bytes",
    )
    expect(numeric(payload, "kv_head_count") == 2, "unexpected KV heads")
    expect(numeric(payload, "head_dim") == 4, "unexpected head dim")
    expect(
        numeric(payload, "bytes_per_element") == bytes_per_element,
        "unexpected bytes per element",
    )
    expect(numeric(payload, "key_elements") == 8, "unexpected key elements")
    expect(numeric(payload, "value_elements") == 8, "unexpected value elements")
    expect(
        numeric(payload, "key_offset_bytes") == token_index * write_bytes,
        "unexpected key offset",
    )
    expect(
        numeric(payload, "value_offset_bytes") == token_index * write_bytes,
        "unexpected value offset",
    )
    expect(numeric(payload, "key_write_bytes") == write_bytes, "unexpected key write bytes")
    expect(numeric(payload, "value_write_bytes") == write_bytes, "unexpected value write bytes")
    expect(numeric(payload, "key_buffer_bytes") == buffer_bytes, "unexpected key buffer bytes")
    expect(
        numeric(payload, "value_buffer_bytes") == buffer_bytes,
        "unexpected value buffer bytes",
    )
    expect(payload["vector_mode"] == vector_mode, "unexpected vector mode")
    expect(numeric(payload, "input_count") == 64, "unexpected input count")
    expect(numeric(payload, "input_bytes") == 256, "unexpected input bytes")
    expect(payload["k_tensor_name"] == "blk.0.attn_k.weight", "unexpected K tensor")
    expect(payload["k_workspace_buffer_name"] == "attention_k", "unexpected K workspace")
    expect(numeric(payload, "k_workspace_bytes") == 32, "unexpected K workspace bytes")
    expect(numeric(payload, "k_output_bytes") == 32, "unexpected K output bytes")
    expect(payload["v_tensor_name"] == "blk.0.attn_v.weight", "unexpected V tensor")
    expect(payload["v_workspace_buffer_name"] == "attention_v", "unexpected V workspace")
    expect(numeric(payload, "v_workspace_bytes") == 32, "unexpected V workspace bytes")
    expect(numeric(payload, "v_output_bytes") == 32, "unexpected V output bytes")
    expect(payload["key_mismatch_count"] == 0, "key write mismatch")
    expect(payload["value_mismatch_count"] == 0, "value write mismatch")
    expect(payload["unwritten_mismatch_count"] == 0, "unwritten slice mismatch")
    expect(payload["mismatch_count"] == 0, "expected full write parity")
    expect(
        payload["key_max_abs_error"] <= tolerance(bytes_per_element, 0.0, 0.001),
        "key max error too high",
    )
    expect(
        payload["value_max_abs_error"] <= tolerance(bytes_per_element, 0.0, 0.001),
        "value max error too high",
    )
    expect(payload["resident_tensor_count"] == 7, "unexpected resident tensor count")
    expect(payload["bound_weight_count"] == 7, "unexpected bound weight count")
    expect(payload["passed"] is True, "expected pass")


def main():
    if len(sys.argv) < 3:
        print(
            "usage: layer_attention_kv_write_smoke.py <cubulate> <model.gguf> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    layer_attention_scores_smoke.write_attention_scores_fixture(model)

    base_common = [
        binary,
        "cuda-layer-attention-kv-write-smoke",
        str(model),
        *extra_args,
        "--layer",
        "0",
        "--context-length",
        "4",
    ]
    for bytes_per_element in (4, 2, 1):
        base = [
            *base_common,
            "--bytes-per-element",
            str(bytes_per_element),
        ]
        rc, ramp = run_json([*base, "--token-index", "2"])
        expect(
            rc == 0,
            f"ramp KV write smoke should pass for bytes_per_element={bytes_per_element}",
        )
        assert_payload(ramp, model, "ramp", 2, bytes_per_element)

        rc, onehot = run_json(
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
        expect(
            rc == 0,
            f"onehot KV write smoke should pass for bytes_per_element={bytes_per_element}",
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
        print(f"layer attention KV write smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
