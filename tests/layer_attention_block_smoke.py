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
    visible_context_length = token_index + 1
    score_count = 4 * visible_context_length
    write_bytes = 8 * bytes_per_element
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == "cuda_resident_attention_sublayer", "unexpected source")
    expect(payload["operation"] == "cuda_layer_attention_block_smoke", "unexpected operation")
    expect(payload["attention_norm_ready"] is True, "expected norm readiness")
    expect(payload["attention_scores_ready"] is True, "expected scores readiness")
    expect(payload["attention_weights_ready"] is True, "expected weights readiness")
    expect(payload["attention_values_ready"] is True, "expected values readiness")
    expect(payload["kv_cache_int8"] == (bytes_per_element == 1), "unexpected KV INT8 path")
    expect(
        payload["attention_score_int8"] == (bytes_per_element == 1),
        "unexpected INT8 score path",
    )
    expected_tiled = bytes_per_element == 1 and visible_context_length >= 4
    expect(payload["attention_score_int8_tiled"] is expected_tiled, "unexpected tiled score path")
    expect(
        numeric(payload, "attention_score_int8_tokens_per_block")
        == (4 if expected_tiled else 1 if bytes_per_element == 1 else 0),
        "unexpected tiled score width",
    )
    expect(
        payload["attention_value_cache_int8"] == (bytes_per_element == 1),
        "unexpected INT8 value path",
    )
    expect(payload["attention_context_ready"] is True, "expected context readiness")
    expect(payload["attention_output_projection_ready"] is True, "expected output projection")
    expect(payload["attention_residual_ready"] is True, "expected residual readiness")
    expect(payload["attention_block_ready"] is True, "expected attention block readiness")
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
    expect(payload["attention_execution_ready"] is False, "must not claim attention execution")
    expect(payload["kv_writes_ready"] is True, "expected KV write")
    expect(payload["kv_reads_ready"] is True, "expected KV read")
    expect(payload["inference_ready"] is False, "must not claim inference")
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(numeric(payload, "layer_index") == 0, "unexpected layer")
    expect(numeric(payload, "token_index") == token_index, "unexpected token")
    expect(numeric(payload, "context_length") == 4, "unexpected context")
    expect(numeric(payload, "visible_context_length") == visible_context_length, "bad visible context")
    expect(payload["layer_execution_plan_ready"] is True, "expected ready plan")
    expect(payload["layer_shape_contract_ready"] is True, "expected ready contract")
    expect(payload["workspace_ready"] is True, "expected ready workspace")
    expect(payload["has_norm"] is True, "expected norm")
    expect(payload["has_attention"] is True, "expected attention")
    expect(payload["attention_shape_ready"] is True, "expected attention shape")
    expect(numeric(payload, "hidden_size") == 64, "unexpected hidden")
    expect(numeric(payload, "attention_q_size") == 16, "unexpected q size")
    expect(numeric(payload, "attention_kv_size") == 8, "unexpected kv size")
    expect(numeric(payload, "head_count") == 4, "unexpected head count")
    expect(numeric(payload, "head_dim") == 4, "unexpected head dim")
    expect(numeric(payload, "kv_head_count") == 2, "unexpected KV heads")
    expect(numeric(payload, "q_heads_per_kv_head") == 2, "unexpected GQA grouping")
    expect(abs(float(payload["score_scale"]) - 0.5) <= 0.000001, "unexpected score scale")
    expect(numeric(payload, "score_count") == score_count, "unexpected score count")
    expect(numeric(payload, "score_rows") == 4, "unexpected score rows")
    expect(numeric(payload, "score_cols") == visible_context_length, "unexpected score cols")
    expect(
        numeric(payload, "bytes_per_element") == bytes_per_element,
        "unexpected bytes per element",
    )
    expect(numeric(payload, "key_write_bytes") == write_bytes, "unexpected key write bytes")
    expect(numeric(payload, "value_write_bytes") == write_bytes, "unexpected value write bytes")
    expect(
        numeric(payload, "key_offset_bytes") == token_index * write_bytes,
        "unexpected key offset",
    )
    expect(
        numeric(payload, "value_offset_bytes") == token_index * write_bytes,
        "unexpected value offset",
    )
    expect(payload["vector_mode"] == vector_mode, "unexpected vector mode")
    expect(numeric(payload, "input_count") == 64, "unexpected input count")
    expect(numeric(payload, "input_bytes") == 256, "unexpected input bytes")
    expect(payload["norm_tensor_name"] == "blk.0.attn_norm.weight", "unexpected norm tensor")
    expect(numeric(payload, "norm_output_bytes") == 256, "unexpected norm bytes")
    expect(payload["q_tensor_name"] == "blk.0.attn_q.weight", "unexpected Q tensor")
    expect(payload["k_tensor_name"] == "blk.0.attn_k.weight", "unexpected K tensor")
    expect(payload["v_tensor_name"] == "blk.0.attn_v.weight", "unexpected V tensor")
    expect(
        payload["attention_output_tensor_name"] == "blk.0.attn_output.weight",
        "unexpected output tensor",
    )
    expect(payload["attention_output_dimensions"] == [16, 64], "unexpected output dims")
    expect(numeric(payload, "attention_output_projection_output_count") == 64, "bad output count")
    expect(numeric(payload, "attention_output_projection_output_bytes") == 256, "bad output bytes")
    expect(numeric(payload, "residual_output_bytes") == 256, "bad residual bytes")
    expect(payload["attention_norm_mismatch_count"] == 0, "norm mismatch")
    expect(payload["attention_scores_mismatch_count"] == 0, "scores mismatch")
    expect(payload["attention_weights_mismatch_count"] == 0, "weights mismatch")
    expect(payload["attention_weights_row_sum_mismatch_count"] == 0, "row sum mismatch")
    expect(payload["attention_context_mismatch_count"] == 0, "context mismatch")
    expect(payload["attention_output_projection_mismatch_count"] == 0, "output mismatch")
    expect(payload["attention_residual_mismatch_count"] == 0, "residual mismatch")
    expect(payload["mismatch_count"] == 0, "unexpected mismatch count")
    expect(
        payload["max_abs_error"] <= tolerance(bytes_per_element, 0.0002, 0.0015),
        "unexpected max error",
    )
    expect(payload["resident_tensor_count"] == 7, "unexpected resident tensor count")
    expect(payload["bound_weight_count"] == 7, "unexpected bound weight count")
    expect(payload["passed"] is True, "expected pass")


def main():
    if len(sys.argv) < 3:
        print(
            "usage: layer_attention_block_smoke.py <cubulate> <model.gguf> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    layer_attention_scores_smoke.write_attention_scores_fixture(model)

    base_common = [
        binary,
        "cuda-layer-attention-block-smoke",
        str(model),
        *extra_args,
        "--layer",
        "0",
        "--context-length",
        "4",
    ]
    for bytes_per_element in (4, 2, 1):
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
        print(f"layer attention block smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
