#!/usr/bin/env python3
import json
import math
import subprocess
import sys


def expect(condition, message):
    if not condition:
        raise RuntimeError(message)


def run_json(command):
    completed = subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.returncode != 0:
        if completed.stdout:
            print(completed.stdout.rstrip(), file=sys.stderr)
        if completed.stderr:
            print(completed.stderr.rstrip(), file=sys.stderr)
        raise RuntimeError(f"command failed: {completed.returncode}")
    return json.loads(completed.stdout)


def assert_payload(payload, precision):
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["operation"] == "cuda_attention_int8_bench", "unexpected operation")
    expect(payload["precision"] == precision, "unexpected precision")
    expect(payload["head_size"] == 16, "unexpected head size")
    expect(payload["q_head_count"] == 4, "unexpected Q heads")
    expect(payload["kv_head_count"] == 2, "unexpected KV heads")
    expect(payload["context_length"] == 17, "unexpected context")
    expect(payload["repeat"] == 2, "unexpected repeat")
    expect(payload["include_values"] is True, "expected value measurement")
    expect(payload["attention_context_mode"] == "separate", "unexpected context mode")
    expect(payload["passed"] is True, "expected passing benchmark")
    expect(float(payload["score_kernel_ms_avg"]) > 0.0, "expected score timing")
    expect(float(payload["softmax_kernel_ms_avg"]) > 0.0, "expected softmax timing")
    expect(float(payload["value_kernel_ms_avg"]) > 0.0, "expected value timing")
    expect(float(payload["fused_context_kernel_ms_avg"]) == 0.0, "unexpected fused timing")
    expect(math.isfinite(float(payload["score_sample_sum"])), "expected finite score sample")

    if precision == "int8":
        expect(payload["attention_score_int8"] is True, "expected INT8 score path")
        expect(payload["attention_score_int8_tiled"] is True, "expected tiled INT8 score path")
        expect(payload["attention_score_int8_tokens_per_block"] == 4, "unexpected tile width")
        expect(payload["attention_value_cache_int8"] is True, "expected INT8 value path")
        expect(
            payload["attention_softmax_values_int8_fused"] is False,
            "unexpected fused INT8 context path",
        )
        expect(float(payload["query_quantization_ms_avg"]) > 0.0, "expected Q quant timing")
    else:
        expect(payload["attention_score_int8"] is False, "unexpected INT8 score path")
        expect(payload["attention_score_int8_tiled"] is False, "unexpected tiled score path")
        expect(payload["attention_score_int8_tokens_per_block"] == 0, "unexpected tile width")
        expect(payload["attention_value_cache_int8"] is False, "unexpected INT8 value path")
        expect(payload["query_quantization_ms_avg"] == 0, "unexpected Q quant timing")


def main():
    if len(sys.argv) != 2:
        print("usage: cuda_attention_int8_bench_smoke.py <cubulate>", file=sys.stderr)
        return 2

    binary = sys.argv[1]
    common = [
        binary,
        "cuda-attention-int8-bench",
        "--head-size",
        "16",
        "--q-heads",
        "4",
        "--kv-heads",
        "2",
        "--context-length",
        "17",
        "--repeat",
        "2",
        "--include-values",
    ]
    assert_payload(run_json([*common, "--precision", "int8"]), "int8")
    compare = run_json(
        [*common, "--precision", "int8", "--attention-context-mode", "compare"]
    )
    expect(compare["attention_context_mode"] == "compare", "expected compare context mode")
    expect(compare["passed"] is True, "expected passing compare benchmark")
    expect(
        compare["attention_softmax_values_int8_fused"] is True,
        "expected fused INT8 context compare path",
    )
    expect(float(compare["softmax_kernel_ms_avg"]) > 0.0, "expected compare softmax timing")
    expect(float(compare["value_kernel_ms_avg"]) > 0.0, "expected compare value timing")
    expect(
        float(compare["fused_context_kernel_ms_avg"]) > 0.0,
        "expected compare fused context timing",
    )
    assert_payload(run_json([*common, "--precision", "f16"]), "f16")
    assert_payload(run_json([*common, "--precision", "f32"]), "f32")

    invalid = subprocess.run(
        [
            binary,
            "cuda-attention-int8-bench",
            "--precision",
            "int8",
            "--head-size",
            "16",
            "--q-heads",
            "3",
            "--kv-heads",
            "2",
            "--context-length",
            "17",
            "--repeat",
            "1",
        ],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(invalid.returncode != 0, "invalid Q/KV grouping should fail")
    expect("divisible" in invalid.stderr, "unexpected invalid grouping error")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"cuda attention INT8 bench smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
