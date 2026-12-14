#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import run_cpu_int8_preview_qwen35_mixed_multilayer_smoke


HYBRID_TIMING_FIELD = "hybrid_kernel_elapsed_ms_total"


def expect(condition: bool, message: str) -> None:
  if not condition:
    raise AssertionError(message)


def floating(payload: dict, field: str) -> float:
    value = payload.get(field)
    if not isinstance(value, (int, float)):
        raise AssertionError(f"expected numeric {field}")
    return float(value)


def main() -> int:
    if len(sys.argv) != 3:
        print(f"usage: {sys.argv[0]} <cubulate> <fixture.gguf>", file=sys.stderr)
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    fixture.unlink(missing_ok=True)
    run_cpu_int8_preview_qwen35_mixed_multilayer_smoke.write_fixture(fixture)

    command = [
        str(binary),
        "cuda-session-greedy-decode",
        str(fixture),
        "--prompt",
        "hello",
        "--layer-start",
        "0",
        "--layer-count",
        "auto",
        "--context-length",
        "4",
        "--max-new-tokens",
        "2",
        "--gpu-budget-bytes",
        "262144",
        "--staging-bytes",
        "4096",
        "--prompt-token-index",
        "1",
        "--pinned",
        "--add-bos",
        "--add-eos",
        "--bytes-per-element",
        "2",
    ]
    completed = subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(completed.stderr == "", completed.stderr)
    payload = json.loads(completed.stdout)

    expect(payload["decode_ready"] is True, "expected decode_ready=true")
    expect(payload["cuda_kernel_timing_requested"] == "off", "expected timing=off")
    expect(payload["cuda_kernel_timing_active"] is False, "timing must be inactive")
    expect(payload["cuda_kernel_timing_schema"] is None, "timing schema must be null")
    expect(
        payload["logits_input_rmsnorm_int8_fusion_requested"] is True,
        "expected default logits RMSNorm fusion request",
    )
    expect(
        payload["logits_output_buffer_reuse_requested"] is True,
        "expected default logits output buffer reuse request",
    )
    expect(
        payload["qwen35_hybrid_output_residual_add_fusion_requested"] is True,
        "expected default Qwen3.5 hybrid output residual-add fusion request",
    )
    expect(payload["decode_layer_sequence_graph_requested"] is False,
           "decode layer graph must remain opt-in")
    expect(payload["decode_layer_sequence_graph_used"] is False,
           "default serving path must not use the experimental graph")
    expect(payload["generated_token_ids"] == [0, 0], "unexpected generated token ids")

    steps = payload["steps"]
    expect(isinstance(steps, list) and len(steps) == 2, "expected two decode steps")
    for step in steps:
        expect(
            step["logits_output_buffer_reused"] is True,
            "decode should reuse the logits executor workspace",
        )
        layers = step["layers"]
        expect(isinstance(layers, list) and len(layers) == 4, "expected mixed layer topology")
        for layer in layers:
            expect(HYBRID_TIMING_FIELD not in layer, "fast mode must omit hybrid timing fields")

    graph_control = subprocess.run(
        [*command, "--decode-layer-sequence-graph"],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(graph_control.stderr == "", graph_control.stderr)
    graph_control_payload = json.loads(graph_control.stdout)
    expect(graph_control_payload["decode_ready"] is True, "graph-off control decode failed")
    expect(
        graph_control_payload["decode_layer_sequence_graph_requested"] is True,
        "expected explicit decode layer graph request",
    )
    expect(
        graph_control_payload["decode_layer_sequence_graph_used"] is True,
        "explicit decode layer graph must launch",
    )
    expect(
        graph_control_payload["generated_token_ids"] == payload["generated_token_ids"],
        "decode layer graph changed greedy token ids",
    )

    timed = subprocess.run(
        [*command, "--cuda-kernel-timing", "fast-decode-v1"],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(timed.stderr == "", timed.stderr)
    timed_payload = json.loads(timed.stdout)
    expect(timed_payload["decode_ready"] is True, "fast timing decode failed")
    expect(
        timed_payload["cuda_kernel_timing_requested"] == "fast-decode-v1",
        "expected fast decode timing request",
    )
    expect(timed_payload["cuda_kernel_timing_active"] is True, "fast timing must be active")
    expect(
        timed_payload["cuda_kernel_timing_schema"] == "fast_decode_v1",
        "unexpected fast decode timing schema",
    )
    expect(
        timed_payload["generated_token_ids"] == payload["generated_token_ids"],
        "fast timing changed greedy token ids",
    )
    expect(
        timed_payload["decode_layer_sequence_graph_requested"] is False,
        "fast timing must retain the opt-in graph default",
    )
    expect(
        timed_payload["decode_layer_sequence_graph_available"] is False,
        "fast timing without explicit opt-in must not capture decode graph",
    )
    expect(
        timed_payload["decode_layer_sequence_graph_used"] is False,
        "fast timing without explicit opt-in must use per-layer execution",
    )
    timed_steps = timed_payload["steps"]
    expect(isinstance(timed_steps, list) and len(timed_steps) == 2, "expected timed steps")
    total_layer_device_ms = 0.0
    for step in timed_steps:
        expect(
            step["fast_decode_device_timing_available"] is True,
            "expected fast device timing on every step",
        )
        expect(step["greedy_argmax_device_timed"] is True, "expected timed greedy argmax")
        total_layer_device_ms += floating(step, "layer_sequence_device_elapsed_ms")
        expect(
            floating(step, "logits_projection_device_elapsed_ms") >= 0.0,
            "negative logits device timing",
        )
        expect(
            floating(step, "greedy_argmax_device_elapsed_ms") >= 0.0,
            "negative greedy argmax device timing",
        )
        expect(
            "fast_decode_layer_breakdown_available" not in step,
            "fast decode v1 must not add v2 layer breakdown fields",
        )
        for layer in step["layers"]:
            expect(HYBRID_TIMING_FIELD not in layer, "fast timing must retain the fast layer schema")
    expect(total_layer_device_ms > 0.0, "expected positive layer device timing")

    layer_timed = subprocess.run(
        [*command, "--cuda-kernel-timing", "fast-decode-v2"],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(layer_timed.stderr == "", layer_timed.stderr)
    layer_timed_payload = json.loads(layer_timed.stdout)
    expect(layer_timed_payload["decode_ready"] is True, "fast decode v2 failed")
    expect(
        layer_timed_payload["cuda_kernel_timing_requested"] == "fast-decode-v2",
        "expected fast decode v2 timing request",
    )
    expect(
        layer_timed_payload["cuda_kernel_timing_schema"] == "fast_decode_v2",
        "unexpected fast decode v2 timing schema",
    )
    expect(
        layer_timed_payload["generated_token_ids"] == payload["generated_token_ids"],
        "fast decode v2 changed greedy token ids",
    )
    expect(
        layer_timed_payload["decode_layer_sequence_graph_available"] is False,
        "fast decode v2 must retain per-layer timing boundaries",
    )
    expect(
        layer_timed_payload["decode_layer_sequence_graph_used"] is False,
        "fast decode v2 must not replace per-layer timing with a whole graph",
    )
    for step in layer_timed_payload["steps"]:
        expect(
            step["fast_decode_layer_breakdown_available"] is True,
            "fast decode v2 must report a layer breakdown",
        )
        hybrid_elapsed_ms = floating(step, "hybrid_layer_sequence_device_elapsed_ms")
        standard_elapsed_ms = floating(step, "standard_layer_sequence_device_elapsed_ms")
        expect(hybrid_elapsed_ms > 0.0, "expected positive hybrid layer timing")
        expect(standard_elapsed_ms > 0.0, "expected positive standard layer timing")
        expect(
            hybrid_elapsed_ms + standard_elapsed_ms
            <= floating(step, "layer_sequence_device_elapsed_ms") + 0.25,
            "layer category timing must fit within the outer layer sequence",
        )

    sampled = subprocess.run(
        [
            *command,
            "--cuda-kernel-timing",
            "fast-decode-v1",
            "--temperature",
            "0.7",
            "--seed",
            "7",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(sampled.stderr == "", sampled.stderr)
    sampled_payload = json.loads(sampled.stdout)
    expect(sampled_payload["decode_ready"] is True, "sampled fast timing decode failed")
    expect(sampled_payload["sampling_enabled"] is True, "expected sampled decode")
    for step in sampled_payload["steps"]:
        expect(
            step["fast_decode_device_timing_available"] is True,
            "sampled step should retain device stage timing",
        )
        expect(
            step["greedy_argmax_device_timed"] is False,
            "sampling must not report a device greedy argmax",
        )
        expect(
            floating(step, "greedy_argmax_device_elapsed_ms") == 0.0,
            "sampling must not assign a device argmax duration",
        )

    control = subprocess.run(
        [
            *command,
            "--no-logits-input-rmsnorm-int8-fusion",
            "--no-logits-output-buffer-reuse",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(control.stderr == "", control.stderr)
    control_payload = json.loads(control.stdout)
    expect(control_payload["decode_ready"] is True, "control decode failed")
    expect(
        control_payload["logits_input_rmsnorm_int8_fusion_requested"] is False,
        "expected disabled logits RMSNorm fusion request",
    )
    expect(
        control_payload["logits_output_buffer_reuse_requested"] is False,
        "expected disabled logits output buffer reuse request",
    )
    expect(
        control_payload["generated_token_ids"] == payload["generated_token_ids"],
        "logits diagnostic toggles changed greedy tokens",
    )
    for step in control_payload["steps"]:
        expect(
            step["logits_output_buffer_reused"] is False,
            "disabled workspace reuse should materialize logits output",
        )

    output_add_control = subprocess.run(
        [*command, "--no-qwen35-hybrid-output-residual-add-fusion"],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(output_add_control.stderr == "", output_add_control.stderr)
    output_add_control_payload = json.loads(output_add_control.stdout)
    expect(output_add_control_payload["decode_ready"] is True, "output-add control decode failed")
    expect(
        output_add_control_payload["qwen35_hybrid_output_residual_add_fusion_requested"] is False,
        "expected disabled Qwen3.5 hybrid output residual-add fusion request",
    )
    expect(
        output_add_control_payload["generated_token_ids"] == payload["generated_token_ids"],
        "Qwen3.5 hybrid output-add diagnostic toggle changed greedy tokens",
    )

    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
