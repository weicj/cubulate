#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import run_cpu_int8_preview_qwen35_mixed_multilayer_smoke


EXPECTED_CACHE_TENSOR_NAMES = [
    "token_embd.weight",
    "blk.0.attn_qkv.weight",
    "blk.0.attn_gate.weight",
    "blk.0.ssm_alpha.weight",
    "blk.0.ssm_beta.weight",
    "blk.0.ssm_out.weight",
    "blk.0.ffn_gate.weight",
    "blk.0.ffn_up.weight",
    "blk.0.ffn_down.weight",
    "blk.1.attn_qkv.weight",
    "blk.1.attn_gate.weight",
    "blk.1.ssm_alpha.weight",
    "blk.1.ssm_beta.weight",
    "blk.1.ssm_out.weight",
    "blk.1.ffn_gate.weight",
    "blk.1.ffn_up.weight",
    "blk.1.ffn_down.weight",
    "blk.2.attn_qkv.weight",
    "blk.2.attn_gate.weight",
    "blk.2.ssm_alpha.weight",
    "blk.2.ssm_beta.weight",
    "blk.2.ssm_out.weight",
    "blk.2.ffn_gate.weight",
    "blk.2.ffn_up.weight",
    "blk.2.ffn_down.weight",
    "blk.3.attn_q.weight",
    "blk.3.attn_k.weight",
    "blk.3.attn_v.weight",
    "blk.3.attn_output.weight",
    "blk.3.ffn_gate.weight",
    "blk.3.ffn_up.weight",
    "blk.3.ffn_down.weight",
    "output.weight",
]

EXPECTED_EXECUTION_WEIGHT_TENSOR_NAMES = [
    name for name in EXPECTED_CACHE_TENSOR_NAMES if name != "token_embd.weight"
]

HYBRID_TIMING_FIELDS = [
    "hybrid_input_quant_reduction_elapsed_ms",
    "hybrid_input_quant_kernel_elapsed_ms",
    "hybrid_qkv_projection_kernel_elapsed_ms",
    "hybrid_attn_gate_projection_kernel_elapsed_ms",
    "hybrid_ssm_alpha_projection_kernel_elapsed_ms",
    "hybrid_ssm_beta_projection_kernel_elapsed_ms",
    "hybrid_conv_kernel_elapsed_ms",
    "hybrid_prepare_kernel_elapsed_ms",
    "hybrid_delta_net_kernel_elapsed_ms",
    "hybrid_headwise_rms_kernel_elapsed_ms",
    "hybrid_final_gate_kernel_elapsed_ms",
    "hybrid_ssm_out_quant_reduction_elapsed_ms",
    "hybrid_ssm_out_quant_kernel_elapsed_ms",
    "hybrid_ssm_out_projection_kernel_elapsed_ms",
    "hybrid_kernel_elapsed_ms_total",
]


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def numeric(payload: dict[str, object], field: str) -> int:
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return int(value)
    raise AssertionError(f"expected numeric field {field}")


def floating(payload: dict[str, object], field: str) -> float:
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return float(value)
    raise AssertionError(f"expected float-like field {field}")


def run_json(command: list[str]) -> dict[str, object]:
    completed = subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(completed.stderr == "", completed.stderr)
    payload = json.loads(completed.stdout)
    expect(isinstance(payload, dict), "JSON root must be an object")
    return payload


def build_explicit_cache(binary: Path, fixture: Path, cache_path: Path) -> dict[str, object]:
    payload = run_json(
        [
            str(binary),
            "int8-repack-cache-build",
            str(fixture),
            str(cache_path),
            "--cuda-session-tensors",
            "--layer-start",
            "0",
            "--layer-count",
            "4",
            "--json",
        ]
    )
    expect(payload["cache_ready"] is True, "cache build must succeed")
    expect(payload["output_exists"] is True, "cache output must exist")
    return payload


def assert_persisted_cache_metadata(
    payload: dict[str, object],
    *,
    expected_fields: dict[str, object],
    positive_numeric_fields: list[str] | None = None,
) -> None:
    for field, expected_value in expected_fields.items():
        expect(payload.get(field) == expected_value, f"unexpected {field}")
    for field in positive_numeric_fields or []:
        expect(numeric(payload, field) > 0, f"expected positive {field}")


def assert_layer(
    layer: dict[str, object],
    *,
    layer_index: int,
    token_index: int,
    hybrid: bool,
    expected_source: str,
    expected_cache_used: bool,
    expected_cache_path: str | None,
) -> None:
    expect(numeric(layer, "layer_index") == layer_index, "unexpected layer index")
    expect(numeric(layer, "token_index") == token_index, "unexpected layer token index")
    expect(numeric(layer, "hidden_size") == 64, "unexpected layer hidden size")
    expect(numeric(layer, "ffn_intermediate_size") == 8, "unexpected FFN intermediate size")
    expect(numeric(layer, "context_length") == 4, "unexpected layer context length")
    expect(
        numeric(layer, "visible_context_length") == token_index + 1,
        "unexpected layer visible context length",
    )
    expect(layer["standard_block_ready"] is True, "expected standard block readiness")
    expect(layer["attention_block_ready"] is True, "expected attention block readiness")
    expect(layer["ffn_block_ready"] is True, "expected FFN block readiness")
    expect(
        layer["attention_qkv_source"] == expected_source,
        "unexpected attention QKV source",
    )
    expect(
        layer["attention_qkv_int8_repack_cache_used"] is expected_cache_used,
        "unexpected attention QKV cache usage",
    )
    expect(
        layer["attention_qkv_int8_repack_cache_path"] == expected_cache_path,
        "unexpected attention QKV cache path",
    )
    expect(
        layer["attention_qkv_int8_runtime_ready"] is True,
        "expected attention QKV runtime readiness",
    )
    expect(
        layer["attention_qkv_execution_format"] == "ExecW8A8RowwiseSymmetric",
        "unexpected attention QKV execution format",
    )
    if hybrid:
        expect(layer["attention_output_source"] is None, "hybrid layer should not expose attention output source")
        expect(
            layer["attention_output_int8_repack_cache_used"] is False,
            "hybrid layer should not report attention output cache usage",
        )
        expect(
            layer["attention_output_int8_repack_cache_path"] is None,
            "hybrid layer should not report attention output cache path",
        )
        expect(
            layer["attention_output_int8_runtime_ready"] is False,
            "hybrid layer should not report attention output runtime readiness",
        )
        expect(
            layer["attention_output_execution_format"] is None,
            "hybrid layer should not report attention output execution format",
        )
    else:
        expect(
            layer["attention_output_source"] == expected_source,
            "unexpected attention output source",
        )
        expect(
            layer["attention_output_int8_repack_cache_used"] is expected_cache_used,
            "unexpected attention output cache usage",
        )
        expect(
            layer["attention_output_int8_repack_cache_path"] == expected_cache_path,
            "unexpected attention output cache path",
        )
        expect(
            layer["attention_output_int8_runtime_ready"] is True,
            "expected attention output runtime readiness",
        )
        expect(
            layer["attention_output_execution_format"] == "ExecW8A8RowwiseSymmetric",
            "unexpected attention output execution format",
        )
    expect(layer["int8_ffn_source"] == expected_source, "unexpected INT8 FFN source")
    expect(
        layer["int8_ffn_int8_repack_cache_used"] is expected_cache_used,
        "unexpected INT8 FFN cache usage",
    )
    expect(
        layer["int8_ffn_int8_repack_cache_path"] == expected_cache_path,
        "unexpected INT8 FFN cache path",
    )
    expect(
        layer["int8_ffn_execution_format"] == "ExecW8A8RowwiseSymmetric",
        "unexpected INT8 FFN execution format",
    )

    if hybrid:
        component_total = 0.0
        for field in HYBRID_TIMING_FIELDS:
            value = floating(layer, field)
            expect(value >= 0.0, f"expected non-negative {field}")
            if field != "hybrid_kernel_elapsed_ms_total":
                component_total += value
        expect(
            abs(floating(layer, "hybrid_kernel_elapsed_ms_total") - component_total) < 1e-3,
            "unexpected hybrid kernel timing total",
        )
        expect(
            floating(layer, "hybrid_qkv_projection_kernel_elapsed_ms") > 0.0,
            "expected positive hybrid qkv projection kernel timing",
        )
        expect(
            floating(layer, "hybrid_conv_kernel_elapsed_ms") > 0.0,
            "expected positive hybrid conv kernel timing",
        )
        expect(
            floating(layer, "hybrid_prepare_kernel_elapsed_ms") > 0.0,
            "expected positive hybrid prepare kernel timing",
        )
        expect(
            floating(layer, "hybrid_ssm_alpha_projection_kernel_elapsed_ms") > 0.0,
            "expected positive hybrid ssm_alpha projection timing",
        )
        expect(
            floating(layer, "hybrid_ssm_beta_projection_kernel_elapsed_ms") > 0.0,
            "expected positive hybrid ssm_beta projection timing",
        )
        expect(
            floating(layer, "hybrid_delta_net_kernel_elapsed_ms") > 0.0,
            "expected positive hybrid delta-net kernel timing",
        )
        expect(
            floating(layer, "hybrid_ssm_out_projection_kernel_elapsed_ms") > 0.0,
            "expected positive hybrid ssm_out projection timing",
        )
    else:
        for field in HYBRID_TIMING_FIELDS:
            expect(floating(layer, field) == 0.0, f"expected zero {field} on full-attention layer")

    if hybrid:
        expect(
            layer["hybrid_state_update_ready"] is True,
            "hybrid layer must report state update readiness",
        )
        expect(numeric(layer, "attention_q_size") == 16, "unexpected hybrid Q size")
        expect(numeric(layer, "attention_kv_size") == 0, "unexpected hybrid KV size")
        expect(numeric(layer, "head_count") == 8, "unexpected hybrid head count")
        expect(numeric(layer, "kv_head_count") == 0, "unexpected hybrid KV head count")
        expect(numeric(layer, "head_dim") == 4, "unexpected hybrid head dim")
        expect(
            layer["attention_projected_q_reused"] is False,
            "hybrid layer should not reuse projected Q",
        )
        expect(
            numeric(layer, "q_projection_execution_count") == 1,
            "unexpected hybrid Q projection count",
        )
        expect(
            numeric(layer, "k_projection_execution_count") == 0,
            "unexpected hybrid K projection count",
        )
        expect(
            numeric(layer, "v_projection_execution_count") == 0,
            "unexpected hybrid V projection count",
        )
        return

    expect(
        layer["hybrid_state_update_ready"] is False,
        "full-attention layer must not report hybrid state updates",
    )
    expect(numeric(layer, "attention_q_size") == 64, "unexpected full-attention Q size")
    expect(numeric(layer, "attention_kv_size") == 32, "unexpected full-attention KV size")
    expect(numeric(layer, "head_count") == 4, "unexpected full-attention head count")
    expect(numeric(layer, "kv_head_count") == 2, "unexpected full-attention KV head count")
    expect(numeric(layer, "head_dim") == 16, "unexpected full-attention head dim")
    expect(
        layer["attention_projected_q_reused"] is True,
        "full-attention layer should reuse projected Q",
    )
    expect(
        numeric(layer, "q_projection_execution_count") == 1,
        "unexpected full-attention Q projection count",
    )
    expect(
        numeric(layer, "k_projection_execution_count") == 1,
        "unexpected full-attention K projection count",
    )
    expect(
        numeric(layer, "v_projection_execution_count") == 1,
        "unexpected full-attention V projection count",
    )


def assert_payload(
    payload: dict[str, object],
    *,
    fixture: Path,
    expected_source: str,
    expected_cache_used: bool,
    expected_cache_path: str | None,
    expected_output_weight_source: str | None = None,
    expected_output_weight_cache_used: bool = False,
    expected_output_weight_cache_path: str | None = None,
    expected_output_weight_runtime_ready: bool = False,
    expected_output_weight_execution_format: str | None = None,
    bytes_per_element: int,
    expected_kv_bytes_total: int,
) -> None:
    expect(
        payload.get("cuda_kernel_timing_requested") == "hybrid-layer-v1",
        "expected requested hybrid-layer timing",
    )
    expect(payload.get("cuda_kernel_timing_active") is True, "expected active hybrid-layer timing")
    expect(
        payload.get("cuda_kernel_timing_schema") == "hybrid_layer_v1",
        "unexpected hybrid timing schema",
    )
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == "cuda_session", "unexpected source")
    expect(payload["operation"] == "session_greedy_decode", "unexpected operation")
    expect(payload["session_prepared"] is True, "expected prepared session")
    expect(payload["decode_ready"] is True, "expected decode readiness")
    expect(payload["inference_ready"] is True, "expected inference readiness")
    expect(payload["session_layer_runner_ready"] is True, "expected layer runner readiness")
    expect(payload["int8_ffn_prewarm_enabled"] is True, "expected INT8 FFN prewarm")
    expect(
        numeric(payload, "int8_ffn_prewarm_executor_count") >= 1,
        "expected prewarmed FFN executor",
    )
    expect(payload["int8_output_prewarm_enabled"] is True, "expected output prewarm")
    expect(
        numeric(payload, "int8_output_prewarm_weight_count") == 1,
        "expected one prewarmed output weight",
    )
    expect(
        numeric(payload, "int8_attention_prewarm_layer_count") >= 1,
        "expected prewarmed full-attention layer",
    )
    expect(
        numeric(payload, "int8_hybrid_prewarm_layer_count") >= 1,
        "expected prewarmed hybrid layer state",
    )
    expect(
        numeric(payload, "runner_cached_executor_count") >= 5,
        "expected cached CUDA executors",
    )
    expect(
        numeric(payload, "runner_executor_create_count") >= 5,
        "expected CUDA executor creation",
    )
    expect(
        numeric(payload, "runner_executor_hit_count") >= 2,
        "expected CUDA executor reuse",
    )
    expect(Path(payload["file"]).resolve() == fixture.resolve(), "unexpected fixture path")
    expect(payload["architecture"] == "qwen35", "unexpected architecture")
    expect(payload["token_ids"] == [0, 9, 1], "unexpected token ids")
    expect(numeric(payload, "prompt_token_index") == 1, "unexpected prompt token index")
    expect(numeric(payload, "initial_token_id") == 9, "unexpected initial token id")
    expect(numeric(payload, "generated_token_count") == 2, "unexpected generated token count")
    expect(numeric(payload, "step_count") == 2, "unexpected step count")
    expect(numeric(payload, "layers_per_step") == 4, "unexpected layers per step")
    expect(numeric(payload, "layer_start") == 0, "unexpected layer start")
    expect(numeric(payload, "layer_count") == 4, "unexpected layer count")
    expect(numeric(payload, "layer_end_exclusive") == 4, "unexpected layer end")
    expect(numeric(payload, "context_length") == 4, "unexpected context length")
    expect(
        numeric(payload, "bytes_per_element") == bytes_per_element,
        "unexpected bytes per element",
    )
    expect(
        numeric(payload, "kv_bytes_total") == expected_kv_bytes_total,
        "unexpected KV bytes total",
    )
    expect(numeric(payload, "hidden_size") == 64, "unexpected hidden size")
    expect(numeric(payload, "vocab_size") == 16, "unexpected vocab size")
    expect(numeric(payload, "logits_rows") == 16, "unexpected logits rows")
    expect(payload["stop_reason"] == "max_new_tokens", "unexpected stop reason")
    expect(payload["stopped_early"] is False, "decode should not stop early")

    steps = payload.get("steps")
    expect(isinstance(steps, list) and len(steps) == 2, "expected two decode steps")

    generated_token_ids = payload.get("generated_token_ids")
    expect(isinstance(generated_token_ids, list), "expected generated token ids")

    expected_execution_weight_tensor_names = sorted(EXPECTED_EXECUTION_WEIGHT_TENSOR_NAMES)
    layer_weight_tensor_names = [
        name
        for name in EXPECTED_EXECUTION_WEIGHT_TENSOR_NAMES
        if name != "output.weight"
    ]
    expected_cache_backed = [
        name
        for name in EXPECTED_EXECUTION_WEIGHT_TENSOR_NAMES
        if (name in layer_weight_tensor_names and expected_cache_used)
        or (name == "output.weight" and expected_output_weight_cache_used)
    ]
    expected_gguf_fallback = [
        name
        for name in EXPECTED_EXECUTION_WEIGHT_TENSOR_NAMES
        if name not in expected_cache_backed
    ]
    expect(
        payload["execution_weight_tensor_names"] == expected_execution_weight_tensor_names,
        "unexpected top-level execution weight tensors",
    )
    expect(
        payload["execution_cache_backed_tensor_names"] == sorted(expected_cache_backed),
        "unexpected top-level cache-backed execution tensors",
    )
    expect(
        payload["execution_gguf_fallback_tensor_names"] == sorted(expected_gguf_fallback),
        "unexpected top-level GGUF fallback execution tensors",
    )
    expect(
        numeric(payload, "execution_weight_tensor_count")
        == len(EXPECTED_EXECUTION_WEIGHT_TENSOR_NAMES),
        "unexpected top-level execution tensor count",
    )
    expect(
        numeric(payload, "execution_cache_backed_tensor_count") == len(expected_cache_backed),
        "unexpected top-level cache-backed tensor count",
    )
    expect(
        numeric(payload, "execution_gguf_fallback_tensor_count") == len(expected_gguf_fallback),
        "unexpected top-level GGUF fallback tensor count",
    )
    expect(
        payload["execution_weights_fully_cache_backed"]
        is (len(expected_gguf_fallback) == 0),
        "unexpected top-level full cache-back result",
    )
    expect(
        abs(
            float(payload["execution_cache_coverage_ratio"])
            - (len(expected_cache_backed) / len(EXPECTED_EXECUTION_WEIGHT_TENSOR_NAMES))
        )
        < 1e-6,
        "unexpected top-level cache coverage ratio",
    )

    step_token_ids: list[int] = []
    for step_index, step in enumerate(steps):
        token_index = step_index + 1
        expect(numeric(step, "step_index") == step_index, "unexpected step index")
        expect(numeric(step, "token_index") == token_index, "unexpected token index")
        expect(
            numeric(step, "visible_context_length") == token_index + 1,
            "unexpected visible context length",
        )
        expect(step["standard_block_ready"] is True, "expected standard block readiness")
        expect(step["runtime_logits_ready"] is True, "expected runtime logits readiness")
        expect(
            step["output_weight_source"] == expected_output_weight_source,
            "unexpected output weight source",
        )
        expect(
            step["output_weight_int8_runtime_ready"] is expected_output_weight_runtime_ready,
            "expected output weight INT8 runtime readiness",
        )
        expect(
            step["output_weight_int8_repack_cache_used"]
            is expected_output_weight_cache_used,
            "unexpected output weight cache usage",
        )
        expect(
            step["output_weight_int8_repack_cache_path"]
            == expected_output_weight_cache_path,
            "unexpected output weight cache path",
        )
        expect(
            step["output_weight_execution_format"]
            == expected_output_weight_execution_format,
            "unexpected output weight execution format",
        )
        expect(step["stop_triggered"] is False, "max-new-token run should not stop early")
        layers = step.get("layers")
        expect(isinstance(layers, list) and len(layers) == 4, "expected four layer summaries")

        for layer_index in range(3):
            assert_layer(
                layers[layer_index],
                layer_index=layer_index,
                token_index=token_index,
                hybrid=True,
                expected_source=expected_source,
                expected_cache_used=expected_cache_used,
                expected_cache_path=expected_cache_path,
            )
        assert_layer(
            layers[3],
            layer_index=3,
            token_index=token_index,
            hybrid=False,
            expected_source=expected_source,
            expected_cache_used=expected_cache_used,
            expected_cache_path=expected_cache_path,
        )
        expected_last_layer_execution = [
            name
            for name in EXPECTED_EXECUTION_WEIGHT_TENSOR_NAMES
            if name.startswith("blk.3.") or name == "output.weight"
        ]
        expected_last_layer_cache_backed = [
            name
            for name in expected_last_layer_execution
            if (name != "output.weight" and expected_cache_used)
            or (name == "output.weight" and expected_output_weight_cache_used)
        ]
        expected_last_layer_gguf_fallback = [
            name
            for name in expected_last_layer_execution
            if name not in expected_last_layer_cache_backed
        ]
        expect(
            layers[3]["execution_weight_tensor_names"] == sorted(expected_last_layer_execution),
            "unexpected final-layer execution tensors",
        )
        expect(
            layers[3]["execution_cache_backed_tensor_names"]
            == sorted(expected_last_layer_cache_backed),
            "unexpected final-layer cache-backed tensors",
        )
        expect(
            layers[3]["execution_gguf_fallback_tensor_names"]
            == sorted(expected_last_layer_gguf_fallback),
            "unexpected final-layer GGUF fallback tensors",
        )

        step_token_ids.append(numeric(step, "next_token_id"))

    expect(generated_token_ids == step_token_ids, "generated token ids must match step outputs")


def assert_cache_artifact_metadata(payload: dict[str, object], expected_cache_path: Path) -> None:
    expect(payload["cache_ready"] is True, "cache inspect must succeed")
    expect(
        payload["cache_selection_kind"] == "cuda_session_layer_range",
        "unexpected cache selection kind",
    )
    expect(
        payload["cache_cuda_session_tensors_selected"] is True,
        "cache should report CUDA layer-range selection",
    )
    expect(
        numeric(payload, "cache_selection_layer_start") == 0,
        "unexpected cache layer start",
    )
    expect(
        numeric(payload, "cache_selection_layer_count") == 4,
        "unexpected cache layer count",
    )
    expect(
        numeric(payload, "cache_selection_layer_end_exclusive") == 4,
        "unexpected cache layer end",
    )
    expect(
        payload["cache_path"] == str(expected_cache_path),
        "unexpected cache path",
    )
    expect(
        numeric(payload, "tensor_count") == len(EXPECTED_CACHE_TENSOR_NAMES),
        "unexpected cache tensor count",
    )
    expect(
        numeric(payload, "selected_tensor_count") == len(EXPECTED_CACHE_TENSOR_NAMES),
        "unexpected selected tensor count",
    )
    expect(
        [tensor["name"] for tensor in payload["tensors"]] == EXPECTED_CACHE_TENSOR_NAMES,
        "unexpected cache tensor names",
    )


def inspect_cache(binary: Path, cache_path: Path) -> dict[str, object]:
    payload = run_json(
        [
            str(binary),
            "int8-repack-cache-inspect",
            str(cache_path),
            "--json",
        ]
    )
    assert_cache_artifact_metadata(payload, cache_path)
    expect(
        numeric(payload, "selected_tensor_count") == len(EXPECTED_CACHE_TENSOR_NAMES),
        "unexpected attached cache tensor count",
    )
    return payload


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: qwen35_cuda_session_greedy_decode_mixed_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    default_cache_path = fixture.with_suffix(".nxi8")
    cache_path = fixture.with_suffix(".explicit.nxi8")
    auto_cache_paths: list[Path] = []

    fixture.unlink(missing_ok=True)
    default_cache_path.unlink(missing_ok=True)
    cache_path.unlink(missing_ok=True)
    run_cpu_int8_preview_qwen35_mixed_multilayer_smoke.write_fixture(fixture)

    base_command_prefix = [
        str(binary),
        "cuda-session-greedy-decode",
        str(fixture),
        *extra_args,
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
        "--cuda-kernel-timing",
        "hybrid-layer-v1",
        "--pinned",
        "--add-bos",
        "--add-eos",
    ]

    build_payload = build_explicit_cache(binary, fixture, cache_path)
    expect(
        build_payload["cache_selection_kind"] == "cuda_session_layer_range",
        "bad explicit cache selection kind",
    )
    expect(
        build_payload["cache_cuda_session_tensors_selected"] is True,
        "expected explicit CUDA-targeted cache metadata",
    )
    expect(
        build_payload["cuda_session_tensors_selected"] is True,
        "expected explicit CUDA-targeted tensor selection",
    )
    expect(
        numeric(build_payload, "selected_tensor_count") == len(EXPECTED_CACHE_TENSOR_NAMES),
        "unexpected explicit selection size",
    )
    expect(
        numeric(build_payload, "written_tensor_count") == len(EXPECTED_CACHE_TENSOR_NAMES),
        "unexpected explicit cache size",
    )
    expect(
        [tensor["name"] for tensor in build_payload["tensors"]] == EXPECTED_CACHE_TENSOR_NAMES,
        "unexpected explicit cache tensor names",
    )
    inspect_cache(binary, cache_path)

    for bytes_per_element, expected_kv_bytes_total in ((4, 1024), (2, 512)):
        auto_cache_path = fixture.parent / f"{fixture.stem}.auto_bpe{bytes_per_element}.nxi8"
        auto_cache_paths.append(auto_cache_path)
        auto_cache_path.unlink(missing_ok=True)
        base_command = [
            *base_command_prefix,
            "--bytes-per-element",
            str(bytes_per_element),
        ]

        payload = run_json(base_command)
        assert_payload(
            payload,
            fixture=fixture,
            expected_source="gguf_repacked_cuda",
            expected_cache_used=False,
            expected_cache_path=None,
            expected_output_weight_source="gguf_repacked_cuda",
            expected_output_weight_cache_used=False,
            expected_output_weight_cache_path=None,
            expected_output_weight_runtime_ready=True,
            expected_output_weight_execution_format="ExecW8A8RowwiseSymmetric",
            bytes_per_element=bytes_per_element,
            expected_kv_bytes_total=expected_kv_bytes_total,
        )
        assert_persisted_cache_metadata(
            payload,
            expected_fields={
                "persisted_int8_repack_cache_explicit_request": False,
                "persisted_int8_repack_cache_create_if_missing": False,
                "persisted_int8_repack_cache_implicit_auto_path": False,
                "persisted_int8_repack_cache_created": False,
                "persisted_int8_repack_cache_created_tensor_count": 0,
                "persisted_int8_repack_cache_created_bytes": 0,
                "persisted_int8_repack_cache_expanded": False,
                "persisted_int8_repack_cache_expanded_tensor_count": 0,
                "persisted_int8_repack_cache_expanded_output_bytes": 0,
                "persisted_int8_repack_cache_replaced_incompatible": False,
                "persisted_int8_repack_cache_target_cpu_int8_preview_tensors_selected": False,
                "persisted_int8_repack_cache_target_cuda_session_tensors_selected": False,
                "persisted_int8_repack_cache_target_selection_layer_start": 0,
                "persisted_int8_repack_cache_target_selection_layer_count": 0,
                "persisted_int8_repack_cache_target_selection_layer_end_exclusive": 0,
                "persisted_int8_repack_cache_loaded": False,
                "persisted_int8_repack_cache_path": None,
                "persisted_int8_repack_cache_tensor_count": 0,
                "persisted_int8_repack_cache_version": 0,
                "persisted_int8_repack_cache_selection_kind": None,
                "persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected": False,
                "persisted_int8_repack_cache_selection_cuda_session_tensors_selected": False,
                "persisted_int8_repack_cache_selection_layer_start": 0,
                "persisted_int8_repack_cache_selection_layer_count": 0,
                "persisted_int8_repack_cache_selection_layer_end_exclusive": 0,
                "persisted_int8_repack_cache_incompatible_reason": None,
            },
        )

        cached_payload = run_json([*base_command, "--int8-repack-cache", str(cache_path)])
        assert_payload(
            cached_payload,
            fixture=fixture,
            expected_source="nxi8_cache_cuda",
            expected_cache_used=True,
            expected_cache_path=str(cache_path),
            expected_output_weight_source="nxi8_cache_cuda",
            expected_output_weight_cache_used=True,
            expected_output_weight_cache_path=str(cache_path),
            expected_output_weight_runtime_ready=True,
            expected_output_weight_execution_format="ExecW8A8RowwiseSymmetric",
            bytes_per_element=bytes_per_element,
            expected_kv_bytes_total=expected_kv_bytes_total,
        )
        assert_persisted_cache_metadata(
            cached_payload,
            expected_fields={
                "persisted_int8_repack_cache_explicit_request": True,
                "persisted_int8_repack_cache_create_if_missing": False,
                "persisted_int8_repack_cache_implicit_auto_path": False,
                "persisted_int8_repack_cache_created": False,
                "persisted_int8_repack_cache_created_tensor_count": 0,
                "persisted_int8_repack_cache_created_bytes": 0,
                "persisted_int8_repack_cache_expanded": False,
                "persisted_int8_repack_cache_expanded_tensor_count": 0,
                "persisted_int8_repack_cache_expanded_output_bytes": 0,
                "persisted_int8_repack_cache_replaced_incompatible": False,
                "persisted_int8_repack_cache_target_cpu_int8_preview_tensors_selected": False,
                "persisted_int8_repack_cache_target_cuda_session_tensors_selected": False,
                "persisted_int8_repack_cache_target_selection_layer_start": 0,
                "persisted_int8_repack_cache_target_selection_layer_count": 0,
                "persisted_int8_repack_cache_target_selection_layer_end_exclusive": 0,
                "persisted_int8_repack_cache_loaded": True,
                "persisted_int8_repack_cache_path": str(cache_path),
                "persisted_int8_repack_cache_tensor_count": len(EXPECTED_CACHE_TENSOR_NAMES),
                "persisted_int8_repack_cache_version": 3,
                "persisted_int8_repack_cache_selection_kind": "cuda_session_layer_range",
                "persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected": False,
                "persisted_int8_repack_cache_selection_cuda_session_tensors_selected": True,
                "persisted_int8_repack_cache_selection_layer_start": 0,
                "persisted_int8_repack_cache_selection_layer_count": 4,
                "persisted_int8_repack_cache_selection_layer_end_exclusive": 4,
                "persisted_int8_repack_cache_incompatible_reason": None,
            },
        )

        auto_cached_payload = run_json(
            [
                *base_command,
                "--int8-repack-cache",
                str(auto_cache_path),
                "--int8-repack-cache-create-if-missing",
                "--cuda-session-tensors",
            ]
        )
        assert_payload(
            auto_cached_payload,
            fixture=fixture,
            expected_source="nxi8_cache_cuda",
            expected_cache_used=True,
            expected_cache_path=str(auto_cache_path),
            expected_output_weight_source="nxi8_cache_cuda",
            expected_output_weight_cache_used=True,
            expected_output_weight_cache_path=str(auto_cache_path),
            expected_output_weight_runtime_ready=True,
            expected_output_weight_execution_format="ExecW8A8RowwiseSymmetric",
            bytes_per_element=bytes_per_element,
            expected_kv_bytes_total=expected_kv_bytes_total,
        )
        assert_persisted_cache_metadata(
            auto_cached_payload,
            expected_fields={
                "persisted_int8_repack_cache_explicit_request": True,
                "persisted_int8_repack_cache_create_if_missing": True,
                "persisted_int8_repack_cache_implicit_auto_path": False,
                "persisted_int8_repack_cache_created": True,
                "persisted_int8_repack_cache_created_tensor_count": len(EXPECTED_CACHE_TENSOR_NAMES),
                "persisted_int8_repack_cache_expanded": False,
                "persisted_int8_repack_cache_expanded_tensor_count": 0,
                "persisted_int8_repack_cache_expanded_output_bytes": 0,
                "persisted_int8_repack_cache_replaced_incompatible": False,
                "persisted_int8_repack_cache_target_cpu_int8_preview_tensors_selected": False,
                "persisted_int8_repack_cache_target_cuda_session_tensors_selected": True,
                "persisted_int8_repack_cache_target_selection_layer_start": 0,
                "persisted_int8_repack_cache_target_selection_layer_count": 4,
                "persisted_int8_repack_cache_target_selection_layer_end_exclusive": 4,
                "persisted_int8_repack_cache_loaded": True,
                "persisted_int8_repack_cache_path": str(auto_cache_path),
                "persisted_int8_repack_cache_tensor_count": len(EXPECTED_CACHE_TENSOR_NAMES),
                "persisted_int8_repack_cache_version": 3,
                "persisted_int8_repack_cache_selection_kind": "cuda_session_layer_range",
                "persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected": False,
                "persisted_int8_repack_cache_selection_cuda_session_tensors_selected": True,
                "persisted_int8_repack_cache_selection_layer_start": 0,
                "persisted_int8_repack_cache_selection_layer_count": 4,
                "persisted_int8_repack_cache_selection_layer_end_exclusive": 4,
                "persisted_int8_repack_cache_incompatible_reason": None,
            },
            positive_numeric_fields=["persisted_int8_repack_cache_created_bytes"],
        )
        expect(auto_cache_path.exists(), "auto-created cache must exist")
        inspect_cache(binary, auto_cache_path)

    fixture.unlink(missing_ok=True)
    default_cache_path.unlink(missing_ok=True)
    cache_path.unlink(missing_ok=True)
    for auto_cache_path in auto_cache_paths:
        auto_cache_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"qwen35 CUDA session greedy decode mixed smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
