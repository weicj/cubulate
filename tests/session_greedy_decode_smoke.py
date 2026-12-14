#!/usr/bin/env python3
import json
import subprocess
import sys
from pathlib import Path

from session_token_standard_block_logits_smoke import (
    write_session_token_standard_block_logits_fixture,
)

EXECUTION_WEIGHT_TENSOR_NAMES = [
    "blk.0.attn_k.weight",
    "blk.0.attn_output.weight",
    "blk.0.attn_q.weight",
    "blk.0.attn_v.weight",
    "blk.0.ffn_down.weight",
    "blk.0.ffn_gate.weight",
    "blk.0.ffn_up.weight",
    "output.weight",
]
RUNNER_EXECUTOR_COUNT = 4
RUNNER_INT8_WEIGHT_COUNT = len(EXECUTION_WEIGHT_TENSOR_NAMES)
CUDA_SESSION_CACHE_TENSOR_COUNT = len(EXECUTION_WEIGHT_TENSOR_NAMES) + 1


def expect(condition, message):
    if not condition:
        raise RuntimeError(message)


def numeric(payload, field):
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return int(value)
    raise RuntimeError(f"expected numeric {field}")


def stable_step_trace(payload):
    volatile_step_fields = {
        "wall_elapsed_ms",
        "layer_sequence_enqueue_elapsed_ms",
        "logits_and_sampling_elapsed_ms",
    }
    stable_steps = []
    for step in payload["steps"]:
        stable_step = {
            field: value for field, value in step.items() if field not in volatile_step_fields
        }
        stable_step["layers"] = [
            {
                field: value
                for field, value in layer.items()
                if field != "layer_wall_elapsed_ms" and not field.endswith("_kernel_elapsed_ms")
            }
            for layer in step["layers"]
        ]
        stable_steps.append(stable_step)
    return stable_steps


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


def without_option(args: list[str], flag: str) -> list[str]:
    filtered: list[str] = []
    skip = False
    for value in args:
        if skip:
            skip = False
            continue
        if value == flag:
            skip = True
            continue
        filtered.append(value)
    return filtered


def build_explicit_cache(
    binary: str,
    model: Path,
    cache_path: Path,
    extra_build_args: list[str] | None = None,
) -> dict:
    payload = run_json(
        [
            binary,
            "int8-repack-cache-build",
            str(model),
            str(cache_path),
            *(extra_build_args or []),
            "--json",
        ]
    )
    expect(payload["cache_ready"] is True, "cache build must succeed")
    expect(payload["output_exists"] is True, "cache output must exist")
    return payload


def assert_persisted_cache_metadata(
    payload: dict,
    *,
    expected_fields: dict[str, object],
    positive_numeric_fields: list[str] | None = None,
) -> None:
    for field, expected_value in expected_fields.items():
        expect(payload.get(field) == expected_value, f"unexpected {field}")
    for field in positive_numeric_fields or []:
        expect(numeric(payload, field) > 0, f"expected positive {field}")


def expected_runner_executor_count(cache_only_embedding: bool = False) -> int:
    return RUNNER_EXECUTOR_COUNT + int(cache_only_embedding)


def expected_runner_int8_weight_count(cache_only_embedding: bool = False) -> int:
    return RUNNER_INT8_WEIGHT_COUNT + int(cache_only_embedding)


def expected_runner_executor_hits(
    step_count: int, cache_only_embedding: bool = False
) -> int:
    baseline = max(0, step_count * RUNNER_EXECUTOR_COUNT - 1)
    return baseline + (step_count if cache_only_embedding else 0)


def expected_precision_policy(bytes_per_element: int) -> dict[str, str]:
    if bytes_per_element == 1:
        kv_cache_precision = "int8_per_token_per_kv_head"
    elif bytes_per_element == 2:
        kv_cache_precision = "f16"
    else:
        kv_cache_precision = "f32"
    return {
        "weight_execution_policy": "selective_int8_rowwise",
        "activation_execution_policy": "selective_int8",
        "attention_core_precision": "f32",
        "kv_cache_precision": kv_cache_precision,
        "precision_policy_summary": (
            "weights=selective_int8_rowwise;"
            "activations=selective_int8;"
            "attention_core=f32;"
            f"kv={kv_cache_precision}"
        ),
    }


def int8_layer_expectation(
    source: str,
    cache_used: bool,
    cache_path: str | None,
    *,
    attention_source: str | None = None,
    attention_cache_used: bool | None = None,
    attention_cache_path: str | None = None,
    attention_output_source: str | None = None,
    attention_output_cache_used: bool | None = None,
    attention_output_cache_path: str | None = None,
    attention_output_runtime_ready: bool = True,
    attention_output_execution_format: str | None = "ExecW8A8RowwiseSymmetric",
    int8_ffn_source: str | None = None,
    int8_ffn_cache_used: bool | None = None,
    int8_ffn_cache_path: str | None = None,
    output_weight_source: str | None = None,
    output_weight_cache_used: bool | None = None,
    output_weight_cache_path: str | None = None,
    output_weight_runtime_ready: bool = True,
    output_weight_execution_format: str | None = "ExecW8A8RowwiseSymmetric",
    cache_backed_tensor_names: list[str] | None = None,
    gguf_fallback_tensor_names: list[str] | None = None,
) -> dict:
    attention_source = source if attention_source is None else attention_source
    attention_cache_used = cache_used if attention_cache_used is None else attention_cache_used
    attention_cache_path = cache_path if attention_cache_path is None else attention_cache_path
    attention_output_source = (
        source if attention_output_source is None else attention_output_source
    )
    attention_output_cache_used = (
        cache_used if attention_output_cache_used is None else attention_output_cache_used
    )
    attention_output_cache_path = (
        cache_path if attention_output_cache_path is None else attention_output_cache_path
    )
    int8_ffn_source = source if int8_ffn_source is None else int8_ffn_source
    int8_ffn_cache_used = cache_used if int8_ffn_cache_used is None else int8_ffn_cache_used
    int8_ffn_cache_path = cache_path if int8_ffn_cache_path is None else int8_ffn_cache_path
    output_weight_source = source if output_weight_source is None else output_weight_source
    output_weight_cache_used = (
        cache_used if output_weight_cache_used is None else output_weight_cache_used
    )
    output_weight_cache_path = (
        cache_path if output_weight_cache_path is None else output_weight_cache_path
    )
    if cache_backed_tensor_names is None:
        cache_backed_tensor_names = (
            EXECUTION_WEIGHT_TENSOR_NAMES.copy() if cache_used else []
        )
    if gguf_fallback_tensor_names is None:
        gguf_fallback_tensor_names = (
            []
            if cache_used and len(cache_backed_tensor_names) == len(EXECUTION_WEIGHT_TENSOR_NAMES)
            else [
                name
                for name in EXECUTION_WEIGHT_TENSOR_NAMES
                if name not in set(cache_backed_tensor_names)
            ]
        )
    return {
        "attention_qkv_source": attention_source,
        "attention_qkv_int8_repack_cache_used": attention_cache_used,
        "attention_qkv_int8_repack_cache_path": attention_cache_path,
        "attention_qkv_execution_format": "ExecW8A8RowwiseSymmetric",
        "attention_output_source": attention_output_source,
        "attention_output_int8_repack_cache_used": attention_output_cache_used,
        "attention_output_int8_repack_cache_path": attention_output_cache_path,
        "attention_output_int8_runtime_ready": attention_output_runtime_ready,
        "attention_output_execution_format": attention_output_execution_format,
        "int8_ffn_source": int8_ffn_source,
        "int8_ffn_int8_repack_cache_used": int8_ffn_cache_used,
        "int8_ffn_int8_repack_cache_path": int8_ffn_cache_path,
        "int8_ffn_execution_format": "ExecW8A8RowwiseSymmetric",
        "output_weight_source": output_weight_source,
        "output_weight_int8_repack_cache_used": output_weight_cache_used,
        "output_weight_int8_repack_cache_path": output_weight_cache_path,
        "output_weight_int8_runtime_ready": output_weight_runtime_ready,
        "output_weight_execution_format": output_weight_execution_format,
        "execution_weight_tensor_names": EXECUTION_WEIGHT_TENSOR_NAMES.copy(),
        "execution_cache_backed_tensor_names": cache_backed_tensor_names,
        "execution_gguf_fallback_tensor_names": gguf_fallback_tensor_names,
    }


def assert_layer(layer: dict, token_index: int, expected_layer: dict) -> None:
    expect(numeric(layer, "layer_index") == 0, "unexpected layer index")
    expect(numeric(layer, "token_index") == token_index, "unexpected layer token index")
    expect(
        layer["attention_qkv_source"] == expected_layer["attention_qkv_source"],
        "unexpected attention QKV source",
    )
    expect(
        layer["attention_qkv_int8_repack_cache_used"]
        is expected_layer["attention_qkv_int8_repack_cache_used"],
        "unexpected attention QKV cache usage",
    )
    expect(
        layer["attention_qkv_int8_repack_cache_path"]
        == expected_layer["attention_qkv_int8_repack_cache_path"],
        "unexpected attention QKV cache path",
    )
    expect(
        layer["attention_qkv_int8_runtime_ready"] is True,
        "expected attention QKV runtime readiness",
    )
    expect(
        layer["attention_qkv_execution_format"]
        == expected_layer["attention_qkv_execution_format"],
        "unexpected attention QKV execution format",
    )
    expect(
        layer["attention_output_source"] == expected_layer["attention_output_source"],
        "unexpected attention output source",
    )
    expect(
        layer["attention_output_int8_repack_cache_used"]
        is expected_layer["attention_output_int8_repack_cache_used"],
        "unexpected attention output cache usage",
    )
    expect(
        layer["attention_output_int8_repack_cache_path"]
        == expected_layer["attention_output_int8_repack_cache_path"],
        "unexpected attention output cache path",
    )
    expect(
        layer["attention_output_int8_runtime_ready"]
        is expected_layer["attention_output_int8_runtime_ready"],
        "unexpected attention output runtime readiness",
    )
    expect(
        layer["attention_output_execution_format"]
        == expected_layer["attention_output_execution_format"],
        "unexpected attention output execution format",
    )
    expect(numeric(layer, "q_projection_execution_count") == 1, "unexpected Q projection count")
    expect(numeric(layer, "k_projection_execution_count") == 1, "unexpected K projection count")
    expect(numeric(layer, "v_projection_execution_count") == 1, "unexpected V projection count")
    expect(
        layer["int8_ffn_source"] == expected_layer["int8_ffn_source"],
        "unexpected INT8 FFN source",
    )
    expect(
        layer["int8_ffn_int8_repack_cache_used"]
        is expected_layer["int8_ffn_int8_repack_cache_used"],
        "unexpected INT8 FFN cache usage",
    )
    expect(
        layer["int8_ffn_int8_repack_cache_path"]
        == expected_layer["int8_ffn_int8_repack_cache_path"],
        "unexpected INT8 FFN cache path",
    )
    expect(
        layer["int8_ffn_execution_format"] == expected_layer["int8_ffn_execution_format"],
        "unexpected INT8 FFN execution format",
    )
    expect(
        layer["execution_weight_tensor_names"]
        == expected_layer["execution_weight_tensor_names"],
        "unexpected execution weight tensor names",
    )
    expect(
        layer["execution_cache_backed_tensor_names"]
        == expected_layer["execution_cache_backed_tensor_names"],
        "unexpected execution cache-backed tensor names",
    )
    expect(
        layer["execution_gguf_fallback_tensor_names"]
        == expected_layer["execution_gguf_fallback_tensor_names"],
        "unexpected execution GGUF fallback tensor names",
    )


def assert_execution_coverage(payload: dict, expected_layer: dict) -> None:
    expected_all = expected_layer["execution_weight_tensor_names"]
    expected_cache_backed = expected_layer["execution_cache_backed_tensor_names"]
    expected_gguf_fallback = expected_layer["execution_gguf_fallback_tensor_names"]
    expect(
        payload["execution_weight_tensor_names"] == expected_all,
        "unexpected top-level execution weight tensor names",
    )
    expect(
        payload["execution_cache_backed_tensor_names"] == expected_cache_backed,
        "unexpected top-level cache-backed tensor names",
    )
    expect(
        payload["execution_gguf_fallback_tensor_names"] == expected_gguf_fallback,
        "unexpected top-level GGUF fallback tensor names",
    )
    expect(
        payload["execution_weights_fully_cache_backed"]
        is (len(expected_gguf_fallback) == 0),
        "unexpected top-level fully-cache-backed flag",
    )
    expect(
        numeric(payload, "execution_weight_tensor_count") == len(expected_all),
        "unexpected execution weight tensor count",
    )
    expect(
        numeric(payload, "execution_cache_backed_tensor_count")
        == len(expected_cache_backed),
        "unexpected execution cache-backed tensor count",
    )
    expect(
        numeric(payload, "execution_gguf_fallback_tensor_count")
        == len(expected_gguf_fallback),
        "unexpected execution GGUF fallback tensor count",
    )
    expected_ratio = (
        1.0 if not expected_all else len(expected_cache_backed) / len(expected_all)
    )
    expect(
        abs(float(payload["execution_cache_coverage_ratio"]) - expected_ratio) < 1e-6,
        "unexpected execution cache coverage ratio",
    )


def assert_step(
    step: dict,
    token_index: int,
    expected_input_token_id: int,
    expected_stop_triggered: bool,
    expected_layer: dict,
) -> int:
    expect(numeric(step, "token_index") == token_index, "unexpected token index")
    expect(numeric(step, "input_token_id") == expected_input_token_id, "unexpected input token id")
    next_token_id = numeric(step, "next_token_id")
    expect(numeric(step, "top_logit_index") == next_token_id, "unexpected top logit index")
    expect(numeric(step, "visible_context_length") == token_index + 1, "unexpected visible context")
    expect(step["standard_block_ready"] is True, "expected standard block readiness")
    expect(step["runtime_logits_ready"] is True, "expected runtime logits readiness")
    expect(
        step["output_weight_source"] == expected_layer["output_weight_source"],
        "unexpected output weight source",
    )
    expect(
        step["output_weight_int8_runtime_ready"]
        is expected_layer["output_weight_int8_runtime_ready"],
        "expected output weight INT8 runtime readiness",
    )
    expect(
        step["output_weight_int8_repack_cache_used"]
        is expected_layer["output_weight_int8_repack_cache_used"],
        "unexpected output weight cache usage",
    )
    expect(
        step["output_weight_int8_repack_cache_path"]
        == expected_layer["output_weight_int8_repack_cache_path"],
        "unexpected output weight cache path",
    )
    expect(
        step["output_weight_execution_format"]
        == expected_layer["output_weight_execution_format"],
        "unexpected output weight execution format",
    )
    expect(step["stop_triggered"] is expected_stop_triggered, "unexpected stop trigger state")
    layers = step.get("layers")
    expect(isinstance(layers, list) and len(layers) == 1, "expected one layer summary")
    assert_layer(layers[0], token_index, expected_layer)
    return next_token_id


def assert_sampling_payload(
    payload: dict,
    model: Path,
    expected_seed: int,
    bytes_per_element: int,
    expected_layer: dict,
    expected_source: str = "cuda_session",
    expected_operation: str = "session_greedy_decode",
    require_no_execution_gguf_read: bool = False,
    expected_runner_executor_hit_count: int | None = None,
) -> None:
    precision_policy = expected_precision_policy(bytes_per_element)
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == expected_source, "unexpected source")
    expect(payload["operation"] == expected_operation, "unexpected operation")
    expect(
        payload["require_no_execution_gguf_read"] is require_no_execution_gguf_read,
        "unexpected no-GGUF-read requirement echo",
    )
    expect(payload["session_prepared"] is True, "expected prepared session")
    expect(payload["decode_ready"] is True, "expected decode readiness")
    expect(payload["inference_ready"] is True, "expected inference readiness")
    expect(payload["session_layer_runner_ready"] is True, "expected session layer runner")
    expect(
        payload["cache_only_int8_embedding"] is require_no_execution_gguf_read,
        "unexpected cache-only embedding state",
    )
    expect(
        numeric(payload, "cache_only_raw_tensor_skip_count")
        == int(require_no_execution_gguf_read),
        "unexpected cache-only raw tensor skip count",
    )
    expect(
        numeric(payload, "runner_cached_executor_count")
        == expected_runner_executor_count(require_no_execution_gguf_read),
        "unexpected cached executor count",
    )
    expect(
        numeric(payload, "runner_executor_create_count")
        == expected_runner_executor_count(require_no_execution_gguf_read),
        "unexpected executor create count",
    )
    expect(
        numeric(payload, "runner_executor_hit_count")
        == (
            expected_runner_executor_hits(2, require_no_execution_gguf_read)
            if expected_runner_executor_hit_count is None
            else expected_runner_executor_hit_count
            + (2 if require_no_execution_gguf_read else 0)
        ),
        "unexpected executor hit count",
    )
    expect(
        numeric(payload, "runner_cached_int8_weight_count")
        == expected_runner_int8_weight_count(require_no_execution_gguf_read),
        "unexpected cached INT8 weight count",
    )
    expect(
        numeric(payload, "runner_int8_weight_create_count")
        == expected_runner_int8_weight_count(require_no_execution_gguf_read),
        "unexpected INT8 weight create count",
    )
    expect(
        numeric(payload, "runner_int8_weight_hit_count") == 0,
        "unexpected INT8 weight hit count",
    )
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(payload["token_ids"] == [0, 9, 1], "unexpected token ids")
    expect(payload["stop_token_ids"] == [], "sampling smoke should disable stop token ids")
    expect(payload["stop_token_sequences"] == [], "sampling smoke should disable stop sequences")
    expect(numeric(payload, "prompt_token_index") == 1, "unexpected prompt token index")
    expect(numeric(payload, "initial_token_id") == 9, "unexpected initial token id")
    expect(numeric(payload, "max_new_tokens") == 2, "unexpected max new tokens")
    expect(payload["sampling_enabled"] is True, "sampling smoke should enable sampling")
    expect(payload["temperature"] == 0, "sampling smoke should preserve temperature=0")
    expect(payload["top_p"] == 0.7, "sampling smoke should preserve top_p")
    expect(payload["seed_present"] is True, "sampling smoke should preserve seed presence")
    expect(payload["seed"] == expected_seed, "sampling smoke should preserve seed")
    expect(numeric(payload, "generated_token_count") == 2, "unexpected generated token count")
    expect(numeric(payload, "step_count") == 2, "unexpected step count")
    expect(payload["stop_reason"] == "max_new_tokens", "unexpected stop reason")
    expect(payload["stopped_early"] is False, "sampling smoke should not stop early")
    expect(payload["stop_token_id"] is None, "sampling smoke should not report stop token")
    expect(payload["stop_token_sequence"] == [], "sampling smoke should not report stop sequence")
    expect(payload["stop_step_index"] is None, "sampling smoke should not report stop step index")
    expect(numeric(payload, "bytes_per_element") == bytes_per_element, "unexpected bytes per element")
    expect(
        numeric(payload, "kv_bytes_total") == (128 if bytes_per_element == 1 else 64 * bytes_per_element),
        "unexpected KV bytes",
    )
    expect(
        payload["weight_execution_policy"] == precision_policy["weight_execution_policy"],
        "unexpected weight execution policy",
    )
    expect(
        payload["activation_execution_policy"] == precision_policy["activation_execution_policy"],
        "unexpected activation execution policy",
    )
    expect(
        payload["attention_core_precision"] == precision_policy["attention_core_precision"],
        "unexpected attention-core precision",
    )
    expect(
        payload["kv_cache_precision"] == precision_policy["kv_cache_precision"],
        "unexpected KV-cache precision",
    )
    expect(
        payload["precision_policy_summary"] == precision_policy["precision_policy_summary"],
        "unexpected precision policy summary",
    )
    generated_token_ids = payload.get("generated_token_ids")
    expect(isinstance(generated_token_ids, list), "expected generated token ids")
    expect(len(generated_token_ids) == 2, "unexpected generated token id count")
    expect(payload["generated_text_ready"] is True, "expected generated text readiness")
    expect(payload["generated_text_decoding_kind"] == "preliminary_token_text", "bad text decode")
    expect(payload["generated_text_preliminary"] is True, "expected preliminary text decode")
    expect(isinstance(payload["generated_text"], str), "expected generated text string")
    expect(payload["generated_text_error"] is None, "unexpected generated text error")
    expect(payload["steps"] and len(payload["steps"]) == 2, "unexpected steps")

    saw_non_greedy_choice = False
    step_token_ids: list[int] = []
    for step_index, step in enumerate(payload["steps"]):
        expect(numeric(step, "step_index") == step_index, "unexpected step index")
        expect(numeric(step, "token_index") == step_index + 1, "unexpected token index")
        expect(step["standard_block_ready"] is True, "expected standard block readiness")
        expect(step["runtime_logits_ready"] is True, "expected runtime logits readiness")
        expect(step["sampled"] is True, "sampling smoke should mark each step as sampled")
        expect(
            numeric(step, "sampled_token_index") == numeric(step, "next_token_id"),
            "sampled token index should match next token id",
        )
        expect(
            numeric(step, "visible_context_length") == step_index + 2,
            "unexpected visible context length",
        )
        expect(
            step["output_weight_source"] == expected_layer["output_weight_source"],
            "unexpected sampling output weight source",
        )
        expect(
            step["output_weight_int8_runtime_ready"]
            is expected_layer["output_weight_int8_runtime_ready"],
            "expected sampling output weight INT8 runtime readiness",
        )
        expect(
            step["output_weight_int8_repack_cache_used"]
            is expected_layer["output_weight_int8_repack_cache_used"],
            "unexpected sampling output weight cache usage",
        )
        expect(
            step["output_weight_int8_repack_cache_path"]
            == expected_layer["output_weight_int8_repack_cache_path"],
            "unexpected sampling output weight cache path",
        )
        expect(
            step["output_weight_execution_format"]
            == expected_layer["output_weight_execution_format"],
            "unexpected sampling output weight execution format",
        )
        expect(step["stop_triggered"] is False, "sampling smoke should not trigger stop")
        layers = step.get("layers")
        expect(isinstance(layers, list) and len(layers) == 1, "unexpected sampling layer summary")
        assert_layer(layers[0], step_index + 1, expected_layer)
        if numeric(step, "next_token_id") != numeric(step, "top_logit_index"):
            saw_non_greedy_choice = True
        step_token_ids.append(numeric(step, "next_token_id"))

    expect(
        generated_token_ids == step_token_ids,
        "generated token ids should match sampled step token ids",
    )
    expect(
        saw_non_greedy_choice,
        "sampling smoke should take at least one non-greedy choice for this seeded fixture",
    )


def assert_payload(
    payload: dict,
    model: Path,
    expected: dict,
    bytes_per_element: int,
    expected_layer: dict,
    expected_source: str = "cuda_session",
    expected_operation: str = "session_greedy_decode",
    require_no_execution_gguf_read: bool = False,
    expected_runner_executor_hit_count: int | None = None,
) -> None:
    precision_policy = expected_precision_policy(bytes_per_element)
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == expected_source, "unexpected source")
    expect(payload["operation"] == expected_operation, "unexpected operation")
    expect(
        payload["require_no_execution_gguf_read"] is require_no_execution_gguf_read,
        "unexpected no-GGUF-read requirement echo",
    )
    expect(payload["session_prepared"] is True, "expected prepared session")
    expect(payload["decode_ready"] is True, "expected decode readiness")
    expect(payload["inference_ready"] is True, "expected inference readiness")
    expect(payload["session_layer_runner_ready"] is True, "expected session layer runner")
    expect(
        payload["cache_only_int8_embedding"] is require_no_execution_gguf_read,
        "unexpected cache-only embedding state",
    )
    expect(
        numeric(payload, "cache_only_raw_tensor_skip_count")
        == int(require_no_execution_gguf_read),
        "unexpected cache-only raw tensor skip count",
    )
    expect(
        numeric(payload, "runner_cached_executor_count")
        == expected_runner_executor_count(require_no_execution_gguf_read),
        "unexpected cached executor count",
    )
    expect(
        numeric(payload, "runner_executor_create_count")
        == expected_runner_executor_count(require_no_execution_gguf_read),
        "unexpected executor create count",
    )
    expect(
        numeric(payload, "runner_executor_hit_count")
        == (
            expected_runner_executor_hits(
                expected["step_count"], require_no_execution_gguf_read
            )
            if expected_runner_executor_hit_count is None
            else expected_runner_executor_hit_count
            + (expected["step_count"] if require_no_execution_gguf_read else 0)
        ),
        "unexpected executor hit count",
    )
    expect(
        numeric(payload, "runner_cached_int8_weight_count")
        == expected_runner_int8_weight_count(require_no_execution_gguf_read),
        "unexpected cached INT8 weight count",
    )
    expect(
        numeric(payload, "runner_int8_weight_create_count")
        == expected_runner_int8_weight_count(require_no_execution_gguf_read),
        "unexpected INT8 weight create count",
    )
    expect(
        numeric(payload, "runner_int8_weight_hit_count") == 0,
        "unexpected INT8 weight hit count",
    )
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(payload["token_ids"] == [0, 9, 1], "unexpected token ids")
    expect(payload["stop_token_ids"] == expected["stop_token_ids"], "unexpected stop token ids")
    expect(
        payload["stop_token_sequences"] == expected["stop_token_sequences"],
        "unexpected stop token sequences",
    )
    expect(numeric(payload, "prompt_token_index") == 1, "unexpected prompt token index")
    expect(numeric(payload, "initial_token_id") == 9, "unexpected initial token id")
    expect(numeric(payload, "max_new_tokens") == 2, "unexpected max new tokens")
    expect(numeric(payload, "generated_token_count") == expected["generated_token_count"], "unexpected generated token count")
    expect(numeric(payload, "step_count") == expected["step_count"], "unexpected step count")
    expect(numeric(payload, "layers_per_step") == 1, "unexpected layers per step")
    expect(numeric(payload, "layer_start") == 0, "unexpected layer start")
    expect(numeric(payload, "layer_count") == 1, "unexpected layer count")
    expect(numeric(payload, "layer_end_exclusive") == 1, "unexpected layer end")
    expect(numeric(payload, "context_length") == 4, "unexpected context length")
    expect(numeric(payload, "kv_layer_count") == 1, "unexpected kv layer count")
    expect(numeric(payload, "bytes_per_element") == bytes_per_element, "unexpected bytes per element")
    expect(
        numeric(payload, "kv_bytes_total") == (128 if bytes_per_element == 1 else 64 * bytes_per_element),
        "unexpected KV bytes",
    )
    expect(
        payload["weight_execution_policy"] == precision_policy["weight_execution_policy"],
        "unexpected weight execution policy",
    )
    expect(
        payload["activation_execution_policy"] == precision_policy["activation_execution_policy"],
        "unexpected activation execution policy",
    )
    expect(
        payload["attention_core_precision"] == precision_policy["attention_core_precision"],
        "unexpected attention-core precision",
    )
    expect(
        payload["kv_cache_precision"] == precision_policy["kv_cache_precision"],
        "unexpected KV-cache precision",
    )
    expect(
        payload["precision_policy_summary"] == precision_policy["precision_policy_summary"],
        "unexpected precision policy summary",
    )
    expect(numeric(payload, "hidden_size") == 64, "unexpected hidden size")
    expect(numeric(payload, "vocab_size") == 16, "unexpected vocab size")
    expect(numeric(payload, "logits_rows") == 16, "unexpected logits rows")
    expect(numeric(payload, "logits_output_count") == 16, "unexpected logits output count")
    expect(payload["stop_reason"] == expected["stop_reason"], "unexpected stop reason")
    expect(payload["stopped_early"] is expected["stopped_early"], "unexpected stopped early state")
    expect(payload["stop_token_id"] == expected["stop_token_id"], "unexpected stop token id")
    expect(
        payload["stop_token_sequence"] == expected["stop_token_sequence"],
        "unexpected stop token sequence",
    )
    expect(payload["stop_step_index"] == expected["stop_step_index"], "unexpected stop step index")
    expect(payload["steps"] and len(payload["steps"]) == expected["step_count"], "unexpected steps")
    assert_execution_coverage(payload, expected_layer)

    expected_int8_kv = bytes_per_element == 1
    expect(
        payload["int8_attention_context_fusion_requested"] is True,
        "expected default INT8 attention context fusion request",
    )
    for decode_step in payload["steps"]:
        layers = decode_step.get("layers")
        expect(isinstance(layers, list) and len(layers) == 1, "expected one standard layer")
        layer = layers[0]
        expect(layer["kv_cache_int8"] is expected_int8_kv, "unexpected INT8 KV cache path")
        expect(layer["attention_score_int8"] is expected_int8_kv, "unexpected INT8 score path")
        expect(
            layer["attention_value_cache_int8"] is expected_int8_kv,
            "unexpected INT8 value-cache path",
        )
        expect(
            layer["attention_softmax_values_int8_fused"] is expected_int8_kv,
            "unexpected fused INT8 attention context path",
        )

    step0 = payload["steps"][0]
    next0 = assert_step(step0, 1, 9, expected["stop_triggered"][0], expected_layer)
    if expected["step_count"] == 2:
        step1 = payload["steps"][1]
        next1 = assert_step(step1, 2, next0, expected["stop_triggered"][1], expected_layer)
        expected_generated_token_ids = [next0, next1]
    else:
        expected_generated_token_ids = [next0]

    generated_token_ids = payload.get("generated_token_ids")
    expect(isinstance(generated_token_ids, list), "expected generated token ids")
    expect(len(generated_token_ids) == expected["generated_token_count"], "unexpected generated token id count")
    expect(generated_token_ids == expected_generated_token_ids, "unexpected generated token ids")
    expect(
        numeric(payload, "generated_token_count") == len(generated_token_ids),
        "generated token count mismatch",
    )
    generated_token_pieces = payload.get("generated_token_pieces")
    expect(isinstance(generated_token_pieces, list), "expected generated token pieces")
    expect(
        len(generated_token_pieces) == len(generated_token_ids),
        "generated token piece count mismatch",
    )
    expect(payload["generated_text_ready"] is True, "expected generated text readiness")
    expect(payload["generated_text_decoding_kind"] == "preliminary_token_text", "bad text decode")
    expect(payload["generated_text_preliminary"] is True, "expected preliminary text decode")
    expect(isinstance(payload["generated_text"], str), "expected generated text string")
    expect(payload["generated_text_error"] is None, "unexpected generated text error")
    assert_execution_coverage(payload, expected_layer)
    if generated_token_ids == [0, 0]:
        expect(generated_token_pieces == ["<s>", "<s>"], "unexpected generated token pieces")
        expect(payload["generated_text"] == "", "special tokens should be skipped from text")
        expected_skipped_special_count = 0 if expected["stop_token_sequence"] == [0, 0] else 2
        expect(
            numeric(payload, "generated_text_skipped_special_token_count")
            == expected_skipped_special_count,
            "unexpected skipped generated special count",
        )
    if generated_token_ids == [0] and 0 in expected["stop_token_ids"]:
        expect(generated_token_pieces == ["<s>"], "unexpected stopped token piece")
        expect(payload["generated_text"] == "", "stop token should be skipped from text")
        expected_skipped_special_count = 0 if expected["stop_token_sequence"] == [0] else 1
        expect(
            numeric(payload, "generated_text_skipped_special_token_count")
            == expected_skipped_special_count,
            "unexpected stopped special count",
        )


def run_smoke(
    binary: str,
    model: Path,
    extra_args: list[str],
    command_name: str = "cuda-session-greedy-decode",
    expected_source: str = "cuda_session",
    expected_operation: str = "session_greedy_decode",
    expected_runner_executor_hit_count: int | None = None,
) -> int:
    clean_extra_args = without_option(extra_args, "--bytes-per-element")
    default_cache_path = model.with_suffix(".nxi8")
    explicit_cache_path = model.parent / f"{model.stem}.greedy_decode_cache.nxi8"
    partial_cache_path = model.parent / f"{model.stem}.greedy_decode_partial_cache.nxi8"
    auto_cache_paths: list[Path] = []

    default_cache_path.unlink(missing_ok=True)
    explicit_cache_path.unlink(missing_ok=True)
    partial_cache_path.unlink(missing_ok=True)
    write_session_token_standard_block_logits_fixture(model)
    build_explicit_cache(
        binary,
        model,
        explicit_cache_path,
        ["--cuda-session-tensors", "--layer-start", "0", "--layer-count", "1"],
    )

    base_common = [
        binary,
        command_name,
        str(model),
        *clean_extra_args,
        "--prompt",
        "hello",
        "--context-length",
        "4",
        "--gpu-budget-bytes",
        "65536",
        "--staging-bytes",
        "512",
        "--tensor-limit",
        "11",
        "--pinned",
        "--add-bos",
        "--add-eos",
        "--layer-start",
        "0",
        "--layer-count",
        "1",
        "--prompt-token-index",
        "1",
        "--max-new-tokens",
        "2",
    ]

    try:
        require_no_execution_base = [*base_common, "--bytes-per-element", "4"]
        missing_required = run_failure(
            [*require_no_execution_base, "--require-no-execution-gguf-read"]
        )
        expect(
            missing_required.returncode != 0,
            "missing auto cache should fail under no-GGUF-read requirement",
        )
        expect(
            "int8-repack-cache was required" in missing_required.stderr
            or "requires cache-backed INT8 execution weights" in missing_required.stderr,
            missing_required.stderr,
        )

        partial_build = build_explicit_cache(
            binary,
            model,
            partial_cache_path,
            [
                "--tensor-name",
                "blk.0.attn_q.weight",
            ],
        )
        partial_written_tensor_count = numeric(partial_build, "written_tensor_count")
        expect(partial_written_tensor_count == 1, "expected a one-tensor partial CUDA session cache")

        partial_required = run_failure(
            [
                *require_no_execution_base,
                "--int8-repack-cache",
                str(partial_cache_path),
                "--require-no-execution-gguf-read",
            ]
        )
        expect(
            partial_required.returncode != 0,
            "partial cache should fail under no-GGUF-read requirement",
        )
        expect(
            "int8-repack-cache is missing required tensor" in partial_required.stderr
            or "requires cache-backed INT8 execution weights" in partial_required.stderr,
            partial_required.stderr,
        )

        default_layer = int8_layer_expectation("gguf_repacked_cuda", False, None)
        cached_layer = int8_layer_expectation(
            "nxi8_cache_cuda", True, str(explicit_cache_path)
        )
        for bytes_per_element in (4, 2, 1):
            default_cache_path.unlink(missing_ok=True)
            base = [*base_common, "--bytes-per-element", str(bytes_per_element)]
            auto_cache_path = (
                model.parent / f"{model.stem}.greedy_decode_auto_cache_bpe{bytes_per_element}.nxi8"
            )
            auto_cache_path.unlink(missing_ok=True)
            auto_cache_paths.append(auto_cache_path)

            payload = run_json(base)
            assert_payload(
                payload,
                model,
                {
                    "stop_token_ids": [1],
                    "stop_token_sequences": [],
                    "generated_token_count": 2,
                    "step_count": 2,
                    "stop_reason": "max_new_tokens",
                    "stopped_early": False,
                    "stop_token_id": None,
                    "stop_token_sequence": [],
                    "stop_step_index": None,
                    "stop_triggered": [False, False],
                },
                bytes_per_element,
                default_layer,
                expected_source=expected_source,
                expected_operation=expected_operation,
                expected_runner_executor_hit_count=expected_runner_executor_hit_count,
            )
            if bytes_per_element == 1:
                fusion_disabled = run_json([*base, "--no-int8-attention-context-fusion"])
                expect(
                    fusion_disabled["int8_attention_context_fusion_requested"] is False,
                    "expected disabled INT8 attention context fusion request",
                )
                expect(
                    fusion_disabled["generated_token_ids"] == payload["generated_token_ids"],
                    "INT8 attention context fusion control changed generated tokens",
                )
                for decode_step in fusion_disabled["steps"]:
                    layers = decode_step.get("layers")
                    expect(
                        isinstance(layers, list) and len(layers) == 1,
                        "expected one control layer",
                    )
                    expect(
                        layers[0]["attention_softmax_values_int8_fused"] is False,
                        "disabled INT8 attention context fusion must use the fallback",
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

            required_auto_payload = run_json(
                [
                    *base,
                    "--int8-repack-cache-create-if-missing",
                    "--require-no-execution-gguf-read",
                ]
            )
            required_auto_layer = int8_layer_expectation(
                "nxi8_cache_cuda", True, str(default_cache_path)
            )
            assert_payload(
                required_auto_payload,
                model,
                {
                    "stop_token_ids": [1],
                    "stop_token_sequences": [],
                    "generated_token_count": 2,
                    "step_count": 2,
                    "stop_reason": "max_new_tokens",
                    "stopped_early": False,
                    "stop_token_id": None,
                    "stop_token_sequence": [],
                    "stop_step_index": None,
                    "stop_triggered": [False, False],
                },
                bytes_per_element,
                required_auto_layer,
                expected_source=expected_source,
                expected_operation=expected_operation,
                require_no_execution_gguf_read=True,
                expected_runner_executor_hit_count=expected_runner_executor_hit_count,
            )
            assert_persisted_cache_metadata(
                required_auto_payload,
                expected_fields={
                    "persisted_int8_repack_cache_explicit_request": False,
                    "persisted_int8_repack_cache_create_if_missing": True,
                    "persisted_int8_repack_cache_implicit_auto_path": True,
                    "persisted_int8_repack_cache_created": True,
                    "persisted_int8_repack_cache_created_tensor_count": CUDA_SESSION_CACHE_TENSOR_COUNT,
                    "persisted_int8_repack_cache_expanded": False,
                    "persisted_int8_repack_cache_expanded_tensor_count": 0,
                    "persisted_int8_repack_cache_expanded_output_bytes": 0,
                    "persisted_int8_repack_cache_replaced_incompatible": False,
                    "persisted_int8_repack_cache_target_cpu_int8_preview_tensors_selected": False,
                    "persisted_int8_repack_cache_target_cuda_session_tensors_selected": True,
                    "persisted_int8_repack_cache_target_selection_layer_start": 0,
                    "persisted_int8_repack_cache_target_selection_layer_count": 1,
                    "persisted_int8_repack_cache_target_selection_layer_end_exclusive": 1,
                    "persisted_int8_repack_cache_loaded": True,
                    "persisted_int8_repack_cache_path": str(default_cache_path),
                    "persisted_int8_repack_cache_tensor_count": CUDA_SESSION_CACHE_TENSOR_COUNT,
                    "persisted_int8_repack_cache_version": 3,
                    "persisted_int8_repack_cache_selection_kind": "cuda_session_layer_range",
                    "persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected": False,
                    "persisted_int8_repack_cache_selection_cuda_session_tensors_selected": True,
                    "persisted_int8_repack_cache_selection_layer_start": 0,
                    "persisted_int8_repack_cache_selection_layer_count": 1,
                    "persisted_int8_repack_cache_selection_layer_end_exclusive": 1,
                    "persisted_int8_repack_cache_incompatible_reason": None,
                },
                positive_numeric_fields=["persisted_int8_repack_cache_created_bytes"],
            )
            expect(default_cache_path.exists(), "auto-created default cache must exist")
            default_cache_path.unlink(missing_ok=True)

            cached_payload = run_json([*base, "--int8-repack-cache", str(explicit_cache_path)])
            assert_payload(
                cached_payload,
                model,
                {
                    "stop_token_ids": [1],
                    "stop_token_sequences": [],
                    "generated_token_count": 2,
                    "step_count": 2,
                    "stop_reason": "max_new_tokens",
                    "stopped_early": False,
                    "stop_token_id": None,
                    "stop_token_sequence": [],
                    "stop_step_index": None,
                    "stop_triggered": [False, False],
                },
                bytes_per_element,
                cached_layer,
                expected_source=expected_source,
                expected_operation=expected_operation,
                expected_runner_executor_hit_count=expected_runner_executor_hit_count,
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
                    "persisted_int8_repack_cache_path": str(explicit_cache_path),
                    "persisted_int8_repack_cache_tensor_count": CUDA_SESSION_CACHE_TENSOR_COUNT,
                    "persisted_int8_repack_cache_version": 3,
                    "persisted_int8_repack_cache_selection_kind": "cuda_session_layer_range",
                    "persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected": False,
                    "persisted_int8_repack_cache_selection_cuda_session_tensors_selected": True,
                    "persisted_int8_repack_cache_selection_layer_start": 0,
                    "persisted_int8_repack_cache_selection_layer_count": 1,
                    "persisted_int8_repack_cache_selection_layer_end_exclusive": 1,
                    "persisted_int8_repack_cache_incompatible_reason": None,
                },
            )

            auto_cached_payload = run_json(
                [
                    *base,
                    "--int8-repack-cache",
                    str(auto_cache_path),
                    "--int8-repack-cache-create-if-missing",
                ]
            )
            auto_cached_layer = int8_layer_expectation(
                "nxi8_cache_cuda", True, str(auto_cache_path)
            )
            assert_payload(
                auto_cached_payload,
                model,
                {
                    "stop_token_ids": [1],
                    "stop_token_sequences": [],
                    "generated_token_count": 2,
                    "step_count": 2,
                    "stop_reason": "max_new_tokens",
                    "stopped_early": False,
                    "stop_token_id": None,
                    "stop_token_sequence": [],
                    "stop_step_index": None,
                    "stop_triggered": [False, False],
                },
                bytes_per_element,
                auto_cached_layer,
                expected_source=expected_source,
                expected_operation=expected_operation,
                expected_runner_executor_hit_count=expected_runner_executor_hit_count,
            )
            assert_persisted_cache_metadata(
                auto_cached_payload,
                expected_fields={
                    "persisted_int8_repack_cache_explicit_request": True,
                    "persisted_int8_repack_cache_create_if_missing": True,
                    "persisted_int8_repack_cache_implicit_auto_path": False,
                    "persisted_int8_repack_cache_created": True,
                    "persisted_int8_repack_cache_created_tensor_count": CUDA_SESSION_CACHE_TENSOR_COUNT,
                    "persisted_int8_repack_cache_expanded": False,
                    "persisted_int8_repack_cache_expanded_tensor_count": 0,
                    "persisted_int8_repack_cache_expanded_output_bytes": 0,
                    "persisted_int8_repack_cache_replaced_incompatible": False,
                    "persisted_int8_repack_cache_target_cpu_int8_preview_tensors_selected": False,
                    "persisted_int8_repack_cache_target_cuda_session_tensors_selected": True,
                    "persisted_int8_repack_cache_target_selection_layer_start": 0,
                    "persisted_int8_repack_cache_target_selection_layer_count": 1,
                    "persisted_int8_repack_cache_target_selection_layer_end_exclusive": 1,
                    "persisted_int8_repack_cache_loaded": True,
                    "persisted_int8_repack_cache_path": str(auto_cache_path),
                    "persisted_int8_repack_cache_tensor_count": CUDA_SESSION_CACHE_TENSOR_COUNT,
                    "persisted_int8_repack_cache_version": 3,
                    "persisted_int8_repack_cache_selection_kind": "cuda_session_layer_range",
                    "persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected": False,
                    "persisted_int8_repack_cache_selection_cuda_session_tensors_selected": True,
                    "persisted_int8_repack_cache_selection_layer_start": 0,
                    "persisted_int8_repack_cache_selection_layer_count": 1,
                    "persisted_int8_repack_cache_selection_layer_end_exclusive": 1,
                    "persisted_int8_repack_cache_incompatible_reason": None,
                },
                positive_numeric_fields=["persisted_int8_repack_cache_created_bytes"],
            )
            expect(auto_cache_path.exists(), "auto-created cache must exist")

            stop_token_payload = run_json([*base, "--stop-token-id", "0"])
            assert_payload(
                stop_token_payload,
                model,
                {
                    "stop_token_ids": [0, 1],
                    "stop_token_sequences": [],
                    "generated_token_count": 1,
                    "step_count": 1,
                    "stop_reason": "stop_token",
                    "stopped_early": True,
                    "stop_token_id": 0,
                    "stop_token_sequence": [0],
                    "stop_step_index": 0,
                    "stop_triggered": [True],
                },
                bytes_per_element,
                default_layer,
                expected_source=expected_source,
                expected_operation=expected_operation,
                expected_runner_executor_hit_count=(
                    None
                    if expected_runner_executor_hit_count is None
                    else expected_runner_executor_hit_count - 1
                ),
            )

            stop_sequence_payload = run_json(
                [*base, "--stop-token-sequence", "0,0", "--no-eos-stop"]
            )
            assert_payload(
                stop_sequence_payload,
                model,
                {
                    "stop_token_ids": [],
                    "stop_token_sequences": [[0, 0]],
                    "generated_token_count": 2,
                    "step_count": 2,
                    "stop_reason": "stop_token",
                    "stopped_early": False,
                    "stop_token_id": 0,
                    "stop_token_sequence": [0, 0],
                    "stop_step_index": 1,
                    "stop_triggered": [False, True],
                },
                bytes_per_element,
                default_layer,
                expected_source=expected_source,
                expected_operation=expected_operation,
                expected_runner_executor_hit_count=expected_runner_executor_hit_count,
            )

            sampling_command = [
                *base,
                "--no-eos-stop",
                "--top-p",
                "0.7",
                "--seed",
                "8",
            ]
            sampling_payload = run_json(sampling_command)
            sampling_repeat_payload = run_json(sampling_command)
            assert_sampling_payload(
                sampling_payload,
                model,
                expected_seed=8,
                bytes_per_element=bytes_per_element,
                expected_layer=default_layer,
                expected_source=expected_source,
                expected_operation=expected_operation,
                expected_runner_executor_hit_count=expected_runner_executor_hit_count,
            )
            assert_sampling_payload(
                sampling_repeat_payload,
                model,
                expected_seed=8,
                bytes_per_element=bytes_per_element,
                expected_layer=default_layer,
                expected_source=expected_source,
                expected_operation=expected_operation,
                expected_runner_executor_hit_count=expected_runner_executor_hit_count,
            )
            expect(
                sampling_payload["generated_token_ids"]
                == sampling_repeat_payload["generated_token_ids"],
                "same-seed sampling should be reproducible",
            )
            expect(
                sampling_payload["generated_text"] == sampling_repeat_payload["generated_text"],
                "same-seed sampling text should be reproducible",
            )
            expect(
                stable_step_trace(sampling_payload)
                == stable_step_trace(sampling_repeat_payload),
                "same-seed sampling step trace should be reproducible",
            )

        no_max_new_tokens = without_option(base_common, "--max-new-tokens")
        zero_tokens = run_failure(
            [*no_max_new_tokens, "--bytes-per-element", "4", "--max-new-tokens", "0"]
        )
        expect(zero_tokens.returncode != 0, "max-new-tokens=0 should fail")
        expect(
            "max-new-tokens" in zero_tokens.stderr.lower()
            or "max_new_tokens" in zero_tokens.stderr.lower()
            or "positive" in zero_tokens.stderr.lower(),
            zero_tokens.stderr,
        )

        over_context = run_failure(
            [*no_max_new_tokens, "--bytes-per-element", "4", "--max-new-tokens", "4"]
        )
        expect(over_context.returncode != 0, "context overflow should fail")
        expect(
            "context" in over_context.stderr.lower()
            or "out of range" in over_context.stderr.lower(),
            over_context.stderr,
        )
    finally:
        explicit_cache_path.unlink(missing_ok=True)
        default_cache_path.unlink(missing_ok=True)
        partial_cache_path.unlink(missing_ok=True)
        for auto_cache_path in auto_cache_paths:
            auto_cache_path.unlink(missing_ok=True)
    return 0


def main():
    if len(sys.argv) < 3:
        print("usage: session_greedy_decode_smoke.py <cubulate> <model.gguf> [cuda args...]", file=sys.stderr)
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    return run_smoke(binary, model, extra_args, expected_runner_executor_hit_count=7)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"session greedy decode smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
