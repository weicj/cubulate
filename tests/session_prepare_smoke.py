#!/usr/bin/env python3
import json
import subprocess
import sys
from pathlib import Path

import session_token_standard_block_logits_smoke


def expect(condition, message):
    if not condition:
        raise RuntimeError(message)


def numeric(payload, field):
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return value
    raise RuntimeError(f"expected numeric {field}")


def option_value(args: list[str], flag: str, fallback: str) -> str:
    if flag not in args:
        return fallback
    index = args.index(flag)
    if index + 1 >= len(args):
        raise RuntimeError(f"{flag} requires a value")
    return args[index + 1]


def remove_flag(args: list[str], flag: str) -> list[str]:
    return [arg for arg in args if arg != flag]


def derive_int8_repack_cache_path(model: str) -> str:
    path = Path(model)
    if path.suffix:
        return str(path.with_suffix(".nxi8"))
    return f"{path}.nxi8"


def inspect_int8_repack_cache(binary: str, cache_path: str) -> dict[str, object] | None:
    cache = Path(cache_path)
    if not cache.exists():
        return None
    result = subprocess.run(
        [binary, "int8-repack-cache-inspect", str(cache), "--json"],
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
        raise RuntimeError(f"int8-repack-cache-inspect failed: {result.returncode}")
    payload = json.loads(result.stdout)
    if not isinstance(payload, dict):
        raise RuntimeError("int8-repack-cache-inspect output root must be a JSON object")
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


def main():
    if len(sys.argv) < 3:
        print("usage: session_prepare_smoke.py <cubulate> <model.gguf> [args...]", file=sys.stderr)
        return 2

    binary = sys.argv[1]
    model = sys.argv[2]
    extra_args = sys.argv[3:]
    write_standard_block_fixture = "--write-standard-block-fixture" in extra_args
    extra_args = remove_flag(extra_args, "--write-standard-block-fixture")
    if write_standard_block_fixture:
        session_token_standard_block_logits_smoke.write_session_token_standard_block_logits_fixture(
            Path(model), vocab=32
        )
    expected_resident_tensor_count = int(
        option_value(extra_args, "--expect-resident-tensor-count", "2")
    )
    expected_uploaded_bytes_total = int(option_value(extra_args, "--expect-uploaded-bytes-total", "8192"))
    expected_kv_layer_count = int(option_value(extra_args, "--expect-kv-layer-count", "2"))
    expected_kv_bytes_total = int(option_value(extra_args, "--expect-kv-bytes-total", "786432"))
    expected_catalog_tensor_count = int(
        option_value(extra_args, "--expect-catalog-tensor-count", str(expected_resident_tensor_count))
    )
    expected_catalog_layer_count = int(option_value(extra_args, "--expect-catalog-layer-count", "1"))
    expected_bound_weight_count = int(
        option_value(extra_args, "--expect-bound-weight-count", str(expected_resident_tensor_count))
    )
    for flag in (
        "--expect-resident-tensor-count",
        "--expect-uploaded-bytes-total",
        "--expect-kv-layer-count",
        "--expect-kv-bytes-total",
        "--expect-catalog-tensor-count",
        "--expect-catalog-layer-count",
        "--expect-bound-weight-count",
    ):
        if flag in extra_args:
            index = extra_args.index(flag)
            del extra_args[index : index + 2]
    explicit_cache_request = "--int8-repack-cache" in extra_args
    cache_create_if_missing = "--int8-repack-cache-create-if-missing" in extra_args
    requested_cache_path = option_value(extra_args, "--int8-repack-cache", "")
    if explicit_cache_request:
        effective_cache_path = (
            derive_int8_repack_cache_path(model)
            if requested_cache_path in ("", "auto")
            else requested_cache_path
        )
    elif cache_create_if_missing:
        effective_cache_path = derive_int8_repack_cache_path(model)
    else:
        effective_cache_path = None
        Path(derive_int8_repack_cache_path(model)).unlink(missing_ok=True)
    cache_existed_before = effective_cache_path is not None and Path(effective_cache_path).exists()

    result = subprocess.run(
        [binary, "cuda-session-prepare", model, *extra_args],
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
        return result.returncode

    payload = json.loads(result.stdout)
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected cuda_built=true")
    expect(payload["session_prepared"] is True, "expected session_prepared=true")
    expect(Path(payload["file"]).resolve() == Path(model).resolve(), "unexpected file path")
    expect(numeric(payload, "prompt_bytes") == 5, "unexpected prompt_bytes")
    expect(numeric(payload, "token_count") == 3, "unexpected token_count")
    expect(payload["token_ids"] == [0, 9, 1], "unexpected token_ids")
    expect(payload["encoding_kind"] == "preliminary_byte_bpe", "unexpected encoding_kind")
    expect(payload["encoding_preliminary"] is True, "expected preliminary encoding")
    expect(
        numeric(payload, "resident_tensor_count") == expected_resident_tensor_count,
        "unexpected resident_tensor_count",
    )
    expect(
        numeric(payload, "uploaded_bytes_total") == expected_uploaded_bytes_total,
        "unexpected uploaded_bytes_total",
    )
    expect(numeric(payload, "kv_layer_count") == expected_kv_layer_count, "unexpected kv_layer_count")
    expect(numeric(payload, "kv_bytes_total") == expected_kv_bytes_total, "unexpected kv_bytes_total")
    expect(payload["layer_block_runner_ready"] is True, "expected layer block runner")
    expect(numeric(payload, "layer_block_runner_cached_executor_count") == 4, "unexpected runner cache count")
    expect(numeric(payload, "layer_block_runner_executor_create_count") == 4, "unexpected runner create count")
    expect(numeric(payload, "layer_block_runner_executor_hit_count") == 0, "unexpected runner hit count")
    expect(
        numeric(payload, "layer_block_runner_cached_int8_weight_count") == 8,
        "unexpected runner INT8 weight cache count",
    )
    expect(
        numeric(payload, "layer_block_runner_int8_weight_create_count") == 8,
        "unexpected runner INT8 weight create count",
    )
    expect(
        numeric(payload, "layer_block_runner_int8_weight_hit_count") == 0,
        "unexpected runner INT8 weight hit count",
    )
    expect(payload["int8_ffn_prewarm_enabled"] is True, "expected FFN prewarm")
    expect(numeric(payload, "int8_ffn_prewarm_executor_count") == 1, "bad FFN prewarm count")
    expect(payload["int8_output_prewarm_enabled"] is True, "expected output prewarm")
    expect(numeric(payload, "int8_output_prewarm_weight_count") == 1, "bad output prewarm count")
    expect(numeric(payload, "int8_attention_prewarm_layer_count") == 1, "bad attention prewarm layer count")
    expect(numeric(payload, "int8_attention_prewarm_weight_count") == 4, "bad attention prewarm weight count")
    expect(payload["tensor_catalog_ready"] is True, "expected tensor_catalog_ready=true")
    expect(
        numeric(payload, "catalog_tensor_count") == expected_catalog_tensor_count,
        "unexpected catalog_tensor_count",
    )
    expect(
        numeric(payload, "catalog_layer_count") == expected_catalog_layer_count,
        "unexpected catalog_layer_count",
    )
    expect(
        numeric(payload, "catalog_cuda_resident_tensor_count") == expected_resident_tensor_count,
        "unexpected catalog_cuda_resident_tensor_count",
    )
    expect(
        numeric(payload, "catalog_cuda_resident_bytes_total") == expected_uploaded_bytes_total,
        "unexpected catalog_cuda_resident_bytes_total",
    )
    expect(payload["weight_bindings_ready"] is True, "expected weight_bindings_ready=true")
    expect(
        numeric(payload, "bound_weight_count") == expected_bound_weight_count,
        "unexpected bound_weight_count",
    )
    expect(numeric(payload, "missing_weight_count") == 0, "unexpected missing_weight_count")
    expect(
        numeric(payload, "bound_bytes_total") == expected_uploaded_bytes_total,
        "unexpected bound_bytes_total",
    )
    expect(
        numeric(payload, "bound_uploaded_bytes_total") == expected_uploaded_bytes_total,
        "unexpected bound_uploaded_bytes_total",
    )
    expect(numeric(payload, "prepare_wall_ms") >= 0, "prepare_wall_ms must be non-negative")
    expect(payload["inference_ready"] is False, "inference_ready must remain false")
    cache_payload = (
        inspect_int8_repack_cache(binary, effective_cache_path)
        if effective_cache_path is not None
        else None
    )
    cache_loaded = cache_payload is not None
    cache_path = effective_cache_path if cache_loaded else None
    cache_selection_kind = (
        cache_payload["cache_selection_kind"] if cache_payload is not None else None
    )
    cache_cpu_selection = (
        cache_payload["cache_cpu_int8_preview_tensors_selected"]
        if cache_payload is not None
        else False
    )
    cache_cuda_selection = (
        cache_payload["cache_cuda_session_tensors_selected"]
        if cache_payload is not None
        else False
    )
    cache_selection_layer_start = (
        cache_payload["cache_selection_layer_start"] if cache_payload is not None else 0
    )
    cache_selection_layer_count = (
        cache_payload["cache_selection_layer_count"] if cache_payload is not None else 0
    )
    cache_selection_layer_end_exclusive = (
        cache_payload["cache_selection_layer_end_exclusive"] if cache_payload is not None else 0
    )
    cache_tensor_count = cache_payload["tensor_count"] if cache_payload is not None else 0
    cache_version = cache_payload["cache_version"] if cache_payload is not None else 0
    cache_output_bytes = cache_payload["output_bytes"] if cache_payload is not None else 0
    target_cpu_selection_requested = (
        cache_create_if_missing and "--cpu-int8-preview-tensors" in extra_args
    )
    target_cuda_selection_requested = (
        cache_create_if_missing and "--cuda-session-tensors" in extra_args
    )
    implicit_auto_path = (
        not explicit_cache_request
        and (
            cache_create_if_missing
            or (
                cache_loaded
                and effective_cache_path == derive_int8_repack_cache_path(model)
            )
        )
    )
    target_selection_layer_start = (
        cache_selection_layer_start
        if target_cpu_selection_requested or target_cuda_selection_requested
        else 0
    )
    target_selection_layer_count = (
        cache_selection_layer_count
        if target_cpu_selection_requested or target_cuda_selection_requested
        else 0
    )
    target_selection_layer_end_exclusive = (
        cache_selection_layer_end_exclusive
        if target_cpu_selection_requested or target_cuda_selection_requested
        else 0
    )
    cache_created = cache_create_if_missing and not cache_existed_before and cache_loaded
    assert_persisted_cache_metadata(
        payload,
        expected_fields={
            "persisted_int8_repack_cache_explicit_request": explicit_cache_request,
            "persisted_int8_repack_cache_create_if_missing": cache_create_if_missing,
            "persisted_int8_repack_cache_implicit_auto_path": implicit_auto_path,
            "persisted_int8_repack_cache_created": cache_created,
            "persisted_int8_repack_cache_created_tensor_count": (
                cache_tensor_count if cache_created else 0
            ),
            "persisted_int8_repack_cache_created_bytes": (
                cache_output_bytes if cache_created else 0
            ),
            "persisted_int8_repack_cache_expanded": False,
            "persisted_int8_repack_cache_expanded_tensor_count": 0,
            "persisted_int8_repack_cache_expanded_output_bytes": 0,
            "persisted_int8_repack_cache_replaced_incompatible": False,
            "persisted_int8_repack_cache_target_cpu_int8_preview_tensors_selected": (
                target_cpu_selection_requested
            ),
            "persisted_int8_repack_cache_target_cuda_session_tensors_selected": (
                target_cuda_selection_requested
            ),
            "persisted_int8_repack_cache_target_selection_layer_start": (
                target_selection_layer_start
            ),
            "persisted_int8_repack_cache_target_selection_layer_count": (
                target_selection_layer_count
            ),
            "persisted_int8_repack_cache_target_selection_layer_end_exclusive": (
                target_selection_layer_end_exclusive
            ),
            "persisted_int8_repack_cache_loaded": cache_loaded,
            "persisted_int8_repack_cache_path": cache_path,
            "persisted_int8_repack_cache_tensor_count": cache_tensor_count,
            "persisted_int8_repack_cache_version": cache_version,
            "persisted_int8_repack_cache_selection_kind": cache_selection_kind,
            "persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected": (
                cache_cpu_selection
            ),
            "persisted_int8_repack_cache_selection_cuda_session_tensors_selected": (
                cache_cuda_selection
            ),
            "persisted_int8_repack_cache_selection_layer_start": cache_selection_layer_start,
            "persisted_int8_repack_cache_selection_layer_count": cache_selection_layer_count,
            "persisted_int8_repack_cache_selection_layer_end_exclusive": (
                cache_selection_layer_end_exclusive
            ),
            "persisted_int8_repack_cache_incompatible_reason": None,
        },
        positive_numeric_fields=(
            ["persisted_int8_repack_cache_created_bytes"] if cache_created else None
        ),
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"session prepare smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
