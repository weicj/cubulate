#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 1


def parse_json_output(output: str) -> dict[str, object]:
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"cuda-load did not emit valid JSON: {error}") from error
    if not isinstance(parsed, dict):
        raise RuntimeError("cuda-load output root must be a JSON object")
    return parsed


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def numeric(value: object, field: str) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    raise RuntimeError(f"expected numeric {field}, got {type(value).__name__}")


def assert_persisted_cache_metadata(payload: dict[str, object]) -> None:
    expect(
        payload.get("persisted_int8_repack_cache_explicit_request") is False,
        "unexpected cache explicit request flag",
    )
    expect(
        payload.get("persisted_int8_repack_cache_create_if_missing") is False,
        "unexpected cache create-if-missing flag",
    )
    expect(
        payload.get("persisted_int8_repack_cache_created") is False,
        "unexpected cache created flag",
    )
    expect(
        payload.get("persisted_int8_repack_cache_expanded") is False,
        "unexpected cache expanded flag",
    )
    expect(
        payload.get("persisted_int8_repack_cache_replaced_incompatible") is False,
        "unexpected cache replaced-incompatible flag",
    )
    expect(
        payload.get("persisted_int8_repack_cache_target_cpu_int8_preview_tensors_selected") is False,
        "unexpected CPU preview target flag",
    )
    expect(
        payload.get("persisted_int8_repack_cache_target_cuda_session_tensors_selected") is False,
        "unexpected CUDA target flag without explicit request",
    )
    expect(
        int(numeric(payload.get("persisted_int8_repack_cache_created_tensor_count"),
                    "persisted_int8_repack_cache_created_tensor_count")) == 0,
        "unexpected cache created tensor count",
    )
    expect(
        int(numeric(payload.get("persisted_int8_repack_cache_created_bytes"),
                    "persisted_int8_repack_cache_created_bytes")) == 0,
        "unexpected cache created bytes",
    )
    expect(
        int(numeric(payload.get("persisted_int8_repack_cache_target_selection_layer_start"),
                    "persisted_int8_repack_cache_target_selection_layer_start")) == 0,
        "unexpected cache target layer start",
    )
    expect(
        int(numeric(payload.get("persisted_int8_repack_cache_target_selection_layer_count"),
                    "persisted_int8_repack_cache_target_selection_layer_count")) == 0,
        "unexpected cache target layer count",
    )
    expect(
        int(numeric(payload.get("persisted_int8_repack_cache_target_selection_layer_end_exclusive"),
                    "persisted_int8_repack_cache_target_selection_layer_end_exclusive")) == 0,
        "unexpected cache target layer end",
    )
    expect(
        payload.get("persisted_int8_repack_cache_loaded") is False,
        "runtime-load smoke should not auto-attach cache by default",
    )
    expect(
        payload.get("persisted_int8_repack_cache_path") is None,
        "runtime-load smoke should not report cache path by default",
    )
    expect(
        int(numeric(payload.get("persisted_int8_repack_cache_tensor_count"),
                    "persisted_int8_repack_cache_tensor_count")) == 0,
        "unexpected cache tensor count",
    )
    expect(
        int(numeric(payload.get("persisted_int8_repack_cache_version"),
                    "persisted_int8_repack_cache_version")) == 0,
        "unexpected cache version",
    )
    expect(
        payload.get("persisted_int8_repack_cache_selection_kind") is None,
        "unexpected cache selection kind",
    )
    expect(
        payload.get("persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected") is False,
        "unexpected CPU preview attached selection flag",
    )
    expect(
        payload.get("persisted_int8_repack_cache_selection_cuda_session_tensors_selected") is False,
        "unexpected CUDA attached selection flag",
    )
    expect(
        int(numeric(payload.get("persisted_int8_repack_cache_selection_layer_start"),
                    "persisted_int8_repack_cache_selection_layer_start")) == 0,
        "unexpected attached selection layer start",
    )
    expect(
        int(numeric(payload.get("persisted_int8_repack_cache_selection_layer_count"),
                    "persisted_int8_repack_cache_selection_layer_count")) == 0,
        "unexpected attached selection layer count",
    )
    expect(
        int(numeric(payload.get("persisted_int8_repack_cache_selection_layer_end_exclusive"),
                    "persisted_int8_repack_cache_selection_layer_end_exclusive")) == 0,
        "unexpected attached selection layer end",
    )
    expect(
        payload.get("persisted_int8_repack_cache_incompatible_reason") is None,
        "unexpected cache incompatible reason",
    )


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: runtime_load_smoke.py <nexallm-binary> <model.gguf> [cuda-load args...]",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = sys.argv[2]
    extra_args = sys.argv[3:]
    if "--int8-repack-cache" not in extra_args and "--int8-repack-cache-create-if-missing" not in extra_args:
        Path(model).with_suffix(".nxi8").unlink(missing_ok=True)
    command = [binary, "cuda-load", model, *extra_args]

    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        if completed.stdout:
            print(completed.stdout.rstrip(), file=sys.stderr)
        if completed.stderr:
            print(completed.stderr.rstrip(), file=sys.stderr)
        return completed.returncode

    payload = parse_json_output(completed.stdout)

    try:
        expect(payload.get("engine") == "Cubulate", "unexpected engine name")
        expect(payload.get("cuda_built") is True, "expected CUDA build flag")
        expect(
            Path(str(payload.get("file", ""))).resolve() == Path(model).resolve(),
            "unexpected file path",
        )
        expect(numeric(payload.get("gpu_budget_bytes"), "gpu_budget_bytes") > 0.0,
               "expected positive GPU budget")
        expect(numeric(payload.get("staging_bytes"), "staging_bytes") > 0.0,
               "expected positive staging bytes")
        resident_count = int(numeric(payload.get("resident_tensor_count"), "resident_tensor_count"))
        considered_count = int(numeric(payload.get("considered_tensor_count"),
                                       "considered_tensor_count"))
        skipped_count = int(numeric(payload.get("skipped_tensor_count"), "skipped_tensor_count"))
        uploaded_bytes_total = int(numeric(payload.get("uploaded_bytes_total"),
                                          "uploaded_bytes_total"))
        chunk_count = int(numeric(payload.get("chunk_count"), "chunk_count"))
        read_ms_total = numeric(payload.get("read_ms_total"), "read_ms_total")
        h2d_ms_total = numeric(payload.get("h2d_ms_total"), "h2d_ms_total")
        load_wall_ms = numeric(payload.get("load_wall_ms"), "load_wall_ms")

        loaded_tensors = payload.get("loaded_tensors")
        expect(isinstance(loaded_tensors, list), "loaded_tensors must be a list")
        expect(resident_count == len(loaded_tensors), "resident tensor count mismatch")
        expect(resident_count > 0, "expected at least one resident tensor")
        expect(considered_count >= resident_count, "considered tensor count must cover loaded tensors")
        expect(skipped_count >= 0, "expected non-negative skipped tensor count")
        expect(uploaded_bytes_total > 0, "expected uploaded bytes")
        expect(chunk_count >= resident_count, "expected at least one chunk per resident tensor")
        expect(read_ms_total >= 0.0, "expected non-negative read time")
        expect(h2d_ms_total >= 0.0, "expected non-negative h2d time")
        expect(load_wall_ms >= 0.0, "expected non-negative wall time")

        uploaded_bytes_sum = 0
        for index, tensor in enumerate(loaded_tensors):
            expect(isinstance(tensor, dict), f"tensor {index} must be an object")
            name = tensor.get("name")
            expect(isinstance(name, str) and name, f"tensor {index} needs a name")
            planned_bytes = int(numeric(tensor.get("planned_bytes"), f"loaded_tensors[{index}].planned_bytes"))
            physical_bytes = int(numeric(tensor.get("physical_bytes"), f"loaded_tensors[{index}].physical_bytes"))
            uploaded_bytes = int(numeric(tensor.get("uploaded_bytes"), f"loaded_tensors[{index}].uploaded_bytes"))
            chunks = int(numeric(tensor.get("chunks"), f"loaded_tensors[{index}].chunks"))
            read_ms = numeric(tensor.get("read_ms"), f"loaded_tensors[{index}].read_ms")
            h2d_ms = numeric(tensor.get("h2d_ms"), f"loaded_tensors[{index}].h2d_ms")
            expect(planned_bytes > 0, f"tensor {index} planned_bytes must be positive")
            expect(physical_bytes > 0, f"tensor {index} physical_bytes must be positive")
            expect(uploaded_bytes > 0, f"tensor {index} uploaded_bytes must be positive")
            expect(uploaded_bytes <= physical_bytes, f"tensor {index} upload exceeds physical span")
            expect(chunks > 0, f"tensor {index} chunks must be positive")
            expect(read_ms >= 0.0, f"tensor {index} read_ms must be non-negative")
            expect(h2d_ms >= 0.0, f"tensor {index} h2d_ms must be non-negative")
            uploaded_bytes_sum += uploaded_bytes

        expect(uploaded_bytes_sum == uploaded_bytes_total,
               "uploaded bytes total must match loaded tensor bytes")
        expect(int(numeric(payload.get("planned_gpu_tensor_count"), "planned_gpu_tensor_count")) >=
               resident_count, "planned GPU tensor count must cover resident tensors")
        expect(numeric(payload.get("planned_gpu_bytes"), "planned_gpu_bytes") >= uploaded_bytes_total,
               "planned GPU bytes must cover uploaded bytes")
        expect(payload.get("tensor_catalog_ready") is True, "expected tensor catalog to be ready")
        expect(int(numeric(payload.get("catalog_tensor_count"), "catalog_tensor_count")) >=
               resident_count, "catalog tensor count must cover resident tensors")
        expect(int(numeric(payload.get("catalog_layer_count"), "catalog_layer_count")) >= 0,
               "catalog layer count must be non-negative")
        expect(int(numeric(payload.get("catalog_cuda_resident_tensor_count"),
                           "catalog_cuda_resident_tensor_count")) == resident_count,
               "catalog CUDA resident tensor count mismatch")
        expect(int(numeric(payload.get("catalog_cuda_resident_bytes_total"),
                           "catalog_cuda_resident_bytes_total")) == uploaded_bytes_total,
               "catalog CUDA resident bytes mismatch")
        expect(payload.get("weight_bindings_ready") is True, "expected weight bindings to be ready")
        expect(int(numeric(payload.get("bound_weight_count"), "bound_weight_count")) ==
               resident_count, "bound weight count mismatch")
        expect(int(numeric(payload.get("missing_weight_count"), "missing_weight_count")) == 0,
               "missing weight count mismatch")
        expect(int(numeric(payload.get("bound_bytes_total"), "bound_bytes_total")) ==
               uploaded_bytes_total, "bound bytes total mismatch")
        expect(int(numeric(payload.get("bound_uploaded_bytes_total"),
                           "bound_uploaded_bytes_total")) == uploaded_bytes_total,
               "bound uploaded bytes total mismatch")
        assert_persisted_cache_metadata(payload)

        print(
            "runtime-load smoke: "
            f"resident_tensor_count={resident_count} "
            f"uploaded_bytes_total={uploaded_bytes_total} "
            f"chunk_count={chunk_count} "
            f"load_wall_ms={load_wall_ms:.3f}"
        )
        return 0
    except RuntimeError as error:
        return fail(f"runtime-load smoke failed: {error}")


if __name__ == "__main__":
    raise SystemExit(main())
