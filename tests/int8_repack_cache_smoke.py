#!/usr/bin/env python3

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import int8_session_token_standard_block_logits_smoke


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def numeric(payload: dict[str, object], field: str) -> float:
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return float(value)
    raise AssertionError(f"expected numeric {field}, got {type(value).__name__}")


def approx_equal(left: float, right: float, tolerance: float = 1e-6) -> bool:
    return abs(left - right) <= tolerance


def run_json(command: list[str]) -> dict[str, object]:
    completed = subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    parsed = json.loads(completed.stdout)
    expect(isinstance(parsed, dict), "JSON root must be an object")
    return parsed


def run_json_allow_failure(command: list[str]) -> tuple[int, dict[str, object]]:
    completed = subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    parsed = json.loads(completed.stdout)
    expect(isinstance(parsed, dict), "JSON root must be an object")
    return completed.returncode, parsed


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: int8_repack_cache_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    cubulate = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    cache_path = fixture.with_suffix(".nxi8")
    int8_session_token_standard_block_logits_smoke.write_fixture(fixture)

    build_payload = run_json(
        [
            str(cubulate),
            "int8-repack-cache-build",
            str(fixture),
            str(cache_path),
            *extra_args,
            "--json",
        ]
    )
    expect(build_payload["engine"] == "Cubulate", "unexpected engine")
    expect(build_payload["source"] == "cpu_reference", "unexpected source")
    expect(build_payload["operation"] == "int8_repack_cache_build", "unexpected operation")
    expect(build_payload["cache_ready"] is True, "expected ready cache")
    expect(build_payload["tensor_name_found"] is True, "expected tensor name found")
    expect(build_payload["execution_format"] == "ExecW8A8RowwiseSymmetric", "unexpected format")
    expect(build_payload["output_exists"] is True, "expected output file")
    expect(int(numeric(build_payload, "cache_version")) == 3, "unexpected cache version")
    expect(
        build_payload["source_model_contract_fingerprint_algorithm"] == "fnv1a64",
        "unexpected contract fingerprint algorithm",
    )
    expect(
        isinstance(build_payload["source_model_contract_fingerprint"], str)
        and build_payload["source_model_contract_fingerprint"].startswith("fnv1a64:"),
        "unexpected contract fingerprint",
    )
    expect(build_payload["cache_selection_kind"] == "full_model", "unexpected cache selection kind")
    expect(
        build_payload["cache_cpu_int8_preview_tensors_selected"] is False,
        "full-model build should not report preview-only selection",
    )
    expect(int(numeric(build_payload, "cache_selection_layer_start")) == 0, "bad build layer start")
    expect(int(numeric(build_payload, "cache_selection_layer_count")) == 0, "bad build layer count")
    expect(
        int(numeric(build_payload, "cache_selection_layer_end_exclusive")) == 0,
        "bad build layer end",
    )
    expect(int(numeric(build_payload, "tensor_count")) == 11, "unexpected tensor count")
    expect(int(numeric(build_payload, "selected_tensor_count")) == 11, "unexpected selected count")
    expect(int(numeric(build_payload, "rank2_tensor_count")) == 9, "unexpected rank2 count")
    expect(
        int(numeric(build_payload, "repackable_tensor_count")) == 9,
        "unexpected repackable count",
    )
    expect(int(numeric(build_payload, "written_tensor_count")) == 9, "unexpected written count")
    expect(int(numeric(build_payload, "skipped_tensor_count")) == 2, "unexpected skipped count")
    expect(int(numeric(build_payload, "model_read_count")) == 1, "expected one model read")
    expect(
        int(numeric(build_payload, "int8_weight_cache_hit_count")) == 0,
        "unexpected int8 cache hit count",
    )
    expect(
        int(numeric(build_payload, "int8_weight_cache_miss_count")) == 9,
        "unexpected int8 cache miss count",
    )
    expect(
        int(numeric(build_payload, "f32_tensor_cache_miss_count")) == 0,
        "unexpected f32 tensor cache miss count",
    )
    expect(
        int(numeric(build_payload, "kv_plan_cache_miss_count")) == 0,
        "unexpected kv-plan cache miss count",
    )
    expect(
        int(numeric(build_payload, "encoded_tensor_read_count")) == 9,
        "unexpected encoded tensor read count",
    )
    expect(
        int(numeric(build_payload, "cached_int8_weight_tensor_count")) == 0,
        "cache construction must release decoded working tensors",
    )
    expect(
        int(numeric(build_payload, "repacked_total_bytes_total")) == 7488,
        "unexpected total repacked bytes",
    )
    expect(
        int(numeric(build_payload, "repacked_value_bytes_total")) == 6656,
        "unexpected total repacked value bytes",
    )
    expect(
        int(numeric(build_payload, "repacked_row_scale_bytes_total")) == 832,
        "unexpected total repacked row scale bytes",
    )
    expect(numeric(build_payload, "weighted_mean_abs_error") >= 0.0, "bad weighted mean error")
    expect(numeric(build_payload, "max_abs_error") >= 0.0, "bad max abs error")

    built_tensors = build_payload["tensors"]
    expect(isinstance(built_tensors, list) and len(built_tensors) == 9, "unexpected built tensors")
    built_by_name = {tensor["name"]: tensor for tensor in built_tensors}
    output = built_by_name["output.weight"]
    expect(output["type"] == "Q6_K", "unexpected output type")
    expect(int(numeric(output, "rows")) == 16, "unexpected output rows")
    expect(int(numeric(output, "cols")) == 64, "unexpected output cols")
    expect(int(numeric(output, "repacked_total_bytes")) == 1088, "unexpected output bytes")

    inspect_payload = run_json(
        [
            str(cubulate),
            "int8-repack-cache-inspect",
            str(cache_path),
            *extra_args,
            "--json",
        ]
    )
    expect(inspect_payload["operation"] == "int8_repack_cache_inspect", "unexpected inspect op")
    expect(inspect_payload["cache_ready"] is True, "inspect should be ready")
    expect(inspect_payload["tensor_name_found"] is True, "inspect should find tensor set")
    expect(
        inspect_payload["source_model_path"] == str(fixture),
        "unexpected source model path",
    )
    expect(
        int(numeric(inspect_payload, "cache_version")) == 3,
        "unexpected inspect cache version",
    )
    expect(
        inspect_payload["source_model_contract_fingerprint_algorithm"] == "fnv1a64",
        "unexpected inspect contract fingerprint algorithm",
    )
    expect(
        inspect_payload["source_model_contract_fingerprint"]
        == build_payload["source_model_contract_fingerprint"],
        "inspect contract fingerprint mismatch",
    )
    expect(
        inspect_payload["cache_selection_kind"] == "full_model",
        "unexpected inspect cache selection kind",
    )
    expect(
        inspect_payload["cache_cpu_int8_preview_tensors_selected"] is False,
        "inspect should not report preview-only selection",
    )
    expect(
        int(numeric(inspect_payload, "cache_selection_layer_start")) == 0,
        "bad inspect layer start",
    )
    expect(
        int(numeric(inspect_payload, "cache_selection_layer_count")) == 0,
        "bad inspect layer count",
    )
    expect(
        int(numeric(inspect_payload, "cache_selection_layer_end_exclusive")) == 0,
        "bad inspect layer end",
    )
    expect(int(numeric(inspect_payload, "tensor_count")) == 9, "unexpected inspect tensor count")
    expect(
        int(numeric(inspect_payload, "selected_tensor_count")) == 9,
        "unexpected inspect selected count",
    )
    expect(
        int(numeric(inspect_payload, "repacked_total_bytes_total")) == 7488,
        "inspect repacked total mismatch",
    )
    inspect_tensors = inspect_payload["tensors"]
    expect(isinstance(inspect_tensors, list) and len(inspect_tensors) == 9, "bad inspect tensors")
    inspect_by_name = {tensor["name"]: tensor for tensor in inspect_tensors}
    expect(
        approx_equal(
            numeric(inspect_payload, "weighted_mean_abs_error"),
            sum(
                numeric(tensor, "mean_abs_error") * int(numeric(tensor, "element_count"))
                for tensor in inspect_tensors
            )
            / sum(int(numeric(tensor, "element_count")) for tensor in inspect_tensors),
        ),
        "inspect weighted mean mismatch",
    )
    expect(
        approx_equal(
            numeric(inspect_payload, "max_abs_error"),
            max(numeric(tensor, "max_abs_error") for tensor in inspect_tensors),
        ),
        "inspect max abs mismatch",
    )
    expect(
        int(numeric(inspect_by_name["output.weight"], "repacked_total_bytes")) == 1088,
        "inspect output bytes mismatch",
    )

    named_payload = run_json(
        [
            str(cubulate),
            "int8-repack-cache-inspect",
            str(cache_path),
            *extra_args,
            "--tensor-name",
            "output.weight",
            "--json",
        ]
    )
    expect(
        int(numeric(named_payload, "selected_tensor_count")) == 1,
        "expected named tensor selection",
    )
    expect(
        named_payload["tensors"][0]["name"] == "output.weight",
        "unexpected named tensor",
    )

    code, missing = run_json_allow_failure(
        [
            str(cubulate),
            "int8-repack-cache-inspect",
            str(cache_path),
            *extra_args,
            "--tensor-name",
            "missing.weight",
            "--json",
        ]
    )
    expect(code != 0, "missing tensor lookup should fail")
    expect(missing["cache_ready"] is False, "missing tensor should not be ready")
    expect(missing["tensor_name_found"] is False, "missing tensor should report not found")

    cache_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"int8 repack cache smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
