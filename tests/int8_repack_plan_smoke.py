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
            "usage: int8_repack_plan_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    cubulate = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    int8_session_token_standard_block_logits_smoke.write_fixture(fixture)

    payload = run_json(
        [
            str(cubulate),
            "int8-repack-plan",
            str(fixture),
            *extra_args,
            "--json",
        ]
    )
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["source"] == "cpu_reference", "unexpected source")
    expect(payload["operation"] == "int8_repack_plan", "unexpected operation")
    expect(
        payload["execution_format"] == "ExecW8A8RowwiseSymmetric",
        "unexpected execution format",
    )
    expect(payload["repack_plan_ready"] is True, "expected repack plan readiness")
    expect(payload["tensor_name_found"] is True, "expected tensor name found")
    expect(payload["inference_ready"] is False, "must not claim inference")
    expect(int(numeric(payload, "tensor_count")) == 11, "unexpected tensor count")
    expect(int(numeric(payload, "selected_tensor_count")) == 11, "unexpected selected count")
    expect(int(numeric(payload, "known_type_count")) == 11, "unexpected known type count")
    expect(int(numeric(payload, "contract_ok_count")) == 11, "unexpected contract ok count")
    expect(
        int(numeric(payload, "dequant_supported_count")) == 11,
        "unexpected dequant supported count",
    )
    expect(
        int(numeric(payload, "quantized_tensor_count")) == 5,
        "unexpected quantized tensor count",
    )
    expect(int(numeric(payload, "rank2_tensor_count")) == 9, "unexpected rank2 count")
    expect(
        int(numeric(payload, "repackable_tensor_count")) == 9,
        "unexpected repackable tensor count",
    )

    tensors = payload["tensors"]
    expect(isinstance(tensors, list) and len(tensors) == 11, "unexpected tensor list")
    by_name = {tensor["name"]: tensor for tensor in tensors}

    attn_norm = by_name["blk.0.attn_norm.weight"]
    expect(attn_norm["type"] == "F32", "unexpected norm type")
    expect(attn_norm["rank2"] is False, "norm should not be rank2")
    expect(attn_norm["repackable"] is False, "norm should not be repackable")
    expect(
        "rank-2" in attn_norm["repack_error"],
        "norm should explain rank-2 requirement",
    )

    output = by_name["output.weight"]
    expect(output["type"] == "Q6_K", "unexpected output tensor type")
    expect(output["rank2"] is True, "output should be rank2")
    expect(output["quantized_layout"] is True, "output should be quantized")
    expect(output["repack_attempted"] is True, "output should attempt repack")
    expect(output["repackable"] is True, "output should be repackable")
    expect(
        output["execution_format"] == "ExecW8A8RowwiseSymmetric",
        "unexpected output execution format",
    )
    expect(int(numeric(output, "rows")) == 16, "unexpected output rows")
    expect(int(numeric(output, "cols")) == 64, "unexpected output cols")
    expect(
        int(numeric(output, "repacked_value_bytes")) == 1024,
        "unexpected output repacked value bytes",
    )
    expect(
        int(numeric(output, "repacked_row_scale_count")) == 16,
        "unexpected output row scale count",
    )
    expect(
        int(numeric(output, "repacked_row_scale_bytes")) == 64,
        "unexpected output row scale bytes",
    )
    expect(
        int(numeric(output, "repacked_total_bytes")) == 1088,
        "unexpected output repacked total bytes",
    )
    expect(numeric(output, "mean_abs_error") >= 0.0, "mean abs error must be non-negative")
    expect(
        numeric(output, "max_abs_error") >= numeric(output, "mean_abs_error"),
        "max abs error must dominate mean abs error",
    )

    q_tensor = by_name["blk.0.attn_q.weight"]
    expect(q_tensor["type"] == "F32", "unexpected q tensor type")
    expect(q_tensor["quantized_layout"] is False, "F32 tensor should not be quantized layout")
    expect(q_tensor["repackable"] is True, "F32 q tensor should still be repackable")

    repackable_tensors = [tensor for tensor in tensors if tensor["repackable"] is True]
    expect(len(repackable_tensors) == 9, "unexpected repackable tensor list")
    expect(
        int(numeric(payload, "selected_encoded_bytes_total"))
        == sum(int(numeric(tensor, "encoded_span_bytes")) for tensor in tensors),
        "selected encoded bytes total mismatch",
    )
    expect(
        int(numeric(payload, "repack_input_encoded_bytes_total"))
        == sum(int(numeric(tensor, "required_encoded_bytes")) for tensor in repackable_tensors),
        "repack input encoded bytes total mismatch",
    )
    expect(
        int(numeric(payload, "f32_staging_bytes_total"))
        == sum(int(numeric(tensor, "f32_staging_bytes")) for tensor in repackable_tensors),
        "f32 staging bytes total mismatch",
    )
    expect(
        int(numeric(payload, "repacked_value_bytes_total"))
        == sum(int(numeric(tensor, "repacked_value_bytes")) for tensor in repackable_tensors),
        "repacked value bytes total mismatch",
    )
    expect(
        int(numeric(payload, "repacked_row_scale_bytes_total"))
        == sum(int(numeric(tensor, "repacked_row_scale_bytes")) for tensor in repackable_tensors),
        "repacked row scale bytes total mismatch",
    )
    expect(
        int(numeric(payload, "repacked_total_bytes_total"))
        == sum(int(numeric(tensor, "repacked_total_bytes")) for tensor in repackable_tensors),
        "repacked total bytes total mismatch",
    )
    total_repacked_elements = sum(int(numeric(tensor, "element_count")) for tensor in repackable_tensors)
    weighted_mean_abs_error = sum(
        numeric(tensor, "mean_abs_error") * int(numeric(tensor, "element_count"))
        for tensor in repackable_tensors
    ) / total_repacked_elements
    expect(
        approx_equal(numeric(payload, "weighted_mean_abs_error"), weighted_mean_abs_error),
        "weighted mean abs error mismatch",
    )
    expect(
        approx_equal(
            numeric(payload, "max_abs_error"),
            max(numeric(tensor, "max_abs_error") for tensor in repackable_tensors),
        ),
        "max abs error mismatch",
    )

    by_name_payload = run_json(
        [
            str(cubulate),
            "int8-repack-plan",
            str(fixture),
            *extra_args,
            "--tensor-name",
            "output.weight",
            "--json",
        ]
    )
    expect(
        int(numeric(by_name_payload, "selected_tensor_count")) == 1,
        "expected named tensor selection",
    )
    expect(
        by_name_payload["tensors"][0]["name"] == "output.weight",
        "unexpected named tensor",
    )

    code, missing = run_json_allow_failure(
        [
            str(cubulate),
            "int8-repack-plan",
            str(fixture),
            *extra_args,
            "--tensor-name",
            "missing.weight",
            "--json",
        ]
    )
    expect(code != 0, "missing tensor lookup should fail")
    expect(missing["repack_plan_ready"] is False, "missing tensor should not be ready")
    expect(missing["tensor_name_found"] is False, "missing tensor should report not found")

    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"int8 repack plan smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
