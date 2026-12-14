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
        return int(value)
    raise RuntimeError(f"expected numeric {field}")


def nonnegative_number(payload, field):
    value = payload.get(field)
    if not isinstance(value, (int, float)):
        raise RuntimeError(f"expected numeric {field}")
    if value < 0:
        raise RuntimeError(f"expected non-negative {field}")
    return value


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


def assert_preflight_payload(
    payload: dict,
    model: Path,
    layer_start: int,
    layer_count: int,
    requested_layer_count: str,
    layer_count_source: str,
) -> None:
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == "cuda_model_load", "unexpected source")
    expect(
        payload["operation"] == "session_token_layer_sequence_preflight",
        "unexpected operation",
    )
    expect(
        payload["execution_contract_kind"] == "session_decode_autoroute",
        "unexpected execution contract kind",
    )
    expect(payload["preflight_ready"] is True, "expected ready preflight")
    expect(payload["session_prepared"] is False, "preflight must not prepare a session")
    expect(payload["kv_cache_allocated"] is False, "preflight must not allocate KV cache")
    expect(payload["prompt_required"] is False, "preflight must not require a prompt")
    expect(
        payload["layer_sequence_pipeline_executed"] is False,
        "preflight must not execute the sequence pipeline",
    )
    expect(payload["model_loaded"] is True, "expected model load")
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(payload["architecture"] == "lfm2", "unexpected architecture")
    expect(numeric(payload, "model_block_count") == 2, "unexpected model block count")
    expect(payload["model_block_count_key"] == "lfm2.block_count", "bad block count key")
    expect(payload["model_block_count_ready"] is True, "expected block count readiness")
    expect(payload["requested_layer_count"] == requested_layer_count, "bad requested layer count")
    expect(numeric(payload, "resolved_layer_count") == layer_count, "bad resolved layer count")
    expect(payload["layer_count_source"] == layer_count_source, "bad layer count source")
    expect(numeric(payload, "layer_start") == layer_start, "bad layer start")
    expect(numeric(payload, "layer_count") == layer_count, "bad layer count")
    expect(
        numeric(payload, "layer_end_exclusive") == layer_start + layer_count,
        "bad layer end",
    )
    expect(payload["layer_range_valid"] is True, "expected valid layer range")
    expect(numeric(payload, "executable_layer_count") == layer_count, "bad executable count")
    expect(
        numeric(payload, "executable_layer_end_exclusive") == layer_start + layer_count,
        "bad executable end",
    )
    expect(payload["executable_layer_range_ready"] is True, "expected executable range")
    expect(payload["first_unexecutable_layer_index"] is None, "unexpected blocked layer")
    expect(payload["first_unexecutable_layer_reason"] == "", "unexpected blocked reason")

    layer_contracts = payload["layer_contracts"]
    expect(layer_contracts["schema"] == "sequence_executable_range_v1", "bad schema")
    expect(
        layer_contracts["execution_contract_kind"] == "session_decode_autoroute",
        "bad contract kind",
    )
    expect(numeric(layer_contracts, "model_block_count") == 2, "bad contract block count")
    expect(numeric(layer_contracts, "layer_start") == layer_start, "bad contract start")
    expect(layer_contracts["requested_layer_count"] == requested_layer_count, "bad request")
    expect(layer_contracts["layer_count_source"] == layer_count_source, "bad source")
    expect(numeric(layer_contracts, "scan_layer_count") == layer_count, "bad scan count")
    expect(
        numeric(layer_contracts, "scan_layer_end_exclusive") == layer_start + layer_count,
        "bad scan end",
    )
    expect(numeric(layer_contracts, "resolved_layer_count") == layer_count, "bad resolved")
    expect(
        numeric(layer_contracts, "resolved_layer_end_exclusive") == layer_start + layer_count,
        "bad resolved end",
    )
    expect(layer_contracts["layer_range_valid"] is True, "bad contract range")
    expect(numeric(layer_contracts, "executable_layer_count") == layer_count, "bad exec count")
    expect(
        numeric(layer_contracts, "executable_layer_end_exclusive") == layer_start + layer_count,
        "bad exec end",
    )
    expect(layer_contracts["resolved_layer_range_ready"] is True, "bad resolved readiness")
    expect(layer_contracts["all_scanned_layers_executable"] is True, "bad scan readiness")
    expect(layer_contracts["first_unexecutable_layer_index"] is None, "bad blocked layer")
    expect(layer_contracts["first_unexecutable_layer_reason"] == "", "bad blocked reason")
    expect(numeric(layer_contracts, "layer_contract_count") == layer_count, "bad contract count")
    contract_layers = layer_contracts["layers"]
    expect(isinstance(contract_layers, list), "expected contract layers")
    expect(len(contract_layers) == layer_count, "bad contract length")
    for offset, contract in enumerate(contract_layers):
        expected_layer = layer_start + offset
        expect(numeric(contract, "layer_index") == expected_layer, "bad layer index")
        expect(
            contract["execution_contract_kind"] == "session_decode_standard_block",
            "bad per-layer contract kind",
        )
        expect(contract["executable"] is True, "contract should be executable")
        expect(contract["reason"] == "", "contract should have no reason")
        expect(contract["binding_ready"] is True, "contract binding should be ready")
        expect(contract["hidden_size_ready"] is True, "hidden should be ready")
        expect(numeric(contract, "hidden_size") == 64, "bad hidden")
        expect(contract["has_norm"] is True, "fixture should have norm")
        expect(contract["norm_shape_ready"] is True, "norm should be ready")
        expect(contract["has_attention"] is True, "fixture should have attention")
        expect(contract["attention_shape_ready"] is True, "attention should be ready")
        expect(contract["has_shortconv"] is False, "fixture should not have shortconv")
        expect(contract["shortconv_shape_ready"] is True, "shortconv absence should be ready")
        expect(contract["has_ffn"] is True, "fixture should have FFN")
        expect(contract["ffn_shape_ready"] is True, "FFN should be ready")
        expect(numeric(contract, "ffn_intermediate_size") == 8, "bad intermediate")

    expect(numeric(payload, "resident_tensor_count") > 0, "expected resident tensors")
    expect(numeric(payload, "bound_weight_count") > 0, "expected bound weights")
    expect(numeric(payload, "missing_weight_count") >= 0, "bad missing count")
    expect(numeric(payload, "uploaded_bytes_total") > 0, "expected uploaded bytes")
    nonnegative_number(payload, "load_wall_ms")
    nonnegative_number(payload, "preflight_wall_ms")
    expect(payload["inference_ready"] is False, "must not claim inference")
    forbidden_fields = [
        "layer_profiles",
        "sequence_compute_wall_ms",
        "final_hidden_mismatch_count",
        "logits_mismatch_count",
        "passed",
        "token_ids",
        "prompt_token_id",
    ]
    for field in forbidden_fields:
        expect(field not in payload, f"preflight should not emit execution field {field}")


def main():
    if len(sys.argv) < 3:
        print(
            "usage: session_token_layer_sequence_preflight_smoke.py <cubulate> <model.gguf> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    session_token_standard_block_logits_smoke.write_session_token_standard_block_logits_fixture(
        model, layer_count=2
    )

    def base_for(layer_start: int):
        return [
            binary,
            "cuda-session-token-layer-sequence-preflight",
            str(model),
            *extra_args,
            "--layer-start",
            str(layer_start),
        ]

    base = base_for(0)
    rc, single_layer = run_json([*base, "--layer-count", "1"])
    expect(rc == 0, "single-layer preflight should pass")
    assert_preflight_payload(
        single_layer,
        model,
        layer_start=0,
        layer_count=1,
        requested_layer_count="1",
        layer_count_source="cli",
    )

    rc, two_layer = run_json([*base, "--layer-count", "2"])
    expect(rc == 0, "two-layer preflight should pass")
    assert_preflight_payload(
        two_layer,
        model,
        layer_start=0,
        layer_count=2,
        requested_layer_count="2",
        layer_count_source="cli",
    )

    rc, auto_all = run_json([*base, "--layer-count", "auto"])
    expect(rc == 0, "auto preflight should pass")
    assert_preflight_payload(
        auto_all,
        model,
        layer_start=0,
        layer_count=2,
        requested_layer_count="auto",
        layer_count_source="model_metadata",
    )

    rc, ready_all = run_json([*base, "--layer-count", "ready"])
    expect(rc == 0, "ready preflight should pass")
    assert_preflight_payload(
        ready_all,
        model,
        layer_start=0,
        layer_count=2,
        requested_layer_count="ready",
        layer_count_source="runtime_contract",
    )

    rc, auto_tail = run_json([*base_for(1), "--layer-count", "auto"])
    expect(rc == 0, "auto tail preflight should pass")
    assert_preflight_payload(
        auto_tail,
        model,
        layer_start=1,
        layer_count=1,
        requested_layer_count="auto",
        layer_count_source="model_metadata",
    )

    bad_count = run_failure([*base, "--layer-count", "0"])
    expect(bad_count.returncode != 0, "bad layer count should fail")
    expect("layer-count" in bad_count.stderr, "unexpected layer-count error")

    bad_range = run_failure([*base, "--layer-count", "3"])
    expect(bad_range.returncode != 0, "bad layer range should fail")
    expect("block_count" in bad_range.stderr, "unexpected layer range error")

    bad_auto_start = run_failure([*base_for(2), "--layer-count", "auto"])
    expect(bad_auto_start.returncode != 0, "bad auto layer start should fail")
    expect("layer-start" in bad_auto_start.stderr, "unexpected auto layer-start error")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"session token layer sequence preflight smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
