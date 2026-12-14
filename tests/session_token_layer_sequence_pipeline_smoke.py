#!/usr/bin/env python3
import json
import struct
import subprocess
import sys
from pathlib import Path

import cuda_linear_smoke
import session_token_ffn_block_smoke
import session_token_shortconv_smoke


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


def expect_close(left, right, message):
    if abs(float(left) - float(right)) > 1e-3:
        raise RuntimeError(message)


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


def write_session_token_layer_sequence_pipeline_fixture(
    path: Path, metadata_layer_count: int | None = None
) -> None:
    hidden = 64
    kernel = 3
    vocab = 16
    intermediate = 8
    layer_count = 2
    tokens = ["<s>", "</s>", "h", "e", "l", "o", "he", "hel", "hell", "hello", "\u0120"]
    merges = ["h e", "he l", "hel l", "hell o"]
    tensors = [
        ("token_embd.weight", 13, [hidden, vocab], cuda_linear_smoke.q5_k_sample_block() * 4),
    ]
    for layer in range(layer_count):
        conv_values = [
            ((channel + 1) * (slot + 1 + layer)) * 0.03125
            for channel in range(hidden)
            for slot in range(kernel)
        ]
        prefix = f"blk.{layer}."
        tensors.extend(
            [
                (
                    f"{prefix}shortconv.in_proj.weight",
                    13,
                    [hidden, hidden * 3],
                    cuda_linear_smoke.q5_k_sample_block() * 48,
                ),
                (
                    f"{prefix}shortconv.conv.weight",
                    0,
                    [kernel, hidden],
                    session_token_shortconv_smoke.f32_payload(conv_values),
                ),
                (
                    f"{prefix}shortconv.out_proj.weight",
                    13,
                    [hidden, hidden],
                    cuda_linear_smoke.q5_k_sample_block() * 16,
                ),
                (
                    f"{prefix}ffn_norm.weight",
                    0,
                    [hidden],
                    session_token_ffn_block_smoke.f32_payload(
                        [1.0 + ((i + layer) % 7) * 0.03125 for i in range(hidden)]
                    ),
                ),
                (
                    f"{prefix}ffn_gate.weight",
                    13,
                    [hidden, intermediate],
                    cuda_linear_smoke.q5_k_sample_block() * 2,
                ),
                (
                    f"{prefix}ffn_up.weight",
                    14,
                    [hidden, intermediate],
                    cuda_linear_smoke.q6_k_sample_block() * 2,
                ),
                (
                    f"{prefix}ffn_down.weight",
                    12,
                    [intermediate, hidden],
                    cuda_linear_smoke.q4_k_sample_block() * 2,
                ),
            ]
        )
    tensors.append(("output.weight", 14, [hidden, vocab], cuda_linear_smoke.q6_k_sample_block() * 4))

    alignment = 64
    metadata_count = 18
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, len(tensors), metadata_count))
        session_token_shortconv_smoke.write_scalar_metadata(handle, "general.architecture", 8, "lfm2")
        session_token_shortconv_smoke.write_scalar_metadata(handle, "general.alignment", 4, alignment)
        session_token_shortconv_smoke.write_scalar_metadata(handle, "general.context_length", 4, 4096)
        session_token_shortconv_smoke.write_scalar_metadata(
            handle,
            "lfm2.block_count",
            4,
            layer_count if metadata_layer_count is None else metadata_layer_count,
        )
        session_token_shortconv_smoke.write_scalar_metadata(handle, "lfm2.context_length", 4, 4096)
        session_token_shortconv_smoke.write_scalar_metadata(handle, "lfm2.embedding_length", 4, hidden)
        session_token_shortconv_smoke.write_scalar_metadata(handle, "lfm2.attention.head_count", 4, 16)
        session_token_shortconv_smoke.write_i32_array_metadata(
            handle, "lfm2.attention.head_count_kv", [8, 8]
        )
        session_token_shortconv_smoke.write_scalar_metadata(handle, "lfm2.shortconv.l_cache", 4, kernel)
        session_token_shortconv_smoke.write_scalar_metadata(handle, "tokenizer.ggml.model", 8, "gpt2")
        session_token_shortconv_smoke.write_scalar_metadata(handle, "tokenizer.ggml.type", 8, "bpe")
        session_token_shortconv_smoke.write_string_array_metadata(handle, "tokenizer.ggml.tokens", tokens)
        session_token_shortconv_smoke.write_string_array_metadata(handle, "tokenizer.ggml.merges", merges)
        session_token_shortconv_smoke.write_scalar_metadata(handle, "tokenizer.ggml.bos_token_id", 4, 0)
        session_token_shortconv_smoke.write_scalar_metadata(handle, "tokenizer.ggml.eos_token_id", 4, 1)
        session_token_shortconv_smoke.write_scalar_metadata(handle, "tokenizer.ggml.unk_token_id", 4, 0)
        session_token_shortconv_smoke.write_scalar_metadata(handle, "tokenizer.ggml.pad_token_id", 4, 3)
        session_token_shortconv_smoke.write_scalar_metadata(
            handle, "tokenizer.chat_template", 8, "{{ bos_token }}{{ messages }}"
        )

        offset = 0
        for name, ggml_type, dims, payload in tensors:
            session_token_shortconv_smoke.write_tensor_info(handle, name, ggml_type, dims, offset)
            offset += len(payload)

        session_token_shortconv_smoke.write_padding(handle, alignment)
        for _, _, _, payload in tensors:
            handle.write(payload)


def assert_payload(
    payload: dict,
    model: Path,
    repeat: int,
    state_mode: str,
    layer_start: int,
    layer_count: int,
    requested_layer_count: str,
    layer_count_source: str,
) -> None:
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == "cuda_session", "unexpected source")
    expect(
        payload["operation"] == "session_token_layer_sequence_pipeline_smoke",
        "unexpected operation",
    )
    expect(payload["session_prepared"] is True, "expected prepared session")
    expect(payload["session_layer_runner_ready"] is True, "expected session layer runner")
    expect(payload["layer_sequence_pipeline_ready"] is True, "expected sequence pipeline")
    expect(payload["layer_pipeline_ready"] is True, "expected compatibility pipeline ready")
    expect(numeric(payload, "per_layer_stage_count") == 3, "unexpected per-layer stage count")
    expect(
        numeric(payload, "layer_sequence_stage_count") == layer_count * 3 + 1,
        "unexpected sequence stage count",
    )
    expect(numeric(payload, "layer_pipeline_stage_count") == layer_count * 3 + 1, "bad compat stage")
    expect(numeric(payload, "model_block_count") == 2, "unexpected model block count")
    expect(payload["model_block_count_key"] == "lfm2.block_count", "bad block count key")
    expect(payload["model_block_count_ready"] is True, "expected block count readiness")
    expect(payload["requested_layer_count"] == requested_layer_count, "bad requested layer count")
    expect(numeric(payload, "resolved_layer_count") == layer_count, "bad resolved layer count")
    expect(payload["layer_count_source"] == layer_count_source, "bad layer count source")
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
    expect(layer_contracts["schema"] == "sequence_executable_range_v1", "bad contract schema")
    expect(
        layer_contracts["execution_contract_kind"] == "legacy_shortconv_ffn",
        "bad contract execution kind",
    )
    expect(numeric(layer_contracts, "model_block_count") == 2, "bad contract block count")
    expect(numeric(layer_contracts, "layer_start") == layer_start, "bad contract start")
    expect(layer_contracts["requested_layer_count"] == requested_layer_count, "bad contract request")
    expect(layer_contracts["layer_count_source"] == layer_count_source, "bad contract source")
    expect(numeric(layer_contracts, "scan_layer_count") == layer_count, "bad contract scan count")
    expect(
        numeric(layer_contracts, "scan_layer_end_exclusive") == layer_start + layer_count,
        "bad contract scan end",
    )
    expect(numeric(layer_contracts, "resolved_layer_count") == layer_count, "bad contract resolved")
    expect(
        numeric(layer_contracts, "resolved_layer_end_exclusive") == layer_start + layer_count,
        "bad contract resolved end",
    )
    expect(layer_contracts["layer_range_valid"] is True, "bad contract range")
    expect(numeric(layer_contracts, "executable_layer_count") == layer_count, "bad contract executable")
    expect(
        numeric(layer_contracts, "executable_layer_end_exclusive") == layer_start + layer_count,
        "bad contract executable end",
    )
    expect(layer_contracts["resolved_layer_range_ready"] is True, "bad contract resolved readiness")
    expect(layer_contracts["all_scanned_layers_executable"] is True, "bad contract scan readiness")
    expect(layer_contracts["first_unexecutable_layer_index"] is None, "bad contract blocked layer")
    expect(layer_contracts["first_unexecutable_layer_reason"] == "", "bad contract blocked reason")
    expect(numeric(layer_contracts, "layer_contract_count") == layer_count, "bad contract count")
    contract_layers = layer_contracts["layers"]
    expect(isinstance(contract_layers, list), "expected contract layers")
    expect(len(contract_layers) == layer_count, "bad contract layer length")
    for offset, contract in enumerate(contract_layers):
        expected_layer = layer_start + offset
        expect(numeric(contract, "layer_index") == expected_layer, "bad contract layer index")
        expect(
            contract["execution_contract_kind"] == "legacy_shortconv_ffn",
            "bad per-layer contract execution kind",
        )
        expect(contract["executable"] is True, "contract layer should be executable")
        expect(contract["reason"] == "", "contract layer should have no reason")
        expect(contract["binding_ready"] is True, "contract binding should be ready")
        expect(contract["hidden_size_ready"] is True, "contract hidden should be ready")
        expect(numeric(contract, "hidden_size") == 64, "bad contract hidden")
        expect(contract["has_attention"] is False, "fixture should have no attention")
        expect(contract["attention_shape_ready"] is True, "attention absence should be ready")
        expect(contract["has_shortconv"] is True, "fixture should have shortconv")
        expect(contract["shortconv_shape_ready"] is True, "shortconv contract should be ready")
        expect(numeric(contract, "shortconv_projection_size") == 192, "bad shortconv projection")
        expect(numeric(contract, "shortconv_channel_size") == 64, "bad shortconv channel")
        expect(numeric(contract, "shortconv_kernel_size") == 3, "bad shortconv kernel")
        expect(contract["has_ffn"] is True, "fixture should have FFN")
        expect(contract["ffn_shape_ready"] is True, "FFN contract should be ready")
        expect(numeric(contract, "ffn_intermediate_size") == 8, "bad contract intermediate")
    expect(numeric(payload, "layer_start") == layer_start, "unexpected layer start")
    expect(numeric(payload, "layer_count") == layer_count, "unexpected layer count")
    expect(
        numeric(payload, "layer_end_exclusive") == layer_start + layer_count,
        "unexpected layer end",
    )
    expect(
        payload["pipeline_layer_indices"] == list(range(layer_start, layer_start + layer_count)),
        "bad layer indices",
    )
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(payload["embedding_type"] == "Q5_K", "bad embedding type")
    expect(payload["output_type"] == "Q6_K", "bad output type")
    expect(numeric(payload, "hidden_size") == 64, "unexpected hidden")
    expect(numeric(payload, "vocab_size") == 16, "unexpected vocab")
    expect(numeric(payload, "shortconv_kernel_size") == 3, "unexpected shortconv kernel")
    expect(numeric(payload, "ffn_intermediate_size") == 8, "unexpected intermediate")
    expect(numeric(payload, "repeat") == repeat, "unexpected repeat")
    expect(payload["state_mode"] == state_mode, "unexpected state mode")
    expect(
        numeric(payload, "sequence_compute_layer_runs") == layer_count * repeat,
        "bad sequence layer runs",
    )
    nonnegative_number(payload, "sequence_compute_wall_ms")
    nonnegative_number(payload, "sequence_compute_average_wall_ms")
    nonnegative_number(payload, "sequence_compute_layers_per_second")
    nonnegative_number(payload, "shortconv_kernel_elapsed_ms_total")
    nonnegative_number(payload, "ffn_kernel_elapsed_ms_total")
    nonnegative_number(payload, "logits_matvec_kernel_elapsed_ms")
    nonnegative_number(payload, "sequence_kernel_elapsed_ms_total")
    expect(payload["layer_profile_schema"] == "sequence_pipeline_v1", "bad layer profile schema")
    expect(payload["layer_profile_scope"] == "last_sequence_result", "bad layer profile scope")
    expect(numeric(payload, "layer_profile_count") == layer_count, "bad layer profile count")
    profiles = payload["layer_profiles"]
    expect(isinstance(profiles, list), "expected layer profiles list")
    expect(len(profiles) == layer_count, "unexpected layer profiles length")
    profile_shortconv_ms = 0.0
    profile_ffn_ms = 0.0
    expected_profile_resets = repeat if state_mode == "reset" else 1
    for offset, profile in enumerate(profiles):
        expected_layer = layer_start + offset
        expect(numeric(profile, "layer_index") == expected_layer, "bad profile layer index")
        expect(numeric(profile, "stage_count") == 3, "bad profile stage count")
        shortconv_ms = nonnegative_number(profile, "shortconv_kernel_elapsed_ms")
        ffn_ms = nonnegative_number(profile, "ffn_kernel_elapsed_ms")
        layer_ms = nonnegative_number(profile, "layer_kernel_elapsed_ms")
        expect_close(layer_ms, shortconv_ms + ffn_ms, "bad profile layer kernel total")
        profile_shortconv_ms += shortconv_ms
        profile_ffn_ms += ffn_ms
        expect(numeric(profile, "workspace_planned_bytes") >= 0, "bad profile planned bytes")
        expect(numeric(profile, "workspace_allocated_bytes") >= 0, "bad profile allocated bytes")
        expect(numeric(profile, "workspace_max_buffer_bytes") >= 0, "bad profile max buffer")
        expect(
            numeric(profile, "state_reset_count") == expected_profile_resets,
            "bad profile reset count",
        )
    expect_close(
        profile_shortconv_ms,
        payload["shortconv_kernel_elapsed_ms_total"],
        "profile shortconv total mismatch",
    )
    expect_close(
        profile_ffn_ms,
        payload["ffn_kernel_elapsed_ms_total"],
        "profile ffn total mismatch",
    )
    expect(numeric(payload, "logits_output_count") == 4, "unexpected logits count")
    expect(payload["input_source"] == "prompt_embedding_then_layer_residual", "bad input source")
    expect(numeric(payload, "runner_cached_executor_count") == layer_count * 2, "bad cache size")
    expect(numeric(payload, "runner_executor_create_count") == layer_count * 2, "bad create count")
    expect(
        numeric(payload, "runner_executor_hit_count") >= max(0, (repeat - 1) * layer_count * 2),
        "bad hit count",
    )
    expected_resets = layer_count * repeat if state_mode == "reset" else layer_count
    expect(numeric(payload, "state_reset_count") == expected_resets, "unexpected reset count")
    expect(numeric(payload, "workspace_allocation_count") == layer_count * 2, "bad workspaces")
    expect(numeric(payload, "final_hidden_mismatch_count") == 0, "hidden parity failed")
    expect(numeric(payload, "logits_mismatch_count") == 0, "logits parity failed")
    expect(numeric(payload, "mismatch_count") == 0, "expected full parity")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["inference_ready"] is False, "must not claim inference")


def main():
    if len(sys.argv) < 3:
        print(
            "usage: session_token_layer_sequence_pipeline_smoke.py <cubulate> <model.gguf> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    write_session_token_layer_sequence_pipeline_fixture(model)

    def base_for(layer_start: int):
        return [
            binary,
            "cuda-session-token-layer-sequence-pipeline-smoke",
            str(model),
            *extra_args,
            "--layer-start",
            str(layer_start),
            "--prompt-token-index",
            "1",
            "--logits-limit",
            "4",
        ]

    base = base_for(0)
    rc, single_layer = run_json([*base, "--layer-count", "1"])
    expect(rc == 0, "single-layer sequence pipeline should pass")
    assert_payload(
        single_layer,
        model,
        repeat=1,
        state_mode="reset",
        layer_start=0,
        layer_count=1,
        requested_layer_count="1",
        layer_count_source="cli",
    )

    rc, two_layer = run_json([*base, "--layer-count", "2"])
    expect(rc == 0, "two-layer sequence pipeline should pass")
    assert_payload(
        two_layer,
        model,
        repeat=1,
        state_mode="reset",
        layer_start=0,
        layer_count=2,
        requested_layer_count="2",
        layer_count_source="cli",
    )

    rc, auto_all = run_json([*base, "--layer-count", "auto"])
    expect(rc == 0, "auto sequence pipeline should pass")
    assert_payload(
        auto_all,
        model,
        repeat=1,
        state_mode="reset",
        layer_start=0,
        layer_count=2,
        requested_layer_count="auto",
        layer_count_source="model_metadata",
    )

    rc, ready_all = run_json([*base, "--layer-count", "ready"])
    expect(rc == 0, "ready sequence pipeline should pass")
    assert_payload(
        ready_all,
        model,
        repeat=1,
        state_mode="reset",
        layer_start=0,
        layer_count=2,
        requested_layer_count="ready",
        layer_count_source="runtime_contract",
    )

    rc, auto_tail = run_json([*base_for(1), "--layer-count", "auto"])
    expect(rc == 0, "auto tail sequence pipeline should pass")
    assert_payload(
        auto_tail,
        model,
        repeat=1,
        state_mode="reset",
        layer_start=1,
        layer_count=1,
        requested_layer_count="auto",
        layer_count_source="model_metadata",
    )

    rc, ready_tail = run_json([*base_for(1), "--layer-count", "ready"])
    expect(rc == 0, "ready tail sequence pipeline should pass")
    assert_payload(
        ready_tail,
        model,
        repeat=1,
        state_mode="reset",
        layer_start=1,
        layer_count=1,
        requested_layer_count="ready",
        layer_count_source="runtime_contract",
    )

    rc, rolling = run_json([*base, "--layer-count", "2", "--repeat", "3", "--state-mode", "rolling"])
    expect(rc == 0, "rolling two-layer sequence pipeline should pass")
    assert_payload(
        rolling,
        model,
        repeat=3,
        state_mode="rolling",
        layer_start=0,
        layer_count=2,
        requested_layer_count="2",
        layer_count_source="cli",
    )

    rc, reset = run_json([*base, "--layer-count", "2", "--repeat", "2", "--state-mode", "reset"])
    expect(rc == 0, "reset two-layer sequence pipeline should pass")
    assert_payload(
        reset,
        model,
        repeat=2,
        state_mode="reset",
        layer_start=0,
        layer_count=2,
        requested_layer_count="2",
        layer_count_source="cli",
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

    bad_limit = run_failure(
        [
            binary,
            "cuda-session-token-layer-sequence-pipeline-smoke",
            str(model),
            *extra_args,
            "--layer-start",
            "0",
            "--prompt-token-index",
            "1",
            "--layer-count",
            "1",
            "--logits-limit",
            "0",
        ]
    )
    expect(bad_limit.returncode != 0, "bad logits limit should fail")
    expect("logits-limit" in bad_limit.stderr, "unexpected logits-limit error")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"session token layer sequence pipeline smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
