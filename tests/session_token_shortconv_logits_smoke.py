#!/usr/bin/env python3
import json
import struct
import subprocess
import sys
from pathlib import Path

import cuda_linear_smoke
import session_token_shortconv_smoke


def write_session_token_shortconv_logits_fixture(path: Path) -> None:
    hidden = 64
    kernel = 3
    vocab = 16
    tokens = ["<s>", "</s>", "h", "e", "l", "o", "he", "hel", "hell", "hello", "\u0120"]
    merges = ["h e", "he l", "hel l", "hell o"]
    conv_values = [
        ((channel + 1) * (slot + 1)) * 0.03125
        for channel in range(hidden)
        for slot in range(kernel)
    ]
    tensors = [
        ("token_embd.weight", 13, [hidden, vocab], cuda_linear_smoke.q5_k_sample_block() * 4),
        (
            "blk.0.shortconv.in_proj.weight",
            13,
            [hidden, hidden * 3],
            cuda_linear_smoke.q5_k_sample_block() * 48,
        ),
        (
            "blk.0.shortconv.conv.weight",
            0,
            [kernel, hidden],
            session_token_shortconv_smoke.f32_payload(conv_values),
        ),
        (
            "blk.0.shortconv.out_proj.weight",
            13,
            [hidden, hidden],
            cuda_linear_smoke.q5_k_sample_block() * 16,
        ),
        ("output.weight", 14, [hidden, vocab], cuda_linear_smoke.q6_k_sample_block() * 4),
    ]

    alignment = 64
    metadata_count = 18
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<IQQ", 3, len(tensors), metadata_count))
        session_token_shortconv_smoke.write_scalar_metadata(handle, "general.architecture", 8, "lfm2")
        session_token_shortconv_smoke.write_scalar_metadata(handle, "general.alignment", 4, alignment)
        session_token_shortconv_smoke.write_scalar_metadata(handle, "general.context_length", 4, 4096)
        session_token_shortconv_smoke.write_scalar_metadata(handle, "lfm2.block_count", 4, 1)
        session_token_shortconv_smoke.write_scalar_metadata(handle, "lfm2.context_length", 4, 4096)
        session_token_shortconv_smoke.write_scalar_metadata(handle, "lfm2.embedding_length", 4, hidden)
        session_token_shortconv_smoke.write_scalar_metadata(handle, "lfm2.attention.head_count", 4, 16)
        session_token_shortconv_smoke.write_i32_array_metadata(handle, "lfm2.attention.head_count_kv", [8])
        session_token_shortconv_smoke.write_scalar_metadata(handle, "lfm2.shortconv.l_cache", 4, kernel)
        session_token_shortconv_smoke.write_scalar_metadata(handle, "tokenizer.ggml.model", 8, "gpt2")
        session_token_shortconv_smoke.write_scalar_metadata(handle, "tokenizer.ggml.type", 8, "bpe")
        session_token_shortconv_smoke.write_string_array_metadata(
            handle, "tokenizer.ggml.tokens", tokens
        )
        session_token_shortconv_smoke.write_string_array_metadata(
            handle, "tokenizer.ggml.merges", merges
        )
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


def expect(condition, message):
    if not condition:
        raise RuntimeError(message)


def numeric(payload, field):
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return int(value)
    raise RuntimeError(f"expected numeric {field}")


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


def assert_payload(payload: dict, model: Path, repeat: int, state_mode: str, logits_limit: int) -> None:
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == "cuda_session", "unexpected source")
    expect(payload["operation"] == "session_token_shortconv_logits_smoke", "unexpected operation")
    expect(payload["session_prepared"] is True, "expected prepared session")
    expect(payload["session_layer_runner_ready"] is True, "expected session layer runner")
    expect(payload["runtime_logits_ready"] is True, "expected logits runtime")
    expect(payload["orientation"] == "rows=dimensions[1],cols=dimensions[0]", "bad orientation")
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(payload["architecture"] == "lfm2", "unexpected architecture")
    expect(numeric(payload, "prompt_bytes") == 5, "unexpected prompt bytes")
    expect(payload["token_ids"] == [0, 9, 1], "unexpected token ids")
    expect(numeric(payload, "token_count") == 3, "unexpected token count")
    expect(numeric(payload, "prompt_token_index") == 1, "unexpected prompt token index")
    expect(numeric(payload, "prompt_token_id") == 9, "unexpected prompt token id")
    expect(payload["encoding_kind"] == "preliminary_byte_bpe", "unexpected encoding kind")
    expect(payload["encoding_preliminary"] is True, "expected preliminary encoding")
    expect(numeric(payload, "kv_layer_count") == 1, "unexpected KV layer count")
    expect(numeric(payload, "kv_bytes_total") == 16384, "unexpected KV bytes")
    expect(payload["embedding_tensor_name"] == "token_embd.weight", "bad embedding tensor")
    expect(payload["embedding_type"] == "Q5_K", "bad embedding type")
    expect(numeric(payload, "embedding_ggml_type") == 13, "bad embedding ggml type")
    expect(payload["embedding_dimensions"] == [64, 16], "bad embedding dims")
    expect(numeric(payload, "embedding_required_encoded_bytes") == 704, "bad embedding bytes")
    expect(numeric(payload, "repeat") == repeat, "unexpected repeat")
    expect(payload["state_mode"] == state_mode, "unexpected state mode")
    expect(payload["has_shortconv"] is True, "expected shortconv")
    expect(payload["shortconv_shape_ready"] is True, "expected shortconv shape")
    expect(numeric(payload, "hidden_size") == 64, "unexpected hidden")
    expect(numeric(payload, "vocab_size") == 16, "unexpected vocab")
    expect(numeric(payload, "shortconv_kernel_size") == 3, "unexpected shortconv kernel")
    expect(numeric(payload, "shortconv_projection_size") == 192, "unexpected shortconv projection")
    expect(numeric(payload, "shortconv_channel_size") == 64, "unexpected shortconv channel")
    expect(numeric(payload, "shortconv_state_size") == 192, "unexpected shortconv state")
    expect(payload["output_tensor_name"] == "output.weight", "unexpected output tensor")
    expect(payload["output_type"] == "Q6_K", "unexpected output type")
    expect(numeric(payload, "output_ggml_type") == 14, "unexpected output ggml type")
    expect(payload["output_dimensions"] == [64, 16], "unexpected output dimensions")
    expect(numeric(payload, "output_required_encoded_bytes") == 840, "bad output bytes")
    expect(numeric(payload, "logits_rows") == 16, "unexpected logits rows")
    expect(numeric(payload, "logits_output_count") == logits_limit, "unexpected logits output count")
    expect(numeric(payload, "logits_output_bytes") == logits_limit * 4, "bad logits bytes")
    expect(payload["workspace_reuse_enabled"] is True, "expected workspace reuse")
    expect(numeric(payload, "workspace_allocation_count") == 1, "workspace should allocate once")
    expect(payload["projection_workspace_buffer_name"] == "shortconv_projection", "bad projection ws")
    expect(payload["state_workspace_buffer_name"] == "shortconv_state", "bad state ws")
    expect(payload["conv_output_workspace_buffer_name"] == "shortconv_output", "bad conv ws")
    expect(payload["output_workspace_buffer_name"] == "residual", "bad output ws")
    expect(numeric(payload, "projection_output_bytes") == 768, "bad projection output bytes")
    expect(numeric(payload, "conv_output_bytes") == 256, "bad conv output bytes")
    expect(numeric(payload, "shortconv_output_count") == 64, "bad shortconv output count")
    expect(numeric(payload, "shortconv_output_bytes") == 256, "bad shortconv output bytes")
    expect(
        numeric(payload, "runner_executor_hit_count") == max(0, repeat - 1),
        "unexpected runner executor hit count",
    )
    expect(numeric(payload, "runner_cached_executor_count") == 1, "unexpected cached executor count")
    expect(numeric(payload, "runner_executor_create_count") == 1, "unexpected executor create count")
    expected_resets = repeat if state_mode == "reset" else 1
    expect(numeric(payload, "state_reset_count") == expected_resets, "unexpected state reset count")
    expect(payload["input_mismatch_count"] == 0, "input parity failed")
    expect(payload["projection_mismatch_count"] == 0, "projection parity failed")
    expect(payload["state_mismatch_count"] == 0, "state parity failed")
    expect(payload["conv_mismatch_count"] == 0, "conv parity failed")
    expect(payload["shortconv_output_mismatch_count"] == 0, "shortconv output parity failed")
    expect(payload["logits_mismatch_count"] == 0, "logits parity failed")
    expect(payload["input_max_abs_error"] <= 0.0001, "input error too high")
    expect(payload["projection_max_abs_error"] <= 0.0001, "projection error too high")
    expect(payload["state_max_abs_error"] <= 0.0001, "state error too high")
    expect(payload["conv_max_abs_error"] <= 0.0001, "conv error too high")
    expect(payload["shortconv_output_max_abs_error"] <= 0.0001, "shortconv output error too high")
    expect(payload["logits_max_abs_error"] <= 0.001, "logits error too high")
    expect(payload["mismatch_count"] == 0, "expected full parity")
    expect(payload["max_abs_error"] <= 0.001, "max error too high")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["inference_ready"] is False, "must not claim inference")


def main():
    if len(sys.argv) < 3:
        print(
            "usage: session_token_shortconv_logits_smoke.py <cubulate> <model.gguf> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    write_session_token_shortconv_logits_fixture(model)

    base = [
        binary,
        "cuda-session-token-shortconv-logits-smoke",
        str(model),
        *extra_args,
        "--layer",
        "0",
        "--prompt-token-index",
        "1",
    ]
    rc, single = run_json([*base, "--logits-limit", "4"])
    expect(rc == 0, "single session token shortconv logits smoke should pass")
    assert_payload(single, model, repeat=1, state_mode="reset", logits_limit=4)

    rc, rolling = run_json([*base, "--logits-limit", "4", "--repeat", "4", "--state-mode", "rolling"])
    expect(rc == 0, "rolling session token shortconv logits smoke should pass")
    assert_payload(rolling, model, repeat=4, state_mode="rolling", logits_limit=4)

    rc, reset = run_json([*base, "--logits-limit", "4", "--repeat", "2", "--state-mode", "reset"])
    expect(rc == 0, "reset session token shortconv logits smoke should pass")
    assert_payload(reset, model, repeat=2, state_mode="reset", logits_limit=4)

    bad_repeat = run_failure([*base, "--logits-limit", "4", "--repeat", "0"])
    expect(bad_repeat.returncode != 0, "bad repeat should fail")
    expect("repeat" in bad_repeat.stderr, "unexpected repeat error")

    bad_limit = run_failure([*base, "--logits-limit", "0"])
    expect(bad_limit.returncode != 0, "bad logits limit should fail")
    expect("logits-limit" in bad_limit.stderr, "unexpected logits-limit error")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"session token shortconv logits smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
