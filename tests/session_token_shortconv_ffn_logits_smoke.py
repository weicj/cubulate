#!/usr/bin/env python3
import json
import struct
import subprocess
import sys
from pathlib import Path

import cuda_linear_smoke
import session_token_ffn_block_smoke
import session_token_shortconv_smoke


def write_session_token_shortconv_ffn_logits_fixture(path: Path) -> None:
    hidden = 64
    kernel = 3
    vocab = 16
    intermediate = 8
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
        (
            "blk.0.ffn_norm.weight",
            0,
            [hidden],
            session_token_ffn_block_smoke.f32_payload(
                [1.0 + (i % 7) * 0.03125 for i in range(hidden)]
            ),
        ),
        (
            "blk.0.ffn_gate.weight",
            13,
            [hidden, intermediate],
            cuda_linear_smoke.q5_k_sample_block() * 2,
        ),
        (
            "blk.0.ffn_up.weight",
            14,
            [hidden, intermediate],
            cuda_linear_smoke.q6_k_sample_block() * 2,
        ),
        (
            "blk.0.ffn_down.weight",
            12,
            [intermediate, hidden],
            cuda_linear_smoke.q4_k_sample_block() * 2,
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
    expect(payload["operation"] == "session_token_shortconv_ffn_logits_smoke", "unexpected operation")
    expect(payload["session_prepared"] is True, "expected prepared session")
    expect(payload["session_layer_runner_ready"] is True, "expected session layer runner")
    expect(payload["runtime_logits_ready"] is True, "expected logits runtime")
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(payload["embedding_type"] == "Q5_K", "bad embedding type")
    expect(payload["output_type"] == "Q6_K", "bad output type")
    expect(numeric(payload, "hidden_size") == 64, "unexpected hidden")
    expect(numeric(payload, "vocab_size") == 16, "unexpected vocab")
    expect(numeric(payload, "shortconv_kernel_size") == 3, "unexpected shortconv kernel")
    expect(numeric(payload, "ffn_intermediate_size") == 8, "unexpected intermediate")
    expect(numeric(payload, "repeat") == repeat, "unexpected repeat")
    expect(payload["state_mode"] == state_mode, "unexpected state mode")
    expect(numeric(payload, "logits_output_count") == logits_limit, "unexpected logits count")
    expect(payload["shortconv_output_mismatch_count"] == 0, "shortconv parity failed")
    expect(payload["residual_mismatch_count"] == 0, "ffn residual parity failed")
    expect(payload["logits_mismatch_count"] == 0, "logits parity failed")
    expect(payload["mismatch_count"] == 0, "expected full parity")
    expect(numeric(payload, "runner_cached_executor_count") == 2, "expected shortconv+ffn cache")
    expect(numeric(payload, "runner_executor_create_count") == 2, "expected two executor creates")
    expect(
        numeric(payload, "runner_executor_hit_count") >= max(0, (repeat - 1) * 2),
        "unexpected runner hit count",
    )
    expected_resets = repeat if state_mode == "reset" else 1
    expect(numeric(payload, "state_reset_count") == expected_resets, "unexpected state reset count")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["inference_ready"] is False, "must not claim inference")


def main():
    if len(sys.argv) < 3:
        print(
            "usage: session_token_shortconv_ffn_logits_smoke.py <cubulate> <model.gguf> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    write_session_token_shortconv_ffn_logits_fixture(model)

    base = [
        binary,
        "cuda-session-token-shortconv-ffn-logits-smoke",
        str(model),
        *extra_args,
        "--layer",
        "0",
        "--prompt-token-index",
        "1",
    ]
    rc, single = run_json([*base, "--logits-limit", "4"])
    expect(rc == 0, "single session token shortconv FFN logits smoke should pass")
    assert_payload(single, model, repeat=1, state_mode="reset", logits_limit=4)

    rc, rolling = run_json([*base, "--logits-limit", "4", "--repeat", "4", "--state-mode", "rolling"])
    expect(rc == 0, "rolling session token shortconv FFN logits smoke should pass")
    assert_payload(rolling, model, repeat=4, state_mode="rolling", logits_limit=4)

    rc, reset = run_json([*base, "--logits-limit", "4", "--repeat", "2", "--state-mode", "reset"])
    expect(rc == 0, "reset session token shortconv FFN logits smoke should pass")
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
        print(f"session token shortconv FFN logits smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
