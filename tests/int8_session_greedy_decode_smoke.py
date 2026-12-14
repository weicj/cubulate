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


def numeric(payload: dict, field: str) -> int:
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return int(value)
    raise AssertionError(f"expected numeric field {field}")


def run_json(command: list[str]) -> dict:
    completed = subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return json.loads(completed.stdout)


def run_failure(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def assert_step(
    step: dict,
    *,
    step_index: int,
    token_index: int,
    input_token_id: int,
    next_token_id: int,
    visible_context_length: int,
    score_nonzero_count: int,
    weight_nonuniform_count: int,
    stop_triggered: bool,
) -> None:
    expect(numeric(step, "step_index") == step_index, "unexpected step index")
    expect(numeric(step, "token_index") == token_index, "unexpected token index")
    expect(numeric(step, "input_token_id") == input_token_id, "unexpected input token id")
    expect(numeric(step, "next_token_id") == next_token_id, "unexpected next token id")
    expect(numeric(step, "top_logit_index") == next_token_id, "unexpected top logit index")
    expect(
        numeric(step, "visible_context_length") == visible_context_length,
        "unexpected visible context length",
    )
    expect(
        numeric(step, "score_nonzero_count") == score_nonzero_count,
        "unexpected score nonzero count",
    )
    expect(
        numeric(step, "weight_nonuniform_count") == weight_nonuniform_count,
        "unexpected weight nonuniform count",
    )
    expect(step["standard_block_ready"] is True, "expected standard block readiness")
    expect(step["runtime_logits_ready"] is True, "expected runtime logits readiness")
    expect(step["stop_triggered"] is stop_triggered, "unexpected stop trigger state")
    expect(numeric(step, "mismatch_count") == 0, "expected zero mismatch")


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: int8_session_greedy_decode_smoke.py <cubulate> <fixture.gguf> [extra args...]",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    int8_session_token_standard_block_logits_smoke.write_fixture(fixture, score_active=True)

    base_command = [
        str(binary),
        "int8-session-greedy-decode-smoke",
        str(fixture),
        *extra_args,
        "--prompt",
        "hello",
        "--add-bos",
        "--add-eos",
        "--layer",
        "0",
        "--context-length",
        "4",
        "--prompt-token-index",
        "1",
        "--max-new-tokens",
        "2",
    ]

    payload = run_json(base_command)
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["source"] == "cpu_reference", "unexpected source")
    expect(payload["operation"] == "int8_session_greedy_decode_smoke", "unexpected operation")
    expect(payload["execution_format"] == "ExecW8A8RowwiseSymmetric", "unexpected format")
    expect(payload["token_ids"] == [0, 9, 1], "unexpected token ids")
    expect(payload["prefill_token_ids"] == [0, 9], "unexpected prefill token ids")
    expect(numeric(payload, "token_count") == 3, "unexpected token count")
    expect(numeric(payload, "prefill_token_count") == 2, "unexpected prefill token count")
    expect(numeric(payload, "prompt_token_index") == 1, "unexpected prompt token index")
    expect(numeric(payload, "initial_token_id") == 9, "unexpected initial token id")
    expect(numeric(payload, "context_length") == 4, "unexpected context length")
    expect(numeric(payload, "final_visible_context_length") == 4, "unexpected final context")
    expect(numeric(payload, "max_new_tokens") == 2, "unexpected max new tokens")
    expect(numeric(payload, "model_read_count") == 1, "expected a single model read")
    expect(
        numeric(payload, "int8_weight_cache_hit_count") == 0,
        "unexpected int8 cache hit count",
    )
    expect(
        numeric(payload, "int8_weight_cache_miss_count") == 9,
        "unexpected int8 cache miss count",
    )
    expect(
        numeric(payload, "f32_tensor_cache_hit_count") == 0,
        "unexpected f32 cache hit count",
    )
    expect(
        numeric(payload, "f32_tensor_cache_miss_count") == 2,
        "unexpected f32 cache miss count",
    )
    expect(
        numeric(payload, "kv_plan_cache_hit_count") == 0,
        "unexpected kv-plan cache hit count",
    )
    expect(
        numeric(payload, "kv_plan_cache_miss_count") == 1,
        "unexpected kv-plan cache miss count",
    )
    expect(
        numeric(payload, "encoded_tensor_read_count") == 11,
        "unexpected encoded tensor read count",
    )
    expect(
        numeric(payload, "encoded_tensor_bytes_read_total") > 0,
        "expected non-zero encoded tensor bytes read",
    )
    expect(
        numeric(payload, "cached_int8_weight_tensor_count") == 9,
        "unexpected cached int8 tensor count",
    )
    expect(
        numeric(payload, "cached_f32_tensor_count") == 2,
        "unexpected cached f32 tensor count",
    )
    expect(
        numeric(payload, "cached_kv_plan_count") == 1,
        "unexpected cached kv-plan count",
    )
    expect(payload["generated_token_ids"] == [0, 0], "unexpected generated token ids")
    expect(numeric(payload, "generated_token_count") == 2, "unexpected generated token count")
    expect(numeric(payload, "step_count") == 2, "unexpected step count")
    expect(payload["stop_token_ids"] == [1], "unexpected default stop token ids")
    expect(payload["stop_token_sequences"] == [], "unexpected stop token sequences")
    expect(payload["stop_reason"] == "max_new_tokens", "unexpected stop reason")
    expect(payload["stopped_early"] is False, "should not stop early")
    expect(payload["stop_token_id"] is None, "unexpected stop token id")
    expect(payload["stop_token_sequence"] == [], "unexpected stop token sequence")
    expect(payload["stop_step_index"] is None, "unexpected stop step index")
    expect(payload["generated_token_pieces"] == ["<s>", "<s>"], "unexpected generated pieces")
    expect(payload["generated_text_ready"] is True, "expected generated text")
    expect(payload["generated_text"] == "", "special tokens should be trimmed from text")
    expect(payload["generated_text_decoding_kind"] == "preliminary_token_text", "unexpected decode kind")
    expect(payload["generated_text_preliminary"] is True, "expected preliminary decode")
    expect(
        numeric(payload, "generated_text_skipped_special_token_count") == 2,
        "unexpected skipped special token count",
    )
    expect(payload["generated_text_error"] is None, "unexpected generated text error")
    expect(numeric(payload, "prefill_step_count") == 2, "unexpected prefill step count")
    expect(
        numeric(payload, "prefill_score_active_step_count") == 2,
        "unexpected prefill score-active count",
    )
    expect(
        payload["prefill_score_nonzero_counts"] == [4, 8],
        "unexpected prefill score nonzero counts",
    )
    expect(
        payload["prefill_weight_nonuniform_counts"] == [0, 8],
        "unexpected prefill weight nonuniform counts",
    )
    expect(
        payload["prefill_attention_output_nonzero_counts"] == [16, 16],
        "unexpected prefill attention output counts",
    )
    expect(
        numeric(payload, "prefill_key_cache_value_count") == 16,
        "unexpected prefill key cache size",
    )
    expect(
        numeric(payload, "prefill_value_cache_value_count") == 16,
        "unexpected prefill value cache size",
    )
    expect(numeric(payload, "prefill_mismatch_count") == 0, "prefill parity failed")
    expect(
        numeric(payload, "decode_score_active_step_count") == 2,
        "unexpected decode score-active count",
    )
    expect(
        payload["decode_score_nonzero_counts"] == [8, 12],
        "unexpected decode score nonzero counts",
    )
    expect(
        payload["decode_weight_nonuniform_counts"] == [8, 12],
        "unexpected decode weight nonuniform counts",
    )
    expect(
        payload["decode_attention_output_nonzero_counts"] == [16, 16],
        "unexpected decode attention output counts",
    )
    expect(numeric(payload, "decode_mismatch_count") == 0, "decode parity failed")
    expect(numeric(payload, "mismatch_count") == 0, "expected zero mismatch")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["inference_ready"] is False, "must not claim inference")

    steps = payload["steps"]
    expect(isinstance(steps, list) and len(steps) == 2, "unexpected steps")
    assert_step(
        steps[0],
        step_index=0,
        token_index=1,
        input_token_id=9,
        next_token_id=0,
        visible_context_length=2,
        score_nonzero_count=8,
        weight_nonuniform_count=8,
        stop_triggered=False,
    )
    assert_step(
        steps[1],
        step_index=1,
        token_index=2,
        input_token_id=0,
        next_token_id=0,
        visible_context_length=3,
        score_nonzero_count=12,
        weight_nonuniform_count=12,
        stop_triggered=False,
    )

    stop_token_payload = run_json(base_command + ["--stop-token-id", "0"])
    expect(stop_token_payload["generated_token_ids"] == [0], "unexpected stopped token ids")
    expect(numeric(stop_token_payload, "generated_token_count") == 1, "unexpected stopped token count")
    expect(numeric(stop_token_payload, "step_count") == 1, "unexpected stopped step count")
    expect(stop_token_payload["stop_token_ids"] == [0, 1], "unexpected merged stop token ids")
    expect(stop_token_payload["stop_reason"] == "stop_token", "unexpected stop-token reason")
    expect(stop_token_payload["stopped_early"] is True, "stop-token case should stop early")
    expect(stop_token_payload["stop_token_id"] == 0, "unexpected stop token id")
    expect(stop_token_payload["stop_token_sequence"] == [0], "unexpected stop token sequence")
    expect(stop_token_payload["stop_step_index"] == 0, "unexpected stop step index")
    expect(
        numeric(stop_token_payload, "generated_text_skipped_special_token_count") == 0,
        "trimmed stop token should not count as rendered special token",
    )
    expect(stop_token_payload["steps"][0]["stop_triggered"] is True, "expected stop trigger")

    stop_sequence_payload = run_json(base_command + ["--stop-token-sequence", "0,0", "--no-eos-stop"])
    expect(stop_sequence_payload["generated_token_ids"] == [0, 0], "unexpected stop-sequence tokens")
    expect(
        stop_sequence_payload["stop_token_ids"] == [],
        "stop-sequence case should disable default EOS stop when requested",
    )
    expect(
        stop_sequence_payload["stop_token_sequences"] == [[0, 0]],
        "unexpected stop token sequences",
    )
    expect(stop_sequence_payload["stop_reason"] == "stop_token", "unexpected stop-sequence reason")
    expect(stop_sequence_payload["stopped_early"] is False, "sequence stop at final step is not early")
    expect(stop_sequence_payload["stop_token_id"] == 0, "unexpected stop-sequence token id")
    expect(
        stop_sequence_payload["stop_token_sequence"] == [0, 0],
        "unexpected matched stop sequence",
    )
    expect(stop_sequence_payload["stop_step_index"] == 1, "unexpected stop-sequence step index")
    expect(
        numeric(stop_sequence_payload, "generated_text_skipped_special_token_count") == 0,
        "trimmed stop sequence should not count as rendered special tokens",
    )
    expect(stop_sequence_payload["steps"][1]["stop_triggered"] is True, "expected sequence stop trigger")

    invalid = run_failure(
        [
            str(binary),
            "int8-session-greedy-decode-smoke",
            str(fixture),
            *extra_args,
            "--prompt",
            "hello",
            "--add-bos",
            "--add-eos",
            "--layer",
            "0",
            "--context-length",
            "3",
            "--prompt-token-index",
            "1",
            "--max-new-tokens",
            "2",
        ]
    )
    expect(invalid.returncode != 0, "undersized context should fail")
    expect(
        "prefill token count + max_new_tokens exceeds context length" in invalid.stderr,
        "unexpected undersized-context error",
    )

    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"int8 session greedy decode smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
