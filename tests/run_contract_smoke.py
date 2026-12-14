#!/usr/bin/env python3
import json
import subprocess
import sys
from pathlib import Path

from session_token_standard_block_logits_smoke import (
    write_session_token_standard_block_logits_fixture,
)


def run(command):
    return subprocess.run(command, text=True, capture_output=True, check=False)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def cuda_enabled(cubulate: Path) -> bool:
    probe = run([str(cubulate), "cuda-session-greedy-decode"])
    return not (
        probe.returncode == 3 and "built without CUDA support" in probe.stderr
    )


def cpu_contract(cubulate: Path, fixture: Path) -> None:
    missing_prompt = run([str(cubulate), "run", str(fixture)])
    require(missing_prompt.returncode == 2, "run without prompt should fail with usage error")
    require("-p|--prompt" in missing_prompt.stderr, missing_prompt.stderr)

    empty_prompt = run([str(cubulate), "run", str(fixture), "-p", ""])
    require(empty_prompt.returncode == 2, "run with empty prompt should fail with usage error")
    require("non-empty prompt" in empty_prompt.stderr, empty_prompt.stderr)

    text_contract = run([str(cubulate), "run", str(fixture), "-p", "hello"])
    require(text_contract.returncode == 3, "encode contract should fail until inference exists")
    require("prompt encoded with preliminary tokenizer" in text_contract.stderr, text_contract.stderr)
    require(
        "token inference is not implemented" in text_contract.stderr,
        text_contract.stderr,
    )
    require("prompt_bytes: 5" in text_contract.stderr, text_contract.stderr)
    require("tokenizer_tokens_loaded: 26" in text_contract.stderr, text_contract.stderr)
    require("tokenizer_merges_loaded: 4" in text_contract.stderr, text_contract.stderr)
    require("encoding_ready: true" in text_contract.stderr, text_contract.stderr)
    require("encoding_kind: preliminary_byte_bpe" in text_contract.stderr, text_contract.stderr)
    require("encoding_preliminary: true" in text_contract.stderr, text_contract.stderr)
    require("token_count: 1" in text_contract.stderr, text_contract.stderr)
    require("token_ids: 9" in text_contract.stderr, text_contract.stderr)

    json_contract = run([str(cubulate), "run", str(fixture), "--prompt", "hello", "--json"])
    require(json_contract.returncode == 3, "JSON encode contract should fail until inference exists")
    payload = json.loads(json_contract.stdout)
    require(payload["prompt_contract_accepted"] is True, json_contract.stdout)
    require(payload["prompt_bytes"] == 5, json_contract.stdout)
    require(payload["tokenizer_metadata_present"] is True, json_contract.stdout)
    require(payload["tokenizer_tokens_loaded"] == 26, json_contract.stdout)
    require(payload["tokenizer_merges_loaded"] == 4, json_contract.stdout)
    require(payload["encoding_ready"] is True, json_contract.stdout)
    require(payload["encoding_kind"] == "preliminary_byte_bpe", json_contract.stdout)
    require(payload["encoding_preliminary"] is True, json_contract.stdout)
    require(payload["token_count"] == 1, json_contract.stdout)
    require(payload["token_ids"] == [9], json_contract.stdout)
    require(payload["token_pieces"] == ["hello"], json_contract.stdout)
    require(payload["inference_ready"] is False, json_contract.stdout)
    require("token inference is not implemented" in payload["error"], json_contract.stdout)

    json_with_specials = run(
        [str(cubulate), "run", str(fixture), "--prompt", "hello", "--json", "--add-bos", "--add-eos"]
    )
    require(
        json_with_specials.returncode == 3,
        "JSON prompt with special tokens should fail until inference exists",
    )
    special_payload = json.loads(json_with_specials.stdout)
    require(special_payload["token_ids"] == [0, 9, 1], json_with_specials.stdout)
    require(special_payload["token_count"] == 3, json_with_specials.stdout)

    json_text_prompt = run([str(cubulate), "run", str(fixture), "--prompt", "--json"])
    require(
        json_text_prompt.returncode == 1,
        "prompt text equal to --json should fail only because the preliminary fixture tokenizer cannot encode it",
    )
    require("could not map prompt piece" in json_text_prompt.stderr, json_text_prompt.stderr)
    require(json_text_prompt.stdout == "", json_text_prompt.stdout)


def cuda_contract(cubulate: Path, fixture: Path) -> None:
    cuda_fixture = fixture.with_name(f"{fixture.stem}_run_cuda{fixture.suffix}")
    write_session_token_standard_block_logits_fixture(cuda_fixture)

    base_common = [
        str(cubulate),
        "run",
        str(cuda_fixture),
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

    missing_prompt = run(base_common)
    require(missing_prompt.returncode == 2, "run without prompt should fail with usage error")
    require("-p|--prompt" in missing_prompt.stderr, missing_prompt.stderr)

    empty_prompt = run([*base_common, "-p", ""])
    require(empty_prompt.returncode == 2, "run with empty prompt should fail with usage error")
    require("non-empty prompt" in empty_prompt.stderr, empty_prompt.stderr)

    default_text_run = run([*base_common, "-p", "hello"])
    require(default_text_run.returncode == 0, default_text_run.stderr)
    require("decode_ready: true" in default_text_run.stdout, default_text_run.stdout)
    require("bytes_per_element: 2" in default_text_run.stdout, default_text_run.stdout)
    require("kv_bytes_total: 128" in default_text_run.stdout, default_text_run.stdout)
    require("kv_cache_precision: f16" in default_text_run.stdout, default_text_run.stdout)
    require(default_text_run.stderr == "", default_text_run.stderr)

    default_json_run = run([*base_common, "--prompt", "hello", "--json"])
    require(default_json_run.returncode == 0, default_json_run.stderr)
    default_payload = json.loads(default_json_run.stdout)
    require(default_payload["decode_ready"] is True, default_json_run.stdout)
    require(default_payload["bytes_per_element"] == 2, default_json_run.stdout)
    require(default_payload["kv_bytes_total"] == 128, default_json_run.stdout)
    require(default_payload["kv_cache_precision"] == "f16", default_json_run.stdout)
    require(
        default_payload["precision_policy_summary"]
        == "weights=selective_int8_rowwise;activations=selective_int8;attention_core=f32;kv=f16",
        default_json_run.stdout,
    )

    for bytes_per_element in (4, 2):
        base = [*base_common, "--bytes-per-element", str(bytes_per_element)]

        text_run = run([*base, "-p", "hello"])
        require(text_run.returncode == 0, text_run.stderr)
        require("Cubulate run" in text_run.stdout, text_run.stdout)
        require("operation: run" in text_run.stdout, text_run.stdout)
        require("decode_ready: true" in text_run.stdout, text_run.stdout)
        require("token_count: 3" in text_run.stdout, text_run.stdout)
        require("generated_token_count: 2" in text_run.stdout, text_run.stdout)
        require("stop_reason: max_new_tokens" in text_run.stdout, text_run.stdout)
        require(f"bytes_per_element: {bytes_per_element}" in text_run.stdout, text_run.stdout)
        require(
            f"kv_cache_precision: {'f16' if bytes_per_element == 2 else 'f32'}"
            in text_run.stdout,
            text_run.stdout,
        )
        require(text_run.stderr == "", text_run.stderr)

        json_run = run([*base, "--prompt", "hello", "--json"])
        require(json_run.returncode == 0, json_run.stderr)
        payload = json.loads(json_run.stdout)
        require(payload["engine"] == "Cubulate", json_run.stdout)
        require(payload["cuda_built"] is True, json_run.stdout)
        require(payload["source"] == "cli_run", json_run.stdout)
        require(payload["operation"] == "run", json_run.stdout)
        require(payload["session_prepared"] is True, json_run.stdout)
        require(payload["decode_ready"] is True, json_run.stdout)
        require(payload["inference_ready"] is True, json_run.stdout)
        require(payload["prompt_contract_accepted"] is True, json_run.stdout)
        require(payload["encoding_ready"] is True, json_run.stdout)
        require(payload["encoding_kind"] == "preliminary_byte_bpe", json_run.stdout)
        require(payload["encoding_preliminary"] is True, json_run.stdout)
        require(payload["token_count"] == 3, json_run.stdout)
        require(payload["token_ids"] == [0, 9, 1], json_run.stdout)
        require(payload["token_pieces"] == ["<s>", "hello", "</s>"], json_run.stdout)
        require(payload["generated_token_count"] == 2, json_run.stdout)
        require(payload["generated_token_ids"] == [0, 0], json_run.stdout)
        require(payload["generated_token_pieces"] == ["<s>", "<s>"], json_run.stdout)
        require(payload["generated_text_ready"] is True, json_run.stdout)
        require(payload["generated_text"] == "", json_run.stdout)
        require(payload["generated_text_decoding_kind"] == "preliminary_token_text", json_run.stdout)
        require(payload["generated_text_preliminary"] is True, json_run.stdout)
        require(payload["generated_text_skipped_special_token_count"] == 2, json_run.stdout)
        require(payload["generated_text_error"] is None, json_run.stdout)
        require(payload["prompt_token_index"] == 1, json_run.stdout)
        require(payload["initial_token_id"] == 9, json_run.stdout)
        require(payload["max_new_tokens"] == 2, json_run.stdout)
        require(payload["step_count"] == 2, json_run.stdout)
        require(payload["stop_token_ids"] == [1], json_run.stdout)
        require(payload["stop_reason"] == "max_new_tokens", json_run.stdout)
        require(payload["stopped_early"] is False, json_run.stdout)
        require(payload["stop_token_id"] is None, json_run.stdout)
        require(payload["stop_step_index"] is None, json_run.stdout)
        require(payload["layer_start"] == 0, json_run.stdout)
        require(payload["layer_count"] == 1, json_run.stdout)
        require(payload["layer_end_exclusive"] == 1, json_run.stdout)
        require(payload["context_length"] == 4, json_run.stdout)
        require(payload["kv_layer_count"] == 1, json_run.stdout)
        require(payload["kv_bytes_total"] == 64 * bytes_per_element, json_run.stdout)
        require(payload["bytes_per_element"] == bytes_per_element, json_run.stdout)
        require(
            payload["kv_cache_precision"] == ("f16" if bytes_per_element == 2 else "f32"),
            json_run.stdout,
        )
        require(payload["hidden_size"] == 64, json_run.stdout)
        require(payload["vocab_size"] == 16, json_run.stdout)
        require(payload["logits_rows"] == 16, json_run.stdout)
        require(len(payload["steps"]) == 2, json_run.stdout)

        sampled_json_run = run(
            [
                *base,
                "--prompt",
                "hello",
                "--json",
                "--temperature",
                "0.5",
                "--top-p",
                "0.7",
                "--seed",
                "7",
            ]
        )
        require(sampled_json_run.returncode == 0, sampled_json_run.stderr)
        sampled_payload = json.loads(sampled_json_run.stdout)
        require(sampled_payload["decode_ready"] is True, sampled_json_run.stdout)
        require(sampled_payload["temperature"] == 0.5, sampled_json_run.stdout)
        require(sampled_payload["top_p"] == 0.7, sampled_json_run.stdout)
        require(sampled_payload["seed_present"] is True, sampled_json_run.stdout)
        require(sampled_payload["seed"] == 7, sampled_json_run.stdout)
        require(sampled_payload["max_new_tokens"] == 2, sampled_json_run.stdout)
        require(sampled_payload["kv_bytes_total"] == 64 * bytes_per_element, sampled_json_run.stdout)
        require(sampled_payload["bytes_per_element"] == bytes_per_element, sampled_json_run.stdout)

    json_text_prompt = run(
        [
            str(cubulate),
            "run",
            str(cuda_fixture),
            "--prompt",
            "--json",
            "--context-length",
            "4",
            "--bytes-per-element",
            "2",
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
    )
    require(
        json_text_prompt.returncode == 1,
        "prompt text equal to --json should still fail tokenizer encoding",
    )
    require("could not map prompt piece" in json_text_prompt.stderr, json_text_prompt.stderr)
    require(json_text_prompt.stdout == "", json_text_prompt.stdout)


def main() -> int:
    if len(sys.argv) != 4:
        print(
            "usage: run_contract_smoke.py <fixture-writer> <cubulate> <fixture.gguf>",
            file=sys.stderr,
        )
        return 2

    fixture_writer = Path(sys.argv[1])
    cubulate = Path(sys.argv[2])
    fixture = Path(sys.argv[3])

    generated = run([str(fixture_writer), str(fixture)])
    require(generated.returncode == 0, generated.stderr)

    if cuda_enabled(cubulate):
        cuda_contract(cubulate, fixture)
    else:
        cpu_contract(cubulate, fixture)

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AssertionError as error:
        print(f"run contract smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
