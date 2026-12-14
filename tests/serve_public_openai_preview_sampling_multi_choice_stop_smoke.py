#!/usr/bin/env python3

import json
import pathlib
import subprocess
import sys
import time

import serve_smoke

SEED_WINDOW_PROBE_TEXT = "hell"


def assert_content_length(endpoint: str, headers: dict[str, str], body: bytes) -> None:
    content_length = headers.get("content-length")
    if content_length is None:
        raise RuntimeError(f"{endpoint} missing Content-Length")
    if int(content_length) != len(body):
        raise RuntimeError(f"{endpoint} had mismatched Content-Length")


def assert_multi_completion_payload(
    endpoint: str,
    payload: dict,
    expected_n: int,
    expected_finish_reason: str | None,
) -> tuple[list[str], list[str]]:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    if payload.get("object") != "text_completion":
        raise RuntimeError(f"{endpoint} had unexpected object")
    if not isinstance(payload.get("id"), str) or "private" in payload["id"]:
        raise RuntimeError(f"{endpoint} had unexpected completion id")
    if not isinstance(payload.get("model"), str) or not payload["model"]:
        raise RuntimeError(f"{endpoint} had unexpected model")
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != expected_n:
        raise RuntimeError(f"{endpoint} should return exactly {expected_n} choices")
    texts: list[str] = []
    finish_reasons: list[str] = []
    for index, choice in enumerate(choices):
        if choice.get("index") != index:
            raise RuntimeError(f"{endpoint} should return dense zero-based choice indices")
        if not isinstance(choice.get("text"), str):
            raise RuntimeError(f"{endpoint} should return text content")
        finish_reason = choice.get("finish_reason")
        if not isinstance(finish_reason, str) or not finish_reason:
            raise RuntimeError(f"{endpoint} should return a finish_reason for every choice")
        if expected_finish_reason is not None and finish_reason != expected_finish_reason:
            raise RuntimeError(f"{endpoint} should return finish_reason={expected_finish_reason}")
        texts.append(choice["text"])
        finish_reasons.append(finish_reason)
    if len(set(finish_reasons)) != 1:
        raise RuntimeError(f"{endpoint} should keep finish_reason coherent across choices")
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        raise RuntimeError(f"{endpoint} should return usage")
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    total_tokens = usage.get("total_tokens")
    if not isinstance(prompt_tokens, int) or prompt_tokens <= 0:
        raise RuntimeError(f"{endpoint} should report prompt_tokens > 0")
    if not isinstance(completion_tokens, int) or completion_tokens <= 0:
        raise RuntimeError(f"{endpoint} should report completion_tokens > 0")
    if total_tokens != prompt_tokens + completion_tokens:
        raise RuntimeError(f"{endpoint} should keep total_tokens coherent")
    return texts, finish_reasons


def assert_multi_chat_payload(
    endpoint: str,
    payload: dict,
    expected_n: int,
    expected_finish_reason: str | None,
) -> tuple[list[str], list[str]]:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    if payload.get("object") != "chat.completion":
        raise RuntimeError(f"{endpoint} had unexpected object")
    if not isinstance(payload.get("id"), str) or "private" in payload["id"]:
        raise RuntimeError(f"{endpoint} had unexpected chat completion id")
    if not isinstance(payload.get("model"), str) or not payload["model"]:
        raise RuntimeError(f"{endpoint} had unexpected model")
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != expected_n:
        raise RuntimeError(f"{endpoint} should return exactly {expected_n} choices")
    contents: list[str] = []
    finish_reasons: list[str] = []
    for index, choice in enumerate(choices):
        if choice.get("index") != index:
            raise RuntimeError(f"{endpoint} should return dense zero-based choice indices")
        message = choice.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise RuntimeError(f"{endpoint} should return assistant messages")
        if not isinstance(message.get("content"), str):
            raise RuntimeError(f"{endpoint} should return message content")
        finish_reason = choice.get("finish_reason")
        if not isinstance(finish_reason, str) or not finish_reason:
            raise RuntimeError(f"{endpoint} should return a finish_reason for every choice")
        if expected_finish_reason is not None and finish_reason != expected_finish_reason:
            raise RuntimeError(f"{endpoint} should return finish_reason={expected_finish_reason}")
        contents.append(message["content"])
        finish_reasons.append(finish_reason)
    if len(set(finish_reasons)) != 1:
        raise RuntimeError(f"{endpoint} should keep finish_reason coherent across choices")
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        raise RuntimeError(f"{endpoint} should return usage")
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    total_tokens = usage.get("total_tokens")
    if not isinstance(prompt_tokens, int) or prompt_tokens <= 0:
        raise RuntimeError(f"{endpoint} should report prompt_tokens > 0")
    if not isinstance(completion_tokens, int) or completion_tokens <= 0:
        raise RuntimeError(f"{endpoint} should report completion_tokens > 0")
    if total_tokens != prompt_tokens + completion_tokens:
        raise RuntimeError(f"{endpoint} should keep total_tokens coherent")
    return contents, finish_reasons


def find_distinct_completion_seed_window(base_url: str, seed_start: int, expected_n: int) -> tuple[int, list[str], list[str]]:
    for base_seed in range(seed_start, seed_start + 32):
        texts: list[str] = []
        finish_reasons: list[str] = []
        seed_window_valid = True
        for offset in range(expected_n):
            _, _, _, body = serve_smoke.post_json_with_headers(
                f"{base_url}/v1/completions",
                {
                    "model": "local-fixture",
                    "prompt": SEED_WINDOW_PROBE_TEXT,
                    "stream": False,
                    "max_tokens": 4,
                    "top_p": 0.7,
                    "seed": base_seed + offset,
                    "n": 1,
                    "stop": "<s>",
                },
                timeout=1.0,
            )
            payload = json.loads(body)
            try:
                choice_texts, choice_finish_reasons = assert_multi_completion_payload(
                    f"/v1/completions seed {base_seed + offset}",
                    payload,
                    expected_n=1,
                    expected_finish_reason=None,
                )
            except RuntimeError:
                seed_window_valid = False
                break
            texts.extend(choice_texts)
            finish_reasons.extend(choice_finish_reasons)
        if seed_window_valid and len(set(texts)) > 1 and all(reason == "stop" for reason in finish_reasons):
            return base_seed, texts, finish_reasons
    raise RuntimeError("/v1/completions could not find a distinct stop seed window for independent validation")


def find_distinct_chat_seed_window(base_url: str, seed_start: int, expected_n: int) -> tuple[int, list[str], list[str]]:
    for base_seed in range(seed_start, seed_start + 32):
        contents: list[str] = []
        finish_reasons: list[str] = []
        seed_window_valid = True
        for offset in range(expected_n):
            _, _, _, body = serve_smoke.post_json_with_headers(
                f"{base_url}/v1/chat/completions",
                {
                    "model": "local-fixture",
                    "messages": [{"role": "user", "content": SEED_WINDOW_PROBE_TEXT}],
                    "stream": False,
                    "max_completion_tokens": 3,
                    "top_p": 0.7,
                    "seed": base_seed + offset,
                    "n": 1,
                    "stop": "<s>",
                },
                timeout=1.0,
            )
            payload = json.loads(body)
            try:
                choice_contents, choice_finish_reasons = assert_multi_chat_payload(
                    f"/v1/chat/completions seed {base_seed + offset}",
                    payload,
                    expected_n=1,
                    expected_finish_reason=None,
                )
            except RuntimeError:
                seed_window_valid = False
                break
            contents.extend(choice_contents)
            finish_reasons.extend(choice_finish_reasons)
        if seed_window_valid and len(set(contents)) > 1 and all(reason == "stop" for reason in finish_reasons):
            return base_seed, contents, finish_reasons
    raise RuntimeError("/v1/chat/completions could not find a distinct stop seed window for independent validation")


def assert_sampling_multi_choice_limit_block(
    endpoint: str,
    payload: dict,
    *,
    expected_top_p: float,
    expected_seed: int,
    expected_max: int,
) -> None:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    error = payload.get("error")
    if not isinstance(error, dict) or error.get("type") != "not_implemented":
        raise RuntimeError(f"{endpoint} should stay on the unsupported envelope")
    request_parse = payload.get("request_parse")
    if not isinstance(request_parse, dict):
        raise RuntimeError(f"{endpoint} should include request_parse")
    if request_parse.get("top_p_present") is not True:
        raise RuntimeError(f"{endpoint} should preserve top_p presence")
    if request_parse.get("top_p") != expected_top_p:
        raise RuntimeError(f"{endpoint} should preserve top_p")
    if request_parse.get("temperature_present") is not False:
        raise RuntimeError(f"{endpoint} should keep temperature omitted for top-p-only sampling")
    if request_parse.get("n") != expected_max + 1:
        raise RuntimeError(f"{endpoint} should preserve the requested over-limit choice count")
    if request_parse.get("seed_present") is not True or request_parse.get("seed") != expected_seed:
        raise RuntimeError(f"{endpoint} should preserve sampling seed")
    preview = payload.get("generation_request_preview")
    if not isinstance(preview, dict):
        raise RuntimeError(f"{endpoint} should include generation_request_preview")
    internal_request = preview.get("internal_request")
    if not isinstance(internal_request, dict):
        raise RuntimeError(f"{endpoint} should include internal_request preview")
    if internal_request.get("sampling_requested") is not True:
        raise RuntimeError(f"{endpoint} should preview sampling_requested=true")
    if internal_request.get("sampling_supported") is not True:
        raise RuntimeError(f"{endpoint} should preview sampling_supported=true")
    if internal_request.get("temperature_present") is not False:
        raise RuntimeError(f"{endpoint} should keep temperature omitted in internal preview")
    if internal_request.get("top_p_present") is not True:
        raise RuntimeError(f"{endpoint} should preview top_p_present=true")
    if internal_request.get("top_p") != expected_top_p:
        raise RuntimeError(f"{endpoint} should preview top_p")
    if internal_request.get("seed_present") is not True or internal_request.get("seed") != expected_seed:
        raise RuntimeError(f"{endpoint} should preview seed")
    if internal_request.get("multi_choice_supported") is not True:
        raise RuntimeError(f"{endpoint} should report multi-choice preview support")
    if internal_request.get("max_choice_count") != expected_max:
        raise RuntimeError(f"{endpoint} should preview max_choice_count")
    if internal_request.get("n") != expected_max + 1:
        raise RuntimeError(f"{endpoint} should preview requested over-limit n")


def assert_sampling_multi_choice_stop_limit_block(
    endpoint: str,
    payload: dict,
    *,
    expected_top_p: float,
    expected_seed: int,
    expected_stop_max: int,
    expected_choice_max: int,
) -> None:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    error = payload.get("error")
    if not isinstance(error, dict) or error.get("type") != "not_implemented":
        raise RuntimeError(f"{endpoint} should stay on the unsupported envelope")
    request_parse = payload.get("request_parse")
    if not isinstance(request_parse, dict):
        raise RuntimeError(f"{endpoint} should include request_parse")
    if request_parse.get("top_p_present") is not True or request_parse.get("top_p") != expected_top_p:
        raise RuntimeError(f"{endpoint} should preserve top_p")
    if request_parse.get("seed_present") is not True or request_parse.get("seed") != expected_seed:
        raise RuntimeError(f"{endpoint} should preserve sampling seed")
    if request_parse.get("stop_sequence_count") != expected_stop_max + 1:
        raise RuntimeError(f"{endpoint} should preserve the requested over-limit stop count")
    preview = payload.get("generation_request_preview")
    if not isinstance(preview, dict):
        raise RuntimeError(f"{endpoint} should include generation_request_preview")
    internal_request = preview.get("internal_request")
    if not isinstance(internal_request, dict):
        raise RuntimeError(f"{endpoint} should include internal_request preview")
    if internal_request.get("sampling_requested") is not True:
        raise RuntimeError(f"{endpoint} should preview sampling_requested=true")
    if internal_request.get("sampling_supported") is not True:
        raise RuntimeError(f"{endpoint} should preview sampling_supported=true")
    if internal_request.get("multi_choice_supported") is not True:
        raise RuntimeError(f"{endpoint} should report multi-choice preview support")
    if internal_request.get("max_choice_count") != expected_choice_max:
        raise RuntimeError(f"{endpoint} should report the preview max_choice_count")
    if internal_request.get("stop_sequence_supported") is not True:
        raise RuntimeError(f"{endpoint} should report stop preview support")
    if internal_request.get("max_stop_sequence_count") != expected_stop_max:
        raise RuntimeError(f"{endpoint} should report max_stop_sequence_count={expected_stop_max}")


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: serve_public_openai_preview_sampling_multi_choice_stop_smoke.py <nexallm-binary> <model.gguf> [serve args...]",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = sys.argv[2]
    extra_args = sys.argv[3:]
    extra_args, expected_chat_template_family = serve_smoke.remove_option_value(
        extra_args, "--test-chat-template-family"
    )
    if expected_chat_template_family is None:
        expected_chat_template_family = "qwen_chatml"
    serve_smoke.prepare_public_openai_preview_fixture(
        pathlib.Path(model), expected_chat_template_family
    )

    port = serve_smoke.free_port()
    command = [binary, "serve", "--host", "127.0.0.1", "--port", str(port), "--model", model, "--require-model"]
    command.extend(extra_args)
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        base_url = f"http://127.0.0.1:{port}"
        last_error: Exception | None = None
        for _ in range(50):
            if process.poll() is not None:
                output = process.stdout.read() if process.stdout else ""
                raise RuntimeError(f"server exited early with code {process.returncode}: {output}")
            try:
                if b'"status":"ok"' in serve_smoke.fetch(f"{base_url}/healthz", timeout=1.0):
                    break
            except Exception as error:
                last_error = error
                time.sleep(0.1)
        else:
            raise RuntimeError(f"healthz did not become ready: {last_error}")

        runtime_state = json.loads(serve_smoke.fetch(f"{base_url}/v1/runtime-state", timeout=1.0))
        policy = runtime_state["server_generation_policy"]
        if policy["mode"] != "preview_sampling_multi_choice_stop_openai_generation_requested":
            raise RuntimeError(
                "runtime-state should report preview sampling multi-choice stop generation policy mode"
            )
        if policy["public_generation_enabled"] is not True:
            raise RuntimeError("runtime-state should enable public_generation_enabled")
        if policy["openai_compatible_generation"] is not True:
            raise RuntimeError("runtime-state should enable openai_compatible_generation")
        if policy["public_non_streaming_response_enabled"] is not True:
            raise RuntimeError("runtime-state should enable public_non_streaming_response_enabled")
        if policy["streaming_enabled"] is not False:
            raise RuntimeError("runtime-state should keep streaming disabled")
        if policy["sampling_enabled"] is not True:
            raise RuntimeError("runtime-state should enable sampling_enabled")
        if policy["multi_choice_enabled"] is not True:
            raise RuntimeError("runtime-state should enable multi_choice_enabled")
        if policy["max_choice_count"] != 4:
            raise RuntimeError("runtime-state should report max_choice_count=4")
        if policy["stop_sequence_enabled"] is not True:
            raise RuntimeError("runtime-state should enable stop_sequence_enabled")
        if policy["max_stop_sequence_count"] != 1:
            raise RuntimeError("runtime-state should report max_stop_sequence_count=1")
        if policy["timeout_enforcement_enabled"] is not False:
            raise RuntimeError("runtime-state should keep timeout disabled")
        if policy["cancellation_enabled"] is not False:
            raise RuntimeError("runtime-state should keep cancellation disabled")
        capabilities = json.loads(serve_smoke.fetch(f"{base_url}/v1/capabilities", timeout=1.0))
        serve_smoke.assert_public_openai_preview_control_plane(
            "capabilities",
            capabilities,
            expect_non_streaming_public=True,
            expect_streaming_public=False,
            expect_timeout_public=False,
            expect_cancellation_public=False,
        )
        serve_smoke.assert_public_openai_preview_control_plane(
            "runtime-state",
            runtime_state,
            expect_non_streaming_public=True,
            expect_streaming_public=False,
            expect_timeout_public=False,
            expect_cancellation_public=False,
        )

        base_completion_seed, expected_completion_texts, expected_completion_finish_reasons = (
            find_distinct_completion_seed_window(base_url, seed_start=0, expected_n=3)
        )
        completion_request = {
            "model": "local-fixture",
            "prompt": SEED_WINDOW_PROBE_TEXT,
            "stream": False,
            "max_tokens": 4,
            "top_p": 0.7,
            "seed": base_completion_seed,
            "n": 3,
            "stop": "<s>",
        }
        completions_status, completions_reason, completions_headers, completions_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/completions",
                completion_request,
                timeout=1.0,
            )
        )
        if completions_status != 200 or completions_reason != "OK":
            raise RuntimeError("/v1/completions should return 200 OK under preview sampling multi-choice stop policy")
        if completions_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions should return application/json")
        assert_content_length("/v1/completions", completions_headers, completions_body)
        if b"private" in completions_body:
            raise RuntimeError("/v1/completions must not expose private response markers")
        completions_payload = json.loads(completions_body)
        first_texts, first_finish_reasons = assert_multi_completion_payload(
            "/v1/completions",
            completions_payload,
            expected_n=3,
            expected_finish_reason="stop",
        )
        if first_texts != expected_completion_texts:
            raise RuntimeError("/v1/completions should map each stop choice to its derived sampling seed")
        if first_finish_reasons != expected_completion_finish_reasons:
            raise RuntimeError("/v1/completions should keep derived-seed stop finish_reason alignment")

        repeat_status, repeat_reason, repeat_headers, repeat_body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            completion_request,
            timeout=1.0,
        )
        if repeat_status != 200 or repeat_reason != "OK":
            raise RuntimeError("/v1/completions should stay reproducible for the same seed")
        if repeat_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions repeat should return application/json")
        assert_content_length("/v1/completions repeat", repeat_headers, repeat_body)
        repeat_payload = json.loads(repeat_body)
        repeat_texts, repeat_finish_reasons = assert_multi_completion_payload(
            "/v1/completions repeat",
            repeat_payload,
            expected_n=3,
            expected_finish_reason="stop",
        )
        if repeat_texts != first_texts:
            raise RuntimeError("/v1/completions should be reproducible for the same sampling seed")
        if repeat_finish_reasons != first_finish_reasons:
            raise RuntimeError("/v1/completions should keep finish_reason reproducible for the same seed")

        base_chat_seed, expected_chat_contents, expected_chat_finish_reasons = (
            find_distinct_chat_seed_window(base_url, seed_start=0, expected_n=2)
        )
        chat_request = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": SEED_WINDOW_PROBE_TEXT}],
            "stream": False,
            "max_completion_tokens": 3,
            "top_p": 0.7,
            "seed": base_chat_seed,
            "n": 2,
            "stop": "<s>",
        }
        chat_status, chat_reason, chat_headers, chat_body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            chat_request,
            timeout=1.0,
        )
        if chat_status != 200 or chat_reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should return 200 OK under preview sampling multi-choice stop policy"
            )
        if chat_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions should return application/json")
        assert_content_length("/v1/chat/completions", chat_headers, chat_body)
        if b"private" in chat_body:
            raise RuntimeError("/v1/chat/completions must not expose private response markers")
        chat_payload = json.loads(chat_body)
        first_contents, first_chat_finish_reasons = assert_multi_chat_payload(
            "/v1/chat/completions",
            chat_payload,
            expected_n=2,
            expected_finish_reason="stop",
        )
        if first_contents != expected_chat_contents:
            raise RuntimeError("/v1/chat/completions should map each stop choice to its derived sampling seed")
        if first_chat_finish_reasons != expected_chat_finish_reasons:
            raise RuntimeError("/v1/chat/completions should keep derived-seed stop finish_reason alignment")

        chat_repeat_status, chat_repeat_reason, chat_repeat_headers, chat_repeat_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/chat/completions",
                chat_request,
                timeout=1.0,
            )
        )
        if chat_repeat_status != 200 or chat_repeat_reason != "OK":
            raise RuntimeError("/v1/chat/completions should stay reproducible for the same seed")
        if chat_repeat_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions repeat should return application/json")
        assert_content_length("/v1/chat/completions repeat", chat_repeat_headers, chat_repeat_body)
        chat_repeat_payload = json.loads(chat_repeat_body)
        repeat_contents, repeat_chat_finish_reasons = assert_multi_chat_payload(
            "/v1/chat/completions repeat",
            chat_repeat_payload,
            expected_n=2,
            expected_finish_reason="stop",
        )
        if repeat_contents != first_contents:
            raise RuntimeError("/v1/chat/completions should be reproducible for the same sampling seed")
        if repeat_chat_finish_reasons != first_chat_finish_reasons:
            raise RuntimeError("/v1/chat/completions should keep finish_reason reproducible for the same seed")

        expected_multi_token_completion_texts: list[str] = []
        expected_multi_token_completion_finish_reasons: list[str] = []
        for offset in range(2):
            _, _, _, body = serve_smoke.post_json_with_headers(
                f"{base_url}/v1/completions",
                {
                    "model": "local-fixture",
                    "prompt": "hello",
                    "stream": False,
                    "max_tokens": 2,
                    "top_p": 0.7,
                    "seed": offset,
                    "n": 1,
                    "stop": " hello",
                },
                timeout=1.0,
            )
            choice_texts, choice_finish_reasons = assert_multi_completion_payload(
                f"/v1/completions multi-token seed {offset}",
                json.loads(body),
                expected_n=1,
                expected_finish_reason="length",
            )
            expected_multi_token_completion_texts.extend(choice_texts)
            expected_multi_token_completion_finish_reasons.extend(choice_finish_reasons)

        multi_token_completion_status, multi_token_completion_reason, multi_token_completion_headers, multi_token_completion_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/completions",
                {
                    "model": "local-fixture",
                    "prompt": "hello",
                    "stream": False,
                    "max_tokens": 2,
                    "top_p": 0.7,
                    "seed": 0,
                    "n": 2,
                    "stop": " hello",
                },
                timeout=1.0,
            )
        )
        if multi_token_completion_status != 200 or multi_token_completion_reason != "OK":
            raise RuntimeError(
                "/v1/completions should accept a multi-token stop string under preview sampling multi-choice stop policy"
            )
        if multi_token_completion_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions should keep application/json for sampled multi-choice multi-token stop acceptance")
        assert_content_length(
            "/v1/completions multi-token",
            multi_token_completion_headers,
            multi_token_completion_body,
        )
        multi_token_completion_texts, multi_token_completion_finish_reasons = assert_multi_completion_payload(
            "/v1/completions multi-token",
            json.loads(multi_token_completion_body),
            expected_n=2,
            expected_finish_reason="length",
        )
        if multi_token_completion_texts != expected_multi_token_completion_texts:
            raise RuntimeError(
                "/v1/completions should keep derived-seed alignment for sampled multi-choice multi-token stop requests"
            )
        if multi_token_completion_finish_reasons != expected_multi_token_completion_finish_reasons:
            raise RuntimeError(
                "/v1/completions should keep finish_reason alignment for sampled multi-choice multi-token stop requests"
            )

        expected_multi_token_chat_contents: list[str] = []
        expected_multi_token_chat_finish_reasons: list[str] = []
        for offset in range(2):
            _, _, _, body = serve_smoke.post_json_with_headers(
                f"{base_url}/v1/chat/completions",
                {
                    "model": "local-fixture",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": False,
                    "max_completion_tokens": 2,
                    "top_p": 0.7,
                    "seed": offset,
                    "n": 1,
                    "stop": " hello",
                },
                timeout=1.0,
            )
            choice_contents, choice_finish_reasons = assert_multi_chat_payload(
                f"/v1/chat/completions multi-token seed {offset}",
                json.loads(body),
                expected_n=1,
                expected_finish_reason="length",
            )
            expected_multi_token_chat_contents.extend(choice_contents)
            expected_multi_token_chat_finish_reasons.extend(choice_finish_reasons)

        multi_token_chat_status, multi_token_chat_reason, multi_token_chat_headers, multi_token_chat_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/chat/completions",
                {
                    "model": "local-fixture",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": False,
                    "max_completion_tokens": 2,
                    "top_p": 0.7,
                    "seed": 0,
                    "n": 2,
                    "stop": " hello",
                },
                timeout=1.0,
            )
        )
        if multi_token_chat_status != 200 or multi_token_chat_reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept a multi-token stop string under preview sampling multi-choice stop policy"
            )
        if multi_token_chat_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions should keep application/json for sampled multi-choice multi-token stop acceptance")
        assert_content_length(
            "/v1/chat/completions multi-token",
            multi_token_chat_headers,
            multi_token_chat_body,
        )
        multi_token_chat_contents, multi_token_chat_finish_reasons = assert_multi_chat_payload(
            "/v1/chat/completions multi-token",
            json.loads(multi_token_chat_body),
            expected_n=2,
            expected_finish_reason="length",
        )
        if multi_token_chat_contents != expected_multi_token_chat_contents:
            raise RuntimeError(
                "/v1/chat/completions should keep derived-seed alignment for sampled multi-choice multi-token stop requests"
            )
        if multi_token_chat_finish_reasons != expected_multi_token_chat_finish_reasons:
            raise RuntimeError(
                "/v1/chat/completions should keep finish_reason alignment for sampled multi-choice multi-token stop requests"
            )

        blocked_choice_status, blocked_choice_reason, blocked_choice_headers, blocked_choice_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/completions",
                {
                    "model": "local-fixture",
                    "prompt": SEED_WINDOW_PROBE_TEXT,
                    "stream": False,
                    "max_tokens": 4,
                    "top_p": 0.7,
            "seed": 0,
                    "n": 5,
                    "stop": "<s>",
                },
                timeout=1.0,
            )
        )
        if blocked_choice_status != 501 or blocked_choice_reason != "Not Implemented":
            raise RuntimeError("/v1/completions should stay 501 when n exceeds the sampled multi-choice preview limit")
        if blocked_choice_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions should keep application/json on blocked sampled multi-choice preview")
        assert_content_length("/v1/completions blocked choice", blocked_choice_headers, blocked_choice_body)
        assert_sampling_multi_choice_limit_block(
            "/v1/completions blocked choice",
            json.loads(blocked_choice_body),
            expected_top_p=0.7,
            expected_seed=0,
            expected_max=4,
        )

        blocked_stop_status, blocked_stop_reason, blocked_stop_headers, blocked_stop_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/completions",
                {
                    "model": "local-fixture",
                    "prompt": SEED_WINDOW_PROBE_TEXT,
                    "stream": False,
                    "max_tokens": 4,
                    "top_p": 0.7,
                    "seed": 0,
                    "n": 2,
                    "stop": ["<s>", "</s>"],
                },
                timeout=1.0,
            )
        )
        if blocked_stop_status != 501 or blocked_stop_reason != "Not Implemented":
            raise RuntimeError("/v1/completions should stay 501 when stop exceeds the preview limit")
        if blocked_stop_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions should keep application/json on blocked sampled stop preview")
        assert_content_length("/v1/completions blocked stop", blocked_stop_headers, blocked_stop_body)
        assert_sampling_multi_choice_stop_limit_block(
            "/v1/completions blocked stop",
            json.loads(blocked_stop_body),
            expected_top_p=0.7,
            expected_seed=0,
            expected_stop_max=1,
            expected_choice_max=4,
        )
        return 0
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
