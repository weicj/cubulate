#!/usr/bin/env python3

import json
import pathlib
import subprocess
import sys
import time

import serve_smoke


def assert_content_length(endpoint: str, headers: dict[str, str], body: bytes) -> None:
    content_length = headers.get("content-length")
    if content_length is None:
        raise RuntimeError(f"{endpoint} missing Content-Length")
    if int(content_length) != len(body):
        raise RuntimeError(f"{endpoint} had mismatched Content-Length")


def parse_multi_completion_payload(endpoint: str, payload: dict, expected_n: int) -> tuple[list[str], list[str]]:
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
        if not isinstance(choice.get("finish_reason"), str) or not choice["finish_reason"]:
            raise RuntimeError(f"{endpoint} should return finish_reason for every choice")
        texts.append(choice["text"])
        finish_reasons.append(choice["finish_reason"])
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


def parse_multi_chat_payload(endpoint: str, payload: dict, expected_n: int) -> tuple[list[str], list[str]]:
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
        if not isinstance(choice.get("finish_reason"), str) or not choice["finish_reason"]:
            raise RuntimeError(f"{endpoint} should return finish_reason for every choice")
        contents.append(message["content"])
        finish_reasons.append(choice["finish_reason"])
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
        for offset in range(expected_n):
            _, _, _, body = serve_smoke.post_json_with_headers(
                f"{base_url}/v1/completions",
                {
                    "model": "local-fixture",
                    "prompt": "hello",
                    "stream": False,
                    "max_tokens": 4,
                    "top_p": 0.7,
                    "seed": base_seed + offset,
                    "n": 1,
                    "timeout_ms": 1000,
                },
                timeout=1.0,
            )
            payload = json.loads(body)
            choice_texts, choice_finish_reasons = parse_multi_completion_payload(
                f"/v1/completions seed {base_seed + offset}", payload, expected_n=1
            )
            texts.extend(choice_texts)
            finish_reasons.extend(choice_finish_reasons)
        if len(set(texts)) > 1:
            return base_seed, texts, finish_reasons
    raise RuntimeError("/v1/completions could not find a distinct seed window for timeout/cancellation validation")


def find_distinct_chat_seed_window(base_url: str, seed_start: int, expected_n: int) -> tuple[int, list[str], list[str]]:
    for base_seed in range(seed_start, seed_start + 32):
        contents: list[str] = []
        finish_reasons: list[str] = []
        for offset in range(expected_n):
            _, _, _, body = serve_smoke.post_json_with_headers(
                f"{base_url}/v1/chat/completions",
                {
                    "model": "local-fixture",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": False,
                    "max_completion_tokens": 3,
                    "top_p": 0.7,
                    "seed": base_seed + offset,
                    "n": 1,
                    "timeout_ms": 1000,
                },
                timeout=1.0,
            )
            payload = json.loads(body)
            choice_contents, choice_finish_reasons = parse_multi_chat_payload(
                f"/v1/chat/completions seed {base_seed + offset}", payload, expected_n=1
            )
            contents.extend(choice_contents)
            finish_reasons.extend(choice_finish_reasons)
        if len(set(contents)) > 1:
            return base_seed, contents, finish_reasons
    raise RuntimeError("/v1/chat/completions could not find a distinct seed window for timeout/cancellation validation")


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


def assert_timeout_payload(endpoint: str, payload: dict) -> None:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    error = payload.get("error")
    if not isinstance(error, dict):
        raise RuntimeError(f"{endpoint} should return error object")
    if error.get("type") != "request_timeout":
        raise RuntimeError(f"{endpoint} should return error.type=request_timeout")
    if error.get("code") != "request_timeout":
        raise RuntimeError(f"{endpoint} should return error.code=request_timeout")
    if error.get("message") != "request exceeded preview timeout budget":
        raise RuntimeError(f"{endpoint} should return public timeout message")


def assert_cancellation_payload(endpoint: str, payload: dict) -> None:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    error = payload.get("error")
    if not isinstance(error, dict):
        raise RuntimeError(f"{endpoint} should return error object")
    if error.get("type") != "request_cancelled":
        raise RuntimeError(f"{endpoint} should return error.type=request_cancelled")
    if error.get("code") != "request_cancelled":
        raise RuntimeError(f"{endpoint} should return error.code=request_cancelled")
    if error.get("message") != "request cancelled by preview request-lifetime signal":
        raise RuntimeError(f"{endpoint} should return public cancellation message")


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: serve_public_openai_preview_sampling_multi_choice_timeout_cancellation_smoke.py <nexallm-binary> <model.gguf> [serve args...]",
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
        if policy["mode"] != "preview_sampling_multi_choice_timeout_cancellation_openai_generation_requested":
            raise RuntimeError(
                "runtime-state should report preview sampling multi-choice timeout+cancellation generation policy mode"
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
        if policy["stop_sequence_enabled"] is not False:
            raise RuntimeError("runtime-state should keep stop_sequence_enabled disabled")
        if policy["max_stop_sequence_count"] != 0:
            raise RuntimeError("runtime-state should keep max_stop_sequence_count=0")
        if policy["timeout_enforcement_enabled"] is not True:
            raise RuntimeError("runtime-state should enable timeout enforcement")
        if policy["cancellation_enabled"] is not True:
            raise RuntimeError("runtime-state should enable cancellation")
        capabilities = json.loads(serve_smoke.fetch(f"{base_url}/v1/capabilities", timeout=1.0))
        serve_smoke.assert_public_openai_preview_control_plane(
            "capabilities",
            capabilities,
            expect_non_streaming_public=True,
            expect_streaming_public=False,
            expect_timeout_public=True,
            expect_cancellation_public=True,
        )
        serve_smoke.assert_public_openai_preview_control_plane(
            "runtime-state",
            runtime_state,
            expect_non_streaming_public=True,
            expect_streaming_public=False,
            expect_timeout_public=True,
            expect_cancellation_public=True,
        )

        base_completion_seed, expected_completion_texts, expected_completion_finish_reasons = (
            find_distinct_completion_seed_window(base_url, seed_start=8, expected_n=3)
        )
        completion_request = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": False,
            "max_tokens": 4,
            "top_p": 0.7,
            "seed": base_completion_seed,
            "n": 3,
            "timeout_ms": 1000,
        }
        completions_status, completions_reason, completions_headers, completions_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/completions",
                completion_request,
                timeout=1.0,
            )
        )
        if completions_status != 200 or completions_reason != "OK":
            raise RuntimeError("/v1/completions should return 200 OK under preview sampling multi-choice policy")
        if completions_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions should return application/json")
        assert_content_length("/v1/completions", completions_headers, completions_body)
        if b"private" in completions_body:
            raise RuntimeError("/v1/completions must not expose private response markers")
        completions_payload = json.loads(completions_body)
        first_texts, first_finish_reasons = parse_multi_completion_payload(
            "/v1/completions", completions_payload, expected_n=3
        )
        if first_texts != expected_completion_texts:
            raise RuntimeError("/v1/completions should map each choice to its derived sampling seed")
        if first_finish_reasons != expected_completion_finish_reasons:
            raise RuntimeError("/v1/completions should keep derived-seed finish_reason alignment")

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
        repeat_texts, repeat_finish_reasons = parse_multi_completion_payload(
            "/v1/completions repeat", repeat_payload, expected_n=3
        )
        if repeat_texts != first_texts:
            raise RuntimeError("/v1/completions should be reproducible for the same sampling seed")
        if repeat_finish_reasons != first_finish_reasons:
            raise RuntimeError("/v1/completions should keep finish_reason reproducible for the same seed")

        base_chat_seed, expected_chat_contents, expected_chat_finish_reasons = (
            find_distinct_chat_seed_window(base_url, seed_start=8, expected_n=2)
        )
        chat_request = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
            "max_completion_tokens": 3,
            "top_p": 0.7,
            "seed": base_chat_seed,
            "n": 2,
            "timeout_ms": 1000,
        }
        chat_status, chat_reason, chat_headers, chat_body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            chat_request,
            timeout=1.0,
        )
        if chat_status != 200 or chat_reason != "OK":
            raise RuntimeError("/v1/chat/completions should return 200 OK under preview sampling multi-choice policy")
        if chat_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions should return application/json")
        assert_content_length("/v1/chat/completions", chat_headers, chat_body)
        if b"private" in chat_body:
            raise RuntimeError("/v1/chat/completions must not expose private response markers")
        chat_payload = json.loads(chat_body)
        first_contents, first_chat_finish_reasons = parse_multi_chat_payload(
            "/v1/chat/completions", chat_payload, expected_n=2
        )
        if first_contents != expected_chat_contents:
            raise RuntimeError("/v1/chat/completions should map each choice to its derived sampling seed")
        if first_chat_finish_reasons != expected_chat_finish_reasons:
            raise RuntimeError("/v1/chat/completions should keep derived-seed finish_reason alignment")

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
        repeat_contents, repeat_chat_finish_reasons = parse_multi_chat_payload(
            "/v1/chat/completions repeat", chat_repeat_payload, expected_n=2
        )
        if repeat_contents != first_contents:
            raise RuntimeError("/v1/chat/completions should be reproducible for the same sampling seed")
        if repeat_chat_finish_reasons != first_chat_finish_reasons:
            raise RuntimeError("/v1/chat/completions should keep finish_reason reproducible for the same seed")

        timeout_status, timeout_reason, timeout_headers, timeout_body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            {
                "model": "local-fixture",
                "prompt": "hello",
                "stream": False,
                "max_tokens": 4,
                "top_p": 0.7,
                "seed": 8,
                "n": 2,
                "timeout_ms": 0,
            },
            timeout=1.0,
        )
        if timeout_status != 408 or timeout_reason != "Request Timeout":
            raise RuntimeError("/v1/completions should return 408 when timeout fires first")
        if timeout_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions timeout should return application/json")
        assert_content_length("/v1/completions timeout", timeout_headers, timeout_body)
        if b"private" in timeout_body:
            raise RuntimeError("/v1/completions timeout must not expose private response markers")
        assert_timeout_payload("/v1/completions timeout", json.loads(timeout_body))

        timeout_chat_status, timeout_chat_reason, timeout_chat_headers, timeout_chat_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/chat/completions",
                {
                    "model": "local-fixture",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": False,
                    "max_completion_tokens": 3,
                    "top_p": 0.7,
                    "seed": 8,
                    "n": 2,
                    "timeout_ms": 0,
                },
                timeout=1.0,
            )
        )
        if timeout_chat_status != 408 or timeout_chat_reason != "Request Timeout":
            raise RuntimeError("/v1/chat/completions should return 408 when timeout fires first")
        if timeout_chat_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions timeout should return application/json")
        assert_content_length("/v1/chat/completions timeout", timeout_chat_headers, timeout_chat_body)
        if b"private" in timeout_chat_body:
            raise RuntimeError("/v1/chat/completions timeout must not expose private response markers")
        assert_timeout_payload("/v1/chat/completions timeout", json.loads(timeout_chat_body))

        cancellation_status, cancellation_reason, cancellation_headers, cancellation_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/completions",
                {
                    "model": "local-fixture",
                    "prompt": "hello",
                    "stream": False,
                    "max_tokens": 4,
                    "top_p": 0.7,
                    "seed": 8,
                    "n": 2,
                    "timeout_ms": 1000,
                    "cancel_request": True,
                },
                timeout=1.0,
            )
        )
        if cancellation_status != 499 or cancellation_reason != "Client Closed Request":
            raise RuntimeError("/v1/completions should return 499 when cancellation is requested")
        if cancellation_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions cancellation should return application/json")
        assert_content_length("/v1/completions cancellation", cancellation_headers, cancellation_body)
        if b"private" in cancellation_body:
            raise RuntimeError("/v1/completions cancellation must not expose private response markers")
        assert_cancellation_payload("/v1/completions cancellation", json.loads(cancellation_body))

        cancellation_chat_status, cancellation_chat_reason, cancellation_chat_headers, cancellation_chat_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/chat/completions",
                {
                    "model": "local-fixture",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": False,
                    "max_completion_tokens": 3,
                    "top_p": 0.7,
                    "seed": 8,
                    "n": 2,
                    "timeout_ms": 1000,
                    "cancel_request": True,
                },
                timeout=1.0,
            )
        )
        if cancellation_chat_status != 499 or cancellation_chat_reason != "Client Closed Request":
            raise RuntimeError("/v1/chat/completions should return 499 when cancellation is requested")
        if cancellation_chat_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions cancellation should return application/json")
        assert_content_length(
            "/v1/chat/completions cancellation", cancellation_chat_headers, cancellation_chat_body
        )
        if b"private" in cancellation_chat_body:
            raise RuntimeError("/v1/chat/completions cancellation must not expose private response markers")
        assert_cancellation_payload(
            "/v1/chat/completions cancellation", json.loads(cancellation_chat_body)
        )

        combined_status, combined_reason, combined_headers, combined_body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            {
                "model": "local-fixture",
                "prompt": "hello",
                "stream": False,
                "max_tokens": 4,
                "top_p": 0.7,
                "seed": 8,
                "n": 2,
                "timeout_ms": 0,
                "cancel_request": True,
            },
            timeout=1.0,
        )
        if combined_status != 499 or combined_reason != "Client Closed Request":
            raise RuntimeError("/v1/completions should keep cancellation precedence over timeout")
        if combined_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions combined control response should return application/json")
        assert_content_length("/v1/completions combined", combined_headers, combined_body)
        if b"private" in combined_body:
            raise RuntimeError("/v1/completions combined control response must not expose private response markers")
        assert_cancellation_payload("/v1/completions combined", json.loads(combined_body))

        blocked_status, blocked_reason, blocked_headers, blocked_body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            {
                "model": "local-fixture",
                "prompt": "hello",
                "stream": False,
                "max_tokens": 4,
                "top_p": 0.7,
                "seed": 8,
                "n": 5,
            },
            timeout=1.0,
        )
        if blocked_status != 501 or blocked_reason != "Not Implemented":
            raise RuntimeError("/v1/completions should stay 501 when n exceeds the sampled multi-choice preview limit")
        if blocked_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions should keep application/json on blocked sampled multi-choice preview")
        assert_content_length("/v1/completions blocked", blocked_headers, blocked_body)
        assert_sampling_multi_choice_limit_block(
            "/v1/completions blocked",
            json.loads(blocked_body),
            expected_top_p=0.7,
            expected_seed=base_completion_seed,
            expected_max=4,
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
