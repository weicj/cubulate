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


def assert_completion_payload(
    endpoint: str, payload: dict, expected_text: str, expected_finish_reason: str
) -> None:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    if payload.get("object") != "text_completion":
        raise RuntimeError(f"{endpoint} had unexpected object")
    if not isinstance(payload.get("id"), str) or "private" in payload["id"]:
        raise RuntimeError(f"{endpoint} had unexpected completion id")
    if not isinstance(payload.get("model"), str) or not payload["model"]:
        raise RuntimeError(f"{endpoint} had unexpected model")
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise RuntimeError(f"{endpoint} should return exactly one choice")
    choice = choices[0]
    if choice.get("index") != 0:
        raise RuntimeError(f"{endpoint} should return choice index 0")
    if choice.get("text") != expected_text:
        raise RuntimeError(f"{endpoint} should return the expected text content")
    if choice.get("finish_reason") != expected_finish_reason:
        raise RuntimeError(f"{endpoint} should return finish_reason={expected_finish_reason}")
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


def assert_chat_payload(
    endpoint: str, payload: dict, expected_text: str, expected_finish_reason: str
) -> None:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    if payload.get("object") != "chat.completion":
        raise RuntimeError(f"{endpoint} had unexpected object")
    if not isinstance(payload.get("id"), str) or "private" in payload["id"]:
        raise RuntimeError(f"{endpoint} had unexpected chat completion id")
    if not isinstance(payload.get("model"), str) or not payload["model"]:
        raise RuntimeError(f"{endpoint} had unexpected model")
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise RuntimeError(f"{endpoint} should return exactly one choice")
    choice = choices[0]
    if choice.get("index") != 0:
        raise RuntimeError(f"{endpoint} should return choice index 0")
    message = choice.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise RuntimeError(f"{endpoint} should return assistant message")
    if message.get("content") != expected_text:
        raise RuntimeError(f"{endpoint} should return the expected chat content")
    if choice.get("finish_reason") != expected_finish_reason:
        raise RuntimeError(f"{endpoint} should return finish_reason={expected_finish_reason}")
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


def assert_stop_limit_block(endpoint: str, payload: dict, expected_max: int) -> None:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    if payload.get("error", {}).get("type") != "not_implemented":
        raise RuntimeError(f"{endpoint} should stay on the unsupported envelope when stop exceeds the limit")
    request_parse = payload.get("request_parse")
    if not isinstance(request_parse, dict) or request_parse.get("stop_sequence_count") != expected_max + 1:
        raise RuntimeError(f"{endpoint} should preserve the requested over-limit stop count")
    preview = payload.get("generation_request_preview")
    if not isinstance(preview, dict):
        raise RuntimeError(f"{endpoint} should include generation_request_preview")
    internal_request = preview.get("internal_request")
    if not isinstance(internal_request, dict):
        raise RuntimeError(f"{endpoint} should include internal_request preview")
    if internal_request.get("stop_sequence_supported") is not True:
        raise RuntimeError(f"{endpoint} should report stop-sequence preview support")
    if internal_request.get("max_stop_sequence_count") != expected_max:
        raise RuntimeError(f"{endpoint} should report the preview max_stop_sequence_count")


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: serve_public_openai_preview_stop_multi_sequence_timeout_cancellation_smoke.py "
            "<nexallm-binary> <model.gguf> [serve args...]",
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
        if policy["mode"] != "preview_stop_multi_sequence_timeout_cancellation_openai_generation_requested":
            raise RuntimeError(
                "runtime-state should report preview stop multi-sequence+timeout+cancellation generation policy mode"
            )
        if policy["public_generation_enabled"] is not True:
            raise RuntimeError("runtime-state should enable public_generation_enabled")
        if policy["openai_compatible_generation"] is not True:
            raise RuntimeError("runtime-state should enable openai_compatible_generation")
        if policy["public_non_streaming_response_enabled"] is not True:
            raise RuntimeError("runtime-state should enable public_non_streaming_response_enabled")
        if policy["streaming_enabled"] is not False:
            raise RuntimeError("runtime-state should keep streaming disabled")
        if policy["timeout_enforcement_enabled"] is not True:
            raise RuntimeError("runtime-state should enable timeout_enforcement_enabled")
        if policy["stop_sequence_enabled"] is not True:
            raise RuntimeError("runtime-state should enable stop_sequence_enabled")
        if policy["max_stop_sequence_count"] != 4:
            raise RuntimeError("runtime-state should report max_stop_sequence_count=4")
        if policy["cancellation_enabled"] is not True:
            raise RuntimeError("runtime-state should enable cancellation_enabled")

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

        completions_status, completions_reason, completions_headers, completions_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/completions",
                {
                    "model": "local-fixture",
                    "prompt": "hello",
                    "stream": False,
                    "max_tokens": 4,
                    "temperature": 0.0,
                    "timeout_ms": 1000,
                    "stop": ["</s>", "<s>"],
                },
                timeout=1.0,
            )
        )
        if completions_status != 200 or completions_reason != "OK":
            raise RuntimeError("/v1/completions should return 200 OK under combo stop multi-sequence/control policy")
        if completions_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions should return application/json")
        assert_content_length("/v1/completions", completions_headers, completions_body)
        if b"private" in completions_body:
            raise RuntimeError("/v1/completions must not expose private response markers")
        assert_completion_payload(
            "/v1/completions", json.loads(completions_body), expected_text="", expected_finish_reason="stop"
        )

        chat_status, chat_reason, chat_headers, chat_body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            {
                "model": "local-fixture",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
                "max_completion_tokens": 3,
                "temperature": 0.0,
                "timeout_ms": 1000,
                "stop": ["</s>", "<s>"],
            },
            timeout=1.0,
        )
        if chat_status != 200 or chat_reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should return 200 OK under combo stop multi-sequence/control policy"
            )
        if chat_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions should return application/json")
        assert_content_length("/v1/chat/completions", chat_headers, chat_body)
        if b"private" in chat_body:
            raise RuntimeError("/v1/chat/completions must not expose private response markers")
        assert_chat_payload(
            "/v1/chat/completions", json.loads(chat_body), expected_text="", expected_finish_reason="stop"
        )

        timeout_status, timeout_reason, timeout_headers, timeout_body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            {
                "model": "local-fixture",
                "prompt": "hello",
                "stream": False,
                "max_tokens": 4,
                "temperature": 0.0,
                "timeout_ms": 0,
                "stop": ["</s>", "<s>"],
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
                    "temperature": 0.0,
                    "timeout_ms": 0,
                    "stop": ["</s>", "<s>"],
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
                    "temperature": 0.0,
                    "timeout_ms": 1000,
                    "cancel_request": True,
                    "stop": ["</s>", "<s>"],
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
                    "temperature": 0.0,
                    "timeout_ms": 0,
                    "cancel_request": True,
                    "stop": ["</s>", "<s>"],
                },
                timeout=1.0,
            )
        )
        if cancellation_chat_status != 499 or cancellation_chat_reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should prefer 499 cancellation over timeout under combo policy"
            )
        if cancellation_chat_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions cancellation should return application/json")
        assert_content_length(
            "/v1/chat/completions cancellation",
            cancellation_chat_headers,
            cancellation_chat_body,
        )
        if b"private" in cancellation_chat_body:
            raise RuntimeError(
                "/v1/chat/completions cancellation must not expose private response markers"
            )
        assert_cancellation_payload(
            "/v1/chat/completions cancellation", json.loads(cancellation_chat_body)
        )

        multi_token_status, multi_token_reason, multi_token_headers, multi_token_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/completions",
                {
                    "model": "local-fixture",
                    "prompt": "hello",
                    "stream": False,
                    "max_tokens": 2,
                    "temperature": 0.0,
                    "timeout_ms": 1000,
                    "stop": [" hello", "</s>"],
                },
                timeout=1.0,
            )
        )
        if multi_token_status != 200 or multi_token_reason != "OK":
            raise RuntimeError(
                "/v1/completions should accept mixed multi-token stop strings under multi-sequence stop/control policy"
            )
        if multi_token_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions should keep application/json for mixed multi-token stop acceptance")
        assert_content_length("/v1/completions multi-token", multi_token_headers, multi_token_body)
        assert_completion_payload(
            "/v1/completions multi-token",
            json.loads(multi_token_body),
            expected_text="",
            expected_finish_reason="length",
        )

        blocked_status, blocked_reason, blocked_headers, blocked_body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            {
                "model": "local-fixture",
                "prompt": "hello",
                "stream": False,
                "max_tokens": 4,
                "temperature": 0.0,
                "timeout_ms": 1000,
                "stop": ["<s>", "</s>", "<s>", "</s>", "<s>"],
            },
            timeout=1.0,
        )
        if blocked_status != 501 or blocked_reason != "Not Implemented":
            raise RuntimeError("/v1/completions should stay on 501 when stop exceeds the multi-stop preview cap")
        if blocked_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions blocked stop should return application/json")
        assert_content_length("/v1/completions blocked stop", blocked_headers, blocked_body)
        if b"private" in blocked_body:
            raise RuntimeError("/v1/completions blocked stop must not expose private response markers")
        assert_stop_limit_block("/v1/completions blocked stop", json.loads(blocked_body), expected_max=4)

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
