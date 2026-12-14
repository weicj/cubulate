#!/usr/bin/env python3

import json
import pathlib
import subprocess
import sys
import time

import serve_public_openai_preview_sampling_smoke as sampling_smoke
import serve_smoke


def assert_content_length(endpoint: str, headers: dict[str, str], body: bytes) -> None:
    content_length = headers.get("content-length")
    if content_length is None:
        raise RuntimeError(f"{endpoint} missing Content-Length")
    if int(content_length) != len(body):
        raise RuntimeError(f"{endpoint} had mismatched Content-Length")


def parse_sse_events(endpoint: str, body: bytes) -> list[str]:
    blocks = [block for block in body.decode().split("\n\n") if block]
    if len(blocks) != 3:
        raise RuntimeError(f"{endpoint} should return exactly 3 SSE events")
    events: list[str] = []
    for block in blocks:
        if not block.startswith("data: "):
            raise RuntimeError(f"{endpoint} returned a malformed SSE event")
        events.append(block[len("data: ") :])
    return events


def parse_include_usage_sse_events(endpoint: str, body: bytes) -> list[str]:
    blocks = [block for block in body.decode().split("\n\n") if block]
    if len(blocks) != 4:
        raise RuntimeError(f"{endpoint} should return exactly 4 SSE events")
    events: list[str] = []
    for block in blocks:
        if not block.startswith("data: "):
            raise RuntimeError(f"{endpoint} returned a malformed SSE event")
        events.append(block[len("data: ") :])
    return events


def assert_stream_usage_chunk(
    endpoint: str, payload: dict, expected_object: str, expected_model: str
) -> None:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    if payload.get("object") != expected_object:
        raise RuntimeError(f"{endpoint} had unexpected usage chunk object")
    if payload.get("model") != expected_model:
        raise RuntimeError(f"{endpoint} should preserve model on usage chunk")
    if payload.get("choices") != []:
        raise RuntimeError(f"{endpoint} should return an empty choices array on usage chunk")
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        raise RuntimeError(f"{endpoint} should return usage object on usage chunk")
    if usage.get("total_tokens") != usage.get("prompt_tokens") + usage.get("completion_tokens"):
        raise RuntimeError(f"{endpoint} should keep usage totals coherent on usage chunk")


def assert_completion_chunk(endpoint: str, payload: dict, expect_finish_reason: bool) -> None:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    if payload.get("object") != "text_completion":
        raise RuntimeError(f"{endpoint} had unexpected completion chunk object")
    if not isinstance(payload.get("id"), str) or "private" in payload["id"]:
        raise RuntimeError(f"{endpoint} had unexpected completion chunk id")
    if not isinstance(payload.get("model"), str) or not payload["model"]:
        raise RuntimeError(f"{endpoint} had unexpected model")
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise RuntimeError(f"{endpoint} should return exactly one chunk choice")
    choice = choices[0]
    if choice.get("index") != 0:
        raise RuntimeError(f"{endpoint} should return choice index 0")
    if not isinstance(choice.get("text"), str):
        raise RuntimeError(f"{endpoint} should return chunk text")
    if expect_finish_reason:
        if not isinstance(choice.get("finish_reason"), str) or not choice["finish_reason"]:
            raise RuntimeError(f"{endpoint} should return a final finish_reason")
    elif choice.get("finish_reason") is not None:
        raise RuntimeError(f"{endpoint} should keep finish_reason null before final chunk")


def assert_chat_chunk(endpoint: str, payload: dict, expect_finish_reason: bool) -> None:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    if payload.get("object") != "chat.completion.chunk":
        raise RuntimeError(f"{endpoint} had unexpected chat chunk object")
    if not isinstance(payload.get("id"), str) or "private" in payload["id"]:
        raise RuntimeError(f"{endpoint} had unexpected chat chunk id")
    if not isinstance(payload.get("model"), str) or not payload["model"]:
        raise RuntimeError(f"{endpoint} had unexpected model")
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise RuntimeError(f"{endpoint} should return exactly one chunk choice")
    choice = choices[0]
    if choice.get("index") != 0:
        raise RuntimeError(f"{endpoint} should return choice index 0")
    delta = choice.get("delta")
    if not isinstance(delta, dict):
        raise RuntimeError(f"{endpoint} should return a delta object")
    if expect_finish_reason:
        if delta != {}:
            raise RuntimeError(f"{endpoint} should end with an empty delta")
        if not isinstance(choice.get("finish_reason"), str) or not choice["finish_reason"]:
            raise RuntimeError(f"{endpoint} should return a final finish_reason")
    else:
        if delta.get("role") != "assistant":
            raise RuntimeError(f"{endpoint} should emit assistant role in the first chunk")
        if not isinstance(delta.get("content"), str):
            raise RuntimeError(f"{endpoint} should emit chunk content")
        if choice.get("finish_reason") is not None:
            raise RuntimeError(f"{endpoint} should keep finish_reason null before final chunk")


def assert_sampling_streaming_preview_block(
    endpoint: str,
    payload: dict,
    *,
    expected_top_p: float,
    expected_seed: int,
    expected_n: int,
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
    if request_parse.get("temperature_present") is not False:
        raise RuntimeError(f"{endpoint} should keep temperature omitted for top-p-only sampling")
    if request_parse.get("n") != expected_n:
        raise RuntimeError(f"{endpoint} should preserve requested n")
    if request_parse.get("seed_present") is not True or request_parse.get("seed") != expected_seed:
        raise RuntimeError(f"{endpoint} should preserve sampling seed")
    preview = payload.get("generation_request_preview")
    if not isinstance(preview, dict):
        raise RuntimeError(f"{endpoint} should include generation_request_preview")
    internal_request = preview.get("internal_request")
    if not isinstance(internal_request, dict):
        raise RuntimeError(f"{endpoint} should include internal_request preview")
    if internal_request.get("stream_requested") is not True:
        raise RuntimeError(f"{endpoint} should preview stream_requested=true")
    if internal_request.get("streaming_supported") is not True:
        raise RuntimeError(f"{endpoint} should preview streaming_supported=true")
    if internal_request.get("sampling_requested") is not True:
        raise RuntimeError(f"{endpoint} should preview sampling_requested=true")
    if internal_request.get("sampling_supported") is not True:
        raise RuntimeError(f"{endpoint} should preview sampling_supported=true")
    if internal_request.get("seed_present") is not True or internal_request.get("seed") != expected_seed:
        raise RuntimeError(f"{endpoint} should preview seed")
    if internal_request.get("top_p_present") is not True or internal_request.get("top_p") != expected_top_p:
        raise RuntimeError(f"{endpoint} should preview top_p")
    if internal_request.get("multi_choice_supported") is not False:
        raise RuntimeError(f"{endpoint} should keep multi_choice unsupported in this lane")
    if internal_request.get("n") != expected_n:
        raise RuntimeError(f"{endpoint} should preview requested n")


def exercise_non_streaming_surface(base_url: str) -> None:
    completion_request = {
        "model": "local-fixture",
        "prompt": "hello",
        "stream": False,
        "max_tokens": 4,
        "top_p": 0.7,
        "seed": 8,
    }
    completions_status, completions_reason, completions_headers, completions_body = (
        serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            completion_request,
            timeout=1.0,
        )
    )
    if completions_status != 200 or completions_reason != "OK":
        raise RuntimeError("/v1/completions should return 200 OK JSON under preview sampling-streaming policy")
    if completions_headers.get("content-type") != "application/json":
        raise RuntimeError("/v1/completions should return application/json on non-streaming requests")
    assert_content_length("/v1/completions non-stream", completions_headers, completions_body)
    if b"private" in completions_body:
        raise RuntimeError("/v1/completions non-stream must not expose private response markers")
    first_completion_payload = json.loads(completions_body)
    sampling_smoke.assert_completion_payload("/v1/completions non-stream", first_completion_payload)

    repeat_status, repeat_reason, repeat_headers, repeat_body = serve_smoke.post_json_with_headers(
        f"{base_url}/v1/completions",
        completion_request,
        timeout=1.0,
    )
    if repeat_status != 200 or repeat_reason != "OK":
        raise RuntimeError("/v1/completions non-stream should stay reproducible for the same sampling seed")
    if repeat_headers.get("content-type") != "application/json":
        raise RuntimeError("/v1/completions non-stream repeat should return application/json")
    assert_content_length("/v1/completions non-stream repeat", repeat_headers, repeat_body)
    repeat_completion_payload = json.loads(repeat_body)
    sampling_smoke.assert_completion_payload("/v1/completions non-stream repeat", repeat_completion_payload)
    if repeat_completion_payload["choices"][0]["text"] != first_completion_payload["choices"][0]["text"]:
        raise RuntimeError("/v1/completions non-stream responses should be reproducible for the same seed")
    if (
        repeat_completion_payload["choices"][0]["finish_reason"]
        != first_completion_payload["choices"][0]["finish_reason"]
    ):
        raise RuntimeError("/v1/completions non-stream finish_reason should be reproducible for the same seed")

    chat_request = {
        "model": "local-fixture",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": False,
        "max_completion_tokens": 3,
        "top_p": 0.7,
        "seed": 8,
    }
    chat_status, chat_reason, chat_headers, chat_body = serve_smoke.post_json_with_headers(
        f"{base_url}/v1/chat/completions",
        chat_request,
        timeout=1.0,
    )
    if chat_status != 200 or chat_reason != "OK":
        raise RuntimeError("/v1/chat/completions should return 200 OK JSON under preview sampling-streaming policy")
    if chat_headers.get("content-type") != "application/json":
        raise RuntimeError("/v1/chat/completions should return application/json on non-streaming requests")
    assert_content_length("/v1/chat/completions non-stream", chat_headers, chat_body)
    if b"private" in chat_body:
        raise RuntimeError("/v1/chat/completions non-stream must not expose private response markers")
    first_chat_payload = json.loads(chat_body)
    sampling_smoke.assert_chat_payload("/v1/chat/completions non-stream", first_chat_payload)

    chat_repeat_status, chat_repeat_reason, chat_repeat_headers, chat_repeat_body = (
        serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            chat_request,
            timeout=1.0,
        )
    )
    if chat_repeat_status != 200 or chat_repeat_reason != "OK":
        raise RuntimeError("/v1/chat/completions non-stream should stay reproducible for the same sampling seed")
    if chat_repeat_headers.get("content-type") != "application/json":
        raise RuntimeError("/v1/chat/completions non-stream repeat should return application/json")
    assert_content_length("/v1/chat/completions non-stream repeat", chat_repeat_headers, chat_repeat_body)
    repeat_chat_payload = json.loads(chat_repeat_body)
    sampling_smoke.assert_chat_payload("/v1/chat/completions non-stream repeat", repeat_chat_payload)
    if repeat_chat_payload["choices"][0]["message"]["content"] != first_chat_payload["choices"][0]["message"]["content"]:
        raise RuntimeError("/v1/chat/completions non-stream responses should be reproducible for the same seed")
    if (
        repeat_chat_payload["choices"][0]["finish_reason"]
        != first_chat_payload["choices"][0]["finish_reason"]
    ):
        raise RuntimeError("/v1/chat/completions non-stream finish_reason should be reproducible for the same seed")


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: serve_public_openai_preview_sampling_streaming_smoke.py <nexallm-binary> <model.gguf> [serve args...]",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = sys.argv[2]
    extra_args = sys.argv[3:]
    extra_args, expected_policy_mode = serve_smoke.remove_option_value(
        extra_args, "--test-expected-policy-mode"
    )
    if expected_policy_mode is None:
        expected_policy_mode = "preview_sampling_streaming_openai_generation_requested"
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
        if policy["mode"] != expected_policy_mode:
            raise RuntimeError("runtime-state should report preview sampling-streaming generation policy mode")
        if policy["public_generation_enabled"] is not True:
            raise RuntimeError("runtime-state should enable public_generation_enabled")
        if policy["openai_compatible_generation"] is not True:
            raise RuntimeError("runtime-state should enable openai_compatible_generation")
        if policy["public_non_streaming_response_enabled"] is not True:
            raise RuntimeError("runtime-state should keep public_non_streaming_response_enabled true")
        if policy["streaming_enabled"] is not True:
            raise RuntimeError("runtime-state should enable streaming_enabled")
        if policy["sampling_enabled"] is not True:
            raise RuntimeError("runtime-state should enable sampling_enabled")
        if policy["timeout_enforcement_enabled"] is not False:
            raise RuntimeError("runtime-state should keep timeout disabled")
        if policy["cancellation_enabled"] is not False:
            raise RuntimeError("runtime-state should keep cancellation disabled")
        capabilities = json.loads(serve_smoke.fetch(f"{base_url}/v1/capabilities", timeout=1.0))
        serve_smoke.assert_public_openai_preview_control_plane(
            "capabilities",
            capabilities,
            expect_non_streaming_public=True,
            expect_streaming_public=True,
            expect_timeout_public=False,
            expect_cancellation_public=False,
        )
        serve_smoke.assert_public_openai_preview_control_plane(
            "runtime-state",
            runtime_state,
            expect_non_streaming_public=True,
            expect_streaming_public=True,
            expect_timeout_public=False,
            expect_cancellation_public=False,
        )

        exercise_non_streaming_surface(base_url)

        completion_request = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": True,
            "max_tokens": 4,
            "top_p": 0.7,
            "seed": 8,
        }
        completions_status, completions_reason, completions_headers, completions_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/completions",
                completion_request,
                timeout=1.0,
            )
        )
        if completions_status != 200 or completions_reason != "OK":
            raise RuntimeError("/v1/completions should return 200 OK under preview sampling-streaming policy")
        if completions_headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/completions should return text/event-stream")
        assert_content_length("/v1/completions", completions_headers, completions_body)
        if b"private" in completions_body:
            raise RuntimeError("/v1/completions must not expose private response markers")
        completion_events = parse_sse_events("/v1/completions", completions_body)
        assert_completion_chunk("/v1/completions", json.loads(completion_events[0]), expect_finish_reason=False)
        assert_completion_chunk("/v1/completions", json.loads(completion_events[1]), expect_finish_reason=True)
        if completion_events[2] != "[DONE]":
            raise RuntimeError("/v1/completions should end with [DONE]")

        repeat_status, repeat_reason, repeat_headers, repeat_body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            completion_request,
            timeout=1.0,
        )
        if repeat_status != 200 or repeat_reason != "OK":
            raise RuntimeError("/v1/completions should stay reproducible for the same sampling seed")
        if repeat_headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/completions repeat should return text/event-stream")
        assert_content_length("/v1/completions repeat", repeat_headers, repeat_body)
        repeat_events = parse_sse_events("/v1/completions repeat", repeat_body)
        repeat_completion_first = json.loads(repeat_events[0])
        repeat_completion_final = json.loads(repeat_events[1])
        completion_first = json.loads(completion_events[0])
        completion_final = json.loads(completion_events[1])
        if (
            repeat_completion_first["choices"][0]["text"]
            != completion_first["choices"][0]["text"]
        ):
            raise RuntimeError("/v1/completions streaming events should be reproducible for the same seed")
        if (
            repeat_completion_final["choices"][0]["finish_reason"]
            != completion_final["choices"][0]["finish_reason"]
        ):
            raise RuntimeError(
                "/v1/completions streaming final finish_reason should be reproducible for the same seed"
            )

        completion_include_usage_request = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": 4,
            "top_p": 0.7,
            "seed": 8,
        }
        completion_include_usage_status, completion_include_usage_reason, completion_include_usage_headers, completion_include_usage_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/completions",
                completion_include_usage_request,
                timeout=1.0,
            )
        )
        if completion_include_usage_status != 200 or completion_include_usage_reason != "OK":
            raise RuntimeError("/v1/completions should accept include_usage under preview sampling-streaming policy")
        if completion_include_usage_headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/completions include_usage should return text/event-stream")
        assert_content_length(
            "/v1/completions include_usage",
            completion_include_usage_headers,
            completion_include_usage_body,
        )
        if b"private" in completion_include_usage_body:
            raise RuntimeError("/v1/completions include_usage must not expose private response markers")
        completion_include_usage_events = parse_include_usage_sse_events(
            "/v1/completions include_usage", completion_include_usage_body
        )
        first_chunk = json.loads(completion_include_usage_events[0])
        assert_completion_chunk("/v1/completions include_usage", first_chunk, expect_finish_reason=False)
        if first_chunk.get("usage", "missing") is not None:
            raise RuntimeError("/v1/completions include_usage first chunk should carry usage=null")
        final_chunk = json.loads(completion_include_usage_events[1])
        assert_completion_chunk("/v1/completions include_usage", final_chunk, expect_finish_reason=True)
        if final_chunk.get("usage", "missing") is not None:
            raise RuntimeError("/v1/completions include_usage final chunk should carry usage=null")
        assert_stream_usage_chunk(
            "/v1/completions include_usage",
            json.loads(completion_include_usage_events[2]),
            expected_object="text_completion",
            expected_model=first_chunk.get("model"),
        )
        if completion_include_usage_events[3] != "[DONE]":
            raise RuntimeError("/v1/completions include_usage should end with [DONE]")

        chat_request = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
            "max_completion_tokens": 3,
            "top_p": 0.7,
            "seed": 8,
        }
        chat_status, chat_reason, chat_headers, chat_body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            chat_request,
            timeout=1.0,
        )
        if chat_status != 200 or chat_reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should return 200 OK under preview sampling-streaming policy"
            )
        if chat_headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/chat/completions should return text/event-stream")
        assert_content_length("/v1/chat/completions", chat_headers, chat_body)
        if b"private" in chat_body:
            raise RuntimeError("/v1/chat/completions must not expose private response markers")
        chat_events = parse_sse_events("/v1/chat/completions", chat_body)
        assert_chat_chunk("/v1/chat/completions", json.loads(chat_events[0]), expect_finish_reason=False)
        assert_chat_chunk("/v1/chat/completions", json.loads(chat_events[1]), expect_finish_reason=True)
        if chat_events[2] != "[DONE]":
            raise RuntimeError("/v1/chat/completions should end with [DONE]")

        chat_repeat_status, chat_repeat_reason, chat_repeat_headers, chat_repeat_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/chat/completions",
                chat_request,
                timeout=1.0,
            )
        )
        if chat_repeat_status != 200 or chat_repeat_reason != "OK":
            raise RuntimeError("/v1/chat/completions should stay reproducible for the same sampling seed")
        if chat_repeat_headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/chat/completions repeat should return text/event-stream")
        assert_content_length("/v1/chat/completions repeat", chat_repeat_headers, chat_repeat_body)
        chat_repeat_events = parse_sse_events("/v1/chat/completions repeat", chat_repeat_body)
        chat_repeat_first = json.loads(chat_repeat_events[0])
        chat_repeat_final = json.loads(chat_repeat_events[1])
        chat_first = json.loads(chat_events[0])
        chat_final = json.loads(chat_events[1])
        if (
            chat_repeat_first["choices"][0]["delta"]["content"]
            != chat_first["choices"][0]["delta"]["content"]
        ):
            raise RuntimeError("/v1/chat/completions streaming events should be reproducible for the same seed")
        if (
            chat_repeat_final["choices"][0]["finish_reason"]
            != chat_final["choices"][0]["finish_reason"]
        ):
            raise RuntimeError(
                "/v1/chat/completions streaming final finish_reason should be reproducible for the same seed"
            )

        chat_include_usage_request = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "top_p": 0.7,
            "seed": 8,
        }
        chat_include_usage_status, chat_include_usage_reason, chat_include_usage_headers, chat_include_usage_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/chat/completions",
                chat_include_usage_request,
                timeout=1.0,
            )
        )
        if chat_include_usage_status != 200 or chat_include_usage_reason != "OK":
            raise RuntimeError("/v1/chat/completions should accept include_usage under preview sampling-streaming policy")
        if chat_include_usage_headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/chat/completions include_usage should return text/event-stream")
        assert_content_length(
            "/v1/chat/completions include_usage",
            chat_include_usage_headers,
            chat_include_usage_body,
        )
        if b"private" in chat_include_usage_body:
            raise RuntimeError("/v1/chat/completions include_usage must not expose private response markers")
        chat_include_usage_events = parse_include_usage_sse_events(
            "/v1/chat/completions include_usage", chat_include_usage_body
        )
        first_chunk = json.loads(chat_include_usage_events[0])
        assert_chat_chunk("/v1/chat/completions include_usage", first_chunk, expect_finish_reason=False)
        if first_chunk.get("usage", "missing") is not None:
            raise RuntimeError("/v1/chat/completions include_usage first chunk should carry usage=null")
        final_chunk = json.loads(chat_include_usage_events[1])
        assert_chat_chunk("/v1/chat/completions include_usage", final_chunk, expect_finish_reason=True)
        if final_chunk.get("usage", "missing") is not None:
            raise RuntimeError("/v1/chat/completions include_usage final chunk should carry usage=null")
        assert_stream_usage_chunk(
            "/v1/chat/completions include_usage",
            json.loads(chat_include_usage_events[2]),
            expected_object="chat.completion.chunk",
            expected_model=first_chunk.get("model"),
        )
        if chat_include_usage_events[3] != "[DONE]":
            raise RuntimeError("/v1/chat/completions include_usage should end with [DONE]")

        blocked_status, blocked_reason, blocked_headers, blocked_body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            {
                "model": "local-fixture",
                "prompt": "hello",
                "stream": True,
                "max_tokens": 4,
                "top_p": 0.7,
                "seed": 8,
                "n": 2,
            },
            timeout=1.0,
        )
        if blocked_status != 501 or blocked_reason != "Not Implemented":
            raise RuntimeError(
                "/v1/completions should stay 501 when multi-choice is requested in the sampling-streaming lane"
            )
        if blocked_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions should keep application/json on blocked sampling-streaming preview")
        assert_content_length("/v1/completions blocked", blocked_headers, blocked_body)
        assert_sampling_streaming_preview_block(
            "/v1/completions blocked",
            json.loads(blocked_body),
            expected_top_p=0.7,
            expected_seed=8,
            expected_n=2,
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
