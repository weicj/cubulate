#!/usr/bin/env python3

import json
import pathlib
import subprocess
import sys
import time

import serve_smoke
import serve_public_openai_preview_sampling_multi_choice_unified_smoke as sampling_multi_choice_unified_smoke


def assert_content_length(endpoint: str, headers: dict[str, str], body: bytes) -> None:
    content_length = headers.get("content-length")
    if content_length is None:
        raise RuntimeError(f"{endpoint} missing Content-Length")
    if int(content_length) != len(body):
        raise RuntimeError(f"{endpoint} had mismatched Content-Length")


def parse_sse_events(endpoint: str, body: bytes) -> list[str]:
    blocks = [block for block in body.decode().split("\n\n") if block]
    if not blocks:
        raise RuntimeError(f"{endpoint} should return SSE events")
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
    choices = payload.get("choices")
    if choices != []:
        raise RuntimeError(f"{endpoint} should return an empty choices array on usage chunk")
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        raise RuntimeError(f"{endpoint} should return usage object on usage chunk")
    if usage.get("total_tokens") != usage.get("prompt_tokens") + usage.get("completion_tokens"):
        raise RuntimeError(f"{endpoint} should keep usage totals coherent on usage chunk")


def assert_sse_error(endpoint: str, body: bytes, expected_code: str, expected_message: str) -> None:
    events = parse_sse_events(endpoint, body)
    if len(events) != 2:
        raise RuntimeError(f"{endpoint} should return exactly 2 SSE events for preview errors")
    payload = json.loads(events[0])
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    error = payload.get("error")
    if not isinstance(error, dict):
        raise RuntimeError(f"{endpoint} should return SSE error object")
    if error.get("type") != expected_code:
        raise RuntimeError(f"{endpoint} should return error.type={expected_code}")
    if error.get("code") != expected_code:
        raise RuntimeError(f"{endpoint} should return error.code={expected_code}")
    if error.get("message") != expected_message:
        raise RuntimeError(f"{endpoint} should return expected public preview message")
    if events[1] != "[DONE]":
        raise RuntimeError(f"{endpoint} should end preview error SSE with [DONE]")


def parse_multi_completion_chunk(
    endpoint: str, payload: dict, expected_n: int, expect_finish_reason: bool
) -> tuple[list[str], list[str | None]]:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    if payload.get("object") != "text_completion":
        raise RuntimeError(f"{endpoint} had unexpected completion chunk object")
    if not isinstance(payload.get("id"), str) or "private" in payload["id"]:
        raise RuntimeError(f"{endpoint} had unexpected completion chunk id")
    if not isinstance(payload.get("model"), str) or not payload["model"]:
        raise RuntimeError(f"{endpoint} had unexpected model")
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != expected_n:
        raise RuntimeError(f"{endpoint} should return exactly {expected_n} chunk choices")
    texts: list[str] = []
    finish_reasons: list[str | None] = []
    for index, choice in enumerate(choices):
        if choice.get("index") != index:
            raise RuntimeError(f"{endpoint} should return dense zero-based choice indices")
        text = choice.get("text")
        if not isinstance(text, str):
            raise RuntimeError(f"{endpoint} should return chunk text")
        texts.append(text)
        finish_reason = choice.get("finish_reason")
        if expect_finish_reason:
            if not isinstance(finish_reason, str) or not finish_reason:
                raise RuntimeError(f"{endpoint} should return a final finish_reason for every choice")
        elif finish_reason is not None:
            raise RuntimeError(f"{endpoint} should keep finish_reason null before final chunk")
        finish_reasons.append(finish_reason)
    if len(set(finish_reasons)) != 1:
        raise RuntimeError(f"{endpoint} should keep streamed finish_reason coherent across choices")
    return texts, finish_reasons


def parse_multi_chat_chunk(
    endpoint: str, payload: dict, expected_n: int, expect_finish_reason: bool
) -> tuple[list[str], list[str | None]]:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    if payload.get("object") != "chat.completion.chunk":
        raise RuntimeError(f"{endpoint} had unexpected chat chunk object")
    if not isinstance(payload.get("id"), str) or "private" in payload["id"]:
        raise RuntimeError(f"{endpoint} had unexpected chat chunk id")
    if not isinstance(payload.get("model"), str) or not payload["model"]:
        raise RuntimeError(f"{endpoint} had unexpected model")
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != expected_n:
        raise RuntimeError(f"{endpoint} should return exactly {expected_n} chunk choices")
    contents: list[str] = []
    finish_reasons: list[str | None] = []
    for index, choice in enumerate(choices):
        if choice.get("index") != index:
            raise RuntimeError(f"{endpoint} should return dense zero-based choice indices")
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            raise RuntimeError(f"{endpoint} should return a delta object")
        finish_reason = choice.get("finish_reason")
        if expect_finish_reason:
            if delta != {}:
                raise RuntimeError(f"{endpoint} should end with an empty delta")
            if not isinstance(finish_reason, str) or not finish_reason:
                raise RuntimeError(f"{endpoint} should return a final finish_reason for every choice")
        else:
            if delta.get("role") != "assistant":
                raise RuntimeError(f"{endpoint} should emit assistant role in the first chunk")
            content = delta.get("content")
            if not isinstance(content, str):
                raise RuntimeError(f"{endpoint} should emit chunk content")
            contents.append(content)
            if finish_reason is not None:
                raise RuntimeError(f"{endpoint} should keep finish_reason null before final chunk")
        finish_reasons.append(finish_reason)
    if len(set(finish_reasons)) != 1:
        raise RuntimeError(f"{endpoint} should keep streamed finish_reason coherent across choices")
    return contents, finish_reasons


def single_completion_stream_signature(base_url: str, seed: int) -> tuple[str, str]:
    status, reason, headers, body = serve_smoke.post_json_with_headers(
        f"{base_url}/v1/completions",
        {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": True,
            "max_tokens": 4,
            "top_p": 0.7,
            "seed": seed,
            "n": 1,
        },
        timeout=1.0,
    )
    if status != 200 or reason != "OK" or headers.get("content-type") != "text/event-stream":
        raise RuntimeError("/v1/completions single-choice stream should return 200 OK text/event-stream")
    events = parse_sse_events(f"/v1/completions seed {seed}", body)
    first_texts, _ = parse_multi_completion_chunk(
        f"/v1/completions seed {seed}", json.loads(events[0]), expected_n=1, expect_finish_reason=False
    )
    _, finish_reasons = parse_multi_completion_chunk(
        f"/v1/completions seed {seed} final", json.loads(events[1]), expected_n=1, expect_finish_reason=True
    )
    return first_texts[0], finish_reasons[0] or ""


def single_chat_stream_signature(base_url: str, seed: int) -> tuple[str, str]:
    status, reason, headers, body = serve_smoke.post_json_with_headers(
        f"{base_url}/v1/chat/completions",
        {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
            "max_completion_tokens": 3,
            "top_p": 0.7,
            "seed": seed,
            "n": 1,
        },
        timeout=1.0,
    )
    if status != 200 or reason != "OK" or headers.get("content-type") != "text/event-stream":
        raise RuntimeError("/v1/chat/completions single-choice stream should return 200 OK text/event-stream")
    events = parse_sse_events(f"/v1/chat/completions seed {seed}", body)
    first_contents, _ = parse_multi_chat_chunk(
        f"/v1/chat/completions seed {seed}", json.loads(events[0]), expected_n=1, expect_finish_reason=False
    )
    _, finish_reasons = parse_multi_chat_chunk(
        f"/v1/chat/completions seed {seed} final", json.loads(events[1]), expected_n=1, expect_finish_reason=True
    )
    return first_contents[0], finish_reasons[0] or ""


def find_distinct_completion_seed_window(base_url: str, seed_start: int, expected_n: int) -> tuple[int, list[str], list[str]]:
    for base_seed in range(seed_start, seed_start + 32):
        texts: list[str] = []
        finish_reasons: list[str] = []
        for offset in range(expected_n):
            text, finish_reason = single_completion_stream_signature(base_url, base_seed + offset)
            texts.append(text)
            finish_reasons.append(finish_reason)
        if len(set(texts)) > 1:
            return base_seed, texts, finish_reasons
    raise RuntimeError("/v1/completions could not find a distinct stream seed window for independent validation")


def find_distinct_chat_seed_window(base_url: str, seed_start: int, expected_n: int) -> tuple[int, list[str], list[str]]:
    for base_seed in range(seed_start, seed_start + 32):
        contents: list[str] = []
        finish_reasons: list[str] = []
        for offset in range(expected_n):
            content, finish_reason = single_chat_stream_signature(base_url, base_seed + offset)
            contents.append(content)
            finish_reasons.append(finish_reason)
        if len(set(contents)) > 1:
            return base_seed, contents, finish_reasons
    raise RuntimeError("/v1/chat/completions could not find a distinct stream seed window for independent validation")


def assert_sampling_multi_choice_streaming_preview_block(
    endpoint: str,
    payload: dict,
    *,
    expected_top_p: float,
    expected_seed: int,
    expected_n: int,
    expected_stop_count: int,
    expected_timeout_ms: int,
    expected_max: int,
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
        raise RuntimeError(f"{endpoint} should preserve the requested choice count")
    if request_parse.get("seed_present") is not True or request_parse.get("seed") != expected_seed:
        raise RuntimeError(f"{endpoint} should preserve sampling seed")
    if request_parse.get("stop_sequence_count") != expected_stop_count:
        raise RuntimeError(f"{endpoint} should preserve stop count")
    if request_parse.get("timeout_ms_present") is not True or request_parse.get("timeout_ms") != expected_timeout_ms:
        raise RuntimeError(f"{endpoint} should preserve timeout_ms")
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
    if internal_request.get("timeout_requested") is not True:
        raise RuntimeError(f"{endpoint} should preview timeout_requested=true")
    if internal_request.get("timeout_supported") is not True:
        raise RuntimeError(f"{endpoint} should preview timeout_supported=true")
    if internal_request.get("cancellation_supported") is not True:
        raise RuntimeError(f"{endpoint} should preview cancellation_supported=true")
    if internal_request.get("multi_choice_supported") is not True:
        raise RuntimeError(f"{endpoint} should preview multi_choice_supported=true")
    if internal_request.get("max_choice_count") != expected_max:
        raise RuntimeError(f"{endpoint} should preview max_choice_count")
    if internal_request.get("stop_sequence_supported") is not True:
        raise RuntimeError(f"{endpoint} should preview stop_sequence_supported=true")
    if internal_request.get("max_stop_sequence_count") != 4:
        raise RuntimeError(f"{endpoint} should preview max_stop_sequence_count=4")
    if internal_request.get("seed_present") is not True or internal_request.get("seed") != expected_seed:
        raise RuntimeError(f"{endpoint} should preview seed")
    if internal_request.get("top_p_present") is not True or internal_request.get("top_p") != expected_top_p:
        raise RuntimeError(f"{endpoint} should preview top_p")
    if internal_request.get("n") != expected_n:
        raise RuntimeError(f"{endpoint} should preview requested n")


def exercise_non_streaming_surface(base_url: str) -> None:
    base_completion_seed, expected_completion_texts, expected_completion_finish_reasons = (
        sampling_multi_choice_unified_smoke.find_distinct_completion_seed_window(
            base_url, seed_start=0, expected_n=3
        )
    )
    completion_request = {
        "model": "local-fixture",
        "prompt": sampling_multi_choice_unified_smoke.SEED_WINDOW_PROBE_TEXT,
        "stream": False,
        "max_tokens": 4,
        "top_p": 0.7,
        "seed": base_completion_seed,
        "n": 3,
        "stop": "<s>",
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
        raise RuntimeError(
            "/v1/completions should return 200 OK under preview sampling multi-choice streaming unified policy"
        )
    if completions_headers.get("content-type") != "application/json":
        raise RuntimeError("/v1/completions should return application/json on non-streaming requests")
    assert_content_length("/v1/completions non-stream", completions_headers, completions_body)
    if b"private" in completions_body:
        raise RuntimeError("/v1/completions non-stream must not expose private response markers")
    completions_payload = json.loads(completions_body)
    first_texts, first_finish_reasons = sampling_multi_choice_unified_smoke.assert_multi_completion_payload(
        "/v1/completions non-stream",
        completions_payload,
        expected_n=3,
        expected_finish_reason="stop",
    )
    if first_texts != expected_completion_texts:
        raise RuntimeError("/v1/completions non-stream should map each choice to its derived sampling seed")
    if first_finish_reasons != expected_completion_finish_reasons:
        raise RuntimeError("/v1/completions non-stream should keep derived-seed finish_reason alignment")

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
    repeat_payload = json.loads(repeat_body)
    repeat_texts, repeat_finish_reasons = sampling_multi_choice_unified_smoke.assert_multi_completion_payload(
        "/v1/completions non-stream repeat",
        repeat_payload,
        expected_n=3,
        expected_finish_reason="stop",
    )
    if repeat_texts != first_texts:
        raise RuntimeError("/v1/completions non-stream should be reproducible for the same sampling seed")
    if repeat_finish_reasons != first_finish_reasons:
        raise RuntimeError(
            "/v1/completions non-stream should keep finish_reason reproducible for the same seed"
        )

    base_chat_seed, expected_chat_contents, expected_chat_finish_reasons = (
        sampling_multi_choice_unified_smoke.find_distinct_chat_seed_window(
            base_url, seed_start=0, expected_n=2
        )
    )
    chat_request = {
        "model": "local-fixture",
        "messages": [
            {"role": "user", "content": sampling_multi_choice_unified_smoke.SEED_WINDOW_PROBE_TEXT}
        ],
        "stream": False,
        "max_completion_tokens": 3,
        "top_p": 0.7,
        "seed": base_chat_seed,
        "n": 2,
        "stop": "<s>",
        "timeout_ms": 1000,
    }
    chat_status, chat_reason, chat_headers, chat_body = serve_smoke.post_json_with_headers(
        f"{base_url}/v1/chat/completions",
        chat_request,
        timeout=1.0,
    )
    if chat_status != 200 or chat_reason != "OK":
        raise RuntimeError(
            "/v1/chat/completions should return 200 OK under preview sampling multi-choice streaming unified policy"
        )
    if chat_headers.get("content-type") != "application/json":
        raise RuntimeError("/v1/chat/completions should return application/json on non-streaming requests")
    assert_content_length("/v1/chat/completions non-stream", chat_headers, chat_body)
    if b"private" in chat_body:
        raise RuntimeError("/v1/chat/completions non-stream must not expose private response markers")
    chat_payload = json.loads(chat_body)
    first_contents, first_chat_finish_reasons = sampling_multi_choice_unified_smoke.assert_multi_chat_payload(
        "/v1/chat/completions non-stream",
        chat_payload,
        expected_n=2,
        expected_finish_reason="stop",
    )
    if first_contents != expected_chat_contents:
        raise RuntimeError("/v1/chat/completions non-stream should map each choice to its derived sampling seed")
    if first_chat_finish_reasons != expected_chat_finish_reasons:
        raise RuntimeError(
            "/v1/chat/completions non-stream should keep derived-seed finish_reason alignment"
        )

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
    chat_repeat_payload = json.loads(chat_repeat_body)
    repeat_contents, repeat_chat_finish_reasons = sampling_multi_choice_unified_smoke.assert_multi_chat_payload(
        "/v1/chat/completions non-stream repeat",
        chat_repeat_payload,
        expected_n=2,
        expected_finish_reason="stop",
    )
    if repeat_contents != first_contents:
        raise RuntimeError(
            "/v1/chat/completions non-stream should be reproducible for the same sampling seed"
        )
    if repeat_chat_finish_reasons != first_chat_finish_reasons:
        raise RuntimeError(
            "/v1/chat/completions non-stream should keep finish_reason reproducible for the same seed"
        )

    multi_stop_status, multi_stop_reason, multi_stop_headers, multi_stop_body = (
        serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            {
                "model": "local-fixture",
                "prompt": "hello",
                "stream": False,
                "max_tokens": 2,
                "top_p": 0.7,
                "seed": 0,
                "n": 3,
                "stop": [" hello", "</s>"],
                "timeout_ms": 1000,
            },
            timeout=1.0,
        )
    )
    if multi_stop_status != 200 or multi_stop_reason != "OK":
        raise RuntimeError(
            "/v1/completions should accept mixed multi-token stops under preview sampling multi-choice streaming unified policy"
        )
    if multi_stop_headers.get("content-type") != "application/json":
        raise RuntimeError("/v1/completions mixed multi-stop should return application/json")
    assert_content_length("/v1/completions mixed multi-stop", multi_stop_headers, multi_stop_body)
    if b"private" in multi_stop_body:
        raise RuntimeError("/v1/completions mixed multi-stop must not expose private response markers")
    sampling_multi_choice_unified_smoke.assert_multi_completion_payload(
        "/v1/completions mixed multi-stop",
        json.loads(multi_stop_body),
        expected_n=3,
        expected_finish_reason=None,
    )

    multi_stop_chat_status, multi_stop_chat_reason, multi_stop_chat_headers, multi_stop_chat_body = (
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
                "stop": [" hello", "</s>"],
                "timeout_ms": 1000,
            },
            timeout=1.0,
        )
    )
    if multi_stop_chat_status != 200 or multi_stop_chat_reason != "OK":
        raise RuntimeError(
            "/v1/chat/completions should accept mixed multi-token stops under preview sampling multi-choice streaming unified policy"
        )
    if multi_stop_chat_headers.get("content-type") != "application/json":
        raise RuntimeError("/v1/chat/completions mixed multi-stop should return application/json")
    assert_content_length(
        "/v1/chat/completions mixed multi-stop",
        multi_stop_chat_headers,
        multi_stop_chat_body,
    )
    if b"private" in multi_stop_chat_body:
        raise RuntimeError("/v1/chat/completions mixed multi-stop must not expose private response markers")
    sampling_multi_choice_unified_smoke.assert_multi_chat_payload(
        "/v1/chat/completions mixed multi-stop",
        json.loads(multi_stop_chat_body),
        expected_n=2,
        expected_finish_reason=None,
    )

    timeout_status, timeout_reason, timeout_headers, timeout_body = serve_smoke.post_json_with_headers(
        f"{base_url}/v1/completions",
        {
            "model": "local-fixture",
            "prompt": sampling_multi_choice_unified_smoke.SEED_WINDOW_PROBE_TEXT,
            "stream": False,
            "max_tokens": 4,
            "top_p": 0.7,
            "seed": 0,
            "n": 2,
            "stop": "<s>",
            "timeout_ms": 0,
        },
        timeout=1.0,
    )
    if timeout_status != 408 or timeout_reason != "Request Timeout":
        raise RuntimeError("/v1/completions should return 408 on non-stream sampled multi-choice timeout")
    if timeout_headers.get("content-type") != "application/json":
        raise RuntimeError("/v1/completions non-stream timeout should return application/json")
    assert_content_length("/v1/completions non-stream timeout", timeout_headers, timeout_body)
    if b"private" in timeout_body:
        raise RuntimeError("/v1/completions non-stream timeout must not expose private response markers")
    sampling_multi_choice_unified_smoke.assert_timeout_payload(
        "/v1/completions non-stream timeout",
        json.loads(timeout_body),
    )

    timeout_chat_status, timeout_chat_reason, timeout_chat_headers, timeout_chat_body = (
        serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            {
                "model": "local-fixture",
                "messages": [
                    {
                        "role": "user",
                        "content": sampling_multi_choice_unified_smoke.SEED_WINDOW_PROBE_TEXT,
                    }
                ],
                "stream": False,
                "max_completion_tokens": 3,
                "top_p": 0.7,
                "seed": 0,
                "n": 2,
                "stop": "<s>",
                "timeout_ms": 0,
            },
            timeout=1.0,
        )
    )
    if timeout_chat_status != 408 or timeout_chat_reason != "Request Timeout":
        raise RuntimeError("/v1/chat/completions should return 408 on non-stream sampled multi-choice timeout")
    if timeout_chat_headers.get("content-type") != "application/json":
        raise RuntimeError("/v1/chat/completions non-stream timeout should return application/json")
    assert_content_length(
        "/v1/chat/completions non-stream timeout",
        timeout_chat_headers,
        timeout_chat_body,
    )
    if b"private" in timeout_chat_body:
        raise RuntimeError("/v1/chat/completions non-stream timeout must not expose private response markers")
    sampling_multi_choice_unified_smoke.assert_timeout_payload(
        "/v1/chat/completions non-stream timeout",
        json.loads(timeout_chat_body),
    )

    cancellation_status, cancellation_reason, cancellation_headers, cancellation_body = (
        serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            {
                "model": "local-fixture",
                "prompt": sampling_multi_choice_unified_smoke.SEED_WINDOW_PROBE_TEXT,
                "stream": False,
                "max_tokens": 4,
                "top_p": 0.7,
                "seed": 0,
                "n": 2,
                "stop": "<s>",
                "timeout_ms": 1000,
                "cancel_request": True,
            },
            timeout=1.0,
        )
    )
    if cancellation_status != 499 or cancellation_reason != "Client Closed Request":
        raise RuntimeError("/v1/completions should return 499 on non-stream sampled multi-choice cancellation")
    if cancellation_headers.get("content-type") != "application/json":
        raise RuntimeError("/v1/completions non-stream cancellation should return application/json")
    assert_content_length(
        "/v1/completions non-stream cancellation",
        cancellation_headers,
        cancellation_body,
    )
    if b"private" in cancellation_body:
        raise RuntimeError(
            "/v1/completions non-stream cancellation must not expose private response markers"
        )
    sampling_multi_choice_unified_smoke.assert_cancellation_payload(
        "/v1/completions non-stream cancellation",
        json.loads(cancellation_body),
    )

    cancellation_chat_status, cancellation_chat_reason, cancellation_chat_headers, cancellation_chat_body = (
        serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            {
                "model": "local-fixture",
                "messages": [
                    {
                        "role": "user",
                        "content": sampling_multi_choice_unified_smoke.SEED_WINDOW_PROBE_TEXT,
                    }
                ],
                "stream": False,
                "max_completion_tokens": 3,
                "top_p": 0.7,
                "seed": 0,
                "n": 2,
                "stop": "<s>",
                "timeout_ms": 1000,
                "cancel_request": True,
            },
            timeout=1.0,
        )
    )
    if cancellation_chat_status != 499 or cancellation_chat_reason != "Client Closed Request":
        raise RuntimeError("/v1/chat/completions should return 499 on non-stream sampled multi-choice cancellation")
    if cancellation_chat_headers.get("content-type") != "application/json":
        raise RuntimeError("/v1/chat/completions non-stream cancellation should return application/json")
    assert_content_length(
        "/v1/chat/completions non-stream cancellation",
        cancellation_chat_headers,
        cancellation_chat_body,
    )
    if b"private" in cancellation_chat_body:
        raise RuntimeError(
            "/v1/chat/completions non-stream cancellation must not expose private response markers"
        )
    sampling_multi_choice_unified_smoke.assert_cancellation_payload(
        "/v1/chat/completions non-stream cancellation",
        json.loads(cancellation_chat_body),
    )

    combined_status, combined_reason, combined_headers, combined_body = serve_smoke.post_json_with_headers(
        f"{base_url}/v1/completions",
        {
            "model": "local-fixture",
            "prompt": sampling_multi_choice_unified_smoke.SEED_WINDOW_PROBE_TEXT,
            "stream": False,
            "max_tokens": 4,
            "top_p": 0.7,
            "seed": 0,
            "n": 2,
            "stop": "<s>",
            "timeout_ms": 0,
            "cancel_request": True,
        },
        timeout=1.0,
    )
    if combined_status != 499 or combined_reason != "Client Closed Request":
        raise RuntimeError("/v1/completions should keep cancellation precedence on non-stream sampled multi-choice requests")
    if combined_headers.get("content-type") != "application/json":
        raise RuntimeError("/v1/completions non-stream combined control should return application/json")
    assert_content_length("/v1/completions non-stream combined", combined_headers, combined_body)
    if b"private" in combined_body:
        raise RuntimeError("/v1/completions non-stream combined must not expose private response markers")
    sampling_multi_choice_unified_smoke.assert_cancellation_payload(
        "/v1/completions non-stream combined",
        json.loads(combined_body),
    )

    blocked_choice_status, blocked_choice_reason, blocked_choice_headers, blocked_choice_body = (
        serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            {
                "model": "local-fixture",
                "prompt": sampling_multi_choice_unified_smoke.SEED_WINDOW_PROBE_TEXT,
                "stream": False,
                "max_tokens": 4,
                "top_p": 0.7,
                "seed": 0,
                "n": 5,
                "stop": "<s>",
                "timeout_ms": 1000,
            },
            timeout=1.0,
        )
    )
    if blocked_choice_status != 501 or blocked_choice_reason != "Not Implemented":
        raise RuntimeError("/v1/completions should stay 501 when non-stream sampled multi-choice n exceeds the preview limit")
    if blocked_choice_headers.get("content-type") != "application/json":
        raise RuntimeError("/v1/completions blocked non-stream choice preview should return application/json")
    assert_content_length(
        "/v1/completions blocked non-stream choice",
        blocked_choice_headers,
        blocked_choice_body,
    )
    sampling_multi_choice_unified_smoke.assert_sampling_multi_choice_limit_block(
        "/v1/completions blocked non-stream choice",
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
                "prompt": sampling_multi_choice_unified_smoke.SEED_WINDOW_PROBE_TEXT,
                "stream": False,
                "max_tokens": 4,
                "top_p": 0.7,
                "seed": 0,
                "n": 2,
                "stop": ["<s>", "</s>", " hello", " world", "!"],
                "timeout_ms": 1000,
            },
            timeout=1.0,
        )
    )
    if blocked_stop_status != 501 or blocked_stop_reason != "Not Implemented":
        raise RuntimeError("/v1/completions should stay 501 when non-stream sampled multi-choice stop exceeds the preview limit")
    if blocked_stop_headers.get("content-type") != "application/json":
        raise RuntimeError("/v1/completions blocked non-stream stop preview should return application/json")
    assert_content_length(
        "/v1/completions blocked non-stream stop",
        blocked_stop_headers,
        blocked_stop_body,
    )
    sampling_multi_choice_unified_smoke.assert_sampling_multi_choice_stop_limit_block(
        "/v1/completions blocked non-stream stop",
        json.loads(blocked_stop_body),
        expected_top_p=0.7,
        expected_seed=0,
        expected_stop_max=4,
        expected_choice_max=4,
    )


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: serve_public_openai_preview_sampling_multi_choice_streaming_unified_smoke.py <nexallm-binary> <model.gguf> [serve args...]",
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
        if policy["mode"] != "preview_sampling_multi_choice_streaming_unified_openai_generation_requested":
            raise RuntimeError(
                "runtime-state should report preview sampling multi-choice streaming unified generation policy mode"
            )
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
        if policy["multi_choice_enabled"] is not True:
            raise RuntimeError("runtime-state should enable multi_choice_enabled")
        if policy["max_choice_count"] != 4:
            raise RuntimeError("runtime-state should report max_choice_count=4")
        if policy["timeout_enforcement_enabled"] is not True:
            raise RuntimeError("runtime-state should enable timeout enforcement")
        if policy["cancellation_enabled"] is not True:
            raise RuntimeError("runtime-state should enable cancellation")
        if policy["stop_sequence_enabled"] is not True:
            raise RuntimeError("runtime-state should enable stop_sequence_enabled")
        if policy["max_stop_sequence_count"] != 4:
            raise RuntimeError("runtime-state should report max_stop_sequence_count=4")
        capabilities = json.loads(serve_smoke.fetch(f"{base_url}/v1/capabilities", timeout=1.0))
        serve_smoke.assert_public_openai_preview_control_plane(
            "capabilities",
            capabilities,
            expect_non_streaming_public=True,
            expect_streaming_public=True,
            expect_timeout_public=True,
            expect_cancellation_public=True,
        )
        serve_smoke.assert_public_openai_preview_control_plane(
            "runtime-state",
            runtime_state,
            expect_non_streaming_public=True,
            expect_streaming_public=True,
            expect_timeout_public=True,
            expect_cancellation_public=True,
        )
        exercise_non_streaming_surface(base_url)

        base_completion_seed, expected_completion_texts, expected_completion_finish_reasons = (
            find_distinct_completion_seed_window(base_url, seed_start=8, expected_n=3)
        )
        completion_request = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": True,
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
            raise RuntimeError(
                "/v1/completions should return 200 OK under preview sampling multi-choice streaming policy"
            )
        if completions_headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/completions should return text/event-stream")
        assert_content_length("/v1/completions", completions_headers, completions_body)
        if b"private" in completions_body:
            raise RuntimeError("/v1/completions must not expose private response markers")
        completion_events = parse_sse_events("/v1/completions", completions_body)
        if len(completion_events) != 3:
            raise RuntimeError("/v1/completions should return exactly 3 SSE events")
        first_texts, _ = parse_multi_completion_chunk(
            "/v1/completions", json.loads(completion_events[0]), expected_n=3, expect_finish_reason=False
        )
        if first_texts != expected_completion_texts:
            raise RuntimeError("/v1/completions streaming should map each choice to its derived sampling seed")
        _, first_finish_reasons = parse_multi_completion_chunk(
            "/v1/completions", json.loads(completion_events[1]), expected_n=3, expect_finish_reason=True
        )
        normalized_first_finish_reasons = [reason or "" for reason in first_finish_reasons]
        if normalized_first_finish_reasons != expected_completion_finish_reasons:
            raise RuntimeError("/v1/completions streaming should keep derived-seed finish_reason alignment")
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
        if len(repeat_events) != 3:
            raise RuntimeError("/v1/completions repeat should return exactly 3 SSE events")
        repeat_first = json.loads(repeat_events[0])
        repeat_final = json.loads(repeat_events[1])
        repeat_texts, _ = parse_multi_completion_chunk(
            "/v1/completions repeat", repeat_first, expected_n=3, expect_finish_reason=False
        )
        if repeat_texts != first_texts:
            raise RuntimeError("/v1/completions streaming texts should be reproducible for the same seed")
        _, repeat_finish_reasons = parse_multi_completion_chunk(
            "/v1/completions repeat", repeat_final, expected_n=3, expect_finish_reason=True
        )
        if [reason or "" for reason in repeat_finish_reasons] != normalized_first_finish_reasons:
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
            "seed": base_completion_seed,
            "n": 3,
            "timeout_ms": 1000,
        }
        completion_include_usage_status, completion_include_usage_reason, completion_include_usage_headers, completion_include_usage_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/completions",
                completion_include_usage_request,
                timeout=1.0,
            )
        )
        if completion_include_usage_status != 200 or completion_include_usage_reason != "OK":
            raise RuntimeError(
                "/v1/completions should accept include_usage under preview sampling multi-choice streaming unified policy"
            )
        if completion_include_usage_headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/completions include_usage stream should return text/event-stream")
        assert_content_length(
            "/v1/completions include_usage stream",
            completion_include_usage_headers,
            completion_include_usage_body,
        )
        if b"private" in completion_include_usage_body:
            raise RuntimeError("/v1/completions include_usage stream must not expose private response markers")
        completion_include_usage_events = parse_sse_events(
            "/v1/completions include_usage stream", completion_include_usage_body
        )
        if len(completion_include_usage_events) != 4:
            raise RuntimeError("/v1/completions include_usage stream should return exactly 4 SSE events")
        first_chunk = json.loads(completion_include_usage_events[0])
        first_texts, _ = parse_multi_completion_chunk(
            "/v1/completions include_usage stream",
            first_chunk,
            expected_n=3,
            expect_finish_reason=False,
        )
        if first_texts != expected_completion_texts:
            raise RuntimeError("/v1/completions include_usage stream should map each choice to its derived sampling seed")
        if first_chunk.get("usage", "missing") is not None:
            raise RuntimeError("/v1/completions include_usage first chunk should carry usage=null")
        final_chunk = json.loads(completion_include_usage_events[1])
        _, finish_reasons = parse_multi_completion_chunk(
            "/v1/completions include_usage stream",
            final_chunk,
            expected_n=3,
            expect_finish_reason=True,
        )
        if [reason or "" for reason in finish_reasons] != expected_completion_finish_reasons:
            raise RuntimeError("/v1/completions include_usage stream should keep derived-seed finish_reason alignment")
        if final_chunk.get("usage", "missing") is not None:
            raise RuntimeError("/v1/completions include_usage final chunk should carry usage=null")
        assert_stream_usage_chunk(
            "/v1/completions include_usage stream",
            json.loads(completion_include_usage_events[2]),
            expected_object="text_completion",
            expected_model=first_chunk.get("model"),
        )
        if completion_include_usage_events[3] != "[DONE]":
            raise RuntimeError("/v1/completions include_usage stream should end with [DONE]")

        base_chat_seed, expected_chat_contents, expected_chat_finish_reasons = (
            find_distinct_chat_seed_window(base_url, seed_start=8, expected_n=2)
        )
        chat_request = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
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
            raise RuntimeError(
                "/v1/chat/completions should return 200 OK under preview sampling multi-choice streaming policy"
            )
        if chat_headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/chat/completions should return text/event-stream")
        assert_content_length("/v1/chat/completions", chat_headers, chat_body)
        if b"private" in chat_body:
            raise RuntimeError("/v1/chat/completions must not expose private response markers")
        chat_events = parse_sse_events("/v1/chat/completions", chat_body)
        if len(chat_events) != 3:
            raise RuntimeError("/v1/chat/completions should return exactly 3 SSE events")
        first_contents, _ = parse_multi_chat_chunk(
            "/v1/chat/completions", json.loads(chat_events[0]), expected_n=2, expect_finish_reason=False
        )
        if first_contents != expected_chat_contents:
            raise RuntimeError("/v1/chat/completions streaming should map each choice to its derived sampling seed")
        _, first_chat_finish_reasons = parse_multi_chat_chunk(
            "/v1/chat/completions", json.loads(chat_events[1]), expected_n=2, expect_finish_reason=True
        )
        normalized_first_chat_finish_reasons = [reason or "" for reason in first_chat_finish_reasons]
        if normalized_first_chat_finish_reasons != expected_chat_finish_reasons:
            raise RuntimeError("/v1/chat/completions streaming should keep derived-seed finish_reason alignment")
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
        if len(chat_repeat_events) != 3:
            raise RuntimeError("/v1/chat/completions repeat should return exactly 3 SSE events")
        chat_repeat_first = json.loads(chat_repeat_events[0])
        chat_repeat_final = json.loads(chat_repeat_events[1])
        repeat_contents, _ = parse_multi_chat_chunk(
            "/v1/chat/completions repeat", chat_repeat_first, expected_n=2, expect_finish_reason=False
        )
        if repeat_contents != first_contents:
            raise RuntimeError("/v1/chat/completions streaming contents should be reproducible for the same seed")
        _, repeat_chat_finish_reasons = parse_multi_chat_chunk(
            "/v1/chat/completions repeat", chat_repeat_final, expected_n=2, expect_finish_reason=True
        )
        if [reason or "" for reason in repeat_chat_finish_reasons] != normalized_first_chat_finish_reasons:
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
            "seed": base_chat_seed,
            "n": 2,
            "timeout_ms": 1000,
        }
        chat_include_usage_status, chat_include_usage_reason, chat_include_usage_headers, chat_include_usage_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/chat/completions",
                chat_include_usage_request,
                timeout=1.0,
            )
        )
        if chat_include_usage_status != 200 or chat_include_usage_reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept include_usage under preview sampling multi-choice streaming unified policy"
            )
        if chat_include_usage_headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/chat/completions include_usage stream should return text/event-stream")
        assert_content_length(
            "/v1/chat/completions include_usage stream",
            chat_include_usage_headers,
            chat_include_usage_body,
        )
        if b"private" in chat_include_usage_body:
            raise RuntimeError("/v1/chat/completions include_usage stream must not expose private response markers")
        chat_include_usage_events = parse_sse_events(
            "/v1/chat/completions include_usage stream", chat_include_usage_body
        )
        if len(chat_include_usage_events) != 4:
            raise RuntimeError("/v1/chat/completions include_usage stream should return exactly 4 SSE events")
        first_chunk = json.loads(chat_include_usage_events[0])
        first_contents, _ = parse_multi_chat_chunk(
            "/v1/chat/completions include_usage stream",
            first_chunk,
            expected_n=2,
            expect_finish_reason=False,
        )
        if first_contents != expected_chat_contents:
            raise RuntimeError("/v1/chat/completions include_usage stream should map each choice to its derived sampling seed")
        if first_chunk.get("usage", "missing") is not None:
            raise RuntimeError("/v1/chat/completions include_usage first chunk should carry usage=null")
        final_chunk = json.loads(chat_include_usage_events[1])
        _, finish_reasons = parse_multi_chat_chunk(
            "/v1/chat/completions include_usage stream",
            final_chunk,
            expected_n=2,
            expect_finish_reason=True,
        )
        if [reason or "" for reason in finish_reasons] != expected_chat_finish_reasons:
            raise RuntimeError("/v1/chat/completions include_usage stream should keep derived-seed finish_reason alignment")
        if final_chunk.get("usage", "missing") is not None:
            raise RuntimeError("/v1/chat/completions include_usage final chunk should carry usage=null")
        assert_stream_usage_chunk(
            "/v1/chat/completions include_usage stream",
            json.loads(chat_include_usage_events[2]),
            expected_object="chat.completion.chunk",
            expected_model=first_chunk.get("model"),
        )
        if chat_include_usage_events[3] != "[DONE]":
            raise RuntimeError("/v1/chat/completions include_usage stream should end with [DONE]")

        stop_completion_include_usage_status, stop_completion_include_usage_reason, stop_completion_include_usage_headers, stop_completion_include_usage_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/completions",
                {
                    "model": "local-fixture",
                    "prompt": "hello",
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "max_tokens": 4,
                    "top_p": 0.7,
                    "seed": 0,
                    "n": 2,
                    "stop": "<s>",
                    "timeout_ms": 1000,
                },
                timeout=1.0,
            )
        )
        if stop_completion_include_usage_status != 200 or stop_completion_include_usage_reason != "OK":
            raise RuntimeError(
                "/v1/completions should accept include_usage stream stop under sampled multi-choice streaming unified policy"
            )
        if stop_completion_include_usage_headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/completions include_usage stream stop should return text/event-stream")
        assert_content_length(
            "/v1/completions include_usage stream stop",
            stop_completion_include_usage_headers,
            stop_completion_include_usage_body,
        )
        if b"private" in stop_completion_include_usage_body:
            raise RuntimeError("/v1/completions include_usage stream stop must not expose private response markers")
        stop_completion_include_usage_events = parse_sse_events(
            "/v1/completions include_usage stream stop", stop_completion_include_usage_body
        )
        if len(stop_completion_include_usage_events) != 4:
            raise RuntimeError("/v1/completions include_usage stream stop should return exactly 4 SSE events")
        first_chunk = json.loads(stop_completion_include_usage_events[0])
        parse_multi_completion_chunk(
            "/v1/completions include_usage stream stop",
            first_chunk,
            expected_n=2,
            expect_finish_reason=False,
        )
        if first_chunk.get("usage", "missing") is not None:
            raise RuntimeError("/v1/completions include_usage stream stop first chunk should carry usage=null")
        final_chunk = json.loads(stop_completion_include_usage_events[1])
        _, stop_completion_include_usage_finish_reasons = parse_multi_completion_chunk(
            "/v1/completions include_usage stream stop",
            final_chunk,
            expected_n=2,
            expect_finish_reason=True,
        )
        if [reason or "" for reason in stop_completion_include_usage_finish_reasons] != ["stop", "stop"]:
            raise RuntimeError("/v1/completions include_usage stream stop should finish every choice with stop")
        if final_chunk.get("usage", "missing") is not None:
            raise RuntimeError("/v1/completions include_usage stream stop final chunk should carry usage=null")
        assert_stream_usage_chunk(
            "/v1/completions include_usage stream stop",
            json.loads(stop_completion_include_usage_events[2]),
            expected_object="text_completion",
            expected_model=first_chunk.get("model"),
        )
        if stop_completion_include_usage_events[3] != "[DONE]":
            raise RuntimeError("/v1/completions include_usage stream stop should end with [DONE]")

        timeout_status, timeout_reason, timeout_headers, timeout_body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            {
                "model": "local-fixture",
                "prompt": "hello",
                "stream": True,
                "max_tokens": 4,
                "top_p": 0.7,
                "seed": 8,
                "n": 2,
                "timeout_ms": 0,
            },
            timeout=1.0,
        )
        if timeout_status != 408 or timeout_reason != "Request Timeout":
            raise RuntimeError("/v1/completions should return 408 on sampled multi-choice streaming timeout")
        if timeout_headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/completions timeout should return text/event-stream")
        assert_content_length("/v1/completions timeout", timeout_headers, timeout_body)
        if b"private" in timeout_body:
            raise RuntimeError("/v1/completions timeout must not expose private response markers")
        assert_sse_error(
            "/v1/completions timeout",
            timeout_body,
            "request_timeout",
            "request exceeded preview timeout budget",
        )

        timeout_chat_status, timeout_chat_reason, timeout_chat_headers, timeout_chat_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/chat/completions",
                {
                    "model": "local-fixture",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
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
            raise RuntimeError("/v1/chat/completions should return 408 on sampled multi-choice streaming timeout")
        if timeout_chat_headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/chat/completions timeout should return text/event-stream")
        assert_content_length("/v1/chat/completions timeout", timeout_chat_headers, timeout_chat_body)
        if b"private" in timeout_chat_body:
            raise RuntimeError("/v1/chat/completions timeout must not expose private response markers")
        assert_sse_error(
            "/v1/chat/completions timeout",
            timeout_chat_body,
            "request_timeout",
            "request exceeded preview timeout budget",
        )

        cancellation_status, cancellation_reason, cancellation_headers, cancellation_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/completions",
                {
                    "model": "local-fixture",
                    "prompt": "hello",
                    "stream": True,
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
            raise RuntimeError("/v1/completions should return 499 on sampled multi-choice streaming cancellation")
        if cancellation_headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/completions cancellation should return text/event-stream")
        assert_content_length("/v1/completions cancellation", cancellation_headers, cancellation_body)
        if b"private" in cancellation_body:
            raise RuntimeError("/v1/completions cancellation must not expose private response markers")
        assert_sse_error(
            "/v1/completions cancellation",
            cancellation_body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
        )

        cancellation_chat_status, cancellation_chat_reason, cancellation_chat_headers, cancellation_chat_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/chat/completions",
                {
                    "model": "local-fixture",
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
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
            raise RuntimeError("/v1/chat/completions should return 499 on sampled multi-choice streaming cancellation")
        if cancellation_chat_headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/chat/completions cancellation should return text/event-stream")
        assert_content_length(
            "/v1/chat/completions cancellation", cancellation_chat_headers, cancellation_chat_body
        )
        if b"private" in cancellation_chat_body:
            raise RuntimeError("/v1/chat/completions cancellation must not expose private response markers")
        assert_sse_error(
            "/v1/chat/completions cancellation",
            cancellation_chat_body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
        )

        combined_status, combined_reason, combined_headers, combined_body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            {
                "model": "local-fixture",
                "prompt": "hello",
                "stream": True,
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
            raise RuntimeError(
                "/v1/completions should prefer cancellation over timeout on sampled multi-choice streaming"
            )
        if combined_headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/completions combined control response should return text/event-stream"
            )
        assert_content_length("/v1/completions combined", combined_headers, combined_body)
        if b"private" in combined_body:
            raise RuntimeError("/v1/completions combined control response must not expose private response markers")
        assert_sse_error(
            "/v1/completions combined",
            combined_body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
        )

        stop_completion_status, stop_completion_reason, stop_completion_headers, stop_completion_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/completions",
                {
                    "model": "local-fixture",
                    "prompt": "hello",
                    "stream": True,
                    "max_tokens": 4,
                    "top_p": 0.7,
                    "seed": 0,
                    "n": 2,
                    "stop": "<s>",
                    "timeout_ms": 1000,
                },
                timeout=1.0,
            )
        )
        if stop_completion_status != 200 or stop_completion_reason != "OK":
            raise RuntimeError(
                "/v1/completions should stream stop under sampled multi-choice streaming unified policy"
            )
        if stop_completion_headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/completions sampled multi-choice stream stop should return text/event-stream")
        assert_content_length("/v1/completions stream stop", stop_completion_headers, stop_completion_body)
        if b"private" in stop_completion_body:
            raise RuntimeError("/v1/completions stream stop must not expose private response markers")
        stop_completion_events = parse_sse_events("/v1/completions stream stop", stop_completion_body)
        if len(stop_completion_events) != 3:
            raise RuntimeError("/v1/completions stream stop should return exactly 3 SSE events")
        parse_multi_completion_chunk(
            "/v1/completions stream stop",
            json.loads(stop_completion_events[0]),
            expected_n=2,
            expect_finish_reason=False,
        )
        _, stop_completion_finish_reasons = parse_multi_completion_chunk(
            "/v1/completions stream stop",
            json.loads(stop_completion_events[1]),
            expected_n=2,
            expect_finish_reason=True,
        )
        if [reason or "" for reason in stop_completion_finish_reasons] != ["stop", "stop"]:
            raise RuntimeError("/v1/completions stream stop should finish every choice with stop")
        if stop_completion_events[2] != "[DONE]":
            raise RuntimeError("/v1/completions stream stop should end with [DONE]")

        stop_chat_include_usage_status, stop_chat_include_usage_reason, stop_chat_include_usage_headers, stop_chat_include_usage_body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            {
                "model": "local-fixture",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
                "stream_options": {"include_usage": True},
                "max_completion_tokens": 3,
                "top_p": 0.7,
                "seed": 0,
                "n": 2,
                "stop": "<s>",
                "timeout_ms": 1000,
            },
            timeout=1.0,
        )
        if stop_chat_include_usage_status != 200 or stop_chat_include_usage_reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept include_usage stream stop under sampled multi-choice streaming unified policy"
            )
        if stop_chat_include_usage_headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/chat/completions include_usage stream stop should return text/event-stream")
        assert_content_length("/v1/chat/completions include_usage stream stop", stop_chat_include_usage_headers, stop_chat_include_usage_body)
        if b"private" in stop_chat_include_usage_body:
            raise RuntimeError("/v1/chat/completions include_usage stream stop must not expose private response markers")
        stop_chat_include_usage_events = parse_sse_events(
            "/v1/chat/completions include_usage stream stop", stop_chat_include_usage_body
        )
        if len(stop_chat_include_usage_events) != 4:
            raise RuntimeError("/v1/chat/completions include_usage stream stop should return exactly 4 SSE events")
        first_chunk = json.loads(stop_chat_include_usage_events[0])
        parse_multi_chat_chunk(
            "/v1/chat/completions include_usage stream stop",
            first_chunk,
            expected_n=2,
            expect_finish_reason=False,
        )
        if first_chunk.get("usage", "missing") is not None:
            raise RuntimeError("/v1/chat/completions include_usage stream stop first chunk should carry usage=null")
        final_chunk = json.loads(stop_chat_include_usage_events[1])
        _, stop_chat_include_usage_finish_reasons = parse_multi_chat_chunk(
            "/v1/chat/completions include_usage stream stop",
            final_chunk,
            expected_n=2,
            expect_finish_reason=True,
        )
        if [reason or "" for reason in stop_chat_include_usage_finish_reasons] != ["stop", "stop"]:
            raise RuntimeError("/v1/chat/completions include_usage stream stop should finish every choice with stop")
        if final_chunk.get("usage", "missing") is not None:
            raise RuntimeError("/v1/chat/completions include_usage stream stop final chunk should carry usage=null")
        assert_stream_usage_chunk(
            "/v1/chat/completions include_usage stream stop",
            json.loads(stop_chat_include_usage_events[2]),
            expected_object="chat.completion.chunk",
            expected_model=first_chunk.get("model"),
        )
        if stop_chat_include_usage_events[3] != "[DONE]":
            raise RuntimeError("/v1/chat/completions include_usage stream stop should end with [DONE]")

        stop_chat_status, stop_chat_reason, stop_chat_headers, stop_chat_body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            {
                "model": "local-fixture",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
                "max_completion_tokens": 3,
                "top_p": 0.7,
                "seed": 0,
                "n": 2,
                "stop": "<s>",
                "timeout_ms": 1000,
            },
            timeout=1.0,
        )
        if stop_chat_status != 200 or stop_chat_reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should stream stop under sampled multi-choice streaming unified policy"
            )
        if stop_chat_headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/chat/completions sampled multi-choice stream stop should return text/event-stream")
        assert_content_length("/v1/chat/completions stream stop", stop_chat_headers, stop_chat_body)
        if b"private" in stop_chat_body:
            raise RuntimeError("/v1/chat/completions stream stop must not expose private response markers")
        stop_chat_events = parse_sse_events("/v1/chat/completions stream stop", stop_chat_body)
        if len(stop_chat_events) != 3:
            raise RuntimeError("/v1/chat/completions stream stop should return exactly 3 SSE events")
        parse_multi_chat_chunk(
            "/v1/chat/completions stream stop",
            json.loads(stop_chat_events[0]),
            expected_n=2,
            expect_finish_reason=False,
        )
        _, stop_chat_finish_reasons = parse_multi_chat_chunk(
            "/v1/chat/completions stream stop",
            json.loads(stop_chat_events[1]),
            expected_n=2,
            expect_finish_reason=True,
        )
        if [reason or "" for reason in stop_chat_finish_reasons] != ["stop", "stop"]:
            raise RuntimeError("/v1/chat/completions stream stop should finish every choice with stop")
        if stop_chat_events[2] != "[DONE]":
            raise RuntimeError("/v1/chat/completions stream stop should end with [DONE]")

        blocked_stop_status, blocked_stop_reason, blocked_stop_headers, blocked_stop_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/completions",
                {
                    "model": "local-fixture",
                    "prompt": "hello",
                    "stream": True,
                    "max_tokens": 4,
                    "top_p": 0.7,
                    "seed": 8,
                    "n": 2,
                    "stop": ["a", "b", "c", "d", "e"],
                    "timeout_ms": 1000,
                },
                timeout=1.0,
            )
        )
        if blocked_stop_status != 501 or blocked_stop_reason != "Not Implemented":
            raise RuntimeError("/v1/completions should stay 501 when stop exceeds the sampled multi-choice streaming unified limit")
        if blocked_stop_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions should keep application/json on blocked sampled multi-choice streaming stop-limit preview")
        assert_content_length("/v1/completions blocked stop", blocked_stop_headers, blocked_stop_body)
        assert_sampling_multi_choice_streaming_preview_block(
            "/v1/completions blocked stop",
            json.loads(blocked_stop_body),
            expected_top_p=0.7,
            expected_seed=8,
            expected_n=2,
            expected_stop_count=5,
            expected_timeout_ms=1000,
            expected_max=4,
        )

        blocked_choice_status, blocked_choice_reason, blocked_choice_headers, blocked_choice_body = (
            serve_smoke.post_json_with_headers(
                f"{base_url}/v1/completions",
                {
                    "model": "local-fixture",
                    "prompt": "hello",
                    "stream": True,
                    "max_tokens": 4,
                    "top_p": 0.7,
                    "seed": 8,
                    "n": 5,
                    "timeout_ms": 1000,
                },
                timeout=1.0,
            )
        )
        if blocked_choice_status != 501 or blocked_choice_reason != "Not Implemented":
            raise RuntimeError("/v1/completions should stay 501 when n exceeds the sampled multi-choice streaming preview limit")
        if blocked_choice_headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions should keep application/json on blocked sampled multi-choice streaming choice preview")
        assert_content_length("/v1/completions blocked choice", blocked_choice_headers, blocked_choice_body)
        assert_sampling_multi_choice_streaming_preview_block(
            "/v1/completions blocked choice",
            json.loads(blocked_choice_body),
            expected_top_p=0.7,
            expected_seed=8,
            expected_n=5,
            expected_stop_count=0,
            expected_timeout_ms=1000,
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
