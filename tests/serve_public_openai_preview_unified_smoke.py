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


def assert_mixed_pure_text_bad_request_payload(
    endpoint: str, payload: dict, *, expected_n: int | None = None
) -> None:
    serve_smoke.assert_openai_bad_request_payload(
        endpoint,
        payload,
        "chat_completions",
        "chat_completions",
    )
    request_parse = payload["request_parse"]
    if request_parse["error"] != "metadata must be an object":
        raise RuntimeError(f"{endpoint} should preserve metadata type failure")
    if request_parse["messages_present"] is not True or request_parse["message_count"] != 3:
        raise RuntimeError(f"{endpoint} should preserve three-message mixed pure-text shape")
    if request_parse["message_role_developer_count"] != 1:
        raise RuntimeError(f"{endpoint} should preserve one developer message")
    if request_parse["message_role_assistant_count"] != 1:
        raise RuntimeError(f"{endpoint} should preserve one assistant message")
    if request_parse["message_role_user_count"] != 1:
        raise RuntimeError(f"{endpoint} should preserve one user message")
    if request_parse["message_content_present_count"] != 3:
        raise RuntimeError(f"{endpoint} should preserve three content-bearing messages")
    if request_parse["message_content_string_count"] != 5:
        raise RuntimeError(f"{endpoint} should preserve five string-compatible content segments")
    if request_parse["message_content_non_string_count"] != 0:
        raise RuntimeError(f"{endpoint} should keep mixed pure-text content string-compatible")
    if request_parse["user_present"] is not True:
        raise RuntimeError(f"{endpoint} should preserve user presence before failure")
    if request_parse["store_present"] is not True or request_parse["store"] is not False:
        raise RuntimeError(f"{endpoint} should preserve store=false before failure")
    if request_parse["tools_present"] is not True or request_parse["tool_count"] != 0:
        raise RuntimeError(f"{endpoint} should preserve empty tools before failure")
    if request_parse["tool_choice_present"] is not True or request_parse["tool_choice_none"] is not True:
        raise RuntimeError(f"{endpoint} should preserve tool_choice=none before failure")
    if request_parse["parallel_tool_calls_present"] is not True:
        raise RuntimeError(f"{endpoint} should preserve parallel_tool_calls before failure")
    if request_parse["response_format_present"] is not True or request_parse["response_format_text"] is not True:
        raise RuntimeError(f"{endpoint} should preserve response_format type=text before failure")
    if request_parse["logprobs_present"] is not True or request_parse["logprobs"] is not False:
        raise RuntimeError(f"{endpoint} should preserve logprobs=false before failure")
    if request_parse["top_logprobs_present"] is not True or request_parse["top_logprobs"] != 0:
        raise RuntimeError(f"{endpoint} should preserve top_logprobs=0 before failure")
    if request_parse["presence_penalty_present"] is not True or request_parse["presence_penalty"] != 0.0:
        raise RuntimeError(f"{endpoint} should preserve presence_penalty=0 before failure")
    if request_parse["frequency_penalty_present"] is not True or request_parse["frequency_penalty"] != 0.0:
        raise RuntimeError(f"{endpoint} should preserve frequency_penalty=0 before failure")
    if request_parse["stream_present"] is not True or request_parse["stream_requested"] is not False:
        raise RuntimeError(f"{endpoint} should preserve stream=false before failure")
    if request_parse["stream_options_present"] is not False:
        raise RuntimeError(f"{endpoint} should keep stream_options absent before failure")
    if request_parse["stop_sequence_count"] != 1:
        raise RuntimeError(f"{endpoint} should preserve one stop sequence before failure")
    if expected_n is not None and (
        request_parse["n_present"] is not True or request_parse["n"] != expected_n
    ):
        raise RuntimeError(f"{endpoint} should preserve n={expected_n} before failure")
    if request_parse["metadata_present"] is not False:
        raise RuntimeError(f"{endpoint} should not mark invalid metadata as accepted")


def assert_stream_mixed_pure_text_bad_request_payload(
    endpoint: str,
    payload: dict,
    *,
    expected_n: int | None = None,
    expected_stop_count: int = 0,
) -> None:
    serve_smoke.assert_openai_bad_request_payload(
        endpoint,
        payload,
        "chat_completions",
        "chat_completions",
    )
    request_parse = payload["request_parse"]
    if request_parse["error"] != "metadata must be an object":
        raise RuntimeError(f"{endpoint} should preserve metadata type failure")
    if request_parse["messages_present"] is not True or request_parse["message_count"] != 3:
        raise RuntimeError(f"{endpoint} should preserve three-message mixed pure-text shape")
    if request_parse["message_role_developer_count"] != 1:
        raise RuntimeError(f"{endpoint} should preserve one developer message")
    if request_parse["message_role_assistant_count"] != 1:
        raise RuntimeError(f"{endpoint} should preserve one assistant message")
    if request_parse["message_role_user_count"] != 1:
        raise RuntimeError(f"{endpoint} should preserve one user message")
    if request_parse["message_content_present_count"] != 3:
        raise RuntimeError(f"{endpoint} should preserve three content-bearing messages")
    if request_parse["message_content_string_count"] != 5:
        raise RuntimeError(f"{endpoint} should preserve five string-compatible content segments")
    if request_parse["message_content_non_string_count"] != 0:
        raise RuntimeError(f"{endpoint} should keep mixed pure-text content string-compatible")
    if request_parse["user_present"] is not True:
        raise RuntimeError(f"{endpoint} should preserve user presence before failure")
    if request_parse["store_present"] is not True or request_parse["store"] is not False:
        raise RuntimeError(f"{endpoint} should preserve store=false before failure")
    if request_parse["tools_present"] is not True or request_parse["tool_count"] != 0:
        raise RuntimeError(f"{endpoint} should preserve empty tools before failure")
    if request_parse["tool_choice_present"] is not True or request_parse["tool_choice_none"] is not True:
        raise RuntimeError(f"{endpoint} should preserve tool_choice=none before failure")
    if request_parse["parallel_tool_calls_present"] is not True:
        raise RuntimeError(f"{endpoint} should preserve parallel_tool_calls before failure")
    if request_parse["response_format_present"] is not True or request_parse["response_format_text"] is not True:
        raise RuntimeError(f"{endpoint} should preserve response_format type=text before failure")
    if request_parse["logprobs_present"] is not True or request_parse["logprobs"] is not False:
        raise RuntimeError(f"{endpoint} should preserve logprobs=false before failure")
    if request_parse["top_logprobs_present"] is not True or request_parse["top_logprobs"] != 0:
        raise RuntimeError(f"{endpoint} should preserve top_logprobs=0 before failure")
    if request_parse["presence_penalty_present"] is not True or request_parse["presence_penalty"] != 0.0:
        raise RuntimeError(f"{endpoint} should preserve presence_penalty=0 before failure")
    if request_parse["frequency_penalty_present"] is not True or request_parse["frequency_penalty"] != 0.0:
        raise RuntimeError(f"{endpoint} should preserve frequency_penalty=0 before failure")
    if request_parse["stream_present"] is not True or request_parse["stream_requested"] is not True:
        raise RuntimeError(f"{endpoint} should preserve stream=true before failure")
    if request_parse["stream_options_present"] is not True:
        raise RuntimeError(f"{endpoint} should preserve stream_options before failure")
    if request_parse["stream_options_include_usage_present"] is not True:
        raise RuntimeError(f"{endpoint} should preserve include_usage before failure")
    if request_parse["stop_sequence_count"] != expected_stop_count:
        raise RuntimeError(f"{endpoint} should preserve stop_sequence_count={expected_stop_count} before failure")
    if expected_n is not None and (
        request_parse["n_present"] is not True or request_parse["n"] != expected_n
    ):
        raise RuntimeError(f"{endpoint} should preserve n={expected_n} before failure")
    if request_parse["metadata_present"] is not False:
        raise RuntimeError(f"{endpoint} should not mark invalid metadata as accepted")


def assert_mixed_pure_text_stop_limit_block(
    endpoint: str, payload: dict, *, expected_n: int | None = None
) -> None:
    assert_stop_limit_block(endpoint, payload, expected_stop_max=4, expected_choice_max=4)
    request_parse = payload["request_parse"]
    if request_parse["messages_present"] is not True or request_parse["message_count"] != 3:
        raise RuntimeError(f"{endpoint} should preserve three-message mixed pure-text shape")
    if request_parse["message_role_developer_count"] != 1:
        raise RuntimeError(f"{endpoint} should preserve one developer message")
    if request_parse["message_role_assistant_count"] != 1:
        raise RuntimeError(f"{endpoint} should preserve one assistant message")
    if request_parse["message_role_user_count"] != 1:
        raise RuntimeError(f"{endpoint} should preserve one user message")
    if request_parse["message_content_present_count"] != 3:
        raise RuntimeError(f"{endpoint} should preserve three content-bearing messages")
    if request_parse["message_content_string_count"] != 5:
        raise RuntimeError(f"{endpoint} should preserve five string-compatible content segments")
    if request_parse["message_content_non_string_count"] != 0:
        raise RuntimeError(f"{endpoint} should keep mixed pure-text content string-compatible")
    if request_parse["user_present"] is not True:
        raise RuntimeError(f"{endpoint} should preserve user presence")
    if request_parse["store_present"] is not True or request_parse["store"] is not False:
        raise RuntimeError(f"{endpoint} should preserve store=false")
    if request_parse["tools_present"] is not True or request_parse["tool_count"] != 0:
        raise RuntimeError(f"{endpoint} should preserve empty tools")
    if request_parse["tool_choice_present"] is not True or request_parse["tool_choice_none"] is not True:
        raise RuntimeError(f"{endpoint} should preserve tool_choice=none")
    if request_parse["parallel_tool_calls_present"] is not True:
        raise RuntimeError(f"{endpoint} should preserve parallel_tool_calls")
    if request_parse["response_format_present"] is not True or request_parse["response_format_text"] is not True:
        raise RuntimeError(f"{endpoint} should preserve response_format type=text")
    if request_parse["logprobs_present"] is not True or request_parse["logprobs"] is not False:
        raise RuntimeError(f"{endpoint} should preserve logprobs=false")
    if request_parse["top_logprobs_present"] is not True or request_parse["top_logprobs"] != 0:
        raise RuntimeError(f"{endpoint} should preserve top_logprobs=0")
    if request_parse["presence_penalty_present"] is not True or request_parse["presence_penalty"] != 0.0:
        raise RuntimeError(f"{endpoint} should preserve presence_penalty=0")
    if request_parse["frequency_penalty_present"] is not True or request_parse["frequency_penalty"] != 0.0:
        raise RuntimeError(f"{endpoint} should preserve frequency_penalty=0")
    if request_parse["stream_present"] is not True or request_parse["stream_requested"] is not False:
        raise RuntimeError(f"{endpoint} should preserve stream=false")
    if request_parse["stream_options_present"] is not False:
        raise RuntimeError(f"{endpoint} should keep stream_options absent")
    if request_parse["stop_sequence_count"] != 5:
        raise RuntimeError(f"{endpoint} should preserve the requested over-limit stop count")
    if expected_n is not None and (
        request_parse["n_present"] is not True or request_parse["n"] != expected_n
    ):
        raise RuntimeError(f"{endpoint} should preserve n={expected_n}")


def assert_stream_mixed_pure_text_stop_limit_block(
    endpoint: str, payload: dict, *, expected_n: int | None = None
) -> None:
    assert_stop_limit_block(endpoint, payload, expected_stop_max=4, expected_choice_max=4)
    request_parse = payload["request_parse"]
    if request_parse["messages_present"] is not True or request_parse["message_count"] != 3:
        raise RuntimeError(f"{endpoint} should preserve three-message mixed pure-text shape")
    if request_parse["message_role_developer_count"] != 1:
        raise RuntimeError(f"{endpoint} should preserve one developer message")
    if request_parse["message_role_assistant_count"] != 1:
        raise RuntimeError(f"{endpoint} should preserve one assistant message")
    if request_parse["message_role_user_count"] != 1:
        raise RuntimeError(f"{endpoint} should preserve one user message")
    if request_parse["message_content_present_count"] != 3:
        raise RuntimeError(f"{endpoint} should preserve three content-bearing messages")
    if request_parse["message_content_string_count"] != 5:
        raise RuntimeError(f"{endpoint} should preserve five string-compatible content segments")
    if request_parse["message_content_non_string_count"] != 0:
        raise RuntimeError(f"{endpoint} should keep mixed pure-text content string-compatible")
    if request_parse["user_present"] is not True:
        raise RuntimeError(f"{endpoint} should preserve user presence")
    if request_parse["store_present"] is not True or request_parse["store"] is not False:
        raise RuntimeError(f"{endpoint} should preserve store=false")
    if request_parse["tools_present"] is not True or request_parse["tool_count"] != 0:
        raise RuntimeError(f"{endpoint} should preserve empty tools")
    if request_parse["tool_choice_present"] is not True or request_parse["tool_choice_none"] is not True:
        raise RuntimeError(f"{endpoint} should preserve tool_choice=none")
    if request_parse["parallel_tool_calls_present"] is not True:
        raise RuntimeError(f"{endpoint} should preserve parallel_tool_calls")
    if request_parse["response_format_present"] is not True or request_parse["response_format_text"] is not True:
        raise RuntimeError(f"{endpoint} should preserve response_format type=text")
    if request_parse["logprobs_present"] is not True or request_parse["logprobs"] is not False:
        raise RuntimeError(f"{endpoint} should preserve logprobs=false")
    if request_parse["top_logprobs_present"] is not True or request_parse["top_logprobs"] != 0:
        raise RuntimeError(f"{endpoint} should preserve top_logprobs=0")
    if request_parse["presence_penalty_present"] is not True or request_parse["presence_penalty"] != 0.0:
        raise RuntimeError(f"{endpoint} should preserve presence_penalty=0")
    if request_parse["frequency_penalty_present"] is not True or request_parse["frequency_penalty"] != 0.0:
        raise RuntimeError(f"{endpoint} should preserve frequency_penalty=0")
    if request_parse["stream_present"] is not True or request_parse["stream_requested"] is not True:
        raise RuntimeError(f"{endpoint} should preserve stream=true")
    if request_parse["stream_options_present"] is not True:
        raise RuntimeError(f"{endpoint} should preserve stream_options")
    if request_parse["stream_options_include_usage_present"] is not True:
        raise RuntimeError(f"{endpoint} should preserve include_usage")
    if request_parse["stop_sequence_count"] != 5:
        raise RuntimeError(f"{endpoint} should preserve the requested over-limit stop count")
    if expected_n is not None and (
        request_parse["n_present"] is not True or request_parse["n"] != expected_n
    ):
        raise RuntimeError(f"{endpoint} should preserve n={expected_n}")


def assert_stop_limit_block(
    endpoint: str, payload: dict, expected_stop_max: int, expected_choice_max: int
) -> None:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    error = payload.get("error")
    if not isinstance(error, dict) or error.get("type") != "not_implemented":
        raise RuntimeError(f"{endpoint} should stay on the unsupported envelope when stop exceeds the limit")
    request_parse = payload.get("request_parse")
    if (
        not isinstance(request_parse, dict)
        or request_parse.get("stop_sequence_count") != expected_stop_max + 1
    ):
        raise RuntimeError(f"{endpoint} should preserve the requested over-limit stop count")
    preview = payload.get("generation_request_preview")
    if not isinstance(preview, dict):
        raise RuntimeError(f"{endpoint} should include generation_request_preview")
    internal_request = preview.get("internal_request")
    if not isinstance(internal_request, dict):
        raise RuntimeError(f"{endpoint} should include internal_request preview")
    if internal_request.get("stop_sequence_supported") is not True:
        raise RuntimeError(f"{endpoint} should report stop-sequence preview support")
    if internal_request.get("max_stop_sequence_count") != expected_stop_max:
        raise RuntimeError(f"{endpoint} should report max_stop_sequence_count={expected_stop_max}")
    if internal_request.get("multi_choice_supported") is not True:
        raise RuntimeError(f"{endpoint} should keep multi_choice supported in this lane")
    if internal_request.get("max_choice_count") != expected_choice_max:
        raise RuntimeError(f"{endpoint} should report max_choice_count={expected_choice_max}")


def assert_choice_limit_block(
    endpoint: str, payload: dict, expected_choice_max: int, expected_stop_max: int
) -> None:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    error = payload.get("error")
    if not isinstance(error, dict) or error.get("type") != "not_implemented":
        raise RuntimeError(f"{endpoint} should stay on the unsupported envelope when n exceeds the limit")
    request_parse = payload.get("request_parse")
    if not isinstance(request_parse, dict) or request_parse.get("n") != expected_choice_max + 1:
        raise RuntimeError(f"{endpoint} should preserve the requested over-limit choice count")
    preview = payload.get("generation_request_preview")
    if not isinstance(preview, dict):
        raise RuntimeError(f"{endpoint} should include generation_request_preview")
    internal_request = preview.get("internal_request")
    if not isinstance(internal_request, dict):
        raise RuntimeError(f"{endpoint} should include internal_request preview")
    if internal_request.get("multi_choice_supported") is not True:
        raise RuntimeError(f"{endpoint} should report multi-choice preview support")
    if internal_request.get("max_choice_count") != expected_choice_max:
        raise RuntimeError(f"{endpoint} should report max_choice_count={expected_choice_max}")
    if internal_request.get("stop_sequence_supported") is not True:
        raise RuntimeError(f"{endpoint} should report stop preview support")
    if internal_request.get("max_stop_sequence_count") != expected_stop_max:
        raise RuntimeError(f"{endpoint} should report max_stop_sequence_count={expected_stop_max}")


def assert_completion_payload(endpoint: str, payload: dict, expected_finish_reason: str) -> None:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    if payload.get("object") != "text_completion":
        raise RuntimeError(f"{endpoint} had unexpected object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise RuntimeError(f"{endpoint} should return exactly one choice")
    choice = choices[0]
    if not isinstance(choice.get("text"), str):
        raise RuntimeError(f"{endpoint} should return text content")
    if choice.get("finish_reason") != expected_finish_reason:
        raise RuntimeError(f"{endpoint} had unexpected finish_reason")
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        raise RuntimeError(f"{endpoint} should return usage")
    if usage.get("total_tokens") != usage.get("prompt_tokens") + usage.get("completion_tokens"):
        raise RuntimeError(f"{endpoint} should keep total_tokens coherent")


def assert_chat_payload(endpoint: str, payload: dict, expected_finish_reason: str) -> None:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    if payload.get("object") != "chat.completion":
        raise RuntimeError(f"{endpoint} had unexpected object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise RuntimeError(f"{endpoint} should return exactly one choice")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise RuntimeError(f"{endpoint} should return assistant message")
    if not isinstance(message.get("content"), str):
        raise RuntimeError(f"{endpoint} should return assistant content")
    if choice.get("finish_reason") != expected_finish_reason:
        raise RuntimeError(f"{endpoint} had unexpected finish_reason")
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        raise RuntimeError(f"{endpoint} should return usage")
    if usage.get("total_tokens") != usage.get("prompt_tokens") + usage.get("completion_tokens"):
        raise RuntimeError(f"{endpoint} should keep total_tokens coherent")


def assert_completion_chunk(endpoint: str, payload: dict, expect_finish_reason: bool) -> None:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    if payload.get("object") != "text_completion":
        raise RuntimeError(f"{endpoint} had unexpected completion chunk object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise RuntimeError(f"{endpoint} should return exactly one chunk choice")
    choice = choices[0]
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
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise RuntimeError(f"{endpoint} should return exactly one chunk choice")
    choice = choices[0]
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


def assert_multi_completion_payload(endpoint: str, payload: dict, expected_n: int, expected_finish_reason: str) -> None:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    if payload.get("object") != "text_completion":
        raise RuntimeError(f"{endpoint} had unexpected object")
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
        if choice.get("finish_reason") != expected_finish_reason:
            raise RuntimeError(f"{endpoint} should return finish_reason={expected_finish_reason}")
        texts.append(choice["text"])
        finish_reasons.append(choice["finish_reason"])
    if len(set(texts)) != 1:
        raise RuntimeError(f"{endpoint} should mirror one deterministic decode across choices")
    if len(set(finish_reasons)) != 1:
        raise RuntimeError(f"{endpoint} should keep finish_reason coherent across choices")
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        raise RuntimeError(f"{endpoint} should return usage")
    if usage.get("total_tokens") != usage.get("prompt_tokens") + usage.get("completion_tokens"):
        raise RuntimeError(f"{endpoint} should keep total_tokens coherent")
    if usage.get("completion_tokens", 0) % expected_n != 0:
        raise RuntimeError(f"{endpoint} should account for every mirrored completion in usage")


def assert_multi_chat_payload(endpoint: str, payload: dict, expected_n: int, expected_finish_reason: str) -> None:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    if payload.get("object") != "chat.completion":
        raise RuntimeError(f"{endpoint} had unexpected object")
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
            raise RuntimeError(f"{endpoint} should return assistant content")
        if choice.get("finish_reason") != expected_finish_reason:
            raise RuntimeError(f"{endpoint} should return finish_reason={expected_finish_reason}")
        contents.append(message["content"])
        finish_reasons.append(choice["finish_reason"])
    if len(set(contents)) != 1:
        raise RuntimeError(f"{endpoint} should mirror one deterministic decode across choices")
    if len(set(finish_reasons)) != 1:
        raise RuntimeError(f"{endpoint} should keep finish_reason coherent across choices")
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        raise RuntimeError(f"{endpoint} should return usage")
    if usage.get("total_tokens") != usage.get("prompt_tokens") + usage.get("completion_tokens"):
        raise RuntimeError(f"{endpoint} should keep total_tokens coherent")
    if usage.get("completion_tokens", 0) % expected_n != 0:
        raise RuntimeError(f"{endpoint} should account for every mirrored completion in usage")


def assert_multi_completion_chunk(
    endpoint: str, payload: dict, expected_n: int, expect_finish_reason: bool
) -> list[str | None]:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    if payload.get("object") != "text_completion":
        raise RuntimeError(f"{endpoint} had unexpected completion chunk object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) != expected_n:
        raise RuntimeError(f"{endpoint} should return exactly {expected_n} chunk choices")
    texts: list[str] = []
    finish_reasons: list[str | None] = []
    for index, choice in enumerate(choices):
        if choice.get("index") != index:
            raise RuntimeError(f"{endpoint} should return dense zero-based choice indices")
        if not isinstance(choice.get("text"), str):
            raise RuntimeError(f"{endpoint} should return chunk text")
        texts.append(choice["text"])
        finish_reason = choice.get("finish_reason")
        if expect_finish_reason:
            if not isinstance(finish_reason, str) or not finish_reason:
                raise RuntimeError(f"{endpoint} should return a final finish_reason for every choice")
        elif finish_reason is not None:
            raise RuntimeError(f"{endpoint} should keep finish_reason null before final chunk")
        finish_reasons.append(finish_reason)
    if len(set(texts)) != 1:
        raise RuntimeError(f"{endpoint} should mirror one deterministic streamed decode across choices")
    if len(set(finish_reasons)) != 1:
        raise RuntimeError(f"{endpoint} should keep streamed finish_reason coherent across choices")
    return finish_reasons


def assert_multi_chat_chunk(
    endpoint: str, payload: dict, expected_n: int, expect_finish_reason: bool
) -> list[str | None]:
    serve_smoke.assert_public_openai_payload_redacted(endpoint, payload)
    if payload.get("object") != "chat.completion.chunk":
        raise RuntimeError(f"{endpoint} had unexpected chat chunk object")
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
            if not isinstance(delta.get("content"), str):
                raise RuntimeError(f"{endpoint} should emit chunk content")
            contents.append(delta["content"])
            if finish_reason is not None:
                raise RuntimeError(f"{endpoint} should keep finish_reason null before final chunk")
        finish_reasons.append(finish_reason)
    if contents and len(set(contents)) != 1:
        raise RuntimeError(f"{endpoint} should mirror one deterministic streamed decode across choices")
    if len(set(finish_reasons)) != 1:
        raise RuntimeError(f"{endpoint} should keep streamed finish_reason coherent across choices")
    return finish_reasons


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "usage: serve_public_openai_preview_unified_smoke.py "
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
        if policy["mode"] != "preview_unified_openai_generation_requested":
            raise RuntimeError("runtime-state should report preview unified generation policy mode")
        if policy["public_generation_enabled"] is not True:
            raise RuntimeError("runtime-state should enable public_generation_enabled")
        if policy["openai_compatible_generation"] is not True:
            raise RuntimeError("runtime-state should enable openai_compatible_generation")
        if policy["public_non_streaming_response_enabled"] is not True:
            raise RuntimeError("runtime-state should enable public_non_streaming_response_enabled")
        if policy["streaming_enabled"] is not True:
            raise RuntimeError("runtime-state should enable streaming_enabled")
        if policy["sampling_enabled"] is not False:
            raise RuntimeError("runtime-state should keep sampling disabled")
        if policy["stop_sequence_enabled"] is not True:
            raise RuntimeError("runtime-state should enable stop_sequence_enabled")
        if policy["max_stop_sequence_count"] != 4:
            raise RuntimeError("runtime-state should report max_stop_sequence_count=4")
        if policy["timeout_enforcement_enabled"] is not True:
            raise RuntimeError("runtime-state should enable timeout_enforcement_enabled")
        if policy["cancellation_enabled"] is not True:
            raise RuntimeError("runtime-state should enable cancellation_enabled")
        if policy["multi_choice_enabled"] is not True:
            raise RuntimeError("runtime-state should enable multi_choice_enabled")
        if policy["max_choice_count"] != 4:
            raise RuntimeError("runtime-state should report max_choice_count=4")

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

        non_stream_completion = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": False,
            "max_tokens": 4,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            non_stream_completion,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError("/v1/completions should return 200 OK under preview unified policy")
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions should return application/json")
        assert_content_length("/v1/completions", headers, body)
        assert_completion_payload("/v1/completions", json.loads(body), expected_finish_reason="length")

        non_stream_chat = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError("/v1/chat/completions should return 200 OK under preview unified policy")
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions should return application/json")
        assert_content_length("/v1/chat/completions", headers, body)
        assert_chat_payload("/v1/chat/completions", json.loads(body), expected_finish_reason="length")

        non_stream_multi_completion = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": False,
            "max_tokens": 4,
            "temperature": 0.0,
            "n": 3,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            non_stream_multi_completion,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError("/v1/completions should accept bounded multi-choice under preview unified policy")
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions multi-choice should return application/json")
        assert_content_length("/v1/completions multi-choice", headers, body)
        assert_multi_completion_payload(
            "/v1/completions multi-choice",
            json.loads(body),
            expected_n=3,
            expected_finish_reason="length",
        )

        non_stream_multi_chat = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_multi_chat,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError("/v1/chat/completions should accept bounded multi-choice under preview unified policy")
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions multi-choice should return application/json")
        assert_content_length("/v1/chat/completions multi-choice", headers, body)
        assert_multi_chat_payload(
            "/v1/chat/completions multi-choice",
            json.loads(body),
            expected_n=2,
            expected_finish_reason="length",
        )

        non_stream_chat_text_parts = {
            "model": "local-fixture",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hel"},
                        {"type": "text", "text": "lo"},
                    ],
                }
            ],
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_text_parts,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept text-part array content under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions text-part content should return application/json")
        assert_content_length("/v1/chat/completions text-part content", headers, body)
        assert_chat_payload(
            "/v1/chat/completions text-part content",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_mixed_pure_text_parts = {
            "model": "local-fixture",
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "stream": False,
            "max_completion_tokens": 1,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_mixed_pure_text_parts,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept mixed pure-text content parts under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions mixed pure-text content should return application/json")
        assert_content_length("/v1/chat/completions mixed pure-text content", headers, body)
        assert_chat_payload(
            "/v1/chat/completions mixed pure-text content",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_empty_text_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "user", "content": []}
            ],
            "stream": False,
            "max_completion_tokens": 1,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_empty_text_parts,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept empty text-part arrays under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions empty text-part arrays should return application/json")
        assert_content_length("/v1/chat/completions empty text-part arrays", headers, body)
        assert_chat_payload(
            "/v1/chat/completions empty text-part arrays",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_developer_role = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_developer_role,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept developer role history under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions developer role should return application/json")
        assert_content_length("/v1/chat/completions developer role", headers, body)
        developer_payload = json.loads(body)
        assert_chat_payload(
            "/v1/chat/completions developer role",
            developer_payload,
            expected_finish_reason="length",
        )

        non_stream_chat_message_name_metadata = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "name": "planner", "content": "he"},
                {"role": "user", "name": "operator", "content": "hello"},
            ],
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_message_name_metadata,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept message name metadata under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions message name metadata should return application/json")
        assert_content_length("/v1/chat/completions message name metadata", headers, body)
        assert_chat_payload(
            "/v1/chat/completions message name metadata",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_top_level_client_metadata = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_top_level_client_metadata,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept top-level inert client metadata under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions top-level inert client metadata should return application/json"
            )
        assert_content_length("/v1/chat/completions top-level inert client metadata", headers, body)
        assert_chat_payload(
            "/v1/chat/completions top-level inert client metadata",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_empty_tool_envelope = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_empty_tool_envelope,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept an empty tool envelope under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions empty tool envelope should return application/json"
            )
        assert_content_length("/v1/chat/completions empty tool envelope", headers, body)
        assert_chat_payload(
            "/v1/chat/completions empty tool envelope",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_neutral_response_hints = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_neutral_response_hints,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept neutral response hints under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions neutral response hints should return application/json"
            )
        assert_content_length("/v1/chat/completions neutral response hints", headers, body)
        assert_chat_payload(
            "/v1/chat/completions neutral response hints",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_neutral_sampling_penalties = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_neutral_sampling_penalties,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept neutral sampling penalties under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions neutral sampling penalties should return application/json"
            )
        assert_content_length("/v1/chat/completions neutral sampling penalties", headers, body)
        assert_chat_payload(
            "/v1/chat/completions neutral sampling penalties",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_codex_style_request_bundle = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_codex_style_request_bundle,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept a codex-style request bundle under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions codex-style request bundle should return application/json"
            )
        assert_content_length("/v1/chat/completions codex-style request bundle", headers, body)
        assert_chat_payload(
            "/v1/chat/completions codex-style request bundle",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_stop_chat_codex_style_request_bundle = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_stop_chat_codex_style_request_bundle,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept a codex-style stop request bundle under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions codex-style stop request bundle should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions codex-style stop request bundle",
            headers,
            body,
        )
        assert_chat_payload(
            "/v1/chat/completions codex-style stop request bundle",
            json.loads(body),
            expected_finish_reason="stop",
        )

        non_stream_stop_chat_codex_style_mixed_pure_text_parts_request_bundle = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_stop_chat_codex_style_mixed_pure_text_parts_request_bundle,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept a codex-style stop request bundle with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions codex-style stop request bundle with mixed pure-text parts should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions codex-style stop request bundle with mixed pure-text parts",
            headers,
            body,
        )
        assert_chat_payload(
            "/v1/chat/completions codex-style stop request bundle with mixed pure-text parts",
            json.loads(body),
            expected_finish_reason="stop",
        )

        malformed_non_stream_stop_chat_codex_style_mixed_pure_text_metadata = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
            "metadata": [],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            malformed_non_stream_stop_chat_codex_style_mixed_pure_text_metadata,
            timeout=1.0,
        )
        if status != 400 or reason != "Bad Request":
            raise RuntimeError(
                "/v1/chat/completions should reject malformed non-streaming codex-style stop mixed pure-text metadata under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style stop mixed pure-text metadata should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions malformed non-streaming codex-style stop mixed pure-text metadata",
            headers,
            body,
        )
        assert_mixed_pure_text_bad_request_payload(
            "/v1/chat/completions malformed non-streaming codex-style stop mixed pure-text metadata",
            json.loads(body),
        )

        malformed_non_stream_stop_chat_codex_style_metadata = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
            "metadata": [],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            malformed_non_stream_stop_chat_codex_style_metadata,
            timeout=1.0,
        )
        if status != 400 or reason != "Bad Request":
            raise RuntimeError(
                "/v1/chat/completions should reject malformed non-streaming codex-style stop metadata under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style stop metadata should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions malformed non-streaming codex-style stop metadata",
            headers,
            body,
        )
        payload = json.loads(body)
        serve_smoke.assert_openai_bad_request_payload(
            "/v1/chat/completions malformed non-streaming codex-style stop metadata",
            payload,
            "chat_completions",
            "chat_completions",
        )
        request_parse = payload["request_parse"]
        if request_parse["error"] != "metadata must be an object":
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style stop metadata should preserve metadata type failure"
            )
        if request_parse["messages_present"] is not True or request_parse["message_count"] != 2:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style stop metadata should preserve message shape before failure"
            )
        if request_parse["user_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style stop metadata should preserve user presence before failure"
            )
        if request_parse["store_present"] is not True or request_parse["store"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style stop metadata should preserve store=false before failure"
            )
        if request_parse["tools_present"] is not True or request_parse["tool_count"] != 0:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style stop metadata should preserve empty tools before failure"
            )
        if request_parse["tool_choice_present"] is not True or request_parse["tool_choice_none"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style stop metadata should preserve tool_choice=none before failure"
            )
        if request_parse["parallel_tool_calls_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style stop metadata should preserve parallel_tool_calls before failure"
            )
        if request_parse["response_format_present"] is not True or request_parse["response_format_text"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style stop metadata should preserve response_format type=text before failure"
            )
        if request_parse["logprobs_present"] is not True or request_parse["logprobs"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style stop metadata should preserve logprobs=false before failure"
            )
        if request_parse["top_logprobs_present"] is not True or request_parse["top_logprobs"] != 0:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style stop metadata should preserve top_logprobs=0 before failure"
            )
        if request_parse["presence_penalty_present"] is not True or request_parse["presence_penalty"] != 0.0:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style stop metadata should preserve presence_penalty=0 before failure"
            )
        if request_parse["frequency_penalty_present"] is not True or request_parse["frequency_penalty"] != 0.0:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style stop metadata should preserve frequency_penalty=0 before failure"
            )
        if request_parse["stream_present"] is not True or request_parse["stream_requested"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style stop metadata should preserve stream=false before failure"
            )
        if request_parse["stream_options_present"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style stop metadata should keep stream_options absent before failure"
            )
        if request_parse["stop_sequence_count"] != 1:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style stop metadata should preserve one stop sequence before failure"
            )
        if request_parse["metadata_present"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style stop metadata should not mark invalid metadata as accepted"
            )

        timeout_non_stream_stop_chat_codex_style = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
            "timeout_ms": 0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            timeout_non_stream_stop_chat_codex_style,
            timeout=1.0,
        )
        if status != 408 or reason != "Request Timeout":
            raise RuntimeError(
                "/v1/chat/completions should return timeout for a codex-style non-streaming stop request under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions codex-style non-streaming stop timeout should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions codex-style non-streaming stop timeout",
            headers,
            body,
        )
        assert_timeout_payload(
            "/v1/chat/completions codex-style non-streaming stop timeout",
            json.loads(body),
        )

        cancel_non_stream_stop_chat_codex_style = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
            "timeout_ms": 1000,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_non_stream_stop_chat_codex_style,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should return cancellation for a codex-style non-streaming stop request under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions codex-style non-streaming stop cancellation should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions codex-style non-streaming stop cancellation",
            headers,
            body,
        )
        assert_cancellation_payload(
            "/v1/chat/completions codex-style non-streaming stop cancellation",
            json.loads(body),
        )

        cancel_timeout_non_stream_stop_chat_codex_style = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
            "timeout_ms": 0,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_timeout_non_stream_stop_chat_codex_style,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should prefer cancellation for codex-style non-streaming stop control requests under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions codex-style non-streaming stop timeout+cancellation should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions codex-style non-streaming stop timeout+cancellation",
            headers,
            body,
        )
        assert_cancellation_payload(
            "/v1/chat/completions codex-style non-streaming stop timeout+cancellation",
            json.loads(body),
        )

        non_stream_stop_chat_codex_style_mixed_pure_text_messages = [
            {"role": "developer", "content": "he"},
            {
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "he"},
                    {"type": "refusal", "refusal": "l"},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "l"},
                    {"type": "input_text", "text": "o"},
                ],
            },
        ]

        timeout_non_stream_stop_chat_codex_style_mixed_pure_text = {
            "model": "local-fixture",
            "messages": non_stream_stop_chat_codex_style_mixed_pure_text_messages,
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
            "timeout_ms": 0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            timeout_non_stream_stop_chat_codex_style_mixed_pure_text,
            timeout=1.0,
        )
        if status != 408 or reason != "Request Timeout":
            raise RuntimeError(
                "/v1/chat/completions should return timeout for a codex-style non-streaming stop mixed pure-text request under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions codex-style non-streaming stop mixed pure-text timeout should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions codex-style non-streaming stop mixed pure-text timeout",
            headers,
            body,
        )
        assert_timeout_payload(
            "/v1/chat/completions codex-style non-streaming stop mixed pure-text timeout",
            json.loads(body),
        )

        cancel_non_stream_stop_chat_codex_style_mixed_pure_text = {
            "model": "local-fixture",
            "messages": non_stream_stop_chat_codex_style_mixed_pure_text_messages,
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
            "timeout_ms": 1000,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_non_stream_stop_chat_codex_style_mixed_pure_text,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should return cancellation for a codex-style non-streaming stop mixed pure-text request under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions codex-style non-streaming stop mixed pure-text cancellation should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions codex-style non-streaming stop mixed pure-text cancellation",
            headers,
            body,
        )
        assert_cancellation_payload(
            "/v1/chat/completions codex-style non-streaming stop mixed pure-text cancellation",
            json.loads(body),
        )

        cancel_timeout_non_stream_stop_chat_codex_style_mixed_pure_text = {
            "model": "local-fixture",
            "messages": non_stream_stop_chat_codex_style_mixed_pure_text_messages,
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
            "timeout_ms": 0,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_timeout_non_stream_stop_chat_codex_style_mixed_pure_text,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should prefer cancellation for codex-style non-streaming stop mixed pure-text control requests under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions codex-style non-streaming stop mixed pure-text timeout+cancellation should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions codex-style non-streaming stop mixed pure-text timeout+cancellation",
            headers,
            body,
        )
        assert_cancellation_payload(
            "/v1/chat/completions codex-style non-streaming stop mixed pure-text timeout+cancellation",
            json.loads(body),
        )

        malformed_non_stream_chat_codex_style_metadata = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "metadata": [],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            malformed_non_stream_chat_codex_style_metadata,
            timeout=1.0,
        )
        if status != 400 or reason != "Bad Request":
            raise RuntimeError(
                "/v1/chat/completions should reject malformed non-streaming codex-style metadata under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style metadata should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions malformed non-streaming codex-style metadata",
            headers,
            body,
        )
        payload = json.loads(body)
        serve_smoke.assert_openai_bad_request_payload(
            "/v1/chat/completions malformed non-streaming codex-style metadata",
            payload,
            "chat_completions",
            "chat_completions",
        )
        request_parse = payload["request_parse"]
        if request_parse["error"] != "metadata must be an object":
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style metadata should preserve metadata type failure"
            )
        if request_parse["messages_present"] is not True or request_parse["message_count"] != 2:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style metadata should preserve message shape before failure"
            )
        if request_parse["user_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style metadata should preserve user presence before failure"
            )
        if request_parse["store_present"] is not True or request_parse["store"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style metadata should preserve store=false before failure"
            )
        if request_parse["tools_present"] is not True or request_parse["tool_count"] != 0:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style metadata should preserve empty tools before failure"
            )
        if request_parse["tool_choice_present"] is not True or request_parse["tool_choice_none"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style metadata should preserve tool_choice=none before failure"
            )
        if request_parse["parallel_tool_calls_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style metadata should preserve parallel_tool_calls before failure"
            )
        if request_parse["response_format_present"] is not True or request_parse["response_format_text"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style metadata should preserve response_format type=text before failure"
            )
        if request_parse["logprobs_present"] is not True or request_parse["logprobs"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style metadata should preserve logprobs=false before failure"
            )
        if request_parse["top_logprobs_present"] is not True or request_parse["top_logprobs"] != 0:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style metadata should preserve top_logprobs=0 before failure"
            )
        if request_parse["presence_penalty_present"] is not True or request_parse["presence_penalty"] != 0.0:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style metadata should preserve presence_penalty=0 before failure"
            )
        if request_parse["frequency_penalty_present"] is not True or request_parse["frequency_penalty"] != 0.0:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style metadata should preserve frequency_penalty=0 before failure"
            )
        if request_parse["stream_present"] is not True or request_parse["stream_requested"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style metadata should preserve stream=false before failure"
            )
        if request_parse["stream_options_present"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style metadata should keep stream_options absent before failure"
            )
        if request_parse["metadata_present"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming codex-style metadata should not mark invalid metadata as accepted"
            )

        timeout_non_stream_chat_codex_style = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "timeout_ms": 0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            timeout_non_stream_chat_codex_style,
            timeout=1.0,
        )
        if status != 408 or reason != "Request Timeout":
            raise RuntimeError(
                "/v1/chat/completions should return timeout for a codex-style non-streaming request under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions codex-style non-streaming timeout should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions codex-style non-streaming timeout",
            headers,
            body,
        )
        assert_timeout_payload(
            "/v1/chat/completions codex-style non-streaming timeout",
            json.loads(body),
        )

        cancel_non_stream_chat_codex_style = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "timeout_ms": 1000,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_non_stream_chat_codex_style,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should return cancellation for a codex-style non-streaming request under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions codex-style non-streaming cancellation should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions codex-style non-streaming cancellation",
            headers,
            body,
        )
        assert_cancellation_payload(
            "/v1/chat/completions codex-style non-streaming cancellation",
            json.loads(body),
        )

        cancel_timeout_non_stream_chat_codex_style = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "timeout_ms": 0,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_timeout_non_stream_chat_codex_style,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should prefer cancellation for codex-style non-streaming control requests under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions codex-style non-streaming timeout+cancellation should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions codex-style non-streaming timeout+cancellation",
            headers,
            body,
        )
        assert_cancellation_payload(
            "/v1/chat/completions codex-style non-streaming timeout+cancellation",
            json.loads(body),
        )

        non_stream_multi_chat_codex_style_request_bundle = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_multi_chat_codex_style_request_bundle,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept a bounded multi-choice codex-style request bundle under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style request bundle should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style request bundle", headers, body
        )
        assert_multi_chat_payload(
            "/v1/chat/completions bounded multi-choice codex-style request bundle",
            json.loads(body),
            expected_n=2,
            expected_finish_reason="length",
        )

        non_stream_multi_stop_chat_codex_style_request_bundle = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_multi_stop_chat_codex_style_request_bundle,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept a bounded multi-choice codex-style stop request bundle under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style stop request bundle should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style stop request bundle",
            headers,
            body,
        )
        assert_multi_chat_payload(
            "/v1/chat/completions bounded multi-choice codex-style stop request bundle",
            json.loads(body),
            expected_n=2,
            expected_finish_reason="stop",
        )

        non_stream_multi_stop_chat_codex_style_mixed_pure_text_parts_request_bundle = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_multi_stop_chat_codex_style_mixed_pure_text_parts_request_bundle,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept a bounded multi-choice codex-style stop request bundle with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style stop request bundle with mixed pure-text parts should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style stop request bundle with mixed pure-text parts",
            headers,
            body,
        )
        assert_multi_chat_payload(
            "/v1/chat/completions bounded multi-choice codex-style stop request bundle with mixed pure-text parts",
            json.loads(body),
            expected_n=2,
            expected_finish_reason="stop",
        )

        malformed_non_stream_multi_stop_chat_codex_style_mixed_pure_text_metadata = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
            "metadata": [],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            malformed_non_stream_multi_stop_chat_codex_style_mixed_pure_text_metadata,
            timeout=1.0,
        )
        if status != 400 or reason != "Bad Request":
            raise RuntimeError(
                "/v1/chat/completions should reject malformed non-streaming bounded multi-choice codex-style stop mixed pure-text metadata under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop mixed pure-text metadata should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop mixed pure-text metadata",
            headers,
            body,
        )
        assert_mixed_pure_text_bad_request_payload(
            "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop mixed pure-text metadata",
            json.loads(body),
            expected_n=2,
        )

        malformed_non_stream_multi_stop_chat_codex_style_metadata = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
            "metadata": [],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            malformed_non_stream_multi_stop_chat_codex_style_metadata,
            timeout=1.0,
        )
        if status != 400 or reason != "Bad Request":
            raise RuntimeError(
                "/v1/chat/completions should reject malformed non-streaming bounded multi-choice codex-style stop metadata under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop metadata should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop metadata",
            headers,
            body,
        )
        payload = json.loads(body)
        serve_smoke.assert_openai_bad_request_payload(
            "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop metadata",
            payload,
            "chat_completions",
            "chat_completions",
        )
        request_parse = payload["request_parse"]
        if request_parse["error"] != "metadata must be an object":
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop metadata should preserve metadata type failure"
            )
        if request_parse["messages_present"] is not True or request_parse["message_count"] != 2:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop metadata should preserve message shape before failure"
            )
        if request_parse["user_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop metadata should preserve user presence before failure"
            )
        if request_parse["store_present"] is not True or request_parse["store"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop metadata should preserve store=false before failure"
            )
        if request_parse["tools_present"] is not True or request_parse["tool_count"] != 0:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop metadata should preserve empty tools before failure"
            )
        if request_parse["tool_choice_present"] is not True or request_parse["tool_choice_none"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop metadata should preserve tool_choice=none before failure"
            )
        if request_parse["parallel_tool_calls_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop metadata should preserve parallel_tool_calls before failure"
            )
        if request_parse["response_format_present"] is not True or request_parse["response_format_text"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop metadata should preserve response_format type=text before failure"
            )
        if request_parse["logprobs_present"] is not True or request_parse["logprobs"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop metadata should preserve logprobs=false before failure"
            )
        if request_parse["top_logprobs_present"] is not True or request_parse["top_logprobs"] != 0:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop metadata should preserve top_logprobs=0 before failure"
            )
        if request_parse["presence_penalty_present"] is not True or request_parse["presence_penalty"] != 0.0:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop metadata should preserve presence_penalty=0 before failure"
            )
        if request_parse["frequency_penalty_present"] is not True or request_parse["frequency_penalty"] != 0.0:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop metadata should preserve frequency_penalty=0 before failure"
            )
        if request_parse["stream_present"] is not True or request_parse["stream_requested"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop metadata should preserve stream=false before failure"
            )
        if request_parse["stream_options_present"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop metadata should keep stream_options absent before failure"
            )
        if request_parse["n_present"] is not True or request_parse["n"] != 2:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop metadata should preserve n=2 before failure"
            )
        if request_parse["stop_sequence_count"] != 1:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop metadata should preserve one stop sequence before failure"
            )
        if request_parse["metadata_present"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style stop metadata should not mark invalid metadata as accepted"
            )

        timeout_non_stream_multi_stop_chat_codex_style = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
            "timeout_ms": 0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            timeout_non_stream_multi_stop_chat_codex_style,
            timeout=1.0,
        )
        if status != 408 or reason != "Request Timeout":
            raise RuntimeError(
                "/v1/chat/completions should return timeout for a bounded multi-choice codex-style non-streaming stop request under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style non-streaming stop timeout should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style non-streaming stop timeout",
            headers,
            body,
        )
        assert_timeout_payload(
            "/v1/chat/completions bounded multi-choice codex-style non-streaming stop timeout",
            json.loads(body),
        )

        cancel_non_stream_multi_stop_chat_codex_style = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
            "timeout_ms": 1000,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_non_stream_multi_stop_chat_codex_style,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should return cancellation for a bounded multi-choice codex-style non-streaming stop request under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style non-streaming stop cancellation should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style non-streaming stop cancellation",
            headers,
            body,
        )
        assert_cancellation_payload(
            "/v1/chat/completions bounded multi-choice codex-style non-streaming stop cancellation",
            json.loads(body),
        )

        cancel_timeout_non_stream_multi_stop_chat_codex_style = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
            "timeout_ms": 0,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_timeout_non_stream_multi_stop_chat_codex_style,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should prefer cancellation for bounded multi-choice codex-style non-streaming stop control requests under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style non-streaming stop timeout+cancellation should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style non-streaming stop timeout+cancellation",
            headers,
            body,
        )
        assert_cancellation_payload(
            "/v1/chat/completions bounded multi-choice codex-style non-streaming stop timeout+cancellation",
            json.loads(body),
        )

        malformed_non_stream_multi_chat_codex_style_metadata = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "metadata": [],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            malformed_non_stream_multi_chat_codex_style_metadata,
            timeout=1.0,
        )
        if status != 400 or reason != "Bad Request":
            raise RuntimeError(
                "/v1/chat/completions should reject malformed non-streaming bounded multi-choice codex-style metadata under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style metadata should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style metadata",
            headers,
            body,
        )
        payload = json.loads(body)
        serve_smoke.assert_openai_bad_request_payload(
            "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style metadata",
            payload,
            "chat_completions",
            "chat_completions",
        )
        request_parse = payload["request_parse"]
        if request_parse["error"] != "metadata must be an object":
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style metadata should preserve metadata type failure"
            )
        if request_parse["messages_present"] is not True or request_parse["message_count"] != 2:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style metadata should preserve message shape before failure"
            )
        if request_parse["user_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style metadata should preserve user presence before failure"
            )
        if request_parse["store_present"] is not True or request_parse["store"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style metadata should preserve store=false before failure"
            )
        if request_parse["tools_present"] is not True or request_parse["tool_count"] != 0:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style metadata should preserve empty tools before failure"
            )
        if request_parse["tool_choice_present"] is not True or request_parse["tool_choice_none"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style metadata should preserve tool_choice=none before failure"
            )
        if request_parse["parallel_tool_calls_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style metadata should preserve parallel_tool_calls before failure"
            )
        if request_parse["response_format_present"] is not True or request_parse["response_format_text"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style metadata should preserve response_format type=text before failure"
            )
        if request_parse["logprobs_present"] is not True or request_parse["logprobs"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style metadata should preserve logprobs=false before failure"
            )
        if request_parse["top_logprobs_present"] is not True or request_parse["top_logprobs"] != 0:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style metadata should preserve top_logprobs=0 before failure"
            )
        if request_parse["presence_penalty_present"] is not True or request_parse["presence_penalty"] != 0.0:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style metadata should preserve presence_penalty=0 before failure"
            )
        if request_parse["frequency_penalty_present"] is not True or request_parse["frequency_penalty"] != 0.0:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style metadata should preserve frequency_penalty=0 before failure"
            )
        if request_parse["stream_present"] is not True or request_parse["stream_requested"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style metadata should preserve stream=false before failure"
            )
        if request_parse["stream_options_present"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style metadata should keep stream_options absent before failure"
            )
        if request_parse["n_present"] is not True or request_parse["n"] != 2:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style metadata should preserve n=2 before failure"
            )
        if request_parse["metadata_present"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed non-streaming bounded multi-choice codex-style metadata should not mark invalid metadata as accepted"
            )

        timeout_non_stream_multi_chat_codex_style = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "timeout_ms": 0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            timeout_non_stream_multi_chat_codex_style,
            timeout=1.0,
        )
        if status != 408 or reason != "Request Timeout":
            raise RuntimeError(
                "/v1/chat/completions should return timeout for a bounded multi-choice codex-style non-streaming request under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style non-streaming timeout should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style non-streaming timeout",
            headers,
            body,
        )
        assert_timeout_payload(
            "/v1/chat/completions bounded multi-choice codex-style non-streaming timeout",
            json.loads(body),
        )

        cancel_non_stream_multi_chat_codex_style = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "timeout_ms": 1000,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_non_stream_multi_chat_codex_style,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should return cancellation for a bounded multi-choice codex-style non-streaming request under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style non-streaming cancellation should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style non-streaming cancellation",
            headers,
            body,
        )
        assert_cancellation_payload(
            "/v1/chat/completions bounded multi-choice codex-style non-streaming cancellation",
            json.loads(body),
        )

        cancel_timeout_non_stream_multi_chat_codex_style = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "timeout_ms": 0,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_timeout_non_stream_multi_chat_codex_style,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should prefer cancellation for bounded multi-choice codex-style non-streaming control requests under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style non-streaming timeout+cancellation should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style non-streaming timeout+cancellation",
            headers,
            body,
        )
        assert_cancellation_payload(
            "/v1/chat/completions bounded multi-choice codex-style non-streaming timeout+cancellation",
            json.loads(body),
        )

        non_stream_multi_stop_chat_codex_style_mixed_pure_text_messages = [
            {"role": "developer", "content": "he"},
            {
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "he"},
                    {"type": "refusal", "refusal": "l"},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "l"},
                    {"type": "input_text", "text": "o"},
                ],
            },
        ]

        timeout_non_stream_multi_stop_chat_codex_style_mixed_pure_text = {
            "model": "local-fixture",
            "messages": non_stream_multi_stop_chat_codex_style_mixed_pure_text_messages,
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
            "timeout_ms": 0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            timeout_non_stream_multi_stop_chat_codex_style_mixed_pure_text,
            timeout=1.0,
        )
        if status != 408 or reason != "Request Timeout":
            raise RuntimeError(
                "/v1/chat/completions should return timeout for a bounded multi-choice codex-style non-streaming stop mixed pure-text request under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style non-streaming stop mixed pure-text timeout should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style non-streaming stop mixed pure-text timeout",
            headers,
            body,
        )
        assert_timeout_payload(
            "/v1/chat/completions bounded multi-choice codex-style non-streaming stop mixed pure-text timeout",
            json.loads(body),
        )

        cancel_non_stream_multi_stop_chat_codex_style_mixed_pure_text = {
            "model": "local-fixture",
            "messages": non_stream_multi_stop_chat_codex_style_mixed_pure_text_messages,
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
            "timeout_ms": 1000,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_non_stream_multi_stop_chat_codex_style_mixed_pure_text,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should return cancellation for a bounded multi-choice codex-style non-streaming stop mixed pure-text request under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style non-streaming stop mixed pure-text cancellation should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style non-streaming stop mixed pure-text cancellation",
            headers,
            body,
        )
        assert_cancellation_payload(
            "/v1/chat/completions bounded multi-choice codex-style non-streaming stop mixed pure-text cancellation",
            json.loads(body),
        )

        cancel_timeout_non_stream_multi_stop_chat_codex_style_mixed_pure_text = {
            "model": "local-fixture",
            "messages": non_stream_multi_stop_chat_codex_style_mixed_pure_text_messages,
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
            "timeout_ms": 0,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_timeout_non_stream_multi_stop_chat_codex_style_mixed_pure_text,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should prefer cancellation for bounded multi-choice codex-style non-streaming stop mixed pure-text control requests under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style non-streaming stop mixed pure-text timeout+cancellation should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style non-streaming stop mixed pure-text timeout+cancellation",
            headers,
            body,
        )
        assert_cancellation_payload(
            "/v1/chat/completions bounded multi-choice codex-style non-streaming stop mixed pure-text timeout+cancellation",
            json.loads(body),
        )

        blocked_non_stream_stop_chat_codex_style_limit = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": ["<s>", "</s>", " hello", " world", "!"],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            blocked_non_stream_stop_chat_codex_style_limit,
            timeout=1.0,
        )
        if status != 501 or reason != "Not Implemented":
            raise RuntimeError(
                "/v1/chat/completions should stay 501 when stop exceeds the codex-style non-streaming stop preview limit under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style non-streaming stop limit should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions blocked codex-style non-streaming stop limit",
            headers,
            body,
        )
        payload = json.loads(body)
        assert_stop_limit_block(
            "/v1/chat/completions blocked codex-style non-streaming stop limit",
            payload,
            expected_stop_max=4,
            expected_choice_max=4,
        )
        request_parse = payload["request_parse"]
        if request_parse["messages_present"] is not True or request_parse["message_count"] != 2:
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style non-streaming stop limit should preserve message shape"
            )
        if request_parse["user_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style non-streaming stop limit should preserve user presence"
            )
        if request_parse["stream_present"] is not True or request_parse["stream_requested"] is not False:
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style non-streaming stop limit should preserve stream=false"
            )
        if request_parse["stream_options_present"] is not False:
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style non-streaming stop limit should keep stream_options absent"
            )

        blocked_non_stream_stop_chat_codex_style_mixed_pure_text_limit = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": ["<s>", "</s>", " hello", " world", "!"],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            blocked_non_stream_stop_chat_codex_style_mixed_pure_text_limit,
            timeout=1.0,
        )
        if status != 501 or reason != "Not Implemented":
            raise RuntimeError(
                "/v1/chat/completions should stay 501 when stop exceeds the codex-style non-streaming stop preview limit with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style non-streaming stop mixed pure-text limit should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions blocked codex-style non-streaming stop mixed pure-text limit",
            headers,
            body,
        )
        assert_mixed_pure_text_stop_limit_block(
            "/v1/chat/completions blocked codex-style non-streaming stop mixed pure-text limit",
            json.loads(body),
        )

        blocked_non_stream_multi_stop_chat_codex_style_limit = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": ["<s>", "</s>", " hello", " world", "!"],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            blocked_non_stream_multi_stop_chat_codex_style_limit,
            timeout=1.0,
        )
        if status != 501 or reason != "Not Implemented":
            raise RuntimeError(
                "/v1/chat/completions should stay 501 when bounded codex-style non-streaming stop exceeds the preview limit under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions blocked bounded codex-style non-streaming stop limit should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions blocked bounded codex-style non-streaming stop limit",
            headers,
            body,
        )
        payload = json.loads(body)
        assert_stop_limit_block(
            "/v1/chat/completions blocked bounded codex-style non-streaming stop limit",
            payload,
            expected_stop_max=4,
            expected_choice_max=4,
        )
        request_parse = payload["request_parse"]
        if request_parse["stream_present"] is not True or request_parse["stream_requested"] is not False:
            raise RuntimeError(
                "/v1/chat/completions blocked bounded codex-style non-streaming stop limit should preserve stream=false"
            )
        if request_parse["stream_options_present"] is not False:
            raise RuntimeError(
                "/v1/chat/completions blocked bounded codex-style non-streaming stop limit should keep stream_options absent"
            )
        if request_parse["n_present"] is not True or request_parse["n"] != 2:
            raise RuntimeError(
                "/v1/chat/completions blocked bounded codex-style non-streaming stop limit should preserve n=2"
            )

        blocked_non_stream_multi_stop_chat_codex_style_mixed_pure_text_limit = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": ["<s>", "</s>", " hello", " world", "!"],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            blocked_non_stream_multi_stop_chat_codex_style_mixed_pure_text_limit,
            timeout=1.0,
        )
        if status != 501 or reason != "Not Implemented":
            raise RuntimeError(
                "/v1/chat/completions should stay 501 when bounded codex-style non-streaming stop exceeds the preview limit with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions blocked bounded codex-style non-streaming stop mixed pure-text limit should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions blocked bounded codex-style non-streaming stop mixed pure-text limit",
            headers,
            body,
        )
        assert_mixed_pure_text_stop_limit_block(
            "/v1/chat/completions blocked bounded codex-style non-streaming stop mixed pure-text limit",
            json.loads(body),
            expected_n=2,
        )

        blocked_non_stream_chat_codex_style_choice_limit = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 5,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            blocked_non_stream_chat_codex_style_choice_limit,
            timeout=1.0,
        )
        if status != 501 or reason != "Not Implemented":
            raise RuntimeError(
                "/v1/chat/completions should stay 501 when n exceeds the codex-style non-streaming preview multi-choice limit under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style non-streaming multi-choice limit should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions blocked codex-style non-streaming multi-choice limit",
            headers,
            body,
        )
        payload = json.loads(body)
        assert_choice_limit_block(
            "/v1/chat/completions blocked codex-style non-streaming multi-choice limit",
            payload,
            expected_choice_max=4,
            expected_stop_max=4,
        )
        request_parse = payload["request_parse"]
        if request_parse["messages_present"] is not True or request_parse["message_count"] != 2:
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style non-streaming multi-choice limit should preserve message shape"
            )
        if request_parse["user_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style non-streaming multi-choice limit should preserve user presence"
            )
        if request_parse["stream_present"] is not True or request_parse["stream_requested"] is not False:
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style non-streaming multi-choice limit should preserve stream=false"
            )
        if request_parse["stream_options_present"] is not False:
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style non-streaming multi-choice limit should keep stream_options absent"
            )
        if request_parse["n_present"] is not True or request_parse["n"] != 5:
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style non-streaming multi-choice limit should preserve over-limit n=5"
            )

        non_stream_chat_null_content = {
            "model": "local-fixture",
            "messages": [
                {"role": "assistant", "content": None},
                {"role": "user", "content": "hello"},
            ],
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_null_content,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept null content history under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions null content should return application/json")
        assert_content_length("/v1/chat/completions null content", headers, body)
        assert_chat_payload(
            "/v1/chat/completions null content",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_tool_calls = {
            "model": "local-fixture",
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"name": "h", "arguments": ""},
                        }
                    ],
                },
                {"role": "tool", "content": ""},
                {"role": "user", "content": "h"},
            ],
            "stream": False,
            "max_completion_tokens": 1,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_tool_calls,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept assistant function tool_calls history under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions tool_calls history should return application/json")
        assert_content_length("/v1/chat/completions tool_calls history", headers, body)
        assert_chat_payload(
            "/v1/chat/completions tool_calls history",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_tool_calls_without_content = {
            "model": "local-fixture",
            "messages": [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"name": "h", "arguments": ""},
                        }
                    ],
                },
                {"role": "tool", "content": ""},
                {"role": "user", "content": "h"},
            ],
            "stream": False,
            "max_completion_tokens": 1,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_tool_calls_without_content,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept assistant tool_calls history without content under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions tool_calls without content should return application/json")
        assert_content_length("/v1/chat/completions tool_calls without content", headers, body)
        assert_chat_payload(
            "/v1/chat/completions tool_calls without content",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_tool_call_id_metadata = {
            "model": "local-fixture",
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_h",
                            "type": "function",
                            "function": {"name": "h", "arguments": ""},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_h", "content": "h"},
                {"role": "user", "content": "h"},
            ],
            "stream": False,
            "max_completion_tokens": 1,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_tool_call_id_metadata,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept tool_call id metadata under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions tool_call id metadata should return application/json")
        assert_content_length("/v1/chat/completions tool_call id metadata", headers, body)
        assert_chat_payload(
            "/v1/chat/completions tool_call id metadata",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_tool_message_without_content = {
            "model": "local-fixture",
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_h",
                            "type": "function",
                            "function": {"name": "h", "arguments": ""},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_h"},
                {"role": "user", "content": "h"},
            ],
            "stream": False,
            "max_completion_tokens": 1,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_tool_message_without_content,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept tool-role history without content under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions tool-role without content should return application/json")
        assert_content_length("/v1/chat/completions tool-role without content", headers, body)
        assert_chat_payload(
            "/v1/chat/completions tool-role without content",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_function_call = {
            "model": "local-fixture",
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "function_call": {"name": "h", "arguments": ""},
                },
                {"role": "user", "content": "h"},
            ],
            "stream": False,
            "max_completion_tokens": 1,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_function_call,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept assistant legacy function_call history under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions function_call history should return application/json")
        assert_content_length("/v1/chat/completions function_call history", headers, body)
        assert_chat_payload(
            "/v1/chat/completions function_call history",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_function_call_without_content = {
            "model": "local-fixture",
            "messages": [
                {
                    "role": "assistant",
                    "function_call": {"name": "h", "arguments": ""},
                },
                {"role": "user", "content": "h"},
            ],
            "stream": False,
            "max_completion_tokens": 1,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_function_call_without_content,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept assistant legacy function_call history without content under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions function_call without content should return application/json")
        assert_content_length("/v1/chat/completions function_call without content", headers, body)
        assert_chat_payload(
            "/v1/chat/completions function_call without content",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_function_role = {
            "model": "local-fixture",
            "messages": [
                {"role": "assistant", "content": None, "function_call": {"name": "h", "arguments": ""}},
                {"role": "function", "content": ""},
                {"role": "user", "content": "h"},
            ],
            "stream": False,
            "max_completion_tokens": 1,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_function_role,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept legacy function-role history under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions function-role history should return application/json")
        assert_content_length("/v1/chat/completions function-role history", headers, body)
        assert_chat_payload(
            "/v1/chat/completions function-role history",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_function_role_without_content = {
            "model": "local-fixture",
            "messages": [
                {"role": "assistant", "content": None, "function_call": {"name": "h", "arguments": ""}},
                {"role": "function"},
                {"role": "user", "content": "h"},
            ],
            "stream": False,
            "max_completion_tokens": 1,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_function_role_without_content,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept legacy function-role history without content under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions function-role without content should return application/json")
        assert_content_length("/v1/chat/completions function-role without content", headers, body)
        assert_chat_payload(
            "/v1/chat/completions function-role without content",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_unicode_escaped_content = (
            b'{"model":"local-fixture","messages":[{"role":"user","content":"\\u0068"}],'
            b'"stream":false,"max_completion_tokens":1,"temperature":0.0}'
        )
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_unicode_escaped_content,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept unicode-escaped JSON string content under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions unicode-escaped content should return application/json")
        assert_content_length("/v1/chat/completions unicode-escaped content", headers, body)
        assert_chat_payload(
            "/v1/chat/completions unicode-escaped content",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_input_text_parts = {
            "model": "local-fixture",
            "messages": [
                {
                    "role": "user",
                        "content": [{"type": "input_text", "text": "hello"}],
                }
            ],
            "stream": False,
            "max_completion_tokens": 1,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_input_text_parts,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept input_text content parts under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions input_text content should return application/json")
        assert_content_length("/v1/chat/completions input_text content", headers, body)
        assert_chat_payload(
            "/v1/chat/completions input_text content",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_output_text_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "assistant", "content": [{"type": "output_text", "text": "h"}]},
                {"role": "user", "content": "h"},
            ],
            "stream": False,
            "max_completion_tokens": 1,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_output_text_parts,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept output_text content parts under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions output_text content should return application/json")
        assert_content_length("/v1/chat/completions output_text content", headers, body)
        assert_chat_payload(
            "/v1/chat/completions output_text content",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_refusal_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "assistant", "content": [{"type": "refusal", "refusal": "h"}]},
                {"role": "user", "content": "h"},
            ],
            "stream": False,
            "max_completion_tokens": 1,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_refusal_parts,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept refusal content parts under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions refusal content should return application/json")
        assert_content_length("/v1/chat/completions refusal content", headers, body)
        assert_chat_payload(
            "/v1/chat/completions refusal content",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_top_level_refusal = {
            "model": "local-fixture",
            "messages": [
                {"role": "assistant", "content": None, "refusal": "h"},
                {"role": "user", "content": "h"},
            ],
            "stream": False,
            "max_completion_tokens": 1,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_top_level_refusal,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept assistant top-level refusal under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions top-level refusal should return application/json")
        assert_content_length("/v1/chat/completions top-level refusal", headers, body)
        assert_chat_payload(
            "/v1/chat/completions top-level refusal",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_top_level_refusal_without_content = {
            "model": "local-fixture",
            "messages": [
                {"role": "assistant", "refusal": "h"},
                {"role": "user", "content": "h"},
            ],
            "stream": False,
            "max_completion_tokens": 1,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_top_level_refusal_without_content,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept assistant top-level refusal without content under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions top-level refusal without content should return application/json")
        assert_content_length("/v1/chat/completions top-level refusal without content", headers, body)
        assert_chat_payload(
            "/v1/chat/completions top-level refusal without content",
            json.loads(body),
            expected_finish_reason="length",
        )

        blocked_chat_non_text_parts = {
            "model": "local-fixture",
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "input_image", "text": "hello"}],
                }
            ],
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            blocked_chat_non_text_parts,
            timeout=1.0,
        )
        if status != 501 or reason != "Not Implemented":
            raise RuntimeError(
                "/v1/chat/completions should keep non-text content parts blocked under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions blocked non-text content should return application/json")
        assert_content_length("/v1/chat/completions blocked non-text content", headers, body)
        blocked_payload = json.loads(body)
        serve_smoke.assert_public_openai_payload_redacted(
            "/v1/chat/completions blocked non-text content", blocked_payload
        )
        if (
            blocked_payload["tokenization_execution_preflight"]["request_lifetime_preflight"][
                "chat_render_preview"
            ]["materialization_status"]
            != "messages_not_materializable"
        ):
            raise RuntimeError(
                "/v1/chat/completions blocked non-text content should report messages_not_materializable"
            )
        if (
            blocked_payload["tokenization_execution_preflight"]["input"]["message_content_non_string_count"]
            != 1
        ):
            raise RuntimeError(
                "/v1/chat/completions blocked non-text content should report one non-string content message"
            )

        blocked_chat_developer_non_text_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": [{"type": "input_image", "text": "hello"}]},
            ],
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            blocked_chat_developer_non_text_parts,
            timeout=1.0,
        )
        if status != 501 or reason != "Not Implemented":
            raise RuntimeError(
                "/v1/chat/completions should keep developer+non-text content blocked under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions blocked developer+non-text content should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions blocked developer+non-text content", headers, body
        )
        blocked_developer_payload = json.loads(body)
        if blocked_developer_payload["request_parse"]["message_role_developer_count"] != 1:
            raise RuntimeError(
                "/v1/chat/completions blocked developer+non-text content should count one developer message"
            )
        if blocked_developer_payload["request_parse"]["message_role_system_count"] != 0:
            raise RuntimeError(
                "/v1/chat/completions blocked developer+non-text content should keep raw system role count unchanged"
            )
        if blocked_developer_payload["request_parse"]["message_role_user_count"] != 1:
            raise RuntimeError(
                "/v1/chat/completions blocked developer+non-text content should keep one user message"
            )
        if (
            blocked_developer_payload["tokenization_execution_preflight"]["request_lifetime_preflight"][
                "chat_render_preview"
            ]["materialization_status"]
            != "messages_not_materializable"
        ):
            raise RuntimeError(
                "/v1/chat/completions blocked developer+non-text content should report messages_not_materializable"
            )

        blocked_chat_null_content_non_text_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "assistant", "content": None},
                {"role": "user", "content": [{"type": "input_image", "text": "hello"}]},
            ],
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            blocked_chat_null_content_non_text_parts,
            timeout=1.0,
        )
        if status != 501 or reason != "Not Implemented":
            raise RuntimeError(
                "/v1/chat/completions should keep null-content+non-text content blocked under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions blocked null-content+non-text content should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions blocked null-content+non-text content", headers, body
        )
        blocked_null_payload = json.loads(body)
        if blocked_null_payload["request_parse"]["message_role_assistant_count"] != 1:
            raise RuntimeError(
                "/v1/chat/completions blocked null-content+non-text content should count one assistant message"
            )
        if blocked_null_payload["request_parse"]["message_content_present_count"] != 2:
            raise RuntimeError(
                "/v1/chat/completions blocked null-content+non-text content should count two content-present messages"
            )
        if blocked_null_payload["request_parse"]["message_content_string_count"] != 1:
            raise RuntimeError(
                "/v1/chat/completions blocked null-content+non-text content should count null content as string-compatible"
            )
        if blocked_null_payload["request_parse"]["message_content_non_string_count"] != 1:
            raise RuntimeError(
                "/v1/chat/completions blocked null-content+non-text content should count one non-string content message"
            )
        if (
            blocked_null_payload["tokenization_execution_preflight"]["request_lifetime_preflight"][
                "chat_render_preview"
            ]["materialization_status"]
            != "messages_not_materializable"
        ):
            raise RuntimeError(
                "/v1/chat/completions blocked null-content+non-text content should report messages_not_materializable"
            )

        non_stream_chat_tool_calls_object_arguments = {
            "model": "local-fixture",
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"name": "h", "arguments": {"h": "h"}},
                        }
                    ],
                },
                {"role": "user", "content": "h"},
            ],
            "stream": False,
            "max_completion_tokens": 1,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_tool_calls_object_arguments,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept object function arguments under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions object function arguments should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions object function arguments", headers, body
        )
        assert_chat_payload(
            "/v1/chat/completions object function arguments",
            json.loads(body),
            expected_finish_reason="length",
        )

        non_stream_chat_function_call_object_arguments = {
            "model": "local-fixture",
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "function_call": {"name": "h", "arguments": {"h": "h"}},
                },
                {"role": "user", "content": "h"},
            ],
            "stream": False,
            "max_completion_tokens": 1,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            non_stream_chat_function_call_object_arguments,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept legacy function_call object arguments under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions legacy function_call object arguments should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions legacy function_call object arguments", headers, body
        )
        assert_chat_payload(
            "/v1/chat/completions legacy function_call object arguments",
            json.loads(body),
            expected_finish_reason="length",
        )

        blocked_chat_function_call_missing_arguments = {
            "model": "local-fixture",
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "function_call": {"name": "h"},
                },
                {"role": "user", "content": "h"},
            ],
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            blocked_chat_function_call_missing_arguments,
            timeout=1.0,
        )
        if status != 501 or reason != "Not Implemented":
            raise RuntimeError(
                "/v1/chat/completions should keep legacy function_call missing arguments blocked under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions blocked legacy function_call missing arguments should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions blocked legacy function_call missing arguments", headers, body
        )
        blocked_function_call_payload = json.loads(body)
        if (
            blocked_function_call_payload["tokenization_execution_preflight"][
                "request_lifetime_preflight"
            ]["chat_render_preview"]["materialization_status"]
            != "messages_not_materializable"
        ):
            raise RuntimeError(
                "/v1/chat/completions blocked legacy function_call missing arguments should report messages_not_materializable"
            )

        blocked_chat_function_role_non_text_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "assistant", "content": None, "function_call": {"name": "h", "arguments": ""}},
                {"role": "function", "content": ""},
                {"role": "user", "content": [{"type": "input_image", "text": "hello"}]},
            ],
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            blocked_chat_function_role_non_text_parts,
            timeout=1.0,
        )
        if status != 501 or reason != "Not Implemented":
            raise RuntimeError(
                "/v1/chat/completions should keep function-role+non-text content blocked under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions blocked function-role+non-text content should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions blocked function-role+non-text content", headers, body
        )
        blocked_function_role_payload = json.loads(body)
        if blocked_function_role_payload["request_parse"]["message_role_function_count"] != 1:
            raise RuntimeError(
                "/v1/chat/completions blocked function-role+non-text content should count one legacy function role"
            )
        if blocked_function_role_payload["request_parse"]["message_role_tool_count"] != 0:
            raise RuntimeError(
                "/v1/chat/completions blocked function-role+non-text content should keep raw tool role count unchanged"
            )
        if (
            blocked_function_role_payload["tokenization_execution_preflight"][
                "request_lifetime_preflight"
            ]["chat_render_preview"]["materialization_status"]
            != "messages_not_materializable"
        ):
            raise RuntimeError(
                "/v1/chat/completions blocked function-role+non-text content should report messages_not_materializable"
            )

        timeout_completion = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": False,
            "max_tokens": 4,
            "temperature": 0.0,
            "timeout_ms": 0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            timeout_completion,
            timeout=1.0,
        )
        if status != 408 or reason != "Request Timeout":
            raise RuntimeError("/v1/completions should return 408 on unified non-stream timeout request")
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions unified timeout should return application/json")
        assert_content_length("/v1/completions unified timeout", headers, body)
        assert_timeout_payload("/v1/completions unified timeout", json.loads(body))

        timeout_chat = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "timeout_ms": 0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            timeout_chat,
            timeout=1.0,
        )
        if status != 408 or reason != "Request Timeout":
            raise RuntimeError("/v1/chat/completions should return 408 on unified non-stream timeout request")
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions unified timeout should return application/json")
        assert_content_length("/v1/chat/completions unified timeout", headers, body)
        assert_timeout_payload("/v1/chat/completions unified timeout", json.loads(body))

        cancel_completion = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": False,
            "max_tokens": 4,
            "temperature": 0.0,
            "timeout_ms": 1000,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            cancel_completion,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError("/v1/completions should return 499 on unified non-stream cancellation request")
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions unified cancellation should return application/json")
        assert_content_length("/v1/completions unified cancellation", headers, body)
        assert_cancellation_payload("/v1/completions unified cancellation", json.loads(body))

        cancel_chat = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "timeout_ms": 1000,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_chat,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError("/v1/chat/completions should return 499 on unified non-stream cancellation request")
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions unified cancellation should return application/json")
        assert_content_length("/v1/chat/completions unified cancellation", headers, body)
        assert_cancellation_payload("/v1/chat/completions unified cancellation", json.loads(body))

        cancel_timeout_completion = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": False,
            "max_tokens": 4,
            "temperature": 0.0,
            "timeout_ms": 0,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            cancel_timeout_completion,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError("/v1/completions should prefer cancellation on unified non-stream control requests")
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions unified timeout+cancellation should return application/json")
        assert_content_length("/v1/completions unified timeout+cancellation", headers, body)
        assert_cancellation_payload("/v1/completions unified timeout+cancellation", json.loads(body))

        cancel_timeout_chat = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "timeout_ms": 0,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_timeout_chat,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError("/v1/chat/completions should prefer cancellation on unified non-stream control requests")
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions unified timeout+cancellation should return application/json")
        assert_content_length("/v1/chat/completions unified timeout+cancellation", headers, body)
        assert_cancellation_payload("/v1/chat/completions unified timeout+cancellation", json.loads(body))

        stop_completion = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": False,
            "max_tokens": 4,
            "temperature": 0.0,
            "stop": "<s>",
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            stop_completion,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError("/v1/completions should honor stop under preview unified policy")
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions stop should return application/json")
        assert_content_length("/v1/completions stop", headers, body)
        assert_completion_payload("/v1/completions stop", json.loads(body), expected_finish_reason="stop")

        stop_chat = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            stop_chat,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError("/v1/chat/completions should honor stop under preview unified policy")
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions stop should return application/json")
        assert_content_length("/v1/chat/completions stop", headers, body)
        assert_chat_payload("/v1/chat/completions stop", json.loads(body), expected_finish_reason="stop")

        multi_stop_completion = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": False,
            "max_tokens": 4,
            "temperature": 0.0,
            "stop": ["</s>", "<s>"],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            multi_stop_completion,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError("/v1/completions should accept multi-stop under preview unified policy")
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions multi-stop should return application/json")
        assert_content_length("/v1/completions multi-stop", headers, body)
        assert_completion_payload(
            "/v1/completions multi-stop", json.loads(body), expected_finish_reason="stop"
        )

        multi_stop_chat = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": ["</s>", "<s>"],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            multi_stop_chat,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError("/v1/chat/completions should accept multi-stop under preview unified policy")
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions multi-stop should return application/json")
        assert_content_length("/v1/chat/completions multi-stop", headers, body)
        assert_chat_payload("/v1/chat/completions multi-stop", json.loads(body), expected_finish_reason="stop")

        multi_stop_multi_completion = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": False,
            "max_tokens": 4,
            "temperature": 0.0,
            "n": 3,
            "stop": ["</s>", "<s>"],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            multi_stop_multi_completion,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError("/v1/completions should accept multi-choice+multi-stop under preview unified policy")
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions multi-choice+multi-stop should return application/json")
        assert_content_length("/v1/completions multi-choice multi-stop", headers, body)
        assert_multi_completion_payload(
            "/v1/completions multi-choice multi-stop",
            json.loads(body),
            expected_n=3,
            expected_finish_reason="stop",
        )

        multi_stop_multi_chat = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": ["</s>", "<s>"],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            multi_stop_multi_chat,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError("/v1/chat/completions should accept multi-choice+multi-stop under preview unified policy")
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/chat/completions multi-choice+multi-stop should return application/json")
        assert_content_length("/v1/chat/completions multi-choice multi-stop", headers, body)
        assert_multi_chat_payload(
            "/v1/chat/completions multi-choice multi-stop",
            json.loads(body),
            expected_n=2,
            expected_finish_reason="stop",
        )

        blocked_multi_stop_completion = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": False,
            "max_tokens": 4,
            "temperature": 0.0,
            "stop": ["<s>", "</s>", "<s>", "</s>", "<s>"],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            blocked_multi_stop_completion,
            timeout=1.0,
        )
        if status != 501 or reason != "Not Implemented":
            raise RuntimeError("/v1/completions should keep over-limit multi-stop blocked under preview unified policy")
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions blocked multi-stop should return application/json")
        assert_content_length("/v1/completions blocked multi-stop", headers, body)
        assert_stop_limit_block(
            "/v1/completions blocked multi-stop",
            json.loads(body),
            expected_stop_max=4,
            expected_choice_max=4,
        )

        blocked_multi_choice_stream_completion = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": True,
            "max_tokens": 4,
            "temperature": 0.0,
            "n": 5,
            "timeout_ms": 1000,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            blocked_multi_choice_stream_completion,
            timeout=1.0,
        )
        if status != 501 or reason != "Not Implemented":
            raise RuntimeError("/v1/completions should keep over-limit multi-choice blocked under preview unified policy")
        if headers.get("content-type") != "application/json":
            raise RuntimeError("/v1/completions blocked multi-choice should return application/json")
        assert_content_length("/v1/completions blocked multi-choice", headers, body)
        assert_choice_limit_block(
            "/v1/completions blocked multi-choice",
            json.loads(body),
            expected_choice_max=4,
            expected_stop_max=4,
        )

        stream_completion = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": True,
            "max_tokens": 4,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            stream_completion,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError("/v1/completions should stream under preview unified policy")
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/completions stream should return text/event-stream")
        assert_content_length("/v1/completions stream", headers, body)
        events = parse_sse_events("/v1/completions stream", body)
        if len(events) != 3:
            raise RuntimeError("/v1/completions stream should return exactly 3 SSE events")
        assert_completion_chunk("/v1/completions stream", json.loads(events[0]), expect_finish_reason=False)
        assert_completion_chunk("/v1/completions stream", json.loads(events[1]), expect_finish_reason=True)
        if events[2] != "[DONE]":
            raise RuntimeError("/v1/completions stream should end with [DONE]")

        stream_completion_include_usage = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": 4,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            stream_completion_include_usage,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError("/v1/completions should accept include_usage streaming under preview unified policy")
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/completions include_usage stream should return text/event-stream")
        assert_content_length("/v1/completions include_usage stream", headers, body)
        events = parse_sse_events("/v1/completions include_usage stream", body)
        if len(events) != 4:
            raise RuntimeError("/v1/completions include_usage stream should return exactly 4 SSE events")
        first_chunk = json.loads(events[0])
        assert_completion_chunk(
            "/v1/completions include_usage stream", first_chunk, expect_finish_reason=False
        )
        if first_chunk.get("usage", "missing") is not None:
            raise RuntimeError("/v1/completions include_usage first chunk should carry usage=null")
        final_chunk = json.loads(events[1])
        assert_completion_chunk(
            "/v1/completions include_usage stream", final_chunk, expect_finish_reason=True
        )
        if final_chunk.get("usage", "missing") is not None:
            raise RuntimeError("/v1/completions include_usage final chunk should carry usage=null")
        assert_stream_usage_chunk(
            "/v1/completions include_usage stream",
            json.loads(events[2]),
            expected_object="text_completion",
            expected_model=first_chunk.get("model"),
        )
        if events[3] != "[DONE]":
            raise RuntimeError("/v1/completions include_usage stream should end with [DONE]")

        stream_chat = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
            "max_completion_tokens": 3,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            stream_chat,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError("/v1/chat/completions should stream under preview unified policy")
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/chat/completions stream should return text/event-stream")
        assert_content_length("/v1/chat/completions stream", headers, body)
        events = parse_sse_events("/v1/chat/completions stream", body)
        if len(events) != 3:
            raise RuntimeError("/v1/chat/completions stream should return exactly 3 SSE events")
        assert_chat_chunk("/v1/chat/completions stream", json.loads(events[0]), expect_finish_reason=False)
        assert_chat_chunk("/v1/chat/completions stream", json.loads(events[1]), expect_finish_reason=True)
        if events[2] != "[DONE]":
            raise RuntimeError("/v1/chat/completions stream should end with [DONE]")

        stream_chat_include_usage = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            stream_chat_include_usage,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError("/v1/chat/completions should accept include_usage streaming under preview unified policy")
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/chat/completions include_usage stream should return text/event-stream")
        assert_content_length("/v1/chat/completions include_usage stream", headers, body)
        events = parse_sse_events("/v1/chat/completions include_usage stream", body)
        if len(events) != 4:
            raise RuntimeError("/v1/chat/completions include_usage stream should return exactly 4 SSE events")
        first_chunk = json.loads(events[0])
        assert_chat_chunk(
            "/v1/chat/completions include_usage stream", first_chunk, expect_finish_reason=False
        )
        if first_chunk.get("usage", "missing") is not None:
            raise RuntimeError("/v1/chat/completions include_usage first chunk should carry usage=null")
        final_chunk = json.loads(events[1])
        assert_chat_chunk(
            "/v1/chat/completions include_usage stream", final_chunk, expect_finish_reason=True
        )
        if final_chunk.get("usage", "missing") is not None:
            raise RuntimeError("/v1/chat/completions include_usage final chunk should carry usage=null")
        assert_stream_usage_chunk(
            "/v1/chat/completions include_usage stream",
            json.loads(events[2]),
            expected_object="chat.completion.chunk",
            expected_model=first_chunk.get("model"),
        )
        if events[3] != "[DONE]":
            raise RuntimeError("/v1/chat/completions include_usage stream should end with [DONE]")

        stream_chat_codex_style_include_usage = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            stream_chat_codex_style_include_usage,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept a codex-style include_usage stream under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream should return text/event-stream"
            )
        assert_content_length("/v1/chat/completions codex-style include_usage stream", headers, body)
        events = parse_sse_events("/v1/chat/completions codex-style include_usage stream", body)
        if len(events) != 4:
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream should return exactly 4 SSE events"
            )
        first_chunk = json.loads(events[0])
        assert_chat_chunk(
            "/v1/chat/completions codex-style include_usage stream",
            first_chunk,
            expect_finish_reason=False,
        )
        if first_chunk.get("usage", "missing") is not None:
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream first chunk should carry usage=null"
            )
        final_chunk = json.loads(events[1])
        assert_chat_chunk(
            "/v1/chat/completions codex-style include_usage stream",
            final_chunk,
            expect_finish_reason=True,
        )
        if final_chunk["choices"][0]["finish_reason"] != "length":
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream should finish with length"
            )
        if final_chunk.get("usage", "missing") is not None:
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream final chunk should carry usage=null"
            )
        assert_stream_usage_chunk(
            "/v1/chat/completions codex-style include_usage stream",
            json.loads(events[2]),
            expected_object="chat.completion.chunk",
            expected_model=first_chunk.get("model"),
        )
        if events[3] != "[DONE]":
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream should end with [DONE]"
            )

        stream_chat_codex_style_include_usage_mixed_pure_text_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            stream_chat_codex_style_include_usage_mixed_pure_text_parts,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept a codex-style include_usage stream with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream with mixed pure-text parts should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions codex-style include_usage stream with mixed pure-text parts",
            headers,
            body,
        )
        events = parse_sse_events(
            "/v1/chat/completions codex-style include_usage stream with mixed pure-text parts",
            body,
        )
        if len(events) != 4:
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream with mixed pure-text parts should return exactly 4 SSE events"
            )
        first_chunk = json.loads(events[0])
        assert_chat_chunk(
            "/v1/chat/completions codex-style include_usage stream with mixed pure-text parts",
            first_chunk,
            expect_finish_reason=False,
        )
        if first_chunk.get("usage", "missing") is not None:
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream with mixed pure-text parts first chunk should carry usage=null"
            )
        final_chunk = json.loads(events[1])
        assert_chat_chunk(
            "/v1/chat/completions codex-style include_usage stream with mixed pure-text parts",
            final_chunk,
            expect_finish_reason=True,
        )
        if final_chunk["choices"][0]["finish_reason"] != "length":
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream with mixed pure-text parts should finish with length"
            )
        if final_chunk.get("usage", "missing") is not None:
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream with mixed pure-text parts final chunk should carry usage=null"
            )
        assert_stream_usage_chunk(
            "/v1/chat/completions codex-style include_usage stream with mixed pure-text parts",
            json.loads(events[2]),
            expected_object="chat.completion.chunk",
            expected_model=first_chunk.get("model"),
        )
        if events[3] != "[DONE]":
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream with mixed pure-text parts should end with [DONE]"
            )

        stream_stop_chat_codex_style_include_usage = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            stream_stop_chat_codex_style_include_usage,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept a codex-style include_usage stream stop under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream stop should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions codex-style include_usage stream stop", headers, body
        )
        events = parse_sse_events(
            "/v1/chat/completions codex-style include_usage stream stop", body
        )
        if len(events) != 4:
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream stop should return exactly 4 SSE events"
            )
        first_chunk = json.loads(events[0])
        assert_chat_chunk(
            "/v1/chat/completions codex-style include_usage stream stop",
            first_chunk,
            expect_finish_reason=False,
        )
        if first_chunk.get("usage", "missing") is not None:
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream stop first chunk should carry usage=null"
            )
        final_chunk = json.loads(events[1])
        assert_chat_chunk(
            "/v1/chat/completions codex-style include_usage stream stop",
            final_chunk,
            expect_finish_reason=True,
        )
        if final_chunk["choices"][0]["finish_reason"] != "stop":
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream stop should finish with stop"
            )
        if final_chunk.get("usage", "missing") is not None:
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream stop final chunk should carry usage=null"
            )
        assert_stream_usage_chunk(
            "/v1/chat/completions codex-style include_usage stream stop",
            json.loads(events[2]),
            expected_object="chat.completion.chunk",
            expected_model=first_chunk.get("model"),
        )
        if events[3] != "[DONE]":
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream stop should end with [DONE]"
            )

        stream_stop_chat_codex_style_include_usage_mixed_pure_text_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            stream_stop_chat_codex_style_include_usage_mixed_pure_text_parts,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept a codex-style include_usage stream stop with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream stop with mixed pure-text parts should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions codex-style include_usage stream stop with mixed pure-text parts",
            headers,
            body,
        )
        events = parse_sse_events(
            "/v1/chat/completions codex-style include_usage stream stop with mixed pure-text parts",
            body,
        )
        if len(events) != 4:
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream stop with mixed pure-text parts should return exactly 4 SSE events"
            )
        first_chunk = json.loads(events[0])
        assert_chat_chunk(
            "/v1/chat/completions codex-style include_usage stream stop with mixed pure-text parts",
            first_chunk,
            expect_finish_reason=False,
        )
        if first_chunk.get("usage", "missing") is not None:
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream stop with mixed pure-text parts first chunk should carry usage=null"
            )
        final_chunk = json.loads(events[1])
        assert_chat_chunk(
            "/v1/chat/completions codex-style include_usage stream stop with mixed pure-text parts",
            final_chunk,
            expect_finish_reason=True,
        )
        if final_chunk["choices"][0]["finish_reason"] != "stop":
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream stop with mixed pure-text parts should finish with stop"
            )
        if final_chunk.get("usage", "missing") is not None:
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream stop with mixed pure-text parts final chunk should carry usage=null"
            )
        assert_stream_usage_chunk(
            "/v1/chat/completions codex-style include_usage stream stop with mixed pure-text parts",
            json.loads(events[2]),
            expected_object="chat.completion.chunk",
            expected_model=first_chunk.get("model"),
        )
        if events[3] != "[DONE]":
            raise RuntimeError(
                "/v1/chat/completions codex-style include_usage stream stop with mixed pure-text parts should end with [DONE]"
            )

        timeout_stream_stop_chat_codex_style_include_usage = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
            "timeout_ms": 0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            timeout_stream_stop_chat_codex_style_include_usage,
            timeout=1.0,
        )
        if status != 408 or reason != "Request Timeout":
            raise RuntimeError(
                "/v1/chat/completions should return timeout for a codex-style include_usage stream stop under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions codex-style stop timeout stream should return text/event-stream"
            )
        assert_content_length("/v1/chat/completions codex-style stop timeout stream", headers, body)
        assert_sse_error(
            "/v1/chat/completions codex-style stop timeout stream",
            body,
            "request_timeout",
            "request exceeded preview timeout budget",
        )

        cancel_stream_stop_chat_codex_style_include_usage = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
            "timeout_ms": 1000,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_stream_stop_chat_codex_style_include_usage,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should return cancellation for a codex-style include_usage stream stop under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions codex-style stop cancellation stream should return text/event-stream"
            )
        assert_content_length("/v1/chat/completions codex-style stop cancellation stream", headers, body)
        assert_sse_error(
            "/v1/chat/completions codex-style stop cancellation stream",
            body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
        )

        cancel_timeout_stream_stop_chat_codex_style_include_usage = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
            "timeout_ms": 0,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_timeout_stream_stop_chat_codex_style_include_usage,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should prefer cancellation for a codex-style include_usage stream stop under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions codex-style stop combined control stream should return text/event-stream"
            )
        assert_content_length("/v1/chat/completions codex-style stop combined control stream", headers, body)
        assert_sse_error(
            "/v1/chat/completions codex-style stop combined control stream",
            body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
        )

        timeout_stream_stop_chat_codex_style_include_usage_mixed_pure_text_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
            "timeout_ms": 0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            timeout_stream_stop_chat_codex_style_include_usage_mixed_pure_text_parts,
            timeout=1.0,
        )
        if status != 408 or reason != "Request Timeout":
            raise RuntimeError(
                "/v1/chat/completions should return timeout for a codex-style include_usage stream stop with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions codex-style stop timeout stream with mixed pure-text parts should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions codex-style stop timeout stream with mixed pure-text parts",
            headers,
            body,
        )
        assert_sse_error(
            "/v1/chat/completions codex-style stop timeout stream with mixed pure-text parts",
            body,
            "request_timeout",
            "request exceeded preview timeout budget",
        )

        cancel_stream_stop_chat_codex_style_include_usage_mixed_pure_text_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
            "timeout_ms": 1000,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_stream_stop_chat_codex_style_include_usage_mixed_pure_text_parts,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should return cancellation for a codex-style include_usage stream stop with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions codex-style stop cancellation stream with mixed pure-text parts should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions codex-style stop cancellation stream with mixed pure-text parts",
            headers,
            body,
        )
        assert_sse_error(
            "/v1/chat/completions codex-style stop cancellation stream with mixed pure-text parts",
            body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
        )

        cancel_timeout_stream_stop_chat_codex_style_include_usage_mixed_pure_text_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
            "timeout_ms": 0,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_timeout_stream_stop_chat_codex_style_include_usage_mixed_pure_text_parts,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should prefer cancellation for a codex-style include_usage stream stop with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions codex-style stop combined control stream with mixed pure-text parts should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions codex-style stop combined control stream with mixed pure-text parts",
            headers,
            body,
        )
        assert_sse_error(
            "/v1/chat/completions codex-style stop combined control stream with mixed pure-text parts",
            body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
        )

        malformed_stream_stop_chat_codex_style_mixed_pure_text_metadata = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
            "metadata": [],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            malformed_stream_stop_chat_codex_style_mixed_pure_text_metadata,
            timeout=1.0,
        )
        if status != 400 or reason != "Bad Request":
            raise RuntimeError(
                "/v1/chat/completions should reject malformed codex-style stop mixed pure-text metadata under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style stop mixed pure-text metadata should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions malformed codex-style stop mixed pure-text metadata",
            headers,
            body,
        )
        assert_stream_mixed_pure_text_bad_request_payload(
            "/v1/chat/completions malformed codex-style stop mixed pure-text metadata",
            json.loads(body),
            expected_stop_count=1,
        )

        malformed_stream_stop_chat_codex_style_metadata = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
            "metadata": [],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            malformed_stream_stop_chat_codex_style_metadata,
            timeout=1.0,
        )
        if status != 400 or reason != "Bad Request":
            raise RuntimeError(
                "/v1/chat/completions should reject malformed codex-style stop metadata under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style stop metadata should return application/json"
            )
        assert_content_length("/v1/chat/completions malformed codex-style stop metadata", headers, body)
        payload = json.loads(body)
        serve_smoke.assert_openai_bad_request_payload(
            "/v1/chat/completions malformed codex-style stop metadata",
            payload,
            "chat_completions",
            "chat_completions",
        )
        request_parse = payload["request_parse"]
        if request_parse["error"] != "metadata must be an object":
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style stop metadata should preserve metadata type failure"
            )
        if request_parse["messages_present"] is not True or request_parse["message_count"] != 2:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style stop metadata should preserve message shape before failure"
            )
        if request_parse["user_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style stop metadata should preserve user presence before failure"
            )
        if request_parse["store_present"] is not True or request_parse["store"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style stop metadata should preserve store=false before failure"
            )
        if request_parse["tools_present"] is not True or request_parse["tool_count"] != 0:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style stop metadata should preserve empty tools before failure"
            )
        if request_parse["tool_choice_present"] is not True or request_parse["tool_choice_none"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style stop metadata should preserve tool_choice=none before failure"
            )
        if request_parse["parallel_tool_calls_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style stop metadata should preserve parallel_tool_calls before failure"
            )
        if request_parse["response_format_present"] is not True or request_parse["response_format_text"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style stop metadata should preserve response_format type=text before failure"
            )
        if request_parse["logprobs_present"] is not True or request_parse["logprobs"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style stop metadata should preserve logprobs=false before failure"
            )
        if request_parse["top_logprobs_present"] is not True or request_parse["top_logprobs"] != 0:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style stop metadata should preserve top_logprobs=0 before failure"
            )
        if request_parse["presence_penalty_present"] is not True or request_parse["presence_penalty"] != 0.0:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style stop metadata should preserve presence_penalty=0 before failure"
            )
        if request_parse["frequency_penalty_present"] is not True or request_parse["frequency_penalty"] != 0.0:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style stop metadata should preserve frequency_penalty=0 before failure"
            )
        if request_parse["stream_present"] is not True or request_parse["stream_requested"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style stop metadata should preserve stream intent before failure"
            )
        if request_parse["stream_options_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style stop metadata should preserve stream_options before failure"
            )
        if request_parse["stream_options_include_usage_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style stop metadata should preserve include_usage before failure"
            )
        if request_parse["stop_sequence_count"] != 1:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style stop metadata should preserve one stop sequence before failure"
            )
        if request_parse["metadata_present"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style stop metadata should not mark invalid metadata as accepted"
            )

        malformed_stream_multi_stop_chat_codex_style_metadata = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
            "metadata": [],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            malformed_stream_multi_stop_chat_codex_style_metadata,
            timeout=1.0,
        )
        if status != 400 or reason != "Bad Request":
            raise RuntimeError(
                "/v1/chat/completions should reject malformed bounded multi-choice codex-style stop metadata under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style stop metadata should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions malformed bounded multi-choice codex-style stop metadata",
            headers,
            body,
        )
        payload = json.loads(body)
        serve_smoke.assert_openai_bad_request_payload(
            "/v1/chat/completions malformed bounded multi-choice codex-style stop metadata",
            payload,
            "chat_completions",
            "chat_completions",
        )
        request_parse = payload["request_parse"]
        if request_parse["error"] != "metadata must be an object":
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style stop metadata should preserve metadata type failure"
            )
        if request_parse["messages_present"] is not True or request_parse["message_count"] != 2:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style stop metadata should preserve message shape before failure"
            )
        if request_parse["user_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style stop metadata should preserve user presence before failure"
            )
        if request_parse["store_present"] is not True or request_parse["store"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style stop metadata should preserve store=false before failure"
            )
        if request_parse["tools_present"] is not True or request_parse["tool_count"] != 0:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style stop metadata should preserve empty tools before failure"
            )
        if request_parse["tool_choice_present"] is not True or request_parse["tool_choice_none"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style stop metadata should preserve tool_choice=none before failure"
            )
        if request_parse["parallel_tool_calls_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style stop metadata should preserve parallel_tool_calls before failure"
            )
        if request_parse["response_format_present"] is not True or request_parse["response_format_text"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style stop metadata should preserve response_format type=text before failure"
            )
        if request_parse["logprobs_present"] is not True or request_parse["logprobs"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style stop metadata should preserve logprobs=false before failure"
            )
        if request_parse["top_logprobs_present"] is not True or request_parse["top_logprobs"] != 0:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style stop metadata should preserve top_logprobs=0 before failure"
            )
        if request_parse["presence_penalty_present"] is not True or request_parse["presence_penalty"] != 0.0:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style stop metadata should preserve presence_penalty=0 before failure"
            )
        if request_parse["frequency_penalty_present"] is not True or request_parse["frequency_penalty"] != 0.0:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style stop metadata should preserve frequency_penalty=0 before failure"
            )
        if request_parse["stream_present"] is not True or request_parse["stream_requested"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style stop metadata should preserve stream intent before failure"
            )
        if request_parse["stream_options_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style stop metadata should preserve stream_options before failure"
            )
        if request_parse["stream_options_include_usage_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style stop metadata should preserve include_usage before failure"
            )
        if request_parse["n_present"] is not True or request_parse["n"] != 2:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style stop metadata should preserve n=2 before failure"
            )
        if request_parse["stop_sequence_count"] != 1:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style stop metadata should preserve one stop sequence before failure"
            )
        if request_parse["metadata_present"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style stop metadata should not mark invalid metadata as accepted"
            )

        malformed_stream_multi_stop_chat_codex_style_mixed_pure_text_metadata = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
            "metadata": [],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            malformed_stream_multi_stop_chat_codex_style_mixed_pure_text_metadata,
            timeout=1.0,
        )
        if status != 400 or reason != "Bad Request":
            raise RuntimeError(
                "/v1/chat/completions should reject malformed bounded multi-choice codex-style stop mixed pure-text metadata under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style stop mixed pure-text metadata should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions malformed bounded multi-choice codex-style stop mixed pure-text metadata",
            headers,
            body,
        )
        assert_stream_mixed_pure_text_bad_request_payload(
            "/v1/chat/completions malformed bounded multi-choice codex-style stop mixed pure-text metadata",
            json.loads(body),
            expected_n=2,
            expected_stop_count=1,
        )

        blocked_stream_stop_chat_codex_style_limit = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": ["<s>", "</s>", " hello", " world", "!"],
            "timeout_ms": 1000,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            blocked_stream_stop_chat_codex_style_limit,
            timeout=1.0,
        )
        if status != 501 or reason != "Not Implemented":
            raise RuntimeError(
                "/v1/chat/completions should stay 501 when stop exceeds the codex-style streaming stop preview limit under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style streaming stop limit should return application/json"
            )
        assert_content_length("/v1/chat/completions blocked codex-style streaming stop limit", headers, body)
        payload = json.loads(body)
        assert_stop_limit_block(
            "/v1/chat/completions blocked codex-style streaming stop limit",
            payload,
            expected_stop_max=4,
            expected_choice_max=4,
        )
        request_parse = payload["request_parse"]
        if request_parse["messages_present"] is not True or request_parse["message_count"] != 2:
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style streaming stop limit should preserve message shape"
            )
        if request_parse["user_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style streaming stop limit should preserve user presence"
            )
        if request_parse["stream_present"] is not True or request_parse["stream_requested"] is not True:
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style streaming stop limit should preserve stream intent"
            )
        if request_parse["stream_options_present"] is not True or request_parse["stream_options_include_usage_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style streaming stop limit should preserve include_usage"
            )

        blocked_stream_stop_chat_codex_style_mixed_pure_text_limit = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": ["<s>", "</s>", " hello", " world", "!"],
            "timeout_ms": 1000,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            blocked_stream_stop_chat_codex_style_mixed_pure_text_limit,
            timeout=1.0,
        )
        if status != 501 or reason != "Not Implemented":
            raise RuntimeError(
                "/v1/chat/completions should stay 501 when stop exceeds the codex-style streaming stop preview limit with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style streaming stop mixed pure-text limit should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions blocked codex-style streaming stop mixed pure-text limit",
            headers,
            body,
        )
        assert_stream_mixed_pure_text_stop_limit_block(
            "/v1/chat/completions blocked codex-style streaming stop mixed pure-text limit",
            json.loads(body),
        )

        blocked_stream_multi_stop_chat_codex_style_limit = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": ["<s>", "</s>", " hello", " world", "!"],
            "timeout_ms": 1000,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            blocked_stream_multi_stop_chat_codex_style_limit,
            timeout=1.0,
        )
        if status != 501 or reason != "Not Implemented":
            raise RuntimeError(
                "/v1/chat/completions should stay 501 when bounded codex-style streaming stop exceeds the preview limit under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions blocked bounded codex-style streaming stop limit should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions blocked bounded codex-style streaming stop limit",
            headers,
            body,
        )
        payload = json.loads(body)
        assert_stop_limit_block(
            "/v1/chat/completions blocked bounded codex-style streaming stop limit",
            payload,
            expected_stop_max=4,
            expected_choice_max=4,
        )
        request_parse = payload["request_parse"]
        if request_parse["stream_present"] is not True or request_parse["stream_requested"] is not True:
            raise RuntimeError(
                "/v1/chat/completions blocked bounded codex-style streaming stop limit should preserve stream intent"
            )
        if request_parse["stream_options_present"] is not True or request_parse["stream_options_include_usage_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions blocked bounded codex-style streaming stop limit should preserve include_usage"
            )
        if request_parse["n_present"] is not True or request_parse["n"] != 2:
            raise RuntimeError(
                "/v1/chat/completions blocked bounded codex-style streaming stop limit should preserve n=2"
            )

        blocked_stream_multi_stop_chat_codex_style_mixed_pure_text_limit = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": ["<s>", "</s>", " hello", " world", "!"],
            "timeout_ms": 1000,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            blocked_stream_multi_stop_chat_codex_style_mixed_pure_text_limit,
            timeout=1.0,
        )
        if status != 501 or reason != "Not Implemented":
            raise RuntimeError(
                "/v1/chat/completions should stay 501 when bounded codex-style streaming stop exceeds the preview limit with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions blocked bounded codex-style streaming stop mixed pure-text limit should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions blocked bounded codex-style streaming stop mixed pure-text limit",
            headers,
            body,
        )
        assert_stream_mixed_pure_text_stop_limit_block(
            "/v1/chat/completions blocked bounded codex-style streaming stop mixed pure-text limit",
            json.loads(body),
            expected_n=2,
        )

        blocked_stream_chat_codex_style_choice_limit = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 5,
            "timeout_ms": 1000,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            blocked_stream_chat_codex_style_choice_limit,
            timeout=1.0,
        )
        if status != 501 or reason != "Not Implemented":
            raise RuntimeError(
                "/v1/chat/completions should stay 501 when n exceeds the codex-style streaming preview multi-choice limit under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style streaming multi-choice limit should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions blocked codex-style streaming multi-choice limit",
            headers,
            body,
        )
        payload = json.loads(body)
        assert_choice_limit_block(
            "/v1/chat/completions blocked codex-style streaming multi-choice limit",
            payload,
            expected_choice_max=4,
            expected_stop_max=4,
        )
        request_parse = payload["request_parse"]
        if request_parse["messages_present"] is not True or request_parse["message_count"] != 2:
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style streaming multi-choice limit should preserve message shape"
            )
        if request_parse["user_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style streaming multi-choice limit should preserve user presence"
            )
        if request_parse["stream_present"] is not True or request_parse["stream_requested"] is not True:
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style streaming multi-choice limit should preserve stream intent"
            )
        if request_parse["stream_options_present"] is not True or request_parse["stream_options_include_usage_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style streaming multi-choice limit should preserve include_usage"
            )
        if request_parse["n_present"] is not True or request_parse["n"] != 5:
            raise RuntimeError(
                "/v1/chat/completions blocked codex-style streaming multi-choice limit should preserve over-limit n=5"
            )

        malformed_stream_chat_codex_style_metadata = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "metadata": [],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            malformed_stream_chat_codex_style_metadata,
            timeout=1.0,
        )
        if status != 400 or reason != "Bad Request":
            raise RuntimeError(
                "/v1/chat/completions should reject malformed codex-style metadata under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style metadata should return application/json"
            )
        assert_content_length("/v1/chat/completions malformed codex-style metadata", headers, body)
        payload = json.loads(body)
        serve_smoke.assert_openai_bad_request_payload(
            "/v1/chat/completions malformed codex-style metadata",
            payload,
            "chat_completions",
            "chat_completions",
        )
        request_parse = payload["request_parse"]
        if request_parse["error"] != "metadata must be an object":
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style metadata should preserve metadata type failure"
            )
        if request_parse["messages_present"] is not True or request_parse["message_count"] != 2:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style metadata should preserve message shape before failure"
            )
        if request_parse["user_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style metadata should preserve user presence before failure"
            )
        if request_parse["store_present"] is not True or request_parse["store"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style metadata should preserve store=false before failure"
            )
        if request_parse["tools_present"] is not True or request_parse["tool_count"] != 0:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style metadata should preserve empty tools before failure"
            )
        if request_parse["tool_choice_present"] is not True or request_parse["tool_choice_none"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style metadata should preserve tool_choice=none before failure"
            )
        if request_parse["parallel_tool_calls_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style metadata should preserve parallel_tool_calls before failure"
            )
        if request_parse["response_format_present"] is not True or request_parse["response_format_text"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style metadata should preserve response_format type=text before failure"
            )
        if request_parse["logprobs_present"] is not True or request_parse["logprobs"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style metadata should preserve logprobs=false before failure"
            )
        if request_parse["top_logprobs_present"] is not True or request_parse["top_logprobs"] != 0:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style metadata should preserve top_logprobs=0 before failure"
            )
        if request_parse["presence_penalty_present"] is not True or request_parse["presence_penalty"] != 0.0:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style metadata should preserve presence_penalty=0 before failure"
            )
        if request_parse["frequency_penalty_present"] is not True or request_parse["frequency_penalty"] != 0.0:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style metadata should preserve frequency_penalty=0 before failure"
            )
        if request_parse["stream_present"] is not True or request_parse["stream_requested"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style metadata should preserve stream intent before failure"
            )
        if request_parse["stream_options_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style metadata should preserve stream_options before failure"
            )
        if request_parse["stream_options_include_usage_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style metadata should preserve include_usage before failure"
            )
        if request_parse["metadata_present"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style metadata should not mark invalid metadata as accepted"
            )

        malformed_stream_chat_codex_style_mixed_pure_text_metadata = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "metadata": [],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            malformed_stream_chat_codex_style_mixed_pure_text_metadata,
            timeout=1.0,
        )
        if status != 400 or reason != "Bad Request":
            raise RuntimeError(
                "/v1/chat/completions should reject malformed codex-style mixed pure-text metadata under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions malformed codex-style mixed pure-text metadata should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions malformed codex-style mixed pure-text metadata",
            headers,
            body,
        )
        assert_stream_mixed_pure_text_bad_request_payload(
            "/v1/chat/completions malformed codex-style mixed pure-text metadata",
            json.loads(body),
        )

        malformed_stream_multi_chat_codex_style_metadata = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "metadata": [],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            malformed_stream_multi_chat_codex_style_metadata,
            timeout=1.0,
        )
        if status != 400 or reason != "Bad Request":
            raise RuntimeError(
                "/v1/chat/completions should reject malformed bounded multi-choice codex-style metadata under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style metadata should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions malformed bounded multi-choice codex-style metadata",
            headers,
            body,
        )
        payload = json.loads(body)
        serve_smoke.assert_openai_bad_request_payload(
            "/v1/chat/completions malformed bounded multi-choice codex-style metadata",
            payload,
            "chat_completions",
            "chat_completions",
        )
        request_parse = payload["request_parse"]
        if request_parse["error"] != "metadata must be an object":
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style metadata should preserve metadata type failure"
            )
        if request_parse["messages_present"] is not True or request_parse["message_count"] != 2:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style metadata should preserve message shape before failure"
            )
        if request_parse["user_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style metadata should preserve user presence before failure"
            )
        if request_parse["store_present"] is not True or request_parse["store"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style metadata should preserve store=false before failure"
            )
        if request_parse["tools_present"] is not True or request_parse["tool_count"] != 0:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style metadata should preserve empty tools before failure"
            )
        if request_parse["tool_choice_present"] is not True or request_parse["tool_choice_none"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style metadata should preserve tool_choice=none before failure"
            )
        if request_parse["parallel_tool_calls_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style metadata should preserve parallel_tool_calls before failure"
            )
        if request_parse["response_format_present"] is not True or request_parse["response_format_text"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style metadata should preserve response_format type=text before failure"
            )
        if request_parse["logprobs_present"] is not True or request_parse["logprobs"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style metadata should preserve logprobs=false before failure"
            )
        if request_parse["top_logprobs_present"] is not True or request_parse["top_logprobs"] != 0:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style metadata should preserve top_logprobs=0 before failure"
            )
        if request_parse["presence_penalty_present"] is not True or request_parse["presence_penalty"] != 0.0:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style metadata should preserve presence_penalty=0 before failure"
            )
        if request_parse["frequency_penalty_present"] is not True or request_parse["frequency_penalty"] != 0.0:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style metadata should preserve frequency_penalty=0 before failure"
            )
        if request_parse["stream_present"] is not True or request_parse["stream_requested"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style metadata should preserve stream intent before failure"
            )
        if request_parse["stream_options_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style metadata should preserve stream_options before failure"
            )
        if request_parse["stream_options_include_usage_present"] is not True:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style metadata should preserve include_usage before failure"
            )
        if request_parse["n_present"] is not True or request_parse["n"] != 2:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style metadata should preserve n=2 before failure"
            )
        if request_parse["metadata_present"] is not False:
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style metadata should not mark invalid metadata as accepted"
            )

        malformed_stream_multi_chat_codex_style_mixed_pure_text_metadata = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "metadata": [],
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            malformed_stream_multi_chat_codex_style_mixed_pure_text_metadata,
            timeout=1.0,
        )
        if status != 400 or reason != "Bad Request":
            raise RuntimeError(
                "/v1/chat/completions should reject malformed bounded multi-choice codex-style mixed pure-text metadata under preview unified policy"
            )
        if headers.get("content-type") != "application/json":
            raise RuntimeError(
                "/v1/chat/completions malformed bounded multi-choice codex-style mixed pure-text metadata should return application/json"
            )
        assert_content_length(
            "/v1/chat/completions malformed bounded multi-choice codex-style mixed pure-text metadata",
            headers,
            body,
        )
        assert_stream_mixed_pure_text_bad_request_payload(
            "/v1/chat/completions malformed bounded multi-choice codex-style mixed pure-text metadata",
            json.loads(body),
            expected_n=2,
        )

        timeout_stream_chat_codex_style_include_usage = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "timeout_ms": 0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            timeout_stream_chat_codex_style_include_usage,
            timeout=1.0,
        )
        if status != 408 or reason != "Request Timeout":
            raise RuntimeError(
                "/v1/chat/completions should return timeout for a codex-style include_usage stream under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions codex-style timeout stream should return text/event-stream"
            )
        assert_content_length("/v1/chat/completions codex-style timeout stream", headers, body)
        assert_sse_error(
            "/v1/chat/completions codex-style timeout stream",
            body,
            "request_timeout",
            "request exceeded preview timeout budget",
        )

        cancel_stream_chat_codex_style_include_usage = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "timeout_ms": 1000,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_stream_chat_codex_style_include_usage,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should return cancellation for a codex-style include_usage stream under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions codex-style cancellation stream should return text/event-stream"
            )
        assert_content_length("/v1/chat/completions codex-style cancellation stream", headers, body)
        assert_sse_error(
            "/v1/chat/completions codex-style cancellation stream",
            body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
        )

        cancel_timeout_stream_chat_codex_style_include_usage = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "timeout_ms": 0,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_timeout_stream_chat_codex_style_include_usage,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should prefer cancellation for a codex-style include_usage stream under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions codex-style combined control stream should return text/event-stream"
            )
        assert_content_length("/v1/chat/completions codex-style combined control stream", headers, body)
        assert_sse_error(
            "/v1/chat/completions codex-style combined control stream",
            body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
        )

        timeout_stream_chat_codex_style_include_usage_mixed_pure_text_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "timeout_ms": 0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            timeout_stream_chat_codex_style_include_usage_mixed_pure_text_parts,
            timeout=1.0,
        )
        if status != 408 or reason != "Request Timeout":
            raise RuntimeError(
                "/v1/chat/completions should return timeout for a codex-style include_usage stream with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions codex-style timeout stream with mixed pure-text parts should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions codex-style timeout stream with mixed pure-text parts",
            headers,
            body,
        )
        assert_sse_error(
            "/v1/chat/completions codex-style timeout stream with mixed pure-text parts",
            body,
            "request_timeout",
            "request exceeded preview timeout budget",
        )

        cancel_stream_chat_codex_style_include_usage_mixed_pure_text_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "timeout_ms": 1000,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_stream_chat_codex_style_include_usage_mixed_pure_text_parts,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should return cancellation for a codex-style include_usage stream with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions codex-style cancellation stream with mixed pure-text parts should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions codex-style cancellation stream with mixed pure-text parts",
            headers,
            body,
        )
        assert_sse_error(
            "/v1/chat/completions codex-style cancellation stream with mixed pure-text parts",
            body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
        )

        cancel_timeout_stream_chat_codex_style_include_usage_mixed_pure_text_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "timeout_ms": 0,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_timeout_stream_chat_codex_style_include_usage_mixed_pure_text_parts,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should prefer cancellation for a codex-style include_usage stream with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions codex-style combined control stream with mixed pure-text parts should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions codex-style combined control stream with mixed pure-text parts",
            headers,
            body,
        )
        assert_sse_error(
            "/v1/chat/completions codex-style combined control stream with mixed pure-text parts",
            body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
        )

        stream_multi_chat_codex_style_include_usage = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            stream_multi_chat_codex_style_include_usage,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept a bounded multi-choice codex-style include_usage stream under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style include_usage stream",
            headers,
            body,
        )
        events = parse_sse_events(
            "/v1/chat/completions bounded multi-choice codex-style include_usage stream",
            body,
        )
        if len(events) != 4:
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream should return exactly 4 SSE events"
            )
        first_chunk = json.loads(events[0])
        first_finish_reasons = assert_multi_chat_chunk(
            "/v1/chat/completions bounded multi-choice codex-style include_usage stream",
            first_chunk,
            expected_n=2,
            expect_finish_reason=False,
        )
        if any(reason is not None for reason in first_finish_reasons):
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage first chunk should keep finish_reason null across choices"
            )
        if first_chunk.get("usage", "missing") is not None:
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage first chunk should carry usage=null"
            )
        final_chunk = json.loads(events[1])
        final_finish_reasons = assert_multi_chat_chunk(
            "/v1/chat/completions bounded multi-choice codex-style include_usage stream",
            final_chunk,
            expected_n=2,
            expect_finish_reason=True,
        )
        if any(reason != "length" for reason in final_finish_reasons):
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream should finish every choice with length"
            )
        if final_chunk.get("usage", "missing") is not None:
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage final chunk should carry usage=null"
            )
        assert_stream_usage_chunk(
            "/v1/chat/completions bounded multi-choice codex-style include_usage stream",
            json.loads(events[2]),
            expected_object="chat.completion.chunk",
            expected_model=first_chunk.get("model"),
        )
        if events[3] != "[DONE]":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream should end with [DONE]"
            )

        stream_multi_chat_codex_style_include_usage_mixed_pure_text_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            stream_multi_chat_codex_style_include_usage_mixed_pure_text_parts,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept a bounded multi-choice codex-style include_usage stream with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream with mixed pure-text parts should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style include_usage stream with mixed pure-text parts",
            headers,
            body,
        )
        events = parse_sse_events(
            "/v1/chat/completions bounded multi-choice codex-style include_usage stream with mixed pure-text parts",
            body,
        )
        if len(events) != 4:
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream with mixed pure-text parts should return exactly 4 SSE events"
            )
        first_chunk = json.loads(events[0])
        first_finish_reasons = assert_multi_chat_chunk(
            "/v1/chat/completions bounded multi-choice codex-style include_usage stream with mixed pure-text parts",
            first_chunk,
            expected_n=2,
            expect_finish_reason=False,
        )
        if any(reason is not None for reason in first_finish_reasons):
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream with mixed pure-text parts first chunk should keep finish_reason null across choices"
            )
        if first_chunk.get("usage", "missing") is not None:
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream with mixed pure-text parts first chunk should carry usage=null"
            )
        final_chunk = json.loads(events[1])
        final_finish_reasons = assert_multi_chat_chunk(
            "/v1/chat/completions bounded multi-choice codex-style include_usage stream with mixed pure-text parts",
            final_chunk,
            expected_n=2,
            expect_finish_reason=True,
        )
        if any(reason != "length" for reason in final_finish_reasons):
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream with mixed pure-text parts should finish every choice with length"
            )
        if final_chunk.get("usage", "missing") is not None:
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream with mixed pure-text parts final chunk should carry usage=null"
            )
        assert_stream_usage_chunk(
            "/v1/chat/completions bounded multi-choice codex-style include_usage stream with mixed pure-text parts",
            json.loads(events[2]),
            expected_object="chat.completion.chunk",
            expected_model=first_chunk.get("model"),
        )
        if events[3] != "[DONE]":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream with mixed pure-text parts should end with [DONE]"
            )

        stream_multi_stop_chat_codex_style_include_usage = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            stream_multi_stop_chat_codex_style_include_usage,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept a bounded multi-choice codex-style include_usage stream stop under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop",
            headers,
            body,
        )
        events = parse_sse_events(
            "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop",
            body,
        )
        if len(events) != 4:
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop should return exactly 4 SSE events"
            )
        first_chunk = json.loads(events[0])
        first_finish_reasons = assert_multi_chat_chunk(
            "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop",
            first_chunk,
            expected_n=2,
            expect_finish_reason=False,
        )
        if any(reason is not None for reason in first_finish_reasons):
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop first chunk should keep finish_reason null across choices"
            )
        if first_chunk.get("usage", "missing") is not None:
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop first chunk should carry usage=null"
            )
        final_chunk = json.loads(events[1])
        final_finish_reasons = assert_multi_chat_chunk(
            "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop",
            final_chunk,
            expected_n=2,
            expect_finish_reason=True,
        )
        if any(reason != "stop" for reason in final_finish_reasons):
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop should finish every choice with stop"
            )
        if final_chunk.get("usage", "missing") is not None:
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop final chunk should carry usage=null"
            )
        assert_stream_usage_chunk(
            "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop",
            json.loads(events[2]),
            expected_object="chat.completion.chunk",
            expected_model=first_chunk.get("model"),
        )
        if events[3] != "[DONE]":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop should end with [DONE]"
            )

        stream_multi_stop_chat_codex_style_include_usage_mixed_pure_text_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            stream_multi_stop_chat_codex_style_include_usage_mixed_pure_text_parts,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept a bounded multi-choice codex-style include_usage stream stop with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop with mixed pure-text parts should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop with mixed pure-text parts",
            headers,
            body,
        )
        events = parse_sse_events(
            "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop with mixed pure-text parts",
            body,
        )
        if len(events) != 4:
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop with mixed pure-text parts should return exactly 4 SSE events"
            )
        first_chunk = json.loads(events[0])
        first_finish_reasons = assert_multi_chat_chunk(
            "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop with mixed pure-text parts",
            first_chunk,
            expected_n=2,
            expect_finish_reason=False,
        )
        if any(reason is not None for reason in first_finish_reasons):
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop with mixed pure-text parts first chunk should keep finish_reason null across choices"
            )
        if first_chunk.get("usage", "missing") is not None:
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop with mixed pure-text parts first chunk should carry usage=null"
            )
        final_chunk = json.loads(events[1])
        final_finish_reasons = assert_multi_chat_chunk(
            "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop with mixed pure-text parts",
            final_chunk,
            expected_n=2,
            expect_finish_reason=True,
        )
        if any(reason != "stop" for reason in final_finish_reasons):
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop with mixed pure-text parts should finish every choice with stop"
            )
        if final_chunk.get("usage", "missing") is not None:
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop with mixed pure-text parts final chunk should carry usage=null"
            )
        assert_stream_usage_chunk(
            "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop with mixed pure-text parts",
            json.loads(events[2]),
            expected_object="chat.completion.chunk",
            expected_model=first_chunk.get("model"),
        )
        if events[3] != "[DONE]":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style include_usage stream stop with mixed pure-text parts should end with [DONE]"
            )

        timeout_stream_multi_stop_chat_codex_style_include_usage = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
            "timeout_ms": 0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            timeout_stream_multi_stop_chat_codex_style_include_usage,
            timeout=1.0,
        )
        if status != 408 or reason != "Request Timeout":
            raise RuntimeError(
                "/v1/chat/completions should return timeout for a bounded multi-choice codex-style include_usage stream stop under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style stop timeout stream should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style stop timeout stream",
            headers,
            body,
        )
        assert_sse_error(
            "/v1/chat/completions bounded multi-choice codex-style stop timeout stream",
            body,
            "request_timeout",
            "request exceeded preview timeout budget",
        )

        cancel_stream_multi_stop_chat_codex_style_include_usage = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
            "timeout_ms": 1000,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_stream_multi_stop_chat_codex_style_include_usage,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should return cancellation for a bounded multi-choice codex-style include_usage stream stop under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style stop cancellation stream should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style stop cancellation stream",
            headers,
            body,
        )
        assert_sse_error(
            "/v1/chat/completions bounded multi-choice codex-style stop cancellation stream",
            body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
        )

        cancel_timeout_stream_multi_stop_chat_codex_style_include_usage = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
            "timeout_ms": 0,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_timeout_stream_multi_stop_chat_codex_style_include_usage,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should prefer cancellation for a bounded multi-choice codex-style include_usage stream stop under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style stop combined control stream should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style stop combined control stream",
            headers,
            body,
        )
        assert_sse_error(
            "/v1/chat/completions bounded multi-choice codex-style stop combined control stream",
            body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
        )

        timeout_stream_multi_stop_chat_codex_style_include_usage_mixed_pure_text_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
            "timeout_ms": 0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            timeout_stream_multi_stop_chat_codex_style_include_usage_mixed_pure_text_parts,
            timeout=1.0,
        )
        if status != 408 or reason != "Request Timeout":
            raise RuntimeError(
                "/v1/chat/completions should return timeout for a bounded multi-choice codex-style include_usage stream stop with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style stop timeout stream with mixed pure-text parts should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style stop timeout stream with mixed pure-text parts",
            headers,
            body,
        )
        assert_sse_error(
            "/v1/chat/completions bounded multi-choice codex-style stop timeout stream with mixed pure-text parts",
            body,
            "request_timeout",
            "request exceeded preview timeout budget",
        )

        cancel_stream_multi_stop_chat_codex_style_include_usage_mixed_pure_text_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
            "timeout_ms": 1000,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_stream_multi_stop_chat_codex_style_include_usage_mixed_pure_text_parts,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should return cancellation for a bounded multi-choice codex-style include_usage stream stop with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style stop cancellation stream with mixed pure-text parts should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style stop cancellation stream with mixed pure-text parts",
            headers,
            body,
        )
        assert_sse_error(
            "/v1/chat/completions bounded multi-choice codex-style stop cancellation stream with mixed pure-text parts",
            body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
        )

        cancel_timeout_stream_multi_stop_chat_codex_style_include_usage_mixed_pure_text_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
            "timeout_ms": 0,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_timeout_stream_multi_stop_chat_codex_style_include_usage_mixed_pure_text_parts,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should prefer cancellation for a bounded multi-choice codex-style include_usage stream stop with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style stop combined control stream with mixed pure-text parts should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style stop combined control stream with mixed pure-text parts",
            headers,
            body,
        )
        assert_sse_error(
            "/v1/chat/completions bounded multi-choice codex-style stop combined control stream with mixed pure-text parts",
            body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
        )

        timeout_stream_multi_chat_codex_style_include_usage = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "timeout_ms": 0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            timeout_stream_multi_chat_codex_style_include_usage,
            timeout=1.0,
        )
        if status != 408 or reason != "Request Timeout":
            raise RuntimeError(
                "/v1/chat/completions should return timeout for a bounded multi-choice codex-style include_usage stream under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style timeout stream should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style timeout stream",
            headers,
            body,
        )
        assert_sse_error(
            "/v1/chat/completions bounded multi-choice codex-style timeout stream",
            body,
            "request_timeout",
            "request exceeded preview timeout budget",
        )

        cancel_stream_multi_chat_codex_style_include_usage = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "timeout_ms": 1000,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_stream_multi_chat_codex_style_include_usage,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should return cancellation for a bounded multi-choice codex-style include_usage stream under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style cancellation stream should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style cancellation stream",
            headers,
            body,
        )
        assert_sse_error(
            "/v1/chat/completions bounded multi-choice codex-style cancellation stream",
            body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
        )

        cancel_timeout_stream_multi_chat_codex_style_include_usage = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {"role": "user", "content": "hello"},
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "timeout_ms": 0,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_timeout_stream_multi_chat_codex_style_include_usage,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should prefer cancellation for a bounded multi-choice codex-style include_usage stream under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style combined control stream should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style combined control stream",
            headers,
            body,
        )
        assert_sse_error(
            "/v1/chat/completions bounded multi-choice codex-style combined control stream",
            body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
        )

        timeout_stream_multi_chat_codex_style_include_usage_mixed_pure_text_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "timeout_ms": 0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            timeout_stream_multi_chat_codex_style_include_usage_mixed_pure_text_parts,
            timeout=1.0,
        )
        if status != 408 or reason != "Request Timeout":
            raise RuntimeError(
                "/v1/chat/completions should return timeout for a bounded multi-choice codex-style include_usage stream with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style timeout stream with mixed pure-text parts should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style timeout stream with mixed pure-text parts",
            headers,
            body,
        )
        assert_sse_error(
            "/v1/chat/completions bounded multi-choice codex-style timeout stream with mixed pure-text parts",
            body,
            "request_timeout",
            "request exceeded preview timeout budget",
        )

        cancel_stream_multi_chat_codex_style_include_usage_mixed_pure_text_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "timeout_ms": 1000,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_stream_multi_chat_codex_style_include_usage_mixed_pure_text_parts,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should return cancellation for a bounded multi-choice codex-style include_usage stream with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style cancellation stream with mixed pure-text parts should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style cancellation stream with mixed pure-text parts",
            headers,
            body,
        )
        assert_sse_error(
            "/v1/chat/completions bounded multi-choice codex-style cancellation stream with mixed pure-text parts",
            body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
        )

        cancel_timeout_stream_multi_chat_codex_style_include_usage_mixed_pure_text_parts = {
            "model": "local-fixture",
            "messages": [
                {"role": "developer", "content": "he"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "he"},
                        {"type": "refusal", "refusal": "l"},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "l"},
                        {"type": "input_text", "text": "o"},
                    ],
                },
            ],
            "user": "codex-local-user",
            "metadata": {"session": "abc", "origin": "codex"},
            "store": False,
            "tools": [],
            "tool_choice": "none",
            "parallel_tool_calls": True,
            "response_format": {"type": "text"},
            "logprobs": False,
            "top_logprobs": 0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "timeout_ms": 0,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_timeout_stream_multi_chat_codex_style_include_usage_mixed_pure_text_parts,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError(
                "/v1/chat/completions should prefer cancellation for a bounded multi-choice codex-style include_usage stream with mixed pure-text parts under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError(
                "/v1/chat/completions bounded multi-choice codex-style combined control stream with mixed pure-text parts should return text/event-stream"
            )
        assert_content_length(
            "/v1/chat/completions bounded multi-choice codex-style combined control stream with mixed pure-text parts",
            headers,
            body,
        )
        assert_sse_error(
            "/v1/chat/completions bounded multi-choice codex-style combined control stream with mixed pure-text parts",
            body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
        )

        stream_multi_completion = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": True,
            "max_tokens": 4,
            "temperature": 0.0,
            "n": 3,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            stream_multi_completion,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError("/v1/completions should stream multi-choice under preview unified policy")
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/completions multi-choice stream should return text/event-stream")
        assert_content_length("/v1/completions multi-choice stream", headers, body)
        events = parse_sse_events("/v1/completions multi-choice stream", body)
        if len(events) != 3:
            raise RuntimeError("/v1/completions multi-choice stream should return exactly 3 SSE events")
        assert_multi_completion_chunk(
            "/v1/completions multi-choice stream",
            json.loads(events[0]),
            expected_n=3,
            expect_finish_reason=False,
        )
        assert_multi_completion_chunk(
            "/v1/completions multi-choice stream",
            json.loads(events[1]),
            expected_n=3,
            expect_finish_reason=True,
        )
        if events[2] != "[DONE]":
            raise RuntimeError("/v1/completions multi-choice stream should end with [DONE]")

        stream_multi_completion_include_usage = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": 4,
            "temperature": 0.0,
            "n": 3,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            stream_multi_completion_include_usage,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/completions should accept multi-choice include_usage streaming under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/completions multi-choice include_usage stream should return text/event-stream")
        assert_content_length("/v1/completions multi-choice include_usage stream", headers, body)
        events = parse_sse_events("/v1/completions multi-choice include_usage stream", body)
        if len(events) != 4:
            raise RuntimeError(
                "/v1/completions multi-choice include_usage stream should return exactly 4 SSE events"
            )
        first_chunk = json.loads(events[0])
        assert_multi_completion_chunk(
            "/v1/completions multi-choice include_usage stream",
            first_chunk,
            expected_n=3,
            expect_finish_reason=False,
        )
        if first_chunk.get("usage", "missing") is not None:
            raise RuntimeError(
                "/v1/completions multi-choice include_usage first chunk should carry usage=null"
            )
        final_chunk = json.loads(events[1])
        assert_multi_completion_chunk(
            "/v1/completions multi-choice include_usage stream",
            final_chunk,
            expected_n=3,
            expect_finish_reason=True,
        )
        if final_chunk.get("usage", "missing") is not None:
            raise RuntimeError(
                "/v1/completions multi-choice include_usage final chunk should carry usage=null"
            )
        assert_stream_usage_chunk(
            "/v1/completions multi-choice include_usage stream",
            json.loads(events[2]),
            expected_object="text_completion",
            expected_model=first_chunk.get("model"),
        )
        if events[3] != "[DONE]":
            raise RuntimeError("/v1/completions multi-choice include_usage stream should end with [DONE]")

        stream_multi_chat = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            stream_multi_chat,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError("/v1/chat/completions should stream multi-choice under preview unified policy")
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/chat/completions multi-choice stream should return text/event-stream")
        assert_content_length("/v1/chat/completions multi-choice stream", headers, body)
        events = parse_sse_events("/v1/chat/completions multi-choice stream", body)
        if len(events) != 3:
            raise RuntimeError("/v1/chat/completions multi-choice stream should return exactly 3 SSE events")
        assert_multi_chat_chunk(
            "/v1/chat/completions multi-choice stream",
            json.loads(events[0]),
            expected_n=2,
            expect_finish_reason=False,
        )
        assert_multi_chat_chunk(
            "/v1/chat/completions multi-choice stream",
            json.loads(events[1]),
            expected_n=2,
            expect_finish_reason=True,
        )
        if events[2] != "[DONE]":
            raise RuntimeError("/v1/chat/completions multi-choice stream should end with [DONE]")

        stream_multi_chat_include_usage = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            stream_multi_chat_include_usage,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept multi-choice include_usage streaming under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/chat/completions multi-choice include_usage stream should return text/event-stream")
        assert_content_length("/v1/chat/completions multi-choice include_usage stream", headers, body)
        events = parse_sse_events("/v1/chat/completions multi-choice include_usage stream", body)
        if len(events) != 4:
            raise RuntimeError(
                "/v1/chat/completions multi-choice include_usage stream should return exactly 4 SSE events"
            )
        first_chunk = json.loads(events[0])
        assert_multi_chat_chunk(
            "/v1/chat/completions multi-choice include_usage stream",
            first_chunk,
            expected_n=2,
            expect_finish_reason=False,
        )
        if first_chunk.get("usage", "missing") is not None:
            raise RuntimeError(
                "/v1/chat/completions multi-choice include_usage first chunk should carry usage=null"
            )
        final_chunk = json.loads(events[1])
        assert_multi_chat_chunk(
            "/v1/chat/completions multi-choice include_usage stream",
            final_chunk,
            expected_n=2,
            expect_finish_reason=True,
        )
        if final_chunk.get("usage", "missing") is not None:
            raise RuntimeError(
                "/v1/chat/completions multi-choice include_usage final chunk should carry usage=null"
            )
        assert_stream_usage_chunk(
            "/v1/chat/completions multi-choice include_usage stream",
            json.loads(events[2]),
            expected_object="chat.completion.chunk",
            expected_model=first_chunk.get("model"),
        )
        if events[3] != "[DONE]":
            raise RuntimeError("/v1/chat/completions multi-choice include_usage stream should end with [DONE]")

        stream_stop_completion_include_usage = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": 4,
            "temperature": 0.0,
            "stop": "<s>",
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            stream_stop_completion_include_usage,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError("/v1/completions should accept include_usage stream stop under preview unified policy")
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/completions include_usage stream stop should return text/event-stream")
        assert_content_length("/v1/completions include_usage stream stop", headers, body)
        events = parse_sse_events("/v1/completions include_usage stream stop", body)
        if len(events) != 4:
            raise RuntimeError("/v1/completions include_usage stream stop should return exactly 4 SSE events")
        first_chunk = json.loads(events[0])
        assert_completion_chunk(
            "/v1/completions include_usage stream stop", first_chunk, expect_finish_reason=False
        )
        if first_chunk.get("usage", "missing") is not None:
            raise RuntimeError("/v1/completions include_usage stream stop first chunk should carry usage=null")
        final_chunk = json.loads(events[1])
        assert_completion_chunk(
            "/v1/completions include_usage stream stop", final_chunk, expect_finish_reason=True
        )
        if json.loads(events[1])["choices"][0]["finish_reason"] != "stop":
            raise RuntimeError("/v1/completions include_usage stream stop should finish with stop")
        if final_chunk.get("usage", "missing") is not None:
            raise RuntimeError("/v1/completions include_usage stream stop final chunk should carry usage=null")
        assert_stream_usage_chunk(
            "/v1/completions include_usage stream stop",
            json.loads(events[2]),
            expected_object="text_completion",
            expected_model=first_chunk.get("model"),
        )
        if events[3] != "[DONE]":
            raise RuntimeError("/v1/completions include_usage stream stop should end with [DONE]")

        stream_stop_completion = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": True,
            "max_tokens": 4,
            "temperature": 0.0,
            "stop": "<s>",
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            stream_stop_completion,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError("/v1/completions should stream stop under preview unified policy")
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/completions stream stop should return text/event-stream")
        assert_content_length("/v1/completions stream stop", headers, body)
        events = parse_sse_events("/v1/completions stream stop", body)
        if len(events) != 3:
            raise RuntimeError("/v1/completions stream stop should return exactly 3 SSE events")
        assert_completion_chunk("/v1/completions stream stop", json.loads(events[0]), expect_finish_reason=False)
        assert_completion_chunk("/v1/completions stream stop", json.loads(events[1]), expect_finish_reason=True)
        if json.loads(events[1])["choices"][0]["finish_reason"] != "stop":
            raise RuntimeError("/v1/completions stream stop should finish with stop")
        if events[2] != "[DONE]":
            raise RuntimeError("/v1/completions stream stop should end with [DONE]")

        stream_multi_stop_completion = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": True,
            "max_tokens": 4,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            stream_multi_stop_completion,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError("/v1/completions should stream multi-choice stop under preview unified policy")
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/completions multi-choice stream stop should return text/event-stream")
        assert_content_length("/v1/completions multi-choice stream stop", headers, body)
        events = parse_sse_events("/v1/completions multi-choice stream stop", body)
        if len(events) != 3:
            raise RuntimeError("/v1/completions multi-choice stream stop should return exactly 3 SSE events")
        assert_multi_completion_chunk(
            "/v1/completions multi-choice stream stop",
            json.loads(events[0]),
            expected_n=2,
            expect_finish_reason=False,
        )
        stop_finish_reasons = assert_multi_completion_chunk(
            "/v1/completions multi-choice stream stop",
            json.loads(events[1]),
            expected_n=2,
            expect_finish_reason=True,
        )
        if stop_finish_reasons != ["stop", "stop"]:
            raise RuntimeError("/v1/completions multi-choice stream stop should finish every choice with stop")
        if events[2] != "[DONE]":
            raise RuntimeError("/v1/completions multi-choice stream stop should end with [DONE]")

        stream_stop_chat_include_usage = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            stream_stop_chat_include_usage,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError(
                "/v1/chat/completions should accept include_usage stream stop under preview unified policy"
            )
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/chat/completions include_usage stream stop should return text/event-stream")
        assert_content_length("/v1/chat/completions include_usage stream stop", headers, body)
        events = parse_sse_events("/v1/chat/completions include_usage stream stop", body)
        if len(events) != 4:
            raise RuntimeError("/v1/chat/completions include_usage stream stop should return exactly 4 SSE events")
        first_chunk = json.loads(events[0])
        assert_chat_chunk(
            "/v1/chat/completions include_usage stream stop", first_chunk, expect_finish_reason=False
        )
        if first_chunk.get("usage", "missing") is not None:
            raise RuntimeError("/v1/chat/completions include_usage stream stop first chunk should carry usage=null")
        final_chunk = json.loads(events[1])
        assert_chat_chunk(
            "/v1/chat/completions include_usage stream stop", final_chunk, expect_finish_reason=True
        )
        if json.loads(events[1])["choices"][0]["finish_reason"] != "stop":
            raise RuntimeError("/v1/chat/completions include_usage stream stop should finish with stop")
        if final_chunk.get("usage", "missing") is not None:
            raise RuntimeError("/v1/chat/completions include_usage stream stop final chunk should carry usage=null")
        assert_stream_usage_chunk(
            "/v1/chat/completions include_usage stream stop",
            json.loads(events[2]),
            expected_object="chat.completion.chunk",
            expected_model=first_chunk.get("model"),
        )
        if events[3] != "[DONE]":
            raise RuntimeError("/v1/chat/completions include_usage stream stop should end with [DONE]")

        stream_stop_chat = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            stream_stop_chat,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError("/v1/chat/completions should stream stop under preview unified policy")
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/chat/completions stream stop should return text/event-stream")
        assert_content_length("/v1/chat/completions stream stop", headers, body)
        events = parse_sse_events("/v1/chat/completions stream stop", body)
        if len(events) != 3:
            raise RuntimeError("/v1/chat/completions stream stop should return exactly 3 SSE events")
        assert_chat_chunk("/v1/chat/completions stream stop", json.loads(events[0]), expect_finish_reason=False)
        assert_chat_chunk("/v1/chat/completions stream stop", json.loads(events[1]), expect_finish_reason=True)
        if json.loads(events[1])["choices"][0]["finish_reason"] != "stop":
            raise RuntimeError("/v1/chat/completions stream stop should finish with stop")
        if events[2] != "[DONE]":
            raise RuntimeError("/v1/chat/completions stream stop should end with [DONE]")

        stream_multi_stop_chat = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "stop": "<s>",
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            stream_multi_stop_chat,
            timeout=1.0,
        )
        if status != 200 or reason != "OK":
            raise RuntimeError("/v1/chat/completions should stream multi-choice stop under preview unified policy")
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/chat/completions multi-choice stream stop should return text/event-stream")
        assert_content_length("/v1/chat/completions multi-choice stream stop", headers, body)
        events = parse_sse_events("/v1/chat/completions multi-choice stream stop", body)
        if len(events) != 3:
            raise RuntimeError("/v1/chat/completions multi-choice stream stop should return exactly 3 SSE events")
        assert_multi_chat_chunk(
            "/v1/chat/completions multi-choice stream stop",
            json.loads(events[0]),
            expected_n=2,
            expect_finish_reason=False,
        )
        stop_chat_finish_reasons = assert_multi_chat_chunk(
            "/v1/chat/completions multi-choice stream stop",
            json.loads(events[1]),
            expected_n=2,
            expect_finish_reason=True,
        )
        if stop_chat_finish_reasons != ["stop", "stop"]:
            raise RuntimeError("/v1/chat/completions multi-choice stream stop should finish every choice with stop")
        if events[2] != "[DONE]":
            raise RuntimeError("/v1/chat/completions multi-choice stream stop should end with [DONE]")

        timeout_stream_completion = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": True,
            "max_tokens": 4,
            "temperature": 0.0,
            "timeout_ms": 0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            timeout_stream_completion,
            timeout=1.0,
        )
        if status != 408 or reason != "Request Timeout":
            raise RuntimeError("/v1/completions should return 408 on unified streaming timeout request")
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/completions unified timeout should return text/event-stream")
        assert_content_length("/v1/completions unified timeout", headers, body)
        assert_sse_error(
            "/v1/completions unified timeout",
            body,
            "request_timeout",
            "request exceeded preview timeout budget",
        )

        timeout_stream_multi_completion = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": True,
            "max_tokens": 4,
            "temperature": 0.0,
            "n": 2,
            "timeout_ms": 0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            timeout_stream_multi_completion,
            timeout=1.0,
        )
        if status != 408 or reason != "Request Timeout":
            raise RuntimeError("/v1/completions should return 408 on unified multi-choice streaming timeout request")
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/completions unified multi-choice timeout should return text/event-stream")
        assert_content_length("/v1/completions unified multi-choice timeout", headers, body)
        assert_sse_error(
            "/v1/completions unified multi-choice timeout",
            body,
            "request_timeout",
            "request exceeded preview timeout budget",
        )

        timeout_stream_stop_chat = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "stop": "<s>",
            "timeout_ms": 0,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            timeout_stream_stop_chat,
            timeout=1.0,
        )
        if status != 408 or reason != "Request Timeout":
            raise RuntimeError("/v1/chat/completions should return 408 on unified streaming stop+timeout request")
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/chat/completions unified stop+timeout should return text/event-stream")
        assert_content_length("/v1/chat/completions unified stop+timeout", headers, body)
        assert_sse_error(
            "/v1/chat/completions unified stop+timeout",
            body,
            "request_timeout",
            "request exceeded preview timeout budget",
        )

        cancel_stream_chat = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "timeout_ms": 1000,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_stream_chat,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError("/v1/chat/completions should prefer cancellation on unified streaming control requests")
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/chat/completions unified cancellation should return text/event-stream")
        assert_content_length("/v1/chat/completions unified cancellation", headers, body)
        assert_sse_error(
            "/v1/chat/completions unified cancellation",
            body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
        )

        cancel_stream_multi_chat = {
            "model": "local-fixture",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
            "max_completion_tokens": 3,
            "temperature": 0.0,
            "n": 2,
            "timeout_ms": 1000,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/chat/completions",
            cancel_stream_multi_chat,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError("/v1/chat/completions should prefer cancellation on unified multi-choice streaming control requests")
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/chat/completions unified multi-choice cancellation should return text/event-stream")
        assert_content_length("/v1/chat/completions unified multi-choice cancellation", headers, body)
        assert_sse_error(
            "/v1/chat/completions unified multi-choice cancellation",
            body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
        )

        cancel_stream_stop_completion = {
            "model": "local-fixture",
            "prompt": "hello",
            "stream": True,
            "max_tokens": 4,
            "temperature": 0.0,
            "stop": "<s>",
            "timeout_ms": 1000,
            "cancel_request": True,
        }
        status, reason, headers, body = serve_smoke.post_json_with_headers(
            f"{base_url}/v1/completions",
            cancel_stream_stop_completion,
            timeout=1.0,
        )
        if status != 499 or reason != "Client Closed Request":
            raise RuntimeError("/v1/completions should prefer cancellation on unified streaming stop control requests")
        if headers.get("content-type") != "text/event-stream":
            raise RuntimeError("/v1/completions unified stop+cancellation should return text/event-stream")
        assert_content_length("/v1/completions unified stop+cancellation", headers, body)
        assert_sse_error(
            "/v1/completions unified stop+cancellation",
            body,
            "request_cancelled",
            "request cancelled by preview request-lifetime signal",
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
