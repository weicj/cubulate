#!/usr/bin/env python3

import json
import subprocess
import sys
from pathlib import Path

import session_token_standard_block_logits_smoke

RUNNER_EXECUTOR_COUNT = 4
RUNNER_INT8_WEIGHT_COUNT = 8


def expect(condition, message):
    if not condition:
        raise RuntimeError(message)


def numeric(payload, field):
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return int(value)
    raise RuntimeError(f"expected numeric {field}")


def run_json(command):
    result = subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout.rstrip(), file=sys.stderr)
        if result.stderr:
            print(result.stderr.rstrip(), file=sys.stderr)
        raise RuntimeError(f"command failed: {result.returncode}")
    return json.loads(result.stdout)


def run_failure(command):
    return subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def tolerance(bytes_per_element: int) -> float:
    return 0.15 if bytes_per_element in (2, 4) else 0.15


def without_option(args: list[str], flag: str) -> list[str]:
    filtered: list[str] = []
    skip = False
    for value in args:
        if skip:
            skip = False
            continue
        if value == flag:
            skip = True
            continue
        filtered.append(value)
    return filtered


def build_explicit_cache(binary: str, model: Path, cache_path: Path) -> None:
    payload = run_json(
        [
            binary,
            "int8-repack-cache-build",
            str(model),
            str(cache_path),
            "--json",
        ]
    )
    expect(payload["cache_ready"] is True, "cache build must succeed")
    expect(payload["output_exists"] is True, "cache output must exist")


def assert_payload(
    payload: dict,
    model: Path,
    repeat: int,
    logits_limit: int,
    bytes_per_element: int,
    *,
    expected_attention_source: str,
    expected_attention_cache_used: bool,
    expected_attention_cache_path: str | None,
    expected_ffn_source: str,
    expected_ffn_cache_used: bool,
    expected_ffn_cache_path: str | None,
):
    kv_bytes_total = 64 * bytes_per_element
    write_bytes = 8 * bytes_per_element
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(
        payload["source"] == "cuda_session_attention_qkv_int8_ffn_logits_int8",
        "unexpected source",
    )
    expect(
        payload["operation"] == "session_token_standard_block_int8_ffn_logits_smoke",
        "unexpected operation",
    )
    expect(payload["session_prepared"] is True, "expected prepared session")
    expect(payload["session_layer_runner_ready"] is True, "expected layer runner")
    expect(
        numeric(payload, "runner_cached_executor_count") == RUNNER_EXECUTOR_COUNT,
        "unexpected cached executor count",
    )
    expect(
        numeric(payload, "runner_executor_create_count") == RUNNER_EXECUTOR_COUNT,
        "unexpected executor create count",
    )
    expect(
        numeric(payload, "runner_executor_hit_count")
        == max(0, RUNNER_EXECUTOR_COUNT * (repeat - 1)),
        "unexpected executor hit count",
    )
    expect(
        numeric(payload, "runner_cached_int8_weight_count") == RUNNER_INT8_WEIGHT_COUNT,
        "unexpected cached INT8 weight count",
    )
    expect(
        numeric(payload, "runner_int8_weight_create_count") == RUNNER_INT8_WEIGHT_COUNT,
        "unexpected INT8 weight create count",
    )
    expect(
        numeric(payload, "runner_int8_weight_hit_count") == 0,
        "unexpected INT8 weight hit count",
    )
    expect(payload["standard_block_ready"] is True, "expected standard block")
    expect(payload["attention_block_ready"] is True, "expected attention block")
    expect(payload["ffn_block_ready"] is True, "expected FFN block")
    expect(payload["int8_ffn_runtime_ready"] is True, "expected INT8 FFN runtime")
    expect(payload["runtime_logits_ready"] is True, "expected logits runtime")
    expect(
        payload["output_weight_source"] == expected_ffn_source,
        "unexpected output weight source",
    )
    expect(
        payload["output_weight_int8_repack_cache_used"] is expected_ffn_cache_used,
        "unexpected output weight cache usage",
    )
    expect(
        payload["output_weight_int8_repack_cache_path"] == expected_ffn_cache_path,
        "unexpected output weight cache path",
    )
    expect(
        payload["output_weight_int8_runtime_ready"] is True,
        "expected output weight INT8 runtime readiness",
    )
    expect(
        payload["output_weight_execution_format"] == "ExecW8A8RowwiseSymmetric",
        "unexpected output weight execution format",
    )
    expect(payload["attention_projected_q_reused"] is True, "expected Q reuse")
    expect(
        payload["attention_qkv_source"] == expected_attention_source,
        "unexpected attention QKV source",
    )
    expect(
        payload["attention_qkv_int8_repack_cache_used"] is expected_attention_cache_used,
        "unexpected attention cache usage",
    )
    expect(
        payload["attention_qkv_int8_repack_cache_path"] == expected_attention_cache_path,
        "unexpected attention cache path",
    )
    expect(
        payload["attention_qkv_int8_runtime_ready"] is True,
        "expected INT8 QKV runtime readiness",
    )
    expect(
        payload["attention_qkv_execution_format"] == "ExecW8A8RowwiseSymmetric",
        "unexpected attention QKV execution format",
    )
    expect(
        payload["attention_output_source"] == expected_attention_source,
        "unexpected attention output source",
    )
    expect(
        payload["attention_output_int8_repack_cache_used"] is expected_attention_cache_used,
        "unexpected attention output cache usage",
    )
    expect(
        payload["attention_output_int8_repack_cache_path"] == expected_attention_cache_path,
        "unexpected attention output cache path",
    )
    expect(
        payload["attention_output_int8_runtime_ready"] is True,
        "expected attention output INT8 runtime readiness",
    )
    expect(
        payload["attention_output_execution_format"] == "ExecW8A8RowwiseSymmetric",
        "unexpected attention output execution format",
    )
    expect(numeric(payload, "q_projection_execution_count") == 1, "bad Q projection count")
    expect(numeric(payload, "k_projection_execution_count") == 1, "bad K projection count")
    expect(numeric(payload, "v_projection_execution_count") == 1, "bad V projection count")
    expect(payload["attention_execution_ready"] is False, "must not claim attention execution")
    expect(payload["inference_ready"] is False, "must not claim inference")
    expect(Path(payload["file"]).resolve() == model.resolve(), "unexpected model path")
    expect(numeric(payload, "prompt_bytes") == 5, "unexpected prompt bytes")
    expect(payload["token_ids"] == [0, 9, 1], "unexpected token ids")
    expect(numeric(payload, "token_count") == 3, "unexpected token count")
    expect(numeric(payload, "prompt_token_index") == 1, "unexpected prompt token index")
    expect(numeric(payload, "prompt_token_id") == 9, "unexpected prompt token id")
    expect(numeric(payload, "kv_layer_count") == 1, "unexpected KV layer count")
    expect(numeric(payload, "kv_bytes_total") == kv_bytes_total, "unexpected KV bytes")
    expect(numeric(payload, "layer_index") == 0, "unexpected layer")
    expect(numeric(payload, "context_length") == 4, "unexpected context length")
    expect(numeric(payload, "visible_context_length") == 2, "unexpected visible context")
    expect(payload["layer_execution_plan_ready"] is True, "expected ready plan")
    expect(payload["layer_shape_contract_ready"] is True, "expected ready contract")
    expect(numeric(payload, "hidden_size") == 64, "unexpected hidden")
    expect(numeric(payload, "vocab_size") == 16, "unexpected vocab")
    expect(numeric(payload, "logits_rows") == 16, "unexpected logits rows")
    expect(numeric(payload, "attention_q_size") == 16, "unexpected Q size")
    expect(numeric(payload, "attention_kv_size") == 8, "unexpected KV size")
    expect(numeric(payload, "ffn_intermediate_size") == 8, "unexpected FFN width")
    expect(numeric(payload, "head_count") == 4, "unexpected head count")
    expect(numeric(payload, "head_dim") == 4, "unexpected head dim")
    expect(numeric(payload, "kv_head_count") == 2, "unexpected KV heads")
    expect(numeric(payload, "score_count") == 8, "unexpected score count")
    expect(numeric(payload, "score_cols") == 2, "unexpected score cols")
    expect(numeric(payload, "bytes_per_element") == bytes_per_element, "unexpected bytes per element")
    expect(payload["embedding_tensor_name"] == "token_embd.weight", "unexpected embedding")
    expect(payload["attention_norm_tensor_name"] == "blk.0.attn_norm.weight", "bad attn norm")
    expect(payload["ffn_norm_tensor_name"] == "blk.0.ffn_norm.weight", "bad ffn norm")
    expect(payload["int8_ffn_source"] == expected_ffn_source, "unexpected INT8 FFN source")
    expect(
        payload["int8_ffn_int8_repack_cache_used"] is expected_ffn_cache_used,
        "unexpected INT8 FFN cache usage",
    )
    expect(
        payload["int8_ffn_int8_repack_cache_path"] == expected_ffn_cache_path,
        "unexpected INT8 FFN cache path",
    )
    expect(payload["gate_tensor_name"] == "blk.0.ffn_gate.weight", "bad gate tensor")
    expect(payload["up_tensor_name"] == "blk.0.ffn_up.weight", "bad up tensor")
    expect(payload["down_tensor_name"] == "blk.0.ffn_down.weight", "bad down tensor")
    expect(payload["execution_format"] == "ExecW8A8RowwiseSymmetric", "unexpected execution format")
    expect(payload["output_tensor_name"] == "output.weight", "unexpected output")
    expect(numeric(payload, "key_write_bytes") == write_bytes, "unexpected key write")
    expect(numeric(payload, "value_write_bytes") == write_bytes, "unexpected value write")
    expect(numeric(payload, "repeat") == repeat, "unexpected repeat")
    expect(payload["input_source"] == "prompt_embedding", "unexpected input source")
    expect(numeric(payload, "input_count") == 64, "unexpected input count")
    expect(numeric(payload, "input_bytes") == 256, "unexpected input bytes")
    expect(numeric(payload, "standard_output_count") == 64, "unexpected output count")
    expect(numeric(payload, "standard_output_bytes") == 256, "unexpected output bytes")
    expect(numeric(payload, "logits_output_count") == logits_limit, "unexpected logits count")
    expect(numeric(payload, "logits_output_bytes") == logits_limit * 4, "bad logits bytes")
    expect(numeric(payload, "resident_tensor_count") >= 11, "unexpected resident count")
    expect(numeric(payload, "bound_weight_count") >= 9, "unexpected bound count")
    expect(payload["final_hidden_mismatch_count"] == 0, "final hidden mismatch")
    expect(payload["logits_mismatch_count"] == 0, "logits mismatch")
    expect(payload["mismatch_count"] == 0, "unexpected mismatch count")
    expect(payload["max_abs_error"] <= tolerance(bytes_per_element), "max error too high")
    expect(payload["passed"] is True, "expected pass")


def main():
    if len(sys.argv) < 3:
        print(
            "usage: cuda_session_token_standard_block_int8_ffn_logits_smoke.py <cubulate> <model.gguf> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    binary = sys.argv[1]
    model = Path(sys.argv[2])
    extra_args = sys.argv[3:]
    default_cache_path = model.with_suffix(".nxi8")
    explicit_cache_path = model.parent / f"{model.stem}.cuda_int8_cache.nxi8"
    default_cache_path.unlink(missing_ok=True)
    explicit_cache_path.unlink(missing_ok=True)
    session_token_standard_block_logits_smoke.write_session_token_standard_block_logits_fixture(model)
    build_explicit_cache(binary, model, explicit_cache_path)

    clean_extra_args = without_option(extra_args, "--bytes-per-element")
    base_common = [
        binary,
        "cuda-session-token-standard-block-int8-ffn-logits-smoke",
        str(model),
        *clean_extra_args,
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
        "--logits-limit",
        "4",
    ]
    for bytes_per_element in (4, 2):
        base = [*base_common, "--bytes-per-element", str(bytes_per_element)]

        first = run_json(base)
        assert_payload(
            first,
            model,
            1,
            4,
            bytes_per_element,
            expected_attention_source="gguf_repacked_cuda",
            expected_attention_cache_used=False,
            expected_attention_cache_path=None,
            expected_ffn_source="gguf_repacked_cuda",
            expected_ffn_cache_used=False,
            expected_ffn_cache_path=None,
        )

        repeated = run_json([*base, "--repeat", "2"])
        assert_payload(
            repeated,
            model,
            2,
            4,
            bytes_per_element,
            expected_attention_source="gguf_repacked_cuda",
            expected_attention_cache_used=False,
            expected_attention_cache_path=None,
            expected_ffn_source="gguf_repacked_cuda",
            expected_ffn_cache_used=False,
            expected_ffn_cache_path=None,
        )

        cached = run_json([*base, "--int8-repack-cache", str(explicit_cache_path)])
        assert_payload(
            cached,
            model,
            1,
            4,
            bytes_per_element,
            expected_attention_source="nxi8_cache_cuda",
            expected_attention_cache_used=True,
            expected_attention_cache_path=str(explicit_cache_path),
            expected_ffn_source="nxi8_cache_cuda",
            expected_ffn_cache_used=True,
            expected_ffn_cache_path=str(explicit_cache_path),
        )

    bad_prompt = run_failure(
        [
            binary,
            "cuda-session-token-standard-block-int8-ffn-logits-smoke",
            str(model),
            *clean_extra_args,
            "--prompt",
            "hello",
            "--add-bos",
            "--add-eos",
            "--bytes-per-element",
            "4",
            "--layer",
            "0",
            "--context-length",
            "4",
            "--prompt-token-index",
            "3",
        ]
    )
    expect(bad_prompt.returncode != 0, "bad prompt index should fail")
    expect("prompt" in bad_prompt.stderr, "unexpected prompt index error")
    explicit_cache_path.unlink(missing_ok=True)
    default_cache_path.unlink(missing_ok=True)
    model.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"cuda session token standard block INT8 FFN logits smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
