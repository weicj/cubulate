#!/usr/bin/env python3
import json
import subprocess
import sys
from pathlib import Path

import session_token_standard_block_logits_smoke


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def run_json(command: list[str]) -> dict:
    completed = subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return json.loads(completed.stdout)


def run_payload(
    binary: Path,
    fixture: Path,
    mode: str,
    *,
    token_id: int | None = None,
    extra_args: list[str] | None = None,
    expected_source: str = "gguf_repacked_cuda",
    expected_cache_used: bool = False,
    expected_cache_path: str | None = None,
) -> dict:
    args = [
        str(binary),
        "cuda-int8-attention-qkv-smoke",
        str(fixture),
        "--layer",
        "0",
        "--vector-mode",
        mode,
    ]
    if extra_args is not None:
        args.extend(extra_args)
    if mode == "onehot":
        args.extend(["--onehot-index", "3"])
    elif mode == "embedding-token":
        args.extend(["--embedding-tensor", "token_embd.weight", "--token-id", str(token_id or 0)])
    payload = run_json(args)
    expect(payload["engine"] == "Cubulate", "unexpected engine")
    expect(payload["cuda_built"] is True, "expected CUDA build")
    expect(payload["source"] == expected_source, "unexpected source")
    expect(payload["int8_repack_cache_used"] is expected_cache_used, "unexpected cache usage")
    expect(payload["int8_repack_cache_path"] == expected_cache_path, "unexpected cache path")
    expect(payload["operation"] == "int8_attention_qkv_smoke", "unexpected operation")
    expect(payload["execution_format"] == "ExecW8A8RowwiseSymmetric", "unexpected execution format")
    expect(payload["orientation"] == "rows=dimensions[1],cols=dimensions[0]", "bad orientation")
    expect(payload["layer_index"] == 0, "unexpected layer")
    expect(payload["q_tensor_name"] == "blk.0.attn_q.weight", "unexpected q tensor")
    expect(payload["q_type"] == "Q5_K", "unexpected q type")
    expect(payload["q_dimensions"] == [64, 16], "unexpected q dims")
    expect(payload["q_required_encoded_bytes"] == 704, "unexpected q encoded bytes")
    expect(payload["k_tensor_name"] == "blk.0.attn_k.weight", "unexpected k tensor")
    expect(payload["k_type"] == "Q5_K", "unexpected k type")
    expect(payload["k_dimensions"] == [64, 8], "unexpected k dims")
    expect(payload["k_required_encoded_bytes"] == 352, "unexpected k encoded bytes")
    expect(payload["v_tensor_name"] == "blk.0.attn_v.weight", "unexpected v tensor")
    expect(payload["v_type"] == "Q5_K", "unexpected v type")
    expect(payload["v_dimensions"] == [64, 8], "unexpected v dims")
    expect(payload["v_required_encoded_bytes"] == 352, "unexpected v encoded bytes")
    expect(payload["hidden_size"] == 64, "unexpected hidden size")
    expect(payload["attention_q_size"] == 16, "unexpected q width")
    expect(payload["attention_kv_size"] == 8, "unexpected kv width")
    expect(payload["vector_mode"] == mode, "unexpected vector mode")
    if mode == "embedding-token":
        expect(payload["embedding_tensor_name"] == "token_embd.weight", "unexpected embedding tensor")
        expect(payload["token_id"] == token_id, "unexpected token id")
    else:
        expect(payload["embedding_tensor_name"] is None, "unexpected embedding tensor")
        expect(payload["token_id"] is None, "unexpected token id")
    expect(payload["input_count"] == 64, "unexpected input count")
    expect(payload["quantized_input_bytes"] == 64, "unexpected input bytes")
    expect(payload["q_repacked_weight_value_bytes"] == 1024, "unexpected q value bytes")
    expect(payload["q_repacked_row_scale_bytes"] == 64, "unexpected q scale bytes")
    expect(payload["q_output_bytes"] == 64, "unexpected q output bytes")
    expect(payload["k_repacked_weight_value_bytes"] == 512, "unexpected k value bytes")
    expect(payload["k_repacked_row_scale_bytes"] == 32, "unexpected k scale bytes")
    expect(payload["k_output_bytes"] == 32, "unexpected k output bytes")
    expect(payload["v_repacked_weight_value_bytes"] == 512, "unexpected v value bytes")
    expect(payload["v_repacked_row_scale_bytes"] == 32, "unexpected v scale bytes")
    expect(payload["v_output_bytes"] == 32, "unexpected v output bytes")
    expect(payload["input_quant_mismatch_count"] == 0, "expected input quant parity")
    expect(payload["q_mismatch_count"] == 0, "expected q parity")
    expect(payload["k_mismatch_count"] == 0, "expected k parity")
    expect(payload["v_mismatch_count"] == 0, "expected v parity")
    expect(payload["mismatch_count"] == 0, "expected total parity")
    expect(payload["input_activation_scale_error"] <= 1e-6, "unexpected input scale error")
    expect(payload["input_activation_max_abs_error"] <= 1e-6, "unexpected input max abs error")
    expect(payload["q_max_abs_error"] <= 1e-6, "unexpected q error")
    expect(payload["k_max_abs_error"] <= 1e-6, "unexpected k error")
    expect(payload["v_max_abs_error"] <= 1e-6, "unexpected v error")
    expect(payload["max_abs_error"] <= 1e-6, "unexpected max abs error")
    expect(payload["input_quant_reduction_elapsed_ms"] >= 0, "unexpected quant reduction time")
    expect(payload["input_quant_kernel_elapsed_ms"] >= 0, "unexpected quant kernel time")
    expect(payload["q_kernel_elapsed_ms"] >= 0, "unexpected q kernel time")
    expect(payload["k_kernel_elapsed_ms"] >= 0, "unexpected k kernel time")
    expect(payload["v_kernel_elapsed_ms"] >= 0, "unexpected v kernel time")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["inference_ready"] is False, "smoke must not claim inference")
    return payload


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: cuda_int8_attention_qkv_smoke.py <cubulate> <fixture.gguf>", file=sys.stderr)
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    default_cache_path = fixture.with_suffix(".nxi8")
    explicit_cache_path = fixture.parent / f"{fixture.stem}.cuda_int8_cache.nxi8"
    default_cache_path.unlink(missing_ok=True)
    explicit_cache_path.unlink(missing_ok=True)
    session_token_standard_block_logits_smoke.write_session_token_standard_block_logits_fixture(
        fixture
    )

    ramp = run_payload(binary, fixture, "ramp")
    expect(ramp["onehot_index"] is None, "ramp should not report onehot index")

    onehot = run_payload(binary, fixture, "onehot")
    expect(onehot["onehot_index"] == 3, "unexpected onehot index")

    embedding_token = run_payload(binary, fixture, "embedding-token", token_id=0)
    expect(embedding_token["onehot_index"] is None, "embedding-token should not report onehot index")

    build_payload = run_json(
        [
            str(binary),
            "int8-repack-cache-build",
            str(fixture),
            str(explicit_cache_path),
            "--json",
        ]
    )
    expect(build_payload["cache_ready"] is True, "cache build must succeed")
    expect(build_payload["output_exists"] is True, "cache output must exist")

    cached_ramp = run_payload(
        binary,
        fixture,
        "ramp",
        extra_args=["--int8-repack-cache", str(explicit_cache_path)],
        expected_source="nxi8_cache_cuda",
        expected_cache_used=True,
        expected_cache_path=str(explicit_cache_path),
    )
    expect(cached_ramp["onehot_index"] is None, "cached ramp should not report onehot index")

    invalid = subprocess.run(
        [
            str(binary),
            "cuda-int8-attention-qkv-smoke",
            str(fixture),
            "--layer",
            "0",
            "--vector-mode",
            "onehot",
            "--onehot-index",
            "64",
        ],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(invalid.returncode != 0, "bad onehot index should fail")
    expect("onehot-index" in invalid.stderr, "unexpected onehot error")

    invalid_token = subprocess.run(
        [
            str(binary),
            "cuda-int8-attention-qkv-smoke",
            str(fixture),
            "--layer",
            "0",
            "--vector-mode",
            "embedding-token",
            "--embedding-tensor",
            "token_embd.weight",
            "--token-id",
            "16",
        ],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(invalid_token.returncode != 0, "out-of-range token id should fail")
    expect("outside embedding rows" in invalid_token.stderr, "unexpected token-id error")
    explicit_cache_path.unlink(missing_ok=True)
    default_cache_path.unlink(missing_ok=True)
    fixture.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"cuda int8 attention qkv smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
