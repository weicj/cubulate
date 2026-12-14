#!/usr/bin/env python3
import json
import subprocess
import sys
from pathlib import Path

import session_token_ffn_logits_smoke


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
        "cuda-int8-ffn-smoke",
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
    expect(payload["operation"] == "int8_ffn_smoke", "unexpected operation")
    expect(payload["requested_weight_bits"] == 8, "unexpected requested weight bits")
    expect(payload["quantization_profile"] == "w8", "unexpected quantization profile")
    expect(payload["execution_format"] == "ExecW8A8RowwiseSymmetric", "unexpected execution format")
    expect(payload["orientation"] == "rows=dimensions[1],cols=dimensions[0]", "bad orientation")
    expect(payload["layer_index"] == 0, "unexpected layer")
    expect(payload["gate_tensor_name"] == "blk.0.ffn_gate.weight", "unexpected gate tensor")
    expect(payload["gate_type"] == "Q5_K", "unexpected gate type")
    expect(payload["gate_effective_weight_bits"] == 8, "unexpected gate effective weight bits")
    expect(payload["gate_dimensions"] == [64, 8], "unexpected gate dims")
    expect(payload["gate_required_encoded_bytes"] == 352, "unexpected gate encoded bytes")
    expect(payload["up_tensor_name"] == "blk.0.ffn_up.weight", "unexpected up tensor")
    expect(payload["up_type"] == "Q6_K", "unexpected up type")
    expect(payload["up_effective_weight_bits"] == 8, "unexpected up effective weight bits")
    expect(payload["up_dimensions"] == [64, 8], "unexpected up dims")
    expect(payload["up_required_encoded_bytes"] == 420, "unexpected up encoded bytes")
    expect(payload["down_tensor_name"] == "blk.0.ffn_down.weight", "unexpected down tensor")
    expect(payload["down_type"] == "Q4_K", "unexpected down type")
    expect(payload["down_effective_weight_bits"] == 8, "unexpected down effective weight bits")
    expect(payload["down_dimensions"] == [8, 64], "unexpected down dims")
    expect(payload["down_required_encoded_bytes"] == 288, "unexpected down encoded bytes")
    expect(payload["hidden_size"] == 64, "unexpected hidden size")
    expect(payload["ffn_intermediate_size"] == 8, "unexpected ffn width")
    expect(payload["vector_mode"] == mode, "unexpected vector mode")
    if mode == "embedding-token":
        expect(payload["embedding_tensor_name"] == "token_embd.weight", "unexpected embedding tensor")
        expect(payload["token_id"] == token_id, "unexpected token id")
    else:
        expect(payload["embedding_tensor_name"] is None, "unexpected embedding tensor")
        expect(payload["token_id"] is None, "unexpected token id")
    expect(payload["input_count"] == 64, "unexpected input count")
    expect(payload["quantized_input_bytes"] == 64, "unexpected input bytes")
    expect(payload["gate_repacked_weight_value_bytes"] == 512, "unexpected gate value bytes")
    expect(payload["gate_repacked_row_scale_bytes"] == 32, "unexpected gate row scale bytes")
    expect(payload["gate_output_bytes"] == 32, "unexpected gate output bytes")
    expect(payload["up_repacked_weight_value_bytes"] == 512, "unexpected up value bytes")
    expect(payload["up_repacked_row_scale_bytes"] == 32, "unexpected up row scale bytes")
    expect(payload["up_output_bytes"] == 32, "unexpected up output bytes")
    expect(payload["fused_output_bytes"] == 32, "unexpected fused output bytes")
    expect(payload["fused_quantized_bytes"] == 8, "unexpected fused quantized bytes")
    expect(payload["down_repacked_weight_value_bytes"] == 512, "unexpected down value bytes")
    expect(payload["down_repacked_row_scale_bytes"] == 256, "unexpected down row scale bytes")
    expect(payload["output_bytes"] == 256, "unexpected output bytes")
    expect(payload["input_quant_mismatch_count"] == 0, "expected input quant parity")
    expect(payload["gate_mismatch_count"] == 0, "expected gate parity")
    expect(payload["up_mismatch_count"] == 0, "expected up parity")
    expect(payload["fused_mismatch_count"] == 0, "expected fused parity")
    expect(payload["output_mismatch_count"] == 0, "expected output parity")
    expect(payload["mismatch_count"] == 0, "expected total parity")
    expect(payload["input_activation_scale_error"] <= 1e-6, "unexpected input scale error")
    expect(payload["input_activation_max_abs_error"] <= 1e-6, "unexpected input max abs error")
    expect(payload["fused_activation_scale_error"] <= 1e-5, "unexpected fused scale error")
    expect(payload["fused_activation_max_abs_error"] <= 1e-5, "unexpected fused max abs error")
    expect(payload["gate_max_abs_error"] <= 1e-6, "unexpected gate error")
    expect(payload["up_max_abs_error"] <= 1e-6, "unexpected up error")
    expect(payload["fused_max_abs_error"] <= 1e-5, "unexpected fused error")
    expect(payload["output_max_abs_error"] <= 1e-4, "unexpected output error")
    expect(payload["max_abs_error"] <= 1e-4, "unexpected max abs error")
    expect(payload["passed"] is True, "expected pass")
    expect(payload["inference_ready"] is False, "smoke must not claim inference")
    return payload


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: cuda_int8_ffn_smoke.py <cubulate> <fixture.gguf>", file=sys.stderr)
        return 2

    binary = Path(sys.argv[1])
    fixture = Path(sys.argv[2])
    default_cache_path = fixture.with_suffix(".nxi8")
    explicit_cache_path = fixture.parent / f"{fixture.stem}.cuda_int8_cache.nxi8"
    default_cache_path.unlink(missing_ok=True)
    explicit_cache_path.unlink(missing_ok=True)
    session_token_ffn_logits_smoke.write_session_token_ffn_logits_fixture(fixture)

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
            "cuda-int8-ffn-smoke",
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
            "cuda-int8-ffn-smoke",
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
        print(f"cuda int8 ffn smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
