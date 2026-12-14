#!/usr/bin/env python3
"""Exercise the CMP 90HX profile runner without requiring a physical GPU."""

from __future__ import annotations

import json
import stat
import subprocess
import sys
from pathlib import Path


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fake_bench_script(path: Path) -> None:
    write_text(
        path,
        """#!/usr/bin/env python3
import argparse
import json
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument('binary')
parser.add_argument('model')
parser.add_argument('--repeat', type=int, required=True)
parser.add_argument('--out-json', required=True)
parser.add_argument('--scoreboard-out', required=True)
args, run_args = parser.parse_known_args()
if run_args and run_args[0] == '--':
    run_args = run_args[1:]
assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
assert '--device' in run_args and run_args[run_args.index('--device') + 1] == '0'
assert '--cuda-kernel-timing' in run_args and run_args[run_args.index('--cuda-kernel-timing') + 1] == 'off'
assert '--require-no-execution-gguf-read' in run_args
output_fusion_on = '--no-qwen35-hybrid-output-residual-add-fusion' not in run_args
projection_fusion_on = '--no-qwen35-hybrid-projection-quad-fusion' not in run_args
alpha_beta_warp_on = '--no-qwen35-hybrid-alpha-beta-warp' not in run_args
decode_layer_graph_on = '--no-decode-layer-sequence-graph' not in run_args
gate_up_silu_fusion_on = '--int8-ffn-gate-up-silu-fusion' in run_args and '--no-int8-ffn-gate-up-silu-fusion' not in run_args
fusion_on = output_fusion_on
step_ms = 9.0 if (output_fusion_on and projection_fusion_on and alpha_beta_warp_on and decode_layer_graph_on and not gate_up_silu_fusion_on) else 9.05
steps = [
    {
        'wall_elapsed_ms': step_ms + 0.2,
        'layer_sequence_enqueue_elapsed_ms': 0.1,
        'logits_and_sampling_elapsed_ms': 0.1,
        'layers': [{'layer_index': 0, 'token_index': 1, 'attention_q_size': 1, 'attention_kv_size': 1, 'head_count': 1, 'kv_head_count': 1, 'head_dim': 1, 'hybrid_state_update_ready': False, 'kv_cache_int8': False, 'attention_score_int8': False, 'attention_value_cache_int8': False, 'attention_qkv_source': 'nxi8_cache_cuda', 'attention_qkv_int8_runtime_ready': True, 'attention_qkv_input_rmsnorm_int8_fused': True, 'attention_qkv_int8_repack_cache_used': True, 'attention_qkv_int8_repack_cache_path': 'cache.nxi8', 'attention_qkv_execution_format': 'ExecW8A8RowwiseSymmetric', 'int8_ffn_source': 'nxi8_cache_cuda', 'int8_ffn_input_rmsnorm_int8_fused': True, 'int8_ffn_int8_repack_cache_used': True, 'int8_ffn_int8_repack_cache_path': 'cache.nxi8', 'int8_ffn_gate_up_silu_fusion_used': gate_up_silu_fusion_on, 'int8_ffn_execution_format': 'ExecW8A8RowwiseSymmetric'}],
    },
    {
        'wall_elapsed_ms': step_ms,
        'layer_sequence_enqueue_elapsed_ms': 0.1,
        'logits_and_sampling_elapsed_ms': 0.1,
        'layers': [{'layer_index': 0, 'token_index': 2, 'attention_q_size': 1, 'attention_kv_size': 1, 'head_count': 1, 'kv_head_count': 1, 'head_dim': 1, 'hybrid_state_update_ready': False, 'kv_cache_int8': False, 'attention_score_int8': False, 'attention_value_cache_int8': False, 'attention_qkv_source': 'nxi8_cache_cuda', 'attention_qkv_int8_runtime_ready': True, 'attention_qkv_input_rmsnorm_int8_fused': True, 'attention_qkv_int8_repack_cache_used': True, 'attention_qkv_int8_repack_cache_path': 'cache.nxi8', 'attention_qkv_execution_format': 'ExecW8A8RowwiseSymmetric', 'int8_ffn_source': 'nxi8_cache_cuda', 'int8_ffn_input_rmsnorm_int8_fused': True, 'int8_ffn_int8_repack_cache_used': True, 'int8_ffn_int8_repack_cache_path': 'cache.nxi8', 'int8_ffn_gate_up_silu_fusion_used': gate_up_silu_fusion_on, 'int8_ffn_execution_format': 'ExecW8A8RowwiseSymmetric'}],
    },
]
steady = {'avg': step_ms, 'min': step_ms, 'max': step_ms, 'values': [step_ms]}
scenario = {
    'cuda_kernel_timing_requested': 'off',
    'qwen35_hybrid_output_residual_add_fusion_requested': output_fusion_on,
    'qwen35_hybrid_projection_quad_fusion_requested': projection_fusion_on,
    'qwen35_hybrid_alpha_beta_warp_requested': alpha_beta_warp_on,
    'decode_layer_sequence_graph_requested': decode_layer_graph_on,
    'decode_layer_sequence_graph_available': decode_layer_graph_on,
    'decode_layer_sequence_graph_used': decode_layer_graph_on,
    'int8_ffn_gate_up_silu_fusion_requested': gate_up_silu_fusion_on,
    'int8_ffn_gate_up_silu_fusion_used': gate_up_silu_fusion_on,
}
quality_gate = {
    'passed_all_runs': True,
    'generated_token_ids_consistent': True,
    'execution_coverage_consistent': True,
    'layer_topology_consistent': True,
    'qwen35_hybrid_output_residual_add_fusion_consistent': True,
    'qwen35_hybrid_projection_quad_fusion_consistent': True,
    'qwen35_hybrid_alpha_beta_warp_consistent': True,
    'decode_layer_sequence_graph_consistent': True,
    'int8_ffn_gate_up_silu_fusion_consistent': True,
}
cache_profile = {
    'loaded_all_runs': True,
    'persisted_int8_repack_cache_path': 'cache.nxi8',
    'persisted_int8_repack_cache_version': 3,
    'persisted_int8_repack_cache_tensor_count': 249,
    'persisted_int8_repack_cache_selection_kind': 'cuda_session_layer_range',
    'persisted_int8_repack_cache_selection_layer_start': 0,
    'persisted_int8_repack_cache_selection_layer_count': 32,
    'persisted_int8_repack_cache_selection_layer_end_exclusive': 32,
}
runs = [{
    'cuda_kernel_timing_requested': 'off',
    'qwen35_hybrid_output_residual_add_fusion_requested': output_fusion_on,
    'qwen35_hybrid_projection_quad_fusion_requested': projection_fusion_on,
    'qwen35_hybrid_alpha_beta_warp_requested': alpha_beta_warp_on,
    'decode_layer_sequence_graph_requested': decode_layer_graph_on,
    'decode_layer_sequence_graph_available': decode_layer_graph_on,
    'decode_layer_sequence_graph_used': decode_layer_graph_on,
    'int8_ffn_gate_up_silu_fusion_requested': gate_up_silu_fusion_on,
    'int8_ffn_gate_up_silu_fusion_used': gate_up_silu_fusion_on,
}]
payload = {
    'engine': 'Cubulate',
    'operation': 'cuda_session_int8_bench',
    'generated_token_ids': [7, 8],
    'int8_ffn_gate_up_silu_fusion_requested': gate_up_silu_fusion_on,
    'int8_ffn_gate_up_silu_fusion_used': gate_up_silu_fusion_on,
    'execution_weights_fully_cache_backed_all_runs': True,
    'execution_coverage_profile': {'execution_cache_coverage_ratio': 1.0},
    'cache_profile': cache_profile,
    'source_profile': {
        'layer_topology': {
            'signature': 'layers=1;hybrid=none;full=0;kv=0',
            'topology_consistent_across_steps': True,
        },
    },
    'runs': runs,
    'scoreboard': {
        'scenario': scenario,
        'quality_gate': quality_gate,
        'metrics': {'steady_state_step_wall_elapsed_ms': steady},
    },
}
for destination in (args.out_json, args.scoreboard_out):
    with open(destination, 'w', encoding='utf-8') as handle:
        json.dump(payload if destination == args.out_json else payload['scoreboard'], handle)
        handle.write('\\n')
""",
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def main() -> int:
    if len(sys.argv) != 3:
        print(
            "usage: cubulate_cuda_session_90hx_profile_smoke.py <profile.py> <work-dir>",
            file=sys.stderr,
        )
        return 2

    profile_script = Path(sys.argv[1]).resolve()
    work_dir = Path(sys.argv[2]).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    build_dir = work_dir / "sm86-build"
    build_dir.mkdir(exist_ok=True)
    binary = build_dir / "cubulate"
    model = work_dir / "model.gguf"
    hardware = work_dir / "hardware.json"
    bench = work_dir / "fake_bench.py"
    out = work_dir / "result.json"

    write_text(binary, "fixture binary\n")
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    write_text(model, "fixture model\n")
    write_text(
        build_dir / "CMakeCache.txt",
        "CUBULATE_ENABLE_CUDA:BOOL=ON\nCMAKE_CUDA_ARCHITECTURES:STRING=86\n",
    )
    write_json(
        hardware,
        {
            "index": 0,
            "name": "NVIDIA CMP 90HX",
            "uuid": "GPU-fixture",
            "compute_capability": 8.6,
            "driver_version": "580.159.03",
            "memory_total_mib": 10240,
            "power_limit_w": 250,
            "power_default_limit_w": 250,
            "power_max_limit_w": 250,
        },
    )
    fake_bench_script(bench)

    completed = subprocess.run(
        [
            sys.executable,
            str(profile_script),
            str(binary),
            str(model),
            "--mode",
            "qwen35-hybrid-output-residual-add-ab",
            "--bench-script",
            str(bench),
            "--hardware-json",
            str(hardware),
            "--out-json",
            str(out),
            "--repeat",
            "3",
            "--",
            "--context-length",
            "64",
            "--max-new-tokens",
            "2",
            "--bytes-per-element",
            "2",
            "--cuda-int8-weight-bits",
            "8",
            "--int8-repack-cache",
            "cache.nxi8",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(completed.stdout == "", completed.stdout)
    expect(completed.stderr == "", completed.stderr)
    payload = json.loads(out.read_text(encoding="utf-8"))
    expect(payload["operation"] == "cuda_session_90hx_output_residual_add_ab", "wrong op")
    expect(payload["hardware"]["name"] == "NVIDIA CMP 90HX", "wrong hardware")
    expect(payload["build"]["sm86_present"] is True, "missing sm86 build proof")
    expect(payload["comparison"]["quality_valid"] is True, "A/B quality contract failed")
    expect(payload["comparison"]["material_speedup"] is False, "small gain should be rejected")
    expect(payload["comparison"]["promotion_eligible"] is False, "small gain must not promote")
    expect(
        abs(payload["comparison"]["fusion_on_speedup_pct"] - (0.05 / 9.05 * 100.0)) < 1e-6,
        "wrong A/B speedup",
    )
    expect(
        payload["arms"]["fusion_on"]["steady_state_step_wall_elapsed_ms"]["avg"] == 9.0,
        "wrong fusion-on steady metric",
    )

    projection_out = work_dir / "projection_result.json"
    projection_completed = subprocess.run(
        [
            sys.executable,
            str(profile_script),
            str(binary),
            str(model),
            "--mode",
            "qwen35-hybrid-projection-quad-ab",
            "--bench-script",
            str(bench),
            "--hardware-json",
            str(hardware),
            "--out-json",
            str(projection_out),
            "--repeat",
            "3",
            "--",
            "--context-length",
            "64",
            "--max-new-tokens",
            "2",
            "--bytes-per-element",
            "2",
            "--cuda-int8-weight-bits",
            "8",
            "--int8-repack-cache",
            "cache.nxi8",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(projection_completed.stdout == "", projection_completed.stdout)
    expect(projection_completed.stderr == "", projection_completed.stderr)
    projection_payload = json.loads(projection_out.read_text(encoding="utf-8"))
    expect(
        projection_payload["operation"] == "cuda_session_90hx_projection_quad_ab",
        "wrong projection-quad operation",
    )
    expect(projection_payload["comparison"]["quality_valid"] is True, "projection A/B quality failed")
    expect(
        projection_payload["comparison"]["material_speedup"] is False,
        "small projection gain should be rejected",
    )

    alpha_beta_out = work_dir / "alpha_beta_result.json"
    alpha_beta_completed = subprocess.run(
        [
            sys.executable,
            str(profile_script),
            str(binary),
            str(model),
            "--mode",
            "qwen35-hybrid-alpha-beta-warp-ab",
            "--bench-script",
            str(bench),
            "--hardware-json",
            str(hardware),
            "--out-json",
            str(alpha_beta_out),
            "--repeat",
            "3",
            "--",
            "--context-length",
            "64",
            "--max-new-tokens",
            "2",
            "--bytes-per-element",
            "2",
            "--cuda-int8-weight-bits",
            "8",
            "--int8-repack-cache",
            "cache.nxi8",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(alpha_beta_completed.stdout == "", alpha_beta_completed.stdout)
    expect(alpha_beta_completed.stderr == "", alpha_beta_completed.stderr)
    alpha_beta_payload = json.loads(alpha_beta_out.read_text(encoding="utf-8"))
    expect(
        alpha_beta_payload["operation"] == "cuda_session_90hx_alpha_beta_warp_ab",
        "wrong alpha-beta operation",
    )
    expect(
        alpha_beta_payload["comparison"]["quality_valid"] is True,
        "alpha-beta A/B quality failed",
    )
    expect(
        alpha_beta_payload["comparison"]["material_speedup"] is False,
        "small alpha-beta gain should be rejected",
    )

    decode_graph_out = work_dir / "decode_graph_result.json"
    decode_graph_completed = subprocess.run(
        [
            sys.executable,
            str(profile_script),
            str(binary),
            str(model),
            "--mode",
            "decode-layer-sequence-graph-ab",
            "--bench-script",
            str(bench),
            "--hardware-json",
            str(hardware),
            "--out-json",
            str(decode_graph_out),
            "--repeat",
            "3",
            "--",
            "--context-length",
            "64",
            "--max-new-tokens",
            "2",
            "--prompt-token-index",
            "1",
            "--bytes-per-element",
            "2",
            "--cuda-int8-weight-bits",
            "8",
            "--int8-repack-cache",
            "cache.nxi8",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(decode_graph_completed.stdout == "", decode_graph_completed.stdout)
    expect(decode_graph_completed.stderr == "", decode_graph_completed.stderr)
    decode_graph_payload = json.loads(decode_graph_out.read_text(encoding="utf-8"))
    expect(
        decode_graph_payload["operation"] == "cuda_session_90hx_decode_layer_sequence_graph_ab",
        "wrong decode-layer-graph operation",
    )
    expect(
        decode_graph_payload["comparison"]["quality_valid"] is True,
        "decode-layer-graph A/B quality failed",
    )
    expect(
        decode_graph_payload["comparison"]["material_speedup"] is False,
        "small decode-layer-graph gain should be rejected",
    )
    expect(
        decode_graph_payload["arms"]["fusion_on"]["feature_used_matches_arm_all_samples"]
        is True,
        "graph-on arm must report graph use",
    )
    expect(
        decode_graph_payload["arms"]["fusion_off"]["feature_used_matches_arm_all_samples"]
        is True,
        "graph-off arm must report no graph use",
    )

    gate_up_silu_out = work_dir / "gate_up_silu_result.json"
    gate_up_silu_completed = subprocess.run(
        [
            sys.executable,
            str(profile_script),
            str(binary),
            str(model),
            "--mode",
            "int8-ffn-gate-up-silu-ab",
            "--bench-script",
            str(bench),
            "--hardware-json",
            str(hardware),
            "--out-json",
            str(gate_up_silu_out),
            "--repeat",
            "3",
            "--",
            "--context-length",
            "64",
            "--max-new-tokens",
            "2",
            "--bytes-per-element",
            "2",
            "--cuda-int8-weight-bits",
            "8",
            "--int8-repack-cache",
            "cache.nxi8",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(gate_up_silu_completed.stdout == "", gate_up_silu_completed.stdout)
    expect(gate_up_silu_completed.stderr == "", gate_up_silu_completed.stderr)
    gate_up_silu_payload = json.loads(gate_up_silu_out.read_text(encoding="utf-8"))
    expect(
        gate_up_silu_payload["operation"] == "cuda_session_90hx_int8_ffn_gate_up_silu_ab",
        "wrong INT8 FFN gate/up SiLU operation",
    )
    expect(
        gate_up_silu_payload["comparison"]["quality_valid"] is True,
        "INT8 FFN gate/up SiLU A/B quality failed",
    )
    expect(
        gate_up_silu_payload["arms"]["fusion_on"]["feature_used_matches_arm_all_samples"]
        is True,
        "INT8 FFN gate/up SiLU candidate must report actual use",
    )
    expect(
        gate_up_silu_payload["arms"]["fusion_off"]["feature_used_matches_arm_all_samples"]
        is True,
        "INT8 FFN gate/up SiLU control must report no use",
    )
    expect(
        gate_up_silu_payload["comparison"]["material_speedup"] is False,
        "small INT8 FFN gate/up SiLU gain should be rejected",
    )

    bad_hardware = work_dir / "bad_hardware.json"
    bad = json.loads(hardware.read_text(encoding="utf-8"))
    bad["power_limit_w"] = 200
    write_json(bad_hardware, bad)
    rejected = subprocess.run(
        [
            sys.executable,
            str(profile_script),
            str(binary),
            str(model),
            "--hardware-json",
            str(bad_hardware),
            "--validate-only",
        ],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(rejected.returncode != 0, "underpowered 90HX profile must be rejected")
    expect("unlocked 250 W" in rejected.stderr, "missing power-limit rejection")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"90HX CUDA session profile smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
