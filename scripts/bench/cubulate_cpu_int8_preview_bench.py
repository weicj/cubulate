#!/usr/bin/env python3
"""Repeat and summarize Cubulate CPU INT8 preview runs."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def has_flag(args: list[str], flag: str) -> bool:
    return flag in args


def read_prompt(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise RuntimeError(f"--prompt-file must contain non-empty text: {path}")
    return text.rstrip("\r\n")


def option_value(args: list[str], flag: str) -> str | None:
    for index, value in enumerate(args[:-1]):
        if value == flag:
            return args[index + 1]
    return None


def numeric(payload: dict[str, Any], field: str) -> float:
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return float(value)
    raise RuntimeError(f"expected numeric field {field}")


def integer(payload: dict[str, Any], field: str) -> int:
    value = payload.get(field)
    if isinstance(value, (int, float)):
        return int(value)
    raise RuntimeError(f"expected integer-like field {field}")


def summarize(values: list[float]) -> dict[str, Any]:
    return {
        "avg": statistics.fmean(values),
        "min": min(values),
        "max": max(values),
        "values": values,
    }


def all_equal(values: list[Any]) -> bool:
    if not values:
        return True
    first = values[0]
    return all(value == first for value in values[1:])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--allow-execution-gguf-read", action="store_true")
    parser.add_argument("--reference-parity", action="store_true")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--scoreboard-out", type=Path)
    args, run_args = parser.parse_known_args()

    expect(args.repeat > 0, "--repeat must be greater than zero")

    run_args = list(run_args)
    if run_args and run_args[0] == "--":
        run_args = run_args[1:]

    requested_backend = option_value(run_args, "--runtime-session")
    if requested_backend is not None:
        expect(
            requested_backend == "cpu-int8-preview",
            "bench supports only --runtime-session cpu-int8-preview",
        )
    expect(not has_flag(run_args, "--json"), "bench manages --json internally")
    expect(
        not (args.prompt_file is not None and has_flag(run_args, "--prompt")),
        "bench prompt-file cannot be combined with run-side --prompt",
    )

    command = [
        str(args.binary),
        "run",
        str(args.model),
        "--runtime-session",
        "cpu-int8-preview",
        "--json",
        *run_args,
    ]
    if args.prompt_file is not None:
        command.extend(["--prompt", read_prompt(args.prompt_file)])
    if not args.allow_execution_gguf_read and not has_flag(
        command, "--require-no-execution-gguf-read"
    ):
        command.append("--require-no-execution-gguf-read")
    if not args.reference_parity and not has_flag(command, "--no-reference-parity"):
        command.append("--no-reference-parity")

    runs: list[dict[str, Any]] = []
    for index in range(args.repeat):
        wall_start = time.perf_counter()
        completed = subprocess.run(
            command,
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        wall_elapsed_ms = (time.perf_counter() - wall_start) * 1000.0
        expect(completed.stderr == "", completed.stderr)
        payload = json.loads(completed.stdout)
        expect(isinstance(payload, dict), "JSON root must be an object")
        expect(payload.get("operation") == "run", "unexpected run operation")
        expect(
            payload.get("runtime_session_backend") == "cpu-int8-preview",
            "unexpected runtime session backend",
        )
        run_result = {
            "index": index,
            "runtime_session_backend": payload.get("runtime_session_backend"),
            "wall_elapsed_ms": wall_elapsed_ms,
            "decode_ready": payload.get("decode_ready"),
            "passed": payload.get("passed"),
            "reference_parity_enabled": payload.get("reference_parity_enabled"),
            "require_no_execution_gguf_read": payload.get("require_no_execution_gguf_read"),
            "layer_start": integer(payload, "layer_start"),
            "layer_count": integer(payload, "layer_count"),
            "layer_end_exclusive": integer(payload, "layer_end_exclusive"),
            "context_length": integer(payload, "context_length"),
            "max_new_tokens": integer(payload, "max_new_tokens"),
            "execution_weights_fully_cache_backed": payload.get(
                "execution_weights_fully_cache_backed"
            ),
            "execution_weight_tensor_count": numeric(payload, "execution_weight_tensor_count"),
            "execution_cache_backed_tensor_count": numeric(
                payload, "execution_cache_backed_tensor_count"
            ),
            "execution_gguf_fallback_tensor_count": numeric(
                payload, "execution_gguf_fallback_tensor_count"
            ),
            "execution_cache_coverage_ratio": numeric(payload, "execution_cache_coverage_ratio"),
            "execution_weight_tensor_names": payload.get("execution_weight_tensor_names"),
            "execution_cache_backed_tensor_names": payload.get(
                "execution_cache_backed_tensor_names"
            ),
            "execution_gguf_fallback_tensor_names": payload.get(
                "execution_gguf_fallback_tensor_names"
            ),
            "persisted_int8_repack_cache_loaded": payload.get(
                "persisted_int8_repack_cache_loaded"
            ),
            "persisted_int8_repack_cache_path": payload.get(
                "persisted_int8_repack_cache_path"
            ),
            "persisted_int8_repack_cache_tensor_count": integer(
                payload, "persisted_int8_repack_cache_tensor_count"
            ),
            "persisted_int8_repack_cache_version": integer(
                payload, "persisted_int8_repack_cache_version"
            ),
            "persisted_int8_repack_cache_selection_kind": payload.get(
                "persisted_int8_repack_cache_selection_kind"
            ),
            "persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected": payload.get(
                "persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected"
            ),
            "persisted_int8_repack_cache_selection_layer_start": integer(
                payload, "persisted_int8_repack_cache_selection_layer_start"
            ),
            "persisted_int8_repack_cache_selection_layer_count": integer(
                payload, "persisted_int8_repack_cache_selection_layer_count"
            ),
            "persisted_int8_repack_cache_selection_layer_end_exclusive": integer(
                payload, "persisted_int8_repack_cache_selection_layer_end_exclusive"
            ),
            "prefill_elapsed_ms": numeric(payload, "prefill_elapsed_ms"),
            "decode_elapsed_ms_total": numeric(payload, "decode_elapsed_ms_total"),
            "execution_elapsed_ms_total": numeric(payload, "execution_elapsed_ms_total"),
            "prefill_tokens_per_second": numeric(payload, "prefill_tokens_per_second"),
            "decode_tokens_per_second": numeric(payload, "decode_tokens_per_second"),
            "generated_tokens_per_second": numeric(payload, "generated_tokens_per_second"),
            "prefill_token_count": numeric(payload, "prefill_token_count"),
            "generated_token_count": numeric(payload, "generated_token_count"),
            "prompt_token_index": numeric(payload, "prompt_token_index"),
            "persisted_int8_repack_cache_hit_count": numeric(
                payload, "persisted_int8_repack_cache_hit_count"
            ),
            "encoded_execution_int8_weight_tensor_read_count": numeric(
                payload, "encoded_execution_int8_weight_tensor_read_count"
            ),
        }
        runs.append(run_result)

    cache_signatures = [
        (
            run["persisted_int8_repack_cache_loaded"],
            run["persisted_int8_repack_cache_path"],
            run["persisted_int8_repack_cache_tensor_count"],
            run["persisted_int8_repack_cache_version"],
            run["persisted_int8_repack_cache_selection_kind"],
            run["persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected"],
            run["persisted_int8_repack_cache_selection_layer_start"],
            run["persisted_int8_repack_cache_selection_layer_count"],
            run["persisted_int8_repack_cache_selection_layer_end_exclusive"],
        )
        for run in runs
    ]
    cache_profile = {
        "loaded_all_runs": all(
            run["persisted_int8_repack_cache_loaded"] is True for run in runs
        ),
        "consistent_across_runs": all_equal(cache_signatures),
        "persisted_int8_repack_cache_path": runs[0]["persisted_int8_repack_cache_path"],
        "persisted_int8_repack_cache_tensor_count": runs[0][
            "persisted_int8_repack_cache_tensor_count"
        ],
        "persisted_int8_repack_cache_version": runs[0][
            "persisted_int8_repack_cache_version"
        ],
        "persisted_int8_repack_cache_selection_kind": runs[0][
            "persisted_int8_repack_cache_selection_kind"
        ],
        "persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected": runs[0][
            "persisted_int8_repack_cache_selection_cpu_int8_preview_tensors_selected"
        ],
        "persisted_int8_repack_cache_selection_layer_start": runs[0][
            "persisted_int8_repack_cache_selection_layer_start"
        ],
        "persisted_int8_repack_cache_selection_layer_count": runs[0][
            "persisted_int8_repack_cache_selection_layer_count"
        ],
        "persisted_int8_repack_cache_selection_layer_end_exclusive": runs[0][
            "persisted_int8_repack_cache_selection_layer_end_exclusive"
        ],
    }
    scoreboard = {
        "engine": "Cubulate",
        "operation": "cpu_int8_preview_scoreboard",
        "binary": str(args.binary),
        "model": {
            "path": str(args.model),
            "name": args.model.name,
        },
        "scenario": {
            "runtime_session_backend": runs[0]["runtime_session_backend"],
            "repeat": args.repeat,
            "require_no_execution_gguf_read": runs[0]["require_no_execution_gguf_read"],
            "reference_parity_enabled": runs[0]["reference_parity_enabled"],
            "layer_start": runs[0]["layer_start"],
            "layer_count": runs[0]["layer_count"],
            "layer_end_exclusive": runs[0]["layer_end_exclusive"],
            "context_length": runs[0]["context_length"],
            "prefill_token_count": runs[0]["prefill_token_count"],
            "prompt_token_index": runs[0]["prompt_token_index"],
            "max_new_tokens": runs[0]["max_new_tokens"],
        },
        "quality_gate": {
            "passed_all_runs": all(
                run["passed"] is True and run["decode_ready"] is True for run in runs
            ),
            "cache_backed_all_runs": all(
                run["execution_weights_fully_cache_backed"] is True for run in runs
            ),
        },
        "cache_profile": cache_profile,
        "metrics": {
            "wall_elapsed_ms": summarize([float(run["wall_elapsed_ms"]) for run in runs]),
            "prefill_elapsed_ms": summarize([float(run["prefill_elapsed_ms"]) for run in runs]),
            "decode_elapsed_ms_total": summarize(
                [float(run["decode_elapsed_ms_total"]) for run in runs]
            ),
            "execution_elapsed_ms_total": summarize(
                [float(run["execution_elapsed_ms_total"]) for run in runs]
            ),
            "prefill_tokens_per_second": summarize(
                [float(run["prefill_tokens_per_second"]) for run in runs]
            ),
            "decode_tokens_per_second": summarize(
                [float(run["decode_tokens_per_second"]) for run in runs]
            ),
            "generated_tokens_per_second": summarize(
                [float(run["generated_tokens_per_second"]) for run in runs]
            ),
            "execution_cache_coverage_ratio": summarize(
                [float(run["execution_cache_coverage_ratio"]) for run in runs]
            ),
        },
    }
    result = {
        "engine": "Cubulate",
        "operation": "cpu_int8_preview_bench",
        "binary": str(args.binary),
        "model": str(args.model),
        "repeat": args.repeat,
        "command": command,
        "require_no_execution_gguf_read": runs[0]["require_no_execution_gguf_read"],
        "reference_parity_enabled": runs[0]["reference_parity_enabled"],
        "cache_backed_all_runs": all(
            run["execution_weights_fully_cache_backed"] is True for run in runs
        ),
        "passed_all_runs": all(run["passed"] is True and run["decode_ready"] is True for run in runs),
        "execution_weight_tensor_names": runs[0]["execution_weight_tensor_names"],
        "execution_cache_backed_tensor_names": runs[0]["execution_cache_backed_tensor_names"],
        "execution_gguf_fallback_tensor_names": runs[0]["execution_gguf_fallback_tensor_names"],
        "cache_profile": cache_profile,
        "metrics": {
            "wall_elapsed_ms": summarize([float(run["wall_elapsed_ms"]) for run in runs]),
            "prefill_elapsed_ms": summarize([float(run["prefill_elapsed_ms"]) for run in runs]),
            "decode_elapsed_ms_total": summarize(
                [float(run["decode_elapsed_ms_total"]) for run in runs]
            ),
            "execution_elapsed_ms_total": summarize(
                [float(run["execution_elapsed_ms_total"]) for run in runs]
            ),
            "prefill_tokens_per_second": summarize(
                [float(run["prefill_tokens_per_second"]) for run in runs]
            ),
            "decode_tokens_per_second": summarize(
                [float(run["decode_tokens_per_second"]) for run in runs]
            ),
            "generated_tokens_per_second": summarize(
                [float(run["generated_tokens_per_second"]) for run in runs]
            ),
            "execution_cache_coverage_ratio": summarize(
                [float(run["execution_cache_coverage_ratio"]) for run in runs]
            ),
        },
        "scoreboard": scoreboard,
        "runs": runs,
    }

    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out_json:
        args.out_json.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    if args.scoreboard_out:
        args.scoreboard_out.write_text(
            json.dumps(scoreboard, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
