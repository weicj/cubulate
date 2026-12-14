#!/usr/bin/env python3
import sys
from pathlib import Path

import session_greedy_decode_smoke


def main():
    if len(sys.argv) < 3:
        print(
            "usage: run_cuda_session_greedy_decode_smoke.py <cubulate> <model.gguf> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    return session_greedy_decode_smoke.run_smoke(
        binary=sys.argv[1],
        model=Path(sys.argv[2]),
        extra_args=["--runtime-session", "cuda", "--json", *sys.argv[3:]],
        command_name="run",
        expected_source="cli_run",
        expected_operation="run",
        expected_runner_executor_hit_count=7,
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"run CUDA session greedy decode smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
