#!/usr/bin/env python3
import sys
from pathlib import Path

import session_greedy_decode_smoke


def main():
    if len(sys.argv) < 3:
        print(
            "usage: cuda_session_greedy_decode_int8_ffn_smoke.py <cubulate> <model.gguf> [cuda args...]",
            file=sys.stderr,
        )
        return 2

    return session_greedy_decode_smoke.run_smoke(
        binary=sys.argv[1],
        model=Path(sys.argv[2]),
        extra_args=sys.argv[3:],
        command_name="cuda-session-greedy-decode-int8-ffn",
        expected_source="cuda_session_attention_qkv_int8_ffn_logits_int8",
        expected_operation="session_greedy_decode_int8_ffn",
        expected_runner_executor_hit_count=7,
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"CUDA session greedy decode INT8 FFN smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
