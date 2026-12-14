#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("llamacpp_server_harness", path)
    expect(spec is not None and spec.loader is not None, f"failed to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class DummyPopen:
    def __init__(self, *args, **kwargs) -> None:
        self.pid = 12345
        self.returncode = None

    def poll(self):
        return None


def fake_nvidia_sample() -> dict[str, object]:
    return {
        "_sample_wall_time": 0.0,
        "raw": "",
        "timestamp": "2026/07/08 00:00:00.000",
        "pstate": "P0",
        "temperature_gpu_c": 42.0,
        "power_draw_w": 10.0,
        "power_limit_w": 75.0,
        "clocks_sm_mhz": 1113.0,
        "clocks_mem_mhz": 2999.0,
        "clocks_gr_mhz": 1113.0,
        "utilization_gpu_pct": 0.0,
        "utilization_memory_pct": 0.0,
        "memory_used_mib": 0.0,
        "throttle_active": "0x0000000000000000",
        "throttle_sw_power_cap": "Not Active",
        "throttle_hw_slowdown": "Not Active",
    }


def fake_run_completion(args, payload, run_name: str, out_path: Path) -> dict[str, object]:
    data: dict[str, object] = {
        "timings": {
            "prompt_per_second": 10.0,
            "predicted_per_second": 20.0,
            "prompt_ms": 100.0,
            "predicted_ms": 50.0,
        },
        "tokens_evaluated": 2,
        "tokens_predicted": args.n_predict,
        "stop_type": "limit",
        "truncated": False,
        "_wall_s": 0.2,
        "_run_name": run_name,
    }
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def run_case(module, root: Path, mode: str) -> None:
    out_dir = root / f"out_{mode}"
    server = root / "llama-server"
    model = root / "fixture.gguf"
    prompt_file = root / "prompt.txt"
    prompt_json = root / "prompt.json"

    parser = module.build_arg_parser()
    argv = [
        "--server",
        str(server),
        "--model",
        str(model),
        "--out-dir",
        str(out_dir),
        "--repeat",
        "1",
        "--warmup",
        "0",
        "--n-predict",
        "2",
        "--port",
        "19580" if mode == "file" else "19581",
    ]
    if mode == "file":
        argv.extend(["--prompt-file", str(prompt_file)])
    else:
        argv.extend(["--prompt-json", str(prompt_json)])
    args = parser.parse_args(argv)
    rc = module.run_harness(args)
    expect(rc == 0, f"run_harness must succeed for {mode}")

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    expect(summary["prompt_actual_tokens"] == 2, f"bad prompt_actual_tokens for {mode}")
    expect(summary["prompt_target_tokens"] == 2, f"bad prompt_target_tokens for {mode}")
    expect(summary["summary"]["tokens_evaluated"]["median"] == 2.0, f"bad evaluated tokens for {mode}")
    expect(summary["summary"]["tokens_predicted"]["median"] == 2.0, f"bad predicted tokens for {mode}")


def main() -> int:
    if len(sys.argv) != 2:
        print(
            "usage: llamacpp_server_harness_prompt_input_smoke.py <llamacpp_server_harness.py>",
            file=sys.stderr,
        )
        return 2

    script_path = Path(sys.argv[1])
    module = load_module(script_path)

    module.ensure_port_free = lambda host, port: None
    module.wait_ready = lambda host, port, timeout_s, proc=None: None
    module.start_telemetry = lambda path, interval_s: (module.threading.Event(), None)
    module.nvidia_smi_sample = fake_nvidia_sample
    module.capture_environment = lambda args, cmd: {}
    module.scan_logs = lambda paths: {"patterns": {}, "has_error_pattern": False}
    module.summarize_telemetry = lambda path: {"n": 0}
    module.stop_process = lambda proc: getattr(proc, "_stdout_handle", None) and proc._stdout_handle.close()
    module.tokenize = lambda host, port, text, timeout: 2
    module.run_completion = fake_run_completion
    module.subprocess.Popen = DummyPopen

    with tempfile.TemporaryDirectory(prefix="llamacpp_server_harness_smoke_") as tmpdir:
        root = Path(tmpdir)
        server = root / "llama-server"
        model = root / "fixture.gguf"
        prompt_file = root / "prompt.txt"
        prompt_json = root / "prompt.json"
        server.write_text("", encoding="utf-8")
        model.write_text("", encoding="utf-8")
        prompt_file.write_text("hello\n", encoding="utf-8")
        prompt_json.write_text(json.dumps({"prompt": "hello\n"}) + "\n", encoding="utf-8")

        run_case(module, root, "file")
        run_case(module, root, "json")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"llamacpp server harness prompt input smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
