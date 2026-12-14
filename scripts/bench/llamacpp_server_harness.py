#!/usr/bin/env python3
"""llama.cpp-first server benchmark harness for Cubulate research.

This intentionally measures llama-server end-to-end timings first. Cubulate
uses the resulting scoreboard and bottleneck map as architecture input.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from typing import Any


ERROR_PATTERNS = [
    "CUDA error",
    "CUDA illegal",
    "illegal instruction",
    "GGML_ASSERT",
    "out of memory",
    "segmentation fault",
    "non-consecutive token position",
    "nan",
    "Xid",
]


DEFAULT_OUT_ROOT = Path("artifacts/llamacpp")


@dataclass(frozen=True)
class Paths:
    out_dir: Path
    command: Path
    request: Path
    prompt: Path
    environment: Path
    server_log: Path
    stdout_log: Path
    telemetry: Path
    warmup: Path
    summary_json: Path
    summary_md: Path


def json_default(value: Any) -> str:
    if isinstance(value, Path):
        return str(value)
    return str(value)


def now_stamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def post_json(url: str, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    return json.loads(text)


def get_json(url: str, timeout: int = 5) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    return json.loads(text)


def run_text(cmd: list[str], timeout: int = 20) -> str:
    try:
        proc = subprocess.run(
            cmd,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
    except Exception as exc:  # pragma: no cover - diagnostic path
        return f"ERROR: {exc!r}"
    return proc.stdout.strip()


def nvidia_smi_sample() -> dict[str, Any]:
    query = (
        "timestamp,pstate,temperature.gpu,power.draw,power.limit,clocks.sm,"
        "clocks.mem,clocks.gr,utilization.gpu,utilization.memory,memory.used,"
        "clocks_throttle_reasons.active,clocks_throttle_reasons.sw_power_cap,"
        "clocks_throttle_reasons.hw_slowdown"
    )
    text = run_text(
        [
            "nvidia-smi",
            f"--query-gpu={query}",
            "--format=csv,noheader,nounits",
        ],
        timeout=5,
    )
    fields = [
        "timestamp",
        "pstate",
        "temperature_gpu_c",
        "power_draw_w",
        "power_limit_w",
        "clocks_sm_mhz",
        "clocks_mem_mhz",
        "clocks_gr_mhz",
        "utilization_gpu_pct",
        "utilization_memory_pct",
        "memory_used_mib",
        "throttle_active",
        "throttle_sw_power_cap",
        "throttle_hw_slowdown",
    ]
    values = [part.strip() for part in text.split(",", maxsplit=len(fields) - 1)]
    sample: dict[str, Any] = {
        "_sample_wall_time": time.time(),
        "raw": text,
    }
    for key, value in zip(fields, values):
        sample[key] = value
    for key in [
        "temperature_gpu_c",
        "power_draw_w",
        "power_limit_w",
        "clocks_sm_mhz",
        "clocks_mem_mhz",
        "clocks_gr_mhz",
        "utilization_gpu_pct",
        "utilization_memory_pct",
        "memory_used_mib",
    ]:
        try:
            sample[key] = float(str(sample[key]).strip())
        except (KeyError, ValueError):
            pass
    return sample


def wait_gpu_temperature(max_temp_c: float, timeout_s: int, poll_s: float = 5.0) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    last = nvidia_smi_sample()
    while time.time() < deadline:
        temp = last.get("temperature_gpu_c")
        if isinstance(temp, (int, float)) and float(temp) <= max_temp_c:
            return last
        time.sleep(poll_s)
        last = nvidia_smi_sample()
    return last


def start_telemetry(path: Path, interval_s: float) -> tuple[threading.Event, threading.Thread | None]:
    if interval_s <= 0:
        return threading.Event(), None
    stop_event = threading.Event()

    def worker() -> None:
        with path.open("a", encoding="utf-8") as handle:
            while not stop_event.is_set():
                sample = nvidia_smi_sample()
                handle.write(json.dumps(sample, ensure_ascii=False, default=json_default) + "\n")
                handle.flush()
                stop_event.wait(interval_s)

    thread = threading.Thread(target=worker, name="gpu-telemetry", daemon=True)
    thread.start()
    return stop_event, thread


def is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def ensure_port_free(host: str, port: int) -> None:
    if is_port_open(host, port):
        raise RuntimeError(f"{host}:{port} is already listening")


def wait_ready(host: str, port: int, timeout_s: int, proc: subprocess.Popen[Any] | None = None) -> None:
    deadline = time.time() + timeout_s
    last: Exception | None = None
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server exited before becoming ready with code {proc.returncode}")
        try:
            data = get_json(f"http://{host}:{port}/health", timeout=3)
            status = str(data.get("status", "")).lower()
            if status in {"ok", "idle", "ready"} or data:
                return
        except Exception as exc:
            last = exc
        time.sleep(1.0)
    raise RuntimeError(f"server on {host}:{port} did not become ready: {last!r}")


def stop_process(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=10)
    handle = getattr(proc, "_stdout_handle", None)
    if handle is not None:
        handle.close()


def add_repack_args(cmd: list[str], repack: str) -> None:
    if repack == "on":
        cmd.append("--repack")
    elif repack == "off":
        cmd.append("--no-repack")


def parse_env_overrides(items: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--env expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        if not key:
            raise ValueError(f"empty env key in {item!r}")
        result[key] = value
    return result


def build_server_command(args: argparse.Namespace, paths: Paths) -> list[str]:
    cmd = [
        str(args.server),
        "-m",
        str(args.model),
        "-dev",
        args.device,
        "-ngl",
        str(args.gpu_layers),
        "-sm",
        args.split_mode,
        "-fa",
        args.flash_attn,
        "-c",
        str(args.ctx),
        "-b",
        str(args.batch),
        "-ub",
        str(args.ubatch),
        "-ctk",
        args.cache_type_k,
        "-ctv",
        args.cache_type_v,
        "--cache-ram",
        str(args.cache_ram),
        "-fit",
        args.fit,
        "-np",
        str(args.parallel),
        "-ctxcp",
        str(args.ctx_checkpoints),
        "-cpent",
        str(args.checkpoint_every),
        "-t",
        str(args.threads),
        "-tb",
        str(args.threads_batch),
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--no-warmup",
        "--seed",
        str(args.seed),
        "--log-file",
        str(paths.server_log),
    ]
    if args.server_no_cache_prompt:
        cmd.append("--no-cache-prompt")
    add_repack_args(cmd, args.repack)
    cmd.extend(args.server_arg)
    return cmd


def make_paths(args: argparse.Namespace) -> Paths:
    out_dir = args.out_dir
    if out_dir is None:
        name = args.name or "qwen35_9b"
        out_dir = DEFAULT_OUT_ROOT / f"{now_stamp()}_{name}_pp{args.prompt_tokens}_tg{args.n_predict}_b{args.batch}_ub{args.ubatch}"
    out_dir = Path(out_dir)
    return Paths(
        out_dir=out_dir,
        command=out_dir / "command.txt",
        request=out_dir / "request.json",
        prompt=out_dir / "prompt.txt",
        environment=out_dir / "environment.json",
        server_log=out_dir / "server.log",
        stdout_log=out_dir / "server.stdout.log",
        telemetry=out_dir / "gpu_telemetry.jsonl",
        warmup=out_dir / "warmup.raw.json",
        summary_json=out_dir / "summary.json",
        summary_md=out_dir / "summary.md",
    )


def capture_environment(args: argparse.Namespace, cmd: list[str]) -> dict[str, Any]:
    cache = args.server.parent.parent / "CMakeCache.txt"
    cache_keys: dict[str, str] = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
            for key in [
                "CMAKE_BUILD_TYPE",
                "CMAKE_CUDA_ARCHITECTURES",
                "GGML_CUDA",
                "GGML_CUDA_FA",
                "GGML_CUDA_FORCE_MMQ",
                "GGML_CUDA_FORCE_CUBLAS",
                "GGML_CUDA_GRAPHS",
            ]:
                if line.startswith(key + ":"):
                    cache_keys[key] = line
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "server": str(args.server),
        "model": str(args.model),
        "server_exists": args.server.exists(),
        "model_exists": args.model.exists(),
        "command": cmd,
        "env_overrides": parse_env_overrides(args.env),
        "uname": run_text(["uname", "-a"]),
        "nvidia_smi": run_text(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,pstate,temperature.gpu,power.limit,clocks.sm,clocks.mem,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ]
        ),
        "server_version": run_text([str(args.server), "--version"], timeout=30) if args.server.exists() else "",
        "cmake_cache": cache_keys,
    }


def tokenize(host: str, port: int, text: str, timeout: int) -> int:
    payloads = [
        {"content": text, "add_special": True},
        {"content": text},
        {"prompt": text},
    ]
    last: Exception | None = None
    for payload in payloads:
        try:
            data = post_json(f"http://{host}:{port}/tokenize", payload, timeout=timeout)
        except Exception as exc:
            last = exc
            continue
        tokens = data.get("tokens") or data.get("ids") or data.get("input_ids")
        if isinstance(tokens, list):
            return len(tokens)
    raise RuntimeError(f"tokenize failed: {last!r}")


def build_prompt(host: str, port: int, target_tokens: int, timeout: int) -> tuple[str, int]:
    prefix = (
        "You are a strict systems performance analyst. Summarize the following "
        "benchmark notes in one continuous paragraph.\n\n"
    )
    chunk = (
        "Benchmark note: compare GGUF inference on one backend. Record hardware, "
        "context length, prompt processing, token generation, batch size, ubatch "
        "size, quantized matrix multiplication, KV cache type, CUDA graph behavior, "
        "throughput, latency, prefill, decode, and error logs. "
        "This paragraph is repeated to build a stable pp target. "
    )
    suffix = "\nWrite a stable summary with at least one hundred words."

    lo = 1
    hi = 64
    while tokenize(host, port, prefix + chunk * hi + suffix, timeout) < target_tokens:
        hi *= 2
        if hi > 16384:
            raise RuntimeError("failed to build prompt: token count did not grow enough")

    best = prefix + chunk + suffix
    best_n = tokenize(host, port, best, timeout)
    while lo <= hi:
        mid = (lo + hi) // 2
        text = prefix + chunk * mid + suffix
        n_tokens = tokenize(host, port, text, timeout)
        if n_tokens <= target_tokens:
            best = text
            best_n = n_tokens
            lo = mid + 1
        else:
            hi = mid - 1

    filler = " throughput"
    while best_n < target_tokens:
        candidate = best + filler
        n_tokens = tokenize(host, port, candidate, timeout)
        if n_tokens > target_tokens:
            break
        best = candidate
        best_n = n_tokens
    return best, best_n


def request_payload(args: argparse.Namespace, prompt: str) -> dict[str, Any]:
    return {
        "prompt": prompt,
        "n_predict": args.n_predict,
        "temperature": 0,
        "top_k": 1,
        "top_p": 1,
        "seed": args.seed,
        "cache_prompt": False,
        "ignore_eos": True,
        "stream": False,
    }


def run_completion(args: argparse.Namespace, payload: dict[str, Any], run_name: str, out_path: Path) -> dict[str, Any]:
    started = time.perf_counter()
    data = post_json(
        f"http://{args.host}:{args.port}/completion",
        payload,
        timeout=args.request_timeout,
    )
    data["_wall_s"] = time.perf_counter() - started
    data["_run_name"] = run_name
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data


def number_at(item: dict[str, Any], path: tuple[str, ...]) -> float | None:
    cur: Any = item
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    if isinstance(cur, (int, float)):
        return float(cur)
    return None


def stats(values: list[float], higher_is_better: bool = True) -> dict[str, float | None]:
    if not values:
        return {"median": None, "mean": None, "best": None, "worst": None}
    best = max(values) if higher_is_better else min(values)
    worst = min(values) if higher_is_better else max(values)
    return {
        "median": median(values),
        "mean": mean(values),
        "best": best,
        "worst": worst,
    }


def summarize_runs(items: list[dict[str, Any]]) -> dict[str, Any]:
    fields = {
        "prompt_tps": ("timings", "prompt_per_second"),
        "decode_tps": ("timings", "predicted_per_second"),
        "prompt_ms": ("timings", "prompt_ms"),
        "decode_ms": ("timings", "predicted_ms"),
        "wall_s": ("_wall_s",),
        "tokens_evaluated": ("tokens_evaluated",),
        "tokens_predicted": ("tokens_predicted",),
        "draft_n": ("timings", "draft_n"),
        "draft_accepted": ("timings", "draft_n_accepted"),
    }
    out: dict[str, Any] = {"n": len(items)}
    for name, path in fields.items():
        vals = [v for item in items if (v := number_at(item, path)) is not None]
        higher_is_better = name.endswith("_tps") or name.startswith("tokens_") or name.startswith("draft_")
        out[name] = stats(vals, higher_is_better=higher_is_better)
    out["tokens_evaluated_set"] = sorted({item.get("tokens_evaluated") for item in items})
    out["tokens_predicted_set"] = sorted({item.get("tokens_predicted") for item in items})
    return out


def scan_logs(paths: Paths) -> dict[str, Any]:
    counts = {pattern: 0 for pattern in ERROR_PATTERNS}
    files = [paths.server_log, paths.stdout_log]
    for path in files:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        lower = text.lower()
        for pattern in ERROR_PATTERNS:
            needle = pattern.lower()
            counts[pattern] += lower.count(needle)
    return {
        "patterns": counts,
        "has_error_pattern": any(value > 0 for value in counts.values()),
    }


def summarize_telemetry(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"n": 0}
    samples: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            samples.append(item)
    out: dict[str, Any] = {"n": len(samples)}
    for key in [
        "temperature_gpu_c",
        "power_draw_w",
        "clocks_sm_mhz",
        "clocks_mem_mhz",
        "clocks_gr_mhz",
        "utilization_gpu_pct",
        "utilization_memory_pct",
        "memory_used_mib",
    ]:
        vals = [float(item[key]) for item in samples if isinstance(item.get(key), (int, float))]
        out[key] = stats(vals, higher_is_better=True) if vals else stats([])
    out["throttle_active_samples"] = sum(
        1 for item in samples if str(item.get("throttle_active", "")).strip() not in {"0x0000000000000000", "", "Not Active"}
    )
    out["throttle_sw_power_cap_samples"] = sum(
        1 for item in samples if str(item.get("throttle_sw_power_cap", "")).strip().lower() == "active"
    )
    out["throttle_hw_slowdown_samples"] = sum(
        1 for item in samples if str(item.get("throttle_hw_slowdown", "")).strip().lower() == "active"
    )
    out["first"] = samples[0] if samples else None
    out["last"] = samples[-1] if samples else None
    return out


def write_summary_md(paths: Paths, summary: dict[str, Any]) -> None:
    s = summary["summary"]
    lines = [
        f"# llama.cpp server benchmark - {summary['case_name']}",
        "",
        f"- model: `{summary['model']}`",
        f"- server: `{summary['server']}`",
        f"- prompt target/actual: `{summary['prompt_target_tokens']}` / `{summary['prompt_actual_tokens']}`",
        f"- generated tokens: `{summary['n_predict']}`",
        f"- args: `b={summary['batch']}`, `ub={summary['ubatch']}`, `fa={summary['flash_attn']}`, "
        f"`repack={summary['repack']}`, `ctk={summary['cache_type_k']}`, `ctv={summary['cache_type_v']}`",
        "",
        "| metric | median | mean | best | worst |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for key in ["prompt_tps", "decode_tps", "wall_s", "prompt_ms", "decode_ms"]:
        row = s[key]
        lines.append(
            f"| {key} | {row['median']} | {row['mean']} | {row['best']} | {row['worst']} |"
        )
    lines.extend(
        [
            "",
            f"- tokens_evaluated_set: `{s['tokens_evaluated_set']}`",
            f"- tokens_predicted_set: `{s['tokens_predicted_set']}`",
            f"- log_error_patterns: `{summary['log_scan']['patterns']}`",
        ]
    )
    telemetry = summary.get("telemetry") or {}
    if telemetry.get("n"):
        sm = telemetry.get("clocks_sm_mhz", {})
        power = telemetry.get("power_draw_w", {})
        temp = telemetry.get("temperature_gpu_c", {})
        lines.extend(
            [
                "",
                f"- telemetry samples: `{telemetry.get('n')}`",
                f"- SM clock MHz median/mean/best/worst: `{sm.get('median')}` / `{sm.get('mean')}` / "
                f"`{sm.get('best')}` / `{sm.get('worst')}`",
                f"- power W median/mean/best/worst: `{power.get('median')}` / `{power.get('mean')}` / "
                f"`{power.get('best')}` / `{power.get('worst')}`",
                f"- temp C median/best: `{temp.get('median')}` / `{temp.get('best')}`",
                f"- throttle active/sw_power_cap/hw_slowdown samples: "
                f"`{telemetry.get('throttle_active_samples')}` / "
                f"`{telemetry.get('throttle_sw_power_cap_samples')}` / "
                f"`{telemetry.get('throttle_hw_slowdown_samples')}`",
            ]
        )
    snapshots = summary.get("gpu_snapshots") or {}
    before = snapshots.get("before_measured_runs") or {}
    after = snapshots.get("after_measured_runs") or {}
    if before or after:
        lines.extend(
            [
                "",
                f"- GPU before measured runs: temp `{before.get('temperature_gpu_c')}`, "
                f"SM clock `{before.get('clocks_sm_mhz')}`, power `{before.get('power_draw_w')}`, "
                f"throttle `{before.get('throttle_active')}`",
                f"- GPU after measured runs: temp `{after.get('temperature_gpu_c')}`, "
                f"SM clock `{after.get('clocks_sm_mhz')}`, power `{after.get('power_draw_w')}`, "
                f"throttle `{after.get('throttle_active')}`",
            ]
        )
    paths.summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_harness(args: argparse.Namespace) -> int:
    if not args.server.exists():
        raise FileNotFoundError(args.server)
    if not args.model.exists():
        raise FileNotFoundError(args.model)

    paths = make_paths(args)
    paths.out_dir.mkdir(parents=True, exist_ok=True)
    ensure_port_free(args.host, args.port)

    cmd = build_server_command(args, paths)
    env = os.environ.copy()
    env.update(parse_env_overrides(args.env))
    gpu_snapshot_after_temp_wait = None
    if args.wait_gpu_temp_max > 0:
        gpu_snapshot_after_temp_wait = wait_gpu_temperature(
            args.wait_gpu_temp_max,
            args.wait_gpu_temp_timeout,
        )
    gpu_snapshot_before_server = nvidia_smi_sample()

    paths.command.write_text(" ".join(cmd) + "\n", encoding="utf-8")
    paths.environment.write_text(
        json.dumps(capture_environment(args, cmd), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    if args.dry_run:
        print(json.dumps({"out_dir": str(paths.out_dir), "command": cmd}, indent=2))
        return 0

    stdout = paths.stdout_log.open("wb")
    proc: subprocess.Popen[Any] | None = None
    telemetry_stop: threading.Event | None = None
    telemetry_thread: threading.Thread | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(paths.out_dir),
            env=env,
            stdout=stdout,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        proc._stdout_handle = stdout  # type: ignore[attr-defined]
        telemetry_stop, telemetry_thread = start_telemetry(paths.telemetry, args.telemetry_interval)
        wait_ready(args.host, args.port, args.startup_timeout, proc)
        if proc.poll() is not None:
            raise RuntimeError(f"server exited during startup with code {proc.returncode}")

        if args.prompt_file and args.prompt_json:
            raise ValueError("--prompt-file and --prompt-json are mutually exclusive")

        prompt_target_tokens = args.prompt_tokens
        if args.prompt_file:
            prompt = args.prompt_file.read_text(encoding="utf-8")
            prompt_actual_tokens = tokenize(args.host, args.port, prompt, args.request_timeout)
            prompt_target_tokens = prompt_actual_tokens
        elif args.prompt_json:
            prompt_data = json.loads(args.prompt_json.read_text(encoding="utf-8"))
            prompt = prompt_data.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"{args.prompt_json} does not contain a non-empty prompt field")
            prompt_actual_tokens = tokenize(args.host, args.port, prompt, args.request_timeout)
            prompt_target_tokens = prompt_actual_tokens
        else:
            prompt, prompt_actual_tokens = build_prompt(
                args.host,
                args.port,
                args.prompt_tokens,
                args.request_timeout,
            )
        paths.prompt.write_text(prompt, encoding="utf-8")

        payload = request_payload(args, prompt)
        paths.request.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        for i in range(args.warmup):
            warmup_payload = dict(payload)
            warmup_payload["seed"] = args.seed - 1000 - i
            run_completion(args, warmup_payload, f"warmup{i + 1}", paths.out_dir / f"warmup{i + 1}.raw.json")
        if args.warmup:
            first_warmup = paths.out_dir / "warmup1.raw.json"
            if first_warmup.exists() and not paths.warmup.exists():
                paths.warmup.write_text(first_warmup.read_text(encoding="utf-8"), encoding="utf-8")

        gpu_snapshot_before_measured = nvidia_smi_sample()
        runs = []
        for idx in range(args.repeat):
            run_payload = dict(payload)
            run_payload["seed"] = args.seed + idx
            run = run_completion(
                args,
                run_payload,
                f"run{idx + 1}",
                paths.out_dir / f"run{idx + 1}.raw.json",
            )
            runs.append(run)
        gpu_snapshot_after_measured = nvidia_smi_sample()

        summary = {
            "case_name": args.name or paths.out_dir.name,
            "status": "ok",
            "out_dir": str(paths.out_dir),
            "server": str(args.server),
            "model": str(args.model),
            "prompt_target_tokens": prompt_target_tokens,
            "prompt_actual_tokens": prompt_actual_tokens,
            "n_predict": args.n_predict,
            "batch": args.batch,
            "ubatch": args.ubatch,
            "flash_attn": args.flash_attn,
            "repack": args.repack,
            "cache_type_k": args.cache_type_k,
            "cache_type_v": args.cache_type_v,
            "summary": summarize_runs(runs),
            "runs": [
                {
                    "file": f"run{i + 1}.raw.json",
                    "tokens_evaluated": run.get("tokens_evaluated"),
                    "tokens_predicted": run.get("tokens_predicted"),
                    "prompt_ms": number_at(run, ("timings", "prompt_ms")),
                    "prompt_tps": number_at(run, ("timings", "prompt_per_second")),
                    "decode_ms": number_at(run, ("timings", "predicted_ms")),
                    "decode_tps": number_at(run, ("timings", "predicted_per_second")),
                    "wall_s": run.get("_wall_s"),
                    "stop_type": run.get("stop_type"),
                    "truncated": run.get("truncated"),
                }
                for i, run in enumerate(runs)
            ],
            "log_scan": scan_logs(paths),
            "telemetry": summarize_telemetry(paths.telemetry),
            "gpu_snapshots": {
                "after_temp_wait": gpu_snapshot_after_temp_wait,
                "before_server_start": gpu_snapshot_before_server,
                "before_measured_runs": gpu_snapshot_before_measured,
                "after_measured_runs": gpu_snapshot_after_measured,
            },
        }
        paths.summary_json.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=json_default) + "\n",
            encoding="utf-8",
        )
        write_summary_md(paths, summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=json_default))
        return 0
    finally:
        if telemetry_stop is not None:
            telemetry_stop.set()
        if telemetry_thread is not None:
            telemetry_thread.join(timeout=5)
        stop_process(proc)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True, help="Path to the llama-server executable")
    parser.add_argument("--model", type=Path, required=True, help="Path to the GGUF model")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--name", default="qwen35_9b_baseline")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=19480)
    parser.add_argument("--device", default="CUDA0")
    parser.add_argument("--gpu-layers", default="999")
    parser.add_argument("--split-mode", default="none")
    parser.add_argument("--ctx", type=int, default=32768)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--ubatch", type=int, default=1024)
    parser.add_argument("--flash-attn", choices=["on", "off", "auto"], default="on")
    parser.add_argument("--repack", choices=["default", "on", "off"], default="default")
    parser.add_argument("--cache-type-k", default="q4_0")
    parser.add_argument("--cache-type-v", default="q4_0")
    parser.add_argument("--cache-ram", default="0")
    parser.add_argument("--fit", choices=["on", "off"], default="off")
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--ctx-checkpoints", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=-1)
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--threads-batch", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--prompt-tokens", type=int, default=4096)
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--prompt-json", type=Path)
    parser.add_argument("--n-predict", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--startup-timeout", type=int, default=240)
    parser.add_argument("--request-timeout", type=int, default=900)
    parser.add_argument("--server-no-cache-prompt", action="store_true", default=True)
    parser.add_argument("--no-server-no-cache-prompt", dest="server_no_cache_prompt", action="store_false")
    parser.add_argument("--server-arg", action="append", default=[])
    parser.add_argument("--env", action="append", default=[])
    parser.add_argument("--telemetry-interval", type=float, default=0.0)
    parser.add_argument("--wait-gpu-temp-max", type=float, default=0.0)
    parser.add_argument("--wait-gpu-temp-timeout", type=int, default=600)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        return run_harness(args)
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
