#!/usr/bin/env python3
"""Compare llama.cpp server harness summary.json files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def metric(summary: dict[str, Any], key: str) -> float | None:
    value = summary.get("summary", {}).get(key, {}).get("median")
    if isinstance(value, (int, float)):
        return float(value)
    return None


def delta_pct(value: float | None, base: float | None, higher_is_better: bool = True) -> float | None:
    if value is None or base in (None, 0):
        return None
    raw = (value - base) / base * 100.0
    return raw if higher_is_better else -raw


def load(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    data["_path"] = str(path)
    return data


def fmt(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.4g}"


def fmt_pct(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:+.2f}%"


def build_rows(items: list[dict[str, Any]], baseline: dict[str, Any]) -> list[dict[str, Any]]:
    base_prompt = metric(baseline, "prompt_tps")
    base_decode = metric(baseline, "decode_tps")
    base_wall = metric(baseline, "wall_s")
    rows = []
    for item in items:
        prompt = metric(item, "prompt_tps")
        decode = metric(item, "decode_tps")
        wall = metric(item, "wall_s")
        rows.append(
            {
                "name": item.get("case_name") or Path(item["_path"]).parent.name,
                "path": item["_path"],
                "prompt_tps": prompt,
                "decode_tps": decode,
                "wall_s": wall,
                "prompt_delta_pct": delta_pct(prompt, base_prompt, True),
                "decode_delta_pct": delta_pct(decode, base_decode, True),
                "wall_delta_pct": delta_pct(wall, base_wall, False),
                "errors": item.get("log_scan", {}).get("patterns", {}),
            }
        )
    return rows


def write_markdown(rows: list[dict[str, Any]], out: Path) -> None:
    lines = [
        "# llama.cpp Summary Comparison",
        "",
        "| case | prompt tok/s | decode tok/s | wall s | prefill delta | decode delta | wall delta |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {fmt(row['prompt_tps'])} | {fmt(row['decode_tps'])} | "
            f"{fmt(row['wall_s'])} | {fmt_pct(row['prompt_delta_pct'])} | "
            f"{fmt_pct(row['decode_delta_pct'])} | {fmt_pct(row['wall_delta_pct'])} |"
        )
    lines.append("")
    lines.append("Baseline is the first summary unless `--baseline` is provided.")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--out-md", type=Path)
    args = parser.parse_args()

    items = [load(path) for path in args.summaries]
    baseline = load(args.baseline) if args.baseline else items[0]
    rows = build_rows(items, baseline)
    result = {"baseline": baseline["_path"], "rows": rows}

    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out_json:
        args.out_json.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    if args.out_md:
        write_markdown(rows, args.out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
