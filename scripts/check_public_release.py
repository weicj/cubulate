#!/usr/bin/env python3
"""Fail if tracked files contain common local-only or secret-like material."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

PATTERNS = (
    re.compile(r"/(?:home|Users|root|mnt|media|srv|Volumes)/[^\s`\"']+"),
    re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+"),
    re.compile(r"(?:AKIA|ASIA)[0-9A-Z]{16}"),
    re.compile(r"(?:ghp_|github_pat_|sk-)[A-Za-z0-9_-]{20,}"),
    re.compile(r"-----BEGIN [A-Z ]+ PRIVATE KEY-----"),
)
FORBIDDEN_PREFIXES = ("build/", "build-", "artifacts/", ".local-audit/", ".omx/")


def tracked_files() -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        check=True,
        text=True,
        capture_output=True,
    )
    return [Path(line) for line in result.stdout.splitlines() if line]


def main() -> int:
    failures: list[str] = []
    for path in tracked_files():
        name = path.as_posix()
        if name.startswith(FORBIDDEN_PREFIXES):
            failures.append(f"forbidden generated or local path: {name}")
            continue
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for pattern in PATTERNS:
            match = pattern.search(text)
            if match:
                failures.append(f"{name}: matched {pattern.pattern!r}")
                break
    if failures:
        print("Public release check failed:", file=sys.stderr)
        print("\n".join(f"- {failure}" for failure in failures), file=sys.stderr)
        return 1
    print("Public release check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
