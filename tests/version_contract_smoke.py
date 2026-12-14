#!/usr/bin/env python3
import re
import subprocess
import sys
from pathlib import Path


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def extract_version(text: str, pattern: str, source: str) -> str:
    match = re.search(pattern, text, re.MULTILINE | re.DOTALL)
    if match is None:
        raise RuntimeError(f"could not resolve version from {source}")
    return match.group(1)


def main() -> int:
    if len(sys.argv) != 4:
        print(
            "usage: version_contract_smoke.py <cubulate> <CMakeLists.txt> <version.hpp>",
            file=sys.stderr,
        )
        return 2

    binary = Path(sys.argv[1])
    cmake_path = Path(sys.argv[2])
    header_path = Path(sys.argv[3])
    cmake_version = extract_version(
        cmake_path.read_text(encoding="utf-8"),
        r"project\(Cubulate\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)",
        str(cmake_path),
    )
    header_version = extract_version(
        header_path.read_text(encoding="utf-8"),
        r'kVersion\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"',
        str(header_path),
    )
    expect(cmake_version == header_version, "CMake and runtime version differ")

    completed = subprocess.run(
        [str(binary), "--version"],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    expect(completed.returncode == 0, completed.stderr)
    expect(
        completed.stdout.strip() == f"Cubulate {header_version}",
        "CLI version does not match runtime version",
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"version contract smoke failed: {error}", file=sys.stderr)
        raise SystemExit(1)
