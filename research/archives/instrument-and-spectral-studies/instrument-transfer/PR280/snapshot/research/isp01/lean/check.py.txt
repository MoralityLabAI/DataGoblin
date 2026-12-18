#!/usr/bin/env python3
"""Replay finite ISP-01 certificates and reject unapproved kernel axioms."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
PINNED_VERSION = "4.34.1"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lean",
        default=os.environ.get("ISP01_LEAN") or shutil.which("lean"),
        help="Lean executable; defaults to ISP01_LEAN or lean on PATH",
    )
    args = parser.parse_args()
    if not args.lean:
        parser.error("Lean is unavailable; install the pinned toolchain or pass --lean")
    source = Path(__file__).resolve().parent / "FiniteReach.lean"
    expected = {
        f"ISP01.{name}" for name in re.findall(r"^theorem ([A-Za-z0-9_]+)", source.read_text(encoding="utf-8"), re.M)
    }
    if not expected:
        raise RuntimeError("The certificate source has no theorem declarations")
    version = subprocess.run(
        [args.lean, "--version"],
        cwd=source.parent,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    ).stdout.strip()
    if not version.startswith(f"Lean (version {PINNED_VERSION},"):
        raise RuntimeError(f"Expected Lean {PINNED_VERSION}; received {version}")
    checked = subprocess.run(
        [args.lean, source.name],
        cwd=source.parent,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if checked.returncode:
        raise RuntimeError(checked.stdout + checked.stderr)
    if "warning:" in checked.stdout or "warning:" in checked.stderr:
        raise RuntimeError(checked.stdout + checked.stderr)
    pattern = (
        r"^'(ISP01\.[A-Za-z0-9_]+)' "
        r"(?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)$"
    )
    observed = {}
    for name, raw_axioms in re.findall(pattern, checked.stdout, re.M):
        if name in observed:
            raise RuntimeError(f"Duplicate axiom report for {name}")
        axioms = {item.strip() for item in raw_axioms.split(",") if item.strip()}
        if axioms - ALLOWED_AXIOMS:
            raise RuntimeError(f"Unapproved axioms for {name}: {sorted(axioms)}")
        observed[name] = sorted(axioms)
    if set(observed) != expected:
        raise RuntimeError(f"Axiom audit coverage mismatch: expected {sorted(expected)}, observed {sorted(observed)}")
    print(
        json.dumps(
            {
                "status": "passed",
                "scope": "finite rational weighted shifts",
                "toolchain": version,
                "theorems_checked": len(observed),
                "axioms": observed,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"ISP-01 Lean check failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
