"""Offline command-line smoke tests for the fixed GODEL-01 audit."""

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "research" / "godel01" / "audit.py"


def run(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    ).stdout


def test_emit_is_deterministic():
    output = run("emit")
    assert output == run("emit")
    rows = [json.loads(line) for line in output.splitlines()]
    assert len(rows) == 64
    assert len({row["task_sha256"] for row in rows}) == 64
    assert all("gold" not in row and "answer" not in row for row in rows)


def test_selftest():
    result = json.loads(run("selftest"))
    assert result["synthetic_selftest"] == "pass"
    assert result["report"]["arms"]["gold"]["trials"] == 192
    assert result["report"]["arms"]["gold"]["paired_accuracy_delta"] == 0.5
