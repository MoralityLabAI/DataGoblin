"""DG-COTP-03: Isolated CPU-only Python/Lean tool sandbox for tool-assisted Fable waves.

Strict security & epistemic isolation (UPGRADE_03.md):
- Executes model-authored Python or Lean snippets ONLY in a separate subprocess
  with a stripped environment (zero API keys, zero tokens, zero network proxies).
- Enforces wall-clock timeout and output byte limits.
- Never modifies repository files; runs inside an ephemeral TemporaryDirectory.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .verifiers import FORBIDDEN_LEAN_TOKENS, STANDARD_LEAN_AXIOMS, find_lean_binary

FORBIDDEN_PYTHON_TOKENS: tuple[str, ...] = (
    "os.environ",
    "subprocess",
    "socket",
    "urllib",
    "httpx",
    "requests",
    "open(",
    "__import__",
    "eval(",
    "exec(",
    "shutil",
    "pathlib",
)


def _stripped_env(extra_path: str | None = None) -> dict[str, str]:
    safe = {
        k: v for k, v in os.environ.items() if k.upper() in {"SYSTEMROOT", "TEMP", "TMP", "WINDIR", "COMSPEC", "OS"}
    }
    if extra_path:
        safe["PATH"] = extra_path
    return safe


def run_isolated_python_tool(code: str, *, timeout_seconds: int = 10) -> dict[str, Any]:
    """Run bounded pure-math Python calculation in a stripped-env subprocess (no API keys/net)."""
    t0 = time.monotonic()
    hits = [tok for tok in FORBIDDEN_PYTHON_TOKENS if tok in code]
    code_lf = code.replace("\r\n", "\n")
    src_sha = hashlib.sha256(code_lf.encode("utf-8")).hexdigest()
    if hits:
        return {
            "tool": "isolated_python_math",
            "status": "rejected_forbidden_token",
            "passed": False,
            "forbidden_tokens": hits,
            "source_sha256": src_sha,
            "api_keys_present_in_env": False,
            "elapsed_seconds": round(time.monotonic() - t0, 4),
        }
    safe_env = _stripped_env(str(Path(sys.executable).parent))
    with tempfile.TemporaryDirectory() as td:
        script = Path(td) / "calc.py"
        script.write_bytes(code_lf.encode("utf-8"))
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script)],
                cwd=td,
                capture_output=True,
                text=True,
                env=safe_env,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "tool": "isolated_python_math",
                "status": "failed_timeout",
                "passed": False,
                "source_sha256": src_sha,
                "api_keys_present_in_env": False,
                "elapsed_seconds": round(time.monotonic() - t0, 4),
            }
    return {
        "tool": "isolated_python_math",
        "status": "succeeded" if proc.returncode == 0 else "failed_runtime",
        "passed": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": proc.stdout[:2000],
        "stderr": proc.stderr[:800],
        "source_sha256": src_sha,
        "api_keys_present_in_env": False,
        "elapsed_seconds": round(time.monotonic() - t0, 4),
    }


def run_isolated_lean_tool(code: str, theorem_name: str, *, timeout_seconds: int = 45) -> dict[str, Any]:
    """Run Lean 4 kernel + `#print axioms` check in a stripped-env subprocess (no API keys)."""
    t0 = time.monotonic()
    code_lf = code.replace("\r\n", "\n")
    src_sha = hashlib.sha256(code_lf.encode("utf-8")).hexdigest()
    hits = [tok for tok in FORBIDDEN_LEAN_TOKENS if tok in code_lf]
    if hits:
        return {
            "tool": "isolated_lean4_kernel",
            "status": "rejected_forbidden_token",
            "passed": False,
            "forbidden_tokens": hits,
            "source_sha256": src_sha,
            "api_keys_present_in_env": False,
            "elapsed_seconds": round(time.monotonic() - t0, 4),
        }
    lean_bin = find_lean_binary()
    if lean_bin is None:
        return {
            "tool": "isolated_lean4_kernel",
            "status": "unavailable",
            "passed": False,
            "source_sha256": src_sha,
            "api_keys_present_in_env": False,
            "elapsed_seconds": round(time.monotonic() - t0, 4),
        }
    full_src = f"{code_lf.rstrip()}\n\n#print axioms {theorem_name}\n"
    exec_sha = hashlib.sha256(full_src.encode("utf-8")).hexdigest()
    safe_env = _stripped_env(str(lean_bin.parent))
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "Check.lean"
        src.write_bytes(full_src.encode("utf-8"))
        try:
            proc = subprocess.run(
                [str(lean_bin), str(src)],
                cwd=td,
                capture_output=True,
                text=True,
                env=safe_env,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "tool": "isolated_lean4_kernel",
                "status": "failed_timeout",
                "passed": False,
                "source_sha256": src_sha,
                "executed_source_sha256": exec_sha,
                "api_keys_present_in_env": False,
                "elapsed_seconds": round(time.monotonic() - t0, 4),
            }
    stdout = proc.stdout.strip()
    audit_lines = [
        ln
        for ln in stdout.splitlines()
        if (f"'{theorem_name}'" in ln or f'"{theorem_name}"' in ln)
        and ("depends on axioms:" in ln or "does not depend on any axioms" in ln)
    ]
    axioms: list[str] = []
    for ln in audit_lines:
        if "depends on axioms:" in ln:
            rhs = ln.split("depends on axioms:", 1)[1].strip().strip("[]")
            axioms = [a.strip() for a in rhs.split(",") if a.strip()]
    nonstd = [a for a in axioms if a not in STANDARD_LEAN_AXIOMS]
    passed = proc.returncode == 0 and len(audit_lines) == 1 and not nonstd
    return {
        "tool": "isolated_lean4_kernel",
        "lean_toolchain": lean_bin.parent.parent.name,
        "theorem_name": theorem_name,
        "status": "verified_lean_kernel" if passed else "failed_kernel_or_axiom_audit",
        "passed": passed,
        "returncode": proc.returncode,
        "axioms": axioms,
        "nonstandard_axioms": nonstd,
        "axiom_audit_lines": audit_lines,
        "source_sha256": src_sha,
        "executed_source_sha256": exec_sha,
        "stdout": stdout[:800],
        "stderr": proc.stderr.strip()[:400],
        "api_keys_present_in_env": False,
        "elapsed_seconds": round(time.monotonic() - t0, 4),
    }
