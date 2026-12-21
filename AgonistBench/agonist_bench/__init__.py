"""AgonistBench for DataGoblin — Verifiers v2 reverse-distillation environment package.

Exports `AgonistBenchEnv` and `AgonistBenchTaskset` via `__all__` when Prime Intellect's
`verifiers.v1` runtime is installed (Linux/WSL2/Prime Hub). Core verifiers, catalyst
harvesting, CLI, and offline tests remain importable everywhere in pure Python.
"""

from __future__ import annotations

try:
    from agonist_bench.adapter import AgonistBenchEnv, AgonistBenchTaskset

    __all__ = ["AgonistBenchEnv", "AgonistBenchTaskset"]
except ImportError:  # pragma: no cover - pure-Python mode without verifiers installed
    __all__ = []
