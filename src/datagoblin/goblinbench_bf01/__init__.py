"""GB-BF-01: GoblinBench Budget Frontier — context, recurrence, and output-budget research suite.

Investigates research capability as a function of context budget, recurrent computation,
and action-generation output budget while preserving all original GoblinBench evaluators
and receipts untouched.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

SCHEMA = "datagoblin-goblinbench-bf01-v1"
CORPUS_SCHEMA = "datagoblin-goblinbench-bf01-corpus-v1"
VERSION = "1.0.0"

_HASHED_FILES = (
    "__init__.py",
    "serialization.py",
    "budget.py",
    "evaluator.py",
    "corpus.py",
    "cli.py",
)


def implementation_digest() -> str:
    """Deterministic SHA-256 over the GB-BF-01 implementation source files."""
    base = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for name in _HASHED_FILES:
        p = base / name
        if p.is_file():
            h.update(name.encode("utf-8"))
            h.update(b"\0")
            h.update(p.read_bytes())
            h.update(b"\0")
    return h.hexdigest()
