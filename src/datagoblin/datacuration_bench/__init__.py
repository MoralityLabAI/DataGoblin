"""DataCuration-Bench v1: verifiable benchmark for the Goose GDK data-curation skill.

Evaluates models and LoRA adapters across all six custody, CompactRSI periodic-learning,
and cleanroom Lean 4 formal-proof audit families, plus a GoblinBench-style formal-algebra
retention guard. Every label is derived directly from ``datagoblin.hillclimb.curate`` and
``datagoblin.hillclimb.curation_audit``.
"""

from __future__ import annotations

from .grading import grade_prediction, paired_comparison, parse_json_verdict, summarize_rows
from .tasks import (
    ALL_REASON_CODES,
    DISPOSITIONS,
    FAMILIES,
    SCHEMA,
    BenchTask,
    build_benchmark_pack,
    build_retention_tasks,
    load_pack,
    render_prompt,
    save_pack,
)

__all__ = [
    "ALL_REASON_CODES",
    "DISPOSITIONS",
    "FAMILIES",
    "SCHEMA",
    "BenchTask",
    "build_benchmark_pack",
    "build_retention_tasks",
    "grade_prediction",
    "load_pack",
    "paired_comparison",
    "parse_json_verdict",
    "render_prompt",
    "save_pack",
    "summarize_rows",
]
