"""QWEN-GIMME-01: Nested-recurrence 4B qualification package for Silico.

Preserves all 32 physical decoder blocks of Qwen/Qwen3.5-4B (text backbone)
without weight duplication or low-bit quantization, implementing:
  - Q0 (stock):  P4 A8 B8 M4 C8             (32 visits; 24 linear + 8 full)
  - Q1 (flat):   P4 A8^4 B8^2 M4^2 C8       (68 visits; 51 linear + 17 full)
  - Q2 (nested): P4 ((A8)^2 B8 M4)^2 C8     (68 visits; 51 linear + 17 full)
"""

from __future__ import annotations

from .bpd_observer import ReadOnlyVisitBPDObserver
from .recurrent_qwen import (
    PINNED_QWEN35_4B_REPO,
    PINNED_QWEN35_4B_REVISION,
    RecurrentQwen35ForCausalLM,
)
from .schedules import (
    CANONICAL_ARMS,
    CANONICAL_STAGE_BLOCKS,
    ExecutionSchedule,
    VisitSpec,
    build_schedule,
    verify_qwen35_hybrid_config,
)
from .visit_cache import VisitIndexedHybridCache, validate_cache_for_schedule

__all__ = [
    "CANONICAL_ARMS",
    "CANONICAL_STAGE_BLOCKS",
    "PINNED_QWEN35_4B_REPO",
    "PINNED_QWEN35_4B_REVISION",
    "ExecutionSchedule",
    "ReadOnlyVisitBPDObserver",
    "RecurrentQwen35ForCausalLM",
    "VisitIndexedHybridCache",
    "VisitSpec",
    "build_schedule",
    "validate_cache_for_schedule",
    "verify_qwen35_hybrid_config",
]
