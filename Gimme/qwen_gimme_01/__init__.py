"""QWEN-GIMME-01: Nested-recurrence Qwen3.5 qualification package (Colab TPU v5e-1 & 4B scale-up).

Primary Colab TPU v5e-1 target (`0.8b_24l`, Qwen/Qwen3.5-0.8B, 24 physical blocks):
  - Q0 (stock):  P4 A4 B4 M4 C8             (24 visits; 18 linear +  6 full)
  - Q1 (flat):   P4 A4^4 B4^2 M4^2 C8       (44 visits; 33 linear + 11 full)
  - Q2 (nested): P4 ((A4)^2 B4 M4)^2 C8     (44 visits; 33 linear + 11 full)

Also supports `4b_32l` (Qwen/Qwen3.5-4B, 32 physical blocks: Q0=32v, Q1/Q2=68v).
"""
from __future__ import annotations

from .bpd_observer import ReadOnlyVisitBPDObserver
from .recurrent_qwen import (
    PINNED_QWEN35_08B_REPO,
    PINNED_QWEN35_08B_REVISION,
    PINNED_QWEN35_4B_REPO,
    PINNED_QWEN35_4B_REVISION,
    RecurrentQwen35ForCausalLM,
)
from .schedules import (
    CANONICAL_ARMS,
    CANONICAL_STAGE_BLOCKS,
    STAGE_BLOCKS_24L,
    STAGE_BLOCKS_32L,
    ExecutionSchedule,
    VisitSpec,
    build_schedule,
    verify_qwen35_hybrid_config,
)
from .tpu_backend import AcceleratorBackend, KahanBF16AdamW, resolve_backend
from .visit_cache import StaticVisitIndexedHybridCache, VisitIndexedHybridCache, validate_cache_for_schedule
from .xla_delta_rule import compute_static_chunked_causal_lm_loss, use_xla_delta_rule, xla_chunk_gated_delta_rule

__all__ = [
    "CANONICAL_ARMS",
    "CANONICAL_STAGE_BLOCKS",
    "PINNED_QWEN35_08B_REPO",
    "PINNED_QWEN35_08B_REVISION",
    "PINNED_QWEN35_4B_REPO",
    "PINNED_QWEN35_4B_REVISION",
    "STAGE_BLOCKS_24L",
    "STAGE_BLOCKS_32L",
    "AcceleratorBackend",
    "ExecutionSchedule",
    "KahanBF16AdamW",
    "ReadOnlyVisitBPDObserver",
    "RecurrentQwen35ForCausalLM",
    "StaticVisitIndexedHybridCache",
    "VisitIndexedHybridCache",
    "VisitSpec",
    "build_schedule",
    "compute_static_chunked_causal_lm_loss",
    "resolve_backend",
    "use_xla_delta_rule",
    "validate_cache_for_schedule",
    "verify_qwen35_hybrid_config",
    "xla_chunk_gated_delta_rule",
]
