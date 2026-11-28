"""DG-ResearchTaste-100M CPU-only collection, custody, and staging pipeline."""
from __future__ import annotations

from .schema import (
    EXPECTED_TOKENIZER_SHA256,
    EXPECTED_TOKENIZER_VOCAB,
    FAMILY_CEILINGS,
    FAMILY_PARENT_LANES,
    MAX_PRESENTATIONS_PER_ROOT,
    SPLIT_SEED,
    NormalizedResearchEpisode,
    make_label,
)

__all__ = [
    "EXPECTED_TOKENIZER_SHA256",
    "EXPECTED_TOKENIZER_VOCAB",
    "FAMILY_CEILINGS",
    "FAMILY_PARENT_LANES",
    "MAX_PRESENTATIONS_PER_ROOT",
    "SPLIT_SEED",
    "NormalizedResearchEpisode",
    "make_label",
]
