"""GoblinBench v4 (GB-V4-01): Adaptive Computational Research Controller."""

from __future__ import annotations

SCHEMA = "datagoblin-goblinbench-v4.0"
DEFAULT_SEED = 20261212
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

HF_ARCHIVE_REPO = "AlephFunk/Inky-Checkpoint-Archive"
AUTHENTIC_STAR_REVISION = "45ac8bc65ec5a46e6e458f2c6618f509e6d28150"
AUTHENTIC_STAR_MANIFEST = "data_ogre/2026-12-10/goblinbench-v3-authentic-star.json"
AUTHENTIC_STAR_PREFIX = "training_exports/data_ogre/2026-12-10/goblinbench-v3-authentic-star"

BELLMAN_FAMILIES: tuple[str, ...] = (
    "correlated_evidence",
    "synergy_mining",
    "voi_acquisition",
)

RESEARCH_LOOP_REGIMES: tuple[str, ...] = (
    "source_selection_probe",
    "corrupted_certificate_trap",
    "unavailable_tool_fallback",
    "misleading_expensive_voi",
)

__all__ = [
    "AUTHENTIC_STAR_MANIFEST",
    "AUTHENTIC_STAR_PREFIX",
    "AUTHENTIC_STAR_REVISION",
    "BELLMAN_FAMILIES",
    "DEFAULT_SEED",
    "HF_ARCHIVE_REPO",
    "MODEL",
    "RESEARCH_LOOP_REGIMES",
    "SCHEMA",
]
