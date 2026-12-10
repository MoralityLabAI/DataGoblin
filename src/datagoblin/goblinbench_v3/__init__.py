"""GoblinBench v3 (GB-V3): refined compact-AI & Data Ogre research benchmark."""

from __future__ import annotations

SCHEMA = "datagoblin-goblinbench-v3.1"
BF02_SCHEMA = "dg.gb_bf02.v1"
FAMILIES = (
    "voi_acquisition",
    "synergy_mining",
    "correlated_evidence",
    "molt_memory",
    "mech_gate",
    "loop_budget",
)
SPLITS = ("train", "dev", "ood")
DEFAULT_SEED = 20261210
BF02_SEED = 20261209

__all__ = [
    "BF02_SCHEMA",
    "BF02_SEED",
    "DEFAULT_SEED",
    "FAMILIES",
    "SCHEMA",
    "SPLITS",
]
