"""DG-COTP-02 — Research Policy Foundry.

High-level scientific research gym integrating DataGoblin, EvalMath,
local verification (Lean 4, exact finite oracles, SymPy, NumPy, CPU PyTorch),
CoT-Proxy (arXiv:2611.33148) cross-format transfer variants, and
strictly budget-capped Claude Fable 5.2 API waves.
"""

from __future__ import annotations

from .models import (
    CAMPAIGN_ID,
    COT_PROXY_VARIANTS,
    COUNTERFACTUAL_PERTURBATIONS,
    CUSTODY_AUTHORIZED_TRAINING,
    CUSTODY_RESEARCH_ONLY,
    DIFFICULTY_LEVELS,
    EPISODE_REQUIRED_FILES,
    FACULTIES,
    PREPRINT_REQUIRED_SECTIONS,
    RUBRIC_WEIGHTS,
)

__all__ = [
    "CAMPAIGN_ID",
    "COT_PROXY_VARIANTS",
    "COUNTERFACTUAL_PERTURBATIONS",
    "CUSTODY_AUTHORIZED_TRAINING",
    "CUSTODY_RESEARCH_ONLY",
    "DIFFICULTY_LEVELS",
    "EPISODE_REQUIRED_FILES",
    "FACULTIES",
    "PREPRINT_REQUIRED_SECTIONS",
    "RUBRIC_WEIGHTS",
]
