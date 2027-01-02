"""D-ADAPTER-02 — Locality Capacity Gate & Explicit Anti-Interference / Retention Adapter Training.

Follows D-ADAPTER-01's empirical rejection of global 34-layer rank-16 intertwiners (`PR #395`,
`163c73d9`, `5.7%` full 2-pass JVP energy capture, `18.1%` combined-adapter pass rate vs `19.4%`
frozen base):
  1. Policy Update (`D-ADAPTER-02A`):
     - Retires global multi-pass `D` fitting (`global_intertwiner_policy = RETIRED`).
     - Retains `ordinary_adapter_sim` + `equal_rank_pca` as cheap screening (`0` JVPs / plain states).
     - Tests locality first via per-layer / per-visit (`2 visits x 12 adapter layers = 24 sites`)
       activation-shift, single-layer JVP (full & adapter-delta), and live single-layer causal
       logit-patching energy curves across ranks `r in {4, 8, 16, 32, 64}`.
     - Fits local transport maps `D^(p, L)` STRICTLY ONLY at `(visit, layer)` sites that pass the
       pre-registered capacity gate (`E_jvp >= 0.50` AND `E_causal_logit >= 0.50` at `r <= 32`).
  2. Anti-Interference Training (`D-ADAPTER-02B`):
     - Controlled head-to-head A/B on frozen `Nanbeige/Nanbeige4.3-3B@1839e48b` comparing 4 naive
       `NANCLOUD-02` C1 specialists against 4 explicitly trained anti-interference/retention
       specialists (off-domain base-logit KL anchoring + retention-anchor SFT + active frozen-sibling
       co-injection in both blend and cross-pass modes) across singles, blends, and cross-pass pairs
       on fresh held-out root families `F1..F4`, `eval_c1`, and `RETENTION_CANARY_40`.
"""

from __future__ import annotations

DADAPTER01_PR: int = 395
DADAPTER01_COMMIT: str = "163c73d9699fc6f1a2aa9278bc52cde265954944"

LOCALITY_RANKS: tuple[int, ...] = (4, 8, 16, 32, 64)
JVP_LOCALITY_RANKS: tuple[int, ...] = (4, 8, 16, 32)

# Pre-registered fail-closed capacity gate thresholds (must pass BEFORE any local transport fit!)
CAPACITY_GATE_MAX_RANK: int = 32
CAPACITY_GATE_JVP_FLOOR: float = 0.50
CAPACITY_GATE_CAUSAL_COS_FLOOR: float = 0.70
CAPACITY_GATE_CAUSAL_VAR_FLOOR: float = 0.50

# Core 4-role cohort for controlled anti-interference A/B (spans F1 tool+verify, F3 curate+verify, F2/F4)
AI_COHORT_ROLES: tuple[str, ...] = (
    "research",
    "tool_execution",
    "curation",
    "verification",
)
NAIVE_COHORT_ADAPTERS: tuple[str, ...] = tuple(f"rei_c1_{r}" for r in AI_COHORT_ROLES)
AI_COHORT_ADAPTERS: tuple[str, ...] = tuple(f"rei_ai_{r}" for r in AI_COHORT_ROLES)

# Reference sibling pool available for active co-injection during anti-interference training
SIBLING_FREEZE_POOL: tuple[str, ...] = (
    "rei_c1_research",
    "rei_c1_tool_execution",
    "rei_c1_retrieval",
    "rei_c1_curation",
    "rei_c1_navigation",
    "rei_c1_verification",
)
