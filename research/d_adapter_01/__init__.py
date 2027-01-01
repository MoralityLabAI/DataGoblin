"""D-ADAPTER-01 — Predict Adapter Combinations from Intertwiners on Frozen NanCloud Adapters.

Structural motivation (NOT a theorem about neural models):
  Astra's pinned KdV/KP holonomy bundle
  (`MoralityLabAI/RSITopology@b2bc6bfff489c2cb32d8029b6f3cef705a17e407`,
   `research/kdv-holonomy-01`: `fixed/WITNESS.md`, `fixed/GAP.md`, `FixedKP.lean`, `Transport.lean`)
  studies repeatable linear coordinate translations, minimum-gain noncollapse (`Gain`/`noKernel`),
  and preserved projected flux across chained operators.

Here we test empirically — with pre-registered predictions frozen BEFORE running the adapter arena —
whether compact conditioned intertwiner maps `D` minimizing `||D J_1 - J_2 D||` between JVP local
Jacobians on matched traces beat equal-rank CCA, equal-rank PCA, ordinary LoRA weight similarity,
and shuffled controls at predicting single and fresh composed adapter effects on held-out root families.
"""

from __future__ import annotations

from itertools import combinations

KDV_REF_REPO: str = "MoralityLabAI/RSITopology"
KDV_REF_COMMIT: str = "b2bc6bfff489c2cb32d8029b6f3cef705a17e407"
KDV_REF_PATH: str = "research/kdv-holonomy-01"
KDV_REF_BLOBS: dict[str, str] = {
    "fixed/WITNESS.md": "c591b4d9dcef",
    "fixed/GAP.md": "1dd2f3b3d494",
    "FixedKP.lean": "8986f98e3c55",
    "FixedGap.lean": "04e8b071f4f4",
    "Transport.lean": "81035ecab942",
    "THEORY.md": "350f837ec6e3",
}

NANCLOUD02_REPO: str = "MoralityLabAI/DataGoblin"
NANCLOUD02_PR: int = 392
NANCLOUD02_COMMIT: str = "ba6e15e0d1ad9224838c7a299e66a9aae93f859e"
NANCLOUD02_HF_REPO: str = "AlephFunk/nancloud-02-nb43-adapters"
NANCLOUD02_HF_COMMIT: str = "cec94a67d5cab8c3df6dd584126577c3cf0b6866"

# All 9 specialist adapters from NANCLOUD-02 (6 C1 role specialists + 3 C2 compositional specialists; 0 cherry-picking)
C1_SPECIALISTS: tuple[str, ...] = (
    "rei_c1_research",
    "rei_c1_tool_execution",
    "rei_c1_retrieval",
    "rei_c1_curation",
    "rei_c1_navigation",
    "rei_c1_verification",
)
C2_SPECIALISTS: tuple[str, ...] = (
    "rei_c2_retrieve_then_verify",
    "rei_c2_navigate_then_curate",
    "rei_c2_research_then_tool",
)
FROZEN_ARENA_ADAPTERS: tuple[str, ...] = C1_SPECIALISTS + C2_SPECIALISTS

# 4 fresh held-out 2-role root families NEVER paired in NANCLOUD-02 C1/C2/C3
HELDOUT_FAMILIES: tuple[str, ...] = (
    "heldout_tool_verify",
    "heldout_research_retrieve",
    "heldout_curate_verify",
    "heldout_nav_tool",
)

# Intertwiner & equal-rank baseline default hyperparameters (pre-registered)
DEFAULT_SUBSPACE_RANK: int = 16
DEFAULT_SIGMA_MIN_FLOOR: float = 0.5
DEFAULT_SIGMA_MAX_CEIL: float = 2.0
DEFAULT_MAX_COND: float = 4.0

METHODS_ALL: tuple[str, ...] = (
    "intertwiner_d",
    "intertwiner_d_orth",
    "equal_rank_cca",
    "equal_rank_pca",
    "ordinary_adapter_sim",
    "shuffled_trace_d",
    "shuffled_dir_d",
)
NONTRIVIAL_BASELINES: tuple[str, ...] = (
    "equal_rank_cca",
    "equal_rank_pca",
    "ordinary_adapter_sim",
)
SHUFFLED_CONTROLS: tuple[str, ...] = (
    "shuffled_trace_d",
    "shuffled_dir_d",
)


def combo_id(mode: str, a: str, b: str) -> str:
    """Canonical deterministic identifier for an adapter combination."""
    if mode == "blend":
        x, y = sorted((a, b))
        return f"blend::{x}+{y}"
    if mode == "cross_pass":
        return f"cross_pass::{a}->{b}"
    raise ValueError(f"Unsupported combination mode: {mode!r}")


def build_combination_roster(
    c1_adapters: tuple[str, ...] = C1_SPECIALISTS,
    c2_adapters: tuple[str, ...] = C2_SPECIALISTS,
) -> dict[str, list[dict[str, str]]]:
    """Deterministic split between calibration pairs (C1 dev only) and fresh held-out combinations.

    Guarantees:
      - `calib_pairs`: 12 C1 pairs (6 symmetric blends + 6 ordered cross-pass pairs) evaluated ONLY
        on C1 calibration roots to fit Track-2 equal-capacity heads.
      - `fresh_combinations`: 45 combinations NEVER appearing in `calib_pairs` (9 fresh C1 blends,
        18 fresh C1xC2 blends, 12 fresh C1->C1 cross-pass pairs, 6 fresh C1->C2 cross-pass pairs).
      - `all_arena_combinations`: `calib_blends_on_heldout` (6) + `fresh_combinations` (45) = 51 total.
    """
    n1 = len(c1_adapters)
    assert n1 == 6, "Expected 6 C1 specialists for deterministic ring split"

    # Ring of 6 C1 blends: (0,1), (1,2), (2,3), (3,4), (4,5), (0,5)
    calib_blend_pairs = [tuple(sorted((c1_adapters[i], c1_adapters[(i + 1) % n1]))) for i in range(n1)]
    calib_blend_set = set(calib_blend_pairs)

    # Ring of 6 C1->C1 ordered cross-pass pairs at stride 2: (i -> (i+2)%6)
    calib_cp_pairs = [(c1_adapters[i], c1_adapters[(i + 2) % n1]) for i in range(n1)]
    calib_cp_set = set(calib_cp_pairs)

    calib_pairs: list[dict[str, str]] = []
    for a, b in calib_blend_pairs:
        calib_pairs.append({"combo_id": combo_id("blend", a, b), "mode": "blend", "a": a, "b": b, "tier": "calib_c1"})
    for a, b in calib_cp_pairs:
        calib_pairs.append(
            {"combo_id": combo_id("cross_pass", a, b), "mode": "cross_pass", "a": a, "b": b, "tier": "calib_c1"}
        )

    # 1. All 15 C1 blends (6 overlap with calib pair IDs on fresh root families + 9 strictly fresh C1 blends)
    arena_c1_blends: list[dict[str, str]] = []
    for a, b in combinations(c1_adapters, 2):
        key = tuple(sorted((a, b)))
        is_fresh = key not in calib_blend_set
        arena_c1_blends.append(
            {
                "combo_id": combo_id("blend", a, b),
                "mode": "blend",
                "a": a,
                "b": b,
                "tier": "fresh_c1_blend" if is_fresh else "calib_pair_on_fresh_families",
                "is_fresh_pair": "true" if is_fresh else "false",
            }
        )

    # 2. All 18 fresh C1 x C2 symmetric blends (100% fresh combinations!)
    fresh_c1_c2_blends: list[dict[str, str]] = []
    for a in c1_adapters:
        for b in c2_adapters:
            fresh_c1_c2_blends.append(
                {
                    "combo_id": combo_id("blend", a, b),
                    "mode": "blend",
                    "a": a,
                    "b": b,
                    "tier": "fresh_c1_c2_blend",
                    "is_fresh_pair": "true",
                }
            )

    # 3. 12 fresh C1 -> C1 ordered cross-pass compositions (stride 1 & stride 3 -> completely disjoint from stride 2!)
    fresh_c1_cp: list[dict[str, str]] = []
    for stride in (1, 3):
        for i in range(n1):
            a = c1_adapters[i]
            b = c1_adapters[(i + stride) % n1]
            assert (a, b) not in calib_cp_set
            fresh_c1_cp.append(
                {
                    "combo_id": combo_id("cross_pass", a, b),
                    "mode": "cross_pass",
                    "a": a,
                    "b": b,
                    "tier": "fresh_c1_cross_pass",
                    "is_fresh_pair": "true",
                }
            )

    # 4. 6 fresh C1 -> C2 ordered cross-pass compositions (every C1 paired with a distinct C2 on Pass 1)
    fresh_c1_c2_cp: list[dict[str, str]] = []
    for i, a in enumerate(c1_adapters):
        b = c2_adapters[i % len(c2_adapters)]
        fresh_c1_c2_cp.append(
            {
                "combo_id": combo_id("cross_pass", a, b),
                "mode": "cross_pass",
                "a": a,
                "b": b,
                "tier": "fresh_c1_c2_cross_pass",
                "is_fresh_pair": "true",
            }
        )

    all_arena = arena_c1_blends + fresh_c1_c2_blends + fresh_c1_cp + fresh_c1_c2_cp
    fresh_only = [c for c in all_arena if c["is_fresh_pair"] == "true"]
    return {
        "calib_pairs": calib_pairs,
        "all_arena_combinations": all_arena,
        "fresh_combinations": fresh_only,
    }
