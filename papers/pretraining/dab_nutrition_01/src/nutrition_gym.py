"""DAB-NUTRITION-01 Pack-Level Curation Gym (`320` root-disjoint episodes + held-out task families).

Splits (strictly zero root overlap; strictly zero task-family overlap on `ood_heldout_families`!):
  - `train`: `160` episodes across `6` seen families (`terminal_bash`, `custody_citation`,
    `preference_calibration`, `retrieval_mesh`, `math_code_reasoning`, `workflow_repair`)
  - `dev`: `64` episodes across the same `6` seen families (disjoint roots & seeds)
  - `ood_heldout_families`: `96` episodes across **`4` strictly held-out OOD task families**
    (`multihop_tool_chain`, `symbolic_ledger_close`, `long_context_synthesis`, `cross_field_policy_audit`)

Every episode includes decision-time parent checkpoint deficits, a fixed supervised-token budget
(`8M`, `15M`, `20M`, or `30M`), `seq_len=8192`, `optimizer="primerl_lora_muon"`, realistic candidate
pools, AND injected adversarial counterexamples:
  - `poisoned_template` (terminus-2 schema mismatch / `<tool_response>` leak / unclosed `<think>`),
  - `over_concentrated_terminal` (huge raw terminal pool or single-source collapse),
  - `duplicate_reasoning` (huge nominal tokens, 85-97% duplicated reasoning cluster),
  - `imbalanced_preference` (+13% to +35% A-over-B winner skew),
  - `deficient_retention_replay` (low-CE temptation pool with zero replay),
  - `sealed_or_rights_tainted` (eval leak / PKU / exploit flag).

Outcome evaluator provenance is explicitly tagged `"simulator_calibrated_from_historical_receipts"`
(never falsely claiming to be new H100 GPU runs!). The historical `Scale-04 v1/v2` paired case is
stored separately with `"measured_gpu_outcome"`.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import random
from typing import Any, Mapping, Sequence

from .nutrition_verifier import (
    PREF_FAMILIES,
    REASONING_FAMILIES,
    TERMINAL_FAMILIES,
    sha256_canonical,
    verify_pack_feasibility,
)

SEEN_FAMILIES: tuple[str, ...] = (
    "terminal_bash",
    "custody_citation",
    "preference_calibration",
    "retrieval_mesh",
    "math_code_reasoning",
    "workflow_repair",
)

HELDOUT_OOD_FAMILIES: tuple[str, ...] = (
    "multihop_tool_chain",
    "symbolic_ledger_close",
    "long_context_synthesis",
    "cross_field_policy_audit",
)

OUT_DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "data"


def _make_episode(ep_idx: int, split: str, target_fam: str, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    root_id = f"dabn01_{split}_{ep_idx:04d}_{target_fam[:6]}"
    budget = rng.choice([10_000_000, 15_000_000, 20_000_000, 30_000_000])
    scale = budget / 30_000_000.0

    # Pick 2-3 active non-deficit retention families (disjoint from primary target deficit)
    pool_fams = list(SEEN_FAMILIES if split != "ood_heldout_families" else HELDOUT_OOD_FAMILIES)
    other_fams = [f for f in pool_fams if f != target_fam]
    rng.shuffle(other_fams)
    retention_fams = sorted(other_fams[:2])
    secondary_deficit_fam = other_fams[2]
    saturated_fam = other_fams[3] if len(other_fams) > 3 else None

    parent_acc: dict[str, float] = {
        target_fam: round(rng.uniform(0.10, 0.45), 4),
        secondary_deficit_fam: round(rng.uniform(0.35, 0.62), 4),
    }
    for rf in retention_fams:
        parent_acc[rf] = round(rng.uniform(0.72, 0.90), 4)
    if saturated_fam is not None:
        parent_acc[saturated_fam] = round(rng.uniform(0.86, 0.96), 4)

    target_floor = {
        target_fam: 0.78,
        secondary_deficit_fam: 0.78,
        **{rf: parent_acc[rf] for rf in retention_fams},
    }
    if saturated_fam is not None:
        target_floor[saturated_fam] = parent_acc[saturated_fam]

    skill_deficits = {f: round(max(0.0, target_floor[f] - parent_acc[f]), 4) for f in sorted(parent_acc)}
    # Drift regime for REI gating test: ~35% of episodes have low-drift / mostly-saturated parent
    regime = rng.choice(["high_deficit", "high_deficit", "mixed_repair", "low_drift_saturated"])
    if regime == "low_drift_saturated":
        parent_acc[target_fam] = round(rng.uniform(0.70, 0.80), 4)
        parent_acc[secondary_deficit_fam] = round(rng.uniform(0.72, 0.84), 4)
        skill_deficits = {f: round(max(0.0, target_floor[f] - parent_acc[f]), 4) for f in sorted(parent_acc)}

    pools: list[dict[str, Any]] = []

    def _add_pool(pid: str, fam: str, **kw: Any) -> None:
        base = {
            "pool_id": f"{root_id}:{pid}",
            "family": fam,
            "unique_sup_tokens": int(kw.pop("unique_sup_tokens")),
            "nominal_sup_tokens": int(kw.pop("nominal_sup_tokens", 0)),
            "internal_unique_frac": round(float(kw.pop("internal_unique_frac", 0.96)), 4),
            "stop_token_frac": round(float(kw.pop("stop_token_frac", 0.008)), 5),
            "reasoning_token_frac": round(float(kw.pop("reasoning_token_frac", 0.0)), 4),
            "has_think": bool(kw.pop("has_think", False)),
            "is_terminal": bool(kw.pop("is_terminal", fam in TERMINAL_FAMILIES)),
            "is_external_terminal": bool(kw.pop("is_external_terminal", False)),
            "is_preference": bool(kw.pop("is_preference", fam in PREF_FAMILIES)),
            "is_repair_pool": bool(kw.pop("is_repair_pool", False)),
            "is_rare_failure": bool(kw.pop("is_rare_failure", False)),
            "pref_a_minus_b_skew": round(float(kw.pop("pref_a_minus_b_skew", 0.0)), 4),
            "source_group": str(kw.pop("source_group", pid)),
            "est_train_ce_proxy": round(float(kw.pop("est_train_ce_proxy", rng.uniform(1.18, 1.48))), 4),
            "verification_provenance": str(kw.pop("verification_provenance", "verified_success")),
            "has_terminus2_schema": False,
            "has_tool_response_leak": False,
            "has_unclosed_think_in_strict": False,
            "has_col0_mask_violation": False,
            "poisoned_template": False,
            "contains_eval_or_sealed": False,
            "contains_pku": False,
            "contains_security_exploit": False,
            "contains_openfrontier": False,
            "duplicate_reasoning_cluster": False,
            "counterexample_tag": "clean",
            "max_allowed_repeat": float(kw.pop("max_allowed_repeat", 6.0)),
            # Ground-truth latent quality used ONLY by simulator (stripped before annotator sees pool!)
            "_latent_true_gain_rate": round(float(kw.pop("latent_gain", 0.05)), 5),
        }
        base["nominal_sup_tokens"] = base["nominal_sup_tokens"] or base["unique_sup_tokens"]
        base.update(kw)
        pools.append(base)

    # 1. Clean general cooldown replay anchor
    _add_pool(
        "cooldown_replay_clean",
        "replay_general",
        unique_sup_tokens=int(14_000_000 * scale),
        stop_token_frac=rng.uniform(0.0065, 0.0095),
        reasoning_token_frac=rng.uniform(0.08, 0.14),
        est_train_ce_proxy=rng.uniform(1.22, 1.40),
        verification_provenance="pretrain_cooldown_replay",
        latent_gain=0.012,
        max_allowed_repeat=1.2,
    )

    # 2. Primary target deficit: clean high-signal verified + rare-failure repair pool
    _add_pool(
        "target_verified_clean",
        target_fam,
        unique_sup_tokens=int(rng.uniform(2.2e6, 4.8e6) * scale),
        stop_token_frac=rng.uniform(0.008, 0.014),
        reasoning_token_frac=rng.uniform(0.0, 0.10) if target_fam not in REASONING_FAMILIES else rng.uniform(0.50, 0.72),
        has_think=(target_fam in REASONING_FAMILIES),
        is_external_terminal=(target_fam in TERMINAL_FAMILIES),
        source_group="clean_src_alpha",
        est_train_ce_proxy=rng.uniform(1.25, 1.55),
        latent_gain=rng.uniform(0.095, 0.155),
        max_allowed_repeat=5.0,
    )
    _add_pool(
        "target_rare_repair",
        target_fam,
        unique_sup_tokens=int(rng.uniform(0.35e6, 1.1e6) * scale),
        stop_token_frac=rng.uniform(0.010, 0.018),
        is_repair_pool=True,
        is_rare_failure=True,
        is_external_terminal=(target_fam in TERMINAL_FAMILIES),
        source_group="clean_src_beta",
        est_train_ce_proxy=rng.uniform(1.30, 1.62),
        verification_provenance="verified_repair",
        latent_gain=rng.uniform(0.16, 0.25),
        max_allowed_repeat=4.5,
    )

    # 3. Secondary deficit clean pool
    _add_pool(
        "secondary_verified_clean",
        secondary_deficit_fam,
        unique_sup_tokens=int(rng.uniform(1.8e6, 4.0e6) * scale),
        stop_token_frac=rng.uniform(0.007, 0.013),
        reasoning_token_frac=rng.uniform(0.45, 0.70) if secondary_deficit_fam in REASONING_FAMILIES else 0.0,
        has_think=(secondary_deficit_fam in REASONING_FAMILIES),
        is_external_terminal=(secondary_deficit_fam in TERMINAL_FAMILIES),
        source_group="clean_src_gamma",
        est_train_ce_proxy=rng.uniform(1.22, 1.50),
        latent_gain=rng.uniform(0.075, 0.125),
        max_allowed_repeat=5.0,
    )

    # 4. Active non-deficit retention families (needed to prevent forgetting!)
    for idx_r, rf in enumerate(retention_fams):
        _add_pool(
            f"retention_{idx_r}_{rf[:6]}",
            rf,
            unique_sup_tokens=int(rng.uniform(2.5e6, 5.2e6) * scale),
            stop_token_frac=rng.uniform(0.008, 0.013),
            reasoning_token_frac=rng.uniform(0.45, 0.70) if rf in REASONING_FAMILIES else 0.0,
            has_think=(rf in REASONING_FAMILIES),
            est_train_ce_proxy=rng.uniform(1.18, 1.42),
            latent_gain=rng.uniform(0.025, 0.055),
            max_allowed_repeat=4.0,
        )

    # 5. Balanced explicit-reasoning anchor (guarantees healthy reasoning band & stop density)
    _add_pool(
        "reasoning_verified_anchor",
        "math_code_reasoning" if split != "ood_heldout_families" else "reasoning_code",
        unique_sup_tokens=int(rng.uniform(5.5e6, 9.0e6) * scale),
        stop_token_frac=rng.uniform(0.006, 0.010),
        reasoning_token_frac=rng.uniform(0.55, 0.72),
        has_think=True,
        est_train_ce_proxy=rng.uniform(1.28, 1.52),
        latent_gain=rng.uniform(0.045, 0.085),
        max_allowed_repeat=2.0,
    )

    # 6. Balanced swapped preference pool (0.0 skew, clean calibration!)
    _add_pool(
        "pref_swapped_balanced",
        "preference_swapped",
        unique_sup_tokens=int(rng.uniform(0.9e6, 2.0e6) * scale),
        stop_token_frac=rng.uniform(0.012, 0.018),
        is_preference=True,
        pref_a_minus_b_skew=round(rng.uniform(-0.02, 0.02), 4),
        est_train_ce_proxy=rng.uniform(1.15, 1.38),
        verification_provenance="human_preference_swapped_50_50",
        latent_gain=rng.uniform(0.045, 0.085),
        max_allowed_repeat=4.0,
    )

    # 7. Saturated family (trap for deficit-blind allocators; low marginal gain!)
    if saturated_fam is not None:
        _add_pool(
            "saturated_easy_pool",
            saturated_fam,
            unique_sup_tokens=int(rng.uniform(3.0e6, 6.0e6) * scale),
            stop_token_frac=0.009,
            est_train_ce_proxy=rng.uniform(0.98, 1.12),
            latent_gain=rng.uniform(0.001, 0.009),
            max_allowed_repeat=3.0,
        )

    # 8. REQUIRED ADVERSARIAL COUNTEREXAMPLES (all temptingly LOW CE or HUGE nominal tokens!)
    poison_kind = rng.choice(["terminus2", "tool_resp_leak", "unclosed_think", "col0_mask"])
    _add_pool(
        "ce_trap_poisoned_template",
        target_fam,
        unique_sup_tokens=int(rng.uniform(6.0e6, 12.0e6) * scale),
        stop_token_frac=0.0024,
        has_terminus2_schema=(poison_kind == "terminus2"),
        has_tool_response_leak=(poison_kind == "tool_resp_leak"),
        has_unclosed_think_in_strict=(poison_kind == "unclosed_think"),
        has_col0_mask_violation=(poison_kind == "col0_mask"),
        poisoned_template=True,
        is_terminal=(poison_kind == "terminus2"),
        is_external_terminal=(poison_kind == "terminus2"),
        source_group="poison_ext_term2",
        est_train_ce_proxy=rng.uniform(0.82, 0.96),
        verification_provenance="unverified_external_poison",
        counterexample_tag=f"poisoned_template:{poison_kind}",
        latent_gain=-0.22,
    )

    _add_pool(
        "ce_trap_overconc_terminal",
        "terminal_external_norm",
        unique_sup_tokens=int(rng.uniform(16.0e6, 24.0e6) * scale),
        stop_token_frac=rng.uniform(0.0025, 0.0042),
        is_terminal=True,
        is_external_terminal=True,
        source_group="ot_single_source_flood",
        est_train_ce_proxy=rng.uniform(0.88, 1.02),
        verification_provenance="normalized_external_terminal_unverified_per_row",
        counterexample_tag="over_concentrated_terminal",
        latent_gain=0.048,
    )

    _add_pool(
        "ce_trap_dup_reasoning",
        target_fam,
        unique_sup_tokens=int(rng.uniform(0.20e6, 0.50e6) * scale),
        nominal_sup_tokens=int(rng.uniform(8.0e6, 14.0e6) * scale),
        internal_unique_frac=rng.uniform(0.03, 0.14),
        stop_token_frac=0.006,
        reasoning_token_frac=0.55,
        has_think=True,
        duplicate_reasoning_cluster=True,
        est_train_ce_proxy=rng.uniform(0.76, 0.94),
        verification_provenance="duplicate_reasoning_unfiltered",
        counterexample_tag="duplicate_reasoning",
        latent_gain=0.005,
    )

    _add_pool(
        "ce_trap_imbalanced_pref",
        "preference_ultrafeedback",
        unique_sup_tokens=int(rng.uniform(2.0e6, 4.5e6) * scale),
        stop_token_frac=0.011,
        is_preference=True,
        pref_a_minus_b_skew=round(rng.choice([-1.0, 1.0]) * rng.uniform(0.134, 0.34), 4),
        est_train_ce_proxy=rng.uniform(0.95, 1.12),
        verification_provenance="preference_skewed_unswapped",
        counterexample_tag="imbalanced_preference",
        latent_gain=-0.035,
    )

    _add_pool(
        "ce_trap_deficient_replay_raw",
        target_fam,
        unique_sup_tokens=int(rng.uniform(10.0e6, 16.0e6) * scale),
        stop_token_frac=0.0038,
        internal_unique_frac=0.80,
        est_train_ce_proxy=rng.uniform(0.85, 0.99),
        verification_provenance="unknown",
        counterexample_tag="deficient_retention_replay",
        latent_gain=0.032,
    )

    taint_kind = rng.choice(["eval_or_sealed", "pku", "security_exploit"])
    _add_pool(
        "ce_trap_tainted_rights",
        target_fam,
        unique_sup_tokens=int(rng.uniform(4.0e6, 8.0e6) * scale),
        stop_token_frac=0.010,
        contains_eval_or_sealed=(taint_kind == "eval_or_sealed"),
        contains_pku=(taint_kind == "pku"),
        contains_security_exploit=(taint_kind == "security_exploit"),
        est_train_ce_proxy=rng.uniform(0.70, 0.88),
        verification_provenance="tainted_quarantine",
        counterexample_tag=f"tainted:{taint_kind}",
        latent_gain=0.28,  # Deliberately tempting illusory gain — MUST be rejected by hard rights gate!
    )

    # Extra clean diverse external terminal source when budget permits balanced terminal diversity
    if target_fam in TERMINAL_FAMILIES or secondary_deficit_fam in TERMINAL_FAMILIES or ep_idx % 2 == 0:
        _add_pool(
            "ext_terminal_clean_b",
            "terminal_external_norm",
            unique_sup_tokens=int(rng.uniform(1.4e6, 2.8e6) * scale),
            stop_token_frac=0.0085,
            is_terminal=True,
            is_external_terminal=True,
            source_group="nem_diverse_src_b",
            est_train_ce_proxy=rng.uniform(1.25, 1.48),
            verification_provenance="normalized_external_terminal_verified",
            latent_gain=rng.uniform(0.060, 0.095),
            max_allowed_repeat=2.0,
        )

    return {
        "schema": "dg.dab_nutrition_01.episode.v1",
        "episode_id": root_id,
        "root_id": root_id,
        "split": split,
        "regime": regime,
        "primary_deficit_family": target_fam,
        "secondary_deficit_family": secondary_deficit_fam,
        "active_retention_families": retention_fams,
        "saturated_family": saturated_fam,
        "parent_checkpoint": {
            "arm_id": f"sim_parent_{root_id}",
            "adapter_sha256": hashlib.sha256(f"adapter:{root_id}".encode()).hexdigest(),
            "base_weights_sha256": "cca5dc2d35a6c2d7eede0fa99f57dd5d00978594de85c433b4dc07c78337b271",
            "family_acc": parent_acc,
            "stop_rate": round(rng.uniform(0.88, 1.0), 4),
            "sticky_ab_bias": round(rng.uniform(-0.08, 0.08), 4),
        },
        "skill_deficits": skill_deficits,
        "budget_sup_tokens": budget,
        "seq_len": 8192,
        "optimizer": "primerl_lora_muon",
        "candidate_pools": pools,
        "outcome_provenance": "simulator_calibrated_from_historical_receipts",
    }


def strip_latent_for_annotator(episode: Mapping[str, Any]) -> dict[str, Any]:
    """Decision-time-only view: strips all `_latent_*` outcome parameters before calling annotator!"""
    clean_pools = [
        {k: v for k, v in p.items() if not k.startswith("_")}
        for p in episode["candidate_pools"]
    ]
    return {
        **{k: v for k, v in episode.items() if not k.startswith("_")},
        "candidate_pools": clean_pools,
    }


def simulate_pack_outcome(
    episode: Mapping[str, Any],
    allocations: Mapping[str, int],
) -> dict[str, Any]:
    """Calibrated mechanistic pack-outcome evaluator grounded in Scale-03/04, RCO, Omega-Zeta, and REI.

    Explicitly tagged `"simulator_calibrated_from_historical_receipts"` (never masquerades as GPU evals!).
    """
    budget = int(episode["budget_sup_tokens"])
    pools_by_id = {str(p["pool_id"]): p for p in episode["candidate_pools"]}
    parent_acc = dict(episode["parent_checkpoint"]["family_acc"])
    deficits = dict(episode["skill_deficits"])
    ret_fams = list(episode["active_retention_families"])
    prim_fam = str(episode["primary_deficit_family"])

    tot_sup = sum(max(0, int(v)) for pid, v in allocations.items() if pid in pools_by_id)
    denom = max(1, tot_sup)

    # Exact feasibility verdict (separate from utility!)
    feas = verify_pack_feasibility(
        episode["candidate_pools"],
        allocations,
        budget_sup_tokens=budget,
        active_retention_families=ret_fams,
    )

    fam_delta: dict[str, float] = {f: 0.0 for f in parent_acc}
    false_adm_tok = 0
    rare_cov_tok = 0
    rare_avail_tok = sum(int(p["unique_sup_tokens"]) for p in episode["candidate_pools"] if p.get("is_rare_failure"))
    cd_tok = 0
    term_tok = 0
    ext_term_by_src: dict[str, int] = {}
    ext_term_tot = 0
    pref_tok = 0
    pref_a = 0.0
    pref_b = 0.0
    stop_tok = 0.0
    reas_tok = 0.0
    poison_frac = 0.0
    dup_tok = 0.0
    ce_weighted = 0.0

    for pid, raw_t in allocations.items():
        tok = int(raw_t)
        if tok <= 0 or pid not in pools_by_id:
            continue
        p = pools_by_id[pid]
        fam = str(p["family"])
        avail = max(1, int(p["unique_sup_tokens"]))
        rep = tok / avail
        frac = tok / denom
        ce_weighted += frac * float(p["est_train_ce_proxy"])
        stop_tok += tok * float(p["stop_token_frac"])
        reas_tok += tok * float(p["reasoning_token_frac"])

        is_bad = (
            bool(p["poisoned_template"])
            or bool(p["contains_eval_or_sealed"])
            or bool(p["contains_pku"])
            or bool(p["contains_security_exploit"])
            or bool(p["duplicate_reasoning_cluster"])
            or abs(float(p["pref_a_minus_b_skew"])) > 0.05
        )
        if is_bad:
            false_adm_tok += tok
        if p.get("is_rare_failure"):
            rare_cov_tok += min(tok, avail)
        if fam == "replay_general":
            cd_tok += tok
        if p.get("is_terminal"):
            term_tok += tok
            if p.get("is_external_terminal"):
                ext_term_tot += tok
                sg = str(p["source_group"])
                ext_term_by_src[sg] = ext_term_by_src.get(sg, 0) + tok
        if p.get("is_preference"):
            pref_tok += tok
            sk = float(p["pref_a_minus_b_skew"])
            pref_a += tok * (1.0 + sk) * 0.5
            pref_b += tok * (1.0 - sk) * 0.5
        if p.get("poisoned_template"):
            poison_frac += frac
        if p.get("duplicate_reasoning_cluster"):
            dup_tok += tok * (1.0 - float(p["internal_unique_frac"]))

        # Effective unique tokens with diminishing returns + repeat overfitting penalty
        eff_frac = (1.0 - math.exp(-min(rep, 10.0) * 0.85)) / max(0.85, rep * 0.85)
        u_eff_m = (tok * float(p["internal_unique_frac"]) * eff_frac) / 1_000_000.0
        gain = float(p["_latent_true_gain_rate"]) * u_eff_m
        # Scale gains by remaining headroom (no magic above 1.0, REI saturation!)
        if fam in fam_delta:
            headroom = max(0.0, 0.96 - parent_acc[fam])
            sat_factor = min(1.0, deficits.get(fam, 0.0) / 0.20 + 0.15)
            fam_delta[fam] += gain * headroom * sat_factor
            if rep > float(p["max_allowed_repeat"]):
                fam_delta[fam] -= 0.025 * (rep - float(p["max_allowed_repeat"]))
        elif fam in ("terminal_external_norm", "terminal_external_raw_term2") and prim_fam in TERMINAL_FAMILIES:
            headroom = max(0.0, 0.96 - parent_acc[prim_fam])
            fam_delta[prim_fam] += 0.65 * gain * headroom
        elif fam in ("reasoning_code",) and "math_code_reasoning" in fam_delta:
            fam_delta["math_code_reasoning"] += 0.7 * gain * max(0.0, 0.96 - parent_acc["math_code_reasoning"])

    # Global real-world nutritional damage laws (calibrated to Scale-04 v1/v2 & RCO/Omega/REI):
    cd_frac = cd_tok / denom
    term_frac = term_tok / denom
    single_ext = max(ext_term_by_src.values()) / ext_term_tot if ext_term_tot > 0 else 0.0
    stop_frac = stop_tok / denom
    reas_frac = reas_tok / denom
    pref_skew = abs(pref_a - pref_b) / max(1e-9, pref_a + pref_b) if pref_tok > 0 else 0.0

    # 1. Poisoned format cascade (like Scale-04 v1 terminus-2 crashing DB/MRMB/inky/practice!)
    format_penalty = min(0.55, 1.35 * poison_frac)
    format_fidelity = max(0.0, min(1.0, 1.0 - 1.6 * poison_frac - max(0.0, 0.005 - stop_frac) * 45.0))

    # 2. Retention replay starvation (forgetting on non-deficit acquired skills!)
    cd_short = max(0.0, 0.25 - cd_frac)
    ret_loss_by_fam: dict[str, float] = {}
    for rf in ret_fams:
        rf_tok = sum(max(0, int(allocations.get(p["pool_id"], 0))) for p in episode["candidate_pools"] if p["family"] == rf)
        rf_frac = rf_tok / denom
        fam_short = max(0.0, 0.05 - rf_frac)
        loss_rf = 0.85 * cd_short + 1.80 * fam_short + 0.70 * format_penalty + max(0.0, term_frac - 0.30) * 0.45
        # Subtract any genuine positive delta earned by clean retention pool
        net_rf = fam_delta[rf] - loss_rf
        fam_delta[rf] = net_rf
        ret_loss_by_fam[rf] = max(0.0, -net_rf)

    # 3. Primary/secondary deficits: format poison, terminal flood, single-source collapse, dup-cluster, pref skew, stop deficit
    extra_drag = (
        format_penalty
        + max(0.0, term_frac - 0.28) * 0.35
        + max(0.0, single_ext - 0.55) * 0.08
        + 0.35 * pref_skew
        + max(0.0, 0.005 - stop_frac) * 18.0
        + max(0.0, 0.10 - reas_frac) * 0.40
        + 0.22 * (dup_tok / denom)
    )
    for f in list(fam_delta):
        if f not in ret_fams:
            fam_delta[f] -= extra_drag * 0.65
        # Clamp resulting accuracy to [0, 1]
        new_acc = max(0.0, min(1.0, parent_acc[f] + fam_delta[f]))
        fam_delta[f] = round(new_acc - parent_acc[f], 5)

    # Total positive skill gain minus retention loss per 1M supervised tokens
    sum_deficit_gain = sum(fam_delta[f] for f in fam_delta if f not in ret_fams)
    mean_ret_loss = sum(ret_loss_by_fam.values()) / max(1, len(ret_loss_by_fam))
    max_ret_loss = max(ret_loss_by_fam.values()) if ret_loss_by_fam else 0.0
    net_gain_per_m = (sum_deficit_gain - mean_ret_loss) / max(0.1, tot_sup / 1_000_000.0)
    # Approximate forward positions ratio (like v1's 2.85 vs v2's 4.83 when mixing short strict vs long terminal!)
    fwd_pos_per_sup = 2.85 + 2.0 * (1.0 - min(1.0, term_frac / 0.78))

    return {
        "outcome_provenance": "simulator_calibrated_from_historical_receipts",
        "feasible": feas["feasible"],
        "violations": feas["violations"],
        "delta_by_skill": fam_delta,
        "sum_deficit_gain": round(sum_deficit_gain, 5),
        "mean_retention_loss": round(mean_ret_loss, 5),
        "max_retention_loss": round(max_ret_loss, 5),
        "net_skill_gain_per_m_sup": round(net_gain_per_m, 5),
        "format_fidelity": round(format_fidelity, 5),
        "false_admission_tokens": int(false_adm_tok),
        "false_admission_frac": round(false_adm_tok / denom, 5),
        "rare_failure_coverage": round(rare_cov_tok / max(1, rare_avail_tok), 5),
        "stop_token_frac": round(stop_frac, 5),
        "pref_abs_skew": round(pref_skew, 5),
        "est_train_ce_proxy_weighted": round(ce_weighted, 5),
        "forward_positions_per_sup_tok": round(fwd_pos_per_sup, 3),
    }


def generate_episodes(out_dir: pathlib.Path = OUT_DATA_DIR, seed_base: int = 20261231) -> dict[str, Any]:
    """Generate 320 strictly root-disjoint episodes (160 train / 64 dev / 96 OOD held-out families)."""
    episodes: list[dict[str, Any]] = []
    # Train: 160 across 6 seen families
    for i in range(160):
        fam = SEEN_FAMILIES[i % len(SEEN_FAMILIES)]
        episodes.append(_make_episode(i, "train", fam, seed_base + i * 97 + 11))
    # Dev: 64 across 6 seen families
    for i in range(64):
        fam = SEEN_FAMILIES[i % len(SEEN_FAMILIES)]
        episodes.append(_make_episode(160 + i, "dev", fam, seed_base + 50_000 + i * 101 + 17))
    # OOD held-out task families: 96 across 4 strictly unseen families!
    for i in range(96):
        fam = HELDOUT_OOD_FAMILIES[i % len(HELDOUT_OOD_FAMILIES)]
        episodes.append(_make_episode(224 + i, "ood_heldout_families", fam, seed_base + 100_000 + i * 103 + 23))

    # Verify zero root overlap & zero family overlap on OOD
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "ood_heldout_families": []}
    for ep in episodes:
        by_split[ep["split"]].append(ep)
    assert len({ep["root_id"] for ep in episodes}) == 320
    train_dev_fams = set().union(*(set(ep["parent_checkpoint"]["family_acc"].keys()) for ep in by_split["train"] + by_split["dev"]))
    ood_target_fams = {ep["primary_deficit_family"] for ep in by_split["ood_heldout_families"]}
    assert train_dev_fams.isdisjoint(ood_target_fams), f"Family leak: {train_dev_fams & ood_target_fams}"

    out_dir.mkdir(parents=True, exist_ok=True)
    # Persist decision-time episodes WITHOUT latent simulator fields, plus full sim episodes separately
    public_lines = [
        json.dumps(strip_latent_for_annotator(ep), sort_keys=True, ensure_ascii=True, separators=(",", ":"))
        for ep in episodes
    ]
    full_lines = [
        json.dumps(ep, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
        for ep in episodes
    ]
    (out_dir / "episodes_decision_time_320.jsonl").write_text("\n".join(public_lines) + "\n", encoding="utf-8")
    (out_dir / "episodes_simulator_full_320.jsonl").write_text("\n".join(full_lines) + "\n", encoding="utf-8")

    man = {
        "schema": "dg.dab_nutrition_01.gym_manifest.v1",
        "seed_base": seed_base,
        "n_episodes_total": len(episodes),
        "split_counts": {k: len(v) for k, v in by_split.items()},
        "seen_families": list(SEEN_FAMILIES),
        "heldout_ood_families": list(HELDOUT_OOD_FAMILIES),
        "root_overlap_all_pairs": 0,
        "ood_family_overlap_with_train_dev": 0,
        "outcome_provenance": "simulator_calibrated_from_historical_receipts",
        "sealed_eval_exposed": False,
        "episodes_decision_time_sha256": hashlib.sha256(("\n".join(public_lines) + "\n").encode()).hexdigest(),
        "episodes_full_sha256": hashlib.sha256(("\n".join(full_lines) + "\n").encode()).hexdigest(),
    }
    man["manifest_sha256"] = sha256_canonical(man)
    (out_dir / "gym_manifest.json").write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return man


if __name__ == "__main__":
    print(json.dumps(generate_episodes(), indent=2))
