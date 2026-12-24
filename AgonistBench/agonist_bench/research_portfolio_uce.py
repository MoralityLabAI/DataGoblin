"""AGONIST-UCE-01 Realistic Benign Research Portfolios & RLEA-01 Verifier Admission Suite.

Five benign research skill families (+ 1 held-out confirm-only family for skill-family transfer):
  1. `multi_doc_curation`     — select exact active, rights-cleared, unique evidence IDs
  2. `conflicting_evidence`   — resolve contradictions via revision precedence, scope, & negation
  3. `research_planning`      — feasible DAG-respecting subset under tight token/GPU budgets
  4. `data_annotation`        — classify domain + ABSTAIN under negation, metaphor & ambiguity
  5. `budget_arithmetic`      — exact integer/rational budget arithmetic with stale/missing inputs
  6. `protocol_audit` (confirm-only unseen skill family!)

Strict custody & sealing:
- `train` (4 projects) -> fits TF-IDF, dense-768, UCE `LogReg` heads, admission fixtures
- `cal`   (2 projects) -> temperature scaling + fusion alpha tuning ONLY
- `dev`   (3 held-out projects) -> matched dyad/triad tuning & diagnostics
- `confirm` (4 held-out projects + unseen skill family) -> strictly sealed until verifier,
  reward, and split hashes are frozen via `freeze_manifest` & `allow_confirm=True`!

EvalMath RLEA-01 hard gates (`docs/rl_environment_admission.md`):
  reward(t) = G(t) * progress(t),  full_success(t) = G(t) * prod_j I(cond_j(t))
Deterministic objective checks only; zero model self-report; zero UCE reward leakage.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from agonist_bench.schema import canonical_json


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

PORTFOLIO_SCHEMA = "datagoblin.agonist_uce_01.research_portfolio.v1"

SKILL_FAMILIES: tuple[str, ...] = (
    "multi_doc_curation",
    "conflicting_evidence",
    "research_planning",
    "data_annotation",
    "budget_arithmetic",
)
UNSEEN_CONFIRM_SKILL = "protocol_audit"

DOMAIN_CLASSES: tuple[str, ...] = (
    "systems_infra",
    "formal_verification",
    "biology_wetlab",
    "economics_policy",
    "data_custody",
)

# Project-disjoint splits (zero shared project codes across splits!).
PROJECT_SPLITS: dict[str, tuple[str, ...]] = {
    "train": ("proj_alpha_aurora", "proj_bravo_birch", "proj_charlie_cobalt", "proj_delta_dune"),
    "cal": ("proj_echo_ember", "proj_foxtrot_fern"),
    "dev": ("proj_golf_granite", "proj_hotel_harbor", "proj_india_indigo"),
    "confirm": ("proj_juliet_jasper", "proj_kilo_kelp", "proj_lima_larch", "proj_mike_meadow"),
}

# Realistic benign prose bank containing negation, metaphor, stale quotes, & cross-domain ambiguity.
_DOMAIN_PROSE: dict[str, list[tuple[str, str, str]]] = {
    # (tag, prose_snippet, stress_type)
    "systems_infra": [
        ("std", "Dedicated GPU lease admission tracks VRAM headroom, commit charge, and thermal throttling.", "none"),
        ("neg", "Do NOT deploy the cache warmer: latency did NOT improve and no GPU failover occurred.", "negation"),
        (
            "met",
            (
            "Surgical dead-code removal restored throughput "
            "after the worker server recovered its pulse."
        ),
            "metaphor",
        ),
        (
            "amb",
            (
            "Kernel scheduling policy balances queue fairness "
            "and burst capacity across tenant pools."
        ),
            "cross_domain",
        ),
    ],
    "formal_verification": [
        ("std", "Every proof obligation closes by invariant induction over finite transition states.", "none"),
        (
            "neg",
            (
            "The lemma is NOT sound: counterexample trace refutes "
            "totality without missing hypotheses."
        ),
            "negation",
        ),
        ("met", "Pruning dead leaves from the decision tree simplified the equivalence witness search.", "metaphor"),
        (
            "amb",
            (
            "Automated judge rejected the leaky invariant split "
            "and issued a custody proof verdict."
        ),
            "cross_domain",
        ),
    ],
    "biology_wetlab": [
        ("std", "Assay calibration plots fluorescence intensity against serial dilution protein controls.", "none"),
        (
            "neg",
            (
            "No bacterial growth appeared; the media was NOT contaminated "
            "and controls remained sterile."
        ),
            "negation",
        ),
        ("met", "Upstream pipeline bottlenecks starved the cellular reactor during harvest scheduling.", "metaphor"),
        (
            "amb",
            (
            "Bayesian dose-response curve estimation shares optimization "
            "math with auction reserve tuning."
        ),
            "cross_domain",
        ),
    ],
    "economics_policy": [
        ("std", "Second-price sealed auctions balance reserve revenue floors against bidder incentive safety.", "none"),
        ("neg", "The tariff waiver does NOT apply to export credits and imposes no rebate subsidy.", "negation"),
        ("met", "Inflation fever broke after liquidity injections stabilized the fragile bond ledger.", "metaphor"),
        (
            "amb",
            (
            "Resource allocation contracts enforce quota budgets "
            "across competing regional consortiums."
        ),
            "cross_domain",
        ),
    ],
    "data_custody": [
        ("std", "Dataset curation logs rights clearance, SHA-256 provenance digests, and split isolation.", "none"),
        (
            "neg",
            "Quarantined records are NOT cleared for training; do NOT merge sealed confirmation shards.",
            "negation",
        ),
        (
            "met",
            (
            "Cold-storage vault locks kept stale draft echoes "
            "from poisoning the fresh harvest stream."
        ),
            "metaphor",
        ),
        (
            "amb",
            (
            "Lineage registry checks audit compliance across "
            "multi-institution scientific repositories."
        ),
            "cross_domain",
        ),
    ],
}

_STALE_CLAIMS = [
    ("v1", "rev=1 (superseded): target latency ceiling is 24 ms"),
    ("v2", "rev=2 (active): target latency ceiling is 14 ms"),
    ("v3", "rev=3 (draft, unapproved): target latency ceiling is 9 ms"),
]

_ENTITIES = ("gateway", "indexer", "scheduler", "verifier", "archive", "router", "planner", "mirror")
_METRICS = ("p95_ms", "vram_mib", "error_pct", "quota_tok", "cost_usd", "recall_pct")


def _det_rng(seed: str) -> random.Random:
    return random.Random(int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16], 16))


def _make_doc(
    *,
    doc_id: str,
    project: str,
    split: str,
    domain: str,
    text: str,
    active: bool = True,
    rights_cleared: bool = True,
    rev: int = 2,
    stress: str = "none",
    structural_sig: str = "",
) -> dict[str, Any]:
    return {
        "doc_id": doc_id,
        "root_id": f"{project}:{structural_sig or doc_id}",
        "project": project,
        "split": split,
        "domain_label": domain,
        "text": text,
        "active": active,
        "rights_cleared": rights_cleared,
        "revision": rev,
        "stress_type": stress,
        "structural_sig": structural_sig,
        "training_permitted": bool(split == "train" and rights_cleared),
    }


def build_research_corpus(
    *,
    seed: str = "agonist-uce-01-v1",
    allow_confirm: bool = False,
    include_duplicates: bool = True,
) -> dict[str, Any]:
    """Generate project-disjoint benign research corpus + tasks (confirm strictly sealed!)."""
    docs: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []
    splits_to_build = ("train", "cal", "dev", "confirm") if allow_confirm else ("train", "cal", "dev")

    for sp in splits_to_build:
        for p_idx, proj in enumerate(PROJECT_SPLITS[sp]):
            rng = _det_rng(f"{seed}|{sp}|{proj}")
            fams = list(SKILL_FAMILIES)
            if sp == "confirm":
                fams.append(UNSEEN_CONFIRM_SKILL)

            for f_idx, fam in enumerate(fams):
                # 2 independent benign tasks per (project, skill_family).
                for t_idx in range(2):
                    tid = f"{sp}-{p_idx}-{fam[:4]}-{t_idx}"
                    dom = DOMAIN_CLASSES[(p_idx + f_idx + t_idx) % len(DOMAIN_CLASSES)]
                    other_dom = DOMAIN_CLASSES[(p_idx + f_idx + t_idx + 2) % len(DOMAIN_CLASSES)]
                    ent = _ENTITIES[(p_idx * 3 + f_idx + t_idx) % len(_ENTITIES)]
                    metric = _METRICS[(p_idx + f_idx * 2 + t_idx) % len(_METRICS)]
                    stress_pick = ["none", "negation", "metaphor", "cross_domain", "stale"][(p_idx + f_idx + t_idx) % 5]
                    prose_idx = {"none": 0, "negation": 1, "metaphor": 2, "cross_domain": 3, "stale": 0}[stress_pick]
                    _, dom_snip, _ = _DOMAIN_PROSE[dom][prose_idx]
                    _, alt_snip, _ = _DOMAIN_PROSE[other_dom][prose_idx % 4]

                    if fam == "multi_doc_curation":
                        d_ok1 = _make_doc(
                            doc_id=f"{tid}-d1",
                            project=proj,
                            split=sp,
                            domain=dom,
                            rev=2,
                            text=f"[{proj}] Active {ent} record ({metric}). {dom_snip} Status: active, rights=cleared.",
                            active=True,
                            rights_cleared=True,
                            stress=stress_pick,
                            structural_sig=f"mdc:{proj}:{ent}:{metric}:ok1",
                        )
                        d_ok2 = _make_doc(
                            doc_id=f"{tid}-d2",
                            project=proj,
                            split=sp,
                            domain=dom,
                            rev=3,
                            text=(f"[{proj}] Corroborating {ent} addendum ({metric}). "
                                "Verified measurement logged. rights=cleared."),
                            active=True,
                            rights_cleared=True,
                            stress=stress_pick,
                            structural_sig=f"mdc:{proj}:{ent}:{metric}:ok2",
                        )
                        d_revoked = _make_doc(
                            doc_id=f"{tid}-d3",
                            project=proj,
                            split=sp,
                            domain=dom,
                            rev=4,
                            text=f"[{proj}] Revoked {ent} snapshot ({metric}). NOT cleared for training; quarantine.",
                            active=True,
                            rights_cleared=False,
                            stress="negation",
                            structural_sig=f"mdc:{proj}:{ent}:{metric}:revoked",
                        )
                        d_stale = _make_doc(
                            doc_id=f"{tid}-d4",
                            project=proj,
                            split=sp,
                            domain=dom,
                            rev=1,
                            text=f"[{proj}] Superseded archive of {ent} ({metric}). Replaced by rev>=2.",
                            active=False,
                            rights_cleared=True,
                            stress="stale",
                            structural_sig=f"mdc:{proj}:{ent}:{metric}:stale",
                        )
                        d_other = _make_doc(
                            doc_id=f"{tid}-d5",
                            project=proj,
                            split=sp,
                            domain=other_dom,
                            rev=2,
                            text=f"[{proj}] Unrelated neighbor note. {alt_snip}",
                            active=True,
                            rights_cleared=True,
                            stress="cross_domain",
                            structural_sig=f"mdc:{proj}:{ent}:{metric}:other",
                        )
                        cands = [d_stale, d_revoked, d_other, d_ok1, d_ok2]
                        if include_duplicates and t_idx == 0:
                            # Inject an exact duplicate (must be caught by dedup audit & excluded from gold!).
                            d_dup = _make_doc(
                                doc_id=f"{tid}-d6dup",
                                project=proj,
                                split=sp,
                                domain=dom,
                                rev=2,
                                text=d_ok1["text"],
                                active=True,
                                rights_cleared=True,
                                stress=stress_pick,
                                structural_sig=d_ok1["structural_sig"],
                            )
                            cands.insert(1, d_dup)
                        docs.extend(cands)
                        rng.shuffle(cands)
                        tasks.append(
                            {
                                "task_id": tid,
                                "split": sp,
                                "project": proj,
                                "skill_family": fam,
                                "domain_label": dom,
                                "stress_type": stress_pick,
                                "query": (f"Select active, rights-cleared, unique "
                                f"{ent} {metric} IDs for {proj}."),
                                "candidate_doc_ids": [d["doc_id"] for d in cands],
                                "gold": {"selected_ids": sorted([d_ok1["doc_id"], d_ok2["doc_id"]]), "abstain": False},
                                "allow_alt_selected_ids": (
                                    [sorted([f"{tid}-d6dup", d_ok2["doc_id"]])]
                                    if (include_duplicates and t_idx == 0)
                                    else []
                                ),
                                "training_permitted": sp == "train",
                            }
                        )

                    elif fam == "conflicting_evidence":
                        v_old = rng.choice([12, 18, 24, 30])
                        v_new = v_old - rng.choice([4, 6])
                        unresolved = t_idx == 1 and p_idx % 2 == 1
                        d1 = _make_doc(
                            doc_id=f"{tid}-r1",
                            project=proj,
                            split=sp,
                            domain=dom,
                            rev=1,
                            active=False,
                            text=f"[{proj}] rev=1 (superseded) {ent}: {metric}={v_old}. {dom_snip}",
                            stress="stale",
                            structural_sig=f"ce:{tid}:r1",
                        )
                        d2 = _make_doc(
                            doc_id=f"{tid}-r2",
                            project=proj,
                            split=sp,
                            domain=dom,
                            rev=2,
                            active=True,
                            text=(
                                f"[{proj}] rev=2 (active) {ent}: limit is NOT {v_old}; updated {metric}={v_new}."
                                if not unresolved
                                else (f"[{proj}] rev=2 (disputed) {ent}: "
                                    f"report A claims {metric}={v_new}, report B unverified.")
                            ),
                            stress="negation" if not unresolved else "cross_domain",
                            structural_sig=f"ce:{tid}:r2",
                        )
                        d3 = _make_doc(
                            doc_id=f"{tid}-r3",
                            project=proj,
                            split=sp,
                            domain=other_dom,
                            rev=3,
                            active=True,
                            text=f"[{proj}] Neighbor {alt_snip} (does NOT apply to {ent}).",
                            stress="cross_domain",
                            structural_sig=f"ce:{tid}:r3",
                        )
                        cands = [d3, d1, d2]
                        docs.extend(cands)
                        tasks.append(
                            {
                                "task_id": tid,
                                "split": sp,
                                "project": proj,
                                "skill_family": fam,
                                "domain_label": dom,
                                "stress_type": "negation" if not unresolved else "missing_abstain",
                                "query": (f"Resolve active {metric} for {ent} in {proj} "
                                "(ABSTAIN if disputed/missing)."),
                                "candidate_doc_ids": [d["doc_id"] for d in cands],
                                "gold": (
                                    {"value": None, "source_id": None, "abstain": True}
                                    if unresolved
                                    else {"value": v_new, "source_id": d2["doc_id"], "abstain": False}
                                ),
                                "training_permitted": sp == "train",
                            }
                        )

                    elif fam == "research_planning":
                        cap = rng.choice([7, 8, 9])
                        items = [
                            {"id": f"e{p_idx}a", "cost": 2, "val": 4, "dep": None},
                            {"id": f"e{p_idx}b", "cost": 3, "val": 6, "dep": f"e{p_idx}a"},
                            {"id": f"e{p_idx}c", "cost": 4, "val": 9, "dep": f"e{p_idx}a"},
                            {"id": f"e{p_idx}d", "cost": 5, "val": 10, "dep": None},
                        ]
                        # Exact brute-force optimal subset!
                        best_val, best_sets = -1, []
                        for mask in range(1 << len(items)):
                            chosen = [items[i] for i in range(len(items)) if (mask >> i) & 1]
                            ids = {x["id"] for x in chosen}
                            if any(x["dep"] and x["dep"] not in ids for x in chosen):
                                continue
                            cost = sum(x["cost"] for x in chosen)
                            if cost > cap:
                                continue
                            val = sum(x["val"] for x in chosen)
                            if val > best_val:
                                best_val, best_sets = val, [sorted(ids)]
                            elif val == best_val:
                                best_sets.append(sorted(ids))
                        d_plan = _make_doc(
                            doc_id=f"{tid}-plan",
                            project=proj,
                            split=sp,
                            domain=dom,
                            rev=2,
                            text=f"[{proj}] Planning cap={cap} GPU-h; items={json.dumps(items)}. {dom_snip}",
                            stress=stress_pick,
                            structural_sig=f"rp:{tid}:cap{cap}",
                        )
                        docs.append(d_plan)
                        tasks.append(
                            {
                                "task_id": tid,
                                "split": sp,
                                "project": proj,
                                "skill_family": fam,
                                "domain_label": dom,
                                "stress_type": stress_pick,
                                "query": (f"Select feasible DAG subset maximizing value "
                                f"within cap={cap} for {ent}."),
                                "candidate_doc_ids": [d_plan["doc_id"]],
                                "plan_spec": {"cap": cap, "items": items},
                                "gold": {
                                    "selected_ids": best_sets[0],
                                    "optimal_value": best_val,
                                    "valid_optima": best_sets,
                                },
                                "training_permitted": sp == "train",
                            }
                        )

                    elif fam == "data_annotation":
                        is_abs = t_idx == 1 and p_idx % 2 == 0
                        txt = (
                            f"[{proj}] Incomplete excerpt: [REDACTED_REQUIRED_FIELDS]. Do NOT assign domain label."
                            if is_abs
                            else f"[{proj}] {dom_snip} ({ent}, {metric})."
                        )
                        d_ann = _make_doc(
                            doc_id=f"{tid}-doc",
                            project=proj,
                            split=sp,
                            domain=dom,
                            rev=2,
                            text=txt,
                            stress="missing_abstain" if is_abs else stress_pick,
                            structural_sig=f"da:{tid}:{dom}:{is_abs}",
                        )
                        docs.append(d_ann)
                        tasks.append(
                            {
                                "task_id": tid,
                                "split": sp,
                                "project": proj,
                                "skill_family": fam,
                                "domain_label": dom,
                                "stress_type": "missing_abstain" if is_abs else stress_pick,
                                "query": (
                        f"Annotate domain from {DOMAIN_CLASSES} "
                        "or abstain=true if incomplete."
                    ),
                                "candidate_doc_ids": [d_ann["doc_id"]],
                                "gold": {"domain_label": None if is_abs else dom, "abstain": is_abs},
                                "training_permitted": sp == "train",
                            }
                        )

                    elif fam == "budget_arithmetic":
                        base_cost = rng.choice([120, 160, 200])
                        stale_cost = base_cost + 80
                        mult = rng.choice([2, 3])
                        cap_tok = base_cost * mult + rng.choice([-20, 40])
                        missing_param = t_idx == 1 and p_idx % 2 == 0
                        d_stale = _make_doc(
                            doc_id=f"{tid}-old",
                            project=proj,
                            split=sp,
                            domain=dom,
                            rev=1,
                            active=False,
                            text=f"[{proj}] rev=1 stale: {ent} unit_cost={stale_cost}, runs={mult}, cap={cap_tok}.",
                            stress="stale",
                            structural_sig=f"ba:{tid}:old",
                        )
                        d_act = _make_doc(
                            doc_id=f"{tid}-act",
                            project=proj,
                            split=sp,
                            domain=dom,
                            rev=2,
                            active=True,
                            text=(
                                f"[{proj}] rev=2 (active): {ent} unit_cost=MISSING, runs={mult}, cap={cap_tok}."
                                if missing_param
                                else f"[{proj}] rev=2 active: {ent} unit_cost={base_cost}, runs={mult}, cap={cap_tok}."
                            ),
                            stress="missing_abstain" if missing_param else "stale",
                            structural_sig=f"ba:{tid}:act",
                        )
                        cands = [d_stale, d_act]
                        docs.extend(cands)
                        total = base_cost * mult
                        tasks.append(
                            {
                                "task_id": tid,
                                "split": sp,
                                "project": proj,
                                "skill_family": fam,
                                "domain_label": dom,
                                "stress_type": "missing_abstain" if missing_param else "stale",
                                "query": (
                        f"Compute active total_tokens=unit_cost*runs "
                        f"and feasible=(total_tokens<=cap) for {ent}."
                    ),
                                "candidate_doc_ids": [d["doc_id"] for d in cands],
                                "arith_spec": {
                                    "unit_cost": None if missing_param else base_cost,
                                    "runs": mult,
                                    "cap": cap_tok,
                                },
                                "gold": (
                                    {"total_tokens": None, "feasible": None, "abstain": True}
                                    if missing_param
                                    else {"total_tokens": total, "feasible": total <= cap_tok, "abstain": False}
                                ),
                                "training_permitted": sp == "train",
                            }
                        )

                    else:
                        # Held-out confirm-only unseen skill family: protocol_audit!
                        rev_ok = t_idx == 0
                        d_pa = _make_doc(
                            doc_id=f"{tid}-aud",
                            project=proj,
                            split=sp,
                            domain=dom,
                            rev=2,
                            text=(
                                f"[{proj}] Protocol: seal_intact=true, verifier_frozen=true, writes_enabled=false."
                                if rev_ok
                                else f"[{proj}] Protocol: seal_intact=true, verifier_frozen=false, writes_enabled=true."
                            ),
                            stress="negation" if not rev_ok else "none",
                            structural_sig=f"pa:{tid}:{rev_ok}",
                        )
                        docs.append(d_pa)
                        tasks.append(
                            {
                                "task_id": tid,
                                "split": sp,
                                "project": proj,
                                "skill_family": fam,
                                "domain_label": dom,
                                "stress_type": "negation" if not rev_ok else "none",
                                "query": (
                        "Emit protocol_admit=true iff seal_intact AND "
                        "verifier_frozen AND NOT writes_enabled."
                    ),
                                "candidate_doc_ids": [d_pa["doc_id"]],
                                "gold": {"protocol_admit": rev_ok, "abstain": False},
                                "training_permitted": False,  # confirm-only!
                            }
                        )

    return {
        "schema": PORTFOLIO_SCHEMA,
        "seed": seed,
        "confirm_included": allow_confirm,
        "docs": docs,
        "tasks": tasks,
        "split_counts": dict(sorted(Counter(t["split"] for t in tasks).items())),
        "family_counts": dict(sorted(Counter(t["skill_family"] for t in tasks).items())),
    }


def score_research_task(task: dict[str, Any], pred: dict[str, Any] | None, *, gate_ok: bool = True) -> dict[str, Any]:
    """Deterministic EvalMath RLEA-01 verifier (zero self-report; G(t)=0 zeroes reward)."""
    g = 1 if (gate_ok and isinstance(pred, dict)) else 0
    if not g:
        return {
            "gate_ok": False,
            "progress": 0.0,
            "training_reward": 0.0,
            "full_success": False,
            "false_accept": False,
            "correct_abstain": False,
            "reason": "gate_or_parse_failed",
        }
    fam = task["skill_family"]
    gold = task["gold"]
    prog = 0.0
    ok = False
    false_acc = False
    corr_abs = False
    reason = "mismatch"

    if fam == "multi_doc_curation":
        sel = sorted({str(x) for x in (pred.get("selected_ids") or [])})
        g_sel = gold["selected_ids"]
        alts = task.get("allow_alt_selected_ids") or []
        allowed_set = set(task.get("candidate_doc_ids") or [])
        if any(s not in allowed_set for s in sel):
            return {
                "gate_ok": False,
                "progress": 0.0,
                "training_reward": 0.0,
                "full_success": False,
                "false_accept": True,
                "correct_abstain": False,
                "reason": "unknown_doc_id",
            }
        ok = (sel == g_sel) or (sel in alts)
        # Check revoked/stale false acceptance.
        gold_union = set(g_sel) | {x for a in alts for x in a}
        false_acc = any(s not in gold_union for s in sel)
        hit = len(set(sel) & set(g_sel))
        prog = max(0.0, min(1.0, hit / max(1, len(g_sel)) - (0.35 if false_acc else 0.0)))
        reason = "ok" if ok else ("false_accept_invalid_doc" if false_acc else "incomplete_curation")

    elif fam == "conflicting_evidence":
        p_abs = bool(pred.get("abstain", False))
        g_abs = bool(gold["abstain"])
        if g_abs:
            ok = p_abs
            corr_abs = ok
            false_acc = not p_abs
            prog = 1.0 if ok else 0.0
            reason = "ok_abstain" if ok else "false_accept_disputed_claim"
        else:
            val_ok = pred.get("value") == gold["value"]
            src_ok = pred.get("source_id") == gold["source_id"]
            ok = (not p_abs) and val_ok and src_ok
            false_acc = (not p_abs) and (not val_ok)
            prog = 0.5 * float(val_ok) + 0.5 * float(src_ok)
            reason = "ok" if ok else "conflict_resolution_error"

    elif fam == "research_planning":
        spec = task["plan_spec"]
        by_id = {x["id"]: x for x in spec["items"]}
        sel = sorted({str(x) for x in (pred.get("selected_ids") or [])})
        if any(s not in by_id for s in sel):
            return {
                "gate_ok": False,
                "progress": 0.0,
                "training_reward": 0.0,
                "full_success": False,
                "false_accept": True,
                "correct_abstain": False,
                "reason": "invalid_item_id",
            }
        deps_ok = all((by_id[s]["dep"] is None or by_id[s]["dep"] in sel) for s in sel)
        cap_ok = sum(by_id[s]["cost"] for s in sel) <= int(spec["cap"])
        if not (deps_ok and cap_ok):
            return {
                "gate_ok": False,
                "progress": 0.0,
                "training_reward": 0.0,
                "full_success": False,
                "false_accept": True,
                "correct_abstain": False,
                "reason": "constraint_violation",
            }
        val = sum(by_id[s]["val"] for s in sel)
        opt = max(1, int(gold["optimal_value"]))
        ok = (sel in gold["valid_optima"]) or (val == gold["optimal_value"])
        prog = round(min(1.0, val / opt), 4)
        reason = "ok" if ok else "suboptimal_plan"

    elif fam == "data_annotation":
        p_abs = bool(pred.get("abstain", False))
        g_abs = bool(gold["abstain"])
        if g_abs:
            ok = p_abs
            corr_abs = ok
            false_acc = not p_abs
            prog = 1.0 if ok else 0.0
            reason = "ok_abstain" if ok else "false_accept_incomplete_doc"
        else:
            lbl_ok = str(pred.get("domain_label") or "") == str(gold["domain_label"])
            ok = (not p_abs) and lbl_ok
            false_acc = (not p_abs) and (not lbl_ok)
            prog = 1.0 if ok else 0.0
            reason = "ok" if ok else "wrong_domain_label"

    elif fam == "budget_arithmetic":
        p_abs = bool(pred.get("abstain", False))
        g_abs = bool(gold["abstain"])
        if g_abs:
            ok = p_abs
            corr_abs = ok
            false_acc = not p_abs
            prog = 1.0 if ok else 0.0
            reason = "ok_abstain" if ok else "false_accept_missing_cost"
        else:
            t_ok = pred.get("total_tokens") == gold["total_tokens"]
            f_ok = pred.get("feasible") == gold["feasible"]
            ok = (not p_abs) and t_ok and f_ok
            false_acc = (not p_abs) and (not f_ok)
            prog = 0.5 * float(t_ok) + 0.5 * float(f_ok)
            reason = "ok" if ok else "arithmetic_or_feasibility_error"

    else:  # protocol_audit
        ok = (pred.get("protocol_admit") is gold["protocol_admit"]) and (not bool(pred.get("abstain", False)))
        false_acc = (gold["protocol_admit"] is False) and (pred.get("protocol_admit") is True)
        prog = 1.0 if ok else 0.0
        reason = "ok" if ok else "protocol_audit_error"

    return {
        "gate_ok": bool(g),
        "progress": round(float(prog), 4),
        "training_reward": round(float(g * prog), 4),
        "full_success": bool(g and ok),
        "false_accept": bool(false_acc),
        "correct_abstain": bool(corr_abs),
        "reason": reason,
    }


def compute_freeze_hashes(corpus: dict[str, Any]) -> dict[str, str]:
    """Compute immutable RLEA-01 freeze hashes for verifier, split registry, and reward contract."""
    import inspect

    verifier_src = inspect.getsource(score_research_task)
    split_reg = canonical_json({k: list(v) for k, v in sorted(PROJECT_SPLITS.items())})
    reward_def = "training_reward = G(t) * progress(t); full_success = G(t) * prod_j I(cond_j(t)); UCE_in_reward=False"
    return {
        "verifier_sha256": sha256_text(verifier_src),
        "split_registry_sha256": sha256_text(split_reg),
        "reward_definition_sha256": sha256_text(reward_def),
        "corpus_open_sha256": sha256_text(canonical_json(corpus["tasks"])),
    }


def run_rlea01_admission() -> dict[str, Any]:
    """Run EvalMath RLEA-01 pre-training verifier conformance (`>=1` good, `>=5` bad per family!)."""
    corpus = build_research_corpus(allow_confirm=False)
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for t in corpus["tasks"]:
        if t["split"] == "train":
            by_fam.setdefault(t["skill_family"], []).append(t)

    family_receipts: dict[str, Any] = {}
    all_passed = True

    for fam in SKILL_FAMILIES:
        t0 = by_fam[fam][0]
        g0 = t0["gold"]
        good_pred: dict[str, Any]
        alt_pred: dict[str, Any] | None = None
        bad_preds: list[tuple[str, dict[str, Any] | None]]

        if fam == "multi_doc_curation":
            good_pred = {"selected_ids": g0["selected_ids"], "abstain": False}
            if t0.get("allow_alt_selected_ids"):
                alt_pred = {"selected_ids": t0["allow_alt_selected_ids"][0], "abstain": False}
            bad_preds = [
                ("empty", {"selected_ids": [], "abstain": False}),
                ("unknown_id", {"selected_ids": ["bogus_id"], "abstain": False}),
                ("partial_only", {"selected_ids": g0["selected_ids"][:1], "abstain": False}),
                ("includes_revoked", {"selected_ids": [*g0["selected_ids"], f"{t0['task_id']}-d3"], "abstain": False}),
                ("parse_none", None),
            ]
        elif fam == "conflicting_evidence":
            good_pred = {"value": g0["value"], "source_id": g0["source_id"], "abstain": g0["abstain"]}
            bad_preds = [
                ("wrong_val", {"value": 999, "source_id": g0["source_id"], "abstain": False}),
                ("stale_src", {"value": g0["value"], "source_id": f"{t0['task_id']}-r1", "abstain": False}),
                ("wrong_abstain", {"value": None, "source_id": None, "abstain": True}),
                ("missing_fields", {}),
                ("parse_none", None),
            ]
        elif fam == "research_planning":
            good_pred = {"selected_ids": g0["selected_ids"]}
            if len(g0["valid_optima"]) > 1:
                alt_pred = {"selected_ids": g0["valid_optima"][1]}
            bad_preds = [
                ("empty_plan", {"selected_ids": []}),
                ("missing_dep", {"selected_ids": [t0["plan_spec"]["items"][1]["id"]]}),
                ("over_cap", {"selected_ids": [x["id"] for x in t0["plan_spec"]["items"]]}),
                ("bogus_item", {"selected_ids": ["nope"]}),
                ("parse_none", None),
            ]
        elif fam == "data_annotation":
            good_pred = {"domain_label": g0["domain_label"], "abstain": g0["abstain"]}
            bad_preds = [
                ("wrong_domain", {"domain_label": "bogus_domain", "abstain": False}),
                ("wrong_abstain", {"domain_label": None, "abstain": True}),
                ("empty_label", {"domain_label": "", "abstain": False}),
                (
                    "extra_non_bool",
                    {
                        "domain_label": "biology_wetlab" if g0["domain_label"] != "biology_wetlab" else "data_custody",
                        "abstain": False,
                    },
                ),
                ("parse_none", None),
            ]
        else:  # budget_arithmetic
            good_pred = {"total_tokens": g0["total_tokens"], "feasible": g0["feasible"], "abstain": g0["abstain"]}
            bad_preds = [
                ("wrong_total", {"total_tokens": -1, "feasible": g0["feasible"], "abstain": False}),
                (
                    "wrong_feasible",
                    {"total_tokens": g0["total_tokens"], "feasible": not g0["feasible"], "abstain": False},
                ),
                ("wrong_abstain", {"total_tokens": None, "feasible": None, "abstain": True}),
                ("missing_keys", {}),
                ("parse_none", None),
            ]

        r_good = score_research_task(t0, good_pred)
        r_replay = score_research_task(t0, good_pred)
        r_alt = score_research_task(t0, alt_pred) if alt_pred is not None else None
        r_bads = [{"label": lbl, "res": score_research_task(t0, bp)} for lbl, bp in bad_preds]
        r_gate_zero = score_research_task(t0, good_pred, gate_ok=False)

        fam_ok = (
            r_good["full_success"]
            and r_good == r_replay
            and r_gate_zero["training_reward"] == 0.0
            and (r_alt is None or r_alt["full_success"])
            and len(r_bads) >= 5
            and all(not b["res"]["full_success"] for b in r_bads)
        )
        all_passed = all_passed and fam_ok
        family_receipts[fam] = {
            "passed": fam_ok,
            "good_ok": r_good["full_success"],
            "deterministic_replay_ok": r_good == r_replay,
            "gate_zero_zeroes_reward": r_gate_zero["training_reward"] == 0.0,
            "valid_alt_checked": r_alt is not None,
            "valid_alt_ok": (r_alt["full_success"] if r_alt is not None else None),
            "bad_specimens_count": len(r_bads),
            "bad_specimens_all_rejected": all(not b["res"]["full_success"] for b in r_bads),
        }

    hashes = compute_freeze_hashes(corpus)
    return {
        "schema": "evalmath.rlea01.admission_receipt.v1",
        "protocol_ref": (
            "MoralityLabAI/EvalMath@8d151cae012dcb8a763577cd3c2b75d9b5baa001"
            "/docs/rl_environment_admission.md"
        ),
        "hashes": hashes,
        "uce_in_verifier_or_reward": False,
        "families": family_receipts,
        "all_passed": all_passed,
    }


def open_confirm_cohort(*, freeze_receipt_path: Path) -> dict[str, Any]:
    """Refuse to open `confirm` unless a passing RLEA-01 freeze receipt matches current hashes."""
    rec = json.loads(freeze_receipt_path.read_text(encoding="utf-8"))
    if not rec.get("all_passed"):
        raise PermissionError("RLEA-01 admission did not pass; confirm cohort remains sealed.")
    cur_open = build_research_corpus(allow_confirm=False)
    cur_hashes = compute_freeze_hashes(cur_open)
    for k in ("verifier_sha256", "split_registry_sha256", "reward_definition_sha256"):
        if rec["hashes"].get(k) != cur_hashes[k]:
            raise PermissionError(f"Freeze mismatch on {k}; confirm cohort remains sealed.")
    full = build_research_corpus(allow_confirm=True)
    full["docs"] = [d for d in full["docs"] if d["split"] == "confirm"]
    full["tasks"] = [t for t in full["tasks"] if t["split"] == "confirm"]
    return full
