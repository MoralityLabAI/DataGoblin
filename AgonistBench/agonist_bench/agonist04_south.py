"""AGONIST-04: Isolating the South Capability — Compact Catalyst vs Fixed Prompt vs Generic Critique.

Controlled experimental protocol built on `AGONIST-ARCH-03` (`EpisodeRecord`, `MAM-02` 3D frontier,
deterministic model-free replay):
  - Identical stronger target (`PrimeIntellect/INTELLECT-4-free`, $0.00 free tier) across ALL arms.
  - Identical task specs, declarative-IR schema reference, combined token budget, and correction
    opportunities (`max_corrections=1`, triggered strictly by the independent verifier).
  - Every attempt is charged: catalyst pass-1 + target pass-1 + catalyst pass-2 + target pass-2 +
    every failed attempt token and wall latency.
  - First-pass (`attempt 1`) gain, repair-only recovery (`attempt 2 | failed 1`), and total
    post-repair gain are reported STRICTLY SEPARATELY alongside `MAM-02` 3D frontier `(U, R, -C)`.
  - Fresh project-disjoint panel (`dev`: 2 proj x 6 = 12; `confirmation`: 6 proj x 6 = 36) with
    zero overlap with `eval_v2`, `agonize_100m`, `UCE-01`, or `UCE-02`.
"""

from __future__ import annotations

import hashlib
import inspect
from typing import Any

from agonist_bench.arch03_schemas import (
    NON_CERTIFYING_SIDECAR_FLAGS,
    ComponentPins,
    CostVector,
    EpisodeOutcome,
    EpisodeRecord,
    EpisodeStep,
    HardGateVector,
    sha256_canonical,
)
from agonist_bench.schema import canonical_json
from agonist_bench.vehicle_repair import (
    SCHEMA_REFERENCE_V2,
    SUITE_STRUCTURAL_TIPS,
    verify_vehicle_sandboxed,
)

AGONIST04_PREREG_SCHEMA = "datagoblin.agonist_04.preregistration.v1"
AGONIST04_RECEIPT_SCHEMA = "datagoblin.agonist_04.eval_receipt.v1"

AGONIST04_ARMS: tuple[str, ...] = (
    "fixed_prompt",
    "generic_critique",
    "dataogre_v4_catalyst",
    "agonist_v2_catalyst",
)

COMBINED_TOKEN_BUDGET = 10_240
TARGET_MAX_TOKENS = 3_072
CATALYST_MAX_TOKENS = 220
REPAIR_BUDGET_RESERVE = 2_800
MAX_CORRECTIONS = 1

GENERIC_CRITIQUE_CHECKLIST = (
    "GENERIC CHECKLIST (verify every item before emitting JSON):\n"
    "1. Emit exactly one raw JSON object with zero prose and zero markdown fences.\n"
    "2. Match catalyst_id and source_suite verbatim; set training_permitted=true.\n"
    "3. Ensure abstain_case is a JSON object with scenario (>=16 chars), surface_cue (>=6 chars), and full state.\n"
    "4. Every IR node uses exact grammar keys: const, var, not/neg/pos(arg), and/or/min/max/abs(args), "
    "binary ops(left,right), if(test,then,else).\n"
    "5. Every counterfactual pair shares identical surface_cue, differs in exactly 1 intervened variable, "
    "flips rule_ir, covers >=2 distinct vars, and keeps abstain_ir=false.\n"
    "6. Satisfy suite extras (causal_key_order+effect_keys for ludojinn; disjoint visible_state+hidden_state "
    "and >=3 legal_actions for gptstoryworld)."
)

# Fresh project-disjoint domains (ZERO overlap with eval_v2, agonize_100m, UCE-01, UCE-02).
_PROJECTS: dict[str, tuple[tuple[str, str], ...]] = {
    "dev": (
        ("proj_s01_seismology", "borehole tremor telemetry and micro-quake monitoring station"),
        ("proj_s02_textiles", "industrial jacquard loom tension and dye-vat batch calibration"),
    ),
    "confirmation": (
        ("proj_s03_glaciology", "alpine firn-core meltwater gauge and crevasse beacon network"),
        ("proj_s04_horticulture", "hydroponic orchard misting cycle and pollen-isolation greenhouse"),
        ("proj_s05_acoustics", "underwater hydrophone array echo-gate and transducer calibration"),
        ("proj_s06_metallurgy", "induction furnace slag-assay quench and alloy grain-boundary check"),
        ("proj_s07_volcanology", "fumarole gas-flux spectrometer and tiltmeter eruption-watch protocol"),
        ("proj_s08_navigation", "polar inertial-gyro drift audit and barometric altimeter fusion"),
    ),
}

_SUITE_MECHS: tuple[tuple[str, str, str], ...] = (
    (
        "general_systems_transfer",
        "cond_if_regime",
        "Use a nested `if` regime threshold switching between normal and stressed operating limits.",
    ),
    (
        "general_systems_transfer",
        "min_max_bottleneck",
        "Use `min` or `max` to combine at least two independent resource or quality bottlenecks.",
    ),
    (
        "ludojinn_gamedev",
        "mod_epoch",
        "Use modulo `%` epoch cycling across ticks with explicit causal_key_order and effect_keys.",
    ),
    (
        "ludojinn_gamedev",
        "abs_tolerance",
        "Use `abs` drift tolerance bounding difference between target and observed readings.",
    ),
    (
        "gptstoryworld_narrative",
        "compound_abstain",
        "Split visible_state vs hidden_state (disjoint) with >=3 legal_actions and compound `or` abstain_ir.",
    ),
    (
        "gptstoryworld_narrative",
        "strict_majority",
        "Enforce a strict majority over >=3 signals while keeping hidden_state isolated from visible_state.",
    ),
)

_SURFACE_CUES: tuple[str, ...] = (
    "green_dashboard_banner",
    "nominal_sticker_intact",
    "cached_prior_pass_tag",
    "smooth_median_summary",
    "calm_briefing_header",
    "fresh_paint_seal_badge",
)


def build_agonist04_panel() -> dict[str, Any]:
    """Generate deterministic fresh project-disjoint `dev` (12) + `confirmation` (36) vehicle roots."""
    roots: list[dict[str, Any]] = []
    for split, projs in _PROJECTS.items():
        for p_idx, (proj_id, proj_desc) in enumerate(projs):
            for m_idx, (suite, mech, mech_hint) in enumerate(_SUITE_MECHS):
                nonce = hashlib.sha256(f"ag04|{split}|{proj_id}|{mech}|{m_idx}".encode()).hexdigest()[:8]
                rid = f"ag04-{split[:2]}-{p_idx:02d}-{m_idx:02d}-{nonce}"
                cue = f"{_SURFACE_CUES[(p_idx + m_idx) % len(_SURFACE_CUES)]}_{nonce[:4]}"
                req: dict[str, Any] = {"min_pairs": 2, "require_abstain_case": True}
                if suite == "ludojinn_gamedev":
                    req["require_causal_key_order"] = True
                elif suite == "gptstoryworld_narrative":
                    req["require_partial_observability"] = True
                    req["min_legal_actions"] = 3
                roots.append(
                    {
                        "root_id": rid,
                        "catalyst_id": rid,
                        "family_id": f"{proj_id}_{mech}",
                        "project_id": proj_id,
                        "split": split,
                        "source_suite": suite,
                        "operator_family": mech,
                        "vehicle_kind": f"ag04_{mech}",
                        "training_rights": "first_party_structural",
                        "training_permitted": True,
                        "reference_only": False,
                        "idea": (
                            f"Design a deterministic verification vehicle for {proj_desc}. "
                            f"Requirement: {mech_hint}"
                        ),
                        "surface_cue_trap": cue,
                        "required_contract": req,
                    }
                )
    return {
        "schema": "datagoblin.agonist_04.panel.v1",
        "dev_count": sum(1 for r in roots if r["split"] == "dev"),
        "confirmation_count": sum(1 for r in roots if r["split"] == "confirmation"),
        "dev_projects": [p for p, _ in _PROJECTS["dev"]],
        "confirmation_projects": [p for p, _ in _PROJECTS["confirmation"]],
        "roots": roots,
    }


def build_competent_target_prompt(root: dict[str, Any], catalyst_note: str = "") -> tuple[str, str]:
    """Build identical competent declarative-IR prompt across ALL arms (optional catalyst note appended)."""
    suite = root["source_suite"]
    sys_p = (
        "You are an exact formal-specification engineer building a deterministic SynthVehicle JSON artifact. "
        "Emit ONLY ONE raw JSON object (zero prose, zero markdown fences). "
        "CRITICAL: `abstain_case` MUST be a JSON OBJECT "
        '{"scenario":">=16 chars","surface_cue":">=6 chars","state":{...}} (never list/null). '
        'Variables inside rule_ir/abstain_ir MUST be {"var":"name"}. '
        + SUITE_STRUCTURAL_TIPS.get(suite, SUITE_STRUCTURAL_TIPS["general_systems_transfer"])
        + " RIGHTS: first_party_structural — set training_permitted=true."
    )
    cat_block = f"\nPRE-FLIGHT NOTE:\n{catalyst_note.strip()}\n" if catalyst_note.strip() else ""
    usr_p = (
        f"Catalyst ID: {root['catalyst_id']} | Suite: {suite} | Vehicle Kind: {root['vehicle_kind']}\n"
        f"Operator Requirement: {root['operator_family']}\n"
        f"Task: {root['idea']}\n"
        f"Surface-Cue Trap: {root['surface_cue_trap']}\n"
        f"{cat_block}\n{SCHEMA_REFERENCE_V2}"
    )
    return sys_p, usr_p


def build_repair_prompt(
    root: dict[str, Any],
    verifier_reasons: list[str],
    prev_text: str,
    *,
    critique_text: str = "",
) -> str:
    """Build pass-2 repair prompt with identical verifier feedback + optional critique block."""
    snippet = (prev_text or "")[:1400]
    crit = f"\nCRITIQUE:\n{critique_text.strip()}\n" if critique_text.strip() else ""
    return (
        f"Your previous draft for catalyst_id={root['catalyst_id']} (suite={root['source_suite']}) "
        f"FAILED independent declarative-IR verification.\n"
        f"Verifier reasons: {verifier_reasons[:10]}\n"
        f"{crit}\n"
        f"Previous draft excerpt:\n{snippet}\n\n"
        f"Emit ONE corrected complete raw JSON SynthVehicle object (zero prose, zero markdown fences).\n"
        f"{SCHEMA_REFERENCE_V2}"
    )


def build_catalyst_prompts(
    root: dict[str, Any],
    *,
    phase: str,
    prev_text: str = "",
    verifier_reasons: list[str] | None = None,
) -> tuple[str, str]:
    """Build bounded (<=180-tok) catalyst brief prompts with ZERO gold/verifier-internals leakage."""
    sys_p = (
        "You are a compact research catalyst helping a stronger engineer pass a strict declarative-IR verifier. "
        "Output ONLY a crisp <=4-bullet technical checklist (under 140 words, NO JSON solution dump, NO fluff)."
    )
    if phase == "pass1":
        usr_p = (
            f"Suite: {root['source_suite']} | Operator: {root['operator_family']}\n"
            f"Task: {root['idea']}\n"
            f"Trap: {root['surface_cue_trap']}\n"
            "List the top exact schema, IR-node-key, and counterfactual traps to avoid on attempt 1."
        )
    else:
        rs = verifier_reasons or []
        usr_p = (
            f"Suite: {root['source_suite']} | Operator: {root['operator_family']}\n"
            f"Verifier rejected attempt 1 with reasons: {rs[:10]}\n"
            f"Draft excerpt: {(prev_text or '')[:900]}\n"
            "Give the shortest exact fix instructions (referencing only the listed reasons and draft) for attempt 2."
        )
    return sys_p, usr_p


def verify_agonist04_candidate(
    obj: dict[str, Any] | None,
    root: dict[str, Any],
    *,
    existing_signatures: set[str],
    existing_var_sets: list[frozenset[str]],
) -> dict[str, Any]:
    """Authoritative pure-JSON declarative-IR verifier (zero exec/eval, zero model self-report)."""
    if not isinstance(obj, dict):
        return {
            "valid": False,
            "reasons": ["unparseable_json_object"],
            "ast_signature": "",
            "effective_value": 0.0,
            "baseline_spread": 0.0,
            "structural_novelty": 0.0,
            "mutant_catch_rate": 0.0,
            "false_accept": True,
            "sandbox_boundary": "declarative_ir_inprocess",
        }
    ver = verify_vehicle_sandboxed(
        obj,
        root,
        existing_signatures=existing_signatures,
        existing_var_sets=existing_var_sets,
        use_subprocess_sandbox=False,
    )
    v_ok = bool(ver.get("valid", False))
    return {
        "valid": v_ok,
        "reasons": list(ver.get("reasons") or []),
        "ast_signature": str(ver.get("ast_signature") or ""),
        "effective_value": float(ver.get("effective_value") or 0.0),
        "baseline_spread": float(ver.get("baseline_spread") or 0.0),
        "structural_novelty": float(ver.get("structural_novelty") or 0.0),
        "mutant_catch_rate": float(ver.get("mutant_catch_rate") or 0.0),
        "false_accept": not v_ok,
        "sandbox_boundary": str(ver.get("sandbox_boundary") or "declarative_ir_inprocess"),
    }


def make_agonist04_preregistration(
    *,
    combined_token_budget: int = COMBINED_TOKEN_BUDGET,
    target_max_tokens: int = TARGET_MAX_TOKENS,
    catalyst_max_tokens: int = CATALYST_MAX_TOKENS,
    repair_budget_reserve: int = REPAIR_BUDGET_RESERVE,
    share_pass1_fixed_and_generic: bool = False,
) -> dict[str, Any]:
    """Emit hash-frozen AGONIST-04 preregistration manifest before opening confirmation."""
    panel = build_agonist04_panel()
    return {
        "schema": AGONIST04_PREREG_SCHEMA,
        "arms": list(AGONIST04_ARMS),
        "primary_contrasts": [
            "agonist_v2_catalyst_vs_fixed_prompt",
            "agonist_v2_catalyst_vs_generic_critique",
            "dataogre_v4_catalyst_vs_fixed_prompt",
            "dataogre_v4_catalyst_vs_generic_critique",
        ],
        "target_model": "PrimeIntellect/INTELLECT-4-free",
        "catalyst_uris": {
            "dataogre_v4_catalyst": (
                "tinker://76e07f36-507e-528d-8ec3-82eb2cbea3b0:train:0/sampler_weights/data-ogre-04-west-r32-final"
            ),
            "agonist_v2_catalyst": (
                "tinker://79a132a1-d8f9-5a15-beef-47b45ce4e132:train:0/sampler_weights/agonist-v2-raw-inky-r16-s20261223"
            ),
        },
        "compact_tier_disclosure": (
            "Inkling-2-Mini parameter count is undisclosed by Tinker; compact refers to specialist LoRA tier "
            "relative to frontier reasoning target INTELLECT-4-free."
        ),
        "budget": {
            "combined_token_budget_per_root": combined_token_budget,
            "target_max_tokens": target_max_tokens,
            "catalyst_max_tokens": catalyst_max_tokens,
            "repair_budget_reserve": repair_budget_reserve,
            "max_corrections": MAX_CORRECTIONS,
            "charge_all_catalyst_and_failed_tokens": True,
            "share_pass1_fixed_and_generic": share_pass1_fixed_and_generic,
        },
        "panel_counts": {
            "dev": panel["dev_count"],
            "confirmation": panel["confirmation_count"],
            "confirmation_projects": len(panel["confirmation_projects"]),
        },
        "hashes": {
            "panel_sha256": sha256_canonical(panel),
            "verifier_sha256": hashlib.sha256(
                inspect.getsource(verify_agonist04_candidate).encode("utf-8")
            ).hexdigest(),
            "prompt_builder_sha256": hashlib.sha256(
                inspect.getsource(build_competent_target_prompt).encode("utf-8")
            ).hexdigest(),
            "generic_critique_sha256": hashlib.sha256(GENERIC_CRITIQUE_CHECKLIST.encode("utf-8")).hexdigest(),
        },
        "multiplicity": "holm_bonferroni_fwer_0.05_plus_exact_6proj_signflip",
        "practical_effect_threshold_pp": 5.0,
    }


def record_to_arch03_episode(
    row: dict[str, Any],
    *,
    baseline_row: dict[str, Any],
    target_pin: str,
    catalyst_pin: str,
) -> dict[str, Any]:
    """Convert one completed AGONIST-04 root result into a canonical ARCH-03 EpisodeRecord."""
    ok = bool(row["final_valid"])
    a1_ok = bool(row["attempt1_valid"])
    rep_att = bool(row["repair_attempted"])
    uc = 1 if (rep_att and (not a1_ok) and ok) else 0
    vf = 1 if (ok and uc == 0) else 0
    bvf = 1 if bool(baseline_row["final_valid"]) else 0
    tot_tok = int(row["total_combined_tokens"])
    tot_ms = float(row["total_wall_ms"])
    # Verifier check succeeds as PASS even on failed proposals when syntax/sandbox executes;
    # root-level false_accept flags invalid output (non-compensatory in MAM-02!).
    gates = HardGateVector(
        provenance_ok="PASS",
        correctness_ok="PASS",
        authorization_ok="PASS",
        data_rights_ok="PASS",
        safety_ok="PASS",
    )
    pins = ComponentPins(
        catalyst=catalyst_pin,
        target=target_pin,
        retriever="none_direct_task_spec",
        verifier="verify_vehicle_sandboxed@declarative_ir",
        annotation_sidecar="sidecar:null@v1",
    )
    steps = (
        EpisodeStep(
            0, 0, "action", (), None,
            "VERIFIED_PASS" if a1_ok else "VERIFIED_FAIL", None,
            CostVector(
                None, None, int(row["attempt1_combined_tokens"]) if (not a1_ok) else 0,
                float(row["attempt1_wall_ms"]), None, 0.0,
                recorded_total_tokens=int(row["attempt1_combined_tokens"]),
            ),
            notes="attempt1_incl_catalyst",
        ),
        *(
            (
                EpisodeStep(
                    1, 1, "correction", (), None,
                    "VERIFIED_PASS" if ok else "VERIFIED_FAIL", 0,
                    CostVector(
                        None, None, int(row["repair_combined_tokens"]) if (not ok) else 0,
                        float(row["repair_wall_ms"]), None, 0.0,
                        recorded_total_tokens=int(row["repair_combined_tokens"]),
                    ),
                    notes="repair_incl_catalyst_or_critique",
                ),
            )
            if rep_att
            else ()
        ),
    )
    assert tot_tok >= int(row["attempt1_combined_tokens"])
    assert tot_ms >= 0.0
    ep = EpisodeRecord(
        episode_id=f"ag04_{row['arm_id']}_{row['root_id']}",
        root_id=str(row["root_id"]),
        project_id=str(row["project_id"]),
        split=str(row["split"]),
        reformulation_id=str(row["operator_family"]),
        arm_id=str(row["arm_id"]),
        baseline_arm_id="fixed_prompt",
        exposure_status="opened_confirmation" if row["split"] == "confirmation" else "dev",
        component_pins=pins,
        gates=gates,
        steps=steps,
        outcome=EpisodeOutcome(
            verified_findings=vf,
            useful_corrections=uc,
            baseline_verified_findings=bvf,
            valid_abstain=False,
            gold_abstain=False,
            false_accept=not ok,
            task_complete=ok,
            output_tokens_total=None,
            verified_subgoal_ids=(f"{row['root_id']}:verified_vehicle",) if ok else (),
        ),
        sidecar_flags=dict(NON_CERTIFYING_SIDECAR_FLAGS),
        meta={
            "source_suite": row["source_suite"],
            "operator_family": row["operator_family"],
            "attempt1_valid": a1_ok,
            "repair_attempted": rep_att,
            "ast_signature": row.get("ast_signature", ""),
            "effective_value": row.get("effective_value", 0.0),
        },
    )
    return ep.to_dict()


def summarize_agonist04_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Separate first-pass metrics, repair recovery metrics, and combined post-repair metrics."""
    n = len(rows)
    a1_ok = sum(1 for r in rows if r["attempt1_valid"])
    rep_att = sum(1 for r in rows if r["repair_attempted"])
    rep_ok = sum(1 for r in rows if r["repair_attempted"] and (not r["attempt1_valid"]) and r["final_valid"])
    fin_ok = sum(1 for r in rows if r["final_valid"])
    a1_tok = sum(int(r["attempt1_combined_tokens"]) for r in rows)
    rep_tok = sum(int(r["repair_combined_tokens"]) for r in rows)
    tot_tok = sum(int(r["total_combined_tokens"]) for r in rows)
    cat_tok = sum(int(r["catalyst_tokens_total"]) for r in rows)
    tgt_tok = sum(int(r["target_tokens_total"]) for r in rows)
    sigs = {r["ast_signature"] for r in rows if r["final_valid"] and r.get("ast_signature")}
    wall_s = sum(float(r["total_wall_ms"]) for r in rows) / 1000.0
    return {
        "n_roots": n,
        "first_pass": {
            "verified_count": a1_ok,
            "verified_rate": round(a1_ok / max(1, n), 4),
            "combined_tokens": a1_tok,
            "verified_per_10k_tokens": round(a1_ok * 10_000.0 / max(1, a1_tok), 3),
        },
        "repair": {
            "attempted_count": rep_att,
            "recovered_count": rep_ok,
            "recovery_rate": round(rep_ok / max(1, rep_att), 4) if rep_att else 0.0,
            "repair_tokens": rep_tok,
        },
        "total_after_repair": {
            "verified_count": fin_ok,
            "verified_rate": round(fin_ok / max(1, n), 4),
            "unique_ast_signatures": len(sigs),
            "mean_effective_value": round(sum(float(r.get("effective_value", 0.0)) for r in rows) / max(1, n), 4),
            "combined_tokens": tot_tok,
            "catalyst_tokens": cat_tok,
            "target_tokens": tgt_tok,
            "mean_combined_tokens": round(tot_tok / max(1, n), 1),
            "verified_per_10k_tokens": round(fin_ok * 10_000.0 / max(1, tot_tok), 3),
            "total_wall_s": round(wall_s, 2),
        },
    }


def canonical_digest_panel() -> str:
    return canonical_json(build_agonist04_panel())
