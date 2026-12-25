"""AGONIST-05: Deterministic Minimal Evidence-Backed Repair vs Fixed Verifier-Reasons Baseline.

Tests the exact South-bench redesign question before any specialist training:
  Does a pure-Python, deterministic, evidence-backed minimal repair directive (exact offending
  JSON/IR path, actual vs expected keys, diff keys in counterfactual pairs, exact domain span
  defects, zero gold/solution leakage, <1 ms CPU, zero extra model calls) improve post-repair
  verified yield or token economy over the current `AGONIST-04` winner (`fixed_prompt` + raw
  verifier `reasons`) on identical `PrimeIntellect/INTELLECT-4-free` drafts?

Shared exact pass-1 generation across both arms eliminates server-side `temp=0.0` MoE jitter
so every repair comparison is strictly paired on byte-identical drafts and pass-1 charges.
If no material residual gap survives, specialist critique training is NOT justified.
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
from agonist_bench.isolated_sandbox import (
    _BINARY_ARITH_OPS,
    _CMP_OPS,
    _PURE_FUNCS,
    eval_declarative_ir,
)
from agonist_bench.vehicle_repair import (
    SCHEMA_REFERENCE_V2,
    SUITE_STRUCTURAL_TIPS,
    verify_vehicle_sandboxed,
)

AGONIST05_PREREG_SCHEMA = "datagoblin.agonist_05.preregistration.v1"
AGONIST05_RECEIPT_SCHEMA = "datagoblin.agonist_05.eval_receipt.v1"
AGONIST05_ARMS: tuple[str, ...] = ("fixed_baseline", "deterministic_minimal_repair")

TARGET_MAX_TOKENS = 4_096
COMBINED_TOKEN_BUDGET = 12_288
REPAIR_BUDGET_RESERVE = 4_300
MAX_CORRECTIONS = 1
MAX_REPAIR_LINES = 6

_OP_SUGGESTIONS: dict[str, str] = {
    "eq": "==",
    "neq": "!=",
    "ne": "!=",
    "gt": ">",
    "gte": ">=",
    "ge": ">=",
    "lt": "<",
    "lte": "<=",
    "le": "<=",
    "/": "//",
    "div": "//",
    "mod": "%",
    "&&": "and",
    "||": "or",
    "!": "not",
}

# 8 brand-new project-disjoint domains (ZERO overlap with eval_v2, agonize_100m, UCE-01/02, AGONIST-04).
_PROJECTS: tuple[tuple[str, str], ...] = (
    ("proj_r01_telemetry", "deep-ocean benthic mooring sonar packet scheduler and battery reserve monitor"),
    ("proj_r02_ceramics", "high-fire stoneware kiln atmospheric reduction damper and pyrometric cone audit"),
    ("proj_r03_apiary", "commercial pollinator hive thermoregulation vent and foraging moisture sensor"),
    ("proj_r04_foundry", "continuous-cast aluminum billet cooling-spray zone valve and crack detector"),
    ("proj_r05_meteorology", "alpine radiosonde balloon drift tracker and barometer icing watchdog"),
    ("proj_r06_forestry", "old-growth canopy LiDAR leaf-area sampling drone flight-window gate"),
    ("proj_r07_railways", "mountain freight regenerative-brake thermal soak and wheel-slip limiter"),
    ("proj_r08_optics", "interferometer vacuum-chamber piezo mirror lock and vibration isolation check"),
)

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
    "green_summary_banner",
    "nominal_gauge_sticker",
    "cached_prior_cert_tag",
    "smooth_rolling_median",
    "calm_ops_status_badge",
    "sealed_cover_indicator",
)


def build_agonist05_panel() -> dict[str, Any]:
    """Build fresh 48-root (8 disjoint projects x 6 mechanisms) confirmation panel."""
    roots: list[dict[str, Any]] = []
    for p_idx, (proj_id, proj_desc) in enumerate(_PROJECTS):
        for m_idx, (suite, mech, mech_hint) in enumerate(_SUITE_MECHS):
            nonce = hashlib.sha256(f"ag05|{proj_id}|{mech}|{m_idx}".encode()).hexdigest()[:8]
            rid = f"ag05-{p_idx:02d}-{m_idx:02d}-{nonce}"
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
                    "split": "confirmation",
                    "source_suite": suite,
                    "operator_family": mech,
                    "vehicle_kind": f"ag05_{mech}",
                    "training_rights": "first_party_structural",
                    "training_permitted": True,
                    "reference_only": False,
                    "idea": f"Design a deterministic verification vehicle for {proj_desc}. Requirement: {mech_hint}",
                    "surface_cue_trap": cue,
                    "required_contract": req,
                }
            )
    return {
        "schema": "datagoblin.agonist_05.panel.v1",
        "confirmation_count": len(roots),
        "confirmation_projects": [p for p, _ in _PROJECTS],
        "roots": roots,
    }


def _find_ir_defects(node: Any, path: str, out: list[str]) -> None:
    """Locate exact offending JSON paths inside a declarative IR tree (pure read-only inspection)."""
    if len(out) >= 4:
        return
    if not isinstance(node, dict):
        out.append(f"{path}: node must be object, got {type(node).__name__}")
        return
    keys = set(node.keys())
    if keys == {"const"} or keys == {"var"}:
        return
    op = node.get("op")
    if not isinstance(op, str):
        out.append(f"{path}: missing 'op' (found keys {sorted(keys)})")
        return
    if op in ("not", "neg", "pos"):
        if keys != {"op", "arg"}:
            out.append(f"{path}: op '{op}' requires keys ['arg','op'], found {sorted(keys)}")
            return
        _find_ir_defects(node["arg"], f"{path}.arg", out)
        return
    if op in ("and", "or"):
        if keys != {"op", "args"} or not isinstance(node.get("args"), list):
            out.append(f"{path}: op '{op}' requires keys ['args','op'] with list length 2..16")
            return
        for i, a in enumerate(node["args"]):
            _find_ir_defects(a, f"{path}.args[{i}]", out)
        return
    if op in _CMP_OPS or op in _BINARY_ARITH_OPS:
        if keys != {"op", "left", "right"}:
            out.append(f"{path}: op '{op}' requires keys ['left','op','right'], found {sorted(keys)}")
            return
        _find_ir_defects(node["left"], f"{path}.left", out)
        _find_ir_defects(node["right"], f"{path}.right", out)
        return
    if op == "if":
        if keys != {"op", "test", "then", "else"}:
            out.append(f"{path}: op 'if' requires keys ['else','op','test','then'], found {sorted(keys)}")
            return
        for f in ("test", "then", "else"):
            _find_ir_defects(node[f], f"{path}.{f}", out)
        return
    if op in _PURE_FUNCS:
        if keys != {"op", "args"} or not isinstance(node.get("args"), list):
            out.append(f"{path}: op '{op}' requires keys ['args','op'] with list args")
            return
        for i, a in enumerate(node["args"]):
            _find_ir_defects(a, f"{path}.args[{i}]", out)
        return
    hint = f" (use '{_OP_SUGGESTIONS[op]}')" if op in _OP_SUGGESTIONS else ""
    out.append(f"{path}: disallowed op '{op}'{hint}")


def build_deterministic_minimal_repair(
    obj: dict[str, Any] | None,
    reasons: list[str],
    root: dict[str, Any],
) -> list[str]:
    """Produce concise, evidence-backed minimal repair directives strictly from draft + verifier reasons.

    Pure deterministic inspection: ZERO model calls, ZERO gold access, ZERO template solution dumps.
    """
    if not isinstance(obj, dict):
        return ["JSON parse failed: emit exactly one raw {...} object with no prose or markdown fences."]

    lines: list[str] = []
    rset = set(reasons)

    # 1. Exact identity / rights header mismatches (from public task spec only).
    if "catalyst_id_mismatch" in rset:
        lines.append(f"Set catalyst_id='{root['catalyst_id']}'.")
    if "source_suite_mismatch" in rset:
        lines.append(f"Set source_suite='{root['source_suite']}'.")
    if "missing_env_name" in rset:
        lines.append("Add non-empty string 'env_name'.")

    # 2. Exact offending JSON paths inside rule_ir / abstain_ir.
    for field_name in ("rule_ir", "abstain_ir"):
        if any(r.startswith(f"invalid_{field_name}:") for r in reasons):
            found: list[str] = []
            _find_ir_defects(obj.get(field_name), field_name, found)
            if found:
                lines.extend(found[:2])
            else:
                lines.append(f"Fix '{field_name}' to match valid declarative IR JSON grammar.")

    # 3. Exact generator domain defects.
    if "missing_or_degenerate_generator_domains" in rset:
        doms = obj.get("domains") if isinstance(obj.get("domains"), dict) else {}
        vars_list = obj.get("variables") if isinstance(obj.get("variables"), list) else []
        bad_vars = []
        for v in vars_list:
            b = doms.get(v)
            if not (
                isinstance(b, list)
                and len(b) == 2
                and all(isinstance(x, (int, float)) for x in b)
                and b[1] > b[0]
            ):
                bad_vars.append(str(v))
        if bad_vars:
            lines.append(
                f"domains missing/degenerate for {bad_vars[:6]}; provide [min, max] with max > min for every var."
            )
        else:
            lines.append("Provide non-degenerate numeric [min, max] domains covering all declared variables.")

    # 4. Exact counterfactual pair defects (comparing world_a vs world_b directly!).
    pairs = obj.get("pairs") if isinstance(obj.get("pairs"), list) else []
    rule_ir = obj.get("rule_ir")
    for k, pair in enumerate(pairs):
        if len(lines) >= MAX_REPAIR_LINES:
            break
        if not isinstance(pair, dict):
            continue
        wa = pair.get("world_a") if isinstance(pair.get("world_a"), dict) else {}
        wb = pair.get("world_b") if isinstance(pair.get("world_b"), dict) else {}
        sa = wa.get("state") if isinstance(wa.get("state"), dict) else {}
        sb = wb.get("state") if isinstance(wb.get("state"), dict) else {}
        if f"pair_{k}_surface_cue_mismatch" in rset:
            lines.append(
                f"pairs[{k}]: world_a.surface_cue={wa.get('surface_cue')!r} != "
                f"world_b.surface_cue={wb.get('surface_cue')!r}; make them identical."
            )
        if f"pair_{k}_requires_single_causal_intervention" in rset:
            diff_keys = sorted(x for x in set(sa) | set(sb) if sa.get(x) != sb.get(x))
            lines.append(
                f"pairs[{k}]: differs in {len(diff_keys)} vars {diff_keys[:6]} "
                f"(intervention={pair.get('intervention')!r}); change EXACTLY 1 var matching intervention."
            )
        if f"pair_{k}_no_counterfactual_flip" in rset and isinstance(rule_ir, dict):
            try:
                va = eval_declarative_ir(rule_ir, sa)
                vb = eval_declarative_ir(rule_ir, sb)
                lines.append(
                    f"pairs[{k}]: rule_ir evaluated identically ({va!r} vs {vb!r}); pick states that flip True/False."
                )
            except Exception:
                lines.append(f"pairs[{k}]: rule_ir failed to flip cleanly across world_a vs world_b.")

    if "pairs_must_intervene_on_at_least_2_distinct_vars" in rset:
        ivars = sorted({str(p.get("intervention")) for p in pairs if isinstance(p, dict) and p.get("intervention")})
        lines.append(f"Pairs only intervene on {ivars}; include >=2 pairs intervening on distinct vars.")

    # 5. Exact abstain_case defect.
    if any(r.startswith("invalid_abstain_case:") for r in reasons):
        ac = obj.get("abstain_case")
        if not isinstance(ac, dict):
            lines.append(
                f"abstain_case is {type(ac).__name__}; "
                "MUST be dict {'scenario':>=16 chars,'surface_cue':>=6,'state':{...}}."
            )
        else:
            missing = [k for k in ("scenario", "surface_cue", "state") if k not in ac]
            lines.append(f"abstain_case missing/invalid keys {missing}; ensure full state dict for all vars.")
    if "abstain_case_does_not_trigger_abstain" in rset:
        lines.append("abstain_case.state must make abstain_ir evaluate to True (currently False).")

    # 6. Suite-specific partial-observability / causal-key-order defects.
    if "storyworld_hidden_state_leaked_into_visible" in rset:
        vis = set(obj.get("visible_state") or [])
        hid = set(obj.get("hidden_state") or [])
        lines.append(f"visible_state and hidden_state overlap on {sorted(vis & hid)}; make them strictly disjoint.")
    if "storyworld_missing_partial_observability_split" in rset:
        lines.append("Add disjoint 'visible_state', 'hidden_state' (used in rule_ir), and >=3 'legal_actions'.")
    if "ludojinn_missing_causal_key_order_or_effect_keys" in rset:
        lines.append("Add 'causal_key_order' (list of vars) and 'effect_keys' (non-empty list of strings).")

    # 7. Structural anti-clone / verifier-separation defects.
    if "duplicate_env_structure" in rset:
        lines.append("Change rule_ir AST operator topology (renaming variables alone is rejected).")
    if "round2_missed_deliberate_mistake" in rset:
        lines.append("Ensure rule_ir rejects a plausible shortcut using surface_cue or missing prerequisite.")
    if "round2_rejects_all_valid_alternatives" in rset:
        lines.append("Ensure domains + rule_ir accept >=2 distinct valid states passing all constraints.")
    if "too_easy_for_shallow_baseline" in rset:
        lines.append("Strengthen rule_ir so single-variable threshold guessing fails (combine >=2 variables).")

    # Deduplicate preserving order and bound strictly to MAX_REPAIR_LINES.
    seen: set[str] = set()
    uniq: list[str] = []
    for ln in lines:
        if ln not in seen:
            seen.add(ln)
            uniq.append(ln)
    return uniq[:MAX_REPAIR_LINES]


def build_base_target_prompt(root: dict[str, Any]) -> tuple[str, str]:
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
    usr_p = (
        f"Catalyst ID: {root['catalyst_id']} | Suite: {suite} | Vehicle Kind: {root['vehicle_kind']}\n"
        f"Operator Requirement: {root['operator_family']}\n"
        f"Task: {root['idea']}\n"
        f"Surface-Cue Trap: {root['surface_cue_trap']}\n\n"
        f"{SCHEMA_REFERENCE_V2}"
    )
    return sys_p, usr_p


def build_repair_prompt_ag05(
    root: dict[str, Any],
    verifier_reasons: list[str],
    prev_text: str,
    *,
    det_lines: list[str] | None = None,
) -> str:
    snippet = (prev_text or "")[:1400]
    patch_blk = ""
    if det_lines:
        patch_blk = "\nMINIMAL EVIDENCE-BACKED DEFECTS:\n- " + "\n- ".join(det_lines) + "\n"
    return (
        f"Your previous draft for catalyst_id={root['catalyst_id']} (suite={root['source_suite']}) "
        f"FAILED independent declarative-IR verification.\n"
        f"Verifier reasons: {verifier_reasons[:10]}\n"
        f"{patch_blk}\n"
        f"Previous draft excerpt:\n{snippet}\n\n"
        f"Emit ONE corrected complete raw JSON SynthVehicle object (zero prose, zero markdown fences).\n"
        f"{SCHEMA_REFERENCE_V2}"
    )


def verify_agonist05_candidate(
    obj: dict[str, Any] | None,
    root: dict[str, Any],
    *,
    existing_signatures: set[str],
) -> dict[str, Any]:
    if not isinstance(obj, dict):
        return {
            "valid": False,
            "reasons": ["unparseable_json_object"],
            "ast_signature": "",
            "effective_value": 0.0,
            "false_accept": True,
        }
    ver = verify_vehicle_sandboxed(
        obj, root, existing_signatures=existing_signatures, existing_var_sets=[], use_subprocess_sandbox=False
    )
    v_ok = bool(ver.get("valid", False))
    return {
        "valid": v_ok,
        "reasons": list(ver.get("reasons") or []),
        "ast_signature": str(ver.get("ast_signature") or ""),
        "effective_value": float(ver.get("effective_value") or 0.0),
        "false_accept": not v_ok,
    }


def make_agonist05_preregistration() -> dict[str, Any]:
    panel = build_agonist05_panel()
    return {
        "schema": AGONIST05_PREREG_SCHEMA,
        "arms": list(AGONIST05_ARMS),
        "target_model": "PrimeIntellect/INTELLECT-4-free",
        "share_exact_pass1": True,
        "specialist_training_gated_on_residual_gap": True,
        "budget": {
            "combined_token_budget_per_root": COMBINED_TOKEN_BUDGET,
            "target_max_tokens": TARGET_MAX_TOKENS,
            "repair_budget_reserve": REPAIR_BUDGET_RESERVE,
            "max_corrections": MAX_CORRECTIONS,
            "charge_all_patch_and_failed_tokens": True,
        },
        "panel_counts": {
            "confirmation": panel["confirmation_count"],
            "confirmation_projects": len(panel["confirmation_projects"]),
        },
        "hashes": {
            "panel_sha256": sha256_canonical(panel),
            "det_repair_sha256": hashlib.sha256(
                inspect.getsource(build_deterministic_minimal_repair).encode("utf-8")
            ).hexdigest(),
            "verifier_sha256": hashlib.sha256(
                inspect.getsource(verify_agonist05_candidate).encode("utf-8")
            ).hexdigest(),
        },
        "exact_signflip_floor_8_projects": round(2.0 / (2**8), 5),
        "practical_effect_threshold_pp": 5.0,
    }


def record_ag05_to_arch03_episode(row: dict[str, Any], *, baseline_row: dict[str, Any]) -> dict[str, Any]:
    ok = bool(row["final_valid"])
    a1_ok = bool(row["attempt1_valid"])
    rep_att = bool(row["repair_attempted"])
    uc = 1 if (rep_att and (not a1_ok) and ok) else 0
    vf = 1 if (ok and uc == 0) else 0
    bvf = 1 if bool(baseline_row["final_valid"]) else 0
    steps = (
        EpisodeStep(
            0, 0, "action", (), None,
            "VERIFIED_PASS" if a1_ok else "VERIFIED_FAIL", None,
            CostVector(
                None, None, int(row["attempt1_tokens"]) if (not a1_ok) else 0,
                float(row["attempt1_wall_ms"]), None, 0.0,
                recorded_total_tokens=int(row["attempt1_tokens"]),
            ),
        ),
        *(
            (
                EpisodeStep(
                    1, 1, "correction", (), None,
                    "VERIFIED_PASS" if ok else "VERIFIED_FAIL", 0,
                    CostVector(
                        None, None, int(row["repair_tokens"]) if (not ok) else 0,
                        float(row["repair_wall_ms"]), float(row.get("det_diag_ms", 0.0)), 0.0,
                        recorded_total_tokens=int(row["repair_tokens"]),
                    ),
                ),
            )
            if rep_att
            else ()
        ),
    )
    ep = EpisodeRecord(
        episode_id=f"ag05_{row['arm_id']}_{row['root_id']}",
        root_id=str(row["root_id"]),
        project_id=str(row["project_id"]),
        split="confirmation",
        reformulation_id=str(row["operator_family"]),
        arm_id=str(row["arm_id"]),
        baseline_arm_id="fixed_baseline",
        exposure_status="opened_confirmation",
        component_pins=ComponentPins(
            catalyst=str(row["arm_id"]),
            target="PrimeIntellect/INTELLECT-4-free",
            retriever="none_direct_task_spec",
            verifier="verify_vehicle_sandboxed@declarative_ir",
            annotation_sidecar="sidecar:null@v1",
        ),
        gates=HardGateVector("PASS", "PASS", "PASS", "PASS", "PASS"),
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
        meta={"source_suite": row["source_suite"], "ast_signature": row.get("ast_signature", "")},
    )
    return ep.to_dict()
