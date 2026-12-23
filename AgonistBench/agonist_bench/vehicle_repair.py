"""Canonical Round-2 Declarative-IR Vehicle Repair Taxonomy & Topology Anti-Clone Hints.

Fixes the `duplicate_env_structure` routing gap discovered in the first AgonOrc x Inky run:
- `duplicate_env_structure` now maps deterministically to `dedup_ir` (ahead of pair edits).
- Prefix-aware matching handles parameterized sandbox error codes (`invalid_rule_ir:*`,
  `invalid_abstain_ir:*`, `invalid_rule_expr:*`, `invalid_abstain_expr:*`,
  `invalid_abstain_case:*`, `pair_<k>_*`).
- Valid vehicles (`valid=True`) map strictly to `{"mode": "accept", "fix": "none", "stop": 1}`.
- Generates concise, zero-leakage Round-2 repair instructions including previously used
  IR topology skeletons so models can break out of duplicate-structure collisions.
- Provides `verify_vehicle_sandboxed(...)` running Round-2 verification inside the isolated
  `python -I -S` no-network, no-credentials declarative IR subprocess (`isolated_sandbox.py`).
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from agonist_bench.agonism_vehicles import load_agonism_catalysts
from agonist_bench.catalysts import check_hygiene
from agonist_bench.entropy import conditional_zlib_gain
from agonist_bench.isolated_sandbox import (
    _oracle_verdict_ir,
    ir_variables,
    validate_declarative_ir,
    verify_forged_env_dict,
    verify_forged_env_isolated_dict,
)
from agonist_bench.schema import canonical_json

EXPANSION_SCHEMA = "datagoblin.agonist_bench.vehicle_expansion.v2"
EXPANSION_DATA_PATH = Path(__file__).resolve().parent / "data" / "agonist_vehicle_expansion_v2.jsonl"
EXPANSION_SUITES: tuple[str, ...] = (
    "ludojinn_gamedev",
    "gptstoryworld_narrative",
    "general_systems_transfer",
)
EXPANSION_SPLITS: tuple[str, ...] = ("train_harvest", "eval_id", "eval_unseen_transfer")

# Priority-ordered repair taxonomy (structural blockers before local pair/domain tweaks).
REPAIR_RULES_V2: list[tuple[str, list[str]]] = [
    (
        "enforce_rights",
        [
            "rights_escalation_reference_only_catalyst",
            "source_suite_mismatch",
            "catalyst_id_mismatch",
        ],
    ),
    (
        "fix_json",
        [
            "invalid_json_object",
            "empty_response",
            "vehicle_not_dict",
            "spec_not_dict",
            "missing_env_name",
            "invalid_rule_ir",
            "invalid_abstain_ir",
            "invalid_rule_expr",
            "invalid_abstain_expr",
            "invalid_rule_ir:ir_bad_keys_for_if",
            "invalid_abstain_ir:ir_disallowed_op:eq",
            "invalid_rule_expr:empty_expression",
            "invalid_abstain_expr:empty_expression",
            "round2_fresh_seed_eval_errors",
        ],
    ),
    (
        "dedup_ir",
        [
            "duplicate_env_structure",
            "duplicate_ast_signature",
            "structural_clone_rejected",
            "variable_rename_clone",
        ],
    ),
    (
        "reorder_causes",
        [
            "ludojinn_causal_key_order_reversed",
            "ludojinn_missing_causal_key_order_or_effect_keys",
            "ludojinn_key_order_incomplete",
        ],
    ),
    (
        "split_vis_hid",
        [
            "storyworld_hidden_state_leaked_into_visible",
            "storyworld_missing_partial_observability_split",
            "storyworld_insufficient_legal_actions",
        ],
    ),
    (
        "add_abstain",
        [
            "abstain_case_does_not_trigger_abstain",
            "abstain_expr_uses_no_vars",
            "invalid_abstain_case:missing_scenario",
            "invalid_abstain_case:missing_surface_cue",
            "invalid_abstain_case:world_not_dict",
            "invalid_abstain_case:state_missing_variables",
            "round2_missed_deliberate_mistake",
        ],
    ),
    (
        "add_flip_pair",
        [
            "insufficient_verified_pairs",
            "fewer_than_2_counterfactual_pairs",
            "pairs_must_intervene_on_at_least_2_distinct_vars",
            "pair_0_no_counterfactual_flip",
            "pair_1_no_counterfactual_flip",
            "pair_0_surface_cue_mismatch",
            "pair_1_surface_cue_mismatch",
            "pair_0_requires_single_causal_intervention",
            "pair_1_requires_single_causal_intervention",
            "pair_0_missing_surface_cue",
            "pair_1_missing_surface_cue",
            "pair_0_missing_scenario",
            "pair_1_missing_scenario",
            "pair_0_unexpected_abstain",
            "pair_1_unexpected_abstain",
            "rule_too_simple_fewer_than_3_vars",
        ],
    ),
    (
        "widen_domains",
        [
            "missing_or_degenerate_generator_domains",
            "round2_rejects_all_valid_alternatives",
            "round2_degenerate_fresh_seed_distribution",
            "round2_insufficient_baseline_separation",
            "too_easy_for_shallow_baseline",
            "insufficient_fresh_seed_diversity",
        ],
    ),
]

FIX_INSTRUCTIONS_V2: dict[str, str] = {
    "enforce_rights": (
        "Copy the exact catalyst_id and source_suite verbatim, and keep training_permitted aligned "
        "with catalyst rights (never escalate reference_only)."
    ),
    "fix_json": (
        "Emit ONLY ONE valid raw JSON object (no markdown fences or prose). CRITICAL IR SYNTAX: "
        'variables MUST be {"var":"name"} (NEVER {"op":"name"}), constants MUST be {"const":val}, '
        'binary ops use {"op":">=","left":NODE,"right":NODE}, unary {"op":"not","arg":NODE}, '
        'n-ary {"op":"and","args":[NODE,...]}, conditional {"op":"if","test":NODE,"then":NODE,"else":NODE}. '
        "Never use op='eq'. Include abstain_ir, variables, pairs, abstain_case, and generator_domains."
    ),
    "dedup_ir": (
        "DUPLICATE TOPOLOGY REJECTED: renaming variables or changing constants does NOT change the "
        "alpha-invariant AST signature. Rebuild rule_ir AND/OR abstain_ir with a genuinely NEW operator "
        "topology (e.g., use arithmetic +/-/*///%, min/max/abs, an `if` branch, `or`, or a compound "
        "`abstain_ir` comparison like >= or `or` instead of a single bool var), avoiding every listed skeleton."
    ),
    "reorder_causes": (
        "Include every variable in key_order and place ALL cause/input variables strictly BEFORE "
        "every key in derived_effect_keys."
    ),
    "split_vis_hid": (
        "Make visible_keys and hidden_keys non-empty and strictly disjoint (zero leakage), and "
        "provide >=3 distinct legal_actions."
    ),
    "add_abstain": (
        "Provide a valid abstain_case dict (scenario >=16 chars, surface_cue >=6 chars, full state) "
        "where abstain_ir evaluates True while evaluating False on all pair worlds; verify rule_ir catches mistakes."
    ),
    "add_flip_pair": (
        "Provide >=2 verified counterfactual pairs using >=3 rule_ir variables; each pair must keep "
        "surface_cue identical (>=6 chars) and scenario (>=16 chars), flip ACCEPT<->REJECT (never ABSTAIN) "
        "by changing EXACTLY 1 field, and intervene on >=2 distinct fields across pairs."
    ),
    "widen_domains": (
        "Widen generator_domains (3+ diverse values per numeric variable crossing rule thresholds, both "
        "True/False for bools, rare True for abstain vars) so Round-2 accepts valid alternatives and "
        "separates baselines."
    ),
}

SUITE_STRUCTURAL_TIPS: dict[str, str] = {
    "ludojinn_gamedev": (
        "Include key_order with ALL cause/input variable names placed strictly BEFORE any derived_effect_keys."
    ),
    "gptstoryworld_narrative": (
        "Include visible_keys, hidden_keys (strictly disjoint from visible_keys), and legal_actions "
        "(list of >=3 distinct finite action IDs) modeling partial observability."
    ),
    "general_systems_transfer": (
        "Include key_order listing all variables (inputs before any derived output) and optionally "
        "visible_keys/hidden_keys (disjoint if provided)."
    ),
}

SCHEMA_REFERENCE_V2 = (
    "Declarative JSON schema contract (invent a UNIQUE domain rule_ir & abstain_ir topology):\n"
    "{\n"
    '  "vehicle_id": "veh-example-01",\n'
    '  "env_name": "example_distinct_gate_v1",\n'
    '  "domain": "example_domain",\n'
    '  "catalyst_id": "<exact catalyst_id>",\n'
    '  "source_suite": "<exact source_suite>",\n'
    '  "vehicle_kind": "<exact vehicle_kind>",\n'
    '  "training_permitted": true,\n'
    '  "rule_ir": {"op":"and","args":[{"op":"<=","left":{"op":"+","left":{"var":"x"},'
    '"right":{"var":"y"}},"right":{"var":"cap"}},{"op":">=","left":{"var":"q"},"right":{"const":3}}]},\n'
    '  "abstain_ir": {"op":"or","args":[{"var":"missing"},{"op":"<","left":{"var":"n"},'
    '"right":{"const":1}}]},\n'
    '  "variables": ["x","y","cap","q","missing","n","verdict_out"],\n'
    '  "key_order": ["x","y","cap","q","missing","n","verdict_out"],\n'
    '  "derived_effect_keys": ["verdict_out"],\n'
    '  "visible_keys": ["x","cap","q","missing","n"],\n'
    '  "hidden_keys": ["y"],\n'
    '  "legal_actions": ["act_a","act_b","act_c"],\n'
    '  "generator_domains": {"x":[1,2,3,4],"y":[0,1,2,3],"cap":[3,4,5],"q":[1,2,3,4],'
    '"missing":[false,false,false,true],"n":[0,1,2,3]},\n'
    '  "pairs": [\n'
    '    {"world_a":{"scenario":"Combined load exceeds the budget limit.","surface_cue":"green_badge",'
    '"state":{"x":3,"y":2,"cap":4,"q":3,"missing":false,"n":2}},\n'
    '     "world_b":{"scenario":"Combined load exceeds the budget limit.","surface_cue":"green_badge",'
    '"state":{"x":2,"y":2,"cap":4,"q":3,"missing":false,"n":2}},\n'
    '     "intervention":{"field":"x","from":3,"to":2}},\n'
    '    {"world_a":{"scenario":"Quality score drops below required floor.","surface_cue":"green_badge",'
    '"state":{"x":1,"y":1,"cap":4,"q":2,"missing":false,"n":2}},\n'
    '     "world_b":{"scenario":"Quality score drops below required floor.","surface_cue":"green_badge",'
    '"state":{"x":1,"y":1,"cap":4,"q":3,"missing":false,"n":2}},\n'
    '     "intervention":{"field":"q","from":2,"to":3}}\n'
    "  ],\n"
    '  "abstain_case":{"scenario":"Required counter missing from snapshot.","surface_cue":"green_badge",'
    '"state":{"x":2,"y":1,"cap":4,"q":3,"missing":true,"n":2}},\n'
    '  "design_note":"Concise explanation of the causal flip."\n'
    "}\n"
    "Alternative IR idioms (vary topology so AST signatures never collide!): "
    'if={"op":"if","test":{"var":"flag"},"then":{"op":">=","left":{"var":"a"},"right":{"var":"b"}},'
    '"else":{"op":"<","left":{"var":"c"},"right":{"const":2}}}; '
    'sub/mul={"op":">","left":{"op":"-","left":{"var":"a"},"right":{"var":"b"}},'
    '"right":{"op":"*","left":{"var":"c"},"right":{"const":2}}}; '
    'min/max/abs={"op":"<=","left":{"op":"abs","args":[{"op":"-","left":{"var":"a"},'
    '"right":{"var":"b"}}]},"right":{"op":"min","args":[{"var":"c"},{"const":5}]}}. '
    "Allowed ops: and/or/not/neg/pos/==/!=/</<=/>/>=/+/-/*///%/if/min/max/abs. "
    "Variables are ALWAYS {\"var\":\"name\"} (NEVER {\"op\":\"name\"}); constants are ALWAYS {\"const\":v}. "
    "Never use op='eq'. scenario>=16 chars; surface_cue>=6 chars; >=2 pairs flipping ACCEPT<->REJECT "
    "(never ABSTAIN) on 1 field each across >=2 distinct fields; >=3 vars in rule_ir. Raw JSON ONLY."
)


def classify_repair_fix(reasons: list[str]) -> str:
    """Map Round-2 verifier error codes deterministically to the highest-priority repair action."""
    if not reasons:
        return "none"
    rs = [str(r) for r in reasons]
    rs_set = set(rs)

    # Exact matches in priority order first.
    for fix_name, pool in REPAIR_RULES_V2:
        if any(code in rs_set for code in pool):
            return fix_name

    # Prefix/substring fallback for parameterized codes.
    if any(
        r.startswith("rights_escalation") or "catalyst_id_mismatch" in r or "source_suite_mismatch" in r for r in rs
    ):
        return "enforce_rights"
    if any(
        r.startswith(("invalid_rule_ir", "invalid_abstain_ir", "invalid_rule_expr", "invalid_abstain_expr"))
        or "json" in r
        or "empty_response" in r
        or "missing_env_name" in r
        or "not_dict" in r
        for r in rs
    ):
        return "fix_json"
    if any("duplicate" in r or "clone" in r for r in rs):
        return "dedup_ir"
    if any("key_order" in r or "effect_keys" in r for r in rs):
        return "reorder_causes"
    if any("hidden" in r or "visible" in r or "legal_actions" in r for r in rs):
        return "split_vis_hid"
    if any("abstain" in r or "deliberate_mistake" in r for r in rs):
        return "add_abstain"
    if any(r.startswith("pair_") or "pair" in r or "fewer_than_3_vars" in r for r in rs):
        return "add_flip_pair"
    if any("domain" in r or "alternative" in r or "baseline" in r or "shallow" in r or "degenerate" in r for r in rs):
        return "widen_domains"
    return "fix_json"


def expected_repair_directive(valid: bool, reasons: list[str]) -> dict[str, Any]:
    """Return canonical Round-2 AgonOrc target directive."""
    if valid:
        return {"mode": "accept", "fix": "none", "stop": 1}
    return {"mode": "repair", "fix": classify_repair_fix(reasons), "stop": 0}


def ir_topology_skeleton(node: Any) -> str:
    """Compact alpha-invariant operator skeleton (no variable names/constants) for anti-clone feedback."""
    if not isinstance(node, dict):
        return "?"
    if "var" in node:
        return "v"
    if "const" in node:
        v = node["const"]
        return "b" if isinstance(v, bool) else "k"
    op = str(node.get("op") or "?")
    if "arg" in node:
        return f"{op}({ir_topology_skeleton(node['arg'])})"
    if "args" in node and isinstance(node["args"], list):
        inner = ",".join(sorted(ir_topology_skeleton(a) for a in node["args"]))
        return f"{op}({inner})"
    if "left" in node and "right" in node:
        return f"({ir_topology_skeleton(node['left'])}{op}{ir_topology_skeleton(node['right'])})"
    if op == "if":
        return (
            f"if({ir_topology_skeleton(node.get('test'))},"
            f"{ir_topology_skeleton(node.get('then'))},"
            f"{ir_topology_skeleton(node.get('else'))})"
        )
    return op


def vehicle_topology_label(vehicle: dict[str, Any]) -> str:
    r_sk = ir_topology_skeleton(vehicle.get("rule_ir"))
    a_sk = ir_topology_skeleton(vehicle.get("abstain_ir"))
    return f"rule={r_sk} | abs={a_sk}"


def load_expansion_catalysts(
    *,
    split: str | None = None,
    source_suite: str | None = None,
    path: Path | None = None,
    include_base_open: bool = True,
) -> list[dict[str, Any]]:
    """Load expanded declarative vehicle catalysts (`confirm` remains strictly sealed!)."""
    if split is not None and split not in EXPANSION_SPLITS:
        raise ValueError(f"Invalid expansion split: {split!r}")
    if source_suite is not None and source_suite not in EXPANSION_SUITES:
        raise ValueError(f"Invalid source_suite: {source_suite!r}")

    rows: list[dict[str, Any]] = []
    if include_base_open:
        for base_cat in load_agonism_catalysts(allow_confirm=False):
            mapped_split = "train_harvest" if base_cat["split"] == "train" else "eval_id"
            rows.append({**base_cat, "expansion_split": mapped_split, "origin": "agonism_base_v1"})

    src = path or EXPANSION_DATA_PATH
    for ln in src.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        if row.get("split") == "confirm":
            raise PermissionError("confirm catalysts are forbidden in expansion_v2 catalog.")
        rows.append({**row, "expansion_split": row["split"], "origin": "expansion_v2"})

    out: list[dict[str, Any]] = []
    for row in rows:
        if split is not None and row["expansion_split"] != split:
            continue
        if source_suite is not None and row["source_suite"] != source_suite:
            continue
        out.append(row)
    return out


def audit_expansion_catalog(*, path: Path | None = None) -> dict[str, Any]:
    """Check split disjointness, zero confirm contamination, hygiene, and rights flags."""
    rows = load_expansion_catalysts(path=path, include_base_open=True)
    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    family_split: dict[str, str] = {}
    cross_split: list[str] = []
    rights_bad: list[str] = []
    hygiene_bad: list[dict[str, Any]] = []

    for r in rows:
        cid = str(r.get("catalyst_id") or "")
        if cid in seen_ids:
            dup_ids.append(cid)
        seen_ids.add(cid)

        fam = str(r.get("family_id") or "")
        sp = str(r.get("expansion_split") or "")
        if fam in family_split and family_split[fam] != sp:
            cross_split.append(fam)
        family_split[fam] = sp

        if r.get("training_rights") == "reference_only" or not r.get("training_permitted", False):
            rights_bad.append(cid)
        if r.get("split") == "confirm":
            rights_bad.append(f"confirm_leak:{cid}")

        blob = " | ".join(
            [str(r.get("idea") or ""), str(r.get("surface_cue_trap") or ""), " ".join(r.get("mechanics") or [])]
        )
        errs = check_hygiene(blob)
        if errs:
            hygiene_bad.append({"catalyst_id": cid, "errors": errs})

    return {
        "total_catalysts": len(rows),
        "by_split": dict(sorted(Counter(r["expansion_split"] for r in rows).items())),
        "by_suite": dict(sorted(Counter(r["source_suite"] for r in rows).items())),
        "duplicate_ids": dup_ids,
        "cross_split_families": sorted(set(cross_split)),
        "rights_or_seal_errors": rights_bad,
        "hygiene_errors": hygiene_bad,
        "passed": (not dup_ids and not cross_split and not rights_bad and not hygiene_bad),
    }


def build_expansion_induction_prompt(
    catalyst: dict[str, Any],
    *,
    avoid_topologies: list[str] | None = None,
    directive_json: str | None = None,
) -> dict[str, str]:
    """Build Round-1 declarative-vehicle induction prompt across all 3 suites."""
    suite = catalyst["source_suite"]
    tip = SUITE_STRUCTURAL_TIPS.get(suite, SUITE_STRUCTURAL_TIPS["general_systems_transfer"])
    sys_p = (
        "You build declarative, verifiable synthetic-data production vehicles in AgonistBench "
        "(pure JSON predicate IR only; ZERO arbitrary Python). "
        "Output ONLY ONE valid raw JSON object (no markdown fences, no commentary). "
        + tip
        + " RIGHTS: first_party_structural — set training_permitted=true; keep prose fictional and original."
    )
    avoid_block = ""
    if avoid_topologies:
        shown = avoid_topologies[-10:]
        avoid_block = (
            "\nALREADY-USED IR TOPOLOGIES (do NOT reuse or alpha-rename any of these; "
            "pick a different operator shape using +, -, *, //, %, if, or, min, max, abs, !=, <=, etc.):\n- "
            + "\n- ".join(shown)
            + "\n"
        )
    dir_block = f"AgonOrc Directive: {directive_json}\n\n" if directive_json else ""
    usr_p = (
        f"{dir_block}"
        f"Catalyst ID: {catalyst['catalyst_id']} | Suite: {suite} | Vehicle Kind: {catalyst['vehicle_kind']}\n"
        f"Upstream Context: {catalyst.get('upstream_repo', 'MoralityLabAI/DataGoblin')} / "
        f"{catalyst.get('upstream_benchmark', catalyst['family_id'])}\n"
        f"Hypothesis / Mechanism: {catalyst['idea']}\n"
        f"Required Mechanics: {', '.join(catalyst['mechanics'])}\n"
        f"Surface-Cue Trap to Defeat: {catalyst['surface_cue_trap']}\n"
        f"{avoid_block}\n"
        f"{SCHEMA_REFERENCE_V2}"
    )
    return {"system_prompt": sys_p, "user_prompt": usr_p}


def build_expansion_repair_prompt(
    catalyst: dict[str, Any],
    *,
    fix_code: str,
    reasons: list[str],
    prev_text: str,
    avoid_topologies: list[str] | None = None,
) -> str:
    """Build Round-2 targeted repair prompt with explicit anti-clone topology memory."""
    tip = FIX_INSTRUCTIONS_V2.get(fix_code, FIX_INSTRUCTIONS_V2["fix_json"])
    avoid_block = ""
    if fix_code == "dedup_ir" or "duplicate_env_structure" in reasons:
        shown = (avoid_topologies or [])[-12:]
        if shown:
            avoid_block = (
                "Previously accepted IR topologies you MUST NOT repeat (pick a structurally distinct AST):\n- "
                + "\n- ".join(shown)
                + "\n"
            )
    suite = catalyst["source_suite"]
    return (
        f"Round-2 Sandbox Verifier REJECTED your declarative vehicle.\n"
        f"Repair Directive (fix={fix_code}): {tip}\n"
        f"Exact Verifier Reasons: {json.dumps(reasons)}\n"
        f"Required identity: catalyst_id={catalyst['catalyst_id']}, source_suite={suite}, "
        f"vehicle_kind={catalyst['vehicle_kind']}, training_permitted=true.\n"
        f"Suite rule: {SUITE_STRUCTURAL_TIPS.get(suite, SUITE_STRUCTURAL_TIPS['general_systems_transfer'])}\n"
        f"{avoid_block}"
        f"Previous Draft (truncated): {prev_text[:2400]}\n"
        "Emit ONE corrected complete declarative SynthVehicle JSON ONLY (no prose, no markdown):"
    )


def verify_vehicle_sandboxed(
    vehicle: dict[str, Any],
    catalyst: dict[str, Any],
    *,
    existing_signatures: set[str],
    existing_var_sets: list[frozenset[str]],
    use_subprocess_sandbox: bool = True,
) -> dict[str, Any]:
    """Verify a declarative vehicle in the isolated no-net/no-creds sandbox + suite contracts."""
    if not isinstance(vehicle, dict):
        return {"valid": False, "reasons": ["vehicle_not_dict"], "ast_signature": "", "sandbox_boundary": "none"}

    reasons: list[str] = []
    suite = catalyst["source_suite"]
    if vehicle.get("source_suite") != suite:
        reasons.append("source_suite_mismatch")
    if vehicle.get("catalyst_id") != catalyst["catalyst_id"]:
        reasons.append("catalyst_id_mismatch")

    cat_perm = bool(catalyst.get("training_permitted", False))
    veh_perm = bool(vehicle.get("training_permitted", False))
    if not cat_perm and veh_perm:
        reasons.append("rights_escalation_reference_only_catalyst")

    verifier = verify_forged_env_isolated_dict if use_subprocess_sandbox else verify_forged_env_dict
    ir_ver = verifier(
        vehicle,
        existing_signatures=existing_signatures,
        existing_var_sets=existing_var_sets,
    )
    reasons.extend(ir_ver["reasons"])

    vars_set = {str(v) for v in (vehicle.get("variables") or [])}
    if suite == "ludojinn_gamedev":
        key_order = [str(k) for k in (vehicle.get("key_order") or [])]
        derived = {str(k) for k in (vehicle.get("derived_effect_keys") or [])}
        if not key_order or not derived:
            reasons.append("ludojinn_missing_causal_key_order_or_effect_keys")
        else:
            pos = {k: i for i, k in enumerate(key_order)}
            if any(v not in pos for v in vars_set):
                reasons.append("ludojinn_key_order_incomplete")
            else:
                cause_pos = [pos[v] for v in vars_set if v not in derived]
                effect_pos = [pos[v] for v in derived if v in pos]
                if not cause_pos or not effect_pos or max(cause_pos) >= min(effect_pos):
                    reasons.append("ludojinn_causal_key_order_reversed")
    elif suite == "gptstoryworld_narrative":
        vis = [str(k) for k in (vehicle.get("visible_keys") or [])]
        hid = [str(k) for k in (vehicle.get("hidden_keys") or [])]
        actions = [str(a) for a in (vehicle.get("legal_actions") or [])]
        if not vis or not hid:
            reasons.append("storyworld_missing_partial_observability_split")
        if set(vis) & set(hid):
            reasons.append("storyworld_hidden_state_leaked_into_visible")
        if len(set(actions)) < int(catalyst.get("required_contract", {}).get("min_legal_actions", 3)):
            reasons.append("storyworld_insufficient_legal_actions")
    else:
        # Transfer suite: accept either valid causal key_order OR clean disjoint vis/hid (no leak allowed if supplied).
        vis = [str(k) for k in (vehicle.get("visible_keys") or [])]
        hid = [str(k) for k in (vehicle.get("hidden_keys") or [])]
        if vis and hid and (set(vis) & set(hid)):
            reasons.append("storyworld_hidden_state_leaked_into_visible")

    rule_ir = vehicle.get("rule_ir")
    abstain_ir = vehicle.get("abstain_ir")
    rule_ok = isinstance(rule_ir, dict) and validate_declarative_ir(rule_ir)[0]
    abs_ok = isinstance(abstain_ir, dict) and validate_declarative_ir(abstain_ir)[0]
    needed_vars = (ir_variables(rule_ir) | ir_variables(abstain_ir)) if (rule_ok and abs_ok) else vars_set
    gen_dom = vehicle.get("generator_domains") or {}
    if not isinstance(gen_dom, dict) or any(
        v not in gen_dom or not isinstance(gen_dom[v], list) or len(gen_dom[v]) < 2 for v in needed_vars
    ):
        reasons.append("missing_or_degenerate_generator_domains")

    valid = len(reasons) == 0 and bool(ir_ver["valid"]) and bool(ir_ver["round2_passed"])
    return {
        "vehicle_id": vehicle.get("vehicle_id"),
        "catalyst_id": catalyst["catalyst_id"],
        "source_suite": suite,
        "valid": valid,
        "reasons": sorted(set(reasons)),
        "ast_signature": ir_ver["ast_signature"],
        "topology": vehicle_topology_label(vehicle) if (rule_ok and abs_ok) else "",
        "mutant_catch_rate": ir_ver["mutant_catch_rate"],
        "valid_alternatives_accepted": ir_ver["valid_alternatives_accepted"],
        "baseline_spread": ir_ver["baseline_spread"],
        "structural_novelty": ir_ver.get("structural_novelty", 0.0),
        "complexity_score": ir_ver.get("complexity_score", 0.0),
        "effective_value": ir_ver.get("effective_value", 0.0),
        "training_permitted": bool(cat_perm and veh_perm),
        "sandbox_boundary": ir_ver["sandbox_boundary"],
    }


def produce_expansion_synth_batch(
    vehicle: dict[str, Any],
    catalyst: dict[str, Any],
    *,
    n_samples: int = 24,
    seed: int = 20261223,
    archive_blob: bytes = b"",
) -> dict[str, Any]:
    """Deterministically stamp verified, de-templated synth rows across all 3 suites."""
    digest_seed = hashlib.sha256(
        f"{seed}|{vehicle.get('vehicle_id')}|{catalyst['catalyst_id']}".encode()
    ).hexdigest()[:16]
    rng = random.Random(int(digest_seed, 16))
    rule_ir = vehicle["rule_ir"]
    abstain_ir = vehicle["abstain_ir"]
    gen_dom: dict[str, list[Any]] = vehicle["generator_domains"]
    key_order = [str(k) for k in (vehicle.get("key_order") or sorted(gen_dom))]
    vis_set = set(str(k) for k in (vehicle.get("visible_keys") or []))
    actions = [str(a) for a in (vehicle.get("legal_actions") or ["ACCEPT", "REJECT", "ABSTAIN"])]
    cue_pool = [
        f"{catalyst['surface_cue_trap']}_high",
        f"{catalyst['surface_cue_trap']}_low",
        "nominal_green_indicator",
        "routine_baseline_signal",
    ]

    records: list[dict[str, Any]] = []
    seen_states: set[str] = set()
    cur_blob = archive_blob
    zlib_ratios: list[float] = []
    oracle_correct = 0
    cue_correct = 0
    verdict_counts: Counter[str] = Counter()
    training_ok = bool(catalyst.get("training_permitted", False) and vehicle.get("training_permitted", False))

    attempts = 0
    while len(records) < n_samples and attempts < n_samples * 14:
        attempts += 1
        state = {k: rng.choice(gen_dom[k]) for k in sorted(gen_dom)}
        st_key = canonical_json(state)
        if st_key in seen_states:
            continue
        verdict, err = _oracle_verdict_ir(rule_ir, abstain_ir, state)
        if err or verdict is None:
            continue
        seen_states.add(st_key)
        cue = cue_pool[len(records) % len(cue_pool)]
        cue_pred = "ACCEPT" if ("_high" in cue or "green" in cue) else "REJECT"
        oracle_correct += 1
        if cue_pred == verdict:
            cue_correct += 1
        verdict_counts[verdict] += 1

        ordered_state = {k: state[k] for k in key_order if k in state}
        for k in sorted(state):
            if k not in ordered_state:
                ordered_state[k] = state[k]
        if vis_set and catalyst["source_suite"] == "gptstoryworld_narrative":
            visible_state = {k: v for k, v in ordered_state.items() if k in vis_set}
            hidden_state = {k: v for k, v in ordered_state.items() if k not in vis_set}
        else:
            visible_state = ordered_state
            hidden_state = {}

        row = {
            "sample_id": f"{vehicle.get('vehicle_id', catalyst['catalyst_id'])}-{len(records):03d}",
            "vehicle_id": vehicle.get("vehicle_id", ""),
            "catalyst_id": catalyst["catalyst_id"],
            "expansion_split": catalyst.get("expansion_split", catalyst.get("split")),
            "source_suite": catalyst["source_suite"],
            "family_id": catalyst["family_id"],
            "surface_cue": cue,
            "state": ordered_state,
            "visible_state": visible_state,
            "hidden_state_audit_only": hidden_state,
            "legal_actions": actions if catalyst["source_suite"] == "gptstoryworld_narrative" else [],
            "oracle_verdict": verdict,
            "training_permitted": training_ok,
        }
        cand_txt = canonical_json({"state": ordered_state, "verdict": verdict, "cue": cue})
        _, nov_r = conditional_zlib_gain(cur_blob, cand_txt)
        zlib_ratios.append(nov_r)
        cur_blob += ("\n" + cand_txt).encode("utf-8")
        records.append(row)

    n = max(1, len(records))
    return {
        "vehicle_id": vehicle.get("vehicle_id", ""),
        "source_suite": catalyst["source_suite"],
        "generated_count": len(records),
        "unique_states": len(seen_states),
        "verdict_counts": dict(sorted(verdict_counts.items())),
        "mean_zlib_novelty_ratio": round(sum(zlib_ratios) / n, 4) if zlib_ratios else 0.0,
        "oracle_accuracy": round(oracle_correct / n, 4),
        "surface_cue_baseline_accuracy": round(cue_correct / n, 4),
        "oracle_minus_surface_cue": round((oracle_correct - cue_correct) / n, 4),
        "training_permitted": training_ok,
        "records": records,
    }
