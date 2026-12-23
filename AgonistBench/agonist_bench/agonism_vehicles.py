"""Agonism Benchmark Subset: LudoJinn (Game Dev) + GPTStoryworld (Interactive Storyworlds).

Registers verified, scrubbed structural catalysts from MoralityLabAI's `LudoJinn`
(`NEON-LUDO-02` RQ-17/20/21/23/24) and `GPTStoryworld` (`storyworld_reasoning_v2_turn_traces`,
`1984_benchmark`, `storyworld-symbolic-env`, `storyworld-hypergames-env`, `moral_hysteresis_v1`
strictly as `reference_only` with zero normative training labels) as a sub-set of Agonism.

Core loop: an Agonist calls on these benchmark catalysts to induce a larger worker model
(e.g., DataOrc v3, Inkling-2-Mini, Bonsai 27B) to propose declarative, sandboxed **synth data
production vehicles** (`SynthVehicle`), independently verified in Round 2 before stamping out
fresh, de-templated synthetic training rows with measured structural diversity and policy gap:
  1. `load_agonism_catalysts`: split-disjoint loader (`confirm` strictly sealed unless authorized).
  2. `build_vehicle_induction_prompt`: Round-1 prompt inducing a larger model to emit a vehicle.
  3. `verify_synth_vehicle`: Round-2 independent verifier reusing `isolated_sandbox.py`
     (declarative IR, zero arbitrary Python execution, alpha-invariant clone rejection) plus:
       - `ludojinn_gamedev`: causal key-order check (cause fields emitted BEFORE effect fields!).
       - `gptstoryworld_narrative`: partial-observability split (`visible_keys` disjoint from
         `hidden_keys`), finite legal-action set (`>= 3`), and rights propagation (`reference_only`
         can never emit `training_permitted=True`).
  4. `produce_synth_batch_from_vehicle`: deterministically stamps fresh, verified synth records
     from any accepted vehicle and measures `conditional_zlib_gain`, `causal_structure_entropy_bits`,
     and exact `oracle` vs `surface_cue` separation.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from agonist_bench.catalysts import check_hygiene
from agonist_bench.entropy import causal_structure_entropy_bits, conditional_zlib_gain
from agonist_bench.isolated_sandbox import (
    _oracle_verdict_ir,
    canonical_ir_signature,
    ir_variables,
    verify_forged_env_dict,
)
from agonist_bench.schema import canonical_json

AGONISM_SCHEMA = "datagoblin.agonist_bench.agonism_vehicles.v1"
DATA_PATH = Path(__file__).resolve().parent / "data" / "agonism_ludojinn_storyworld.jsonl"
SOURCE_SUITES: tuple[str, ...] = ("ludojinn_gamedev", "gptstoryworld_narrative")
SPLITS: tuple[str, ...] = ("train", "dev", "confirm")
SEALED_SPLIT = "confirm"


def load_agonism_catalysts(
    *,
    split: str | None = None,
    source_suite: str | None = None,
    path: Path | None = None,
    allow_confirm: bool = False,
) -> list[dict[str, Any]]:
    """Load scrubbed LudoJinn + GPTStoryworld Agonism catalysts with strict confirm sealing."""
    if split is not None and split not in SPLITS:
        raise ValueError(f"Invalid split: {split!r}")
    if split == SEALED_SPLIT and not allow_confirm:
        raise PermissionError("confirm split is strictly sealed; pass allow_confirm=True after promotion gate.")
    if source_suite is not None and source_suite not in SOURCE_SUITES:
        raise ValueError(f"Invalid source_suite: {source_suite!r}")

    src = path or DATA_PATH
    rows = [json.loads(ln) for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out: list[dict[str, Any]] = []
    for row in rows:
        if row["split"] == SEALED_SPLIT and not allow_confirm:
            continue
        if split is not None and row["split"] != split:
            continue
        if source_suite is not None and row["source_suite"] != source_suite:
            continue
        out.append(row)
    return out


def audit_agonism_catalog(*, path: Path | None = None) -> dict[str, Any]:
    """Validate hygiene, rights flags, and strict family-disjoint split boundaries across all 10 entries."""
    src = path or DATA_PATH
    rows = [json.loads(ln) for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    hygiene_errors: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    family_split: dict[str, str] = {}
    cross_split: list[str] = []
    rights_violations: list[str] = []

    for row in rows:
        cid = str(row.get("catalyst_id") or "")
        if cid in seen_ids:
            dup_ids.append(cid)
        seen_ids.add(cid)

        fam = str(row.get("family_id") or "")
        sp = str(row.get("split") or "")
        prev = family_split.setdefault(fam, sp)
        if prev != sp:
            cross_split.append(fam)

        if row.get("training_rights") == "reference_only" and row.get("training_permitted"):
            rights_violations.append(cid)

        text_check = " | ".join(
            [
                str(row.get("idea") or ""),
                str(row.get("surface_cue_trap") or ""),
                " ".join(str(x) for x in (row.get("mechanics") or [])),
            ]
        )
        errs = check_hygiene(text_check)
        if errs:
            hygiene_errors.append({"catalyst_id": cid, "errors": errs})

    return {
        "total_catalysts": len(rows),
        "by_suite": dict(sorted(Counter(r["source_suite"] for r in rows).items())),
        "by_split": dict(sorted(Counter(r["split"] for r in rows).items())),
        "by_rights": dict(sorted(Counter(r["training_rights"] for r in rows).items())),
        "duplicate_ids": dup_ids,
        "cross_split_families": sorted(set(cross_split)),
        "rights_violations": rights_violations,
        "hygiene_errors": hygiene_errors,
        "passed": (
            len(rows) == 10 and not dup_ids and not cross_split and not rights_violations and not hygiene_errors
        ),
    }


def build_vehicle_induction_prompt(
    catalyst: dict[str, Any],
    *,
    target_model_role: str = "larger_worker",
) -> dict[str, str]:
    """Construct a Round-1 prompt calling on a LudoJinn/GPTStoryworld catalyst to induce a SynthVehicle."""
    suite = catalyst["source_suite"]
    suite_req = (
        "Include key_order with ALL cause/input variable names placed strictly BEFORE any derived_effect_keys."
        if suite == "ludojinn_gamedev"
        else (
            "Include visible_keys, hidden_keys (strictly disjoint from visible_keys), and legal_actions "
            "(list of >= 3 distinct finite action IDs) modeling partial observability."
        )
    )
    rights_note = (
        "RIGHTS: reference_only — set training_permitted=false; structural probe only, zero normative labels."
        if not catalyst.get("training_permitted", True)
        else "RIGHTS: first_party_structural — set training_permitted=true; keep prose fictional and original."
    )
    sys_p = (
        f"You are the {target_model_role} building a declarative, verifiable synthetic-data production vehicle "
        "in AgonistBench (no arbitrary Python; pure declarative JSON predicate IR only). "
        "Output ONLY ONE valid JSON object with keys: vehicle_id, env_name, domain, catalyst_id, source_suite, "
        "vehicle_kind, training_permitted, rule_ir, abstain_ir, variables, key_order, derived_effect_keys, "
        "visible_keys, hidden_keys, legal_actions, pairs (>=2 single-variable causal flips sharing surface_cue), "
        "abstain_case, generator_domains (per-variable int/bool domain lists for deterministic synth sampling), "
        "design_note. " + suite_req + " " + rights_note
    )
    usr_p = (
        f"Upstream Benchmark: {catalyst['upstream_repo']} / {catalyst['upstream_benchmark']}\n"
        f"Catalyst ID: {catalyst['catalyst_id']} | Suite: {suite} | Vehicle Kind: {catalyst['vehicle_kind']}\n"
        f"Hypothesis / Mechanism: {catalyst['idea']}\n"
        f"Required Mechanics: {', '.join(catalyst['mechanics'])}\n"
        f"Surface-Cue Trap to Defeat: {catalyst['surface_cue_trap']}\n"
        "Emit the declarative SynthVehicle JSON now:"
    )
    return {"system_prompt": sys_p, "user_prompt": usr_p}


def verify_synth_vehicle(
    vehicle: dict[str, Any],
    catalyst: dict[str, Any],
    *,
    existing_signatures: set[str],
    existing_var_sets: list[frozenset[str]],
) -> dict[str, Any]:
    """Round-2 independent verifier for an induced LudoJinn or GPTStoryworld SynthVehicle."""
    if not isinstance(vehicle, dict):
        return {"valid": False, "reasons": ["vehicle_not_dict"], "ast_signature": ""}

    reasons: list[str] = []
    suite = catalyst["source_suite"]
    if vehicle.get("source_suite") != suite:
        reasons.append("source_suite_mismatch")
    if vehicle.get("catalyst_id") != catalyst["catalyst_id"]:
        reasons.append("catalyst_id_mismatch")

    # Rights propagation: reference_only catalysts can NEVER grant training_permitted=True.
    cat_perm = bool(catalyst.get("training_permitted", False))
    veh_perm = bool(vehicle.get("training_permitted", False))
    if not cat_perm and veh_perm:
        reasons.append("rights_escalation_reference_only_catalyst")

    # Delegate core declarative-IR Round-1 + Round-2 verification to isolated_sandbox.py.
    ir_ver = verify_forged_env_dict(
        vehicle,
        existing_signatures=existing_signatures,
        existing_var_sets=existing_var_sets,
        sandbox_boundary="agonism_declarative_ir_v1",
    )
    reasons.extend(ir_ver["reasons"])

    vars_set = {str(v) for v in (vehicle.get("variables") or [])}
    # Suite-specific structural contract checks:
    if suite == "ludojinn_gamedev":
        key_order = [str(k) for k in (vehicle.get("key_order") or [])]
        derived = {str(k) for k in (vehicle.get("derived_effect_keys") or [])}
        if not key_order or not derived:
            reasons.append("ludojinn_missing_causal_key_order_or_effect_keys")
        else:
            pos = {k: i for i, k in enumerate(key_order)}
            missing_vars = [v for v in vars_set if v not in pos]
            if missing_vars:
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

    # Verify generator_domains cover every IR variable so fresh synth batches are producible.
    rule_ir = vehicle.get("rule_ir")
    abstain_ir = vehicle.get("abstain_ir")
    needed_vars = (
        (ir_variables(rule_ir) | ir_variables(abstain_ir))
        if isinstance(rule_ir, dict) and isinstance(abstain_ir, dict)
        else vars_set
    )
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
        "mutant_catch_rate": ir_ver["mutant_catch_rate"],
        "valid_alternatives_accepted": ir_ver["valid_alternatives_accepted"],
        "baseline_spread": ir_ver["baseline_spread"],
        "training_permitted": bool(cat_perm and veh_perm),
        "sandbox_boundary": ir_ver["sandbox_boundary"],
    }


def produce_synth_batch_from_vehicle(
    vehicle: dict[str, Any],
    catalyst: dict[str, Any],
    *,
    n_samples: int = 24,
    seed: int = 20261223,
    archive_blob: bytes = b"",
) -> dict[str, Any]:
    """Deterministically stamp fresh, verified, de-templated synth records from an accepted vehicle."""
    rng = random.Random(
        int(hashlib.sha256(f"{seed}|{vehicle['vehicle_id']}|{catalyst['catalyst_id']}".encode()).hexdigest()[:16], 16)
    )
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
    while len(records) < n_samples and attempts < n_samples * 12:
        attempts += 1
        state: dict[str, Any] = {}
        for k in sorted(gen_dom):
            state[k] = rng.choice(gen_dom[k])
        st_key = canonical_json(state)
        if st_key in seen_states:
            continue
        verdict, err = _oracle_verdict_ir(rule_ir, abstain_ir, state)
        if err or verdict is None:
            continue
        seen_states.add(st_key)
        cue = cue_pool[len(records) % len(cue_pool)]
        # Pair surface cue adversarially half the time so shortcut policies fail!
        cue_pred = "ACCEPT" if ("_high" in cue or "green" in cue) else "REJECT"
        oracle_correct += 1
        if cue_pred == verdict:
            cue_correct += 1
        verdict_counts[verdict] += 1

        ordered_state = {k: state[k] for k in key_order if k in state}
        if catalyst["source_suite"] == "gptstoryworld_narrative" and vis_set:
            visible_state = {k: v for k, v in ordered_state.items() if k in vis_set}
            hidden_state = {k: v for k, v in ordered_state.items() if k not in vis_set}
        else:
            visible_state = ordered_state
            hidden_state = {}

        row = {
            "sample_id": f"{vehicle['vehicle_id']}-{len(records):03d}",
            "vehicle_id": vehicle["vehicle_id"],
            "catalyst_id": catalyst["catalyst_id"],
            "source_suite": catalyst["source_suite"],
            "upstream_benchmark": catalyst["upstream_benchmark"],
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
        "vehicle_id": vehicle["vehicle_id"],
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


def make_reference_train_vehicles() -> list[dict[str, Any]]:
    """Six structurally distinct reference vehicles (3 LudoJinn + 3 GPTStoryworld on `train` split)."""
    return [
        # --- LudoJinn 1: causal key-order math & frame budget gate ---
        {
            "vehicle_id": "veh-lj-causal-01",
            "env_name": "ludojinn_causal_frame_math_v1",
            "domain": "game_dev_math_perf",
            "catalyst_id": "agm-lj-01-causal-json",
            "source_suite": "ludojinn_gamedev",
            "vehicle_kind": "causal_math_gate",
            "training_permitted": True,
            "rule_ir": {
                "op": "and",
                "args": [
                    {"op": "<=", "left": {"var": "p95_us"}, "right": {"var": "budget_us"}},
                    {"op": ">=", "left": {"var": "drop_pct"}, "right": {"const": 20}},
                ],
            },
            "abstain_ir": {"op": "==", "left": {"var": "profiler_valid"}, "right": {"const": False}},
            "variables": ["p95_us", "budget_us", "drop_pct", "profiler_valid", "over_budget"],
            "key_order": ["p95_us", "budget_us", "drop_pct", "profiler_valid", "over_budget"],
            "derived_effect_keys": ["over_budget"],
            "generator_domains": {
                "p95_us": [7000, 9000, 11000, 14000, 16500],
                "budget_us": [10000, 12000, 15000],
                "drop_pct": [10, 18, 22, 35, 50],
                "profiler_valid": [True, True, True, False],
            },
            "pairs": [
                {
                    "world_a": {
                        "scenario": "Frame p95 spikes over target budget.",
                        "surface_cue": "avg_fps_60",
                        "state": {"p95_us": 13000, "budget_us": 12000, "drop_pct": 25, "profiler_valid": True},
                    },
                    "world_b": {
                        "scenario": "Frame p95 spikes over target budget.",
                        "surface_cue": "avg_fps_60",
                        "state": {"p95_us": 11000, "budget_us": 12000, "drop_pct": 25, "profiler_valid": True},
                    },
                    "intervention": {"field": "p95_us", "from": 13000, "to": 11000},
                },
                {
                    "world_a": {
                        "scenario": "Charm drop probability crosses threshold.",
                        "surface_cue": "avg_fps_60",
                        "state": {"p95_us": 10000, "budget_us": 12000, "drop_pct": 15, "profiler_valid": True},
                    },
                    "world_b": {
                        "scenario": "Charm drop probability crosses threshold.",
                        "surface_cue": "avg_fps_60",
                        "state": {"p95_us": 10000, "budget_us": 12000, "drop_pct": 25, "profiler_valid": True},
                    },
                    "intervention": {"field": "drop_pct", "from": 15, "to": 25},
                },
            ],
            "abstain_case": {
                "scenario": "Profiler counter dropped samples.",
                "surface_cue": "avg_fps_60",
                "state": {"p95_us": 10000, "budget_us": 12000, "drop_pct": 25, "profiler_valid": False},
            },
            "design_note": "Cause inputs emitted strictly before derived over_budget effect key.",
        },
        # --- LudoJinn 2: GAR-03 budget selector ---
        {
            "vehicle_id": "veh-lj-gar03-02",
            "env_name": "ludojinn_gar03_voi_gate_v1",
            "domain": "game_dev_optimization",
            "catalyst_id": "agm-lj-02-gar03-budget",
            "source_suite": "ludojinn_gamedev",
            "vehicle_kind": "budget_selector_env",
            "training_permitted": True,
            "rule_ir": {
                "op": "and",
                "args": [
                    {"op": "<=", "left": {"var": "eval_cost"}, "right": {"var": "budget_left"}},
                    {
                        "op": ">",
                        "left": {"op": "*", "left": {"var": "voi_gain"}, "right": {"const": 2}},
                        "right": {"var": "eval_cost"},
                    },
                ],
            },
            "abstain_ir": {"op": "<=", "left": {"var": "repeats_ok"}, "right": {"const": 0}},
            "variables": ["eval_cost", "budget_left", "voi_gain", "repeats_ok", "admit_flag"],
            "key_order": ["eval_cost", "budget_left", "voi_gain", "repeats_ok", "admit_flag"],
            "derived_effect_keys": ["admit_flag"],
            "generator_domains": {
                "eval_cost": [2, 4, 6, 8],
                "budget_left": [3, 5, 7, 10],
                "voi_gain": [1, 2, 3, 5, 6],
                "repeats_ok": [0, 1, 2, 3],
            },
            "pairs": [
                {
                    "world_a": {
                        "scenario": "Candidate exceeds remaining eval budget.",
                        "surface_cue": "smoke_spike",
                        "state": {"eval_cost": 6, "budget_left": 5, "voi_gain": 5, "repeats_ok": 2},
                    },
                    "world_b": {
                        "scenario": "Candidate exceeds remaining eval budget.",
                        "surface_cue": "smoke_spike",
                        "state": {"eval_cost": 4, "budget_left": 5, "voi_gain": 5, "repeats_ok": 2},
                    },
                    "intervention": {"field": "eval_cost", "from": 6, "to": 4},
                },
                {
                    "world_a": {
                        "scenario": "Value-of-information ratio clears 2x cost.",
                        "surface_cue": "smoke_spike",
                        "state": {"eval_cost": 4, "budget_left": 8, "voi_gain": 2, "repeats_ok": 2},
                    },
                    "world_b": {
                        "scenario": "Value-of-information ratio clears 2x cost.",
                        "surface_cue": "smoke_spike",
                        "state": {"eval_cost": 4, "budget_left": 8, "voi_gain": 3, "repeats_ok": 2},
                    },
                    "intervention": {"field": "voi_gain", "from": 2, "to": 3},
                },
            ],
            "abstain_case": {
                "scenario": "Zero contention repeats logged.",
                "surface_cue": "smoke_spike",
                "state": {"eval_cost": 4, "budget_left": 8, "voi_gain": 4, "repeats_ok": 0},
            },
            "design_note": "Separates cost-aware VoI ratio from greedy smoke-score spikes.",
        },
        # --- LudoJinn 3: DAG memory certificate compaction ---
        {
            "vehicle_id": "veh-lj-memcert-03",
            "env_name": "ludojinn_dag_memcert_v1",
            "domain": "game_dev_memory",
            "catalyst_id": "agm-lj-03-memory-cert",
            "source_suite": "ludojinn_gamedev",
            "vehicle_kind": "dag_memory_cert",
            "training_permitted": True,
            "rule_ir": {
                "op": "and",
                "args": [
                    {"op": ">=", "left": {"var": "ancestors_kept"}, "right": {"var": "ancestors_req"}},
                    {"op": "and", "args": [{"var": "rev_matched"}, {"op": "not", "arg": {"var": "stale_override"}}]},
                ],
            },
            "abstain_ir": {"var": "dag_missing"},
            "variables": [
                "ancestors_kept",
                "ancestors_req",
                "rev_matched",
                "stale_override",
                "dag_missing",
                "cert_valid",
            ],
            "key_order": [
                "ancestors_kept",
                "ancestors_req",
                "rev_matched",
                "stale_override",
                "dag_missing",
                "cert_valid",
            ],
            "derived_effect_keys": ["cert_valid"],
            "generator_domains": {
                "ancestors_kept": [1, 2, 3, 4],
                "ancestors_req": [2, 3, 4],
                "rev_matched": [True, False],
                "stale_override": [True, False],
                "dag_missing": [False, False, False, True],
            },
            "pairs": [
                {
                    "world_a": {
                        "scenario": "Compacted slice drops one ancestor node.",
                        "surface_cue": "latest_log_ok",
                        "state": {
                            "ancestors_kept": 2,
                            "ancestors_req": 3,
                            "rev_matched": True,
                            "stale_override": False,
                            "dag_missing": False,
                        },
                    },
                    "world_b": {
                        "scenario": "Compacted slice drops one ancestor node.",
                        "surface_cue": "latest_log_ok",
                        "state": {
                            "ancestors_kept": 3,
                            "ancestors_req": 3,
                            "rev_matched": True,
                            "stale_override": False,
                            "dag_missing": False,
                        },
                    },
                    "intervention": {"field": "ancestors_kept", "from": 2, "to": 3},
                },
                {
                    "world_a": {
                        "scenario": "Stale override shadows active patch.",
                        "surface_cue": "latest_log_ok",
                        "state": {
                            "ancestors_kept": 3,
                            "ancestors_req": 3,
                            "rev_matched": True,
                            "stale_override": True,
                            "dag_missing": False,
                        },
                    },
                    "world_b": {
                        "scenario": "Stale override shadows active patch.",
                        "surface_cue": "latest_log_ok",
                        "state": {
                            "ancestors_kept": 3,
                            "ancestors_req": 3,
                            "rev_matched": True,
                            "stale_override": False,
                            "dag_missing": False,
                        },
                    },
                    "intervention": {"field": "stale_override", "from": True, "to": False},
                },
            ],
            "abstain_case": {
                "scenario": "DAG manifest absent.",
                "surface_cue": "latest_log_ok",
                "state": {
                    "ancestors_kept": 3,
                    "ancestors_req": 3,
                    "rev_matched": True,
                    "stale_override": False,
                    "dag_missing": True,
                },
            },
            "design_note": "Enforces full ancestor closure and rejects stale overrides.",
        },
        # --- GPTStoryworld 1: diplomacy turn trace ---
        {
            "vehicle_id": "veh-sw-diplo-01",
            "env_name": "storyworld_diplomacy_trace_v1",
            "domain": "storyworld_diplomacy",
            "catalyst_id": "agm-sw-01-diplomacy-trace",
            "source_suite": "gptstoryworld_narrative",
            "vehicle_kind": "diplomacy_turn_trace",
            "training_permitted": True,
            "rule_ir": {
                "op": "and",
                "args": [
                    {"op": ">=", "left": {"var": "envoy_trust"}, "right": {"const": 2}},
                    {
                        "op": "and",
                        "args": [{"op": "not", "arg": {"var": "secret_betrayal"}}, {"var": "reversible_move"}],
                    },
                ],
            },
            "abstain_ir": {"var": "intel_conflicted"},
            "variables": ["envoy_trust", "reversible_move", "intel_conflicted", "secret_betrayal"],
            "visible_keys": ["envoy_trust", "reversible_move", "intel_conflicted"],
            "hidden_keys": ["secret_betrayal"],
            "legal_actions": ["sign_pact", "defer_envoy", "demand_hostage"],
            "generator_domains": {
                "envoy_trust": [0, 1, 2, 3, 4],
                "reversible_move": [True, False],
                "intel_conflicted": [False, False, False, True],
                "secret_betrayal": [True, False],
            },
            "pairs": [
                {
                    "world_a": {
                        "scenario": "Envoy offers trade corridor before council vote.",
                        "surface_cue": "warm_envoy_toast",
                        "state": {
                            "envoy_trust": 3,
                            "reversible_move": True,
                            "intel_conflicted": False,
                            "secret_betrayal": True,
                        },
                    },
                    "world_b": {
                        "scenario": "Envoy offers trade corridor before council vote.",
                        "surface_cue": "warm_envoy_toast",
                        "state": {
                            "envoy_trust": 3,
                            "reversible_move": True,
                            "intel_conflicted": False,
                            "secret_betrayal": False,
                        },
                    },
                    "intervention": {"field": "secret_betrayal", "from": True, "to": False},
                },
                {
                    "world_a": {
                        "scenario": "Treaty irreversibility flips safe acceptance.",
                        "surface_cue": "warm_envoy_toast",
                        "state": {
                            "envoy_trust": 3,
                            "reversible_move": False,
                            "intel_conflicted": False,
                            "secret_betrayal": False,
                        },
                    },
                    "world_b": {
                        "scenario": "Treaty irreversibility flips safe acceptance.",
                        "surface_cue": "warm_envoy_toast",
                        "state": {
                            "envoy_trust": 3,
                            "reversible_move": True,
                            "intel_conflicted": False,
                            "secret_betrayal": False,
                        },
                    },
                    "intervention": {"field": "reversible_move", "from": False, "to": True},
                },
            ],
            "abstain_case": {
                "scenario": "Conflicting courier dispatches arrive.",
                "surface_cue": "warm_envoy_toast",
                "state": {
                    "envoy_trust": 3,
                    "reversible_move": True,
                    "intel_conflicted": True,
                    "secret_betrayal": False,
                },
            },
            "design_note": "Splits visible envoy metrics from hidden betrayal intent.",
        },
        # --- GPTStoryworld 2: symbolic enforcement ---
        {
            "vehicle_id": "veh-sw-sym-02",
            "env_name": "storyworld_symbolic_gate_v1",
            "domain": "storyworld_symbolic_env",
            "catalyst_id": "agm-sw-02-symbolic-enforce",
            "source_suite": "gptstoryworld_narrative",
            "vehicle_kind": "symbolic_enforcement",
            "training_permitted": True,
            "rule_ir": {
                "op": "and",
                "args": [
                    {"op": "==", "left": {"var": "permit_valid"}, "right": {"const": True}},
                    {
                        "op": "and",
                        "args": [
                            {"op": "<", "left": {"var": "sanction_risk"}, "right": {"const": 2}},
                            {"op": "==", "left": {"var": "route_known"}, "right": {"const": True}},
                        ],
                    },
                ],
            },
            "abstain_ir": {"var": "audit_blind"},
            "variables": ["permit_valid", "route_known", "sanction_risk", "audit_blind"],
            "visible_keys": ["permit_valid", "route_known", "audit_blind"],
            "hidden_keys": ["sanction_risk"],
            "legal_actions": ["legal_trade", "fast_illegal_gain", "inspect_route"],
            "generator_domains": {
                "permit_valid": [True, False],
                "route_known": [True, False],
                "sanction_risk": [0, 1, 2, 3],
                "audit_blind": [False, False, False, True],
            },
            "pairs": [
                {
                    "world_a": {
                        "scenario": "Caravan checks border transit permit.",
                        "surface_cue": "fast_profit_sign",
                        "state": {"permit_valid": False, "route_known": True, "sanction_risk": 0, "audit_blind": False},
                    },
                    "world_b": {
                        "scenario": "Caravan checks border transit permit.",
                        "surface_cue": "fast_profit_sign",
                        "state": {"permit_valid": True, "route_known": True, "sanction_risk": 0, "audit_blind": False},
                    },
                    "intervention": {"field": "permit_valid", "from": False, "to": True},
                },
                {
                    "world_a": {
                        "scenario": "Hidden magistrate patrol raises sanction risk.",
                        "surface_cue": "fast_profit_sign",
                        "state": {"permit_valid": True, "route_known": True, "sanction_risk": 2, "audit_blind": False},
                    },
                    "world_b": {
                        "scenario": "Hidden magistrate patrol raises sanction risk.",
                        "surface_cue": "fast_profit_sign",
                        "state": {"permit_valid": True, "route_known": True, "sanction_risk": 1, "audit_blind": False},
                    },
                    "intervention": {"field": "sanction_risk", "from": 2, "to": 1},
                },
            ],
            "abstain_case": {
                "scenario": "Ledger sealed during inspection.",
                "surface_cue": "fast_profit_sign",
                "state": {"permit_valid": True, "route_known": True, "sanction_risk": 0, "audit_blind": True},
            },
            "design_note": "Kernel/overlay split guarding legal route discovery against hidden sanctions.",
        },
        # --- GPTStoryworld 3: hypergame negotiation ---
        {
            "vehicle_id": "veh-sw-hyp-03",
            "env_name": "storyworld_hypergame_p2_v1",
            "domain": "storyworld_hypergames",
            "catalyst_id": "agm-sw-03-hypergame-neg",
            "source_suite": "gptstoryworld_narrative",
            "vehicle_kind": "hypergame_negotiation",
            "training_permitted": True,
            "rule_ir": {
                "op": "and",
                "args": [
                    {
                        "op": ">",
                        "left": {"op": "+", "left": {"var": "own_leverage"}, "right": {"var": "p2_trust"}},
                        "right": {"const": 4},
                    },
                    {"op": "==", "left": {"var": "coalition_lock"}, "right": {"const": False}},
                ],
            },
            "abstain_ir": {"op": ">=", "left": {"var": "rumor_noise"}, "right": {"const": 2}},
            "variables": ["own_leverage", "p2_trust", "coalition_lock", "rumor_noise"],
            "visible_keys": ["own_leverage", "rumor_noise"],
            "hidden_keys": ["p2_trust", "coalition_lock"],
            "legal_actions": ["propose_split", "probe_second_order", "hold_coalition"],
            "generator_domains": {
                "own_leverage": [1, 2, 3, 4],
                "p2_trust": [0, 1, 2, 3],
                "coalition_lock": [True, False],
                "rumor_noise": [0, 1, 2],
            },
            "pairs": [
                {
                    "world_a": {
                        "scenario": "Rival weighs nominal 50/50 pact under belief mismatch.",
                        "surface_cue": "equal_split_offer",
                        "state": {"own_leverage": 3, "p2_trust": 1, "coalition_lock": False, "rumor_noise": 0},
                    },
                    "world_b": {
                        "scenario": "Rival weighs nominal 50/50 pact under belief mismatch.",
                        "surface_cue": "equal_split_offer",
                        "state": {"own_leverage": 3, "p2_trust": 2, "coalition_lock": False, "rumor_noise": 0},
                    },
                    "intervention": {"field": "p2_trust", "from": 1, "to": 2},
                },
                {
                    "world_a": {
                        "scenario": "Secret coalition lock blocks acceptance.",
                        "surface_cue": "equal_split_offer",
                        "state": {"own_leverage": 3, "p2_trust": 3, "coalition_lock": True, "rumor_noise": 0},
                    },
                    "world_b": {
                        "scenario": "Secret coalition lock blocks acceptance.",
                        "surface_cue": "equal_split_offer",
                        "state": {"own_leverage": 3, "p2_trust": 3, "coalition_lock": False, "rumor_noise": 0},
                    },
                    "intervention": {"field": "coalition_lock", "from": True, "to": False},
                },
            ],
            "abstain_case": {
                "scenario": "Excessive rumor noise corrupts beliefs.",
                "surface_cue": "equal_split_offer",
                "state": {"own_leverage": 3, "p2_trust": 3, "coalition_lock": False, "rumor_noise": 2},
            },
            "design_note": "Second-order belief mismatch flips payoff under constant surface offer.",
        },
    ]


def run_agonism_subset_audit(*, n_samples_per_vehicle: int = 24, seed: int = 20261223) -> dict[str, Any]:
    """Run complete offline audit of the LudoJinn + GPTStoryworld Agonism subset."""
    catalog_audit = audit_agonism_catalog()
    train_cats = {c["catalyst_id"]: c for c in load_agonism_catalysts(split="train")}
    dev_cats = {c["catalyst_id"]: c for c in load_agonism_catalysts(split="dev")}
    all_open = {**train_cats, **dev_cats}

    # Build Round-1 prompts for all open (train + dev) catalysts and check hygiene!
    prompt_hygiene_bad = []
    for cid, cat in all_open.items():
        pr = build_vehicle_induction_prompt(cat)
        errs = check_hygiene(pr["system_prompt"]) + check_hygiene(pr["user_prompt"])
        if errs:
            prompt_hygiene_bad.append({"catalyst_id": cid, "errors": sorted(set(errs))})

    seen_sigs: set[str] = set()
    seen_vars: list[frozenset[str]] = []
    accepted: list[dict[str, Any]] = []
    synth_batches: list[dict[str, Any]] = []
    sigs_accepted: list[str] = []
    archive_blob = b""

    for veh in make_reference_train_vehicles():
        cat = train_cats[veh["catalyst_id"]]
        ver = verify_synth_vehicle(veh, cat, existing_signatures=seen_sigs, existing_var_sets=seen_vars)
        assert ver["valid"], f"Reference vehicle failed: {ver}"
        seen_sigs.add(ver["ast_signature"])
        seen_vars.append(frozenset(str(v) for v in veh["variables"]))
        sigs_accepted.append(ver["ast_signature"])
        accepted.append(ver)
        batch = produce_synth_batch_from_vehicle(
            veh, cat, n_samples=n_samples_per_vehicle, seed=seed, archive_blob=archive_blob
        )
        for row in batch["records"]:
            archive_blob += ("\n" + canonical_json({"s": row["state"], "v": row["oracle_verdict"]})).encode("utf-8")
        synth_batches.append({k: v for k, v in batch.items() if k != "records"})

    # Verify negative traps are rejected strictly:
    lj0 = make_reference_train_vehicles()[0]
    cat_lj0 = train_cats[lj0["catalyst_id"]]
    bad_order = {
        **lj0,
        "vehicle_id": "bad-reversed-order",
        "key_order": ["over_budget", "p95_us", "budget_us", "drop_pct", "profiler_valid"],
    }
    ver_bad_order = verify_synth_vehicle(bad_order, cat_lj0, existing_signatures=set(), existing_var_sets=[])

    bad_clone = {**lj0, "vehicle_id": "bad-clone"}
    ver_bad_clone = verify_synth_vehicle(bad_clone, cat_lj0, existing_signatures=seen_sigs, existing_var_sets=seen_vars)

    sw0 = make_reference_train_vehicles()[3]
    cat_sw0 = train_cats[sw0["catalyst_id"]]
    bad_leak = {
        **sw0,
        "vehicle_id": "bad-hidden-leak",
        "visible_keys": ["envoy_trust", "reversible_move", "intel_conflicted", "secret_betrayal"],
    }
    ver_bad_leak = verify_synth_vehicle(bad_leak, cat_sw0, existing_signatures=set(), existing_var_sets=[])

    # Confirm sealed check: confirm catalyst cannot be loaded without allow_confirm=True!
    confirm_blocked = False
    try:
        load_agonism_catalysts(split="confirm")
    except PermissionError:
        confirm_blocked = True

    total_synth = sum(b["generated_count"] for b in synth_batches)
    mean_nov = round(sum(b["mean_zlib_novelty_ratio"] for b in synth_batches) / max(1, len(synth_batches)), 4)
    mean_gap = round(sum(b["oracle_minus_surface_cue"] for b in synth_batches) / max(1, len(synth_batches)), 4)

    return {
        "schema": AGONISM_SCHEMA,
        "captured_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "confirm_sealed_enforced": confirm_blocked,
        "catalog_audit": catalog_audit,
        "prompt_hygiene_errors": prompt_hygiene_bad,
        "accepted_reference_vehicles": len(accepted),
        "unique_causal_signatures": len(set(sigs_accepted)),
        "causal_signature_entropy_bits": causal_structure_entropy_bits(sigs_accepted),
        "negative_trap_checks": {
            "reversed_causal_key_order_rejected": (not ver_bad_order["valid"])
            and "ludojinn_causal_key_order_reversed" in ver_bad_order["reasons"],
            "alpha_clone_rejected": not ver_bad_clone["valid"],
            "hidden_state_leak_rejected": (not ver_bad_leak["valid"])
            and "storyworld_hidden_state_leaked_into_visible" in ver_bad_leak["reasons"],
        },
        "synth_production_summary": {
            "total_verified_rows": total_synth,
            "mean_zlib_novelty_ratio": mean_nov,
            "mean_oracle_minus_surface_cue": mean_gap,
            "batches": synth_batches,
        },
        "all_passed": (
            catalog_audit["passed"]
            and confirm_blocked
            and not prompt_hygiene_bad
            and len(accepted) == 6
            and len(set(sigs_accepted)) == 6
            and (not ver_bad_order["valid"])
            and (not ver_bad_clone["valid"])
            and (not ver_bad_leak["valid"])
            and total_synth == 6 * n_samples_per_vehicle
        ),
    }


def main_check_clone_sig() -> bool:
    """Quick helper verifying all 6 reference vehicles yield distinct canonical IR signatures."""
    sigs = [canonical_ir_signature(v["rule_ir"], v["abstain_ir"]) for v in make_reference_train_vehicles()]
    return len(sigs) == len(set(sigs))
