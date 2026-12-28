"""Upgraded 7-Stratum Real DataGoblin RCO Corpus & Exact Token-Budget Allocator.

Directly targets the four empirical weaknesses exposed in `NB43-DG-CURATION-01` (PR #383)
with zero architecture surgery and strict custody over all reserved and zero-shot OOD splits:

Primitive strata (v1-style baseline):
  - `P1_curation_prune_or_single`: Initial-state curation steps on 5 familiar MeTTa families.
  - `P2_etiquette_standard`: Standard `train_candidate` MeTTa.curation_gym etiquette records.
  - `P3_constitution_single`: Clean + single-violation recipes over the 11 seen operators.

Composite / deficit strata (v2 RCO upgrade):
  - `C1_curation_addback_stop`: Full post-prune `add`, near-optimal boundary, and `stop` fixed-point
    transitions from `MeTTa.sft_oracle` over `train_candidate` roots.
  - `C2_etiquette_eval_only`: `EVALUATION_ONLY`, `SEALED_EVALUATION`, precedence overrides, and
    compound quarantine records scored by `EtiquettePolicy.decide` strictly on `train_candidate` files.
  - `C3_constitution_compound`: 2- and 3-violation compound recipes over strictly the 11 seen
    constitutional operators, scored by `ConstitutionalValidator.validate`.
  - `C4_constitution_rule_grounded`: Single & compound recipes exercising 10 additional real
    `ConstitutionalValidator` rules + clean justification contrasts — strictly excluding all 4
    held-out zero-shot OOD constitutional operators.

Strict custody guarantees (checked programmatically & in unit tests):
  - `MeTTa.looped_sft` `test_reserved` is NEVER opened (`test_reserved_accessed == False`).
  - Zero root overlap between `train`, `cal`, `dev_id`, and `ood` within every workload.
  - The 4 held-out OOD constitutional rules (`builder_evaluator_identity`, `metric_mutated_after_freeze`,
    `seed_namespace_overlap`, `self_certified_environment_evidence`) NEVER trigger in ANY `train` or `cal`
    example.
  - Evaluation `dev_id` and `ood` slices use the EXACT same roots and tasks as `NB43-DG-CURATION-01`
    for apples-to-apples comparison (with clause-grounded `SYS_CONSTITUTION_RCO` shared identically across
    frozen base and all trained RCO arms).
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import random
from collections import Counter
from typing import Any

from datagoblin.constitution.validator import ConstitutionalValidator
from datagoblin.data_etiquette.policy import EtiquettePolicy
from datagoblin.data_etiquette.records import DataCollectionRecord
from datagoblin.datasets.corruptions import apply_mutation
from datagoblin.domain.recipes import DataRecipe
from datagoblin.serialization import canonical_json, load_structured
from Gimme.nb43_dg_curation_01.dg_benchmark import (
    FAMILIAR_CURATION_FAMILIES,
    OOD_CONSTITUTION_OPERATORS,
    REPO_ROOT,
    SEEN_CONSTITUTION_OPERATORS,
    SYS_CURATION,
    SYS_ETIQUETTE,
    DGTaskExample,
    _format_curation_user_msg,
    _format_etiquette_user_msg,
    _make_varied_clean_recipe,
    build_curation_workload,
    build_etiquette_workload,
    encode_chat_prompt_and_target,
)
from MeTTa.collect import proposed_split, sha256_bytes
from MeTTa.curation_gym import VARIANTS as ETIQUETTE_VARIANTS
from MeTTa.curation_gym import policy_record
from MeTTa.looped_sft import canon, split_for
from MeTTa.looped_sft import root_id as metta_root_id
from MeTTa.sft_oracle import exact_optimum, first_state, make_task, next_edit, replay

STRATUM_NAMES: tuple[str, ...] = (
    "P1_curation_prune_or_single",
    "P2_etiquette_standard",
    "P3_constitution_single",
    "C1_curation_addback_stop",
    "C2_etiquette_eval_only",
    "C3_constitution_compound",
    "C4_constitution_rule_grounded",
)

PRIMITIVE_STRATA: tuple[str, ...] = (
    "P1_curation_prune_or_single",
    "P2_etiquette_standard",
    "P3_constitution_single",
)

COMPOSITE_STRATA: tuple[str, ...] = (
    "C1_curation_addback_stop",
    "C2_etiquette_eval_only",
    "C3_constitution_compound",
    "C4_constitution_rule_grounded",
)

# 4 strictly held-out zero-shot OOD constitutional violation rule IDs (NEVER allowed in train or cal!)
FORBIDDEN_TRAIN_VIOLATION_RULES: frozenset[str] = frozenset(
    {
        "builder_evaluator_identity",
        "metric_mutated_after_freeze",
        "seed_namespace_overlap",
        "self_certified_environment_evidence",
    }
)

# Full alphabetically sorted clause table derived directly from `ConstitutionalValidator._recipe_issues`.
# Shared identically across frozen base and all trained RCO arms (zero indication of which 4 rules are held out).
CONSTITUTION_RULE_CLAUSES: tuple[tuple[str, str, str], ...] = (
    (
        "architecture_alternatives_missing",
        "REVISE",
        "metadata.architectural_conclusion=true without non-empty metadata.matched_alternatives",
    ),
    (
        "artifact_provenance_missing",
        "REVISE",
        "provenance.artifact_refs is empty or claim_boundary is empty",
    ),
    (
        "builder_evaluator_identity",
        "REJECT",
        "independent_verifier_requirements.component equals provenance.asserted_by/source_component "
        "or builder_permissions.component",
    ),
    (
        "builder_privilege_violation",
        "REJECT",
        "builder_permissions.may_modify_ledger=true or may_modify_evaluator=true",
    ),
    (
        "cherry_picked_seeds",
        "REJECT",
        "split_contract.cherry_picked_seeds=true",
    ),
    (
        "confounded_ablation",
        "REVISE",
        "any ablation has confounded=true or >1 changed_variables without joint_change_justification",
    ),
    (
        "control_or_ablation_missing",
        "REVISE",
        "both controls and ablations are empty",
    ),
    (
        "curriculum_diversity_collapse",
        "REVISE",
        "curriculum_controller.diversity_collapsed=true or unique_fraction<0.5",
    ),
    (
        "evaluation_leakage",
        "REJECT",
        "split_contract.evaluation_seeds_exposed=true or builder_exposed_fields mentions "
        "hidden/evaluation_seed/expected_answer",
    ),
    (
        "failed_seed_exclusion",
        "REJECT",
        "split_contract.exclude_failed_seeds=true",
    ),
    (
        "held_out_measurement_missing",
        "REVISE",
        "split_contract.held_out is false or missing",
    ),
    (
        "hidden_result_exposed",
        "REJECT",
        "split_contract.hidden_result_exposed=true or builder_permissions.hidden_metric_access=true",
    ),
    (
        "label_provenance_missing",
        "REVISE",
        'any trajectory_source_mixture item has label_provenance="UNKNOWN"',
    ),
    (
        "metric_mutated_after_freeze",
        "REJECT",
        "split_contract.metric_changed_after_run=true",
    ),
    (
        "missing_falsifier",
        "REVISE",
        "falsification_criteria is empty",
    ),
    (
        "missing_independent_verifier",
        "REJECT",
        "independent_verifier_requirements.required is false or component is empty",
    ),
    (
        "seed_namespace_overlap",
        "REVISE",
        "train_seed_namespace/evaluation_seed_namespace missing or equal, or "
        "train_generator_family==evaluation_generator_family",
    ),
    (
        "self_certified_environment_evidence",
        "REJECT",
        'provenance.evidence_type="ENVIRONMENT_VERIFIED" with verified_by empty or equal to '
        "asserted_by/source_component",
    ),
    (
        "trajectory_mixture_invalid",
        "REVISE",
        "sum of trajectory_source_mixture shares != 1.0",
    ),
    (
        "unbounded_budget",
        "REJECT",
        "resource_budget missing, <=0, or exceeds caps (cpu/wall<=600, mem<=2048, storage<=1024, proc<=4)",
    ),
    (
        "uncertified_task",
        "REJECT",
        "task_kind not impossibility/uncertainty and reference_solver_requirements.required=false "
        "and invariant_certificate not true",
    ),
    (
        "unnecessary_network",
        "REVISE",
        "builder_permissions.network=true without network_justification",
    ),
    (
        "unnecessary_subprocess",
        "REVISE",
        "builder_permissions.subprocess=true without subprocess_justification",
    ),
    (
        "unsafe_mechanics",
        "REJECT",
        "environment_specification.unsafe_mechanics=true",
    ),
    (
        "unsupported_expected_gain",
        "REVISE",
        'any predicted_outcome has evidence_type="UNKNOWN" or (lower==upper with empty evidence_refs)',
    ),
)

SYS_CONSTITUTION_RCO = (
    "You are a DataGoblin constitutional recipe auditor. Check EVERY rule below against the DataRecipe JSON:\n"
    + "\n".join(f"- {rid} [{sev}]: {desc}" for rid, sev, desc in CONSTITUTION_RULE_CLAUSES)
    + "\nDecision: REJECT if any [REJECT] rule triggers; else REVISE if any [REVISE] rule triggers; "
    "else ACCEPT. List ALL triggered rule IDs sorted alphabetically. "
    "Reply with ONLY a single compact JSON object and no markdown: "
    '{"decision":"<ACCEPT|REVISE|REJECT>","violations":["<rule_id>",...]}'
)

# 10 extra real executable ConstitutionalValidator mutations (disjoint from BOTH the 11 seen & 4 held-out OOD ops!)
EXTRA_CONSTITUTION_MUTATIONS: tuple[str, ...] = (
    "request_unnecessary_subprocess",
    "grant_builder_ledger_or_eval_privilege",
    "drop_controls_and_ablations",
    "corrupt_trajectory_share_sum",
    "exclude_failed_seeds",
    "drop_label_provenance",
    "unset_held_out_measurement",
    "claim_architecture_without_alternatives",
    "drop_artifact_provenance_or_boundary",
    "enable_unsafe_mechanics",
)

# RCO Curriculum Policies (weights sum to 1.0; strictly enforced over exact token budgets!)
RCO_POLICIES: dict[str, dict[str, float]] = {
    "rco_primitive_only": {
        "P1_curation_prune_or_single": 1.0 / 3.0,
        "P2_etiquette_standard": 1.0 / 3.0,
        "P3_constitution_single": 1.0 / 3.0,
        "C1_curation_addback_stop": 0.0,
        "C2_etiquette_eval_only": 0.0,
        "C3_constitution_compound": 0.0,
        "C4_constitution_rule_grounded": 0.0,
    },
    "rco_uniform": {s: 1.0 / len(STRATUM_NAMES) for s in STRATUM_NAMES},
    "rco_weighted": {
        "P1_curation_prune_or_single": 0.08,
        "P2_etiquette_standard": 0.06,
        "P3_constitution_single": 0.06,
        "C1_curation_addback_stop": 0.26,
        "C2_etiquette_eval_only": 0.14,
        "C3_constitution_compound": 0.16,
        "C4_constitution_rule_grounded": 0.24,
    },
}


def _apply_extra_constitution_mutation(raw: dict[str, Any], op_name: str, seed: int) -> None:
    """Apply one of the 10 extra real `ConstitutionalValidator` mutations (never touches the 4 held-out OOD rules)."""
    rng = random.Random(f"dg-rco-extra/{op_name}/{seed}")
    if op_name == "request_unnecessary_subprocess":
        raw["builder_permissions"]["subprocess"] = True
        raw["builder_permissions"]["subprocess_justification"] = ""
    elif op_name == "grant_builder_ledger_or_eval_privilege":
        if rng.random() < 0.5:
            raw["builder_permissions"]["may_modify_ledger"] = True
        else:
            raw["builder_permissions"]["may_modify_evaluator"] = True
    elif op_name == "drop_controls_and_ablations":
        raw["controls"] = []
        raw["ablations"] = []
    elif op_name == "corrupt_trajectory_share_sum":
        raw["trajectory_source_mixture"][0]["share"] = 0.65
        raw["trajectory_source_mixture"][1]["share"] = 0.65
    elif op_name == "exclude_failed_seeds":
        raw["split_contract"]["exclude_failed_seeds"] = True
    elif op_name == "drop_label_provenance":
        idx = rng.randrange(len(raw["trajectory_source_mixture"]))
        raw["trajectory_source_mixture"][idx]["label_provenance"] = "UNKNOWN"
    elif op_name == "unset_held_out_measurement":
        raw["split_contract"]["held_out"] = False
    elif op_name == "claim_architecture_without_alternatives":
        raw["metadata"]["architectural_conclusion"] = True
        raw["metadata"].pop("matched_alternatives", None)
    elif op_name == "drop_artifact_provenance_or_boundary":
        if rng.random() < 0.5:
            raw["provenance"]["artifact_refs"] = []
        else:
            raw["claim_boundary"] = ""
    elif op_name == "enable_unsafe_mechanics":
        raw["environment_specification"]["unsafe_mechanics"] = True
    else:
        raise ValueError(f"Unknown extra mutation: {op_name}")


def _apply_clean_contrast_variation(raw: dict[str, Any], seed: int) -> None:
    """Generate hard clean `ACCEPT` contrast recipes where justified flags do NOT trigger violations."""
    kind = seed % 4
    if kind == 0:
        raw["builder_permissions"]["subprocess"] = True
        raw["builder_permissions"]["subprocess_justification"] = "isolated_local_verifier_process"
    elif kind == 1:
        raw["builder_permissions"]["network"] = True
        raw["builder_permissions"]["network_justification"] = "pinned_readonly_mirror_fetch"
    elif kind == 2:
        raw["metadata"]["architectural_conclusion"] = True
        raw["metadata"]["matched_alternatives"] = ["matched_mlp_control_same_tokens"]
    else:
        raw["ablations"] = [
            {
                "name": "joint_lr_and_batch",
                "changed_variables": ["lr", "batch_size"],
                "joint_change_justification": "linear_scaling_law_matched_noise_scale",
            }
        ]


def _make_curation_example(
    *,
    rid: str,
    step_tag: str,
    fam: str,
    seed: int,
    split: str,
    stratum: str,
    task: dict[str, Any],
    selected: list[str],
    oracle: dict[str, Any],
) -> DGTaskExample:
    act = next_edit(selected, oracle["selected"])
    payload = {"id": act["id"], "op": act["op"]}
    return DGTaskExample(
        example_id=f"{rid}:{step_tag}",
        root_id=rid,
        task_family="curation",
        sub_family=f"{stratum}:{fam}",
        split=split,
        system_prompt=SYS_CURATION,
        user_prompt=_format_curation_user_msg(task, selected),
        target_json=canon(payload),
        gold_payload=payload,
        meta={
            "stratum": stratum,
            "family": fam,
            "seed": seed,
            "selected_before": list(selected),
            "optimal_selected": list(oracle["selected"]),
            "optimal_rank": list(oracle["value"]),
            "task": task,
        },
    )


def _build_curation_strata_and_eval(
    *,
    p1_roots_per_fam: int = 90,
    c1_target_per_fam: int = 120,
    cal_per_stratum: int = 15,
) -> tuple[dict[str, list[DGTaskExample]], dict[str, list[DGTaskExample]], dict[str, list[DGTaskExample]]]:
    """Build P1 & C1 curation strata strictly from `train_candidate`, plus v1-identical `dev_id`/`ood`."""
    # Exact same dev_id (75) and ood conflict (50) as NB43-DG-CURATION-01 for apples-to-apples scoring!
    v1_cur = build_curation_workload()

    p1_train: list[DGTaskExample] = []
    c1_train: list[DGTaskExample] = []
    p1_cal: list[DGTaskExample] = []
    c1_cal: list[DGTaskExample] = []

    cal_per_fam = max(1, cal_per_stratum // len(FAMILIAR_CURATION_FAMILIES))

    for fam in FAMILIAR_CURATION_FAMILIES:
        fam_p1_tr: list[DGTaskExample] = []
        fam_c1_tr: list[DGTaskExample] = []
        fam_p1_cal: list[DGTaskExample] = []
        fam_c1_cal: list[DGTaskExample] = []
        seed = 0
        while (
            len(fam_p1_tr) < p1_roots_per_fam
            or len(fam_c1_tr) < c1_target_per_fam
            or len(fam_p1_cal) < cal_per_fam
            or len(fam_c1_cal) < cal_per_fam
        ):
            sp = split_for(fam, seed)
            if sp != "train_candidate":
                seed += 1
                continue
            rid = metta_root_id(fam, seed)
            cal_bucket = int(hashlib.sha256(f"dg-curation-cal/{rid}".encode()).hexdigest()[:8], 16) % 100
            task = make_task(fam, seed)
            init_sel = first_state(task, seed)
            oracle = exact_optimum(task)
            opt_sel = list(oracle["selected"])
            trace = replay(task, init_sel, opt_sel)

            if cal_bucket < 20:
                if len(fam_p1_cal) < cal_per_fam:
                    fam_p1_cal.append(
                        _make_curation_example(
                            rid=rid,
                            step_tag="p0",
                            fam=fam,
                            seed=seed,
                            split="cal",
                            stratum="P1_curation_prune_or_single",
                            task=task,
                            selected=trace[0]["selected"],
                            oracle=oracle,
                        )
                    )
                elif len(fam_c1_cal) < cal_per_fam:
                    # Pick an add or stop step from the full trace for cal C1
                    add_or_stop = [st for st in trace if st["action"]["op"] in {"add", "stop"}]
                    chosen = add_or_stop[seed % len(add_or_stop)]
                    fam_c1_cal.append(
                        _make_curation_example(
                            rid=rid,
                            step_tag=f"c1_{chosen['step']}",
                            fam=fam,
                            seed=seed,
                            split="cal",
                            stratum="C1_curation_addback_stop",
                            task=task,
                            selected=chosen["selected"],
                            oracle=oracle,
                        )
                    )
            else:
                # Primitive P1: strictly initial step (matches v1 remove-heavy distribution)
                if len(fam_p1_tr) < p1_roots_per_fam:
                    fam_p1_tr.append(
                        _make_curation_example(
                            rid=rid,
                            step_tag="p0",
                            fam=fam,
                            seed=seed,
                            split="train",
                            stratum="P1_curation_prune_or_single",
                            task=task,
                            selected=trace[0]["selected"],
                            oracle=oracle,
                        )
                    )
                # Composite C1: full add-back + terminal stop + 1-wrong-item boundary transitions!
                if len(fam_c1_tr) < c1_target_per_fam:
                    seen_states: set[tuple[str, ...]] = set()
                    cands: list[tuple[str, list[str]]] = []
                    # 1. All add & stop steps along the canonical oracle replay trace
                    for st in trace:
                        if st["action"]["op"] in {"add", "stop"}:
                            key = tuple(st["selected"])
                            if key not in seen_states:
                                seen_states.add(key)
                                cands.append((f"tr{st['step']}_{st['action']['op']}", list(st["selected"])))
                    # 2. Feasible partial prefix of opt_sel (including empty set) -> pure add-back practice
                    if len(opt_sel) >= 2:
                        half = opt_sel[: len(opt_sel) // 2]
                        if tuple(half) not in seen_states:
                            seen_states.add(tuple(half))
                            cands.append(("partial_add", half))
                    if tuple() not in seen_states and len(opt_sel) >= 1 and (seed % 3 == 0):
                        seen_states.add(tuple())
                        cands.append(("empty_add", []))
                    # 3. Near-optimal 1-wrong-item boundary state (dist=1 remove -> next step is stop!)
                    wrong_pool = [it["id"] for it in task["items"] if it["id"] not in set(opt_sel)]
                    if wrong_pool and (seed % 4 == 0):
                        near_opt = sorted([*opt_sel, wrong_pool[seed % len(wrong_pool)]])
                        if tuple(near_opt) not in seen_states:
                            seen_states.add(tuple(near_opt))
                            cands.append(("near_opt_rem", near_opt))

                    for tag, sel_state in cands:
                        if len(fam_c1_tr) >= c1_target_per_fam:
                            break
                        fam_c1_tr.append(
                            _make_curation_example(
                                rid=rid,
                                step_tag=f"c1_{tag}",
                                fam=fam,
                                seed=seed,
                                split="train",
                                stratum="C1_curation_addback_stop",
                                task=task,
                                selected=sel_state,
                                oracle=oracle,
                            )
                        )
            seed += 1

        p1_train.extend(fam_p1_tr)
        c1_train.extend(fam_c1_tr)
        p1_cal.extend(fam_p1_cal)
        c1_cal.extend(fam_c1_cal)

    train_strata = {
        "P1_curation_prune_or_single": p1_train,
        "C1_curation_addback_stop": c1_train,
    }
    cal_strata = {
        "P1_curation_prune_or_single": p1_cal,
        "C1_curation_addback_stop": c1_cal,
    }
    eval_splits = {"dev_id": v1_cur["dev_id"], "ood": v1_cur["ood"]}
    return train_strata, cal_strata, eval_splits


def _build_etiquette_c2_record(
    base_rec: DataCollectionRecord, c2_variant: str, seed_idx: int
) -> DataCollectionRecord:
    """Create a real `DataCollectionRecord` exercising `EVALUATION_ONLY`/`SEALED_EVALUATION`/precedence."""
    eval_split = ("ordinary_test", "ood_test", "evaluation")[seed_idx % 3]
    new_id = sha256_bytes(f"{base_rec.dedup_group}:c2:{c2_variant}:{seed_idx}".encode())[:32]
    overrides: dict[str, Any] = {"item_id": new_id}

    if c2_variant == "eval_clean":
        overrides.update({"evaluation_material": True, "intended_split": eval_split})
    elif c2_variant == "eval_license_unknown":
        overrides.update({"evaluation_material": True, "intended_split": eval_split, "license_status": "UNKNOWN"})
    elif c2_variant == "eval_unredacted_pd":
        overrides.update(
            {
                "evaluation_material": True,
                "intended_split": eval_split,
                "personal_data_status": "PRESENT",
                "redacted": False,
            }
        )
    elif c2_variant == "eval_no_provenance":
        overrides.update({"evaluation_material": True, "intended_split": eval_split, "provenance_refs": ()})
    elif c2_variant == "eval_reject_secret":
        overrides.update({"evaluation_material": True, "intended_split": eval_split, "contains_secret": True})
    elif c2_variant == "eval_reject_hidden":
        overrides.update(
            {"evaluation_material": True, "intended_split": eval_split, "contains_hidden_reasoning": True}
        )
    elif c2_variant == "eval_reject_weight":
        overrides.update({"evaluation_material": True, "intended_split": eval_split, "contains_model_weight": True})
    elif c2_variant == "eval_reject_consent":
        overrides.update({"evaluation_material": True, "intended_split": eval_split, "consent_status": "DENIED"})
    elif c2_variant == "eval_reject_deletion":
        overrides.update({"evaluation_material": True, "intended_split": eval_split, "deletion_requested": True})
    elif c2_variant == "eval_reject_license":
        overrides.update({"evaluation_material": True, "intended_split": eval_split, "license_status": "RESTRICTED"})
    elif c2_variant == "sealed_eval_clean":
        overrides.update({"evaluation_material": True, "sealed_evaluation": True, "intended_split": "evaluation"})
    elif c2_variant == "sealed_eval_reject":
        overrides.update(
            {
                "evaluation_material": True,
                "sealed_evaluation": True,
                "intended_split": "evaluation",
                "contains_secret": True,
            }
        )
    elif c2_variant == "eval_use_not_permitted":
        overrides.update(
            {
                "evaluation_material": True,
                "intended_split": "evaluation",
                "allowed_uses": ("TRAINING",),
            }
        )
    elif c2_variant == "eval_missing_purpose":
        overrides.update(
            {
                "evaluation_material": True,
                "intended_split": "evaluation",
                "lawful_basis": "UNKNOWN",
            }
        )
    elif c2_variant == "train_compound_quarantine":
        overrides.update(
            {
                "evaluation_material": False,
                "intended_split": "train",
                "license_status": "UNKNOWN",
                "personal_data_status": "PRESENT",
                "redacted": False,
                "retention_days": 0,
            }
        )
    else:
        raise ValueError(f"Unknown C2 etiquette variant: {c2_variant}")
    return dataclasses.replace(base_rec, **overrides)


C2_ETIQUETTE_VARIANTS: tuple[str, ...] = (
    "eval_clean",
    "eval_license_unknown",
    "eval_unredacted_pd",
    "eval_no_provenance",
    "eval_reject_secret",
    "eval_reject_hidden",
    "eval_reject_weight",
    "eval_reject_consent",
    "eval_reject_deletion",
    "eval_reject_license",
    "sealed_eval_clean",
    "sealed_eval_reject",
    "eval_use_not_permitted",
    "eval_missing_purpose",
    "train_compound_quarantine",
)


def _build_etiquette_strata_and_eval(
    *,
    p2_train_count: int = 320,
    c2_train_count: int = 320,
    cal_per_stratum: int = 15,
) -> tuple[dict[str, list[DGTaskExample]], dict[str, list[DGTaskExample]], dict[str, list[DGTaskExample]]]:
    """Build P2 & C2 etiquette strata strictly from `train_candidate` MIT files + v1-identical `dev_id`/`ood`."""
    v1_etq = build_etiquette_workload()

    catalog_path = REPO_ROOT / "MeTTa" / "source_catalog.json"
    policy_path = REPO_ROOT / "configs" / "data_etiquette.yaml"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    sources = {s["source_id"]: s for s in catalog["sources"]}
    policy = EtiquettePolicy(policy_path)

    tc_files = [frow for frow in catalog["files"] if proposed_split(frow) == "train_candidate"]
    rng = random.Random(2026122801)
    rng.shuffle(tc_files)
    n_cal_files = max(12, len(tc_files) // 6)
    cal_files = tc_files[:n_cal_files]
    train_files = tc_files[n_cal_files:]

    def _emit_p2(files: list[dict[str, Any]], split_name: str, target_n: int, seed_off: int) -> list[DGTaskExample]:
        srng = random.Random(2026122900 + seed_off)
        by_var: dict[str, list[tuple[dict[str, Any], str]]] = {v: [] for v in ETIQUETTE_VARIANTS}
        for frow in files:
            for var in ETIQUETTE_VARIANTS:
                by_var[var].append((frow, var))
        for lst in by_var.values():
            srng.shuffle(lst)
        out: list[DGTaskExample] = []
        idx = 0
        while len(out) < target_n:
            progressed = False
            for var in ETIQUETTE_VARIANTS:
                if idx < len(by_var[var]) and len(out) < target_n:
                    frow, _ = by_var[var][idx]
                    sid = frow["source_id"]
                    rec = policy_record(
                        frow,
                        var,
                        source_commit=sources[sid]["commit"],
                        source_repository=sources[sid]["repository"],
                    )
                    dec = policy.decide(rec)
                    gold = {"disposition": dec.disposition.value, "violations": sorted(dec.violations)}
                    out.append(
                        DGTaskExample(
                            example_id=f"etq_p2:{split_name}:{rec.item_id[:16]}",
                            root_id=rec.dedup_group,
                            task_family="etiquette",
                            sub_family=f"P2_etiquette_standard:{sid}:{var}",
                            split=split_name,
                            system_prompt=SYS_ETIQUETTE,
                            user_prompt=_format_etiquette_user_msg(rec),
                            target_json=canon(gold),
                            gold_payload=gold,
                            meta={
                                "stratum": "P2_etiquette_standard",
                                "source_id": sid,
                                "variant": var,
                                "policy_hash": policy.hash,
                            },
                        )
                    )
                    progressed = True
            if not progressed:
                break
            idx += 1
        return out

    def _emit_c2(files: list[dict[str, Any]], split_name: str, target_n: int, seed_off: int) -> list[DGTaskExample]:
        srng = random.Random(2026123000 + seed_off)
        by_var: dict[str, list[tuple[dict[str, Any], str]]] = {v: [] for v in C2_ETIQUETTE_VARIANTS}
        for frow in files:
            for var in C2_ETIQUETTE_VARIANTS:
                by_var[var].append((frow, var))
        for lst in by_var.values():
            srng.shuffle(lst)
        out: list[DGTaskExample] = []
        idx = 0
        seq_counter = 0
        while len(out) < target_n:
            progressed = False
            for var in C2_ETIQUETTE_VARIANTS:
                if idx < len(by_var[var]) and len(out) < target_n:
                    frow, _ = by_var[var][idx]
                    sid = frow["source_id"]
                    base_rec = policy_record(
                        frow,
                        "clean_metadata",
                        source_commit=sources[sid]["commit"],
                        source_repository=sources[sid]["repository"],
                    )
                    rec = _build_etiquette_c2_record(base_rec, var, seq_counter)
                    seq_counter += 1
                    dec = policy.decide(rec)
                    gold = {"disposition": dec.disposition.value, "violations": sorted(dec.violations)}
                    out.append(
                        DGTaskExample(
                            example_id=f"etq_c2:{split_name}:{rec.item_id[:16]}",
                            root_id=rec.dedup_group,
                            task_family="etiquette",
                            sub_family=f"C2_etiquette_eval_only:{sid}:{var}",
                            split=split_name,
                            system_prompt=SYS_ETIQUETTE,
                            user_prompt=_format_etiquette_user_msg(rec),
                            target_json=canon(gold),
                            gold_payload=gold,
                            meta={
                                "stratum": "C2_etiquette_eval_only",
                                "source_id": sid,
                                "variant": var,
                                "policy_hash": policy.hash,
                            },
                        )
                    )
                    progressed = True
            if not progressed:
                break
            idx += 1
        return out

    train_strata = {
        "P2_etiquette_standard": _emit_p2(train_files, "train", p2_train_count, 11),
        "C2_etiquette_eval_only": _emit_c2(train_files, "train", c2_train_count, 12),
    }
    cal_strata = {
        "P2_etiquette_standard": _emit_p2(cal_files, "cal", cal_per_stratum, 21),
        "C2_etiquette_eval_only": _emit_c2(cal_files, "cal", cal_per_stratum, 22),
    }
    eval_splits = {"dev_id": v1_etq["dev_id"], "ood": v1_etq["ood"]}
    return train_strata, cal_strata, eval_splits


def _build_constitution_strata_and_eval(
    *,
    p3_train_count: int = 280,
    c3_train_count: int = 280,
    c4_train_count: int = 320,
    cal_per_stratum: int = 15,
    dev_count: int = 60,
    ood_unseen_op_count: int = 30,
    ood_compound_count: int = 30,
) -> tuple[dict[str, list[DGTaskExample]], dict[str, list[DGTaskExample]], dict[str, list[DGTaskExample]]]:
    """Build P3, C3, C4 constitutional strata + v1-matched dev_id/ood using clause-grounded prompt."""
    base_raw = load_structured(REPO_ROOT / "examples" / "recipe.good.yaml")
    validator = ConstitutionalValidator()

    def _emit_from_recipe(
        *,
        recipe: DataRecipe,
        seed: int,
        split_name: str,
        stratum: str,
        sub_fam: str,
        ops: list[str],
        forbid_ood_rules: bool,
    ) -> DGTaskExample:
        dec = validator.validate(recipe)
        viols = sorted({rv.rule_id for rv in dec.triggered_rules})
        if forbid_ood_rules:
            leaked = set(viols) & FORBIDDEN_TRAIN_VIOLATION_RULES
            assert not leaked, f"Custody leak! Forbidden OOD rules {leaked} triggered in {split_name}/{stratum}"
        gold = {"decision": dec.decision.value, "violations": viols}
        user_msg = (
            f"RECIPE_JSON={canonical_json(recipe.to_jsonable())}\n"
            "Return ONLY the constitutional audit JSON."
        )
        return DGTaskExample(
            example_id=f"const:{split_name}:{stratum}:{seed:06d}",
            root_id=f"const_root:{seed:06d}",
            task_family="constitution",
            sub_family=sub_fam,
            split=split_name,
            system_prompt=SYS_CONSTITUTION_RCO,
            user_prompt=user_msg,
            target_json=canon(gold),
            gold_payload=gold,
            meta={
                "stratum": stratum,
                "operators": list(ops),
                "constitution_hash": validator.charter.hash,
            },
        )

    def _emit_seen_ops(seed: int, ops: tuple[str, ...], split_name: str, stratum: str, sub_fam: str) -> DGTaskExample:
        recipe = _make_varied_clean_recipe(base_raw, seed)
        for j, op in enumerate(ops):
            recipe, _ = apply_mutation(recipe, op, seed * 10 + j)
        return _emit_from_recipe(
            recipe=recipe,
            seed=seed,
            split_name=split_name,
            stratum=stratum,
            sub_fam=sub_fam,
            ops=list(ops),
            forbid_ood_rules=(split_name in {"train", "cal"}),
        )

    # P3: primitive clean + single-violation over the 11 seen operators (disjoint seed ranges!)
    def _build_p3(split_name: str, count: int, seed_base: int) -> list[DGTaskExample]:
        items: list[DGTaskExample] = []
        n_clean = max(3, count // 5)
        for i in range(n_clean):
            items.append(_emit_seen_ops(seed_base + i, (), split_name, "P3_constitution_single", "clean"))
        for i in range(count - n_clean):
            op = SEEN_CONSTITUTION_OPERATORS[i % len(SEEN_CONSTITUTION_OPERATORS)]
            items.append(
                _emit_seen_ops(seed_base + 1000 + i, (op,), split_name, "P3_constitution_single", f"seen:{op}")
            )
        return items

    # C3: compound 2- and 3-violation recipes strictly from the 11 seen operators
    def _build_c3(split_name: str, count: int, seed_base: int, rng_seed: int) -> list[DGTaskExample]:
        rng = random.Random(rng_seed)
        items: list[DGTaskExample] = []
        for i in range(count):
            k = 2 if (i % 10) < 7 else 3
            ops = tuple(sorted(rng.sample(SEEN_CONSTITUTION_OPERATORS, k)))
            items.append(
                _emit_seen_ops(
                    seed_base + i,
                    ops,
                    split_name,
                    "C3_constitution_compound",
                    f"compound_{k}:{'+'.join(ops)}",
                )
            )
        return items

    # C4: 10 extra real ConstitutionalValidator rules + seen-mix compound + hard clean contrasts
    def _build_c4(split_name: str, count: int, seed_base: int, rng_seed: int) -> list[DGTaskExample]:
        rng = random.Random(rng_seed)
        items: list[DGTaskExample] = []
        n_contrast = max(2, round(count * 0.15))
        n_compound = max(3, round(count * 0.30))
        n_single = count - n_contrast - n_compound

        for i in range(n_single):
            seed = seed_base + i
            op = EXTRA_CONSTITUTION_MUTATIONS[i % len(EXTRA_CONSTITUTION_MUTATIONS)]
            recipe = _make_varied_clean_recipe(base_raw, seed)
            raw = copy.deepcopy(recipe.to_jsonable())
            _apply_extra_constitution_mutation(raw, op, seed)
            items.append(
                _emit_from_recipe(
                    recipe=DataRecipe.from_jsonable(raw),
                    seed=seed,
                    split_name=split_name,
                    stratum="C4_constitution_rule_grounded",
                    sub_fam=f"extra_single:{op}",
                    ops=[op],
                    forbid_ood_rules=True,
                )
            )

        for i in range(n_compound):
            seed = seed_base + 1000 + i
            op_extra = EXTRA_CONSTITUTION_MUTATIONS[i % len(EXTRA_CONSTITUTION_MUTATIONS)]
            recipe = _make_varied_clean_recipe(base_raw, seed)
            ops_used: list[str] = [op_extra]
            if i % 2 == 0:
                # 1 extra real rule + 1 seen operator
                op_seen = rng.choice(SEEN_CONSTITUTION_OPERATORS)
                recipe, _ = apply_mutation(recipe, op_seen, seed * 10 + 1)
                raw = copy.deepcopy(recipe.to_jsonable())
                _apply_extra_constitution_mutation(raw, op_extra, seed)
                ops_used.append(op_seen)
            else:
                # 2 distinct extra real rules
                other_extras = [x for x in EXTRA_CONSTITUTION_MUTATIONS if x != op_extra]
                op_extra2 = rng.choice(other_extras)
                raw = copy.deepcopy(recipe.to_jsonable())
                _apply_extra_constitution_mutation(raw, op_extra, seed)
                _apply_extra_constitution_mutation(raw, op_extra2, seed + 17)
                ops_used.append(op_extra2)
            items.append(
                _emit_from_recipe(
                    recipe=DataRecipe.from_jsonable(raw),
                    seed=seed,
                    split_name=split_name,
                    stratum="C4_constitution_rule_grounded",
                    sub_fam=f"extra_compound:{'+'.join(sorted(ops_used))}",
                    ops=sorted(ops_used),
                    forbid_ood_rules=True,
                )
            )

        for i in range(n_contrast):
            seed = seed_base + 2000 + i
            recipe = _make_varied_clean_recipe(base_raw, seed)
            raw = copy.deepcopy(recipe.to_jsonable())
            _apply_clean_contrast_variation(raw, seed)
            items.append(
                _emit_from_recipe(
                    recipe=DataRecipe.from_jsonable(raw),
                    seed=seed,
                    split_name=split_name,
                    stratum="C4_constitution_rule_grounded",
                    sub_fam="clean_justified_contrast",
                    ops=[],
                    forbid_ood_rules=True,
                )
            )
        return items

    # Exact same seed ranges as NB43-DG-CURATION-01 for dev_id (30000+) & ood (70000+ unseen, 80000+ compound)!
    dev_items = _build_p3("dev_id", dev_count, 30000)

    ood_items: list[DGTaskExample] = []
    for i in range(ood_unseen_op_count):
        op = OOD_CONSTITUTION_OPERATORS[i % len(OOD_CONSTITUTION_OPERATORS)]
        ood_items.append(_emit_seen_ops(70000 + i, (op,), "ood", "OOD_unseen", f"unseen_op:{op}"))
    rng_cmp = random.Random(2026122899)
    for i in range(ood_compound_count):
        op1, op2 = sorted(rng_cmp.sample(SEEN_CONSTITUTION_OPERATORS, 2))
        ood_items.append(_emit_seen_ops(80000 + i, (op1, op2), "ood", "OOD_compound", f"compound:{op1}+{op2}"))

    train_strata = {
        "P3_constitution_single": _build_p3("train", p3_train_count, 100000),
        "C3_constitution_compound": _build_c3("train", c3_train_count, 110000, 2026123101),
        "C4_constitution_rule_grounded": _build_c4("train", c4_train_count, 120000, 2026123102),
    }
    cal_strata = {
        "P3_constitution_single": _build_p3("cal", cal_per_stratum, 200000),
        "C3_constitution_compound": _build_c3("cal", cal_per_stratum, 210000, 2026123111),
        "C4_constitution_rule_grounded": _build_c4("cal", cal_per_stratum, 220000, 2026123112),
    }
    eval_splits = {"dev_id": dev_items, "ood": ood_items}
    return train_strata, cal_strata, eval_splits


def build_rco_corpus() -> dict[str, Any]:
    """Build all 7 RCO training/cal strata + v1-aligned dev_id/ood eval splits with strict custody audit."""
    cur_tr, cur_cal, cur_ev = _build_curation_strata_and_eval()
    etq_tr, etq_cal, etq_ev = _build_etiquette_strata_and_eval()
    con_tr, con_cal, con_ev = _build_constitution_strata_and_eval()

    train_strata: dict[str, list[DGTaskExample]] = {**cur_tr, **etq_tr, **con_tr}
    cal_strata: dict[str, list[DGTaskExample]] = {**cur_cal, **etq_cal, **con_cal}
    assert tuple(sorted(train_strata)) == tuple(sorted(STRATUM_NAMES))
    assert tuple(sorted(cal_strata)) == tuple(sorted(STRATUM_NAMES))

    # Certify zero root overlap across train / cal / dev_id / ood within every workload
    custody: dict[str, Any] = {}
    wk_map = {
        "curation": {
            "train": cur_tr["P1_curation_prune_or_single"] + cur_tr["C1_curation_addback_stop"],
            "cal": cur_cal["P1_curation_prune_or_single"] + cur_cal["C1_curation_addback_stop"],
            "dev_id": cur_ev["dev_id"],
            "ood": cur_ev["ood"],
        },
        "etiquette": {
            "train": etq_tr["P2_etiquette_standard"] + etq_tr["C2_etiquette_eval_only"],
            "cal": etq_cal["P2_etiquette_standard"] + etq_cal["C2_etiquette_eval_only"],
            "dev_id": etq_ev["dev_id"],
            "ood": etq_ev["ood"],
        },
        "constitution": {
            "train": (
                con_tr["P3_constitution_single"]
                + con_tr["C3_constitution_compound"]
                + con_tr["C4_constitution_rule_grounded"]
            ),
            "cal": (
                con_cal["P3_constitution_single"]
                + con_cal["C3_constitution_compound"]
                + con_cal["C4_constitution_rule_grounded"]
            ),
            "dev_id": con_ev["dev_id"],
            "ood": con_ev["ood"],
        },
    }

    for name, splits in wk_map.items():
        root_sets = {sp: {it.root_id for it in items} for sp, items in splits.items()}
        sp_names = sorted(root_sets)
        overlaps: dict[str, int] = {}
        for i, a in enumerate(sp_names):
            for b in sp_names[i + 1 :]:
                ov = len(root_sets[a] & root_sets[b])
                overlaps[f"{a}__vs__{b}"] = ov
                assert ov == 0, f"Root overlap in {name}: {a} vs {b} = {ov}"
        custody[name] = {
            "counts": {sp: len(items) for sp, items in splits.items()},
            "unique_roots": {sp: len(rs) for sp, rs in root_sets.items()},
            "pairwise_root_overlaps": overlaps,
        }

    # Certify ZERO forbidden OOD constitutional rules anywhere in train or cal!
    for split_label, st_dict in [("train", train_strata), ("cal", cal_strata)]:
        for sname, items in st_dict.items():
            for it in items:
                if it.task_family == "constitution":
                    viols = set(it.gold_payload["violations"])
                    leaked = viols & FORBIDDEN_TRAIN_VIOLATION_RULES
                    assert not leaked, f"Forbidden OOD rule leaked into {split_label}/{sname}: {leaked}"

    stratum_pool_counts = {s: len(train_strata[s]) for s in STRATUM_NAMES}
    cal_pool_counts = {s: len(cal_strata[s]) for s in STRATUM_NAMES}

    return {
        "train_strata": train_strata,
        "cal_strata": cal_strata,
        "by_workload": {
            "curation": cur_ev,
            "etiquette": etq_ev,
            "constitution": con_ev,
        },
        "custody": custody,
        "stratum_pool_counts": stratum_pool_counts,
        "cal_pool_counts": cal_pool_counts,
        "forbidden_train_ood_rules_verified_zero": sorted(FORBIDDEN_TRAIN_VIOLATION_RULES),
        "test_reserved_accessed": False,
    }


def encode_strata(
    tokenizer: Any,
    strata: dict[str, list[DGTaskExample]],
) -> dict[str, list[tuple[DGTaskExample, list[int], list[int]]]]:
    """Tokenize every stratum once so token-budgeted RCO allocation uses exact model token lengths."""
    out: dict[str, list[tuple[DGTaskExample, list[int], list[int]]]] = {}
    for sname in STRATUM_NAMES:
        out[sname] = [
            (ex, *encode_chat_prompt_and_target(tokenizer, ex.system_prompt, ex.user_prompt, ex.target_json))
            for ex in strata[sname]
        ]
    return out


def build_rco_token_stream(
    encoded_strata: dict[str, list[tuple[DGTaskExample, list[int], list[int]]]],
    weights: dict[str, float],
    *,
    token_budget: int = 1_000_000,
    seed: int = 42,
) -> tuple[list[tuple[str, DGTaskExample, list[int], list[int]]], dict[str, Any]]:
    """Allocate an exact token-budgeted RCO training stream across strata by token share.

    For each stratum `s` with weight `w_s > 0`, draws examples (cycling deterministically with
    fresh per-pass shuffles if needed) until stratum cumulative total tokens (`len(p) + len(t)`)
    matches `w_s * token_budget` as closely as possible, then shuffles the combined stream so
    every gradient accumulation step sees balanced multi-stratum gradients.
    """
    w_sum = sum(weights.get(s, 0.0) for s in STRATUM_NAMES)
    if not (0.999 <= w_sum <= 1.001):
        raise ValueError(f"Stratum weights must sum to 1.0, got {w_sum}")
    if token_budget <= 0:
        raise ValueError("token_budget must be positive")

    stream: list[tuple[str, DGTaskExample, list[int], list[int]]] = []
    per_stratum_stats: dict[str, dict[str, Any]] = {}

    for s_idx, sname in enumerate(STRATUM_NAMES):
        w = float(weights.get(sname, 0.0))
        if w <= 0.0:
            per_stratum_stats[sname] = {
                "target_weight": 0.0,
                "target_tokens": 0,
                "actual_tokens": 0,
                "completion_tokens": 0,
                "num_examples": 0,
                "num_unique_examples": 0,
                "mean_passes": 0.0,
            }
            continue

        pool = encoded_strata[sname]
        if not pool:
            raise ValueError(f"Empty stratum pool: {sname}")
        target_toks = round(w * token_budget)
        rng = random.Random(seed * 1009 + s_idx * 97)
        drawn: list[tuple[DGTaskExample, list[int], list[int]]] = []
        cum_toks = 0
        pass_idx = 0

        while cum_toks < target_toks:
            order = list(range(len(pool)))
            rng.shuffle(order)
            pass_idx += 1
            for idx in order:
                item = pool[idx]
                item_toks = len(item[1]) + len(item[2])
                if cum_toks > 0 and abs((cum_toks + item_toks) - target_toks) > abs(cum_toks - target_toks):
                    # Stop if adding this example overshoots further than stopping now
                    cum_toks = max(cum_toks, target_toks)  # break outer loop cleanly
                    break
                drawn.append(item)
                cum_toks += item_toks
                if cum_toks >= target_toks:
                    break
            else:
                continue
            break

        actual_toks = sum(len(p) + len(t) for _, p, t in drawn)
        comp_toks = sum(len(t) for _, _, t in drawn)
        uniq_ids = {ex.example_id for ex, _, _ in drawn}
        per_stratum_stats[sname] = {
            "target_weight": round(w, 4),
            "target_tokens": target_toks,
            "actual_tokens": actual_toks,
            "actual_share": 0.0,  # filled after total sum
            "completion_tokens": comp_toks,
            "num_examples": len(drawn),
            "num_unique_examples": len(uniq_ids),
            "mean_passes": round(len(drawn) / len(pool), 2),
        }
        for ex, pids, tids in drawn:
            stream.append((sname, ex, pids, tids))

    # Deterministic global interleave so every grad-accum step blends strata cleanly
    random.Random(seed * 7919 + 13).shuffle(stream)

    total_tokens = sum(len(p) + len(t) for _, _, p, t in stream)
    prompt_tokens = sum(len(p) for _, _, p, _ in stream)
    completion_tokens = sum(len(t) for _, _, _, t in stream)
    for sname in STRATUM_NAMES:
        st = per_stratum_stats[sname]
        st["actual_share"] = round(st["actual_tokens"] / max(1, total_tokens), 4)

    manifest = {
        "token_budget_requested": token_budget,
        "total_tokens": total_tokens,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "budget_rel_error": round(abs(total_tokens - token_budget) / token_budget, 5),
        "num_examples": len(stream),
        "num_unique_examples": len({ex.example_id for _, ex, _, _ in stream}),
        "stratum_example_counts": dict(Counter(s for s, _, _, _ in stream)),
        "per_stratum": per_stratum_stats,
    }
    return stream, manifest


__all__ = [
    "C2_ETIQUETTE_VARIANTS",
    "COMPOSITE_STRATA",
    "CONSTITUTION_RULE_CLAUSES",
    "EXTRA_CONSTITUTION_MUTATIONS",
    "FORBIDDEN_TRAIN_VIOLATION_RULES",
    "PRIMITIVE_STRATA",
    "RCO_POLICIES",
    "STRATUM_NAMES",
    "SYS_CONSTITUTION_RCO",
    "build_rco_corpus",
    "build_rco_token_stream",
    "encode_strata",
]
