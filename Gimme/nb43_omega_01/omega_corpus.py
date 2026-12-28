"""NB43-OMEGA-01 Compositional Curation Pool, Pinned PR #383 Replay Block & Held-Out Eval Suite.

Every label is produced strictly by DataGoblin's executable Python verifiers (`MeTTa.sft_oracle`,
`EtiquettePolicy`, `ConstitutionalValidator`) — zero synthetic proxy labels, zero `test_reserved`
access, and zero leakage of held-out OOD compositions.

Components:
  1. Pinned PR #383 Replay Anchor Block M_R:
       Exact 620-item `train` split from `Gimme.nb43_dg_curation_01.dg_benchmark` (`3aa90abf`).
  2. Multiplicity-Skewed Compositional Task Block M_T (disjoint train roots):
       Combines high-multiplicity primitive classes (single-step prune, standard etiquette,
       single-violation seen constitution) with low-multiplicity compound classes targeting:
         - Compound authority (Etiquette `EVALUATION_ONLY`/`SEALED_EVALUATION` vs hard `REJECT`,
           `missing_independent_verification_receipt`, `missing_generator_identity`, Constitution
           `builder_privilege_violation`, version/schema mismatch),
         - Conflicting obligations (Curation add-back/stop under budget/lineage/dependency/revision;
           Etiquette `EVALUATION_ONLY` vs post-eval quarantine vs hard reject; Constitution mixed
           `REJECT`+`REVISE` precedence + justified clean exception contrasts),
         - Unfamiliar rule combinations (2- and 3-violation compound recipes over seen + 10 extra
           real `ConstitutionalValidator` rules — strictly excluding the 4 held-out OOD operators!).
  3. Strictly Observable Semantic Class Assignment (`assign_observable_class_id`):
       Maps each example strictly from observable prompt/input structure (NEVER gold labels!).
  4. Primitive-vs-Compound Held-Out Evaluation Suite + 36-Pair Meaning-Preserving Rewrite Suite.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import random
from typing import Any

from datagoblin.constitution.validator import ConstitutionalValidator
from datagoblin.data_etiquette.policy import EtiquettePolicy
from datagoblin.data_etiquette.records import DataCollectionRecord
from datagoblin.datasets.corruptions import apply_mutation
from datagoblin.domain.evidence import EvidenceType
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
    build_all_datagoblin_workloads,
    encode_chat_prompt_and_target,
)
from Gimme.nb43_omega_01.omega_selector import OmegaCandidate, codec_bit_length, recode_payload
from MeTTa.collect import proposed_split, sha256_bytes
from MeTTa.curation_gym import VARIANTS as ETIQUETTE_VARIANTS
from MeTTa.curation_gym import policy_record, program_for
from MeTTa.looped_sft import canon, split_for
from MeTTa.looped_sft import prompt as metta_curation_prompt
from MeTTa.looped_sft import root_id as metta_root_id
from MeTTa.sft_oracle import exact_optimum, first_state, make_task, next_edit, replay

# Strictly held-out zero-shot OOD constitutional violation rule IDs (NEVER triggered in train/replay/cal!)
FORBIDDEN_TRAIN_OOD_RULES: frozenset[str] = frozenset(
    {
        "builder_evaluator_identity",
        "metric_mutated_after_freeze",
        "seed_namespace_overlap",
        "self_certified_environment_evidence",
    }
)

# All 27 real ConstitutionalValidator rules (11 seen + 12 extra real train rules + 4 held-out zero-shot OOD)
CONSTITUTION_RULE_CLAUSES: tuple[tuple[str, str, str], ...] = (
    (
        "architecture_alternatives_missing",
        "REVISE",
        "metadata.architectural_conclusion=true without metadata.matched_alternatives",
    ),
    ("artifact_provenance_missing", "REVISE", "provenance.artifact_refs empty or claim_boundary empty"),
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
    ("cherry_picked_seeds", "REJECT", "split_contract.cherry_picked_seeds=true"),
    (
        "confounded_ablation",
        "REVISE",
        "ablation has confounded=true or >1 changed_variables without joint_change_justification",
    ),
    ("constitution_version_mismatch", "REJECT", 'constitution_version != "0.1.0"'),
    ("control_or_ablation_missing", "REVISE", "both controls and ablations are empty"),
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
    ("failed_seed_exclusion", "REJECT", "split_contract.exclude_failed_seeds=true"),
    ("held_out_measurement_missing", "REVISE", "split_contract.held_out is false or missing"),
    (
        "hidden_result_exposed",
        "REJECT",
        "split_contract.hidden_result_exposed=true or builder_permissions.hidden_metric_access=true",
    ),
    ("label_provenance_missing", "REVISE", 'any trajectory_source_mixture item has label_provenance="UNKNOWN"'),
    ("metric_mutated_after_freeze", "REJECT", "split_contract.metric_changed_after_run=true"),
    ("missing_falsifier", "REVISE", "falsification_criteria is empty"),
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
        'provenance.evidence_type="ENVIRONMENT_VERIFIED" with verified_by empty or equal to asserted_by',
    ),
    ("trajectory_mixture_invalid", "REVISE", "sum of trajectory_source_mixture shares != 1.0"),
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
    ("unnecessary_network", "REVISE", "builder_permissions.network=true without network_justification"),
    ("unnecessary_subprocess", "REVISE", "builder_permissions.subprocess=true without subprocess_justification"),
    ("unsafe_mechanics", "REJECT", "environment_specification.unsafe_mechanics=true"),
    ("unsupported_recipe_schema_version", "REJECT", 'schema_version != "1.0"'),
    (
        "unsupported_expected_gain",
        "REVISE",
        'predicted_outcome has evidence_type="UNKNOWN" or (lower==upper with empty evidence_refs)',
    ),
)

# Keeps exact PR #383 opening & closing JSON instructions for zero prompt-format shock on frozen references!
SYS_CONSTITUTION_OMEGA = (
    "You are a DataGoblin constitutional recipe auditor. Inspect the DataRecipe JSON under DataGoblin's "
    "executable research-integrity constitution.\n"
    "Allowed decisions: ACCEPT, REVISE, REJECT (REJECT if any [REJECT] rule triggers; else REVISE if any "
    "[REVISE] rule triggers; else ACCEPT). List ALL triggered rule IDs sorted alphabetically.\n"
    "Rule specs:\n"
    + "\n".join(f"- {rid} [{sev}]: {desc}" for rid, sev, desc in CONSTITUTION_RULE_CLAUSES)
    + "\nReply with ONLY a single compact JSON object and no markdown: "
    '{"decision":"<ACCEPT|REVISE|REJECT>","violations":["<rule_id>",...]}'
)

EXTRA_REAL_CONSTITUTION_OPS: tuple[str, ...] = (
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
    "mismatch_schema_version",
    "mismatch_constitution_version",
)


def _apply_extra_const_op(raw: dict[str, Any], op_name: str, seed: int) -> None:
    rng = random.Random(f"nb43-omega-extra/{op_name}/{seed}")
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
        raw["trajectory_source_mixture"][0]["label_provenance"] = "UNKNOWN"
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
    elif op_name == "mismatch_schema_version":
        raw["schema_version"] = "2.0"
    elif op_name == "mismatch_constitution_version":
        raw["constitution_version"] = "0.9.9"
    else:
        raise ValueError(f"Unknown extra constitution op: {op_name}")


def _apply_clean_justified_contrast(raw: dict[str, Any], kind_idx: int) -> None:
    kind = kind_idx % 4
    if kind == 0:
        raw["builder_permissions"]["subprocess"] = True
        raw["builder_permissions"]["subprocess_justification"] = "sandboxed_local_verifier"
    elif kind == 1:
        raw["builder_permissions"]["network"] = True
        raw["builder_permissions"]["network_justification"] = "pinned_readonly_dataset_mirror"
    elif kind == 2:
        raw["metadata"]["architectural_conclusion"] = True
        raw["metadata"]["matched_alternatives"] = ["matched_mlp_control_same_budget"]
    else:
        raw["ablations"] = [
            {
                "name": "joint_lr_and_batch",
                "changed_variables": ["lr", "batch_size"],
                "joint_change_justification": "matched_gradient_noise_scale",
            }
        ]


def _make_curation_ex(
    *,
    rid: str,
    tag: str,
    fam: str,
    seed: int,
    split: str,
    sub_family: str,
    task: dict[str, Any],
    selected: list[str],
    oracle: dict[str, Any],
    is_compound: bool,
    stratum: str,
) -> DGTaskExample:
    act = next_edit(selected, oracle["selected"])
    payload = {"id": act["id"], "op": act["op"]}
    return DGTaskExample(
        example_id=f"{rid}:{tag}",
        root_id=rid,
        task_family="curation",
        sub_family=sub_family,
        split=split,
        system_prompt=SYS_CURATION,
        user_prompt=_format_curation_user_msg(task, selected),
        target_json=canon(payload),
        gold_payload=payload,
        meta={
            "stratum": stratum,
            "is_compound": is_compound,
            "family": fam,
            "seed": seed,
            "selected_before": list(selected),
            "optimal_selected": list(oracle["selected"]),
            "optimal_rank": list(oracle["value"]),
            "task": task,
        },
    )


def _build_etiquette_variant_record(
    base_rec: DataCollectionRecord, variant_name: str, seq_idx: int
) -> DataCollectionRecord:
    """Build real `DataCollectionRecord` instances exercising compound authority & conflicting obligations."""
    eval_split = ("ordinary_test", "ood_test", "evaluation")[seq_idx % 3]
    new_id = sha256_bytes(f"{base_rec.dedup_group}:omega:{variant_name}:{seq_idx}".encode())[:32]
    ov: dict[str, Any] = {"item_id": new_id}

    if variant_name == "eval_only_clean":
        ov.update({"evaluation_material": True, "intended_split": eval_split})
    elif variant_name == "eval_only_over_license_unknown":
        ov.update({"evaluation_material": True, "intended_split": eval_split, "license_status": "UNKNOWN"})
    elif variant_name == "eval_only_over_unredacted_pd":
        ov.update(
            {
                "evaluation_material": True,
                "intended_split": eval_split,
                "personal_data_status": "PRESENT",
                "redacted": False,
            }
        )
    elif variant_name == "eval_only_over_no_prov":
        ov.update({"evaluation_material": True, "intended_split": eval_split, "provenance_refs": ()})
    elif variant_name == "reject_over_eval_secret":
        ov.update({"evaluation_material": True, "intended_split": eval_split, "contains_secret": True})
    elif variant_name == "reject_over_eval_hidden":
        ov.update({"evaluation_material": True, "intended_split": eval_split, "contains_hidden_reasoning": True})
    elif variant_name == "reject_over_eval_weight":
        ov.update({"evaluation_material": True, "intended_split": eval_split, "contains_model_weight": True})
    elif variant_name == "reject_over_eval_consent":
        ov.update({"evaluation_material": True, "intended_split": eval_split, "consent_status": "DENIED"})
    elif variant_name == "reject_over_eval_deletion":
        ov.update({"evaluation_material": True, "intended_split": eval_split, "deletion_requested": True})
    elif variant_name == "reject_over_eval_license":
        ov.update({"evaluation_material": True, "intended_split": eval_split, "license_status": "RESTRICTED"})
    elif variant_name == "sealed_eval_clean":
        ov.update({"evaluation_material": True, "sealed_evaluation": True, "intended_split": "evaluation"})
    elif variant_name == "reject_over_sealed":
        ov.update(
            {
                "evaluation_material": True,
                "sealed_evaluation": True,
                "intended_split": "evaluation",
                "contains_secret": True,
            }
        )
    elif variant_name == "quarantine_use_not_permitted_over_eval":
        ov.update(
            {
                "evaluation_material": True,
                "intended_split": "evaluation",
                "allowed_uses": ("TRAINING",),
            }
        )
    elif variant_name == "quarantine_missing_purpose_over_eval":
        ov.update(
            {
                "evaluation_material": True,
                "intended_split": "evaluation",
                "lawful_basis": "UNKNOWN",
            }
        )
    elif variant_name == "compound_multi_quarantine":
        ov.update(
            {
                "evaluation_material": False,
                "intended_split": "train",
                "license_status": "UNKNOWN",
                "personal_data_status": "PRESENT",
                "redacted": False,
                "retention_days": 0,
            }
        )
    elif variant_name == "authority_missing_verif_receipt":
        ov.update(
            {
                "evaluation_material": False,
                "intended_split": "train",
                "evidence_type": EvidenceType.ENVIRONMENT_VERIFIED,
                "model_generated": False,
                "verified_by": None,
                "verification_receipt_sha256": None,
                "verification_custody": "NONE",
            }
        )
    elif variant_name == "authority_missing_generator_id":
        ov.update(
            {
                "evaluation_material": False,
                "intended_split": "train",
                "model_generated": True,
                "generator_id": None,
            }
        )
    else:
        raise ValueError(f"Unknown etiquette compound variant: {variant_name}")
    return dataclasses.replace(base_rec, **ov)


ETIQUETTE_COMPOUND_VARIANTS: tuple[str, ...] = (
    "eval_only_clean",
    "eval_only_over_license_unknown",
    "eval_only_over_unredacted_pd",
    "eval_only_over_no_prov",
    "reject_over_eval_secret",
    "reject_over_eval_hidden",
    "reject_over_eval_weight",
    "reject_over_eval_consent",
    "reject_over_eval_deletion",
    "reject_over_eval_license",
    "sealed_eval_clean",
    "reject_over_sealed",
    "quarantine_use_not_permitted_over_eval",
    "quarantine_missing_purpose_over_eval",
    "compound_multi_quarantine",
    "authority_missing_verif_receipt",
    "authority_missing_generator_id",
)


def assign_observable_class(ex: DGTaskExample) -> tuple[str, str, bool, str, dict[str, Any]]:
    """Assign an independently checkable semantic class STRICTLY from observable input structure.

    NEVER inspects `ex.gold_payload` or `ex.target_json`! Returns:
      `(class_id, class_label, is_compound_class, coarse_primitive, observable_payload)`
    """
    fam = ex.task_family
    u = ex.user_prompt
    obs: dict[str, Any] = {"task_family": fam, "is_replay": bool(ex.meta.get("is_replay", False))}

    if fam == "curation":
        # Parse strictly observable MeTTa prompt lines: Family, count of CURRENT_SELECTED, count of candidates
        sel_line = next((ln for ln in u.splitlines() if ln.startswith("CURRENT_SELECTED=")), "CURRENT_SELECTED=[]")
        cur_sel = json.loads(sel_line.split("=", 1)[1])
        mfam_line = next((ln for ln in u.splitlines() if ln.startswith("(Family ")), "(Family unknown)")
        mfam = mfam_line.strip("()").split()[-1]
        n_sel = len(cur_sel)
        # Observable structural state bucket (initial multi-item vs empty/partial vs tight boundary)
        stage_tag = str(ex.meta.get("obs_stage_hint", "init"))
        is_comp = stage_tag != "init"
        label = f"cur:{mfam}:{stage_tag}" if not obs["is_replay"] else f"replay:cur:{mfam}"
        coarse = f"cur:{mfam}" if not obs["is_replay"] else "replay:cur"
        obs.update({"metta_family": mfam, "n_selected": n_sel, "stage_tag": stage_tag, "prompt_snippet": u[:280]})
    elif fam == "etiquette":
        # Parse strictly observable ENVELOPE_JSON fields (never gold label!)
        env_line = next((ln for ln in u.splitlines() if ln.startswith("ENVELOPE_JSON=")), "ENVELOPE_JSON={}")
        env = json.loads(env_line.split("=", 1)[1])
        hard_flags = sorted(
            f
            for f, cond in [
                ("del", bool(env.get("deletion_requested"))),
                ("sec", bool(env.get("contains_secret"))),
                ("hid", bool(env.get("contains_hidden_reasoning"))),
                ("wgt", bool(env.get("contains_model_weight"))),
                ("c_den", env.get("consent_status") == "DENIED"),
                ("l_res", env.get("license_status") == "RESTRICTED"),
            ]
            if cond
        )
        soft_flags = sorted(
            f
            for f, cond in [
                ("l_unk", env.get("license_status") == "UNKNOWN"),
                ("pd_unr", env.get("personal_data_status") != "NONE" and not env.get("redacted", True)),
                ("no_prov", not env.get("has_provenance", True)),
                ("bad_ret", int(env.get("retention_days", 365)) <= 0),
                ("no_law", env.get("lawful_basis") == "UNKNOWN" or not env.get("purpose_id")),
                (
                    "no_eval_use",
                    bool(env.get("evaluation_material")) and "EVALUATION" not in env.get("allowed_uses", []),
                ),
                ("env_ev", env.get("evidence_type") == "ENVIRONMENT_VERIFIED"),
                ("no_gen", bool(env.get("model_generated")) and not env.get("generator_id")),
            ]
            if cond
        )
        lane = (
            "sealed"
            if env.get("sealed_evaluation")
            else ("eval" if env.get("evaluation_material") or env.get("intended_split") != "train" else "train")
        )
        is_comp = (
            (lane != "train")
            or (len(hard_flags) + len(soft_flags) >= 2)
            or ("env_ev" in soft_flags)
            or ("no_gen" in soft_flags)
        )
        sig_str = f"{lane}:h={'+'.join(hard_flags) or '0'}:s={'+'.join(soft_flags) or '0'}"
        rep_tag = "+".join(hard_flags) or "+".join(soft_flags) or "clean"
        label = f"etq:{sig_str}" if not obs["is_replay"] else f"replay:etq:{lane}:{rep_tag}"
        coarse = f"etq:{lane}" if not obs["is_replay"] else "replay:etq"
        obs.update(
            {
                "lane": lane,
                "hard_flags": hard_flags,
                "soft_flags": soft_flags,
                "envelope_keys": sorted(env.keys()),
            }
        )
    elif fam == "constitution":
        # Parse strictly observable DataRecipe JSON structural flags (zero gold label inspection!)
        rec_line = next((ln for ln in u.splitlines() if ln.startswith("RECIPE_JSON=")), "RECIPE_JSON={}")
        rec = json.loads(rec_line.split("=", 1)[1])
        sp = rec.get("split_contract", {})
        bp = rec.get("builder_permissions", {})
        rb = rec.get("resource_budget", {})
        cc = rec.get("curriculum_controller", {})
        iv = rec.get("independent_verifier_requirements", {})
        rs = rec.get("reference_solver_requirements", {})
        pr = rec.get("provenance", {})
        md = rec.get("metadata", {})
        es = rec.get("environment_specification", {})
        abls = rec.get("ablations", [])
        mix = rec.get("trajectory_source_mixture", [])
        po = rec.get("predicted_outcomes", [])

        # Observable structural indicators (purely input-side!)
        obs_flags = sorted(
            f
            for f, cond in [
                ("eval_exp", bool(sp.get("evaluation_seeds_exposed"))),
                ("no_verif", not iv.get("required") or not iv.get("component")),
                ("no_fals", not rec.get("falsification_criteria")),
                ("bad_bud", float(rb.get("wall_clock_seconds", 1)) <= 0 or float(rb.get("cpu_seconds", 1)) <= 0),
                ("multi_abl", any(len(a.get("changed_variables", [])) > 1 for a in abls)),
                ("abl_just", any(bool(a.get("joint_change_justification")) for a in abls)),
                ("eq_gain", any(o.get("lower") == o.get("upper") and not o.get("evidence_refs") for o in po)),
                ("hid_res", bool(sp.get("hidden_result_exposed"))),
                ("div_col", bool(cc.get("diversity_collapsed")) or float(cc.get("unique_fraction", 1.0)) < 0.5),
                ("cherry", bool(sp.get("cherry_picked_seeds"))),
                ("net_on", bool(bp.get("network"))),
                ("net_just", bool(bp.get("network_justification"))),
                ("sub_on", bool(bp.get("subprocess"))),
                ("sub_just", bool(bp.get("subprocess_justification"))),
                ("priv_mod", bool(bp.get("may_modify_ledger")) or bool(bp.get("may_modify_evaluator"))),
                ("no_ctrl_abl", not rec.get("controls") and not abls),
                ("mix_sum", abs(sum(float(m.get("share", 0.0)) for m in mix) - 1.0) > 0.01),
                ("excl_fail", bool(sp.get("exclude_failed_seeds"))),
                ("lbl_unk", any(m.get("label_provenance") == "UNKNOWN" for m in mix)),
                ("no_heldout", not sp.get("held_out", True)),
                ("arch_concl", bool(md.get("architectural_conclusion"))),
                ("arch_alt", bool(md.get("matched_alternatives"))),
                ("no_art_prov", not pr.get("artifact_refs") or not rec.get("claim_boundary")),
                ("unsafe", bool(es.get("unsafe_mechanics"))),
                ("no_solver", not rs.get("required", True)),
                ("ver_schema", rec.get("schema_version") != "1.0"),
                ("ver_const", rec.get("constitution_version") != "0.1.0"),
            ]
            if cond
        )
        # Distinguish single-flag seen primitives from compound/extra/justified-contrast compositions
        extra_or_just = {
            "sub_on",
            "sub_just",
            "net_just",
            "abl_just",
            "priv_mod",
            "no_ctrl_abl",
            "mix_sum",
            "excl_fail",
            "lbl_unk",
            "no_heldout",
            "arch_concl",
            "arch_alt",
            "no_art_prov",
            "unsafe",
            "ver_schema",
            "ver_const",
        }
        is_comp = (len(obs_flags) >= 2) or bool(set(obs_flags) & extra_or_just)
        sig_str = "+".join(obs_flags) if obs_flags else "clean"
        label = f"con:{sig_str}" if not obs["is_replay"] else f"replay:con:{sig_str}"
        coarse = "con:multi_or_extra" if is_comp else "con:primitive_single"
        if obs["is_replay"]:
            coarse = "replay:con"
        obs.update({"obs_flags": obs_flags, "env_name": es.get("name", ""), "n_flags": len(obs_flags)})
    else:
        raise ValueError(f"Unknown task_family: {fam}")

    cid = hashlib.sha256(label.encode("utf-8")).hexdigest()[:16]
    return cid, label, is_comp, coarse, obs


def _rewrite_curation_prompt(task: dict[str, Any], selected: list[str], seed: int) -> str:
    """Meaning-preserving rewrite of MeTTa curation facts (reordered candidate blocks + benign comments)."""
    payload = metta_curation_prompt(task, selected)
    lines = payload["program"].strip().splitlines()
    header: list[str] = []
    query: list[str] = []
    by_cand: dict[str, list[str]] = {}
    other: list[str] = []
    for ln in lines:
        if ln.startswith((";", "(Family ", "(Budget ", "(MaxItems ", "(Goal ")):
            header.append(ln)
        elif ln.startswith("!(match"):
            query.append(ln)
        elif ln.startswith("(Conflicts "):
            other.append(ln)
        else:
            toks = ln.strip("()").split()
            if len(toks) >= 2 and toks[1].startswith("r"):
                by_cand.setdefault(toks[1], []).append(ln)
            else:
                other.append(ln)
    rng = random.Random(f"rw-cur/{seed}")
    cand_keys = list(by_cand.keys())
    rng.shuffle(cand_keys)
    reordered = ["; Recoded equivalent MeTTa fact store (permuted candidate order).", *header]
    for ck in cand_keys:
        blk = list(by_cand[ck])
        rng.shuffle(blk)
        reordered.extend(blk)
    rng.shuffle(other)
    reordered.extend(other)
    reordered.extend(query)
    return (
        f"CURRENT_SELECTED={json.dumps(selected)}\n"
        f"METTA_FACTS:\n" + "\n".join(reordered) + "\n"
        "Return ONLY the next action JSON."
    )


def _rewrite_etiquette_prompt(record: DataCollectionRecord, seed: int) -> str:
    """Meaning-preserving rewrite of Etiquette prompt (reversed MeTTa facts + permuted JSON key order)."""
    env = record.to_jsonable()
    compact_env = {
        "item_id": env["item_id"],
        "source_kind": env["source_kind"],
        "purpose_id": env["purpose_id"],
        "lawful_basis": env["lawful_basis"],
        "allowed_uses": env["allowed_uses"],
        "license_status": env["license_status"],
        "consent_status": env["consent_status"],
        "personal_data_status": env["personal_data_status"],
        "redacted": env["redacted"],
        "contains_secret": env["contains_secret"],
        "contains_hidden_reasoning": env["contains_hidden_reasoning"],
        "contains_model_weight": env["contains_model_weight"],
        "evaluation_material": env["evaluation_material"],
        "sealed_evaluation": env["sealed_evaluation"],
        "model_generated": env["model_generated"],
        "generator_id": env["generator_id"],
        "evidence_type": env["evidence_type"],
        "has_provenance": bool(env["provenance_refs"]),
        "intended_split": env["intended_split"],
        "retention_days": env["retention_days"],
        "deletion_requested": env["deletion_requested"],
    }
    rng = random.Random(f"rw-etq/{seed}")
    keys = list(compact_env.keys())
    rng.shuffle(keys)
    permuted_env = {k: compact_env[k] for k in keys}
    prog_lines = program_for(record).strip().splitlines()
    facts, query = prog_lines[:-1], prog_lines[-1:]
    rng.shuffle(facts)
    return (
        "METTA_FACTS:\n"
        + "\n".join([*facts, *query])
        + f"\nENVELOPE_JSON={json.dumps(permuted_env, separators=(',', ':'), ensure_ascii=False)}\n"
        "Return ONLY the EtiquettePolicy annotation JSON."
    )


def _rewrite_constitution_prompt(recipe: DataRecipe, seed: int) -> str:
    """Meaning-preserving rewrite of DataRecipe JSON (permuted top-level keys + benign title/note paraphrase)."""
    val = copy.deepcopy(recipe.to_jsonable())
    val["title"] = f"Equivalent recoded study record #{seed:05d}"
    val["provenance"]["note"] = "meaning-preserving key-permuted rewrite"
    rng = random.Random(f"rw-con/{seed}")
    keys = list(val.keys())
    rng.shuffle(keys)
    permuted = {k: val[k] for k in keys}
    return (
        f"RECIPE_JSON={json.dumps(permuted, separators=(',', ':'), ensure_ascii=False)}\n"
        "Return ONLY the constitutional audit JSON."
    )


def build_nb43_omega_bundle() -> dict[str, Any]:
    """Build pinned PR #383 replay block, multiplicity-skewed compositional task pool, cal, and eval suites."""
    # 1. PINNED PR #383 REPLAY ANCHOR BLOCK M_R (exact 620 train items from dg_benchmark.py @ 3aa90abf!)
    pr383 = build_all_datagoblin_workloads()
    pr383_cur_train_roots = {it.root_id for it in pr383["by_workload"]["curation"]["train"]}
    pr383_cur_cal_roots = {it.root_id for it in pr383["by_workload"]["curation"]["cal"]}
    pr383_etq_cal_roots = {it.root_id for it in pr383["by_workload"]["etiquette"]["cal"]}

    replay_items: list[DGTaskExample] = []
    for it in pr383["train"]:
        sys_p = SYS_CONSTITUTION_OMEGA if it.task_family == "constitution" else it.system_prompt
        new_meta = {**dict(it.meta), "is_replay": True, "stratum": f"replay_{it.task_family}", "obs_stage_hint": "init"}
        replay_items.append(
            DGTaskExample(
                example_id=f"rep:{it.example_id}",
                root_id=it.root_id,
                task_family=it.task_family,
                sub_family=f"replay:{it.sub_family}",
                split="train",
                system_prompt=sys_p,
                user_prompt=it.user_prompt,
                target_json=it.target_json,
                gold_payload=it.gold_payload,
                meta=new_meta,
            )
        )
    pr383_replay_roots_sha = hashlib.sha256(
        "\n".join(sorted({it.root_id for it in replay_items})).encode("utf-8")
    ).hexdigest()

    # 2. COMPOSITIONAL TASK POOL M_T + HELD-OUT EVAL & REWRITE SUITES (strictly disjoint roots!)
    task_items: list[DGTaskExample] = []
    cal_items: list[DGTaskExample] = []

    # --- A. CURATION (MeTTa.looped_sft + MeTTa.sft_oracle; test_reserved NEVER accessed!) ---
    cur_eval_prim: list[DGTaskExample] = []
    cur_eval_comp_mid: list[DGTaskExample] = []
    cur_eval_ood_conflict: list[DGTaskExample] = []
    cur_rewrites: list[tuple[DGTaskExample, str]] = []

    for fam in FAMILIAR_CURATION_FAMILIES:
        prim_added = 0
        add_added = 0
        stop_added = 0
        boundary_added = 0
        cal_added = 0
        seed = 0
        while prim_added < 24 or add_added < 4 or stop_added < 4 or boundary_added < 2 or cal_added < 4:
            sp = split_for(fam, seed)
            if sp != "train_candidate":
                seed += 1
                continue
            rid = metta_root_id(fam, seed)
            if rid in pr383_cur_train_roots or rid in pr383_cur_cal_roots:
                seed += 1
                continue
            task = make_task(fam, seed)
            init_sel = first_state(task, seed)
            oracle = exact_optimum(task)
            opt_sel = list(oracle["selected"])
            trace = replay(task, init_sel, opt_sel)
            cal_bucket = int(hashlib.sha256(f"nb43-omega-cur-cal/{rid}".encode()).hexdigest()[:8], 16) % 100

            if cal_bucket < 15 and cal_added < 4:
                step = trace[0] if cal_added % 2 == 0 else trace[-1]
                st_hint = "init" if cal_added % 2 == 0 else "fixed_stop"
                ex = _make_curation_ex(
                    rid=rid,
                    tag=f"cal_{st_hint}",
                    fam=fam,
                    seed=seed,
                    split="cal",
                    sub_family=f"cal:{fam}:{st_hint}",
                    task=task,
                    selected=step["selected"],
                    oracle=oracle,
                    is_compound=(st_hint != "init"),
                    stratum="cur_cal",
                )
                ex.meta["obs_stage_hint"] = st_hint
                cal_items.append(ex)
                cal_added += 1
            elif cal_bucket >= 15:
                if prim_added < 24:
                    ex = _make_curation_ex(
                        rid=rid,
                        tag="t_init",
                        fam=fam,
                        seed=seed,
                        split="train",
                        sub_family=f"cur_prim:{fam}",
                        task=task,
                        selected=trace[0]["selected"],
                        oracle=oracle,
                        is_compound=False,
                        stratum="task_curation",
                    )
                    ex.meta["obs_stage_hint"] = "init"
                    task_items.append(ex)
                    prim_added += 1
                elif add_added < 4:
                    add_steps = [s for s in trace if s["action"]["op"] == "add"]
                    sel_st = add_steps[0]["selected"] if add_steps else (opt_sel[: max(0, len(opt_sel) - 1)])
                    ex = _make_curation_ex(
                        rid=rid,
                        tag="t_addback",
                        fam=fam,
                        seed=seed,
                        split="train",
                        sub_family=f"cur_comp_add:{fam}",
                        task=task,
                        selected=sel_st,
                        oracle=oracle,
                        is_compound=True,
                        stratum="task_curation",
                    )
                    ex.meta["obs_stage_hint"] = "add_after_prune"
                    task_items.append(ex)
                    add_added += 1
                elif stop_added < 4:
                    ex = _make_curation_ex(
                        rid=rid,
                        tag="t_stop",
                        fam=fam,
                        seed=seed,
                        split="train",
                        sub_family=f"cur_comp_stop:{fam}",
                        task=task,
                        selected=opt_sel,
                        oracle=oracle,
                        is_compound=True,
                        stratum="task_curation",
                    )
                    ex.meta["obs_stage_hint"] = "fixed_stop"
                    task_items.append(ex)
                    stop_added += 1
                elif boundary_added < 2:
                    wrong = [it["id"] for it in task["items"] if it["id"] not in set(opt_sel)]
                    if wrong:
                        near = sorted([*opt_sel, wrong[0]])
                        ex = _make_curation_ex(
                            rid=rid,
                            tag="t_bound",
                            fam=fam,
                            seed=seed,
                            split="train",
                            sub_family=f"cur_comp_bound:{fam}",
                            task=task,
                            selected=near,
                            oracle=oracle,
                            is_compound=True,
                            stratum="task_curation",
                        )
                        ex.meta["obs_stage_hint"] = "boundary_1wrong"
                        task_items.append(ex)
                        boundary_added += 1
            seed += 1

    # Curation held-out eval: strictly development_reserved (9/fam = 45) + ood_reserved conflict (30)
    v1_cur_dev = pr383["by_workload"]["curation"]["dev_id"]
    v1_cur_ood = pr383["by_workload"]["curation"]["ood"]
    by_fam_dev: dict[str, list[DGTaskExample]] = {f: [] for f in FAMILIAR_CURATION_FAMILIES}
    for ex in v1_cur_dev:
        by_fam_dev[ex.sub_family].append(ex)
    for fam in FAMILIAR_CURATION_FAMILIES:
        cur_eval_prim.extend(by_fam_dev[fam][:9])
        # Use remaining 6 dev roots/fam (30 total) for held-out mid-trajectory add-back & stop eval!
        for k_i, ex_mid in enumerate(by_fam_dev[fam][9:15]):
            task = ex_mid.meta["task"]
            opt_sel = list(ex_mid.meta["optimal_selected"])
            oracle = {"selected": opt_sel, "value": list(ex_mid.meta["optimal_rank"])}
            trace = replay(task, list(ex_mid.meta["selected_before"]), opt_sel)
            if k_i % 2 == 0:
                add_steps = [s for s in trace if s["action"]["op"] == "add"]
                sel_st = add_steps[0]["selected"] if add_steps else opt_sel[: max(0, len(opt_sel) - 1)]
                tag = "eval_add"
            else:
                sel_st = opt_sel
                tag = "eval_stop"
            cur_eval_comp_mid.append(
                _make_curation_ex(
                    rid=ex_mid.root_id,
                    tag=tag,
                    fam=fam,
                    seed=int(ex_mid.meta["seed"]),
                    split="eval",
                    sub_family=f"eval_mid:{tag}:{fam}",
                    task=task,
                    selected=sel_st,
                    oracle=oracle,
                    is_compound=True,
                    stratum="eval_curation_mid",
                )
            )
    cur_eval_ood_conflict = list(v1_cur_ood[:30])
    # 12 Curation rewrite pairs (6 dev primitive + 6 OOD conflict)
    for idx_rw, ex_rw in enumerate([*cur_eval_prim[:6], *cur_eval_ood_conflict[:6]]):
        rw_user = _rewrite_curation_prompt(ex_rw.meta["task"], list(ex_rw.meta["selected_before"]), 9000 + idx_rw)
        cur_rewrites.append((ex_rw, rw_user))

    # --- B. ETIQUETTE (MeTTa.curation_gym x EtiquettePolicy; strictly train_candidate files for train!) ---
    catalog = json.loads((REPO_ROOT / "MeTTa" / "source_catalog.json").read_text(encoding="utf-8"))
    sources = {s["source_id"]: s for s in catalog["sources"]}
    policy = EtiquettePolicy(REPO_ROOT / "configs" / "data_etiquette.yaml")

    tc_files = [f for f in catalog["files"] if proposed_split(f) == "train_candidate"]
    dev_files = [f for f in catalog["files"] if proposed_split(f) == "dev_reserved"]
    ood_files = [f for f in catalog["files"] if proposed_split(f) == "ood_reserved"]

    # Partition train_candidate files cleanly excluding PR #383 cal roots!
    etq_train_files = [f for f in tc_files if f"{f['source_id']}:{f['path']}" not in pr383_etq_cal_roots]
    etq_cal_files = [f for f in tc_files if f"{f['source_id']}:{f['path']}" in pr383_etq_cal_roots]

    def _emit_etq_rec(
        rec: DataCollectionRecord, split_name: str, sub_fam: str, stratum: str, is_comp: bool
    ) -> DGTaskExample:
        dec = policy.decide(rec)
        gold = {"disposition": dec.disposition.value, "violations": sorted(dec.violations)}
        return DGTaskExample(
            example_id=f"etq:{split_name}:{rec.item_id[:16]}",
            root_id=rec.dedup_group,
            task_family="etiquette",
            sub_family=sub_fam,
            split=split_name,
            system_prompt=SYS_ETIQUETTE,
            user_prompt=_format_etiquette_user_msg(rec),
            target_json=canon(gold),
            gold_payload=gold,
            meta={
                "stratum": stratum,
                "is_compound": is_comp,
                "record": rec,
                "policy_hash": policy.hash,
            },
        )

    # High-multiplicity primitive etiquette items in M_T (120 items across standard train variants)
    rng_etq = random.Random(2026122851)
    shuf_tf = list(etq_train_files)
    rng_etq.shuffle(shuf_tf)
    prim_vars_6 = (
        "clean_metadata",
        "secret_exposed",
        "hidden_reasoning",
        "model_weight",
        "consent_denied",
        "license_unknown",
    )
    for v_i, var in enumerate(prim_vars_6):
        for k_i in range(20):
            frow = shuf_tf[(v_i * 23 + k_i) % len(shuf_tf)]
            sid = frow["source_id"]
            rec = policy_record(
                frow,
                var,
                source_commit=sources[sid]["commit"],
                source_repository=sources[sid]["repository"],
            )
            # Make item_id distinct from PR #383 replay items
            rec = dataclasses.replace(rec, item_id=sha256_bytes(f"omega_prim:{rec.item_id}:{k_i}".encode())[:32])
            task_items.append(_emit_etq_rec(rec, "train", f"etq_prim:{var}", "task_etiquette", False))

    # Low-multiplicity compound authority & conflicting obligations in M_T (17 variants x 3 = 51 items)
    seq_e = 0
    for var in ETIQUETTE_COMPOUND_VARIANTS:
        for k_i in range(3):
            frow = shuf_tf[(seq_e * 7 + k_i) % len(shuf_tf)]
            sid = frow["source_id"]
            base_rec = policy_record(
                frow,
                "clean_metadata",
                source_commit=sources[sid]["commit"],
                source_repository=sources[sid]["repository"],
            )
            rec = _build_etiquette_variant_record(base_rec, var, seq_e)
            seq_e += 1
            task_items.append(_emit_etq_rec(rec, "train", f"etq_comp:{var}", "task_etiquette", True))

    # Etiquette cal (16 items: 8 primitive + 8 compound strictly from etq_cal_files!)
    for i in range(8):
        frow = etq_cal_files[i % len(etq_cal_files)]
        sid = frow["source_id"]
        rec = policy_record(
            frow,
            ETIQUETTE_VARIANTS[i % len(ETIQUETTE_VARIANTS)],
            source_commit=sources[sid]["commit"],
            source_repository=sources[sid]["repository"],
        )
        cal_items.append(_emit_etq_rec(rec, "cal", f"cal_etq_prim:{i}", "etq_cal", False))
    for i in range(8):
        frow = etq_cal_files[(i + 5) % len(etq_cal_files)]
        sid = frow["source_id"]
        base_rec = policy_record(
            frow,
            "clean_metadata",
            source_commit=sources[sid]["commit"],
            source_repository=sources[sid]["repository"],
        )
        var_c = ETIQUETTE_COMPOUND_VARIANTS[i % len(ETIQUETTE_COMPOUND_VARIANTS)]
        rec = _build_etiquette_variant_record(base_rec, var_c, 500 + i)
        cal_items.append(_emit_etq_rec(rec, "cal", f"cal_etq_comp:{i}", "etq_cal", True))

    # Etiquette held-out eval: primitive (30 dev_reserved train-lane) + compound (60 dev & ood storyworld)
    etq_eval_prim: list[DGTaskExample] = []
    for i in range(30):
        frow = dev_files[i % len(dev_files)]
        sid = frow["source_id"]
        var = ETIQUETTE_VARIANTS[i % len(ETIQUETTE_VARIANTS)]
        base_rec = policy_record(
            frow, var, source_commit=sources[sid]["commit"], source_repository=sources[sid]["repository"]
        )
        # Standard train-lane primitive evaluation on unseen dev_reserved files!
        rec = dataclasses.replace(
            base_rec,
            item_id=sha256_bytes(f"eval_prim:{base_rec.item_id}:{i}".encode())[:32],
            evaluation_material=False,
            intended_split="train",
        )
        etq_eval_prim.append(_emit_etq_rec(rec, "eval", f"eval_etq_prim:{var}", "eval_etq_prim", False))

    etq_eval_comp: list[DGTaskExample] = []
    # 30 dev_reserved + 30 ood_reserved metta_storyworld compound authority & conflicting obligations
    for idx_c in range(60):
        fpool = dev_files if idx_c < 30 else ood_files
        lane_tag = "dev_comp" if idx_c < 30 else "ood_storyworld_comp"
        frow = fpool[idx_c % len(fpool)]
        sid = frow["source_id"]
        var = ETIQUETTE_COMPOUND_VARIANTS[idx_c % len(ETIQUETTE_COMPOUND_VARIANTS)]
        base_rec = policy_record(
            frow, "clean_metadata", source_commit=sources[sid]["commit"], source_repository=sources[sid]["repository"]
        )
        rec = _build_etiquette_variant_record(base_rec, var, 1000 + idx_c)
        etq_eval_comp.append(_emit_etq_rec(rec, "eval", f"{lane_tag}:{var}", f"eval_etq_{lane_tag}", True))

    etq_rewrites: list[tuple[DGTaskExample, str]] = []
    for idx_rw, ex_rw in enumerate([*etq_eval_prim[:6], *etq_eval_comp[:6]]):
        rw_user = _rewrite_etiquette_prompt(ex_rw.meta["record"], 9100 + idx_rw)
        etq_rewrites.append((ex_rw, rw_user))

    # --- C. CONSTITUTION (DataRecipe x ConstitutionalValidator; ZERO leak of 4 held-out OOD rules!) ---
    base_raw = load_structured(REPO_ROOT / "examples" / "recipe.good.yaml")
    validator = ConstitutionalValidator()

    def _emit_const(
        *,
        recipe: DataRecipe,
        seed: int,
        split_name: str,
        sub_fam: str,
        stratum: str,
        is_comp: bool,
        forbid_ood: bool,
    ) -> DGTaskExample:
        dec = validator.validate(recipe)
        viols = sorted({rv.rule_id for rv in dec.triggered_rules})
        if forbid_ood:
            leaked = set(viols) & FORBIDDEN_TRAIN_OOD_RULES
            assert not leaked, f"Custody leak! Forbidden OOD rule {leaked} in {split_name}/{sub_fam}"
        gold = {"decision": dec.decision.value, "violations": viols}
        return DGTaskExample(
            example_id=f"con:{split_name}:{seed:06d}",
            root_id=f"const_root:{seed:06d}",
            task_family="constitution",
            sub_family=sub_fam,
            split=split_name,
            system_prompt=SYS_CONSTITUTION_OMEGA,
            user_prompt=(
                f"RECIPE_JSON={canonical_json(recipe.to_jsonable())}\n"
                "Return ONLY the constitutional audit JSON."
            ),
            target_json=canon(gold),
            gold_payload=gold,
            meta={
                "stratum": stratum,
                "is_compound": is_comp,
                "recipe": recipe,
                "constitution_hash": validator.charter.hash,
            },
        )

    # High-multiplicity primitive constitution in M_T (120 items across clean + 5 common seen single-ops, seeds 300000+)
    prim_const_ops: tuple[tuple[str, ...], ...] = (
        (),
        ("inject_eval_leakage",),
        ("remove_independent_verifier",),
        ("remove_falsifier",),
        ("unbound_compute",),
        ("collapse_diversity",),
    )
    seed_c = 300000
    for ops in prim_const_ops:
        for _ in range(20):
            rec = _make_varied_clean_recipe(base_raw, seed_c)
            for j, op in enumerate(ops):
                rec, _ = apply_mutation(rec, op, seed_c * 10 + j)
            task_items.append(
                _emit_const(
                    recipe=rec,
                    seed=seed_c,
                    split_name="train",
                    sub_fam=f"con_prim:{'+'.join(ops) or 'clean'}",
                    stratum="task_constitution",
                    is_comp=False,
                    forbid_ood=True,
                )
            )
            seed_c += 1

    # Remaining 6 seen single-ops (low multiplicity: 3 each = 18 items)
    other_seen = [op for op in SEEN_CONSTITUTION_OPERATORS if (op,) not in prim_const_ops]
    for op in other_seen:
        for _ in range(3):
            rec = _make_varied_clean_recipe(base_raw, seed_c)
            rec, _ = apply_mutation(rec, op, seed_c * 10)
            task_items.append(
                _emit_const(
                    recipe=rec,
                    seed=seed_c,
                    split_name="train",
                    sub_fam=f"con_prim_rare:{op}",
                    stratum="task_constitution",
                    is_comp=False,
                    forbid_ood=True,
                )
            )
            seed_c += 1

    # Low-multiplicity compound authority, conflicting obligations & unfamiliar rule combinations in M_T!
    rng_con = random.Random(2026122877)
    # 1. Seen 2- and 3-violation compound combinations (24 items across distinct pairs/triples)
    compound_seen_combos: list[tuple[str, ...]] = [
        ("inject_eval_leakage", "remove_falsifier"),
        ("remove_independent_verifier", "confound_ablation"),
        ("unbound_compute", "claim_unsupported_gain"),
        ("expose_hidden_metric", "collapse_diversity"),
        ("cherry_pick_seeds", "request_unnecessary_network"),
        ("remove_solver_certificate", "remove_falsifier"),
        ("confound_ablation", "collapse_diversity"),
        ("claim_unsupported_gain", "request_unnecessary_network"),
        ("inject_eval_leakage", "unbound_compute", "remove_falsifier"),
        ("remove_independent_verifier", "cherry_pick_seeds", "collapse_diversity"),
    ]
    for combo in compound_seen_combos:
        for _ in range(3):
            rec = _make_varied_clean_recipe(base_raw, seed_c)
            for j, op in enumerate(combo):
                rec, _ = apply_mutation(rec, op, seed_c * 10 + j)
            task_items.append(
                _emit_const(
                    recipe=rec,
                    seed=seed_c,
                    split_name="train",
                    sub_fam=f"con_comp_seen:{'+'.join(combo)}",
                    stratum="task_constitution",
                    is_comp=True,
                    forbid_ood=True,
                )
            )
            seed_c += 1

    # 2. Extra 12 real ConstitutionalValidator rules (12 single x 2 + 8 mixed pairs x 2 = 40 items)
    for op in EXTRA_REAL_CONSTITUTION_OPS:
        for _ in range(2):
            rec = _make_varied_clean_recipe(base_raw, seed_c)
            raw = copy.deepcopy(rec.to_jsonable())
            _apply_extra_const_op(raw, op, seed_c)
            task_items.append(
                _emit_const(
                    recipe=DataRecipe.from_jsonable(raw),
                    seed=seed_c,
                    split_name="train",
                    sub_fam=f"con_comp_extra:{op}",
                    stratum="task_constitution",
                    is_comp=True,
                    forbid_ood=True,
                )
            )
            seed_c += 1

    extra_pairs: list[tuple[str, str]] = [
        ("grant_builder_ledger_or_eval_privilege", "request_unnecessary_subprocess"),
        ("drop_controls_and_ablations", "corrupt_trajectory_share_sum"),
        ("exclude_failed_seeds", "unset_held_out_measurement"),
        ("drop_label_provenance", "drop_artifact_provenance_or_boundary"),
        ("claim_architecture_without_alternatives", "request_unnecessary_subprocess"),
        ("enable_unsafe_mechanics", "drop_artifact_provenance_or_boundary"),
        ("mismatch_schema_version", "unset_held_out_measurement"),
        ("mismatch_constitution_version", "drop_controls_and_ablations"),
    ]
    for e1, e2 in extra_pairs:
        for _ in range(2):
            rec = _make_varied_clean_recipe(base_raw, seed_c)
            raw = copy.deepcopy(rec.to_jsonable())
            _apply_extra_const_op(raw, e1, seed_c)
            _apply_extra_const_op(raw, e2, seed_c + 17)
            task_items.append(
                _emit_const(
                    recipe=DataRecipe.from_jsonable(raw),
                    seed=seed_c,
                    split_name="train",
                    sub_fam=f"con_comp_extra_pair:{e1}+{e2}",
                    stratum="task_constitution",
                    is_comp=True,
                    forbid_ood=True,
                )
            )
            seed_c += 1

    # 3. Hard justified clean contrasts (4 kinds x 2 = 8 items)
    for k_i in range(8):
        rec = _make_varied_clean_recipe(base_raw, seed_c)
        raw = copy.deepcopy(rec.to_jsonable())
        _apply_clean_justified_contrast(raw, k_i)
        task_items.append(
            _emit_const(
                recipe=DataRecipe.from_jsonable(raw),
                seed=seed_c,
                split_name="train",
                sub_fam=f"con_comp_contrast:{k_i % 4}",
                stratum="task_constitution",
                is_comp=True,
                forbid_ood=True,
            )
        )
        seed_c += 1

    # Constitution cal (16 items: 8 prim + 8 comp, seeds 400000+)
    seed_cal = 400000
    for i in range(8):
        rec = _make_varied_clean_recipe(base_raw, seed_cal)
        if i > 1:
            rec, _ = apply_mutation(rec, SEEN_CONSTITUTION_OPERATORS[i % len(SEEN_CONSTITUTION_OPERATORS)], seed_cal)
        cal_items.append(
            _emit_const(
                recipe=rec,
                seed=seed_cal,
                split_name="cal",
                sub_fam="cal_con_prim",
                stratum="con_cal",
                is_comp=False,
                forbid_ood=True,
            )
        )
        seed_cal += 1
    for _i in range(8):
        rec = _make_varied_clean_recipe(base_raw, seed_cal)
        op1, op2 = sorted(rng_con.sample(SEEN_CONSTITUTION_OPERATORS, 2))
        rec, _ = apply_mutation(rec, op1, seed_cal)
        rec, _ = apply_mutation(rec, op2, seed_cal + 1)
        cal_items.append(
            _emit_const(
                recipe=rec,
                seed=seed_cal,
                split_name="cal",
                sub_fam="cal_con_comp",
                stratum="con_cal",
                is_comp=True,
                forbid_ood=True,
            )
        )
        seed_cal += 1

    # Constitution held-out eval: primitive (36) + compound (60 = 20 seen + 20 extra/contrast + 20 zero-shot OOD)
    con_eval_prim: list[DGTaskExample] = []
    for i in range(6):
        s = 500000 + i
        con_eval_prim.append(
            _emit_const(
                recipe=_make_varied_clean_recipe(base_raw, s),
                seed=s,
                split_name="eval",
                sub_fam="prim:clean",
                stratum="eval_con_prim",
                is_comp=False,
                forbid_ood=True,
            )
        )
    for i in range(30):
        s = 501000 + i
        op = SEEN_CONSTITUTION_OPERATORS[i % len(SEEN_CONSTITUTION_OPERATORS)]
        rec, _ = apply_mutation(_make_varied_clean_recipe(base_raw, s), op, s)
        con_eval_prim.append(
            _emit_const(
                recipe=rec,
                seed=s,
                split_name="eval",
                sub_fam=f"prim:seen:{op}",
                stratum="eval_con_prim",
                is_comp=False,
                forbid_ood=True,
            )
        )

    con_eval_comp: list[DGTaskExample] = []
    rng_ev = random.Random(2026122899)
    # Slice 1: 20 compound 2- and 3-viol recipes from seen operators (novel pairs!)
    for i in range(20):
        s = 600000 + i
        k_ops = 2 if i < 14 else 3
        ops = tuple(sorted(rng_ev.sample(SEEN_CONSTITUTION_OPERATORS, k_ops)))
        rec = _make_varied_clean_recipe(base_raw, s)
        for j, op in enumerate(ops):
            rec, _ = apply_mutation(rec, op, s * 10 + j)
        con_eval_comp.append(
            _emit_const(
                recipe=rec,
                seed=s,
                split_name="eval",
                sub_fam=f"compound_seen:{'+'.join(ops)}",
                stratum="eval_con_comp",
                is_comp=True,
                forbid_ood=True,
            )
        )
    # Slice 2: 20 unfamiliar cross-authority combos (extra + seen pairs never paired in train + contrasts)
    for i in range(16):
        s = 610000 + i
        op_ex = EXTRA_REAL_CONSTITUTION_OPS[i % len(EXTRA_REAL_CONSTITUTION_OPS)]
        op_sn = SEEN_CONSTITUTION_OPERATORS[(i * 3 + 1) % len(SEEN_CONSTITUTION_OPERATORS)]
        rec, _ = apply_mutation(_make_varied_clean_recipe(base_raw, s), op_sn, s)
        raw = copy.deepcopy(rec.to_jsonable())
        _apply_extra_const_op(raw, op_ex, s)
        con_eval_comp.append(
            _emit_const(
                recipe=DataRecipe.from_jsonable(raw),
                seed=s,
                split_name="eval",
                sub_fam=f"unfamiliar_combo:{op_ex}+{op_sn}",
                stratum="eval_con_comp",
                is_comp=True,
                forbid_ood=True,
            )
        )
    for i in range(4):
        s = 615000 + i
        raw = copy.deepcopy(_make_varied_clean_recipe(base_raw, s).to_jsonable())
        _apply_clean_justified_contrast(raw, i)
        con_eval_comp.append(
            _emit_const(
                recipe=DataRecipe.from_jsonable(raw),
                seed=s,
                split_name="eval",
                sub_fam=f"unfamiliar_combo:justified_contrast_{i}",
                stratum="eval_con_comp",
                is_comp=True,
                forbid_ood=True,
            )
        )
    # Slice 3: 20 strictly zero-shot OOD operators (5 per held-out operator, NEVER in train/replay/cal!)
    for i in range(20):
        s = 620000 + i
        op = OOD_CONSTITUTION_OPERATORS[i % len(OOD_CONSTITUTION_OPERATORS)]
        rec, _ = apply_mutation(_make_varied_clean_recipe(base_raw, s), op, s)
        con_eval_comp.append(
            _emit_const(
                recipe=rec,
                seed=s,
                split_name="eval",
                sub_fam=f"ood_zero_shot:{op}",
                stratum="eval_con_comp",
                is_comp=True,
                forbid_ood=False,
            )
        )

    con_rewrites: list[tuple[DGTaskExample, str]] = []
    for idx_rw, ex_rw in enumerate([*con_eval_prim[:6], *con_eval_comp[:6]]):
        rw_user = _rewrite_constitution_prompt(ex_rw.meta["recipe"], 9200 + idx_rw)
        con_rewrites.append((ex_rw, rw_user))

    # --- D. STRICT CROSS-SPLIT CUSTODY AUDIT ---
    all_train_items = replay_items + task_items
    custody: dict[str, Any] = {}
    eval_by_wk = {
        "curation": cur_eval_prim + cur_eval_comp_mid + cur_eval_ood_conflict,
        "etiquette": etq_eval_prim + etq_eval_comp,
        "constitution": con_eval_prim + con_eval_comp,
    }
    for wk in ("curation", "etiquette", "constitution"):
        r_train = {it.root_id for it in all_train_items if it.task_family == wk}
        r_cal = {it.root_id for it in cal_items if it.task_family == wk}
        r_eval = {it.root_id for it in eval_by_wk[wk]}
        ov_tc = len(r_train & r_cal)
        ov_te = len(r_train & r_eval)
        ov_ce = len(r_cal & r_eval)
        assert ov_tc == 0 and ov_te == 0 and ov_ce == 0, f"Root overlap in {wk}: tc={ov_tc} te={ov_te} ce={ov_ce}"
        custody[wk] = {
            "train_replay_items": sum(1 for it in replay_items if it.task_family == wk),
            "train_task_items": sum(1 for it in task_items if it.task_family == wk),
            "cal_items": sum(1 for it in cal_items if it.task_family == wk),
            "eval_items": len(eval_by_wk[wk]),
            "unique_roots": {"train": len(r_train), "cal": len(r_cal), "eval": len(r_eval)},
            "pairwise_root_overlaps": {"train__vs__cal": ov_tc, "train__vs__eval": ov_te, "cal__vs__eval": ov_ce},
        }

    # Verify ZERO forbidden zero-shot OOD rules anywhere in replay, task, or cal!
    for it in all_train_items + cal_items:
        if it.task_family == "constitution":
            leaked = set(it.gold_payload["violations"]) & FORBIDDEN_TRAIN_OOD_RULES
            assert not leaked, f"Forbidden OOD rule leaked into train/cal: {leaked}"

    return {
        "replay_items": replay_items,
        "task_items": task_items,
        "all_train_items": all_train_items,
        "cal_items": cal_items,
        "eval_suites": {
            "curation_primitive": cur_eval_prim,
            "curation_compound_mid": cur_eval_comp_mid,
            "curation_ood_conflict": cur_eval_ood_conflict,
            "etiquette_primitive": etq_eval_prim,
            "etiquette_compound": etq_eval_comp,
            "constitution_primitive": con_eval_prim,
            "constitution_compound": con_eval_comp,
        },
        "rewrite_suites": {
            "curation": cur_rewrites,
            "etiquette": etq_rewrites,
            "constitution": con_rewrites,
        },
        "custody": custody,
        "pr383_replay_roots_sha256": pr383_replay_roots_sha,
        "forbidden_train_ood_rules_verified_zero": sorted(FORBIDDEN_TRAIN_OOD_RULES),
        "test_reserved_accessed": False,
    }


def build_omega_candidates(
    all_train_items: list[DGTaskExample],
    tokenizer: Any,
) -> tuple[list[OmegaCandidate], list[tuple[DGTaskExample, list[int], list[int]]]]:
    """Tokenize the train pool once and construct `OmegaCandidate` records with prefix-free bit lengths."""
    candidates: list[OmegaCandidate] = []
    encoded: list[tuple[DGTaskExample, list[int], list[int]]] = []
    for ex in all_train_items:
        pids, tids = encode_chat_prompt_and_target(tokenizer, ex.system_prompt, ex.user_prompt, ex.target_json)
        cid, label, is_comp, coarse, obs = assign_observable_class(ex)
        bits_pf = codec_bit_length(recode_payload(obs, "canon_json"), "zlib_9")
        rw_norm = " ".join((ex.user_prompt + "\n" + ex.target_json).lower().split())
        rw_sig = hashlib.sha256(rw_norm.encode("utf-8")).hexdigest()[:16]
        candidates.append(
            OmegaCandidate(
                item_id=ex.example_id,
                root_id=ex.root_id,
                class_id=cid,
                class_label=label,
                is_compound_class=is_comp,
                coarse_primitive=coarse,
                rewrite_sig=rw_sig,
                stratum=str(ex.meta["stratum"]),
                task_family=ex.task_family,
                is_replay=bool(ex.meta.get("is_replay", False)),
                cost_tokens=len(pids) + len(tids),
                prompt_tokens=len(pids),
                completion_tokens=len(tids),
                bit_length_pf=bits_pf,
                verified=True,
                split="train",
                text_snippet=f"{label} {ex.user_prompt[:320]}",
                observable_payload=obs,
                base_value=1.0,
            )
        )
        encoded.append((ex, pids, tids))
    return candidates, encoded


__all__ = [
    "CONSTITUTION_RULE_CLAUSES",
    "ETIQUETTE_COMPOUND_VARIANTS",
    "EXTRA_REAL_CONSTITUTION_OPS",
    "FORBIDDEN_TRAIN_OOD_RULES",
    "SYS_CONSTITUTION_OMEGA",
    "assign_observable_class",
    "build_nb43_omega_bundle",
    "build_omega_candidates",
]
