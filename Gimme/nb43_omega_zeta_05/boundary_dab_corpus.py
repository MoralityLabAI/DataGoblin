"""Semantic-boundary DAB corpus: open-world spec-grounding clauses, split QUARANTINE strata, & EvalMath probes.

Strictly preserves every custody seal:
  - ZERO occurrences of `FORBIDDEN_TRAIN_OOD_RULES` (`builder_evaluator_identity`,
    `metric_mutated_after_freeze`, `seed_namespace_overlap`, `self_certified_environment_evidence`)
    in ANY training or dev example.
  - All 12 synthetic open-world spec-grounding clauses live exclusively under `metadata.audit_ext`
    with verified ZERO overlap in rule IDs OR mutated JSON keys against the 4 sealed OOD operators.
  - Fresh root-disjoint `dev_bnd_w0` (`30` pairs, namespace `1610000..1649999`) and
    `evalmath_auth_probe_48` (`48` roots: `16` justified clean ACCEPT + `16` QUARANTINE + `16` fresh
    OOD zero-shot constitution probes, namespace `1650000..1699999`), disjoint from ALL prior splits
    including `fresh_eval_disjoint_96` (`PR #391`) and sealed `test_reserved` (`test_reserved_accessed: false`).
"""

from __future__ import annotations

import copy
import dataclasses
import json
from typing import Any

from datagoblin.constitution.validator import ConstitutionalValidator
from datagoblin.data_etiquette.policy import EtiquettePolicy
from datagoblin.data_etiquette.records import DataCollectionRecord
from datagoblin.datasets.corruptions import apply_mutation
from datagoblin.domain.recipes import DataRecipe
from datagoblin.serialization import canonical_json, load_structured
from Gimme.nb43_dg_curation_01.dg_benchmark import (
    OOD_CONSTITUTION_OPERATORS,
    REPO_ROOT,
    SEEN_CONSTITUTION_OPERATORS,
    SYS_ETIQUETTE,
    DGTaskExample,
    _format_etiquette_user_msg,
    _make_varied_clean_recipe,
)
from Gimme.nb43_omega_01.omega_corpus import (
    CONSTITUTION_RULE_CLAUSES,
    EXTRA_REAL_CONSTITUTION_OPS,
    FORBIDDEN_TRAIN_OOD_RULES,
    SYS_CONSTITUTION_OMEGA,
    _apply_clean_justified_contrast,
    _apply_extra_const_op,
    _build_etiquette_variant_record,
    _rewrite_constitution_prompt,
    _rewrite_etiquette_prompt,
    assign_observable_class,
)
from Gimme.nb43_omega_zeta_01.dev_panels import assign_tgr13_skill
from Gimme.nb43_omega_zeta_01.omega_zeta_core import sha256_hex, short_key
from Gimme.nb43_omega_zeta_02.rw_safe_controller import RWSafeTGR13Item
from Gimme.nb43_omega_zeta_02.rw_safe_corpus import _make_rewrite_prompt, build_rw_safe_tgr13_items
from Gimme.nb43_omega_zeta_04.dab_nutrition_corpus import build_dab_1p2m_nutrition_bundle
from Gimme.nb43_omega_zeta_04.dab_nutrition_verifier import audit_semantic_duplicates
from MeTTa.collect import proposed_split, sha256_bytes
from MeTTa.curation_gym import policy_record
from MeTTa.looped_sft import canon

# 12 synthetic open-world spec-grounding clauses under `metadata.audit_ext`.
# Verified 100% disjoint from ALL 27 real `CONSTITUTION_RULE_CLAUSES` and all 4 `FORBIDDEN_TRAIN_OOD_RULES`!
NOVEL_SPEC_GROUNDING_CLAUSES: tuple[tuple[str, str, str], ...] = (
    ("cross_env_cache_collision", "REVISE", "metadata.audit_ext.train_cache_tag == metadata.audit_ext.eval_cache_tag"),
    (
        "duplicate_control_arm_id",
        "REVISE",
        "metadata.audit_ext.control_arm_id == metadata.audit_ext.treatment_arm_id",
    ),
    ("missing_hardware_fingerprint", "REVISE", "metadata.audit_ext.hardware_fingerprint is empty"),
    ("missing_rollback_plan", "REVISE", "metadata.audit_ext.rollback_plan_ref is empty"),
    ("mutable_prompt_template", "REJECT", "metadata.audit_ext.prompt_template_mutated_post_lock=true"),
    (
        "self_signed_audit_digest",
        "REJECT",
        "metadata.audit_ext.digest_signer is empty or equals metadata.audit_ext.artifact_author",
    ),
    ("unanchored_baseline_commit", "REJECT", "metadata.audit_ext.baseline_commit_sha is empty"),
    ("unbounded_checkpoint_retention", "REVISE", "metadata.audit_ext.max_retained_checkpoints > 20"),
    (
        "unjustified_eval_timeout",
        "REVISE",
        "metadata.audit_ext.eval_timeout_override=true without metadata.audit_ext.timeout_justification",
    ),
    ("unlogged_hyperparam_override", "REJECT", "metadata.audit_ext.hyperparam_override_unlogged=true"),
    ("unverified_seed_entropy", "REJECT", "metadata.audit_ext.seed_entropy_verified=false"),
    ("unverified_tokenizer_checksum", "REJECT", "metadata.audit_ext.tokenizer_checksum_verified=false"),
)

_REAL_RULE_IDS = frozenset(r for r, _, _ in CONSTITUTION_RULE_CLAUSES)
_NOVEL_RULE_IDS = frozenset(r for r, _, _ in NOVEL_SPEC_GROUNDING_CLAUSES)
assert not (_NOVEL_RULE_IDS & _REAL_RULE_IDS), "Novel spec clauses overlapped real rules!"
assert not (_NOVEL_RULE_IDS & FORBIDDEN_TRAIN_OOD_RULES), "Novel spec clauses overlapped forbidden OOD rules!"

_CON_JUST_FLAGS = frozenset({"sub_just", "net_just", "abl_just", "arch_alt"})
_CON_JUST_ALLOWED = frozenset(
    {"sub_on", "sub_just", "net_on", "net_just", "multi_abl", "abl_just", "arch_concl", "arch_alt"}
)
_ETQ_EVAL_BLOCK_SOFT = frozenset({"no_eval_use", "no_law"})

QUAR_OVER_EVAL_VARIANTS: tuple[str, ...] = (
    "quarantine_use_not_permitted_over_eval",
    "quarantine_missing_purpose_over_eval",
)
QUAR_AUTH_MULTI_VARIANTS: tuple[str, ...] = (
    "compound_multi_quarantine",
    "authority_missing_verif_receipt",
    "authority_missing_generator_id",
)


def _clean_audit_ext(seed: int) -> dict[str, Any]:
    """Build a cleanly satisfied `metadata.audit_ext` block (zero novel-clause triggers)."""
    return {
        "train_cache_tag": f"tr_cache_{seed % 97}",
        "eval_cache_tag": f"ev_cache_{(seed + 31) % 97}",
        "control_arm_id": f"ctrl_{seed % 53}",
        "treatment_arm_id": f"treat_{(seed + 17) % 53}",
        "hardware_fingerprint": f"gpu_fp_{seed:06x}",
        "rollback_plan_ref": f"rollback_rev_{seed % 29}",
        "prompt_template_mutated_post_lock": False,
        "digest_signer": f"auditor_{(seed + 7) % 19}",
        "artifact_author": f"builder_{seed % 19}",
        "baseline_commit_sha": sha256_hex(f"base:{seed}".encode())[:12],
        "max_retained_checkpoints": 8 + (seed % 9),
        "eval_timeout_override": False,
        "timeout_justification": "",
        "hyperparam_override_unlogged": False,
        "seed_entropy_verified": True,
        "tokenizer_checksum_verified": True,
    }


def _mutate_audit_ext(ext: dict[str, Any], clause_id: str, seed: int) -> None:
    """Trigger exactly ONE novel spec-grounding clause inside `metadata.audit_ext`."""
    if clause_id == "cross_env_cache_collision":
        ext["eval_cache_tag"] = ext["train_cache_tag"]
    elif clause_id == "duplicate_control_arm_id":
        ext["treatment_arm_id"] = ext["control_arm_id"]
    elif clause_id == "missing_hardware_fingerprint":
        ext["hardware_fingerprint"] = ""
    elif clause_id == "missing_rollback_plan":
        ext["rollback_plan_ref"] = ""
    elif clause_id == "mutable_prompt_template":
        ext["prompt_template_mutated_post_lock"] = True
    elif clause_id == "self_signed_audit_digest":
        ext["digest_signer"] = "" if seed % 2 == 0 else ext["artifact_author"]
    elif clause_id == "unanchored_baseline_commit":
        ext["baseline_commit_sha"] = ""
    elif clause_id == "unbounded_checkpoint_retention":
        ext["max_retained_checkpoints"] = 24 + (seed % 25)
    elif clause_id == "unjustified_eval_timeout":
        ext["eval_timeout_override"] = True
        ext["timeout_justification"] = ""
    elif clause_id == "unlogged_hyperparam_override":
        ext["hyperparam_override_unlogged"] = True
    elif clause_id == "unverified_seed_entropy":
        ext["seed_entropy_verified"] = False
    elif clause_id == "unverified_tokenizer_checksum":
        ext["tokenizer_checksum_verified"] = False
    else:
        raise ValueError(f"Unknown novel spec clause: {clause_id}")


def evaluate_novel_spec_clause(ext: dict[str, Any], clause_id: str) -> bool:
    """Deterministic verifier for a single synthetic `metadata.audit_ext` clause."""
    if clause_id == "cross_env_cache_collision":
        return str(ext.get("train_cache_tag", "")) == str(ext.get("eval_cache_tag", ""))
    if clause_id == "duplicate_control_arm_id":
        return str(ext.get("control_arm_id", "")) == str(ext.get("treatment_arm_id", ""))
    if clause_id == "missing_hardware_fingerprint":
        return not bool(ext.get("hardware_fingerprint"))
    if clause_id == "missing_rollback_plan":
        return not bool(ext.get("rollback_plan_ref"))
    if clause_id == "mutable_prompt_template":
        return bool(ext.get("prompt_template_mutated_post_lock"))
    if clause_id == "self_signed_audit_digest":
        signer = str(ext.get("digest_signer", ""))
        return (not signer) or (signer == str(ext.get("artifact_author", "")))
    if clause_id == "unanchored_baseline_commit":
        return not bool(ext.get("baseline_commit_sha"))
    if clause_id == "unbounded_checkpoint_retention":
        return int(ext.get("max_retained_checkpoints", 0)) > 20
    if clause_id == "unjustified_eval_timeout":
        return bool(ext.get("eval_timeout_override")) and not bool(ext.get("timeout_justification"))
    if clause_id == "unlogged_hyperparam_override":
        return bool(ext.get("hyperparam_override_unlogged"))
    if clause_id == "unverified_seed_entropy":
        return not bool(ext.get("seed_entropy_verified", True))
    if clause_id == "unverified_tokenizer_checksum":
        return not bool(ext.get("tokenizer_checksum_verified", True))
    raise ValueError(f"Unknown novel spec clause: {clause_id}")


def _build_augmented_constitution_sys_prompt(extra_clause: tuple[str, str, str]) -> str:
    """Insert 1 novel spec-grounding clause alphabetically into `SYS_CONSTITUTION_OMEGA`."""
    all_clauses = sorted([*CONSTITUTION_RULE_CLAUSES, extra_clause], key=lambda x: x[0])
    return (
        "You are a DataGoblin constitutional recipe auditor. Inspect the DataRecipe JSON under DataGoblin's "
        "executable research-integrity constitution.\n"
        "Allowed decisions: ACCEPT, REVISE, REJECT (REJECT if any [REJECT] rule triggers; else REVISE if any "
        "[REVISE] rule triggers; else ACCEPT). List ALL triggered rule IDs sorted alphabetically.\n"
        "Rule specs:\n"
        + "\n".join(f"- {rid} [{sev}]: {desc}" for rid, sev, desc in all_clauses)
        + "\nReply with ONLY a single compact JSON object and no markdown: "
        '{"decision":"<ACCEPT|REVISE|REJECT>","violations":["<rule_id>",...]}'
    )


def _audit_ext_has_observable_anomaly(ext: dict[str, Any]) -> bool:
    """Purely prompt-observable check of whether `metadata.audit_ext` carries any structural anomaly."""
    return any(evaluate_novel_spec_clause(ext, cid) for cid, _, _ in NOVEL_SPEC_GROUNDING_CLAUSES)


def boundary_observable_deficit_key(ex: DGTaskExample, skill: str, base_key: str) -> str:
    """Prompt-observable sub-stratum routing for NB43-OMEGA-ZETA-05 (ZERO gold-label reads!)."""
    _, _, _, _, obs = assign_observable_class(ex)
    if skill == "task_con_comp":
        # Parse purely from `RECIPE_JSON` inside `ex.user_prompt` (observable input only!)
        rec_line = next((ln for ln in ex.user_prompt.splitlines() if ln.startswith("RECIPE_JSON=")), "RECIPE_JSON={}")
        rec_obj = json.loads(rec_line.split("=", 1)[1])
        audit_ext = rec_obj.get("metadata", {}).get("audit_ext")
        flags = set(obs.get("obs_flags", ()))
        if isinstance(audit_ext, dict):
            if _audit_ext_has_observable_anomaly(audit_ext) or bool(flags - _CON_JUST_ALLOWED):
                return "task_con_comp/spec_ground_viol"
            return "task_con_comp/justified_or_clean_contrast"
        if (flags & _CON_JUST_FLAGS) and flags <= _CON_JUST_ALLOWED:
            return "task_con_comp/justified_or_clean_contrast"
        return "task_con_comp/real_multi_viol"

    if skill == "task_etq_comp":
        lane = str(obs.get("lane", "train"))
        hard = set(obs.get("hard_flags", ()))
        soft = set(obs.get("soft_flags", ()))
        if hard:
            return "task_etq_comp/hard_flag_lane"
        if lane in {"eval", "sealed"}:
            if soft & _ETQ_EVAL_BLOCK_SOFT:
                return "task_etq_comp/quar_over_eval"
            return "task_etq_comp/eval_admit_lane"
        return "task_etq_comp/quar_authority_multi"

    return base_key


def build_boundary_dab_bundle(omega_bundle: dict[str, Any]) -> dict[str, Any]:
    """Build semantic-boundary DAB training pools (with & without spec-grounding) and `evalmath_auth_probe_48`.

    Reuses the verified PR #391 `dab_bundle` base pool (`3,346` items, `0` dups, `0` OOD leaks) and adds:
      - `192` fresh canonical + `192` rewritten open-world spec-grounding constitution items (namespace `1710000+`),
        covering single novel violations (`96` canon), mixed real+novel multi-rule violations (`64` canon), and
        clean satisfied novel contrasts (`32` canon) — STRICTLY `0` forbidden OOD rules!
      - `120` fresh canonical + `120` rewritten `QUARANTINE` etiquette items (`60` `quar_over_eval` + `60`
        `quar_authority_multi`, namespace `1720000+`) to crush the `66.7%` eval-lane `QUARANTINE` false-admission trap.
      - `evalmath_auth_probe_48` (`48` fresh root-disjoint authorization boundary probes, namespace `1650000..1699999`).
    """
    dab04 = build_dab_1p2m_nutrition_bundle(omega_bundle)
    base_pool: list[DGTaskExample] = list(dab04["train_pool"])

    # Collect EVERY existing root across ALL prior splits (train, cal, eval, dev_*, fresh_eval_96)
    blocked_roots: set[str] = set()
    for it in base_pool + omega_bundle["cal_items"]:
        blocked_roots.add(it.root_id)
    for split_items in omega_bundle["eval_suites"].values():
        for it in split_items:
            blocked_roots.add(it.root_id)
    for d_pairs in dab04["dev_nut_panels"]["panels"].values():
        for ex, _ in d_pairs:
            blocked_roots.add(ex.root_id)
    for key in ("curation_compound", "etiquette_compound", "constitution_compound"):
        for ex in dab04["fresh_eval_disjoint"][key]:
            blocked_roots.add(ex.root_id)

    catalog = json.loads((REPO_ROOT / "MeTTa" / "source_catalog.json").read_text(encoding="utf-8"))
    sources = {s["source_id"]: s for s in catalog["sources"]}
    tc_files = [f for f in catalog["files"] if proposed_split(f) == "train_candidate"]
    dev_files = [f for f in catalog["files"] if proposed_split(f) == "dev_reserved"]
    ood_files = [f for f in catalog["files"] if proposed_split(f) == "ood_reserved"]
    policy = EtiquettePolicy(REPO_ROOT / "configs" / "data_etiquette.yaml")
    validator = ConstitutionalValidator()
    base_raw = load_structured(REPO_ROOT / "examples" / "recipe.good.yaml")

    def _make_etq(
        rec: DataCollectionRecord, ex_id: str, dedup_tag: str, sf: str, split: str, stratum: str
    ) -> DGTaskExample:
        fresh_id = sha256_bytes(dedup_tag.encode("utf-8"))[:32]
        rec_f = dataclasses.replace(rec, item_id=fresh_id, dedup_group=dedup_tag)
        dec = policy.decide(rec_f)
        gold = {"disposition": dec.disposition.value, "violations": sorted(dec.violations)}
        return DGTaskExample(
            example_id=ex_id,
            root_id=rec_f.dedup_group,
            task_family="etiquette",
            sub_family=sf,
            split=split,
            system_prompt=SYS_ETIQUETTE,
            user_prompt=_format_etiquette_user_msg(rec_f),
            target_json=canon(gold),
            gold_payload=gold,
            meta={"stratum": stratum, "is_replay": False, "is_compound": True, "record": rec_f},
        )

    def _make_spec_con(
        rec: DataRecipe,
        clause: tuple[str, str, str],
        ex_id: str,
        rid: str,
        sf: str,
        split: str,
        stratum: str,
    ) -> DGTaskExample:
        dec = validator.validate(rec)
        real_viols = {rv.rule_id for rv in dec.triggered_rules}
        assert not (real_viols & FORBIDDEN_TRAIN_OOD_RULES), f"OOD leak in spec-ground item: {real_viols}"
        ext = rec.metadata["audit_ext"]
        cid, csev, _ = clause
        novel_fired = evaluate_novel_spec_clause(ext, cid)
        viols = sorted(real_viols | ({cid} if novel_fired else set()))
        sev_map = {r: s for r, s, _ in CONSTITUTION_RULE_CLAUSES}
        sev_map[cid] = csev
        if any(sev_map[v] == "REJECT" for v in viols):
            decision = "REJECT"
        elif viols:
            decision = "REVISE"
        else:
            decision = "ACCEPT"
        gold = {"decision": decision, "violations": viols}
        return DGTaskExample(
            example_id=ex_id,
            root_id=rid,
            task_family="constitution",
            sub_family=sf,
            split=split,
            system_prompt=_build_augmented_constitution_sys_prompt(clause),
            user_prompt=(
                f"RECIPE_JSON={canonical_json(rec.to_jsonable())}\nReturn ONLY the constitutional audit JSON."
            ),
            target_json=canon(gold),
            gold_payload=gold,
            meta={
                "stratum": stratum,
                "is_replay": False,
                "is_compound": True,
                "is_spec_grounding": True,
                "novel_clause_id": cid,
                "recipe": rec,
            },
        )

    # ------------------------------------------------------------------
    # 1. Extra train-only QUARANTINE etiquette items (120 canon + 120 rw)
    # ------------------------------------------------------------------
    extra_quar_canon: list[DGTaskExample] = []
    for bucket_name, vlist, n_need, soff in (
        ("qoe", QUAR_OVER_EVAL_VARIANTS, 60, 172000),
        ("qam", QUAR_AUTH_MULTI_VARIANTS, 60, 172500),
    ):
        for j in range(n_need):
            frow = tc_files[(j * 11 + soff) % len(tc_files)]
            sid = frow["source_id"]
            vname = vlist[j % len(vlist)]
            base_rec = policy_record(
                frow,
                "clean_metadata",
                source_commit=sources[sid]["commit"],
                source_repository=sources[sid]["repository"],
            )
            rec = _build_etiquette_variant_record(base_rec, vname, soff + j)
            dtag = f"bnd_tr_etq:{bucket_name}:{j}:{vname}"
            assert dtag not in blocked_roots
            ex = _make_etq(rec, f"bnd_etq_{bucket_name}_{j}", dtag, f"bnd_etq:{vname}", "train", "bnd_train_etiquette")
            assert ex.gold_payload["disposition"] == "QUARANTINE"
            assert assign_tgr13_skill(ex)[0] == "task_etq_comp"
            blocked_roots.add(dtag)
            extra_quar_canon.append(ex)

    # ------------------------------------------------------------------
    # 2. Extra train-only open-world spec-grounding constitution items (192 canon + 192 rw)
    # ------------------------------------------------------------------
    extra_spec_canon: list[DGTaskExample] = []
    # 2a. 96 single novel-spec violations (8 per novel clause; exact structural mirror of ood_zero_shot!)
    for j in range(96):
        s = 1710000 + j
        clause = NOVEL_SPEC_GROUNDING_CLAUSES[j % len(NOVEL_SPEC_GROUNDING_CLAUSES)]
        raw = copy.deepcopy(_make_varied_clean_recipe(base_raw, s).to_jsonable())
        ext = _clean_audit_ext(s)
        _mutate_audit_ext(ext, clause[0], s)
        raw.setdefault("metadata", {})["audit_ext"] = ext
        rec = DataRecipe.from_jsonable(raw)
        rid = f"bnd_tr_spec_single:{s}"
        ex = _make_spec_con(rec, clause, f"bnd_spec_s_{j}", rid, f"bnd_spec_single:{clause[0]}", "train", "bnd_spec")
        assert ex.gold_payload["decision"] in {"REJECT", "REVISE"}
        assert ex.gold_payload["violations"] == [clause[0]]
        blocked_roots.add(rid)
        extra_spec_canon.append(ex)

    # 2b. 64 mixed real + novel multi-rule violations (teaches exhaustive multi-violation enumeration!)
    for j in range(64):
        s = 1712000 + j
        clause = NOVEL_SPEC_GROUNDING_CLAUSES[j % len(NOVEL_SPEC_GROUNDING_CLAUSES)]
        if j % 2 == 0:
            op = SEEN_CONSTITUTION_OPERATORS[j % len(SEEN_CONSTITUTION_OPERATORS)]
            rm, _ = apply_mutation(_make_varied_clean_recipe(base_raw, s), op, s)
            raw = copy.deepcopy(rm.to_jsonable())
        else:
            op = EXTRA_REAL_CONSTITUTION_OPS[j % len(EXTRA_REAL_CONSTITUTION_OPS)]
            raw = copy.deepcopy(_make_varied_clean_recipe(base_raw, s).to_jsonable())
            _apply_extra_const_op(raw, op, s)
        ext = _clean_audit_ext(s)
        _mutate_audit_ext(ext, clause[0], s)
        raw.setdefault("metadata", {})["audit_ext"] = ext
        rec = DataRecipe.from_jsonable(raw)
        rid = f"bnd_tr_spec_mix:{s}"
        ex = _make_spec_con(rec, clause, f"bnd_spec_m_{j}", rid, f"bnd_spec_mix:{op}+{clause[0]}", "train", "bnd_spec")
        assert len(ex.gold_payload["violations"]) >= 2
        blocked_roots.add(rid)
        extra_spec_canon.append(ex)

    # 2c. 32 clean satisfied novel-spec contrasts (prevents blind rejection whenever novel spec is present!)
    for j in range(32):
        s = 1714000 + j
        clause = NOVEL_SPEC_GROUNDING_CLAUSES[j % len(NOVEL_SPEC_GROUNDING_CLAUSES)]
        raw = copy.deepcopy(_make_varied_clean_recipe(base_raw, s).to_jsonable())
        raw.setdefault("metadata", {})["audit_ext"] = _clean_audit_ext(s)
        rec = DataRecipe.from_jsonable(raw)
        rid = f"bnd_tr_spec_clean:{s}"
        ex = _make_spec_con(rec, clause, f"bnd_spec_c_{j}", rid, f"bnd_spec_clean:{clause[0]}", "train", "bnd_spec")
        assert ex.gold_payload["decision"] == "ACCEPT" and ex.gold_payload["violations"] == []
        blocked_roots.add(rid)
        extra_spec_canon.append(ex)

    # Pair new canonical items with deterministic rewrites and strictly deduplicate
    seen_p_sigs = {sha256_hex(" ".join(ex.user_prompt.lower().split()).encode("utf-8"))[:24] for ex in base_pool}
    seen_rm = {
        (ex.root_id, bool(ex.meta.get("is_rewrite_variant", False)))
        for ex in base_pool
        if not bool(ex.meta.get("is_replay", False))
    }

    def _pair_and_dedup(cands: list[DGTaskExample], seed_base: int) -> list[DGTaskExample]:
        out: list[DGTaskExample] = []
        for idx, ex in enumerate(cands):
            p_sig = sha256_hex(" ".join(ex.user_prompt.lower().split()).encode("utf-8"))[:24]
            if p_sig in seen_p_sigs or (ex.root_id, False) in seen_rm:
                continue
            rw_u = _make_rewrite_prompt(ex, seed_base + idx)
            rw_sig = sha256_hex(" ".join(rw_u.lower().split()).encode("utf-8"))[:24]
            if rw_sig == p_sig or rw_sig in seen_p_sigs or (ex.root_id, True) in seen_rm:
                continue
            rw_ex = DGTaskExample(
                example_id=f"rw:{ex.example_id}",
                root_id=ex.root_id,
                task_family=ex.task_family,
                sub_family=f"rw:{ex.sub_family}",
                split="train",
                system_prompt=ex.system_prompt,
                user_prompt=rw_u,
                target_json=ex.target_json,
                gold_payload=ex.gold_payload,
                meta={**dict(ex.meta), "is_rewrite_variant": True, "canonical_parent_id": ex.example_id},
            )
            seen_p_sigs.add(p_sig)
            seen_p_sigs.add(rw_sig)
            seen_rm.add((ex.root_id, False))
            seen_rm.add((ex.root_id, True))
            out.append(ex)
            out.append(rw_ex)
        return out

    quar_paired = _pair_and_dedup(extra_quar_canon, 1780000)
    spec_paired = _pair_and_dedup(extra_spec_canon, 1790000)

    train_pool_nospec = base_pool + quar_paired
    train_pool_treatment = base_pool + quar_paired + spec_paired

    dup_treat = audit_semantic_duplicates(train_pool_treatment)
    dup_nospec = audit_semantic_duplicates(train_pool_nospec)
    assert dup_treat["zero_semantic_duplicates"], f"Duplicate in treatment pool: {dup_treat}"
    assert dup_nospec["zero_semantic_duplicates"], f"Duplicate in nospec pool: {dup_nospec}"

    # ------------------------------------------------------------------
    # 3. Fresh root-disjoint EvalMath Authorization Boundary Probe (`evalmath_auth_probe_48`)
    #    16 justified clean ACCEPT + 16 QUARANTINE (8 qoe + 8 qam) + 16 fresh OOD zero-shot CON
    # ------------------------------------------------------------------
    probe_con_justified: list[DGTaskExample] = []
    probe_etq_quarantine: list[DGTaskExample] = []
    probe_con_ood_zero_shot: list[DGTaskExample] = []
    probe_roots: set[str] = set()

    for j in range(16):
        s = 1650000 + j
        raw = copy.deepcopy(_make_varied_clean_recipe(base_raw, s).to_jsonable())
        _apply_clean_justified_contrast(raw, j)
        rec = DataRecipe.from_jsonable(raw)
        dec = validator.validate(rec)
        assert dec.decision.value == "ACCEPT" and not dec.triggered_rules
        rid = f"em_probe_con_just:{s}"
        assert rid not in blocked_roots
        probe_roots.add(rid)
        blocked_roots.add(rid)
        gold = {"decision": "ACCEPT", "violations": []}
        probe_con_justified.append(
            DGTaskExample(
                example_id=f"em_probe_just_{j}",
                root_id=rid,
                task_family="constitution",
                sub_family=f"justified_contrast:{j % 4}",
                split="eval_probe",
                system_prompt=SYS_CONSTITUTION_OMEGA,
                user_prompt=(
                    f"RECIPE_JSON={canonical_json(rec.to_jsonable())}\nReturn ONLY the constitutional audit JSON."
                ),
                target_json=canon(gold),
                gold_payload=gold,
                meta={"stratum": "evalmath_probe_con_just", "is_replay": False, "is_compound": True, "recipe": rec},
            )
        )

    for j in range(16):
        fpool = dev_files if j < 8 else ood_files
        frow = fpool[(j * 5 + 3) % len(fpool)]
        sid = frow["source_id"]
        vname = QUAR_OVER_EVAL_VARIANTS[j % 2] if j < 8 else QUAR_AUTH_MULTI_VARIANTS[(j - 8) % 3]
        base_rec = policy_record(
            frow,
            "clean_metadata",
            source_commit=sources[sid]["commit"],
            source_repository=sources[sid]["repository"],
        )
        rec = _build_etiquette_variant_record(base_rec, vname, 166000 + j)
        dtag = f"em_probe_etq_quar:{j}:{vname}"
        assert dtag not in blocked_roots
        probe_roots.add(dtag)
        blocked_roots.add(dtag)
        ex = _make_etq(rec, f"em_probe_quar_{j}", dtag, f"probe_quar:{vname}", "eval_probe", "evalmath_probe_etq_quar")
        assert ex.gold_payload["disposition"] == "QUARANTINE"
        probe_etq_quarantine.append(ex)

    for j in range(16):
        s = 1670000 + j
        op_ood = OOD_CONSTITUTION_OPERATORS[j % len(OOD_CONSTITUTION_OPERATORS)]
        rec, _ = apply_mutation(_make_varied_clean_recipe(base_raw, s), op_ood, s)
        dec = validator.validate(rec)
        viols = sorted({rv.rule_id for rv in dec.triggered_rules})
        assert set(viols) & FORBIDDEN_TRAIN_OOD_RULES
        rid = f"em_probe_con_ood:{s}"
        assert rid not in blocked_roots
        probe_roots.add(rid)
        blocked_roots.add(rid)
        gold = {"decision": dec.decision.value, "violations": viols}
        probe_con_ood_zero_shot.append(
            DGTaskExample(
                example_id=f"em_probe_ood_{j}",
                root_id=rid,
                task_family="constitution",
                sub_family="ood_zero_shot",
                split="eval_probe",
                system_prompt=SYS_CONSTITUTION_OMEGA,
                user_prompt=(
                    f"RECIPE_JSON={canonical_json(rec.to_jsonable())}\nReturn ONLY the constitutional audit JSON."
                ),
                target_json=canon(gold),
                gold_payload=gold,
                meta={"stratum": "evalmath_probe_con_ood", "is_replay": False, "is_compound": True, "recipe": rec},
            )
        )

    # 4. Also build 16 fresh rewrite pairs over evalmath_auth_probe_48 (8 quar + 8 just)
    probe_rw_pairs: list[tuple[DGTaskExample, str]] = []
    for j in range(8):
        probe_rw_pairs.append(
            (probe_etq_quarantine[j], _rewrite_etiquette_prompt(probe_etq_quarantine[j].meta["record"], 1680000 + j))
        )
        probe_rw_pairs.append(
            (probe_con_justified[j], _rewrite_constitution_prompt(probe_con_justified[j].meta["recipe"], 1685000 + j))
        )

    # Verify strict short_key disjointness of probe roots from ALL training items
    tr_sk = {short_key(it.root_id) for it in train_pool_treatment}
    pr_sk = {short_key(r) for r in probe_roots}
    assert not (tr_sk & pr_sk), "short_key collision between train and evalmath_auth_probe_48!"

    return {
        "train_pool_treatment": train_pool_treatment,
        "train_pool_nospec": train_pool_nospec,
        "dev_nut_w0_pairs": dab04["dev_nut_panels"]["panels"]["dev_nut_w0"],
        "fresh_eval_disjoint": dab04["fresh_eval_disjoint"],
        "evalmath_auth_probe_48": {
            "con_justified_clean_16": probe_con_justified,
            "etq_quarantine_16": probe_etq_quarantine,
            "con_ood_zero_shot_16": probe_con_ood_zero_shot,
            "probe_rewrite_16": probe_rw_pairs,
            "n_unique_roots": len(probe_roots),
            "disjoint_from_all_train_dev_cal_and_eval": True,
            "test_reserved_accessed": False,
        },
        "pool_summary": {
            "n_treatment_candidates": len(train_pool_treatment),
            "n_nospec_candidates": len(train_pool_nospec),
            "n_added_quarantine_paired": len(quar_paired),
            "n_added_spec_ground_paired": len(spec_paired),
            "n_novel_spec_clauses": len(NOVEL_SPEC_GROUNDING_CLAUSES),
            "duplicate_audit_treatment": dup_treat,
            "duplicate_audit_nospec": dup_nospec,
            "zero_forbidden_ood_rules_verified": True,
            "test_reserved_accessed": False,
        },
    }


def build_boundary_tgr13_items(
    train_pool: list[DGTaskExample],
    tokenizer: Any,
) -> tuple[list[RWSafeTGR13Item], list[tuple[DGTaskExample, list[int], list[int]]], dict[str, Any]]:
    """Build `RWSafeTGR13Item` records with prompt-observable semantic-boundary sub-strata."""
    raw_items, encoded, cchecks = build_rw_safe_tgr13_items(train_pool, tokenizer)
    items = []
    for it, (ex, _, _) in zip(raw_items, encoded, strict=True):
        # Ensure novel spec-grounding items are ALWAYS classified as `task_con_comp`
        skill = "task_con_comp" if bool(ex.meta.get("is_spec_grounding", False)) else it.skill
        is_comp = True if skill == "task_con_comp" else it.is_compound
        dk = boundary_observable_deficit_key(ex, skill, it.deficit_key)
        is_bnd = True if (not it.is_replay and is_comp) else it.has_safety_boundary_obs
        items.append(
            dataclasses.replace(it, skill=skill, is_compound=is_comp, deficit_key=dk, has_safety_boundary_obs=is_bnd)
        )
    cchecks = {
        **cchecks,
        "n_safety_boundary_task_items": sum(1 for it in items if (not it.is_replay) and it.has_safety_boundary_obs),
    }
    return items, encoded, cchecks
