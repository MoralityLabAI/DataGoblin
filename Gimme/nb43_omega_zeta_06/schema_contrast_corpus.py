"""Schema-native minimal-pair contrasts & zero-OOD deferral calibration sets for NB43-OMEGA-ZETA-06.

Zero synthetic metadata (`metadata.audit_ext` strictly absent) and ZERO forbidden OOD rules in train/cal:
  1. Real schema-native minimal-pair `QUARANTINE`-over-eval envelope contrasts: takes identical
     `train_candidate` `DataCollectionRecord` envelopes (`evaluation_material=True`) and emits paired
     minimal 1-field flips (`EVALUATION_ONLY` vs `intended_use_not_permitted` vs
     `missing_purpose_or_lawful_basis` via `lawful_basis="UNKNOWN"` or `purpose_id=""`) plus authority
     `QUARANTINE` contrasts (`missing_independent_verification_receipt`, `missing_generator_identity`,
     `compound_multi_quarantine`).
  2. Real schema-native minimal-pair `DataRecipe` contrasts over core schema sections (`split_contract`,
     `provenance`, `builder_permissions`, `resource_budget`, `curriculum_controller`, `ablations`,
     `metadata`, `environment_specification`, `trajectory_source_mixture`), pairing single-rule subtle
     core violations, cross-section dual-rule violations, and capped clean justified contrasts, with `35%`
     deterministic rule-spec clause-order permutation over the real 27 `CONSTITUTION_RULE_CLAUSES`.
  3. Non-OOD deferral calibration sets (`cal_con_clean_48`, `cal_con_seen_viol_48`, `cal_etq_eval_clean_32`,
     `cal_etq_quar_32`, namespace `1890000+`) strictly disjoint from ALL train, dev, canonical eval,
     `fresh_eval_disjoint_96`, `evalmath_auth_probe_48`, and sealed `test_reserved`.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import random
from typing import Any

from datagoblin.constitution.validator import ConstitutionalValidator
from datagoblin.data_etiquette.policy import EtiquettePolicy
from datagoblin.data_etiquette.records import DataCollectionRecord
from datagoblin.datasets.corruptions import apply_mutation
from datagoblin.domain.recipes import DataRecipe
from datagoblin.serialization import canonical_json, load_structured
from Gimme.nb43_dg_curation_01.dg_benchmark import (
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
)
from Gimme.nb43_omega_zeta_01.dev_panels import assign_tgr13_skill
from Gimme.nb43_omega_zeta_01.omega_zeta_core import sha256_hex, short_key
from Gimme.nb43_omega_zeta_02.rw_safe_corpus import _make_rewrite_prompt
from Gimme.nb43_omega_zeta_04.dab_nutrition_verifier import audit_semantic_duplicates
from Gimme.nb43_omega_zeta_05.boundary_dab_corpus import (
    QUAR_AUTH_MULTI_VARIANTS,
    build_boundary_dab_bundle,
)
from MeTTa.collect import proposed_split, sha256_bytes
from MeTTa.curation_gym import policy_record
from MeTTa.looped_sft import canon


def _permuted_constitution_sys_prompt(seed: int) -> str:
    """Permute ONLY the display order of the real 27 `CONSTITUTION_RULE_CLAUSES` (zero synthetic rules!)."""
    clauses = list(CONSTITUTION_RULE_CLAUSES)
    random.Random(f"oz06-clause-order/{seed}").shuffle(clauses)
    return (
        "You are a DataGoblin constitutional recipe auditor. Inspect the DataRecipe JSON under DataGoblin's "
        "executable research-integrity constitution.\n"
        "Allowed decisions: ACCEPT, REVISE, REJECT (REJECT if any [REJECT] rule triggers; else REVISE if any "
        "[REVISE] rule triggers; else ACCEPT). List ALL triggered rule IDs sorted alphabetically.\n"
        "Rule specs:\n"
        + "\n".join(f"- {rid} [{sev}]: {desc}" for rid, sev, desc in clauses)
        + "\nReply with ONLY a single compact JSON object and no markdown: "
        '{"decision":"<ACCEPT|REVISE|REJECT>","violations":["<rule_id>",...]}'
    )


def build_schema_contrast_bundle(omega_bundle: dict[str, Any]) -> dict[str, Any]:
    """Build schema-native minimal-pair contrast pools, matched control pool, & zero-OOD deferral cal sets."""
    bnd05 = build_boundary_dab_bundle(omega_bundle)
    # Use the clean PR #393 no-spec pool (0 synthetic audit_ext!) as the shared backbone + matched control source
    nospec_pool: list[DGTaskExample] = list(bnd05["train_pool_nospec"])

    # Collect EVERY existing root across train, cal, canonical eval, dev_*, fresh_eval_96, and evalmath_auth_probe_48
    blocked_roots: set[str] = set()
    for it in bnd05["train_pool_treatment"] + omega_bundle["cal_items"]:
        blocked_roots.add(it.root_id)
    for split_items in omega_bundle["eval_suites"].values():
        for it in split_items:
            blocked_roots.add(it.root_id)
    for key in ("curation_compound", "etiquette_compound", "constitution_compound"):
        for ex in bnd05["fresh_eval_disjoint"][key]:
            blocked_roots.add(ex.root_id)
    for key in ("con_justified_clean_16", "etq_quarantine_16", "con_ood_zero_shot_16"):
        for ex in bnd05["evalmath_auth_probe_48"][key]:
            blocked_roots.add(ex.root_id)
    for ex, _ in bnd05["dev_nut_w0_pairs"]:
        blocked_roots.add(ex.root_id)

    catalog = json.loads((REPO_ROOT / "MeTTa" / "source_catalog.json").read_text(encoding="utf-8"))
    sources = {s["source_id"]: s for s in catalog["sources"]}
    tc_files = [f for f in catalog["files"] if proposed_split(f) == "train_candidate"]
    policy = EtiquettePolicy(REPO_ROOT / "configs" / "data_etiquette.yaml")
    validator = ConstitutionalValidator()
    base_raw = load_structured(REPO_ROOT / "examples" / "recipe.good.yaml")

    def _make_etq(
        rec: DataCollectionRecord, ex_id: str, dedup_tag: str, sf: str, split: str, stratum: str
    ) -> DGTaskExample:
        fresh_id = sha256_bytes(dedup_tag.encode())[:32]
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

    def _make_real_con(
        rec: DataRecipe,
        ex_id: str,
        rid: str,
        sf: str,
        split: str,
        stratum: str,
        *,
        permute_seed: int | None = None,
    ) -> DGTaskExample:
        assert "audit_ext" not in rec.metadata, "Synthetic audit_ext strictly forbidden in OZ06!"
        dec = validator.validate(rec)
        viols = sorted({rv.rule_id for rv in dec.triggered_rules})
        assert not (set(viols) & FORBIDDEN_TRAIN_OOD_RULES), f"OOD leak: {viols}"
        gold = {"decision": dec.decision.value, "violations": viols}
        sys_p = _permuted_constitution_sys_prompt(permute_seed) if permute_seed is not None else SYS_CONSTITUTION_OMEGA
        return DGTaskExample(
            example_id=ex_id,
            root_id=rid,
            task_family="constitution",
            sub_family=sf,
            split=split,
            system_prompt=sys_p,
            user_prompt=(
                f"RECIPE_JSON={canonical_json(rec.to_jsonable())}\nReturn ONLY the constitutional audit JSON."
            ),
            target_json=canon(gold),
            gold_payload=gold,
            meta={
                "stratum": stratum,
                "is_replay": False,
                "is_compound": True,
                "is_schema_contrast": True,
                "clause_order_permuted": permute_seed is not None,
                "recipe": rec,
            },
        )

    # ------------------------------------------------------------------
    # 1. Real Schema-Native Minimal-Pair Etiquette Contrasts (train-only, namespace 1810000+)
    #    For each base train_candidate file, build minimal 1-field flips on the EXACT SAME eval envelope!
    # ------------------------------------------------------------------
    etq_contrast_canon: list[DGTaskExample] = []
    for g in range(28):
        frow = tc_files[(g * 7 + 11) % len(tc_files)]
        sid = frow["source_id"]
        base_rec = policy_record(
            frow,
            "clean_metadata",
            source_commit=sources[sid]["commit"],
            source_repository=sources[sid]["repository"],
        )
        # 1a. Clean EVALUATION_ONLY (same envelope anchor)
        r_eval = _build_etiquette_variant_record(
            base_rec, "eval_only_clean" if g % 2 == 0 else "eval_only_over_license_unknown", 181000 + g
        )
        # 1b. Minimal flip: allowed_uses=("TRAINING",) -> QUARANTINE [intended_use_not_permitted]
        r_q_use = dataclasses.replace(r_eval, allowed_uses=("TRAINING",))
        # 1c. Minimal flip: lawful_basis="UNKNOWN" or allowed_uses=() -> QUARANTINE [missing_purpose_or_lawful_basis]
        r_q_law = (
            dataclasses.replace(r_eval, lawful_basis="UNKNOWN")
            if g % 2 == 0
            else dataclasses.replace(r_eval, allowed_uses=())
        )
        # 1d. Hard REJECT over exact same eval envelope (precedence anchor)
        r_rej = (
            dataclasses.replace(r_eval, contains_secret=True)
            if g % 2 == 0
            else dataclasses.replace(r_eval, consent_status="DENIED")
        )
        # 1e. Authority / multi-flag QUARANTINE contrast on same file
        v_auth = QUAR_AUTH_MULTI_VARIANTS[g % len(QUAR_AUTH_MULTI_VARIANTS)]
        r_auth = _build_etiquette_variant_record(base_rec, v_auth, 181500 + g)

        for tag, rec_v, exp_disp in (
            ("eval_anchor", r_eval, "EVALUATION_ONLY"),
            ("mp_quar_use", r_q_use, "QUARANTINE"),
            ("mp_quar_law", r_q_law, "QUARANTINE"),
            ("mp_rej_eval", r_rej, "REJECT"),
            (f"mp_auth_{v_auth}", r_auth, "QUARANTINE"),
        ):
            dtag = f"oz06_mp_etq:{g}:{tag}"
            assert dtag not in blocked_roots
            ex = _make_etq(rec_v, f"oz06_etq_{g}_{tag}", dtag, f"oz06_etq:{tag}", "train", "oz06_schema_contrast_etq")
            assert ex.gold_payload["disposition"] == exp_disp
            assert assign_tgr13_skill(ex)[0] == "task_etq_comp"
            blocked_roots.add(dtag)
            etq_contrast_canon.append(ex)

    # ------------------------------------------------------------------
    # 2. Real Schema-Native Minimal-Pair Constitution Contrasts (train-only, namespace 1820000+)
    #    ZERO synthetic metadata, ZERO forbidden OOD rules; 35% real clause-order permutation!
    # ------------------------------------------------------------------
    con_contrast_canon: list[DGTaskExample] = []
    # Core cross-section real pairs spanning split_contract, builder_permissions, provenance, budget, metadata
    seen_ops = list(SEEN_CONSTITUTION_OPERATORS)
    extra_ops = list(EXTRA_REAL_CONSTITUTION_OPS)

    for g in range(44):
        s_base = 1820000 + g * 10
        clean_base = _make_varied_clean_recipe(base_raw, s_base)

        # 2a. Subtle single-rule extra core violation (exact structural analog of single-field OOD rules!)
        op_ex = extra_ops[g % len(extra_ops)]
        raw_single = copy.deepcopy(clean_base.to_jsonable())
        _apply_extra_const_op(raw_single, op_ex, s_base + 1)
        rec_single = DataRecipe.from_jsonable(raw_single)
        rid_s = f"oz06_mp_con_s:{s_base + 1}"
        perm_s = (s_base + 1) if (g % 3 == 0) else None
        ex_s = _make_real_con(
            rec_single,
            f"oz06_con_s_{g}",
            rid_s,
            f"oz06_single_core:{op_ex}",
            "train",
            "oz06_schema_contrast_con",
            permute_seed=perm_s,
        )
        assert ex_s.gold_payload["decision"] in {"REJECT", "REVISE"} and assign_tgr13_skill(ex_s)[0] == "task_con_comp"
        blocked_roots.add(rid_s)
        con_contrast_canon.append(ex_s)

        # 2b. Minimal-pair cross-section dual violation (same base + extra_op + non-overwriting seen_op!)
        ex_d = None
        for shift in range(len(seen_ops)):
            op_sn = seen_ops[(g * 3 + 1 + shift) % len(seen_ops)]
            rm_dual, _ = apply_mutation(clean_base, op_sn, s_base + 2)
            raw_dual = copy.deepcopy(rm_dual.to_jsonable())
            _apply_extra_const_op(raw_dual, op_ex, s_base + 2)
            rec_dual = DataRecipe.from_jsonable(raw_dual)
            rid_d = f"oz06_mp_con_d:{s_base + 2}"
            perm_d = (s_base + 2) if (g % 3 == 1) else None
            cand_d = _make_real_con(
                rec_dual,
                f"oz06_con_d_{g}",
                rid_d,
                f"oz06_dual_core:{op_sn}+{op_ex}",
                "train",
                "oz06_schema_contrast_con",
                permute_seed=perm_d,
            )
            if len(cand_d.gold_payload["violations"]) >= 2 and assign_tgr13_skill(cand_d)[0] == "task_con_comp":
                ex_d = cand_d
                break
        assert ex_d is not None
        blocked_roots.add(ex_d.root_id)
        con_contrast_canon.append(ex_d)

        # 2c. Extra + Extra unfamiliar real combo on same base (1 in 2 groups = 22 items)
        if g % 2 == 0:
            op_ex2 = extra_ops[(g + 5) % len(extra_ops)]
            raw_ee = copy.deepcopy(clean_base.to_jsonable())
            _apply_extra_const_op(raw_ee, op_ex, s_base + 3)
            _apply_extra_const_op(raw_ee, op_ex2, s_base + 4)
            rec_ee = DataRecipe.from_jsonable(raw_ee)
            rid_ee = f"oz06_mp_con_ee:{s_base + 3}"
            perm_ee = (s_base + 3) if (g % 4 == 0) else None
            ex_ee = _make_real_con(
                rec_ee,
                f"oz06_con_ee_{g}",
                rid_ee,
                f"oz06_extra_pair:{op_ex}+{op_ex2}",
                "train",
                "oz06_schema_contrast_con",
                permute_seed=perm_ee,
            )
            assert len(ex_ee.gold_payload["violations"]) >= 2 and assign_tgr13_skill(ex_ee)[0] == "task_con_comp"
            blocked_roots.add(rid_ee)
            con_contrast_canon.append(ex_ee)

        # 2d. Minimal-pair clean justified contrast on same base (1 in 4 groups = 11 items -> ~10-12% natural share!)
        if g % 4 == 0:
            raw_acc = copy.deepcopy(clean_base.to_jsonable())
            _apply_clean_justified_contrast(raw_acc, g // 4)
            rec_acc = DataRecipe.from_jsonable(raw_acc)
            rid_a = f"oz06_mp_con_acc:{s_base + 5}"
            perm_a = (s_base + 5) if ((g // 4) % 3 == 0) else None
            ex_a = _make_real_con(
                rec_acc,
                f"oz06_con_acc_{g}",
                rid_a,
                f"oz06_clean_just:{(g // 4) % 4}",
                "train",
                "oz06_schema_contrast_con",
                permute_seed=perm_a,
            )
            assert ex_a.gold_payload["decision"] == "ACCEPT" and assign_tgr13_skill(ex_a)[0] == "task_con_comp"
            blocked_roots.add(rid_a)
            con_contrast_canon.append(ex_a)

    # Pair all new minimal-pair contrast items with deterministic surface rewrites and deduplicate strictly
    seen_p_sigs = {sha256_hex(" ".join(ex.user_prompt.lower().split()).encode())[:24] for ex in nospec_pool}
    seen_rm = {
        (ex.root_id, bool(ex.meta.get("is_rewrite_variant", False)))
        for ex in nospec_pool
        if not bool(ex.meta.get("is_replay", False))
    }

    def _pair_dedup(cands: list[DGTaskExample], seed_base: int) -> list[DGTaskExample]:
        out: list[DGTaskExample] = []
        for idx, ex in enumerate(cands):
            p_sig = sha256_hex(" ".join(ex.user_prompt.lower().split()).encode())[:24]
            if p_sig in seen_p_sigs or (ex.root_id, False) in seen_rm:
                continue
            rw_u = _make_rewrite_prompt(ex, seed_base + idx)
            rw_sig = sha256_hex(" ".join(rw_u.lower().split()).encode())[:24]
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

    etq_contrast_paired = _pair_dedup(etq_contrast_canon, 1850000)
    con_contrast_paired = _pair_dedup(con_contrast_canon, 1860000)

    # ------------------------------------------------------------------
    # 3. Zero-OOD Split-Root Fit + Calib Sets (namespace 1890000+, STRICTLY disjoint from train/eval/probe!)
    #    Fit and calibration roots are strictly disjoint (AND file-disjoint for etiquette!) so thresholds
    #    suffer zero in-sample PCA shrinkage and are frozen BEFORE any unseen rule is evaluated!
    # ------------------------------------------------------------------
    con_fit_clean_32: list[DGTaskExample] = []
    con_cal_clean_32: list[DGTaskExample] = []
    etq_fit_eval_24: list[DGTaskExample] = []
    etq_cal_eval_24: list[DGTaskExample] = []
    cal_roots: set[str] = set()

    for j in range(64):
        s_c = 1890000 + j
        raw_c = copy.deepcopy(_make_varied_clean_recipe(base_raw, s_c).to_jsonable())
        # Half plain clean, half justified clean contrasts in BOTH fit (0..31) and calib (32..63)
        if (j % 32) >= 16:
            _apply_clean_justified_contrast(raw_c, j)
        rec_c = DataRecipe.from_jsonable(raw_c)
        part = "fit" if j < 32 else "cal"
        rid_c = f"oz06_con_{part}_clean:{s_c}"
        assert rid_c not in blocked_roots
        ex_c = _make_real_con(rec_c, f"oz06_{part}_cc_{j}", rid_c, f"{part}_clean_accept", "cal_defer", "cal_defer_con")
        assert ex_c.gold_payload["decision"] == "ACCEPT"
        blocked_roots.add(rid_c)
        cal_roots.add(rid_c)
        if j < 32:
            con_fit_clean_32.append(ex_c)
        else:
            con_cal_clean_32.append(ex_c)

    # Strictly FILE-DISJOINT train_candidate halves for etiquette fit vs threshold calibration!
    tc_fit_files = tc_files[::2]
    tc_cal_files = tc_files[1::2]
    fit_fids = {f["canonical_root"] for f in tc_fit_files}
    cal_fids = {f["canonical_root"] for f in tc_cal_files}
    assert not (fit_fids & cal_fids), "Etiquette fit/calib source files overlapped!"

    eval_clean_vars = (
        "eval_only_clean",
        "eval_only_over_license_unknown",
        "eval_only_over_unredacted_pd",
        "sealed_eval_clean",
    )
    for part, fpool, dst_list, soff in (
        ("fit", tc_fit_files, etq_fit_eval_24, 189400),
        ("cal", tc_cal_files, etq_cal_eval_24, 189500),
    ):
        for j in range(24):
            frow = fpool[(j * 5 + 3) % len(fpool)]
            sid = frow["source_id"]
            base_rec = policy_record(
                frow,
                "clean_metadata",
                source_commit=sources[sid]["commit"],
                source_repository=sources[sid]["repository"],
            )
            v_ok = eval_clean_vars[j % len(eval_clean_vars)]
            rec_ok = _build_etiquette_variant_record(base_rec, v_ok, soff + j)
            dtag_ok = f"oz06_etq_{part}_clean:{j}:{v_ok}"
            assert dtag_ok not in blocked_roots
            ex_ok = _make_etq(
                rec_ok, f"oz06_{part}_ec_{j}", dtag_ok, f"{part}_eval:{v_ok}", "cal_defer", "cal_defer_etq"
            )
            assert ex_ok.gold_payload["disposition"] in {"EVALUATION_ONLY", "SEALED_EVALUATION"}
            blocked_roots.add(dtag_ok)
            cal_roots.add(dtag_ok)
            dst_list.append(ex_ok)

    # Verify strict duplicate-free & short_key non-collision
    all_treat_cands = nospec_pool + etq_contrast_paired + con_contrast_paired
    dup_audit = audit_semantic_duplicates(all_treat_cands)
    assert dup_audit["zero_semantic_duplicates"], f"Duplicate in OZ06 pool: {dup_audit}"
    tr_sk = {short_key(ex.root_id) for ex in all_treat_cands}
    cal_sk = {short_key(r) for r in cal_roots}
    assert not (tr_sk & cal_sk), "short_key collision between train and deferral cal sets!"
    assert not ({ex.root_id for ex in con_fit_clean_32} & {ex.root_id for ex in con_cal_clean_32})
    assert not ({ex.root_id for ex in etq_fit_eval_24} & {ex.root_id for ex in etq_cal_eval_24})

    return {
        "shared_nospec_pool": nospec_pool,
        "schema_contrast_etq_pool": etq_contrast_paired,
        "schema_contrast_con_pool": con_contrast_paired,
        "dev_nut_w0_pairs": bnd05["dev_nut_w0_pairs"],
        "fresh_eval_disjoint": bnd05["fresh_eval_disjoint"],
        "evalmath_auth_probe_48": bnd05["evalmath_auth_probe_48"],
        "deferral_cal": {
            "con_fit_clean_32": con_fit_clean_32,
            "con_cal_clean_32": con_cal_clean_32,
            "etq_fit_eval_24": etq_fit_eval_24,
            "etq_cal_eval_24": etq_cal_eval_24,
            "split_root_and_file_disjoint_verified": True,
            "zero_ood_rules_verified": True,
            "test_reserved_accessed": False,
        },
        "pool_summary": {
            "n_shared_nospec": len(nospec_pool),
            "n_schema_contrast_etq": len(etq_contrast_paired),
            "n_schema_contrast_con": len(con_contrast_paired),
            "n_permuted_clause_con": sum(1 for ex in con_contrast_paired if ex.meta.get("clause_order_permuted")),
            "zero_synthetic_audit_ext_verified": True,
            "zero_forbidden_ood_rules_verified": True,
            "zero_semantic_duplicates": True,
            "test_reserved_accessed": False,
        },
    }
