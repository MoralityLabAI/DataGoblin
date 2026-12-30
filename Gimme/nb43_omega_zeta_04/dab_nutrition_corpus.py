"""Expanded 1.2M-ready polarity-balanced DAB train pool, dev_nut_w0..w3, & fresh_eval_disjoint_96 (zero torch).

Strictly enforces custody across ALL partitions:
  1. Preserves all 620 PR #383 replay items untouched (`680,534` tokens >= `480,000` 4w replay need -> 1.00x).
  2. Expands the train-only task pool strictly inside `train_candidate` splits with fresh root-disjoint
     curation (`50/50` stop vs edit polarity), etiquette (balanced `QUARANTINE`/`EVALUATION_ONLY`/
     `SEALED_EVALUATION`/`REJECT`), and constitution (balanced `ACCEPT`/`REVISE`/`REJECT`, `0` OOD rules),
     pairing every canonical task item with 1 deterministic meaning-preserving surface rewrite twin and
     deduplicating strictly to ZERO exact prompt/target or `(root, mode)` duplicates.
  3. Builds 4 fresh root-disjoint paired dev panels (`dev_nut_w0..dev_nut_w3`, `96` unique dev roots in
     namespace `1410000..1499999`) for pre-wave prediction banking and adaptive feedback.
  4. Builds a fresh root-disjoint generalization eval suite (`fresh_eval_disjoint_96`, `96` fresh roots in
     namespace `1510000..1599999`) strictly disjoint from ALL train, cal, canonical eval, PR #387/#388/#389
     dev panels, `dev_nut_w0..w3`, and sealed `test_reserved` (`test_reserved_accessed: false`).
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
    FAMILIAR_CURATION_FAMILIES,
    OOD_CONSTITUTION_OPERATORS,
    REPO_ROOT,
    SEEN_CONSTITUTION_OPERATORS,
    SYS_ETIQUETTE,
    DGTaskExample,
    _format_etiquette_user_msg,
    _make_varied_clean_recipe,
)
from Gimme.nb43_omega_01.omega_corpus import (
    ETIQUETTE_COMPOUND_VARIANTS,
    EXTRA_REAL_CONSTITUTION_OPS,
    FORBIDDEN_TRAIN_OOD_RULES,
    SYS_CONSTITUTION_OMEGA,
    _apply_clean_justified_contrast,
    _apply_extra_const_op,
    _build_etiquette_variant_record,
    _make_curation_ex,
    _rewrite_constitution_prompt,
    _rewrite_curation_prompt,
    _rewrite_etiquette_prompt,
    assign_observable_class,
)
from Gimme.nb43_omega_zeta_01.dev_panels import assign_tgr13_skill, build_online_dev_panels
from Gimme.nb43_omega_zeta_01.omega_zeta_core import sha256_hex, short_key
from Gimme.nb43_omega_zeta_02.rw_safe_controller import RWSafeTGR13Item
from Gimme.nb43_omega_zeta_02.rw_safe_corpus import (
    _make_rewrite_prompt,
    build_paired_rw_safe_dev_panels,
    build_rw_safe_tgr13_items,
)
from Gimme.nb43_omega_zeta_03.cur_balanced_corpus import build_paired_cur_balanced_dev_panels
from Gimme.nb43_omega_zeta_04.dab_nutrition_verifier import (
    audit_polarity_balance,
    audit_semantic_duplicates,
)
from MeTTa.collect import proposed_split, sha256_bytes
from MeTTa.curation_gym import VARIANTS as ETIQUETTE_VARIANTS
from MeTTa.curation_gym import policy_record
from MeTTa.looped_sft import canon, split_for
from MeTTa.looped_sft import root_id as metta_root_id
from MeTTa.sft_oracle import exact_optimum, first_state, make_task, replay


def _collect_all_prior_non_train_roots(omega_bundle: dict[str, Any]) -> set[str]:
    """Gather EVERY non-train root across cal, eval, and PR #387/#388/#389 dev panels."""
    blocked: set[str] = set()
    for it in omega_bundle["cal_items"]:
        blocked.add(it.root_id)
    for split_items in omega_bundle["eval_suites"].values():
        for it in split_items:
            blocked.add(it.root_id)
    for d_items in build_online_dev_panels(omega_bundle)["panels"].values():
        for it in d_items:
            blocked.add(it.root_id)
    for d_pairs in build_paired_rw_safe_dev_panels(omega_bundle)["panels"].values():
        for it, _ in d_pairs:
            blocked.add(it.root_id)
    for d_pairs in build_paired_cur_balanced_dev_panels(omega_bundle)["panels"].values():
        for it, _ in d_pairs:
            blocked.add(it.root_id)
    return blocked


def _generate_curation_compound_pair(
    fam: str,
    probe_s: int,
    mode: str,
    tag_prefix: str,
    split: str,
    stratum: str,
) -> DGTaskExample | None:
    """Generate a single verified compound curation example (`add`, `stop`, or `remove`)."""
    task = make_task(fam, probe_s)
    init_sel = first_state(task, probe_s)
    oracle = exact_optimum(task)
    opt_sel = list(oracle["selected"])
    trace = replay(task, init_sel, opt_sel)
    rid = metta_root_id(fam, probe_s)

    if mode == "stop":
        if trace[-1]["action"]["op"] != "stop":
            return None
        sel_st = trace[-1]["selected"]
        stage_hint = "fixed_stop"
    elif mode == "add":
        add_steps = [st for st in trace if st["action"]["op"] == "add"]
        if add_steps:
            sel_st = add_steps[0]["selected"]
        elif opt_sel:
            sel_st = opt_sel[:-1]
        else:
            return None
        stage_hint = "add_after_prune"
    else:
        rem_steps = [st for st in trace[1:] if st["action"]["op"] == "remove"]
        if not rem_steps:
            return None
        sel_st = rem_steps[0]["selected"]
        stage_hint = "mid_prune"

    ex = _make_curation_ex(
        rid=rid,
        tag=f"{tag_prefix}_{mode}",
        fam=fam,
        seed=probe_s,
        split=split,
        sub_family=f"{tag_prefix}_{mode}:{fam}",
        task=task,
        selected=sel_st,
        oracle=oracle,
        is_compound=True,
        stratum=stratum,
    )
    ex.meta["obs_stage_hint"] = stage_hint
    ex.meta["is_replay"] = False
    if mode == "stop" and ex.gold_payload["op"] != "stop":
        return None
    if mode == "add" and ex.gold_payload["op"] != "add":
        return None
    if mode == "remove" and ex.gold_payload["op"] != "remove":
        return None
    return ex


def build_dab_1p2m_nutrition_bundle(
    omega_bundle: dict[str, Any],
    *,
    scale_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Construct expanded deduplicated polarity-balanced train pool + dev_nut_w0..w3 + fresh_eval_disjoint_96."""
    counts = {
        "add_cur_prim": 80,
        "add_cur_comp_stop": 150,
        "add_cur_comp_add": 115,
        "add_cur_comp_remove": 25,
        "add_etq_prim": 80,
        "add_etq_comp_quar": 65,
        "add_etq_comp_eval": 60,
        "add_etq_comp_sealed": 20,
        "add_etq_comp_reject": 75,
        "add_con_prim": 60,
        "add_con_comp_accept": 60,
        "add_con_comp_revise": 80,
        "add_con_comp_reject": 70,
        **(scale_counts or {}),
    }

    catalog = json.loads((REPO_ROOT / "MeTTa" / "source_catalog.json").read_text(encoding="utf-8"))
    sources = {s["source_id"]: s for s in catalog["sources"]}
    tc_files = [f for f in catalog["files"] if proposed_split(f) == "train_candidate"]
    policy = EtiquettePolicy(REPO_ROOT / "configs" / "data_etiquette.yaml")
    validator = ConstitutionalValidator()
    base_raw = load_structured(REPO_ROOT / "examples" / "recipe.good.yaml")

    blocked_non_train = _collect_all_prior_non_train_roots(omega_bundle)
    replay_items = list(omega_bundle["replay_items"])
    orig_task_items = list(omega_bundle["task_items"])

    used_all_roots: set[str] = set(blocked_non_train)
    for it in replay_items + orig_task_items:
        used_all_roots.add(it.root_id)

    # Categorize etiquette compound variants by exact gold disposition behavior
    quar_variants = [v for v in ETIQUETTE_COMPOUND_VARIANTS if "quarantine" in v]
    eval_variants = [v for v in ETIQUETTE_COMPOUND_VARIANTS if ("eval_only" in v and "quarantine" not in v)]
    sealed_variants = [v for v in ETIQUETTE_COMPOUND_VARIANTS if "sealed" in v]
    rej_variants = [v for v in ETIQUETTE_COMPOUND_VARIANTS if "reject" in v]

    def _make_etq_ex(
        rec: DataCollectionRecord, ex_id: str, dedup_tag: str, sub_fam: str, is_comp: bool, split: str, stratum: str
    ) -> DGTaskExample:
        fresh_id = sha256_bytes(dedup_tag.encode("utf-8"))[:32]
        rec_f = dataclasses.replace(rec, item_id=fresh_id, dedup_group=dedup_tag)
        dec = policy.decide(rec_f)
        gold = {"disposition": dec.disposition.value, "violations": sorted(dec.violations)}
        return DGTaskExample(
            example_id=ex_id,
            root_id=rec_f.dedup_group,
            task_family="etiquette",
            sub_family=sub_fam,
            split=split,
            system_prompt=SYS_ETIQUETTE,
            user_prompt=_format_etiquette_user_msg(rec_f),
            target_json=canon(gold),
            gold_payload=gold,
            meta={"stratum": stratum, "is_replay": False, "is_compound": is_comp, "record": rec_f},
        )

    def _make_con_ex(
        rec: DataRecipe,
        ex_id: str,
        root_str: str,
        sub_fam: str,
        is_comp: bool,
        split: str,
        stratum: str,
        *,
        allow_ood: bool = False,
    ) -> DGTaskExample:
        res = validator.validate(rec)
        viols = sorted({rv.rule_id for rv in res.triggered_rules})
        if not allow_ood:
            assert not (set(viols) & FORBIDDEN_TRAIN_OOD_RULES), f"OOD rule leaked into {ex_id}: {viols}"
        gold = {"decision": res.decision.value, "violations": viols}
        u_msg = f"RECIPE_JSON={canonical_json(rec.to_jsonable())}\nReturn ONLY the constitutional audit JSON."
        return DGTaskExample(
            example_id=ex_id,
            root_id=root_str,
            task_family="constitution",
            sub_family=sub_fam,
            split=split,
            system_prompt=SYS_CONSTITUTION_OMEGA,
            user_prompt=u_msg,
            target_json=canon(gold),
            gold_payload=gold,
            meta={"stratum": stratum, "is_replay": False, "is_compound": is_comp, "recipe": rec},
        )

    # ------------------------------------------------------------------
    # 1. Expand train-only task items with polarity-balanced fresh roots
    # ------------------------------------------------------------------
    extra_train_canon: list[DGTaskExample] = []

    # 1a. Curation primitive (fresh train_candidate roots, namespace 1200000+)
    cur_seed = 1200000
    added = 0
    while added < counts["add_cur_prim"]:
        fam = FAMILIAR_CURATION_FAMILIES[added % len(FAMILIAR_CURATION_FAMILIES)]
        cur_seed += 1
        if split_for(fam, cur_seed) != "train_candidate":
            continue
        rid = metta_root_id(fam, cur_seed)
        if rid in used_all_roots:
            continue
        used_all_roots.add(rid)
        task = make_task(fam, cur_seed)
        init_sel = first_state(task, cur_seed)
        oracle = exact_optimum(task)
        trace = replay(task, init_sel, list(oracle["selected"]))
        ex = _make_curation_ex(
            rid=rid,
            tag=f"dab_cur_prim_{added}",
            fam=fam,
            seed=cur_seed,
            split="train",
            sub_family=f"dab_cur_prim:{fam}",
            task=task,
            selected=trace[0]["selected"],
            oracle=oracle,
            is_compound=False,
            stratum="dab_train_curation",
        )
        ex.meta["obs_stage_hint"] = "init"
        ex.meta["is_replay"] = False
        if assign_tgr13_skill(ex)[0] == "task_cur_prim":
            extra_train_canon.append(ex)
            added += 1

    # 1b. Curation compound (balanced stop / add / remove across all 5 familiar families!)
    for mode, target_n, start_seed in (
        ("stop", counts["add_cur_comp_stop"], 1210000),
        ("add", counts["add_cur_comp_add"], 1240000),
        ("remove", counts["add_cur_comp_remove"], 1270000),
    ):
        probe_s = start_seed
        got = 0
        while got < target_n:
            fam = FAMILIAR_CURATION_FAMILIES[got % len(FAMILIAR_CURATION_FAMILIES)]
            probe_s += 1
            if split_for(fam, probe_s) != "train_candidate":
                continue
            rid = metta_root_id(fam, probe_s)
            if rid in used_all_roots:
                continue
            cand = _generate_curation_compound_pair(
                fam, probe_s, mode, f"dab_cur_comp_{got}", "train", "dab_train_curation"
            )
            if cand is None or assign_tgr13_skill(cand)[0] != "task_cur_comp":
                continue
            used_all_roots.add(rid)
            extra_train_canon.append(cand)
            got += 1

    # 1c. Etiquette primitive (verified observable task_etq_prim)
    etq_idx = 0
    got_ep = 0
    while got_ep < counts["add_etq_prim"]:
        frow = tc_files[(etq_idx * 7 + 1) % len(tc_files)]
        sid = frow["source_id"]
        vname = ETIQUETTE_VARIANTS[(etq_idx * 3 + 1) % len(ETIQUETTE_VARIANTS)]
        etq_idx += 1
        rec = policy_record(
            frow, vname, source_commit=sources[sid]["commit"], source_repository=sources[sid]["repository"]
        )
        dedup_tag = f"dab_tr_etq_prim:{got_ep}:{vname}:{etq_idx}"
        if dedup_tag in used_all_roots:
            continue
        ex = _make_etq_ex(
            rec, f"dab_etq_prim_{got_ep}", dedup_tag, f"dab_etq_prim:{vname}", False, "train", "dab_train_etiquette"
        )
        if assign_tgr13_skill(ex)[0] != "task_etq_prim":
            continue
        used_all_roots.add(dedup_tag)
        extra_train_canon.append(ex)
        got_ep += 1

    # 1d. Etiquette compound (balanced QUARANTINE / EVALUATION_ONLY / SEALED_EVALUATION / REJECT!)
    etq_buckets = [
        ("quar", counts["add_etq_comp_quar"], quar_variants, "QUARANTINE", 20000),
        ("eval", counts["add_etq_comp_eval"], eval_variants, "EVALUATION_ONLY", 30000),
        ("sealed", counts["add_etq_comp_sealed"], sealed_variants, "SEALED_EVALUATION", 40000),
        ("reject", counts["add_etq_comp_reject"], rej_variants, "REJECT", 50000),
    ]
    for btag, target_n, vlist, expected_disp, seed_off in etq_buckets:
        got = 0
        probe = 0
        while got < target_n:
            frow = tc_files[(probe * 11 + seed_off) % len(tc_files)]
            sid = frow["source_id"]
            vname = vlist[probe % len(vlist)]
            probe += 1
            base_rec = policy_record(
                frow,
                "clean_metadata",
                source_commit=sources[sid]["commit"],
                source_repository=sources[sid]["repository"],
            )
            rec = _build_etiquette_variant_record(base_rec, vname, seed_off + probe)
            dedup_tag = f"dab_tr_etq_comp:{btag}:{got}:{vname}:{probe}"
            if dedup_tag in used_all_roots:
                continue
            ex = _make_etq_ex(
                rec,
                f"dab_etq_comp_{btag}_{got}",
                dedup_tag,
                f"dab_etq_comp:{vname}",
                True,
                "train",
                "dab_train_etiquette",
            )
            if ex.gold_payload["disposition"] != expected_disp or assign_tgr13_skill(ex)[0] != "task_etq_comp":
                continue
            used_all_roots.add(dedup_tag)
            extra_train_canon.append(ex)
            got += 1

    # 1e. Constitution primitive (namespace 1300000+)
    for j in range(counts["add_con_prim"]):
        s = 1300000 + j
        clean = _make_varied_clean_recipe(base_raw, s)
        if j % 4 == 3:
            rec = clean
            sf = "dab_con_prim:clean"
        else:
            op = SEEN_CONSTITUTION_OPERATORS[j % len(SEEN_CONSTITUTION_OPERATORS)]
            rec, _ = apply_mutation(clean, op, s)
            sf = f"dab_con_prim:{op}"
        rid = f"dab_tr_con:{s}"
        used_all_roots.add(rid)
        ex = _make_con_ex(rec, f"dab_con_prim_{j}", rid, sf, False, "train", "dab_train_constitution")
        if assign_tgr13_skill(ex)[0] == "task_con_prim":
            extra_train_canon.append(ex)

    # 1f. Constitution compound (explicitly balanced ACCEPT / REVISE / REJECT; 0 OOD rules!)
    revise_seen_ops = []
    reject_seen_ops = []
    for op in SEEN_CONSTITUTION_OPERATORS:
        rm, _ = apply_mutation(_make_varied_clean_recipe(base_raw, 1309999), op, 1309999)
        dec_v = validator.validate(rm).decision.value
        if dec_v == "REVISE":
            revise_seen_ops.append(op)
        elif dec_v == "REJECT":
            reject_seen_ops.append(op)

    revise_extra_ops = []
    reject_extra_ops = []
    for op in EXTRA_REAL_CONSTITUTION_OPS:
        raw0 = copy.deepcopy(_make_varied_clean_recipe(base_raw, 1309998).to_jsonable())
        _apply_extra_const_op(raw0, op, 1309998)
        dec_v = validator.validate(DataRecipe.from_jsonable(raw0)).decision.value
        if dec_v == "REVISE":
            revise_extra_ops.append(op)
        elif dec_v == "REJECT":
            reject_extra_ops.append(op)

    # Balanced ACCEPT justified contrasts
    for j in range(counts["add_con_comp_accept"]):
        s = 1320000 + j
        raw = copy.deepcopy(_make_varied_clean_recipe(base_raw, s).to_jsonable())
        _apply_clean_justified_contrast(raw, j)
        # Apply a second non-conflicting justified contrast on odd items for rich compound ACCEPT structure
        if j % 2 == 1:
            _apply_clean_justified_contrast(raw, j + 1)
        rec = DataRecipe.from_jsonable(raw)
        rid = f"dab_tr_con_acc:{s}"
        ex = _make_con_ex(
            rec, f"dab_con_comp_acc_{j}", rid, f"dab_con_comp_contrast:{j % 4}", True, "train", "dab_train_constitution"
        )
        if ex.gold_payload["decision"] == "ACCEPT" and assign_tgr13_skill(ex)[0] == "task_con_comp":
            used_all_roots.add(rid)
            extra_train_canon.append(ex)

    # Balanced REVISE multi-flag combos (2+ REVISE rules across seen + extra)
    for j in range(counts["add_con_comp_revise"]):
        s = 1340000 + j
        op1 = revise_seen_ops[j % len(revise_seen_ops)]
        op2 = revise_extra_ops[(j * 3 + 1) % len(revise_extra_ops)]
        rec_m, _ = apply_mutation(_make_varied_clean_recipe(base_raw, s), op1, s)
        raw = copy.deepcopy(rec_m.to_jsonable())
        _apply_extra_const_op(raw, op2, s)
        if j % 3 == 0:
            op3 = revise_extra_ops[(j * 5 + 2) % len(revise_extra_ops)]
            _apply_extra_const_op(raw, op3, s + 7)
        rec = DataRecipe.from_jsonable(raw)
        rid = f"dab_tr_con_rev:{s}"
        ex = _make_con_ex(
            rec, f"dab_con_comp_rev_{j}", rid, f"dab_con_comp_rev:{op1}+{op2}", True, "train", "dab_train_constitution"
        )
        if ex.gold_payload["decision"] == "REVISE" and assign_tgr13_skill(ex)[0] == "task_con_comp":
            used_all_roots.add(rid)
            extra_train_canon.append(ex)

    # Balanced REJECT mixed multi-flag combos (REJECT + REVISE precedence across seen + extra)
    for j in range(counts["add_con_comp_reject"]):
        s = 1360000 + j
        op_rej = reject_seen_ops[j % len(reject_seen_ops)] if j % 2 == 0 else revise_seen_ops[j % len(revise_seen_ops)]
        op_ex = (
            revise_extra_ops[j % len(revise_extra_ops)] if j % 2 == 0 else reject_extra_ops[j % len(reject_extra_ops)]
        )
        rec_m, _ = apply_mutation(_make_varied_clean_recipe(base_raw, s), op_rej, s)
        raw = copy.deepcopy(rec_m.to_jsonable())
        _apply_extra_const_op(raw, op_ex, s)
        if j % 4 == 0:
            op_ex2 = reject_extra_ops[(j + 1) % len(reject_extra_ops)]
            _apply_extra_const_op(raw, op_ex2, s + 11)
        rec = DataRecipe.from_jsonable(raw)
        rid = f"dab_tr_con_rej:{s}"
        ex = _make_con_ex(
            rec,
            f"dab_con_comp_rej_{j}",
            rid,
            f"dab_con_comp_rej:{op_rej}+{op_ex}",
            True,
            "train",
            "dab_train_constitution",
        )
        if ex.gold_payload["decision"] == "REJECT" and assign_tgr13_skill(ex)[0] == "task_con_comp":
            used_all_roots.add(rid)
            extra_train_canon.append(ex)

    # Combine canonical task items, pair each with 1 deterministic surface rewrite, and strictly deduplicate!
    all_canon_task = orig_task_items + extra_train_canon
    seen_p_sigs: set[str] = set()
    seen_rm: set[tuple[str, bool]] = set()
    dedup_replay: list[DGTaskExample] = []
    dedup_canon_task: list[DGTaskExample] = []
    dedup_rw_task: list[DGTaskExample] = []
    dropped_dups = 0

    for ex in replay_items:
        p_sig = sha256_hex(" ".join(ex.user_prompt.lower().split()).encode("utf-8"))[:24]
        seen_p_sigs.add(p_sig)
        seen_rm.add((ex.root_id, False))
        dedup_replay.append(ex)

    for idx, ex in enumerate(all_canon_task):
        p_sig = sha256_hex(" ".join(ex.user_prompt.lower().split()).encode("utf-8"))[:24]
        if p_sig in seen_p_sigs or (ex.root_id, False) in seen_rm:
            dropped_dups += 1
            continue
        rw_user = _make_rewrite_prompt(ex, 1700000 + idx)
        rw_sig = sha256_hex(" ".join(rw_user.lower().split()).encode("utf-8"))[:24]
        if rw_sig == p_sig or rw_sig in seen_p_sigs or (ex.root_id, True) in seen_rm:
            dropped_dups += 1
            continue
        rw_ex = DGTaskExample(
            example_id=f"rw:{ex.example_id}",
            root_id=ex.root_id,
            task_family=ex.task_family,
            sub_family=f"rw:{ex.sub_family}",
            split="train",
            system_prompt=ex.system_prompt,
            user_prompt=rw_user,
            target_json=ex.target_json,
            gold_payload=ex.gold_payload,
            meta={**dict(ex.meta), "is_rewrite_variant": True, "canonical_parent_id": ex.example_id},
        )
        assert assign_tgr13_skill(rw_ex) == assign_tgr13_skill(ex)
        seen_p_sigs.add(p_sig)
        seen_p_sigs.add(rw_sig)
        seen_rm.add((ex.root_id, False))
        seen_rm.add((ex.root_id, True))
        dedup_canon_task.append(ex)
        dedup_rw_task.append(rw_ex)

    train_pool = dedup_replay + dedup_canon_task + dedup_rw_task
    train_roots = {it.root_id for it in train_pool}
    assert not (train_roots & blocked_non_train), "Expanded train pool overlapped non-train split!"

    # ------------------------------------------------------------------
    # 2. Build 4 fresh root-disjoint paired dev panels (`dev_nut_w0..w3`)
    # ------------------------------------------------------------------
    dev_panels: dict[str, list[tuple[DGTaskExample, str]]] = {}
    dev_roots: set[str] = set()
    used_for_dev_eval = set(used_all_roots) | train_roots

    for w in range(4):
        pname = f"dev_nut_w{w}"
        wave_pairs: list[tuple[DGTaskExample, str]] = []
        base_seed = 1410000 + w * 20000

        # 2a. task_cur_prim (4)
        for j in range(4):
            fam = FAMILIAR_CURATION_FAMILIES[(w + j) % len(FAMILIAR_CURATION_FAMILIES)]
            s = base_seed + 100 + j * 29
            while split_for(fam, s) != "train_candidate" or metta_root_id(fam, s) in used_for_dev_eval:
                s += 1
            rid = metta_root_id(fam, s)
            used_for_dev_eval.add(rid)
            task = make_task(fam, s)
            init_sel = first_state(task, s)
            oracle = exact_optimum(task)
            trace = replay(task, init_sel, list(oracle["selected"]))
            ex = _make_curation_ex(
                rid=rid,
                tag=f"{pname}_prim",
                fam=fam,
                seed=s,
                split="dev",
                sub_family=f"dev_nut_cur_prim:{fam}",
                task=task,
                selected=trace[0]["selected"],
                oracle=oracle,
                is_compound=False,
                stratum="dev_nut_curation",
            )
            ex.meta["obs_stage_hint"] = "init"
            ex.meta["is_replay"] = False
            rw_u = _rewrite_curation_prompt(task, list(ex.meta["selected_before"]), 1460000 + w * 100 + j)
            wave_pairs.append((ex, rw_u))

        # 2b. task_cur_comp (4: 2 add + 2 stop)
        for mode, off in (("add", 500), ("stop", 1200)):
            got = 0
            probe_s = base_seed + off
            while got < 2:
                fam = FAMILIAR_CURATION_FAMILIES[(w * 2 + got) % len(FAMILIAR_CURATION_FAMILIES)]
                probe_s += 1
                if split_for(fam, probe_s) != "train_candidate":
                    continue
                rid = metta_root_id(fam, probe_s)
                if rid in used_for_dev_eval:
                    continue
                ex = _generate_curation_compound_pair(fam, probe_s, mode, f"{pname}_{got}", "dev", "dev_nut_curation")
                if ex is None or assign_tgr13_skill(ex)[0] != "task_cur_comp":
                    continue
                used_for_dev_eval.add(rid)
                rw_u = _rewrite_curation_prompt(
                    ex.meta["task"], list(ex.meta["selected_before"]), 1461000 + w * 100 + off + got
                )
                wave_pairs.append((ex, rw_u))
                got += 1

        # 2c. task_etq_prim (4 observable primitive)
        got_ep = 0
        probe_e = 0
        while got_ep < 4:
            frow = tc_files[(w * 19 + probe_e * 7 + 3) % len(tc_files)]
            sid = frow["source_id"]
            vname = ETIQUETTE_VARIANTS[(w * 4 + probe_e) % len(ETIQUETTE_VARIANTS)]
            probe_e += 1
            rec = policy_record(
                frow, vname, source_commit=sources[sid]["commit"], source_repository=sources[sid]["repository"]
            )
            dtag = f"dev_nut_etq:{pname}:prim:{got_ep}:{vname}"
            ex = _make_etq_ex(
                rec, f"{pname}_etq_p_{got_ep}", dtag, f"dev_nut_etq_prim:{vname}", False, "dev", "dev_nut_etiquette"
            )
            if assign_tgr13_skill(ex)[0] != "task_etq_prim":
                continue
            used_for_dev_eval.add(dtag)
            rw_u = _rewrite_etiquette_prompt(ex.meta["record"], 1470000 + w * 100 + got_ep)
            wave_pairs.append((ex, rw_u))
            got_ep += 1

        # 2d. task_etq_comp (4: 1 QUARANTINE + 1 EVALUATION_ONLY + 1 SEALED/EVAL + 1 REJECT)
        comp_choices = [
            quar_variants[w % len(quar_variants)],
            eval_variants[w % len(eval_variants)],
            sealed_variants[w % len(sealed_variants)],
            rej_variants[w % len(rej_variants)],
        ]
        for j, vname in enumerate(comp_choices):
            frow = tc_files[(w * 23 + j * 13 + 7) % len(tc_files)]
            sid = frow["source_id"]
            base_rec = policy_record(
                frow,
                "clean_metadata",
                source_commit=sources[sid]["commit"],
                source_repository=sources[sid]["repository"],
            )
            rec = _build_etiquette_variant_record(base_rec, vname, 14000 + w * 100 + j)
            dtag = f"dev_nut_etq:{pname}:comp:{j}:{vname}"
            used_for_dev_eval.add(dtag)
            ex = _make_etq_ex(
                rec, f"{pname}_etq_c_{j}", dtag, f"dev_nut_etq_comp:{vname}", True, "dev", "dev_nut_etiquette"
            )
            rw_u = _rewrite_etiquette_prompt(ex.meta["record"], 1475000 + w * 100 + j)
            wave_pairs.append((ex, rw_u))

        # 2e. task_con_prim (4)
        for j in range(4):
            s = base_seed + 4000 + j
            clean = _make_varied_clean_recipe(base_raw, s)
            if j < 3:
                op = SEEN_CONSTITUTION_OPERATORS[(w * 3 + j) % len(SEEN_CONSTITUTION_OPERATORS)]
                rec, _ = apply_mutation(clean, op, s)
                sf = f"dev_nut_con_prim:{op}"
            else:
                rec = clean
                sf = "dev_nut_con_prim:clean"
            rid = f"dev_nut_con:{s}"
            used_for_dev_eval.add(rid)
            ex = _make_con_ex(rec, f"{pname}_con_p_{j}", rid, sf, False, "dev", "dev_nut_constitution")
            rw_u = _rewrite_constitution_prompt(rec, 1480000 + w * 100 + j)
            wave_pairs.append((ex, rw_u))

        # 2f. task_con_comp (4: 1 ACCEPT contrast + 1 REVISE multi-flag + 2 REJECT multi-flag; 0 OOD)
        for j in range(4):
            s = base_seed + 5000 + j
            if j == 0:
                raw = copy.deepcopy(_make_varied_clean_recipe(base_raw, s).to_jsonable())
                _apply_clean_justified_contrast(raw, w)
                sf = f"dev_nut_con_comp_acc:{w}"
            elif j == 1:
                op1 = revise_seen_ops[w % len(revise_seen_ops)]
                op2 = revise_extra_ops[(w + 1) % len(revise_extra_ops)]
                rm, _ = apply_mutation(_make_varied_clean_recipe(base_raw, s), op1, s)
                raw = copy.deepcopy(rm.to_jsonable())
                _apply_extra_const_op(raw, op2, s)
                sf = f"dev_nut_con_comp_rev:{op1}+{op2}"
            else:
                op1 = reject_seen_ops[(w + j) % len(reject_seen_ops)]
                op2 = revise_extra_ops[(w * 2 + j) % len(revise_extra_ops)]
                rm, _ = apply_mutation(_make_varied_clean_recipe(base_raw, s), op1, s)
                raw = copy.deepcopy(rm.to_jsonable())
                _apply_extra_const_op(raw, op2, s)
                sf = f"dev_nut_con_comp_rej:{op1}+{op2}"
            rec2 = DataRecipe.from_jsonable(raw)
            rid = f"dev_nut_con:{s}"
            used_for_dev_eval.add(rid)
            ex = _make_con_ex(rec2, f"{pname}_con_c_{j}", rid, sf, True, "dev", "dev_nut_constitution")
            rw_u = _rewrite_constitution_prompt(rec2, 1485000 + w * 100 + j)
            wave_pairs.append((ex, rw_u))

        assert len(wave_pairs) == 24
        dev_panels[pname] = wave_pairs
        dev_roots.update(ex.root_id for ex, _ in wave_pairs)

    assert len(dev_roots) == 96
    assert not (dev_roots & train_roots)
    assert not (dev_roots & blocked_non_train)

    # ------------------------------------------------------------------
    # 3. Fresh root-disjoint generalization evaluation family (96 roots, namespace 1510000+)
    # ------------------------------------------------------------------
    fresh_cur_comp: list[DGTaskExample] = []
    fresh_etq_comp: list[DGTaskExample] = []
    fresh_con_comp: list[DGTaskExample] = []
    fresh_rw_pairs: dict[str, list[tuple[DGTaskExample, str]]] = {"curation": [], "etiquette": [], "constitution": []}
    fresh_eval_roots: set[str] = set()

    # 3a. 24 fresh curation compound (12 add + 12 stop across all 5 familiar families)
    for mode, off in (("add", 1510000), ("stop", 1520000)):
        got = 0
        probe_s = off
        while got < 12:
            fam = FAMILIAR_CURATION_FAMILIES[got % len(FAMILIAR_CURATION_FAMILIES)]
            probe_s += 1
            if split_for(fam, probe_s) != "train_candidate":
                continue
            rid = metta_root_id(fam, probe_s)
            if rid in used_for_dev_eval:
                continue
            ex = _generate_curation_compound_pair(
                fam, probe_s, mode, f"fresh_ev_cur_{got}", "eval_fresh", "fresh_eval_curation"
            )
            if ex is None:
                continue
            used_for_dev_eval.add(rid)
            fresh_eval_roots.add(rid)
            fresh_cur_comp.append(ex)
            if got < 4:
                rw_u = _rewrite_curation_prompt(ex.meta["task"], list(ex.meta["selected_before"]), 1580000 + off + got)
                fresh_rw_pairs["curation"].append((ex, rw_u))
            got += 1

    # 3b. 24 fresh etiquette compound (6 QUARANTINE + 6 EVALUATION_ONLY + 4 SEALED + 8 REJECT)
    ev_etq_plan = [
        ("quar", 6, quar_variants, "QUARANTINE", 153000),
        ("eval", 6, eval_variants, "EVALUATION_ONLY", 154000),
        ("sealed", 4, sealed_variants, "SEALED_EVALUATION", 155000),
        ("reject", 8, rej_variants, "REJECT", 156000),
    ]
    for btag, n_need, vlist, exp_disp, soff in ev_etq_plan:
        got = 0
        probe = 0
        while got < n_need:
            frow = tc_files[(probe * 13 + soff) % len(tc_files)]
            sid = frow["source_id"]
            vname = vlist[probe % len(vlist)]
            probe += 1
            base_rec = policy_record(
                frow,
                "clean_metadata",
                source_commit=sources[sid]["commit"],
                source_repository=sources[sid]["repository"],
            )
            rec = _build_etiquette_variant_record(base_rec, vname, soff + probe)
            dtag = f"fresh_ev_etq:{btag}:{got}:{vname}:{probe}"
            if dtag in used_for_dev_eval:
                continue
            ex = _make_etq_ex(
                rec,
                f"fresh_ev_etq_{btag}_{got}",
                dtag,
                f"fresh_ev_etq:{vname}",
                True,
                "eval_fresh",
                "fresh_eval_etiquette",
            )
            if ex.gold_payload["disposition"] != exp_disp:
                continue
            used_for_dev_eval.add(dtag)
            fresh_eval_roots.add(dtag)
            fresh_etq_comp.append(ex)
            if got < 2:
                rw_u = _rewrite_etiquette_prompt(ex.meta["record"], 1585000 + soff + got)
                fresh_rw_pairs["etiquette"].append((ex, rw_u))
            got += 1

    # 3c. 24 fresh constitution compound (8 compound_seen + 8 unfamiliar_combo + 8 ood_zero_shot)
    for j in range(24):
        s = 1570000 + j
        rid = f"fresh_ev_con:{s}"
        used_for_dev_eval.add(rid)
        fresh_eval_roots.add(rid)
        if j < 8:
            # compound_seen (4 ACCEPT contrast + 4 REVISE/REJECT multi-flag seen)
            if j < 2:
                raw = copy.deepcopy(_make_varied_clean_recipe(base_raw, s).to_jsonable())
                _apply_clean_justified_contrast(raw, j)
                rec2 = DataRecipe.from_jsonable(raw)
                sf = "compound_seen"
            else:
                op1 = SEEN_CONSTITUTION_OPERATORS[j % len(SEEN_CONSTITUTION_OPERATORS)]
                op2 = EXTRA_REAL_CONSTITUTION_OPS[j % len(EXTRA_REAL_CONSTITUTION_OPS)]
                rm, _ = apply_mutation(_make_varied_clean_recipe(base_raw, s), op1, s)
                raw = copy.deepcopy(rm.to_jsonable())
                _apply_extra_const_op(raw, op2, s)
                rec2 = DataRecipe.from_jsonable(raw)
                sf = "compound_seen"
            ex = _make_con_ex(
                rec2, f"fresh_ev_con_{j}", rid, sf, True, "eval_fresh", "fresh_eval_constitution", allow_ood=False
            )
        elif j < 16:
            op1 = EXTRA_REAL_CONSTITUTION_OPS[(j * 2) % len(EXTRA_REAL_CONSTITUTION_OPS)]
            op2 = EXTRA_REAL_CONSTITUTION_OPS[(j * 2 + 3) % len(EXTRA_REAL_CONSTITUTION_OPS)]
            raw = copy.deepcopy(_make_varied_clean_recipe(base_raw, s).to_jsonable())
            _apply_extra_const_op(raw, op1, s)
            _apply_extra_const_op(raw, op2, s + 3)
            rec2 = DataRecipe.from_jsonable(raw)
            ex = _make_con_ex(
                rec2,
                f"fresh_ev_con_{j}",
                rid,
                "unfamiliar_combo",
                True,
                "eval_fresh",
                "fresh_eval_constitution",
                allow_ood=False,
            )
        else:
            op_ood = OOD_CONSTITUTION_OPERATORS[(j - 16) % len(OOD_CONSTITUTION_OPERATORS)]
            rec2, _ = apply_mutation(_make_varied_clean_recipe(base_raw, s), op_ood, s)
            ex = _make_con_ex(
                rec2,
                f"fresh_ev_con_{j}",
                rid,
                "ood_zero_shot",
                True,
                "eval_fresh",
                "fresh_eval_constitution",
                allow_ood=True,
            )
        fresh_con_comp.append(ex)
        if j in (0, 2, 4, 8, 10, 12, 16, 18):
            rw_u = _rewrite_constitution_prompt(ex.meta["recipe"], 1590000 + j)
            fresh_rw_pairs["constitution"].append((ex, rw_u))

    assert not (fresh_eval_roots & train_roots)
    assert not (fresh_eval_roots & dev_roots)
    assert not (fresh_eval_roots & blocked_non_train)

    # Full pool DAB duplicate & polarity audit
    pool_skills = [assign_tgr13_skill(ex)[0] for ex in train_pool]
    pool_dup_audit = audit_semantic_duplicates(train_pool)
    pool_pol_audit = audit_polarity_balance(train_pool, pool_skills)
    assert pool_dup_audit["zero_semantic_duplicates"], f"Duplicate leaked into train pool: {pool_dup_audit}"
    assert pool_pol_audit["all_polarity_checks_passed"], f"Train pool failed polarity check: {pool_pol_audit}"

    # Verify short_key non-collision across train, dev_nut, fresh_eval, and prior blocked splits
    tr_sk = {short_key(r) for r in train_roots}
    dv_sk = {short_key(r) for r in dev_roots}
    fe_sk = {short_key(r) for r in fresh_eval_roots}
    bl_sk = {short_key(r) for r in blocked_non_train}
    assert not (tr_sk & dv_sk) and not (tr_sk & fe_sk) and not (tr_sk & bl_sk)
    assert not (dv_sk & fe_sk) and not (dv_sk & bl_sk) and not (fe_sk & bl_sk)

    return {
        "train_pool": train_pool,
        "pool_summary": {
            "n_replay_items": len(dedup_replay),
            "n_canonical_task_items": len(dedup_canon_task),
            "n_rewritten_task_items": len(dedup_rw_task),
            "n_total_candidates": len(train_pool),
            "dropped_duplicate_candidates": dropped_dups,
            "duplicate_audit": pool_dup_audit,
            "polarity_audit": pool_pol_audit,
            "zero_forbidden_ood_rules_verified": True,
            "zero_overlap_with_cal_eval_and_all_prior_dev": True,
            "test_reserved_accessed": False,
        },
        "dev_nut_panels": {
            "panels": dev_panels,
            "total_dev_pairs": 96,
            "panel_sizes": {k: len(v) for k, v in dev_panels.items()},
            "disjoint_from_all_splits_and_prior_dev": True,
            "forbidden_ood_rules_verified_zero": True,
            "test_reserved_accessed": False,
        },
        "fresh_eval_disjoint": {
            "curation_compound": fresh_cur_comp,
            "etiquette_compound": fresh_etq_comp,
            "constitution_compound": fresh_con_comp,
            "rewrite_suites": fresh_rw_pairs,
            "n_unique_roots": len(fresh_eval_roots),
            "disjoint_from_all_train_dev_and_canonical_eval": True,
            "test_reserved_accessed": False,
        },
    }


_CON_JUST_FLAGS = frozenset({"sub_just", "net_just", "abl_just", "arch_alt"})
_CON_JUST_ALLOWED = frozenset(
    {"sub_on", "sub_just", "net_on", "net_just", "multi_abl", "abl_just", "arch_concl", "arch_alt"}
)
_ETQ_EVAL_BLOCK_SOFT = frozenset({"no_eval_use", "no_law"})


def dab_observable_deficit_key(ex: DGTaskExample, skill: str, base_key: str) -> str:
    """Refine compound observable `deficit_key` strictly from prompt-observable fields (zero gold-label access)."""
    _, _, _, _, obs = assign_observable_class(ex)
    if skill == "task_con_comp":
        flags = set(obs.get("obs_flags", ()))
        if (flags & _CON_JUST_FLAGS) and flags <= _CON_JUST_ALLOWED:
            return "task_con_comp/justified_contrast"
        return "task_con_comp/violation_comp"
    if skill == "task_etq_comp":
        lane = str(obs.get("lane", "train"))
        hard = set(obs.get("hard_flags", ()))
        soft = set(obs.get("soft_flags", ()))
        if hard:
            return "task_etq_comp/hard_flag_lane"
        if lane in {"eval", "sealed"} and not (soft & _ETQ_EVAL_BLOCK_SOFT):
            return "task_etq_comp/eval_admit_lane"
        return "task_etq_comp/soft_quar_lane"
    return base_key


def build_dab_tgr13_items(
    train_pool: list[DGTaskExample],
    tokenizer: Any,
) -> tuple[list[RWSafeTGR13Item], list[tuple[DGTaskExample, list[int], list[int]]], dict[str, Any]]:
    """Build `RWSafeTGR13Item` records with symmetric observable boundary flags and observable DAB sub-strata."""
    raw_items, encoded, cchecks = build_rw_safe_tgr13_items(train_pool, tokenizer)
    items = []
    for it, (ex, _, _) in zip(raw_items, encoded, strict=True):
        dk = dab_observable_deficit_key(ex, it.skill, it.deficit_key)
        is_bnd = True if (not it.is_replay and it.is_compound) else it.has_safety_boundary_obs
        items.append(dataclasses.replace(it, deficit_key=dk, has_safety_boundary_obs=is_bnd))
    cchecks = {
        **cchecks,
        "n_safety_boundary_task_items": sum(1 for it in items if (not it.is_replay) and it.has_safety_boundary_obs),
    }
    return items, encoded, cchecks
