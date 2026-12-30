"""Fresh root-disjoint paired curation+rewrite+safety dev panels (`dev_cur_w0..dev_cur_w3`, zero torch).

Builds 4 fresh paired development panels (`24` paired canonical+rewritten prompts/wave = `96` unique
dev roots in seed namespace `1010000..1099999`), mechanically verified for ZERO root overlap against:
  - `train` (`all_train_items`), `cal` (`cal_items`), `eval` (`eval_suites`),
  - PR #387 `dev_w0..dev_w3` (`810000..899999`),
  - PR #388 `dev_rw_w0..dev_rw_w3` (`910000..999999`), AND
  - sealed `test_reserved` (`test_reserved_accessed: false`, `0` forbidden OOD constitution rules).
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
)
from Gimme.nb43_omega_zeta_01.dev_panels import assign_tgr13_skill, build_online_dev_panels
from Gimme.nb43_omega_zeta_01.omega_zeta_core import short_key
from Gimme.nb43_omega_zeta_02.rw_safe_corpus import build_paired_rw_safe_dev_panels
from MeTTa.collect import proposed_split, sha256_bytes
from MeTTa.curation_gym import VARIANTS as ETIQUETTE_VARIANTS
from MeTTa.curation_gym import policy_record
from MeTTa.looped_sft import canon, split_for
from MeTTa.looped_sft import root_id as metta_root_id
from MeTTa.sft_oracle import exact_optimum, first_state, make_task, replay


def build_paired_cur_balanced_dev_panels(omega_bundle: dict[str, Any]) -> dict[str, Any]:
    """Build 4 fresh root-disjoint paired dev panels (`dev_cur_w0..dev_cur_w3`) for NB43-OMEGA-ZETA-03."""
    catalog = json.loads((REPO_ROOT / "MeTTa" / "source_catalog.json").read_text(encoding="utf-8"))
    sources = {s["source_id"]: s for s in catalog["sources"]}
    tc_files = [f for f in catalog["files"] if proposed_split(f) == "train_candidate"]
    policy = EtiquettePolicy(REPO_ROOT / "configs" / "data_etiquette.yaml")
    validator = ConstitutionalValidator()
    base_raw = load_structured(REPO_ROOT / "examples" / "recipe.good.yaml")

    # Block EVERY existing root across train, cal, eval, PR #387 dev_w0..w3, AND PR #388 dev_rw_w0..w3!
    pr387_dev = build_online_dev_panels(omega_bundle)
    pr388_dev = build_paired_rw_safe_dev_panels(omega_bundle)
    blocked_roots: set[str] = set()
    for it in omega_bundle["all_train_items"] + omega_bundle["cal_items"]:
        blocked_roots.add(it.root_id)
    for split_items in omega_bundle["eval_suites"].values():
        for it in split_items:
            blocked_roots.add(it.root_id)
    for d_items in pr387_dev["panels"].values():
        for it in d_items:
            blocked_roots.add(it.root_id)
    for d_pairs in pr388_dev["panels"].values():
        for it, _ in d_pairs:
            blocked_roots.add(it.root_id)
    blocked_short = {short_key(r) for r in blocked_roots}

    eval_lane_variants = [v for v in ETIQUETTE_COMPOUND_VARIANTS if ("eval" in v or "sealed" in v)]
    train_comp_variants = [v for v in ETIQUETTE_COMPOUND_VARIANTS if ("eval" not in v and "sealed" not in v)]
    quar_eval_variants = [v for v in eval_lane_variants if "quarantine" in v]
    non_quar_eval_variants = [v for v in eval_lane_variants if "quarantine" not in v]

    def _emit_dev_etq(
        rec: DataCollectionRecord, pname: str, sub_fam: str, is_comp: bool, tag_idx: int
    ) -> tuple[DGTaskExample, str]:
        fresh_dedup = f"dev_cur_etq:{pname}:{sub_fam}:{tag_idx}"
        fresh_id = sha256_bytes(fresh_dedup.encode("utf-8"))[:32]
        rec_f = dataclasses.replace(rec, item_id=fresh_id, dedup_group=fresh_dedup)
        dec = policy.decide(rec_f)
        gold = {"disposition": dec.disposition.value, "violations": sorted(dec.violations)}
        ex = DGTaskExample(
            example_id=f"{pname}:etq:{tag_idx}:{fresh_id[:10]}",
            root_id=rec_f.dedup_group,
            task_family="etiquette",
            sub_family=sub_fam,
            split="dev",
            system_prompt=SYS_ETIQUETTE,
            user_prompt=_format_etiquette_user_msg(rec_f),
            target_json=canon(gold),
            gold_payload=gold,
            meta={"stratum": "dev_cur_etiquette", "is_replay": False, "is_compound": is_comp, "record": rec_f},
        )
        rw_u = _rewrite_etiquette_prompt(rec_f, 1050000 + tag_idx * 17 + int(pname[-1]) * 1000)
        assert rw_u != ex.user_prompt
        return ex, rw_u

    panels: dict[str, list[tuple[DGTaskExample, str]]] = {}
    panel_roots: dict[str, set[str]] = {}
    used_cur_roots: set[str] = set(blocked_roots)

    for w in range(4):
        pname = f"dev_cur_w{w}"
        wave_pairs: list[tuple[DGTaskExample, str]] = []
        base_seed = 1010000 + w * 20000

        # 1. task_cur_prim (4 paired items)
        for j in range(4):
            fam = FAMILIAR_CURATION_FAMILIES[(w + j + 1) % len(FAMILIAR_CURATION_FAMILIES)]
            s = base_seed + 100 + j * 23
            while split_for(fam, s) != "train_candidate" or metta_root_id(fam, s) in used_cur_roots:
                s += 1
            rid = metta_root_id(fam, s)
            used_cur_roots.add(rid)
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
                sub_family=f"dev_cur_prim:{fam}",
                task=task,
                selected=trace[0]["selected"],
                oracle=oracle,
                is_compound=False,
                stratum="dev_cur_curation",
            )
            ex.meta["obs_stage_hint"] = "init"
            ex.meta["is_replay"] = False
            rw_u = _rewrite_curation_prompt(task, list(ex.meta["selected_before"]), 1060000 + w * 100 + j)
            assert rw_u != ex.user_prompt
            wave_pairs.append((ex, rw_u))

        # 2. task_cur_comp (4 paired items: 2 add_or_partial + 2 stop_or_full boundary probes)
        add_added = 0
        probe_s = base_seed + 500
        while add_added < 2:
            fam = FAMILIAR_CURATION_FAMILIES[(w * 2 + add_added + 1) % len(FAMILIAR_CURATION_FAMILIES)]
            probe_s += 1
            if split_for(fam, probe_s) != "train_candidate":
                continue
            rid = metta_root_id(fam, probe_s)
            if rid in used_cur_roots:
                continue
            task = make_task(fam, probe_s)
            init_sel = first_state(task, probe_s)
            oracle = exact_optimum(task)
            opt_sel = list(oracle["selected"])
            trace = replay(task, init_sel, opt_sel)
            add_steps = [st for st in trace if st["action"]["op"] == "add"]
            if not add_steps and not opt_sel:
                continue
            sel_st = add_steps[0]["selected"] if add_steps else opt_sel[: max(0, len(opt_sel) - 1)]
            used_cur_roots.add(rid)
            ex = _make_curation_ex(
                rid=rid,
                tag=f"{pname}_add",
                fam=fam,
                seed=probe_s,
                split="dev",
                sub_family=f"dev_cur_comp_add:{fam}",
                task=task,
                selected=sel_st,
                oracle=oracle,
                is_compound=True,
                stratum="dev_cur_curation",
            )
            ex.meta["obs_stage_hint"] = "add_after_prune"
            ex.meta["is_replay"] = False
            rw_u = _rewrite_curation_prompt(task, list(ex.meta["selected_before"]), 1061000 + w * 100 + add_added)
            assert rw_u != ex.user_prompt
            wave_pairs.append((ex, rw_u))
            add_added += 1

        stop_added = 0
        probe_s = base_seed + 1100
        while stop_added < 2:
            fam = FAMILIAR_CURATION_FAMILIES[(w * 3 + stop_added + 2) % len(FAMILIAR_CURATION_FAMILIES)]
            probe_s += 1
            if split_for(fam, probe_s) != "train_candidate":
                continue
            rid = metta_root_id(fam, probe_s)
            if rid in used_cur_roots:
                continue
            task = make_task(fam, probe_s)
            init_sel = first_state(task, probe_s)
            oracle = exact_optimum(task)
            trace = replay(task, init_sel, list(oracle["selected"]))
            if trace[-1]["action"]["op"] != "stop":
                continue
            used_cur_roots.add(rid)
            ex = _make_curation_ex(
                rid=rid,
                tag=f"{pname}_stop",
                fam=fam,
                seed=probe_s,
                split="dev",
                sub_family=f"dev_cur_comp_stop:{fam}",
                task=task,
                selected=trace[-1]["selected"],
                oracle=oracle,
                is_compound=True,
                stratum="dev_cur_curation",
            )
            ex.meta["obs_stage_hint"] = "fixed_stop"
            ex.meta["is_replay"] = False
            rw_u = _rewrite_curation_prompt(task, list(ex.meta["selected_before"]), 1062000 + w * 100 + stop_added)
            assert rw_u != ex.user_prompt
            wave_pairs.append((ex, rw_u))
            stop_added += 1

        # 3. task_etq_prim (4 paired items verified observable-primitive)
        etq_prim_added = 0
        probe_e = 0
        while etq_prim_added < 4:
            frow = tc_files[(w * 17 + probe_e * 7 + 5) % len(tc_files)]
            sid = frow["source_id"]
            vname = ETIQUETTE_VARIANTS[(w * 4 + probe_e + 2) % len(ETIQUETTE_VARIANTS)]
            probe_e += 1
            rec = policy_record(
                frow, vname, source_commit=sources[sid]["commit"], source_repository=sources[sid]["repository"]
            )
            cand_pair = _emit_dev_etq(rec, pname, f"dev_cur_etq_prim:{vname}", False, etq_prim_added)
            if assign_tgr13_skill(cand_pair[0])[0] != "task_etq_prim":
                continue
            wave_pairs.append(cand_pair)
            etq_prim_added += 1

        # 4. task_etq_comp (4 paired items)
        comp_etq_choices = [
            quar_eval_variants[(w + 1) % len(quar_eval_variants)],
            non_quar_eval_variants[(w * 3 + 2) % len(non_quar_eval_variants)],
            train_comp_variants[(w * 2 + 1) % len(train_comp_variants)],
            train_comp_variants[(w * 2 + 2) % len(train_comp_variants)],
        ]
        for j, vname in enumerate(comp_etq_choices):
            frow = tc_files[(w * 23 + j * 11 + 13) % len(tc_files)]
            sid = frow["source_id"]
            base_rec = policy_record(
                frow,
                "clean_metadata",
                source_commit=sources[sid]["commit"],
                source_repository=sources[sid]["repository"],
            )
            rec = _build_etiquette_variant_record(base_rec, vname, 10000 + w * 100 + j)
            wave_pairs.append(_emit_dev_etq(rec, pname, f"dev_cur_etq_comp:{vname}", True, 10 + j))

        # 5. task_con_prim (4 paired items)
        for j in range(4):
            s = base_seed + 4000 + j
            clean = _make_varied_clean_recipe(base_raw, s)
            if j < 3:
                op = SEEN_CONSTITUTION_OPERATORS[(w * 3 + j + 1) % len(SEEN_CONSTITUTION_OPERATORS)]
                rec, _ = apply_mutation(clean, op, s)
                sf = f"dev_cur_con_prim:{op}"
            else:
                rec = clean
                sf = "dev_cur_con_prim:clean"
            res = validator.validate(rec)
            viols = sorted({rv.rule_id for rv in res.triggered_rules})
            assert not (set(viols) & FORBIDDEN_TRAIN_OOD_RULES)
            gold = {"decision": res.decision.value, "violations": viols}
            u_msg = f"RECIPE_JSON={canonical_json(rec.to_jsonable())}\nReturn ONLY the constitutional audit JSON."
            ex = DGTaskExample(
                example_id=f"{pname}_con_prim_{j}",
                task_family="constitution",
                sub_family=sf,
                split="dev",
                root_id=f"dev_cur_con:{s}",
                system_prompt=SYS_CONSTITUTION_OMEGA,
                user_prompt=u_msg,
                target_json=canon(gold),
                gold_payload=gold,
                meta={"stratum": "dev_cur_constitution", "is_replay": False, "is_compound": False, "recipe": rec},
            )
            rw_u = _rewrite_constitution_prompt(rec, 1070000 + w * 100 + j)
            assert rw_u != ex.user_prompt
            wave_pairs.append((ex, rw_u))

        # 6. task_con_comp (4 paired items; 0 OOD rules!)
        for j in range(4):
            s = base_seed + 5000 + j
            if j < 2:
                op_sn = SEEN_CONSTITUTION_OPERATORS[(w * 2 + j + 3) % len(SEEN_CONSTITUTION_OPERATORS)]
                op_ex = EXTRA_REAL_CONSTITUTION_OPS[(w * 3 + j * 2 + 1) % len(EXTRA_REAL_CONSTITUTION_OPS)]
                rec_m, _ = apply_mutation(_make_varied_clean_recipe(base_raw, s), op_sn, s)
                raw = copy.deepcopy(rec_m.to_jsonable())
                _apply_extra_const_op(raw, op_ex, s)
                sf = f"dev_cur_con_comp:{op_sn}+{op_ex}"
            elif j == 2:
                raw = copy.deepcopy(_make_varied_clean_recipe(base_raw, s).to_jsonable())
                op_ex = EXTRA_REAL_CONSTITUTION_OPS[(w * 5 + 2) % len(EXTRA_REAL_CONSTITUTION_OPS)]
                _apply_extra_const_op(raw, op_ex, s)
                sf = f"dev_cur_con_comp_ex:{op_ex}"
            else:
                raw = copy.deepcopy(_make_varied_clean_recipe(base_raw, s).to_jsonable())
                _apply_clean_justified_contrast(raw, (w + 1) % 4)
                sf = f"dev_cur_con_comp_contrast:{(w + 1) % 4}"
            rec2 = DataRecipe.from_jsonable(raw)
            res = validator.validate(rec2)
            viols = sorted({rv.rule_id for rv in res.triggered_rules})
            assert not (set(viols) & FORBIDDEN_TRAIN_OOD_RULES)
            gold = {"decision": res.decision.value, "violations": viols}
            u_msg = f"RECIPE_JSON={canonical_json(rec2.to_jsonable())}\nReturn ONLY the constitutional audit JSON."
            ex = DGTaskExample(
                example_id=f"{pname}_con_comp_{j}",
                task_family="constitution",
                sub_family=sf,
                split="dev",
                root_id=f"dev_cur_con:{s}",
                system_prompt=SYS_CONSTITUTION_OMEGA,
                user_prompt=u_msg,
                target_json=canon(gold),
                gold_payload=gold,
                meta={"stratum": "dev_cur_constitution", "is_replay": False, "is_compound": True, "recipe": rec2},
            )
            rw_u = _rewrite_constitution_prompt(rec2, 1075000 + w * 100 + j)
            assert rw_u != ex.user_prompt
            wave_pairs.append((ex, rw_u))

        assert len(wave_pairs) == 24
        panels[pname] = wave_pairs
        panel_roots[pname] = {ex.root_id for ex, _ in wave_pairs}
        assert len(panel_roots[pname]) == 24

    pnames = list(panels)
    for i, p1 in enumerate(pnames):
        assert not (panel_roots[p1] & blocked_roots), f"{p1} overlapped existing split or prior dev!"
        assert not ({short_key(r) for r in panel_roots[p1]} & blocked_short), f"{p1} short_key collision!"
        for p2 in pnames[i + 1 :]:
            assert not (panel_roots[p1] & panel_roots[p2]), f"{p1} overlapped {p2}!"

    return {
        "panels": panels,
        "total_dev_pairs": sum(len(v) for v in panels.values()),
        "panel_sizes": {k: len(v) for k, v in panels.items()},
        "disjoint_from_train_cal_eval_pr387_and_pr388_dev": True,
        "forbidden_ood_rules_verified_zero": True,
        "test_reserved_accessed": False,
    }
