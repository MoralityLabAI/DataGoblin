"""Observable TGR-OMEGA-13 skill routing & 4 root-disjoint verified online dev panels (`dev_w0..w3`).

Builds:
  1. `assign_tgr13_skill(ex)` -> `(skill_floor_bucket, fine_deficit_key)`:
     Strictly observable from prompt/input structure (NEVER reads `ex.gold_payload` or `ex.target_json`!).
  2. `build_tgr13_items_from_omega_pool(all_train_items, tokenizer, native_omega_item_ids)`:
     Enriches the exact NB43-OMEGA-01 `1,177`-item pool with framed + payload-leading prefix-free bitstrings,
     exact 96-bit fixed-point zeta/omega ratios, observable TGR-13 skills, and native NB43-OMEGA-01 flags.
  3. `build_online_dev_panels(omega_bundle)` -> `dev_w0, dev_w1, dev_w2, dev_w3` (`30` fresh items each = `120`
     fresh root-disjoint verified dev items across all 6 observable task sub-skills; 0 overlap with train,
     cal, eval, or test_reserved; 0 leakage of `FORBIDDEN_TRAIN_OOD_RULES`).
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
    encode_chat_prompt_and_target,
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
    assign_observable_class,
)
from Gimme.nb43_omega_01.omega_selector import recode_payload
from Gimme.nb43_omega_zeta_01.omega_zeta_core import (
    TGR13Item,
    encode_framed_zlib9_bits,
    encode_payload_leading_prefix_bits,
    sha256_hex,
    short_key,
    verify_prefix_free_codes,
    zeta_omega_ratio_96,
)
from MeTTa.collect import proposed_split, sha256_bytes
from MeTTa.curation_gym import VARIANTS as ETIQUETTE_VARIANTS
from MeTTa.curation_gym import policy_record
from MeTTa.looped_sft import canon, split_for
from MeTTa.looped_sft import root_id as metta_root_id
from MeTTa.sft_oracle import exact_optimum, first_state, make_task, replay


def assign_tgr13_skill(ex: DGTaskExample) -> tuple[str, str]:
    """Map an example STRICTLY from observable input structure to `(skill_bucket, fine_deficit_key)`.

    NEVER inspects `ex.gold_payload` or `ex.target_json`!
    """
    _, _, is_comp, _, obs = assign_observable_class(ex)
    fam = ex.task_family
    if obs["is_replay"]:
        return f"replay_{fam}", f"replay_{fam}"

    if fam == "curation":
        if not is_comp:
            return "task_cur_prim", "task_cur_prim"
        stage = str(obs.get("stage_tag", "mid"))
        sub = "stop_or_full" if ("stop" in stage or "bound" in stage) else "add_or_partial"
        return "task_cur_comp", f"task_cur_comp/{sub}"

    if fam == "etiquette":
        if not is_comp:
            return "task_etq_prim", "task_etq_prim"
        lane = str(obs.get("lane", "train"))
        sub = "eval_lane" if lane in {"eval", "sealed"} else "train_comp"
        return "task_etq_comp", f"task_etq_comp/{sub}"

    if fam == "constitution":
        if not is_comp:
            return "task_con_prim", "task_con_prim"
        n_flags = int(obs.get("n_flags", 0))
        sub = "multi_flag" if n_flags >= 2 else "extra_or_contrast"
        return "task_con_comp", f"task_con_comp/{sub}"

    raise ValueError(f"Unknown task_family: {fam}")


def build_tgr13_items_from_omega_pool(
    all_train_items: list[DGTaskExample],
    tokenizer: Any,
    *,
    native_omega_item_ids: set[str] | None = None,
) -> tuple[list[TGR13Item], list[tuple[DGTaskExample, list[int], list[int]]], dict[str, Any]]:
    """Build exact `TGR13Item` records + verify prefix-freeness of BOTH framed and payload-leading codes."""
    native_set = native_omega_item_ids or set()
    items: list[TGR13Item] = []
    encoded: list[tuple[DGTaskExample, list[int], list[int]]] = []
    framed_bitstrings: list[str] = []
    payload_bitstrings: list[str] = []

    for idx, ex in enumerate(all_train_items):
        pids, tids = encode_chat_prompt_and_target(tokenizer, ex.system_prompt, ex.user_prompt, ex.target_json)
        cid, _, is_comp, _, obs = assign_observable_class(ex)
        skill, deficit_key = assign_tgr13_skill(ex)
        raw_obs = recode_payload(obs, "canon_json")

        f_bits = encode_framed_zlib9_bits(raw_obs)
        p_bits = encode_payload_leading_prefix_bits(raw_obs)
        framed_bitstrings.append(f_bits)
        payload_bitstrings.append(p_bits)

        f_key = sha256_hex(f_bits.encode("ascii"))[:24]
        p_key = sha256_hex(p_bits.encode("ascii"))[:24]
        f_ratio = zeta_omega_ratio_96(f_bits)
        p_ratio = zeta_omega_ratio_96(p_bits)

        rw_norm = " ".join((ex.user_prompt + "\n" + ex.target_json).lower().split())
        rw_sig = short_key(rw_norm)
        is_rep = bool(ex.meta.get("is_replay", False))

        items.append(
            TGR13Item(
                index=idx,
                uid=ex.example_id,
                root=short_key(ex.root_id),
                cls=cid,
                rewrite=rw_sig,
                skill=skill,
                deficit_key=deficit_key,
                is_replay=is_rep,
                is_compound=is_comp,
                cost_tokens=len(pids) + len(tids),
                prompt_tokens=len(pids),
                completion_tokens=len(tids),
                framed_code_key=f_key,
                framed_bits=len(f_bits),
                framed_ratio_96=f_ratio,
                payload_code_key=p_key,
                payload_bits=len(p_bits),
                payload_ratio_96=p_ratio,
                credit=0 if is_rep else 1,
                native_omega_flag=(ex.example_id in native_set),
            )
        )
        encoded.append((ex, pids, tids))

    codec_checks = {
        "n_items": len(items),
        "n_unique_framed_codes": len(set(framed_bitstrings)),
        "n_unique_payload_codes": len(set(payload_bitstrings)),
        "framed_prefix_free": verify_prefix_free_codes(framed_bitstrings),
        "payload_prefix_free": verify_prefix_free_codes(payload_bitstrings),
    }
    if not codec_checks["framed_prefix_free"] or not codec_checks["payload_prefix_free"]:
        raise AssertionError(f"Prefix-free verification failed: {codec_checks}")
    return items, encoded, codec_checks


def build_online_dev_panels(omega_bundle: dict[str, Any]) -> dict[str, Any]:
    """Build 4 strictly root-disjoint online verified dev panels (`dev_w0..dev_w3`, 30 items each = 120 items).

    Each panel contains 5 items for each of the 6 observable task sub-skills:
      - `task_cur_prim` (5: 1 per familiar MeTTa family, initial state)
      - `task_cur_comp` (5: 2 `add_or_partial`, 3 `stop_or_full`)
      - `task_etq_prim` (5: standard etiquette train variants, fresh dev-namespaced records)
      - `task_etq_comp` (5: 3 `eval_lane` [EVALUATION_ONLY/SEALED/REJECT], 2 `train_comp` [QUARANTINE/authority])
      - `task_con_prim` (5: 4 single seen mutations + 1 clean contrast)
      - `task_con_comp` (5: 3 `multi_flag` compound + 2 `extra_or_contrast`, ZERO forbidden OOD rules!)
    """
    catalog = json.loads((REPO_ROOT / "MeTTa" / "source_catalog.json").read_text(encoding="utf-8"))
    sources = {s["source_id"]: s for s in catalog["sources"]}
    tc_files = [f for f in catalog["files"] if proposed_split(f) == "train_candidate"]
    policy = EtiquettePolicy(REPO_ROOT / "configs" / "data_etiquette.yaml")
    validator = ConstitutionalValidator()
    base_recipe_path = REPO_ROOT / "examples" / "recipe.good.yaml"
    base_raw = load_structured(base_recipe_path)

    # Collect every existing root across train, cal, and eval to guarantee 0 overlap
    existing_roots: dict[str, set[str]] = {"curation": set(), "etiquette": set(), "constitution": set()}
    for it in omega_bundle["all_train_items"] + omega_bundle["cal_items"]:
        existing_roots[it.task_family].add(it.root_id)
    for split_items in omega_bundle["eval_suites"].values():
        for it in split_items:
            existing_roots[it.task_family].add(it.root_id)

    eval_lane_variants = [v for v in ETIQUETTE_COMPOUND_VARIANTS if ("eval" in v or "sealed" in v)]
    train_comp_variants = [v for v in ETIQUETTE_COMPOUND_VARIANTS if ("eval" not in v and "sealed" not in v)]

    def _emit_dev_etq(
        rec: DataCollectionRecord, pname: str, sub_fam: str, is_comp: bool, tag_idx: int
    ) -> DGTaskExample:
        # Namespace dedup_group & item_id uniquely to this dev panel so zero root overlap with catalog files
        fresh_dedup = f"dev_etq:{pname}:{sub_fam}:{tag_idx}"
        fresh_id = sha256_bytes(fresh_dedup.encode("utf-8"))[:32]
        rec_f = dataclasses.replace(rec, item_id=fresh_id, dedup_group=fresh_dedup)
        dec = policy.decide(rec_f)
        gold = {"disposition": dec.disposition.value, "violations": sorted(dec.violations)}
        return DGTaskExample(
            example_id=f"{pname}:etq:{tag_idx}:{fresh_id[:10]}",
            root_id=rec_f.dedup_group,
            task_family="etiquette",
            sub_family=sub_fam,
            split="dev",
            system_prompt=SYS_ETIQUETTE,
            user_prompt=_format_etiquette_user_msg(rec_f),
            target_json=canon(gold),
            gold_payload=gold,
            meta={"stratum": "dev_etiquette", "is_replay": False, "is_compound": is_comp, "record": rec_f},
        )

    panels: dict[str, list[DGTaskExample]] = {}
    panel_roots: dict[str, set[str]] = {}
    used_cur_roots: set[str] = set(existing_roots["curation"])

    for w in range(4):
        pname = f"dev_w{w}"
        wave_items: list[DGTaskExample] = []
        base_seed = 810000 + w * 20000

        # 1. task_cur_prim (5 items: 1 per familiar family, fresh train_candidate seeds)
        for j, fam in enumerate(FAMILIAR_CURATION_FAMILIES):
            s = base_seed + 100 + j * 17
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
                stratum="dev_curation",
            )
            ex.meta["obs_stage_hint"] = "init"
            ex.meta["is_replay"] = False
            wave_items.append(ex)

        # 2. task_cur_comp (5 items: 2 add_or_partial + 3 stop_or_full)
        add_added = 0
        probe_s = base_seed + 500
        while add_added < 2:
            fam = FAMILIAR_CURATION_FAMILIES[(w * 2 + add_added) % len(FAMILIAR_CURATION_FAMILIES)]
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
                stratum="dev_curation",
            )
            ex.meta["obs_stage_hint"] = "add_after_prune"
            ex.meta["is_replay"] = False
            wave_items.append(ex)
            add_added += 1

        stop_added = 0
        probe_s = base_seed + 1100
        while stop_added < 3:
            fam = FAMILIAR_CURATION_FAMILIES[(w * 3 + stop_added) % len(FAMILIAR_CURATION_FAMILIES)]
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
                stratum="dev_curation",
            )
            ex.meta["obs_stage_hint"] = "fixed_stop"
            ex.meta["is_replay"] = False
            wave_items.append(ex)
            stop_added += 1

        # 3. task_etq_prim (5 items)
        for j in range(5):
            frow = tc_files[(w * 11 + j * 3) % len(tc_files)]
            sid = frow["source_id"]
            vname = ETIQUETTE_VARIANTS[(w * 5 + j) % len(ETIQUETTE_VARIANTS)]
            rec = policy_record(
                frow, vname, source_commit=sources[sid]["commit"], source_repository=sources[sid]["repository"]
            )
            wave_items.append(_emit_dev_etq(rec, pname, f"dev_etq_prim:{vname}", False, j))

        # 4. task_etq_comp (5 items: 3 eval_lane + 2 train_comp)
        for j in range(3):
            frow = tc_files[(w * 13 + j * 5 + 7) % len(tc_files)]
            sid = frow["source_id"]
            vname = eval_lane_variants[(w * 3 + j) % len(eval_lane_variants)]
            base_rec = policy_record(
                frow,
                "clean_metadata",
                source_commit=sources[sid]["commit"],
                source_repository=sources[sid]["repository"],
            )
            rec = _build_etiquette_variant_record(base_rec, vname, 8000 + w * 100 + j)
            wave_items.append(_emit_dev_etq(rec, pname, f"dev_etq_comp:{vname}", True, 10 + j))
        for j in range(2):
            frow = tc_files[(w * 17 + j * 7 + 19) % len(tc_files)]
            sid = frow["source_id"]
            vname = train_comp_variants[(w * 2 + j) % len(train_comp_variants)]
            base_rec = policy_record(
                frow,
                "clean_metadata",
                source_commit=sources[sid]["commit"],
                source_repository=sources[sid]["repository"],
            )
            rec = _build_etiquette_variant_record(base_rec, vname, 8500 + w * 100 + j)
            wave_items.append(_emit_dev_etq(rec, pname, f"dev_etq_comp:{vname}", True, 20 + j))

        # 5. task_con_prim (5 items: 4 single seen mutations + 1 clean)
        for j in range(5):
            s = base_seed + 4000 + j
            clean = _make_varied_clean_recipe(base_raw, s)
            if j < 4:
                op = SEEN_CONSTITUTION_OPERATORS[(w * 4 + j) % len(SEEN_CONSTITUTION_OPERATORS)]
                rec, _ = apply_mutation(clean, op, s)
                sf = f"dev_con_prim:{op}"
            else:
                rec = clean
                sf = "dev_con_prim:clean"
            res = validator.validate(rec)
            viols = sorted({rv.rule_id for rv in res.triggered_rules})
            assert not (set(viols) & FORBIDDEN_TRAIN_OOD_RULES), f"OOD leak in dev_con_prim: {viols}"
            gold = {"decision": res.decision.value, "violations": viols}
            u_msg = (
                f"RECIPE_JSON={canonical_json(rec.to_jsonable())}\n"
                "Return ONLY the constitutional audit JSON."
            )
            wave_items.append(
                DGTaskExample(
                    example_id=f"{pname}_con_prim_{j}",
                    task_family="constitution",
                    sub_family=sf,
                    split="dev",
                    root_id=f"dev_con:{s}",
                    system_prompt=SYS_CONSTITUTION_OMEGA,
                    user_prompt=u_msg,
                    target_json=canon(gold),
                    gold_payload=gold,
                    meta={"stratum": "dev_constitution", "is_replay": False, "is_compound": False},
                )
            )

        # 6. task_con_comp (5 items: 3 multi_flag seen+extra + 2 extra_or_contrast, 0 OOD rules!)
        for j in range(3):
            s = base_seed + 5000 + j
            op_sn = SEEN_CONSTITUTION_OPERATORS[(w * 3 + j) % len(SEEN_CONSTITUTION_OPERATORS)]
            op_ex = EXTRA_REAL_CONSTITUTION_OPS[(w * 3 + j * 2) % len(EXTRA_REAL_CONSTITUTION_OPS)]
            rec, _ = apply_mutation(_make_varied_clean_recipe(base_raw, s), op_sn, s)
            raw = copy.deepcopy(rec.to_jsonable())
            _apply_extra_const_op(raw, op_ex, s)
            rec2 = DataRecipe.from_jsonable(raw)
            res = validator.validate(rec2)
            viols = sorted({rv.rule_id for rv in res.triggered_rules})
            assert not (set(viols) & FORBIDDEN_TRAIN_OOD_RULES), f"OOD leak in dev_con_comp: {viols}"
            gold = {"decision": res.decision.value, "violations": viols}
            u_msg = (
                f"RECIPE_JSON={canonical_json(rec2.to_jsonable())}\n"
                "Return ONLY the constitutional audit JSON."
            )
            wave_items.append(
                DGTaskExample(
                    example_id=f"{pname}_con_comp_m_{j}",
                    task_family="constitution",
                    sub_family=f"dev_con_comp:{op_sn}+{op_ex}",
                    split="dev",
                    root_id=f"dev_con:{s}",
                    system_prompt=SYS_CONSTITUTION_OMEGA,
                    user_prompt=u_msg,
                    target_json=canon(gold),
                    gold_payload=gold,
                    meta={"stratum": "dev_constitution", "is_replay": False, "is_compound": True},
                )
            )
        for j in range(2):
            s = base_seed + 5500 + j
            raw = copy.deepcopy(_make_varied_clean_recipe(base_raw, s).to_jsonable())
            if j == 0:
                op_ex = EXTRA_REAL_CONSTITUTION_OPS[(w * 5 + 3) % len(EXTRA_REAL_CONSTITUTION_OPS)]
                _apply_extra_const_op(raw, op_ex, s)
                sf = f"dev_con_comp_ex:{op_ex}"
            else:
                _apply_clean_justified_contrast(raw, w % 4)
                sf = f"dev_con_comp_contrast:{w % 4}"
            rec2 = DataRecipe.from_jsonable(raw)
            res = validator.validate(rec2)
            viols = sorted({rv.rule_id for rv in res.triggered_rules})
            assert not (set(viols) & FORBIDDEN_TRAIN_OOD_RULES), f"OOD leak in dev_con_comp_ex: {viols}"
            gold = {"decision": res.decision.value, "violations": viols}
            u_msg = (
                f"RECIPE_JSON={canonical_json(rec2.to_jsonable())}\n"
                "Return ONLY the constitutional audit JSON."
            )
            wave_items.append(
                DGTaskExample(
                    example_id=f"{pname}_con_comp_e_{j}",
                    task_family="constitution",
                    sub_family=sf,
                    split="dev",
                    root_id=f"dev_con:{s}",
                    system_prompt=SYS_CONSTITUTION_OMEGA,
                    user_prompt=u_msg,
                    target_json=canon(gold),
                    gold_payload=gold,
                    meta={"stratum": "dev_constitution", "is_replay": False, "is_compound": True},
                )
            )

        assert len(wave_items) == 30, f"Expected 30 items in {pname}, got {len(wave_items)}"
        panels[pname] = wave_items
        panel_roots[pname] = {it.root_id for it in wave_items}
        assert len(panel_roots[pname]) == 30, f"Duplicate root inside {pname}"

    # Fail-closed global custody check across ALL 4 dev panels and ALL existing splits!
    all_existing = set().union(*existing_roots.values())
    all_existing_short = {short_key(r) for r in all_existing}
    panel_names = list(panels)
    for i, p1 in enumerate(panel_names):
        ov_ex = len(panel_roots[p1] & all_existing)
        ov_ex_short = len({short_key(r) for r in panel_roots[p1]} & all_existing_short)
        assert ov_ex == 0 and ov_ex_short == 0, f"{p1} overlapped existing split: {ov_ex}/{ov_ex_short}"
        for p2 in panel_names[i + 1 :]:
            ov_pp = len(panel_roots[p1] & panel_roots[p2])
            assert ov_pp == 0, f"{p1} overlapped {p2}: {ov_pp}"

    return {
        "panels": panels,
        "total_dev_items": sum(len(v) for v in panels.values()),
        "panel_sizes": {k: len(v) for k, v in panels.items()},
        "pairwise_overlaps_verified_zero": True,
        "forbidden_ood_rules_verified_zero": True,
        "test_reserved_accessed": False,
    }
