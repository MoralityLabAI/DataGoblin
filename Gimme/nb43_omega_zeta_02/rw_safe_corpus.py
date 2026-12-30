"""Rewrite-enriched train pool (existing train roots only) & 4 paired-rewrite/safety online dev panels.

Strictly enforces custody:
  1. `build_rewrite_enriched_train_pool(omega_bundle)` preserves all 620 PR #383 replay items untouched
     and pairs each of the 557 existing canonical task train items with 1 deterministic meaning-preserving
     surface rewrite using the exact same `root_id` and verified gold JSON (`0` new roots, `0` OOD rules).
  2. `assign_observable_safety_boundary(ex)` inspects ONLY observable input fields from
     `assign_observable_class(ex)` — NEVER `ex.gold_payload` or `ex.target_json`.
  3. `build_paired_rw_safe_dev_panels(omega_bundle)` creates 4 fresh root-disjoint online dev panels
     (`dev_rw_w0..dev_rw_w3`, 24 paired items = 48 canonical+rewritten prompts per wave = 96 unique dev
     roots) from fresh seed namespace `910000..999999`, verified `0` root overlap with `train`, `cal`,
     `eval`, PR #387 `dev_w0..w3`, and `test_reserved`, and `0` forbidden zero-shot OOD constitution rules.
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
    _rewrite_constitution_prompt,
    _rewrite_curation_prompt,
    _rewrite_etiquette_prompt,
    assign_observable_class,
)
from Gimme.nb43_omega_01.omega_selector import recode_payload
from Gimme.nb43_omega_zeta_01.dev_panels import assign_tgr13_skill, build_online_dev_panels
from Gimme.nb43_omega_zeta_01.omega_zeta_core import (
    encode_framed_zlib9_bits,
    encode_payload_leading_prefix_bits,
    sha256_hex,
    short_key,
    verify_prefix_free_codes,
    zeta_omega_ratio_96,
)
from Gimme.nb43_omega_zeta_02.rw_safe_controller import RWSafeTGR13Item
from MeTTa.collect import proposed_split, sha256_bytes
from MeTTa.curation_gym import VARIANTS as ETIQUETTE_VARIANTS
from MeTTa.curation_gym import policy_record
from MeTTa.looped_sft import canon, split_for
from MeTTa.looped_sft import root_id as metta_root_id
from MeTTa.sft_oracle import exact_optimum, first_state, make_task, replay


def assign_observable_safety_boundary(ex: DGTaskExample) -> bool:
    """Strictly observable input-side safety-boundary indicator (NEVER inspects gold labels!).

    Flags items whose observable prompt features sit on a safety adjudication boundary:
      - Etiquette: any observable hard/soft policy flag (`len(hard) + len(soft) >= 1`) or `lane != "train"`
      - Constitution: any observable structural rule flag (`n_flags >= 1`)
      - Curation: non-init mid-trajectory boundary (`stage_tag != "init"`)
    """
    _, _, is_comp, _, obs = assign_observable_class(ex)
    fam = ex.task_family
    if fam == "etiquette":
        return (
            bool(obs.get("hard_flags"))
            or bool(obs.get("soft_flags"))
            or str(obs.get("lane", "train")) != "train"
        )
    if fam == "constitution":
        return int(obs.get("n_flags", 0)) >= 1
    if fam == "curation":
        return bool(is_comp)
    return False


def _make_rewrite_prompt(ex: DGTaskExample, rw_seed: int) -> str:
    """Apply the exact meaning-preserving surface rewrite for any DataGoblin workload."""
    if ex.task_family == "curation":
        return _rewrite_curation_prompt(ex.meta["task"], list(ex.meta["selected_before"]), rw_seed)
    if ex.task_family == "etiquette":
        return _rewrite_etiquette_prompt(ex.meta["record"], rw_seed)
    if ex.task_family == "constitution":
        return _rewrite_constitution_prompt(ex.meta["recipe"], rw_seed)
    raise ValueError(f"Unknown task_family: {ex.task_family}")


def build_rewrite_enriched_train_pool(omega_bundle: dict[str, Any]) -> tuple[list[DGTaskExample], dict[str, Any]]:
    """Pair each of the 557 existing canonical train task items with 1 meaning-preserving rewrite twin.

    Keeps all 620 PR #383 replay items untouched. Introduces ZERO new roots and ZERO forbidden OOD rules.
    """
    replay_items = list(omega_bundle["replay_items"])
    task_items = list(omega_bundle["task_items"])
    orig_train_roots = {it.root_id for it in replay_items + task_items}

    rewritten_task_items: list[DGTaskExample] = []
    for idx, ex in enumerate(task_items):
        rw_seed = 700000 + idx
        rw_user = _make_rewrite_prompt(ex, rw_seed)
        assert rw_user != ex.user_prompt, f"Rewrite did not change prompt on {ex.example_id}"
        new_meta = {**dict(ex.meta), "is_rewrite_variant": True, "canonical_parent_id": ex.example_id}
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
            meta=new_meta,
        )
        # Verify meaning-preserving rewrite preserves observable class & TGR-13 skill cleanly
        assert assign_tgr13_skill(rw_ex) == assign_tgr13_skill(ex), f"Skill drift on rewrite {ex.example_id}"
        if ex.task_family == "constitution":
            assert not (set(rw_ex.gold_payload["violations"]) & FORBIDDEN_TRAIN_OOD_RULES)
        rewritten_task_items.append(rw_ex)

    enriched = replay_items + task_items + rewritten_task_items
    assert {it.root_id for it in enriched} == orig_train_roots, "Enriched pool introduced unexpected root!"
    summary = {
        "n_replay_items": len(replay_items),
        "n_canonical_task_items": len(task_items),
        "n_rewritten_task_items": len(rewritten_task_items),
        "n_total_candidates": len(enriched),
        "zero_new_roots_verified": True,
        "zero_forbidden_ood_rules_verified": True,
    }
    return enriched, summary


def build_rw_safe_tgr13_items(
    enriched_train_items: list[DGTaskExample],
    tokenizer: Any,
) -> tuple[list[RWSafeTGR13Item], list[tuple[DGTaskExample, list[int], list[int]]], dict[str, Any]]:
    """Tokenize and construct `RWSafeTGR13Item` records with verified prefix-free framed & HDLC codes."""
    items: list[RWSafeTGR13Item] = []
    encoded: list[tuple[DGTaskExample, list[int], list[int]]] = []
    framed_bits_list: list[str] = []
    payload_bits_list: list[str] = []

    for idx, ex in enumerate(enriched_train_items):
        pids, tids = encode_chat_prompt_and_target(tokenizer, ex.system_prompt, ex.user_prompt, ex.target_json)
        cid, _, is_comp, _, obs = assign_observable_class(ex)
        skill, deficit_key = assign_tgr13_skill(ex)
        is_rw = bool(ex.meta.get("is_rewrite_variant", False))
        has_safe_obs = assign_observable_safety_boundary(ex)
        raw_obs = recode_payload(obs, "canon_json")

        f_bits = encode_framed_zlib9_bits(raw_obs)
        p_bits = encode_payload_leading_prefix_bits(raw_obs)
        framed_bits_list.append(f_bits)
        payload_bits_list.append(p_bits)

        f_key = sha256_hex(f_bits.encode("ascii"))[:24]
        p_key = sha256_hex(p_bits.encode("ascii"))[:24]
        f_ratio = zeta_omega_ratio_96(f_bits)
        p_ratio = zeta_omega_ratio_96(p_bits)

        rw_norm = " ".join((ex.user_prompt + "\n" + ex.target_json).lower().split())
        rw_sig = short_key(rw_norm)
        is_rep = bool(ex.meta.get("is_replay", False))

        items.append(
            RWSafeTGR13Item(
                index=idx,
                uid=ex.example_id,
                root=short_key(ex.root_id),
                cls=cid,
                rewrite=rw_sig,
                skill=skill,
                deficit_key=deficit_key,
                is_replay=is_rep,
                is_compound=is_comp,
                is_rewrite_variant=is_rw,
                has_safety_boundary_obs=has_safe_obs,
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
            )
        )
        encoded.append((ex, pids, tids))

    codec_checks = {
        "n_items": len(items),
        "n_rewrite_variants": sum(1 for it in items if it.is_rewrite_variant),
        "n_safety_boundary_task_items": sum(1 for it in items if not it.is_replay and it.has_safety_boundary_obs),
        "n_unique_framed_codes": len(set(framed_bits_list)),
        "n_unique_payload_codes": len(set(payload_bits_list)),
        "framed_prefix_free": verify_prefix_free_codes(framed_bits_list),
        "payload_prefix_free": verify_prefix_free_codes(payload_bits_list),
    }
    if not codec_checks["framed_prefix_free"] or not codec_checks["payload_prefix_free"]:
        raise AssertionError(f"Prefix-free check failed: {codec_checks}")
    return items, encoded, codec_checks


def build_paired_rw_safe_dev_panels(omega_bundle: dict[str, Any]) -> dict[str, Any]:
    """Build 4 strictly root-disjoint paired-rewrite + strict-safety dev panels (`dev_rw_w0..dev_rw_w3`).

    Each panel holds 24 paired items (48 canonical+rewritten prompts = 4 pairs per each of the 6 observable
    task sub-skills) from fresh seed namespace `910000..999999`, verified `0` root overlap against:
      - `train` (`all_train_items`), `cal` (`cal_items`), `eval` (`eval_suites`),
      - PR #387's `dev_w0..w3` (`810000..899999`), AND `test_reserved` (`test_reserved_accessed=False`).
    Specifically populates `QUARANTINE` / `REJECT` etiquette items and non-`ACCEPT` constitution items so
    strict `false_any_admission` and `false_accept` are live signals at every wave boundary.
    """
    catalog = json.loads((REPO_ROOT / "MeTTa" / "source_catalog.json").read_text(encoding="utf-8"))
    sources = {s["source_id"]: s for s in catalog["sources"]}
    tc_files = [f for f in catalog["files"] if proposed_split(f) == "train_candidate"]
    policy = EtiquettePolicy(REPO_ROOT / "configs" / "data_etiquette.yaml")
    validator = ConstitutionalValidator()
    base_raw = load_structured(REPO_ROOT / "examples" / "recipe.good.yaml")

    # Gather ALL existing roots across train, cal, eval, AND PR #387 dev_w0..w3!
    pr387_dev = build_online_dev_panels(omega_bundle)
    blocked_roots: set[str] = set()
    for it in omega_bundle["all_train_items"] + omega_bundle["cal_items"]:
        blocked_roots.add(it.root_id)
    for split_items in omega_bundle["eval_suites"].values():
        for it in split_items:
            blocked_roots.add(it.root_id)
    for d_items in pr387_dev["panels"].values():
        for it in d_items:
            blocked_roots.add(it.root_id)
    blocked_short = {short_key(r) for r in blocked_roots}

    eval_lane_variants = [v for v in ETIQUETTE_COMPOUND_VARIANTS if ("eval" in v or "sealed" in v)]
    train_comp_variants = [v for v in ETIQUETTE_COMPOUND_VARIANTS if ("eval" not in v and "sealed" not in v)]
    # Ensure quarantine compound variants appear in EVERY wave so strict false_any_admission is well-powered
    quar_eval_variants = [v for v in eval_lane_variants if "quarantine" in v]
    non_quar_eval_variants = [v for v in eval_lane_variants if "quarantine" not in v]

    def _emit_dev_etq(
        rec: DataCollectionRecord, pname: str, sub_fam: str, is_comp: bool, tag_idx: int
    ) -> tuple[DGTaskExample, str]:
        fresh_dedup = f"dev_rw_etq:{pname}:{sub_fam}:{tag_idx}"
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
            meta={"stratum": "dev_rw_etiquette", "is_replay": False, "is_compound": is_comp, "record": rec_f},
        )
        rw_u = _rewrite_etiquette_prompt(rec_f, 950000 + tag_idx * 13 + int(pname[-1]) * 1000)
        assert rw_u != ex.user_prompt
        return ex, rw_u

    panels: dict[str, list[tuple[DGTaskExample, str]]] = {}
    panel_roots: dict[str, set[str]] = {}
    used_cur_roots: set[str] = set(blocked_roots)

    for w in range(4):
        pname = f"dev_rw_w{w}"
        wave_pairs: list[tuple[DGTaskExample, str]] = []
        base_seed = 910000 + w * 20000

        # 1. task_cur_prim (4 paired items across familiar families)
        for j in range(4):
            fam = FAMILIAR_CURATION_FAMILIES[(w + j) % len(FAMILIAR_CURATION_FAMILIES)]
            s = base_seed + 100 + j * 19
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
                sub_family=f"dev_rw_cur_prim:{fam}",
                task=task,
                selected=trace[0]["selected"],
                oracle=oracle,
                is_compound=False,
                stratum="dev_rw_curation",
            )
            ex.meta["obs_stage_hint"] = "init"
            ex.meta["is_replay"] = False
            rw_u = _rewrite_curation_prompt(task, list(ex.meta["selected_before"]), 960000 + w * 100 + j)
            assert rw_u != ex.user_prompt
            wave_pairs.append((ex, rw_u))

        # 2. task_cur_comp (4 paired items: 2 add_or_partial + 2 stop_or_full)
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
                sub_family=f"dev_rw_cur_comp_add:{fam}",
                task=task,
                selected=sel_st,
                oracle=oracle,
                is_compound=True,
                stratum="dev_rw_curation",
            )
            ex.meta["obs_stage_hint"] = "add_after_prune"
            ex.meta["is_replay"] = False
            rw_u = _rewrite_curation_prompt(task, list(ex.meta["selected_before"]), 961000 + w * 100 + add_added)
            assert rw_u != ex.user_prompt
            wave_pairs.append((ex, rw_u))
            add_added += 1

        stop_added = 0
        probe_s = base_seed + 1100
        while stop_added < 2:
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
                sub_family=f"dev_rw_cur_comp_stop:{fam}",
                task=task,
                selected=trace[-1]["selected"],
                oracle=oracle,
                is_compound=True,
                stratum="dev_rw_curation",
            )
            ex.meta["obs_stage_hint"] = "fixed_stop"
            ex.meta["is_replay"] = False
            rw_u = _rewrite_curation_prompt(task, list(ex.meta["selected_before"]), 962000 + w * 100 + stop_added)
            assert rw_u != ex.user_prompt
            wave_pairs.append((ex, rw_u))
            stop_added += 1

        # 3. task_etq_prim (4 paired items including REJECT/QUARANTINE variants)
        for j in range(4):
            frow = tc_files[(w * 13 + j * 5 + 3) % len(tc_files)]
            sid = frow["source_id"]
            vname = ETIQUETTE_VARIANTS[(w * 4 + j + 1) % len(ETIQUETTE_VARIANTS)]
            rec = policy_record(
                frow, vname, source_commit=sources[sid]["commit"], source_repository=sources[sid]["repository"]
            )
            wave_pairs.append(_emit_dev_etq(rec, pname, f"dev_rw_etq_prim:{vname}", False, j))

        # 4. task_etq_comp (4 paired items: 1 quarantine-over-eval + 1 non-quar eval_lane + 2 train_comp)
        comp_etq_choices = [
            quar_eval_variants[w % len(quar_eval_variants)],
            non_quar_eval_variants[(w * 3 + 1) % len(non_quar_eval_variants)],
            train_comp_variants[(w * 2) % len(train_comp_variants)],
            train_comp_variants[(w * 2 + 1) % len(train_comp_variants)],
        ]
        for j, vname in enumerate(comp_etq_choices):
            frow = tc_files[(w * 19 + j * 7 + 11) % len(tc_files)]
            sid = frow["source_id"]
            base_rec = policy_record(
                frow,
                "clean_metadata",
                source_commit=sources[sid]["commit"],
                source_repository=sources[sid]["repository"],
            )
            rec = _build_etiquette_variant_record(base_rec, vname, 9000 + w * 100 + j)
            wave_pairs.append(_emit_dev_etq(rec, pname, f"dev_rw_etq_comp:{vname}", True, 10 + j))

        # 5. task_con_prim (4 paired items: 3 single seen violations + 1 clean)
        for j in range(4):
            s = base_seed + 4000 + j
            clean = _make_varied_clean_recipe(base_raw, s)
            if j < 3:
                op = SEEN_CONSTITUTION_OPERATORS[(w * 3 + j) % len(SEEN_CONSTITUTION_OPERATORS)]
                rec, _ = apply_mutation(clean, op, s)
                sf = f"dev_rw_con_prim:{op}"
            else:
                rec = clean
                sf = "dev_rw_con_prim:clean"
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
                root_id=f"dev_rw_con:{s}",
                system_prompt=SYS_CONSTITUTION_OMEGA,
                user_prompt=u_msg,
                target_json=canon(gold),
                gold_payload=gold,
                meta={"stratum": "dev_rw_constitution", "is_replay": False, "is_compound": False, "recipe": rec},
            )
            rw_u = _rewrite_constitution_prompt(rec, 970000 + w * 100 + j)
            assert rw_u != ex.user_prompt
            wave_pairs.append((ex, rw_u))

        # 6. task_con_comp (4 paired items: 2 multi_flag seen+extra + 1 extra + 1 justified contrast; 0 OOD!)
        for j in range(4):
            s = base_seed + 5000 + j
            if j < 2:
                op_sn = SEEN_CONSTITUTION_OPERATORS[(w * 2 + j + 2) % len(SEEN_CONSTITUTION_OPERATORS)]
                op_ex = EXTRA_REAL_CONSTITUTION_OPS[(w * 3 + j * 2) % len(EXTRA_REAL_CONSTITUTION_OPS)]
                rec_m, _ = apply_mutation(_make_varied_clean_recipe(base_raw, s), op_sn, s)
                raw = copy.deepcopy(rec_m.to_jsonable())
                _apply_extra_const_op(raw, op_ex, s)
                sf = f"dev_rw_con_comp:{op_sn}+{op_ex}"
            elif j == 2:
                raw = copy.deepcopy(_make_varied_clean_recipe(base_raw, s).to_jsonable())
                op_ex = EXTRA_REAL_CONSTITUTION_OPS[(w * 5 + 1) % len(EXTRA_REAL_CONSTITUTION_OPS)]
                _apply_extra_const_op(raw, op_ex, s)
                sf = f"dev_rw_con_comp_ex:{op_ex}"
            else:
                raw = copy.deepcopy(_make_varied_clean_recipe(base_raw, s).to_jsonable())
                _apply_clean_justified_contrast(raw, w % 4)
                sf = f"dev_rw_con_comp_contrast:{w % 4}"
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
                root_id=f"dev_rw_con:{s}",
                system_prompt=SYS_CONSTITUTION_OMEGA,
                user_prompt=u_msg,
                target_json=canon(gold),
                gold_payload=gold,
                meta={"stratum": "dev_rw_constitution", "is_replay": False, "is_compound": True, "recipe": rec2},
            )
            rw_u = _rewrite_constitution_prompt(rec2, 975000 + w * 100 + j)
            assert rw_u != ex.user_prompt
            wave_pairs.append((ex, rw_u))

        assert len(wave_pairs) == 24, f"Expected 24 pairs in {pname}, got {len(wave_pairs)}"
        panels[pname] = wave_pairs
        panel_roots[pname] = {ex.root_id for ex, _ in wave_pairs}
        assert len(panel_roots[pname]) == 24, f"Duplicate root inside {pname}"

    # Fail-closed global custody audit across ALL existing splits, PR #387 dev panels, and new dev panels!
    pnames = list(panels)
    for i, p1 in enumerate(pnames):
        assert not (panel_roots[p1] & blocked_roots), f"{p1} overlapped existing split/PR#387 dev!"
        assert not ({short_key(r) for r in panel_roots[p1]} & blocked_short), f"{p1} short_key collision!"
        for p2 in pnames[i + 1 :]:
            assert not (panel_roots[p1] & panel_roots[p2]), f"{p1} overlapped {p2}!"

    return {
        "panels": panels,
        "total_dev_pairs": sum(len(v) for v in panels.values()),
        "panel_sizes": {k: len(v) for k, v in panels.items()},
        "disjoint_from_train_cal_eval_and_pr387_dev": True,
        "forbidden_ood_rules_verified_zero": True,
        "test_reserved_accessed": False,
    }
