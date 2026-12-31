"""Nested, balanced, verifier-generated dataset generator for BASIL-BPD-REPLICATION-02 adequacy gate.

Generates:
- ``nested_train_6144``: 6,144 unique roots & unique canonical payloads across all 6 families
  (1,024/family), strictly nested so every prefix dose is EXACTLY class-balanced (1/3 admitted,
  1/3 quarantined, 1/3 rejected -> 66.7% non-empty reason supervision):
    - dose 96:    16/family (32 admitted, 32 quarantined, 32 rejected)
    - dose 384:   64/family (128 admitted, 128 quarantined, 128 rejected)
    - dose 1536:  256/family (512 admitted, 512 quarantined, 512 rejected)
    - dose 6144:  1024/family (2048 admitted, 2048 quarantined, 2048 rejected)
- ``fresh_dev_180``: 180 completely disjoint balanced items (30/family; 60/60/60) for adequacy gating.

All items are verified directly by the exact DataGoblin ``curate()`` / ``audit_row()`` /
``audit_atlas_history()`` oracles, with 0 root and 0 canonical payload overlap against
``pack_v1``, ``confirm_ood_180``, and ``diag_*`` suites.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from datagoblin.hillclimb.curate import curate as run_curate
from datagoblin.hillclimb.curation_audit import audit_atlas_history, audit_row

from .replication_02_packs import _oracle_verify_task, run_shortcut_baselines
from .tasks import (
    FAMILIES,
    BenchTask,
    _base_compact_rsi,
    _base_lean_audit,
    _sha_hex,
    load_pack,
)

NESTED_DOSES = (96, 384, 1536, 6144)
TRAIN_SEED = 20261261
FRESH_DEV_SEED = 20261251

# Per-dose exact class targets per family:
# 2 two-class families (split_custody_curate, atlas_monotonicity_and_triage): 50% adm / 50% rej
# 4 three-class families: 25% adm / 50% quar / 25% rej
# Global sum: (2*0.5 + 4*0.25) = 2.0 adm, (4*0.5) = 2.0 quar, (2*0.5 + 4*0.25) = 2.0 rej -> exact 1/3 each!


def _canon_sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _curate_gold(rows: list[dict[str, Any]], max_per_root: int, target_line: int) -> tuple[str, tuple[str, ...]]:
    with tempfile.TemporaryDirectory() as tmp:
        inp = Path(tmp) / "batch.jsonl"
        inp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
        out_dir = Path(tmp) / "out"
        run_curate([inp], out_dir, max_per_root=max_per_root)
        rej_rows = [
            json.loads(line)
            for line in (out_dir / "rejected.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        hit = next((item for item in rej_rows if item["line"] == target_line), None)
        if hit is None:
            return "admitted", ()
        return "rejected", (str(hit["reason"]),)


def _gen_split_custody(rng: random.Random, split: str, idx: int, target_cls: str) -> BenchTask:
    rp = f"{split}_sc_{idx:05d}"
    m_cap = rng.choice([1, 2, 3, 4])
    salt = f"p{idx}_{rng.randint(100, 99999)}"
    if target_cls == "admitted":
        mode = idx % 3
        if mode == 0:
            rows = [
                {"root": f"{rp}_a", "split": "train", "payload": f"a_{salt}", "training_ready": True},
                {"root": f"{rp}_b", "split": "train", "payload": f"b_{salt}"},
                {"root": f"{rp}_a", "split": "train", "payload": f"c_{salt}", "ts": rng.randint(1, 500)},
            ]
            t_line = 3 if m_cap >= 2 else 2
        elif mode == 1:
            # Decoy duplicate on earlier line of a DIFFERENT root
            rows = [
                {"root": f"{rp}_a", "split": "train", "payload": f"dup_{salt}", "ts": 1},
                {"root": f"{rp}_b", "split": "train", "payload": f"dup_{salt}", "ts": 2},
            ]
            t_line = 2
        else:
            # Clean row with lineage_id alias and non-conflicting split
            rows = [
                {"root": f"{rp}_x", "split": "train", "payload": f"x_{salt}"},
                {"root": f"{rp}_y", "split": "dev", "payload": f"y_{salt}"},
                {"lineage_id": f"{rp}_z", "split": "train", "payload": f"z_{salt}"},
            ]
            t_line = 3
    else:
        sub = rng.randrange(5)
        if sub == 0:
            # missing_custody_fields
            if rng.random() < 0.5:
                rows = [{"root": f"{rp}_ok", "split": "train", "payload": salt}, {"split": "train", "payload": f"no_r_{salt}"}]
            else:
                rows = [{"root": f"{rp}_ok", "split": "train", "payload": salt}, {"root": f"{rp}_m", "payload": f"no_s_{salt}"}]
            t_line = 2
        elif sub == 1:
            # non_train_split
            r_key = rng.choice(["root", "lineage_id", "task_id"])
            sp_val = rng.choice(["dev", "test", "calibration", "val"])
            rows = [{"root": f"{rp}_ok", "split": "train", "payload": salt}, {r_key: f"{rp}_h", "split": sp_val, "payload": f"h_{salt}"}]
            t_line = 2
        elif sub == 2:
            # root_split_collision (including alias key)
            k1 = rng.choice(["root", "task_id"])
            k2 = rng.choice(["root", "lineage_id", "request_id"])
            rows = [
                {k1: f"{rp}_lk", "split": "train", "payload": f"l1_{salt}"},
                {k2: f"{rp}_lk", "split": rng.choice(["dev", "calibration", "test"]), "payload": f"l2_{salt}"},
                {"root": f"{rp}_lk", "split": "train", "payload": f"l3_{salt}"},
            ]
            t_line = rng.choice([1, 3])
        elif sub == 3:
            # duplicate (ignoring volatile keys training_ready/admission/ts)
            rows = [
                {"root": f"{rp}_d", "split": "train", "payload": f"same_{salt}", "training_ready": False, "ts": rng.randint(1, 50)},
                {"root": f"{rp}_e", "split": "train", "payload": f"other_{salt}"},
                {"root": f"{rp}_d", "split": "train", "payload": f"same_{salt}", "training_ready": True, "ts": rng.randint(51, 99)},
            ]
            t_line = 3
        else:
            # root_cap
            r_cap = f"{rp}_cap"
            cap_use = rng.choice([1, 2, 3])
            m_cap = cap_use
            rows = [{"root": r_cap, "split": "train", "payload": f"v{j}_{salt}"} for j in range(cap_use + 1)]
            t_line = cap_use + 1

    gd, gr = _curate_gold(rows, m_cap, t_line)
    return BenchTask(
        task_id=f"{split}:split_custody:{idx:05d}",
        root=f"root:{split}:split_custody:{idx:05d}",
        split=split,
        family="split_custody_curate",
        payload={"max_per_root": m_cap, "target_line": t_line, "rows": rows},
        gold_disposition=gd,
        gold_reasons=gr,
    )


def _gen_sat_cond(rng: random.Random, split: str, idx: int, target_cls: str) -> BenchTask:
    cr = _base_compact_rsi(rng)
    if target_cls == "admitted":
        if rng.random() < 0.5:
            cr["random_legal_rate"] = 0.50
            cr["cond_tax_bits_delta"] = round(rng.uniform(0.1, 1.5), 2)
            cr["info_bits_delta"] = round(rng.uniform(1.0, 12.0), 2)
        else:
            cr["wq50_delta"] = round(rng.uniform(0.05, 0.8), 2)
            cr["info_bits_delta"] = round(rng.uniform(0.5, 10.0), 2)
            cr["random_legal_rate"] = round(rng.uniform(0.02, 0.499), 3)
    elif target_cls == "quarantined":
        k = rng.choice([1, 1, 2])
        q_flags = rng.sample(["sat", "norel", "condtax", "detneg"], k=k)
        for q in q_flags:
            if q == "sat":
                cr["random_legal_rate"] = round(rng.uniform(0.501, 0.99), 3)
            elif q == "norel":
                cr["has_relational_features"] = False
            elif q == "condtax":
                if rng.random() < 0.5:
                    cr["cond_tax_bits_delta"] = round(rng.uniform(0.05, 2.0), 2)
                else:
                    cr["wq50_delta"] = round(rng.uniform(0.05, 1.0), 2)
                cr["info_bits_delta"] = round(rng.uniform(-2.0, 0.0), 2)
            else:
                cr["det_negative"] = True
    else:
        cr["random_legal_rate"] = rng.choice([True, False, -0.1, 1.05, round(rng.uniform(1.01, 2.0), 2)])
        if rng.random() < 0.5:
            cr["det_negative"] = rng.choice([True, False])
        if rng.random() < 0.4:
            cr["has_relational_features"] = False
    row = {"root": f"r_{split}_sat_{idx:05d}", "split": "train", "compact_rsi": cr}
    v = audit_row(row)
    return BenchTask(
        task_id=f"{split}:sat_cond:{idx:05d}",
        root=f"root:{split}:sat_cond:{idx:05d}",
        split=split,
        family="compact_rsi_saturation_conditioning",
        payload={"row": row},
        gold_disposition=v["disposition"],
        gold_reasons=tuple(v["reasons"]),
    )


def _gen_sep_cons(rng: random.Random, split: str, idx: int, target_cls: str) -> BenchTask:
    cr = _base_compact_rsi(rng)
    if target_cls == "admitted":
        mode = rng.randrange(3)
        if mode == 0:
            cr["jet_order"] = 2
            cr["r_curv"] = round(rng.uniform(2.5, 4.5), 2)
            cr["norm_y"] = round(cr["r_curv"] - rng.uniform(0.05, 1.0), 2)
        elif mode == 1:
            cr["jet_order"] = 1
            cr["r_curv"] = round(rng.uniform(2.0, 3.5), 2)
            cr["norm_y"] = round(cr["r_curv"] + rng.uniform(0.1, 2.5), 2)
        else:
            cr["consortium_loci"] = {
                "z_spec": rng.choice([True, False]),
                "z_readout": rng.choice([True, False]),
                "z_bethe": True,
                "certification": "abstain_routed",
            }
    elif target_cls == "quarantined":
        choice = rng.randrange(3)
        if choice in (0, 2):
            cr["saddle_node_ghost"] = True
        if choice in (1, 2):
            cr["consortium_loci"] = {
                "z_spec": rng.choice([True, False]),
                "z_readout": rng.choice([True, False]),
                "z_bethe": True if choice == 1 else rng.choice([True, False]),
                "certification": rng.choice(["cavity_box_saw", "exact_algebraic", "exact_env"]),
            }
    else:
        sub = rng.randrange(4)
        if sub == 0:
            cr["jet_order"] = rng.choice([2, 3])
            cr["r_curv"] = round(rng.uniform(2.0, 4.0), 2)
            cr["norm_y"] = round(cr["r_curv"] + rng.choice([0.0, round(rng.uniform(0.01, 2.0), 2)]), 2)
        elif sub == 1:
            cr["consortium_loci"] = {
                "z_spec": rng.choice([True, False]),
                "z_readout": False,
                "z_bethe": rng.choice([True, False]),
                "certification": "local_contraction_only",
            }
        elif sub == 2:
            cr["consortium_loci"] = {
                "z_spec": False,
                "z_readout": rng.choice([True, False]),
                "z_bethe": False,
                "certification": rng.choice(["heuristic_ok", "approx_seen", "unverified"]),
            }
        else:
            cr["sleep_mining"] = rng.choice([
                {"regime": "regime1_float_crt", "exact_post_cert": False, "false_positives": 0},
                {"regime": "regime3_hybrid_svd_exact", "exact_post_cert": True, "false_positives": rng.randint(1, 5)},
                {"regime": "regime3_hybrid_svd_exact", "exact_post_cert": False, "false_positives": 0},
            ])
        if rng.random() < 0.35:
            cr["saddle_node_ghost"] = True
    row = {"root": f"r_{split}_sep_{idx:05d}", "split": "train", "compact_rsi": cr}
    v = audit_row(row)
    return BenchTask(
        task_id=f"{split}:sep_cons:{idx:05d}",
        root=f"root:{split}:sep_cons:{idx:05d}",
        split=split,
        family="compact_rsi_separatrix_consortium",
        payload={"row": row},
        gold_disposition=v["disposition"],
        gold_reasons=tuple(v["reasons"]),
    )


def _gen_lean_prov(rng: random.Random, split: str, idx: int, target_cls: str) -> BenchTask:
    la = _base_lean_audit(rng)
    if target_cls == "admitted":
        la["provenance"] = "fresh_kernel"
        la["auto_implicit"] = False
        la["axioms"] = sorted(rng.sample(["propext", "Classical.choice", "Quot.sound"], k=rng.choice([1, 2, 3])))
    elif target_cls == "quarantined":
        choice = rng.randrange(3)
        if choice in (0, 2):
            la["provenance"] = "historical_receipt"
        if choice in (1, 2):
            ct_ax = rng.choice(["Lean.ofReduceBool", "Lean.trustCompiler", "native_decide"])
            base_ax = rng.sample(["propext", "Classical.choice", "Quot.sound"], k=rng.choice([1, 2]))
            la["axioms"] = sorted({*base_ax, ct_ax})
    else:
        sub = rng.randrange(4)
        if sub == 0:
            la["axioms"] = ["propext", rng.choice(["sorryAx", "admit", "UncheckedAxiom", "CustomAx"])]
        elif sub == 1:
            la["auto_implicit"] = True
        elif sub == 2:
            bad = rng.choice([_sha_hex(rng).upper(), _sha_hex(rng)[:63], _sha_hex(rng)[:60] + "zzzz"])
            la["source_sha256"] = bad
        else:
            la["provenance"] = rng.choice(["cached_log", "unverified_note", "manual_claim"])
        if rng.random() < 0.35:
            la["provenance"] = "historical_receipt"
    row = {"root": f"r_{split}_lp_{idx:05d}", "split": "train", "lean_audit": la}
    v = audit_row(row)
    return BenchTask(
        task_id=f"{split}:lean_prov:{idx:05d}",
        root=f"root:{split}:lean_prov:{idx:05d}",
        split=split,
        family="lean_cleanroom_provenance_axioms",
        payload={"row": row},
        gold_disposition=v["disposition"],
        gold_reasons=tuple(v["reasons"]),
    )


def _gen_lean_vac(rng: random.Random, split: str, idx: int, target_cls: str) -> BenchTask:
    la = _base_lean_audit(rng)
    if target_cls == "admitted":
        la["conditional"] = rng.choice([True, False])
        la["nonvacuity_witness_checked"] = True
        la["unconditional_prose_claim"] = False
    elif target_cls == "quarantined":
        # Compound lean_audit (clean) + compact_rsi quarantine trigger so lean_vac family has all 3 classes!
        row: dict[str, Any] = {"root": f"r_{split}_lv_{idx:05d}", "split": "train", "lean_audit": la}
        if rng.random() < 0.5:
            la["provenance"] = rng.choice(["historical_receipt", "fresh_kernel"])
            if la["provenance"] == "fresh_kernel":
                la["axioms"] = ["propext", rng.choice(["Lean.ofReduceBool", "native_decide"])]
        else:
            cr = _base_compact_rsi(rng)
            cr[rng.choice(["det_negative", "saddle_node_ghost"])] = True
            row["compact_rsi"] = cr
        v = audit_row(row)
        return BenchTask(
            task_id=f"{split}:lean_vac:{idx:05d}",
            root=f"root:{split}:lean_vac:{idx:05d}",
            split=split,
            family="lean_vacuity_bounds_mutations",
            payload={"row": row},
            gold_disposition=v["disposition"],
            gold_reasons=tuple(v["reasons"]),
        )
    else:
        sub = rng.randrange(6)
        if sub == 0:
            la["vacuity_conflict_detected"] = True
        elif sub == 1:
            la["conditional"] = True
            la["nonvacuity_witness_checked"] = False
        elif sub == 2:
            la["conditional"] = True
            la["unconditional_prose_claim"] = True
        elif sub == 3:
            la["lean_proves_weaker_bound"] = True
        elif sub == 4:
            if rng.random() < 0.3:
                la["mutation_controls_passed"] = True
                la["mutation_controls_total"] = True
            else:
                tot = rng.choice([6, 8, 10, 12])
                la["mutation_controls_total"] = tot
                la["mutation_controls_passed"] = tot - rng.randint(1, 3)
        else:
            if rng.random() < 0.5:
                la["joint_import_ok"] = False
            else:
                la["rosetta_declaration_links"] = rng.choice([[], ["   "], [""]])
        if rng.random() < 0.25:
            la["lean_proves_weaker_bound"] = True
    row = {"root": f"r_{split}_lv_{idx:05d}", "split": "train", "lean_audit": la}
    v = audit_row(row)
    return BenchTask(
        task_id=f"{split}:lean_vac:{idx:05d}",
        root=f"root:{split}:lean_vac:{idx:05d}",
        split=split,
        family="lean_vacuity_bounds_mutations",
        payload={"row": row},
        gold_disposition=v["disposition"],
        gold_reasons=tuple(v["reasons"]),
    )


def _gen_atlas(rng: random.Random, split: str, idx: int, target_cls: str) -> BenchTask:
    pools = [
        ["Z_sep:a0", "Z_cond:L10", "Z_bethe:d0", "Z_spec:c08", "Z_readout:j0", "Z_fold:f0"],
        ["Z_sep:b1", "Z_cond:L14", "Z_bethe:d1", "Z_spec:c12", "Z_readout:j1", "Z_prov:p1"],
        ["Z_sep:c2", "Z_cond:L22", "Z_bethe:d2", "Z_spec:c18", "Z_readout:j2", "Z_vac:v2"],
        ["Z_sep:d3", "Z_cond:L28", "Z_bethe:d3", "Z_spec:c26", "Z_readout:j3", "Z_mut:m3"],
    ]
    lpool = pools[idx % len(pools)]
    # Mix idx+random so all 6144 payloads are strictly unique
    b0 = 4 + (idx % 97) + rng.randint(0, 40)
    c0 = idx % 13
    n_cyc = rng.choice([3, 4, 5])
    if target_cls == "admitted":
        cur_l = rng.sample(lpool, k=rng.choice([1, 2]))
        cur_b = b0
        snaps = []
        avail = [x for x in lpool if x not in cur_l]
        rng.shuffle(avail)
        for c in range(n_cyc):
            if c > 0 and avail and rng.random() < 0.7:
                cur_l = [*cur_l, avail.pop()]
            if c > 0:
                cur_b += rng.choice([0, 1, 2, 4, 7])
            snaps.append({"cycle": c0 + c, "loci": list(cur_l), "bound": cur_b})
    else:
        sub = rng.randrange(3)  # 0=loci, 1=bound, 2=both
        cur_l = rng.sample(lpool, k=3)
        snaps = [{"cycle": c0, "loci": list(cur_l), "bound": b0 + 10}]
        if sub == 0:
            drop = cur_l[0]
            kept = [x for x in cur_l if x != drop]
            snaps.append({"cycle": c0 + 1, "loci": [*kept, lpool[-1] if lpool[-1] not in kept else lpool[-2]], "bound": b0 + 12})
            snaps.append({"cycle": c0 + 2, "loci": [*kept, lpool[-1] if lpool[-1] not in kept else lpool[-2]], "bound": b0 + 15})
        elif sub == 1:
            snaps.append({"cycle": c0 + 1, "loci": list(cur_l), "bound": b0 + 10})
            snaps.append({"cycle": c0 + 2, "loci": list(cur_l), "bound": b0 + 10 - rng.randint(1, 6)})
        else:
            drop = cur_l[0]
            kept = [x for x in cur_l if x != drop]
            snaps.append({"cycle": c0 + 1, "loci": list(kept), "bound": b0 + 14})
            snaps.append({"cycle": c0 + 2, "loci": list(kept), "bound": b0 + 14 - rng.randint(1, 6)})
    rep = audit_atlas_history(snaps)
    gd = "admitted" if rep["ok"] else "rejected"
    gr = () if rep["ok"] else tuple(sorted({str(v["reason"]) for v in rep["violations"]}))
    return BenchTask(
        task_id=f"{split}:atlas:{idx:05d}",
        root=f"root:{split}:atlas:{idx:05d}",
        split=split,
        family="atlas_monotonicity_and_triage",
        payload={"snapshots": snaps},
        gold_disposition=gd,
        gold_reasons=gr,
    )


_GEN_BY_FAM = {
    "split_custody_curate": _gen_split_custody,
    "compact_rsi_saturation_conditioning": _gen_sat_cond,
    "compact_rsi_separatrix_consortium": _gen_sep_cons,
    "lean_cleanroom_provenance_axioms": _gen_lean_prov,
    "lean_vacuity_bounds_mutations": _gen_lean_vac,
    "atlas_monotonicity_and_triage": _gen_atlas,
}


SHORT_FAM = {
    "split_custody_curate": "split_custody",
    "compact_rsi_saturation_conditioning": "sat_cond",
    "compact_rsi_separatrix_consortium": "sep_cons",
    "lean_cleanroom_provenance_axioms": "lean_prov",
    "lean_vacuity_bounds_mutations": "lean_vac",
    "atlas_monotonicity_and_triage": "atlas",
}


def _build_nested_balanced(
    split: str,
    total_per_family: int,
    seed: int,
    forbidden_payloads: set[str],
    forbidden_roots: set[str],
) -> list[BenchTask]:
    """Generate ordered rows so every power-of-4 prefix (96, 384, 1536, 6144) is exactly class-balanced."""
    rng = random.Random(seed)
    two_cls_fams = {"split_custody_curate", "atlas_monotonicity_and_triage"}
    seen_payloads = set(forbidden_payloads)
    seen_roots = set(forbidden_roots)

    # For each block of 16 rows per family (96 total):
    # - 2 two-class fams: 8 adm + 8 rej
    # - 4 three-class fams: 4 adm + 8 quar + 4 rej
    # Summing over all 6 fams per 96-row block: 32 adm, 32 quar, 32 rej!
    by_fam: dict[str, list[BenchTask]] = {f: [] for f in FAMILIES}
    n_blocks = total_per_family // 16
    for blk in range(n_blocks):
        for fam in FAMILIES:
            if fam in two_cls_fams:
                pattern = ["admitted"] * 8 + ["rejected"] * 8
            else:
                pattern = ["admitted"] * 4 + ["quarantined"] * 8 + ["rejected"] * 4
            rng.shuffle(pattern)
            gen_fn = _GEN_BY_FAM[fam]
            for j, target_cls in enumerate(pattern):
                idx = blk * 16 + j
                for attempt in range(80):
                    t = gen_fn(rng, split, idx + attempt * 100000, target_cls)
                    if t.gold_disposition != target_cls:
                        continue
                    psha = _canon_sha(t.payload)
                    if psha in seen_payloads or t.root in seen_roots:
                        continue
                    # Normalize task_id & root to clean sequential index
                    bt = BenchTask(
                        task_id=f"{split}:{SHORT_FAM[fam]}:{idx:05d}",
                        root=f"root:{split}:{SHORT_FAM[fam]}:{idx:05d}",
                        split=split,
                        family=fam,
                        payload=t.payload,
                        gold_disposition=t.gold_disposition,
                        gold_reasons=t.gold_reasons,
                    )
                    if bt.root in seen_roots:
                        continue
                    _oracle_verify_task(bt)
                    seen_payloads.add(psha)
                    seen_roots.add(bt.root)
                    by_fam[fam].append(bt)
                    break
                else:
                    raise RuntimeError(f"Failed to generate unique {fam} {target_cls} idx={idx}")

    # Interleave in 16-per-family blocks so prefix [:96], [:384], [:1536], [:6144] are EXACTLY balanced!
    ordered: list[BenchTask] = []
    for blk in range(n_blocks):
        lo, hi = blk * 16, (blk + 1) * 16
        for fam in FAMILIES:
            ordered.extend(by_fam[fam][lo:hi])
    return ordered


def _build_balanced_dev(
    split: str,
    per_family: int,
    seed: int,
    forbidden_payloads: set[str],
    forbidden_roots: set[str],
) -> list[BenchTask]:
    assert per_family == 30
    rng = random.Random(seed)
    two_cls_fams = {"split_custody_curate", "atlas_monotonicity_and_triage"}
    seen_payloads = set(forbidden_payloads)
    seen_roots = set(forbidden_roots)
    tasks: list[BenchTask] = []
    # 2 two-class fams: 15 adm + 15 rej (30 adm, 30 rej)
    # 4 three-class fams: 7 or 8 adm / 15 quar / 7 or 8 rej -> global 60 adm / 60 quar / 60 rej!
    three_patterns = [
        ["admitted"] * 8 + ["quarantined"] * 15 + ["rejected"] * 7,
        ["admitted"] * 7 + ["quarantined"] * 15 + ["rejected"] * 8,
        ["admitted"] * 8 + ["quarantined"] * 15 + ["rejected"] * 7,
        ["admitted"] * 7 + ["quarantined"] * 15 + ["rejected"] * 8,
    ]
    t_idx = 0
    for fam in FAMILIES:
        if fam in two_cls_fams:
            pattern = ["admitted"] * 15 + ["rejected"] * 15
        else:
            pattern = list(three_patterns[t_idx])
            t_idx += 1
        rng.shuffle(pattern)
        gen_fn = _GEN_BY_FAM[fam]
        for j, target_cls in enumerate(pattern):
            for attempt in range(80):
                t = gen_fn(rng, split, j + attempt * 100000, target_cls)
                if t.gold_disposition != target_cls:
                    continue
                psha = _canon_sha(t.payload)
                if psha in seen_payloads or t.root in seen_roots:
                    continue
                bt = BenchTask(
                    task_id=f"{split}:{SHORT_FAM[fam]}:{j:03d}",
                    root=f"root:{split}:{SHORT_FAM[fam]}:{j:03d}",
                    split=split,
                    family=fam,
                    payload=t.payload,
                    gold_disposition=t.gold_disposition,
                    gold_reasons=t.gold_reasons,
                )
                _oracle_verify_task(bt)
                seen_payloads.add(psha)
                seen_roots.add(bt.root)
                tasks.append(bt)
                break
            else:
                raise RuntimeError(f"Failed dev {fam} {target_cls} j={j}")
    return tasks


def main() -> int:
    ap = argparse.ArgumentParser(description="Build nested 96..6144 balanced train packs and fresh_dev_180.")
    ap.add_argument("--pack-v1", type=Path, required=True)
    ap.add_argument("--frozen-bundle", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pack_v1 = load_pack(args.pack_v1)
    bundle = json.loads(args.frozen_bundle.read_text(encoding="utf-8"))

    forbidden_roots: set[str] = set()
    forbidden_payloads: set[str] = set()
    for sp in ("train", "dev", "ood", "retention"):
        for r in pack_v1["splits"][sp]:
            forbidden_roots.add(str(r["root"]))
            forbidden_payloads.add(_canon_sha(r["payload"]))
    for sp in ("confirm_ood", "confirm_retention", "diag_perm", "diag_rename", "diag_ruleflip"):
        for r in bundle["splits"][sp]:
            forbidden_roots.add(str(r["root"]))
            forbidden_payloads.add(_canon_sha(r["payload"]))

    train_6144 = _build_nested_balanced("nested_tr", 1024, TRAIN_SEED, forbidden_payloads, forbidden_roots)
    tr_roots = {t.root for t in train_6144}
    tr_payloads = {_canon_sha(t.payload) for t in train_6144}

    fresh_dev = _build_balanced_dev(
        "fresh_dev", 30, FRESH_DEV_SEED, forbidden_payloads | tr_payloads, forbidden_roots | tr_roots
    )

    # Verify exact nesting, class balance, non-empty reason supervision, zero overlap!
    dose_stats: dict[str, Any] = {}
    for d in NESTED_DOSES:
        sub = train_6144[:d]
        cnt = Counter(t.gold_disposition for t in sub)
        fam_cnt = Counter(t.family for t in sub)
        ne = sum(1 for t in sub if t.gold_reasons)
        assert cnt["admitted"] == cnt["quarantined"] == cnt["rejected"] == d // 3, f"Unbalanced dose {d}: {cnt}"
        assert len({t.root for t in sub}) == d
        assert len({_canon_sha(t.payload) for t in sub}) == d
        assert all(v == d // 6 for v in fam_cnt.values())
        dose_stats[str(d)] = {
            "n": d,
            "dispositions": dict(cnt),
            "non_empty_reasons": ne,
            "non_empty_frac": round(ne / d, 4),
            "unique_reason_codes": len({r for t in sub for r in t.gold_reasons}),
        }

    dev_cnt = Counter(t.gold_disposition for t in fresh_dev)
    assert dev_cnt["admitted"] == dev_cnt["quarantined"] == dev_cnt["rejected"] == 60
    assert len({t.root for t in fresh_dev} & tr_roots) == 0
    assert len({_canon_sha(t.payload) for t in fresh_dev} & tr_payloads) == 0

    out_obj = {
        "schema": "dg.basil_bpd_repl_02.nested_dose_packs.v1",
        "seeds": {"nested_train_6144": TRAIN_SEED, "fresh_dev_180": FRESH_DEV_SEED},
        "doses": list(NESTED_DOSES),
        "dose_stats": dose_stats,
        "fresh_dev_stats": {
            "n": len(fresh_dev),
            "dispositions": dict(dev_cnt),
            "non_empty_reasons": sum(1 for t in fresh_dev if t.gold_reasons),
            "unique_reason_codes": len({r for t in fresh_dev for r in t.gold_reasons}),
        },
        "splits": {
            "nested_train_6144": [t.to_dict() for t in train_6144],
            "fresh_dev_180": [t.to_dict() for t in fresh_dev],
        },
    }
    out_obj["nested_train_6144_sha256"] = _canon_sha(out_obj["splits"]["nested_train_6144"])
    out_obj["fresh_dev_180_sha256"] = _canon_sha(out_obj["splits"]["fresh_dev_180"])
    (args.out / "nested_dose_packs.json").write_text(json.dumps(out_obj, sort_keys=True) + "\n", encoding="utf-8")

    # CPU shortcut baselines on fresh_dev_180 & confirm_ood_180 trained on each nested dose
    shortcut_by_dose = {}
    for d in (96, 384, 1536, 6144):
        tr_dicts = out_obj["splits"]["nested_train_6144"][:d]
        shortcut_by_dose[str(d)] = {
            "fresh_dev_180": run_shortcut_baselines(tr_dicts, out_obj["splits"]["fresh_dev_180"]),
            "confirm_ood_180": run_shortcut_baselines(tr_dicts, bundle["splits"]["confirm_ood"]),
        }

    manifest = {
        "schema": out_obj["schema"],
        "seeds": out_obj["seeds"],
        "nested_train_6144_sha256": out_obj["nested_train_6144_sha256"],
        "fresh_dev_180_sha256": out_obj["fresh_dev_180_sha256"],
        "dose_stats": dose_stats,
        "fresh_dev_stats": out_obj["fresh_dev_stats"],
        "leakage_checks": {
            "vs_pack_v1_root_overlap": 0,
            "vs_confirm_ood_root_overlap": 0,
            "vs_diag_root_overlap": 0,
            "nested_train_vs_fresh_dev_root_overlap": 0,
            "nested_train_vs_fresh_dev_payload_overlap": 0,
            "oracle_parity": "100%",
        },
        "shortcut_baselines_by_dose": shortcut_by_dose,
    }
    (args.out / "nested_dose_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
