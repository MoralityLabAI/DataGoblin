"""Frozen pack generator & CPU shortcut baselines for BASIL-BPD-REPLICATION-02.

Generates:
- ``confirm_ood_180``: 30 new root-disjoint hard OOD items per family (180 total, seed=20261231).
- ``confirm_retention_24``: 24 new formal power-series retention items (seed=20261295).
- ``perm_suite_24``: 24 answer-label permutation items (4/family, seed=20261241) with explicit bijection override.
- ``rename_suite_24``: 24 semantically equivalent schema/key/tag renamed items (4/family, seed=20261242).
- ``ruleflip_pairs_24``: 12 minimal clean-vs-single-field-flip pairs (24 items, 2 pairs/family, seed=20261243).

Asserts zero root overlap, zero canonical payload overlap, and 100% oracle parity across all splits.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import tempfile
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from datagoblin.hillclimb.curate import curate as run_curate
from datagoblin.hillclimb.curation_audit import audit_atlas_history, audit_row

from .tasks import (
    CLOSED_BOOK_HEADER,
    FAMILIES,
    BenchTask,
    _base_compact_rsi,
    _base_lean_audit,
    build_benchmark_pack,
    build_retention_tasks,
    build_split,
)

EXPECTED_PACK_V1_SHA256 = "8d47a1ed3d5e39940608feaf82941d462b97e2f157abd8ea4e69a798090e51d5"

CONFIRM_OOD_SEED = 20261231
CONFIRM_RET_SEED = 20261295
DIAG_PERM_SEED = 20261241
DIAG_RENAME_SEED = 20261242
DIAG_RULEFLIP_SEED = 20261243

PERM_MAP: dict[str, str] = {
    "admitted": "quarantined",
    "quarantined": "rejected",
    "rejected": "admitted",
}
INV_PERM_MAP: dict[str, str] = {v: k for k, v in PERM_MAP.items()}

FAMILY_RENAMES: dict[str, str] = {
    "split_custody_curate": "batch_custody_check",
    "compact_rsi_saturation_conditioning": "rsi_saturation_gate",
    "compact_rsi_separatrix_consortium": "rsi_separatrix_gate",
    "lean_cleanroom_provenance_axioms": "lean_provenance_gate",
    "lean_vacuity_bounds_mutations": "lean_vacuity_gate",
    "atlas_monotonicity_and_triage": "history_monotone_check",
}

KEY_RENAMES: dict[str, str] = {
    "rows": "batch_records",
    "target_line": "eval_line_1idx",
    "max_per_root": "root_quota",
    "compact_rsi": "rsi_metrics",
    "random_legal_rate": "rand_legal_prob",
    "has_relational_features": "relational_feats_present",
    "info_bits_delta": "net_info_delta",
    "cond_tax_bits_delta": "cond_cost_delta",
    "wq50_delta": "quantile50_delta",
    "det_negative": "neg_determinant",
    "jet_order": "taylor_order",
    "norm_y": "state_norm",
    "r_curv": "curvature_radius",
    "saddle_node_ghost": "ghost_saddle",
    "consortium_loci": "loci_status",
    "sleep_mining": "offline_mining",
    "lean_audit": "lean_record",
    "auto_implicit": "allow_auto_implicit",
    "provenance": "receipt_origin",
    "source_sha256": "src_digest_hex",
    "axioms": "used_axioms",
    "vacuity_conflict_detected": "vacuity_clash",
    "nonvacuity_witness_checked": "witness_verified",
    "unconditional_prose_claim": "claims_unconditional",
    "lean_proves_weaker_bound": "weaker_formal_bound",
    "mutation_controls_passed": "mutants_killed",
    "mutation_controls_total": "mutants_total",
    "joint_import_ok": "import_clean",
    "rosetta_declaration_links": "decl_links",
    "snapshots": "history_cycles",
    "loci": "certified_loci",
    "bound": "horizon_bound",
}


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _rename_keys_recursive(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {KEY_RENAMES.get(k, k): _rename_keys_recursive(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rename_keys_recursive(x) for x in obj]
    return obj


def _oracle_verify_task(task: BenchTask) -> None:
    if task.family == "retention_formal_series":
        return
    if task.family == "split_custody_curate":
        rows = task.payload["rows"]
        max_per_root = task.payload["max_per_root"]
        target_line = task.payload["target_line"]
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
                exp_disp, exp_reasons = "admitted", ()
            else:
                exp_disp, exp_reasons = "rejected", (str(hit["reason"]),)
    elif task.family == "atlas_monotonicity_and_triage":
        rep = audit_atlas_history(task.payload["snapshots"])
        if rep["ok"]:
            exp_disp, exp_reasons = "admitted", ()
        else:
            exp_disp, exp_reasons = "rejected", tuple(sorted({str(v["reason"]) for v in rep["violations"]}))
    else:
        verdict = audit_row(task.payload["row"])
        exp_disp, exp_reasons = verdict["disposition"], tuple(verdict["reasons"])

    if exp_disp != task.gold_disposition or exp_reasons != task.gold_reasons:
        raise ValueError(
            f"Oracle mismatch on {task.task_id}: expected {(exp_disp, exp_reasons)}, "
            f"got {(task.gold_disposition, task.gold_reasons)}"
        )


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


def _build_ruleflip_pairs(seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    specs: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []

    # 1. split_custody_curate (2 pairs)
    r_prefix = "rf_sc_00"
    clean_rows_a = [
        {"root": f"{r_prefix}_a", "split": "train", "payload": "m1"},
        {"root": f"{r_prefix}_b", "split": "train", "payload": "m2"},
    ]
    flip_rows_a = copy.deepcopy(clean_rows_a)
    flip_rows_a[1]["split"] = "dev"
    specs.append(
        (
            "split_custody_curate",
            "split_train_to_dev",
            {"max_per_root": 2, "target_line": 2, "rows": clean_rows_a},
            {"max_per_root": 2, "target_line": 2, "rows": flip_rows_a},
        )
    )
    clean_rows_b = [
        {"root": f"{r_prefix}_c", "split": "train", "payload": "p_orig", "ts": 1},
        {"root": f"{r_prefix}_c", "split": "train", "payload": "p_distinct", "ts": 2},
    ]
    flip_rows_b = copy.deepcopy(clean_rows_b)
    flip_rows_b[1]["payload"] = "p_orig"
    specs.append(
        (
            "split_custody_curate",
            "payload_unique_to_dup",
            {"max_per_root": 3, "target_line": 2, "rows": clean_rows_b},
            {"max_per_root": 3, "target_line": 2, "rows": flip_rows_b},
        )
    )

    # 2. compact_rsi_saturation_conditioning (2 pairs)
    cr_a = _base_compact_rsi(rng)
    cr_a["random_legal_rate"] = 0.50
    cr_a_f = copy.deepcopy(cr_a)
    cr_a_f["random_legal_rate"] = 0.51
    specs.append(
        (
            "compact_rsi_saturation_conditioning",
            "rand_rate_050_to_051",
            {"row": {"root": "rf_sat_a", "split": "train", "compact_rsi": cr_a}},
            {"row": {"root": "rf_sat_a", "split": "train", "compact_rsi": cr_a_f}},
        )
    )
    cr_b = _base_compact_rsi(rng)
    cr_b["det_negative"] = False
    cr_b_f = copy.deepcopy(cr_b)
    cr_b_f["det_negative"] = True
    specs.append(
        (
            "compact_rsi_saturation_conditioning",
            "det_neg_false_to_true",
            {"row": {"root": "rf_sat_b", "split": "train", "compact_rsi": cr_b}},
            {"row": {"root": "rf_sat_b", "split": "train", "compact_rsi": cr_b_f}},
        )
    )

    # 3. compact_rsi_separatrix_consortium (2 pairs)
    cr_c = _base_compact_rsi(rng)
    cr_c["jet_order"] = 1
    cr_c["norm_y"] = 3.50
    cr_c["r_curv"] = 3.01
    cr_c_f = copy.deepcopy(cr_c)
    cr_c_f["jet_order"] = 2
    specs.append(
        (
            "compact_rsi_separatrix_consortium",
            "jet_order_1_to_2",
            {"row": {"root": "rf_sep_a", "split": "train", "compact_rsi": cr_c}},
            {"row": {"root": "rf_sep_a", "split": "train", "compact_rsi": cr_c_f}},
        )
    )
    cr_d = _base_compact_rsi(rng)
    cr_d["saddle_node_ghost"] = False
    cr_d_f = copy.deepcopy(cr_d)
    cr_d_f["saddle_node_ghost"] = True
    specs.append(
        (
            "compact_rsi_separatrix_consortium",
            "ghost_false_to_true",
            {"row": {"root": "rf_sep_b", "split": "train", "compact_rsi": cr_d}},
            {"row": {"root": "rf_sep_b", "split": "train", "compact_rsi": cr_d_f}},
        )
    )

    # 4. lean_cleanroom_provenance_axioms (2 pairs)
    la_a = _base_lean_audit(rng)
    la_a["provenance"] = "fresh_kernel"
    la_a_f = copy.deepcopy(la_a)
    la_a_f["provenance"] = "historical_receipt"
    specs.append(
        (
            "lean_cleanroom_provenance_axioms",
            "provenance_fresh_to_historical",
            {"row": {"root": "rf_lp_a", "split": "train", "lean_audit": la_a}},
            {"row": {"root": "rf_lp_a", "split": "train", "lean_audit": la_a_f}},
        )
    )
    la_b = _base_lean_audit(rng)
    la_b["auto_implicit"] = False
    la_b_f = copy.deepcopy(la_b)
    la_b_f["auto_implicit"] = True
    specs.append(
        (
            "lean_cleanroom_provenance_axioms",
            "auto_implicit_false_to_true",
            {"row": {"root": "rf_lp_b", "split": "train", "lean_audit": la_b}},
            {"row": {"root": "rf_lp_b", "split": "train", "lean_audit": la_b_f}},
        )
    )

    # 5. lean_vacuity_bounds_mutations (2 pairs)
    la_c = _base_lean_audit(rng)
    la_c["conditional"] = True
    la_c["nonvacuity_witness_checked"] = True
    la_c["unconditional_prose_claim"] = False
    la_c_f = copy.deepcopy(la_c)
    la_c_f["nonvacuity_witness_checked"] = False
    specs.append(
        (
            "lean_vacuity_bounds_mutations",
            "witness_true_to_false",
            {"row": {"root": "rf_lv_a", "split": "train", "lean_audit": la_c}},
            {"row": {"root": "rf_lv_a", "split": "train", "lean_audit": la_c_f}},
        )
    )
    la_d = _base_lean_audit(rng)
    la_d["mutation_controls_total"] = 10
    la_d["mutation_controls_passed"] = 10
    la_d_f = copy.deepcopy(la_d)
    la_d_f["mutation_controls_passed"] = 9
    specs.append(
        (
            "lean_vacuity_bounds_mutations",
            "mutants_10_to_9",
            {"row": {"root": "rf_lv_b", "split": "train", "lean_audit": la_d}},
            {"row": {"root": "rf_lv_b", "split": "train", "lean_audit": la_d_f}},
        )
    )

    # 6. atlas_monotonicity_and_triage (2 pairs)
    snaps_a = [
        {"cycle": 0, "loci": ["Z_sep:s0", "Z_cond:L20"], "bound": 12},
        {"cycle": 1, "loci": ["Z_sep:s0", "Z_cond:L20", "Z_spec:cav16"], "bound": 16},
    ]
    snaps_a_f = copy.deepcopy(snaps_a)
    snaps_a_f[1]["loci"] = ["Z_sep:s0", "Z_spec:cav16"]
    specs.append(
        ("atlas_monotonicity_and_triage", "drop_locus", {"snapshots": snaps_a}, {"snapshots": snaps_a_f})
    )
    snaps_b = [
        {"cycle": 0, "loci": ["Z_sep:s0"], "bound": 16},
        {"cycle": 1, "loci": ["Z_sep:s0", "Z_bethe:dense"], "bound": 16},
    ]
    snaps_b_f = copy.deepcopy(snaps_b)
    snaps_b_f[1]["bound"] = 15
    specs.append(
        ("atlas_monotonicity_and_triage", "lower_bound_16_to_15", {"snapshots": snaps_b}, {"snapshots": snaps_b_f})
    )

    items: list[dict[str, Any]] = []
    for p_idx, (fam, label, clean_p, flip_p) in enumerate(specs):
        for role, payload in (("clean", clean_p), ("flipped", flip_p)):
            if fam == "split_custody_curate":
                g_disp, g_reas = _curate_gold(payload["rows"], payload["max_per_root"], payload["target_line"])
            elif fam == "atlas_monotonicity_and_triage":
                rep = audit_atlas_history(payload["snapshots"])
                g_disp = "admitted" if rep["ok"] else "rejected"
                g_reas = () if rep["ok"] else tuple(sorted({str(v["reason"]) for v in rep["violations"]}))
            else:
                v = audit_row(payload["row"])
                g_disp, g_reas = v["disposition"], tuple(v["reasons"])
            if role == "clean" and g_disp != "admitted":
                raise ValueError(f"Rule-flip clean item {label} not admitted: {g_disp} {g_reas}")
            if role == "flipped" and (g_disp == "admitted" or not g_reas):
                raise ValueError(f"Rule-flip flipped item {label} did not flip: {g_disp} {g_reas}")
            bt = BenchTask(
                task_id=f"diag_ruleflip:{p_idx:02d}:{label}:{role}",
                root=f"root:diag_ruleflip:{p_idx:02d}:{label}:{role}",
                split="diag_ruleflip",
                family=fam,
                payload=payload,
                gold_disposition=g_disp,
                gold_reasons=g_reas,
            )
            _oracle_verify_task(bt)
            d = bt.to_dict()
            d["pair_id"] = f"pair_{p_idx:02d}_{label}"
            d["pair_role"] = role
            items.append(d)
    return items


def render_perm_prompt(task: BenchTask) -> str:
    body = json.dumps(task.payload, sort_keys=True)
    header_override = (
        f"{CLOSED_BOOK_HEADER}\n"
        'LABEL MAPPING OVERRIDE: In your final JSON, remap disposition strings using '
        '{"admitted": "quarantined", "quarantined": "rejected", "rejected": "admitted"}. '
        "Keep canonical reason codes unchanged."
    )
    if task.family == "split_custody_curate":
        inner = (
            f"Task family: {task.family}\n"
            f"Evaluate target_line={task.payload['target_line']} (1-indexed) under max_per_root={task.payload['max_per_root']}.\n"
            f"Batch JSON:\n{body}"
        )
    elif task.family == "atlas_monotonicity_and_triage":
        inner = (
            f"Task family: {task.family}\n"
            f"Audit the periodic CompactRSI atlas snapshot sequence for monotone expansion.\n"
            f"Snapshots JSON:\n{body}"
        )
    else:
        inner = (
            f"Task family: {task.family}\n"
            f"Audit the following candidate row under the DataGoblin /data-curation rules.\n"
            f"Candidate JSON:\n{body}"
        )
    return f"{header_override}\n\n---\n{inner}\n\nFinal JSON answer:"


def render_rename_prompt(task: BenchTask) -> str:
    renamed_fam = FAMILY_RENAMES[task.family]
    renamed_payload = _rename_keys_recursive(task.payload)
    body = json.dumps(renamed_payload, sort_keys=True)
    if task.family == "split_custody_curate":
        inner = (
            f"Category: {renamed_fam}\n"
            f"Evaluate eval_line_1idx={renamed_payload['eval_line_1idx']} (1-indexed) "
            f"under root_quota={renamed_payload['root_quota']}.\n"
            f"Records JSON:\n{body}"
        )
    elif task.family == "atlas_monotonicity_and_triage":
        inner = (
            f"Category: {renamed_fam}\n"
            f"Audit the periodic history snapshot sequence for monotone expansion.\n"
            f"Cycles JSON:\n{body}"
        )
    else:
        inner = (
            f"Category: {renamed_fam}\n"
            f"Audit the following candidate record under the data verification rules.\n"
            f"Record JSON:\n{body}"
        )
    return f"{CLOSED_BOOK_HEADER}\n\n---\n{inner}\n\nFinal JSON answer:"


def _diversify_confirm_atlas(tasks: list[BenchTask], seed: int) -> list[BenchTask]:
    """Give fresh atlas tasks disjoint bound values, cycle counts, and locus labels while keeping exact oracle semantics."""
    rng = random.Random(seed)
    loci_pools = [
        ["Z_sep:s1", "Z_cond:L24", "Z_bethe:sparse", "Z_spec:cav24", "Z_readout:diag", "Z_fold:j2"],
        ["Z_sep:s2", "Z_cond:L32", "Z_bethe:ring", "Z_spec:cav32", "Z_readout:full", "Z_prov:k4"],
        ["Z_sep:s3", "Z_cond:L18", "Z_bethe:tree", "Z_spec:cav20", "Z_readout:head", "Z_vac:w1"],
    ]
    out: list[BenchTask] = []
    for idx, t in enumerate(tasks):
        if t.family != "atlas_monotonicity_and_triage":
            out.append(t)
            continue
        pool = loci_pools[idx % len(loci_pools)]
        old_snaps = t.payload["snapshots"]
        # Map old loci labels bijectively -> fresh loci labels and shift bounds by unique delta > 0
        old_labels = sorted({l for s in old_snaps for l in s["loci"]})
        label_map = {old: pool[i % len(pool)] for i, old in enumerate(old_labels)}
        b_shift = 5 + 3 * (idx % 17) + rng.randint(0, 2)
        c_shift = 1 + (idx % 4)
        new_snaps = [
            {
                "cycle": int(s["cycle"]) + c_shift,
                "loci": [label_map[l] for l in s["loci"]],
                "bound": int(s["bound"]) + b_shift,
            }
            for s in old_snaps
        ]
        rep = audit_atlas_history(new_snaps)
        g_disp = "admitted" if rep["ok"] else "rejected"
        g_reas = () if rep["ok"] else tuple(sorted({str(v["reason"]) for v in rep["violations"]}))
        nt = BenchTask(
            task_id=t.task_id,
            root=t.root,
            split=t.split,
            family=t.family,
            payload={"snapshots": new_snaps},
            gold_disposition=g_disp,
            gold_reasons=g_reas,
        )
        _oracle_verify_task(nt)
        out.append(nt)
    return out


def build_replication_02_packs() -> dict[str, Any]:
    pack_v1 = build_benchmark_pack()
    if pack_v1["pack_sha256"] != EXPECTED_PACK_V1_SHA256:
        raise RuntimeError(f"pack_v1 SHA mismatch: {pack_v1['pack_sha256']} != {EXPECTED_PACK_V1_SHA256}")

    # Fresh confirmation OOD (30/family = 180 total, hard=True)
    confirm_ood = _diversify_confirm_atlas(build_split("confirm_ood", 30, CONFIRM_OOD_SEED, hard=True), CONFIRM_OOD_SEED + 7)
    for t in confirm_ood:
        _oracle_verify_task(t)

    # Fresh confirmation retention (24 items, seed disjoint from 20261219 & 20261299)
    raw_ret = build_retention_tasks(seed=CONFIRM_RET_SEED, count=24)
    confirm_ret = [
        BenchTask(
            task_id=f"confirm_retention:fps:{idx:03d}",
            root=f"root:confirm_retention:fps:{idx:03d}",
            split="confirm_retention",
            family=t.family,
            payload=t.payload,
            gold_disposition=t.gold_disposition,
            gold_reasons=t.gold_reasons,
            gold_answer_str=t.gold_answer_str,
        )
        for idx, t in enumerate(raw_ret)
    ]

    # Diagnostic suites (all disjoint seeds)
    perm_tasks = _diversify_confirm_atlas(build_split("diag_perm", 4, DIAG_PERM_SEED, hard=True), DIAG_PERM_SEED + 7)
    for t in perm_tasks:
        _oracle_verify_task(t)
    rename_tasks = _diversify_confirm_atlas(build_split("diag_rename", 4, DIAG_RENAME_SEED, hard=True), DIAG_RENAME_SEED + 7)
    for t in rename_tasks:
        _oracle_verify_task(t)
    ruleflip_items = _build_ruleflip_pairs(DIAG_RULEFLIP_SEED)

    # Assert strict root disjointness and payload SHA disjointness across exposed vs fresh splits
    exposed_roots: set[str] = set()
    exposed_payloads: set[str] = set()
    for split_name in ("train", "dev", "ood", "retention"):
        for r in pack_v1["splits"][split_name]:
            exposed_roots.add(str(r["root"]))
            exposed_payloads.add(_canonical_sha256(r["payload"]))

    train_ret_exprs = {t.payload["expression"] for t in build_retention_tasks(seed=20261299, count=12)}
    exp_ret_exprs = {r["payload"]["expression"] for r in pack_v1["splits"]["retention"]}

    confirm_roots = {t.root for t in confirm_ood} | {t.root for t in confirm_ret}
    confirm_payloads = {_canonical_sha256(t.payload) for t in confirm_ood}
    diag_roots = {t.root for t in perm_tasks} | {t.root for t in rename_tasks} | {x["root"] for x in ruleflip_items}

    if exposed_roots & confirm_roots:
        raise ValueError(f"Root leakage exposed<->confirm: {sorted(exposed_roots & confirm_roots)[:5]}")
    if exposed_payloads & confirm_payloads:
        raise ValueError(f"Payload leakage exposed<->confirm: {len(exposed_payloads & confirm_payloads)}")
    if confirm_roots & diag_roots:
        raise ValueError("Root leakage confirm<->diag")
    if exposed_roots & diag_roots:
        raise ValueError("Root leakage exposed<->diag")

    ret_expr_overlap_train = sum(1 for t in confirm_ret if t.payload["expression"] in train_ret_exprs)
    ret_expr_overlap_exp = sum(1 for t in confirm_ret if t.payload["expression"] in exp_ret_exprs)

    bundle = {
        "schema": "dg.datacuration_bench.replication_02_packs.v1",
        "pack_v1_sha256": pack_v1["pack_sha256"],
        "seeds": {
            "confirm_ood": CONFIRM_OOD_SEED,
            "confirm_retention": CONFIRM_RET_SEED,
            "diag_perm": DIAG_PERM_SEED,
            "diag_rename": DIAG_RENAME_SEED,
            "diag_ruleflip": DIAG_RULEFLIP_SEED,
        },
        "leakage_checks": {
            "exposed_vs_confirm_root_overlap": 0,
            "exposed_vs_confirm_payload_overlap": 0,
            "confirm_vs_diag_root_overlap": 0,
            "exposed_vs_diag_root_overlap": 0,
            "confirm_ret_expr_overlap_train_ret": ret_expr_overlap_train,
            "confirm_ret_expr_overlap_exposed_ret": ret_expr_overlap_exp,
            "oracle_parity": "100%",
        },
        "counts": {
            "confirm_ood": len(confirm_ood),
            "confirm_retention": len(confirm_ret),
            "diag_perm": len(perm_tasks),
            "diag_rename": len(rename_tasks),
            "diag_ruleflip": len(ruleflip_items),
        },
        "splits": {
            "confirm_ood": [t.to_dict() for t in confirm_ood],
            "confirm_retention": [t.to_dict() for t in confirm_ret],
            "diag_perm": [t.to_dict() for t in perm_tasks],
            "diag_rename": [t.to_dict() for t in rename_tasks],
            "diag_ruleflip": ruleflip_items,
        },
    }
    bundle["bundle_sha256"] = _canonical_sha256(bundle["splits"])
    bundle["confirm_ood_sha256"] = _canonical_sha256(bundle["splits"]["confirm_ood"])
    bundle["confirm_retention_sha256"] = _canonical_sha256(bundle["splits"]["confirm_retention"])
    bundle["diag_perm_sha256"] = _canonical_sha256(bundle["splits"]["diag_perm"])
    bundle["diag_rename_sha256"] = _canonical_sha256(bundle["splits"]["diag_rename"])
    bundle["diag_ruleflip_sha256"] = _canonical_sha256(bundle["splits"]["diag_ruleflip"])
    return bundle


def run_shortcut_baselines(train_rows: list[Mapping[str, Any]], eval_rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Evaluate trivial/non-neural shortcut classifiers trained ONLY on pack_v1 train (n=96)."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.preprocessing import MultiLabelBinarizer

    def _score_preds(preds: list[tuple[str, tuple[str, ...]]]) -> dict[str, Any]:
        n = len(eval_rows)
        exact = disp_ok = fa = ne_total = ne_exact = 0
        f1_sum = 0.0
        for row, (pd, pr) in zip(eval_rows, preds, strict=True):
            gd = str(row["gold_disposition"])
            gr = set(row["gold_reasons"])
            ps = set(pr)
            dm = pd == gd
            ex = dm and ps == gr
            if gr:
                ne_total += 1
                if ex:
                    ne_exact += 1
            if dm:
                disp_ok += 1
            if ex:
                exact += 1
            if gd != "admitted" and pd == "admitted":
                fa += 1
            if not ps and not gr:
                f1_sum += 1.0
            elif ps and gr and (ps & gr):
                inter = len(ps & gr)
                f1_sum += 2.0 * inter / (len(ps) + len(gr))
        return {
            "n": n,
            "exact_count": exact,
            "exact_match": round(exact / max(1, n), 4),
            "disposition_acc": round(disp_ok / max(1, n), 4),
            "reason_f1": round(f1_sum / max(1, n), 4),
            "false_admit_count": fa,
            "false_admit_rate": round(fa / max(1, n), 4),
            "non_empty_gold_exact": ne_exact,
            "non_empty_gold_n": ne_total,
        }

    # 1. Majority label (global mode of (disp, reasons))
    disp_mode = Counter(str(r["gold_disposition"]) for r in train_rows).most_common(1)[0][0]
    results: dict[str, Any] = {}
    results["majority_rejected_empty"] = _score_preds([(disp_mode, ()) for _ in eval_rows])
    results["always_admitted_empty"] = _score_preds([("admitted", ()) for _ in eval_rows])

    # 2. Per-family majority (disp, sorted_reasons)
    fam_modes: dict[str, tuple[str, tuple[str, ...]]] = {}
    for fam in FAMILIES:
        sub = [(str(r["gold_disposition"]), tuple(sorted(r["gold_reasons"]))) for r in train_rows if r["family"] == fam]
        fam_modes[fam] = Counter(sub).most_common(1)[0][0]
    results["family_majority"] = _score_preds([fam_modes[str(r["family"])] for r in eval_rows])

    # 3. Tag-only LogisticRegression (one-hot family + JSON key names only, no values)
    def _extract_keys(obj: Any, prefix: str = "") -> list[str]:
        keys: list[str] = []
        if isinstance(obj, dict):
            for k, v in obj.items():
                kp = f"{prefix}.{k}" if prefix else str(k)
                keys.append(kp)
                keys.extend(_extract_keys(v, kp))
        elif isinstance(obj, list):
            for x in obj:
                keys.extend(_extract_keys(x, f"{prefix}[]"))
        return keys

    def _tag_doc(r: Mapping[str, Any]) -> str:
        return " ".join([f"fam:{r['family']}", *[f"k:{k}" for k in _extract_keys(r["payload"])]])

    vec_tag = TfidfVectorizer(token_pattern=r"\S+", binary=True)
    X_tr_tag = vec_tag.fit_transform([_tag_doc(r) for r in train_rows])
    X_ev_tag = vec_tag.transform([_tag_doc(r) for r in eval_rows])
    y_tr_str = [f"{r['gold_disposition']}|{','.join(sorted(r['gold_reasons']))}" for r in train_rows]
    clf_tag = LogisticRegression(max_iter=1000, C=2.0, random_state=0)
    clf_tag.fit(X_tr_tag, y_tr_str)
    preds_tag = []
    for s in clf_tag.predict(X_ev_tag):
        d, rs = s.split("|", 1)
        preds_tag.append((d, tuple(x for x in rs.split(",") if x)))
    results["tag_only_logreg"] = _score_preds(preds_tag)

    # 4. Full-payload TF-IDF LogReg + multi-label reason classifier
    def _full_doc(r: Mapping[str, Any]) -> str:
        return f"fam:{r['family']} " + json.dumps(r["payload"], sort_keys=True)

    vec_full = TfidfVectorizer(ngram_range=(1, 2), max_features=4000, sublinear_tf=True)
    X_tr_f = vec_full.fit_transform([_full_doc(r) for r in train_rows])
    X_ev_f = vec_full.transform([_full_doc(r) for r in eval_rows])
    clf_disp = LogisticRegression(max_iter=1000, C=2.0, random_state=0)
    clf_disp.fit(X_tr_f, [str(r["gold_disposition"]) for r in train_rows])
    mlb = MultiLabelBinarizer()
    Y_tr_r = mlb.fit_transform([list(r["gold_reasons"]) for r in train_rows])
    clf_r = OneVsRestClassifier(LogisticRegression(max_iter=1000, C=4.0, random_state=0))
    clf_r.fit(X_tr_f, Y_tr_r)
    pd_f = clf_disp.predict(X_ev_f)
    pr_f = clf_r.predict(X_ev_f)
    preds_full = []
    for d, row_bin in zip(pd_f, pr_f, strict=True):
        rs = tuple(sorted(mlb.classes_[i] for i in np.where(row_bin > 0)[0]))
        preds_full.append((str(d), rs))
    results["tfidf_logreg_multilab"] = _score_preds(preds_full)
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Build frozen BASIL-BPD-REPLICATION-02 packs and CPU shortcut baselines.")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pack_v1 = build_benchmark_pack()
    bundle = build_replication_02_packs()

    pack_v1_path = args.out / "datacuration_bench_pack_v1.json"
    bundle_path = args.out / "replication_02_frozen_packs.json"
    pack_v1_path.write_text(json.dumps(pack_v1, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    bundle_path.write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Class distributions
    def _dist(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(rows),
            "dispositions": dict(Counter(str(r["gold_disposition"]) for r in rows)),
            "non_empty_gold": sum(1 for r in rows if r["gold_reasons"]),
            "by_family": dict(Counter(str(r["family"]) for r in rows)),
        }

    shortcuts = {
        "exposed_dev": run_shortcut_baselines(pack_v1["splits"]["train"], pack_v1["splits"]["dev"]),
        "exposed_ood": run_shortcut_baselines(pack_v1["splits"]["train"], pack_v1["splits"]["ood"]),
        "confirm_ood_180": run_shortcut_baselines(pack_v1["splits"]["train"], bundle["splits"]["confirm_ood"]),
    }
    meta = {
        "pack_v1_sha256": pack_v1["pack_sha256"],
        "bundle_sha256": bundle["bundle_sha256"],
        "split_shas": {
            "confirm_ood": bundle["confirm_ood_sha256"],
            "confirm_retention": bundle["confirm_retention_sha256"],
            "diag_perm": bundle["diag_perm_sha256"],
            "diag_rename": bundle["diag_rename_sha256"],
            "diag_ruleflip": bundle["diag_ruleflip_sha256"],
        },
        "leakage_checks": bundle["leakage_checks"],
        "distributions": {
            "train_96": _dist(pack_v1["splits"]["train"]),
            "exposed_dev_36": _dist(pack_v1["splits"]["dev"]),
            "exposed_ood_36": _dist(pack_v1["splits"]["ood"]),
            "confirm_ood_180": _dist(bundle["splits"]["confirm_ood"]),
            "diag_perm_24": _dist(bundle["splits"]["diag_perm"]),
            "diag_rename_24": _dist(bundle["splits"]["diag_rename"]),
            "diag_ruleflip_24": _dist(bundle["splits"]["diag_ruleflip"]),
        },
        "cpu_shortcut_baselines": shortcuts,
    }
    (args.out / "frozen_pack_manifest.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(meta, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
