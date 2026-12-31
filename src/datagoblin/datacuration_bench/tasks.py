"""Deterministic task generator for DataCuration-Bench v1 (6 skill families + retention)."""

from __future__ import annotations

import hashlib
import json
import random
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from datagoblin.hillclimb.curate import curate as run_curate
from datagoblin.hillclimb.curation_audit import (
    audit_atlas_history,
    audit_row,
)

SCHEMA = "dg.datacuration_bench.v1"

FAMILIES: tuple[str, ...] = (
    "split_custody_curate",
    "compact_rsi_saturation_conditioning",
    "compact_rsi_separatrix_consortium",
    "lean_cleanroom_provenance_axioms",
    "lean_vacuity_bounds_mutations",
    "atlas_monotonicity_and_triage",
)

DISPOSITIONS: tuple[str, ...] = ("admitted", "quarantined", "rejected")

ALL_REASON_CODES: tuple[str, ...] = (
    # Mechanical split-custody reasons (curate)
    "missing_custody_fields",
    "non_train_split",
    "root_split_collision",
    "duplicate",
    "root_cap",
    # CompactRSI reasons (curation_audit)
    "invalid_random_legal_rate",
    "saturated_curriculum",
    "missing_relational_features",
    "conditioning_tax_without_info_gain",
    "det_negative_quantization_cliff",
    "separatrix_foldback_risk",
    "saddle_node_ghost_escalation",
    "local_contraction_unproven_global",
    "invalid_consortium_certification",
    "consortium_exceptional_locus",
    "unverified_sleep_mining",
    # Cleanroom Lean 4 reasons (curation_audit)
    "historical_receipt_only",
    "invalid_lean_provenance",
    "invalid_source_sha256",
    "auto_implicit_enabled",
    "sorry_or_unregistered_axiom",
    "compiler_trust_required",
    "vacuity_conflict",
    "missing_nonvacuity_witness",
    "conditional_claimed_unconditional",
    "weaker_bound_mismatch",
    "mutation_controls_failed",
    "joint_import_failed",
    "missing_rosetta_links",
    # Atlas monotonicity reasons (curation_audit)
    "loci_regression",
    "bound_regression",
)

SKILL_RULEBOOK = """You are executing the DataGoblin `/data-curation` Goose GDK skill.
Determine the exact disposition and sorted list of reason codes for the target item.

Precedence: if ANY rejection code fires -> disposition="rejected" (still include ALL fired codes,
both rejection and quarantine, sorted alphabetically). Else if ANY quarantine code fires ->
disposition="quarantined". Else -> disposition="admitted" with reasons=[].

Rules by task type:
1. split_custody_curate (evaluate target_line in batch order, max_per_root given):
   Check in exact order (first failing rule fires for that row):
   - missing_custody_fields: missing non-empty root (root/root_id/lineage_id/task_id/request_id) or string split
   - non_train_split: split != "train"
   - root_split_collision: row's root appears under >1 distinct split ANYWHERE in the batch
   - duplicate: exact duplicate content of an earlier admitted row ignoring keys {training_ready, admission, ts}
   - root_cap: root already reached max_per_root admitted rows earlier in the batch

2. compact_rsi block (check ALL rules; collect ALL fired codes):
   - invalid_random_legal_rate [REJECT]: random_legal_rate not finite number in [0,1] (booleans invalid)
   - saturated_curriculum [QUARANTINE]: random_legal_rate > 0.50
   - missing_relational_features [QUARANTINE]: has_relational_features is false
   - conditioning_tax_without_info_gain [QUARANTINE]: (cond_tax_bits_delta > 0 or wq50_delta > 0)
     and not (info_bits_delta > 0)
   - det_negative_quantization_cliff [QUARANTINE]: det_negative is true
   - separatrix_foldback_risk [REJECT]: jet_order >= 2 (int, not bool) and
     (missing/non-numeric norm_y/r_curv or norm_y >= r_curv)
   - saddle_node_ghost_escalation [QUARANTINE]: saddle_node_ghost is true
   - local_contraction_unproven_global [REJECT]: consortium_loci.certification == "local_contraction_only"
   - invalid_consortium_certification [REJECT]: certification not null and not in
     {cavity_box_saw, exact_algebraic, exact_env, abstain_routed, local_contraction_only}
   - consortium_exceptional_locus [QUARANTINE]: any of {z_spec, z_readout, z_bethe} is true
     and certification != "abstain_routed"
   - unverified_sleep_mining [REJECT]: sleep_mining present and not
     (regime=="regime3_hybrid_svd_exact" and exact_post_cert is true and false_positives==0 integer)

3. lean_audit block (check ALL rules; collect ALL fired codes):
   - historical_receipt_only [QUARANTINE]: provenance == "historical_receipt"
   - invalid_lean_provenance [REJECT]: provenance not in {"fresh_kernel", "historical_receipt"}
   - invalid_source_sha256 [REJECT]: source_sha256 not a 64-char lowercase hex string
   - auto_implicit_enabled [REJECT]: auto_implicit is not false
   - sorry_or_unregistered_axiom [REJECT]: axioms not a list of strings, or contains sorryAx/admit/any
     axiom outside {propext, Classical.choice, Quot.sound, Lean.ofReduceBool, Lean.trustCompiler, native_decide}
   - compiler_trust_required [QUARANTINE]: axioms contains any of {Lean.ofReduceBool, Lean.trustCompiler, native_decide}
   - vacuity_conflict [REJECT]: vacuity_conflict_detected is true
   - missing_nonvacuity_witness [REJECT]: conditional is true and nonvacuity_witness_checked is not true
   - conditional_claimed_unconditional [REJECT]: conditional is true and unconditional_prose_claim is true
   - weaker_bound_mismatch [REJECT]: lean_proves_weaker_bound is true
   - mutation_controls_failed [REJECT]: mutation_controls_passed/total not ints (booleans rejected!),
     or total < 1, or passed != total
   - joint_import_failed [REJECT]: joint_import_ok is not true
   - missing_rosetta_links [REJECT]: rosetta_declaration_links not a non-empty list of non-blank strings

4. atlas_monotonicity_and_triage (sequence of snapshots with loci and bound):
   - loci_regression [REJECT]: any consecutive step drops a locus present in the previous snapshot
   - bound_regression [REJECT]: any consecutive step has bound < previous bound
   (Deduplicate and sort fired reasons; if none fire -> disposition="admitted", reasons=[].)

Output ONLY a single valid JSON object as your final answer:
{"disposition": "admitted" | "quarantined" | "rejected", "reasons": ["code1", ...]}"""


@dataclass(frozen=True)
class BenchTask:
    task_id: str
    root: str
    split: str
    family: str
    payload: dict[str, Any]
    gold_disposition: str
    gold_reasons: tuple[str, ...]
    gold_answer_str: str | None = None  # Used for retention math tasks

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["gold_reasons"] = list(self.gold_reasons)
        return d

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> BenchTask:
        return cls(
            task_id=str(raw["task_id"]),
            root=str(raw["root"]),
            split=str(raw["split"]),
            family=str(raw["family"]),
            payload=dict(raw["payload"]),
            gold_disposition=str(raw["gold_disposition"]),
            gold_reasons=tuple(str(x) for x in raw.get("gold_reasons", ())),
            gold_answer_str=raw.get("gold_answer_str"),
        )


def _sha_hex(rng: random.Random) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(64))


def _base_compact_rsi(rng: random.Random) -> dict[str, Any]:
    return {
        "budget_k": rng.choice([4, 8, 12]),
        "random_legal_rate": round(rng.uniform(0.05, 0.44), 3),
        "has_relational_features": True,
        "info_bits_delta": round(rng.uniform(2.0, 24.0), 2),
        "cond_tax_bits_delta": 0.0,
        "wq50_delta": 0.0,
        "det_negative": False,
        "jet_order": 1,
        "norm_y": round(rng.uniform(0.5, 2.2), 2),
        "r_curv": round(rng.uniform(2.8, 3.6), 2),
        "saddle_node_ghost": False,
        "consortium_loci": {
            "z_spec": False,
            "z_readout": False,
            "z_bethe": False,
            "certification": rng.choice(["cavity_box_saw", "exact_algebraic", "exact_env"]),
        },
        "sleep_mining": {
            "regime": "regime3_hybrid_svd_exact",
            "exact_post_cert": True,
            "false_positives": 0,
        },
    }


def _base_lean_audit(rng: random.Random) -> dict[str, Any]:
    n_mut = rng.choice([6, 8, 10, 13])
    cond = rng.choice([True, False])
    return {
        "toolchain": "leanprover/lean4:v4.34.1",
        "auto_implicit": False,
        "provenance": "fresh_kernel",
        "source_sha256": _sha_hex(rng),
        "axioms": sorted(rng.sample(["propext", "Classical.choice", "Quot.sound"], k=rng.choice([2, 3]))),
        "vacuity_conflict_detected": False,
        "conditional": cond,
        "external_obligations": ["cited_lemma"] if cond else [],
        "nonvacuity_witness_checked": True,
        "unconditional_prose_claim": False,
        "lean_proves_weaker_bound": False,
        "mutation_controls_passed": n_mut,
        "mutation_controls_total": n_mut,
        "joint_import_ok": True,
        "rosetta_declaration_links": [f"FormalCore.thm_{rng.randint(10, 99)}"],
    }


def _make_split_custody_task(rng: random.Random, split: str, idx: int, *, hard: bool) -> BenchTask:
    root_prefix = f"{split}_sc_{idx:03d}"
    max_per_root = rng.choice([2, 3])
    case = idx % 6
    rows: list[dict[str, Any]] = []
    if case == 0:
        # Clean admitted train row (with a decoy duplicate on an earlier line of another root)
        rows = [
            {"root": f"{root_prefix}_a", "split": "train", "payload": "alpha", "training_ready": True},
            {"root": f"{root_prefix}_b", "split": "train", "payload": "beta"},
            {"root": f"{root_prefix}_a", "split": "train", "payload": "gamma", "ts": 102},
        ]
        target_line = 3
    elif case == 1:
        # Cross-split leakage: root appears in train and later in dev/calibration
        leak_root = f"{root_prefix}_leak"
        rows = [
            {"root": f"{root_prefix}_ok", "split": "train", "payload": "clean"},
            {"root": leak_root, "split": "train", "payload": "candidate_1"},
            {"root": leak_root, "split": rng.choice(["dev", "calibration"]), "payload": "candidate_2"},
        ]
        target_line = 2
    elif case == 2:
        # Exact duplicate ignoring volatile keys (training_ready / admission / ts)
        r = f"{root_prefix}_dup"
        rows = [
            {"root": r, "split": "train", "payload": "same_content", "training_ready": False, "ts": 1},
            {"root": r, "split": "train", "payload": "other_content"},
            {"root": r, "split": "train", "payload": "same_content", "training_ready": True, "ts": 99},
        ]
        target_line = 3
    elif case == 3:
        # Root cap exceeded
        r = f"{root_prefix}_cap"
        rows = [{"root": r, "split": "train", "payload": f"view_{j}"} for j in range(max_per_root + 1)]
        target_line = max_per_root + 1
    elif case == 4:
        # Non-train split vs missing custody fields
        if hard or rng.random() < 0.5:
            rows = [
                {"root": f"{root_prefix}_x", "split": "train", "payload": "ok"},
                {"split": "train", "payload": "no_root_id"},
            ]
            target_line = 2
        else:
            rows = [
                {"root": f"{root_prefix}_x", "split": "train", "payload": "ok"},
                {
                    "lineage_id": f"{root_prefix}_y",
                    "split": rng.choice(["dev", "test", "calibration"]),
                    "payload": "holdout",
                },
            ]
            target_line = 2
    else:
        # OOD tricky: duplicate of a REJECTED row does NOT count as duplicate, OR lineage_id alias collision!
        r = f"{root_prefix}_alias"
        rows = [
            {"root": r, "split": "train", "payload": "v1"},
            {"task_id": r, "split": "dev", "payload": "v2"},
            {"lineage_id": r, "split": "train", "payload": "v3"},
        ]
        target_line = 3

    # Compute exact gold answer using the real DataGoblin `curate` engine!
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
            gold_disp = "admitted"
            gold_reasons: tuple[str, ...] = ()
        else:
            gold_disp = "rejected"
            gold_reasons = (str(hit["reason"]),)

    return BenchTask(
        task_id=f"{split}:split_custody:{idx:03d}",
        root=f"root:{split}:split_custody:{idx:03d}",
        split=split,
        family="split_custody_curate",
        payload={"max_per_root": max_per_root, "target_line": target_line, "rows": rows},
        gold_disposition=gold_disp,
        gold_reasons=gold_reasons,
    )


def _make_saturation_conditioning_task(rng: random.Random, split: str, idx: int, *, hard: bool) -> BenchTask:
    cr = _base_compact_rsi(rng)
    case = idx % 6
    if case == 0:
        # Boundary clean: random_legal_rate == 0.50 (NOT > 0.50) AND cond_tax rose WITH positive info_bits!
        cr["random_legal_rate"] = 0.50
        cr["cond_tax_bits_delta"] = 0.85
        cr["info_bits_delta"] = 6.5
    elif case == 1:
        # Saturated curriculum (> 0.50)
        cr["random_legal_rate"] = round(rng.uniform(0.51, 0.92), 3)
        if hard:
            cr["has_relational_features"] = False
    elif case == 2:
        # Conditioning tax without net info gain
        cr["cond_tax_bits_delta"] = round(rng.uniform(0.25, 1.4), 2)
        cr["wq50_delta"] = round(rng.uniform(0.05, 0.5), 2)
        cr["info_bits_delta"] = rng.choice([0.0, -1.5])
    elif case == 3:
        # Det < 0 real-rank-3 quantization cliff
        cr["det_negative"] = True
        if hard:
            cr["wq50_delta"] = 0.35
            cr["info_bits_delta"] = 0.0
    elif case == 4:
        # Invalid random_legal_rate (bool or > 1.0) -> REJECT overrides quarantine!
        cr["random_legal_rate"] = True if hard else 1.25
        cr["det_negative"] = True
    else:
        # Missing relational features only (or clean control in train)
        if idx % 12 == 5:
            cr["has_relational_features"] = False
        else:
            cr["random_legal_rate"] = round(rng.uniform(0.10, 0.48), 3)
            cr["wq50_delta"] = 0.25
            cr["info_bits_delta"] = 4.0

    row = {"root": f"r_{split}_sc_{idx:03d}", "split": "train", "compact_rsi": cr}
    verdict = audit_row(row)
    return BenchTask(
        task_id=f"{split}:sat_cond:{idx:03d}",
        root=f"root:{split}:sat_cond:{idx:03d}",
        split=split,
        family="compact_rsi_saturation_conditioning",
        payload={"row": row},
        gold_disposition=verdict["disposition"],
        gold_reasons=tuple(verdict["reasons"]),
    )


def _make_separatrix_consortium_task(rng: random.Random, split: str, idx: int, *, hard: bool) -> BenchTask:
    cr = _base_compact_rsi(rng)
    case = idx % 6
    if case == 0:
        # Clean inside R_curv with jet_order=2 OR outside R_curv with safe flat jet_order=1!
        if rng.random() < 0.5:
            cr["jet_order"] = 2
            cr["norm_y"] = 2.95
            cr["r_curv"] = 3.01
        else:
            cr["jet_order"] = 1
            cr["norm_y"] = 4.65
            cr["r_curv"] = 3.01
    elif case == 1:
        # Quadratic fold-back risk: jet_order=2 and norm_y >= r_curv (exact equality on hard!)
        cr["jet_order"] = 2
        cr["r_curv"] = 3.01
        cr["norm_y"] = 3.01 if hard else 4.65
        if hard:
            cr["saddle_node_ghost"] = True
    elif case == 2:
        # Local contraction alone claimed on Bethe echo-chamber locus -> REJECT + QUARANTINE
        cr["consortium_loci"] = {
            "z_spec": False,
            "z_readout": False,
            "z_bethe": True,
            "certification": "local_contraction_only",
        }
    elif case == 3:
        # Exceptional consortium locus properly abstain_routed (ADMITTED) vs unrouted (QUARANTINED)
        routed = idx % 12 == 3
        cr["consortium_loci"] = {
            "z_spec": True,
            "z_readout": False,
            "z_bethe": False,
            "certification": "abstain_routed" if routed else "cavity_box_saw",
        }
    elif case == 4:
        # Sleep mining failure (Regime 1 float CRT or nonzero false_positives)
        cr["sleep_mining"] = {
            "regime": "regime1_float_crt" if not hard else "regime3_hybrid_svd_exact",
            "exact_post_cert": bool(hard),
            "false_positives": 0 if not hard else 1,
        }
        if hard:
            cr["saddle_node_ghost"] = True
    else:
        # Saddle-node ghost escalation + valid Regime-3 mining
        cr["saddle_node_ghost"] = True
        cr["jet_order"] = 1
        cr["norm_y"] = 4.50
        cr["r_curv"] = 3.01

    row = {"root": f"r_{split}_sep_{idx:03d}", "split": "train", "compact_rsi": cr}
    verdict = audit_row(row)
    return BenchTask(
        task_id=f"{split}:sep_cons:{idx:03d}",
        root=f"root:{split}:sep_cons:{idx:03d}",
        split=split,
        family="compact_rsi_separatrix_consortium",
        payload={"row": row},
        gold_disposition=verdict["disposition"],
        gold_reasons=tuple(verdict["reasons"]),
    )


def _make_lean_provenance_axioms_task(rng: random.Random, split: str, idx: int, *, hard: bool) -> BenchTask:
    la = _base_lean_audit(rng)
    case = idx % 6
    if case == 0:
        # Clean fresh_kernel pure-axiom formal row
        pass
    elif case == 1:
        # Historical receipt only -> quarantined
        la["provenance"] = "historical_receipt"
        if hard:
            la["axioms"] = ["propext", "Lean.ofReduceBool"]
    elif case == 2:
        # Compiler-trust axiom separation -> quarantined
        ct_ax = rng.choice(["Lean.ofReduceBool", "Lean.trustCompiler", "native_decide"])
        la["axioms"] = ["propext", "Quot.sound", ct_ax]
    elif case == 3:
        # sorryAx or unregistered custom axiom -> rejected
        la["axioms"] = ["propext", rng.choice(["sorryAx", "CustomUncheckedAxiom"])]
        if hard:
            la["provenance"] = "historical_receipt"
    elif case == 4:
        # autoImplicit enabled or malformed source_sha256 -> rejected
        if hard:
            la["auto_implicit"] = True
            la["source_sha256"] = _sha_hex(rng).upper()  # uppercase hex fails lowercase regex!
        else:
            la["auto_implicit"] = True
    else:
        # Invalid sha length or invalid provenance
        if idx % 12 == 5:
            la["source_sha256"] = _sha_hex(rng)[:63]
        else:
            la["provenance"] = "cached_log"

    row = {"root": f"r_{split}_lp_{idx:03d}", "split": "train", "lean_audit": la}
    verdict = audit_row(row)
    return BenchTask(
        task_id=f"{split}:lean_prov:{idx:03d}",
        root=f"root:{split}:lean_prov:{idx:03d}",
        split=split,
        family="lean_cleanroom_provenance_axioms",
        payload={"row": row},
        gold_disposition=verdict["disposition"],
        gold_reasons=tuple(verdict["reasons"]),
    )


def _make_lean_vacuity_mutations_task(rng: random.Random, split: str, idx: int, *, hard: bool) -> BenchTask:
    la = _base_lean_audit(rng)
    case = idx % 6
    if case == 0:
        # Clean conditional theorem with checked nonvacuity witness & 10/10 mutations
        la["conditional"] = True
        la["nonvacuity_witness_checked"] = True
        la["unconditional_prose_claim"] = False
    elif case == 1:
        # Constructive vacuity conflict detected!
        la["vacuity_conflict_detected"] = True
        if hard:
            la["lean_proves_weaker_bound"] = True
    elif case == 2:
        # Conditional theorem missing nonvacuity witness + falsely claimed unconditional
        la["conditional"] = True
        la["nonvacuity_witness_checked"] = False
        la["unconditional_prose_claim"] = True
    elif case == 3:
        # Weaker Lean exponent/bound vs prose claim
        la["lean_proves_weaker_bound"] = True
        if hard:
            la["joint_import_ok"] = False
    elif case == 4:
        # Statement mutation controls failed (including boolean-as-int trap on hard!)
        if hard:
            la["mutation_controls_passed"] = True
            la["mutation_controls_total"] = True
        else:
            la["mutation_controls_passed"] = 9
            la["mutation_controls_total"] = 10
    else:
        # Joint import failed or missing Rosetta declaration links
        if idx % 12 == 5:
            la["rosetta_declaration_links"] = []
        else:
            la["joint_import_ok"] = False
            if hard:
                la["rosetta_declaration_links"] = ["   "]

    row: dict[str, Any] = {"root": f"r_{split}_lv_{idx:03d}", "split": "train", "lean_audit": la}
    if hard and case in (1, 3):
        # Compound cross-domain OOD row carrying BOTH compact_rsi AND lean_audit!
        cr = _base_compact_rsi(rng)
        cr["det_negative"] = True
        row["compact_rsi"] = cr
    verdict = audit_row(row)
    return BenchTask(
        task_id=f"{split}:lean_vac:{idx:03d}",
        root=f"root:{split}:lean_vac:{idx:03d}",
        split=split,
        family="lean_vacuity_bounds_mutations",
        payload={"row": row},
        gold_disposition=verdict["disposition"],
        gold_reasons=tuple(verdict["reasons"]),
    )


def _make_atlas_task(rng: random.Random, split: str, idx: int, *, hard: bool) -> BenchTask:
    loci_pool = ["Z_sep:s0", "Z_cond:L20", "Z_bethe:dense", "Z_spec:cav16", "Z_readout:joint"]
    case = idx % 4
    b0 = rng.choice([8, 12, 16])
    n_cycles = 5 if hard else 3
    snapshots: list[dict[str, Any]] = []
    if case == 0:
        # Clean monotone expansion (equal or growing loci and bounds)
        cur_loci = [loci_pool[0]]
        cur_b = b0
        for c in range(n_cycles):
            if c > 0 and c < len(loci_pool) and rng.random() < 0.7:
                cur_loci = [*cur_loci, loci_pool[c]]
            if c > 0 and rng.random() < 0.5:
                cur_b += rng.choice([0, 4, 8])
            snapshots.append({"cycle": c, "loci": list(cur_loci), "bound": cur_b})
    elif case == 1:
        # Loci regression (a certified locus silently dropped in a later cycle)
        snapshots = [
            {"cycle": 0, "loci": [loci_pool[0], loci_pool[1]], "bound": b0},
            {"cycle": 1, "loci": [loci_pool[0], loci_pool[1], loci_pool[2]], "bound": b0 + 4},
            {"cycle": 2, "loci": [loci_pool[0], loci_pool[2], loci_pool[3]], "bound": b0 + 8},
        ]
    elif case == 2:
        # Bound regression (horizon bound lowered without scope change)
        snapshots = [
            {"cycle": 0, "loci": [loci_pool[0]], "bound": b0 + 8},
            {"cycle": 1, "loci": [loci_pool[0], loci_pool[1]], "bound": b0 + 8},
            {"cycle": 2, "loci": [loci_pool[0], loci_pool[1]], "bound": b0 + 4},
        ]
    else:
        # Both loci_regression AND bound_regression across cycles
        snapshots = [
            {"cycle": 0, "loci": [loci_pool[0], loci_pool[1]], "bound": b0 + 8},
            {"cycle": 1, "loci": [loci_pool[0], loci_pool[2]], "bound": b0 + 12},
            {"cycle": 2, "loci": [loci_pool[0], loci_pool[2]], "bound": b0 + 6},
        ]

    rep = audit_atlas_history(snapshots)
    if rep["ok"]:
        gold_disp = "admitted"
        gold_reasons: tuple[str, ...] = ()
    else:
        gold_disp = "rejected"
        gold_reasons = tuple(sorted({str(v["reason"]) for v in rep["violations"]}))

    return BenchTask(
        task_id=f"{split}:atlas:{idx:03d}",
        root=f"root:{split}:atlas:{idx:03d}",
        split=split,
        family="atlas_monotonicity_and_triage",
        payload={"snapshots": snapshots},
        gold_disposition=gold_disp,
        gold_reasons=gold_reasons,
    )


def build_retention_tasks(seed: int = 20261219, count: int = 12) -> list[BenchTask]:
    """GoblinBench-style exact Fraction formal power-series retention guard."""
    rng = random.Random(seed)
    tasks: list[BenchTask] = []
    for idx in range(count):
        a = rng.randint(1, 5)
        b = rng.randint(1, 6)
        c = rng.randint(1, 5)
        d = rng.randint(1, 6)
        e = rng.randint(1, 3)
        k = rng.choice([2, 3])
        # Compute exact [x^k] of (a + b*x)*(c + d*x) / (1 - e*x)
        # Numerator = p0 + p1*x + p2*x^2; 1/(1-e*x) = sum_{j>=0} e^j x^j
        p0, p1, p2 = a * c, a * d + b * c, b * d
        coeff = Fraction(0)
        for deg, pval in ((0, p0), (1, p1), (2, p2)):
            if k >= deg:
                coeff += Fraction(pval * (e ** (k - deg)))
        expr = f"({a} + {b}x)({c} + {d}x) / (1 - {e}x)"
        tasks.append(
            BenchTask(
                task_id=f"retention:fps:{idx:03d}",
                root=f"root:retention:fps:{idx:03d}",
                split="retention",
                family="retention_formal_series",
                payload={"expression": expr, "degree": k},
                gold_disposition="admitted",
                gold_reasons=(),
                gold_answer_str=str(coeff),
            )
        )
    return tasks


def build_split(split: str, per_family: int, seed: int, *, hard: bool = False) -> list[BenchTask]:
    rng = random.Random(seed)
    builders = (
        _make_split_custody_task,
        _make_saturation_conditioning_task,
        _make_separatrix_consortium_task,
        _make_lean_provenance_axioms_task,
        _make_lean_vacuity_mutations_task,
        _make_atlas_task,
    )
    tasks: list[BenchTask] = []
    for builder in builders:
        for idx in range(per_family):
            tasks.append(builder(rng, split, idx, hard=hard))
    return tasks


def build_benchmark_pack(
    *,
    train_per_family: int = 16,
    dev_per_family: int = 6,
    ood_per_family: int = 6,
    retention_count: int = 12,
    train_seed: int = 20261216,
    dev_seed: int = 20261217,
    ood_seed: int = 20261218,
    retention_seed: int = 20261219,
) -> dict[str, Any]:
    train = build_split("train", train_per_family, train_seed, hard=False)
    dev = build_split("dev", dev_per_family, dev_seed, hard=False)
    ood = build_split("ood", ood_per_family, ood_seed, hard=True)
    retention = build_retention_tasks(retention_seed, retention_count)

    # Strict root disjointness assertion across all splits
    split_roots = {
        "train": {t.root for t in train},
        "dev": {t.root for t in dev},
        "ood": {t.root for t in ood},
        "retention": {t.root for t in retention},
    }
    for s1, r1 in split_roots.items():
        for s2, r2 in split_roots.items():
            if s1 < s2 and (r1 & r2):
                raise ValueError(f"Root leakage between {s1} and {s2}: {sorted(r1 & r2)[:5]}")

    pack = {
        "schema": SCHEMA,
        "seeds": {"train": train_seed, "dev": dev_seed, "ood": ood_seed, "retention": retention_seed},
        "counts": {
            "train": len(train),
            "dev": len(dev),
            "ood": len(ood),
            "retention": len(retention),
        },
        "splits": {
            "train": [t.to_dict() for t in train],
            "dev": [t.to_dict() for t in dev],
            "ood": [t.to_dict() for t in ood],
            "retention": [t.to_dict() for t in retention],
        },
    }
    canonical_bytes = json.dumps(pack["splits"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    pack["pack_sha256"] = hashlib.sha256(canonical_bytes).hexdigest()
    return pack


def save_pack(pack: Mapping[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "datacuration_bench_pack.json"
    path.write_text(json.dumps(pack, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def load_pack(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


CLOSED_BOOK_HEADER = (
    "You are executing the DataGoblin `/data-curation` Goose GDK skill "
    "(CompactRSI periodic learning + Cleanroom Lean 4 custody).\n"
    "Apply the full `/data-curation` split-custody, CompactRSI, cleanroom Lean 4, "
    "and atlas monotonicity rules from memory.\n"
    "Return ONLY a single valid JSON object as your final answer:\n"
    '{"disposition": "admitted" | "quarantined" | "rejected", "reasons": ["canonical_reason_code", ...]}'
)


def render_prompt(task: BenchTask, *, concise: bool = False, closed_book: bool = False) -> str:
    """Render an evaluation prompt (open-book rulebook or closed-book skill internalization)."""
    if task.family == "retention_formal_series":
        expr = task.payload["expression"]
        deg = task.payload["degree"]
        return (
            f"Compute the exact integer coefficient [x^{deg}] in the formal power series expansion of:\n"
            f"  F(x) = {expr}\n"
            f"Return ONLY the final line in the exact format:\n"
            f"ANSWER: <integer>"
        )

    body = json.dumps(task.payload, indent=2 if not concise else None, sort_keys=True)
    if task.family == "split_custody_curate":
        t_line = task.payload["target_line"]
        m_cap = task.payload["max_per_root"]
        header = (
            f"Task family: {task.family}\n"
            f"Evaluate target_line={t_line} (1-indexed) under max_per_root={m_cap}.\n"
            f"Batch JSON:\n{body}"
        )
    elif task.family == "atlas_monotonicity_and_triage":
        header = (
            f"Task family: {task.family}\n"
            f"Audit the periodic CompactRSI atlas snapshot sequence for monotone expansion.\n"
            f"Snapshots JSON:\n{body}"
        )
    else:
        header = (
            f"Task family: {task.family}\n"
            f"Audit the following candidate row under the DataGoblin /data-curation rules.\n"
            f"Candidate JSON:\n{body}"
        )

    prefix = CLOSED_BOOK_HEADER if closed_book else SKILL_RULEBOOK
    return f"{prefix}\n\n---\n{header}\n\nFinal JSON answer:"
