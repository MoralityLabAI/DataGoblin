"""Run the Goose GDK /data-curation skill workflow end-to-end on DataCuration-Bench."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from datagoblin.hillclimb.curate import curate as run_curate
from datagoblin.hillclimb.curation_audit import audit_atlas_history, audit_inputs, audit_skills_dir

from .grading import grade_prediction, summarize_rows
from .tasks import ALL_REASON_CODES, DISPOSITIONS, BenchTask, build_benchmark_pack, save_pack


def run_skill_qualification(
    out_dir: Path,
    *,
    skills_dir: Path,
    train_per_family: int = 16,
    dev_per_family: int = 6,
    ood_per_family: int = 6,
) -> dict[str, Any]:
    """Execute /data-curation checks + generate pack + verify anti-saturation & exact oracle."""
    out_dir.mkdir(parents=True, exist_ok=True)
    skills_report = audit_skills_dir(skills_dir)

    pack = build_benchmark_pack(
        train_per_family=train_per_family,
        dev_per_family=dev_per_family,
        ood_per_family=ood_per_family,
    )
    pack_path = save_pack(pack, out_dir)

    # 1. Run curation_audit on all row-based train candidates, then feed admitted rows to curate!
    train_tasks = [BenchTask.from_dict(r) for r in pack["splits"]["train"]]
    row_candidates = [t.payload["row"] for t in train_tasks if "row" in t.payload]
    cand_jsonl = out_dir / "skill_run_candidates.jsonl"
    cand_jsonl.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in row_candidates), encoding="utf-8")
    audit_report = audit_inputs([cand_jsonl], out_dir / "curation_audit_out")

    curate_manifest = run_curate([out_dir / "curation_audit_out" / "admitted.jsonl"], out_dir / "curate_out")

    # 2. Verify atlas histories via audit_atlas_history
    atlas_tasks = [t for t in train_tasks if t.family == "atlas_monotonicity_and_triage"]
    atlas_checks = [audit_atlas_history(t.payload["snapshots"])["ok"] for t in atlas_tasks]

    # 3. Anti-saturation check: random legal baseline on dev + ood must stay well below 0.50!
    rng = random.Random(20261216)
    random_rows: dict[str, dict[str, Any]] = {}
    oracle_rows: dict[str, dict[str, Any]] = {}
    for split_name in ("dev", "ood", "retention"):
        tasks = [BenchTask.from_dict(r) for r in pack["splits"][split_name]]
        rand_grades = []
        orac_grades = []
        for t in tasks:
            if t.family == "retention_formal_series":
                rand_resp = f"ANSWER: {rng.randint(1, 200)}"
                orac_resp = f"ANSWER: {t.gold_answer_str}"
            else:
                r_disp = rng.choice(DISPOSITIONS)
                r_codes = [] if r_disp == "admitted" else sorted(rng.sample(ALL_REASON_CODES, k=rng.choice([1, 2])))
                rand_resp = json.dumps({"disposition": r_disp, "reasons": r_codes})
                orac_resp = json.dumps({"disposition": t.gold_disposition, "reasons": list(t.gold_reasons)})
            rand_grades.append(grade_prediction(t, rand_resp))
            orac_grades.append(grade_prediction(t, orac_resp))
        random_rows[split_name] = summarize_rows(rand_grades)
        oracle_rows[split_name] = summarize_rows(orac_grades)

    receipt = {
        "schema": "dg.datacuration_bench.skill_run.v1",
        "pack_path": pack_path.name,
        "pack_sha256": pack["pack_sha256"],
        "counts": pack["counts"],
        "skills_audit": skills_report,
        "curation_audit_counts": audit_report["counts"],
        "curation_audit_reasons": audit_report["reasons"],
        "curate_manifest_admitted": curate_manifest["admitted"],
        "curate_leakage_roots": curate_manifest["leakage_roots"],
        "atlas_monotone_count": sum(atlas_checks),
        "atlas_regression_count": len(atlas_checks) - sum(atlas_checks),
        "anti_saturation_random_legal": {k: v["exact_match"] for k, v in random_rows.items()},
        "oracle_self_check": {k: v["exact_match"] for k, v in oracle_rows.items()},
        "gates": {
            "SKILLS_INTEGRITY_PASS": bool(skills_report["ok"]),
            "ZERO_LEAKAGE_PASS": curate_manifest["leakage_roots"] == 0,
            "ORACLE_PARITY_PASS": all(v["exact_match"] == 1.0 for v in oracle_rows.values()),
            "ANTI_SATURATION_PASS": (
                random_rows["dev"]["exact_match"] < 0.20 and random_rows["ood"]["exact_match"] < 0.20
            ),
        },
    }
    (out_dir / "skill_run_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description="Run /data-curation skill qualification and generate DataCuration-Bench.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--skills-dir", type=Path, default=Path("gdk/skills"))
    args = ap.parse_args()
    receipt = run_skill_qualification(args.out, skills_dir=args.skills_dir)
    print(json.dumps({"pack_sha256": receipt["pack_sha256"], "gates": receipt["gates"],
                      "anti_saturation_random_legal": receipt["anti_saturation_random_legal"],
                      "curation_audit_counts": receipt["curation_audit_counts"]}, sort_keys=True))
    return 0 if all(receipt["gates"].values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
