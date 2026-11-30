"""Expand the pinned native report inventory, without running source code."""
from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

from audit_metta_native import source_rows
from audit_wholesale_sources import digest
from harvest_public_code import tokenizer

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "native-expansion-plan.json").read_text())


def audit(indexes, out):
    out.mkdir(parents=True, exist_ok=False)
    prior = indexes / "aleph-first-tranche-native-index" / "selected-files.jsonl"
    if digest(prior) != PLAN["prior_index_sha256"]:
        raise ValueError("prior native index mismatch")
    roots, known = set(), set()
    prior_count = 0
    with prior.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            roots.add(row["root"])
            known.add(row["normalized_sha256"])
            prior_count += row["positions"]
    if prior_count != PLAN["prior_positions"]:
        raise ValueError("prior token count mismatch")
    tok = tokenizer()
    reports, counts = [], Counter()
    dest = out / "selected-files.jsonl"
    with dest.open("w", encoding="utf-8") as f:
        for source in PLAN["repositories"]:
            budget = min(PLAN["per_repository_positions"], PLAN["max_new_positions"] - counts["positions"])
            if budget < 32:
                break
            try:
                rows, norms, report = source_rows(source, "native", budget, known, tok)
            except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
                reports.append({"repo": source["repo"], "status": "source_hold", "error": type(exc).__name__})
                continue
            local = Counter()
            for row in rows:
                if row["root"] in roots:
                    local["root_hold_positions"] += row["positions"]
                    continue
                roots.add(row["root"])
                f.write(json.dumps(row, sort_keys=True) + "\n")
                local["positions"] += row["positions"]
                local["files"] += 1
            known.update(norms)
            counts.update(local)
            reports.append({**report, "after_root_filter": dict(local)})
            print(json.dumps(reports[-1]), flush=True)
    result = {
        "schema": "aleph.native-research-expansion.receipt.v1",
        "counts": dict(counts), "prior_positions": prior_count, "repositories": reports,
        "selected_index_sha256": digest(dest), "plan_sha256": digest(HERE / "native-expansion-plan.json"),
        "prior_index_sha256": PLAN["prior_index_sha256"], "admitted_positions": 0, "training_ready": False,
        "boundary": "Additional report pointers only; source review and full historical dedup pending.",
    }
    (out / "receipt.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--indexes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    audit(a.indexes, a.out)
