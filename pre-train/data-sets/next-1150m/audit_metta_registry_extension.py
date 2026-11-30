"""Exhaust the reviewed small-source MeTTa registry after the initial 3M cap."""
from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

from audit_metta_native import METTA, inventory_checkout, source_rows
from audit_wholesale_sources import digest
from harvest_public_code import tokenizer

PRIOR_SHA = "3bbe00d13aa45cde47bd5247ee5dca15cfe3d1a71c28cf12985bcaee424bb13e"
PRIOR_POSITIONS = 2999994
PRIOR_FILES = 3110
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"


def audit(indexes, out):
    out.mkdir(parents=True, exist_ok=False)
    prior = indexes / "aleph-first-tranche-metta-index" / "selected-files.jsonl"
    if digest(prior) != PRIOR_SHA:
        raise ValueError("prior MeTTa manifest mismatch")
    roots, norms, counts = set(), set(), Counter()
    with prior.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            roots.add(r["root"])
            norms.add(r["normalized_sha256"])
            counts["positions"] += r["positions"]
            counts["files"] += 1
    if counts != {"positions": PRIOR_POSITIONS, "files": PRIOR_FILES}:
        raise ValueError("prior MeTTa accounting mismatch")
    prior_counts = dict(counts)
    counts.clear()
    tok = tokenizer()
    tmp, inv_repo, inv_commit = inventory_checkout()
    sources = sorted((s for s in METTA["sources"]
                      if s.get("admission_status") == "candidate_path_review_required"
                      and s.get("license_spdx") in {"MIT", "Apache-2.0"}
                      and s.get("inventory_path")), key=lambda x: x["repository"].casefold())
    reports = []
    index = out/"selected-files.jsonl"
    try:
        with index.open("w", encoding="utf-8") as f:
            for source in sources:
                if counts["positions"] >= 17_000_006-32:
                    break
                budget = min(5_000_000, 17_000_006-counts["positions"])
                try:
                    rows, new_norms, report = source_rows(source, "metta", budget, norms, tok,
                                                         (inv_repo, inv_commit))
                except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
                    reports.append({"repo": source["repository"], "status": "source_hold",
                                    "error": type(exc).__name__})
                    continue
                local = Counter()
                for row in rows:
                    if row["root"] in roots:
                        local["root_hold_positions"] += row["positions"]
                        continue
                    roots.add(row["root"])
                    f.write(json.dumps(row, sort_keys=True)+"\n")
                    local["positions"] += row["positions"]
                    local["files"] += 1
                norms.update(new_norms)
                counts.update(local)
                reports.append({**report, "after_root_filter": dict(local)})
                print(json.dumps(reports[-1]), flush=True)
    finally:
        tmp.cleanup()
    result = {"schema": "aleph.metta-registry-extension.v1", "prior_counts": prior_counts,
              "prior_index_sha256": PRIOR_SHA, "counts": dict(counts), "repositories": reports,
              "target_positions": 17_000_006, "selected_index_sha256": digest(index),
              "tokenizer_sha256": TOKENIZER_SHA, "admitted_positions": 0,
              "training_ready": False, "boundary": "Source-only, strict reviewed small-file scope, "
              "no bulk graph or ambiguous-license expansion. Private history/eval review pending."}
    (out/"receipt.json").write_text(json.dumps(result, sort_keys=True, indent=2)+"\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--indexes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    audit(a.indexes, a.out)
