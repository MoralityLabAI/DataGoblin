"""Export compact, traceable projections of immutable BASIL-DG-01 receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def student_projection(path: Path) -> dict:
    raw = path.read_bytes()
    summary = json.loads(raw)
    for fit in [*summary["baseline"], *summary["runs"]]:
        evaluation = fit["evaluation"]
        cases = evaluation.pop("cases")
        evaluation["prediction_counts"] = dict(Counter(str(case["prediction"]) for case in cases))
        evaluation["eos_terminated"] = sum(case["stop_seen"] for case in cases)
        evaluation["per_root_records_in_bundle"] = True
    summary["projection"] = {
        "scope": "all fit aggregates and hashes; per-root predictions reside in the source bundle",
        "raw_receipt_sha256": hashlib.sha256(raw).hexdigest(),
        "raw_archive_member": "student/summary.json",
        "archive": "basil_dg01_cpu_receipts.tar.gz",
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = student_projection(args.student)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"raw_receipt_sha256": result["projection"]["raw_receipt_sha256"],
                      "projected_bytes": args.out.stat().st_size}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
