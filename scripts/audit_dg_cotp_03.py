"""CPU-only preflight for the DG-COTP-03 evidence upgrade."""
from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

from datagoblin.training_gym.dg_cotp_02.allocation_v2 import (
    Action,
    allocation_oracle,
    xor_memory_control,
)
from datagoblin.training_gym.dg_cotp_02.evidence_v2 import assess_claims, audit_legacy


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--reports", type=Path, default=Path("reports/dg_cotp_02"))
    p.add_argument("--claim-ledger", type=Path)
    p.add_argument("--artifact-root", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = {"archive": audit_legacy(args.reports),
              "xor": [xor_memory_control(e) for e in
                      (Fraction(0), Fraction(1, 100), Fraction(1, 10), Fraction(1, 2))],
              "allocation": allocation_oracle(
                  (Fraction(1), Fraction(2)),
                  (Action(0, "high", 1, Fraction(1, 2)),
                   Action(0, "xhigh", 2, Fraction(2, 3)),
                   Action(1, "high", 2, Fraction(1, 3)),
                   Action(1, "xhigh", 3, Fraction(3, 4))),
                  5),
              "claim_audit": None, "paid_calls": 0}
    if args.claim_ledger:
        if args.artifact_root is None:
            p.error("--artifact-root is required with --claim-ledger")
        ledger = json.loads(args.claim_ledger.read_text(encoding="utf-8"))
        result["claim_audit"] = assess_claims(ledger["claims"], ledger["receipts"], args.artifact_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
