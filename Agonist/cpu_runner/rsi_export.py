"""RSI-06: export only independently approved real train-split trajectories."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .rsi_runtime import file_sha256
from .rsi_search import accepted_result
from .rsi_worker import digest


def export_receipt(receipt, approval, train_roots, heldout_roots):
    roots = set(receipt.get("root_hashes", []))
    if (receipt.get("schema") != "rsi-runtime-search-v1" or receipt.get("split") != "train"
            or receipt.get("fixture") is not False or not roots
            or not roots <= train_roots or roots & heldout_roots):
        raise ValueError("receipt outside train custody")
    if approval.get("independently_verified") is not True or not approval.get("reviewer"):
        raise ValueError("independent approval required")
    reviewed = {(r["arm"], r["attempt"]) for r in approval["trials"]}
    search = receipt["search"]
    repeats, min_gain = receipt["repeats"], receipt["min_gain"]
    if repeats < 3 or min_gain < 0.03:
        raise ValueError("weakened qualification gate")
    rows = []
    for arm in search["arms"]:
        for trial in arm["trials"]:
            key = (arm["arm"], trial["attempt"])
            if key not in reviewed:
                continue
            evidence = trial.get("evidence", {})
            if not accepted_result(evidence, repeats, min_gain) or not trial.get("eligible"):
                raise ValueError("approval points to ineligible trial")
            if len(evidence["trials"]) != repeats or not all(
                set(pair) == {"A", "B"} and all(v.get("parity") is True for v in pair.values())
                for pair in evidence["trials"]
            ):
                raise ValueError("missing paired correctness evidence")
            rows.append({
                "schema": "rsi-verified-trajectory-v1", "split": "train", "fixture": False,
                "source_receipt_sha256": approval["receipt_sha256"], "reviewer": approval["reviewer"],
                "root_hashes": sorted(roots), "context": search["context"], "arm": arm["arm"],
                "profile": trial["profile"], "median_speedup": evidence["median_speedup"],
                "paired_speedups": evidence["paired_speedups"], "verdict": evidence["verdict"],
                "verified": True, "messages": [
                    {"role": "user", "content": json.dumps({
                        "objective": "select a correctness-preserving CPU dispatch profile",
                        "context": search["context"], "catalog": receipt["requested_profiles"],
                    }, sort_keys=True)},
                    {"role": "assistant", "content": json.dumps({
                        "profile": trial["profile"], "verified_paired_speedups": evidence["paired_speedups"],
                        "restored_baseline": True,
                    }, sort_keys=True)},
                ],
            })
            reviewed.remove(key)
    if reviewed:
        raise ValueError("unknown reviewed trial")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--approval", type=Path, required=True)
    p.add_argument("--approval-sha256", required=True)
    p.add_argument("--custody", type=Path, required=True)
    p.add_argument("--custody-sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("fresh export required")
    if (file_sha256(args.approval) != digest(args.approval_sha256)
            or file_sha256(args.custody) != digest(args.custody_sha256)):
        p.error("operator manifest digest mismatch")
    approvals = json.loads(args.approval.read_text())
    custody = json.loads(args.custody.read_text())
    train = {digest(x) for x in custody["train"]}
    heldout = {digest(x) for x in custody["heldout"]}
    if train & heldout:
        p.error("overlapping root custody")
    rows, seen = [], set()
    for approval in approvals:
        path = Path(approval["receipt"])
        sha = digest(approval["receipt_sha256"])
        if sha in seen or file_sha256(path) != sha:
            p.error("duplicate or mismatched receipt")
        seen.add(sha)
        rows.extend(export_receipt(json.loads(path.read_text()), approval, train, heldout))
    if not rows:
        p.error("no independently approved eligible train trajectories")
    with args.out.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
