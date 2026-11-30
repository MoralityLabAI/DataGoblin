"""RSI-06: export only independently approved real train-split trajectories."""
from __future__ import annotations

import argparse
import hashlib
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
    if len(reviewed) != len(approval["trials"]):
        raise ValueError("duplicate approval")
    catalog = receipt["requested_profiles"]
    root_id = hashlib.sha256(json.dumps(sorted(roots)).encode()).hexdigest()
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
            chosen = trial["candidate_id"]
            if type(chosen) is not int or not 0 <= chosen < len(catalog) or catalog[chosen] != trial["profile"]:
                raise ValueError("candidate catalog mismatch")
            # Train the actual selector response schema; measured evidence stays in metadata.
            prior = [t for t in arm["trials"] if t["attempt"] < trial["attempt"] and "profile" in t]
            used = {t["candidate_id"] for t in prior}
            task = {
                "objective": "minimize decode time while preserving all outputs",
                "candidate_catalog": [{"id": i, **p} for i, p in enumerate(catalog) if i not in used],
                "prior_trials": [{k: t[k] for k in ("candidate_id", "profile", "verdict", "median_speedup")}
                                 for t in prior],
            }
            if arm["arm"] in ("profiler", "mechanistic", "retrieval", "student"):
                task["baseline_decode_phases"] = arm["baseline_decode_phases"]
            if arm["arm"] in ("mechanistic", "retrieval", "student"):
                task["mechanistic_context"] = search["context"]
            if arm["arm"] in ("retrieval", "student"):
                task["verified_train_memory"] = arm["verified_train_memory"]
            rows.append({
                "schema": "rsi-verified-trajectory-v1", "split": "train", "fixture": False,
                "source_receipt_sha256": approval["receipt_sha256"], "reviewer": approval["reviewer"],
                "root_hashes": sorted(roots), "root_id": root_id, "family": "rsi_runtime_search",
                "context": search["context"], "arm": arm["arm"],
                "profile": trial["profile"], "median_speedup": evidence["median_speedup"],
                "paired_speedups": evidence["paired_speedups"], "verdict": evidence["verdict"],
                "verified": True, "messages": [
                    {"role": "system", "content": "Select exactly one remaining profile. Return JSON only: "
                     '{"id": integer, "reason": "short falsifiable explanation"}. Do not write or execute code.'},
                    {"role": "user", "content": json.dumps(task, sort_keys=True)},
                    {"role": "assistant", "content": json.dumps({
                        "id": chosen,
                        "reason": "Test the candidate for lower decode time under the fixed numerical parity gate.",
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
    presentations = {}
    for approval in approvals:
        path = Path(approval["receipt"])
        sha = digest(approval["receipt_sha256"])
        if sha in seen or file_sha256(path) != sha:
            p.error("duplicate or mismatched receipt")
        seen.add(sha)
        for row in export_receipt(json.loads(path.read_text()), approval, train, heldout):
            if any(presentations.get(root, 0) >= 4 for root in row["root_hashes"]):
                p.error("approved export exceeds per-root presentation cap")
            for root in row["root_hashes"]:
                presentations[root] = presentations.get(root, 0) + 1
            rows.append(row)
    if not rows:
        p.error("no independently approved eligible train trajectories")
    with args.out.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
