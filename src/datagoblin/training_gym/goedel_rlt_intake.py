"""GODEL-RLT-01: quarantine audit of operator-normalized proof trajectories.

No teacher commands are executed. Receipt inputs must come from a trusted
independent replay operator; digest binding does not authenticate that operator.
No raw V3 field names are assumed, and no training corpus is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

DATASET = "PrincetonPLI/Goedel-Prover-V3-train"
SHA = re.compile(r"[0-9a-f]{64}")
REVISION = re.compile(r"[0-9a-f]{40}")
OUTCOMES = {"reject", "progress", "closed"}


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def inspect_source() -> dict:
    """Fetch only public Hub metadata; no data shards, code or model weights."""
    url = f"https://huggingface.co/api/datasets/{DATASET}"
    with urlopen(url, timeout=30) as response:
        raw = response.read(8 * 1024 * 1024 + 1)
    require(len(raw) <= 8 * 1024 * 1024, "metadata exceeds cap")
    info = json.loads(raw)
    revision = info.get("sha", "")
    require(bool(REVISION.fullmatch(revision)), "missing immutable source revision")
    return {
        "dataset": DATASET,
        "revision": revision,
        "metadata_sha256": hashlib.sha256(raw).hexdigest(),
        "reported_license": (info.get("cardData") or {}).get("license"),
        "files": sorted(item["rfilename"] for item in info.get("siblings", [])),
        "training_ready": False,
    }


def audit(
    rows: list[dict],
    receipts: list[dict],
    cohort: dict,
) -> dict:
    """Count admissible projection candidates, not independently verified proofs."""
    revision = cohort["source_revision"]
    require(bool(REVISION.fullmatch(revision)), "invalid source revision")
    verifier = cohort["verifier_sha256"]
    require(bool(SHA.fullmatch(verifier)), "invalid verifier digest")
    train = set(cohort["train_roots"])
    reserved = set(cohort["reserved_roots"])
    require(bool(train) and not train & reserved, "cohort overlap or empty TRAIN")
    require(bool(cohort["rights_receipt_sha256"]) and bool(
        SHA.fullmatch(cohort["rights_receipt_sha256"])
    ), "rights receipt required")

    lookup = {}
    for receipt in receipts:
        key = (receipt["trajectory_id"], receipt["visit"])
        require(key not in lookup, "duplicate receipt")
        lookup[key] = receipt

    ids = set()
    used = set()
    theorem_roots = {}
    counts = Counter()
    eligible_roots = set()
    for row in rows:
        trajectory = row["trajectory_id"]
        require(trajectory not in ids, "duplicate trajectory")
        ids.add(trajectory)
        root = row["root"]
        theorem = digest(row["statement"])
        previous_root = theorem_roots.setdefault(theorem, root)
        require(previous_root == root, "exact theorem appears in distinct roots")
        require(row["source_revision"] == revision, "row source mismatch")
        if root not in train:
            counts["quarantined_trajectories"] += 1
            continue
        events = row["events"]
        require(bool(events), "empty trajectory")
        require(len(events) <= 4096, "trajectory event cap exceeded")
        closed = False
        current = events[0]["before"]
        rejected = False
        local = Counter()
        for visit, event in enumerate(events):
            require(not closed, "events after proof closure")
            require(event["before"] == current, "broken state chain")
            key = (trajectory, visit)
            require(key in lookup, "missing independent receipt")
            receipt = lookup[key]
            used.add(key)
            expected = {
                "source_revision": revision,
                "verifier_sha256": verifier,
                "theorem_sha256": theorem,
                "before_sha256": digest(current),
                "candidate_sha256": digest(event["candidate"]),
            }
            require(all(receipt.get(k) == v for k, v in expected.items()), "receipt mismatch")
            outcome = receipt["outcome"]
            require(outcome in OUTCOMES, "inconclusive or unsupported verdict")
            next_state = receipt["next_state"]
            if outcome == "reject":
                require(next_state == current, "rejected tactic mutated state")
                rejected = True
                local["rejected_steps"] += 1
            else:
                local["verified_transition_candidates"] += 1
                if rejected:
                    local["repair_candidates"] += 1
                rejected = False
                current = next_state
                closed = outcome == "closed"
                if closed:
                    require(not next_state, "closed receipt has remaining state")
                else:
                    require(bool(next_state), "progress receipt has no state")
        if closed:
            counts.update(local)
            counts["closed_trajectory_candidates"] += 1
            eligible_roots.add(root)
        else:
            counts["unclosed_trajectories"] += 1
    return {
        "source_revision": revision,
        "verifier_sha256": verifier,
        "input_trajectories": len(rows),
        "eligible_roots": len(eligible_roots),
        "unused_receipts": len(lookup) - len(used),
        "counts": dict(sorted(counts.items())),
        "training_ready": False,
    }


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inspect")
    check = sub.add_parser("audit")
    check.add_argument("--rows", required=True, type=Path)
    check.add_argument("--receipts", required=True, type=Path)
    check.add_argument("--cohort", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "inspect":
        result = inspect_source()
    else:
        result = audit(
            read_jsonl(args.rows),
            read_jsonl(args.receipts),
            json.loads(args.cohort.read_text(encoding="utf-8")),
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
