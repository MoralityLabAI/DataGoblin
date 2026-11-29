#!/usr/bin/env python3
"""Build unapproved RT-02 decision sidecars from exact original-source joins.

Inputs are JSONL join packets exported by the local steward from pinned original
files. No network access, no title-based fuzzy joins, no automatic approval.
Each packet has a flat staged Parquet row and one of the two source-specific
payloads below; output binds a proposed decision and the original staged row.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from datagoblin.research_taste.rt02 import (
    bound_receipt, canonical, proposal_judgment, review_revision, sha256,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--join-packets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--review-queue", type=Path, required=True)
    a = parser.parse_args()
    if a.out.exists() or a.review_queue.exists() or a.out == a.review_queue:
        raise ValueError("new distinct output paths required")
    seen = set()
    with a.join_packets.open(encoding="utf-8") as src, a.out.open("x", encoding="utf-8") as dest, a.review_queue.open("x", encoding="utf-8") as review:
        for line in src:
            if not line.strip():
                continue
            packet = json.loads(line)
            row = packet["row"]
            eid = row["episode_id"]
            if eid in seen:
                raise ValueError("duplicate episode; choose one decision per root")
            seen.add(eid)
            if packet["kind"] == "proposal_judgment":
                d = proposal_judgment(row, packet["proposal"])
            elif packet["kind"] == "review_score_update":
                d = review_revision(row, packet["review"], packet["thread"], packet["original_review"])
            else:
                raise ValueError("unsupported join packet kind")
            dest.write(canonical(d) + "\n")
            review.write(canonical({
                "episode_id": eid, "episode_binding": bound_receipt(row),
                "decision_binding": sha256(canonical(d)),
                "approved": False, "decision_chronology": False,
                "source_event_order": d["source_event_order"],
            }) + "\n")


if __name__ == "__main__":
    main()
