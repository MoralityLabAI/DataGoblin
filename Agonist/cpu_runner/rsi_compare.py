"""Report paired student/teacher search evidence from pinned held-out receipts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .rsi_runtime import file_sha256
from .rsi_search import summarize_confirm
from .rsi_worker import digest, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--custody", type=Path, required=True)
    p.add_argument("--custody-sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if (args.out.exists() or file_sha256(args.manifest) != digest(args.manifest_sha256)
            or file_sha256(args.custody) != digest(args.custody_sha256)):
        p.error("fresh output and pinned operator manifests required")
    custody = json.loads(args.custody.read_text())
    train, heldout = set(custody["train"]), set(custody["heldout"])
    if train & heldout:
        p.error("overlapping root custody")
    receipts = []
    for record in json.loads(args.manifest.read_text()):
        path = Path(record["path"])
        if file_sha256(path) != digest(record["sha256"]):
            p.error("receipt digest mismatch")
        receipt = json.loads(path.read_text())
        roots = set(receipt["root_hashes"])
        if not roots or not roots <= heldout or roots & train:
            p.error("receipt outside confirmation custody")
        receipts.append(receipt)
    if not receipts:
        p.error("no confirmation receipts")
    write_json(args.out, summarize_confirm(receipts, "retrieval", "student"))


if __name__ == "__main__":
    main()
