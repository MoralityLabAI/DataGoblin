"""Exact conditional view-cap envelope from a verified public v4 artifact."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

EXPECTED = "5027bb4d49de94cf96bea9931f66bb0b737cf319fdcf27c391126f1d7923438c"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def envelope(path: Path):
    require(hashlib.sha256(path.read_bytes()).hexdigest() == EXPECTED, "artifact mismatch")
    with ZipFile(path) as z:
        summary = json.loads(z.read("SUMMARY.json"))
        for name, digest in summary["members"].items():
            require(hashlib.sha256(z.read(name)).hexdigest() == digest, "member mismatch")
        records = [json.loads(line) for line in z.read("content-index.jsonl").splitlines()]
        dup = json.loads(z.read("duplicate-review.json"))
    index = {r["git_blob_sha1"]: r for r in records}
    require(len(index) == len(records), "duplicate blob IDs")
    omitted = set()
    for group in dup["normalized_exact_groups"]:
        require(len({index[h]["scrubbed_sha256"] for h in group}) == 1, "nonexact group")
        require(len({tuple(index[h]["root_hints"]) for h in group}) == 1, "cross-root group")
        omitted.update(sorted(group)[1:])
    groups = defaultdict(list)
    for h, r in index.items():
        if h not in omitted and r.get("scrubbed_sha256"):
            groups[tuple(r["root_hints"])].append(r["scrubbed_tokens"])
    total = sum(map(sum, groups.values()))
    require(total == summary["counts"]["normalized_unique_tokens"], "token conservation")
    result = []
    for cap in (1, 2, 3, 4, 8, 16, None):
        selected = [sorted(v, reverse=True)[:cap] for v in groups.values()]
        result.append({"cap": cap, "documents": sum(map(len, selected)),
                       "tokens": sum(map(sum, selected))})
    return {
        "roots": len(groups), "roots_above_four_views": sum(len(v) > 4 for v in groups.values()),
        "documents_above_four_view_limit": sum(max(0, len(v)-4) for v in groups.values()),
        "cap_envelope": result, "top_ten_root_tokens": sum(sorted(map(sum, groups.values()), reverse=True)[:10]),
        "sum_squared_root_tokens": sum(sum(v)**2 for v in groups.values()),
        "admitted_positions": 0,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(envelope(args.artifact), indent=2, sort_keys=True))
