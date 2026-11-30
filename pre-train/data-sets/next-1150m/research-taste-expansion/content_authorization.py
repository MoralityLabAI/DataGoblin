"""Require private full-byte census and explicit duplicate decisions before candidate writes."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from taste_content import RECIPE, sha

HEX64 = re.compile(r"^[a-f0-9]{64}$")
PRIORITY = {"p0_general_method", "p1_method"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load_private_content(directory: Path, routing_sha: str, custody_sha: str):
    raw = (directory / "SUMMARY.json").read_bytes()
    summary = json.loads(raw)
    require(summary.get("schema") == "dg.taste01.content-census.v3" and summary.get("recipe") == RECIPE,
            "wrong content census")
    require(summary.get("scope") == "private_nonheld_priority", "development census cannot authorize training")
    require(summary.get("routing_sha256") == routing_sha and summary.get("root_custody_sha256") == custody_sha,
            "content census not bound to custody and routing")
    require(summary.get("tokenizer_sha256") == "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
            "wrong census tokenizer")
    require(summary.get("admitted_positions") == 0 and summary.get("rights_cleared") is False,
            "census is not a rights review")
    required = {"content-index.jsonl", "duplicate-review.json"}
    require(set(summary.get("members", {})) == required, "census member set")
    members = {}
    for name in required:
        members[name] = (directory / name).read_bytes()
        require(sha(members[name]) == summary["members"][name], "content census member digest")
    index = {}
    for line in members["content-index.jsonl"].splitlines():
        row = json.loads(line)
        h = row["git_blob_sha1"]
        require(h not in index and row["routing_tier"] in PRIORITY and row["admitted"] is False,
                "invalid census member")
        index[h] = row
    require(len(index) == summary["counts"]["documents_fetched"], "incomplete content index")
    dup = json.loads(members["duplicate-review.json"])
    groups = defaultdict(list)
    for h, row in index.items():
        if row.get("scrubbed_sha256"):
            groups[row["normalized_sha256"]].append(h)
    expected = sorted(sorted(g) for g in groups.values() if len(g) > 1)
    require(sorted(sorted(g) for g in dup["normalized_exact_groups"]) == expected,
            "incomplete normalized duplicate census")
    pairs = set()
    for edge in dup["review_edges"]:
        pair = tuple(sorted((edge["a"], edge["b"])))
        require(pair[0] != pair[1] and pair not in pairs
                and all(h in index and index[h].get("scrubbed_sha256") for h in pair),
                "invalid duplicate-review edge")
        pairs.add(pair)
    return index, dup, sha(raw)


def authorize_content(specs, index, dup, decision_path, summary_sha, root_map):
    raw = decision_path.read_bytes()
    review = json.loads(raw)
    require(
        review.get("schema") == "dg.taste01.semantic-review.v1"
        and review.get("census_summary_sha256") == summary_sha,
        "semantic review missing or bound to different census",
    )
    require(review.get("reviewer") and review.get("review_date"), "missing reviewer identity/date")
    approved = {}
    by_source = {}
    for spec, _ in specs:
        for f in spec["approved_files"]:
            h = f["blob_sha1"]
            require(h not in approved and h in index, "missing/duplicate content review member")
            row = index[h]
            source = row["source"]
            require((source["repo"], source["revision"], source["path"]) == (spec["repo"], spec["revision"], f["path"]),
                    "content source identity mismatch")
            require(row.get("scrub_disposition") == "prose_review_required" and row.get("scrubbed_sha256"),
                    "content rejected by scrub")
            require(row["source_sha256"] == f["sha256"] and row["scrubbed_sha256"] == f.get("scrubbed_sha256"),
                    "review not bound to raw and scrubbed bytes")
            require(len(row["root_hints"]) == 1 and root_map.get(row["root_hints"][0]) == f["canonical_root"],
                    "file canonical root differs from reconciled root map")
            approved[h] = row
            by_source[(spec["repo"], spec["revision"], f["path"])] = row
    # Normalized keys are exact comparison candidates. At most one retained;
    # cross-canonical-root groups require reconciliation before any admission.
    for group in dup["normalized_exact_groups"]:
        selected = set(group) & approved.keys()
        if not selected:
            continue
        roots = {root_map.get(x) for h in group for x in index[h]["root_hints"]}
        require(len(roots) == 1 and None not in roots, "normalized duplicate crosses reconciled roots")
        require(len(selected) == 1, "multiple normalized duplicates approved")
    decisions = {}
    for d in review.get("edges", []):
        key = tuple(sorted((d["a"], d["b"])))
        require(key not in decisions and key[0] != key[1], "duplicate/invalid semantic decision")
        require(bool(HEX64.fullmatch(str(d.get("evidence_sha256", "")))), "missing semantic decision evidence")
        require(d.get("decision") in {"distinct", "duplicate", "unresolved"}, "unknown semantic decision")
        decisions[key] = d
    for e in dup["review_edges"]:
        key = tuple(sorted((e["a"], e["b"])))
        selected = set(key) & approved.keys()
        if not selected:
            continue
        d = decisions.get(key)
        require(d is not None and d["decision"] != "unresolved", "unadjudicated semantic edge touches approval")
        if d["decision"] == "duplicate":
            require(len(selected) == 1 and d.get("keep") in selected, "duplicate decision/keep mismatch")
            roots = {root_map.get(x) for h in key for x in index[h]["root_hints"]}
            require(len(roots) == 1 and None not in roots, "semantic duplicate crosses reconciled roots")
    return by_source, sha(raw)
