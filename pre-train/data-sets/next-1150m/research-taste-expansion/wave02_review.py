"""Repartition the measured wave-02 census into metadata-only review shards."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ARTIFACT_SHA = "c2c74fa6371b0504c9baba2c8701f5e15b867585d2e62f6993e732aff0b4c752"
TRANSLATION = re.compile(
    r"(?:^|/)(?:readme[-_.][a-z][a-z-]+\.md|README_[A-Z]{2}\.md|TESTER_GUIDE_[A-Z]{2}\.md)$", re.I,
)
AGENT_EVAL = re.compile(r"(?:^|/)(?:\.agents|\.claude|e2e)(?:/|$)|(?:PROMPT|AGENTS|CLAUDE)\.md$", re.I)
OPERATIONAL = re.compile(
    r"(?:^|/)(?:crates|linux|macos|arc|ui)(?:/|$)|"
    r"(?:^|/)(?:HITL_GUIDE|integration-guide|TESTER_GUIDE|DOMAIN_INTEGRATION_GUIDE)\.md$", re.I,
)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def route(row):
    p = row["source"]["path"]
    if not row.get("scrubbed_tokens"):
        return "scrub_hold"
    if TRANSLATION.search(p):
        return "translation_hold"
    if AGENT_EVAL.search(p) or p == "SKILL.md":
        return "agent_or_eval_hold"
    if OPERATIONAL.search(p):
        return "operational_review"
    if "showcase" in p.lower() or "code_review_" in p.lower():
        return "generated_claim_review"
    if re.search(r"(?:^|/)docs/source/devinterp\.", p, re.I) or "/tooling/" in p:
        return "api_or_tooling_review"
    if "/domain/" in p:
        return "domain_skill_review"
    return "method_candidate_review"


def build(artifact, out):
    if sha(artifact.read_bytes()) != ARTIFACT_SHA:
        raise ValueError("artifact checksum mismatch")
    with ZipFile(artifact) as z:
        sr = z.read("SUMMARY.json")
        summary = json.loads(sr)
        for name, digest in summary["members"].items():
            if sha(z.read(name)) != digest:
                raise ValueError("member checksum mismatch")
        records = [json.loads(line) for line in z.read("content-index.jsonl").splitlines()]
        dup = json.loads(z.read("duplicate-review.json"))
    if len(records) != len({r["git_blob_sha1"] for r in records}):
        raise ValueError("duplicate source identity")
    if len(records) != summary["counts"]["documents_fetched"] or summary["admitted_positions"] != 0:
        raise ValueError("population or custody mismatch")
    buckets = defaultdict(list)
    counts = defaultdict(Counter)
    for row in records:
        tag = route(row)
        r = dict(row, review_route=tag, review_status="heuristic_development_review", admitted=False)
        p = row["source"]["path"]
        if TRANSLATION.search(p) or p == "README.md":
            base = "tester-guide" if "tester_guide" in p.lower() else "readme"
            r["document_family_hint"] = "translation-family:" + row["source"]["repo"].lower() + ":" + base
        buckets[tag].append(r)
        counts[tag].update(documents=1, tokens=row.get("scrubbed_tokens", 0), raw_tokens=row.get("raw_tokens", 0))
    total = sum(counts.values(), Counter())
    if total != Counter(documents=summary["counts"]["documents_fetched"],
                        tokens=summary["counts"]["scrubbed_tokens"], raw_tokens=summary["counts"]["raw_tokens"]):
        raise ValueError("token or document conservation")
    members = {}
    seen = []
    for tag, rows in sorted(buckets.items()):
        for i in range(0, len(rows), 100):
            part = rows[i:i+100]
            members[f"{tag}-{i//100:03}.jsonl"] = "".join(json.dumps(r, sort_keys=True)+"\n" for r in part).encode()
            seen.extend(r["git_blob_sha1"] for r in part)
    if len(seen) != len(set(seen)) or set(seen) != {r["git_blob_sha1"] for r in records}:
        raise ValueError("partition identity mismatch")
    members["duplicate-review.json"] = (json.dumps(dup, sort_keys=True, indent=2)+"\n").encode()
    receipt = {
        "schema": "dg.taste01.wave02-review.v1", "source_artifact_sha256": ARTIFACT_SHA,
        "source_summary_sha256": sha(sr), "counts_by_route": {k: dict(v) for k, v in sorted(counts.items())},
        "within_wave_semantic_edges": len(dup["review_edges"]), "translation_equivalence_verified": False,
        "prior_training_overlap_checked": False, "rights_cleared": False, "admitted_positions": 0,
        "members": {k: sha(v) for k, v in sorted(members.items())},
    }
    members["SUMMARY.json"] = (json.dumps(receipt, sort_keys=True, indent=2)+"\n").encode()
    with ZipFile(out, "x", compression=ZIP_DEFLATED) as z:
        for name, raw in sorted(members.items()):
            z.writestr(name, raw)
    with ZipFile(out) as z:
        for name, raw in members.items():
            if z.read(name) != raw:
                raise ValueError("readback mismatch")
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    print(json.dumps(build(a.artifact, a.out), indent=2, sort_keys=True))
