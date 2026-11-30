"""Build conservative duplicate review queues from a measured census.

Collapse only byte-identical scrubbed documents under the same provisional
root, then rewire every similarity edge. Components organize review, not
equivalence. No authorization, source download, or payload publication.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def jsonl(rows):
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()


def build(artifact, expected_sha, output):
    require(sha(artifact.read_bytes()) == expected_sha, "artifact hash mismatch")
    with ZipFile(artifact) as z:
        summary_raw = z.read("SUMMARY.json")
        summary = json.loads(summary_raw)
        for name, digest in summary["members"].items():
            require(sha(z.read(name)) == digest, "member hash mismatch")
        records = list(map(json.loads, z.read("content-index.jsonl").splitlines()))
        dup = json.loads(z.read("duplicate-review.json"))
    require(summary["admitted_positions"] == 0, "unexpected admission")
    rows = {r["git_blob_sha1"]: r for r in records}
    require(len(rows) == len(records) == summary["counts"]["documents_fetched"], "row count")
    rep = {h: h for h, r in rows.items() if r.get("scrubbed_sha256")}
    exact, unresolved = [], []
    used = set()
    for group in dup["normalized_exact_groups"]:
        require(len(group) > 1 and len(set(group)) == len(group), "invalid normalized group")
        require(not used.intersection(group) and all(h in rep for h in group), "overlapping group")
        used.update(group)
        if (len({rows[h]["scrubbed_sha256"] for h in group}) != 1
                or len({tuple(rows[h]["root_hints"]) for h in group}) != 1):
            unresolved.append({"members": sorted(group), "disposition": "normalized_group_hold"})
            continue
        keep = min(group)
        for h in group:
            rep[h] = keep
        exact.append({"representative": keep, "members": sorted(group),
                      "scrubbed_sha256": rows[keep]["scrubbed_sha256"],
                      "root_hint": rows[keep]["root_hints"],
                      "removed_tokens_if_approved": sum(rows[h]["scrubbed_tokens"] for h in group if h != keep),
                      "disposition": "byte_duplicate_provisional_same_root"})
    links = defaultdict(list)
    for edge in dup["review_edges"]:
        a, b = sorted((rep[edge["a"]], rep[edge["b"]]))
        if a != b:
            links[a, b].append(edge)
    # Unresolved normalized groups are still review edges, never collapsed.
    for group in unresolved:
        members = group["members"]
        for b in members[1:]:
            a = members[0]
            links[a, b].append({"a": a, "b": b, "reasons": ["unresolved_normalized_group"]})
    parents = {h: h for h in set(rep.values())}

    def find(h):
        while parents[h] != h:
            h = parents[h]
        return h

    for a, b in links:
        x, y = find(a), find(b)
        parents[max(x, y)] = min(x, y)
    components = defaultdict(list)
    for h in sorted(parents):
        components[find(h)].append(h)
    component_edges = defaultdict(list)
    for (a, b), evidence in sorted(links.items()):
        component_edges[find(a)].append({"a": a, "b": b, "original_edges": evidence})
    clusters, isolated = [], []
    for root, members in sorted(components.items()):
        if len(members) == 1:
            isolated.append(rows[members[0]])
            continue
        roots = {tuple(rows[h]["root_hints"]) for h in members}
        repos = {rows[h]["source"]["repo"] for h in members}
        priority = "cross_repo" if len(repos) > 1 else "cross_root" if len(roots) > 1 else "within_root"
        clusters.append({"cluster_id": root, "review_priority": priority,
                         "members": [rows[h] for h in members], "edges": component_edges[root],
                         "distinct_scrubbed_tokens": sum(rows[h]["scrubbed_tokens"] for h in members),
                         "disposition": "review_required_no_transitive_equivalence"})
    require(sum(len(c["members"]) for c in clusters) + len(isolated) == len(parents), "node accounting")
    require(sum(len(c["edges"]) for c in clusters) == len(links), "edge accounting")
    incident_tokens = sum(c["distinct_scrubbed_tokens"] for c in clusters)
    isolated_tokens = sum(r["scrubbed_tokens"] for r in isolated)
    removed = sum(g["removed_tokens_if_approved"] for g in exact)
    require(incident_tokens + isolated_tokens + removed == summary["counts"]["scrubbed_tokens"],
            "token accounting")
    rejects = [r for r in records if not r.get("scrubbed_sha256")]
    counts = {"byte_duplicate_groups": len(exact), "unresolved_normalized_groups": len(unresolved),
              "duplicate_tokens": removed, "representatives": len(parents), "rewired_edges": len(links),
              "clusters": len(clusters), "cluster_documents": sum(len(c["members"]) for c in clusters),
              "cluster_tokens": incident_tokens, "isolated_documents": len(isolated),
              "isolated_tokens": isolated_tokens, "rejected_documents": len(rejects),
              "cluster_priorities": dict(Counter(c["review_priority"] for c in clusters))}
    receipt = {"schema": "dg.taste01.review-queues.v1", "source_artifact_sha256": expected_sha,
               "census_summary_sha256": sha(summary_raw), "counts": counts,
               "rights_cleared": False, "semantic_equivalence_certified": False, "admitted_positions": 0}
    files = {"exact-groups.jsonl": jsonl(exact), "normalized-holds.jsonl": jsonl(unresolved),
             "isolated-review.jsonl": jsonl(isolated), "rejects.jsonl": jsonl(rejects),
             "SUMMARY.json": (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()}
    for priority in ("cross_repo", "cross_root", "within_root"):
        selected = [c for c in clusters if c["review_priority"] == priority]
        for i in range(0, len(selected), 20):
            files[f"clusters/{priority}-{i//20:03}.jsonl"] = jsonl(selected[i:i+20])
    files["MEMBERS.json"] = (json.dumps({k: sha(v) for k, v in sorted(files.items())}, indent=2) + "\n").encode()
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as z:
        for name, raw in sorted(files.items()):
            z.writestr(name, raw)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--artifact-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.artifact, args.artifact_sha256, args.out), indent=2))
