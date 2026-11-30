"""Recover candidate Coq rights evidence from verifiable Git objects.

Uses the v2 audit's exact source blob identity. Historical commit references
are preferred; blob-only source records may use a newly pinned public tree
only if the identical bytes exist there. All results still require review.
No arbitrary HEAD license inheritance for unmatched files, no code execution,
and no source text or author metadata in the output.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from audit_wholesale_sources import digest
from harvest_public_code import root_license
from index_research_expansion import api, error_kind, read_tree

HEX = re.compile(r"^[a-f0-9]{40}$")
LICENSE_NAME = re.compile(r"(?i)^(?:license|licence|copying)(?:\.[a-z0-9_-]+)?$")
PERMISSIVE = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause"}


def emit(f, row):
    f.write(json.dumps(row, sort_keys=True) + "\n")


def hash_blob(raw):
    return hashlib.sha1(
        b"blob " + str(len(raw)).encode() + b"\0" + raw,
        usedforsecurity=False,
    ).hexdigest()


def label_notice(raw):
    text = raw.decode("utf-8", errors="replace")
    label = root_license(text)
    if label in PERMISSIVE:
        return label
    lower = text.lower()
    if "gnu lesser general public license" in lower:
        return "copyleft_review_lgpl"
    if "gnu general public license" in lower:
        return "copyleft_review_gpl"
    if "mozilla public license" in lower:
        return "copyleft_review_mpl"
    return "unknown_license"


def nearest_notices(path, notices):
    pieces = path.split("/")[:-1]
    for i in range(len(pieces), -1, -1):
        directory = "/".join(pieces[:i])
        candidates = notices.get(directory, [])
        if candidates:
            return candidates
    return []


def pin_tree(repo, ref):
    # A source SHA that names a commit must be validated as such. A source SHA
    # that names its blob can instead be matched against a newly pinned tree.
    commit = api(repo, "/commits/" + ref)
    sha = commit["sha"]
    tree_sha = commit["commit"]["tree"]["sha"]
    if not HEX.fullmatch(sha) or not HEX.fullmatch(tree_sha):
        raise ValueError("invalid source commit/tree")
    if ref != "HEAD" and sha != ref:
        raise ValueError("resolved commit differs from historical SHA")
    actual, entries = read_tree(repo, tree_sha)
    if actual != tree_sha:
        raise ValueError("tree identity mismatch")
    return sha, tree_sha, entries


def resolve_group(repo, ref, rows, notice_cache):
    commit, tree, entries = pin_tree(repo, ref)
    files = {}
    notices = defaultdict(list)
    for entry in entries:
        if entry.get("type") != "blob" or entry.get("mode") not in ("100644", "100755"):
            continue
        path = entry["path"]
        files[path] = entry
        if LICENSE_NAME.fullmatch(path.rsplit("/", 1)[-1]):
            directory = path.rsplit("/", 1)[0] if "/" in path else ""
            notices[directory].append(entry)
    result = []
    for row in rows:
        origin = row["coq_origin"]
        source = files.get(origin["path"])
        record = {
            "source": "coq", "file": row["file"], "row": row["row"], "positions": row["positions"],
            "text_sha256": row["text_sha256"], "repo": repo, "path": origin["path"],
            "source_sha1": origin["source_sha1"], "computed_blob_sha1": origin["computed_blob_sha1"],
            "evidence_commit": commit, "evidence_tree": tree, "evidence_type": (
                "exact_blob_in_newly_pinned_tree" if ref == "HEAD" else "historical_commit"
            ),
            "training_ready": False, "rights_status": "review_required",
        }
        if source is None or source["sha"] != origin["computed_blob_sha1"]:
            record["decision"] = "source_blob_mismatch"
            result.append(record)
            continue
        candidates = nearest_notices(origin["path"], notices)
        if len(candidates) != 1:
            record["decision"] = "missing_or_multiple_license_notices"
            result.append(record)
            continue
        notice = candidates[0]
        oid = notice["sha"]
        key = (repo, oid)
        if key not in notice_cache:
            if notice.get("size", 100_001) > 100_000:
                notice_cache[key] = {"label": "oversize_license", "sha256": None}
            else:
                obj = api(repo, "/git/blobs/" + oid)
                if obj.get("encoding") != "base64":
                    raise ValueError("unsupported license encoding")
                raw = base64.b64decode(obj["content"])
                if hash_blob(raw) != oid:
                    raise ValueError("license notice blob mismatch")
                notice_cache[key] = {"label": label_notice(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        evidence = notice_cache[key]
        record.update({
            "license_path": notice["path"], "license_git_blob_sha1": oid,
            "license_sha256": evidence["sha256"], "license_label": evidence["label"],
            "decision": "permissive_notice_candidate" if evidence["label"] in PERMISSIVE
            else "license_review_or_hold",
        })
        result.append(record)
    return result


def reconcile(audit, out, max_groups):
    out.mkdir(parents=True, exist_ok=False)
    receipt = json.loads((audit / "receipt.json").read_text(encoding="utf-8"))
    if receipt["source"] != "coq" or digest(audit / "rows.jsonl") != receipt["row_index_sha256"]:
        raise ValueError("Coq audit receipt mismatch")
    groups = defaultdict(list)
    counts = Counter()
    with (audit / "rows.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            n = row["positions"]
            counts["gross_positions"] += n
            if row["decision"] != "rights_hold":
                counts["previous_" + row["decision"] + "_positions"] += n
                continue
            origin = row.get("coq_origin")
            if not origin:
                counts["missing_origin_positions"] += n
                continue
            ref = "HEAD" if origin["sha_matches_blob"] else origin["source_sha1"]
            groups[(origin["repo"], ref)].append(row)
    order = sorted(groups, key=lambda key: (-sum(row["positions"] for row in groups[key]), key))
    notices = {}
    reports = []
    with (out / "rights-evidence.jsonl").open("w", encoding="utf-8") as f:
        for i, key in enumerate(order):
            repo, ref = key
            rows = groups[key]
            positions = sum(row["positions"] for row in rows)
            if i >= max_groups:
                counts["group_budget_hold_positions"] += positions
                continue
            try:
                records = resolve_group(repo, ref, rows, notices)
            except (ValueError, OSError, KeyError) as exc:
                counts["source_unresolved_positions"] += positions
                reports.append({"repo": repo, "ref": ref, "positions": positions, "error": error_kind(exc)})
                continue
            tally = Counter()
            for row in records:
                emit(f, row)
                n = row["positions"]
                tally[row["decision"] + "_positions"] += n
                if row["decision"] == "permissive_notice_candidate":
                    tally[row["evidence_type"] + "_candidate_positions"] += n
            counts.update(tally)
            reports.append({"repo": repo, "ref": ref, "positions": positions, "counts": dict(tally)})
            print(json.dumps({"repo": repo, "positions": positions, **tally}), flush=True)
    disposition = sum(v for k, v in counts.items() if k.endswith("_positions")
                      and k not in {"gross_positions", "historical_commit_candidate_positions",
                                    "exact_blob_in_newly_pinned_tree_candidate_positions"})
    if disposition != counts["gross_positions"]:
        raise ValueError("Coq disposition totals mismatch")
    result = {
        "schema": "aleph.wholesale.coq-rights-evidence.v1", "audit_receipt_sha256": digest(audit / "receipt.json"),
        "source_row_index_sha256": receipt["row_index_sha256"],
        "rights_index_sha256": digest(out / "rights-evidence.jsonl"), "counts": dict(counts),
        "origin_groups": len(groups), "group_budget": max_groups,
        "groups_attempted": min(len(groups), max_groups), "reports": reports,
        "admitted_positions": 0, "training_ready": False,
        "boundary": "Exact file identity and nearest license evidence only; per-file exceptions and rights need review.",
    }
    (out / "receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "reports"}), flush=True)


def self_test():
    notices = {"": [{"path": "LICENSE"}], "vendor": [{"path": "vendor/COPYING"}]}
    assert nearest_notices("src/A.v", notices) == [{"path": "LICENSE"}]
    assert nearest_notices("vendor/A.v", notices) == [{"path": "vendor/COPYING"}]
    assert nearest_notices("src/A.v", {}) == []
    assert hash_blob(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
    assert label_notice(b"GNU LESSER GENERAL PUBLIC LICENSE") == "copyleft_review_lgpl"
    assert label_notice(b"unknown") == "unknown_license"
    print("PASS: 6 Coq source evidence checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-groups", type=int, default=160)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        reconcile(args.audit, args.out, args.max_groups)
