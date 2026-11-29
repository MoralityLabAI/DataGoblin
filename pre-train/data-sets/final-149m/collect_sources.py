#!/usr/bin/env python3
"""Collect reviewed source blobs from pinned local Git trees into private candidate parts.

This stage does not admit or pack training data. No source code is executed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path, PurePosixPath

CAP = 100_000_000
MAX_FILE = 500_000
SUFFIXES = {".py", ".rs", ".cpp", ".c", ".h", ".hpp", ".md", ".rst", ".ts", ".tsx", ".go", ".lean", ".cu", ".toml", ".metta"}
BLOCK = {"vendor", "vendors", "third_party", "node_modules", "dist", "build", "fixtures", "snapshots", "datasets", "data", "results", "logs", "eval_data", "test_data", "tasks", "benchmarks", "tests", "test", "heldout", "dev", "evals", "examples", "gold", "generated"}
SECRET = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|sk-(?:proj-|ant-)?[A-Za-z0-9_-]{24,}|AIza[0-9A-Za-z_-]{35}")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
HEX40 = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")


def git(repo: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(repo), *args])


def tree_rows(repo: Path, tree: str):
    if not HEX40.fullmatch(tree) or git(repo, "cat-file", "-t", tree).strip() != b"tree":
        raise ValueError("expected pinned Git tree object")
    for entry in git(repo, "ls-tree", "-rlz", tree).split(b"\0"):
        if not entry:
            continue
        meta, raw_path = entry.split(b"\t", 1)
        mode, kind, blob, size = meta.decode("ascii").split()
        try:
            path = raw_path.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            continue
        if kind == "blob" and mode in {"100644", "100755"}:
            yield path, blob, int(size)


def eligible(path: str, size: int) -> bool:
    p = PurePosixPath(path)
    parts = [x.lower() for x in p.parts]
    name = p.name.lower()
    return (
        not p.is_absolute() and ".." not in p.parts and "\\" not in path
        and not any(x.startswith(".") or x in BLOCK for x in parts)
        and not any(x in name for x in ("heldout", "holdout", "benchmark", "test_", "_test.", "eval_data", "answer_key", "golden", "fixture", "snapshot", "generated", "min.js", "lock."))
        and p.suffix.lower() in SUFFIXES and 0 < size <= MAX_FILE
    )


def load_sources(root: Path):
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    extra = json.loads((root / "supplementary_sources.json").read_text(encoding="utf-8"))
    rows = plan["source_census"]["repositories"] + extra["sources"]
    return [r for r in rows if r["status"] == "candidate_only"]


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def approvals(path: Path):
    result = {}
    for row in read_jsonl(path):
        key = (row["repository"], row["tree_sha"], row["path"], row["blob_sha"])
        if key in result:
            raise ValueError("duplicate file-review entry")
        if (
            row.get("decision") != "candidate_approved"
            or not row.get("reviewer") or not row.get("rights")
            or not HEX64.fullmatch(row.get("license_evidence_sha256", ""))
            or row.get("holdout_review") != "passed"
        ):
            continue
        result[key] = row
    return result


class Parts:
    def __init__(self, directory: Path):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=False)
        self.parts = []
        self.fp = None
        self.n = self.size = 0
        self.h = None

    def close_part(self):
        if self.fp is None:
            return
        self.fp.close()
        path = self.directory / f"part-{len(self.parts):04d}.jsonl"
        path.with_suffix(".tmp").replace(path)
        receipt = {"file": path.name, "sha256": self.h.hexdigest(), "bytes": self.size, "records": self.n}
        path.with_name(path.name + ".done").write_text(json.dumps(receipt) + "\n", encoding="utf-8")
        self.parts.append(receipt)
        self.fp = None

    def write(self, row):
        line = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        if len(line) > CAP:
            raise ValueError("single record exceeds part limit")
        if self.fp is not None and self.size + len(line) > CAP:
            self.close_part()
        if self.fp is None:
            path = self.directory / f"part-{len(self.parts):04d}.tmp"
            self.fp = path.open("xb")
            self.h = hashlib.sha256()
            self.n = self.size = 0
        self.fp.write(line)
        self.h.update(line)
        self.size += len(line)
        self.n += 1


def collect(sources, checkout_root, output, approved, inventory_only=False):
    stats = {}
    seen = set()
    for source in sorted(sources, key=lambda s: (s["lane"], s["repository"])):
        name, tree, lane = source["repository"], source["tree_sha"], source["lane"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", name) or any(x in {".", ".."} for x in name.split("/")):
            raise ValueError("unsafe repository identifier")
        repo = checkout_root / name.replace("/", "--")
        if not repo.is_dir():
            raise FileNotFoundError(repo)
        counts = Counter()
        stats[name] = counts
        writer = None
        inventory = []
        for path, blob, size in tree_rows(repo, tree):
            if not eligible(path, size):
                counts["path_or_size_excluded"] += 1
                continue
            counts["eligible_metadata_files"] += 1
            counts["eligible_metadata_bytes"] += size
            if inventory_only:
                inventory.append({"repository": name, "tree_sha": tree, "lane": lane,
                                  "path": path, "blob_sha": blob, "bytes": size,
                                  "decision": "unreviewed"})
                continue
            review = approved.get((name, tree, path, blob))
            if review is None:
                counts["review_missing"] += 1
                continue
            data = git(repo, "cat-file", "blob", blob)
            if len(data) != size or hashlib.sha1(b"blob " + str(size).encode() + b"\0" + data).hexdigest() != blob:
                raise ValueError("Git blob verification failed")
            sha = hashlib.sha256(data).hexdigest()
            if review.get("source_sha256") != sha:
                raise ValueError("review does not bind exact source bytes")
            try:
                text = data.decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                counts["non_utf8"] += 1
                continue
            if "\x00" in text or SECRET.search(text) or EMAIL.search(text):
                counts["secret_pii_or_binary_screen"] += 1
                continue
            if sha in seen:
                counts["duplicate_blob"] += 1
                continue
            seen.add(sha)
            if writer is None:
                writer = Parts(output / "candidates" / lane / name.replace("/", "--"))
            # Stable path lineage across revisions; exact content binds the view.
            root = f"github:{name.lower()}:{path}"
            writer.write({
                "doc_id": f"{root}:{sha}", "root": root, "family": root,
                "lane": lane, "parent_lane": "technical_source", "view": "source_file",
                "verification": "git_blob_verified", "custody": "candidate",
                "source_uri": f"https://github.com/{name}",
                "source_revision": tree, "source_path": path, "source_sha256": sha,
                "git_blob_sha": blob, "rights": review["rights"],
                "rights_evidence_sha256": review["license_evidence_sha256"],
                "text": text,
            })
            counts["candidate_files"] += 1
            counts["candidate_bytes"] += size
        if inventory_only:
            inventory_dir = output / "inventory"
            inventory_dir.mkdir(exist_ok=True)
            path = inventory_dir / (name.replace("/", "--") + ".jsonl")
            with path.open("x", encoding="utf-8") as f:
                for row in inventory:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if writer:
            writer.close_part()
            counts["parts"] = len(writer.parts)
    return {"schema": "aleph.final149m.collection-receipt.v1", "status": "candidate_only",
            "inventory_only": inventory_only, "admitted_positions": 0, "sources": stats}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkouts", required=True, type=Path, help="local directories named owner--repo")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--review", type=Path, help="private per-file JSONL review ledger")
    p.add_argument("--inventory-only", action="store_true")
    p.add_argument("--repository", action="append", help="optional exact repository filter")
    a = p.parse_args()
    if not a.inventory_only and a.review is None:
        p.error("candidate collection requires --review")
    here = Path(__file__).resolve().parent
    output = a.output.resolve()
    if here.parents[2] == output or here.parents[2] in output.parents:
        p.error("output must be outside the public Git checkout")
    sources = load_sources(here)
    if a.repository:
        requested = set(a.repository)
        sources = [s for s in sources if s["repository"] in requested]
        if requested != {s["repository"] for s in sources}:
            p.error("unknown or held repository")
    output.mkdir(parents=True, exist_ok=False)
    receipt = collect(sources, a.checkouts.resolve(), output,
                      {} if a.inventory_only else approvals(a.review), a.inventory_only)
    (output / "COLLECTION.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
