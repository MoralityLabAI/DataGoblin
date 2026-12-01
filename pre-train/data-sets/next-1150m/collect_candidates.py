"""Collect review-cleared candidate rows from a pinned local Git tree or HF stream.

This is a source acquisition adapter, not a rights or benchmark oracle.
Each source must have a reviewed manifest; excluded/unknown records are not
converted into approved training rows. Writes checksum-sealed candidate parts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from verify_custody import PLAN, digest

HEX = re.compile(r"^[0-9a-f]{40}$")
BLOCK = re.compile(
    r"(?i)(^|/)(?:\.git|vendor|third_party|third-party|node_modules|dist|build|"
    r"generated|benchmarks?|evals?|heldout|sealed|fixtures?|testdata|snapshots?)(/|$)"
)
CODE_EXT = {".py", ".rs", ".c", ".cc", ".cpp", ".h", ".hpp", ".cu", ".cuh", ".go", ".ts", ".tsx", ".js", ".jsx",
            ".java", ".kt", ".swift", ".lean", ".metta", ".md", ".rst", ".txt", ".toml", ".yaml",
            ".yml", ".sh", ".lua", ".jl"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


class PartWriter:
    def __init__(self, directory, limit=16 * 1024 * 1024):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.limit = limit
        self.part = 0
        self.buffer = bytearray()
        self.records = 0
        self.total = 0

    def write(self, row):
        line = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode()
        if self.buffer and len(self.buffer) + len(line) > self.limit:
            self.flush()
        self.buffer.extend(line)
        self.records += 1
        self.total += 1

    def flush(self):
        if not self.buffer:
            return
        path = self.directory / f"part-{self.part:06d}.jsonl"
        done = Path(str(path) + ".done")
        raw = bytes(self.buffer)
        expected = sha(raw)
        # A deterministic rerun cannot replace already admitted parts.
        if path.exists():
            if digest(path) != expected:
                raise ValueError(f"candidate part changed on restart: {path}")
        else:
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(raw)
            os.replace(tmp, path)
        meta = {"sha256": expected, "records": self.records}
        if done.exists() and json.loads(done.read_text()) != meta:
            raise ValueError("part receipt changed")
        if not done.exists():
            tmp = done.with_suffix(".tmp")
            tmp.write_text(json.dumps(meta) + "\n")
            os.replace(tmp, done)
        self.part += 1
        self.records = 0
        self.buffer.clear()

    def close(self):
        self.flush()


def reviewed_manifest(path):
    o = json.loads(path.read_text())
    required = ("repo", "revision", "lane", "slug", "rights", "rights_status", "custody",
                "review_scope", "reviewer", "review_date")
    if o.get("schema") != "aleph.next1150m.source-review.v1" or any(not o.get(k) for k in required):
        raise ValueError("incomplete source review")
    if o["rights_status"] != "cleared" or o["custody"] != "train":
        raise ValueError("source not approved for train")
    if o["lane"] not in PLAN["quota_positions"] or not HEX.fullmatch(o["revision"]):
        raise ValueError("wrong lane or unpinned source")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", o["slug"]):
        raise ValueError("invalid slug")
    return o, digest(path)


def make_row(spec, approval_sha, *, root, family, text, path, content_sha, verification="none"):
    if not text.strip():
        return None
    return {"doc_id": sha((spec["repo"] + ":" + spec["revision"] + ":" + path + ":" + content_sha).encode()),
            "root": root, "canonical_root": root, "family": family, "lane": spec["lane"],
            "parent_lane": spec["parent_lane"], "objective": "next_token", "view": "document",
            "verification": verification, "text": text, "source_repo": spec["repo"],
            "source_uri": spec["source_uri"], "source_revision": spec["revision"], "source_path": path,
            "source_sha256": content_sha, "rights": spec["rights"], "rights_status": "cleared",
            "review_receipt_sha256": approval_sha, "custody": "train"}


def collect_git(spec, approval_sha, checkout, writer):
    """Only explicitly reviewed path/blob pairs; never execute the repo."""
    rev = spec["revision"]
    if git(checkout, "rev-parse", rev).decode().strip() != rev:
        raise ValueError("Git revision mismatch")
    expected_tree = spec.get("tree_sha")
    if expected_tree and git(checkout, "rev-parse", rev + "^{tree}").decode().strip() != expected_tree:
        raise ValueError("Git tree mismatch")
    rows = spec.get("approved_files", [])
    if not rows:
        raise ValueError("source requires reviewed path/blob pairs")
    for rec in sorted(rows, key=lambda r: r["path"]):
        path = rec["path"]
        if not rec.get("rights_cleared") or rec.get("eval_related") is not False:
            continue
        if BLOCK.search(path) or Path(path).suffix.lower() not in CODE_EXT:
            continue
        # Git object data, not a working-tree path; symlinks/submodules excluded.
        raw = git(checkout, "ls-tree", "-z", rev, "--", path)
        items = raw.rstrip(b"\0").split(b"\0") if raw else []
        if len(items) != 1:
            raise ValueError("reviewed path missing or ambiguous")
        meta, stored_path = items[0].split(b"\t", 1)
        mode, typ, blob = meta.decode().split()
        if (stored_path.decode() != path or mode not in ("100644", "100755")
                or typ != "blob" or blob != rec["blob_sha1"]):
            raise ValueError("reviewed Git blob mismatch")
        data = git(checkout, "cat-file", "blob", blob)
        if sha(data) != rec["sha256"] or len(data) > 500_000:
            raise ValueError("reviewed file digest/size mismatch")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        # Path/byte identity is preserved across revision aliases by the full SHA.
        root = rec.get("canonical_root") or ("git:" + spec["repo"].lower() + ":" + path)
        row = make_row(spec, approval_sha, root=root, family=spec["repo"].lower(),
                       text=text, path=path, content_sha=sha(data))
        if row:
            writer.write(row)


def collect_hf(spec, approval_sha, writer):
    """Approved source-wide text streams only; row-level rights/roots still required."""
    from datasets import load_dataset

    if spec.get("split") != "train" or not spec.get("approved_source_wide"):
        raise ValueError("generic HF adapter requires approved train split")
    if spec["lane"] not in ("general_anchor", "research_taste"):
        raise ValueError("use a task-specific adapter for traces/formal proofs/games")
    for key in ("text_field", "id_field", "parent_lane", "source_uri"):
        if not spec.get(key):
            raise ValueError("missing reviewed adapter fields")
    ds = load_dataset(spec["repo"], name=spec.get("config"), revision=spec["revision"],
                      split="train", streaming=True, trust_remote_code=False)
    start = int(spec.get("skip_rows", 0))
    max_rows = int(spec.get("max_rows", 100000))
    max_bytes = int(spec.get("max_utf8_bytes", 300_000_000))
    emitted = 0
    for i, item in enumerate(ds):
        if i < start:
            continue
        if i >= start + max_rows or emitted >= max_bytes:
            break
        if spec.get("language_field") and item.get(spec["language_field"]) not in spec.get("languages", ["en"]):
            continue
        if (spec.get("row_rights_field")
                and item.get(spec["row_rights_field"]) not in spec.get("allowed_row_rights", [])):
            continue
        text = item.get(spec["text_field"])
        ident = item.get(spec["id_field"])
        if not isinstance(text, str) or not ident or len(text) < 128:
            continue
        data = text.encode()
        if len(data) > 500_000:
            continue
        root = spec.get("root_prefix", spec["repo"]) + ":" + str(ident)
        row = make_row(spec, approval_sha, root=root, family=spec["repo"], text=text,
                       path=f"{spec.get('config') or 'default'}/train/{i}", content_sha=sha(data))
        if row:
            writer.write(row)
            emitted += len(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--review-manifest", type=Path, required=True)
    p.add_argument("--checkout", type=Path)
    a = p.parse_args()
    spec, receipt_sha = reviewed_manifest(a.review_manifest.resolve())
    writer = PartWriter(a.work.resolve() / "candidates" / spec["lane"] / spec["slug"])
    if spec["kind"] == "git":
        if not a.checkout:
            p.error("Git sources require a local pinned checkout")
        collect_git(spec, receipt_sha, a.checkout.resolve(), writer)
    elif spec["kind"] == "hf":
        collect_hf(spec, receipt_sha, writer)
    else:
        raise ValueError("unknown collector kind")
    writer.close()
    print(json.dumps({"source": spec["repo"], "candidate_rows": writer.total, "status": "candidate_only"}))


if __name__ == "__main__":
    main()
