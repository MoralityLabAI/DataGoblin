#!/usr/bin/env python3
"""Materialize explicitly approved, pinned Lean reference sources locally."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

SHA = re.compile(r"[0-9a-f]{40}")


def identity(origin):
    return tuple(origin[k] for k in ("repo", "commit", "path"))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], timeout=30)


def materialize(index, approvals, checkouts):
    """Return approved references only; never assign training eligibility."""
    if not isinstance(approvals, list) or not approvals:
        raise ValueError("explicit nonempty approval list required")
    approved = {}
    for a in approvals:
        if (a.get("approved_for_reference_copy") is not True or
                not all(isinstance(a.get(k), str) and a[k].strip() for k in ("reviewer", "rights_basis", "git_blob"))):
            raise ValueError("approval missing reviewer, rights basis, or blob")
        key = identity(a)
        if key in approved:
            raise ValueError("duplicate approval")
        approved[key] = a
    seen_blobs, used, result = set(), set(), []
    for row in index:
        blob = row["blob"]
        if not SHA.fullmatch(blob) or blob in seen_blobs or row.get("training_eligible") is not False:
            raise ValueError("invalid index row")
        seen_blobs.add(blob)
        matches = [o for o in row["origins"] if identity(o) in approved]
        if not matches:
            continue
        if row["lane"] != "reference_candidate" or not 0 <= row["bytes"] <= 1_000_000:
            raise ValueError("approval targets a quarantined or oversized blob")
        source = None
        for origin in matches:
            repo, commit, path = identity(origin)
            if not SHA.fullmatch(commit) or not path.endswith(".lean") or approved[identity(origin)]["git_blob"] != blob:
                raise ValueError("approval does not match pinned Lean source")
            root = Path(checkouts[repo])
            tree = git(root, "ls-tree", "-z", commit, "--", ":(literal)" + path).rstrip(b"\0")
            meta, actual_path = tree.split(b"\t", 1)
            mode, kind, object_id = meta.decode("ascii").split()
            if mode not in {"100644", "100755"} or kind != "blob" or object_id != blob or actual_path.decode("utf-8") != path:
                raise ValueError("pinned tree entry mismatch")
            data = git(root, "cat-file", "blob", blob)
            if len(data) != row["bytes"] or hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != blob:
                raise ValueError("source object integrity failure")
            used.add(identity(origin))
            if source is None:
                source = data
        result.append({"git_blob": blob, "sha256": hashlib.sha256(source).hexdigest(),
                       "bytes": len(source), "text": source.decode("utf-8"),
                       "approved_origins": matches, "training_eligible": False})
    if used != set(approved):
        raise ValueError("approval not present in source index")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--approvals", type=Path, required=True)
    p.add_argument("--checkouts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = materialize(read_rows(a.index), json.loads(a.approvals.read_text(encoding="utf-8")),
                         json.loads(a.checkouts.read_text(encoding="utf-8")))
    with a.output.open("x", encoding="utf-8", newline="\n") as out:
        for row in result:
            out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"reference_rows": len(result), "source_bytes": sum(r["bytes"] for r in result),
                      "training_eligible": False}))


if __name__ == "__main__":
    main()
