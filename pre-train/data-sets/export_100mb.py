#!/usr/bin/env python3
"""Authenticated, lossless byte-capped archival export; never modify training data."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
CAP = 100_000_000

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def verified(path, expected):
    if not isinstance(expected, str) or len(expected) != 64 or digest(path) != expected.lower():
        raise ValueError(f"SHA256 mismatch: {path.name}")
    return path

def safe_path(s):
    p = PurePosixPath(s)
    if p.is_absolute() or ".." in p.parts or not p.parts or "\\" in s:
        raise ValueError("unsafe member path")
    return p.as_posix()

def members(ledger):
    rows = ledger.get("members", ledger.get("files"))
    if isinstance(rows, dict):
        rows = [{"path": k, **v} if isinstance(v, dict) else {"path": k, "sha256": v}
                for k, v in rows.items()]
    if not isinstance(rows, list):
        raise ValueError("unrecognized MEMBERS schema")
    result = {}
    for row in rows:
        p = safe_path(row.get("path") or row.get("name") or row.get("relative_path"))
        if p in result:
            raise ValueError("duplicate member")
        h = row.get("sha256")
        if not isinstance(h, str) or len(h) != 64:
            raise ValueError("missing member hash")
        result[p] = h
    return result

def export(catalog, release, output):
    repo, rev = release["hf_dataset"], release["hf_revision"]
    def fetch(name):
        return Path(hf_hub_download(repo, filename=name, revision=rev, repo_type="dataset"))
    ledgers = []
    for shard in release["shards"]:
        prefix = shard["subdir"]
        verified(fetch(f"{prefix}/index.json"), shard["index_sha256"])
        ledger_path = verified(fetch(f"{prefix}/MEMBERS.json"), shard["members_sha256"])
        ledgers.append((prefix, members(json.loads(ledger_path.read_text(encoding="utf-8")))))
    for name, meta in sorted(catalog["types"].items()):
        lane = meta["lane"]
        target = output / name / "shards"
        target.mkdir(parents=True, exist_ok=False)
        parts, segments = [], []
        fp, path, length = None, None, 0
        def close(parts):
            nonlocal fp, path, length
            if fp is None:
                return
            fp.close()
            parts.append({"path": path.name, "bytes": length, "sha256": digest(path)})
            fp, path, length = None, None, 0
        for prefix, rows in ledgers:
            selected = [(p, h) for p, h in sorted(rows.items()) if p.startswith(lane + "/")]
            if not selected:
                raise ValueError(f"no ledger members for {prefix}/{lane}")
            for member, sha in selected:
                relative = f"{prefix}/{member}"
                src = verified(fetch(relative), sha)
                offset = 0
                with src.open("rb") as source:
                    while offset < src.stat().st_size:
                        if fp is None:
                            path = target / f"shard_{len(parts)+1:04d}.part"
                            fp = path.open("xb")
                        b = source.read(min(CAP-length, 1024*1024))
                        if not b:
                            raise OSError("unexpected end of member")
                        segments.append({"source": relative, "source_sha256": sha, "source_offset": offset,
                                         "part": path.name, "part_offset": length, "bytes": len(b)})
                        fp.write(b)
                        offset += len(b)
                        length += len(b)
                        if length == CAP:
                            close(parts)
                if offset == 0:
                    segments.append({"source": relative, "source_sha256": sha, "source_offset": 0,
                                     "part": None, "part_offset": 0, "bytes": 0})
        close(parts)
        receipt = {"schema": "datagoblin.archive.byteparts.v1", "repo": repo, "revision": rev,
                   "lane": lane, "scheduled_positions": meta["scheduled_positions"],
                   "max_part_bytes": CAP, "parts": parts, "segments": segments,
                   "status": "materialized_hash_verified", "training_stage": False}
        (target / "manifest.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
        print(name, len(parts), sum(p["bytes"] for p in parts), flush=True)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    output = args.output.resolve()
    repo_root = HERE.parent.parent
    if output == repo_root or repo_root in output.parents:
        ap.error("output must be outside the public Git checkout")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        ap.error("output must be empty")
    catalog = json.loads((HERE / "catalog.json").read_text(encoding="utf-8"))
    release = json.loads((HERE / "manifests/immutable-next450m.json").read_text(encoding="utf-8"))
    export(catalog, release, output)

if __name__ == "__main__":
    main()
