"""Restore the exact verified first-tranche source bundle from regular Git blobs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_manifest(base):
    expected = json.loads((base / "source-pin.json").read_text(encoding="utf-8"))
    manifest = json.loads((base / "SHARDS.json").read_text(encoding="utf-8"))
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError("bundle source pin mismatch: " + key)
    parts = manifest["parts"]
    if not parts or sum(p["bytes"] for p in parts) != expected["archive_bytes"]:
        raise ValueError("incomplete shard manifest")
    for i, entry in enumerate(parts):
        if entry["path"] != f"bundle.zip.part-{i:03d}":
            raise ValueError("unexpected shard order or path")
        path = base / entry["path"]
        if (path.stat().st_size != entry["bytes"] or entry["bytes"] > expected["max_shard_bytes"]
                or digest(path) != entry["sha256"]):
            raise ValueError("corrupt shard: " + path.name)
    return manifest


def restore(base, output):
    manifest = verify_manifest(base)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".aleph-bundle-", dir=output.parent) as td:
        archive = Path(td) / "bundle.zip"
        with archive.open("wb") as dst:
            for entry in manifest["parts"]:
                with (base / entry["path"]).open("rb") as src:
                    shutil.copyfileobj(src, dst, length=1 << 20)
        if archive.stat().st_size != manifest["archive_bytes"] or digest(archive) != manifest["archive_sha256"]:
            raise ValueError("reconstructed archive hash mismatch")
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError("ZIP integrity check failed")
        os.replace(archive, output)
    print(json.dumps({"status": "verified_archive_restored", "bytes": manifest["archive_bytes"],
                      "sha256": manifest["archive_sha256"], "path": str(output)}, sort_keys=True))


def extract(archive, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".aleph-extract-", dir=output.parent) as td:
        dest = Path(td) / "bundle"
        dest.mkdir()
        with zipfile.ZipFile(archive) as z:
            seen = set()
            for info in z.infolist():
                p = PurePosixPath(info.filename)
                if (p.is_absolute() or ".." in p.parts or "\\" in info.filename
                        or ":" in info.filename or not p.parts
                        or stat.S_ISLNK(info.external_attr >> 16) or p in seen):
                    raise ValueError("unsafe ZIP member")
                seen.add(p)
            z.extractall(dest)
        os.rename(dest, output)
    print(json.dumps({"status": "extracted", "path": str(output)}, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=HERE)
    parser.add_argument("--out", type=Path, required=True, help="New output ZIP path")
    parser.add_argument("--extract", type=Path, help="Optional new directory for verified ZIP contents")
    args = parser.parse_args()
    restore(args.base.resolve(), args.out.resolve())
    if args.extract:
        extract(args.out.resolve(), args.extract.resolve())
