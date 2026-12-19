"""Package DG-DR-01's tracked source and reviewed receipts."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[4]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    prefixes = (
        "papers/posttraining/", "src/datagoblin/training_gym/dissociation/",
        "training/posttraining/", "tests/unit/test_dissociation_", "tests/integration/test_dissociation_",
    )
    tracked = subprocess.check_output(["git", "ls-files"], cwd=root, text=True).splitlines()
    paths = [name for name in tracked if name.startswith(prefixes)
             and not name.endswith((".tar.gz", ".sha256", "HANDOFF.md"))]
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--", *paths], cwd=root, text=True)
    if dirty:
        raise SystemExit("Commit source and reviewed receipts before packaging")
    payloads = {name: (root / name).read_bytes() for name in paths}
    manifest = {
        "schema": "dg-dr-01-bundle/v1", "source_commit": commit,
        "source_url": f"https://github.com/MoralityLabAI/DataGoblin/tree/{commit}",
        "files": {name: {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
                  for name, data in payloads.items()},
        "replay": "PYTHONPATH=src python -m datagoblin.training_gym.dissociation replay "
                  "--receipt training/posttraining/gyms/dissociated_reasoning/evidence/receipt.json",
    }
    payloads["BUNDLE_MANIFEST.json"] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for name, data in sorted(payloads.items()):
            entry = tarfile.TarInfo(name)
            entry.size, entry.mtime, entry.mode = len(data), 0, 0o644
            archive.addfile(entry, io.BytesIO(data))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as output, gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as compressed:
        compressed.write(buffer.getvalue())
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    args.out.with_suffix(args.out.suffix + ".sha256").write_text(f"{digest}  {args.out.name}\n", encoding="utf-8")
    print(json.dumps({"source_commit": commit, "files": len(payloads), "sha256": digest,
                      "bytes": args.out.stat().st_size}, sort_keys=True))


if __name__ == "__main__":
    main()
