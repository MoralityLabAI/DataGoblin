"""Check the published GB5 file bundle against its recorded bytes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    manifest = root / "reports/goblinbench_v5/source_manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data.get("schema") != "gb5.release_manifest.v1":
        raise ValueError("release_manifest_schema")
    seen: set[str] = set()
    for row in data["files"]:
        relative = row["path"]
        path = root / relative
        if relative in seen or Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError("invalid_release_path")
        seen.add(relative)
        content = path.read_bytes()
        if len(content) != row["bytes"] or hashlib.sha256(content).hexdigest() != row["sha256"]:
            raise ValueError("release_hash_mismatch:" + relative)
    print(json.dumps({"schema": "gb5.release_check.v1", "result": "passed", "files_checked": len(seen)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
