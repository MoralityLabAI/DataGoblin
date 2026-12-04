"""Materialize pinned original synthetic candidates, never publish/admit automatically."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

COMMIT = "2c9db2df5874023bf12cbb8f3b0d51e4e4ccee78"
BLOB = "8a4f0da8965f46cab0d4954c757a9d8fa094020f"
SOURCE = "experiments/SELF-FS-01/run.mjs"

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selfmodels", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    ref = COMMIT + ":" + SOURCE
    blob = subprocess.check_output(["git", "-C", str(args.selfmodels), "rev-parse", ref], text=True).strip()
    if blob != BLOB:
        raise SystemExit("pinned generator blob mismatch")
    src = subprocess.check_output(["git", "-C", str(args.selfmodels), "show", ref])
    raw = subprocess.check_output(["node", "--input-type=module", "-", "export-curriculum"], input=src, timeout=120)
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(rows) != 3072 or len({r["id"] for r in rows}) != 3072:
        raise SystemExit("unexpected count or duplicate ID")
    if len({r["text"] for r in rows}) != 3072:
        raise SystemExit("duplicate text")
    if sum(len(r["text"].encode("utf-16-le")) // 2 for r in rows) != 1259008:
        raise SystemExit("unexpected text size")
    for r in rows:
        root = r["root"]
        # Seven semantic bits, excluding belief (bit 2) and nuisance style (bit 5).
        parity = sum((root >> i) & 1 for i in (0, 1, 3, 4, 6, 7)) % 2
        if r["split"] != "train" or parity != 0 or r["source"] != "SELF-FS-01/original-synthetic":
            raise SystemExit("split or provenance violation")
        if int(r["score"] > 0) != r["action"]:
            raise SystemExit("action and score disagree")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        f.write(raw)
    receipt = {
        "records": len(rows),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "admitted_tokens": 0,
        "token_count": None,
        "status": "candidate_only",
    }
    print(json.dumps(receipt, indent=2))

if __name__ == "__main__":
    main()
