"""Persist measured public-source index data as bounded normal Git files."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from audit_wholesale_sources import digest

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "bulk-expansion-plan.json").read_text(encoding="utf-8"))
MAX_PART = 20 * 1024 * 1024


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def persist(root, output):
    output.mkdir(parents=True, exist_ok=False)
    results, lanes = [], Counter()
    for source in PLAN["sources"]:
        name = source["id"]
        base = root / ("aleph-bulk-" + name)
        if not base.is_dir():
            results.append({"id": name, "status": "missing_or_failed"})
            continue
        receipt = json.loads((base / "receipt.json").read_text())
        pin = json.loads((base / "source-pin.json").read_text())
        idx = base / "selected-rows.jsonl.gz"
        if (receipt["id"] != name or pin["id"] != name or receipt["lane"] != source["lane"]
                or receipt["revision"] != pin["revision"] or pin["repo"] != source["repo"]
                or receipt["tokenizer_sha256"] != PLAN["tokenizer_sha256"]
                or digest(idx) != receipt["selected_index_sha256"]
                or digest(base / "source-pin.json") != receipt["source_pin_sha256"]
                or receipt["admitted_positions"] != 0):
            raise ValueError("invalid source receipt: " + name)
        target = output / name
        target.mkdir()
        (target / "source-pin.json").write_bytes((base / "source-pin.json").read_bytes())
        (target / "receipt.json").write_bytes((base / "receipt.json").read_bytes())
        parts = []
        combined = hashlib.sha256()
        with idx.open("rb") as f:
            for i in range((idx.stat().st_size + MAX_PART - 1) // MAX_PART):
                raw = f.read(MAX_PART)
                part = f"selected-rows.jsonl.gz.part-{i:03d}"
                (target / part).write_bytes(raw)
                combined.update(raw)
                parts.append({"path": part, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
            if f.read(1):
                raise ValueError("unconsumed index bytes")
        if combined.hexdigest() != receipt["selected_index_sha256"]:
            raise ValueError("split index hash mismatch")
        write(target / "SHARDS.json", {
            "schema": "aleph.bulk-expansion.index-shards.v1", "parts": parts,
            "archive_sha256": combined.hexdigest(), "archive_bytes": idx.stat().st_size,
        })
        n = receipt["counts"].get("candidate_positions", 0)
        lanes[receipt["lane"]] += n
        results.append({"id": name, "status": "candidate_index_persisted", "positions": n,
                        "gross_positions": receipt["counts"]["gross_positions"], "parts": len(parts),
                        "revision": receipt["revision"], "index_sha256": receipt["selected_index_sha256"]})
    if not any(r["status"] == "candidate_index_persisted" for r in results):
        raise ValueError("no completed source indexes")
    report = {"schema": "aleph.bulk-expansion.persisted.v1", "results": results,
              "candidate_positions_by_lane": dict(lanes), "candidate_positions": sum(lanes.values()),
              "admitted_positions": 0, "training_ready": False}
    write(output / "SUMMARY.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    persist(a.input, a.output)
