"""Isolated qualification using real generated data and artificial prior custody.

No production custody receipt is fabricated. The test substitutes the index
accessor and a two-shard test schedule only inside the Python process. It
runs the actual intake, production tokenizer, lane writer and packed stream
at the original context/group geometry. Export only a fixture test receipt,
never fixture release shards or a training-ready receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

import intake
from audit_wholesale_sources import digest
from dedup import exact_key, window_keys
from replay_remaining_lanes import SPEC
from stage_first_tranche import stage_one

HERE = Path(__file__).resolve().parent
GROUP = 262144
LANE = "games_verified_synthetic"


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def fixture_index(work, tokenizer):
    # The token arrays are built using the already validated production tokenizer.
    rows = []
    for part in sorted((work / "candidates").glob("*/*/part-*.jsonl")):
        with part.open(encoding="utf-8") as f:
            for line in f:
                rows.append(json.loads(line))
                if len(rows) >= 128:
                    break
        if len(rows) >= 128:
            break
    if len(rows) < 128:
        raise ValueError("insufficient procedural fixture rows")
    selected = []
    for row in rows:
        a = np.asarray(tokenizer.encode(row["text"], add_special_tokens=False).ids, dtype="<u4")
        keys = window_keys(a)
        if keys.size:
            selected.append((row, a, keys))
        if len(selected) >= 32:
            break
    if len(selected) < 32:
        raise ValueError("insufficient sampled windows in fixture")
    roots = [row["root"] for row, _, _ in selected[:8]]
    full = [hashlib.sha256(a.tobytes()).hexdigest() for _, a, _ in selected[8:16]]
    exact = np.array([exact_key(a) for _, a, _ in selected[8:16]], dtype=np.uint64)
    eval_w = np.unique(np.concatenate([w for _, _, w in selected[16:24]]))
    train_w = np.unique(np.concatenate([w for _, _, w in selected[24:32]]))
    idx = work / "isolated-fixture-index"
    idx.mkdir()
    write_json(idx / "roots.json", roots)
    write_json(idx / "full_sha256.json", full)
    np.save(idx / "exact.npy", np.unique(exact))
    np.save(idx / "train_windows.npy", train_w)
    np.save(idx / "eval_windows.npy", eval_w)
    marker = {
        "schema": "aleph.TEST-ONLY.custody-fixture.v1",
        "root_collisions": 8, "exact_collisions": 8,
        "eval_window_collisions": 8, "train_window_collisions": 8,
        "training_ready": False,
        "members": {p.name: digest(p) for p in sorted(idx.iterdir())},
    }
    write_json(idx / "TEST_ONLY.json", marker)
    return idx, digest(idx / "TEST_ONLY.json")


def check_db(work):
    counts = Counter()
    with sqlite3.connect(work / "admission.sqlite") as con:
        for (stats,) in con.execute("SELECT stats FROM parts"):
            counts.update(json.loads(stats))
        n, positions = con.execute("SELECT COUNT(*),SUM(positions) FROM docs").fetchone()
        roots = con.execute("SELECT COUNT(*) FROM roots").fetchone()[0]
    if counts["admitted"] != n or counts["positions"] != positions or roots != n:
        raise ValueError("admission accounting mismatch")
    return counts


def qualify(indexes, primitives, tokenizer_path, output):
    production_load, *_ = intake.load_primitives(primitives)
    tok = production_load(tokenizer_path)
    real_plan = intake.PLAN
    if real_plan["geometry"]["update_group_positions"] != GROUP:
        raise ValueError("unexpected production geometry")
    with tempfile.TemporaryDirectory(prefix="aleph-test-only-") as td:
        work = Path(td)
        staged = stage_one(indexes, work, "procedural", None, True)
        if staged["counts"]["positions"] != SPEC["generated"]["candidate_positions"]:
            raise ValueError("generated candidate staging mismatch")
        idx, idx_sha = fixture_index(work, tok)
        start = 850625536
        shards = [
            {"shard": i, "positions": 2 * GROUP, "update_groups": 2,
             "nominal_start": start + (i - 1) * 2 * GROUP,
             "nominal_stop": start + i * 2 * GROUP, "lane_targets": {LANE: 2 * GROUP}}
            for i in (1, 2)
        ]
        fixture_plan = {**real_plan, "shards": shards}
        # All production custody validation remains untouched outside this fixture.
        with patch.object(intake, "index_receipt", return_value=(idx, idx_sha)), \
                patch.object(intake, "PLAN", fixture_plan):
            intake.admit(work, primitives, tokenizer_path)
            counts = check_db(work)
            for key in ("prior_or_assigned_root", "prior_exact", "eval_overlap", "prior_overlap"):
                if counts[key] < 1:
                    raise ValueError("fixture collision not rejected: " + key)
            if counts["positions"] < 4 * GROUP:
                raise ValueError("insufficient fixture admission after dedup")
            intake.admit(work, primitives, tokenizer_path)
            if check_db(work) != counts:
                raise ValueError("restart changed admission accounting")
            for shard in (1, 2):
                intake.build(work, primitives, tokenizer_path, shard)
            assigned, complete = intake.assigned_roots(work)
            if complete != 2 or not assigned:
                raise ValueError("fixture release root assignment mismatch")
            reports = []
            for shard in (1, 2):
                base = work / "release" / f"shard_{shard:02d}"
                replay = json.loads((base / "REPLAY.json").read_text())
                admission = json.loads((base / "ADMISSION_RECEIPT.json").read_text())
                if (replay["full_groups"] != 2 or not replay["restart_parity_verified"]
                        or not replay["saved_cursor_sha256"] or replay["lane_positions"][LANE] != 2 * GROUP
                        or admission["packed_nonpadding_positions"] != 2 * GROUP):
                    raise ValueError("fixture group replay mismatch")
                reports.append({
                    "fixture_shard": shard, "positions": 2 * GROUP, "groups": 2,
                    "labels": replay["total_labels"], "restart_parity_verified": True,
                    "terminal_cursor_sha256": replay["terminal_cursor_sha256"],
                })
            # Explicitly show fail-closed quota shortage with unchanged root custody.
            impossible = {**fixture_plan, "shards": [
                *shards,
                {"shard": 3, "positions": 100 * GROUP, "update_groups": 100,
                 "nominal_start": start + 4 * GROUP, "nominal_stop": start + 104 * GROUP,
                 "lane_targets": {LANE: 100 * GROUP}},
            ]}
            with patch.object(intake, "PLAN", impossible):
                try:
                    intake.build(work, primitives, tokenizer_path, 3)
                except ValueError as exc:
                    if not str(exc).startswith("HOLD"):
                        raise
                else:
                    raise AssertionError("impossible quota did not halt")
            if (work / "release" / "shard_03").exists():
                raise ValueError("shortfall created a release")
        result = {
            "schema": "aleph.TEST-ONLY.real-payload-packing.v1",
            "source": "original_verified_procedural", "source_positions": staged["counts"]["positions"],
            "fixture_prior_only": True, "fixture_admission_counts": dict(counts),
            "fixture_packed_positions": 4 * GROUP, "fixture_shards": reports,
            "fixture_unique_assigned_roots": len(assigned), "admission_restart_verified": True,
            "quota_shortfall_halt_verified": True, "fixture_release_exported": False,
            "actual_corpus_admitted_positions": 0, "training_ready": False,
            "primitives_commit": "63e79f3b877ec9368db0b312f17ea38a92cfe34e",
            "boundary": "Real procedural payload; artificial prior/eval collisions; test-only quota and receipts.",
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--indexes", type=Path, required=True)
    p.add_argument("--primitives", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    qualify(a.indexes, a.primitives, a.tokenizer, a.out)
