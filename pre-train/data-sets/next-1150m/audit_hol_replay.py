"""Materialize original HOL game-design generators, excluding prior and diagnostic rows."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

from dedup import window_keys
from harvest_public_code import tokenizer
from replay_games_prior import Screen, need, sha, synthetic_prior

REPO = "MoralityLabAI/DataGoblin"
BASE = "pre-train/data-sets/game-design"
PINS = [
    {"id": "hol01", "commit": "4c3bcd91497921b4f0690d1f5e88b69f214968ea",
     "path": f"{BASE}/hol-01/generate.mjs", "blob": "532858dfbfe889a9b1586f3923413993d2df1521",
     "args": ["--per-family", "1024", "--eval-per-family", "32", "--seed", "20261130"],
     "expected_train": 8192, "expected_dev": 256, "expected_test": 256},
    {"id": "hol234", "commit": "f67816670fc09ba0f98202b95201cab0f07b1724",
     "path": f"{BASE}/hol-234/generate-v2.mjs", "blob": "2b164c6f76192956f8cb6983be36ceefb6310bc8",
     "args": ["--per-cell", "512", "--eval-per-cell", "16", "--seed", "20261201"],
     "expected_train": 24576, "expected_dev": 768, "expected_test": 768},
]
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"


def compact(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"))


def source(spec, dest):
    uri = f"https://raw.githubusercontent.com/{REPO}/{spec['commit']}/{spec['path']}"
    with urllib.request.urlopen(uri, timeout=60) as r:
        data = r.read(131073)
    oid = hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
    need(len(data) <= 131072 and oid == spec["blob"], "HOL generator pin mismatch")
    dest.write_bytes(data)
    return sha(data)


def read_rows(directory, split):
    for path in sorted(directory.glob(f"{split}-*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                need(row["split"] == split and row["rights"] == "original_synthetic",
                     "HOL split or rights mismatch")
                yield row


def materialize(indexes, out):
    out.mkdir(parents=True, exist_ok=False)
    tok = tokenizer()
    prior = synthetic_prior(indexes, tok)
    report_prior = prior[3]
    roots, hashes, windows = prior[:3]
    counts, reports = Counter(), []
    with tempfile.TemporaryDirectory(prefix="aleph-hol-replay-") as td:
        tmp = Path(td)
        runs = []
        for spec in PINS:
            script, dest = tmp / (spec["id"]+".mjs"), tmp / spec["id"]
            generator_sha = source(spec, script)
            subprocess.run(["node", str(script), *spec["args"], "--out", str(dest),
                            "--include-eval"], check=True, timeout=1200)
            receipt = json.loads((dest / "receipt.json").read_text())
            # Replay exactly once more and compare all emitted split bytes.
            again = tmp / (spec["id"]+"-replay")
            subprocess.run(["node", str(script), *spec["args"], "--out", str(again),
                            "--include-eval"], check=True, timeout=1200)
            for f in dest.glob("*.jsonl"):
                need(sha(f.read_bytes()) == sha((again/f.name).read_bytes()), "HOL replay mismatch")
            need(receipt == json.loads((again/"receipt.json").read_text()), "HOL receipt replay mismatch")
            runs.append((spec, dest, generator_sha, receipt))
        # Diagnostic examples are kept only as exclusion hashes and never persisted.
        eval_roots, eval_shapes, eval_keys, eval_windows = set(), set(), set(), set()
        for spec, dest, _, _ in runs:
            for split in ("dev", "test"):
                n = 0
                for row in read_rows(dest, split):
                    rid = spec["id"]+":"+row["root_id"]
                    need(rid not in eval_roots, "duplicate diagnostic root")
                    eval_roots.add(rid)
                    if row.get("shape_id"):
                        eval_shapes.add(spec["id"]+":"+row["shape_id"])
                    ids = np.asarray(tok.encode(row["text"], add_special_tokens=False).ids,
                                     dtype=np.uint32)
                    eval_keys.add(sha(ids.tobytes()))
                    eval_windows.update(int(x) for x in window_keys(ids))
                    n += 1
                need(n == spec["expected_"+split], "diagnostic count mismatch")
        screen = Screen((roots, hashes, windows, report_prior))
        seen_shapes = set()
        for spec, dest, generator_sha, receipt in runs:
            target = out / (spec["id"]+".jsonl.gz")
            local = Counter()
            by_family = Counter()
            with target.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
                for row in read_rows(dest, "train"):
                    local["scanned_rows"] += 1
                    text = row["text"]
                    ids = np.asarray(tok.encode(text, add_special_tokens=False).ids, dtype=np.uint32)
                    n = len(ids)
                    local["scanned_positions"] += n
                    root = spec["id"]+":"+row["root_id"]
                    shape = spec["id"]+":"+row["shape_id"] if row.get("shape_id") else None
                    keys = {int(x) for x in window_keys(ids)}
                    if (root in eval_roots or sha(ids.tobytes()) in eval_keys
                            or (shape and shape in eval_shapes)
                            or (keys and len(keys & eval_windows)/len(keys) >= .20)):
                        reason = "diagnostic_hold"
                    elif shape and shape in seen_shapes:
                        reason = "shape_hold"
                    elif not 64 <= n <= 8192:
                        reason = "length_hold"
                    else:
                        reason = screen.evaluate(root, ids)
                    local[reason+"_rows"] += 1
                    local[reason+"_positions"] += n
                    if reason != "selected":
                        continue
                    if shape:
                        seen_shapes.add(shape)
                    family = row["family"]
                    proof = sha(compact({"spec": row["spec"], "answer": row["answer"],
                                         "verifier": row["verifier"], "generator_sha256": generator_sha}))
                    f.write((compact({"root": root, "canonical_root": root, "doc_id": root,
                        "family": family, "lane": "games_verified_synthetic",
                        "parent_lane": "open_reasoning", "objective": "next_token",
                        "view": "checked_game_design", "verification": row["verification"],
                        "verification_receipt_sha256": proof, "source_repo": REPO,
                        "source_uri": f"https://github.com/{REPO}/blob/{spec['commit']}/{spec['path']}",
                        "source_revision": spec["commit"], "source_path": spec["path"]+"#"+row["root_id"],
                        "source_sha256": sha(text), "generator_sha256": generator_sha,
                        "shape_id": shape, "difficulty": row.get("difficulty"),
                        "rights": "original_generated_synthetic", "rights_status": "pending_intake_review",
                        "custody": "candidate", "train_designated": True, "text": text,
                        "frozen_tokenizer_positions": n})+"\n").encode())
                    by_family[family] += n
            need(local["scanned_rows"] == spec["expected_train"], "training count mismatch")
            need(target.stat().st_size < 20*1024*1024, "oversized compressed shard")
            r = {"source": spec, "generator_sha256": generator_sha, "generation_receipt": receipt,
                 "counts": dict(local), "by_family_positions": dict(by_family),
                 "payload_sha256": sha(target.read_bytes()), "payload_bytes": target.stat().st_size}
            reports.append(r)
            counts.update(local)
            print(compact(r), flush=True)
    result = {"schema": "aleph.hol-replay-expansion.v1", "tokenizer_sha256": TOKENIZER_SHA,
              "prior_synthetic": report_prior, "counts": dict(counts), "sources": reports,
              "diagnostic_roots_excluded": len(eval_roots), "admitted_positions": 0,
              "training_ready": False, "boundary": "Original Node generators replayed twice; "
              "public diagnostic roots held. Private history and sealed evaluation admission pending."}
    (out/"SUMMARY.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    print(compact(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--indexes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    materialize(a.indexes, a.out)
