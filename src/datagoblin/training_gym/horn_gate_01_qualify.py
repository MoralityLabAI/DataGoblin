"""Qualify the exact HORN-GATE corpus and native Lean certificates."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

from .horn_gate_01 import SCHEMA, certify_pair, digest, split_pack, verify_lean


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lean", type=Path, required=True)
    p.add_argument("--train-pairs", type=int, default=1024)
    p.add_argument("--eval-pairs", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261129)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    lean = a.lean.resolve()
    version = subprocess.check_output([str(lean), "--version"], text=True).strip()
    if "4.19.0" not in version:
        raise RuntimeError("expected Lean 4.19.0, got " + version)
    pack = split_pack(a.train_pairs, a.eval_pairs, a.seed)
    manifest = {"schema": SCHEMA, "data_seed": a.seed, "teacher_data_included": False,
                "lean_version": version, "lean_executable_sha256": hashlib.sha256(lean.read_bytes()).hexdigest(),
                "splits": {}, "scope": "synthetic pilot; depth OOD, name/order randomized, two structural families"}
    for split, rows in pack.items():
        for i in range(0, len(rows), 2):
            assert certify_pair(rows[i:i+2])
        # Store public and private fields separately. Trainers use only train labels.
        public = a.out / f"{split}.public.jsonl"
        gold = a.out / f"{split}.gold.jsonl"
        public.write_text("".join(json.dumps({"id": r["id"], "input": r["public"]}, sort_keys=True)
                                  + "\n" for r in rows), encoding="utf-8")
        gold.write_text("".join(json.dumps({k: v for k, v in r.items() if k != "public"}, sort_keys=True)
                                + "\n" for r in rows), encoding="utf-8")
        receipt = verify_lean(rows, lean, chunk_size=64)
        manifest["splits"][split] = {
            "rows": len(rows), "pairs": len(rows)//2, "bag_ceiling": 0.5,
            "ids_sha256": digest([r["id"] for r in rows]),
            "public_sha256": hashlib.sha256(public.read_bytes()).hexdigest(),
            "gold_sha256": hashlib.sha256(gold.read_bytes()).hexdigest(),
            "family_depth": dict(Counter(f"{r['family']}:{r['depth']}" for r in rows)),
            "kernel": receipt,
        }
        (a.out/"qualification.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n",
                                               encoding="utf-8")
        print(json.dumps({"split": split, "rows": len(rows), "pairs": len(rows)//2,
                          "axiom_free_proofs": receipt["positive_proofs"],
                          "axiom_free_refutations": receipt["negative_refutations"]}), flush=True)


if __name__ == "__main__":
    main()
