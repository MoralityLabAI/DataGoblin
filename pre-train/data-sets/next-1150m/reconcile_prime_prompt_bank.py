"""Exact cross-source prompt-bank reconciliation; preserve original immutable source indexes."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from audit_prime_game_prompts import PLAN, compact, need, sha, write

HERE = Path(__file__).resolve().parent
OLD = HERE/"prime-game-prompt-indexes"


def hf_census(out):
    from huggingface_hub import HfApi

    out.mkdir(parents=True, exist_ok=False)
    api = HfApi()
    datasets = []
    for d in api.list_datasets(author=PLAN["hf_author"], full=True, token=False):
        tags = sorted(d.tags or [])
        datasets.append({"repo": d.id, "revision": d.sha, "tags": tags,
                         "license_tags": [x for x in tags if x.startswith("license:")],
                         "private": bool(d.private), "gated": d.gated, "status": "discovery_only"})
    write(out/"hf-organization.json", sorted(datasets, key=lambda x: x["repo"].casefold()))
    census = json.loads((HERE/"prime-environment-census.json").read_text())
    write(out/"receipt.json", {"schema": "aleph.prime-org-recovery.v1",
          "hf_discovered": len(datasets), "github_discovered": census["github_discovered"],
          "environment_records": census["environment_records"], "admitted_positions": 0,
          "training_ready": False})
    print(compact({"hf_discovered": len(datasets)}), flush=True)


def checked_index(directory):
    receipt = json.loads((directory/"receipt.json").read_text())
    if receipt["status"] != "candidate_only":
        return receipt, None
    path = directory/"selected-rows.jsonl.gz"
    if path.exists():
        raw = path.read_bytes()
    else:
        parts = sorted(directory.glob("selected-rows.jsonl.gz.part-*"))
        need(parts, "missing worker index")
        raw = b"".join(p.read_bytes() for p in parts)
    need(sha(raw) == receipt["compressed_sha256"], "compressed worker digest mismatch")
    plain = gzip.decompress(raw)
    need(sha(plain) == receipt["index_sha256"], "worker plain digest mismatch")
    need(receipt["tokenizer_sha256"] == PLAN["tokenizer_sha256"], "worker tokenizer mismatch")
    return receipt, plain


def reconcile(synlogic, out):
    out.mkdir(parents=True, exist_ok=False)
    # Prefer upstream-reference rows where the same prompt appears in several sources.
    order = ["reasoning_core", "synlogic", "dolci", "prime_intellect2"]
    sources = {name: OLD/("prompt-intake-"+name) for name in order if name != "synlogic"}
    sources["synlogic"] = synlogic
    seen, total, reports, family_counts = set(), Counter(), [], Counter()
    for name in order:
        path = sources[name]
        receipt, raw = checked_index(path)
        if raw is None:
            reports.append({"source": name, "status": receipt["status"]})
            continue
        local, selected = Counter(), Counter()
        keep = bytearray()
        for line in raw.splitlines():
            row = json.loads(line)
            key = row["prompt_sha256"]
            need(row["root"] == "prompt:"+key and len(key) == 64, "invalid prompt identity")
            n, p = row["positions"], row["prompt_positions"]
            need(0 < p <= n and row["training_ready"] is False, "invalid candidate row")
            local["rows"] += 1
            local["positions"] += n
            local["prompt_positions"] += p
            if key in seen:
                keep.append(0)
                selected["cross_source_duplicate_rows"] += 1
                selected["cross_source_duplicate_positions"] += n
                selected["cross_source_duplicate_prompt_positions"] += p
                continue
            seen.add(key)
            keep.append(1)
            selected["selected_rows"] += 1
            selected["selected_positions"] += n
            selected["selected_prompt_positions"] += p
            family_counts[name+"/"+row["family"]] += p
        need(local["rows"] == receipt["counts"]["selected_rows"]
             and local["positions"] == receipt["counts"]["selected_positions"]
             and local["prompt_positions"] == receipt["counts"]["prompt_positions"], "worker accounting mismatch")
        mask = out/(name+".keep.bin")
        mask.write_bytes(keep)
        reports.append({"source": name, "status": "candidate_only", "original_index_sha256": receipt["index_sha256"],
                        "original_compressed_sha256": receipt["compressed_sha256"], "rows": local["rows"],
                        "mask_sha256": hashlib.sha256(keep).hexdigest(), "counts": dict(selected)})
        total.update(selected)
    need(total["selected_rows"] == len(seen), "combined identity mismatch")
    report = {"schema": "aleph.prompt-bank.exact-reconciliation.v1", "source_order": order,
              "counts": dict(total), "prompt_positions_by_source_family": dict(family_counts),
              "sources": reports, "tokenizer_sha256": PLAN["tokenizer_sha256"],
              "admitted_positions": 0, "training_ready": False, "pretrain_credit": 0,
              "boundary": "Byte mask per source in original index order. Exact canonical prompt dedup only; "
                          "cross-source passage/semantic overlap and private history/eval still pending."}
    write(out/"receipt.json", report)
    print(compact({"counts": dict(total), "sources": reports}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("hf-census", "reconcile"))
    p.add_argument("--synlogic", type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if a.action == "hf-census":
        hf_census(a.out)
    else:
        need(a.synlogic is not None, "SynLogic receipt required")
        reconcile(a.synlogic, a.out)
