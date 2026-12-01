"""SE16-NATIVE Stage D helper: Zero-mmap extraction of 48 semantic pairs from local aleph_1b_10m_v2.

Reuses the exact Stage D prompt panel from SE15 (disjoint 16 train / 16 cal / 16 confirm)
so aleph_1b_10m_v2 (10M tokens) and aleph_1b_100m (100M tokens) are compared head-to-head
on identical prompts under identical zero-mmap CPU-only streaming (< 1.5 GiB RSS).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "src", REPO_ROOT / "experiments" / "se15_native"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import extract_se15_aleph  # noqa: E402

from datagoblin.research.se13_adapters import memory_usage_mib, sha256_file  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--checkpoint-id", type=str, default="aleph_1b_10m_v2")
    parser.add_argument("--out-npz", type=Path, required=True)
    parser.add_argument("--out-meta", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    from tokenizers import Tokenizer

    t0 = time.perf_counter()
    torch.set_num_threads(args.threads)
    ckpt_sha = sha256_file(args.checkpoint)
    tok_sha = sha256_file(args.tokenizer)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    sem_panel = extract_se15_aleph.build_stage_d_semantic_panel(tokenizer)
    sem_tokens = [r["fact_ids"] for r in sem_panel] + [r["query_ids"] for r in sem_panel]
    sem_out = extract_se15_aleph.run_batched_zero_mmap(
        args.checkpoint, sem_tokens, max_passes=2, return_logits=False
    )
    n_sem = len(sem_panel)
    fact_hidden_p2 = sem_out["hidden_by_pass"][:n_sem, 2, :]
    query_hidden_p2 = sem_out["hidden_by_pass"][n_sem:, 2, :]

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        fact_hidden_p2=fact_hidden_p2,
        query_hidden_p2=query_hidden_p2,
        sem_class_ids=np.array([r["class_id"] for r in sem_panel], dtype=np.int64),
        sem_split_ids=np.array(
            [0 if r["split"] == "train" else (1 if r["split"] == "calibration" else 2) for r in sem_panel],
            dtype=np.int64,
        ),
    )

    wall = round(time.perf_counter() - t0, 3)
    mem = memory_usage_mib()
    meta = {
        "schema": "se16.aleph_semantic_extraction.v1",
        "checkpoint_id": args.checkpoint_id,
        "checkpoint_sha256": ckpt_sha,
        "tokenizer_sha256": tok_sha,
        "hidden_width": int(fact_hidden_p2.shape[1]),
        "total_pairs": n_sem,
        "all_finite": bool(np.isfinite(fact_hidden_p2).all() and np.isfinite(query_hidden_p2).all()),
        "wall_seconds": wall,
        "memory_mib": mem,
        "within_1_5_gib_ram_cap": mem["peak_rss_mib"] < 1536.0,
    }
    args.out_meta.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"[SE16 10M EXTRACT DONE] wall={wall}s | peak_rss={mem['peak_rss_mib']} MiB | sha={ckpt_sha[:12]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
