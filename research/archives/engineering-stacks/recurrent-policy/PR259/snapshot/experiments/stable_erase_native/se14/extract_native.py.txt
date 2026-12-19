"""Read-only native Aleph feature extractor; requires an existing local checkpoint and custody files."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from datagoblin.research.se13_adapters import AlephStreamingAdapter, sha256_file  # noqa: E402

ALEPH_SHA = "1f226c608302a12b3535a90575342f88a4c4fb7f7acc2caa3b50ce71e1e96991"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_roots(rows: list[dict]) -> list[list[int]]:
    if [r.get("split") for r in rows] != ["fit"] * 8 + ["confirmation"] * 8:
        raise ValueError("require eight fit roots followed by eight stewarded confirmation roots")
    ids = [r["token_ids"] for r in rows]
    if any(len(x) != 64 or any(type(t) is not int or not 0 <= t < 49152 for t in x) for x in ids):
        raise ValueError("each root must contain exactly 64 valid token IDs")
    if len({x[0] for x in ids}) != 16:
        raise ValueError("first tokens must be root-disjoint to avoid identical nonempty prefixes")
    return ids


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--roots", required=True, type=Path)
    p.add_argument("--parity-checks", required=True, type=Path)
    p.add_argument("--features", required=True, type=Path)
    p.add_argument("--receipt", required=True, type=Path)
    a = p.parse_args()
    if a.features.exists() or a.receipt.exists():
        raise FileExistsError("refuse to overwrite feature bank or receipt")
    if a.features.suffix != ".npz":
        raise ValueError("feature output must be .npz")
    torch.set_num_threads(2)
    started = time.perf_counter()
    checkpoint_sha = sha256_file(a.checkpoint)
    if checkpoint_sha != ALEPH_SHA:
        raise ValueError("checkpoint is not the pinned Aleph 100M-token checkpoint")
    roots_bytes = a.roots.read_bytes()
    ids = validate_roots(json.loads(roots_bytes)["roots"])
    checks = json.loads(a.parity_checks.read_text(encoding="utf-8"))
    if [(len(r["tokenizers_ids"]), r["native_top1_id"]) for r in checks] != [(5, 253), (10, 216), (6, 260), (5, 216)]:
        raise ValueError("require the four original independently recorded SE13 FP32 parity fixtures")
    adapter = AlephStreamingAdapter(a.checkpoint)
    for row in checks:
        result = adapter.forward_logits_and_trajectory(row["tokenizers_ids"], reasoning=2, answer=1)
        if not result["all_finite"] or result["top1_id"] != row["native_top1_id"]:
            raise RuntimeError("SE13 parity failed")
        del result
    features = np.empty((16, 4, 64, 2048), dtype=np.float32)
    for i, tokens in enumerate(ids):
        result = adapter.forward_logits_and_trajectory(tokens, reasoning=4, answer=1, return_logits=False)
        if not result["all_finite"] or len(result["pass_states"]) != 5:
            raise RuntimeError("native hidden-state extraction failed")
        for j, state in enumerate(result["pass_states"][1:]):
            features[i, j] = state[0].detach().cpu().float().numpy()
        del result
    if not np.isfinite(features).all() or sha256_file(a.checkpoint) != checkpoint_sha:
        raise RuntimeError("nonfinite features or checkpoint changed")
    np.savez(a.features, features=features)
    receipt = dict(schema="se14-native-features/v1", checkpoint_sha256=checkpoint_sha,
                   roots_sha256=sha(roots_bytes), parity_matches=4, features_sha256=sha(features.tobytes()),
                   shape=list(features.shape), wall_seconds=time.perf_counter() - started,
                   source="native_core_passes_1_to_4_pre_coda", context_tokens=64,
                   sequence_state_modified=False, checkpoint_modified=False)
    a.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
