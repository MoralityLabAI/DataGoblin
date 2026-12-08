"""CPU-only comparison of two independently pinned v2 continuation checkpoints.

Compares actual tensor differences rather than differences of aggregate norms.
Raw weights and state are never emitted. Only use trusted operator-owned manifests.
"""
from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path

import torch
from continuation_checkpoint import V2_CHECKPOINT_SCHEMA, _safe_child_path, sha256_bytes


def _verified_file(path, pin):
    raw = path.read_bytes()
    if sha256_bytes(raw) != pin:
        raise ValueError(f"hash mismatch: {path.name}")
    return raw


def compare(left, left_sha, right, right_sha):
    a = json.loads(_verified_file(left / "manifest.json", left_sha))
    b = json.loads(_verified_file(right / "manifest.json", right_sha))
    for field in ("schema", "identity", "parent_checkpoint", "migration_policy", "placement",
                  "clocks", "step", "absolute_positions"):
        if a[field] != b[field]:
            raise ValueError(f"manifest identity mismatch: {field}")
    if a["schema"] != V2_CHECKPOINT_SCHEMA:
        raise ValueError("expected v2 schema")
    states = []
    for root, manifest in ((left, a), (right, b)):
        state = manifest["state"]
        raw = _verified_file(_safe_child_path(root, state["file"]), state["sha256"])
        # This is native Python/NumPy RNG metadata from an independently trusted manifest.
        states.append(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False))
    for field in ("clocks", "cursor", "parent_lineage", "migration_policy"):
        if states[0][field] != states[1][field]:
            raise ValueError(f"native state mismatch: {field}")
    for field in ("group_sha256", "positions", "labels", "lr", "stop", "stage_group"):
        if states[0]["records"][-1][field] != states[1]["records"][-1][field]:
            raise ValueError(f"next-group record mismatch: {field}")
    sums = {k: [0.0, 0.0] for k in ("weight", "muon_m", "adamw_m", "adamw_v")}
    maxima = dict.fromkeys(sums, 0.0)
    for ea, eb in zip(a["parameters"], b["parameters"], strict=True):
        for field in ("name", "shape", "site", "algorithm"):
            if ea[field] != eb[field]:
                raise ValueError(f"parameter identity mismatch: {field}")
        payloads = []
        for root, item in ((left, ea), (right, eb)):
            raw = _verified_file(_safe_child_path(root, item["file"]), item["sha256"])
            payloads.append(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True))
            del raw
        is_muon = ea["algorithm"] == "muon"
        keys = {"weight", "m"} if is_muon else {"weight", "m", "v"}
        if any(set(p) != keys for p in payloads):
            raise ValueError("shard keys mismatch")
        for key in sorted(keys):
            x, y = (p[key] for p in payloads)
            if (x.dtype != torch.float32 or y.dtype != torch.float32
                    or list(x.shape) != ea["shape"] or x.shape != y.shape):
                raise ValueError("tensor shape or dtype mismatch")
            group = "weight" if key == "weight" else ("muon_m" if is_muon else f"adamw_{key}")
            diff, ref = 0.0, 0.0
            for lo in range(0, x.numel(), 2**20):
                hi = lo + 2**20
                xc, yc = x.view(-1)[lo:hi].double(), y.view(-1)[lo:hi].double()
                if not bool(torch.isfinite(xc).all() and torch.isfinite(yc).all()):
                    raise FloatingPointError("nonfinite checkpoint tensor")
                diff += float((xc - yc).square().sum())
                ref += float(xc.square().sum())
            sums[group][0] += diff
            sums[group][1] += ref
            rel = math.sqrt(diff) / max(math.sqrt(ref), 1e-12)
            maxima[group] = max(maxima[group], rel)
        del payloads, x, y, xc, yc
    return {
        "clocks": a["clocks"], "group_sha256": states[0]["records"][-1]["group_sha256"],
        "relative_l2_tensor_difference": {
            k: math.sqrt(v[0]) / max(math.sqrt(v[1]), 1e-12) for k, v in sums.items()
        },
        "max_per_tensor_relative_l2_difference": maxima,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--left", type=Path, required=True)
    p.add_argument("--left-sha256", required=True)
    p.add_argument("--right", type=Path, required=True)
    p.add_argument("--right-sha256", required=True)
    args = p.parse_args()
    print(json.dumps(compare(args.left, args.left_sha256, args.right, args.right_sha256), allow_nan=False))


if __name__ == "__main__":
    main()
