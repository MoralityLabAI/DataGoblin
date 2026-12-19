#!/usr/bin/env python3
"""Read-only export of the latest Aleph 1B training group to a native FP32 safetensors file.

Generalizes post_training/certstop/export_100m.py (which is pinned to step 383). Inference only: optimizer
moments and state.pt are never deserialized. Every shard is SHA-256 checked against the group manifest and the
manifest itself against --manifest-sha256 (default: HF LATEST.json digest is printed, never trusted blindly).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import tempfile
from pathlib import Path

TOKENIZER = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def geometry(d=2048, vocab=49152, heads=16, kv=4, core_ff=8960) -> dict[str, list[int]]:
    out = {"embed.weight": [vocab, d], "norm.weight": [d]}
    for i in range(14):
        ff = core_ff if 1 <= i <= 10 else 4 * d
        for n, s in {"n1.weight": [d], "n2.weight": [d], "q.weight": [d, d], "kp.weight": [kv * (d // heads), d],
                     "v.weight": [kv * (d // heads), d], "o.weight": [d, d], "up.weight": [ff, d],
                     "gate.weight": [ff, d], "down.weight": [d, ff]}.items():
            out[f"blocks.{i}.{n}"] = s
    return out


def export(group: Path, out: Path, manifest_sha: str | None) -> dict:
    import torch
    manifest = group / "manifest.json"
    digest = sha(manifest)
    if manifest_sha and digest != manifest_sha:
        raise ValueError("manifest digest mismatch")
    m = json.loads(manifest.read_bytes())
    if m["schema"] != "aleph.direct-a.continuation.v1" or m["identity"]["tokenizer"] != TOKENIZER:
        raise ValueError("unexpected schema/tokenizer")
    geo = geometry()
    if sum(map(math.prod, geo.values())) != 999_352_320 or len(m["parameters"]) != len(geo):
        raise ValueError("geometry mismatch")
    rows, seen = m["parameters"], set()
    for r in rows:
        if r["name"] not in geo or r["shape"] != geo[r["name"]] or not re.fullmatch(r"p[0-9]{4}\.pt", r["file"]):
            raise ValueError("bad parameter row " + r["name"])
        if r["file"] in seen:
            raise ValueError("duplicate shard")
        seen.add(r["file"])
    header, off = {}, 0
    for r in rows:
        n = 4 * math.prod(r["shape"])
        header[r["name"]] = {"dtype": "F32", "shape": r["shape"], "data_offsets": [off, off + n]}
        off += n
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * ((-len(raw)) % 8)
    if out.exists():
        raise FileExistsError(out)
    fd, tmp = tempfile.mkstemp(prefix=out.name + ".", suffix=".partial", dir=out.parent)
    tmp = Path(tmp)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(struct.pack("<Q", len(raw)))
            f.write(raw)
            for r in rows:
                p = group / r["file"]
                if sha(p) != r["sha256"]:
                    raise ValueError("shard hash mismatch " + r["file"])
                w = torch.load(p, map_location="cpu", weights_only=True, mmap=True)["weight"]
                if w.dtype != torch.float32 or list(w.shape) != r["shape"]:
                    raise ValueError("dtype/shape " + r["name"])
                for chunk in w.contiguous().view(-1).split(1 << 20):
                    if not bool(torch.isfinite(chunk).all()):
                        raise ValueError("nonfinite " + r["name"])
                    f.write(memoryview(chunk.numpy()).cast("B"))
                del w
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    data = {"schema": "dg-mesh01-native-export-v1", "manifest_sha256": digest, "step": m["step"],
            "positions": m["absolute_positions"], "file_bytes": out.stat().st_size, "sha256": sha(out),
            "inference_only": True, "optimizer_moments_exported": False}
    out.with_suffix(out.suffix + ".receipt.json").write_text(json.dumps(data, indent=2) + "\n")
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--manifest-sha256")
    a = ap.parse_args()
    print(json.dumps(export(a.group, a.out, a.manifest_sha256), indent=2))
