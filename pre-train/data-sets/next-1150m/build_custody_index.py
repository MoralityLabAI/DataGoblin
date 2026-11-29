"""Index the verified 850M custody. Uses the legacy 64-token window kernel.

All prior rows must be supplied by verify_custody.py. No candidate data or
train/eval panel content is emitted into public Git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np
from dedup import exact_key, window_keys
from verify_custody import HERE, PINS, check, digest


def row_tokens(row):
    ids = row["token_ids"]
    if isinstance(ids, str):
        ids = json.loads(ids)
    a = np.asarray(ids)
    if a.ndim != 1 or a.size == 0 or not np.issubdtype(a.dtype, np.integer):
        raise ValueError("malformed prior token array")
    if int(a.min()) < 0 or int(a.max()) >= 49152:
        raise ValueError("prior token outside vocabulary")
    return a.astype("<u4", copy=False)


def index_custody(work: Path):
    base = work / "prior"
    receipt_path = base / "VERIFIED.json"
    receipt = json.loads(receipt_path.read_text())
    if receipt["schema"] != "aleph.next1150m.verified-custody.v1":
        raise ValueError("wrong custody receipt")
    check(HERE / "custody-pins.json", receipt["pins_sha256"])
    if receipt["next450m_shards_verified"] != 9 or len(receipt["revisions"]) != 3:
        raise ValueError("incomplete historical coverage")
    if not receipt["train"] or not receipt["eval"]:
        raise ValueError("missing historical train/eval rows")
    pilot = Path(receipt["pilot_path"])
    check(pilot, PINS["pilot_sha256"])
    for part in receipt["train"] + receipt["eval"]:
        check(Path(part["path"]), part["sha256"])

    out = base / "index"
    tmp = base / "index.building"
    if out.exists():
        raise FileExistsError("index already exists; use a fresh work directory to change custody")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    full, roots = set(), set()
    exact = []
    stats = {}
    def index_split(split):
        windows, chunks = [], []
        seen_rows = seen_tokens = pending = 0

        def flush():
            nonlocal pending
            if windows:
                a = np.unique(np.concatenate(windows))
                p = tmp / f"{split}-{len(chunks):06d}.npy"
                np.save(p, a)
                chunks.append(p)
                windows.clear()
                pending = 0

        def consume(lines):
            nonlocal seen_rows, seen_tokens, pending
            for line in lines:
                if not line.strip():
                    continue
                row = json.loads(line)
                a = row_tokens(row)
                # Retain exact digests and the original content-sampled keys.
                full.add(hashlib.sha256(a.tobytes()).hexdigest())
                exact.append(exact_key(a))
                for key in ("root", "canonical_root", "lineage"):
                    root = row.get(key)
                    if root:
                        roots.add(str(root))
                w = window_keys(a)
                if w.size:
                    windows.append(w)
                    pending += w.size
                seen_rows += 1
                seen_tokens += a.size
                if pending >= 1_000_000 or len(windows) >= 20000:
                    flush()

        for part in receipt[split]:
            with Path(part["path"]).open("rb") as f:
                consume(f)
        if split == "train":
            with zipfile.ZipFile(pilot) as z:
                names = [n for n in z.namelist() if n.endswith("/rows.jsonl")]
                if not names:
                    raise ValueError("pilot has no rows")
                for name in names:
                    with z.open(name) as f:
                        consume(f)
        flush()
        if not chunks:
            raise ValueError(f"empty {split} window index")
        # Roughly 0.5 GB of keys for 850M positions; avoid Python objects per window.
        merged = np.unique(np.concatenate([np.load(p, mmap_mode="r") for p in chunks]))
        np.save(tmp / f"{split}_windows.npy", merged)
        stats[split] = {"records": seen_rows, "positions": int(seen_tokens), "windows": int(merged.size)}
        del merged
        for p in chunks:
            p.unlink()

    for split in ("train", "eval"):
        index_split(split)

    np.save(tmp / "exact.npy", np.unique(np.asarray(exact, dtype=np.uint64)))
    (tmp / "full_sha256.json").write_text(json.dumps(sorted(full)))
    (tmp / "roots.json").write_text(json.dumps(sorted(roots)))
    names = ("train_windows.npy", "eval_windows.npy", "exact.npy", "full_sha256.json", "roots.json")
    result = {
        "schema": "aleph.next1150m.custody-index.v1",
        "verified_custody_sha256": digest(receipt_path),
        "pins_sha256": receipt["pins_sha256"], "next450m_shards_verified": 9,
        "stats": stats, "root_count": len(roots), "full_exact_count": len(full),
        "window_k": 64, "keep_mask": 15,
        "members": {n: digest(tmp / n) for n in names},
    }
    (tmp / "INDEX_RECEIPT.json").write_text(json.dumps(result, indent=2) + "\n")
    os.replace(tmp, out)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(index_custody(a.work.resolve())["stats"], indent=2))


if __name__ == "__main__":
    main()
