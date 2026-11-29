"""Build the consumed/in-flight custody index for Aleph next-450M dedup.

References (all read-only):
  pilot 10M  : Aleph-10M-replacement-v2.zip (sha256 a0579b31...), train rows
  stage_100m : AlephFunk/aleph-10b-stage-100m-v1  stage_100m/ (train) + dev_panel/ (eval)
  stage_400m : AlephFunk/aleph-10b-stage-400m-gold-v1 stage_400m_gold/ (train, in flight) + dev_panel_gold/ (eval)
Outputs under WORK/prior/index/: train_windows.npy, eval_windows.npy (sorted unique uint64),
exact.npy (sorted uint64), roots.txt, INDEX_RECEIPT.json.
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import orjson

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dedup import exact_key, window_keys  # noqa: E402

WORK = Path(r"C:\Users\patri\aleph-next-450m-work")
PILOT = Path(r"C:\Users\patri\aleph-v2-bundle\Aleph-10M-replacement-v2.zip")


def _process_lines(lines: list[bytes]):
    ex, wins, roots, toks = [], [], [], 0
    for line in lines:
        if not line.strip():
            continue
        o = orjson.loads(line)
        ids = o["token_ids"]
        if isinstance(ids, str):
            ids = orjson.loads(ids)
        a = np.asarray(ids, dtype=np.uint32)
        toks += a.size
        ex.append(exact_key(a))
        wins.append(window_keys(a))
        roots.append(str(o.get("root", "")))
    w = np.unique(np.concatenate(wins)) if wins else np.empty(0, np.uint64)
    return np.asarray(ex, dtype=np.uint64), w, roots, toks, len(lines)


def _process_file(path: str):
    with open(path, "rb") as f:
        return _process_lines(f.readlines())


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    t0 = time.time()
    out = WORK / "prior" / "index"
    out.mkdir(parents=True, exist_ok=True)
    groups = {"train": [], "eval": []}
    sources = []
    s100 = WORK / "prior" / "aleph-10b-stage-100m-v1"
    s400 = WORK / "prior" / "aleph-10b-stage-400m-gold-v1"
    for base, sub, kind in ((s100, "stage_100m", "train"), (s100, "dev_panel", "eval"),
                            (s400, "stage_400m_gold", "train"), (s400, "dev_panel_gold", "eval")):
        files = sorted((base / sub).rglob("shard_*.jsonl"))
        if not files:
            raise FileNotFoundError(f"no shards under {base / sub}")
        groups[kind] += [str(f) for f in files]
        sources.append({"release": f"{base.name}/{sub}", "kind": kind, "shards": len(files)})
    # pilot: extract train rows to temp files for parallel processing
    pilot_dir = WORK / "prior" / "pilot_rows"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(PILOT) as z:
        for name in z.namelist():
            if name.endswith("/rows.jsonl"):
                dst = pilot_dir / (name.replace("/", "__"))
                if not dst.exists():
                    dst.write_bytes(z.read(name))
                groups["train"].append(str(dst))
    sources.append({"release": "Aleph-10M-replacement-v2", "kind": "train", "sha256": _sha(PILOT)})

    roots: set[str] = set()
    exact_all, stats = [], {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for kind, files in groups.items():
            wins, toks, recs = [], 0, 0
            for e, w, r, t, n in ex.map(_process_file, files):
                exact_all.append(e)
                wins.append(w)
                roots.update(r)
                toks += t
                recs += n
            arr = np.unique(np.concatenate(wins))
            np.save(out / f"{kind}_windows.npy", arr)
            stats[kind] = {"files": len(files), "records": recs, "tokens": toks, "windows": int(arr.size)}
            print(kind, stats[kind], flush=True)
    exact = np.unique(np.concatenate(exact_all))
    np.save(out / "exact.npy", exact)
    (out / "roots.txt").write_text("\n".join(sorted(roots)), encoding="utf-8")
    receipt = {"schema": "aleph.next450m.custody-index.v1", "sources": sources, "stats": stats,
               "exact_keys": int(exact.size), "roots": len(roots),
               "fetch": json.loads((WORK / "prior" / "FETCH.json").read_text()),
               "window_k": 64, "keep_mask": 15, "seconds": round(time.time() - t0, 1)}
    (out / "INDEX_RECEIPT.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
