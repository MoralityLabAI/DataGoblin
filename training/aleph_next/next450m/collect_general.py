"""General anchor collector: fresh rights-cleared educational / scientific / informal-math text.

Emits CONVENTIONS.md candidate records under candidates/general_anchor/<source_slug>/part-NNNN.jsonl.
Sources are files NOT consumed by stage_100m (which used libretexts-0000, finemath-4plus 00000,
peS2o v2 train-00000 prefix, and zero fineweb-edu rows). Overlap is re-checked by the token dedup index.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
import urllib.parse
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

WORK = Path(r"C:\Users\patri\aleph-next-450m-work")
sys.path.insert(0, r"C:\Users\patri\.gemini\antigravity\scratch\DataGoblin\train\aleph_continuation10b")
from intake_stage100m import screen_text  # noqa: E402  (frozen stage-1 screening rules)

SOURCES = {
    "fineweb_edu": {
        "repo": "HuggingFaceFW/fineweb-edu",
        "files": [f"sample/10BT/{i:03d}_00000.parquet" for i in range(1, 6)],
        "license": "odc-by",
        "parent_lane": "educational_reference",
        "char_budget": 520_000_000,
    },
    "pes2o_v2": {
        "repo": "allenai/peS2o",
        "files": [f"data/v2/train-{i:05d}-of-00020.json.gz" for i in range(1, 4)],
        "license": "odc-by",
        "parent_lane": "scientific_papers",
        "char_budget": 140_000_000,
    },
    "finemath_4plus": {
        "repo": "HuggingFaceTB/finemath",
        "files": [f"finemath-4plus/train-{i:05d}-of-00064.parquet" for i in range(2, 6)],
        "license": "odc-by",
        "parent_lane": "informal_math",
        "char_budget": 60_000_000,
    },
}


def token() -> str:
    raw = open(r"C:\Users\patri\OneDrive\Desktop\hug.txt", encoding="utf-8").read()
    m = re.search(r"hf_[A-Za-z0-9]{20,}", raw)
    return m.group(0) if m else raw.strip()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def domain(url: str) -> str:
    try:
        host = urllib.parse.urlparse(url).netloc.lower().split(":")[0]
    except Exception:
        host = ""
    return host[4:] if host.startswith("www.") else (host or "unknown")


class PartWriter:
    def __init__(self, d: Path, max_bytes: int = 180 * 1024 * 1024):
        self.d = d
        d.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.idx = len(list(d.glob("part-*.jsonl.done")))
        self.fp = None
        self._open()

    def _open(self):
        self.path = self.d / f"part-{self.idx:04d}.jsonl"
        self.fp = self.path.open("wb")
        self.h = hashlib.sha256()
        self.n = 0
        self.chars = 0
        self.bytes = 0

    def write(self, rec: dict):
        line = (json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        self.fp.write(line)
        self.h.update(line)
        self.n += 1
        self.chars += len(rec["text"])
        self.bytes += len(line)
        if self.bytes >= self.max_bytes:
            self.close_part()
            self.idx += 1
            self._open()

    def close_part(self):
        self.fp.close()
        if self.n == 0:
            self.path.unlink(missing_ok=True)
            return
        Path(str(self.path) + ".done").write_text(
            json.dumps({"records": self.n, "sha256": self.h.hexdigest(), "chars": self.chars})
        )
        print(f"[part] {self.path.name} records={self.n} chars={self.chars:,}", flush=True)


def iter_rows(slug: str, path: Path):
    if path.suffix == ".parquet":
        pf = pq.ParquetFile(path)
        cols = [c for c in ("id", "text", "url", "score", "dump") if c in pf.schema_arrow.names]
        for b in pf.iter_batches(batch_size=2048, columns=cols):
            d = b.to_pydict()
            for i in range(len(d["text"])):
                yield {k: d[k][i] for k in cols}
    else:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    tok = token()
    api = HfApi(token=tok)
    receipt = {}
    for slug, spec in SOURCES.items():
        if args.only and slug not in args.only:
            continue
        rev = api.dataset_info(spec["repo"]).sha
        out = PartWriter(WORK / "candidates" / "general_anchor" / slug)
        total_chars = 0
        rej: dict[str, int] = {}
        files_meta = []
        done = False
        for fname in spec["files"]:
            if done:
                break
            local = Path(
                hf_hub_download(spec["repo"], fname, repo_type="dataset", revision=rev, token=tok,
                                cache_dir=str(WORK / "hf_cache"))
            )
            fsha = sha256_file(local)
            scanned = admitted = 0
            for row in iter_rows(slug, local):
                scanned += 1
                text = str(row.get("text") or "").strip()
                reason = screen_text(text)
                if reason:
                    rej[reason] = rej.get(reason, 0) + 1
                    continue
                rid = str(row.get("id") or hashlib.sha256(text.encode()).hexdigest()[:24])
                url = str(row.get("url") or "")
                fam = f"{slug}:{domain(url)}" if url else f"{slug}:{row.get('source', 'na')}"
                out.write({
                    "doc_id": f"general_anchor:{slug}:{hashlib.sha256(rid.encode()).hexdigest()[:24]}",
                    "root": f"{slug}:{rid}",
                    "family": fam,
                    "lane": "general_anchor",
                    "parent_lane": spec["parent_lane"],
                    "objective": "next_token",
                    "view": "document",
                    "verification": "none",
                    "text": text,
                    "source_uri": f"https://huggingface.co/datasets/{spec['repo']}",
                    "source_revision": rev,
                    "source_path": fname,
                    "source_sha256": fsha,
                    "rights": spec["license"],
                    "custody": "train",
                })
                admitted += 1
                total_chars += len(text)
                if total_chars >= spec["char_budget"]:
                    done = True
                    break
            files_meta.append({"file": fname, "sha256": fsha, "rows_scanned": scanned, "admitted": admitted})
            print(f"[{slug}] {fname} scanned={scanned:,} admitted={admitted:,} chars={total_chars:,}", flush=True)
        out.close_part()
        receipt[slug] = {"repo": spec["repo"], "revision": rev, "license": spec["license"],
                         "parent_lane": spec["parent_lane"], "files": files_meta, "rejections": rej,
                         "chars": total_chars}
    for slug, rec in receipt.items():
        rp = WORK / "receipts" / f"general_anchor.{slug}.json"
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(rec, indent=2))
        (WORK / "candidates" / "general_anchor" / slug / "COMPLETE").write_text("")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
