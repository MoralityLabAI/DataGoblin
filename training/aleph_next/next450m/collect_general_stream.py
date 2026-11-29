"""Fast streaming collector for general_anchor (fineweb_edu, pes2o_v2) + open_reasoning fallback."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.parse
from pathlib import Path

from datasets import load_dataset

WORK = Path(r"C:\Users\patri\aleph-next-450m-work")
sys.path.insert(0, r"C:\Users\patri\.gemini\antigravity\scratch\DataGoblin\train\aleph_continuation10b")
from intake_stage100m import screen_text  # noqa: E402


def token() -> str:
    raw = open(r"C:\Users\patri\OneDrive\Desktop\hug.txt", encoding="utf-8").read()
    m = re.search(r"hf_[A-Za-z0-9]{20,}", raw)
    return m.group(0) if m else raw.strip()


def domain(url: str) -> str:
    try:
        host = urllib.parse.urlparse(url).netloc.lower().split(":")[0]
    except Exception:
        host = ""
    return host[4:] if host.startswith("www.") else (host or "unknown")


class PartWriter:
    def __init__(self, d: Path, max_bytes: int = 120 * 1024 * 1024):
        self.d = d
        d.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.idx = len(list(d.glob("part-*.jsonl.done")))
        self.fp = None
        self.total_chars = 0
        self.total_records = 0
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
        self.total_chars += len(rec["text"])
        self.total_records += 1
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
        print(f"[part] {self.d.name}/{self.path.name} records={self.n} chars={self.chars:,}", flush=True)


def run_source(slug: str, repo: str, name: str | None, skip_rows: int, char_budget: int,
               lane: str, parent_lane: str, rights: str, tok: str) -> None:
    ds = load_dataset(repo, name=name, split="train", streaming=True, token=tok)
    pw = PartWriter(WORK / "candidates" / lane / slug)
    scanned = admitted = 0
    for i, row in enumerate(ds):
        if i < skip_rows:
            continue
        scanned += 1
        txt = str(row.get("text") or "").strip()
        if screen_text(txt):
            continue
        rid = str(row.get("id") or hashlib.sha256(txt.encode()).hexdigest()[:24])
        url = str(row.get("url") or "")
        fam = f"{slug}:{domain(url)}" if url else f"{slug}:{row.get('source', 'na')}"
        pw.write({
            "doc_id": f"{lane}:{slug}:{hashlib.sha256(rid.encode()).hexdigest()[:24]}",
            "root": f"{slug}:{rid}",
            "family": fam,
            "lane": lane,
            "parent_lane": parent_lane,
            "objective": "next_token",
            "view": "document",
            "verification": "none",
            "text": txt,
            "source_uri": f"https://huggingface.co/datasets/{repo}",
            "source_revision": "stream_main",
            "source_path": name or "train",
            "source_sha256": "streaming",
            "rights": rights,
            "custody": "train",
        })
        admitted += 1
        if admitted % 10000 == 0:
            print(f"[{slug}] scanned={scanned:,} admitted={admitted:,} chars={pw.total_chars:,}", flush=True)
        if pw.total_chars >= char_budget:
            break
    pw.close_part()
    (WORK / "candidates" / lane / slug / "COMPLETE").write_text("")
    rec = {"repo": repo, "name": name, "skip_rows": skip_rows, "scanned": scanned,
           "admitted": admitted, "chars": pw.total_chars, "rights": rights, "parent_lane": parent_lane}
    (WORK / "receipts" / f"{lane}.{slug}.json").write_text(json.dumps(rec, indent=2))
    print(f"[{slug}] COMPLETE {rec}", flush=True)


def run_pes2o_http(char_budget: int, tok: str) -> None:
    import zlib
    import httpx
    from huggingface_hub import HfApi

    repo = "allenai/peS2o"
    rev = HfApi(token=tok).dataset_info(repo).sha
    fname = "data/v2/train-00001-of-00020.json.gz"
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{fname}"
    pw = PartWriter(WORK / "candidates" / "general_anchor" / "pes2o_v2")
    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
    buf = b""
    scanned = admitted = 0
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        with client.stream("GET", url, headers={"Authorization": f"Bearer {tok}"}) as resp:
            resp.raise_for_status()
            for chunk in resp.iter_bytes(chunk_size=1 << 18):
                buf += dec.decompress(chunk)
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    scanned += 1
                    row = json.loads(line)
                    txt = str(row.get("text") or "").strip()
                    if screen_text(txt):
                        continue
                    rid = str(row.get("id") or hashlib.sha256(txt.encode()).hexdigest()[:24])
                    pw.write({
                        "doc_id": f"general_anchor:pes2o_v2:{hashlib.sha256(rid.encode()).hexdigest()[:24]}",
                        "root": f"pes2o_v2:{rid}",
                        "family": f"pes2o_v2:{row.get('source', 'na')}",
                        "lane": "general_anchor",
                        "parent_lane": "scientific_papers",
                        "objective": "next_token",
                        "view": "document",
                        "verification": "none",
                        "text": txt,
                        "source_uri": f"https://huggingface.co/datasets/{repo}",
                        "source_revision": rev,
                        "source_path": fname,
                        "source_sha256": "http_stream_train_00001",
                        "rights": "odc-by",
                        "custody": "train",
                    })
                    admitted += 1
                    if admitted % 5000 == 0:
                        print(f"[pes2o_v2] scanned={scanned:,} admitted={admitted:,} chars={pw.total_chars:,}", flush=True)
                    if pw.total_chars >= char_budget:
                        break
                if pw.total_chars >= char_budget:
                    break
    pw.close_part()
    (WORK / "candidates" / "general_anchor" / "pes2o_v2" / "COMPLETE").write_text("")
    rec = {"repo": repo, "revision": rev, "file": fname, "scanned": scanned,
           "admitted": admitted, "chars": pw.total_chars, "rights": "odc-by", "parent_lane": "scientific_papers"}
    (WORK / "receipts" / "general_anchor.pes2o_v2.json").write_text(json.dumps(rec, indent=2))
    print("[pes2o_v2] COMPLETE", rec, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=("fineweb_edu", "pes2o_v2"), required=True)
    args = ap.parse_args()
    tok = token()
    if args.source == "fineweb_edu":
        run_source("fineweb_edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", 0, 520_000_000,
                   "general_anchor", "educational_reference", "odc-by", tok)
    else:
        run_pes2o_http(140_000_000, tok)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
