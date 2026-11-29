"""Collector for lanes `frontier_reasoning` and `research_taste`.

1. frontier_reasoning:
   - AlephFunk/fable-5.1-research-taste-filtered (data/top50_all_26_train.jsonl)
   - AlephFunk/complete-fable5-research-taste-50pct (MIT, data/train-00000..00002.parquet)
     Excludes generic coding-only category if present; admit.py deduplicates against stage_400m_gold.
2. research_taste:
   - AlephFunk/dg-research-taste-100m-staging (stage_100m/shards/train-*.parquet)
     Admits ONLY rows with rights_status == 'cleared_open_license' and assigned_split == 'train'.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

WORK = Path(r"C:\Users\patri\aleph-next-450m-work")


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


class PartWriter:
    def __init__(self, d: Path, max_bytes: int = 180 * 1024 * 1024):
        self.d = d
        d.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.idx = len(list(d.glob("part-*.jsonl.done")))
        self.fp = None
        self.total_records = 0
        self.total_chars = 0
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
        self.total_records += 1
        self.total_chars += len(rec["text"])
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
        print(f"[part] {self.d.parent.name}/{self.d.name}/{self.path.name} records={self.n} chars={self.chars:,}", flush=True)


def collect_fable(tok: str, api: HfApi) -> dict:
    out_base = WORK / "candidates" / "frontier_reasoning"
    rej = Counter()
    cats = Counter()
    sources_meta = []

    # 1. fable-5.1-research-taste-filtered (top50_all_26_train.jsonl)
    r1 = "AlephFunk/fable-5.1-research-taste-filtered"
    rev1 = api.dataset_info(r1).sha
    p1 = Path(hf_hub_download(r1, "data/top50_all_26_train.jsonl", repo_type="dataset", revision=rev1, token=tok,
                              cache_dir=str(WORK / "hf_cache")))
    fsha1 = sha256_file(p1)
    pw1 = PartWriter(out_base / "fable51_top50")
    n1 = 0
    with p1.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            o = json.loads(line)
            txt = str(o.get("text") or "").strip()
            if len(txt) < 100:
                continue
            rh = str(o.get("row_hash") or hashlib.sha256(txt.encode()).hexdigest())
            pw1.write({
                "doc_id": f"frontier_reasoning:fable51_top50:{rh[:24]}",
                "root": f"fable51:{rh[:24]}",
                "family": f"fable51:{o.get('category', 'research')}",
                "lane": "frontier_reasoning",
                "parent_lane": "frontier_reasoning",
                "objective": "next_token",
                "view": "full_trace",
                "verification": "attributed_unverified",
                "text": txt,
                "source_uri": f"https://huggingface.co/datasets/{r1}",
                "source_revision": rev1,
                "source_path": "data/top50_all_26_train.jsonl",
                "source_sha256": fsha1,
                "rights": "apache-2.0",
                "custody": "train",
            })
            n1 += 1
    pw1.close_part()
    sources_meta.append({"repo": r1, "revision": rev1, "admitted": n1, "chars": pw1.total_chars})

    # 2. complete-fable5-research-taste-50pct (MIT)
    r2 = "AlephFunk/complete-fable5-research-taste-50pct"
    rev2 = api.dataset_info(r2).sha
    pqs = [f"data/train-{i:05d}-of-00003.parquet" for i in range(3)]
    pw2 = PartWriter(out_base / "complete_fable5_rt50pct")
    scanned = admitted = 0
    for fn in pqs:
        p = Path(hf_hub_download(r2, fn, repo_type="dataset", revision=rev2, token=tok,
                                 cache_dir=str(WORK / "hf_cache")))
        fsha = sha256_file(p)
        pf = pq.ParquetFile(p)
        cols = [c for c in ("row_hash", "first_source_dataset", "category", "research_taste_score", "text")
                if c in pf.schema_arrow.names]
        for b in pf.iter_batches(batch_size=512, columns=cols):
            d = b.to_pydict()
            for i in range(len(d["text"])):
                scanned += 1
                cat = str(d["category"][i] or "") if "category" in d else ""
                cats[cat] += 1
                if cat.lower() in ("coding", "code", "software_engineering"):
                    rej["generic_coding_excluded"] += 1
                    continue
                txt = str(d["text"][i] or "").strip()
                if len(txt) < 100:
                    rej["too_short"] += 1
                    continue
                rh = str(d["row_hash"][i] or hashlib.sha256(txt.encode()).hexdigest())
                pw2.write({
                    "doc_id": f"frontier_reasoning:complete_fable5:{rh[:24]}",
                    "root": f"fable5:{rh[:24]}",
                    "family": f"fable5:{cat or 'general'}",
                    "lane": "frontier_reasoning",
                    "parent_lane": "frontier_reasoning",
                    "objective": "next_token",
                    "view": "full_trace",
                    "verification": "attributed_unverified",
                    "text": txt,
                    "source_uri": f"https://huggingface.co/datasets/{r2}",
                    "source_revision": rev2,
                    "source_path": fn,
                    "source_sha256": fsha,
                    "rights": "mit",
                    "custody": "train",
                })
                admitted += 1
        print(f"[fable] {fn} scanned={scanned:,} admitted={admitted:,} chars={pw2.total_chars:,}", flush=True)
    pw2.close_part()
    sources_meta.append({"repo": r2, "revision": rev2, "license": "mit", "scanned": scanned,
                         "admitted": admitted, "chars": pw2.total_chars, "categories": dict(cats),
                         "rejections": dict(rej)})
    tot = pw1.total_chars + pw2.total_chars
    rec = {"lane": "frontier_reasoning", "sources": sources_meta, "total_chars": tot, "est_tokens": round(tot / 3.3)}
    (WORK / "receipts" / "frontier_reasoning.json").write_text(json.dumps(rec, indent=2))
    (out_base / "COMPLETE").write_text("")
    print("[fable] COMPLETE", {"total_chars": tot, "est_tokens": rec["est_tokens"]}, flush=True)
    return rec


def collect_rt(tok: str, api: HfApi) -> dict:
    repo = "AlephFunk/dg-research-taste-100m-staging"
    rev = api.dataset_info(repo).sha
    out_base = WORK / "candidates" / "research_taste"
    pw = PartWriter(out_base / "dg_rt100m_cleared_open")
    rej = Counter()
    by_src = Counter()
    scanned = admitted = 0
    for idx in range(5):
        fn = f"stage_100m/shards/train-{idx:05d}-of-00005.parquet"
        p = Path(hf_hub_download(repo, fn, repo_type="dataset", revision=rev, token=tok,
                                 cache_dir=str(WORK / "hf_cache")))
        fsha = sha256_file(p)
        pf = pq.ParquetFile(p)
        cols = ["episode_id", "family", "parent_lane", "source_name", "canonical_root",
                "assigned_split", "rights_status", "text"]
        for b in pf.iter_batches(batch_size=512, columns=cols):
            d = b.to_pydict()
            for i in range(len(d["text"])):
                scanned += 1
                if d["assigned_split"][i] != "train":
                    rej["non_train_split"] += 1
                    continue
                rstat = str(d["rights_status"][i] or "")
                src = str(d["source_name"][i] or "")
                if rstat != "cleared_open_license":
                    rej[f"rights_pending:{src}"] += 1
                    continue
                txt = str(d["text"][i] or "").strip()
                if len(txt) < 100:
                    rej["too_short"] += 1
                    continue
                eid = str(d["episode_id"][i])
                root = str(d["canonical_root"][i] or eid)
                pl = str(d["parent_lane"][i] or "scientific_papers")
                if pl not in ("scientific_papers", "informal_math"):
                    pl = "scientific_papers"
                rights = "cc-by-4.0" if "elife" in src else "mit"
                pw.write({
                    "doc_id": f"research_taste:{src}:{hashlib.sha256(eid.encode()).hexdigest()[:24]}",
                    "root": f"rt:{root}",
                    "family": f"rt:{d['family'][i]}",
                    "lane": "research_taste",
                    "parent_lane": pl,
                    "objective": "next_token",
                    "view": "paper",
                    "verification": "none",
                    "text": txt,
                    "source_uri": f"https://huggingface.co/datasets/{repo}",
                    "source_revision": rev,
                    "source_path": fn,
                    "source_sha256": fsha,
                    "rights": rights,
                    "custody": "train",
                })
                admitted += 1
                by_src[src] += 1
        print(f"[rt] {fn} scanned={scanned:,} admitted={admitted:,} chars={pw.total_chars:,}", flush=True)
    pw.close_part()
    rec = {"lane": "research_taste", "repo": repo, "revision": rev, "scanned": scanned,
           "admitted": admitted, "by_source": dict(by_src), "rejections": dict(rej),
           "total_chars": pw.total_chars, "est_tokens": round(pw.total_chars / 3.3)}
    (WORK / "receipts" / "research_taste.json").write_text(json.dumps(rec, indent=2))
    (out_base / "COMPLETE").write_text("")
    print("[rt] COMPLETE", {"admitted": admitted, "total_chars": pw.total_chars, "est_tokens": rec["est_tokens"]}, flush=True)
    return rec


def main() -> int:
    tok = token()
    api = HfApi(token=tok)
    collect_rt(tok, api)
    collect_fable(tok, api)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
