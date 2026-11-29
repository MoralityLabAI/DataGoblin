"""Fallback open-reasoning collector (debited to parent_lane='open_reasoning') per PR #155.

Sources (CC-BY-4.0):
- nvidia/OpenMathReasoning (data/cot-00000..00001-of-00144.parquet)
- nvidia/OpenScienceReasoning-2 (train/OpenScienceReasoning-2.parquet)
Excludes benchmark-derived problems (AIME, MATH-500, GPQA, HumanEval, MBPP, GoblinBench) and code-only rows.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

WORK = Path(r"C:\Users\patri\aleph-next-450m-work")
sys.path.insert(0, r"C:\Users\patri\.gemini\antigravity\scratch\DataGoblin\train\aleph_continuation10b")
from intake_stage100m import RE_CONTAM, RE_SECRET  # noqa: E402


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


def row_text(cols: list[str], d: dict, i: int) -> str:
    if "text" in d and d["text"][i]:
        return str(d["text"][i]).strip()
    parts = []
    for k in ("problem", "question", "input", "prompt"):
        if k in d and d[k][i]:
            parts.append(f"### PROBLEM\n{d[k][i]}")
            break
    for k in ("generated_solution", "solution", "output", "response", "answer"):
        if k in d and d[k][i]:
            parts.append(f"### SOLUTION\n{d[k][i]}")
            break
    if not parts and "messages" in d and d["messages"][i]:
        for m in d["messages"][i]:
            parts.append(f"### {str(m.get('role', '')).upper()}\n{m.get('content', '')}")
    return "\n\n".join(parts).strip()


def process_repo(repo: str, files: list[str], slug: str, char_budget: int, tok: str, api: HfApi) -> dict:
    rev = api.dataset_info(repo).sha
    pw = PartWriter(WORK / "candidates" / "frontier_reasoning" / slug)
    rej = Counter()
    scanned = admitted = 0
    for fn in files:
        if pw.total_chars >= char_budget:
            break
        p = Path(hf_hub_download(repo, fn, repo_type="dataset", revision=rev, token=tok,
                                 cache_dir=str(WORK / "hf_cache")))
        fsha = sha256_file(p)
        pf = pq.ParquetFile(p)
        cols = pf.schema_arrow.names
        want = [c for c in cols if c in ("problem", "question", "input", "prompt", "generated_solution",
                                         "solution", "output", "response", "answer", "text", "messages",
                                         "problem_source", "source", "domain", "topic", "expected_answer")]
        for b in pf.iter_batches(batch_size=512, columns=want):
            d = b.to_pydict()
            n = len(d[want[0]])
            for i in range(n):
                scanned += 1
                psrc = str(d.get("problem_source", d.get("source", [""] * n))[i] or "")
                if RE_CONTAM.search(psrc):
                    rej["benchmark_source"] += 1
                    continue
                txt = row_text(want, d, i)
                if len(txt) < 120 or len(txt) > 250_000:
                    rej["length"] += 1
                    continue
                if "\x00" in txt or RE_SECRET.search(txt) or RE_CONTAM.search(txt):
                    rej["screen"] += 1
                    continue
                h = hashlib.sha256(txt.encode()).hexdigest()
                prob = str((d.get("problem") or d.get("question") or d.get("input") or [txt[:200]] * n)[i] or txt[:200])
                rh = hashlib.sha256(prob.encode()).hexdigest()[:24]
                pw.write({
                    "doc_id": f"frontier_reasoning:{slug}:{h[:24]}",
                    "root": f"{slug}:{rh}",
                    "family": f"{slug}:{psrc or 'default'}",
                    "lane": "frontier_reasoning",
                    "parent_lane": "open_reasoning",
                    "objective": "next_token",
                    "view": "full_trace",
                    "verification": "attributed_unverified",
                    "text": txt,
                    "source_uri": f"https://huggingface.co/datasets/{repo}",
                    "source_revision": rev,
                    "source_path": fn,
                    "source_sha256": fsha,
                    "rights": "cc-by-4.0",
                    "custody": "train",
                })
                admitted += 1
                if pw.total_chars >= char_budget:
                    break
        print(f"[{slug}] {fn} scanned={scanned:,} admitted={admitted:,} chars={pw.total_chars:,}", flush=True)
    pw.close_part()
    return {"repo": repo, "revision": rev, "scanned": scanned, "admitted": admitted,
            "chars": pw.total_chars, "rejections": dict(rej)}


def main() -> int:
    tok = token()
    api = HfApi(token=tok)
    r1 = process_repo("nvidia/OpenMathReasoning",
                      ["data/cot-00000-of-00144.parquet", "data/cot-00001-of-00144.parquet"],
                      "open_math_reasoning_fallback", 150_000_000, tok, api)
    r2 = process_repo("nvidia/OpenScienceReasoning-2",
                      ["train/OpenScienceReasoning-2.parquet"],
                      "open_science_reasoning_fallback", 150_000_000, tok, api)
    (WORK / "receipts" / "open_reasoning_fallback.json").write_text(json.dumps([r1, r2], indent=2))
    print("[open_reasoning] COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
