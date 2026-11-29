"""Collector for lane `owned_formal_lean` (parent `formal_lean`).

Sources:
1. AlephFunk/dg-lean01-verified-corpus (train.jsonl.gz ONLY; dev/test excluded).
   Bundles >4 tactic rows sharing a theorem `lineage` into <=4 multi-step trace docs
   so all proof-state/tactic/cost/outcome info is preserved within the 4-view root cap.
2. Local owned Lean repositories at pinned HEAD commits:
   MathCan, EvalMath, LoopedTransformers, BPD, Compactification-Theory,
   OntologicalProofs, leanp2p, DataGoblin-dg-lean-01.
   Excludes .lake/, build/, eval/dev/test/sealed paths, and giant certificate files (>500 KB).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

WORK = Path(r"C:\Users\patri\aleph-next-450m-work")
OUT_DIR = WORK / "candidates" / "owned_formal_lean"
RE_EXCL_PATH = re.compile(r"(?i)(?:^|[\\/])(?:\.lake|lake-packages|build|\.git|node_modules|__pycache__|eval|dev|test|heldout|sealed|reserve|benchmark|v3_archive)(?:[\\/]|$)|(?:_eval|_dev|_test|heldout|sealed)", re.I)
MAX_LEAN_BYTES = 500_000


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
        print(f"[part] {self.d.name}/{self.path.name} records={self.n} chars={self.chars:,}", flush=True)


def format_tactic_row(o: dict) -> str:
    parts = [
        f"Source: {o.get('source', '')} | Family: {o.get('family', '')} | Objective: {o.get('objective', '')} | Depth: {o.get('depth', '')}",
        f"Statement:\n{o.get('statement', '')}",
        f"Goal:\n{o.get('goal', '')}",
        f"Candidates: {json.dumps(o.get('candidates', []), ensure_ascii=False)}",
        f"Targets: {json.dumps(o.get('targets', []), ensure_ascii=False)}",
        f"Remaining costs: {json.dumps(o.get('remaining_costs', []), ensure_ascii=False)}",
        f"Evidence: {o.get('evidence', '')}",
    ]
    return "\n".join(parts)


def collect_hf_verified(tok: str, api: HfApi) -> dict:
    repo = "AlephFunk/dg-lean01-verified-corpus"
    rev = api.dataset_info(repo).sha
    p = Path(hf_hub_download(repo, "train.jsonl.gz", repo_type="dataset", revision=rev, token=tok,
                             cache_dir=str(WORK / "hf_cache")))
    fsha = sha256_file(p)
    pw = PartWriter(OUT_DIR / "dg_lean01_verified")
    by_lineage: dict[str, list[dict]] = defaultdict(list)
    scanned = 0
    rej = Counter()
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            scanned += 1
            o = json.loads(line)
            if o.get("split") != "train":
                rej["non_train_split"] += 1
                continue
            lin = str(o.get("lineage") or o.get("example_id") or "")
            by_lineage[lin].append(o)

    admitted = 0
    for lin, rows in by_lineage.items():
        src = str(rows[0].get("source") or "dg_lean01")
        fam = f"lean:{src}:{rows[0].get('family', 'default')}"
        rights = "apache-2.0" if "mathlib" in src else "owned:MoralityLabAI"
        verif = "lean_kernel_checked"
        # Bundle into at most 4 chunks per root so root_view_cap=4 is respected
        chunk_size = max(1, (len(rows) + 3) // 4)
        for ci in range(0, len(rows), chunk_size):
            chunk = rows[ci:ci + chunk_size]
            if len(chunk) == 1:
                text = format_tactic_row(chunk[0])
            else:
                header = f"Theorem lineage: {lin} | Source: {src} | Family: {chunk[0].get('family', '')}\nStatement:\n{chunk[0].get('statement', '')}"
                steps = []
                for idx, r in enumerate(chunk, 1):
                    steps.append(
                        f"--- Step {idx} (depth={r.get('depth')}, obj={r.get('objective')}) ---\n"
                        f"Goal: {r.get('goal', '')}\n"
                        f"Candidates: {json.dumps(r.get('candidates', []), ensure_ascii=False)}\n"
                        f"Targets: {json.dumps(r.get('targets', []), ensure_ascii=False)}\n"
                        f"Remaining costs: {json.dumps(r.get('remaining_costs', []), ensure_ascii=False)}\n"
                        f"Evidence: {r.get('evidence', '')}"
                    )
                text = header + "\n" + "\n".join(steps)
            did = hashlib.sha256(f"{lin}:{ci}".encode()).hexdigest()[:24]
            pw.write({
                "doc_id": f"owned_formal_lean:dg_lean01_verified:{did}",
                "root": f"lean_lin:{lin}",
                "family": fam,
                "lane": "owned_formal_lean",
                "parent_lane": "formal_lean",
                "objective": "next_token",
                "view": "tactic_state",
                "verification": verif,
                "text": text,
                "source_uri": f"https://huggingface.co/datasets/{repo}",
                "source_revision": rev,
                "source_path": "train.jsonl.gz",
                "source_sha256": fsha,
                "rights": rights,
                "custody": "train",
            })
            admitted += 1
    pw.close_part()
    print(f"[lean-hf] scanned={scanned:,} lineages={len(by_lineage):,} admitted_docs={admitted:,} chars={pw.total_chars:,}", flush=True)
    return {"repo": repo, "revision": rev, "file": "train.jsonl.gz", "sha256": fsha,
            "rows_scanned": scanned, "lineages": len(by_lineage), "admitted_docs": admitted,
            "chars": pw.total_chars, "rejections": dict(rej), "custody": "train"}


LOCAL_REPOS = [
    ("MathCan", Path(r"C:\Users\patri\OneDrive\Documents\GitHub\MathCan"), "owned:patrickdugan"),
    ("EvalMath", Path(r"C:\Users\patri\Documents\GitHub\MoralityLabAI\EvalMath"), "owned:MoralityLabAI"),
    ("LoopedTransformers", Path(r"C:\Users\patri\OneDrive\Documents\GitHub\LoopedTransformers"), "owned:MoralityLabAI"),
    ("BPD", Path(r"C:\Users\patri\Documents\GitHub\MoralityLabAI\BPD"), "owned:MoralityLabAI"),
    ("Compactification-Theory", Path(r"C:\Users\patri\Documents\GitHub\MoralityLabAI\Compactification-Theory"), "owned:MoralityLabAI"),
    ("DataGoblin_dg_lean_01", Path(r"C:\Users\patri\.gemini\antigravity\scratch\DataGoblin-dg-lean-01"), "owned:MoralityLabAI"),
]


def git_rev(repo: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def collect_local_repos() -> list[dict]:
    pw = PartWriter(OUT_DIR / "local_owned_lean")
    summaries = []
    for name, root, rights in LOCAL_REPOS:
        if not root.exists():
            summaries.append({"repo": name, "status": "missing_local"})
            continue
        rev = git_rev(root)
        rej = Counter()
        giant_certs = []
        admitted = 0
        chars = 0
        for p in sorted(root.rglob("*.lean")):
            rel = p.relative_to(root).as_posix()
            if RE_EXCL_PATH.search(rel):
                rej["excluded_path_or_eval"] += 1
                continue
            sz = p.stat().st_size
            if sz > MAX_LEAN_BYTES:
                giant_certs.append({"path": rel, "bytes": sz})
                rej["giant_certificate_excluded"] += 1
                continue
            if sz < 80:
                rej["too_short"] += 1
                continue
            txt = p.read_text(encoding="utf-8", errors="replace").strip()
            if not txt:
                continue
            fsha = sha256_file(p)
            doc_txt = f"-- Repository: {name} | Path: {rel}\n{txt}"
            pw.write({
                "doc_id": f"owned_formal_lean:{name}:{fsha[:24]}",
                "root": f"lean_file:{name}:{rel}",
                "family": f"lean_repo:{name}",
                "lane": "owned_formal_lean",
                "parent_lane": "formal_lean",
                "objective": "next_token",
                "view": "theorem_proof",
                "verification": "none",
                "text": doc_txt,
                "source_uri": f"local:{name}",
                "source_revision": rev,
                "source_path": rel,
                "source_sha256": fsha,
                "rights": rights,
                "custody": "train",
            })
            admitted += 1
            chars += len(doc_txt)
        summaries.append({"repo": name, "revision": rev, "admitted": admitted, "chars": chars,
                          "giant_certs": giant_certs, "rejections": dict(rej)})
        print(f"[lean-local] {name} admitted={admitted} chars={chars:,} giant={len(giant_certs)}", flush=True)
    pw.close_part()
    return summaries


def main() -> int:
    tok = token()
    api = HfApi(token=tok)
    hf_rec = collect_hf_verified(tok, api)
    local_rec = collect_local_repos()
    receipt = {
        "lane": "owned_formal_lean",
        "parent_lane": "formal_lean",
        "hf_verified": hf_rec,
        "local_repos": local_rec,
        "total_chars": hf_rec["chars"] + sum(r.get("chars", 0) for r in local_rec),
        "est_tokens": round((hf_rec["chars"] + sum(r.get("chars", 0) for r in local_rec)) / 3.3),
    }
    rp = WORK / "receipts" / "owned_formal_lean.json"
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(receipt, indent=2))
    (OUT_DIR / "COMPLETE").write_text("")
    print("[lean] COMPLETE", json.dumps({k: receipt[k] for k in ("total_chars", "est_tokens")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
