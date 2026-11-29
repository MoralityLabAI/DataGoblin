"""Incremental admission daemon: tokenize candidate parts with the frozen Aleph tokenizer and
deduplicate against the consumed/in-flight custody index and against already admitted new docs.

Reads  WORK/candidates/<lane>/<slug>/part-NNNN.jsonl(.done)
Writes WORK/admit/pools/<lane>/<slug>__part-NNNN.jsonl(.done), WORK/admit/state.json, stats.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import orjson

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PIN = Path(r"C:\Users\patri\.gemini\antigravity\scratch\DataGoblin")
sys.path.insert(0, str(PIN / "training" / "aleph_next" / "candidate01"))
sys.path.insert(0, str(PIN / "train" / "aleph_continuation10b"))
from dedup import count_in_sorted, exact_key, window_keys  # noqa: E402
from production import TOKENIZER_SHA256, digest  # noqa: E402


def load_frozen_tokenizer(path: Path):
    import tokenizers

    if digest(path) != TOKENIZER_SHA256:
        raise ValueError("tokenizer artifact digest differs from freeze")
    tok = tokenizers.Tokenizer.from_file(str(path))
    tok.encode_special_tokens = True
    if tok.get_vocab_size() != 49152 or tok.encode("∀ x, x = x", add_special_tokens=False).ids != [
        22052, 218, 1792, 28, 1792, 446, 1792
    ]:
        raise ValueError("unexpected tokenizer geometry or Unicode fixture")
    if 0 in tok.encode("<|endoftext|>", add_special_tokens=False).ids:
        raise ValueError("literal document text became a control token")
    return tok

WORK = Path(r"C:\Users\patri\aleph-next-450m-work")
TOKENIZER = WORK / "tokenizer.json"
LANE_ORDER = ["owned_formal_lean", "owned_games", "native_research", "research_taste",
              "frontier_reasoning", "titrated_synthetic", "general_anchor"]
VALID_PARENTS = {"formal_lean", "games_procedural", "frontier_reasoning", "open_reasoning", "scientific_papers",
                 "informal_math", "research_mechinterp", "educational_reference"}
RE_SECRET = re.compile(
    r"(?:-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    r"|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|sk-(?:proj-|ant-)?[A-Za-z0-9_-]{24,}|AIza[0-9A-Za-z_-]{35}"
    r"|xox[baprs]-[0-9A-Za-z-]{10,})"
)
RE_LOCAL = re.compile(r"(?i)[A-Z]:[\\/]+Users[\\/]+patri\b")
PRIOR_PASSAGE_MAX = 0.20
NEW_PASSAGE_MAX = 0.50
MAX_VIEWS_PER_ROOT = 4


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def root_int(root: str) -> int:
    return int.from_bytes(hashlib.sha256(root.encode()).digest()[:8], "little") >> 1


class Admitter:
    def __init__(self) -> None:
        self.tok = load_frozen_tokenizer(TOKENIZER)
        idx = WORK / "prior" / "index"
        self.train_w = np.load(idx / "train_windows.npy")
        self.eval_w = np.load(idx / "eval_windows.npy")
        self.prior_exact = np.load(idx / "exact.npy")
        self.prior_roots = set((idx / "roots.txt").read_text(encoding="utf-8").splitlines())
        self.dir = WORK / "admit"
        (self.dir / "pools").mkdir(parents=True, exist_ok=True)
        sp = self.dir / "state.json"
        self.state = json.loads(sp.read_text()) if sp.exists() else {"processed": {}}
        st = self.dir / "stats.json"
        raw = json.loads(st.read_text()) if st.exists() else {}
        self.stats: dict[str, dict] = defaultdict(lambda: {"scanned": 0, "admitted": 0, "positions": 0,
                                                            "rejections": Counter()})
        for k, v in raw.items():
            self.stats[k] = {"scanned": v["scanned"], "admitted": v["admitted"], "positions": v["positions"],
                             "rejections": Counter(v["rejections"])}
        self.new_exact: set[int] = set()
        self.new_windows: dict[int, int] = {}
        self.root_views: Counter[str] = Counter()
        for pool in sorted((self.dir / "pools").rglob("*.jsonl.done")):
            with open(str(pool)[:-5], "rb") as f:
                for line in f:
                    o = orjson.loads(line)
                    a = np.asarray(o["token_ids"], dtype=np.uint32)
                    self.new_exact.add(int(o["exact_key"]))
                    r = root_int(o["root"])
                    for w in window_keys(a).tolist():
                        self.new_windows.setdefault(w, r)
                    self.root_views[o["root"]] += 1
        print(f"[admit] init prior_train_w={self.train_w.size:,} eval_w={self.eval_w.size:,} "
              f"prior_exact={self.prior_exact.size:,} roots={len(self.prior_roots):,} "
              f"new_docs={sum(self.root_views.values()):,}", flush=True)

    def save(self) -> None:
        (self.dir / "state.json").write_text(json.dumps(self.state, indent=1))
        out = {k: {**v, "rejections": dict(v["rejections"])} for k, v in sorted(self.stats.items())}
        (self.dir / "stats.json").write_text(json.dumps(out, indent=1))

    def pending(self) -> list[Path]:
        parts = []
        for lane in LANE_ORDER:
            for d in sorted((WORK / "candidates" / lane).glob("*/part-*.jsonl.done")):
                key = d.relative_to(WORK / "candidates").as_posix()
                if key not in self.state["processed"]:
                    parts.append(d)
        return parts

    def process(self, done: Path) -> None:
        part = Path(str(done)[:-5])
        meta = json.loads(done.read_text())
        lane = part.parent.parent.name
        slug = part.parent.name
        skey = f"{lane}/{slug}"
        st = self.stats[skey]
        fsha = sha_file(part)
        if fsha != meta.get("sha256"):
            raise ValueError(f"part sha mismatch {part}: {fsha} != {meta.get('sha256')}")
        recs = []
        with part.open("rb") as f:
            for line in f:
                if line.strip():
                    recs.append(orjson.loads(line))
        pool_dir = self.dir / "pools" / lane
        pool_dir.mkdir(parents=True, exist_ok=True)
        pool_path = pool_dir / f"{slug}__{part.name}"
        n_adm = pos_adm = 0
        with pool_path.open("wb") as out:
            for b in range(0, len(recs), 512):
                batch = []
                for o in recs[b:b + 512]:
                    st["scanned"] += 1
                    text = o.get("text") or ""
                    reason = None
                    if o.get("custody") != "train":
                        reason = "custody_not_train"
                    elif o.get("lane") != lane:
                        reason = "lane_mismatch"
                    elif o.get("parent_lane") not in VALID_PARENTS:
                        reason = "bad_parent_lane"
                    elif not o.get("root") or not o.get("rights"):
                        reason = "missing_root_or_rights"
                    elif "\x00" in text:
                        reason = "null_bytes"
                    elif RE_SECRET.search(text):
                        reason = "secret_pattern"
                    if reason:
                        st["rejections"][reason] += 1
                        continue
                    o["text"] = RE_LOCAL.sub("<local>", text)
                    batch.append(o)
                if not batch:
                    continue
                encs = self.tok.encode_batch([o["text"] for o in batch], add_special_tokens=False)
                for o, enc in zip(batch, encs, strict=True):
                    a = np.asarray(enc.ids, dtype=np.uint32)
                    if a.size < 32:
                        st["rejections"]["too_few_tokens"] += 1
                        continue
                    ek = exact_key(a)
                    if count_in_sorted(np.asarray([ek], dtype=np.uint64), self.prior_exact):
                        st["rejections"]["exact_duplicate_prior"] += 1
                        continue
                    if ek in self.new_exact:
                        st["rejections"]["exact_duplicate_new"] += 1
                        continue
                    root = str(o["root"])
                    if root in self.prior_roots:
                        st["rejections"]["root_consumed_prior"] += 1
                        continue
                    if self.root_views[root] >= MAX_VIEWS_PER_ROOT:
                        st["rejections"]["root_view_cap"] += 1
                        continue
                    wk = window_keys(a)
                    n = int(wk.size)
                    prior_hits = 0
                    if n:
                        if count_in_sorted(wk, self.eval_w):
                            st["rejections"]["eval_panel_overlap"] += 1
                            continue
                        prior_hits = count_in_sorted(wk, self.train_w)
                        if prior_hits / n >= PRIOR_PASSAGE_MAX:
                            st["rejections"]["prior_passage_overlap"] += 1
                            continue
                        r = root_int(root)
                        wl = wk.tolist()
                        new_hits = sum(1 for w in wl if self.new_windows.get(w, r) != r)
                        if new_hits / n >= NEW_PASSAGE_MAX:
                            st["rejections"]["new_passage_overlap"] += 1
                            continue
                        for w in wl:
                            self.new_windows.setdefault(w, r)
                    self.new_exact.add(ek)
                    self.root_views[root] += 1
                    rec = {k: o.get(k) for k in ("doc_id", "root", "family", "lane", "parent_lane", "view",
                                                 "verification", "source_uri", "source_revision", "source_path",
                                                 "source_sha256", "rights")}
                    rec.update({"slug": slug, "positions": int(a.size), "exact_key": ek,
                                "prior_window_hits": prior_hits, "windows": n, "token_ids": a.tolist()})
                    out.write(orjson.dumps(rec) + b"\n")
                    n_adm += 1
                    pos_adm += int(a.size)
        st["admitted"] += n_adm
        st["positions"] += pos_adm
        Path(str(pool_path) + ".done").write_text(json.dumps({"records": n_adm, "positions": pos_adm,
                                                              "sha256": sha_file(pool_path), "input_sha256": fsha}))
        self.state["processed"][done.relative_to(WORK / "candidates").as_posix()] = fsha
        self.save()
        print(f"[admit] {skey}/{part.name} in={len(recs):,} admitted={n_adm:,} pos={pos_adm:,} "
              f"lane_total={st['positions']:,}", flush=True)


def all_complete() -> bool:
    lanes = ["owned_formal_lean", "owned_games", "native_research", "research_taste", "frontier_reasoning",
             "titrated_synthetic"]
    if not all((WORK / "candidates" / l / "COMPLETE").exists() for l in lanes):
        return False
    ga = WORK / "candidates" / "general_anchor"
    return all((d / "COMPLETE").exists() for d in ga.iterdir() if d.is_dir())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    adm = Admitter()
    if adm.tok is None or TOKENIZER_SHA256 != "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c":
        raise SystemExit("tokenizer pin mismatch")
    while True:
        todo = adm.pending()
        for d in todo:
            adm.process(d)
        if args.once or (not todo and all_complete() and not adm.pending()):
            break
        if not todo:
            time.sleep(60)
    print("[admit] done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
