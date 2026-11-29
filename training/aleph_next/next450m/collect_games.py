"""Collector for lane `owned_games` (parent `games_procedural`).

Sources (all train-only, no eval/validation/test/GoblinBench/storyworld-plays):
1. HF:
   - AlephFunk/strategy-disposition-gameplay-v1 (data/**/*.jsonl.gz)
   - AlephFunk/ai-diplomacy-persuasion-v2-safe (data/train/*.jsonl.gz ONLY)
   - AlephFunk/public-domain-storyworlds-20 (*.jsonl, *.json)
   - AlephFunk/Storyworlds (*.json)
2. Local:
   - Control-Harness (oracle_control episodes + airis_hrm_experiment examples)
   - TRMStoryworld (trm_rollout_corpus_existing.jsonl + swmd.min.md + SAEv1 traces)
   - TheySing (public/observatory_replay.json)
   - GPTStoryworld (encounter_assembly_9trm_seed/*.jsonl + working_worlds)
   - DataGoblin-dg-rpg-02 (MeTTa/training_data/training_candidates + assertion_candidates)
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

WORK = Path(r"C:\Users\patri\aleph-next-450m-work")
OUT_DIR = WORK / "candidates" / "owned_games"
RE_EXCL = re.compile(r"(?i)(?:eval|dev|test|val|validation|heldout|sealed|benchmark|goblinbench|mtr[-_]?02)")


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


def row_to_text(o: dict) -> str:
    if isinstance(o.get("text"), str) and len(o["text"]) >= 80:
        return o["text"].strip()
    if isinstance(o.get("messages"), list):
        parts = [f"### {str(m.get('role', '')).upper()}\n{m.get('content', '')}" for m in o["messages"]]
        return "\n\n".join(parts).strip()
    return json.dumps(o, ensure_ascii=False, sort_keys=True)


def emit_jsonl(pw: PartWriter, path: Path, *, slug: str, family: str, uri: str, rev: str, rel: str,
               rights: str, verif: str, root_prefix: str) -> tuple[int, int]:
    fsha = sha256_file(path)
    opener = gzip.open if path.suffix == ".gz" else open
    n = chars = 0
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except Exception:
                continue
            if not isinstance(o, dict):
                continue
            txt = row_to_text(o)
            if len(txt) < 80:
                continue
            rid = str(o.get("episode_id") or o.get("id") or f"{rel}:{i}")
            did = hashlib.sha256(f"{slug}:{rel}:{i}:{rid}".encode()).hexdigest()[:24]
            pw.write({
                "doc_id": f"owned_games:{slug}:{did}",
                "root": f"{root_prefix}:{rid}",
                "family": family,
                "lane": "owned_games",
                "parent_lane": "games_procedural",
                "objective": "next_token",
                "view": "episode",
                "verification": verif,
                "text": txt,
                "source_uri": uri,
                "source_revision": rev,
                "source_path": rel,
                "source_sha256": fsha,
                "rights": rights,
                "custody": "train",
            })
            n += 1
            chars += len(txt)
    return n, chars


def git_rev(repo: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> int:
    tok = token()
    api = HfApi(token=tok)
    receipt: dict = {"lane": "owned_games", "parent_lane": "games_procedural", "sources": [], "excluded": [
        {"uri": "https://huggingface.co/datasets/AlephFunk/storyworld-plays", "reason": "evaluation split only"}
    ]}

    # 1. HF: strategy-disposition-gameplay-v1
    for repo, slug, prefix_ok in [
        ("AlephFunk/strategy-disposition-gameplay-v1", "hf_strategy_disposition", ("data/",)),
        ("AlephFunk/ai-diplomacy-persuasion-v2-safe", "hf_ai_diplomacy_train", ("data/train/",)),
    ]:
        rev = api.dataset_info(repo).sha
        files = [f for f in api.list_repo_files(repo, repo_type="dataset")
                 if f.startswith(prefix_ok) and f.endswith((".jsonl.gz", ".jsonl"))]
        pw = PartWriter(OUT_DIR / slug)
        n_tot = c_tot = 0
        for fn in files:
            p = Path(hf_hub_download(repo, fn, repo_type="dataset", revision=rev, token=tok,
                                     cache_dir=str(WORK / "hf_cache")))
            n, c = emit_jsonl(pw, p, slug=slug, family=f"game:{slug}", uri=f"https://huggingface.co/datasets/{repo}",
                              rev=rev, rel=fn, rights="owned:MoralityLabAI", verif="replayed_legal",
                              root_prefix=slug)
            n_tot += n
            c_tot += c
        pw.close_part()
        receipt["sources"].append({"slug": slug, "repo": repo, "revision": rev, "files": len(files),
                                   "admitted": n_tot, "chars": c_tot})
        print(f"[games] {slug} files={len(files)} admitted={n_tot:,} chars={c_tot:,}", flush=True)

    # 2. HF: public-domain-storyworlds-20 + Storyworlds
    pw_sw = PartWriter(OUT_DIR / "hf_storyworlds")
    sw_n = sw_c = 0
    for repo in ("AlephFunk/public-domain-storyworlds-20", "AlephFunk/Storyworlds"):
        rev = api.dataset_info(repo).sha
        files = [f for f in api.list_repo_files(repo, repo_type="dataset")
                 if f.endswith((".json", ".jsonl")) and not f.startswith(".")]
        for fn in files:
            p = Path(hf_hub_download(repo, fn, repo_type="dataset", revision=rev, token=tok,
                                     cache_dir=str(WORK / "hf_cache")))
            if fn.endswith(".jsonl"):
                n, c = emit_jsonl(pw_sw, p, slug="hf_storyworlds", family=f"storyworld:{repo.split('/')[1]}",
                                  uri=f"https://huggingface.co/datasets/{repo}", rev=rev, rel=fn,
                                  rights="owned:MoralityLabAI", verif="none", root_prefix="hf_sw")
                sw_n += n; sw_c += c
            else:
                txt = p.read_text(encoding="utf-8", errors="replace").strip()
                if len(txt) >= 100:
                    fsha = sha256_file(p)
                    pw_sw.write({
                        "doc_id": f"owned_games:hf_storyworlds:{fsha[:24]}",
                        "root": f"hf_sw:{repo.split('/')[1]}:{fn}",
                        "family": f"storyworld:{repo.split('/')[1]}",
                        "lane": "owned_games", "parent_lane": "games_procedural",
                        "objective": "next_token", "view": "episode", "verification": "none",
                        "text": txt, "source_uri": f"https://huggingface.co/datasets/{repo}",
                        "source_revision": rev, "source_path": fn, "source_sha256": fsha,
                        "rights": "owned:MoralityLabAI", "custody": "train",
                    })
                    sw_n += 1; sw_c += len(txt)
    pw_sw.close_part()
    receipt["sources"].append({"slug": "hf_storyworlds", "admitted": sw_n, "chars": sw_c})
    print(f"[games] hf_storyworlds admitted={sw_n:,} chars={sw_c:,}", flush=True)

    # 3. Local Control-Harness
    ch_root = Path(r"C:\Users\patri\Documents\GitHub\MoralityLabAI\Control-Harness")
    if ch_root.exists():
        rev = git_rev(ch_root)
        pw = PartWriter(OUT_DIR / "local_control_harness")
        n_tot = c_tot = 0
        for p in sorted((ch_root / "results").rglob("*.jsonl")):
            rel = p.relative_to(ch_root).as_posix()
            if RE_EXCL.search(rel):
                continue
            n, c = emit_jsonl(pw, p, slug="local_control_harness", family="game:control_harness",
                              uri="local:MoralityLabAI/Control-Harness", rev=rev, rel=rel,
                              rights="owned:MoralityLabAI", verif="replayed_legal", root_prefix="ch")
            n_tot += n; c_tot += c
        pw.close_part()
        receipt["sources"].append({"slug": "local_control_harness", "revision": rev, "admitted": n_tot, "chars": c_tot})
        print(f"[games] local_control_harness admitted={n_tot:,} chars={c_tot:,}", flush=True)

    # 4. Local TRMStoryworld + GPTStoryworld + TheySing + dg-rpg-02
    pw_loc = PartWriter(OUT_DIR / "local_storyworlds_and_theysing")
    loc_n = loc_c = 0
    local_jsonl = [
        (Path(r"C:\Users\patri\Documents\GitHub\MoralityLabAI\TRMStoryworld"),
         r"zip_this\qblot_export\trm_rollout_corpus_existing.jsonl", "trm_storyworld"),
        (Path(r"C:\Users\patri\Documents\GitHub\MoralityLabAI\TRMStoryworld"),
         r"zip_this2\SAEv1\trm_harness_runs\diplomacy_min-SAEv1_traces.jsonl", "trm_storyworld"),
        (Path(r"C:\Users\patri\Documents\GitHub\MoralityLabAI\GPTStoryworld"),
         r"hermes-skills\storyworld-conveyor\trm_corpus\encounter_assembly_9trm_seed\trajectory_library.jsonl", "gpt_storyworld"),
        (Path(r"C:\Users\patri\Documents\GitHub\MoralityLabAI\GPTStoryworld"),
         r"hermes-skills\storyworld-conveyor\trm_corpus\encounter_assembly_9trm_seed\trm_control_rows.jsonl", "gpt_storyworld"),
        (Path(r"C:\Users\patri\Documents\GitHub\MoralityLabAI\GPTStoryworld"),
         r"hermes-skills\storyworld-conveyor\trm_corpus\encounter_assembly_9trm_seed\sft_messages.jsonl", "gpt_storyworld"),
        (Path(r"C:\Users\patri\.gemini\antigravity\scratch\DataGoblin-dg-rpg-02"),
         r"MeTTa\training_data\training_candidates\hyperon_source_query_pairs.jsonl", "dg_rpg_02_metta"),
        (Path(r"C:\Users\patri\.gemini\antigravity\scratch\DataGoblin-dg-rpg-02"),
         r"MeTTa\training_data\assertion_candidates\author_assertions.jsonl", "dg_rpg_02_metta"),
    ]
    for repo_dir, rel, fam in local_jsonl:
        p = repo_dir / rel
        if not p.exists():
            continue
        rev = git_rev(repo_dir)
        n, c = emit_jsonl(pw_loc, p, slug="local_storyworlds_and_theysing", family=f"game:{fam}",
                          uri=f"local:{repo_dir.name}", rev=rev, rel=rel.replace("\\", "/"),
                          rights="owned:MoralityLabAI", verif="replayed_legal", root_prefix=fam)
        loc_n += n; loc_c += c

    # SWMD storyworld markdowns
    trm_dir = Path(r"C:\Users\patri\Documents\GitHub\MoralityLabAI\TRMStoryworld")
    if trm_dir.exists():
        rev = git_rev(trm_dir)
        for p in sorted((trm_dir / "zip_this" / "storyworlds_swmd_min_local").glob("*.md")):
            txt = p.read_text(encoding="utf-8", errors="replace").strip()
            if len(txt) < 100:
                continue
            fsha = sha256_file(p)
            rel = p.relative_to(trm_dir).as_posix()
            pw_loc.write({
                "doc_id": f"owned_games:trm_swmd:{fsha[:24]}",
                "root": f"trm_swmd:{p.name}",
                "family": "game:trm_storyworld_swmd",
                "lane": "owned_games", "parent_lane": "games_procedural",
                "objective": "next_token", "view": "episode", "verification": "none",
                "text": txt, "source_uri": "local:TRMStoryworld",
                "source_revision": rev, "source_path": rel, "source_sha256": fsha,
                "rights": "owned:MoralityLabAI", "custody": "train",
            })
            loc_n += 1; loc_c += len(txt)

    # TheySing observatory_replay.json (split by top-level array/records if large)
    ts_dir = Path(r"C:\Users\patri\Documents\GitHub\MoralityLabAI\TheySing")
    ts_p = ts_dir / "public" / "observatory_replay.json"
    if ts_p.exists():
        rev = git_rev(ts_dir)
        fsha = sha256_file(ts_p)
        data = json.loads(ts_p.read_text(encoding="utf-8", errors="replace"))
        items = data if isinstance(data, list) else (data.get("episodes") or data.get("events") or [data])
        for i, item in enumerate(items):
            txt = json.dumps(item, ensure_ascii=False)
            if len(txt) < 80:
                continue
            did = hashlib.sha256(f"theysing:{i}".encode()).hexdigest()[:24]
            pw_loc.write({
                "doc_id": f"owned_games:theysing:{did}",
                "root": f"theysing:{i}",
                "family": "game:theysing",
                "lane": "owned_games", "parent_lane": "games_procedural",
                "objective": "next_token", "view": "episode", "verification": "replayed_legal",
                "text": txt, "source_uri": "local:TheySing",
                "source_revision": rev, "source_path": "public/observatory_replay.json", "source_sha256": fsha,
                "rights": "owned:MoralityLabAI", "custody": "train",
            })
            loc_n += 1; loc_c += len(txt)

    pw_loc.close_part()
    receipt["sources"].append({"slug": "local_storyworlds_and_theysing", "admitted": loc_n, "chars": loc_c})
    total_chars = sum(s["chars"] for s in receipt["sources"])
    receipt["total_chars"] = total_chars
    receipt["est_tokens"] = round(total_chars / 3.3)
    rp = WORK / "receipts" / "owned_games.json"
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(receipt, indent=2))
    (OUT_DIR / "COMPLETE").write_text("")
    print("[games] COMPLETE", {"total_chars": total_chars, "est_tokens": receipt["est_tokens"]}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
