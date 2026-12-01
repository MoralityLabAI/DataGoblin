"""First-tranche admission and packing with durable SQLite dedup.

Candidate format: candidates/<lane>/<slug>/part-NNNN.jsonl and a matching
.jsonl.done containing sha256. Candidates need explicit train custody,
cleared rights, per-document provenance, and a review receipt digest.
No external model calls. Only private local/HF corpus payloads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from dedup import count_in_sorted, exact_key, window_keys
from verify_custody import HERE, PLAN, check, digest

SECRET = re.compile(
    r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----|"
    r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|"
    r"sk-(?:proj-|ant-)?[A-Za-z0-9_-]{24,}|AIza[0-9A-Za-z_-]{35}|"
    r"xox[baprs]-[0-9A-Za-z-]{10,}"
)
PERSONAL_PATH = re.compile(r"(?i)(?:[A-Z]:[\\/]+Users[\\/]+[^\\/\s]+|/home/[^/\s]+|/Users/[^/\s]+)")
HEX64 = re.compile(r"^[a-f0-9]{64}$")
LANES = set(PLAN["quota_positions"])


def jsonbytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def index_receipt(work):
    base = work / "prior" / "index"
    p = base / "INDEX_RECEIPT.json"
    o = json.loads(p.read_text())
    if o["schema"] != "aleph.next1150m.custody-index.v1" or o["next450m_shards_verified"] != 9:
        raise ValueError("missing complete custody index")
    check(HERE / "custody-pins.json", o["pins_sha256"])
    check(work / "prior" / "VERIFIED.json", o["verified_custody_sha256"])
    for n, sha in o["members"].items():
        check(base / n, sha)
    return base, digest(p)


def open_db(work, index_sha):
    work.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(work / "admission.sqlite", timeout=120)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=FULL")
    con.execute("PRAGMA cache_size=-65536")
    con.executescript("""
        CREATE TABLE IF NOT EXISTS metadata(k TEXT PRIMARY KEY,v TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS parts(path TEXT PRIMARY KEY,sha TEXT NOT NULL,stats TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS roots(id INTEGER PRIMARY KEY,root TEXT UNIQUE NOT NULL,lane TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS docs(id INTEGER PRIMARY KEY,root_id INTEGER NOT NULL, exact TEXT UNIQUE NOT NULL,
            source_key TEXT NOT NULL, positions INTEGER NOT NULL, metadata TEXT NOT NULL, ids BLOB NOT NULL);
        CREATE INDEX IF NOT EXISTS docs_by_root ON docs(root_id);
        CREATE INDEX IF NOT EXISTS docs_by_source ON docs(source_key);
        CREATE TABLE IF NOT EXISTS windows(key BLOB PRIMARY KEY,root_id INTEGER NOT NULL) WITHOUT ROWID;
    """)
    binding = {"custody_index_sha256": index_sha, "campaign_sha256": digest(HERE / "campaign.json")}
    for k, v in binding.items():
        prior = con.execute("SELECT v FROM metadata WHERE k=?", (k,)).fetchone()
        if prior is not None and prior[0] != v:
            con.close()
            raise ValueError("admission database belongs to a different custody/schedule")
        con.execute("INSERT OR IGNORE INTO metadata VALUES (?,?)", (k, v))
    con.commit()
    return con


def assigned_roots(work):
    roots = set()
    stages = []
    for p in sorted((work / "release").glob("shard_*/ASSIGNED.json")):
        a = json.loads(p.read_text())
        if roots.intersection(a["roots"]):
            raise ValueError("root assigned to multiple shards")
        roots.update(a["roots"])
        stages.append(a["shard"])
    if stages != list(range(1, len(stages) + 1)):
        raise ValueError("noncontiguous release shards")
    return roots, len(stages)


def reject_reason(o, lane, prior_roots, assigned):
    if o.get("custody") != "train" or o.get("lane") != lane:
        return "custody_or_lane"
    if o.get("rights_status") != "cleared" or not o.get("rights"):
        return "rights_not_cleared"
    for k in ("source_sha256", "review_receipt_sha256"):
        if not HEX64.fullmatch(str(o.get(k, ""))):
            return "missing_source_or_review_digest"
    for k in ("doc_id", "root", "family", "source_uri", "source_revision", "source_path",
              "parent_lane", "verification"):
        if not isinstance(o.get(k), str) or not o[k].strip():
            return "missing_provenance"
    root = o["root"]
    aliases = {root, str(o.get("canonical_root") or root), str(o.get("lineage") or root)}
    if root in assigned or aliases.intersection(prior_roots):
        return "prior_or_assigned_root"
    if o.get("canonical_root", root) != root:
        return "noncanonical_root"
    text = o.get("text")
    if not isinstance(text, str) or "\x00" in text or not text.strip():
        return "invalid_text"
    if SECRET.search(text) or PERSONAL_PATH.search(text):
        return "secret_or_local_path"
    return None


def bytes_keys(w):
    return [int(k).to_bytes(8, "little") for k in w]


def new_overlap(con, keys, root_id):
    hits = 0
    for i in range(0, len(keys), 400):
        block = keys[i:i + 400]
        query = "SELECT COUNT(*) FROM windows WHERE root_id != ? AND key IN (" + ",".join("?" for _ in block) + ")"
        hits += con.execute(query, [root_id, *block]).fetchone()[0]
    return hits


def load_primitives(checkout):
    # Verified packer/stream paths come from the historical full runner checkout,
    # not from the release-only metadata branch.
    root = checkout.resolve()
    train = root / "train" / "aleph_continuation10b"
    packing = root / "training" / "aleph_rlt_placement"
    production = root / "training" / "aleph_next" / "candidate01"
    check(packing / "packing.py", PLAN["geometry"]["packer_sha256"])
    check(train / "stream.py", PLAN["geometry"]["stream_sha256"])
    for p in (train, packing, production):
        sys.path.insert(0, str(p))
    from production import TOKENIZER_SHA256, load_tokenizer
    if PLAN["geometry"]["tokenizer_sha256"] != TOKENIZER_SHA256:
        raise ValueError("production tokenizer pin mismatch")
    from intake_stage100m import LaneStoreWriter, NormalizedDoc, build_members_ledger
    from stream import STAGE_INDEX_SCHEMA, replay_stage_release
    return (load_tokenizer, LaneStoreWriter, NormalizedDoc, build_members_ledger,
            STAGE_INDEX_SCHEMA, replay_stage_release)


def admit(work, checkout, tokenizer):
    idx, idx_sha = index_receipt(work)
    check(tokenizer, PLAN["geometry"]["tokenizer_sha256"])
    load_tokenizer, *_ = load_primitives(checkout)
    tok = load_tokenizer(tokenizer)
    prior_roots = set(json.loads((idx / "roots.json").read_text()))
    full = set(json.loads((idx / "full_sha256.json").read_text()))
    prior_exact = np.load(idx / "exact.npy", mmap_mode="r")
    train_w = np.load(idx / "train_windows.npy", mmap_mode="r")
    eval_w = np.load(idx / "eval_windows.npy", mmap_mode="r")
    con = open_db(work, idx_sha)
    try:
        for done in sorted((work / "candidates").glob("*/*/part-*.jsonl.done")):
            part = Path(str(done)[:-5])
            lane, slug = part.parent.parent.name, part.parent.name
            if lane not in LANES:
                raise ValueError(f"unknown candidate lane: {lane}")
            meta = json.loads(done.read_text())
            check(part, meta["sha256"])
            rel = part.relative_to(work).as_posix()
            con.execute("BEGIN IMMEDIATE")
            try:
                old = con.execute("SELECT sha FROM parts WHERE path=?", (rel,)).fetchone()
                if old:
                    if old[0] != meta["sha256"]:
                        raise ValueError("previously admitted candidate part changed")
                    con.rollback()
                    continue
                assigned, _ = assigned_roots(work)
                stats = Counter()
                with part.open("rb") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        stats["scanned"] += 1
                        o = json.loads(line)
                        reason = reject_reason(o, lane, prior_roots, assigned)
                        if reason:
                            stats[reason] += 1
                            continue
                        a = np.asarray(tok.encode(o["text"], add_special_tokens=False).ids, dtype="<u4")
                        if a.size < 32:
                            stats["too_short"] += 1
                            continue
                        exact = hashlib.sha256(a.tobytes()).hexdigest()
                        if exact in full or count_in_sorted(np.array([exact_key(a)], dtype=np.uint64), prior_exact):
                            stats["prior_exact"] += 1
                            continue
                        if con.execute("SELECT 1 FROM docs WHERE exact=?", (exact,)).fetchone():
                            stats["new_exact"] += 1
                            continue
                        root = o["root"]
                        rr = con.execute("SELECT id,lane FROM roots WHERE root=?", (root,)).fetchone()
                        if rr and rr[1] != lane:
                            stats["cross_lane_root"] += 1
                            continue
                        root_id = rr[0] if rr else -1
                        if (rr and con.execute("SELECT COUNT(*) FROM docs WHERE root_id=?",
                                               (root_id,)).fetchone()[0] >= 4):
                            stats["view_cap"] += 1
                            continue
                        w = window_keys(a)
                        if count_in_sorted(w, eval_w):
                            stats["eval_overlap"] += 1
                            continue
                        prior_hits = count_in_sorted(w, train_w)
                        if w.size and prior_hits / w.size >= 0.20:
                            stats["prior_overlap"] += 1
                            continue
                        keys = bytes_keys(w)
                        if keys and new_overlap(con, keys, root_id) / len(keys) >= 0.50:
                            stats["new_overlap"] += 1
                            continue
                        source_key = str(o.get("source_repo") or o["source_uri"])
                        if lane == "code":
                            used = con.execute("SELECT COALESCE(SUM(positions),0) FROM docs WHERE source_key=?",
                                               (source_key,)).fetchone()[0]
                            if used + a.size > PLAN["code_max_repo_positions"]:
                                stats["code_repo_cap"] += 1
                                continue
                        if rr is None:
                            root_id = con.execute("INSERT INTO roots(root,lane) VALUES (?,?)", (root, lane)).lastrowid
                        record = {k: v for k, v in o.items() if k != "text"}
                        record["slug"] = slug
                        record["token_sha256"] = exact
                        record["prior_window_hits"] = prior_hits
                        record["sampled_windows"] = int(w.size)
                        con.execute(
                            "INSERT INTO docs(root_id,exact,source_key,positions,metadata,ids) VALUES(?,?,?,?,?,?)",
                            (root_id, exact, source_key, int(a.size), json.dumps(record, ensure_ascii=False),
                             a.tobytes()),
                        )
                        con.executemany("INSERT OR IGNORE INTO windows VALUES (?,?)", ((key, root_id) for key in keys))
                        stats["admitted"] += 1
                        stats["positions"] += int(a.size)
                con.execute("INSERT INTO parts VALUES (?,?,?)", (rel, meta["sha256"], json.dumps(dict(stats))))
                con.commit()
                print(json.dumps({"part": rel, **stats}), flush=True)
            except BaseException:
                con.rollback()
                raise
    finally:
        con.close()


def select_roots(con, lane, quota, assigned):
    rows = con.execute(
        "SELECT r.id,r.root,SUM(d.positions) FROM roots r JOIN docs d ON d.root_id=r.id "
        "WHERE r.lane=? GROUP BY r.id", (lane,)
    ).fetchall()
    candidates = sorted((x for x in rows if x[1] not in assigned),
                        key=lambda x: hashlib.sha256(("next1150m:" + x[1]).encode()).digest())
    chosen, total = [], 0
    for rr in candidates:
        if total >= quota:
            break
        chosen.append(rr)
        total += rr[2]
    if total < quota:
        raise ValueError(f"HOLD {lane}: available {total:,}, need {quota:,}")
    return chosen, total


def build(work, checkout, tokenizer, shard):
    _, idx_sha = index_receipt(work)
    check(tokenizer, PLAN["geometry"]["tokenizer_sha256"])
    (load_tokenizer, LaneStoreWriter, NormalizedDoc, build_members_ledger,
     STAGE_INDEX_SCHEMA, replay_stage_release) = load_primitives(checkout)
    load_tokenizer(tokenizer)

    class MultiViewLaneWriter(LaneStoreWriter):
        """LaneStoreWriter with per-root presentations 1..4 (registry PK(root, presentation))."""
    
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.root_pres: Counter[str] = Counter()
            self.root_family: dict[str, str] = {}
    
        def add(self, doc: NormalizedDoc, token_ids: list[int]) -> None:
            if self.shard_bytes >= self.max_shard_bytes and self.shard_records > 0:
                self._flush_shard()
                self._open_new_shard()
            pres = self.root_pres[doc.root] + 1
            if pres > 4:
                raise ValueError(f"presentation cap exceeded for {doc.root}")
            fam = self.root_family.setdefault(doc.root, doc.family)
            row = {"root": doc.root, "family": fam, "split": self.split, "presentation": pres,
                   "lane": self.lane_name, "objective": "next_token", "token_ids": token_ids,
                   "target_mask": [False] + [True] * (len(token_ids) - 1), "receipt_sha256": None}
            raw = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            line = raw + b"\n"
            self.shard_fp.write(line)
            self.shard_hasher.update(line)
            if fam not in self.families_seen:
                self.conn.execute("INSERT INTO families VALUES (?, ?)", (fam, self.split))
                self.families_seen.add(fam)
            if pres == 1:
                self.conn.execute("INSERT INTO roots VALUES (?, ?)", (doc.root, fam))
            self.root_pres[doc.root] = pres
            self.shard_views_buffer.append(
                (doc.root, pres, "", self.shard_records, hashlib.sha256(raw).hexdigest(), None)
            )
            self.shard_records += 1
            self.shard_bytes += len(line)
            self.total_records += 1
            self.total_positions += len(token_ids)
            self.total_labels += len(token_ids) - 1
            attr = {"root": doc.root, "family": doc.family, "split": self.split, "lane": self.lane_name,
                    "presentation": pres, "positions": len(token_ids), **doc.attribution}
            self.attr_fp.write((json.dumps(attr, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
                               .encode("utf-8"))
    

    if not 1 <= shard <= len(PLAN["shards"]):
        raise ValueError("shard out of range")
    spec = PLAN["shards"][shard - 1]
    release = work / "release"
    release.mkdir(exist_ok=True)
    final = release / f"shard_{shard:02d}"
    tmp = release / f".shard_{shard:02d}.building"
    con = open_db(work, idx_sha)
    try:
        con.execute("BEGIN IMMEDIATE")
        assigned, n = assigned_roots(work)
        if n != shard - 1 or final.exists():
            raise ValueError("shards must be built sequentially")
        selected = {}
        for lane, quota in sorted(spec["lane_targets"].items()):
            if quota:
                selected[lane] = select_roots(con, lane, quota, assigned)
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir()
        lanes, details, all_roots = {}, {}, []
        for lane, (roots, stored) in selected.items():
            quota = spec["lane_targets"][lane]
            w = MultiViewLaneWriter(tmp / lane, lane, "train", tokenizer)
            debit = Counter()
            for root_id, root, _ in roots:
                all_roots.append(root)
                for positions, metadata, data in con.execute(
                    "SELECT positions,metadata,ids FROM docs WHERE root_id=? ORDER BY id", (root_id,)
                ):
                    row = json.loads(metadata)
                    ids = np.frombuffer(data, dtype="<u4").tolist()
                    if len(ids) != positions:
                        raise ValueError("admission token length mismatch")
                    attrs = {k: v for k, v in row.items() if k not in ("root", "family", "lane")}
                    w.add(NormalizedDoc(root=root, family=row["family"], text="", attribution=attrs), ids)
                    debit[row["source_uri"]] += positions
            _, sha, stats = w.finalize()
            if stats["admitted_positions"] != stored:
                raise ValueError("lane store accounting mismatch")
            lanes[lane] = {"manifest_path": f"{lane}/manifest.json", "manifest_sha256": sha,
                           "available_positions": stored, "available_labels": stats["admitted_labels"],
                           "records": stats["records"], "families": stats["families"]}
            details[lane] = {"quota_positions": quota, "stored_positions": stored,
                             "unconsumed_tail_positions": stored - quota, "stored_by_source": dict(debit)}
        index = {"schema": STAGE_INDEX_SCHEMA, "split": "train", "stage_start_positions": spec["nominal_start"],
                 "stage_stop_positions": spec["nominal_stop"], "stage_new_positions": spec["positions"],
                 "update_group_positions": PLAN["geometry"]["update_group_positions"], "context": 2048,
                 "vocab_size": 49152, "tokenizer_sha256": PLAN["geometry"]["tokenizer_sha256"],
                 "lane_quotas": {k: v for k, v in spec["lane_targets"].items() if v}, "lanes": lanes}
        (tmp / "index.json").write_bytes(jsonbytes(index))
        index_sha = digest(tmp / "index.json")
        replay = replay_stage_release(tmp, index_sha)
        if (not replay["restart_parity_verified"] or replay["full_groups"] != spec["update_groups"]
                or replay["update_groups"] != spec["update_groups"]):
            raise ValueError("HOLD: replay/group/restart parity failure")
        (tmp / "REPLAY.json").write_bytes(jsonbytes(replay))
        if len(set(all_roots)) != len(all_roots):
            raise ValueError("cross-lane root")
        (tmp / "ASSIGNED.json").write_bytes(jsonbytes({"shard": shard, "roots": sorted(all_roots)}))
        receipt = {"schema": "aleph.next1150m.shard-admission.v1", "shard": shard,
                   "status": "local_replay_passed_not_training_authorized",
                   "campaign_sha256": digest(HERE / "campaign.json"), "custody_index_sha256": idx_sha,
                   "index_sha256": index_sha, "replay_sha256": digest(tmp / "REPLAY.json"),
                   "packed_nonpadding_positions": spec["positions"], "update_groups": spec["update_groups"],
                   "lanes": details, "supervised_labels": replay["total_labels"], "wraparound_permitted": False}
        (tmp / "ADMISSION_RECEIPT.json").write_bytes(jsonbytes(receipt))
        members = build_members_ledger(tmp)
        (tmp / "MEMBERS.json").write_bytes(jsonbytes(members))
        os.replace(tmp, final)
        con.rollback()
        print(json.dumps({"shard": shard, "positions": spec["positions"], "index_sha256": index_sha,
                          "members_sha256": digest(final / "MEMBERS.json"), "status": receipt["status"]}))
    finally:
        con.close()


def status(work):
    _, idx_sha = index_receipt(work)
    con = open_db(work, idx_sha)
    try:
        assigned, n = assigned_roots(work)
        available = Counter()
        for lane, root, positions in con.execute(
            "SELECT r.lane,r.root,SUM(d.positions) FROM roots r JOIN docs d ON d.root_id=r.id GROUP BY r.id"
        ):
            if root not in assigned:
                available[lane] += positions
        targets = PLAN["shards"][n]["lane_targets"] if n < len(PLAN["shards"]) else {}
        deficits = {k: max(0, v - available[k]) for k, v in targets.items()}
        print(json.dumps({"completed_shards": n, "available_positions": dict(available),
                          "next_shard_deficits": deficits}, indent=2))
    finally:
        con.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("admit", "build", "status"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--primitives", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--shard", type=int)
    a = p.parse_args()
    if a.action == "status":
        status(a.work.resolve())
        return
    if not a.primitives or not a.tokenizer:
        p.error("admit/build require --primitives and --tokenizer")
    if a.action == "admit":
        admit(a.work.resolve(), a.primitives.resolve(), a.tokenizer.resolve())
    elif a.shard is None:
        p.error("build requires --shard")
    else:
        build(a.work.resolve(), a.primitives.resolve(), a.tokenizer.resolve(), a.shard)


if __name__ == "__main__":
    main()
