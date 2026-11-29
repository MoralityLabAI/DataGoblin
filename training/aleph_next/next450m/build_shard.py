"""Cut one ~50M-position immutable Aleph next-450M shard from admitted pools.

Each shard is a self-contained ``aleph.continuation-stage-index.v1`` release of 191 x 262,144 =
50,069,504 packed non-padding positions (frozen tokenizer 9ca9acdd..., qualified packer
``aleph_rlt_placement/packing.py`` sha256 6fae2099..., document-isolated 2048 context), CPU-replayed
with mid-stage restart parity before release. Roots are assigned whole to exactly one shard.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import orjson

HERE = Path(__file__).resolve().parent
PIN = Path(r"C:\Users\patri\.gemini\antigravity\scratch\DataGoblin")
for p in (PIN / "train" / "aleph_continuation10b", PIN / "training" / "aleph_rlt_placement",
          PIN / "training" / "aleph_next" / "candidate01"):
    sys.path.insert(0, str(p))
from intake_stage100m import LaneStoreWriter, NormalizedDoc, build_members_ledger  # noqa: E402
from production import TOKENIZER_SHA256, digest  # noqa: E402
from stream import STAGE_INDEX_SCHEMA, replay_stage_release  # noqa: E402

WORK = Path(r"C:\Users\patri\aleph-next-450m-work")
GROUP = 262_144
GROUPS_PER_SHARD = 191
SHARD_POS = GROUP * GROUPS_PER_SHARD  # 50,069,504
N_SHARDS = 9
NOMINAL_START = 400_000_000
SEED = "aleph-next-450m-v1"
PINNED = {
    "packing.py": (PIN / "training" / "aleph_rlt_placement" / "packing.py",
                   "6fae20996642ce1bf94a455ad366b7b1db3893761bdb803ed356d5d64795c465"),
    "stream.py": (PIN / "train" / "aleph_continuation10b" / "stream.py",
                  "366730d1163980265217d7fa0b89081e97e8b1a44a9c069804c9d7cc769632b5"),
}
OWNED_LANES = ["owned_formal_lean", "owned_games", "native_research", "research_taste", "frontier_reasoning",
               "titrated_synthetic"]
GENERAL_MAP = {"fineweb_edu": "general_edu", "pes2o_v2": "general_sci", "finemath_4plus": "general_math"}
GENERAL_SHARE = {"general_edu": 0.65, "general_sci": 0.25, "general_math": 0.10}
ADJUSTER = "general_edu"


class MultiViewLaneWriter(LaneStoreWriter):
    """LaneStoreWriter with per-root presentations 1..4 (registry PK(root, presentation))."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.root_pres: Counter[str] = Counter()
        self.root_family: dict[str, str] = {}

    def add(self, doc: NormalizedDoc, token_ids: list[int]) -> None:  # noqa: D401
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
        self.shard_views_buffer.append((doc.root, pres, "", self.shard_records, hashlib.sha256(raw).hexdigest(), None))
        self.shard_records += 1
        self.shard_bytes += len(line)
        self.total_records += 1
        self.total_positions += len(token_ids)
        self.total_labels += len(token_ids) - 1
        attr = {"root": doc.root, "family": doc.family, "split": self.split, "lane": self.lane_name,
                "presentation": pres, "positions": len(token_ids), **doc.attribution}
        self.attr_fp.write((json.dumps(attr, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
                           .encode("utf-8"))


def order_key(root: str) -> str:
    return hashlib.sha256(f"{SEED}:{root}".encode()).hexdigest()


def load_pools():
    """Return {stream_lane: {root: [(file, offset, meta), ...]}} for all admitted pool docs."""
    lanes: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for done in sorted((WORK / "admit" / "pools").rglob("*.jsonl.done")):
        f = Path(str(done)[:-5])
        lane = f.parent.name
        with f.open("rb") as fp:
            off = 0
            for line in fp:
                o = orjson.loads(line)
                o.pop("token_ids", None)
                sl = GENERAL_MAP.get(o["slug"], None) if lane == "general_anchor" else lane
                if sl is None:
                    off += len(line)
                    continue
                lanes[sl][o["root"]].append((str(f), off, o))
                off += len(line)
    return lanes


def load_assigned() -> tuple[set[str], int]:
    roots: set[str] = set()
    n = 0
    for p in sorted((WORK / "release").glob("shard_*/ASSIGNED.json")):
        a = json.loads(p.read_text())
        roots.update(a["roots"])
        n += 1
    return roots, n


def lane_complete(lane: str) -> bool:
    if not (WORK / "candidates" / lane / "COMPLETE").exists():
        return False
    state = json.loads((WORK / "admit" / "state.json").read_text())["processed"]
    for d in (WORK / "candidates" / lane).glob("*/part-*.jsonl.done"):
        if d.relative_to(WORK / "candidates").as_posix() not in state:
            return False
    return True


def read_ids(path: str, off: int) -> list[int]:
    with open(path, "rb") as fp:
        fp.seek(off)
        return orjson.loads(fp.readline())["token_ids"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--min-owned-fraction", type=float, default=0.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    k = args.shard
    t0 = time.time()
    for name, (p, sha) in PINNED.items():
        if digest(p) != sha:
            raise SystemExit(f"pinned {name} digest mismatch")
    assigned, n_prev = load_assigned()
    if n_prev != k - 1:
        raise SystemExit(f"shard {k} requested but {n_prev} shards already assigned")
    remaining_shards = N_SHARDS - k + 1
    pools = load_pools()
    avail = {}
    for lane, roots in pools.items():
        rs = {r: v for r, v in roots.items() if r not in assigned}
        avail[lane] = (rs, sum(m["positions"] for v in rs.values() for _, _, m in v))
    plan: dict[str, int] = {}
    for lane in OWNED_LANES:
        a = avail.get(lane, ({}, 0))[1]
        plan[lane] = math.ceil(a / remaining_shards) if k < N_SHARDS else a
    owned_total = sum(plan.values())
    cap = int(SHARD_POS * 0.9)
    if owned_total > cap:
        scale = cap / owned_total
        plan = {l: int(v * scale) for l, v in plan.items()}
    selected: dict[str, list] = {}
    for lane, target in plan.items():
        rs = avail.get(lane, ({}, 0))[0]
        chosen, pos = [], 0
        for r in sorted(rs, key=order_key):
            if pos >= target:
                break
            chosen.append(r)
            pos += sum(m["positions"] for _, _, m in rs[r])
        selected[lane] = chosen
    lane_pos = {l: sum(m["positions"] for r in selected[l] for _, _, m in avail[l][0][r]) if l in avail else 0
                for l in selected}
    owned_sum = sum(lane_pos.values())
    if owned_sum > SHARD_POS - GROUP:
        raise SystemExit("owned selection overflow")
    general_need = SHARD_POS - owned_sum
    quotas = {l: v for l, v in lane_pos.items() if v > 0}
    for gl, share in GENERAL_SHARE.items():
        if gl == ADJUSTER:
            continue
        rs = avail.get(gl, ({}, 0))[0]
        target = int(general_need * share)
        chosen, pos = [], 0
        for r in sorted(rs, key=order_key):
            if pos >= target:
                break
            chosen.append(r)
            pos += sum(m["positions"] for _, _, m in rs[r])
        selected[gl] = chosen
        if pos:
            quotas[gl] = pos
    adj_need = SHARD_POS - sum(quotas.values())
    rs = avail.get(ADJUSTER, ({}, 0))[0]
    chosen, pos = [], 0
    for r in sorted(rs, key=order_key):
        if pos >= adj_need:
            break
        chosen.append(r)
        pos += sum(m["positions"] for _, _, m in rs[r])
    if pos < adj_need:
        raise SystemExit(f"general shortfall: {ADJUSTER} has {pos:,} < needed {adj_need:,} (HOLD)")
    selected[ADJUSTER] = chosen
    quotas[ADJUSTER] = adj_need
    assert sum(quotas.values()) == SHARD_POS
    owned_frac = owned_sum / SHARD_POS
    print(f"[plan] shard={k} remaining={remaining_shards} owned_frac={owned_frac:.3f} quotas={quotas}", flush=True)
    if owned_frac < args.min_owned_fraction:
        raise SystemExit(f"owned fraction {owned_frac:.3f} < required {args.min_owned_fraction}")
    if args.dry_run:
        return 0

    rel = WORK / "release" / f"shard_{k:02d}"
    if rel.exists():
        raise FileExistsError(rel)
    rel.mkdir(parents=True)
    tok_src = WORK / "tokenizer.json"
    index_lanes, lane_receipts, all_roots, docs_ledger = {}, {}, [], {}
    for lane in sorted(quotas):
        w = MultiViewLaneWriter(rel / lane, lane, "train", tok_src)
        by_slug, by_parent, by_rights, by_view, by_verif = Counter(), Counter(), Counter(), Counter(), Counter()
        used_docs = []
        rmap = avail[lane][0]
        for r in selected[lane]:
            for f, off, m in rmap[r]:
                ids = read_ids(f, off)
                if len(ids) != m["positions"]:
                    raise ValueError("pool positions mismatch")
                attr = {kk: m.get(kk) for kk in ("doc_id", "parent_lane", "view", "verification", "source_uri",
                                                  "source_revision", "source_path", "source_sha256", "rights",
                                                  "slug")}
                w.add(NormalizedDoc(root=r, family=m["family"], text="", attribution=attr), ids)
                by_slug[m["slug"]] += len(ids)
                by_parent[m["parent_lane"]] += len(ids)
                by_rights[m["rights"]] += len(ids)
                by_view[m.get("view") or ""] += len(ids)
                by_verif[m.get("verification") or ""] += len(ids)
                used_docs.append(m["doc_id"])
            all_roots.append(r)
        _, msha, stats = w.finalize()
        index_lanes[lane] = {"manifest_path": f"{lane}/manifest.json", "manifest_sha256": msha,
                             "available_positions": stats["admitted_positions"],
                             "available_labels": stats["admitted_labels"], "records": stats["records"],
                             "families": stats["families"]}
        lane_receipts[lane] = {"quota_positions": quotas[lane], "store": stats,
                               "admitted_positions_by_source": dict(by_slug),
                               "admitted_positions_by_parent_lane": dict(by_parent),
                               "admitted_positions_by_rights": dict(by_rights),
                               "admitted_positions_by_view": dict(by_view),
                               "admitted_positions_by_verification": dict(by_verif),
                               "unconsumed_tail_positions": stats["admitted_positions"] - quotas[lane]}
        docs_ledger[lane] = used_docs
        print(f"[lane] {lane} quota={quotas[lane]:,} stored={stats['admitted_positions']:,}", flush=True)
    start = NOMINAL_START + (k - 1) * SHARD_POS
    index = {"schema": STAGE_INDEX_SCHEMA, "split": "train", "stage_start_positions": start,
             "stage_stop_positions": start + SHARD_POS, "stage_new_positions": SHARD_POS,
             "update_group_positions": GROUP, "context": 2048, "vocab_size": 49152,
             "tokenizer_sha256": TOKENIZER_SHA256, "lane_quotas": quotas, "lanes": index_lanes}
    raw = json.dumps(index, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    (rel / "index.json").write_bytes(raw)
    index_sha = hashlib.sha256(raw).hexdigest()
    t_rep = time.time()
    replay = replay_stage_release(rel, index_sha)
    replay_raw = json.dumps(replay, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    (rel / "REPLAY.json").write_bytes(replay_raw)
    if not (replay["restart_parity_verified"] and replay["update_groups"] == GROUPS_PER_SHARD
            and replay["full_groups"] == GROUPS_PER_SHARD):
        raise SystemExit(f"replay gate failed: {({k2: v for k2, v in replay.items() if k2 != 'steps'})}")
    parent_debits = Counter()
    for lr in lane_receipts.values():
        parent_debits.update(lr["admitted_positions_by_parent_lane"])
    receipt = {"schema": "aleph.next450m.shard-admission-receipt.v1", "release": SEED, "shard": k,
               "nominal_start_positions": start, "nominal_stop_positions": start + SHARD_POS,
               "packed_nonpadding_positions": SHARD_POS, "update_groups": GROUPS_PER_SHARD,
               "tokenizer_sha256": TOKENIZER_SHA256, "packer_sha256": PINNED["packing.py"][1],
               "stream_sha256": PINNED["stream.py"][1], "stage_index_sha256": index_sha,
               "stage_replay_sha256": hashlib.sha256(replay_raw).hexdigest(),
               "replay_summary": {k2: v for k2, v in replay.items() if k2 != "steps"},
               "owned_fraction": round(owned_frac, 4), "lanes": lane_receipts,
               "stored_positions_by_parent_lane": dict(parent_debits),
               "custody_index_receipt_sha256": digest(WORK / "prior" / "index" / "INDEX_RECEIPT.json"),
               "dedup_policy": {"exact": "sha256(token ids) vs pilot10M+stage_100m+stage_400m_gold+new",
                                "passage": "64-token content-sampled windows; reject >=20% prior-train overlap, "
                                           "any dev/eval-panel overlap, >=50% overlap with other new roots",
                                "roots": "no consumed roots; <=4 views per root; whole roots per shard"},
               "max_presentations_per_root": 4, "wraparound_permitted": False,
               "replay_wall_seconds": round(time.time() - t_rep, 1), "wall_seconds": round(time.time() - t0, 1)}
    (rel / "ADMISSION_RECEIPT.json").write_bytes(json.dumps(receipt, sort_keys=True, indent=2).encode() + b"\n")
    members = build_members_ledger(rel)
    (rel / "MEMBERS.json").write_bytes(json.dumps(members, sort_keys=True, indent=2).encode() + b"\n")
    (rel / "ASSIGNED.json").write_text(json.dumps({"shard": k, "roots": sorted(all_roots), "docs": docs_ledger}))
    print(json.dumps({"status": "OK", "shard": k, "index_sha256": index_sha,
                      "members_sha256": digest(rel / "MEMBERS.json"), "bytes": members["total_bytes"],
                      "quotas": quotas, "wall": round(time.time() - t0, 1)}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
