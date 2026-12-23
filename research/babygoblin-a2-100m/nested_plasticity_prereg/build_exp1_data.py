"""Build frozen, disjoint, hashed Experiment 1 datasets (250K ⊂ 1M ⊂ 3M sup tokens + val + novel transfer + retention).

Source:
  - D:/aleph-11b-eval/phase1_100m/packs/stage1_v4_s2_replay20_math25_67m (train + in-dist val + 3 novel transfer families)
  - D:/aleph-11b-eval/phase1_100m/packs/stage1_v4_s3_replay20_math25_100m (retention lane: old_cleared_cooldown)

Strict lane separation (zero cross-lane contamination because we only select pure/disjoint packs):
  - EXCLUDED from train (NOVEL ZERO-SHOT TRANSFER families):
      new_toucan_tool, new_openreasoning_tool, new_synthetic2_other
  - EXCLUDED from train (RETENTION lane):
      old_cleared_cooldown
  - TRAIN families (pure packs only):
      new_numinamath15, new_opencoder_edu, new_am_chat, new_am_if,
      new_openreasoning_science, new_openreasoning_code, new_synthetic2_math
  - IN-DIST SFT VAL: tail packs from train families (strictly disjoint pack_ids from 3M train!)
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

S2_DIR = Path(r"D:\aleph-11b-eval\phase1_100m\packs\stage1_v4_s2_replay20_math25_67m")
S3_DIR = Path(r"D:\aleph-11b-eval\phase1_100m\packs\stage1_v4_s3_replay20_math25_100m")
OUT_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\bg_nested_out\data")

NOVEL_FAMILIES = {"new_toucan_tool", "new_openreasoning_tool", "new_synthetic2_other"}
RETENTION_FAMILIES = {"old_cleared_cooldown"}
EXCLUDED_FROM_TRAIN = NOVEL_FAMILIES | RETENTION_FAMILIES


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s2_ids = np.load(S2_DIR / "input_ids.npy", mmap_mode="r")
    s2_msk = np.load(S2_DIR / "loss_mask.npy", mmap_mode="r")
    s2_idx = [json.loads(l) for l in (S2_DIR / "pack_index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    s3_ids = np.load(S3_DIR / "input_ids.npy", mmap_mode="r")
    s3_msk = np.load(S3_DIR / "loss_mask.npy", mmap_mode="r")
    s3_idx = [json.loads(l) for l in (S3_DIR / "pack_index.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Partition s2 packs cleanly
    pure_train_candidates = []
    novel_by_fam: dict[str, list[dict]] = {f: [] for f in sorted(NOVEL_FAMILIES)}

    for r in s2_idx:
        lanes = set(r["lanes"])
        if lanes.isdisjoint(EXCLUDED_FROM_TRAIN):
            pure_train_candidates.append(r)
        elif len(lanes) == 1:
            fam = next(iter(lanes))
            if fam in novel_by_fam:
                novel_by_fam[fam].append(r)

    print(f"Pure in-family candidates: {len(pure_train_candidates)}")
    for fam, rows in novel_by_fam.items():
        print(f"  Pure novel {fam}: {len(rows)} packs")

    # Save tail 64 pure in-family packs as disjoint in-dist sft_val (before picking 3M prefix)
    # Use deterministic tail slice with pack_id > 15000 if enough, else last 64
    train_pool = pure_train_candidates[:-64]
    val_pool = pure_train_candidates[-64:]

    # Build nested 3M train prefix (recording exact pack indices for 250K, 1M, 3M!)
    def count_sup_shifted(msk_arr, pid: int) -> int:
        return int(np.asarray(msk_arr[pid, 1:], dtype=np.int64).sum())

    train_sel = []
    train_sup = 0
    milestones = {}
    lane_toks: Counter[str] = Counter()
    for r in train_pool:
        pid = int(r["pack_id"])
        sup = count_sup_shifted(s2_msk, pid)
        if sup < 32:
            continue
        train_sel.append(pid)
        train_sup += sup
        for ln in r["lanes"]:
            lane_toks[ln] += sup / len(r["lanes"])
        for tag, tgt in (("250k", 250_000), ("1m", 1_000_000), ("3m", 3_000_000)):
            if tag not in milestones and train_sup >= tgt:
                milestones[tag] = {"n_packs": len(train_sel), "sup_tokens": train_sup}
        if train_sup >= 3_000_000:
            break

    assert "3m" in milestones, f"Could not reach 3M sup tokens; got {train_sup}"
    # Verify exact disjointness with sft_val
    val_sel = [int(r["pack_id"]) for r in val_pool]
    assert set(train_sel).isdisjoint(set(val_sel))

    # Select 24 pure novel packs per held-out novel family (if available)
    novel_sel = {}
    for fam, rows in novel_by_fam.items():
        # Prefer pure packs; if < 24 pure packs, record exact count and also allow mixed-novel-only? No, keep pure only for strictness!
        chosen = [int(r["pack_id"]) for r in rows[:24]]
        novel_sel[fam] = chosen

    # If any novel family has < 16 pure packs in s2, supplement from s3 pure packs (still 0 overlap with train!)
    for r in s3_idx:
        lanes = set(r["lanes"])
        if len(lanes) == 1:
            fam = next(iter(lanes))
            if fam in novel_sel and len(novel_sel[fam]) < 24:
                novel_sel.setdefault(f"{fam}_s3", []).append(int(r["pack_id"]))

    # Retention lane: 32 pure old_cleared_cooldown packs from s3
    ret_sel = [int(r["pack_id"]) for r in s3_idx if set(r["lanes"]) == {"old_cleared_cooldown"}][:32]

    # Materialize compact .npz files
    def dump_split(name: str, ids_src, msk_src, pids: list[int]) -> dict:
        if not pids:
            return {"n_packs": 0, "sup_tokens": 0, "sha256": None}
        ids_a = np.array(ids_src[pids], dtype=np.int32)
        msk_a = np.array(msk_src[pids], dtype=np.uint8)
        out_p = OUT_DIR / f"{name}.npz"
        np.savez_compressed(out_p, input_ids=ids_a, loss_mask=msk_a, pack_ids=np.array(pids, dtype=np.int32))
        sup = int(msk_a[:, 1:].sum())
        fwd = int(ids_a.size)
        sha = sha256_bytes(out_p.read_bytes())
        print(f"  wrote {name}.npz: {len(pids)} packs, {fwd:,} fwd, {sup:,} sup, sha={sha[:12]}")
        return {"n_packs": len(pids), "fwd_tokens": fwd, "sup_tokens": sup, "sha256": sha}

    receipt = {
        "schema": "bg_nested.exp1_data.v1",
        "sources": {"s2": str(S2_DIR), "s3": str(S3_DIR)},
        "excluded_from_train": sorted(EXCLUDED_FROM_TRAIN),
        "train_milestones": milestones,
        "train_lane_approx_sup_tokens": {k: int(round(v)) for k, v in lane_toks.most_common()},
        "splits": {},
    }
    receipt["splits"]["train_3m"] = dump_split("exp1_train_3m", s2_ids, s2_msk, train_sel)
    receipt["splits"]["sft_val_indist"] = dump_split("exp1_sft_val_indist", s2_ids, s2_msk, val_sel)
    receipt["splits"]["retention_cooldown"] = dump_split("exp1_retention_cooldown", s3_ids, s3_msk, ret_sel)
    for fam, pids in novel_sel.items():
        src_ids, src_msk = (s3_ids, s3_msk) if fam.endswith("_s3") else (s2_ids, s2_msk)
        receipt["splits"][f"novel_{fam}"] = dump_split(f"exp1_novel_{fam}", src_ids, src_msk, pids)

    # Also copy stage2_v3 val@91..100 for direct reconciliation with prior 0.0288 -> 0.0043 counterpoint
    s2v3_path = Path(r"D:\aleph-11b-eval\phase1_100m\stage2_v3\stage2_v3_anchor20_expanded_packed.jsonl")
    s2v3_val = [json.loads(l) for l in s2v3_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    s2v3_val = [r for r in s2v3_val if 91 <= int(r["step_idx"]) <= 100]
    val_out = OUT_DIR / "stage2_v3_val_91_100.jsonl"
    val_out.write_text("\n".join(json.dumps(r) for r in s2v3_val) + "\n", encoding="utf-8")
    receipt["splits"]["stage2_v3_val_91_100"] = {
        "n_rows": len(s2v3_val),
        "sup_tokens": sum(sum(r["loss_mask"][1:]) for r in s2v3_val),
        "sha256": sha256_bytes(val_out.read_bytes()),
    }

    (OUT_DIR / "exp1_data_manifest.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("DONE. Manifest:", OUT_DIR / "exp1_data_manifest.json")


if __name__ == "__main__":
    main()
