"""Deterministic CPU corpus intake, packing, and 1,145-group replay for Aleph Stage-2 (300M Gold).

Builds an immutable 300,000,000-new-position train-only release (100M -> 400M) plus a
strictly disjoint Gold Research-Taste development panel from the 4 deduplicated AlephFunk
Gold Research-Taste Hugging Face repos using the frozen SmolLM2 tokenizer
(SHA-256 ``9ca9acdd...``) and ``aleph.packed-stream.v1``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPO_ROOT = next(
    (parent for parent in (HERE, *HERE.parents) if (parent / "training" / "aleph_next" / "candidate01").is_dir()),
    HERE.parent.parent,
)
TRAINING_ROOT = REPO_ROOT / "training"
ALEPH_NEXT = TRAINING_ROOT / "aleph_next"
for p in (str(HERE), str(TRAINING_ROOT / "aleph_rlt_placement"), str(ALEPH_NEXT / "candidate01")):
    if p not in sys.path:
        sys.path.insert(0, p)

from intake_stage100m import (  # noqa: E402
    RE_SECRET,
    LaneStoreWriter,
    NormalizedDoc,
    build_members_ledger,
    dedup_keys,
    sha16,
    sha24,
)
from production import TOKENIZER_SHA256, digest, load_tokenizer  # noqa: E402
from stream import STAGE_INDEX_SCHEMA, replay_stage_release  # noqa: E402

ADMISSION_RECEIPT_SCHEMA = "aleph.stage400m-gold.admission-receipt.v1"

RE_HARD_CONTAM = re.compile(r"(?i)\b(?:DataGoblin|Research\s+Verifiers\s+v2|Jinn/Beast|MTR-02[A-I]|GoblinBench)\b")

GOLD_REPOS: dict[str, dict[str, str]] = {
    "research_taste_gold": {
        "repo": "AlephFunk/research-taste-gold-curated",
        "license_note": (
            "curated frontier reasoning traces (Fable 5 + Opus + Sonnet + Codex 5.5; rights tracked)"
        ),
    },
    "teichai_frontier_gold": {
        "repo": "AlephFunk/teichai-frontier-research-taste-gold",
        "license_note": "18 TeichAI frontier reasoning datasets (rights provenance tracked)",
    },
    "open_swe_resolved": {
        "repo": "AlephFunk/open-swe-traces-resolved-research-taste",
        "license_note": "NVIDIA Open-SWE-Traces verified resolved==1 (permissive repo licenses)",
    },
    "openthoughts3_gold": {
        "repo": "AlephFunk/openthoughts3-research-taste-gold",
        "license_note": "OpenThoughts3-1.2M 6-shard research-taste gold (Apache-2.0 / open)",
    },
}


def split_for_gold_family(family: str) -> str:
    bucket = int(hashlib.sha256(f"aleph-stage400m-gold-split-v1:{family}".encode()).hexdigest()[:8], 16) % 100
    return "dev" if bucket < 5 else "train"


def screen_gold_text(text: str) -> str | None:
    if not text or len(text) < 100:
        return "too_short"
    if len(text) > 10_000_000:
        return "too_long"
    if "\x00" in text:
        return "null_bytes"
    if RE_SECRET.search(text):
        return "secret_pattern"
    if RE_HARD_CONTAM.search(text):
        return "benchmark_contamination"
    return None


DEFAULT_LANE_QUOTAS: dict[str, int] = {
    "research_taste_gold": 100_000_000,
    "teichai_frontier_gold": 66_000_000,
    "open_swe_resolved": 119_000_000,
    "openthoughts3_gold": 15_000_000,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True, help="Directory with downloaded 4 Gold HF repo subdirs")
    parser.add_argument(
        "--work-dir", type=Path, required=True, help="Clean output directory for stage_400m_gold + dev_panel_gold"
    )
    parser.add_argument("--tokenizer", type=Path, required=True, help="Path to frozen SmolLM2 tokenizer.json")
    parser.add_argument("--quotas-json", type=str, default=None, help="Optional JSON dict or path of exact lane quotas")
    parser.add_argument("--dev-cap-per-lane", type=int, default=500_000)
    parser.add_argument("--stage-start", type=int, default=100_000_000)
    parser.add_argument("--receipt-out", type=Path, default=None)
    args = parser.parse_args()

    t_start = time.monotonic()
    tok = load_tokenizer(args.tokenizer)
    print(
        f"[tokenizer] verified frozen SmolLM2 sha256={TOKENIZER_SHA256[:16]}... vocab={tok.get_vocab_size()}",
        flush=True,
    )

    if args.quotas_json is None:
        quotas = dict(DEFAULT_LANE_QUOTAS)
    elif Path(args.quotas_json).is_file():
        quotas = {k: int(v) for k, v in json.loads(Path(args.quotas_json).read_text(encoding="utf-8")).items()}
    else:
        quotas = {k: int(v) for k, v in json.loads(args.quotas_json).items()}
    total_new = sum(quotas.values())
    print(f"[quotas] total_new={total_new:,} lanes={quotas}", flush=True)

    work_dir = args.work_dir.resolve()
    release_dir = work_dir / "stage_400m_gold"
    dev_dir = work_dir / "dev_panel_gold"
    if release_dir.exists() or dev_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing {release_dir} or {dev_dir}")
    release_dir.mkdir(parents=True)
    dev_dir.mkdir(parents=True)

    seen_exact: set[str] = set()
    seen_near: set[str] = set()
    seen_roots: set[str] = set()
    seen_row_hashes: set[str] = set()

    lane_receipts: dict[str, Any] = {}
    index_lanes: dict[str, Any] = {}
    dev_index_lanes: dict[str, Any] = {}

    for lane in ("research_taste_gold", "teichai_frontier_gold", "open_swe_resolved", "openthoughts3_gold"):
        quota = quotas[lane]
        dev_cap = int(args.dev_cap_per_lane)
        print(f"\n=== Lane: {lane} (target train={quota:,} positions, dev_cap={dev_cap:,}) ===", flush=True)
        train_writer = LaneStoreWriter(release_dir / lane, lane, "train", args.tokenizer)
        dev_writer = LaneStoreWriter(dev_dir / lane, lane, "dev", args.tokenizer)

        lane_raw = args.raw_dir / lane
        pqs = sorted(lane_raw.rglob("*.parquet"))
        if not pqs:
            raise FileNotFoundError(f"no parquet files found under {lane_raw}")

        rej: Counter[str] = Counter()
        file_meta = []
        scanned = 0
        batch_docs: list[tuple[NormalizedDoc, str]] = []

        def _flush_batch(
            _batch: list[tuple[NormalizedDoc, str]] = batch_docs,
            _rej: Counter[str] = rej,
            _tw: LaneStoreWriter = train_writer,
            _dw: LaneStoreWriter = dev_writer,
            _quota: int = quota,
            _dev_cap: int = dev_cap,
        ) -> None:
            if not _batch:
                return
            encs = tok.encode_batch([d.text for d, _ in _batch], add_special_tokens=False)
            for (doc, sp), enc in zip(_batch, encs, strict=True):
                ids = enc.ids
                if len(ids) < 32:
                    _rej["too_few_tokens"] += 1
                    continue
                if sp == "train":
                    if _tw.total_positions >= _quota:
                        continue
                    _tw.add(doc, ids)
                else:
                    if _dw.total_positions >= _dev_cap:
                        continue
                    _dw.add(doc, ids)
            _batch.clear()

        for pf in pqs:
            fsha = digest(pf)
            file_meta.append({"file": pf.relative_to(lane_raw).as_posix(), "bytes": pf.stat().st_size, "sha256": fsha})
            pfile = pq.ParquetFile(pf)
            avail_cols = set(pfile.schema_arrow.names)
            want_cols = [
                c
                for c in (
                    "row_hash",
                    "text",
                    "first_source_dataset",
                    "source_collection",
                    "model_family",
                    "category",
                    "research_taste_score",
                    "has_thinking",
                    "repo",
                    "instance_id",
                    "license",
                    "source",
                    "domain",
                )
                if c in avail_cols
            ]
            for rg_batch in pfile.iter_batches(batch_size=512, columns=want_cols):
                data = rg_batch.to_pydict()
                n = len(data["text"])
                for i in range(n):
                    scanned += 1
                    text = str(data["text"][i] or "").strip()
                    reason = screen_gold_text(text)
                    if reason is not None:
                        rej[reason] += 1
                        continue
                    rh = str(data["row_hash"][i] or sha24(text))
                    if rh in seen_row_hashes:
                        rej["duplicate_row_hash"] += 1
                        continue
                    ex_key, near_key = dedup_keys(text)
                    if ex_key in seen_exact:
                        rej["exact_duplicate"] += 1
                        continue
                    if near_key in seen_near:
                        rej["near_duplicate"] += 1
                        continue

                    root_id = f"{lane}:{rh[:24]}"
                    if root_id in seen_roots:
                        rej["duplicate_root"] += 1
                        continue
                    if lane == "open_swe_resolved" and "repo" in data and data["repo"][i]:
                        fam_id = f"swe_repo:{sha16(str(data['repo'][i]))}"
                    else:
                        fam_id = f"{lane}_fam:{rh[:12]}"

                    sp = split_for_gold_family(fam_id)
                    if sp == "train" and train_writer.total_positions >= quota:
                        if dev_writer.total_positions >= dev_cap:
                            break
                        rej["train_quota_already_met"] += 1
                        continue
                    if sp == "dev" and dev_writer.total_positions >= dev_cap:
                        if train_writer.total_positions >= quota:
                            break
                        rej["dev_cap_already_met"] += 1
                        continue

                    seen_row_hashes.add(rh)
                    seen_roots.add(root_id)
                    seen_exact.add(ex_key)
                    seen_near.add(near_key)
                    attr = {
                        "repo": GOLD_REPOS[lane]["repo"],
                        "row_hash": rh,
                        "category": str(data["category"][i] or "") if "category" in data else "",
                        "research_taste_score": int(data["research_taste_score"][i] or 0)
                        if "research_taste_score" in data
                        else 0,
                        "has_thinking": bool(data["has_thinking"][i]) if "has_thinking" in data else False,
                        "source_detail": str(
                            (data.get("first_source_dataset") or data.get("repo") or data.get("source") or [""] * n)[i]
                            or ""
                        ),
                    }
                    batch_docs.append((NormalizedDoc(root=root_id, family=fam_id, text=text, attribution=attr), sp))
                    if len(batch_docs) >= 128:
                        _flush_batch()
                        if train_writer.total_positions >= quota and dev_writer.total_positions >= dev_cap:
                            break
                if train_writer.total_positions >= quota and dev_writer.total_positions >= dev_cap:
                    break
            _flush_batch()
            if train_writer.total_positions >= quota and dev_writer.total_positions >= dev_cap:
                break

        _, train_msha, train_stats = train_writer.finalize()
        _, dev_msha, dev_stats = dev_writer.finalize()
        print(
            f"  [{lane}] scanned={scanned:,} train={train_stats['admitted_positions']:,}/{quota:,} "
            f"({train_stats['records']:,} docs) dev={dev_stats['admitted_positions']:,} "
            f"({dev_stats['records']:,} docs) rej={dict(rej)}",
            flush=True,
        )
        if train_stats["admitted_positions"] < quota:
            raise RuntimeError(f"SHORTFALL in {lane}: admitted={train_stats['admitted_positions']:,} < quota={quota:,}")

        index_lanes[lane] = {
            "manifest_path": f"{lane}/manifest.json",
            "manifest_sha256": train_msha,
            "available_positions": train_stats["admitted_positions"],
            "available_labels": train_stats["admitted_labels"],
            "records": train_stats["records"],
            "families": train_stats["families"],
        }
        dev_index_lanes[lane] = {
            "manifest_path": f"{lane}/manifest.json",
            "manifest_sha256": dev_msha,
            "available_positions": dev_stats["admitted_positions"],
            "available_labels": dev_stats["admitted_labels"],
            "records": dev_stats["records"],
            "families": dev_stats["families"],
        }
        lane_receipts[lane] = {
            "repo": GOLD_REPOS[lane]["repo"],
            "license_note": GOLD_REPOS[lane]["license_note"],
            "quota_positions": quota,
            "files": file_meta,
            "rows_scanned": scanned,
            "rejections": dict(sorted(rej.items())),
            "train": train_stats,
            "dev": dev_stats,
        }

    stage_start = int(args.stage_start)
    stage_stop = stage_start + total_new
    index_obj = {
        "schema": STAGE_INDEX_SCHEMA,
        "split": "train",
        "stage_start_positions": stage_start,
        "stage_stop_positions": stage_stop,
        "stage_new_positions": total_new,
        "update_group_positions": 262_144,
        "context": 2048,
        "vocab_size": 49152,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "lane_quotas": quotas,
        "lanes": index_lanes,
    }
    index_raw = json.dumps(index_obj, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    (release_dir / "index.json").write_bytes(index_raw)
    index_sha = hashlib.sha256(index_raw).hexdigest()

    print(f"\n=== Running full detached CPU replay on {total_new:,} new positions ===", flush=True)
    t_rep = time.monotonic()
    replay = replay_stage_release(release_dir, index_sha)
    replay_raw = json.dumps(replay, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    (release_dir / "REPLAY.json").write_bytes(replay_raw)
    replay_sha = hashlib.sha256(replay_raw).hexdigest()
    print(
        f"[replay-ok] groups={replay['update_groups']} full={replay['full_groups']} "
        f"final={replay['final_group_positions']} labels={replay['total_labels']:,} "
        f"padding={replay['total_padding']:,} restart_verified={replay['restart_parity_verified']} "
        f"wall={time.monotonic() - t_rep:.1f}s",
        flush=True,
    )

    dev_index = {
        "schema": "aleph.stage400m-gold.dev-panel-index.v1",
        "split": "dev",
        "context": 2048,
        "vocab_size": 49152,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "lanes": dev_index_lanes,
    }
    dev_index_raw = json.dumps(dev_index, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    (dev_dir / "dev_index.json").write_bytes(dev_index_raw)
    dev_index_sha = hashlib.sha256(dev_index_raw).hexdigest()

    dev_members = build_members_ledger(dev_dir)
    (dev_dir / "MEMBERS.json").write_bytes(
        json.dumps(dev_members, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    )

    admission_receipt = {
        "schema": ADMISSION_RECEIPT_SCHEMA,
        "stage_start_positions": stage_start,
        "stage_stop_positions": stage_stop,
        "stage_new_positions": total_new,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "stage_index_sha256": index_sha,
        "stage_replay_sha256": replay_sha,
        "dev_panel_index_sha256": dev_index_sha,
        "max_presentations_per_root": 1,
        "wraparound_permitted": False,
        "replay_summary": {k: v for k, v in replay.items() if k != "steps"},
        "lanes": lane_receipts,
        "wall_seconds": round(time.monotonic() - t_start, 2),
    }
    receipt_raw = json.dumps(admission_receipt, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    (release_dir / "ADMISSION_RECEIPT.json").write_bytes(receipt_raw)

    members = build_members_ledger(release_dir)
    members_raw = json.dumps(members, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    (release_dir / "MEMBERS.json").write_bytes(members_raw)
    admission_receipt["members_ledger_sha256"] = hashlib.sha256(members_raw).hexdigest()
    admission_receipt["release_file_count"] = members["file_count"]
    admission_receipt["release_total_bytes"] = members["total_bytes"]
    admission_receipt["dev_panel_total_bytes"] = dev_members["total_bytes"]

    if args.receipt_out is not None:
        args.receipt_out.parent.mkdir(parents=True, exist_ok=True)
        args.receipt_out.write_bytes(
            json.dumps(admission_receipt, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
        )
    print(
        json.dumps(
            {
                "status": "OK",
                "index_sha256": index_sha,
                "replay_sha256": replay_sha,
                "dev_panel_index_sha256": dev_index_sha,
                "members_ledger_sha256": admission_receipt["members_ledger_sha256"],
                "release_total_bytes": members["total_bytes"],
                "dev_panel_total_bytes": dev_members["total_bytes"],
                "wall_seconds": admission_receipt["wall_seconds"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
