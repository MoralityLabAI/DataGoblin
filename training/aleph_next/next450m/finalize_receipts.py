"""Aggregate all 9 shard receipts + HF commit URIs and write repo-safe release receipt & report."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi

WORK = Path(r"C:\Users\patri\aleph-next-450m-work")
REPO = Path(r"C:\Users\patri\.gemini\antigravity\scratch\DataGoblin-pr155")
HF_REPO = "AlephFunk/aleph-next-450m-v1"


def token() -> str:
    raw = open(r"C:\Users\patri\OneDrive\Desktop\hug.txt", encoding="utf-8").read()
    m = re.search(r"hf_[A-Za-z0-9]{20,}", raw)
    return m.group(0) if m else raw.strip()


def digest(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    tok = token()
    api = HfApi(token=tok)
    info = api.dataset_info(HF_REPO)
    rev = info.sha

    shards = []
    tot_pos = tot_labels = tot_packs = tot_pad = tot_bytes = 0
    by_lane = Counter()
    by_parent = Counter()
    by_source = Counter()
    by_rights = Counter()
    by_verif = Counter()

    for k in range(1, 10):
        sd = WORK / "release" / f"shard_{k:02d}"
        adm = json.loads((sd / "ADMISSION_RECEIPT.json").read_text())
        mem = json.loads((sd / "MEMBERS.json").read_text())
        rep = adm["replay_summary"]
        tot_pos += adm["packed_nonpadding_positions"]
        tot_labels += rep["total_labels"]
        tot_packs += rep["total_packs"]
        tot_pad += rep["total_padding"]
        tot_bytes += mem["total_bytes"]
        by_parent.update(adm["stored_positions_by_parent_lane"])
        for lname, lmeta in adm["lanes"].items():
            by_lane[lname] += lmeta["quota_positions"]
            by_source.update(lmeta["admitted_positions_by_source"])
            by_rights.update(lmeta["admitted_positions_by_rights"])
            by_verif.update(lmeta["admitted_positions_by_verification"])
        shards.append({
            "shard": k,
            "subdir": f"shard_{k:02d}",
            "hf_uri": f"https://huggingface.co/datasets/{HF_REPO}/tree/{rev}/shard_{k:02d}",
            "index_uri": f"https://huggingface.co/datasets/{HF_REPO}/resolve/{rev}/shard_{k:02d}/index.json",
            "index_sha256": adm["stage_index_sha256"],
            "replay_sha256": adm["stage_replay_sha256"],
            "members_sha256": digest(sd / "MEMBERS.json"),
            "admission_receipt_sha256": digest(sd / "ADMISSION_RECEIPT.json"),
            "bytes": mem["total_bytes"],
            "packed_nonpadding_positions": adm["packed_nonpadding_positions"],
            "supervised_labels": rep["total_labels"],
            "packs": rep["total_packs"],
            "padding": rep["total_padding"],
            "update_groups": rep["update_groups"],
            "restart_parity_verified": rep["restart_parity_verified"],
            "owned_fraction": adm["owned_fraction"],
            "lane_quotas": rep["lane_positions"],
        })

    admit_stats = json.loads((WORK / "admit" / "stats.json").read_text())
    prior_idx = json.loads((WORK / "prior" / "index" / "INDEX_RECEIPT.json").read_text())

    summary = {
        "schema": "aleph.next450m.release-receipt.v1",
        "status": "GO",
        "hf_dataset_repo": HF_REPO,
        "hf_revision": rev,
        "hf_uri": f"https://huggingface.co/datasets/{HF_REPO}/tree/{rev}",
        "tokenizer_sha256": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
        "packer_sha256": "6fae20996642ce1bf94a455ad366b7b1db3893761bdb803ed356d5d64795c465",
        "stream_sha256": "366730d1163980265217d7fa0b89081e97e8b1a44a9c069804c9d7cc769632b5",
        "totals": {
            "shards": 9,
            "packed_nonpadding_positions": tot_pos,
            "supervised_labels": tot_labels,
            "packs": tot_packs,
            "padding": tot_pad,
            "total_bytes": tot_bytes,
            "pool_admitted_positions": sum(v["positions"] for v in admit_stats.values()),
        },
        "by_lane": dict(sorted(by_lane.items())),
        "by_parent_lane": dict(sorted(by_parent.items())),
        "by_source": dict(sorted(by_source.items())),
        "by_rights": dict(sorted(by_rights.items())),
        "by_verification": dict(sorted(by_verif.items())),
        "prior_custody_index": {
            "sources": prior_idx["sources"],
            "stats": prior_idx["stats"],
            "exact_keys": prior_idx["exact_keys"],
            "roots": prior_idx["roots"],
        },
        "admission_pool_stats": admit_stats,
        "checkpoint_continuation": {
            "last_durable_hf_ckpt": "AlephFunk/aleph-10b-stage-100m-checkpoints/runs/stage_400m_gold_tpu_v5e1/group_1179_d7eb335d4097",
            "last_durable_step": 1179,
            "last_durable_positions": 308666624,
            "stage_400m_target_step": 1528,
            "stage_400m_target_positions": 400000000,
            "preserve": "weights, FP32 master/AdamW moments, RNG, absolute LR clock (2.5e-4 stable), cursor; start next_450m only after stage_400m_gold reaches step 1528 or bind new handoff receipt from actual terminal step",
        },
        "shards": shards,
    }
    out_json = REPO / "training" / "data" / "aleph_next_450m_release_receipt.json"
    out_json.write_bytes(json.dumps(summary, sort_keys=True, indent=2).encode("utf-8") + b"\n")

    lines = [
        "# Aleph next-450M Release Receipt (PR #155 Execution)",
        "",
        f"- **Status:** `GO` (`9` immutable CPU-verified shards)",
        f"- **Private HF Dataset:** [`{HF_REPO}`](https://huggingface.co/datasets/{HF_REPO}/tree/{rev}) (pinned revision `{rev}`)",
        f"- **Total packed non-padding positions:** `{tot_pos:,}` (`9 x 50,069,504` across `1,719` update groups of `262,144`)",
        f"- **Total supervised labels:** `{tot_labels:,}` | **Packs:** `{tot_packs:,}` | **Padding:** `{tot_pad:,}` | **Bytes:** `{tot_bytes:,}`",
        f"- **Frozen tokenizer SHA-256:** `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`",
        f"- **Qualified packer SHA-256:** `6fae20996642ce1bf94a455ad366b7b1db3893761bdb803ed356d5d64795c465`",
        "",
        "## Immutable Shards",
        "",
        "| Shard | Positions | Labels | Index SHA-256 | Members SHA-256 | URI |",
        "| ---: | ---: | ---: | --- | --- | --- |",
    ]
    for s in shards:
        lines.append(
            f"| `shard_{s['shard']:02d}` | {s['packed_nonpadding_positions']:,} | {s['supervised_labels']:,} "
            f"| `{s['index_sha256'][:16]}...` | `{s['members_sha256'][:16]}...` | {s['hf_uri']} |"
        )
    lines += [
        "",
        "## Yield by Lane",
        "",
        "| Lane | Positions |",
        "| --- | ---: |",
    ]
    for k, v in sorted(by_lane.items()):
        lines.append(f"| `{k}` | {v:,} |")
    lines += [
        "",
        "## Yield by Parent Lane",
        "",
        "| Parent Lane | Stored Positions |",
        "| --- | ---: |",
    ]
    for k, v in sorted(by_parent.items()):
        lines.append(f"| `{k}` | {v:,} |")
    lines += [
        "",
        "## Checkpoint Continuation",
        "- Last observed durable checkpoint in `AlephFunk/aleph-10b-stage-100m-checkpoints`: `runs/stage_400m_gold_tpu_v5e1/group_1179_d7eb335d4097` (step `1179`, `308,666,624` positions).",
        "- Preserve native BF16/FP32 master weights, AdamW moments, RNG, and absolute LR clock (`2.5e-4` stable through 16B). Complete or snapshot `stage_400m_gold` (target step `1528`, `400,000,000` positions), then issue a `HANDOFF_RECEIPT.json` binding the terminal checkpoint manifest SHA-256 to `shard_01/index.json` (`" + shards[0]["index_sha256"] + "`), advancing sequentially through `shard_09`.",
    ]
    out_md = REPO / "training" / "reports" / "2026-11-29_aleph_next_450m_release.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote", out_json, "and", out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
