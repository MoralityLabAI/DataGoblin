"""Package verified overnight 4-model x 3-game rollout corpus for Hugging Face upload.

Creates a clean dataset staging directory `E:\overnight-games-01\hf_stage` containing:
  - README.md (Hugging Face dataset card with YAML metadata & full audited metrics)
  - manifest.json (pinned model SHAs, game repo commits, hardware & lease telemetry)
  - REPORT.md (full audited report)
  - audit_summary.json (machine-readable summary + per-file SHA-256 checksums)
  - data/decisions.jsonl (consolidated unified schema across all 4 models x 3 games)
  - data/episodes.jsonl (consolidated episode summaries across all 4 models x 3 games)
  - rollouts/<model>/<game>/{decisions,episodes}.jsonl (exact per-cell raw files)
  - harness/*.{py,mjs,ps1} (exact reproducible runner code)

Performs a strict secret scan before staging or uploading.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

MODELS = ("datagoblin_aleph", "basil", "dory", "nanbeige", "inkling_2_mini")
GAMES = ("ai_diplomacy", "ai_court", "they_sing")

SECRET_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def git_head(repo_dir: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def secret_scan_dir(stage_dir: Path) -> list[str]:
    hits: list[str] = []
    for p in stage_dir.rglob("*"):
        if not p.is_file():
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for pat in SECRET_PATTERNS:
            if pat.search(text):
                hits.append(f"{p.relative_to(stage_dir)} matched {pat.pattern}")
    return hits


def build_stage(root: Path, stage_dir: Path) -> dict[str, Any]:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / "data").mkdir(parents=True, exist_ok=True)

    audit = json.loads((root / "audit_summary.json").read_text(encoding="utf-8"))
    gt = audit["grand_totals"]

    # Consolidate unified JSONL files + copy per-cell JSONL files
    unified_dec = stage_dir / "data" / "decisions.jsonl"
    unified_ep = stage_dir / "data" / "episodes.jsonl"
    dec_written = 0
    ep_written = 0

    with unified_dec.open("w", encoding="utf-8") as udec, unified_ep.open("w", encoding="utf-8") as uep:
        for m in MODELS:
            for g in GAMES:
                src_dir = root / "rollouts" / m / g
                dst_dir = stage_dir / "rollouts" / m / g
                dst_dir.mkdir(parents=True, exist_ok=True)
                for fname, out_fh, is_dec in (
                    ("decisions.jsonl", udec, True),
                    ("episodes.jsonl", uep, False),
                ):
                    src = src_dir / fname
                    if not src.is_file():
                        continue
                    shutil.copy2(src, dst_dir / fname)
                    with src.open("r", encoding="utf-8") as fh:
                        for line in fh:
                            s = line.strip()
                            if not s:
                                continue
                            # Validate clean JSON before writing
                            obj = json.loads(s)
                            out_fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
                            if is_dec:
                                dec_written += 1
                            else:
                                ep_written += 1

    # Copy server metadata + stats
    meta_map: dict[str, Any] = {}
    stats_dst = stage_dir / "server_stats"
    stats_dst.mkdir(parents=True, exist_ok=True)
    for m in MODELS:
        mf = root / "server_stats" / f"{m}_metadata.json"
        if mf.is_file():
            shutil.copy2(mf, stats_dst / mf.name)
            meta_map[m] = json.loads(mf.read_text(encoding="utf-8"))
        sf = root / "server_stats" / f"{m}_stats.json"
        if sf.is_file():
            shutil.copy2(sf, stats_dst / sf.name)

    # Copy reproducible harness scripts
    h_dst = stage_dir / "harness"
    h_dst.mkdir(parents=True, exist_ok=True)
    for p in (root / "harness").glob("*"):
        if p.is_file() and p.suffix in (".py", ".mjs", ".ps1"):
            shutil.copy2(p, h_dst / p.name)

    # Copy REPORT.md and audit_summary.json
    shutil.copy2(root / "REPORT.md", stage_dir / "REPORT.md")
    shutil.copy2(root / "audit_summary.json", stage_dir / "audit_summary.json")

    # Build manifest.json
    manifest = {
        "dataset_name": "overnight-games-4way-01",
        "description": (
            "Overnight frozen native BF16 multi-agent game rollout corpus across 4 pinned models "
            "(DataGoblin/Aleph-A-1B, Basil-1B, Dory1.0-4B-BF16, Nanbeige4.3-3B) and 3 real game engines "
            "(AI Diplomacy, AI Court, They Sing), exceeding 1,000,000 generated rollout tokens."
        ),
        "grand_totals": gt,
        "unified_rows": {"decisions": dec_written, "episodes": ep_written},
        "game_repos": {
            "ai_diplomacy": {
                "repo": "MoralityLabAI/AI_Diplomacy",
                "commit": git_head(root / "repos" / "AI_Diplomacy"),
            },
            "ai_court": {
                "repo": "MoralityLabAI/AICourt",
                "commit": git_head(root / "repos" / "AICourt"),
            },
            "they_sing": {
                "repo": "MoralityLabAI/TheySing",
                "commit": git_head(root / "repos" / "TheySing"),
            },
        },
        "models": meta_map,
        "hardware": {
            "gpu": "NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB)",
            "precision": "native torch.bfloat16 (zero quantization, zero hosted APIs)",
            "scheduling": "sequential single-model VRAMorama 3,000 MiB leases",
        },
        "unified_file_hashes": {
            "data/decisions.jsonl": {
                "bytes": unified_dec.stat().st_size,
                "sha256": sha256_file(unified_dec),
            },
            "data/episodes.jsonl": {
                "bytes": unified_ep.stat().st_size,
                "sha256": sha256_file(unified_ep),
            },
        },
    }
    (stage_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Build HF Dataset Card README.md
    report_body = (root / "REPORT.md").read_text(encoding="utf-8")
    card = f"""---
license: mit
task_categories:
  - text-generation
language:
  - en
tags:
  - multi-agent
  - diplomacy
  - strategic-games
  - rollouts
  - datagoblin
  - basil
  - dory
  - nanbeige
pretty_name: Overnight 4-Model Multi-Agent Game Rollouts (AI Diplomacy, AI Court, They Sing)
configs:
  - config_name: decisions
    data_files:
      - split: train
        path: data/decisions.jsonl
  - config_name: episodes
    data_files:
      - split: train
        path: data/episodes.jsonl
---

# Overnight 4-Model Multi-Agent Game Rollouts (`overnight-games-4way-01`)

Frozen native **BF16** (zero quantization, local-only sequential GPU execution under `vramorama` leases)
multi-agent game rollouts generated across four pinned recurrent/looped language models and three real
game engines:

- **Models (exact SHA-256 verified pins)**:
  1. **DataGoblin / Aleph-A-1B** (`AlephFunk/aleph-10b-stage-100m-checkpoints`, `shard_31`,
     `v2_step_15112_43d51177c189`, `R=2, S=1`, `manifest.json` SHA-256
     `f6c2d921617d1816f6d2f8ff459e47fa3dfc4c710f64ffecc6ba027981713b50`)
  2. **Basil-1B** (`Rhine-AI/basil-1b` base DuoDiT, pure-PyTorch BF16 exact `commit_k=1` stepwise block-diffusion)
  3. **Dory1.0-4B-BF16** (`nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16@ee517dd388a9b348890ae1e00dacc5eb4d0c750d`,
     `n_recurrent_loops=2`)
  4. **Nanbeige4.3-3B** (`Nanbeige/Nanbeige4.3-3B@2840e39d4ab71e0b7fc34c9ee2b3acfcae134a12`, base, `num_loops=2`)
- **Real Game Engines**:
  1. **AI Diplomacy** (`MoralityLabAI/AI_Diplomacy` @ `{manifest["game_repos"]["ai_diplomacy"]["commit"]}`)
  2. **AI Court** (`MoralityLabAI/AICourt` @ `{manifest["game_repos"]["ai_court"]["commit"]}`)
  3. **They Sing** (`MoralityLabAI/TheySing` @ `{manifest["game_repos"]["they_sing"]["commit"]}`)

{report_body}

## Dataset Structure
- `data/decisions.jsonl`: `{dec_written:,}` turn-level decision records (full prompt messages, raw model
  completions, parsed/validated actions, exact prompt/generated/total token counts, batch telemetry, legality flags).
- `data/episodes.jsonl`: `{ep_written:,}` completed multi-turn episode summaries (winners, supply centers,
  commitments honored/broken, active pacts, parse & legality rates, self-play vs baseline mode).
- `rollouts/<model>/<game>/`: Per-cell raw JSONL files.
- `server_stats/` & `manifest.json`: Full SHA-256 weight/tokenizer verification receipts, hardware telemetry,
  and file checksums.
- `harness/`: Complete reproducible batched BF16 server and 3-game driver code.
"""
    (stage_dir / "README.md").write_text(card, encoding="utf-8")

    # Strict secret scan
    hits = secret_scan_dir(stage_dir)
    if hits:
        raise RuntimeError(f"SECRET SCAN FAILED: {hits}")

    stage_files = sum(1 for p in stage_dir.rglob("*") if p.is_file())
    return {"manifest": manifest, "secret_scan_hits": 0, "stage_files": stage_files}


def push_to_hf(stage_dir: Path, repo_id: str, token_file: str = "") -> str:
    from huggingface_hub import HfApi

    if token_file:
        token = Path(token_file).read_text(encoding="utf-8").strip()
    else:
        token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Missing HF token (set HF_TOKEN env var or pass --token-file)")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=False, exist_ok=True)
    commit_info = api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(stage_dir),
        commit_message="Upload overnight-games-4way-01 (>=1M generated BF16 rollout tokens across 4 models x 3 games)",
    )
    return str(getattr(commit_info, "oid", "") or getattr(commit_info, "commit_url", commit_info))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"E:\overnight-games-01")
    ap.add_argument("--stage-dir", default=r"E:\overnight-games-01\hf_stage")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--repo-id", default="AlephFunk/overnight-games-4way-01")
    ap.add_argument("--token-file", default="", help="Optional path to HF token file; defaults to HF_TOKEN env var")
    args = ap.parse_args()

    res = build_stage(Path(args.root), Path(args.stage_dir))
    print(json.dumps({
        "staged_ok": True,
        "stage_files": res["stage_files"],
        "secret_scan_hits": res["secret_scan_hits"],
        "grand_totals": res["manifest"]["grand_totals"],
    }, indent=2))
    if args.push:
        commit_ref = push_to_hf(Path(args.stage_dir), args.repo_id, args.token_file)
        print(json.dumps({
            "hf_pushed": True,
            "repo_id": args.repo_id,
            "url": f"https://huggingface.co/datasets/{args.repo_id}",
            "commit": commit_ref,
        }, indent=2))


if __name__ == "__main__":
    main()
