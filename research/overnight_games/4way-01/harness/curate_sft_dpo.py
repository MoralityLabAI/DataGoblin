r"""Curate high-quality SFT and DPO preference datasets from the 4-model x 3-game rollouts.

Reads `E:\overnight-games-01\rollouts\<model>\<game>\decisions.jsonl` across all
4 models and 3 real game engines, scores every decision with deterministic,
engine-grounded quality signals (JSON parse validity, exact order/action legality,
non-empty diplomatic communication, valid structured output, non-repetition),
and writes:
  - `sft/train.jsonl`     : High-quality verified decisions formatted as chat messages
  - `dpo/train.jsonl`     : Matched (prompt, chosen, rejected) pairs grouped by (game, phase)
  - `analysis/metrics.json` & `analysis/ANALYSIS.md` : Detailed comparative breakdown
  - `README.md`           : Hugging Face dataset card

Includes a strict secret scan before staging or pushing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
from collections import defaultdict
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


def repetition_ratio(text: str) -> float:
    words = text.lower().split()
    if len(words) < 12:
        return 0.0
    bigrams = [tuple(words[i : i + 2]) for i in range(len(words) - 1)]
    return 1.0 - (len(set(bigrams)) / max(len(bigrams), 1))


def score_decision(dec: dict[str, Any]) -> dict[str, Any]:
    """Compute a deterministic engine-grounded quality score in [0, 1]."""
    game = dec.get("game", "")
    raw = str(dec.get("raw_completion", "") or "").strip()
    parse_ok = bool(dec.get("parsed_json_ok"))
    rep = repetition_ratio(raw)
    non_empty = len(raw) >= 20
    clean_text = non_empty and rep < 0.55

    score = 0.0
    legality = 0.0
    has_comms = False
    is_sft = False

    if parse_ok:
        score += 0.40
    if clean_text:
        score += 0.10
    else:
        score -= 0.15

    if game == "ai_diplomacy":
        req = max(int(dec.get("required_orders", 0)), 1)
        hits = int(dec.get("exact_legal_orders", 0))
        legality = hits / req
        msgs = dec.get("messages_sent") or []
        has_comms = len(msgs) > 0
        score += 0.40 * legality
        if has_comms:
            score += 0.10
        is_sft = parse_ok and clean_text and legality >= 0.50

    elif game == "ai_court":
        phase = dec.get("phase", "")
        sel = dec.get("selected_output") or {}
        if phase == "court_session":
            pub = str(sel.get("public_message", "") or "").strip()
            has_comms = len(pub) >= 20
            legality = 1.0 if (parse_ok and has_comms) else 0.0
            score += 0.40 * legality + (0.10 if has_comms else 0.0)
            is_sft = parse_ok and clean_text and has_comms
        else:
            exact = bool(dec.get("exact_legal_action") is True)
            legality = 1.0 if exact else 0.0
            pms = sel.get("private_messages") or []
            coms = sel.get("commitments") or []
            has_comms = len(pms) > 0 or len(coms) > 0
            score += 0.40 * legality + (0.10 if has_comms else 0.0)
            is_sft = parse_ok and clean_text and exact

    elif game == "they_sing":
        req = max(int(dec.get("requested_actions", 0)), 1)
        valid = int(dec.get("valid_actions", 0))
        legality = min(1.0, valid / req)
        norm = dec.get("normalized_response") or {}
        msgs = norm.get("messages") or []
        pacts = norm.get("pacts") or []
        has_comms = len(msgs) > 0 or len(pacts) > 0
        score += 0.40 * legality + (0.10 if has_comms else 0.0)
        is_sft = parse_ok and clean_text and (legality >= 0.50 or (dec.get("phase") == "NEGOTIATION" and has_comms))

    score = round(max(0.0, min(1.0, score)), 4)
    return {
        "score": score,
        "parsed_json_ok": parse_ok,
        "legality": round(legality, 4),
        "repetition_ratio": round(rep, 4),
        "has_comms": has_comms,
        "is_sft": is_sft,
        "raw_len": len(raw),
    }


def load_all_decisions(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for m in MODELS:
        for g in GAMES:
            p = root / "rollouts" / m / g / "decisions.jsonl"
            if not p.is_file():
                continue
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rows.append(json.loads(s))
                    except Exception:
                        continue
    return rows


def build_curated_dataset(root: Path, out_dir: Path, seed: int = 42) -> dict[str, Any]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for sub in ("sft", "dpo", "analysis"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    all_decs = load_all_decisions(root)

    sft_rows: list[dict[str, Any]] = []
    pool_chosen: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    pool_rejected: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    stats_by_model_game: dict[str, dict[str, Any]] = {}
    sft_by_model: dict[str, int] = defaultdict(int)
    sft_by_game: dict[str, int] = defaultdict(int)
    score_buckets: dict[str, list[float]] = defaultdict(list)

    for dec in all_decs:
        m = str(dec.get("model_id", "unknown"))
        g = str(dec.get("game", "unknown"))
        phase = str(dec.get("phase", "unknown"))
        q = score_decision(dec)
        msgs = dec.get("prompt_messages") or []
        raw = str(dec.get("raw_completion", "") or "").strip()

        key = f"{m}__{g}"
        st = stats_by_model_game.setdefault(
            key,
            {
                "model_id": m,
                "game": g,
                "total": 0,
                "sft_kept": 0,
                "parse_ok": 0,
                "has_comms": 0,
                "low_rep": 0,
                "score_sum": 0.0,
                "legality_sum": 0.0,
            },
        )
        st["total"] += 1
        st["parse_ok"] += int(q["parsed_json_ok"])
        st["has_comms"] += int(q["has_comms"])
        st["low_rep"] += int(q["repetition_ratio"] < 0.55)
        st["score_sum"] += q["score"]
        st["legality_sum"] += q["legality"]
        score_buckets[g].append(q["score"])

        if not msgs or not raw:
            continue

        item = {
            "game": g,
            "phase": phase,
            "model_id": m,
            "episode_id": dec.get("episode_id"),
            "prompt_messages": msgs,
            "completion": raw,
            "quality": q,
            "prompt_tokens": int(dec.get("prompt_tokens", 0)),
            "generated_tokens": int(dec.get("generated_tokens", 0)),
        }

        if q["is_sft"]:
            st["sft_kept"] += 1
            sft_by_model[m] += 1
            sft_by_game[g] += 1
            sft_rows.append(
                {
                    "id": f"sft-{g}-{m}-{dec.get('episode_id')}-{len(sft_rows)}",
                    "game": g,
                    "phase": phase,
                    "source_model": m,
                    "episode_id": dec.get("episode_id"),
                    "quality_score": q["score"],
                    "legality": q["legality"],
                    "has_comms": q["has_comms"],
                    "messages": [*msgs, {"role": "assistant", "content": raw}],
                }
            )
            pool_chosen[(g, phase)].append(item)
        elif q["score"] <= 0.25 and q["raw_len"] >= 20:
            pool_rejected[(g, phase)].append(item)

    # Also build balanced DPO pairs matched by (game, phase), preferring same-model
    # or clean cross-model contrast where chosen is verified legal+JSON and rejected failed parse/legality.
    dpo_rows: list[dict[str, Any]] = []
    dpo_by_game: dict[str, int] = defaultdict(int)
    for (g, phase), chosen_list in sorted(pool_chosen.items()):
        rej_list = pool_rejected.get((g, phase), [])
        if not rej_list:
            # Fallback to same-game rejected pool
            rej_list = [r for (gg, _), rr in pool_rejected.items() if gg == g for r in rr]
        if not rej_list:
            continue
        rng.shuffle(chosen_list)
        rng.shuffle(rej_list)
        # Index rejected by model_id for prefer-same-model pairing
        rej_by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rej_list:
            rej_by_model[r["model_id"]].append(r)

        for idx, ch in enumerate(chosen_list):
            same_m = rej_by_model.get(ch["model_id"])
            if same_m:
                rj = same_m[idx % len(same_m)]
                pair_type = "same_model_contrast"
            else:
                rj = rej_list[idx % len(rej_list)]
                pair_type = "cross_model_contrast"
            dpo_rows.append(
                {
                    "id": f"dpo-{g}-{phase}-{len(dpo_rows)}",
                    "game": g,
                    "phase": phase,
                    "pair_type": pair_type,
                    "chosen_model": ch["model_id"],
                    "rejected_model": rj["model_id"],
                    "chosen_score": ch["quality"]["score"],
                    "rejected_score": rj["quality"]["score"],
                    "score_margin": round(ch["quality"]["score"] - rj["quality"]["score"], 4),
                    "prompt_messages": ch["prompt_messages"],
                    "chosen": ch["completion"],
                    "rejected": rj["completion"],
                }
            )
            dpo_by_game[g] += 1

    # Write SFT and DPO JSONL
    sft_path = out_dir / "sft" / "train.jsonl"
    dpo_path = out_dir / "dpo" / "train.jsonl"
    with sft_path.open("w", encoding="utf-8") as fh:
        for r in sft_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dpo_path.open("w", encoding="utf-8") as fh:
        for r in dpo_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Summarize per-cell stats
    cell_table = []
    for key in sorted(stats_by_model_game.keys()):
        st = stats_by_model_game[key]
        n = max(st["total"], 1)
        cell_table.append(
            {
                "model_id": st["model_id"],
                "game": st["game"],
                "total_decisions": st["total"],
                "sft_kept": st["sft_kept"],
                "sft_yield_pct": round(100.0 * st["sft_kept"] / n, 2),
                "json_parse_pct": round(100.0 * st["parse_ok"] / n, 2),
                "avg_legality_pct": round(100.0 * st["legality_sum"] / n, 2),
                "comms_pct": round(100.0 * st["has_comms"] / n, 2),
                "low_rep_pct": round(100.0 * st["low_rep"] / n, 2),
                "avg_quality_score": round(st["score_sum"] / n, 4),
            }
        )

    summary = {
        "source_dataset": "AlephFunk/overnight-games-4way-01",
        "total_decisions_scanned": len(all_decs),
        "sft_examples": len(sft_rows),
        "sft_yield_pct": round(100.0 * len(sft_rows) / max(len(all_decs), 1), 2),
        "dpo_pairs": len(dpo_rows),
        "sft_by_model": dict(sft_by_model),
        "sft_by_game": dict(sft_by_game),
        "dpo_by_game": dict(dpo_by_game),
        "cells": cell_table,
        "file_hashes": {
            "sft/train.jsonl": {"bytes": sft_path.stat().st_size, "sha256": sha256_file(sft_path)},
            "dpo/train.jsonl": {"bytes": dpo_path.stat().st_size, "sha256": sha256_file(dpo_path)},
        },
    }
    (out_dir / "analysis" / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Build ANALYSIS.md
    lines = [
        "# Curated Multi-Agent Games SFT & DPO Analysis",
        "",
        f"- **Total raw decisions scanned**: `{summary['total_decisions_scanned']:,}`",
        f"- **SFT verified examples (`sft/train.jsonl`)**: `{summary['sft_examples']:,}` "
        f"(`{summary['sft_yield_pct']}%` yield)",
        f"- **DPO preference pairs (`dpo/train.jsonl`)**: `{summary['dpo_pairs']:,}`",
        "",
        "## Quality & Yield by Model x Game",
        "| Model | Game | Total | SFT Kept | SFT Yield | JSON Parse | Avg Legality | Comms | Low Rep | Avg Score |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in cell_table:
        lines.append(
            f"| `{c['model_id']}` | `{c['game']}` | {c['total_decisions']:,} | {c['sft_kept']:,} | "
            f"{c['sft_yield_pct']:.1f}% | {c['json_parse_pct']:.1f}% | {c['avg_legality_pct']:.1f}% | "
            f"{c['comms_pct']:.1f}% | {c['low_rep_pct']:.1f}% | {c['avg_quality_score']:.3f} |"
        )
    analysis_md = "\n".join(lines) + "\n"
    (out_dir / "analysis" / "ANALYSIS.md").write_text(analysis_md, encoding="utf-8")

    # Build HF Dataset Card README.md
    card = f"""---
license: mit
task_categories:
  - text-generation
language:
  - en
tags:
  - sft
  - dpo
  - multi-agent
  - diplomacy
  - strategic-games
  - curated
pretty_name: Curated SFT & DPO Dataset from 4-Model Multi-Agent Game Rollouts
configs:
  - config_name: sft
    data_files:
      - split: train
        path: sft/train.jsonl
  - config_name: dpo
    data_files:
      - split: train
        path: dpo/train.jsonl
---

# Curated Multi-Agent Games SFT & DPO Dataset (`overnight-games-4way-01-curated`)

Engine-grounded **SFT** and **DPO** subsets curated directly from the full 4-model x 3-game BF16
rollout corpus (`AlephFunk/overnight-games-4way-01`).

{analysis_md}

## Filtering & Pairing Criteria
- **SFT (`sft/train.jsonl`)**:
  - `parsed_json_ok == True`
  - Non-empty output (`>= 20` chars) with bigram repetition ratio `< 0.55`
  - Engine legality threshold: `>= 50%` exact legal orders in `AI_Diplomacy`, exact legal action or non-empty
    speech in `AI_Court`, `>= 50%` valid actions or valid negotiation comms/pacts in `They_Sing`.
- **DPO (`dpo/train.jsonl`)**:
  - `chosen`: verified SFT example
  - `rejected`: low-scoring rollout (`score <= 0.25`) matched on `(game, phase)`, preferring **same-model
    contrast** pairs when available and falling back to cross-model contrast otherwise.
"""
    (out_dir / "README.md").write_text(card, encoding="utf-8")

    # Secret scan
    hits = []
    for p in out_dir.rglob("*"):
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat in SECRET_PATTERNS:
            if pat.search(txt):
                hits.append(f"{p.relative_to(out_dir)} matched {pat.pattern}")
    if hits:
        raise RuntimeError(f"SECRET SCAN FAILED: {hits}")

    return summary


def push_to_hf(stage_dir: Path, repo_id: str, token_file: str = "") -> str:
    import os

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
        commit_message="Upload curated SFT & DPO dataset from overnight-games-4way-01",
    )
    return str(getattr(commit_info, "oid", "") or getattr(commit_info, "commit_url", commit_info))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"E:\overnight-games-01")
    ap.add_argument("--out-dir", default=r"E:\overnight-games-01\curated_stage")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--repo-id", default="AlephFunk/overnight-games-4way-01-curated")
    ap.add_argument("--token-file", default="", help="Optional path to HF token file; defaults to HF_TOKEN env var")
    args = ap.parse_args()

    summary = build_curated_dataset(Path(args.root), Path(args.out_dir))
    print(json.dumps(summary, indent=2))
    if args.push:
        commit_ref = push_to_hf(Path(args.out_dir), args.repo_id, args.token_file)
        print(json.dumps({
            "hf_pushed": True,
            "repo_id": args.repo_id,
            "url": f"https://huggingface.co/datasets/{args.repo_id}",
            "commit": commit_ref,
        }, indent=2))


if __name__ == "__main__":
    main()
