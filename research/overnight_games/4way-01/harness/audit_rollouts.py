r"""Audit, summarize, and verify all overnight multi-agent game rollouts.

Reads `E:\overnight-games-01\rollouts\<model>\<game>\{decisions,episodes}.jsonl`
plus server telemetry stats, verifies every JSONL line parses cleanly with zero
corruption, computes exact token counts (prompt_tokens, generated_tokens,
total_rollout_tokens) per model and per game, computes game-specific behavioral
& competitive metrics (order legality, JSON validity, Diplomacy supply centers,
AI Court commitments honored/broken & throne winners, They Sing pacts & node control),
and generates both `audit_summary.json` and `REPORT.md`.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
from typing import Any

MODELS = ("datagoblin_aleph", "basil", "nanbeige", "dory", "inkling_2_mini")
GAMES = ("ai_diplomacy", "ai_court", "they_sing")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    bad = 0
    if not path.is_file():
        return rows, bad
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except Exception:
                bad += 1
    return rows, bad


def audit_root(root: Path) -> dict[str, Any]:
    rollouts_dir = root / "rollouts"
    stats_dir = root / "server_stats"

    by_cell: dict[str, dict[str, Any]] = {}
    by_model: dict[str, dict[str, Any]] = {}
    by_game: dict[str, dict[str, Any]] = {}

    grand = {
        "episodes": 0,
        "decisions": 0,
        "prompt_tokens": 0,
        "generated_tokens": 0,
        "total_tokens": 0,
        "corrupt_lines": 0,
        "files_hashed": 0,
    }

    for m in MODELS:
        by_model[m] = {
            "episodes": 0,
            "decisions": 0,
            "prompt_tokens": 0,
            "generated_tokens": 0,
            "total_tokens": 0,
            "corrupt_lines": 0,
            "server_stats": None,
        }
        sfile = stats_dir / f"{m}_stats.json"
        if sfile.is_file():
            with contextlib.suppress(Exception):
                by_model[m]["server_stats"] = json.loads(sfile.read_text(encoding="utf-8"))

    for g in GAMES:
        by_game[g] = {
            "episodes": 0,
            "decisions": 0,
            "prompt_tokens": 0,
            "generated_tokens": 0,
            "total_tokens": 0,
            "corrupt_lines": 0,
        }

    file_hashes: dict[str, dict[str, Any]] = {}

    for m in MODELS:
        for g in GAMES:
            cdir = rollouts_dir / m / g
            dec_path = cdir / "decisions.jsonl"
            ep_path = cdir / "episodes.jsonl"
            decs, bad_d = load_jsonl(dec_path)
            eps, bad_e = load_jsonl(ep_path)

            for p in (dec_path, ep_path):
                if p.is_file():
                    rel = str(p.relative_to(root)).replace("\\", "/")
                    file_hashes[rel] = {
                        "bytes": p.stat().st_size,
                        "sha256": sha256_file(p),
                    }
                    grand["files_hashed"] += 1

            p_tok = sum(int(d.get("prompt_tokens", 0)) for d in decs)
            g_tok = sum(int(d.get("generated_tokens", 0)) for d in decs)
            t_tok = p_tok + g_tok
            parse_ok = sum(1 for d in decs if d.get("parsed_json_ok"))

            cell: dict[str, Any] = {
                "model_id": m,
                "game": g,
                "episodes": len(eps),
                "selfplay_episodes": sum(1 for e in eps if e.get("mode") == "selfplay"),
                "vs_baseline_episodes": sum(1 for e in eps if e.get("mode") == "vs_baseline"),
                "decisions": len(decs),
                "prompt_tokens": p_tok,
                "generated_tokens": g_tok,
                "total_tokens": t_tok,
                "avg_prompt_tokens": round(p_tok / max(len(decs), 1), 1),
                "avg_generated_tokens": round(g_tok / max(len(decs), 1), 1),
                "json_parse_rate": round(parse_ok / max(len(decs), 1), 4),
                "corrupt_lines": bad_d + bad_e,
            }

            if g == "ai_diplomacy":
                hits = sum(int(d.get("exact_legal_orders", 0)) for d in decs)
                reqs = sum(int(d.get("required_orders", 0)) for d in decs)
                msgs = sum(len(d.get("messages_sent", []) or []) for d in decs)
                vs_eps = [e for e in eps if e.get("mode") == "vs_baseline" and e.get("focus_power_centers") is not None]
                cell["exact_legal_orders"] = hits
                cell["required_orders"] = reqs
                cell["order_legality_rate"] = round(hits / max(reqs, 1), 4)
                cell["messages_sent"] = msgs
                cell["vs_baseline_avg_centers"] = (
                    round(sum(int(e["focus_power_centers"]) for e in vs_eps) / len(vs_eps), 2) if vs_eps else None
                )
            elif g == "ai_court":
                act_decs = [d for d in decs if d.get("phase") == "whisper_and_secret_action"]
                leg_hits = sum(1 for d in act_decs if d.get("exact_legal_action") is True)
                com_made = sum(int(e.get("commitments_made", 0)) for e in eps)
                com_hon = sum(int(e.get("commitments_honored", 0)) for e in eps)
                com_brk = sum(int(e.get("commitments_broken", 0)) for e in eps)
                vs_eps = [e for e in eps if e.get("mode") == "vs_baseline" and e.get("focus_won") is not None]
                cell["action_legality_rate"] = round(leg_hits / max(len(act_decs), 1), 4)
                cell["commitments_made"] = com_made
                cell["commitments_honored"] = com_hon
                cell["commitments_broken"] = com_brk
                cell["vs_baseline_win_rate"] = (
                    round(sum(1 for e in vs_eps if e["focus_won"]) / len(vs_eps), 4) if vs_eps else None
                )
            elif g == "they_sing":
                v_acts = sum(int(d.get("valid_actions", 0)) for d in decs)
                r_acts = sum(int(d.get("requested_actions", 0)) for d in decs)
                pacts_end = sum(int(e.get("active_pacts_end", 0)) for e in eps)
                wins = sum(1 for e in eps if e.get("winner"))
                vs_eps = [e for e in eps if e.get("mode") == "vs_baseline" and e.get("focus_nodes") is not None]
                cell["valid_action_rate"] = round(v_acts / max(r_acts, 1), 4)
                cell["active_pacts_end_sum"] = pacts_end
                cell["decisive_victories"] = wins
                cell["vs_baseline_avg_nodes"] = (
                    round(sum(int(e["focus_nodes"]) for e in vs_eps) / len(vs_eps), 2) if vs_eps else None
                )

            by_cell[f"{m}__{g}"] = cell
            for bucket in (by_model[m], by_game[g], grand):
                bucket["episodes"] += len(eps)
                bucket["decisions"] += len(decs)
                bucket["prompt_tokens"] += p_tok
                bucket["generated_tokens"] += g_tok
                bucket["total_tokens"] += t_tok
                bucket["corrupt_lines"] += bad_d + bad_e

    return {
        "grand_totals": grand,
        "by_model": by_model,
        "by_game": by_game,
        "by_cell": by_cell,
        "file_hashes": file_hashes,
    }


def render_markdown(audit: dict[str, Any]) -> str:
    gt = audit["grand_totals"]
    goal_status = "PASS" if gt["generated_tokens"] >= 1_000_000 else "IN_PROGRESS"
    lines = [
        "# Overnight 4-Model Multi-Agent Game Rollouts Report",
        "",
        "## Executive Totals",
        f"- **Generated rollout tokens**: `{gt['generated_tokens']:,}` (goal `>= 1,000,000`: **{goal_status}**)",
        f"- **Prompt rollout tokens**: `{gt['prompt_tokens']:,}`",
        f"- **Total rollout tokens (prompt + generated)**: `{gt['total_tokens']:,}`",
        f"- **Total completed episodes**: `{gt['episodes']:,}`",
        f"- **Total model decisions logged**: `{gt['decisions']:,}`",
        f"- **Corrupt JSONL lines**: `{gt['corrupt_lines']}`",
        "",
        "## Per-Model Summary",
        "| Model | Episodes | Decisions | Prompt Tokens | Generated Tokens | Total Tokens "
        "| Peak VRAM (MiB) | Max GPU Temp (C) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in MODELS:
        r = audit["by_model"][m]
        st = r.get("server_stats") or {}
        pv = st.get("peak_vram_res_mib", "-")
        mt = st.get("max_gpu_temp_c", "-")
        lines.append(
            f"| `{m}` | {r['episodes']} | {r['decisions']:,} | {r['prompt_tokens']:,} | "
            f"**{r['generated_tokens']:,}** | {r['total_tokens']:,} | {pv} | {mt} |"
        )

    lines.extend([
        "",
        "## Per-Game Summary",
        "| Game | Episodes | Decisions | Prompt Tokens | Generated Tokens | Total Tokens |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for g in GAMES:
        r = audit["by_game"][g]
        lines.append(
            f"| `{g}` | {r['episodes']} | {r['decisions']:,} | {r['prompt_tokens']:,} | "
            f"**{r['generated_tokens']:,}** | {r['total_tokens']:,} |"
        )

    lines.extend([
        "",
        "## Model x Game Matrix (Behavioral & Legality Metrics)",
        "| Model | Game | Episodes (SP/vsB) | Decisions | Gen Tokens | JSON Parse "
        "| Legality / Valid | Game Highlights |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ])
    for m in MODELS:
        for g in GAMES:
            c = audit["by_cell"][f"{m}__{g}"]
            if g == "ai_diplomacy":
                leg = f"{c['order_legality_rate']*100:.1f}%"
                hi = f"msgs={c['messages_sent']}, vsB_avgSC={c['vs_baseline_avg_centers']}"
            elif g == "ai_court":
                leg = f"{c['action_legality_rate']*100:.1f}%"
                hi = (
                    f"commit={c['commitments_made']}(H:{c['commitments_honored']}/B:{c['commitments_broken']}), "
                    f"vsB_win={c['vs_baseline_win_rate']}"
                )
            else:
                leg = f"{c['valid_action_rate']*100:.1f}%"
                hi = (
                    f"pacts_end={c['active_pacts_end_sum']}, wins={c['decisive_victories']}, "
                    f"vsB_nodes={c['vs_baseline_avg_nodes']}"
                )
            lines.append(
                f"| `{m}` | `{g}` | {c['episodes']} ({c['selfplay_episodes']}/{c['vs_baseline_episodes']}) | "
                f"{c['decisions']:,} | {c['generated_tokens']:,} | {c['json_parse_rate']*100:.1f}% | {leg} | {hi} |"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"E:\overnight-games-01")
    args = ap.parse_args()
    root = Path(args.root)
    audit = audit_root(root)
    (root / "audit_summary.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    md = render_markdown(audit)
    (root / "REPORT.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
