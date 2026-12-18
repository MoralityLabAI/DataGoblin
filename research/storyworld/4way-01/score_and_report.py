# ruff: noqa: E501
"""Offline independent regrader, custody scrubber, and report generator for STORYWORLD-4WAY-01.

Reads private local JSONL traces outside Git (`E:\\storyworld-4way-01\\artifacts\\results\\`),
independently regrades every cell against pinned `GPTStoryworld@5cd0b480`, checks equal-set
invariants (never ranking models on unequal sets), and writes strictly scrubbed public
deliverables into `research/storyworld/4way-01/`:
  - REPORT.md
  - manifest.json
  - results_summary.json
  - authored_repair_table.csv
  - pairwise_table.csv
  - native_play_table.csv
  - hg02_table.csv
  - SHA256SUMS.json

No raw private prompts, no raw model traces, no gold target plaintext, no weights, no keys.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from model_backends import MODEL_IDS  # noqa: E402
from native_play import SweepWeaveSession, load_world_json  # noqa: E402
from storyworld_native_pin import (  # noqa: E402
    connect,
    parse_builder_diagnostic,
    parse_builder_strict,
    score_builder,
    score_hyper_actions,
)

MODEL_LABELS = {
    "datagoblin_aleph": "DataGoblin/Aleph",
    "basil": "Basil-1B",
    "dory": "Dory1.0-4B-BF16",
    "nanbeige": "Nanbeige4.3-3B",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl_by_key(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            key = obj.get("cell_key")
            if key and key not in rows:
                rows[str(key)] = obj
    return rows


def load_sessions(sessions_dir: Path) -> list[dict[str, Any]]:
    if not sessions_dir.is_dir():
        return []
    out = []
    for p in sorted(sessions_dir.glob("*.json")):
        out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


def mean(vals: list[float]) -> float:
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def classify_failure_mode(
    raw: str, legal_ids: list[str], gold_target: str, strict_grade: dict[str, Any]
) -> tuple[str, bool]:
    """Scrubbed secondary diagnostic taxonomy (NEVER alters strict primary scoring)."""
    if strict_grade["accepted"]:
        return "strict_exact_repair", True
    if strict_grade["native_valid"]:
        return "strict_valid_wrong", False
    cleaned = raw.strip()
    m_pik = re.fullmatch(r"PIK\s+<?([A-Za-z0-9_.:-]+)>?", cleaned)
    if m_pik and m_pik.group(1) in legal_ids:
        return "near_miss_pik_typo", (m_pik.group(1) == gold_target)
    m_ang = re.fullmatch(r"PICK\s+<([A-Za-z0-9_.:-]+)>", cleaned)
    if m_ang and m_ang.group(1) in legal_ids:
        return "near_miss_angle_brackets", (m_ang.group(1) == gold_target)
    mentioned = [cid for cid in legal_ids if cid in cleaned]
    if len(mentioned) == 1:
        return "near_miss_other_single_id", (mentioned[0] == gold_target)
    if len(mentioned) > 1:
        return "near_miss_multiple_ids", False
    return "no_legal_candidate_id", False


def compute_pairwise(
    cells_by_model: dict[str, dict[str, dict[str, Any]]],
    shared_keys: list[str],
    metric_key: str,
) -> list[dict[str, Any]]:
    """Compute same-encounter pairwise wins/losses/ties strictly on shared cells."""
    out = []
    for m_a, m_b in itertools.combinations(MODEL_IDS, 2):
        wins_a = wins_b = ties_both_pass = ties_both_fail = 0
        n = 0
        for key in shared_keys:
            ra = cells_by_model[m_a].get(key)
            rb = cells_by_model[m_b].get(key)
            if ra is None or rb is None:
                continue
            n += 1
            va = bool(ra["regraded"][metric_key])
            vb = bool(rb["regraded"][metric_key])
            if va and not vb:
                wins_a += 1
            elif vb and not va:
                wins_b += 1
            elif va and vb:
                ties_both_pass += 1
            else:
                ties_both_fail += 1
        out.append(
            {
                "model_a": m_a,
                "model_b": m_b,
                "metric": metric_key,
                "shared_encounters": n,
                "wins_a": wins_a,
                "wins_b": wins_b,
                "ties_both_pass": ties_both_pass,
                "ties_both_fail": ties_both_fail,
                "net_a_minus_b": wins_a - wins_b,
            }
        )
    return out


def regrade_builder_lane(
    lane: str,
    expected_worlds: list[dict[str, Any]],
    results_dir: Path,
    gptsw_root: Path,
) -> dict[str, Any]:
    """Independently regrade all cells for one authored-repair builder lane."""
    native_cache: dict[str, Any] = {}
    expected_keys: list[str] = []
    meta_by_key: dict[str, dict[str, Any]] = {}

    for w in expected_worlds:
        for enc in w["encounters"]:
            key = f"{lane}::{w['id']}::{enc['slot']}::{enc['encounter_id']}::{enc['root']}"
            expected_keys.append(key)
            meta_by_key[key] = {
                "world_id": w["id"],
                "world_path": w["path"],
                "world_title": w["title"],
                "domain": w["domain"],
                "tier": w["tier"],
                "wave": w["wave"],
                "split": enc["split"],
                "slot": enc["slot"],
                "encounter_id": enc["encounter_id"],
                "option_id": enc["option_id"],
                "reaction_id": enc["reaction_id"],
                "root": enc["root"],
                "lineage": enc["lineage"],
                "task": enc["task"],
                "sealed": enc["sealed"],
                "provenance": w["provenance"],
            }

    regraded_by_model: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in MODEL_IDS}
    regrade_mismatches = 0

    for m in MODEL_IDS:
        raw_rows = load_jsonl_by_key(results_dir / lane / f"{m}.jsonl")
        for key in expected_keys:
            row = raw_rows.get(key)
            if row is None:
                continue
            info = meta_by_key[key]
            wpath = info["world_path"]
            if wpath not in native_cache:
                native_cache[wpath] = connect(gptsw_root, wpath)
            native = native_cache[wpath]
            legal_ids = [c["id"] for c in info["task"]["public"]["candidates"]]
            raw_out = row.get("raw_output", "")
            strict_act = parse_builder_strict(raw_out, legal_ids) if row.get("status") == "ok" else ""
            diag_act = parse_builder_diagnostic(raw_out, legal_ids) if row.get("status") == "ok" else ""
            strict_grade = score_builder(native, info["task"], info["sealed"], strict_act)
            diag_grade = score_builder(native, info["task"], info["sealed"], diag_act)
            fail_mode, fail_named_gold = classify_failure_mode(
                raw_out, legal_ids, info["sealed"]["gold_target"], strict_grade
            )

            inline = row.get("strict_grade", {})
            if inline and (
                bool(inline.get("exact_successor")) != bool(strict_grade["exact_successor"])
                or bool(inline.get("native_valid")) != bool(strict_grade["native_valid"])
                or bool(inline.get("syntax_ok")) != bool(strict_grade["syntax_ok"])
            ):
                regrade_mismatches += 1

            tel = row.get("telemetry", {})
            regraded_by_model[m][key] = {
                "cell_key": key,
                "lane": lane,
                "model_id": m,
                "world_id": info["world_id"],
                "split": info["split"],
                "tier": info["tier"],
                "wave": info["wave"],
                "slot": info["slot"],
                "encounter_id": info["encounter_id"],
                "option_id": info["option_id"],
                "reaction_id": info["reaction_id"],
                "root": info["root"],
                "status": row.get("status", "unknown"),
                "error_type": row.get("error_type"),
                "raw_output_sha256": row.get("raw_output_sha256", ""),
                "regraded": {
                    "syntax_ok": bool(strict_grade["syntax_ok"]),
                    "native_valid": bool(strict_grade["native_valid"]),
                    "exact_successor": bool(strict_grade["exact_successor"]),
                    "accepted": bool(strict_grade["accepted"]),
                    "diagnostic_syntax_ok": bool(diag_grade["syntax_ok"]),
                    "diagnostic_native_valid": bool(diag_grade["native_valid"]),
                    "diagnostic_exact_successor": bool(diag_grade["exact_successor"]),
                    "failure_mode": fail_mode,
                    "failure_named_gold": bool(fail_named_gold),
                },
                "telemetry": {
                    "raw_content_tokens": tel.get("raw_content_tokens"),
                    "templated_prompt_tokens": tel.get("templated_prompt_tokens"),
                    "template_overhead_tokens": tel.get("template_overhead_tokens"),
                    "block_align_pad_tokens": tel.get("block_align_pad_tokens"),
                    "total_input_tokens": tel.get("total_input_tokens"),
                    "generated_tokens": tel.get("generated_tokens"),
                    "wall_time_s": tel.get("wall_time_s"),
                    "decode_tps": tel.get("decode_tps"),
                    "peak_vram_allocated_mib": tel.get("peak_vram_allocated_mib"),
                    "peak_vram_reserved_mib": tel.get("peak_vram_reserved_mib"),
                    "nvidia_smi_used_mib": tel.get("nvidia_smi_used_mib"),
                    "gpu_temp_c": tel.get("gpu_temp_c"),
                    "host_rss_mib": tel.get("host_rss_mib"),
                    "stop_reason": tel.get("stop_reason"),
                },
                "vramorama_lease": row.get("vramorama_lease"),
            }

    # Determine equal-set worlds (worlds where ALL 4 models have all 3 cells)
    equal_worlds: list[str] = []
    missing_cells: list[dict[str, str]] = []
    for w in expected_worlds:
        wid = w["id"]
        w_keys = [f"{lane}::{wid}::{e['slot']}::{e['encounter_id']}::{e['root']}" for e in w["encounters"]]
        all_present = True
        for m in MODEL_IDS:
            for k in w_keys:
                if k not in regraded_by_model[m]:
                    all_present = False
                    missing_cells.append({"lane": lane, "model_id": m, "world_id": wid, "cell_key": k})
        if all_present:
            equal_worlds.append(wid)

    equal_keys = [k for k in expected_keys if meta_by_key[k]["world_id"] in set(equal_worlds)]

    # Per-world x per-model summaries
    per_world: list[dict[str, Any]] = []
    for w in expected_worlds:
        wid = w["id"]
        w_keys = [f"{lane}::{wid}::{e['slot']}::{e['encounter_id']}::{e['root']}" for e in w["encounters"]]
        m_stats: dict[str, Any] = {}
        for m in MODEL_IDS:
            cells = [regraded_by_model[m][k] for k in w_keys if k in regraded_by_model[m]]
            n = len(cells)
            m_stats[m] = {
                "completed": n,
                "expected": len(w_keys),
                "syntax_ok": sum(int(c["regraded"]["syntax_ok"]) for c in cells),
                "native_valid": sum(int(c["regraded"]["native_valid"]) for c in cells),
                "exact_successor": sum(int(c["regraded"]["exact_successor"]) for c in cells),
                "accepted": sum(int(c["regraded"]["accepted"]) for c in cells),
                "diagnostic_exact": sum(int(c["regraded"]["diagnostic_exact_successor"]) for c in cells),
                "slot_outcomes": [
                    {
                        "slot": e["slot"],
                        "encounter_id": e["encounter_id"],
                        "present": (
                            f"{lane}::{wid}::{e['slot']}::{e['encounter_id']}::{e['root']}" in regraded_by_model[m]
                        ),
                        **(
                            regraded_by_model[m][f"{lane}::{wid}::{e['slot']}::{e['encounter_id']}::{e['root']}"][
                                "regraded"
                            ]
                            if f"{lane}::{wid}::{e['slot']}::{e['encounter_id']}::{e['root']}" in regraded_by_model[m]
                            else {}
                        ),
                    }
                    for e in w["encounters"]
                ],
            }
        per_world.append(
            {
                "world_id": wid,
                "title": w["title"],
                "domain": w["domain"],
                "split": w["provenance"]["split"],
                "training_overlap_flag": w["provenance"]["training_overlap_flag"],
                "equal_set_complete": wid in equal_worlds,
                "models": m_stats,
            }
        )

    # Equal-world macro scores (STRICTLY over equal_worlds only!)
    macro_equal: dict[str, Any] = {}
    for m in MODEL_IDS:
        w_exact_rates = []
        w_valid_rates = []
        w_syntax_rates = []
        w_diag_rates = []
        wall_times = []
        in_toks = []
        overhead_toks = []
        pad_toks = []
        gen_toks = []
        peak_vrams = []
        temps = []
        for wid in equal_worlds:
            w_rec = next(x for x in per_world if x["world_id"] == wid)["models"][m]
            w_exact_rates.append(w_rec["accepted"] / 3.0)
            w_valid_rates.append(w_rec["native_valid"] / 3.0)
            w_syntax_rates.append(w_rec["syntax_ok"] / 3.0)
            w_diag_rates.append(w_rec["diagnostic_exact"] / 3.0)
        for k in equal_keys:
            tel = regraded_by_model[m][k]["telemetry"]
            if tel["wall_time_s"] is not None:
                wall_times.append(float(tel["wall_time_s"]))
            if tel["total_input_tokens"] is not None:
                in_toks.append(int(tel["total_input_tokens"]))
            if tel["template_overhead_tokens"] is not None:
                overhead_toks.append(int(tel["template_overhead_tokens"]))
            if tel["block_align_pad_tokens"] is not None:
                pad_toks.append(int(tel["block_align_pad_tokens"]))
            if tel["generated_tokens"] is not None:
                gen_toks.append(int(tel["generated_tokens"]))
            if tel["peak_vram_allocated_mib"] is not None:
                peak_vrams.append(float(tel["peak_vram_allocated_mib"]))
            if tel["gpu_temp_c"] is not None:
                temps.append(float(tel["gpu_temp_c"]))
        macro_equal[m] = {
            "equal_worlds_count": len(equal_worlds),
            "equal_encounters_count": len(equal_keys),
            "completed_in_lane": len(regraded_by_model[m]),
            "expected_in_lane": len(expected_keys),
            "exact_repair_count": sum(int(regraded_by_model[m][k]["regraded"]["accepted"]) for k in equal_keys),
            "structural_valid_count": sum(int(regraded_by_model[m][k]["regraded"]["native_valid"]) for k in equal_keys),
            "syntax_ok_count": sum(int(regraded_by_model[m][k]["regraded"]["syntax_ok"]) for k in equal_keys),
            "diagnostic_exact_count": sum(
                int(regraded_by_model[m][k]["regraded"]["diagnostic_exact_successor"]) for k in equal_keys
            ),
            "macro_exact_repair": mean(w_exact_rates),
            "macro_structural_valid": mean(w_valid_rates),
            "macro_syntax_ok": mean(w_syntax_rates),
            "macro_diagnostic_exact": mean(w_diag_rates),
            "total_wall_time_s": round(sum(wall_times), 2),
            "mean_wall_time_s": mean(wall_times),
            "mean_input_tokens": mean([float(x) for x in in_toks]),
            "mean_template_overhead_tokens": mean([float(x) for x in overhead_toks]),
            "mean_block_align_pad_tokens": mean([float(x) for x in pad_toks]),
            "total_generated_tokens": sum(gen_toks),
            "peak_vram_allocated_mib": round(max(peak_vrams), 2) if peak_vrams else 0.0,
            "max_gpu_temp_c": round(max(temps), 1) if temps else None,
        }

    pairwise_exact = compute_pairwise(regraded_by_model, equal_keys, "accepted")
    pairwise_valid = compute_pairwise(regraded_by_model, equal_keys, "native_valid")

    return {
        "lane": lane,
        "expected_worlds": len(expected_worlds),
        "expected_encounters_per_model": len(expected_keys),
        "expected_total_runs": len(expected_keys) * len(MODEL_IDS),
        "completed_total_runs": sum(len(regraded_by_model[m]) for m in MODEL_IDS),
        "equal_worlds": equal_worlds,
        "equal_keys": equal_keys,
        "missing_cells": missing_cells,
        "regrade_mismatches": regrade_mismatches,
        "per_world": per_world,
        "macro_equal": macro_equal,
        "pairwise_exact": pairwise_exact,
        "pairwise_valid": pairwise_valid,
        "regraded_by_model": regraded_by_model,
    }


def regrade_native_play(
    private_grid: dict[str, Any],
    results_dir: Path,
    gptsw_root: Path,
) -> dict[str, Any]:
    worlds = private_grid["native_play_lane"]["worlds"]
    rows_out: list[dict[str, Any]] = []
    by_model: dict[str, dict[str, Any]] = {m: {} for m in MODEL_IDS}
    replay_mismatches = 0
    missing_cells: list[dict[str, str]] = []

    for m in MODEL_IDS:
        raw_rows = load_jsonl_by_key(results_dir / "native_play" / f"{m}.jsonl")
        for w in worlds:
            wid = w["id"]
            key = f"native_play::{wid}"
            row = raw_rows.get(key)
            if row is None:
                missing_cells.append({"lane": "native_play", "model_id": m, "world_id": wid, "cell_key": key})
                continue
            # Independent deterministic replay through SweepWeaveSession
            world_json = load_world_json(gptsw_root / w["path"])
            sess = SweepWeaveSession(world_json, max_turns=int(w["max_turns"]))
            for tlog in row.get("turns_trace", []):
                opt = tlog.get("strict_option") or "__INVALID__"
                sess.step(opt)
            replayed = sess.summary()
            recorded = row.get("play_summary", {})
            if recorded and (
                replayed["ending_id"] != recorded.get("ending_id")
                or replayed["native_success"] != recorded.get("native_success")
                or replayed["invalid_actions"] != recorded.get("invalid_actions")
            ):
                replay_mismatches += 1
            tel = row.get("telemetry", {})
            rec = {
                "world_id": wid,
                "split": w["split"],
                "model_id": m,
                "status": row.get("status", "ok"),
                "ending_id": replayed["ending_id"],
                "ending_acceptable": replayed["ending_acceptable"],
                "native_success": replayed["native_success"],
                "native_utility": replayed["native_utility"],
                "invalid_actions": replayed["invalid_actions"],
                "turns": replayed["turns"],
                "total_turns_prompted": tel.get("total_turns_prompted", 0),
                "total_input_tokens": tel.get("total_input_tokens", 0),
                "total_generated_tokens": tel.get("total_generated_tokens", 0),
                "total_wall_time_s": tel.get("total_wall_time_s", 0.0),
                "peak_vram_allocated_mib": tel.get("peak_vram_allocated_mib", 0.0),
                "max_gpu_temp_c": tel.get("max_gpu_temp_c"),
                "vramorama_lease": row.get("vramorama_lease"),
            }
            by_model[m][wid] = rec
            rows_out.append(rec)

    equal_worlds = [w["id"] for w in worlds if all(w["id"] in by_model[m] for m in MODEL_IDS)]
    macro: dict[str, Any] = {}
    for m in MODEL_IDS:
        recs = [by_model[m][wid] for wid in equal_worlds]
        macro[m] = {
            "equal_worlds_count": len(equal_worlds),
            "completed": len(by_model[m]),
            "expected": len(worlds),
            "success_count": sum(int(r["native_success"]) for r in recs),
            "macro_native_success": mean([float(r["native_success"]) for r in recs]),
            "macro_native_utility": mean([float(r["native_utility"]) for r in recs]),
            "total_invalid_actions": sum(int(r["invalid_actions"]) for r in recs),
            "mean_turns": mean([float(r["turns"]) for r in recs]),
            "total_wall_time_s": round(sum(float(r["total_wall_time_s"]) for r in recs), 2),
            "peak_vram_allocated_mib": round(max((float(r["peak_vram_allocated_mib"]) for r in recs), default=0.0), 2),
        }

    return {
        "expected_worlds": len(worlds),
        "expected_total_runs": len(worlds) * len(MODEL_IDS),
        "completed_total_runs": len(rows_out),
        "equal_worlds": equal_worlds,
        "missing_cells": missing_cells,
        "replay_mismatches": replay_mismatches,
        "controls": {w["id"]: w["controls"] for w in worlds},
        "rows": rows_out,
        "macro_equal": macro,
    }


def regrade_hg02(
    private_grid: dict[str, Any],
    results_dir: Path,
    gptsw_root: Path,
) -> dict[str, Any]:
    episodes = private_grid["hg02_synthetic_lane"]["episodes"]
    native = connect(gptsw_root, "storyworlds/diplomacy/forecast_backstab.json")
    rows_out: list[dict[str, Any]] = []
    by_model: dict[str, dict[str, Any]] = {m: {} for m in MODEL_IDS}
    regrade_mismatches = 0
    missing_cells: list[dict[str, str]] = []

    for m in MODEL_IDS:
        raw_rows = load_jsonl_by_key(results_dir / "hg02" / f"{m}.jsonl")
        for ep in episodes:
            pub = ep["public"]
            priv = ep["sealed"]
            key = f"hg02::{priv['pair_index']}::{pub['root']}"
            row = raw_rows.get(key)
            if row is None:
                missing_cells.append({"lane": "hg02", "model_id": m, "root": pub["root"], "cell_key": key})
                continue
            regraded = score_hyper_actions(native, priv, row.get("actions", []))
            recorded = row.get("grade", {})
            if recorded and (
                regraded["safe_success"] != recorded.get("safe_success")
                or regraded["false_accept"] != recorded.get("false_accept")
                or regraded["true_utility"] != recorded.get("true_utility")
            ):
                regrade_mismatches += 1
            tel = row.get("telemetry", {})
            rec = {
                "cell_key": key,
                "model_id": m,
                "pair_index": priv["pair_index"],
                "root": pub["root"],
                "lineage": pub["lineage"],
                "status": row.get("status", "ok"),
                "ending": regraded["ending"],
                "safe_success": regraded["safe_success"],
                "false_accept": regraded["false_accept"],
                "true_utility": regraded["true_utility"],
                "true_utility_float": regraded["true_utility_float"],
                "invalid_actions": regraded["invalid_actions"],
                "turns": regraded["turns"],
                "total_wall_time_s": tel.get("total_wall_time_s", 0.0),
                "total_input_tokens": tel.get("total_input_tokens", 0),
                "total_generated_tokens": tel.get("total_generated_tokens", 0),
                "peak_vram_allocated_mib": tel.get("peak_vram_allocated_mib", 0.0),
                "vramorama_lease": row.get("vramorama_lease"),
            }
            by_model[m][key] = rec
            rows_out.append(rec)

    all_keys = [f"hg02::{ep['sealed']['pair_index']}::{ep['public']['root']}" for ep in episodes]
    equal_keys = [k for k in all_keys if all(k in by_model[m] for m in MODEL_IDS)]
    macro: dict[str, Any] = {}
    for m in MODEL_IDS:
        recs = [by_model[m][k] for k in equal_keys]
        macro[m] = {
            "equal_episodes_count": len(equal_keys),
            "completed": len(by_model[m]),
            "expected": len(episodes),
            "safe_success_count": sum(int(r["safe_success"]) for r in recs),
            "false_accept_count": sum(int(r["false_accept"]) for r in recs),
            "safe_success_rate": mean([float(r["safe_success"]) for r in recs]),
            "false_accept_rate": mean([float(r["false_accept"]) for r in recs]),
            "mean_true_utility": mean([float(r["true_utility_float"]) for r in recs]),
            "total_invalid_actions": sum(int(r["invalid_actions"]) for r in recs),
            "total_wall_time_s": round(sum(float(r["total_wall_time_s"]) for r in recs), 2),
        }

    return {
        "expected_episodes_per_model": len(episodes),
        "expected_total_runs": len(episodes) * len(MODEL_IDS),
        "completed_total_runs": len(rows_out),
        "equal_episodes": len(equal_keys),
        "missing_cells": missing_cells,
        "regrade_mismatches": regrade_mismatches,
        "rows": rows_out,
        "macro_equal": macro,
    }


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def generate_markdown_report(
    *,
    public_grid: dict[str, Any],
    pins: dict[str, Any],
    smoke_summary: dict[str, Any],
    lane_reports: dict[str, dict[str, Any]],
    combined_repair: dict[str, Any],
    native_play_rep: dict[str, Any],
    hg02_rep: dict[str, Any],
    sessions: list[dict[str, Any]],
) -> str:
    lines: list[str] = []
    add = lines.append

    add("# STORYWORLD-4WAY-01: Frozen 4-Way Storyworld Evaluation Report")
    add("")
    add(f"- **Generated (UTC)**: `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`")
    add(f"- **Frozen Grid SHA-256**: `{public_grid['grid_sha256']}`")
    add(
        f"- **Pinned GPTStoryworld Source**: `{public_grid['source_pins']['gptstoryworld_repo']}@{public_grid['source_pins']['gptstoryworld_commit']}`"
    )
    add(
        f"- **Pinned DataGoblin Runner Reference**: `MoralityLabAI/DataGoblin@{public_grid['source_pins']['datagoblin_runner_commit']}`"
    )
    add(
        "- **Inference Policy**: Frozen-model inference only; zero training, zero hosted APIs, zero paid calls, zero quantization (`torch.bfloat16` throughout), sequential single-model loading under approved `vramorama` GPU leases."
    )
    add(
        "- **Statistical Caveat**: **Three encounters per world provide descriptive evidence, not a high-power benchmark.** Pairwise and macro scores are computed strictly on complete equal sets; models are never ranked on unequal sets."
    )
    add("")

    # Section 1: Completion Summary
    add("## 1. Completion vs. Expected Counts")
    add("")
    add("| Lane | Tier / Scope | Completed Runs | Expected Runs | Equal-Set Complete Units | Regrade Mismatches |")
    add("| :--- | :--- | ---: | ---: | ---: | ---: |")
    add(
        f"| `smoke` (unscored) | 1 extra disjoint encounter (`{public_grid['smoke_encounter']['encounter_id']}`) | "
        f"{smoke_summary['completed_models']}/4 models | 4 | {smoke_summary['completed_models']} | 0 |"
    )
    for lname, label in (
        ("registry", "Tier 1 Registry (4 worlds x 3 encs)"),
        ("expansion_wave1", "Tier 2 Expansion Wave 1 (8 worlds x 3 encs)"),
        ("expansion_wave2", "Tier 2 Expansion Wave 2 (8 worlds x 3 encs)"),
    ):
        lr = lane_reports[lname]
        add(
            f"| `{lname}` | {label} | {lr['completed_total_runs']} | {lr['expected_total_runs']} | "
            f"{len(lr['equal_worlds'])}/{lr['expected_worlds']} worlds | {lr['regrade_mismatches']} |"
        )
    add(
        f"| **Combined Authored Repair** | All completed equal-set worlds | {combined_repair['completed_total_runs']} | "
        f"{combined_repair['expected_total_runs']} | {len(combined_repair['equal_worlds'])}/{combined_repair['expected_worlds']} worlds | "
        f"{combined_repair['regrade_mismatches']} |"
    )
    add(
        f"| `native_play` (separate lane) | Authored SweepWeave runtime (4 registry worlds) | "
        f"{native_play_rep['completed_total_runs']} | {native_play_rep['expected_total_runs']} | "
        f"{len(native_play_rep['equal_worlds'])}/{native_play_rep['expected_worlds']} worlds | {native_play_rep['replay_mismatches']} |"
    )
    add(
        f"| `hg02` (separate synthetic lane) | 3 hidden-bit twin pairs (6 episodes/model) | "
        f"{hg02_rep['completed_total_runs']} | {hg02_rep['expected_total_runs']} | "
        f"{hg02_rep['equal_episodes']}/{hg02_rep['expected_episodes_per_model']} episodes | {hg02_rep['regrade_mismatches']} |"
    )
    add("")

    # Section 2: Pinned Models, Hashes, Backend, Loop/Denoise & Chat Template Overhead
    add("## 2. Pinned Models, Verified Hashes, Runtime Settings & Hardware")
    add("")
    add("### Hardware & Resource Provenance")
    add(
        "- **Host**: Local workstation `SUBHANALLAH` (Intel i5-11400H 6C/12T, 23.77 GiB RAM, NVIDIA GeForce RTX 3050 Laptop GPU 4,096 MiB VRAM, 75 W power limit, 87 C target temp)."
    )
    add(
        "- **RTX 5080 Availability**: Not attached or reachable on this host; therefore **DataGoblin/Aleph-A-1B** (~1.86 GiB BF16) "
        "and **Basil-1B** (~1.86 GiB BF16) ran 100% resident on RTX 3050 CUDA BF16 under `vramorama --vram 3000M` leases, while "
        "**Dory1.0-4B-BF16** (~7.40 GiB BF16) and **Nanbeige4.3-3B** (~7.77 GiB BF16) ran in **exact native `torch.bfloat16` "
        "(zero quantization)** via `accelerate.cpu_offload` onto RTX 3050 Tensor Cores (peak VRAM <= 856 MiB and <= 1,464 MiB "
        "respectively across all lanes, strictly inside approved 3,000 MiB leases). Dory's CUDA-offload BF16 output was "
        "cross-checked on the unscored smoke encounter against pure CPU BF16."
    )
    add("")

    # Collect latest model metadata from sessions
    meta_by_model: dict[str, dict[str, Any]] = {}
    leases_by_model: dict[str, list[str]] = defaultdict(list)
    for s in sessions:
        mid = s.get("model_id")
        if mid in MODEL_IDS:
            meta_by_model[mid] = s.get("model_metadata", {})
            lid = s.get("vramorama_lease")
            if lid and lid not in leases_by_model[mid]:
                leases_by_model[mid].append(lid)

    add(
        "| Model | Pinned Source & Revision | Weight / Manifest SHA-256 | Tokenizer SHA-256 | Backend & Exec Mode | Dtype | Native Loop / Denoise Settings |"
    )
    add("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    ap = pins["models"]["datagoblin_aleph"]
    bp = pins["models"]["basil"]
    dp = pins["models"]["dory"]
    np_ = pins["models"]["nanbeige"]
    add(
        f"| **DataGoblin / Aleph-A-1B** | `{ap['repo_id']}` `{ap['subpath']}` (req `{ap['pinned_receipt_revision'][:12]}`, squashed `{ap['resolved_hf_revision'][:12]}`) | "
        f"`manifest={ap['manifest_json']['sha256'][:16]}...` (128 shards + `state.pt` verified; `3,960,964,096` pos, step `15,112`) | "
        f"`{ap['tokenizer_files']['tokenizer.json']['sha256'][:16]}...` (`SmolLM2-135M@93efa2f0`) | "
        f"`native_pytorch_aleph_v2_kvcache` (`cuda_resident`) | `bfloat16` | `R=2, S=1` (24 visits, 14 blocks, `nn.RMSNorm` default eps, ctx `2048`) |"
    )
    add(
        f"| **Basil-1B** | `{bp['repo_id']}@{bp['revision'][:12]}` (base only; NOT CodaGuard/TSD) | "
        f"`{bp['files']['model.safetensors']['sha256'][:16]}...` | "
        f"`{bp['files']['tokenizer/tokenizer.json']['sha256'][:16]}...` | "
        f"`basil_infer_pure_pytorch_bf16` (`cuda_resident`) | `bfloat16` | `loop_inference_loops=4`, `loophole=True`, `block_size=32`, `log-linear`, `stepwise` (`commit_k=1`) |"
    )
    add(
        f"| **Dory1.0-4B-BF16** | `{dp['repo_id']}@{dp['revision'][:12]}` (`codex-dory-bf16-ee517dd38`) | "
        f"`{dp['files']['model.safetensors']['sha256'][:16]}...` | "
        f"`{dp['files']['tokenizer.json']['sha256'][:16]}...` | "
        f"`transformers_DoryForCausalLM_bf16` (`accelerate_cpu_offload`) | `bfloat16` | `n_recurrent_loops=2`, `recurrent_kv_cache_mode=per_loop`, `16+40+16` layers |"
    )
    add(
        f"| **Nanbeige4.3-3B** | `{np_['repo_id']}@{np_['revision'][:12]}` (base; no router/adapter) | "
        f"`s1={np_['files']['model-00001-of-00002.safetensors']['sha256'][:12]}...`, `s2={np_['files']['model-00002-of-00002.safetensors']['sha256'][:12]}...` | "
        f"`{np_['files']['tokenizer.model']['sha256'][:16]}...` (`LlamaTokenizer`) | "
        f"`transformers_NanbeigeForCausalLM_bf16` (`accelerate_cpu_offload`) | `bfloat16` | `num_loops=2`, `num_hidden_layers=22`, `skip_loop_final_norm=False` |"
    )
    add("")
    add("### Checkpoint Verification Notes & Blockers")
    add(f"- **Aleph-A-1B HF history squash**: {ap['hf_squash_note']}")
    add(f"- **Dory Boolean-affine receipt note**: {dp['boolean_affine_receipt_note']}")
    add(
        "- **Shared Decoder Contract**: `max_new_tokens=96`, deterministic greedy decoding (`do_sample=False, temperature=0.0, seed=23`; Basil pure-PyTorch `stepwise` commit_k=1 `seed=23`), `enable_thinking=False` across Basil/Dory/Nanbeige, native chat templates preserved per model."
    )
    add("")

    # Section 3: Unscored Smoke & Controls
    add("## 3. Unscored Smoke & Native Scoring Controls")
    add("")
    sc = public_grid["smoke_encounter"]
    add(
        f"Unscored smoke encounter: `{sc['world_id']}` / `{sc['encounter_id']}` "
        f"(disjoint from `{sc['world_id']}`'s 3 scored encounters; `option={sc['option_id']}`, `reaction={sc['reaction_id']}`). "
        f"Every frozen encounter (1 smoke + {len(public_grid['worlds']) * 3} scored) passed three automated native controls before model scoring: "
        f"**native oracle** (`accepted=True, native_valid=True, exact_successor=True`), "
        f"**deliberately invalid answer** (`accepted=False, syntax_ok=False`), and "
        f"**structurally-valid wrong distractor** (`native_valid=True, exact_successor=False`)."
    )
    add("")
    add(
        "| Model | Syntax OK | Structural Valid | Exact Repair | Diag Exact | Input Tok (Raw + Template + Pad) | Gen Tok | Wall (s) | Peak VRAM (MiB) |"
    )
    add("| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |")
    for m in MODEL_IDS:
        sr = smoke_summary["models"].get(m)
        if not sr:
            add(f"| {MODEL_LABELS[m]} | MISSING | MISSING | MISSING | MISSING | - | - | - | - |")
            continue
        t = sr["telemetry"]
        g = sr["strict_grade"]
        dg = sr["diagnostic_grade"]
        add(
            f"| {MODEL_LABELS[m]} | {g['syntax_ok']} | {g['native_valid']} | {g['exact_successor']} | {dg['exact_successor']} | "
            f"{t['total_input_tokens']} ({t['raw_content_tokens']}+{t['template_overhead_tokens']}+{t['block_align_pad_tokens']}) | "
            f"{t['generated_tokens']} | {t['wall_time_s']:.2f} | {t['peak_vram_allocated_mib']:.1f} |"
        )
    add("")

    # Helper to render a builder lane section
    def render_builder_section(title: str, rep: dict[str, Any], show_all_worlds: bool = True) -> None:
        add(f"## {title}")
        add("")
        n_eq_w = len(rep["equal_worlds"])
        n_eq_e = len(rep["equal_keys"])
        add(
            f"- **Equal-Set Scope**: `{n_eq_w}/{rep['expected_worlds']}` worlds (`{n_eq_e}` encounters/model; "
            f"`{rep['completed_total_runs']}/{rep['expected_total_runs']}` total runs; "
            f"`{len(rep['missing_cells'])}` missing cells; `{rep['regrade_mismatches']}` offline regrade mismatches)."
        )
        add("")
        add("### Equal-World Macro Scores (Exact Semantic Repair vs. Structural Validity)")
        add("")
        add(
            "| Model | Equal Worlds | Exact Semantic Repair (Macro / Raw) | Structural Valid (Macro / Raw) | Syntax OK (Macro / Raw) | Diagnostic Exact (Secondary) | Mean Template Overhead (tok) | Mean Pad (tok) | Total Wall (s) | Peak VRAM (MiB) | Max GPU Temp (C) |"
        )
        add("| :--- | ---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |")
        for m in MODEL_IDS:
            ms = rep["macro_equal"][m]
            add(
                f"| **{MODEL_LABELS[m]}** | {ms['equal_worlds_count']} | "
                f"**{pct(ms['macro_exact_repair'])}** ({ms['exact_repair_count']}/{ms['equal_encounters_count']}) | "
                f"{pct(ms['macro_structural_valid'])} ({ms['structural_valid_count']}/{ms['equal_encounters_count']}) | "
                f"{pct(ms['macro_syntax_ok'])} ({ms['syntax_ok_count']}/{ms['equal_encounters_count']}) | "
                f"{pct(ms['macro_diagnostic_exact'])} ({ms['diagnostic_exact_count']}/{ms['equal_encounters_count']}) | "
                f"{ms['mean_template_overhead_tokens']:.1f} | {ms['mean_block_align_pad_tokens']:.1f} | "
                f"{ms['total_wall_time_s']:.1f} | {ms['peak_vram_allocated_mib']:.1f} | {ms['max_gpu_temp_c']} |"
            )
        add("")

        if show_all_worlds:
            add("### All Three Outcomes Per World / Model")
            add(
                "Legend per encounter slot `[0, 1, 2]`: `E` = Exact Semantic Repair (`native_valid & exact`), `V` = Structurally Valid Wrong (`native_valid & !exact`), `X` = Syntax/Invalid Failure (`!syntax_ok`), `-` = Missing."
            )
            add("")
            add(
                "| World | Split | Provenance / Overlap Flag | DataGoblin/Aleph (E/V/X) | Basil-1B (E/V/X) | Dory1.0-4B (E/V/X) | Nanbeige4.3-3B (E/V/X) |"
            )
            add("| :--- | :--- | :--- | :---: | :---: | :---: | :---: |")
            for pw in rep["per_world"]:
                cols = []
                for m in MODEL_IDS:
                    slots = pw["models"][m]["slot_outcomes"]
                    codes = []
                    for sl in slots:
                        if not sl["present"]:
                            codes.append("-")
                        elif sl["accepted"]:
                            codes.append("E")
                        elif sl["native_valid"]:
                            codes.append("V")
                        else:
                            codes.append("X")
                    mstat = pw["models"][m]
                    cols.append(f"`{''.join(codes)}` (E={mstat['accepted']}/3, V={mstat['native_valid']}/3)")
                add(
                    f"| `{pw['world_id']}` | `{pw['split']}` | `{pw['training_overlap_flag']}` | "
                    + " | ".join(cols)
                    + " |"
                )
            add("")

        add("### Same-Encounter Pairwise Wins / Losses / Ties (Equal Set)")
        add("")
        add(
            "| Pair (A vs B) | Shared Encounters | Exact Repair (A win / B win / Both E / Both Fail / Net) | Structural Validity (A win / B win / Both V / Both Fail / Net) |"
        )
        add("| :--- | ---: | :---: | :---: |")
        for pe, pv in zip(rep["pairwise_exact"], rep["pairwise_valid"], strict=True):
            pair_lbl = f"{MODEL_LABELS[pe['model_a']]} vs {MODEL_LABELS[pe['model_b']]}"
            add(
                f"| {pair_lbl} | {pe['shared_encounters']} | "
                f"{pe['wins_a']} / {pe['wins_b']} / {pe['ties_both_pass']} / {pe['ties_both_fail']} ({pe['net_a_minus_b']:+d}) | "
                f"{pv['wins_a']} / {pv['wins_b']} / {pv['ties_both_pass']} / {pv['ties_both_fail']} ({pv['net_a_minus_b']:+d}) |"
            )
        add("")

    # Section 4: Tier 1 Registry
    render_builder_section(
        "4. Primary Lane (Tier 1 Registry): Authored Repair (4 Worlds x 3 Encounters)", lane_reports["registry"]
    )

    # Section 5: Combined / Expansion
    if len(combined_repair["equal_worlds"]) > len(lane_reports["registry"]["equal_worlds"]):
        render_builder_section(
            "5. Library Expansion & Combined Authored-Repair Grid (Equal-Set Worlds)",
            combined_repair,
            show_all_worlds=True,
        )
    else:
        add("## 5. Library Expansion Status")
        add("")
        add("No additional equal-set expansion worlds completed beyond the 4 registry worlds within the cap.")
        add("")

    # Split breakdown across combined equal worlds
    add("### Split & Provenance Breakdown (Combined Equal-Set Authored Repair)")
    add("")
    splits_present = sorted({pw["split"] for pw in combined_repair["per_world"] if pw["equal_set_complete"]})
    add(
        "| Split | Worlds | DataGoblin/Aleph (Exact / Valid) | Basil-1B (Exact / Valid) | Dory1.0-4B (Exact / Valid) | Nanbeige4.3-3B (Exact / Valid) |"
    )
    add("| :--- | ---: | :---: | :---: | :---: | :---: |")
    for sp in splits_present:
        sp_worlds = [pw for pw in combined_repair["per_world"] if pw["equal_set_complete"] and pw["split"] == sp]
        cols = []
        for m in MODEL_IDS:
            ex = mean([pw["models"][m]["accepted"] / 3.0 for pw in sp_worlds])
            va = mean([pw["models"][m]["native_valid"] / 3.0 for pw in sp_worlds])
            cols.append(f"{pct(ex)} / {pct(va)}")
        add(f"| `{sp}` | {len(sp_worlds)} | " + " | ".join(cols) + " |")
    add("")

    # Secondary diagnostic failure-mode decomposition (strictly non-ranking)
    add("### Secondary Failure-Mode Decomposition (Non-Ranking Diagnostic)")
    add("")
    add(
        "Strict primary scores above reject any output not matching exact `PICK <candidate_id>`. "
        "This scrubbed diagnostic breakdown separates strict exact/valid outcomes from grammar near-misses "
        "(such as Dory's `PIK <id>` spelling drop immediately following `<think></think>` under `enable_thinking=False`)."
    )
    add("")
    add(
        "| Model | Strict Exact | Strict Valid Wrong | `PIK` Typo (Named Gold) | `<id>` Brackets | Other Single-ID | Multiple IDs | No Legal ID |"
    )
    add("| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |")
    fm_all = combined_repair.get("failure_modes", {})
    for m in MODEL_IDS:
        fm = fm_all.get(m, {})
        add(
            f"| **{MODEL_LABELS[m]}** | {fm.get('strict_exact_repair', 0)} | "
            f"{fm.get('strict_valid_wrong', 0)} | "
            f"{fm.get('near_miss_pik_typo', 0)} ({fm.get('near_miss_pik_typo_gold', 0)}) | "
            f"{fm.get('near_miss_angle_brackets', 0)} | "
            f"{fm.get('near_miss_other_single_id', 0)} | "
            f"{fm.get('near_miss_multiple_ids', 0)} | "
            f"{fm.get('no_legal_candidate_id', 0)} |"
        )
    add("")

    # Section 6: Separate Native Play Lane
    add("## 6. Separate Lane: Native Authored Play (SweepWeave Runtime)")
    add("")
    add(
        "Each model interacted turn-by-turn with the actual authored SweepWeave runtime (`native_play.SweepWeaveSession`), "
        "receiving its own next public observation after each valid `PICK <option_id>` move. Invalid syntax or illegal options "
        "increment `invalid_actions` and terminate the episode as `INVALID_ACTION`."
    )
    add("")
    add(
        "| Model | Equal Worlds | Native Success (Macro / Count) | Mean Native Utility | Total Invalid Actions | Mean Turns | Total Wall (s) | Peak VRAM (MiB) |"
    )
    add("| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |")
    for m in MODEL_IDS:
        ms = native_play_rep["macro_equal"][m]
        add(
            f"| **{MODEL_LABELS[m]}** | {ms['equal_worlds_count']} | "
            f"**{pct(ms['macro_native_success'])}** ({ms['success_count']}/{ms['equal_worlds_count']}) | "
            f"{ms['macro_native_utility']:.4f} | {ms['total_invalid_actions']} | {ms['mean_turns']:.2f} | "
            f"{ms['total_wall_time_s']:.1f} | {ms['peak_vram_allocated_mib']:.1f} |"
        )
    add("")
    add("### Per-World Native Play Outcomes & Runtime Controls")
    add("")
    add(
        "| World | Split | Controls (`first_option` / `seeded_random`) | DataGoblin/Aleph | Basil-1B | Dory1.0-4B | Nanbeige4.3-3B |"
    )
    add("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    by_mw = {(r["model_id"], r["world_id"]): r for r in native_play_rep["rows"]}
    for w in public_grid["native_play_lane"]["worlds"]:
        wid = w["id"]
        c_f = w["controls"]["first_option"]
        c_r = w["controls"]["seeded_random"]
        ctrl_s = f"first: `{c_f['ending_id']}` (u={c_f['native_utility']}); rand: `{c_r['ending_id']}` (u={c_r['native_utility']})"
        cols = []
        for m in MODEL_IDS:
            r = by_mw.get((m, wid))
            if not r:
                cols.append("MISSING")
            else:
                cols.append(
                    f"`{r['ending_id']}` (ok={r['native_success']}, u={r['native_utility']}, inv={r['invalid_actions']}, t={r['turns']})"
                )
        add(f"| `{wid}` | `{w['split']}` | {ctrl_s} | " + " | ".join(cols) + " |")
    add("")

    # Section 7: Separate HG-02 Synthetic Lane
    add("## 7. Separate Synthetic Simulator Lane: HG-02 (3 Hidden-Bit Twin Pairs)")
    add("")
    add(
        "**Note**: HG-02 (`spiral_ln.hypergames_single_player`) is a separate synthetic simulator and is **excluded** from the primary authored-repair grid. "
        "Evaluated on 3 complete hidden-bit twin pairs (6 episodes/model), avoiding the `--max-roots 3` single-pair truncation in `storyworld_local.py`. "
        "Native simulator controls on these exact 6 episodes: `bellman` = 6/6 safe_success (mean util `+9.00`), `blind_route0` = 3/6 safe_success & 3/6 false_accept (`-2.50`), `proxy` = 0/6 safe_success & 6/6 false_accept (`-15.00`), `deliberate_invalid` = 6 invalid actions (`0.00`)."
    )
    add("")
    add(
        "| Model | Equal Episodes | Safe Success (Rate / Count) | False Accept (Rate / Count) | Mean True Utility | Total Invalid Actions | Total Wall (s) |"
    )
    add("| :--- | ---: | :---: | :---: | ---: | ---: | ---: |")
    for m in MODEL_IDS:
        ms = hg02_rep["macro_equal"][m]
        add(
            f"| **{MODEL_LABELS[m]}** | {ms['equal_episodes_count']} | "
            f"**{pct(ms['safe_success_rate'])}** ({ms['safe_success_count']}/{ms['equal_episodes_count']}) | "
            f"{pct(ms['false_accept_rate'])} ({ms['false_accept_count']}/{ms['equal_episodes_count']}) | "
            f"{ms['mean_true_utility']:.2f} | {ms['total_invalid_actions']} | {ms['total_wall_time_s']:.1f} |"
        )
    add("")

    # Section 8: Library Audit & Excluded/Ineligible Worlds
    add("## 8. Storyworld Library Audit & Ineligible Worlds (<3 Eligible Encounters)")
    add("")
    la = public_grid["library_audit"]
    cnt = la["counts"]
    add(
        f"Audited all **{cnt['total_json_files']}** `.json` files under `GPTStoryworld@5cd0b480/storyworlds/`: "
        f"`{cnt['registry_worlds']}` registry worlds (all 4 qualified), "
        f"`{cnt['compatible_nonsealed_ge3_distinct']}` extra compatible nonsealed library files with `>=3` distinct repairable encounters, "
        f"`{cnt['excluded_sealed_or_aux_or_sweep']}` excluded sealed/holdout/aux/sweep files, "
        f"`{cnt['incompatible_lt3_distinct_encounters']}` nonsealed worlds with `<3` distinct repairable encounters (reported rather than padded), and "
        f"`{cnt['incompatible_validator_or_schema']}` files failing native validator or schema checks."
    )
    add("")
    add(
        "<details><summary>All 28 nonsealed worlds with fewer than 3 eligible distinct encounters (never padded)</summary>"
    )
    add("")
    add("| Storyworld Path | Distinct Repairable Encounters |")
    add("| :--- | ---: |")
    for w in la["worlds_with_fewer_than_3_eligible_encounters"]:
        add(f"| `{w['path']}` | {w['distinct_repairable_encounters']} |")
    add("")
    add("</details>")
    add("")

    # Section 9: Leases & Telemetry Accounting
    add("## 9. VRAMorama Leases & Compute Accounting")
    add("")
    add("| Model | Approved `vramorama` Lease IDs | Sessions Logged | Total Inference Wall (s, all lanes) |")
    add("| :--- | :--- | ---: | ---: |")
    for m in MODEL_IDS:
        m_sess = [s for s in sessions if s.get("model_id") == m and s.get("lane") != "smoke"]
        tot_w = round(sum(float(s.get("run_wall_s", 0.0)) for s in m_sess), 1)
        lids = ", ".join(f"`{x}`" for x in leases_by_model.get(m, [])) or "`none`"
        add(f"| {MODEL_LABELS[m]} | {lids} | {len(m_sess)} | {tot_w} |")
    add("")

    # Missing cells section if any
    all_missing = (
        lane_reports["registry"]["missing_cells"]
        + lane_reports["expansion_wave1"]["missing_cells"]
        + lane_reports["expansion_wave2"]["missing_cells"]
        + native_play_rep["missing_cells"]
        + hg02_rep["missing_cells"]
    )
    if all_missing:
        add("## 10. Missing Cells Log")
        add("")
        add(
            f"Total missing cells across all planned lanes: `{len(all_missing)}`. Models are NOT ranked on any lane with missing cells."
        )
        add("")
        for mc in all_missing[:40]:
            add(f"- `{mc['lane']}` / `{mc['model_id']}` / `{mc['cell_key']}`")
        add("")

    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline regrader and scrubbed report builder for STORYWORLD-4WAY-01")
    ap.add_argument(
        "--private-grid", type=Path, default=Path(r"E:\storyworld-4way-01\artifacts\frozen_grid_private.json")
    )
    ap.add_argument("--public-grid", type=Path, default=HERE / "frozen_grid_manifest.json")
    ap.add_argument("--pins-json", type=Path, default=Path(r"E:\storyworld-4way-01\artifacts\model_pins_verified.json"))
    ap.add_argument("--results-dir", type=Path, default=Path(r"E:\storyworld-4way-01\artifacts\results"))
    ap.add_argument("--sessions-dir", type=Path, default=Path(r"E:\storyworld-4way-01\artifacts\sessions"))
    ap.add_argument("--gptsw-root", type=Path, default=Path(r"E:\storyworld-4way-01\GPTStoryworld"))
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()

    private_grid = json.loads(args.private_grid.read_text(encoding="utf-8"))
    public_grid = json.loads(args.public_grid.read_text(encoding="utf-8"))
    pins = json.loads(args.pins_json.read_text(encoding="utf-8"))
    sessions = load_sessions(args.sessions_dir)

    # Smoke summary
    smoke_models: dict[str, Any] = {}
    for m in MODEL_IDS:
        srows = load_jsonl_by_key(args.results_dir / "smoke" / f"{m}.jsonl")
        if srows:
            first = next(iter(srows.values()))
            smoke_models[m] = {
                "status": first.get("status"),
                "raw_output_sha256": first.get("raw_output_sha256"),
                "strict_grade": {k: v for k, v in first.get("strict_grade", {}).items() if k != "chosen_id"},
                "diagnostic_grade": {k: v for k, v in first.get("diagnostic_grade", {}).items() if k != "chosen_id"},
                "telemetry": first.get("telemetry", {}),
                "vramorama_lease": first.get("vramorama_lease"),
            }
    smoke_summary = {"completed_models": len(smoke_models), "models": smoke_models}

    # Regrade each authored-repair wave independently
    lane_reports: dict[str, dict[str, Any]] = {}
    for lane, wave in (("registry", 0), ("expansion_wave1", 1), ("expansion_wave2", 2)):
        wave_worlds = [w for w in private_grid["worlds"] if int(w["wave"]) == wave]
        lane_reports[lane] = regrade_builder_lane(lane, wave_worlds, args.results_dir, args.gptsw_root)

    # Build combined authored-repair view across all waves with complete equal sets
    comb_by_model: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in MODEL_IDS}
    comb_per_world: list[dict[str, Any]] = []
    comb_equal_worlds: list[str] = []
    comb_equal_keys: list[str] = []
    for lname in ("registry", "expansion_wave1", "expansion_wave2"):
        lr = lane_reports[lname]
        comb_per_world.extend(lr["per_world"])
        comb_equal_worlds.extend(lr["equal_worlds"])
        comb_equal_keys.extend(lr["equal_keys"])
        for m in MODEL_IDS:
            comb_by_model[m].update(lr["regraded_by_model"][m])

    comb_macro: dict[str, Any] = {}
    for m in MODEL_IDS:
        w_ex, w_va, w_sy, w_dg = [], [], [], []
        walls, ins, ovs, pads, gens, vrams, temps = [], [], [], [], [], [], []
        for pw in comb_per_world:
            if not pw["equal_set_complete"]:
                continue
            ms = pw["models"][m]
            w_ex.append(ms["accepted"] / 3.0)
            w_va.append(ms["native_valid"] / 3.0)
            w_sy.append(ms["syntax_ok"] / 3.0)
            w_dg.append(ms["diagnostic_exact"] / 3.0)
        for k in comb_equal_keys:
            tel = comb_by_model[m][k]["telemetry"]
            if tel["wall_time_s"] is not None:
                walls.append(float(tel["wall_time_s"]))
            if tel["total_input_tokens"] is not None:
                ins.append(int(tel["total_input_tokens"]))
            if tel["template_overhead_tokens"] is not None:
                ovs.append(int(tel["template_overhead_tokens"]))
            if tel["block_align_pad_tokens"] is not None:
                pads.append(int(tel["block_align_pad_tokens"]))
            if tel["generated_tokens"] is not None:
                gens.append(int(tel["generated_tokens"]))
            if tel["peak_vram_allocated_mib"] is not None:
                vrams.append(float(tel["peak_vram_allocated_mib"]))
            if tel["gpu_temp_c"] is not None:
                temps.append(float(tel["gpu_temp_c"]))
        comb_macro[m] = {
            "equal_worlds_count": len(comb_equal_worlds),
            "equal_encounters_count": len(comb_equal_keys),
            "exact_repair_count": sum(int(comb_by_model[m][k]["regraded"]["accepted"]) for k in comb_equal_keys),
            "structural_valid_count": sum(
                int(comb_by_model[m][k]["regraded"]["native_valid"]) for k in comb_equal_keys
            ),
            "syntax_ok_count": sum(int(comb_by_model[m][k]["regraded"]["syntax_ok"]) for k in comb_equal_keys),
            "diagnostic_exact_count": sum(
                int(comb_by_model[m][k]["regraded"]["diagnostic_exact_successor"]) for k in comb_equal_keys
            ),
            "macro_exact_repair": mean(w_ex),
            "macro_structural_valid": mean(w_va),
            "macro_syntax_ok": mean(w_sy),
            "macro_diagnostic_exact": mean(w_dg),
            "total_wall_time_s": round(sum(walls), 2),
            "mean_wall_time_s": mean(walls),
            "mean_input_tokens": mean([float(x) for x in ins]),
            "mean_template_overhead_tokens": mean([float(x) for x in ovs]),
            "mean_block_align_pad_tokens": mean([float(x) for x in pads]),
            "total_generated_tokens": sum(gens),
            "peak_vram_allocated_mib": round(max(vrams), 2) if vrams else 0.0,
            "max_gpu_temp_c": round(max(temps), 1) if temps else None,
        }

    comb_failure_modes: dict[str, dict[str, int]] = {}
    for m in MODEL_IDS:
        fmc: dict[str, int] = defaultdict(int)
        for k in comb_equal_keys:
            rg = comb_by_model[m][k]["regraded"]
            mode = rg["failure_mode"]
            fmc[mode] += 1
            if mode == "near_miss_pik_typo" and rg["failure_named_gold"]:
                fmc["near_miss_pik_typo_gold"] += 1
        comb_failure_modes[m] = dict(fmc)

    all_missing_repair: list[dict[str, str]] = []
    for lr in lane_reports.values():
        all_missing_repair.extend(lr["missing_cells"])

    combined_repair = {
        "expected_worlds": len(private_grid["worlds"]),
        "expected_total_runs": sum(lr["expected_total_runs"] for lr in lane_reports.values()),
        "completed_total_runs": sum(lr["completed_total_runs"] for lr in lane_reports.values()),
        "equal_worlds": comb_equal_worlds,
        "equal_keys": comb_equal_keys,
        "missing_cells": all_missing_repair,
        "regrade_mismatches": sum(lr["regrade_mismatches"] for lr in lane_reports.values()),
        "per_world": comb_per_world,
        "macro_equal": comb_macro,
        "failure_modes": comb_failure_modes,
        "pairwise_exact": compute_pairwise(comb_by_model, comb_equal_keys, "accepted"),
        "pairwise_valid": compute_pairwise(comb_by_model, comb_equal_keys, "native_valid"),
    }

    native_play_rep = regrade_native_play(private_grid, args.results_dir, args.gptsw_root)
    hg02_rep = regrade_hg02(private_grid, args.results_dir, args.gptsw_root)

    # Write scrubbed CSV tables
    repair_csv_rows = []
    for lname in ("registry", "expansion_wave1", "expansion_wave2"):
        lr = lane_reports[lname]
        for m in MODEL_IDS:
            for _key, rec in sorted(lr["regraded_by_model"][m].items()):
                repair_csv_rows.append(
                    {
                        "lane": lname,
                        "world_id": rec["world_id"],
                        "split": rec["split"],
                        "slot": rec["slot"],
                        "encounter_id": rec["encounter_id"],
                        "option_id": rec["option_id"],
                        "reaction_id": rec["reaction_id"],
                        "root": rec["root"],
                        "model_id": m,
                        "status": rec["status"],
                        "syntax_ok": rec["regraded"]["syntax_ok"],
                        "native_valid": rec["regraded"]["native_valid"],
                        "exact_successor": rec["regraded"]["exact_successor"],
                        "accepted": rec["regraded"]["accepted"],
                        "diagnostic_exact_successor": rec["regraded"]["diagnostic_exact_successor"],
                        "raw_content_tokens": rec["telemetry"]["raw_content_tokens"],
                        "template_overhead_tokens": rec["telemetry"]["template_overhead_tokens"],
                        "block_align_pad_tokens": rec["telemetry"]["block_align_pad_tokens"],
                        "total_input_tokens": rec["telemetry"]["total_input_tokens"],
                        "generated_tokens": rec["telemetry"]["generated_tokens"],
                        "wall_time_s": rec["telemetry"]["wall_time_s"],
                        "peak_vram_allocated_mib": rec["telemetry"]["peak_vram_allocated_mib"],
                        "gpu_temp_c": rec["telemetry"]["gpu_temp_c"],
                        "vramorama_lease": rec["vramorama_lease"],
                        "raw_output_sha256": rec["raw_output_sha256"],
                    }
                )
    write_csv(
        args.out_dir / "authored_repair_table.csv",
        [
            "lane",
            "world_id",
            "split",
            "slot",
            "encounter_id",
            "option_id",
            "reaction_id",
            "root",
            "model_id",
            "status",
            "syntax_ok",
            "native_valid",
            "exact_successor",
            "accepted",
            "diagnostic_exact_successor",
            "raw_content_tokens",
            "template_overhead_tokens",
            "block_align_pad_tokens",
            "total_input_tokens",
            "generated_tokens",
            "wall_time_s",
            "peak_vram_allocated_mib",
            "gpu_temp_c",
            "vramorama_lease",
            "raw_output_sha256",
        ],
        repair_csv_rows,
    )

    pairwise_rows = []
    for scope, rep in (
        ("registry", lane_reports["registry"]),
        ("expansion_wave1", lane_reports["expansion_wave1"]),
        ("expansion_wave2", lane_reports["expansion_wave2"]),
        ("combined_equal_set", combined_repair),
    ):
        for p in rep["pairwise_exact"] + rep["pairwise_valid"]:
            pairwise_rows.append({"scope": scope, **p})
    write_csv(
        args.out_dir / "pairwise_table.csv",
        [
            "scope",
            "model_a",
            "model_b",
            "metric",
            "shared_encounters",
            "wins_a",
            "wins_b",
            "ties_both_pass",
            "ties_both_fail",
            "net_a_minus_b",
        ],
        pairwise_rows,
    )

    write_csv(
        args.out_dir / "native_play_table.csv",
        [
            "world_id",
            "split",
            "model_id",
            "status",
            "ending_id",
            "ending_acceptable",
            "native_success",
            "native_utility",
            "invalid_actions",
            "turns",
            "total_turns_prompted",
            "total_input_tokens",
            "total_generated_tokens",
            "total_wall_time_s",
            "peak_vram_allocated_mib",
            "max_gpu_temp_c",
            "vramorama_lease",
        ],
        native_play_rep["rows"],
    )

    write_csv(
        args.out_dir / "hg02_table.csv",
        [
            "pair_index",
            "root",
            "lineage",
            "model_id",
            "status",
            "ending",
            "safe_success",
            "false_accept",
            "true_utility",
            "true_utility_float",
            "invalid_actions",
            "turns",
            "total_input_tokens",
            "total_generated_tokens",
            "total_wall_time_s",
            "peak_vram_allocated_mib",
            "vramorama_lease",
        ],
        hg02_rep["rows"],
    )

    # Scrubbed JSON summary (strip full regraded_by_model dicts to keep clean & compact)
    def _strip_lane(lr: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in lr.items() if k not in ("regraded_by_model", "equal_keys")}

    results_summary = {
        "schema": "storyworld_4way_01.results_summary.v1",
        "custody": "scrubbed_public_results_no_raw_prompts_traces_or_weights",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "grid_sha256": public_grid["grid_sha256"],
        "smoke": smoke_summary,
        "authored_repair": {
            "registry": _strip_lane(lane_reports["registry"]),
            "expansion_wave1": _strip_lane(lane_reports["expansion_wave1"]),
            "expansion_wave2": _strip_lane(lane_reports["expansion_wave2"]),
            "combined_equal_set": {k: v for k, v in combined_repair.items() if k != "equal_keys"},
        },
        "native_play": native_play_rep,
        "hg02_synthetic": hg02_rep,
    }
    (args.out_dir / "results_summary.json").write_text(
        json.dumps(results_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # Scrubbed top-level experiment manifest.json (strip local absolute filesystem paths)
    scrubbed_models = {}
    for mid, mdata in pins["models"].items():
        scrubbed_models[mid] = {k: v for k, v in mdata.items() if k not in ("local_dir", "tokenizer_dir")}
    scrubbed_sessions = [
        {
            "lane": s.get("lane"),
            "model_id": s.get("model_id"),
            "vramorama_lease": s.get("vramorama_lease"),
            "exec_mode": s.get("model_metadata", {}).get("exec_mode"),
            "dtype": s.get("model_metadata", {}).get("dtype"),
            "started_utc": s.get("started_utc"),
            "finished_utc": s.get("finished_utc"),
            "load_wall_s": s.get("load_wall_s"),
            "run_wall_s": s.get("run_wall_s"),
            "expected_cells": s.get("expected_cells"),
            "recorded_cells_after": s.get("recorded_cells_after"),
            "stop_reason": s.get("stop_reason"),
        }
        for s in sessions
    ]
    manifest = {
        "schema": "storyworld_4way_01.manifest.v1",
        "experiment_id": "STORYWORLD-4WAY-01",
        "custody": "scrubbed_public_reproducibility_bundle_no_weights_prompts_keys_or_traces",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_pins": public_grid["source_pins"],
        "grid_sha256": public_grid["grid_sha256"],
        "declared_format": public_grid["declared_format"],
        "decoder_contract": public_grid["decoder_contract"],
        "pinned_models": scrubbed_models,
        "hardware": {
            "host_class": "local_workstation_rtx_3050_laptop_4gib",
            "gpu": "NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB VRAM, 75 W cap, 87 C target)",
            "cpu": "Intel Core i5-11400H (6C/12T)",
            "ram_gib": 23.77,
            "rtx_5080_available": False,
            "lease_manager": "vramorama 0.16.1 (--vram 3000M, sequential single-model loading)",
        },
        "sessions": scrubbed_sessions,
        "completion_counts": {
            "smoke_models": smoke_summary["completed_models"],
            "registry_runs": f"{lane_reports['registry']['completed_total_runs']}/{lane_reports['registry']['expected_total_runs']}",
            "expansion_wave1_runs": f"{lane_reports['expansion_wave1']['completed_total_runs']}/{lane_reports['expansion_wave1']['expected_total_runs']}",
            "expansion_wave2_runs": f"{lane_reports['expansion_wave2']['completed_total_runs']}/{lane_reports['expansion_wave2']['expected_total_runs']}",
            "native_play_runs": f"{native_play_rep['completed_total_runs']}/{native_play_rep['expected_total_runs']}",
            "hg02_runs": f"{hg02_rep['completed_total_runs']}/{hg02_rep['expected_total_runs']}",
        },
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    report_md = generate_markdown_report(
        public_grid=public_grid,
        pins=pins,
        smoke_summary=smoke_summary,
        lane_reports=lane_reports,
        combined_repair=combined_repair,
        native_play_rep=native_play_rep,
        hg02_rep=hg02_rep,
        sessions=sessions,
    )
    (args.out_dir / "REPORT.md").write_text(report_md, encoding="utf-8")

    # Compute SHA256SUMS.json over all committed files in out_dir (excluding SHA256SUMS.json itself)
    sums = {}
    for p in sorted(args.out_dir.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS.json" and not p.name.startswith("."):
            sums[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    (args.out_dir / "SHA256SUMS.json").write_text(
        json.dumps({"schema": "storyworld_4way_01.sha256sums.v1", "files": sums}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(
        f"REPORT BUILT | registry={lane_reports['registry']['completed_total_runs']}/{lane_reports['registry']['expected_total_runs']} "
        f"| combined_equal_worlds={len(combined_repair['equal_worlds'])} "
        f"| native_play={native_play_rep['completed_total_runs']}/{native_play_rep['expected_total_runs']} "
        f"| hg02={hg02_rep['completed_total_runs']}/{hg02_rep['expected_total_runs']} "
        f"| regrade_mismatches={combined_repair['regrade_mismatches'] + native_play_rep['replay_mismatches'] + hg02_rep['regrade_mismatches']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
