"""AGONIST-09 Phase 2: Small prospective NPU tournament on 8 fresh, unseen verified roots.

Keeps ALL admission limits unchanged (`8 GiB` OS RAM buffer, `2.0x` runtime overhead, `commit < 92%`,
`D: >= 20 GB`, `0 MiB` GPU VRAM, `allow_confirm=False`).
Usage:
  - `--check-only` (default): audits fresh-root non-overlap & live host gate without starting NPU.
  - `--execute`: runs the 4-arm x 6-call tournament (`24` bounded NPU calls max) strictly when the
    live host satisfies every RAM/commit/disk/exclusive-NPU gate; tears down server cleanly in `finally:`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from agonist_bench.ag05_probe_design import build_probe_benchmark_cases  # noqa: E402
from agonist_bench.ag06b_class_validation import build_adjudicated_pair_panel  # noqa: E402
from agonist_bench.ag09_bandit_qd import QDArchive, evaluate_ope_dudik  # noqa: E402
from agonist_bench.ag09_phase2_panel import build_fresh_phase2_roots, score_fresh_root_response  # noqa: E402
from agonist_bench.ag09_scoreboard import compute_2d_pareto_frontier, select_by_frozen_utility  # noqa: E402
from agonist_bench.agonism_vehicles import load_agonism_catalysts  # noqa: E402
from agonist_bench.arch03_schemas import sha256_canonical  # noqa: E402
from agonist_bench.npu_executor import (  # noqa: E402
    DEFAULT_COMMIT_MAX_PCT,
    DEFAULT_DEXY_REPO,
    DEFAULT_DISK_D_FLOOR_GB,
    DEFAULT_EXEC_PORT,
    DEFAULT_FLM_DIR,
    DEFAULT_FLM_PORT,
    DEFAULT_MODELS_DIR,
    DEFAULT_OS_BUFFER_MIB,
    DEFAULT_OVERHEAD_FACTOR,
    NPU_MODEL_ALLOWLIST,
    _chat_completion,
    _http_get_ok,
    _kill_process_tree,
    _live_ram_commit,
    _tree_rss_gib,
    extract_json_obj,
)

ARMS: tuple[str, ...] = ("random_feasible", "novelty_first", "promptbreeder_evo", "qd_novelty_plus_eig_masked")
CALLS_PER_ARM = 8  # Balanced feasibility pilot: every arm evaluates all 8 fresh roots (32 calls max).
PHASE2_CHARGED_CUTOFFS_S: tuple[float, ...] = (60.0, 120.0, 240.0, 360.0, 600.0)
SEED = 20261226


def compute_cutoff_curve(
    events: list[dict[str, Any]],
    cutoffs_s: tuple[float, ...] = PHASE2_CHARGED_CUTOFFS_S,
) -> list[dict[str, Any]]:
    """Cumulative verified (N, V) by preregistered charged-time cutoffs (`npu_s + grader_wall_s`)."""
    cum_s = 0.0
    cum_n = 0.0
    cum_v = 0.0
    admitted = 0
    rows_at: list[tuple[float, float, float, int]] = []
    for ev in events:
        dt = float(ev.get("npu_s", 0.0)) + float(ev.get("grader_wall_ms", 0.0)) / 1000.0
        cum_s += dt
        cum_n += float(ev.get("marginal_N", 0.0))
        cum_v += float(ev.get("marginal_V", 0.0))
        if ev.get("admitted"):
            admitted += 1
        rows_at.append((cum_s, cum_n, cum_v, admitted))

    out: list[dict[str, Any]] = []
    for c in cutoffs_s:
        best = (0.0, 0.0, 0)
        for ts, cn, cv, adm in rows_at:
            if ts <= c:
                best = (cn, cv, adm)
        out.append({"cutoff_s": c, "cum_N": round(best[0], 4), "cum_V": round(best[1], 4), "admitted": best[2]})
    return out


def audit_panel_freshness(roots: list[dict[str, Any]]) -> dict[str, Any]:
    root_ids = {r["root_id"] for r in roots}
    ag05_ids = {c.root_id for c in build_probe_benchmark_cases()}
    ag06b_ids = {p["pair_id"] for p in build_adjudicated_pair_panel()}
    agm_ids = {c["catalyst_id"] for c in load_agonism_catalysts(allow_confirm=True)}
    return {
        "fresh_root_count": len(roots),
        "overlap_ag05": len(root_ids & ag05_ids),
        "overlap_ag06b": len(root_ids & ag06b_ids),
        "overlap_agonism_including_confirm": len(root_ids & agm_ids),
        "all_disjoint": len(root_ids & (ag05_ids | ag06b_ids | agm_ids)) == 0,
    }


def _build_balanced_arm_schedule(
    arm: str,
    roots: list[dict[str, Any]],
    rng: random.Random,
) -> list[tuple[dict[str, Any], float | None]]:
    """Return a balanced length-`len(roots)` schedule covering every fresh root exactly once.

    For `random_feasible`, samples a uniform random permutation without replacement and records
    exact conditional propensities `1 / (len(remaining))` per step (with marginal inclusion `1/k`).
    Deterministic arms (`novelty_first`, `promptbreeder_evo`) record `behavior_prob=None`.
    """
    if arm == "random_feasible":
        pool = list(roots)
        out: list[tuple[dict[str, Any], float | None]] = []
        while pool:
            idx = rng.randrange(len(pool))
            cond_p = round(1.0 / len(pool), 6)
            out.append((pool.pop(idx), cond_p))
        return out
    if arm == "novelty_first":
        # Order by canonical subject lexical hash (unique-subject diversity first, no EIG peeking).
        ordered = sorted(roots, key=lambda r: (r["domain_cluster"], r["canonical_subject"], r["root_id"]))
        return [(r, None) for r in ordered]
    if arm == "promptbreeder_evo":
        # Provisional declarative ordering: interleave families to probe mutation diversity early.
        ordered = sorted(roots, key=lambda r: (r["root_id"].split("-")[-1], r["family"]))
        return [(r, None) for r in ordered]
    # qd_novelty_plus_eig_masked: feasible-only niche+EIG order (all 8 fresh roots covered once).
    ordered = sorted(roots, key=lambda r: (-float(r["eig_bits"]), r["domain_cluster"], r["root_id"]))
    return [(r, None) for r in ordered]


def build_paired_root_comparison(
    events: list[dict[str, Any]],
    arm_a: str,
    arm_b: str,
) -> dict[str, Any]:
    """Compare two arms strictly on the shared `root_id` intersection (paired deltas + W/T/L)."""
    map_a = {e["root_id"]: e for e in events if e["arm"] == arm_a}
    map_b = {e["root_id"]: e for e in events if e["arm"] == arm_b}
    shared = sorted(set(map_a) & set(map_b))
    if not shared:
        return {"arm_a": arm_a, "arm_b": arm_b, "paired_roots": 0}
    wins = ties = losses = 0
    d_n: list[float] = []
    d_v: list[float] = []
    d_s: list[float] = []
    d_c: list[int] = []
    for rid in shared:
        ea, eb = map_a[rid], map_b[rid]
        dn = float(ea["marginal_N"]) - float(eb["marginal_N"])
        dv = float(ea["marginal_V"]) - float(eb["marginal_V"])
        ds = float(ea["npu_s"]) - float(eb["npu_s"])
        dc = int(bool(ea["correct"])) - int(bool(eb["correct"]))
        d_n.append(dn)
        d_v.append(dv)
        d_s.append(ds)
        d_c.append(dc)
        ja, jb = float(ea["joint_reward"]), float(eb["joint_reward"])
        if ja > jb + 1e-9:
            wins += 1
        elif jb > ja + 1e-9:
            losses += 1
        else:
            ties += 1
    n = len(shared)
    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "paired_roots": n,
        "shared_root_ids": shared,
        "wins_ties_losses_joint_NV": {"wins": wins, "ties": ties, "losses": losses},
        "mean_delta_N": round(sum(d_n) / n, 4),
        "mean_delta_V": round(sum(d_v) / n, 4),
        "mean_delta_npu_s": round(sum(d_s) / n, 3),
        "delta_correct_count": sum(d_c),
    }


def _pick_model(
    ram_free_mib: int | None,
    commit_pct: float | None,
    d_free_gb: float | None,
    *,
    os_buffer_mib: int = DEFAULT_OS_BUFFER_MIB,
) -> tuple[str | None, str]:
    if d_free_gb is None or d_free_gb < DEFAULT_DISK_D_FLOOR_GB:
        return None, f"disk_d_below_floor:{d_free_gb}"
    if ram_free_mib is None or commit_pct is None:
        return None, "ram_or_commit_unknown"
    if commit_pct >= DEFAULT_COMMIT_MAX_PCT:
        return None, f"commit_high:{commit_pct}%"
    budget_gib = max(0.0, (ram_free_mib - int(os_buffer_mib)) / 1024.0)
    for model in ("dory-1.0-4b-npu", "basil-1b-npu"):
        est = NPU_MODEL_ALLOWLIST[model]["disk_gib"] * DEFAULT_OVERHEAD_FACTOR
        if est <= budget_gib and (DEFAULT_MODELS_DIR / model).is_dir():
            return model, "ok"
    return None, f"ram_budget_insufficient:{budget_gib:.2f}GiB"


def _run_npu_tournament(
    model: str,
    roots: list[dict[str, Any]],
    out_dir: Path,
    max_tokens: int = 512,
    *,
    os_buffer_mib: int = DEFAULT_OS_BUFFER_MIB,
) -> dict[str, Any]:
    spec = NPU_MODEL_ALLOWLIST[model]
    ram_free_mib, _ = _live_ram_commit()
    budget_gib = max(0.0, ((ram_free_mib or 0) - int(os_buffer_mib)) / 1024.0)
    est_gib = spec["disk_gib"] * DEFAULT_OVERHEAD_FACTOR
    enforce_gib = round(min(budget_gib, max(est_gib * 1.15, spec["disk_gib"] + 0.5)), 2)

    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    srv_log = out_dir / f"p2_npu_{spec['cli_model']}_{ts}.log"
    env = os.environ.copy()
    eng = str(DEFAULT_DEXY_REPO / "shared" / "xdna2-deli-engine")
    env["PYTHONPATH"] = eng + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["NPU_DELI_MODELS_DIR"] = str(DEFAULT_MODELS_DIR)
    env["NPU_DELI_FLM_DIR"] = str(DEFAULT_FLM_DIR)
    cmd = [
        sys.executable, "-u", "-m", "npu_deli.openai_server",
        "--model", spec["cli_model"],
        "--model-dir", str(DEFAULT_MODELS_DIR / model),
        "--host", "127.0.0.1",
        "--port", str(DEFAULT_EXEC_PORT),
        "--mode", "fast",
        "--max-tokens", str(max_tokens),
    ]
    guard_trip: list[str] = []
    stop_wd = threading.Event()
    peak_rss = 0.0
    arm_rows: list[dict[str, Any]] = []
    all_events: list[dict[str, Any]] = []

    with srv_log.open("wb") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
        try:
            def _wd() -> None:
                nonlocal peak_rss
                while not stop_wd.wait(2.0):
                    if proc.poll() is not None:
                        return
                    fm, cp = _live_ram_commit()
                    rss = _tree_rss_gib(proc.pid)
                    if rss is not None and rss > peak_rss:
                        peak_rss = rss
                    if fm is not None and fm < int(os_buffer_mib):
                        guard_trip.append(f"ram_below_os_buffer:{fm}MiB<{int(os_buffer_mib)}MiB")
                    elif cp is not None and cp >= DEFAULT_COMMIT_MAX_PCT:
                        guard_trip.append(f"commit_high:{cp}%")
                    elif rss is not None and rss > enforce_gib:
                        guard_trip.append(f"tree_rss_limit:{rss}>{enforce_gib}")
                    if guard_trip:
                        _kill_process_tree(proc.pid)
                        return

            threading.Thread(target=_wd, daemon=True).start()
            deadline = time.monotonic() + 180.0
            ready = False
            while time.monotonic() < deadline:
                if guard_trip:
                    raise RuntimeError(f"guard_stopped_load:{guard_trip[0]}")
                if proc.poll() is not None:
                    raise RuntimeError(f"server_exited_rc={proc.returncode}")
                if _http_get_ok(f"http://127.0.0.1:{DEFAULT_EXEC_PORT}/v1/models", timeout_s=2.0):
                    ready = True
                    break
                time.sleep(2.0)
            if not ready:
                raise RuntimeError("server_ready_timeout")

            for arm_idx, arm in enumerate(ARMS):
                rng = random.Random(SEED + arm_idx)
                archive = QDArchive()
                schedule = _build_balanced_arm_schedule(arm, roots, rng)
                tot_s = 0.0
                tot_gen = 0
                fails = 0
                fail_s = 0.0
                fail_tok = 0
                g_tok = 0
                g_ms = 0.0
                viols = 0
                for step, (root, bprob) in enumerate(schedule):
                    if guard_trip:
                        raise RuntimeError(f"guard_stopped_mid_arm:{guard_trip[0]}")
                    t0 = time.perf_counter()
                    resp = _chat_completion(
                        DEFAULT_EXEC_PORT,
                        spec["cli_model"],
                        "Output ONLY one valid JSON object matching the requested schema.",
                        root["public_prompt"],
                        max_tokens=max_tokens,
                        timeout_s=240.0,
                    )
                    dt = time.perf_counter() - t0
                    choices = resp.get("choices") or []
                    txt = str(((choices[0].get("message") or {}).get("content")) if choices else "") or ""
                    comp_tok = int((resp.get("usage") or {}).get("completion_tokens") or 0)
                    parsed, _ = extract_json_obj(txt)
                    graded = score_fresh_root_response(
                        root, parsed, archive.items, generated_tokens=comp_tok, blind_index=step
                    )
                    archive.record(graded)
                    tot_s += dt
                    tot_gen += comp_tok
                    g_tok += graded["grader_tokens"]
                    g_ms += graded["grader_wall_ms"]
                    if not graded["admitted"]:
                        fails += 1
                        fail_s += dt
                        fail_tok += comp_tok
                    if graded["gates"]["provenance_ok"] == "FAIL" or graded["gates"]["privacy_ok"] == "FAIL":
                        viols += 1
                    ev = {
                        "arm": arm,
                        "step": step,
                        "root_id": root["root_id"],
                        "behavior_prob": bprob,
                        "joint_reward": round(graded["marginal_N"] + graded["marginal_V"], 6),
                        "marginal_N": graded["marginal_N"],
                        "marginal_V": graded["marginal_V"],
                        "correct": graded["correct"],
                        "npu_s": round(dt, 3),
                        "completion_tokens": comp_tok,
                        "grader_tokens": graded["grader_tokens"],
                        "grader_wall_ms": graded["grader_wall_ms"],
                        "admitted": graded["admitted"],
                    }
                    all_events.append(ev)
                grader_wall_s = g_ms / 1000.0
                total_charged_s = tot_s + grader_wall_s
                arm_evs = [e for e in all_events if e["arm"] == arm]
                arch_snap = {
                    "state_digest": archive.state_digest(),
                    "admitted": len(archive.items),
                    "negative_count": len(archive.negative_ledger),
                    "unique_niches": len(archive.niches),
                    "niche_keys": sorted([list(k) for k in archive.niches]),
                    "total_N": round(archive.total_N, 4),
                    "total_V": round(archive.total_V, 4),
                }
                arm_rows.append({
                    "policy_id": arm,
                    "roots_evaluated": len(schedule),
                    "archive_snapshot": arch_snap,
                    "cutoff_curve": compute_cutoff_curve(arm_evs),
                    "total_N": round(archive.total_N, 4),
                    "total_V": round(archive.total_V, 4),
                    "unique_niches": len(archive.niches),
                    "policy_gate_violations": viols,
                    "npu_seconds": round(tot_s, 2),
                    "grader_wall_s": round(grader_wall_s, 4),
                    "total_charged_seconds": round(total_charged_s, 2),
                    "gen_tokens_per_s": round(tot_gen / max(1e-6, tot_s), 3),
                    "peak_resident_gb": round(peak_rss, 3),
                    "failed_attempts": fails,
                    "failed_tokens": fail_tok,
                    "failed_seconds": round(fail_s, 2),
                    "grader_tokens": g_tok,
                    "N_per_machine_hour": round(archive.total_N * 3600.0 / max(1e-6, total_charged_s), 2),
                    "V_per_machine_hour": round(archive.total_V * 3600.0 / max(1e-6, total_charged_s), 2),
                })
        finally:
            stop_wd.set()
            if proc.poll() is None:
                _kill_process_tree(proc.pid)
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()

    rf_events = [e for e in all_events if e["arm"] == "random_feasible"]
    ope = evaluate_ope_dudik(
        rf_events,
        lambda _e: 1.0 / len(roots),
        lambda _e: 0.0,
        dm_target_fn=lambda _e: 0.0,
    )
    paired = [
        build_paired_root_comparison(all_events, "novelty_first", "random_feasible"),
        build_paired_root_comparison(all_events, "promptbreeder_evo", "random_feasible"),
        build_paired_root_comparison(all_events, "qd_novelty_plus_eig_masked", "random_feasible"),
        build_paired_root_comparison(all_events, "promptbreeder_evo", "novelty_first"),
        build_paired_root_comparison(all_events, "qd_novelty_plus_eig_masked", "novelty_first"),
    ]
    return {
        "status": "COMPLETED",
        "study_classification": "feasibility_pilot_not_statistically_decisive",
        "balanced_across_arms": True,
        "model": model,
        "peak_resident_gb": round(peak_rss, 3),
        "guard_trip": guard_trip or None,
        "scoreboard": arm_rows,
        "paired_root_comparisons": paired,
        "pareto_NV": compute_2d_pareto_frontier(arm_rows, x_key="total_N", y_key="total_V"),
        "selector_balanced": select_by_frozen_utility(arm_rows, w_N=0.5, w_V=0.5),
        "ope_random_feasible": ope,
        "events": all_events,
        "server_log": str(srv_log),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="Launch bounded NPU tournament if live RAM gates clear")
    ap.add_argument(
        "--os-buffer-gib",
        type=float,
        default=None,
        help="Override OS/misc/games free-RAM buffer in GiB (e.g. 6; env: AGONIST_OS_BUFFER_GIB)",
    )
    ap.add_argument("--out-dir", type=Path, default=Path(r"D:\tmp\agonist_stream\ag09_phase2"))
    args = ap.parse_args()

    os_buf_mib = max(0, round(args.os_buffer_gib * 1024.0)) if args.os_buffer_gib is not None else DEFAULT_OS_BUFFER_MIB
    roots = build_fresh_phase2_roots()
    freshness = audit_panel_freshness(roots)
    ram_free_mib, commit_pct = _live_ram_commit()
    d_free = round(shutil.disk_usage("D:/").free / 1e9, 2) if os.path.exists("D:/") else None
    busy = _http_get_ok(f"http://127.0.0.1:{DEFAULT_FLM_PORT}/v1/models", timeout_s=0.3) or _http_get_ok(
        f"http://127.0.0.1:{DEFAULT_EXEC_PORT}/v1/models", timeout_s=0.3
    )
    model, gate_why = _pick_model(ram_free_mib, commit_pct, d_free, os_buffer_mib=os_buf_mib)
    if busy:
        model, gate_why = None, "npu_busy_exclusive_lock"

    receipt: dict[str, Any] = {
        "schema": "datagoblin.agonist_09.phase2_tournament_receipt.v1",
        "checked_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "freshness_audit": freshness,
        "live_host": {
            "ram_free_mib": ram_free_mib,
            "os_buffer_mib": os_buf_mib,
            "npu_budget_gib_after_os_buffer": round(max(0.0, ((ram_free_mib or 0) - os_buf_mib) / 1024.0), 2),
            "commit_pct": commit_pct,
            "disk_d_free_gb": d_free,
            "npu_busy": busy,
        },
        "eligible_model": model,
        "gate_reason": gate_why,
        "admission_limits_unchanged": os_buf_mib == 8192,
        "gpu_training_launched": False,
    }
    if args.execute and model is not None and freshness["all_disjoint"]:
        receipt["tournament"] = _run_npu_tournament(model, roots, args.out_dir, os_buffer_mib=os_buf_mib)
    else:
        receipt["status"] = "DEFERRED_GATE_NOT_OPEN" if args.execute else "CHECK_ONLY_READY"

    receipt["receipt_sha256"] = sha256_canonical(receipt)
    out_path = BENCH_ROOT / "reports" / "ag09_phase2_tournament_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"PHASE2 freshness={freshness['all_disjoint']} model={model} why={gate_why} status={receipt.get('status')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
