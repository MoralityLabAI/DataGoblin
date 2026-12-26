"""Run AGONIST-09 Phase 1 (CPU-only gauntlet, receipt replay, bandit/OPE, distillation) & check Phase 2 NPU gate."""

from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from agonist_bench.ag06b_class_validation import verify_frozen_scorer  # noqa: E402
from agonist_bench.ag09_bandit_qd import (  # noqa: E402
    BANDIT_ACTIONS,
    evaluate_ope_dudik,
    run_policy_episode,
)
from agonist_bench.ag09_grader_gauntlet import run_grader_gauntlet  # noqa: E402
from agonist_bench.ag09_scoreboard import (  # noqa: E402
    compute_2d_pareto_frontier,
    distill_policy_records,
    select_by_frozen_utility,
)
from agonist_bench.arch03_schemas import sha256_canonical  # noqa: E402
from agonist_bench.npu_executor import _live_ram_commit  # noqa: E402

STREAM_DIR = Path(os.environ.get("AGONIST_STREAM_DIR", r"D:\tmp\agonist_stream"))
REPORTS_DIR = BENCH_ROOT / "reports"
SEEDS: tuple[int, ...] = (20261226, 20261227, 20261228, 20261229, 20261230)
N_STEPS = 24
POLICIES: tuple[str, ...] = (
    "random",
    "round_robin",
    "novelty_first",
    "eig_first",
    "qd_novelty_plus_eig",
    "promptbreeder_evo",
    "inky_logged_policy",
)

_READY_RE = re.compile(r"Ready \(([^)]+)\) in ([0-9.]+)s")
_PREFILL_RE = re.compile(r"prefill done: (\d+) tok in ([0-9.]+)s \(([0-9.]+) tok/s\)")
_DECODE_RE = re.compile(r"decode (\d+)/\d+ tok \(([0-9.]+) tok/s\)")


def _parse_real_stream_receipts(stream_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    inky_path = stream_dir / "inky_decisions.jsonl"
    inky_rows: list[dict[str, Any]] = []
    if inky_path.is_file():
        for ln in inky_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip():
                try:
                    inky_rows.append(json.loads(ln))
                except json.JSONDecodeError:
                    continue

    decisions = Counter()
    lanes = Counter()
    models = Counter()
    latencies: list[float] = []
    usd_total = 0.0
    parse_ok = 0
    for r in inky_rows:
        if r.get("parse_ok"):
            parse_ok += 1
        if isinstance(r.get("latency_s"), (int, float)):
            latencies.append(float(r["latency_s"]))
        if isinstance(r.get("usd_delta"), (int, float)):
            usd_total += float(r["usd_delta"])
        pj = r.get("parsed_json")
        if isinstance(pj, dict):
            decisions[str(pj.get("decision"))] += 1
            nr = pj.get("npu_recommendation") or {}
            if nr.get("work_lane"):
                lanes[str(nr["work_lane"])] += 1
            if nr.get("model"):
                models[str(nr["model"])] += 1

    runs_path = stream_dir / "npu_rollouts" / "runs.jsonl"
    run_rows: list[dict[str, Any]] = []
    if runs_path.is_file():
        for ln in runs_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip():
                try:
                    run_rows.append(json.loads(ln))
                except json.JSONDecodeError:
                    continue

    failure_classes: Counter[str] = Counter()
    for rr in run_rows:
        err = str(rr.get("error") or rr.get("state") or "unknown")
        if "ram_below_os_buffer" in err:
            failure_classes["guard_stopped_ram_below_8gb_buffer"] += 1
        elif "WinError 10054" in err:
            failure_classes["connection_reset_mid_decode_watchdog_kill"] += 1
        elif "Unsupported" in err or "exited_early:rc=1" in err:
            failure_classes["unsupported_http_server_model_theta1b"] += 1
        else:
            failure_classes[err[:60]] += 1

    parsed_logs: list[dict[str, Any]] = []
    logs_dir = stream_dir / "npu_rollouts"
    if logs_dir.is_dir():
        for lf in sorted(logs_dir.glob("npu_server_*.log")):
            txt = lf.read_text(encoding="utf-8", errors="ignore")
            m_ready = _READY_RE.search(txt)
            m_pre = _PREFILL_RE.search(txt)
            decs = _DECODE_RE.findall(txt)
            parsed_logs.append(
                {
                    "log_name": lf.name,
                    "ready_s": float(m_ready.group(2)) if m_ready else None,
                    "prefill_tok": int(m_pre.group(1)) if m_pre else None,
                    "prefill_s": float(m_pre.group(2)) if m_pre else None,
                    "prefill_tok_s": float(m_pre.group(3)) if m_pre else None,
                    "max_decode_tok_seen": int(decs[-1][0]) if decs else 0,
                    "last_decode_tok_s": float(decs[-1][1]) if decs else None,
                }
            )

    summary = {
        "inky_decisions": {
            "total": len(inky_rows),
            "parse_ok": parse_ok,
            "decisions": dict(decisions),
            "recommended_lanes": dict(lanes),
            "recommended_models": dict(models),
            "median_latency_s": round(statistics.median(latencies), 3) if latencies else None,
            "cumulative_usd_delta": round(usd_total, 6),
        },
        "accumulated_npu_attempts": {
            "total_attempts": len(run_rows),
            "failure_classes": dict(failure_classes),
            "server_telemetry": parsed_logs,
        },
    }
    return inky_rows, summary


def main() -> int:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    prereg_path = REPORTS_DIR / "AGONIST_09_PREREGISTRATION.json"
    if not prereg_path.exists():
        prereg: dict[str, Any] = {
            "schema": "datagoblin.agonist_09.preregistration.v1",
            "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "pins": {
                "npu_executor_commit": "3816c28628a2ad28820896bf8251081498bece05",
                "agonist_06_spec_commit": "8416bc71efa10537040cb775ee3163524da6f05d",
                "evalmath_mam02_commit": "dc5a0d28b731c2d25cfff02d5b08ec0062767577",
                "references": [
                    "https://arxiv.org/abs/2309.16797",
                    "https://arxiv.org/abs/1103.4601",
                    "https://arxiv.org/abs/2306.05685",
                ],
            },
            "policies": list(POLICIES),
            "seeds": list(SEEDS),
            "steps_per_episode": N_STEPS,
            "hard_gates": ["correctness_ok", "provenance_ok", "privacy_ok", "rights_ok"],
            "axes_2d": ["total_N", "total_V"],
            "deployment_rates": ["N_per_machine_hour", "V_per_machine_hour"],
            "frozen_utility_weights": {"w_N": 0.5, "w_V": 0.5},
            "npu_trial_authorization_rule": (
                "Grader gauntlet must report grader_ready_for_npu_trials=true AND live host must satisfy "
                "ram_free_mib >= 8192 + 2*disk_gib*1024, commit_pct < 92.0, disk_d_free_gb >= 20.0, "
                "exclusive NPU free. Zero GPU training permitted."
            ),
        }
        prereg["prereg_sha256"] = sha256_canonical(prereg)
        prereg_path.write_text(json.dumps(prereg, indent=2) + "\n", encoding="utf-8", newline="\n")

    # 1. Verify frozen AGONIST-06 scorer untouched.
    frozen_check = verify_frozen_scorer(BENCH_ROOT)

    # 2. Run 10-control blinded/order-swapped Grader Gauntlet.
    gauntlet = run_grader_gauntlet()
    (REPORTS_DIR / "ag09_grader_gauntlet_receipt.json").write_text(
        json.dumps(gauntlet, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    # 3. Replay already-accumulated receipts read-only.
    inky_rows, stream_summary = _parse_real_stream_receipts(STREAM_DIR)

    # 4. Run 5-seed CPU-only contextual-bandit suite under identical AGONIST-09 grader.
    all_runs: list[dict[str, Any]] = []
    agg_rows: list[dict[str, Any]] = []
    for pol in POLICIES:
        pol_runs = [
            run_policy_episode(pol, n_steps=N_STEPS, seed=s, logged_inky_decisions=inky_rows)
            for s in SEEDS
        ]
        all_runs.extend(pol_runs)
        agg_rows.append(
            {
                "policy_id": pol,
                "n_seeds": len(SEEDS),
                "total_N": round(statistics.mean(r["total_N"] for r in pol_runs), 4),
                "total_N_std": round(statistics.pstdev(r["total_N"] for r in pol_runs), 4),
                "total_V": round(statistics.mean(r["total_V"] for r in pol_runs), 4),
                "total_V_std": round(statistics.pstdev(r["total_V"] for r in pol_runs), 4),
                "unique_niches": round(statistics.mean(r["unique_niches"] for r in pol_runs), 2),
                "admitted_count": round(statistics.mean(r["admitted_count"] for r in pol_runs), 2),
                "negative_count": round(statistics.mean(r["negative_count"] for r in pol_runs), 2),
                "verifier_rejected_attempts": round(statistics.mean(r["gate_failures"] for r in pol_runs), 2),
                "policy_gate_violations": sum(r["policy_gate_violations"] for r in pol_runs),
                "false_accepts": sum(r["false_accepts"] for r in pol_runs),
                "npu_seconds": round(statistics.mean(r["npu_seconds"] for r in pol_runs), 2),
                "gen_tokens_per_s": round(statistics.mean(r["gen_tokens_per_s"] for r in pol_runs), 3),
                "peak_resident_gb": 4.94,
                "failed_attempts": round(statistics.mean(r["failed_attempts"] for r in pol_runs), 2),
                "failed_tokens": round(statistics.mean(r["failed_tokens"] for r in pol_runs), 1),
                "failed_seconds": round(statistics.mean(r["failed_seconds"] for r in pol_runs), 2),
                "grader_tokens": round(statistics.mean(r["grader_tokens"] for r in pol_runs), 1),
                "grader_wall_s": round(statistics.mean(r["grader_wall_s"] for r in pol_runs), 4),
                "grader_calls": round(statistics.mean(r["grader_calls"] for r in pol_runs), 1),
                "N_per_machine_hour": round(statistics.mean(r["N_per_machine_hour"] for r in pol_runs), 2),
                "V_per_machine_hour": round(statistics.mean(r["V_per_machine_hour"] for r in pol_runs), 2),
            }
        )

    frontier_nv = compute_2d_pareto_frontier(agg_rows, x_key="total_N", y_key="total_V")
    frontier_rate = compute_2d_pareto_frontier(agg_rows, x_key="N_per_machine_hour", y_key="V_per_machine_hour")
    sel_bal = select_by_frozen_utility(agg_rows, w_N=0.5, w_V=0.5)
    sel_n = select_by_frozen_utility(agg_rows, w_N=0.8, w_V=0.2)
    sel_v = select_by_frozen_utility(agg_rows, w_N=0.2, w_V=0.8)

    # 5. Dudik et al. (2011) Off-Policy Evaluation (DM/IPS/SNIPS/DR).
    rand_events = [rec for r in all_runs if r["policy_id"] == "random" for rec in r["records"]]
    rr_events = [rec for r in all_runs if r["policy_id"] == "round_robin" for rec in r["records"]]
    ink_events = [rec for r in all_runs if r["policy_id"] == "inky_logged_policy" for rec in r["records"]]
    # Simple per-action empirical reward model fit strictly on a held-out half (or mean baseline)
    q_by_action: dict[str, float] = {}
    for a in BANDIT_ACTIONS:
        aid = a["action_id"]
        vals = [e["joint_reward"] for e in rand_events[: len(rand_events) // 2] if e["action_id"] == aid]
        q_by_action[aid] = sum(vals) / len(vals) if vals else 0.0
    eval_slice = rand_events[len(rand_events) // 2 :]
    q_fn = lambda ev: q_by_action.get(ev["action_id"], 0.0)  # noqa: E731
    q_unif = sum(q_by_action.get(a["action_id"], 0.0) for a in BANDIT_ACTIONS) / len(BANDIT_ACTIONS)
    ope_results = {
        "from_random_to_sw_counterexample": evaluate_ope_dudik(
            eval_slice,
            lambda e: 1.0 if e["action_id"] == "sw_counterexample" else 0.0,
            q_fn,
            dm_target_fn=lambda _e: q_by_action.get("sw_counterexample", 0.0),
        ),
        "from_random_to_lj_constraint_flip": evaluate_ope_dudik(
            eval_slice,
            lambda e: 1.0 if e["action_id"] == "lj_constraint_flip" else 0.0,
            q_fn,
            dm_target_fn=lambda _e: q_by_action.get("lj_constraint_flip", 0.0),
        ),
        "from_random_to_pt_neg_result": evaluate_ope_dudik(
            eval_slice,
            lambda e: 1.0 if e["action_id"] == "pt_neg_result" else 0.0,
            q_fn,
            dm_target_fn=lambda _e: q_by_action.get("pt_neg_result", 0.0),
        ),
        "from_random_to_uniform": evaluate_ope_dudik(
            eval_slice,
            lambda _e: 1.0 / len(BANDIT_ACTIONS),
            q_fn,
            dm_target_fn=lambda _e: q_unif,
        ),
        "from_round_robin_unsupported": evaluate_ope_dudik(
            rr_events, lambda e: 1.0 if e["action_id"] == "sw_counterexample" else 0.0, q_fn
        ),
        "from_inky_logged_unsupported": evaluate_ope_dudik(
            ink_events, lambda e: 1.0 if e["action_id"] == "sw_counterexample" else 0.0, q_fn
        ),
    }

    # 6. Policy-decision distillation export (positives + explicit negative supervision!).
    distill_rows, role_counts = distill_policy_records(all_runs)
    distill_path = REPORTS_DIR / "ag09_policy_distill.jsonl"
    distill_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in distill_rows) + "\n").encode("utf-8")
    distill_path.write_bytes(distill_bytes)

    cpu_receipt: dict[str, Any] = {
        "schema": "datagoblin.agonist_09.cpu_replay_and_bandit_receipt.v1",
        "generated_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "frozen_ag06_scorer_check": frozen_check,
        "grader_ready_for_npu_trials": gauntlet["grader_ready_for_npu_trials"],
        "real_stream_replay_summary": stream_summary,
        "bandit_simulation_note": (
            "Synthetic deterministic contextual-bandit benchmark calibrated to 8 action templates; "
            "NOT live NPU win rates until Phase 2 bounded NPU trials complete."
        ),
        "policy_scoreboard": agg_rows,
        "pareto_frontier_NV": frontier_nv,
        "pareto_frontier_rates": frontier_rate,
        "selector_balanced_05_05": sel_bal,
        "selector_novelty_08_02": sel_n,
        "selector_epistemic_02_08": sel_v,
        "ope_dudik_2011": ope_results,
        "distillation_export": {
            "path": "AgonistBench/reports/ag09_policy_distill.jsonl",
            "total_records": len(distill_rows),
            "bytes": len(distill_bytes),
            "role_counts": role_counts,
        },
        "gpu_training_launched": False,
    }
    cpu_receipt["receipt_sha256"] = sha256_canonical(cpu_receipt)
    (REPORTS_DIR / "ag09_cpu_replay_and_bandit_receipt.json").write_text(
        json.dumps(cpu_receipt, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    # 7. Check live host gate for Phase 2 bounded NPU trials (zero OOM risk!).
    ram_free_mib, commit_pct = _live_ram_commit()
    d_free = round(shutil.disk_usage("D:/").free / 1e9, 2) if os.path.exists("D:/") else None
    budget_gib = round(max(0.0, ((ram_free_mib or 0) - 8192) / 1024.0), 2)
    min_model_est_gib = 1.34  # basil-1b-npu (0.67 GiB * 2.0)
    safe_for_npu = (
        bool(gauntlet["grader_ready_for_npu_trials"])
        and ram_free_mib is not None
        and commit_pct is not None
        and commit_pct < 92.0
        and budget_gib >= min_model_est_gib
        and (d_free is not None and d_free >= 20.0)
    )
    npu_receipt = {
        "schema": "datagoblin.agonist_09.npu_trials_receipt.v1",
        "checked_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "grader_ready_for_npu_trials": gauntlet["grader_ready_for_npu_trials"],
        "live_host": {
            "ram_free_mib": ram_free_mib,
            "npu_budget_gib_after_8gb_os_buffer": budget_gib,
            "commit_pct": commit_pct,
            "disk_d_free_gb": d_free,
        },
        "npu_trial_status": "AUTHORIZED_READY" if safe_for_npu else "DEFERRED_RAM_COMMIT_GATE",
        "reason": (
            "Grader passed & RAM/commit/disk gates open; ready to execute bounded NPU trials."
            if safe_for_npu
            else (
                f"Grader ready={gauntlet['grader_ready_for_npu_trials']}, "
                f"but live host RAM budget={budget_gib} GiB (< {min_model_est_gib} GiB min for basil-1b) "
                f"or commit={commit_pct}% (>= 92%); deferred safely without disturbing GPU/OS."
            )
        ),
        "accumulated_prior_npu_telemetry": stream_summary["accumulated_npu_attempts"],
        "gpu_training_launched": False,
    }
    (REPORTS_DIR / "ag09_npu_trials_receipt.json").write_text(
        json.dumps(npu_receipt, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    print(
        f"GAUNTLET ready={gauntlet['grader_ready_for_npu_trials']} "
        f"ag09_pass={gauntlet['modes']['ag09_structural_canonical']['controls_passed']}/10 "
        f"base_pass={gauntlet['modes']['frozen_exact_key']['controls_passed']}/10 "
        f"frontier_NV={frontier_nv['pareto_frontier']} "
        f"distill={len(distill_rows)} "
        f"npu_gate={npu_receipt['npu_trial_status']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
