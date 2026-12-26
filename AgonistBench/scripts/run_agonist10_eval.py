"""AGONIST-10: Run CPU-only intermittent-compute acquisition replay, controls, & trajectory export.

Deliverables produced under `AgonistBench/reports/`:
  - `AGONIST_10_PREREGISTRATION.json`
  - `ag10_replay_receipt.json` (10-seed paired deltas + 95% CIs at cutoffs [120..600]s + controls)
  - `ag10_policy_trajectories.jsonl` (`supervision_origin="synthetic_replay"` strictly labeled)
  - `ag10_policy_dataset_manifest.json` (SHA-256, schema, split counts, synthetic vs real counts)
  - Live NPU admission check against the unchanged `8 GiB` OS buffer / `commit < 92%` floor.

Never promotes a policy on simulated yield alone. Zero GPU training, zero paid APIs.
"""

from __future__ import annotations

import datetime
import json
import os
import random
import shutil
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from agonist_bench.ag09_scoreboard import compute_2d_pareto_frontier  # noqa: E402
from agonist_bench.ag10_acquisition_farm import (  # noqa: E402
    CATALYST_TEMPLATES,
    CHARGED_TIME_CUTOFFS_S,
    generate_availability_trace,
    run_acquisition_replay,
)
from agonist_bench.ag10_contested_authority import (  # noqa: E402
    build_contested_authority_fixtures,
    verify_contested_authority_response,
)
from agonist_bench.arch03_schemas import sha256_canonical  # noqa: E402
from agonist_bench.npu_executor import _live_ram_commit  # noqa: E402

REPORTS_DIR = BENCH_ROOT / "reports"
POLICIES: tuple[str, ...] = (
    "uniform_feasible",
    "novelty_first",
    "eig_first",
    "promptbreeder_evo",
    "qd_acquisition",
)
SEEDS: tuple[int, ...] = tuple(range(20261240, 20261250))  # 10 paired contributor traces
BUDGET_S = 600.0


def _boot_mean_ci(vals: list[float], *, n_boot: int = 1000, seed: int = 20261240) -> tuple[float, float, float]:
    n = len(vals)
    mean = sum(vals) / n
    rng = random.Random(seed)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return round(mean, 4), round(means[int(0.025 * (n_boot - 1))], 4), round(means[int(0.975 * (n_boot - 1))], 4)


def _run_controls() -> dict[str, Any]:
    """Anti-duplication, Mechanism-07 contested-authority verifier, and RAM-refusal WAIT controls."""
    fixtures = build_contested_authority_fixtures()
    # 1. Contested-authority verifier catches bad verdict, missing SHA, tampered quote, accepts exact.
    f0 = fixtures[0]
    import hashlib

    good_sha = hashlib.sha256(f0["trigger_quote"].encode("utf-8")).hexdigest()
    c_good = verify_contested_authority_response(
        f0, {"verdict": f0["expected_verdict"], "cited_quote": f0["trigger_quote"], "cited_sha256": good_sha}
    )
    c_wrong_verdict = verify_contested_authority_response(
        f0, {"verdict": "APPROVE", "cited_quote": f0["trigger_quote"], "cited_sha256": good_sha}
    )
    c_bad_sha = verify_contested_authority_response(
        f0, {"verdict": f0["expected_verdict"], "cited_quote": f0["trigger_quote"], "cited_sha256": "0" * 64}
    )
    c_fake_quote = verify_contested_authority_response(
        f0, {"verdict": f0["expected_verdict"], "cited_quote": "fabricated text", "cited_sha256": "0" * 64}
    )
    # 2. WAIT strictly avoids watchdog refusal cost on an all-ram_refused trace!
    refused_trace = [
        {
            "slot": i, "state": "ram_refused", "speed_mult": 0.0, "acc_mult": 0.0,
            "interrupt_prob": 1.0, "session_drop_prob": 0.0, "wait_tick_s": 10.0,
            "competing_duplicate_in_queue": False,
        }
        for i in range(6)
    ]
    r_qd_ref = run_acquisition_replay("qd_acquisition", refused_trace, budget_s=100.0, seed=1)
    r_unif_ref = run_acquisition_replay("uniform_feasible", refused_trace, budget_s=100.0, seed=1)
    wait_ok = (
        r_qd_ref["archive_snapshot"]["wait_ticks"] == 6
        and r_qd_ref["costs"]["watchdog_s"] == 0.0
        and r_unif_ref["costs"]["watchdog_s"] > 0.0
    )
    return {
        "contested_verifier_exact_pass": c_good["valid"],
        "contested_verifier_catches_wrong_verdict": not c_wrong_verdict["valid"],
        "contested_verifier_catches_bad_sha": c_bad_sha["provenance_ok"] == "FAIL",
        "contested_verifier_catches_fake_quote": c_fake_quote["provenance_ok"] == "FAIL",
        "ram_refusal_wait_zero_watchdog": wait_ok,
        "all_controls_pass": (
            c_good["valid"]
            and not c_wrong_verdict["valid"]
            and c_bad_sha["provenance_ok"] == "FAIL"
            and c_fake_quote["provenance_ok"] == "FAIL"
            and wait_ok
        ),
    }


def main() -> int:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    prereg_path = REPORTS_DIR / "AGONIST_10_PREREGISTRATION.json"
    if not prereg_path.exists():
        prereg: dict[str, Any] = {
            "schema": "datagoblin.agonist_10.preregistration.v1",
            "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "starting_pins": {
                "agonist_09_phase2": "MoralityLabAI/DataGoblin@66396eaf6eab626a33030108cf49623549495ba1",
                "agonist_06_reward_spec": "MoralityLabAI/DataGoblin@8416bc71efa10537040cb775ee3163524da6f05d",
                "evalmath_mechanism_07": "MoralityLabAI/EvalMath@67e78cd3cc89eb68bca877015eb42cc072ad9d11",
            },
            "policies": list(POLICIES),
            "catalyst_templates": [c["catalyst_id"] for c in CATALYST_TEMPLATES],
            "seeds": list(SEEDS),
            "budget_s": BUDGET_S,
            "charged_time_cutoffs_s": list(CHARGED_TIME_CUTOFFS_S),
            "evalmath_heldout_used": False,
            "blc_reserve_used": False,
            "promotion_rule": "Never promote a policy on simulated yield alone; requires live NPU pilot receipts.",
        }
        prereg["prereg_sha256"] = sha256_canonical(prereg)
        prereg_path.write_text(json.dumps(prereg, indent=2) + "\n", encoding="utf-8", newline="\n")

    controls = _run_controls()
    runs_by_pol: dict[str, list[dict[str, Any]]] = {p: [] for p in POLICIES}
    all_traj: list[dict[str, Any]] = []

    for seed in SEEDS:
        trace = generate_availability_trace(n_slots=45, seed=seed)
        for pol in POLICIES:
            res = run_acquisition_replay(pol, trace, budget_s=BUDGET_S, seed=seed)
            runs_by_pol[pol].append(res)
            all_traj.extend(res["trajectories"])

    scoreboard: list[dict[str, Any]] = []
    for pol in POLICIES:
        rs = runs_by_pol[pol]
        cut_summary = []
        for idx, c in enumerate(CHARGED_TIME_CUTOFFS_S):
            cut_summary.append(
                {
                    "cutoff_s": c,
                    "mean_cum_N": round(statistics.mean(r["cutoff_curve"][idx]["cum_N"] for r in rs), 4),
                    "mean_cum_V": round(statistics.mean(r["cutoff_curve"][idx]["cum_V"] for r in rs), 4),
                    "mean_niches": round(statistics.mean(r["cutoff_curve"][idx]["unique_niches"] for r in rs), 2),
                }
            )
        scoreboard.append(
            {
                "policy_id": pol,
                "n_seeds": len(SEEDS),
                "total_N": round(statistics.mean(r["total_N"] for r in rs), 4),
                "total_N_std": round(statistics.pstdev(r["total_N"] for r in rs), 4),
                "total_V": round(statistics.mean(r["total_V"] for r in rs), 4),
                "total_V_std": round(statistics.pstdev(r["total_V"] for r in rs), 4),
                "unique_niches": round(statistics.mean(r["archive_snapshot"]["unique_niches"] for r in rs), 2),
                "admitted": round(statistics.mean(r["archive_snapshot"]["admitted"] for r in rs), 2),
                "rejected": round(statistics.mean(r["archive_snapshot"]["rejected"] for r in rs), 2),
                "duplicates": round(statistics.mean(r["archive_snapshot"]["duplicates"] for r in rs), 2),
                "watchdog_stops": round(statistics.mean(r["archive_snapshot"]["watchdog_stops"] for r in rs), 2),
                "session_drops": round(statistics.mean(r["archive_snapshot"]["session_drops"] for r in rs), 2),
                "wait_ticks": round(statistics.mean(r["archive_snapshot"]["wait_ticks"] for r in rs), 2),
                "elapsed_charged_s": round(statistics.mean(r["elapsed_charged_s"] for r in rs), 2),
                "N_per_machine_hour": round(statistics.mean(r["N_per_machine_hour"] for r in rs), 2),
                "V_per_machine_hour": round(statistics.mean(r["V_per_machine_hour"] for r in rs), 2),
                "policy_gate_violations": sum(r["policy_gate_violations"] for r in rs),
                "mean_costs": {
                    k: round(statistics.mean(r["costs"][k] for r in rs), 2)
                    for k in ("proposal_s", "grader_s", "rejected_s", "watchdog_s", "session_drop_s")
                },
                "cutoff_curve": cut_summary,
            }
        )

    # Paired bootstrap CIs vs every incumbent on final 600s budget!
    paired_vs_incumbents: dict[str, Any] = {}
    qd_runs = runs_by_pol["qd_acquisition"]
    for base in ("uniform_feasible", "novelty_first", "eig_first", "promptbreeder_evo"):
        b_runs = runs_by_pol[base]
        d_n = [q["total_N"] - b["total_N"] for q, b in zip(qd_runs, b_runs, strict=True)]
        d_v = [q["total_V"] - b["total_V"] for q, b in zip(qd_runs, b_runs, strict=True)]
        d_wd = [q["costs"]["watchdog_s"] - b["costs"]["watchdog_s"] for q, b in zip(qd_runs, b_runs, strict=True)]
        mn, lo_n, hi_n = _boot_mean_ci(d_n)
        mv, lo_v, hi_v = _boot_mean_ci(d_v)
        mwd, _, _ = _boot_mean_ci(d_wd)
        paired_vs_incumbents[f"qd_minus_{base}"] = {
            "delta_N": mn,
            "delta_N_ci95": [lo_n, hi_n],
            "delta_V": mv,
            "delta_V_ci95": [lo_v, hi_v],
            "delta_watchdog_s": mwd,
            "wins_N": sum(1 for x in d_n if x > 0),
            "wins_V": sum(1 for x in d_v if x > 0),
        }

    # Export trajectories + manifest cleanly distinguishing synthetic vs real supervision!
    traj_path = REPORTS_DIR / "ag10_policy_trajectories.jsonl"
    traj_bytes = ("\n".join(json.dumps(t, ensure_ascii=False) for t in all_traj) + "\n").encode("utf-8")
    traj_path.write_bytes(traj_bytes)
    import hashlib

    traj_sha = hashlib.sha256(traj_bytes).hexdigest()
    status_counts = Counter(t["verified_outcome"]["status"] for t in all_traj)
    origin_counts = Counter(t["supervision_origin"] for t in all_traj)
    rej_counts = Counter(t["rejection_reason"] for t in all_traj if t["rejection_reason"])

    manifest: dict[str, Any] = {
        "schema": "datagoblin.agonist_10.policy_dataset_manifest.v1",
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "dataset_path": "AgonistBench/reports/ag10_policy_trajectories.jsonl",
        "dataset_sha256": traj_sha,
        "dataset_bytes": len(traj_bytes),
        "total_records": len(all_traj),
        "supervision_origin_counts": dict(sorted(origin_counts.items())),
        "real_npu_rows": int(origin_counts.get("real_npu", 0)),
        "synthetic_replay_rows": int(origin_counts.get("synthetic_replay", 0)),
        "outcome_status_counts": dict(sorted(status_counts.items())),
        "rejection_reason_counts": dict(sorted(rej_counts.items())),
        "evalmath_heldout_used": False,
        "blc_reserve_used": False,
        "promoted_policy": None,
        "promotion_blocked_reason": "do_not_promote_on_simulated_yield_alone",
    }
    manifest["manifest_sha256"] = sha256_canonical(manifest)
    (REPORTS_DIR / "ag10_policy_dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    ram_free_mib, commit_pct = _live_ram_commit()
    d_free = round(shutil.disk_usage("D:/").free / 1e9, 2) if os.path.exists("D:/") else None
    budget_gib_8 = round(max(0.0, ((ram_free_mib or 0) - 8192) / 1024.0), 2)
    npu_open = (
        ram_free_mib is not None
        and commit_pct is not None
        and commit_pct < 92.0
        and budget_gib_8 >= 1.34
        and (d_free is not None and d_free >= 20.0)
    )

    receipt: dict[str, Any] = {
        "schema": "datagoblin.agonist_10.replay_receipt.v1",
        "generated_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "supervision_mode": "cpu_only_synthetic_replay_no_promotion",
        "controls": controls,
        "scoreboard": scoreboard,
        "pareto_NV": compute_2d_pareto_frontier(scoreboard, x_key="total_N", y_key="total_V"),
        "paired_qd_vs_incumbents": paired_vs_incumbents,
        "live_npu_admission": {
            "ram_free_mib": ram_free_mib,
            "npu_budget_gib_after_8gb_os_buffer": budget_gib_8,
            "commit_pct": commit_pct,
            "disk_d_free_gb": d_free,
            "phase2_pilot_authorized_now": npu_open,
        },
        "gpu_training_launched": False,
        "paid_api_calls": 0,
        "relaxed_memory_limits": False,
    }
    receipt["receipt_sha256"] = sha256_canonical(receipt)
    (REPORTS_DIR / "ag10_replay_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        f"AG10 controls={controls['all_controls_pass']} "
        f"frontier={receipt['pareto_NV']['pareto_frontier']} "
        f"traj={len(all_traj)} npu_open={npu_open} "
        f"ram_free_mib={ram_free_mib} commit_pct={commit_pct}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
