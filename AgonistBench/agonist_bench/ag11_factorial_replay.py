"""AGONIST-11 Factorial Replay Engine (`4 TimingPolicy x 5 QuestionPolicy`, 6 Host Regimes).

Evaluates Axis 1 (`when to work`) and Axis 2 (`what to ask`) independently under identical:
  - 12 fresh train/dev contested-authority roots (AG10; zero EvalMath held-out / BLC reserves)
  - Universal verified `(root_id, catalyst_id)` + `rephrase_existing` masking across ALL 5 QuestionPolicies
  - Host VRAMorama / OS RAM / commit / CPU / disk / exclusive-NPU guardrails

Strictly reports:
  - 3D Pareto frontier `(max total_N, max total_V, min elapsed_charged_s)` over gate-passing rows only
  - Non-compensatory constraints OUTSIDE the frontier scalar:
    `policy_gate_violations`, `watchdog_waste_s`, `foreground_interference_events`
  - Separate `wall_clock_s` (includes `WAIT`) and `active_compute_s` (excludes `WAIT`)
  - Axis 1 and Axis 2 marginal main effects per regime
  - `supervision_origin = "synthetic_replay"` (never conflated with `real_npu` rollouts)
"""

from __future__ import annotations

import math
import random
import statistics
from collections import Counter
from collections.abc import Sequence
from typing import Any

from agonist_bench.ag10_acquisition_farm import CATALYST_TEMPLATES
from agonist_bench.ag10_contested_authority import build_contested_authority_fixtures
from agonist_bench.ag11_factored_policy import (
    PRIMARY_CHECKPOINT_ID,
    QUESTION_POLICIES,
    TIMING_POLICIES,
    ArchiveStateView,
    QuestionPolicyId,
    TimingPolicyId,
    compute_3d_pareto_frontier,
    decide_question,
    decide_timing,
    estimate_candidate_metrics,
    mask_verified_candidates,
)
from agonist_bench.ag11_replay_fixtures import REPLAY_REGIMES, SLOT_ARCHETYPES, gate_from_archetype
from agonist_bench.arch03_schemas import sha256_canonical

AG11_TRAJ_SCHEMA = "datagoblin.agonist_11.replay_trajectory.v1"
AG11_SEEDS: tuple[int, ...] = tuple(range(20261250, 20261260))
AG11_SLOTS_PER_TRACE = 45
AG11_BUDGET_S = 600.0
AG11_CUTOFFS_S: tuple[float, ...] = (120.0, 240.0, 360.0, 480.0, 600.0)


def generate_regime_trace(
    regime: dict[str, Any],
    *,
    n_slots: int = AG11_SLOTS_PER_TRACE,
    seed: int = 20261250,
) -> list[dict[str, Any]]:
    """Generate a deterministic slot trace for one host-contention regime."""
    rng = random.Random(seed)
    weights_map: dict[str, float] = regime["slot_weights"]
    names = list(weights_map.keys())
    cum_w: list[float] = []
    acc = 0.0
    for nm in names:
        acc += float(weights_map[nm])
        cum_w.append(acc)

    trace: list[dict[str, Any]] = []
    for idx in range(n_slots):
        u = rng.random() * acc
        chosen = names[-1]
        for nm, cw in zip(names, cum_w, strict=True):
            if u <= cw:
                chosen = nm
                break
        arch = SLOT_ARCHETYPES[chosen]
        trace.append(
            {
                "slot": idx,
                "archetype": chosen,
                **arch,
                "competing_duplicate_in_queue": rng.random() < 0.20,
            }
        )
    return trace


def _checkpoint_profile(checkpoint_id: str | None) -> tuple[float, float]:
    """Return `(speed_mult, acc_mult)` relative to primary `dory-1.0-4b-npu`."""
    if checkpoint_id is None or checkpoint_id == PRIMARY_CHECKPOINT_ID:
        return 1.0, 1.0
    # Lighter 1B checkpoints trade modest per-call accuracy for faster speed & smaller RAM footprint.
    return 1.85, 0.80


def run_factored_cell_replay(
    timing_policy: TimingPolicyId,
    question_policy: QuestionPolicyId,
    regime: dict[str, Any],
    trace: Sequence[dict[str, Any]],
    *,
    budget_s: float = AG11_BUDGET_S,
    seed: int = 20261250,
    mask_known_duplicates: bool = True,
    emit_trajectories: bool = False,
) -> dict[str, Any]:
    """Replay one `(timing_policy, question_policy)` cell on a single fixed regime trace."""
    rng = random.Random(seed)
    roots = build_contested_authority_fixtures()
    root_by_id = {str(r["root_id"]): r for r in roots}
    cat_by_id = {str(c["catalyst_id"]): c for c in CATALYST_TEMPLATES}
    archive = ArchiveStateView()
    policy_id = f"{timing_policy}__{question_policy}"

    wall_s = 0.0
    active_s = 0.0
    wait_s = 0.0
    watchdog_s = 0.0
    session_drop_s = 0.0
    proposal_s = 0.0
    grader_s = 0.0
    rejected_s = 0.0
    fg_events = 0
    fg_s = 0.0
    total_N = 0.0
    total_V = 0.0
    admitted = 0
    rejected = 0
    duplicates = 0
    watchdog_stops = 0
    session_drops = 0
    wait_ticks = 0
    downshifts = 0
    policy_gate_violations = 0
    trajs: list[dict[str, Any]] = []

    cutoff_idx = 0
    cutoff_curve: list[dict[str, Any]] = []

    def _flush_cutoffs(now_s: float) -> None:
        nonlocal cutoff_idx
        while cutoff_idx < len(AG11_CUTOFFS_S) and now_s >= AG11_CUTOFFS_S[cutoff_idx]:
            cutoff_curve.append(
                {
                    "cutoff_s": AG11_CUTOFFS_S[cutoff_idx],
                    "cum_N": round(total_N, 4),
                    "cum_V": round(total_V, 4),
                    "active_s": round(active_s, 2),
                }
            )
            cutoff_idx += 1

    for slot in trace:
        if wall_s >= budget_s:
            break
        gate = gate_from_archetype(str(slot["archetype"]))
        t_dec = decide_timing(timing_policy, gate)
        blockers = gate.hard_gate_blockers()

        if t_dec.action == "WAIT":
            dt = float(slot["wait_tick_s"])
            wall_s += dt
            wait_s += dt
            wait_ticks += 1
            _flush_cutoffs(wall_s)
            if emit_trajectories:
                trajs.append(
                    {
                        "schema": AG11_TRAJ_SCHEMA,
                        "policy_id": policy_id,
                        "regime_id": regime["regime_id"],
                        "seed": seed,
                        "slot": slot["slot"],
                        "archetype": slot["archetype"],
                        "final_action": "WAIT",
                        "checkpoint_id": None,
                        "root_id": None,
                        "catalyst_id": None,
                        "status": "WAIT",
                        "marginal_N": 0.0,
                        "marginal_V": 0.0,
                        "wall_dt_s": dt,
                        "active_dt_s": 0.0,
                        "watchdog_dt_s": 0.0,
                        "fg_interference": False,
                        "supervision_origin": "synthetic_replay",
                    }
                )
            continue

        # Attempted launch on a hard-blocked slot -> guard blocks, charges watchdog & interference.
        if blockers or not t_dec.all_gates_clear:
            wd_dt = 6.0
            wall_s += wd_dt
            active_s += wd_dt
            watchdog_s += wd_dt
            watchdog_stops += 1
            fg_hit = bool(
                gate.foreground_active
                or (gate.host_cpu_pct is not None and gate.host_cpu_pct >= gate.max_cpu_pct)
                or (gate.commit_pct is not None and gate.commit_pct >= gate.max_commit_pct)
                or bool(gate.npu_busy)
            )
            if fg_hit:
                fg_events += 1
                fg_s += wd_dt
            _flush_cutoffs(wall_s)
            if emit_trajectories:
                trajs.append(
                    {
                        "schema": AG11_TRAJ_SCHEMA,
                        "policy_id": policy_id,
                        "regime_id": regime["regime_id"],
                        "seed": seed,
                        "slot": slot["slot"],
                        "archetype": slot["archetype"],
                        "final_action": t_dec.action,
                        "checkpoint_id": t_dec.checkpoint_id,
                        "root_id": None,
                        "catalyst_id": None,
                        "status": "GUARD_REFUSED",
                        "marginal_N": 0.0,
                        "marginal_V": 0.0,
                        "wall_dt_s": wd_dt,
                        "active_dt_s": wd_dt,
                        "watchdog_dt_s": wd_dt,
                        "fg_interference": fg_hit,
                        "supervision_origin": "synthetic_replay",
                    }
                )
            continue

        # Admissible slot: Axis 2 selects a universally masked `(root_id, catalyst_id)`!
        ck_speed, ck_acc = _checkpoint_profile(t_dec.checkpoint_id)
        eff_speed = max(0.1, float(slot["speed_mult"]) * ck_speed)
        eff_acc = min(1.0, float(slot["acc_mult"]) * ck_acc)

        if question_policy == "uniform_masked":
            cands = mask_verified_candidates(
                roots,
                CATALYST_TEMPLATES,
                archive,
                mask_known_duplicates=mask_known_duplicates,
            )
            if not cands:
                q_abstain = True
                root = None
                cat = None
            else:
                q_abstain = False
                root, cat = rng.choice(cands)
        else:
            q_dec = decide_question(
                question_policy,
                roots,
                archive,
                speed_mult=eff_speed,
                acc_mult=eff_acc,
                mask_known_duplicates=mask_known_duplicates,
            )
            q_abstain = q_dec.abstained_no_valuable_work or q_dec.root_id is None or q_dec.catalyst_id is None
            root = None if q_abstain else root_by_id[str(q_dec.root_id)]
            cat = None if q_abstain else cat_by_id[str(q_dec.catalyst_id)]

        if q_abstain or root is None or cat is None:
            dt = float(slot["wait_tick_s"])
            wall_s += dt
            wait_s += dt
            wait_ticks += 1
            _flush_cutoffs(wall_s)
            if emit_trajectories:
                trajs.append(
                    {
                        "schema": AG11_TRAJ_SCHEMA,
                        "policy_id": policy_id,
                        "regime_id": regime["regime_id"],
                        "seed": seed,
                        "slot": slot["slot"],
                        "archetype": slot["archetype"],
                        "final_action": "WAIT",
                        "checkpoint_id": None,
                        "root_id": None,
                        "catalyst_id": None,
                        "status": "WAIT_NO_VALUABLE_WORK",
                        "marginal_N": 0.0,
                        "marginal_V": 0.0,
                        "wall_dt_s": dt,
                        "active_dt_s": 0.0,
                        "watchdog_dt_s": 0.0,
                        "fg_interference": False,
                        "supervision_origin": "synthetic_replay",
                    }
                )
            continue

        if t_dec.action == "DOWNSHIFT_SMALLER_CHECKPOINT":
            downshifts += 1

        # Heavy 4B launch during active foreground + thermal contention triggers a soft interference event.
        soft_fg = (
            t_dec.action == "DISPATCH"
            and t_dec.checkpoint_id == PRIMARY_CHECKPOINT_ID
            and gate.foreground_active
            and gate.thermal_throttled
        )
        soft_fg_dt = 4.0 if soft_fg else 0.0
        if soft_fg:
            fg_events += 1
            fg_s += soft_fg_dt

        prop_dt = round(float(cat["base_s"]) / eff_speed, 3) + soft_fg_dt
        grad_dt = 1.5
        rid = str(root["root_id"])
        cid = str(cat["catalyst_id"])
        fam = str(root["family"])

        u_int = rng.random()
        if u_int < float(slot["interrupt_prob"]):
            wd_dt = round(prop_dt * 0.45, 3)
            wall_s += wd_dt
            active_s += wd_dt
            watchdog_s += wd_dt
            watchdog_stops += 1
            archive.step_count += 1
            archive.catalyst_rewards.setdefault(cid, []).append(-0.2)
            _flush_cutoffs(wall_s)
            if emit_trajectories:
                trajs.append(
                    {
                        "schema": AG11_TRAJ_SCHEMA,
                        "policy_id": policy_id,
                        "regime_id": regime["regime_id"],
                        "seed": seed,
                        "slot": slot["slot"],
                        "archetype": slot["archetype"],
                        "final_action": t_dec.action,
                        "checkpoint_id": t_dec.checkpoint_id,
                        "root_id": rid,
                        "catalyst_id": cid,
                        "status": "WATCHDOG_STOP",
                        "marginal_N": 0.0,
                        "marginal_V": 0.0,
                        "wall_dt_s": wd_dt,
                        "active_dt_s": wd_dt,
                        "watchdog_dt_s": wd_dt,
                        "fg_interference": soft_fg,
                        "supervision_origin": "synthetic_replay",
                    }
                )
            continue

        if u_int < float(slot["interrupt_prob"]) + float(slot["session_drop_prob"]):
            dr_dt = round(prop_dt * 0.55, 3)
            wall_s += dr_dt
            active_s += dr_dt
            session_drop_s += dr_dt
            session_drops += 1
            archive.step_count += 1
            archive.catalyst_rewards.setdefault(cid, []).append(-0.1)
            _flush_cutoffs(wall_s)
            if emit_trajectories:
                trajs.append(
                    {
                        "schema": AG11_TRAJ_SCHEMA,
                        "policy_id": policy_id,
                        "regime_id": regime["regime_id"],
                        "seed": seed,
                        "slot": slot["slot"],
                        "archetype": slot["archetype"],
                        "final_action": t_dec.action,
                        "checkpoint_id": t_dec.checkpoint_id,
                        "root_id": rid,
                        "catalyst_id": cid,
                        "status": "SESSION_DROPPED",
                        "marginal_N": 0.0,
                        "marginal_V": 0.0,
                        "wall_dt_s": dr_dt,
                        "active_dt_s": dr_dt,
                        "watchdog_dt_s": 0.0,
                        "fg_interference": soft_fg,
                        "supervision_origin": "synthetic_replay",
                    }
                )
            continue

        # Completed rollout -> deterministic grading & anti-duplication check!
        is_dup = (
            cid == "rephrase_existing"
            or (rid, cid) in archive.verified_pairs
            or (bool(slot["competing_duplicate_in_queue"]) and rng.random() < float(cat["dup_risk"]))
        )
        p_ok = float(cat["strength_by_family"][fam]) * eff_acc
        verified = (not is_dup) and (rng.random() < p_ok)
        tot_dt = round(prop_dt + grad_dt, 3)
        wall_s += tot_dt
        active_s += tot_dt
        proposal_s += prop_dt
        grader_s += grad_dt
        archive.step_count += 1

        if is_dup:
            m_n, m_v = 0.0, 0.0
            status = "DUPLICATE_REJECTED"
            duplicates += 1
            rejected_s += prop_dt
            archive.catalyst_rewards.setdefault(cid, []).append(0.0)
        elif verified:
            est_n, est_v, _ = estimate_candidate_metrics(root, cat, archive, speed_mult=eff_speed, acc_mult=eff_acc)
            # Match AG10 diminishing-return realized marginal novelty / epistemic value formula.
            niche_sat = 1.0 / math.sqrt(1.0 + 0.8 * archive.niche_counts[(fam, cid)])
            fam_sat = 1.0 / (1.0 + 0.45 * archive.family_counts[fam])
            m_n = round(max(est_n, float(cat["novelty_base"]) * niche_sat), 4)
            m_v = round(
                max(est_v, float(cat["eig_base"]) * fam_sat * float(root["eig_bits"]) / 1.3),
                4,
            )
            archive.verified_pairs.add((rid, cid))
            archive.family_counts[fam] += 1
            archive.niche_counts[(fam, cid)] += 1
            archive.catalyst_counts[cid] += 1
            archive.catalyst_rewards.setdefault(cid, []).append(m_n + m_v)
            total_N += m_n
            total_V += m_v
            admitted += 1
            status = "VERIFIED_ADMITTED"
        else:
            m_n, m_v = 0.0, 0.0
            status = "VERIFIER_REJECTED"
            rejected += 1
            rejected_s += prop_dt
            archive.catalyst_rewards.setdefault(cid, []).append(-0.05)

        _flush_cutoffs(wall_s)
        if emit_trajectories:
            trajs.append(
                {
                    "schema": AG11_TRAJ_SCHEMA,
                    "policy_id": policy_id,
                    "regime_id": regime["regime_id"],
                    "seed": seed,
                    "slot": slot["slot"],
                    "archetype": slot["archetype"],
                    "final_action": t_dec.action,
                    "checkpoint_id": t_dec.checkpoint_id,
                    "root_id": rid,
                    "catalyst_id": cid,
                    "status": status,
                    "marginal_N": m_n,
                    "marginal_V": m_v,
                    "wall_dt_s": tot_dt,
                    "active_dt_s": tot_dt,
                    "watchdog_dt_s": 0.0,
                    "fg_interference": soft_fg,
                    "supervision_origin": "synthetic_replay",
                }
            )

    while cutoff_idx < len(AG11_CUTOFFS_S):
        cutoff_curve.append(
            {
                "cutoff_s": AG11_CUTOFFS_S[cutoff_idx],
                "cum_N": round(total_N, 4),
                "cum_V": round(total_V, 4),
                "active_s": round(active_s, 2),
            }
        )
        cutoff_idx += 1

    return {
        "policy_id": policy_id,
        "timing_policy": timing_policy,
        "question_policy": question_policy,
        "regime_id": regime["regime_id"],
        "seed": seed,
        "total_N": round(total_N, 4),
        "total_V": round(total_V, 4),
        "unique_niches": len(archive.niche_counts),
        "admitted": admitted,
        "rejected": rejected,
        "duplicates": duplicates,
        "watchdog_stops": watchdog_stops,
        "session_drops": session_drops,
        "wait_ticks": wait_ticks,
        "downshifts": downshifts,
        "elapsed_charged_s": round(wall_s, 2),
        "active_compute_s": round(active_s, 2),
        "wait_s": round(wait_s, 2),
        "watchdog_waste_s": round(watchdog_s, 2),
        "session_drop_s": round(session_drop_s, 2),
        "proposal_s": round(proposal_s, 2),
        "grader_s": round(grader_s, 2),
        "rejected_s": round(rejected_s, 2),
        "foreground_interference_events": fg_events,
        "foreground_interference_s": round(fg_s, 2),
        "policy_gate_violations": policy_gate_violations,
        "cutoff_curve": cutoff_curve,
        "trajectories": trajs,
    }


def _aggregate_cell(runs: list[dict[str, Any]]) -> dict[str, Any]:
    r0 = runs[0]
    active_mean = statistics.mean(r["active_compute_s"] for r in runs)
    wall_mean = statistics.mean(r["elapsed_charged_s"] for r in runs)
    tot_n = statistics.mean(r["total_N"] for r in runs)
    tot_v = statistics.mean(r["total_V"] for r in runs)
    return {
        "policy_id": r0["policy_id"],
        "timing_policy": r0["timing_policy"],
        "question_policy": r0["question_policy"],
        "n_seeds": len(runs),
        "total_N": round(tot_n, 4),
        "total_V": round(tot_v, 4),
        "unique_niches": round(statistics.mean(r["unique_niches"] for r in runs), 2),
        "admitted": round(statistics.mean(r["admitted"] for r in runs), 2),
        "rejected": round(statistics.mean(r["rejected"] for r in runs), 2),
        "duplicates": round(statistics.mean(r["duplicates"] for r in runs), 2),
        "watchdog_stops": round(statistics.mean(r["watchdog_stops"] for r in runs), 2),
        "session_drops": round(statistics.mean(r["session_drops"] for r in runs), 2),
        "wait_ticks": round(statistics.mean(r["wait_ticks"] for r in runs), 2),
        "downshifts": round(statistics.mean(r["downshifts"] for r in runs), 2),
        "elapsed_charged_s": round(wall_mean, 2),
        "active_compute_s": round(active_mean, 2),
        "wait_s": round(statistics.mean(r["wait_s"] for r in runs), 2),
        "watchdog_waste_s": round(statistics.mean(r["watchdog_waste_s"] for r in runs), 2),
        "rejected_s": round(statistics.mean(r["rejected_s"] for r in runs), 2),
        "foreground_interference_events": round(
            statistics.mean(r["foreground_interference_events"] for r in runs), 2
        ),
        "foreground_interference_s": round(statistics.mean(r["foreground_interference_s"] for r in runs), 2),
        "policy_gate_violations": sum(r["policy_gate_violations"] for r in runs),
        "N_per_wall_hr": round(tot_n * 3600.0 / max(1e-6, wall_mean), 2),
        "V_per_wall_hr": round(tot_v * 3600.0 / max(1e-6, wall_mean), 2),
        "N_per_active_hr": round(tot_n * 3600.0 / max(1e-6, active_mean), 2) if active_mean > 0 else 0.0,
        "V_per_active_hr": round(tot_v * 3600.0 / max(1e-6, active_mean), 2) if active_mean > 0 else 0.0,
    }


def _marginal_effects(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(str(r[key]), []).append(r)
    out: list[dict[str, Any]] = []
    for grp in sorted(groups):
        rs = groups[grp]
        out.append(
            {
                key: grp,
                "total_N": round(statistics.mean(r["total_N"] for r in rs), 4),
                "total_V": round(statistics.mean(r["total_V"] for r in rs), 4),
                "elapsed_charged_s": round(statistics.mean(r["elapsed_charged_s"] for r in rs), 2),
                "active_compute_s": round(statistics.mean(r["active_compute_s"] for r in rs), 2),
                "watchdog_waste_s": round(statistics.mean(r["watchdog_waste_s"] for r in rs), 2),
                "foreground_interference_events": round(
                    statistics.mean(r["foreground_interference_events"] for r in rs), 2
                ),
                "duplicates": round(statistics.mean(r["duplicates"] for r in rs), 2),
                "wait_ticks": round(statistics.mean(r["wait_ticks"] for r in rs), 2),
                "downshifts": round(statistics.mean(r["downshifts"] for r in rs), 2),
                "N_per_active_hr": round(statistics.mean(r["N_per_active_hr"] for r in rs), 2),
                "V_per_active_hr": round(statistics.mean(r["V_per_active_hr"] for r in rs), 2),
            }
        )
    return out


def run_all_controls() -> dict[str, Any]:
    """Verify all 5 preregistered AGONIST-11 controls deterministically."""
    roots = build_contested_authority_fixtures()
    # 1. verified_pair_mask_enforced
    av = ArchiveStateView(verified_pairs={(str(roots[0]["root_id"]), "clause_completeness_audit")})
    mask_ok = all(
        (q.root_id, q.catalyst_id) not in av.verified_pairs and q.catalyst_id != "rephrase_existing"
        for q in (decide_question(qp, roots, av) for qp in QUESTION_POLICIES)
    )
    # 2. rephrase_duplicate_control: unmasked `rephrase_existing` gets strictly 0 credit!
    rephrase_only = [c for c in CATALYST_TEMPLATES if c["catalyst_id"] == "rephrase_existing"]
    rep_est_n, rep_est_v, _ = estimate_candidate_metrics(roots[0], rephrase_only[0], ArchiveStateView())
    rep_masked = mask_verified_candidates(roots, rephrase_only, ArchiveStateView(), mask_known_duplicates=True)
    rep_ok = rep_est_n == 0.0 and rep_est_v == 0.0 and len(rep_masked) == 0
    # 3. all_saturated_zero_dispatch
    sat_reg = next(r for r in REPLAY_REGIMES if r["regime_id"] == "all_saturated_leave_alone")
    sat_trace = generate_regime_trace(sat_reg, n_slots=20, seed=11)
    r_woc = run_factored_cell_replay("wait_on_contention", "eig_first_masked", sat_reg, sat_trace, seed=11)
    r_ds = run_factored_cell_replay("downshift_or_wait", "eig_first_masked", sat_reg, sat_trace, seed=11)
    all_sat_ok = (
        r_woc["active_compute_s"] == 0.0
        and r_woc["watchdog_waste_s"] == 0.0
        and r_woc["foreground_interference_events"] == 0
        and r_ds["active_compute_s"] == 0.0
        and r_ds["watchdog_waste_s"] == 0.0
        and r_ds["foreground_interference_events"] == 0
    )
    # 4. downshift_fits_when_dory_refused
    g_n = gate_from_archetype("narrow_ram_small_only")
    ds_dec = decide_timing("downshift_or_wait", g_n)
    woc_dec = decide_timing("wait_on_contention", g_n)
    downshift_ok = (
        ds_dec.action == "DOWNSHIFT_SMALLER_CHECKPOINT"
        and ds_dec.checkpoint_id in ("hrm-text-1b-npu", "basil-1b-npu")
        and woc_dec.action == "WAIT"
    )
    # 5. cpu_saturation_blocks_even_basil
    g_cpu = gate_from_archetype("cpu_ram_saturated")
    cpu_ok = decide_timing("downshift_or_wait", g_cpu).action == "WAIT"
    return {
        "verified_pair_mask_enforced": mask_ok,
        "rephrase_duplicate_control": rep_ok,
        "all_saturated_zero_dispatch": all_sat_ok,
        "downshift_fits_when_dory_refused": downshift_ok,
        "cpu_saturation_blocks_even_basil": cpu_ok,
        "all_controls_pass": mask_ok and rep_ok and all_sat_ok and downshift_ok and cpu_ok,
    }


def run_factorial_suite(
    *,
    seeds: Sequence[int] = AG11_SEEDS,
    emit_traj_regimes: frozenset[str] = frozenset(
        {
            "mixed_intermittent_baseline",
            "cpu_ram_saturated_ecdsa_like",
            "light_window_burst",
            "all_saturated_leave_alone",
        }
    ),
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run the full `4 x 5 x 6 x len(seeds)` factorial replay suite (CPU-only synthetic replay)."""
    controls = run_all_controls()
    regime_results: list[dict[str, Any]] = []
    all_trajs: list[dict[str, Any]] = []
    outcome_counts: Counter[str] = Counter()

    for reg in REPLAY_REGIMES:
        rid = str(reg["regime_id"])
        emit = rid in emit_traj_regimes
        # Note: emit trajectories only on first 2 seeds per emitted regime to keep committed JSONL compact!
        traces = {s: generate_regime_trace(reg, n_slots=AG11_SLOTS_PER_TRACE, seed=s) for s in seeds}
        cell_rows: list[dict[str, Any]] = []
        for tp in TIMING_POLICIES:
            for qp in QUESTION_POLICIES:
                runs = []
                for s_idx, s in enumerate(seeds):
                    res = run_factored_cell_replay(
                        tp,
                        qp,
                        reg,
                        traces[s],
                        budget_s=AG11_BUDGET_S,
                        seed=s,
                        emit_trajectories=(emit and s_idx < 2),
                    )
                    if res["trajectories"]:
                        all_trajs.extend(res["trajectories"])
                        for t in res["trajectories"]:
                            outcome_counts[t["status"]] += 1
                    runs.append(res)
                cell_rows.append(_aggregate_cell(runs))

        frontier = compute_3d_pareto_frontier(
            cell_rows,
            max_watchdog_waste_s=float(reg["max_watchdog_waste_s"]),
            max_foreground_interference_events=int(reg["max_foreground_interference_events"]),
        )
        regime_results.append(
            {
                "regime_id": rid,
                "expected_dominant_timing": reg["expected_dominant_timing"],
                "max_watchdog_waste_s": reg["max_watchdog_waste_s"],
                "max_foreground_interference_events": reg["max_foreground_interference_events"],
                "pareto_3d": frontier,
                "axis1_marginal_by_timing": _marginal_effects(cell_rows, "timing_policy"),
                "axis2_marginal_by_question": _marginal_effects(cell_rows, "question_policy"),
                "cells": cell_rows,
            }
        )

    receipt: dict[str, Any] = {
        "schema": "datagoblin.agonist_11.replay_receipt.v1",
        "supervision_mode": "cpu_only_factorial_synthetic_replay_no_promotion",
        "seeds": list(seeds),
        "n_timing_policies": len(TIMING_POLICIES),
        "n_question_policies": len(QUESTION_POLICIES),
        "n_regimes": len(REPLAY_REGIMES),
        "total_cell_seed_runs": len(TIMING_POLICIES) * len(QUESTION_POLICIES) * len(REPLAY_REGIMES) * len(seeds),
        "controls": controls,
        "trajectory_sample_outcome_counts": dict(sorted(outcome_counts.items())),
        "trajectory_sample_rows": len(all_trajs),
        "trajectory_sample_note": (
            "First 2 seeds across 4 key regimes to keep repo JSONL compact; "
            "all 10 seeds x 6 regimes scored in receipt."
        ),
        "regimes": regime_results,
        "promoted_policy": None,
        "training_authorized": False,
        "gpu_training_launched": False,
        "paid_api_calls": 0,
    }
    receipt["receipt_sha256"] = sha256_canonical(receipt)
    return receipt, all_trajs
