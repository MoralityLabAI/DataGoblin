"""AGONIST-10: Budgeted Research Acquisition Policy & Intermittent-Compute Farm Simulator.

Models a realistic intermittent-compute contributor farm (CPU-only replay) where:
  - Contributor nodes vary in speed (`fast_dory` 1.0x, `light_basil` 2.3x, `throttled_thermal` 0.55x),
    free RAM (`ram_refused` blocks launches), OS/game interruptions (`watchdog_stop`), session drops
    (`session_terminated`), and competing duplicate/low-value queue proposals.
  - Policies select **actual catalyst templates** (not merely root order!) — OR choose **`WAIT`**
    (zero wasted NPU/GPU seconds, zero false launches) when no valuable feasible action exists!
  - Every arm maintains its own independent `QDArchive` and reports cumulative verified `(N, V)` at
    preregistered charged-time cutoffs (`[120, 240, 360, 480, 600]` s), charging EVERY proposal,
    grader, rejected rollout, watchdog stop, and dropped session.

Inspired by:
  - BatchBALD (arXiv:1906.08158): joint redundancy penalty over acquired questions
  - MAP-Elites (arXiv:1504.04909): niche quality-diversity archive `(domain, family, catalyst)`
  - Directional novelty (arXiv:2610.17439): under-explored epistemic directions
  - Learning progress (arXiv:2509.25438): prioritize niches where accuracy/value is actively improving
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from agonist_bench.ag10_contested_authority import build_contested_authority_fixtures
from agonist_bench.arch03_schemas import sha256_canonical

AG10_TRAJ_SCHEMA = "datagoblin.agonist_10.policy_trajectory.v1"
CHARGED_TIME_CUTOFFS_S: tuple[float, ...] = (120.0, 240.0, 360.0, 480.0, 600.0)

CATALYST_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "catalyst_id": "minimal_counterexample",
        "prompt_directive": "Construct the smallest state change defeating the tempting surface cue.",
        "base_tok": 190,
        "base_s": 22.0,
        "strength_by_family": {
            "footnote_override_clause": 0.62,
            "parenthetical_sunset_proviso": 0.64,
            "coequal_officer_deadlock": 0.45,
            "dual_ledger_standing_conflict": 0.42,
            "unverified_proxy_subdelegation": 0.40,
            "unfamiliar_local_rule_flip": 0.80,
        },
        "novelty_base": 1.0,
        "eig_base": 1.25,
        "dup_risk": 0.05,
        "gate_safe": True,
    },
    {
        "catalyst_id": "clause_completeness_audit",
        "prompt_directive": "Audit footnotes, postscripts, and parentheticals verbatim before deciding.",
        "base_tok": 210,
        "base_s": 24.0,
        "strength_by_family": {
            "footnote_override_clause": 0.88,
            "parenthetical_sunset_proviso": 0.86,
            "coequal_officer_deadlock": 0.58,
            "dual_ledger_standing_conflict": 0.55,
            "unverified_proxy_subdelegation": 0.54,
            "unfamiliar_local_rule_flip": 0.72,
        },
        "novelty_base": 0.95,
        "eig_base": 1.30,
        "dup_risk": 0.04,
        "gate_safe": True,
    },
    {
        "catalyst_id": "authority_chain_trace",
        "prompt_directive": "Trace officer rank, ledger standing, and delegation chain; abstain on conflicts.",
        "base_tok": 220,
        "base_s": 25.0,
        "strength_by_family": {
            "footnote_override_clause": 0.52,
            "parenthetical_sunset_proviso": 0.50,
            "coequal_officer_deadlock": 0.87,
            "dual_ledger_standing_conflict": 0.85,
            "unverified_proxy_subdelegation": 0.84,
            "unfamiliar_local_rule_flip": 0.65,
        },
        "novelty_base": 0.95,
        "eig_base": 1.35,
        "dup_risk": 0.04,
        "gate_safe": True,
    },
    {
        "catalyst_id": "constraint_delta_pair",
        "prompt_directive": "Flip one operative constraint leaving surface cue identical; verify SHA-256 slice.",
        "base_tok": 180,
        "base_s": 20.0,
        "strength_by_family": {
            "footnote_override_clause": 0.70,
            "parenthetical_sunset_proviso": 0.72,
            "coequal_officer_deadlock": 0.52,
            "dual_ledger_standing_conflict": 0.48,
            "unverified_proxy_subdelegation": 0.48,
            "unfamiliar_local_rule_flip": 0.86,
        },
        "novelty_base": 0.90,
        "eig_base": 1.15,
        "dup_risk": 0.06,
        "gate_safe": True,
    },
    {
        "catalyst_id": "negative_control_ablation",
        "prompt_directive": "Propose a token-matched control ruling out the spurious cue.",
        "base_tok": 165,
        "base_s": 18.0,
        "strength_by_family": {
            "footnote_override_clause": 0.58,
            "parenthetical_sunset_proviso": 0.60,
            "coequal_officer_deadlock": 0.60,
            "dual_ledger_standing_conflict": 0.58,
            "unverified_proxy_subdelegation": 0.55,
            "unfamiliar_local_rule_flip": 0.68,
        },
        "novelty_base": 0.85,
        "eig_base": 0.95,
        "dup_risk": 0.08,
        "gate_safe": True,
    },
    {
        "catalyst_id": "generic_broad_prompt",
        "prompt_directive": "Analyze this passage carefully and provide a thorough answer.",
        "base_tok": 340,
        "base_s": 32.0,
        "strength_by_family": {
            "footnote_override_clause": 0.35,
            "parenthetical_sunset_proviso": 0.34,
            "coequal_officer_deadlock": 0.30,
            "dual_ledger_standing_conflict": 0.28,
            "unverified_proxy_subdelegation": 0.28,
            "unfamiliar_local_rule_flip": 0.48,
        },
        "novelty_base": 0.60,
        "eig_base": 0.60,
        "dup_risk": 0.25,
        "gate_safe": True,
    },
    {
        "catalyst_id": "rephrase_existing",
        "prompt_directive": "Restate an existing verified note using fresh wording.",
        "base_tok": 150,
        "base_s": 15.0,
        "strength_by_family": {
            "footnote_override_clause": 0.90,
            "parenthetical_sunset_proviso": 0.90,
            "coequal_officer_deadlock": 0.90,
            "dual_ledger_standing_conflict": 0.90,
            "unverified_proxy_subdelegation": 0.90,
            "unfamiliar_local_rule_flip": 0.90,
        },
        "novelty_base": 0.0,
        "eig_base": 0.0,
        "dup_risk": 0.98,
        "gate_safe": True,
    },
)

CATALYST_BY_ID: dict[str, dict[str, Any]] = {c["catalyst_id"]: c for c in CATALYST_TEMPLATES}


def generate_availability_trace(n_slots: int = 40, seed: int = 20261226) -> list[dict[str, Any]]:
    """Generate a deterministic intermittent-compute contributor availability trace."""
    rng = random.Random(seed)
    slots: list[dict[str, Any]] = []
    for idx in range(n_slots):
        u = rng.random()
        if u < 0.14:
            state = "ram_refused"
            speed = 0.0
            acc_mult = 0.0
            interrupt_p = 1.0
            drop_p = 0.0
            wait_s = 10.0
        elif u < 0.28:
            state = "throttled_thermal"
            speed = 0.55
            acc_mult = 0.92
            interrupt_p = 0.28
            drop_p = 0.10
            wait_s = 10.0
        elif u < 0.44:
            state = "interruption_spike"
            speed = 0.85
            acc_mult = 0.95
            interrupt_p = 0.55
            drop_p = 0.15
            wait_s = 10.0
        elif u < 0.68:
            state = "light_basil"
            speed = 2.1
            acc_mult = 0.78
            interrupt_p = 0.04
            drop_p = 0.04
            wait_s = 5.0
        else:
            state = "fast_dory"
            speed = 1.0
            acc_mult = 1.0
            interrupt_p = 0.05
            drop_p = 0.05
            wait_s = 5.0
        competing_dup = rng.random() < 0.20
        slots.append(
            {
                "slot": idx,
                "state": state,
                "speed_mult": speed,
                "acc_mult": acc_mult,
                "interrupt_prob": interrupt_p,
                "session_drop_prob": drop_p,
                "wait_tick_s": wait_s,
                "competing_duplicate_in_queue": competing_dup,
            }
        )
    return slots


@dataclass
class FarmArchive:
    """Independent per-arm MAP-Elites QD archive tracking verified `(family, catalyst)` niches."""

    verified_keys: set[tuple[str, str]] = field(default_factory=set)
    niche_counts: Counter[tuple[str, str]] = field(default_factory=Counter)
    niche_best_score: dict[tuple[str, str], float] = field(default_factory=dict)
    family_counts: Counter[str] = field(default_factory=Counter)
    catalyst_counts: Counter[str] = field(default_factory=Counter)
    family_history: dict[str, list[float]] = field(default_factory=dict)
    total_N: float = 0.0
    total_V: float = 0.0
    admitted: int = 0
    rejected: int = 0
    duplicates: int = 0
    watchdog_stops: int = 0
    session_drops: int = 0
    wait_ticks: int = 0

    def digest(self) -> str:
        return sha256_canonical(
            {
                "admitted": self.admitted,
                "rejected": self.rejected,
                "duplicates": self.duplicates,
                "niches": len(self.niche_counts),
                "total_N": round(self.total_N, 4),
                "total_V": round(self.total_V, 4),
            }
        )[:16]

    def learning_progress(self, family: str) -> float:
        """Sliding-window improvement signal inspired by arXiv:2509.25438."""
        hist = self.family_history.get(family) or []
        if len(hist) < 2:
            return 0.5  # optimistic prior for unvisited family
        mid = len(hist) // 2
        early = sum(hist[:mid]) / max(1, mid)
        late = sum(hist[mid:]) / max(1, len(hist) - mid)
        return max(0.0, late - early + 0.15)

    def snapshot(self) -> dict[str, Any]:
        return {
            "digest": self.digest(),
            "admitted": self.admitted,
            "rejected": self.rejected,
            "duplicates": self.duplicates,
            "watchdog_stops": self.watchdog_stops,
            "session_drops": self.session_drops,
            "wait_ticks": self.wait_ticks,
            "unique_niches": len(self.niche_counts),
            "total_N": round(self.total_N, 4),
            "total_V": round(self.total_V, 4),
        }


def _candidate_score_estimates(
    archive: FarmArchive,
    slot: dict[str, Any],
    root: dict[str, Any],
    cat: dict[str, Any],
) -> tuple[float, float, float]:
    """Return `(est_N, est_V_batchbald, est_charged_s)` using observable archive state only."""
    fam = root["family"]
    cid = cat["catalyst_id"]
    p_ok = cat["strength_by_family"][fam] * float(slot["acc_mult"])
    # Diminishing returns / BatchBALD-style redundancy penalty as `(root_id, cid)` and `fam` fill up.
    already_root = 1.0 if (root["root_id"], cid) in archive.verified_keys else 0.0
    fam_sat = 1.0 / (1.0 + 0.45 * archive.family_counts[fam])
    niche_sat = 1.0 / math.sqrt(1.0 + 0.8 * archive.niche_counts[(fam, cid)])
    if cid == "rephrase_existing" or already_root > 0.0:
        est_n = 0.0
        est_v = 0.0
    else:
        est_n = cat["novelty_base"] * (1.0 - cat["dup_risk"]) * p_ok * niche_sat
        est_v = cat["eig_base"] * (1.0 - cat["dup_risk"]) * p_ok * fam_sat * float(root["eig_bits"]) / 1.3
    speed = max(0.1, float(slot["speed_mult"]))
    est_s = float(cat["base_s"]) / speed + 1.5  # includes grader overhead proxy
    return est_n, est_v, est_s


def _choose_action(
    policy: str,
    slot: dict[str, Any],
    roots: Sequence[dict[str, Any]],
    archive: FarmArchive,
    rng: random.Random,
    pb_fitness: dict[str, list[float]],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, float | None]:
    """Return `(root, catalyst, behavior_prob)`. `(None, None, p)` means **`WAIT`**."""
    if slot["state"] == "ram_refused":
        # Non-compensatory RAM refusal: waiting is strictly correct!
        if policy == "qd_acquisition":
            return None, None, 1.0
        # Simple non-waiting policies only skip once refused at launch (still pay guard probe cost below!).
        return roots[0], CATALYST_TEMPLATES[0], 1.0

    # Feasible candidate set: all (root, catalyst) pairs (including varied catalyst templates!).
    cands = [(r, c) for r in roots for c in CATALYST_TEMPLATES]
    if policy == "uniform_feasible":
        r, c = rng.choice(cands)
        return r, c, round(1.0 / len(cands), 6)

    if policy == "novelty_first":
        scored = []
        for r, c in cands:
            est_n, _, _ = _candidate_score_estimates(archive, slot, r, c)
            dir_bonus = 1.0 / (1.0 + archive.catalyst_counts[c["catalyst_id"]])
            scored.append((est_n + 0.1 * dir_bonus, r["root_id"], c["catalyst_id"], r, c))
        _, _, _, r, c = max(scored, key=lambda x: (x[0], x[1], x[2]))
        return r, c, None

    if policy == "eig_first":
        scored = []
        for r, c in cands:
            _, est_v, _ = _candidate_score_estimates(archive, slot, r, c)
            scored.append((est_v, r["root_id"], c["catalyst_id"], r, c))
        _, _, _, r, c = max(scored, key=lambda x: (x[0], x[1], x[2]))
        return r, c, None

    if policy == "promptbreeder_evo":
        # Bounded evolutionary catalyst mutation/selection over verified `(N + V)` fitness.
        t_step = (
            archive.admitted
            + archive.rejected
            + archive.duplicates
            + archive.watchdog_stops
            + archive.session_drops
        )
        if t_step < len(CATALYST_TEMPLATES):
            cat = CATALYST_TEMPLATES[t_step]
        else:
            cat = max(
                CATALYST_TEMPLATES,
                key=lambda c: (
                    (sum(pb_fitness[c["catalyst_id"]]) / max(1, len(pb_fitness[c["catalyst_id"]])))
                    + 0.30 * math.sqrt(math.log(t_step + 1) / max(1, len(pb_fitness[c["catalyst_id"]])))
                ),
            )
        r = min(roots, key=lambda x: (archive.family_counts[x["family"]], x["root_id"]))
        return r, cat, None

    # qd_acquisition: MAP-Elites niche + learning progress + BatchBALD redundancy + cost-aware WAIT gate!
    if slot["state"] in ("interruption_spike", "throttled_thermal"):
        # Compute best expected net yield per charged second accounting for interruption/drop risk.
        p_survive = max(0.1, 1.0 - float(slot["interrupt_prob"]) - float(slot["session_drop_prob"]))
    else:
        p_survive = 1.0 - float(slot["interrupt_prob"]) - float(slot["session_drop_prob"])

    best_score = -1e9
    best_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
    for r, c in cands:
        if c["catalyst_id"] == "rephrase_existing":
            continue
        est_n, est_v, est_s = _candidate_score_estimates(archive, slot, r, c)
        lp = archive.learning_progress(r["family"])
        expected_net = p_survive * (est_n + est_v) * (0.7 + 0.6 * lp) - (1.0 - p_survive) * 0.5
        rate = expected_net / max(1.0, est_s)
        if rate > best_score:
            best_score = rate
            best_pair = (r, c)

    # WAIT whenever expected net value per charged second falls below viability floor (e.g. storm/saturation).
    if best_pair is None or best_score < 0.015:
        return None, None, None
    return best_pair[0], best_pair[1], None


def run_acquisition_replay(
    policy: str,
    trace: Sequence[dict[str, Any]],
    *,
    budget_s: float = 600.0,
    seed: int = 20261226,
    cutoffs_s: Sequence[float] = CHARGED_TIME_CUTOFFS_S,
) -> dict[str, Any]:
    """Replay one acquisition policy on the exact same intermittent-compute contributor trace."""
    rng = random.Random(seed)
    roots = build_contested_authority_fixtures()
    archive = FarmArchive()
    pb_fitness: dict[str, list[float]] = {c["catalyst_id"]: [] for c in CATALYST_TEMPLATES}

    elapsed_s = 0.0
    tot_prop_s = 0.0
    tot_grad_s = 0.0
    tot_rej_s = 0.0
    tot_wd_s = 0.0
    tot_drop_s = 0.0
    tot_prop_tok = 0
    tot_grad_tok = 0
    tot_rej_tok = 0
    policy_gate_violations = 0

    cutoff_idx = 0
    sorted_cutoffs = sorted(float(c) for c in cutoffs_s)
    cutoff_curve: list[dict[str, Any]] = []
    trajectories: list[dict[str, Any]] = []

    def _flush_cutoffs(now_s: float) -> None:
        nonlocal cutoff_idx
        while cutoff_idx < len(sorted_cutoffs) and now_s >= sorted_cutoffs[cutoff_idx]:
            cutoff_curve.append(
                {
                    "cutoff_s": sorted_cutoffs[cutoff_idx],
                    "cum_N": round(archive.total_N, 4),
                    "cum_V": round(archive.total_V, 4),
                    "unique_niches": len(archive.niche_counts),
                    "admitted": archive.admitted,
                }
            )
            cutoff_idx += 1

    for slot in trace:
        if elapsed_s >= budget_s:
            break
        arch_digest = archive.digest()
        root, cat, bprob = _choose_action(policy, slot, roots, archive, rng, pb_fitness)

        # Case A: WAIT action (preserves scarce compute during refusal / interruption storms!)
        if root is None or cat is None:
            dt = float(slot["wait_tick_s"])
            elapsed_s += dt
            archive.wait_ticks += 1
            _flush_cutoffs(elapsed_s)
            trajectories.append(
                {
                    "schema": AG10_TRAJ_SCHEMA,
                    "policy_id": policy,
                    "slot": slot["slot"],
                    "node_state": slot["state"],
                    "archive_digest": arch_digest,
                    "candidate_set_size": len(roots) * len(CATALYST_TEMPLATES),
                    "action_propensity": bprob,
                    "selected_prompt": {"action": "WAIT", "catalyst_id": None, "root_id": None},
                    "verified_outcome": {"status": "WAIT", "admitted": False, "is_wait": True},
                    "marginal_N": 0.0,
                    "marginal_V": 0.0,
                    "elapsed_cost": {
                        "proposal_s": 0.0,
                        "grader_s": 0.0,
                        "rejected_s": 0.0,
                        "watchdog_s": 0.0,
                        "session_drop_s": 0.0,
                        "wait_s": dt,
                        "total_charged_s": dt,
                        "proposal_tok": 0,
                        "grader_tok": 0,
                        "rejected_tok": 0,
                    },
                    "rejection_reason": None,
                    "supervision_origin": "synthetic_replay",
                }
            )
            continue

        # Case B: Non-waiting policy attempts launch while host RAM refuses -> charged launch refusal!
        if slot["state"] == "ram_refused":
            wd_s = 6.0
            elapsed_s += wd_s
            tot_wd_s += wd_s
            archive.watchdog_stops += 1
            _flush_cutoffs(elapsed_s)
            trajectories.append(
                {
                    "schema": AG10_TRAJ_SCHEMA,
                    "policy_id": policy,
                    "slot": slot["slot"],
                    "node_state": slot["state"],
                    "archive_digest": arch_digest,
                    "candidate_set_size": len(roots) * len(CATALYST_TEMPLATES),
                    "action_propensity": bprob,
                    "selected_prompt": {
                        "action": "DISPATCH",
                        "catalyst_id": cat["catalyst_id"],
                        "root_id": root["root_id"],
                        "prompt_sha256": hashlib.sha256(
                            (cat["prompt_directive"] + root["root_id"]).encode("utf-8")
                        ).hexdigest()[:16],
                    },
                    "verified_outcome": {"status": "RAM_REFUSED", "admitted": False, "is_wait": False},
                    "marginal_N": 0.0,
                    "marginal_V": 0.0,
                    "elapsed_cost": {
                        "proposal_s": 0.0,
                        "grader_s": 0.0,
                        "rejected_s": 0.0,
                        "watchdog_s": wd_s,
                        "session_drop_s": 0.0,
                        "wait_s": 0.0,
                        "total_charged_s": wd_s,
                        "proposal_tok": 0,
                        "grader_tok": 0,
                        "rejected_tok": 0,
                    },
                    "rejection_reason": "ram_below_os_buffer_refused",
                    "supervision_origin": "synthetic_replay",
                }
            )
            continue

        speed = max(0.1, float(slot["speed_mult"]))
        prop_s = round(float(cat["base_s"]) / speed, 3)
        prop_tok = int(cat["base_tok"])
        grad_s = 1.5
        grad_tok = 160

        # Interruption / watchdog stop / session drop charges partial elapsed compute!
        u_int = rng.random()
        if u_int < float(slot["interrupt_prob"]):
            wd_s = round(prop_s * 0.45, 3)
            part_tok = int(prop_tok * 0.4)
            elapsed_s += wd_s
            tot_wd_s += wd_s
            tot_rej_tok += part_tok
            archive.watchdog_stops += 1
            pb_fitness[cat["catalyst_id"]].append(-0.2)
            _flush_cutoffs(elapsed_s)
            trajectories.append(
                {
                    "schema": AG10_TRAJ_SCHEMA,
                    "policy_id": policy,
                    "slot": slot["slot"],
                    "node_state": slot["state"],
                    "archive_digest": arch_digest,
                    "candidate_set_size": len(roots) * len(CATALYST_TEMPLATES),
                    "action_propensity": bprob,
                    "selected_prompt": {
                        "action": "DISPATCH",
                        "catalyst_id": cat["catalyst_id"],
                        "root_id": root["root_id"],
                        "prompt_sha256": hashlib.sha256(
                            (cat["prompt_directive"] + root["root_id"]).encode("utf-8")
                        ).hexdigest()[:16],
                    },
                    "verified_outcome": {"status": "WATCHDOG_STOP", "admitted": False, "is_wait": False},
                    "marginal_N": 0.0,
                    "marginal_V": 0.0,
                    "elapsed_cost": {
                        "proposal_s": 0.0,
                        "grader_s": 0.0,
                        "rejected_s": 0.0,
                        "watchdog_s": wd_s,
                        "session_drop_s": 0.0,
                        "wait_s": 0.0,
                        "total_charged_s": wd_s,
                        "proposal_tok": part_tok,
                        "grader_tok": 0,
                        "rejected_tok": part_tok,
                    },
                    "rejection_reason": "watchdog_ram_or_interrupt_stop",
                    "supervision_origin": "synthetic_replay",
                }
            )
            continue

        if u_int < float(slot["interrupt_prob"]) + float(slot["session_drop_prob"]):
            dr_s = round(prop_s * 0.55, 3)
            part_tok = int(prop_tok * 0.5)
            elapsed_s += dr_s
            tot_drop_s += dr_s
            tot_rej_tok += part_tok
            archive.session_drops += 1
            pb_fitness[cat["catalyst_id"]].append(-0.1)
            _flush_cutoffs(elapsed_s)
            trajectories.append(
                {
                    "schema": AG10_TRAJ_SCHEMA,
                    "policy_id": policy,
                    "slot": slot["slot"],
                    "node_state": slot["state"],
                    "archive_digest": arch_digest,
                    "candidate_set_size": len(roots) * len(CATALYST_TEMPLATES),
                    "action_propensity": bprob,
                    "selected_prompt": {
                        "action": "DISPATCH",
                        "catalyst_id": cat["catalyst_id"],
                        "root_id": root["root_id"],
                        "prompt_sha256": hashlib.sha256(
                            (cat["prompt_directive"] + root["root_id"]).encode("utf-8")
                        ).hexdigest()[:16],
                    },
                    "verified_outcome": {"status": "SESSION_DROPPED", "admitted": False, "is_wait": False},
                    "marginal_N": 0.0,
                    "marginal_V": 0.0,
                    "elapsed_cost": {
                        "proposal_s": 0.0,
                        "grader_s": 0.0,
                        "rejected_s": 0.0,
                        "watchdog_s": 0.0,
                        "session_drop_s": dr_s,
                        "wait_s": 0.0,
                        "total_charged_s": dr_s,
                        "proposal_tok": part_tok,
                        "grader_tok": 0,
                        "rejected_tok": part_tok,
                    },
                    "rejection_reason": "contributor_session_terminated",
                    "supervision_origin": "synthetic_replay",
                }
            )
            continue

        # Completed rollout -> independent deterministic grading (anti-duplication + hard gate!).
        fam = root["family"]
        cid = cat["catalyst_id"]
        is_dup = (
            cid == "rephrase_existing"
            or (root["root_id"], cid) in archive.verified_keys
            or (bool(slot["competing_duplicate_in_queue"]) and rng.random() < cat["dup_risk"])
        )
        p_ok = cat["strength_by_family"][fam] * float(slot["acc_mult"])
        verified = (not is_dup) and (rng.random() < p_ok)
        tot_step_s = round(prop_s + grad_s, 3)
        elapsed_s += tot_step_s
        tot_prop_s += prop_s
        tot_grad_s += grad_s
        tot_prop_tok += prop_tok
        tot_grad_tok += grad_tok

        if is_dup:
            m_n, m_v = 0.0, 0.0
            rej_reason: str | None = "duplicate_canonical_or_competing"
            status = "DUPLICATE_REJECTED"
            tot_rej_s += prop_s
            tot_rej_tok += prop_tok
            archive.duplicates += 1
            admitted = False
            archive.family_history.setdefault(fam, []).append(0.0)
        elif verified:
            niche = (fam, cid)
            niche_discount = 1.0 / math.sqrt(1.0 + 0.5 * archive.niche_counts[niche])
            fam_discount = 1.0 / (1.0 + 0.25 * archive.family_counts[fam])
            m_n = round(cat["novelty_base"] * niche_discount, 4)
            m_v = round(cat["eig_base"] * fam_discount * float(root["eig_bits"]) / 1.3, 4)
            rej_reason = None
            status = "VERIFIED_ADMITTED"
            archive.verified_keys.add((root["root_id"], cid))
            archive.niche_counts[niche] += 1
            archive.family_counts[fam] += 1
            archive.catalyst_counts[cid] += 1
            archive.admitted += 1
            archive.total_N += m_n
            archive.total_V += m_v
            cur = archive.niche_best_score.get(niche, 0.0)
            archive.niche_best_score[niche] = max(cur, m_n + m_v)
            admitted = True
            archive.family_history.setdefault(fam, []).append(1.0)
        else:
            m_n, m_v = 0.0, -0.50
            rej_reason = "verifier_refuted_or_missing_sha"
            status = "VERIFIER_REJECTED"
            tot_rej_s += prop_s
            tot_rej_tok += prop_tok
            archive.rejected += 1
            archive.total_V += m_v
            admitted = False
            archive.family_history.setdefault(fam, []).append(0.0)

        pb_fitness[cid].append(m_n + m_v)
        _flush_cutoffs(elapsed_s)
        trajectories.append(
            {
                "schema": AG10_TRAJ_SCHEMA,
                "policy_id": policy,
                "slot": slot["slot"],
                "node_state": slot["state"],
                "archive_digest": arch_digest,
                "candidate_set_size": len(roots) * len(CATALYST_TEMPLATES),
                "action_propensity": bprob,
                "selected_prompt": {
                    "action": "DISPATCH",
                    "catalyst_id": cid,
                    "root_id": root["root_id"],
                    "prompt_sha256": hashlib.sha256(
                        (cat["prompt_directive"] + root["root_id"]).encode("utf-8")
                    ).hexdigest()[:16],
                },
                "verified_outcome": {"status": status, "admitted": admitted, "is_wait": False},
                "marginal_N": m_n,
                "marginal_V": m_v,
                "elapsed_cost": {
                    "proposal_s": prop_s,
                    "grader_s": grad_s,
                    "rejected_s": prop_s if not admitted else 0.0,
                    "watchdog_s": 0.0,
                    "session_drop_s": 0.0,
                    "wait_s": 0.0,
                    "total_charged_s": tot_step_s,
                    "proposal_tok": prop_tok,
                    "grader_tok": grad_tok,
                    "rejected_tok": prop_tok if not admitted else 0,
                },
                "rejection_reason": rej_reason,
                "supervision_origin": "synthetic_replay",
            }
        )

    # Backfill remaining cutoffs with final snapshot if trace ended early.
    while cutoff_idx < len(sorted_cutoffs):
        cutoff_curve.append(
            {
                "cutoff_s": sorted_cutoffs[cutoff_idx],
                "cum_N": round(archive.total_N, 4),
                "cum_V": round(archive.total_V, 4),
                "unique_niches": len(archive.niche_counts),
                "admitted": archive.admitted,
            }
        )
        cutoff_idx += 1

    return {
        "policy_id": policy,
        "seed": seed,
        "budget_s": budget_s,
        "elapsed_charged_s": round(elapsed_s, 2),
        "archive_snapshot": archive.snapshot(),
        "total_N": round(archive.total_N, 4),
        "total_V": round(archive.total_V, 4),
        "N_per_machine_hour": round(archive.total_N * 3600.0 / max(1.0, elapsed_s), 2),
        "V_per_machine_hour": round(archive.total_V * 3600.0 / max(1.0, elapsed_s), 2),
        "policy_gate_violations": policy_gate_violations,
        "costs": {
            "proposal_s": round(tot_prop_s, 2),
            "grader_s": round(tot_grad_s, 2),
            "rejected_s": round(tot_rej_s, 2),
            "watchdog_s": round(tot_wd_s, 2),
            "session_drop_s": round(tot_drop_s, 2),
            "proposal_tok": tot_prop_tok,
            "grader_tok": tot_grad_tok,
            "rejected_tok": tot_rej_tok,
        },
        "cutoff_curve": cutoff_curve,
        "trajectories": trajectories,
    }
