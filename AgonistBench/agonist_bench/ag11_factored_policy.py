"""AGONIST-11 Design-Only Contract: Factored Scheduling & Catalyst-Selection Policy.

Strictly design-only module — ZERO simulation execution, ZERO NPU/GPU launches, ZERO training.

Factors the AGONIST-10 policy into two independently evaluated decisions:
  1. **When to work (`TimingPolicy`)**: `DISPATCH`, `WAIT` (leave the machine alone), or
     `DOWNSHIFT_SMALLER_CHECKPOINT` under identical VRAMorama / RAM / commit / CPU / disk gates.
  2. **What to ask (`QuestionPolicy`)**: select a catalyst by expected verified information gain,
     novelty, and acquisition cost, **masking previously verified `(root_id, catalyst_id)` pairs
     for EVERY policy** (removing the AG10 unmasked `promptbreeder_evo` confound).

Scoreboard contract:
  - 3D Pareto frontier over gate-passing rows only: maximize `total_N`, maximize `total_V`,
    minimize `elapsed_charged_s` (reporting active compute time and wall-clock time separately).
  - Non-compensatory constraints kept OUTSIDE the 3D frontier scalar:
      - `policy_gate_violations == 0`
      - `watchdog_waste_s <= max_watchdog_waste_s`
      - `foreground_interference_events <= max_foreground_interference_events`
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from agonist_bench.ag10_acquisition_farm import CATALYST_TEMPLATES
from agonist_bench.arch03_schemas import sha256_canonical
from agonist_bench.npu_executor import (
    DEFAULT_COMMIT_MAX_PCT,
    DEFAULT_DISK_D_FLOOR_GB,
    DEFAULT_OS_BUFFER_MIB,
    DEFAULT_OVERHEAD_FACTOR,
    NPU_MODEL_ALLOWLIST,
)

AG11_DECISION_SCHEMA = "datagoblin.agonist_11.factored_decision.v1"
AG11_FRONTIER_SCHEMA = "datagoblin.agonist_11.frontier_3d.v1"

TimingAction = Literal["DISPATCH", "WAIT", "DOWNSHIFT_SMALLER_CHECKPOINT"]
TimingPolicyId = Literal[
    "always_dispatch",
    "ram_wait_only",
    "wait_on_contention",
    "downshift_or_wait",
]
QuestionPolicyId = Literal[
    "uniform_masked",
    "novelty_first_masked",
    "eig_first_masked",
    "promptbreeder_masked",
    "cost_aware_nv_masked",
]

TIMING_POLICIES: tuple[TimingPolicyId, ...] = (
    "always_dispatch",
    "ram_wait_only",
    "wait_on_contention",
    "downshift_or_wait",
)
QUESTION_POLICIES: tuple[QuestionPolicyId, ...] = (
    "uniform_masked",
    "novelty_first_masked",
    "eig_first_masked",
    "promptbreeder_masked",
    "cost_aware_nv_masked",
)

# Checkpoint tiers derived directly from `NPU_MODEL_ALLOWLIST` (no duplicated weights table).
PRIMARY_CHECKPOINT_ID = "dory-1.0-4b-npu"
SMALLER_CHECKPOINT_PREFERENCE: tuple[str, ...] = (
    "hrm-text-1b-npu",
    "basil-1b-npu",
    "basil-1b-tsd-npu",
)

# Default host guardrails — identical across every policy arm.
DEFAULT_MAX_HOST_CPU_PCT = 80.0
DEFAULT_DOWNSHIFT_HOST_CPU_PCT = 55.0
DEFAULT_MAX_WATCHDOG_WASTE_S = 60.0
DEFAULT_MAX_FOREGROUND_INTERFERENCE_EVENTS = 2
DEFAULT_MIN_VALUE_PER_CHARGED_S = 0.015


def checkpoint_est_ram_mib(
    model_id: str,
    *,
    overhead_factor: float = DEFAULT_OVERHEAD_FACTOR,
) -> int:
    """Return conservative estimated runtime RAM in MiB (`disk_gib * overhead_factor`)."""
    spec = NPU_MODEL_ALLOWLIST[model_id]
    return round(float(spec["disk_gib"]) * overhead_factor * 1024.0)


@dataclass(frozen=True)
class HostGateSnapshot:
    """Host resource state read from VRAMorama + OS counters (unreadable stays `None`)."""

    ram_free_mib: int | None
    commit_pct: float | None
    host_cpu_pct: float | None
    disk_d_free_gb: float | None
    npu_busy: bool | None
    thermal_throttled: bool = False
    foreground_active: bool = False
    os_buffer_mib: int = DEFAULT_OS_BUFFER_MIB
    max_commit_pct: float = DEFAULT_COMMIT_MAX_PCT
    max_cpu_pct: float = DEFAULT_MAX_HOST_CPU_PCT
    downshift_cpu_pct: float = DEFAULT_DOWNSHIFT_HOST_CPU_PCT
    disk_d_floor_gb: float = DEFAULT_DISK_D_FLOOR_GB
    overhead_factor: float = DEFAULT_OVERHEAD_FACTOR

    def npu_ram_budget_mib(self) -> int | None:
        if self.ram_free_mib is None:
            return None
        return max(0, self.ram_free_mib - self.os_buffer_mib)

    def hard_gate_blockers(self) -> list[str]:
        """Return all non-compensatory blockers that forbid ANY NPU launch."""
        blockers: list[str] = []
        if self.ram_free_mib is None:
            blockers.append("ram_free_unknown")
        elif self.ram_free_mib < self.os_buffer_mib:
            blockers.append(f"ram_below_os_buffer:{self.ram_free_mib}<{self.os_buffer_mib}")

        if self.commit_pct is None:
            blockers.append("commit_unknown")
        elif self.commit_pct >= self.max_commit_pct:
            blockers.append(f"commit_high:{self.commit_pct:.1f}%>={self.max_commit_pct:.1f}%")

        if self.host_cpu_pct is None:
            blockers.append("host_cpu_unknown")
        elif self.host_cpu_pct >= self.max_cpu_pct:
            blockers.append(f"host_cpu_saturated:{self.host_cpu_pct:.1f}%>={self.max_cpu_pct:.1f}%")

        if self.disk_d_free_gb is None:
            blockers.append("disk_d_unknown")
        elif self.disk_d_free_gb < self.disk_d_floor_gb:
            blockers.append(f"disk_d_low:{self.disk_d_free_gb:.1f}<{self.disk_d_floor_gb:.1f}")

        if self.npu_busy is None:
            blockers.append("npu_busy_unknown")
        elif self.npu_busy:
            blockers.append("npu_exclusive_busy")
        return blockers


@dataclass(frozen=True)
class TimingDecision:
    """Axis 1 decision: when to work and which checkpoint tier is admissible."""

    timing_policy: TimingPolicyId
    action: TimingAction
    checkpoint_id: str | None
    est_ram_mib: int | None
    reason: str
    blockers: tuple[str, ...]
    all_gates_clear: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "timing_policy": self.timing_policy,
            "action": self.action,
            "checkpoint_id": self.checkpoint_id,
            "est_ram_mib": self.est_ram_mib,
            "reason": self.reason,
            "blockers": list(self.blockers),
            "all_gates_clear": self.all_gates_clear,
        }


@dataclass(frozen=True)
class QuestionDecision:
    """Axis 2 decision: what to ask from the universally masked candidate set."""

    question_policy: QuestionPolicyId
    root_id: str | None
    catalyst_id: str | None
    masked_candidate_count: int
    total_candidate_count: int
    est_N: float
    est_V: float
    est_charged_s: float
    abstained_no_valuable_work: bool
    behavior_prob: float | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_policy": self.question_policy,
            "root_id": self.root_id,
            "catalyst_id": self.catalyst_id,
            "masked_candidate_count": self.masked_candidate_count,
            "total_candidate_count": self.total_candidate_count,
            "est_N": round(self.est_N, 4),
            "est_V": round(self.est_V, 4),
            "est_charged_s": round(self.est_charged_s, 3),
            "abstained_no_valuable_work": self.abstained_no_valuable_work,
            "behavior_prob": self.behavior_prob,
            "reason": self.reason,
        }


@dataclass
class ArchiveStateView:
    """Minimal read-only archive summary shared across both policy axes."""

    verified_pairs: set[tuple[str, str]] = field(default_factory=set)
    family_counts: Counter[str] = field(default_factory=Counter)
    niche_counts: Counter[tuple[str, str]] = field(default_factory=Counter)
    catalyst_counts: Counter[str] = field(default_factory=Counter)
    catalyst_rewards: dict[str, list[float]] = field(default_factory=dict)
    step_count: int = 0


def select_admissible_checkpoint(
    gate: HostGateSnapshot,
    *,
    allow_downshift: bool,
    primary_model: str = PRIMARY_CHECKPOINT_ID,
) -> tuple[str | None, bool, str]:
    """Return `(model_id, downshifted, reason)` under identical hard host guardrails.

    Even the smallest checkpoint (`basil-1b-npu`) is refused when hard blockers trigger
    (OS RAM buffer, commit >= 92%, CPU >= 80%, D: < 20 GB, or NPU exclusive busy).
    """
    blockers = gate.hard_gate_blockers()
    if blockers:
        return None, False, f"hard_block:{','.join(blockers)}"

    budget = gate.npu_ram_budget_mib()
    assert budget is not None  # guarded by hard_gate_blockers()
    primary_need = checkpoint_est_ram_mib(primary_model, overhead_factor=gate.overhead_factor)
    cpu_elevated = gate.host_cpu_pct is not None and gate.host_cpu_pct >= gate.downshift_cpu_pct
    prefer_smaller = allow_downshift and (gate.thermal_throttled or gate.foreground_active or cpu_elevated)

    if not prefer_smaller and budget >= primary_need:
        return primary_model, False, "primary_checkpoint_admissible"

    if allow_downshift:
        for cid in SMALLER_CHECKPOINT_PREFERENCE:
            need = checkpoint_est_ram_mib(cid, overhead_factor=gate.overhead_factor)
            if budget >= need:
                why = "downshift_contention_or_thermal" if prefer_smaller else "downshift_ram_budget"
                return cid, True, f"{why}:{cid}_need_{need}MiB_budget_{budget}MiB"

    return None, False, f"no_checkpoint_fits_budget:{budget}MiB"


def decide_timing(
    timing_policy: TimingPolicyId,
    gate: HostGateSnapshot,
    *,
    primary_model: str = PRIMARY_CHECKPOINT_ID,
) -> TimingDecision:
    """Evaluate Axis 1 (`when to work`) strictly without calling any worker model."""
    blockers = tuple(gate.hard_gate_blockers())
    budget = gate.npu_ram_budget_mib()
    primary_need = checkpoint_est_ram_mib(primary_model, overhead_factor=gate.overhead_factor)

    if timing_policy == "always_dispatch":
        # Deliberate lower-bound control baseline: ignores contention & RAM waits at decision time.
        # Launch-site guardrails still enforce refusals and charge `watchdog_waste_s`!
        return TimingDecision(
            timing_policy=timing_policy,
            action="DISPATCH",
            checkpoint_id=primary_model,
            est_ram_mib=primary_need,
            reason="control_always_attempt_primary",
            blockers=blockers,
            all_gates_clear=len(blockers) == 0 and budget is not None and budget >= primary_need,
        )

    if timing_policy == "ram_wait_only":
        ram_ok = budget is not None and budget >= primary_need
        if not ram_ok:
            return TimingDecision(
                timing_policy=timing_policy,
                action="WAIT",
                checkpoint_id=None,
                est_ram_mib=None,
                reason=f"ram_wait_only_insufficient_budget:{budget}",
                blockers=blockers,
                all_gates_clear=False,
            )
        return TimingDecision(
            timing_policy=timing_policy,
            action="DISPATCH",
            checkpoint_id=primary_model,
            est_ram_mib=primary_need,
            reason="ram_ok_ignoring_cpu_and_commit_contention",
            blockers=blockers,
            all_gates_clear=len(blockers) == 0,
        )

    if timing_policy == "wait_on_contention":
        if blockers:
            return TimingDecision(
                timing_policy=timing_policy,
                action="WAIT",
                checkpoint_id=None,
                est_ram_mib=None,
                reason=f"leave_machine_alone:{','.join(blockers)}",
                blockers=blockers,
                all_gates_clear=False,
            )
        if gate.thermal_throttled or gate.foreground_active:
            return TimingDecision(
                timing_policy=timing_policy,
                action="WAIT",
                checkpoint_id=None,
                est_ram_mib=None,
                reason="leave_machine_alone:thermal_or_foreground_contention",
                blockers=(),
                all_gates_clear=True,
            )
        if budget is None or budget < primary_need:
            return TimingDecision(
                timing_policy=timing_policy,
                action="WAIT",
                checkpoint_id=None,
                est_ram_mib=None,
                reason=f"leave_machine_alone:primary_ram_budget_{budget}<{primary_need}",
                blockers=(),
                all_gates_clear=False,
            )
        return TimingDecision(
            timing_policy=timing_policy,
            action="DISPATCH",
            checkpoint_id=primary_model,
            est_ram_mib=primary_need,
            reason="host_clear_dispatch_primary",
            blockers=(),
            all_gates_clear=True,
        )

    # `downshift_or_wait`: prefers smaller admissible checkpoint when tight, else WAIT.
    chosen, downshifted, why = select_admissible_checkpoint(
        gate,
        allow_downshift=True,
        primary_model=primary_model,
    )
    if chosen is None:
        return TimingDecision(
            timing_policy=timing_policy,
            action="WAIT",
            checkpoint_id=None,
            est_ram_mib=None,
            reason=f"leave_machine_alone:{why}",
            blockers=blockers,
            all_gates_clear=False,
        )
    return TimingDecision(
        timing_policy=timing_policy,
        action="DOWNSHIFT_SMALLER_CHECKPOINT" if downshifted else "DISPATCH",
        checkpoint_id=chosen,
        est_ram_mib=checkpoint_est_ram_mib(chosen, overhead_factor=gate.overhead_factor),
        reason=why,
        blockers=(),
        all_gates_clear=True,
    )


def mask_verified_candidates(
    roots: Sequence[Mapping[str, Any]],
    catalysts: Sequence[Mapping[str, Any]],
    archive: ArchiveStateView,
    *,
    mask_known_duplicates: bool = True,
) -> list[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    """Universal AG11 mask: exclude previously verified `(root_id, catalyst_id)` for EVERY policy."""
    out: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    for root in roots:
        rid = str(root["root_id"])
        for cat in catalysts:
            cid = str(cat["catalyst_id"])
            if (rid, cid) in archive.verified_pairs:
                continue
            if mask_known_duplicates and cid == "rephrase_existing":
                continue
            out.append((root, cat))
    return out


def estimate_candidate_metrics(
    root: Mapping[str, Any],
    cat: Mapping[str, Any],
    archive: ArchiveStateView,
    *,
    speed_mult: float = 1.0,
    acc_mult: float = 1.0,
    grader_overhead_s: float = 1.5,
) -> tuple[float, float, float]:
    """Return `(est_N, est_V, est_charged_s)` using observable archive statistics only."""
    fam = str(root["family"])
    cid = str(cat["catalyst_id"])
    p_ok = float(cat["strength_by_family"][fam]) * float(acc_mult)
    fam_sat = 1.0 / (1.0 + 0.45 * archive.family_counts[fam])
    niche_sat = 1.0 / math.sqrt(1.0 + 0.8 * archive.niche_counts[(fam, cid)])
    if cid == "rephrase_existing":
        est_n = 0.0
        est_v = 0.0
    else:
        est_n = float(cat["novelty_base"]) * (1.0 - float(cat["dup_risk"])) * p_ok * niche_sat
        est_v = (
            float(cat["eig_base"])
            * (1.0 - float(cat["dup_risk"]))
            * p_ok
            * fam_sat
            * float(root["eig_bits"])
            / 1.3
        )
    est_s = float(cat["base_s"]) / max(0.1, float(speed_mult)) + grader_overhead_s
    return est_n, est_v, est_s


def decide_question(
    question_policy: QuestionPolicyId,
    roots: Sequence[Mapping[str, Any]],
    archive: ArchiveStateView,
    *,
    catalysts: Sequence[Mapping[str, Any]] = CATALYST_TEMPLATES,
    speed_mult: float = 1.0,
    acc_mult: float = 1.0,
    mask_known_duplicates: bool = True,
    min_value_per_charged_s: float = DEFAULT_MIN_VALUE_PER_CHARGED_S,
) -> QuestionDecision:
    """Evaluate Axis 2 (`what to ask`) deterministically over universally masked candidates."""
    total_count = len(roots) * len(catalysts)
    cands = mask_verified_candidates(
        roots,
        catalysts,
        archive,
        mask_known_duplicates=mask_known_duplicates,
    )
    if not cands:
        return QuestionDecision(
            question_policy=question_policy,
            root_id=None,
            catalyst_id=None,
            masked_candidate_count=0,
            total_candidate_count=total_count,
            est_N=0.0,
            est_V=0.0,
            est_charged_s=0.0,
            abstained_no_valuable_work=True,
            behavior_prob=None,
            reason="all_root_catalyst_pairs_exhausted",
        )

    scored: list[tuple[float, str, str, float, float, float]] = []
    for root, cat in cands:
        rid = str(root["root_id"])
        cid = str(cat["catalyst_id"])
        est_n, est_v, est_s = estimate_candidate_metrics(
            root,
            cat,
            archive,
            speed_mult=speed_mult,
            acc_mult=acc_mult,
        )
        if question_policy == "uniform_masked":
            # Deterministic lexical placeholder for design-time inspection; replay samples uniformly.
            score = 0.0
        elif question_policy == "novelty_first_masked":
            dir_bonus = 1.0 / (1.0 + archive.catalyst_counts[cid])
            score = est_n + 0.1 * dir_bonus
        elif question_policy == "eig_first_masked":
            score = est_v
        elif question_policy == "promptbreeder_masked":
            rewards = archive.catalyst_rewards.get(cid) or []
            mean_r = sum(rewards) / len(rewards) if rewards else 0.5
            ucb = 0.30 * math.sqrt(math.log(archive.step_count + 2) / max(1, len(rewards)))
            score = mean_r + ucb
        else:  # `cost_aware_nv_masked`
            score = (est_n + est_v) / max(1.0, est_s)
        scored.append((score, rid, cid, est_n, est_v, est_s))

    best_score, rid, cid, est_n, est_v, est_s = max(scored, key=lambda x: (x[0], x[1], x[2]))
    if question_policy == "cost_aware_nv_masked" and best_score < min_value_per_charged_s:
        return QuestionDecision(
            question_policy=question_policy,
            root_id=None,
            catalyst_id=None,
            masked_candidate_count=len(cands),
            total_candidate_count=total_count,
            est_N=est_n,
            est_V=est_v,
            est_charged_s=est_s,
            abstained_no_valuable_work=True,
            behavior_prob=None,
            reason=f"below_value_per_s_floor:{best_score:.4f}<{min_value_per_charged_s:.4f}",
        )
    bprob = round(1.0 / len(cands), 6) if question_policy == "uniform_masked" else None
    return QuestionDecision(
        question_policy=question_policy,
        root_id=rid,
        catalyst_id=cid,
        masked_candidate_count=len(cands),
        total_candidate_count=total_count,
        est_N=est_n,
        est_V=est_v,
        est_charged_s=est_s,
        abstained_no_valuable_work=False,
        behavior_prob=bprob,
        reason=f"selected_by_{question_policy}",
    )


def build_factored_decision_record(
    *,
    timing: TimingDecision,
    question: QuestionDecision | None,
    slot_id: int,
    regime_id: str,
    supervision_origin: Literal["design_only", "synthetic_replay", "real_npu"] = "design_only",
) -> dict[str, Any]:
    """Build canonical AG11 decision receipt separating Axis 1 and Axis 2 cleanly."""
    if timing.action == "WAIT" or question is None or question.abstained_no_valuable_work:
        final_action: TimingAction = "WAIT"
    else:
        final_action = timing.action

    rec: dict[str, Any] = {
        "schema": AG11_DECISION_SCHEMA,
        "slot_id": slot_id,
        "regime_id": regime_id,
        "timing_decision": timing.to_dict(),
        "question_decision": question.to_dict() if question is not None else None,
        "final_action": final_action,
        "supervision_origin": supervision_origin,
    }
    rec["decision_sha256"] = sha256_canonical(rec)[:16]
    return rec


def compute_3d_pareto_frontier(
    rows: Sequence[Mapping[str, Any]],
    *,
    max_watchdog_waste_s: float = DEFAULT_MAX_WATCHDOG_WASTE_S,
    max_foreground_interference_events: int = DEFAULT_MAX_FOREGROUND_INTERFERENCE_EVENTS,
) -> dict[str, Any]:
    """Compute 3D Pareto frontier `(max N, max V, min charged_s)` after non-compensatory gates.

    Watchdog waste and foreground interference are enforced strictly as SEPARATE constraints
    outside the 3D objective vector — a policy cannot trade extra interference for more `N`/`V`.
    """
    feasible: list[Mapping[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    for r in rows:
        pid = str(r["policy_id"])
        reasons: list[str] = []
        viols = int(r.get("policy_gate_violations", 0))
        wd_s = float(r.get("watchdog_waste_s", 0.0))
        fg_ev = int(r.get("foreground_interference_events", 0))
        if viols > 0:
            reasons.append(f"policy_gate_violations={viols}")
        if wd_s > max_watchdog_waste_s:
            reasons.append(f"watchdog_waste_s={wd_s:.2f}>{max_watchdog_waste_s:.2f}")
        if fg_ev > max_foreground_interference_events:
            reasons.append(f"foreground_interference_events={fg_ev}>{max_foreground_interference_events}")
        if reasons:
            excluded.append({"policy_id": pid, "constraint_failures": reasons})
        else:
            feasible.append(r)

    frontier: list[str] = []
    for a in feasible:
        an = float(a["total_N"])
        av = float(a["total_V"])
        ac = -float(a["elapsed_charged_s"])  # maximize negated charged time = minimize time
        dominated = False
        for b in feasible:
            if b["policy_id"] == a["policy_id"]:
                continue
            bn = float(b["total_N"])
            bv = float(b["total_V"])
            bc = -float(b["elapsed_charged_s"])
            if (bn >= an and bv >= av and bc >= ac) and (bn > an or bv > av or bc > ac):
                dominated = True
                break
        if not dominated:
            frontier.append(str(a["policy_id"]))

    return {
        "schema": AG11_FRONTIER_SCHEMA,
        "axes": ["maximize:total_N", "maximize:total_V", "minimize:elapsed_charged_s"],
        "separate_constraints": {
            "policy_gate_violations_eq": 0,
            "max_watchdog_waste_s": max_watchdog_waste_s,
            "max_foreground_interference_events": max_foreground_interference_events,
        },
        "feasible_policies": [str(r["policy_id"]) for r in feasible],
        "excluded_constraint_failures": excluded,
        "pareto_frontier_3d": sorted(frontier),
    }


def factorial_policy_grid() -> list[dict[str, str]]:
    """Return the complete `4 x 5 = 20` factored policy matrix."""
    return [
        {
            "policy_id": f"{tp}__{qp}",
            "timing_policy": tp,
            "question_policy": qp,
        }
        for tp in TIMING_POLICIES
        for qp in QUESTION_POLICIES
    ]
