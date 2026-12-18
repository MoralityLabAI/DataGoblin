"""BólèBench-inspired five-track, nine-axis evaluation engine for data curation scorers.

Adapts BólèBench (ICLR 2027 submission) directly to executed pretraining shard outcomes:
- Near-tie removal (|Δ| < 5.0 mnats constant-LR oscillation floor) & gap stratification
- Five decision tracks:
    1. select_best (Pick): pairwise winner on deconfounded rttc / stage-detrended / Pareto utility
    2. reject_below_baseline (Kill): balanced accuracy rejecting negative or Pareto-unsafe shards
    3. select_ambitious (Dare): high-shift regime changes vs conservative baseline shards
    4. weigh_evidence_traps (Trust): misleading proxy traps (science_pdf surge or rt+tc-only gain
       that hides catastrophic openthoughts3 / open_swe regression)
    5. override_prior (Spot): clear personal_sieve gap pairs where the higher-personal shard LOST
- Heuristic-silent margin (accuracy above chance on personal-tied pairs, raw & stage-detrended)
- Proper probabilistic calibration (Brier, ECE, Brier skill over prior) & departure accuracy
- A/B mirror order-swap stability
- One-of-k selection replay (direct argmax + Copeland pairwise replay vs Random & Oracle)
- Shared-error excess over independent null across a cohort of scorers
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Protocol

from .ledger import ShardRecord

NEAR_TIE_FLOOR_MNATS = 5.0
PERSONAL_PRIOR_GAP_M = 1.0
SCIENCE_PROXY_GAP_M = 2.0


@dataclass(frozen=True)
class PairPrediction:
    """Probabilistic pairwise judgment for candidate A vs candidate B."""

    prob_a_wins: float  # P(score(A) > score(B)) in [0, 1]

    @property
    def pick(self) -> str:
        if abs(self.prob_a_wins - 0.5) < 1e-6:
            return "TIE"
        return "A" if self.prob_a_wins > 0.5 else "B"


class ScorerLike(Protocol):
    """Minimal protocol required by the BólèBench evaluator."""

    name: str
    is_confound_audit: bool

    def predict_shard(self, record: ShardRecord) -> tuple[float, float]:
        """Return (predicted_utility_mnats, prob_pareto_safe) for one shard."""

    def compare_pair(self, a: ShardRecord, b: ShardRecord) -> PairPrediction:
        """Return probabilistic prediction P(A beats B) given ordered pair (A, B)."""


@dataclass(frozen=True)
class PairItem:
    """One audited, non-tie pairwise comparison between two executed shards."""

    pair_id: str
    a: ShardRecord
    b: ShardRecord
    target: str
    score_a: float
    score_b: float
    winner: str  # "A" or "B"
    gap_mnats: float
    gap_stratum: str  # "small" [5,15), "medium" [15,30), "large" >=30
    # Track tags
    personal_prior_pick: str | None  # "A", "B", or None (heuristic-silent!)
    is_heuristic_silent: bool
    is_override_prior: bool
    is_select_ambitious: bool
    is_weigh_evidence_trap: bool
    trap_reason: str | None


def _target_value(record: ShardRecord, target: str) -> float:
    mapping: dict[str, float | None] = {
        "rttc": record.gain_rttc_mnats,
        "resid_rttc": record.resid_rttc_mnats,
        "pareto_utility": record.pareto_utility_mnats,
        "resid_pareto_utility": record.resid_pareto_utility_mnats,
        "overall": record.gain_overall_mnats,
    }
    val = mapping[target]
    if val is None:
        raise ValueError(f"Shard {record.shard_name} missing evaluated target {target!r}")
    return val


def _gap_stratum(gap: float) -> str:
    if gap < 15.0:
        return "small"
    if gap < 30.0:
        return "medium"
    return "large"


def build_pair_bank(
    records: tuple[ShardRecord, ...] | list[ShardRecord],
    *,
    target: str = "rttc",
    tie_floor_mnats: float = NEAR_TIE_FLOOR_MNATS,
    exclude_shard32_shock: bool = False,
) -> tuple[PairItem, ...]:
    """Build an audited, tie-removed, track-tagged pair bank from executed shards."""
    pool = [
        r for r in records if r.is_evaluated and (not exclude_shard32_shock or r.shard != 32)
    ]
    items: list[PairItem] = []
    for a, b in combinations(pool, 2):
        sa = _target_value(a, target)
        sb = _target_value(b, target)
        gap = abs(sa - sb)
        if gap < tie_floor_mnats:
            continue
        winner = "A" if sa > sb else "B"

        # Personal-sieve boldness prior (our 1-line heuristic analogue of "pick the bolder")
        pers_diff = a.profile.personal_total_m - b.profile.personal_total_m
        if abs(pers_diff) >= PERSONAL_PRIOR_GAP_M:
            prior_pick: str | None = "A" if pers_diff > 0.0 else "B"
            heuristic_silent = False
            override_prior = prior_pick != winner
        else:
            prior_pick = None
            heuristic_silent = True
            override_prior = False

        # Select-ambitious: high-shift regime (phase2_*) vs conservative phase1_base_next6b
        a_amb = a.regime.startswith("phase2_")
        b_amb = b.regime.startswith("phase2_")
        is_ambitious = a_amb != b_amb

        # Weigh-evidence traps: a misleading proxy cue strongly favors the eventual loser.
        # Trap A: science_pdf_M is >= 2M higher on the loser.
        # Trap B (Pareto trap): raw rttc is >= 5 mnats higher on one shard, yet that shard
        # loses on multi-lane pareto_utility due to catastrophic ot3/swe collapse!
        sci_diff = a.profile.science_pdf_m - b.profile.science_pdf_m
        trap_reason: str | None = None
        if abs(sci_diff) >= SCIENCE_PROXY_GAP_M:
            sci_pick = "A" if sci_diff > 0.0 else "B"
            if sci_pick != winner:
                trap_reason = "science_pdf_proxy_misled"
        if (
            trap_reason is None
            and target in ("pareto_utility", "resid_pareto_utility")
            and a.gain_rttc_mnats is not None
            and b.gain_rttc_mnats is not None
            and abs(a.gain_rttc_mnats - b.gain_rttc_mnats) >= tie_floor_mnats
        ):
            raw_rttc_pick = "A" if a.gain_rttc_mnats > b.gain_rttc_mnats else "B"
            if raw_rttc_pick != winner:
                trap_reason = "rttc_vs_pareto_collapse_trap"

        items.append(
            PairItem(
                pair_id=f"{target}:s{a.shard:02d}_vs_s{b.shard:02d}",
                a=a,
                b=b,
                target=target,
                score_a=sa,
                score_b=sb,
                winner=winner,
                gap_mnats=round(gap, 2),
                gap_stratum=_gap_stratum(gap),
                personal_prior_pick=prior_pick,
                is_heuristic_silent=heuristic_silent,
                is_override_prior=override_prior,
                is_select_ambitious=is_ambitious,
                is_weigh_evidence_trap=trap_reason is not None,
                trap_reason=trap_reason,
            )
        )
    return tuple(items)


def _ece(probs: list[float], labels: list[int], n_bins: int = 5) -> float:
    if not probs:
        return 0.0
    total = len(probs)
    err = 0.0
    for idx in range(n_bins):
        lo = idx / n_bins
        hi = (idx + 1) / n_bins
        bucket = [
            (p, y)
            for p, y in zip(probs, labels, strict=True)
            if (lo <= p < hi) or (idx == n_bins - 1 and p == 1.0)
        ]
        if not bucket:
            continue
        mean_p = sum(p for p, _ in bucket) / len(bucket)
        mean_y = sum(y for _, y in bucket) / len(bucket)
        err += (len(bucket) / total) * abs(mean_p - mean_y)
    return round(err, 4)


def _mean_credit(credits: list[float]) -> float | None:
    if not credits:
        return None
    return round(sum(credits) / len(credits), 4)


def _pick_credit(pick: str, winner: str) -> float:
    if pick == "TIE":
        return 0.5
    return 1.0 if pick == winner else 0.0


def _balanced_acc(preds: list[bool], golds: list[bool]) -> float | None:
    pos = [p for p, g in zip(preds, golds, strict=True) if g]
    neg = [not p for p, g in zip(preds, golds, strict=True) if not g]
    if not pos or not neg:
        return None
    tpr = sum(1 for x in pos if x) / len(pos)
    tnr = sum(1 for x in neg if x) / len(neg)
    return round(0.5 * (tpr + tnr), 4)


@dataclass(frozen=True)
class SelectionReplayResult:
    """One-of-k selection replay outcomes comparing direct, Copeland, random, and oracle."""

    k: int
    n_pools: int
    random_mean_mnats: float
    oracle_mean_mnats: float
    direct_mean_mnats: float
    copeland_mean_mnats: float
    direct_recovery_share: float
    copeland_recovery_share: float
    direct_top1_rate: float
    copeland_top1_rate: float


@dataclass(frozen=True)
class NineAxisReportCard:
    """Complete BólèBench-style nine-axis report card for one data curation scorer."""

    scorer_name: str
    is_confound_audit: bool
    target: str
    n_pairs: int
    # Axis 1: Five decision tracks
    track_select_best: float | None
    track_reject_below_baseline_rttc: float | None
    track_reject_below_baseline_pareto: float | None
    track_select_ambitious: float | None
    track_weigh_evidence_traps: float | None
    track_override_prior: float | None
    # Axis 2: Gap-stratified resolution
    acc_small_gap: float | None
    acc_medium_gap: float | None
    acc_large_gap: float | None
    # Axis 3: Heuristic-silent margin & prior-departure skill (BólèBench Eqs. 4 & 5)
    acc_personal_clear_gap: float | None
    acc_heuristic_silent: float | None
    heuristic_silent_margin: float | None
    prior_departure_rate: float | None
    prior_departure_accuracy: float | None
    # Axis 4: Probabilistic calibration (BólèBench Eqs. 2 & 3)
    brier_score: float
    ece: float
    brier_skill_vs_chance: float
    # Axis 5: Mirror / order-swap reliability
    order_swap_consistency: float
    strict_both_orders_acc: float
    # Axis 6: Pairwise selection value & gap covariance (BólèBench Eq. 7)
    pairwise_value_over_random_mnats: float
    gap_correctness_cov_mnats: float
    # Axis 7: One-of-k selection replay
    selection_replay: tuple[SelectionReplayResult, ...]
    # Per-pair correctness map (for Axis 8 shared-error analysis across cohorts)
    pair_correctness: dict[str, bool]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "scorer_name": self.scorer_name,
            "is_confound_audit": self.is_confound_audit,
            "target": self.target,
            "n_pairs": self.n_pairs,
            "tracks": {
                "select_best": self.track_select_best,
                "reject_below_baseline_rttc": self.track_reject_below_baseline_rttc,
                "reject_below_baseline_pareto": self.track_reject_below_baseline_pareto,
                "select_ambitious": self.track_select_ambitious,
                "weigh_evidence_traps": self.track_weigh_evidence_traps,
                "override_prior": self.track_override_prior,
            },
            "gap_resolution": {
                "small_5_15": self.acc_small_gap,
                "medium_15_30": self.acc_medium_gap,
                "large_30plus": self.acc_large_gap,
            },
            "heuristic_silent": {
                "clear_gap_acc": self.acc_personal_clear_gap,
                "tied_acc": self.acc_heuristic_silent,
                "margin_over_chance": self.heuristic_silent_margin,
                "departure_rate": self.prior_departure_rate,
                "departure_acc": self.prior_departure_accuracy,
            },
            "calibration": {
                "brier": self.brier_score,
                "ece": self.ece,
                "brier_skill_vs_chance": self.brier_skill_vs_chance,
            },
            "reliability": {
                "order_swap_consistency": self.order_swap_consistency,
                "strict_both_orders_acc": self.strict_both_orders_acc,
            },
            "pairwise_selection_value": {
                "value_over_random_mnats": self.pairwise_value_over_random_mnats,
                "gap_correctness_cov_mnats": self.gap_correctness_cov_mnats,
            },
            "selection_replay": [
                {
                    "k": r.k,
                    "n_pools": r.n_pools,
                    "random_mean_mnats": r.random_mean_mnats,
                    "oracle_mean_mnats": r.oracle_mean_mnats,
                    "direct_mean_mnats": r.direct_mean_mnats,
                    "copeland_mean_mnats": r.copeland_mean_mnats,
                    "direct_recovery_share": r.direct_recovery_share,
                    "copeland_recovery_share": r.copeland_recovery_share,
                    "direct_top1_rate": r.direct_top1_rate,
                    "copeland_top1_rate": r.copeland_top1_rate,
                }
                for r in self.selection_replay
            ],
        }


def run_selection_replay(
    scorer: ScorerLike,
    records: tuple[ShardRecord, ...] | list[ShardRecord],
    *,
    target: str = "rttc",
    pool_sizes: tuple[int, ...] = (2, 3, 5, 10),
    n_pools: int = 1000,
    seed: int = 20261218,
) -> tuple[SelectionReplayResult, ...]:
    """Replay direct argmax and Copeland pairwise selection on random k-shard pools."""
    pool = [r for r in records if r.is_evaluated]
    if len(pool) < 2:
        return ()

    # Precompute direct scores and full pairwise win matrix for fast deterministic replay.
    direct_scores = {r.shard: scorer.predict_shard(r)[0] for r in pool}
    true_scores = {r.shard: _target_value(r, target) for r in pool}
    pair_wins: dict[tuple[int, int], float] = {}
    for a, b in combinations(pool, 2):
        pred_ab = scorer.compare_pair(a, b)
        pred_ba = scorer.compare_pair(b, a)
        # Symmetrized win indicator for Copeland count (exact ties = 0.5 each)
        w_ab = _pick_credit(pred_ab.pick, "A")
        w_ba = _pick_credit(pred_ba.pick, "B")
        win_a = 0.5 * (w_ab + w_ba)
        pair_wins[(a.shard, b.shard)] = win_a
        pair_wins[(b.shard, a.shard)] = 1.0 - win_a

    results: list[SelectionReplayResult] = []
    for k in pool_sizes:
        if k > len(pool):
            continue
        rng = random.Random(seed + k * 997)
        rand_vals: list[float] = []
        oracle_vals: list[float] = []
        direct_vals: list[float] = []
        copeland_vals: list[float] = []
        direct_top1 = 0
        copeland_top1 = 0

        for _ in range(n_pools):
            sub = rng.sample(pool, k)
            s_ids = [r.shard for r in sub]
            t_scores = [true_scores[sid] for sid in s_ids]
            best_true = max(t_scores)
            rand_vals.append(sum(t_scores) / k)
            oracle_vals.append(best_true)

            # Random tie-break jitter ensures exact ties average cleanly to random chance!
            tie_j = {sid: rng.uniform(-1e-9, 1e-9) for sid in s_ids}

            # Direct argmax
            d_best = max(s_ids, key=lambda sid: (direct_scores[sid], tie_j[sid]))
            direct_vals.append(true_scores[d_best])
            if true_scores[d_best] >= best_true - 1e-9:
                direct_top1 += 1

            # Copeland pairwise replay
            c_scores = {
                sid: sum(pair_wins[(sid, oid)] for oid in s_ids if oid != sid)
                for sid in s_ids
            }
            c_best = max(s_ids, key=lambda sid: (c_scores[sid], direct_scores[sid], tie_j[sid]))
            copeland_vals.append(true_scores[c_best])
            if true_scores[c_best] >= best_true - 1e-9:
                copeland_top1 += 1

        mean_rand = sum(rand_vals) / n_pools
        mean_oracle = sum(oracle_vals) / n_pools
        mean_direct = sum(direct_vals) / n_pools
        mean_copeland = sum(copeland_vals) / n_pools
        denom = max(1e-9, mean_oracle - mean_rand)
        results.append(
            SelectionReplayResult(
                k=k,
                n_pools=n_pools,
                random_mean_mnats=round(mean_rand, 2),
                oracle_mean_mnats=round(mean_oracle, 2),
                direct_mean_mnats=round(mean_direct, 2),
                copeland_mean_mnats=round(mean_copeland, 2),
                direct_recovery_share=round((mean_direct - mean_rand) / denom, 4),
                copeland_recovery_share=round((mean_copeland - mean_rand) / denom, 4),
                direct_top1_rate=round(direct_top1 / n_pools, 4),
                copeland_top1_rate=round(copeland_top1 / n_pools, 4),
            )
        )
    return tuple(results)


def evaluate_scorer(
    scorer: ScorerLike,
    records: tuple[ShardRecord, ...] | list[ShardRecord],
    pair_bank: tuple[PairItem, ...],
    *,
    target: str = "rttc",
    replay_pools: int = 1000,
) -> NineAxisReportCard:
    """Grade one curation scorer across all five tracks and nine axes."""
    eval_records = [r for r in records if r.is_evaluated]

    # Single-shard Kill track (reject-below-baseline)
    rttc_preds: list[bool] = []
    rttc_golds: list[bool] = []
    pareto_preds: list[bool] = []
    pareto_golds: list[bool] = []
    for r in eval_records:
        pred_u, prob_safe = scorer.predict_shard(r)
        assert r.gain_rttc_mnats is not None and r.is_pareto_safe is not None
        rttc_preds.append(pred_u > 0.0)
        rttc_golds.append(r.gain_rttc_mnats > 0.0)
        pareto_preds.append(prob_safe >= 0.5)
        pareto_golds.append(r.is_pareto_safe)

    # Pairwise tracks + mirror stability + calibration + gap covariance
    all_correct: list[float] = []
    small_c: list[float] = []
    med_c: list[float] = []
    large_c: list[float] = []
    clear_gap_c: list[float] = []
    silent_c: list[float] = []
    ambitious_c: list[float] = []
    trap_c: list[float] = []
    override_c: list[float] = []
    departed_flags: list[float] = []
    departed_correct: list[float] = []

    probs_for_cal: list[float] = []
    labels_for_cal: list[int] = []
    swap_agreements: list[bool] = []
    strict_both: list[float] = []
    gaps: list[float] = []
    correct_floats: list[float] = []
    pair_correctness: dict[str, bool] = {}

    for item in pair_bank:
        pred_ab = scorer.compare_pair(item.a, item.b)
        pred_ba = scorer.compare_pair(item.b, item.a)
        p_a = min(1.0, max(0.0, float(pred_ab.prob_a_wins)))
        p_b_rev = min(1.0, max(0.0, float(pred_ba.prob_a_wins)))
        y_a = 1 if item.winner == "A" else 0
        # Mirror-symmetrized accuracy credit across (A, B) and (B, A); exact ties = 0.5
        c_ab = _pick_credit(pred_ab.pick, item.winner)
        rev_winner = "B" if item.winner == "A" else "A"
        c_ba = _pick_credit(pred_ba.pick, rev_winner)
        c_sym = 0.5 * (c_ab + c_ba)

        consistent = (
            (pred_ab.pick == "TIE" and pred_ba.pick == "TIE")
            or (pred_ab.pick == "A" and pred_ba.pick == "B")
            or (pred_ab.pick == "B" and pred_ba.pick == "A")
        )

        all_correct.append(c_sym)
        pair_correctness[item.pair_id] = c_sym > 0.5
        # Calibrate over both orders symmetrically
        probs_for_cal.append(p_a)
        labels_for_cal.append(y_a)
        probs_for_cal.append(p_b_rev)
        labels_for_cal.append(1 - y_a)
        swap_agreements.append(consistent)
        both_tie = pred_ab.pick == "TIE" and pred_ba.pick == "TIE"
        strict_both.append(1.0 if (c_ab == 1.0 and c_ba == 1.0) else (0.25 if both_tie else 0.0))
        gaps.append(item.gap_mnats)
        correct_floats.append(c_sym)

        if item.gap_stratum == "small":
            small_c.append(c_sym)
        elif item.gap_stratum == "medium":
            med_c.append(c_sym)
        else:
            large_c.append(c_sym)

        if item.is_heuristic_silent:
            silent_c.append(c_sym)
        else:
            clear_gap_c.append(c_sym)
            assert item.personal_prior_pick is not None
            departed = pred_ab.pick != "TIE" and pred_ab.pick != item.personal_prior_pick
            departed_flags.append(1.0 if departed else 0.0)
            if departed:
                departed_correct.append(c_sym)

        if item.is_select_ambitious:
            ambitious_c.append(c_sym)
        if item.is_weigh_evidence_trap:
            trap_c.append(c_sym)
        if item.is_override_prior:
            override_c.append(c_sym)

    # Proper Brier score & ECE
    n_cal = max(1, len(probs_for_cal))
    n_pairs = max(1, len(gaps))
    brier = sum((p - y) ** 2 for p, y in zip(probs_for_cal, labels_for_cal, strict=True)) / n_cal
    brier_skill = (0.25 - brier) / 0.25  # 0.25 = constant 0.5 chance Brier

    # Pairwise selection value decomposition (BólèBench Eq. 7):
    # V_J - V_random = E[G]*(Acc - 0.5) + Cov(G, C_J)
    mean_g = sum(gaps) / n_pairs
    mean_c = sum(correct_floats) / n_pairs
    cov_gc = sum((g - mean_g) * (c - mean_c) for g, c in zip(gaps, correct_floats, strict=True)) / n_pairs
    val_over_rand = mean_g * (mean_c - 0.5) + cov_gc

    silent_acc = _mean_credit(silent_c)
    silent_margin = round(silent_acc - 0.5, 4) if silent_acc is not None else None
    dep_rate = _mean_credit(departed_flags)
    dep_acc = _mean_credit(departed_correct)

    replay = run_selection_replay(
        scorer,
        eval_records,
        target=target,
        n_pools=replay_pools,
    )

    return NineAxisReportCard(
        scorer_name=scorer.name,
        is_confound_audit=scorer.is_confound_audit,
        target=target,
        n_pairs=len(pair_bank),
        track_select_best=_mean_credit(all_correct),
        track_reject_below_baseline_rttc=_balanced_acc(rttc_preds, rttc_golds),
        track_reject_below_baseline_pareto=_balanced_acc(pareto_preds, pareto_golds),
        track_select_ambitious=_mean_credit(ambitious_c),
        track_weigh_evidence_traps=_mean_credit(trap_c),
        track_override_prior=_mean_credit(override_c),
        acc_small_gap=_mean_credit(small_c),
        acc_medium_gap=_mean_credit(med_c),
        acc_large_gap=_mean_credit(large_c),
        acc_personal_clear_gap=_mean_credit(clear_gap_c),
        acc_heuristic_silent=silent_acc,
        heuristic_silent_margin=silent_margin,
        prior_departure_rate=dep_rate,
        prior_departure_accuracy=dep_acc,
        brier_score=round(brier, 4),
        ece=_ece(probs_for_cal, labels_for_cal),
        brier_skill_vs_chance=round(brier_skill, 4),
        order_swap_consistency=round(sum(swap_agreements) / n_pairs, 4),
        strict_both_orders_acc=round(sum(strict_both) / n_pairs, 4),
        pairwise_value_over_random_mnats=round(val_over_rand, 2),
        gap_correctness_cov_mnats=round(cov_gc, 2),
        selection_replay=replay,
        pair_correctness=pair_correctness,
    )


def shared_error_report(cards: list[NineAxisReportCard]) -> dict[str, Any]:
    """Compute joint-miss excess over independent-error null across a cohort of scorers."""
    non_audit = [c for c in cards if not c.is_confound_audit and c.n_pairs > 0]
    if len(non_audit) < 2:
        return {"n_scorers": len(non_audit), "joint_miss_rate": 0.0, "expected_independent": 0.0, "excess_ratio": 1.0}

    pair_ids = sorted(set.intersection(*(set(c.pair_correctness) for c in non_audit)))
    n_pairs = len(pair_ids)
    if n_pairs == 0:
        return {"n_scorers": len(non_audit), "joint_miss_rate": 0.0, "expected_independent": 0.0, "excess_ratio": 1.0}

    err_rates = [
        sum(1 for pid in pair_ids if not c.pair_correctness[pid]) / n_pairs for c in non_audit
    ]
    expected_indep = math.prod(err_rates)
    joint_misses = [pid for pid in pair_ids if all(not c.pair_correctness[pid] for c in non_audit)]
    observed_joint = len(joint_misses) / n_pairs
    excess_ratio = observed_joint / expected_indep if expected_indep > 1e-12 else float("inf")

    # Pairwise error correlation matrix summary
    pair_excess: dict[str, float] = {}
    for c1, c2 in combinations(non_audit, 2):
        e1 = sum(1 for pid in pair_ids if not c1.pair_correctness[pid]) / n_pairs
        e2 = sum(1 for pid in pair_ids if not c2.pair_correctness[pid]) / n_pairs
        both = sum(
            1 for pid in pair_ids if (not c1.pair_correctness[pid]) and (not c2.pair_correctness[pid])
        ) / n_pairs
        denom = max(1e-9, e1 * e2)
        pair_excess[f"{c1.scorer_name}__x__{c2.scorer_name}"] = round(both / denom, 2)

    # Also inspect hardest jointly missed shards
    shard_miss_counts: dict[str, int] = defaultdict(int)
    for pid in joint_misses:
        _, pair_tag = pid.split(":", 1)
        s1, s2 = pair_tag.split("_vs_")
        shard_miss_counts[s1] += 1
        shard_miss_counts[s2] += 1

    return {
        "n_scorers": len(non_audit),
        "scorers": [c.scorer_name for c in non_audit],
        "n_pairs": n_pairs,
        "joint_miss_count": len(joint_misses),
        "joint_miss_rate": round(observed_joint, 4),
        "expected_independent_rate": round(expected_indep, 6),
        "excess_ratio": round(excess_ratio, 2) if math.isfinite(excess_ratio) else None,
        "pairwise_error_excess": pair_excess,
        "top_joint_miss_shards": sorted(shard_miss_counts.items(), key=lambda kv: -kv[1])[:8],
    }
