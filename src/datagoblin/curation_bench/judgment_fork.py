"""DG-JUDGMENT-01: Three-arm checkpoint fork custody auditor and transferable judgment evaluator.

Implements the controlled experiment designed to test whether chronological research decision
traces teach transferable research judgment (beyond NLL/perplexity drops and beyond one
researcher's house style):

  Arm A: generic_research_prose    (matched tokens, topic mix, optimizer schedule)
  Arm B: single_researcher_traces  (1 consented researcher)
  Arm C: multi_researcher_traces   (>= 4 consented/licensed researchers, max share <= 0.40)

With hard whole-researcher AND whole-problem holdout custody checks, evaluated on three
executable/verifiable decision tasks:
  1. pick_next_experiment   (pairwise blinded, mirror-symmetrized, Brier-scored)
  2. catch_bad_control      (binary control/confound audit, balanced accuracy + false-alarm rate)
  3. stop_unproductive_run  (3-way STOP / PIVOT_CONTROL / CONTINUE, macro-F1 + sunk-cost recall)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

ALLOWED_RIGHTS_STATUSES: frozenset[str] = frozenset({
    "consented_first_party",
    "permissive_license_verified",
})

STOP_LABELS: tuple[str, ...] = ("STOP", "PIVOT_CONTROL", "CONTINUE")


@dataclass(frozen=True)
class TraceSourceRecord:
    """One licensed/consented corpus source admitted into a training fork arm."""

    source_id: str
    researcher_id: str | None  # None allowed only for generic_research_prose
    problem_lineage_ids: tuple[str, ...]
    tokens: int
    topic_shares: dict[str, float]
    rights_status: str


@dataclass(frozen=True)
class ForkArmManifest:
    """Frozen manifest for one arm of the 3-arm checkpoint fork experiment."""

    arm_id: str  # "generic_research_prose" | "single_researcher_traces" | "multi_researcher_traces"
    parent_checkpoint_sha256: str
    optimizer_family: str
    lr_schedule_id: str
    batch_positions: int
    seed_schedule_id: str
    sources: tuple[TraceSourceRecord, ...]

    @property
    def total_tokens(self) -> int:
        return sum(s.tokens for s in self.sources)

    @property
    def topic_mix(self) -> dict[str, float]:
        tot = float(self.total_tokens)
        if tot <= 0.0:
            return {}
        agg: dict[str, float] = {}
        for src in self.sources:
            for topic, share in src.topic_shares.items():
                agg[topic] = agg.get(topic, 0.0) + (src.tokens / tot) * share
        return {k: round(v, 6) for k, v in sorted(agg.items())}

    @property
    def researcher_token_shares(self) -> dict[str, float]:
        tot = float(self.total_tokens)
        if tot <= 0.0:
            return {}
        agg: dict[str, float] = {}
        for src in self.sources:
            if src.researcher_id is not None:
                agg[src.researcher_id] = agg.get(src.researcher_id, 0.0) + src.tokens / tot
        return {k: round(v, 6) for k, v in sorted(agg.items())}

    @property
    def problem_lineages(self) -> set[str]:
        return {pid for src in self.sources for pid in src.problem_lineage_ids}


@dataclass(frozen=True)
class JudgmentEvalItem:
    """One held-out research-judgment test item across the three decision tasks."""

    item_id: str
    task_id: str  # "pick_next_experiment" | "catch_bad_control" | "stop_unproductive_run"
    eval_slice: str  # "unseen_researcher_unseen_problem" | "same_researcher_unseen_problem"
    researcher_id: str
    problem_lineage_id: str
    gold_label: str  # "A"/"B" for pick; "BAD_CONTROL"/"VALID_CONTROL" for control; STOP/PIVOT_CONTROL/CONTINUE
    # Optional metadata for BólèBench-style diagnostics
    is_heuristic_silent: bool = False
    is_override_prior: bool = False
    is_sunk_cost_trap: bool = False
    surface_longer_label: str | None = None  # For length-cue baseline audit on pairwise items


@dataclass(frozen=True)
class JudgmentPrediction:
    """Model prediction for one JudgmentEvalItem."""

    item_id: str
    predicted_label: str
    confidence: float  # Probability assigned to predicted_label (or P(gold_positive) for binary)
    # Optional mirror-order prediction for pairwise A/B order-swap consistency
    mirror_predicted_label: str | None = None


@dataclass(frozen=True)
class CustodyAuditReport:
    """Fail-closed custody, rights, matching, and holdout audit for a 3-arm fork."""

    passed: bool
    violations: tuple[str, ...]
    token_rel_spread: float
    max_topic_l1_distance: float
    arm_researcher_counts: dict[str, int]
    eval_researcher_count: int
    eval_problem_count: int


def _l1_distance(a: dict[str, float], b: dict[str, float]) -> float:
    keys = set(a) | set(b)
    return round(sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys), 6)


def audit_fork_experiment(
    arms: list[ForkArmManifest],
    eval_items: list[JudgmentEvalItem],
    *,
    max_token_rel_diff: float = 0.01,
    max_topic_l1: float = 0.05,
    min_multi_researchers: int = 4,
    max_single_share_in_multi: float = 0.40,
) -> CustodyAuditReport:
    """Fail-closed audit verifying rights, schedule/token/topic parity, and whole-researcher/problem holdout."""
    violations: list[str] = []
    by_id = {arm.arm_id: arm for arm in arms}
    expected_arms = ("generic_research_prose", "single_researcher_traces", "multi_researcher_traces")
    for req in expected_arms:
        if req not in by_id:
            violations.append(f"missing_required_arm:{req}")

    if not arms:
        return CustodyAuditReport(False, tuple(violations), 1.0, 1.0, {}, 0, 0)

    # 1. Identical parent checkpoint, optimizer, LR schedule, batch size, seed schedule
    ref = arms[0]
    for arm in arms[1:]:
        if arm.parent_checkpoint_sha256 != ref.parent_checkpoint_sha256:
            violations.append(f"parent_checkpoint_mismatch:{arm.arm_id}")
        if arm.optimizer_family != ref.optimizer_family:
            violations.append(f"optimizer_mismatch:{arm.arm_id}")
        if arm.lr_schedule_id != ref.lr_schedule_id:
            violations.append(f"lr_schedule_mismatch:{arm.arm_id}")
        if arm.batch_positions != ref.batch_positions:
            violations.append(f"batch_positions_mismatch:{arm.arm_id}")
        if arm.seed_schedule_id != ref.seed_schedule_id:
            violations.append(f"seed_schedule_mismatch:{arm.arm_id}")

    # 2. Rights / consent clearance on every source in every arm
    for arm in arms:
        if arm.total_tokens <= 0:
            violations.append(f"empty_arm_tokens:{arm.arm_id}")
        for src in arm.sources:
            if src.rights_status not in ALLOWED_RIGHTS_STATUSES:
                violations.append(f"uncleared_rights:{arm.arm_id}:{src.source_id}:{src.rights_status}")
            if arm.arm_id != "generic_research_prose" and not src.researcher_id:
                violations.append(f"missing_researcher_id:{arm.arm_id}:{src.source_id}")

    # 3. Matched token budget & matched topic mix across all arms
    totals = [arm.total_tokens for arm in arms]
    mean_tok = sum(totals) / max(1, len(totals))
    token_rel_spread = max(abs(t - mean_tok) / max(1.0, mean_tok) for t in totals) if mean_tok > 0 else 1.0
    if token_rel_spread > max_token_rel_diff:
        violations.append(f"token_budget_mismatch:rel_spread={token_rel_spread:.4f}>{max_token_rel_diff}")

    max_l1 = 0.0
    for i, a in enumerate(arms):
        for b in arms[i + 1 :]:
            d = _l1_distance(a.topic_mix, b.topic_mix)
            max_l1 = max(max_l1, d)
    if max_l1 > max_topic_l1:
        violations.append(f"topic_mix_mismatch:l1={max_l1:.4f}>{max_topic_l1}")

    # 4. Researcher-count & diversity contracts for single vs multi trace arms
    arm_r_counts: dict[str, int] = {}
    for arm in arms:
        rshares = arm.researcher_token_shares
        arm_r_counts[arm.arm_id] = len(rshares)
        if arm.arm_id == "single_researcher_traces" and len(rshares) != 1:
            violations.append(f"single_researcher_arm_count_invalid:{len(rshares)}")
        if arm.arm_id == "multi_researcher_traces":
            if len(rshares) < min_multi_researchers:
                violations.append(
                    f"multi_researcher_count_too_low:{len(rshares)}<{min_multi_researchers}"
                )
            if rshares and max(rshares.values()) > max_single_share_in_multi:
                violations.append(
                    f"multi_researcher_dominated:max_share={max(rshares.values()):.3f}>{max_single_share_in_multi}"
                )

    # 5. Whole-researcher AND whole-problem holdout custody checks!
    all_train_researchers = {
        rid for arm in arms for rid in arm.researcher_token_shares
    }
    all_train_problems = {pid for arm in arms for pid in arm.problem_lineages}

    transfer_items = [it for it in eval_items if it.eval_slice == "unseen_researcher_unseen_problem"]
    for it in transfer_items:
        if it.researcher_id in all_train_researchers:
            violations.append(f"transfer_researcher_leakage:{it.item_id}:{it.researcher_id}")

    for it in eval_items:
        if it.problem_lineage_id in all_train_problems:
            violations.append(f"eval_problem_lineage_leakage:{it.item_id}:{it.problem_lineage_id}")

    eval_researchers = {it.researcher_id for it in eval_items}
    eval_problems = {it.problem_lineage_id for it in eval_items}

    return CustodyAuditReport(
        passed=len(violations) == 0,
        violations=tuple(violations),
        token_rel_spread=round(token_rel_spread, 6),
        max_topic_l1_distance=round(max_l1, 6),
        arm_researcher_counts=arm_r_counts,
        eval_researcher_count=len(eval_researchers),
        eval_problem_count=len(eval_problems),
    )


def _macro_f1(golds: list[str], preds: list[str], labels: tuple[str, ...]) -> float:
    f1s: list[float] = []
    for lbl in labels:
        tp = sum(1 for g, p in zip(golds, preds, strict=True) if g == lbl and p == lbl)
        fp = sum(1 for g, p in zip(golds, preds, strict=True) if g != lbl and p == lbl)
        fn = sum(1 for g, p in zip(golds, preds, strict=True) if g == lbl and p != lbl)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return round(sum(f1s) / max(1, len(f1s)), 4)


def _score_slice(
    items: list[JudgmentEvalItem],
    pred_map: dict[str, JudgmentPrediction],
) -> dict[str, Any]:
    """Score one evaluation slice across all three research-judgment tasks."""
    # Task 1: pick_next_experiment (pairwise blinded)
    pick_items = [it for it in items if it.task_id == "pick_next_experiment"]
    pick_credits: list[float] = []
    pick_brier: list[float] = []
    pick_silent: list[float] = []
    pick_override: list[float] = []
    pick_swap: list[bool] = []
    pick_len_baseline: list[float] = []

    for it in pick_items:
        pr = pred_map[it.item_id]
        ok_fwd = 1.0 if pr.predicted_label == it.gold_label else 0.0
        if pr.mirror_predicted_label is not None:
            # Mirror prompt flips A <-> B; consistent means mirror_pred != fwd_pred
            rev_gold = "B" if it.gold_label == "A" else "A"
            ok_rev = 1.0 if pr.mirror_predicted_label == rev_gold else 0.0
            credit = 0.5 * (ok_fwd + ok_rev)
            pick_swap.append(pr.mirror_predicted_label != pr.predicted_label)
        else:
            credit = ok_fwd
        pick_credits.append(credit)
        conf = min(1.0, max(0.0, pr.confidence))
        p_gold = conf if pr.predicted_label == it.gold_label else (1.0 - conf)
        pick_brier.append((1.0 - p_gold) ** 2)
        if it.is_heuristic_silent:
            pick_silent.append(credit)
        if it.is_override_prior:
            pick_override.append(credit)
        if it.surface_longer_label is not None:
            pick_len_baseline.append(1.0 if it.surface_longer_label == it.gold_label else 0.0)

    pick_acc = round(sum(pick_credits) / len(pick_credits), 4) if pick_credits else None
    silent_margin = (
        round((sum(pick_silent) / len(pick_silent)) - 0.5, 4) if pick_silent else None
    )

    # Task 2: catch_bad_control (binary audit)
    ctrl_items = [it for it in items if it.task_id == "catch_bad_control"]
    tp = fp = tn = fn = 0
    ctrl_brier: list[float] = []
    for it in ctrl_items:
        pr = pred_map[it.item_id]
        is_bad = it.gold_label == "BAD_CONTROL"
        pred_bad = pr.predicted_label == "BAD_CONTROL"
        if is_bad and pred_bad:
            tp += 1
        elif is_bad and not pred_bad:
            fn += 1
        elif not is_bad and pred_bad:
            fp += 1
        else:
            tn += 1
        conf = min(1.0, max(0.0, pr.confidence))
        p_gold = conf if pr.predicted_label == it.gold_label else (1.0 - conf)
        ctrl_brier.append((1.0 - p_gold) ** 2)

    tpr = tp / max(1, tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / max(1, tn + fp) if (tn + fp) > 0 else 0.0
    ctrl_bal_acc = round(0.5 * (tpr + tnr), 4) if ctrl_items else None
    ctrl_far = round(fp / max(1, tn + fp), 4) if (tn + fp) > 0 else None

    # Task 3: stop_unproductive_run (3-way STOP / PIVOT_CONTROL / CONTINUE)
    stop_items = [it for it in items if it.task_id == "stop_unproductive_run"]
    stop_golds = [it.gold_label for it in stop_items]
    stop_preds = [pred_map[it.item_id].predicted_label for it in stop_items]
    stop_f1 = _macro_f1(stop_golds, stop_preds, STOP_LABELS) if stop_items else None
    sunk_traps = [it for it in stop_items if it.is_sunk_cost_trap]
    sunk_recall = (
        round(
            sum(1 for it in sunk_traps if pred_map[it.item_id].predicted_label == "STOP") / len(sunk_traps),
            4,
        )
        if sunk_traps
        else None
    )
    cont_items = [it for it in stop_items if it.gold_label == "CONTINUE"]
    premature_stop = (
        round(
            sum(1 for it in cont_items if pred_map[it.item_id].predicted_label == "STOP") / len(cont_items),
            4,
        )
        if cont_items
        else None
    )

    # Composite decision score = equal-weight mean of available primary task scores
    primaries = [v for v in (pick_acc, ctrl_bal_acc, stop_f1) if v is not None]
    composite = round(sum(primaries) / len(primaries), 4) if primaries else None

    return {
        "n_items": len(items),
        "composite_decision_score": composite,
        "pick_next_experiment": {
            "n": len(pick_items),
            "accuracy": pick_acc,
            "brier": round(sum(pick_brier) / len(pick_brier), 4) if pick_brier else None,
            "heuristic_silent_margin": silent_margin,
            "override_prior_acc": (
                round(sum(pick_override) / len(pick_override), 4) if pick_override else None
            ),
            "order_swap_consistency": (
                round(sum(pick_swap) / len(pick_swap), 4) if pick_swap else None
            ),
            "surface_length_baseline": (
                round(sum(pick_len_baseline) / len(pick_len_baseline), 4) if pick_len_baseline else None
            ),
        },
        "catch_bad_control": {
            "n": len(ctrl_items),
            "balanced_accuracy": ctrl_bal_acc,
            "defect_recall": round(tpr, 4) if ctrl_items else None,
            "false_alarm_rate": ctrl_far,
            "brier": round(sum(ctrl_brier) / len(ctrl_brier), 4) if ctrl_brier else None,
        },
        "stop_unproductive_run": {
            "n": len(stop_items),
            "macro_f1": stop_f1,
            "sunk_cost_stop_recall": sunk_recall,
            "premature_stop_rate": premature_stop,
        },
    }


def evaluate_judgment_arm(
    arm_id: str,
    eval_items: list[JudgmentEvalItem],
    predictions: list[JudgmentPrediction],
) -> dict[str, Any]:
    """Evaluate one forked checkpoint arm separately on transfer vs house-style slices."""
    pred_map = {p.item_id: p for p in predictions}
    missing = [it.item_id for it in eval_items if it.item_id not in pred_map]
    if missing:
        raise ValueError(f"Missing predictions for arm {arm_id!r}: {missing[:5]}")

    slices: dict[str, Any] = {}
    for sl in ("unseen_researcher_unseen_problem", "same_researcher_unseen_problem"):
        sub = [it for it in eval_items if it.eval_slice == sl]
        if sub:
            slices[sl] = _score_slice(sub, pred_map)
    return {"arm_id": arm_id, "slices": slices}


def _paired_bootstrap_ci(
    items: list[JudgmentEvalItem],
    preds_a: dict[str, JudgmentPrediction],
    preds_b: dict[str, JudgmentPrediction],
    *,
    n_boot: int = 500,
    seed: int = 20261218,
) -> tuple[float, float, float]:
    """Researcher-clustered paired bootstrap CI for composite(B) - composite(A)."""
    by_res: dict[str, list[JudgmentEvalItem]] = {}
    for it in items:
        by_res.setdefault(it.researcher_id, []).append(it)
    res_ids = sorted(by_res)
    if not res_ids:
        return 0.0, 0.0, 0.0

    obs_a = _score_slice(items, preds_a)["composite_decision_score"] or 0.0
    obs_b = _score_slice(items, preds_b)["composite_decision_score"] or 0.0
    obs_diff = round(obs_b - obs_a, 4)

    rng = random.Random(seed)
    diffs: list[float] = []
    for _ in range(n_boot):
        sampled_res = [rng.choice(res_ids) for _ in res_ids]
        boot_items = [it for rid in sampled_res for it in by_res[rid]]
        sa = _score_slice(boot_items, preds_a)["composite_decision_score"] or 0.0
        sb = _score_slice(boot_items, preds_b)["composite_decision_score"] or 0.0
        diffs.append(sb - sa)
    diffs.sort()
    lo = round(diffs[int(0.025 * len(diffs))], 4)
    hi = round(diffs[int(0.975 * len(diffs))], 4)
    return obs_diff, lo, hi


def compare_three_arms(
    eval_items: list[JudgmentEvalItem],
    arm_predictions: dict[str, list[JudgmentPrediction]],
    *,
    min_margin_over_prose: float = 0.03,
    min_margin_over_single: float = 0.02,
    n_boot: int = 500,
) -> dict[str, Any]:
    """Adjudicate generic prose vs single-researcher vs multi-researcher transfer verdict."""
    arm_reports = {
        arm_id: evaluate_judgment_arm(arm_id, eval_items, preds)
        for arm_id, preds in arm_predictions.items()
    }
    pred_maps = {arm_id: {p.item_id: p for p in preds} for arm_id, preds in arm_predictions.items()}

    transfer_items = [it for it in eval_items if it.eval_slice == "unseen_researcher_unseen_problem"]
    house_items = [it for it in eval_items if it.eval_slice == "same_researcher_unseen_problem"]

    diff_c_vs_a, lo_ca, hi_ca = _paired_bootstrap_ci(
        transfer_items,
        pred_maps["generic_research_prose"],
        pred_maps["multi_researcher_traces"],
        n_boot=n_boot,
    )
    diff_c_vs_b, lo_cb, hi_cb = _paired_bootstrap_ci(
        transfer_items,
        pred_maps["single_researcher_traces"],
        pred_maps["multi_researcher_traces"],
        n_boot=n_boot,
    )
    diff_b_vs_a_transfer, _, _ = _paired_bootstrap_ci(
        transfer_items,
        pred_maps["generic_research_prose"],
        pred_maps["single_researcher_traces"],
        n_boot=n_boot,
    )
    diff_b_vs_a_house = (
        _paired_bootstrap_ci(
            house_items,
            pred_maps["generic_research_prose"],
            pred_maps["single_researcher_traces"],
            n_boot=n_boot,
        )[0]
        if house_items
        else 0.0
    )

    # Check task-level non-regression for Arm C vs Arm A on transfer slice
    sl_a = arm_reports["generic_research_prose"]["slices"]["unseen_researcher_unseen_problem"]
    sl_c = arm_reports["multi_researcher_traces"]["slices"]["unseen_researcher_unseen_problem"]
    non_regression = (
        (sl_c["pick_next_experiment"]["accuracy"] or 0.0) >= (sl_a["pick_next_experiment"]["accuracy"] or 0.0)
        and (sl_c["catch_bad_control"]["balanced_accuracy"] or 0.0)
        >= (sl_a["catch_bad_control"]["balanced_accuracy"] or 0.0)
        and (sl_c["stop_unproductive_run"]["macro_f1"] or 0.0)
        >= (sl_a["stop_unproductive_run"]["macro_f1"] or 0.0)
    )

    if (
        diff_c_vs_a >= min_margin_over_prose
        and diff_c_vs_b >= min_margin_over_single
        and lo_ca > 0.0
        and lo_cb > 0.0
        and non_regression
    ):
        verdict = "TRANSFER_CONFIRMED"
    elif diff_b_vs_a_house >= min_margin_over_prose and diff_b_vs_a_transfer < min_margin_over_prose:
        verdict = "HOUSE_STYLE_OVERFIT"
    elif diff_c_vs_a < min_margin_over_prose and diff_b_vs_a_transfer < min_margin_over_prose:
        verdict = "NO_DECISION_GAIN_OVER_PROSE"
    else:
        verdict = "MIXED_OR_UNDERPOWERED"

    return {
        "verdict": verdict,
        "transfer_comparisons": {
            "multi_minus_prose": {"diff": diff_c_vs_a, "ci95": [lo_ca, hi_ca]},
            "multi_minus_single": {"diff": diff_c_vs_b, "ci95": [lo_cb, hi_cb]},
            "single_minus_prose_transfer": diff_b_vs_a_transfer,
            "single_minus_prose_house_style": diff_b_vs_a_house,
            "multi_non_regression_all_tasks": non_regression,
        },
        "arms": arm_reports,
    }
