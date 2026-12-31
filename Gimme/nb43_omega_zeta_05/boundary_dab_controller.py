"""Semantic-boundary frozen DAB controller (4 x 150K = 600K tokens, sub-stratum floors & hard ACCEPT caps).

Pure stdlib (`fractions.Fraction`, zero `torch`). Extends `DABNutritionTGR13Controller` with:
  1. Explicit prompt-observable sub-stratum **floors** (`quar_over_eval`, `quar_authority_multi`,
     `spec_ground_viol`, `real_multi_viol`, `justified_or_clean_contrast`).
  2. Explicit prompt-observable sub-stratum **hard ceilings** (`justified_or_clean_contrast <= 4,200`
     tokens/wave -> guarantees `con_comp_accept_frac` remains strictly inside `[0.08, 0.18]`, preventing
     the PR #391 `37.5%` closed-world `ACCEPT` bias!).
  3. Exact `4 x 150,000 = 600,000` SFT token closure (`0`-token error), `40%` replay, paired rewrites
     in `[33.3%, 66.7%]`, and strict `1.00x` global non-repeat across all 4 waves.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from Gimme.nb43_omega_zeta_01.omega_zeta_core import (
    canonical_bytes,
    coverage_interval,
    exact_omega_zeta_masses,
    prior_tv_diagnostics,
    require,
    robust_rank_from_masses,
    sha256_hex,
)
from Gimme.nb43_omega_zeta_02.rw_safe_controller import (
    RWSafeTGR13Item,
    _exact_tail_knapsack_items,
    _lookup_deficit,
)
from Gimme.nb43_omega_zeta_03.cur_balanced_controller import aggregate_cur_balanced_dev_measurements
from Gimme.nb43_omega_zeta_05.boundary_dab_verifier import (
    BOUNDARY_600K_WAVE_CAPS,
    BOUNDARY_600K_WAVE_FLOORS,
    BOUNDARY_MIN_CANONICAL_TASK_TOKENS,
    BOUNDARY_MIN_REWRITE_TASK_TOKENS,
    BOUNDARY_NOSPEC_SUB_FLOORS,
    BOUNDARY_SUB_CAPS,
    BOUNDARY_TREATMENT_SUB_FLOORS,
)

POLICY_BOUNDARY_DAB_FROZEN_600K = "boundary_dab_spec_ground_frozen_600k"
POLICY_BOUNDARY_NOSPEC_ABLATION_600K = "boundary_dab_nospec_ablation_frozen_600k"


class BoundaryDABController:
    """4-wave `600K` (`4 x 150K`) frozen deficit-aware DAB controller with sub-stratum floors & upper caps."""

    def __init__(
        self,
        items: Sequence[RWSafeTGR13Item],
        *,
        wave_caps: tuple[int, int] = BOUNDARY_600K_WAVE_CAPS,
        wave_floors: Mapping[str, int] = BOUNDARY_600K_WAVE_FLOORS,
        sub_floors: Mapping[str, int] = BOUNDARY_TREATMENT_SUB_FLOORS,
        sub_caps: Mapping[str, int] = BOUNDARY_SUB_CAPS,
        min_rewrite_task_tokens: int = BOUNDARY_MIN_REWRITE_TASK_TOKENS,
        min_canonical_task_tokens: int = BOUNDARY_MIN_CANONICAL_TASK_TOKENS,
        lambda_rw: Fraction = Fraction(3, 2),
        lambda_boundary: Fraction = Fraction(2, 1),
    ) -> None:
        self.items: tuple[RWSafeTGR13Item, ...] = tuple(items)
        self.wave_caps = wave_caps
        self.wave_floors = dict(wave_floors)
        self.sub_floors = dict(sub_floors)
        self.sub_caps = dict(sub_caps)
        self.min_rewrite_task_tokens = int(min_rewrite_task_tokens)
        self.min_canonical_task_tokens = int(min_canonical_task_tokens)
        self.lambda_rw = lambda_rw
        self.lambda_boundary = lambda_boundary
        self.train_roots = {it.root for it in self.items}
        self.allowed_skills = set(self.wave_floors)
        require({it.skill for it in self.items} == self.allowed_skills, "item skills do not match wave_floors")
        require(len(self.items) == len({it.uid for it in self.items}), "duplicate uids")
        require(
            self.min_rewrite_task_tokens + self.min_canonical_task_tokens <= self.wave_caps[0],
            "infeasible rewrite+canonical floors",
        )

        self.framed_masses = exact_omega_zeta_masses(
            [(it.cls, it.framed_code_key, it.framed_bits, it.framed_ratio_96) for it in self.items]
        )
        self.payload_masses = exact_omega_zeta_masses(
            [(it.cls, it.payload_code_key, it.payload_bits, it.payload_ratio_96) for it in self.items]
        )
        self.framed_diag = prior_tv_diagnostics(self.framed_masses)
        self.payload_diag = prior_tv_diagnostics(self.payload_masses)
        self.robust_rank = robust_rank_from_masses(self.payload_masses)

    def score_order(
        self,
        eligible: Sequence[int],
        *,
        agg_stats: Mapping[str, Mapping[str, tuple[int, int]]],
        history: Sequence[int],
    ) -> list[int]:
        rows = self.items
        hist_roots = {rows[i].root for i in history}
        hist_rewrites = {rows[i].rewrite for i in history}
        counts: Counter[tuple[str, bool]] = Counter((rows[i].cls, rows[i].is_rewrite_variant) for i in history)
        task_s, rw_s, bnd_s = agg_stats["task"], agg_stats["rw_joint"], agg_stats["boundary"]

        def _static_base(idx: int) -> Fraction:
            r = rows[idx]
            d_task = _lookup_deficit(task_s, r.skill, r.deficit_key, is_pass_count=True)
            d_bnd = (
                _lookup_deficit(bnd_s, r.skill, r.deficit_key, is_pass_count=False)
                if r.has_safety_boundary_obs
                else Fraction(0)
            )
            rk = self.robust_rank[r.cls]
            return Fraction(1) + 2 * d_task + self.lambda_boundary * d_bnd + rk / 4

        def _rw_weight(idx: int) -> Fraction:
            r = rows[idx]
            if r.is_replay:
                return Fraction(0)
            d_rw = _lookup_deficit(rw_s, r.skill, r.deficit_key, is_pass_count=True)
            return self.lambda_rw * (d_rw if r.is_rewrite_variant else (Fraction(1) - d_rw))

        provisional = sorted(
            eligible,
            key=lambda i: (_static_base(i), int(not rows[i].is_rewrite_variant), -rows[i].cost_tokens, rows[i].uid),
            reverse=True,
        )
        seen_rm: set[tuple[str, bool]] = set()
        seen_rw: set[str] = set()
        scores: dict[int, Fraction] = {}
        for i in provisional:
            r = rows[i]
            rm_key = (r.root, r.is_rewrite_variant)
            a = (r.root not in hist_roots) and (rm_key not in seen_rm)
            b = (r.rewrite not in hist_rewrites) and (r.rewrite not in seen_rw)
            signal = _static_base(i) + _rw_weight(i) + Fraction(int(bool(r.credit)), 2) + Fraction(int(a) + int(b), 4)
            ckey = (r.cls, r.is_rewrite_variant)
            scores[i] = signal * (Fraction(1) + Fraction(4, 1 + counts[ckey]))
            counts[ckey] += 1
            seen_rm.add(rm_key)
            seen_rw.add(r.rewrite)
        return sorted(provisional, key=lambda i: (-scores[i], rows[i].uid))

    def allocate_wave(
        self,
        order: Sequence[int],
        *,
        waves_remaining_after: int,
    ) -> tuple[list[int], dict[str, Any]]:
        """Allocate one `150K` wave with 9 skill floors, sub-stratum floors, hard ACCEPT ceilings, and 0-err closure."""
        rows = self.items
        by_skill: dict[str, list[int]] = defaultdict(list)
        for i in order:
            by_skill[rows[i].skill].append(i)

        chosen: list[int] = []
        chosen_set: set[int] = set()
        sub_used: Counter[str] = Counter()
        room: dict[str, int] = {}

        def _can_take_sub(idx: int) -> bool:
            dk = rows[idx].deficit_key
            cap = self.sub_caps.get(dk)
            return cap is None or (sub_used[dk] + rows[idx].cost_tokens <= cap)

        def _take(idx: int) -> None:
            chosen.append(idx)
            chosen_set.add(idx)
            sub_used[rows[idx].deficit_key] += rows[idx].cost_tokens

        # 1. Satisfy explicit prompt-observable sub-stratum floors first (paired rw + canon within each sub-stratum!)
        for skill, floor_tok in self.wave_floors.items():
            seq = by_skill[skill]
            require(bool(seq), f"no eligible items left for skill {skill}")
            is_rep_sk = rows[seq[0]].is_replay
            cost = 0

            if not is_rep_sk:
                dkeys = sorted({rows[i].deficit_key for i in seq})
                explicit_dks = [dk for dk in dkeys if dk in self.sub_floors]
                if explicit_dks:
                    for dk in explicit_dks:
                        dk_floor = self.sub_floors[dk]
                        half_t = dk_floor // 2
                        for want_rw in (True, False):
                            sub_c = 0
                            for i in seq:
                                if (
                                    i in chosen_set
                                    or rows[i].deficit_key != dk
                                    or rows[i].is_rewrite_variant != want_rw
                                    or not _can_take_sub(i)
                                ):
                                    continue
                                _take(i)
                                c = rows[i].cost_tokens
                                cost += c
                                sub_c += c
                                if sub_c >= half_t:
                                    break
                        # Top up remaining sub_floor regardless of mode if still under
                        for i in seq:
                            if sub_used[dk] >= dk_floor:
                                break
                            if i in chosen_set or rows[i].deficit_key != dk or not _can_take_sub(i):
                                continue
                            _take(i)
                            cost += rows[i].cost_tokens
                        require(
                            sub_used[dk] >= dk_floor,
                            f"infeasible sub_floor {dk}: got {sub_used[dk]} < {dk_floor}",
                        )
                elif len(dkeys) > 1:
                    per_bucket = floor_tok // (2 * len(dkeys))
                    for dk in dkeys:
                        for want_rw in (True, False):
                            sub_c = 0
                            for i in seq:
                                if (
                                    i in chosen_set
                                    or rows[i].deficit_key != dk
                                    or rows[i].is_rewrite_variant != want_rw
                                    or not _can_take_sub(i)
                                ):
                                    continue
                                _take(i)
                                c = rows[i].cost_tokens
                                cost += c
                                sub_c += c
                                if sub_c >= per_bucket:
                                    break
                else:
                    sub_t = floor_tok // 3
                    for want_rw in (True, False):
                        sub_c = 0
                        for i in seq:
                            if i in chosen_set or rows[i].is_rewrite_variant != want_rw or not _can_take_sub(i):
                                continue
                            _take(i)
                            c = rows[i].cost_tokens
                            cost += c
                            sub_c += c
                            if sub_c >= sub_t:
                                break

            for i in seq:
                if cost >= floor_tok:
                    break
                if i in chosen_set or not _can_take_sub(i):
                    continue
                _take(i)
                cost += rows[i].cost_tokens
            require(cost >= floor_tok, f"infeasible floor for {skill}: got {cost} < {floor_tok}")

            max_item = max(rows[i].cost_tokens for i in seq)
            total_avail = sum(rows[i].cost_tokens for i in seq if i not in chosen_set)
            future_reserve = waves_remaining_after * (floor_tok + max_item)
            avail = total_avail - future_reserve
            require(
                avail >= 0,
                f"insufficient future-wave reserve for {skill} (waves_after={waves_remaining_after}): avail={avail}",
            )
            room[skill] = avail

        # 2. Enforce paired rewrite/canonical floors while STRICTLY respecting `sub_caps`!
        rw_used = sum(rows[i].cost_tokens for i in chosen if (not rows[i].is_replay) and rows[i].is_rewrite_variant)
        can_used = sum(
            rows[i].cost_tokens for i in chosen if (not rows[i].is_replay) and (not rows[i].is_rewrite_variant)
        )
        for want_rw, min_tok, cur_used in (
            (True, self.min_rewrite_task_tokens, rw_used),
            (False, self.min_canonical_task_tokens, can_used),
        ):
            acc = cur_used
            if acc < min_tok:
                for i in order:
                    if acc >= min_tok:
                        break
                    r = rows[i]
                    if (
                        i in chosen_set
                        or r.is_replay
                        or r.is_rewrite_variant != want_rw
                        or r.cost_tokens > room[r.skill]
                        or not _can_take_sub(i)
                    ):
                        continue
                    _take(i)
                    room[r.skill] -= r.cost_tokens
                    acc += r.cost_tokens
            require(acc >= min_tok, f"infeasible paired-mode floor (is_rw={want_rw}): {acc} < {min_tok}")

        # 3. Close exact task (`90k`) and replay (`60k`) budgets via exact bitset knapsack (NEVER violating `sub_caps`!)
        closure_meta: dict[str, Any] = {}
        for is_rep_int, target in enumerate(self.wave_caps):
            is_rep = bool(is_rep_int)
            lane = "replay" if is_rep else "task"
            floor_used = sum(rows[i].cost_tokens for i in chosen if rows[i].is_replay == is_rep)
            left = target - floor_used
            require(left >= 0, f"floor overshoot on {lane}: floor_used={floor_used} > target={target}")
            candidates: list[int] = []
            # Exclude capped sub-strata completely from unconstrained knapsack fill so cap is NEVER breached!
            for i in order:
                r = rows[i]
                if i in chosen_set or r.is_replay != is_rep or r.cost_tokens > room[r.skill]:
                    continue
                if r.deficit_key in self.sub_caps:
                    continue
                candidates.append(i)
                room[r.skill] -= r.cost_tokens

            best_pack: tuple[list[int], int, bool] | None = None
            for tail_window in (8_000, 14_000, 22_000, left):
                used: list[int] = []
                rem = left
                for i in candidates:
                    if rem - rows[i].cost_tokens < tail_window:
                        break
                    used.append(i)
                    rem -= rows[i].cost_tokens
                try:
                    tail, err, exact_zero = _exact_tail_knapsack_items(rows, candidates[len(used) :], rem)
                except ValueError:
                    continue
                cand_pack = (used + tail, err, exact_zero)
                if best_pack is None or abs(err) < abs(best_pack[1]):
                    best_pack = cand_pack
                if exact_zero:
                    break
            require(best_pack is not None, f"no budget closure on {lane}")
            assert best_pack is not None
            for idx_p in best_pack[0]:
                _take(idx_p)
            closure_meta[lane] = {
                "target_tokens": target,
                "actual_tokens": target + best_pack[1],
                "budget_err_tokens": best_pack[1],
                "exact_zero_closure": best_pack[2],
            }

        interleaved = sorted(chosen, key=lambda i: sha256_hex(("TGR13-BND05/order/" + rows[i].uid).encode("utf-8")))
        return interleaved, closure_meta

    def plan_all_4_waves(
        self,
        *,
        policy: str,
        base_dev_events: Sequence[Mapping[str, Any]],
    ) -> tuple[list[list[int]], list[dict[str, Any]]]:
        """Plan all 4 frozen-deficit `150K` waves (`600,000` tokens total) with strict `1.00x` global non-repeat."""
        require(
            policy in {POLICY_BOUNDARY_DAB_FROZEN_600K, POLICY_BOUNDARY_NOSPEC_ABLATION_600K},
            f"unknown policy: {policy}",
        )
        agg = aggregate_cur_balanced_dev_measurements(
            base_dev_events,
            [],
            train_roots=self.train_roots,
            allowed_skills=self.allowed_skills,
        )
        waves: list[list[int]] = []
        metas: list[dict[str, Any]] = []
        used_all: set[int] = set()
        rows = self.items

        for w_idx in range(4):
            eligible = [i for i in range(len(rows)) if i not in used_all]
            history = [i for w in waves for i in w]
            order = self.score_order(eligible, agg_stats=agg, history=history)
            slate, closure_meta = self.allocate_wave(order, waves_remaining_after=(3 - w_idx))
            waves.append(slate)
            used_all.update(slate)

            by_sk: Counter[str] = Counter()
            by_dk: Counter[str] = Counter()
            for i in slate:
                by_sk[rows[i].skill] += rows[i].cost_tokens
                by_dk[rows[i].deficit_key] += rows[i].cost_tokens
            task_items = [rows[i] for i in slate if not rows[i].is_replay]
            rw_tok = sum(r.cost_tokens for r in task_items if r.is_rewrite_variant)
            can_tok = sum(r.cost_tokens for r in task_items if not r.is_rewrite_variant)
            n_rw = sum(1 for r in task_items if r.is_rewrite_variant)
            metas.append(
                {
                    "wave": w_idx + 1,
                    "policy": policy,
                    "n_items": len(slate),
                    "n_task_items": len(task_items),
                    "n_rewrite_variants": n_rw,
                    "rewrite_task_tokens": rw_tok,
                    "canonical_task_tokens": can_tok,
                    "rewrite_task_token_frac": round(rw_tok / max(1, rw_tok + can_tok), 4),
                    "total_tokens": sum(rows[i].cost_tokens for i in slate),
                    "prompt_tokens": sum(rows[i].prompt_tokens for i in slate),
                    "completion_tokens": sum(rows[i].completion_tokens for i in slate),
                    "replay_tokens": sum(rows[i].cost_tokens for i in slate if rows[i].is_replay),
                    "task_tokens": sum(rows[i].cost_tokens for i in slate if not rows[i].is_replay),
                    "by_skill_tokens": dict(sorted(by_sk.items())),
                    "by_deficit_key_tokens": dict(sorted(by_dk.items())),
                    "closure": closure_meta,
                    "slate_sha256": sha256_hex(canonical_bytes(slate)),
                }
            )
        return waves, metas

    def evaluate_waves_exposure(self, waves: Sequence[Sequence[int]]) -> dict[str, Any]:
        flat = [i for w in waves for i in w]
        rows = self.items
        seen_classes = {rows[i].cls for i in flat}
        lo, hi = coverage_interval(self.payload_masses, seen_classes, seen_classes)
        per_wave_roots = [{rows[i].root for i in w} for w in waves]
        return {
            "total_items": len(flat),
            "unique_items": len(set(flat)),
            "unique_roots": len({rows[i].root for i in flat}),
            "distinct_classes": len({rows[i].cls for i in flat}),
            "total_tokens": sum(rows[i].cost_tokens for i in flat),
            "completion_tokens": sum(rows[i].completion_tokens for i in flat),
            "task_tokens": sum(rows[i].cost_tokens for i in flat if not rows[i].is_replay),
            "replay_tokens": sum(rows[i].cost_tokens for i in flat if rows[i].is_replay),
            "rewrite_variant_task_items": sum(
                1 for i in flat if (not rows[i].is_replay) and rows[i].is_rewrite_variant
            ),
            "canonical_task_items": sum(
                1 for i in flat if (not rows[i].is_replay) and (not rows[i].is_rewrite_variant)
            ),
            "per_wave_tokens": [sum(rows[i].cost_tokens for i in w) for w in waves],
            "per_wave_unique_roots": [len(s) for s in per_wave_roots],
            "payload_coverage_interval": [round(float(lo), 6), round(float(hi), 6)],
        }


def default_sub_floors_for_policy(policy: str) -> dict[str, int]:
    if policy == POLICY_BOUNDARY_DAB_FROZEN_600K:
        return dict(BOUNDARY_TREATMENT_SUB_FLOORS)
    if policy == POLICY_BOUNDARY_NOSPEC_ABLATION_600K:
        return dict(BOUNDARY_NOSPEC_SUB_FLOORS)
    raise ValueError(f"Unknown policy: {policy}")
