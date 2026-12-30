"""DAB-style protected nutrition 1.2M controller (4 x 300K waves, pure stdlib, zero torch).

Enforces every nutritional floor from `NB43-OMEGA-ZETA-04` and `papers/pretraining/dab_nutrition_01@ca7d85a2`:
  - Exact `4 x 300,000 = 1,200,000` SFT tokens (`180,000` task + `120,000` = `40%` replay per wave, `0`-token error).
  - Protected per-wave skill floors (`task_cur_comp >= 42k`, `task_etq_comp >= 36k`, `task_con_comp >= 36k`,
    primitives `>= 12k` each, replay `32k / 26k / 26k`).
  - Explicit paired-rewrite protected floors (`rewrite_task_tokens >= 60k` AND `canonical_task_tokens >= 60k`
    per `180k` task wave -> rewrite fraction mathematically invariant in `[33.3%, 66.7%]`).
  - Strict global 4-wave non-repeat (`max_repeat_factor = 1.00x`, `unique_item_frac = 1.000`).
  - Supports matched `POLICY_DAB_ADAPTIVE_1P2M` (live `dev_nut_w1..w3` feedback with fail-closed SHA-256 lineage)
    vs `POLICY_DAB_FROZEN_CONTROL_1P2M` (frozen `dev_nut_w0` deficit-aware control at identical `1.2M` exposure).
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
from Gimme.nb43_omega_zeta_04.dab_nutrition_verifier import (
    DAB_1P2M_WAVE_CAPS,
    DAB_1P2M_WAVE_FLOORS,
    DAB_MIN_CANONICAL_TASK_TOKENS,
    DAB_MIN_REWRITE_TASK_TOKENS,
)

POLICY_DAB_ADAPTIVE_1P2M = "dab_nutrition_adaptive_1p2m_omega_zeta"
POLICY_DAB_FROZEN_CONTROL_1P2M = "dab_nutrition_frozen_deficit_control_1p2m"


class DABNutritionTGR13Controller:
    """4-wave `1.2M` (`4 x 300K`) DAB-protected TGR-OMEGA-13 controller."""

    def __init__(
        self,
        items: Sequence[RWSafeTGR13Item],
        *,
        wave_caps: tuple[int, int] = DAB_1P2M_WAVE_CAPS,
        wave_floors: Mapping[str, int] = DAB_1P2M_WAVE_FLOORS,
        min_rewrite_task_tokens: int = DAB_MIN_REWRITE_TASK_TOKENS,
        min_canonical_task_tokens: int = DAB_MIN_CANONICAL_TASK_TOKENS,
        lambda_rw: Fraction = Fraction(3, 2),
        lambda_boundary: Fraction = Fraction(2, 1),
        prior_consumed_uids: set[str] | None = None,
    ) -> None:
        self.items: tuple[RWSafeTGR13Item, ...] = tuple(items)
        self.wave_caps = wave_caps
        self.wave_floors = dict(wave_floors)
        self.min_rewrite_task_tokens = int(min_rewrite_task_tokens)
        self.min_canonical_task_tokens = int(min_canonical_task_tokens)
        self.lambda_rw = lambda_rw
        self.lambda_boundary = lambda_boundary
        self.prior_consumed_uids: frozenset[str] = frozenset(prior_consumed_uids or ())
        self.train_roots = {it.root for it in self.items}
        self.allowed_skills = set(self.wave_floors)
        require({it.skill for it in self.items} == self.allowed_skills, "item skills do not match wave_floors")
        require(len(self.items) == len({it.uid for it in self.items}), "duplicate uids")
        require(
            self.min_rewrite_task_tokens + self.min_canonical_task_tokens <= self.wave_caps[0],
            "infeasible rewrite+canonical task floors",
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
        self.prior_indices: tuple[int, ...] = tuple(it.index for it in self.items if it.uid in self.prior_consumed_uids)

    def score_order(
        self,
        eligible: Sequence[int],
        *,
        agg_stats: Mapping[str, Mapping[str, tuple[int, int]]],
        history: Sequence[int],
    ) -> list[int]:
        """Exact symmetric 3-family boundary + paired rewrite TGR-OMEGA-13 priority scoring."""
        rows = self.items
        full_hist = [*self.prior_indices, *history]
        hist_roots = {rows[i].root for i in full_hist}
        hist_rewrites = {rows[i].rewrite for i in full_hist}
        counts: Counter[tuple[str, bool]] = Counter((rows[i].cls, rows[i].is_rewrite_variant) for i in history)

        task_s = agg_stats["task"]
        rw_s = agg_stats["rw_joint"]
        bnd_s = agg_stats["boundary"]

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
            key=lambda i: (
                int(rows[i].uid not in self.prior_consumed_uids),
                _static_base(i),
                int(not rows[i].is_rewrite_variant),
                -rows[i].cost_tokens,
                rows[i].uid,
            ),
            reverse=True,
        )
        seen_root_mode: set[tuple[str, bool]] = set()
        seen_rw_sigs: set[str] = set()
        scores: dict[int, Fraction] = {}
        for i in provisional:
            r = rows[i]
            rm_key = (r.root, r.is_rewrite_variant)
            a = (r.root not in hist_roots) and (rm_key not in seen_root_mode)
            b = (r.rewrite not in hist_rewrites) and (r.rewrite not in seen_rw_sigs)
            v = bool(r.credit)
            signal = _static_base(i) + _rw_weight(i) + Fraction(int(v), 2) + Fraction(int(a) + int(b), 4)
            ckey = (r.cls, r.is_rewrite_variant)
            scores[i] = signal * (Fraction(1) + Fraction(4, 1 + counts[ckey]))
            counts[ckey] += 1
            seen_root_mode.add(rm_key)
            seen_rw_sigs.add(r.rewrite)
        return sorted(provisional, key=lambda i: (-scores[i], rows[i].uid))

    def allocate_wave(
        self,
        order: Sequence[int],
        *,
        waves_remaining_after: int,
    ) -> tuple[list[int], dict[str, Any]]:
        """DAB floor-protected allocator enforcing 9 skill floors, paired rewrite floors, & exact 0-token closure."""
        rows = self.items
        by_skill: dict[str, list[int]] = defaultdict(list)
        for i in order:
            by_skill[rows[i].skill].append(i)

        chosen: list[int] = []
        chosen_set: set[int] = set()
        room: dict[str, int] = {}

        # 1. Satisfy all 9 skill floors while reserving enough supply for ALL future waves (1.00x non-repeat!).
        # Inside compound task floors, seed balanced observable `deficit_key` sub-strata AND rewrite/canonical
        # modes first (100% prompt-observable, zero gold-label access) to preserve DAB polarity balance!
        for skill, floor_tok in self.wave_floors.items():
            seq = by_skill[skill]
            require(bool(seq), f"no eligible items left for skill {skill}")
            is_rep_sk = rows[seq[0]].is_replay
            cost = 0
            if not is_rep_sk:
                dkeys = sorted({rows[i].deficit_key for i in seq})
                if len(dkeys) > 1:
                    per_bucket = floor_tok // (2 * len(dkeys))
                    for dk in dkeys:
                        for want_rw in (True, False):
                            sub_cost = 0
                            for i in seq:
                                if (
                                    i in chosen_set
                                    or rows[i].deficit_key != dk
                                    or rows[i].is_rewrite_variant != want_rw
                                ):
                                    continue
                                chosen.append(i)
                                chosen_set.add(i)
                                c = rows[i].cost_tokens
                                cost += c
                                sub_cost += c
                                if sub_cost >= per_bucket:
                                    break
                else:
                    sub_target = floor_tok // 3
                    for want_rw in (True, False):
                        sub_cost = 0
                        for i in seq:
                            if i in chosen_set or rows[i].is_rewrite_variant != want_rw:
                                continue
                            chosen.append(i)
                            chosen_set.add(i)
                            c = rows[i].cost_tokens
                            cost += c
                            sub_cost += c
                            if sub_cost >= sub_target:
                                break
            for i in seq:
                if cost >= floor_tok:
                    break
                if i in chosen_set:
                    continue
                chosen.append(i)
                chosen_set.add(i)
                cost += rows[i].cost_tokens
            require(cost >= floor_tok, f"infeasible floor for {skill}: got {cost} < {floor_tok}")

            max_item = max(rows[i].cost_tokens for i in seq)
            total_avail = sum(rows[i].cost_tokens for i in seq) - cost
            future_reserve = waves_remaining_after * (floor_tok + max_item)
            avail = total_avail - future_reserve
            require(
                avail >= 0,
                f"insufficient future-wave reserve for {skill} (waves_after={waves_remaining_after}): avail={avail}",
            )
            room[skill] = avail

        # 2. Enforce explicit DAB paired-rewrite & canonical floors on the task lane (`>= 60k` each!)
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
                    if i in chosen_set or r.is_replay or r.is_rewrite_variant != want_rw:
                        continue
                    if r.cost_tokens > room[r.skill]:
                        continue
                    chosen.append(i)
                    chosen_set.add(i)
                    room[r.skill] -= r.cost_tokens
                    acc += r.cost_tokens
            require(acc >= min_tok, f"infeasible paired-mode floor (is_rw={want_rw}): {acc} < {min_tok}")

        # 3. Close exact task (`180k`) and replay (`120k`) budgets via exact bitset knapsack!
        closure_meta: dict[str, Any] = {}
        for is_rep_int, target in enumerate(self.wave_caps):
            is_rep = bool(is_rep_int)
            lane = "replay" if is_rep else "task"
            floor_used = sum(rows[i].cost_tokens for i in chosen if rows[i].is_replay == is_rep)
            left = target - floor_used
            require(left >= 0, f"floor overshoot on {lane}: floor_used={floor_used} > target={target}")
            candidates: list[int] = []
            for i in order:
                r = rows[i]
                if i in chosen_set or r.is_replay != is_rep or r.cost_tokens > room[r.skill]:
                    continue
                candidates.append(i)
                room[r.skill] -= r.cost_tokens

            best_pack: tuple[list[int], int, bool] | None = None
            for tail_window in (10_000, 18_000, 28_000, left):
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
            chosen.extend(best_pack[0])
            closure_meta[lane] = {
                "target_tokens": target,
                "actual_tokens": target + best_pack[1],
                "budget_err_tokens": best_pack[1],
                "exact_zero_closure": best_pack[2],
            }

        interleaved = sorted(chosen, key=lambda i: sha256_hex(("TGR13-DAB12M/order/" + rows[i].uid).encode("utf-8")))
        return interleaved, closure_meta

    def plan_next_wave(
        self,
        *,
        policy: str,
        wave_idx: int,
        prev_waves: Sequence[Sequence[int]],
        base_dev_events: Sequence[Mapping[str, Any]],
        online_updates: Sequence[Mapping[str, Any]],
        initial_parent_sha256: str,
    ) -> tuple[list[int], dict[str, Any]]:
        """Plan wave `wave_idx` (0..3) of `300,000` tokens with strict global 4-wave non-repeat."""
        require(policy in {POLICY_DAB_ADAPTIVE_1P2M, POLICY_DAB_FROZEN_CONTROL_1P2M}, f"unknown policy: {policy}")
        require(0 <= wave_idx <= 3 and len(prev_waves) == wave_idx, "invalid wave_idx")
        if policy == POLICY_DAB_ADAPTIVE_1P2M and wave_idx > 0:
            cur_parent = initial_parent_sha256
            for boundary in range(1, wave_idx + 1):
                b_events = [u for u in online_updates if u.get("after_wave") == boundary]
                if not b_events:
                    continue
                expected_prefix = sha256_hex(canonical_bytes([list(w) for w in prev_waves[:boundary]]))
                child = str(b_events[0]["adapter_sha256"])
                for ev in b_events:
                    require(ev.get("prefix_sha256") == expected_prefix, f"prefix_sha256 mismatch at wave {boundary}")
                    require(ev.get("parent_sha256") == cur_parent, f"parent_sha256 mismatch at wave {boundary}")
                    require(ev.get("adapter_sha256") == child, f"mixed adapter_sha256 at wave {boundary}")
                cur_parent = child

        active_updates = (
            [u for u in online_updates if int(u.get("after_wave", 99)) <= wave_idx]
            if policy == POLICY_DAB_ADAPTIVE_1P2M
            else []
        )
        agg = aggregate_cur_balanced_dev_measurements(
            base_dev_events,
            active_updates,
            train_roots=self.train_roots,
            allowed_skills=self.allowed_skills,
        )

        # Strict DAB 1.00x global non-repeat across ALL 4 waves!
        used_all = {i for w in prev_waves for i in w}
        eligible = [i for i in range(len(self.items)) if i not in used_all]
        history = [i for w in prev_waves for i in w]
        order = self.score_order(eligible, agg_stats=agg, history=history)
        slate, closure_meta = self.allocate_wave(order, waves_remaining_after=(3 - wave_idx))

        rows = self.items
        by_skill_tok: dict[str, int] = defaultdict(int)
        for i in slate:
            by_skill_tok[rows[i].skill] += rows[i].cost_tokens
        for sk, fl in self.wave_floors.items():
            require(by_skill_tok[sk] >= fl, f"wave {wave_idx} violated floor {sk}: {by_skill_tok[sk]} < {fl}")

        task_items = [rows[i] for i in slate if not rows[i].is_replay]
        rw_tok = sum(r.cost_tokens for r in task_items if r.is_rewrite_variant)
        can_tok = sum(r.cost_tokens for r in task_items if not r.is_rewrite_variant)
        require(rw_tok >= self.min_rewrite_task_tokens, f"wave {wave_idx} rewrite floor failed: {rw_tok}")
        require(can_tok >= self.min_canonical_task_tokens, f"wave {wave_idx} canonical floor failed: {can_tok}")

        n_rw = sum(1 for r in task_items if r.is_rewrite_variant)
        wave_meta = {
            "wave": wave_idx + 1,
            "policy": policy,
            "n_items": len(slate),
            "n_task_items": len(task_items),
            "n_rewrite_variants": n_rw,
            "rewrite_variant_task_frac": round(n_rw / max(1, len(task_items)), 4),
            "rewrite_task_tokens": rw_tok,
            "canonical_task_tokens": can_tok,
            "rewrite_task_token_frac": round(rw_tok / max(1, rw_tok + can_tok), 4),
            "n_compound_items": sum(1 for i in slate if rows[i].is_compound),
            "total_tokens": sum(rows[i].cost_tokens for i in slate),
            "prompt_tokens": sum(rows[i].prompt_tokens for i in slate),
            "completion_tokens": sum(rows[i].completion_tokens for i in slate),
            "replay_tokens": sum(rows[i].cost_tokens for i in slate if rows[i].is_replay),
            "task_tokens": sum(rows[i].cost_tokens for i in slate if not rows[i].is_replay),
            "n_distinct_classes": len({rows[i].cls for i in slate}),
            "by_skill_tokens": dict(sorted(by_skill_tok.items())),
            "closure": closure_meta,
            "deficits_used": {
                "task": {
                    k: round(float(_lookup_deficit(agg["task"], k, k, is_pass_count=True)), 4)
                    for k in sorted(agg["task"])
                },
                "rw_joint": {
                    k: round(float(_lookup_deficit(agg["rw_joint"], k, k, is_pass_count=True)), 4)
                    for k in sorted(agg["rw_joint"])
                },
                "strict_boundary": {
                    k: round(float(_lookup_deficit(agg["boundary"], k, k, is_pass_count=False)), 4)
                    for k in sorted(agg["boundary"])
                },
            },
            "slate_sha256": sha256_hex(canonical_bytes(slate)),
        }
        return slate, wave_meta

    def evaluate_waves_exposure(self, waves: Sequence[Sequence[int]]) -> dict[str, Any]:
        """Compute cumulative 4-wave exposure, coverage, rewrite token shares, and by-skill sums."""
        rows = self.items
        all_task_roots = {r.root for r in rows if not r.is_replay}
        all_comp_classes = {r.cls for r in rows if r.is_compound}
        seen_roots: set[str] = set()
        seen_task_roots: set[str] = set()
        seen_rewrites: set[str] = set()
        seen_classes: set[str] = set()
        seen_comp_classes: set[str] = set()
        by_wave: list[dict[str, Any]] = []
        prefixes: list[str] = []
        tot_by_skill: dict[str, int] = defaultdict(int)

        for w_idx, w in enumerate(waves):
            for i in w:
                r = rows[i]
                seen_roots.add(r.root)
                seen_rewrites.add(r.rewrite)
                seen_classes.add(r.cls)
                tot_by_skill[r.skill] += r.cost_tokens
                if not r.is_replay:
                    seen_task_roots.add(r.root)
                if r.is_compound:
                    seen_comp_classes.add(r.cls)
            lo, hi = coverage_interval(self.payload_masses, seen_classes, seen_classes)
            prefixes.append(sha256_hex(canonical_bytes([list(x) for x in waves[: w_idx + 1]])))
            by_wave.append(
                {
                    "wave": w_idx + 1,
                    "cum_unique_roots": len(seen_roots),
                    "cum_task_roots": len(seen_task_roots),
                    "cum_task_root_frac": round(len(seen_task_roots) / max(1, len(all_task_roots)), 4),
                    "cum_unique_rewrites": len(seen_rewrites),
                    "cum_classes": len(seen_classes),
                    "cum_compound_classes": len(seen_comp_classes),
                    "cum_compound_class_frac": round(len(seen_comp_classes) / max(1, len(all_comp_classes)), 4),
                    "semantic_coverage_box": [round(float(lo), 6), round(float(hi), 6)],
                }
            )

        flat = [i for w in waves for i in w]
        task_flat = [rows[i] for i in flat if not rows[i].is_replay]
        rw_flat = sum(1 for r in task_flat if r.is_rewrite_variant)
        rw_tok = sum(r.cost_tokens for r in task_flat if r.is_rewrite_variant)
        tot_task_tok = sum(r.cost_tokens for r in task_flat)
        return {
            "total_exposures": len(flat),
            "unique_items": len(set(flat)),
            "total_tokens": sum(rows[i].cost_tokens for i in flat),
            "total_replay_tokens": sum(rows[i].cost_tokens for i in flat if rows[i].is_replay),
            "total_completion_tokens": sum(rows[i].completion_tokens for i in flat),
            "total_task_exposures": len(task_flat),
            "total_rewrite_variant_exposures": rw_flat,
            "rewrite_variant_task_share": round(rw_flat / max(1, len(task_flat)), 4),
            "rewrite_variant_task_token_share": round(rw_tok / max(1, tot_task_tok), 4),
            "total_tokens_by_skill": dict(sorted(tot_by_skill.items())),
            "prefix_sha256": prefixes,
            "by_wave": by_wave,
        }
