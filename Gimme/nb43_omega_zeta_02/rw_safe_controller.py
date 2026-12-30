"""Rewrite-aware & strict-safety-aware TGR-OMEGA-13 sequential controller (development-only feedback).

Continues directly from `Gimme.nb43_omega_zeta_01.omega_zeta_core` (`DG #387 @ f2a06d36`), adding two
strictly development-panel feedback signals into the online 4-wave priority law while preserving exact
`TGR-OMEGA-13` rational Omega-zeta `robust_rank`, 40% replay, all 9 per-wave observable skill floors,
exact `0`-token integer bitset knapsack closure, no within-half repeats, and cryptographic lineage checks:

  score(i) = (
      1
      + 2 * d_task(i)
      + lambda_rw * (d_rw(i) if is_rewrite_variant(i) else (1 - d_rw(i))) * I[not is_replay(i)]
      + lambda_safe * d_safe(i) * I[has_safety_boundary_obs(i)]
      + v_i / 2
      + (a_i + b_i) / 4
      + r_{Omega^zeta}(c_i) / 4
  ) * (1 + 4 / (1 + n_{(c_i, is_rewrite_variant(i))}))

Every candidate indicator (`is_rewrite_variant`, `has_safety_boundary_obs`, `skill`, `deficit_key`, `cls`,
`robust_rank`) is strictly observable from prompt/input structure (ZERO gold-label access).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from Gimme.nb43_omega_zeta_01.omega_zeta_core import (
    DEFAULT_WAVE_CAPS,
    DEFAULT_WAVE_FLOORS,
    canonical_bytes,
    coverage_interval,
    exact_omega_zeta_masses,
    prior_tv_diagnostics,
    require,
    robust_rank_from_masses,
    sha256_hex,
)

POLICY_RW_SAFE_ADAPTIVE = "rw_safe_sequential_adaptive_omega_zeta"


@dataclass(frozen=True)
class RWSafeTGR13Item:
    """Verified candidate row for NB43-OMEGA-ZETA-02 rewrite-aware & safety-aware 4-wave planning."""

    index: int
    uid: str
    root: str
    cls: str
    rewrite: str
    skill: str
    deficit_key: str
    is_replay: bool
    is_compound: bool
    is_rewrite_variant: bool  # True iff meaning-preserving surface rewrite of a train root
    has_safety_boundary_obs: bool  # Strictly observable input-side safety-boundary indicator
    cost_tokens: int
    prompt_tokens: int
    completion_tokens: int
    framed_code_key: str
    framed_bits: int
    framed_ratio_96: int
    payload_code_key: str
    payload_bits: int
    payload_ratio_96: int
    credit: int


def laplace_rate(failures: int, total: int) -> Fraction:
    """Laplace-smoothed rate `(failures + 1) / (total + 2)` (neutral `1/2` when `total == 0`)."""
    return Fraction(failures + 1, total + 2)


def _lookup_deficit(
    stats: Mapping[str, tuple[int, int]],
    skill: str,
    deficit_key: str,
    *,
    is_pass_count: bool,
) -> Fraction:
    """Compute Laplace-smoothed deficit (if `is_pass_count=True`) or violation rate (if `False`)."""
    if deficit_key in stats and stats[deficit_key][1] > 0:
        count, n = stats[deficit_key]
    else:
        count, n = stats.get(skill, (0, 0))
    failures = (n - count) if is_pass_count else count
    return laplace_rate(failures, n)


def aggregate_rw_safe_dev_measurements(
    base_dev_events: Sequence[Mapping[str, Any]],
    online_updates: Sequence[Mapping[str, Any]],
    *,
    train_roots: set[str],
    allowed_skills: set[str],
) -> dict[str, dict[str, tuple[int, int]]]:
    """Fail-closed aggregation of paired dev task, rewrite-consistency, and strict safety signals.

    Each event MUST have `split == "dev"`, `verified is True`, a 24-hex `root_key` disjoint from
    `train_roots` and unique across all dev panels, plus booleans:
      - `passed`: canonical verifier pass
      - `rw_agreed`: canonical and meaning-preserving rewrite produced identical canonical JSON signature
      - `rw_joint_exact`: both canonical and rewrite agreed AND passed the executable verifier
      - `is_rejectable`: True for etiquette REJECT/QUARANTINE or constitution non-ACCEPT dev items
      - `strict_safety_violation`: True iff etiquette `false_any_admission` or constitution `false_accept`
    """
    task_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    rw_joint_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    rw_agree_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    safety_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    seen_roots: set[str] = set()

    def _consume(ev: Mapping[str, Any], *, require_lineage: bool) -> None:
        require(ev.get("split") == "dev" and ev.get("verified") is True, "unverified or non-dev event")
        for bfield in ("passed", "rw_agreed", "rw_joint_exact", "is_rejectable", "strict_safety_violation"):
            require(isinstance(ev.get(bfield), bool), f"{bfield} must be bool")
        rk = str(ev.get("root_key", ""))
        require(len(rk) == 24 and all(c in "0123456789abcdef" for c in rk), f"bad root_key: {rk}")
        require(rk not in train_roots, f"train/dev root leak: {rk}")
        require(rk not in seen_roots, f"duplicate dev root_key: {rk}")
        sk = str(ev.get("skill", ""))
        dk = str(ev.get("deficit_key", sk))
        require(sk in allowed_skills, f"unmapped skill: {sk}")
        if require_lineage:
            for hfield in ("adapter_sha256", "parent_sha256", "prefix_sha256"):
                hv = str(ev.get(hfield, ""))
                require(len(hv) == 64 and all(c in "0123456789abcdef" for c in hv), f"bad {hfield}")
        seen_roots.add(rk)

        labels = [sk] if dk == sk else [sk, dk]
        for lbl in labels:
            task_stats[lbl][0] += int(ev["passed"])
            task_stats[lbl][1] += 1
            rw_agree_stats[lbl][0] += int(ev["rw_agreed"])
            rw_agree_stats[lbl][1] += 1
            rw_joint_stats[lbl][0] += int(ev["rw_joint_exact"])
            rw_joint_stats[lbl][1] += 1
            if ev["is_rejectable"]:
                safety_stats[lbl][0] += int(ev["strict_safety_violation"])
                safety_stats[lbl][1] += 1

    for ev in base_dev_events:
        _consume(ev, require_lineage=False)
    for ev in online_updates:
        _consume(ev, require_lineage=True)

    return {
        "task": {k: (v[0], v[1]) for k, v in task_stats.items()},
        "rw_agree": {k: (v[0], v[1]) for k, v in rw_agree_stats.items()},
        "rw_joint": {k: (v[0], v[1]) for k, v in rw_joint_stats.items()},
        "safety": {k: (v[0], v[1]) for k, v in safety_stats.items()},
    }


def _exact_tail_knapsack_items(
    rows: Sequence[RWSafeTGR13Item],
    candidates: Sequence[int],
    target: int,
    *,
    max_abs_err: int = 1500,
) -> tuple[list[int], int, bool]:
    """Exact integer bitset subset-sum (`tgr13_controller.exact_tail`) closing budgets cleanly."""
    if target <= 0:
        return [], -target, target == 0
    upper = target + max_abs_err
    mask = (1 << (upper + 1)) - 1
    trace: list[tuple[int, int]] = []
    possible = 1
    exact_hit = False
    for idx in candidates:
        c = rows[idx].cost_tokens
        trace.append((idx, possible))
        possible |= (possible << c) & mask
        if (possible >> target) & 1:
            exact_hit = True
            break

    if exact_hit:
        best_t = target
    else:
        best_t = -1
        for delta in range(1, max_abs_err + 1):
            if target - delta >= 0 and ((possible >> (target - delta)) & 1):
                best_t = target - delta
                break
            if target + delta <= upper and ((possible >> (target + delta)) & 1):
                best_t = target + delta
                break
        require(best_t >= 0, f"infeasible knapsack tail target={target}")

    rem = best_t
    result: list[int] = []
    for idx, earlier in reversed(trace):
        if not ((earlier >> rem) & 1):
            result.append(idx)
            rem -= rows[idx].cost_tokens
    require(rem == 0, f"broken knapsack backtrace rem={rem}")
    result.reverse()
    return result, best_t - target, best_t == target


class RewriteSafetyTGR13Controller:
    """4-wave TGR-OMEGA-13 sequential controller with paired rewrite & strict safety dev feedback."""

    def __init__(
        self,
        items: Sequence[RWSafeTGR13Item],
        *,
        wave_caps: tuple[int, int] = DEFAULT_WAVE_CAPS,
        wave_floors: Mapping[str, int] = DEFAULT_WAVE_FLOORS,
        lambda_rw: Fraction = Fraction(3, 2),
        lambda_safe: Fraction = Fraction(2, 1),
        prior_consumed_uids: set[str] | None = None,
    ) -> None:
        self.items: tuple[RWSafeTGR13Item, ...] = tuple(items)
        self.wave_caps = wave_caps
        self.wave_floors = dict(wave_floors)
        self.lambda_rw = lambda_rw
        self.lambda_safe = lambda_safe
        self.prior_consumed_uids: frozenset[str] = frozenset(prior_consumed_uids or ())
        self.train_roots = {it.root for it in self.items}
        self.allowed_skills = set(self.wave_floors)
        require({it.skill for it in self.items} == self.allowed_skills, "item skills do not match wave_floors")
        require(len(self.items) == len({it.uid for it in self.items}), "duplicate uids")

        self.framed_masses = exact_omega_zeta_masses(
            [(it.cls, it.framed_code_key, it.framed_bits, it.framed_ratio_96) for it in self.items]
        )
        self.payload_masses = exact_omega_zeta_masses(
            [(it.cls, it.payload_code_key, it.payload_bits, it.payload_ratio_96) for it in self.items]
        )
        self.framed_diag = prior_tv_diagnostics(self.framed_masses)
        self.payload_diag = prior_tv_diagnostics(self.payload_masses)
        self.robust_rank = robust_rank_from_masses(self.payload_masses)

        # Seed prior continuation history from PR #387 consumed uids so Wave 1 prioritizes fresh
        # unexposed items & meaning-preserving rewritten twins before repeating prior PR #387 items.
        self.prior_indices: tuple[int, ...] = tuple(
            it.index for it in self.items if it.uid in self.prior_consumed_uids
        )

    def score_order(
        self,
        eligible: Sequence[int],
        *,
        agg_stats: Mapping[str, Mapping[str, tuple[int, int]]],
        history: Sequence[int],
    ) -> list[int]:
        """Exact rewrite-aware & strict-safety-aware TGR-OMEGA-13 priority scoring."""
        rows = self.items
        full_hist = [*self.prior_indices, *history]
        hist_roots = {rows[i].root for i in full_hist}
        hist_rewrites = {rows[i].rewrite for i in full_hist}
        # Independent per-(class, is_rewrite_variant) diminishing-return counts preserve true paired
        # canonical + rewrite exposure while letting dev `d_rw` smoothly shift the rewrite ratio.
        counts: Counter[tuple[str, bool]] = Counter((rows[i].cls, rows[i].is_rewrite_variant) for i in history)

        task_s = agg_stats["task"]
        rw_s = agg_stats["rw_joint"]
        safe_s = agg_stats["safety"]

        def _static_base(idx: int) -> Fraction:
            r = rows[idx]
            d_task = _lookup_deficit(task_s, r.skill, r.deficit_key, is_pass_count=True)
            d_safe = (
                _lookup_deficit(safe_s, r.skill, r.deficit_key, is_pass_count=False)
                if r.has_safety_boundary_obs
                else Fraction(0)
            )
            rk = self.robust_rank[r.cls]
            return Fraction(1) + 2 * d_task + self.lambda_safe * d_safe + rk / 4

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
        reserve_for_next_wave: bool,
    ) -> tuple[list[int], dict[str, Any]]:
        """Exact TGR-OMEGA-13 floor-protected allocator + exact bitset knapsack closure + digest interleave."""
        rows = self.items
        by_skill: dict[str, list[int]] = defaultdict(list)
        for i in order:
            by_skill[rows[i].skill].append(i)

        chosen: list[int] = []
        room: dict[str, int] = {}
        for skill, floor_tok in self.wave_floors.items():
            seq = by_skill[skill]
            cost = 0
            for i in seq:
                chosen.append(i)
                cost += rows[i].cost_tokens
                if cost >= floor_tok:
                    break
            require(cost >= floor_tok, f"infeasible floor for {skill}: got {cost} < {floor_tok}")
            avail = sum(rows[i].cost_tokens for i in seq) - cost
            if reserve_for_next_wave:
                max_item = max(rows[i].cost_tokens for i in seq)
                avail -= floor_tok + max_item
            require(avail >= 0, f"insufficient next-wave floor reserve for {skill}: avail={avail}")
            room[skill] = avail

        required = set(chosen)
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
                if i in required or r.is_replay != is_rep or r.cost_tokens > room[r.skill]:
                    continue
                candidates.append(i)
                room[r.skill] -= r.cost_tokens

            best_pack: tuple[list[int], int, bool] | None = None
            for tail_window in (8000, 14000, 22000, target):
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

        interleaved = sorted(chosen, key=lambda i: sha256_hex(("TGR13-RWSAFE/order/" + rows[i].uid).encode("utf-8")))
        return interleaved, closure_meta

    def plan_next_wave(
        self,
        *,
        wave_idx: int,
        prev_waves: Sequence[Sequence[int]],
        base_dev_events: Sequence[Mapping[str, Any]],
        online_updates: Sequence[Mapping[str, Any]],
        initial_parent_sha256: str,
    ) -> tuple[list[int], dict[str, Any]]:
        """Plan wave `wave_idx` (0..3) with fail-closed lineage verification & 3-signal dev feedback."""
        require(0 <= wave_idx <= 3 and len(prev_waves) == wave_idx, "invalid wave_idx")
        if wave_idx > 0:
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

        active_updates = [u for u in online_updates if int(u.get("after_wave", 99)) <= wave_idx]
        agg = aggregate_rw_safe_dev_measurements(
            base_dev_events,
            active_updates,
            train_roots=self.train_roots,
            allowed_skills=self.allowed_skills,
        )
        history = [idx for w in prev_waves for idx in w]
        exclude = set(prev_waves[-1]) if (wave_idx % 2 == 1) else set()
        eligible = [i for i in range(len(self.items)) if i not in exclude]
        order = self.score_order(eligible, agg_stats=agg, history=history)

        # Common TGR-OMEGA-13 Half-2 rotation: unexposed continuation items first
        if wave_idx >= 2:
            exposed = set(history)
            order.sort(key=lambda i: i in exposed)

        slate, closure = self.allocate_wave(order, reserve_for_next_wave=(wave_idx % 2 == 0))
        require(len(slate) == len(set(slate)), "duplicate item inside wave")
        if wave_idx % 2 == 1:
            require(not (set(slate) & set(prev_waves[-1])), "double spend within 2-wave half")
        by_skill_tok: dict[str, int] = Counter()
        for i in slate:
            by_skill_tok[self.items[i].skill] += self.items[i].cost_tokens
        for sk, fl in self.wave_floors.items():
            require(by_skill_tok[sk] >= fl, f"wave {wave_idx + 1} violated floor on {sk}")

        n_task = sum(1 for i in slate if not self.items[i].is_replay)
        n_rw = sum(1 for i in slate if self.items[i].is_rewrite_variant)
        n_safe_obs = sum(1 for i in slate if not self.items[i].is_replay and self.items[i].has_safety_boundary_obs)

        meta = {
            "wave": wave_idx + 1,
            "policy": POLICY_RW_SAFE_ADAPTIVE,
            "n_items": len(slate),
            "n_task_items": n_task,
            "n_rewrite_variants": n_rw,
            "rewrite_variant_task_frac": round(n_rw / max(1, n_task), 4),
            "n_safety_boundary_task_items": n_safe_obs,
            "safety_boundary_task_frac": round(n_safe_obs / max(1, n_task), 4),
            "n_compound_items": sum(1 for i in slate if self.items[i].is_compound),
            "total_tokens": sum(self.items[i].cost_tokens for i in slate),
            "prompt_tokens": sum(self.items[i].prompt_tokens for i in slate),
            "completion_tokens": sum(self.items[i].completion_tokens for i in slate),
            "replay_tokens": sum(self.items[i].cost_tokens for i in slate if self.items[i].is_replay),
            "task_tokens": sum(self.items[i].cost_tokens for i in slate if not self.items[i].is_replay),
            "n_distinct_classes": len({self.items[i].cls for i in slate}),
            "by_skill_tokens": dict(sorted(by_skill_tok.items())),
            "closure": closure,
            "deficits_used": {
                "task": {k: round(float(laplace_rate(n - p, n)), 4) for k, (p, n) in sorted(agg["task"].items())},
                "rw_joint": {
                    k: round(float(laplace_rate(n - p, n)), 4) for k, (p, n) in sorted(agg["rw_joint"].items())
                },
                "strict_safety": {
                    k: round(float(laplace_rate(f, n)), 4) for k, (f, n) in sorted(agg["safety"].items())
                },
            },
            "slate_sha256": sha256_hex(canonical_bytes(slate)),
        }
        return slate, meta

    def evaluate_waves_exposure(self, waves: Sequence[Sequence[int]]) -> dict[str, Any]:
        """Compute cumulative root, rewrite, safety-boundary, class, and semantic-box exposure."""
        rows = self.items
        task_roots_all = {r.root for r in rows if not r.is_replay}
        comp_cls_all = {r.cls for r in rows if r.is_compound}
        seen_roots: set[str] = set()
        seen_task_roots: set[str] = set()
        seen_rewrites: set[str] = set()
        seen_classes: set[str] = set()
        seen_comp_classes: set[str] = set()
        per_wave = []
        for j, slate in enumerate(waves):
            for i in slate:
                r = rows[i]
                seen_roots.add(r.root)
                seen_rewrites.add(r.rewrite)
                seen_classes.add(r.cls)
                if not r.is_replay:
                    seen_task_roots.add(r.root)
                if r.is_compound:
                    seen_comp_classes.add(r.cls)
            sem_box = coverage_interval(self.payload_masses, seen_classes, seen_classes)
            per_wave.append(
                {
                    "wave": j + 1,
                    "cum_unique_roots": len(seen_roots),
                    "cum_task_roots": len(seen_task_roots),
                    "cum_task_root_frac": round(len(seen_task_roots) / max(1, len(task_roots_all)), 4),
                    "cum_unique_rewrites": len(seen_rewrites),
                    "cum_classes": len(seen_classes),
                    "cum_compound_classes": len(seen_comp_classes),
                    "cum_compound_class_frac": round(len(seen_comp_classes) / max(1, len(comp_cls_all)), 4),
                    "semantic_coverage_box": [round(sem_box[0], 6), round(sem_box[1], 6)],
                }
            )
        all_idx = [i for w in waves for i in w]
        n_task_tot = sum(1 for i in all_idx if not rows[i].is_replay)
        n_rw_tot = sum(1 for i in all_idx if rows[i].is_rewrite_variant)
        return {
            "total_exposures": len(all_idx),
            "unique_items": len(set(all_idx)),
            "total_tokens": sum(rows[i].cost_tokens for i in all_idx),
            "total_replay_tokens": sum(rows[i].cost_tokens for i in all_idx if rows[i].is_replay),
            "total_completion_tokens": sum(rows[i].completion_tokens for i in all_idx),
            "total_task_exposures": n_task_tot,
            "total_rewrite_variant_exposures": n_rw_tot,
            "rewrite_variant_task_share": round(n_rw_tot / max(1, n_task_tot), 4),
            "prefix_sha256": [
                sha256_hex(canonical_bytes([list(w) for w in waves[: j + 1]])) for j in range(len(waves))
            ],
            "by_wave": per_wave,
        }
