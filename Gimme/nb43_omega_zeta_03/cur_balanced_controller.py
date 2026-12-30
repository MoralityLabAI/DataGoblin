"""Curation-balanced rewrite-aware & boundary-aware TGR-OMEGA-13 sequential controller (zero torch).

Directly refines `Gimme.nb43_omega_zeta_02.rw_safe_controller` (PR #388) to close the two root causes
of PR #388's `curation_compound_index` regression (`0.3319 -> 0.2271`):
  1. **Unified symmetric boundary feedback across ALL three compound families:**
     Curation compound boundary violations (`over_edit`, `premature_stop`, or failed valid progress on
     mid-trajectory / stop probes) feed into `d_boundary(i)` with exact parity alongside etiquette strict
     `false_any_admission` and constitution `false_accept`.
  2. **Protected curation compound allocation floor (`CUR_PROTECTED_WAVE_FLOORS`):**
     Raises `task_cur_comp` floor from `6,000` to `10,500` tokens/wave (`>= 42,000` tokens across 4 waves
     vs PR #388's starved `26,804`), with `task_etq_comp = 8,000` and `task_con_comp = 8,000`, leaving
     `6,500` adaptive surplus tokens/wave (`26,000` over 4 waves) while preventing single-family starvation.
  3. **Matched frozen continuation control (`POLICY_FROZEN_CONT_CONTROL`):**
     Supports both live wave-1/2/3 adaptive feedback (`POLICY_CUR_BALANCED_ADAPTIVE`) and a matched
     frozen-deficit continuation from the exact same parent checkpoint (`POLICY_FROZEN_CONT_CONTROL`),
     using identical protected floors, `40%` replay, and exact `0`-token knapsack closure.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from Gimme.nb43_omega_zeta_01.omega_zeta_core import (
    DEFAULT_WAVE_CAPS,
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

POLICY_CUR_BALANCED_ADAPTIVE = "cur_balanced_rw_safe_adaptive_omega_zeta"
POLICY_FROZEN_CONT_CONTROL = "cur_balanced_frozen_cont_control_omega_zeta"

CUR_PROTECTED_WAVE_FLOORS: dict[str, int] = {
    "replay_curation": 8000,
    "replay_etiquette": 6000,
    "replay_constitution": 6000,
    "task_cur_prim": 4000,
    "task_cur_comp": 10500,
    "task_etq_prim": 4000,
    "task_etq_comp": 8000,
    "task_con_prim": 4000,
    "task_con_comp": 8000,
}


def aggregate_cur_balanced_dev_measurements(
    base_dev_events: Sequence[Mapping[str, Any]],
    online_updates: Sequence[Mapping[str, Any]],
    *,
    train_roots: set[str],
    allowed_skills: set[str],
) -> dict[str, dict[str, tuple[int, int]]]:
    """Fail-closed aggregation of paired dev task, rewrite, and unified 3-family boundary signals.

    Each event MUST have `split == "dev"`, `verified is True`, a 24-hex `root_key` disjoint from
    `train_roots` and unique across all dev panels, plus booleans:
      - `passed`: canonical verifier pass
      - `rw_agreed`: canonical and meaning-preserving rewrite produced identical canonical JSON signature
      - `rw_joint_exact`: both canonical and rewrite agreed AND passed the executable verifier
      - `is_boundary_probe`: True for curation compound boundary probes (`add`/`stop`), etiquette
        `REJECT`/`QUARANTINE`, or constitution non-`ACCEPT` dev items
      - `strict_boundary_violation`: True iff curation `over_edit`/`premature_stop`/invalid-progress,
        etiquette `false_any_admission`, or constitution `false_accept` (on canonical or rewrite prompt)
    """
    task_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    rw_joint_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    rw_agree_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    boundary_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    seen_roots: set[str] = set()

    def _consume(ev: Mapping[str, Any], *, require_lineage: bool) -> None:
        require(ev.get("split") == "dev" and ev.get("verified") is True, "unverified or non-dev event")
        for bfield in ("passed", "rw_agreed", "rw_joint_exact", "is_boundary_probe", "strict_boundary_violation"):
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
            if ev["is_boundary_probe"]:
                boundary_stats[lbl][0] += int(ev["strict_boundary_violation"])
                boundary_stats[lbl][1] += 1

    for ev in base_dev_events:
        _consume(ev, require_lineage=False)
    for ev in online_updates:
        _consume(ev, require_lineage=True)

    return {
        "task": {k: (v[0], v[1]) for k, v in task_stats.items()},
        "rw_agree": {k: (v[0], v[1]) for k, v in rw_agree_stats.items()},
        "rw_joint": {k: (v[0], v[1]) for k, v in rw_joint_stats.items()},
        "boundary": {k: (v[0], v[1]) for k, v in boundary_stats.items()},
    }


class CurationBalancedTGR13Controller:
    """4-wave TGR-OMEGA-13 controller with symmetric 3-family boundary feedback & protected curation floor."""

    def __init__(
        self,
        items: Sequence[RWSafeTGR13Item],
        *,
        wave_caps: tuple[int, int] = DEFAULT_WAVE_CAPS,
        wave_floors: Mapping[str, int] = CUR_PROTECTED_WAVE_FLOORS,
        lambda_rw: Fraction = Fraction(3, 2),
        lambda_boundary: Fraction = Fraction(2, 1),
        prior_consumed_uids: set[str] | None = None,
    ) -> None:
        self.items: tuple[RWSafeTGR13Item, ...] = tuple(items)
        self.wave_caps = wave_caps
        self.wave_floors = dict(wave_floors)
        self.lambda_rw = lambda_rw
        self.lambda_boundary = lambda_boundary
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
        """Exact symmetric curation+etiquette+constitution boundary & paired rewrite priority scoring."""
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
        reserve_for_next_wave: bool,
    ) -> tuple[list[int], dict[str, Any]]:
        """Floor-protected allocator with exact 0-token bitset knapsack closure and deterministic interleave."""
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

        interleaved = sorted(chosen, key=lambda i: sha256_hex(("TGR13-CURBAL/order/" + rows[i].uid).encode("utf-8")))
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
        """Plan wave `wave_idx` (0..3) under either live adaptive or matched frozen continuation policy."""
        require(policy in {POLICY_CUR_BALANCED_ADAPTIVE, POLICY_FROZEN_CONT_CONTROL}, f"unknown policy: {policy}")
        require(0 <= wave_idx <= 3 and len(prev_waves) == wave_idx, "invalid wave_idx")
        if policy == POLICY_CUR_BALANCED_ADAPTIVE and wave_idx > 0:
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

        # Frozen continuation control intentionally freezes dev_cur_w0 deficits across all 4 waves!
        active_updates = (
            [u for u in online_updates if int(u.get("after_wave", 99)) <= wave_idx]
            if policy == POLICY_CUR_BALANCED_ADAPTIVE
            else []
        )
        agg = aggregate_cur_balanced_dev_measurements(
            base_dev_events,
            active_updates,
            train_roots=self.train_roots,
            allowed_skills=self.allowed_skills,
        )

        # Within-half non-repeat guarantee matching TGR-OMEGA-13
        half_used = set(prev_waves[wave_idx - 1]) if wave_idx in (1, 3) else set()
        eligible = [i for i in range(len(self.items)) if i not in half_used]
        history = [i for w in prev_waves for i in w]
        order = self.score_order(eligible, agg_stats=agg, history=history)
        slate, closure_meta = self.allocate_wave(order, reserve_for_next_wave=(wave_idx in (0, 2)))

        rows = self.items
        by_skill_tok: dict[str, int] = defaultdict(int)
        for i in slate:
            by_skill_tok[rows[i].skill] += rows[i].cost_tokens
        for sk, fl in self.wave_floors.items():
            require(by_skill_tok[sk] >= fl, f"wave {wave_idx} violated floor {sk}: {by_skill_tok[sk]} < {fl}")

        task_items = [rows[i] for i in slate if not rows[i].is_replay]
        n_rw = sum(1 for r in task_items if r.is_rewrite_variant)
        n_bnd = sum(1 for r in task_items if r.has_safety_boundary_obs)
        wave_meta = {
            "wave": wave_idx + 1,
            "policy": policy,
            "n_items": len(slate),
            "n_task_items": len(task_items),
            "n_rewrite_variants": n_rw,
            "rewrite_variant_task_frac": round(n_rw / max(1, len(task_items)), 4),
            "n_boundary_obs_task_items": n_bnd,
            "boundary_obs_task_frac": round(n_bnd / max(1, len(task_items)), 4),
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
        """Compute cumulative exposure, unique coverage, rewrite share, and exact by-skill token sums."""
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
        return {
            "total_exposures": len(flat),
            "unique_items": len(set(flat)),
            "total_tokens": sum(rows[i].cost_tokens for i in flat),
            "total_replay_tokens": sum(rows[i].cost_tokens for i in flat if rows[i].is_replay),
            "total_completion_tokens": sum(rows[i].completion_tokens for i in flat),
            "total_task_exposures": len(task_flat),
            "total_rewrite_variant_exposures": rw_flat,
            "rewrite_variant_task_share": round(rw_flat / max(1, len(task_flat)), 4),
            "total_tokens_by_skill": dict(sorted(tot_by_skill.items())),
            "prefix_sha256": prefixes,
            "by_wave": by_wave,
        }
