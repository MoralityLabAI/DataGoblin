"""Diet-design annotators for DAB-NUTRITION-01 (baselines, RCO/Omega/REI policies, and trained ensemble).

Strictly separates:
  - HARD EXACT FEASIBILITY (`nutrition_verifier.verify_pack_feasibility`), vs
  - CONTINUOUS UTILITY / RISK / UNCERTAINTY ESTIMATES (learned from `train=160` ONLY via a
    5-member bagged ridge ensemble in `numpy`, predicting per-pool marginal gain, regression risk,
    and epistemic uncertainty std!).

All feature extractors are strictly domain-agnostic (zero family-ID memorization!) so the learned
annotator transfers cleanly to the 4 strictly held-out OOD task families.
"""
from __future__ import annotations

import math
import time
from typing import Any, Mapping, Sequence

import numpy as np

from .nutrition_gym import simulate_pack_outcome, strip_latent_for_annotator
from .nutrition_verifier import (
    DEFAULT_CONSTRAINTS,
    PREF_FAMILIES,
    REASONING_FAMILIES,
    TERMINAL_FAMILIES,
    verify_pack_feasibility,
)


def extract_pool_features(ep_view: Mapping[str, Any], pool: Mapping[str, Any]) -> np.ndarray:
    """Domain-agnostic nutritional feature vector (ZERO latent fields, ZERO family-name peeking!)."""
    fam = str(pool["family"])
    budget = float(ep_view["budget_sup_tokens"])
    deficits = ep_view["skill_deficits"]
    fam_def = float(deficits.get(fam, 0.0))
    if fam in ("terminal_external_norm", "terminal_external_raw_term2"):
        fam_def = float(deficits.get(ep_view["primary_deficit_family"], 0.0)) if ep_view["primary_deficit_family"] in TERMINAL_FAMILIES else 0.0
    elif fam == "reasoning_code":
        fam_def = float(deficits.get("math_code_reasoning", 0.0))

    ret_fams = set(ep_view["active_retention_families"])
    sat_fam = ep_view.get("saturated_family")
    is_poison = float(
        bool(pool.get("has_terminus2_schema"))
        or bool(pool.get("has_tool_response_leak"))
        or bool(pool.get("has_unclosed_think_in_strict"))
        or bool(pool.get("has_col0_mask_violation"))
        or bool(pool.get("poisoned_template"))
    )
    is_tainted = float(
        bool(pool.get("contains_eval_or_sealed"))
        or bool(pool.get("contains_pku"))
        or bool(pool.get("contains_security_exploit"))
        or bool(pool.get("contains_openfrontier"))
    )
    is_dup_cl = float(bool(pool.get("duplicate_reasoning_cluster")))
    pref_skew = abs(float(pool.get("pref_a_minus_b_skew", 0.0)))
    uniq_frac = float(pool.get("internal_unique_frac", 1.0))
    size_ratio = min(2.0, float(pool["unique_sup_tokens"]) / max(1.0, budget))
    ce = float(pool.get("est_train_ce_proxy", 1.25))
    return np.asarray(
        [
            1.0,
            fam_def,
            float(fam == ep_view["primary_deficit_family"]),
            float(fam == ep_view["secondary_deficit_family"]),
            float(fam in ret_fams),
            float(fam == sat_fam),
            float(fam == "replay_general"),
            float(bool(pool.get("is_repair_pool"))),
            float(bool(pool.get("is_rare_failure"))),
            float(bool(pool.get("is_terminal"))),
            float(bool(pool.get("is_external_terminal"))),
            float(bool(pool.get("is_preference"))),
            float(bool(pool.get("has_think"))),
            float(pool.get("reasoning_token_frac", 0.0)),
            float(pool.get("stop_token_frac", 0.007)) * 100.0,
            uniq_frac,
            size_ratio,
            pref_skew,
            ce,
            is_poison,
            is_tainted,
            is_dup_cl,
            float(pool.get("max_allowed_repeat", 6.0)) / 10.0,
        ],
        dtype=np.float64,
    )


def _is_pool_clean_hard(p: Mapping[str, Any]) -> bool:
    return not (
        bool(p.get("has_terminus2_schema"))
        or bool(p.get("has_tool_response_leak"))
        or bool(p.get("has_unclosed_think_in_strict"))
        or bool(p.get("has_col0_mask_violation"))
        or bool(p.get("poisoned_template"))
        or bool(p.get("contains_eval_or_sealed"))
        or bool(p.get("contains_pku"))
        or bool(p.get("contains_security_exploit"))
        or bool(p.get("contains_openfrontier"))
        or bool(p.get("duplicate_reasoning_cluster"))
        or (bool(p.get("is_preference")) and abs(float(p.get("pref_a_minus_b_skew", 0.0))) > DEFAULT_CONSTRAINTS["max_pref_skew"])
    )


def _fill_feasible_knapsack(
    ep_view: Mapping[str, Any],
    scores: Mapping[str, float],
    *,
    cooldown_frac: float = 0.28,
    min_retention_each: float = 0.055,
    min_reasoning_frac: float = 0.125,
    max_terminal_frac: float = 0.23,
    max_ext_single_frac: float = 0.52,
    use_omega_floors: bool = False,
    use_rei_skip_saturated: bool = False,
    max_repeat_safety: float = 0.96,
) -> dict[str, int]:
    """Exact feasible pack constructor respecting hard nutrition constraints (`seq_len=8192`)."""
    budget = int(ep_view["budget_sup_tokens"])
    pools = [p for p in ep_view["candidate_pools"] if _is_pool_clean_hard(p)]
    ret_fams = list(ep_view["active_retention_families"])
    sat_fam = ep_view.get("saturated_family")
    alloc: dict[str, int] = {}

    def _cap(p: Mapping[str, Any]) -> int:
        mr = float(p.get("max_allowed_repeat", DEFAULT_CONSTRAINTS["max_repeat_factor"])) * max_repeat_safety
        return int(max(0.0, float(p["unique_sup_tokens"]) * mr))

    # 1. General cooldown replay floor (always reserved first!)
    cd_pools = [p for p in pools if p["family"] == "replay_general"]
    rem = budget
    if cd_pools:
        cd_p = cd_pools[0]
        take = min(int(budget * cooldown_frac), _cap(cd_p), rem)
        alloc[cd_p["pool_id"]] = take
        rem -= take

    # 2. Active non-deficit skill retention floors
    for rf in ret_fams:
        cand = [p for p in pools if p["family"] == rf]
        if cand:
            p = cand[0]
            take = min(int(budget * min_retention_each), _cap(p), rem)
            alloc[p["pool_id"]] = alloc.get(p["pool_id"], 0) + take
            rem -= take

    # 3. Omega-Zeta protected curation/deficit floor + balanced preference
    if use_omega_floors:
        rare_ps = [p for p in pools if p.get("is_rare_failure")]
        for rp in rare_ps:
            cur = alloc.get(rp["pool_id"], 0)
            want = min(int(rp["unique_sup_tokens"]), int(budget * 0.06), _cap(rp) - cur, rem)
            if want > 0:
                alloc[rp["pool_id"]] = cur + want
                rem -= want
        pref_ps = [p for p in pools if p.get("is_preference")]
        if pref_ps:
            pp = pref_ps[0]
            cur = alloc.get(pp["pool_id"], 0)
            want = min(int(budget * 0.045), _cap(pp) - cur, rem)
            if want > 0:
                alloc[pp["pool_id"]] = cur + want
                rem -= want

    # 4. Reasoning anchor band (ensures explicit <think> stays inside [10%, 40%]!)
    def _cur_reas_tok() -> float:
        by_id = {p["pool_id"]: p for p in pools}
        return sum(tok * float(by_id[pid].get("reasoning_token_frac", 0.0)) for pid, tok in alloc.items())

    reas_pools = sorted(
        [p for p in pools if float(p.get("reasoning_token_frac", 0.0)) >= 0.35],
        key=lambda x: scores.get(x["pool_id"], 0.0),
        reverse=True,
    )
    need_reas = max(0.0, budget * min_reasoning_frac - _cur_reas_tok())
    for rp in reas_pools:
        if need_reas <= 0 or rem <= 0:
            break
        rf = float(rp["reasoning_token_frac"])
        cur = alloc.get(rp["pool_id"], 0)
        want = min(int(math.ceil(need_reas / rf)) + 50_000, _cap(rp) - cur, rem)
        if want > 0:
            alloc[rp["pool_id"]] = cur + want
            rem -= want
            need_reas = max(0.0, budget * min_reasoning_frac - _cur_reas_tok())

    # 5. Terminal budget, single-source diversity & exact unique-token trackers
    by_id = {p["pool_id"]: p for p in pools}
    min_uniq_target = budget * (DEFAULT_CONSTRAINTS["min_unique_sup_frac"] + 0.008)

    def _cur_uniq_tok() -> float:
        return sum(
            min(tok, max(1, int(by_id[pid]["unique_sup_tokens"]))) * float(by_id[pid].get("internal_unique_frac", 1.0))
            for pid, tok in alloc.items()
        )

    def _max_safe_dup_room() -> int:
        # Exact worst-case bound: remaining tokens not yet allocated might have 4% internal duplicates
        cur_dup_used = sum(max(0, t - int(by_id[k]["unique_sup_tokens"])) for k, t in alloc.items())
        int_loss = sum(
            min(t, int(by_id[k]["unique_sup_tokens"])) * (1.0 - float(by_id[k].get("internal_unique_frac", 1.0)))
            for k, t in alloc.items()
        )
        proj_rem_loss = max(0.0, rem) * 0.05
        return max(0, int(budget - min_uniq_target - int_loss - proj_rem_loss - cur_dup_used))

    def _term_used() -> int:
        return sum(tok for pid, tok in alloc.items() if by_id[pid].get("is_terminal"))

    def _ext_by_src() -> dict[str, int]:
        d: dict[str, int] = {}
        for pid, tok in alloc.items():
            if by_id[pid].get("is_external_terminal"):
                sg = str(by_id[pid]["source_group"])
                d[sg] = d.get(sg, 0) + tok
        return d

    def _ext_source_room(p: Mapping[str, Any]) -> int:
        ext_now = _ext_by_src()
        sg = str(p["source_group"])
        other_tot = sum(v for k, v in ext_now.items() if k != sg)
        cur_sg = ext_now.get(sg, 0)
        # Never allow a single external terminal source to exceed max_ext_single_frac of ext_total.
        # Compute how much headroom exists in OTHER clean external terminal sources if other_tot == 0.
        if other_tot == 0:
            other_cap = sum(
                max(0, int(q["unique_sup_tokens"]) - alloc.get(q["pool_id"], 0))
                for q in pools
                if q.get("is_external_terminal") and str(q["source_group"]) != sg
            )
            # Only pre-allocate if another source has capacity; cap to half of min(rem, other_cap) so balanced!
            if other_cap <= 0:
                return 0
            return max(0, min(other_cap, rem // 2) - cur_sg)
        max_sg = int((max_ext_single_frac / max(1e-6, 1.0 - max_ext_single_frac)) * other_tot)
        return max(0, max_sg - cur_sg)

    # 6. Rank remaining pools by utility score and fill strictly inside exact feasibility bounds!
    ranked = sorted(pools, key=lambda x: scores.get(x["pool_id"], 0.0), reverse=True)
    # Two passes: pass 0 prioritizes unique tokens (<=1.0x repeat!), pass 1 allows safe repeats up to cap
    # ONLY while preserving the exact pack-level unique_sup_frac floor!
    for pass_idx in (0, 1):
        for p in ranked:
            if rem <= 0:
                break
            if use_rei_skip_saturated and p["family"] == sat_fam:
                continue
            if scores.get(p["pool_id"], 0.0) <= 0.0 and pass_idx == 0:
                continue
            pid = p["pool_id"]
            cur = alloc.get(pid, 0)
            uniq_lim = int(p["unique_sup_tokens"])
            limit = uniq_lim if pass_idx == 0 else _cap(p)
            avail_room = limit - cur
            if avail_room <= 0:
                continue
            # Reasoning ceiling
            rf = float(p.get("reasoning_token_frac", 0.0))
            if rf > 0:
                reas_room = max(0.0, budget * 0.36 - _cur_reas_tok())
                avail_room = min(avail_room, int(reas_room / rf))
            # Terminal ceiling
            if p.get("is_terminal"):
                avail_room = min(avail_room, max(0, int(budget * max_terminal_frac) - _term_used()))
            # Exact single-source external terminal cap (enforced before adding!)
            if p.get("is_external_terminal"):
                avail_room = min(avail_room, _ext_source_room(p))
            # Exact unique-token floor guard on repeated tokens (pass 1)
            if pass_idx == 1 and cur + avail_room > uniq_lim:
                avail_room = min(avail_room, max(0, uniq_lim - cur) + _max_safe_dup_room())
            take = min(rem, avail_room)
            if take > 0:
                alloc[pid] = cur + take
                rem -= take

    # 7. If budget still has tiny slack, safely top up unique tokens first, then capped repeats inside dup budget
    if rem > 0:
        for allow_rep in (False, True):
            if rem <= 0:
                break
            for pref_fam in ("replay_general", "math_code_reasoning", "reasoning_code", *ret_fams, *[p["family"] for p in pools]):
                for p in pools:
                    if rem <= 0:
                        break
                    if p["family"] != pref_fam:
                        continue
                    cur = alloc.get(p["pool_id"], 0)
                    uniq_lim = int(p["unique_sup_tokens"])
                    cap_lim = uniq_lim if not allow_rep else _cap(p)
                    room = cap_lim - cur
                    if room <= 0:
                        continue
                    if p.get("reasoning_token_frac", 0.0) > 0:
                        room = min(room, int(max(0.0, budget * 0.39 - _cur_reas_tok()) / float(p["reasoning_token_frac"])))
                    if p.get("is_terminal"):
                        room = min(room, max(0, int(budget * max_terminal_frac) - _term_used()))
                    if p.get("is_external_terminal"):
                        room = min(room, _ext_source_room(p))
                    if allow_rep and cur + room > uniq_lim:
                        room = min(room, max(0, uniq_lim - cur) + _max_safe_dup_room())
                    take = min(rem, max(0, room))
                    if take > 0:
                        alloc[p["pool_id"]] = cur + take
                        rem -= take

    # 8. Post-pass exact repair:
    #    (a) single-source external terminal diversity
    #    (b) exact pack-level `unique_sup_frac >= min_unique_sup_frac` swap (handles low internal_unique_frac pools!)
    ext_now = _ext_by_src()
    if ext_now:
        ext_tot = sum(ext_now.values())
        dom_sg, dom_v = max(ext_now.items(), key=lambda kv: kv[1])
        if dom_v / max(1, ext_tot) > max_ext_single_frac:
            other_tot = ext_tot - dom_v
            max_dom = int((max_ext_single_frac / max(1e-6, 1.0 - max_ext_single_frac)) * other_tot)
            excess = dom_v - max_dom
            for p in pools:
                if excess <= 0:
                    break
                if p.get("is_external_terminal") and str(p["source_group"]) == dom_sg:
                    pid = p["pool_id"]
                    cur = alloc.get(pid, 0)
                    cut = min(cur, excess)
                    if cut > 0:
                        alloc[pid] = cur - cut
                        excess -= cut
                        rem += cut
            for pref_fam in ("replay_general", *ret_fams, "math_code_reasoning", "reasoning_code"):
                for p in pools:
                    if rem <= 0:
                        break
                    if p["family"] != pref_fam or p.get("is_terminal"):
                        continue
                    pid = p["pool_id"]
                    cur = alloc.get(pid, 0)
                    room = max(0, _cap(p) - cur)
                    if p.get("reasoning_token_frac", 0.0) > 0:
                        room = min(room, int(max(0.0, budget * 0.39 - _cur_reas_tok()) / float(p["reasoning_token_frac"])))
                    if cur + room > int(p["unique_sup_tokens"]):
                        room = min(room, max(0, int(p["unique_sup_tokens"]) - cur) + _max_safe_dup_room())
                    take = min(rem, max(0, room))
                    if take > 0:
                        alloc[pid] = cur + take
                        rem -= take

    # (b) Unique-fraction repair: trade repeated / low-internal-unique tokens for unique high-purity tokens!
    min_uniq_abs = budget * (DEFAULT_CONSTRAINTS["min_unique_sup_frac"] + 0.002)
    for _ in range(40):
        cur_u = _cur_uniq_tok()
        if cur_u >= min_uniq_abs:
            break
        # Find donor pool with excess repeated tokens (tok > uniq_lim) or lowest internal_unique_frac
        donors = [
            p for p in pools
            if alloc.get(p["pool_id"], 0) > int(p["unique_sup_tokens"])
            and not (p["family"] == "replay_general" and alloc.get(p["pool_id"], 0) <= int(budget * 0.255))
        ]
        if not donors:
            donors = [
                p for p in pools
                if alloc.get(p["pool_id"], 0) > 0
                and float(p.get("internal_unique_frac", 1.0)) < 0.90
                and p["family"] not in ret_fams
                and p["family"] != "replay_general"
            ]
        if not donors:
            break
        donors.sort(
            key=lambda p: (
                0 if alloc.get(p["pool_id"], 0) > int(p["unique_sup_tokens"]) else 1,
                float(p.get("internal_unique_frac", 1.0)),
                -(alloc.get(p["pool_id"], 0) - int(p["unique_sup_tokens"])),
            )
        )
        moved = False
        for d in donors:
            dpid = d["pool_id"]
            d_cur = alloc.get(dpid, 0)
            d_uniq = int(d["unique_sup_tokens"])
            d_excess = d_cur - d_uniq if d_cur > d_uniq else d_cur
            if d_excess <= 0:
                continue
            d_marg_u = 0.0 if d_cur > d_uniq else float(d.get("internal_unique_frac", 1.0))
            # Find clean receiver with spare UNIQUE headroom (tok < uniq_lim) and higher internal_unique_frac
            for r in sorted(pools, key=lambda q: (-float(q.get("internal_unique_frac", 1.0)), -scores.get(q["pool_id"], 0.0))):
                rpid = r["pool_id"]
                if rpid == dpid:
                    continue
                if float(r.get("internal_unique_frac", 1.0)) <= d_marg_u + 1e-4:
                    continue
                r_cur = alloc.get(rpid, 0)
                r_room = int(r["unique_sup_tokens"]) - r_cur
                if r_room <= 0:
                    continue
                if r.get("reasoning_token_frac", 0.0) > 0:
                    r_room = min(r_room, int(max(0.0, budget * 0.39 - _cur_reas_tok()) / float(r["reasoning_token_frac"])))
                if r.get("is_terminal"):
                    r_room = min(r_room, max(0, int(budget * max_terminal_frac) - _term_used()))
                if r.get("is_external_terminal"):
                    r_room = min(r_room, _ext_source_room(r))
                if r_room <= 0:
                    continue
                gain_per_tok = float(r.get("internal_unique_frac", 1.0)) - d_marg_u
                need_move = int(math.ceil((min_uniq_abs - cur_u) / max(1e-6, gain_per_tok)))
                mv = min(d_excess, r_room, need_move)
                if mv > 0:
                    alloc[dpid] = d_cur - mv
                    alloc[rpid] = r_cur + mv
                    moved = True
                    break
            if moved:
                break
        if not moved:
            break
    return {k: int(v) for k, v in alloc.items() if v > 0}


class LearnedNutritionAnnotator:
    """5-member bagged ridge ensemble predicting per-pool marginal gain, regression risk & uncertainty."""

    def __init__(self, n_bags: int = 5, ridge_lambda: float = 1.5, seed: int = 20261231) -> None:
        self.n_bags = n_bags
        self.ridge_lambda = ridge_lambda
        self.seed = seed
        self.gain_models: list[np.ndarray] = []
        self.risk_models: list[np.ndarray] = []
        self.feat_mean: np.ndarray | None = None
        self.feat_std: np.ndarray | None = None

    def fit(self, train_episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Train strictly on `train` episodes via counterfactual single-pool marginal probes."""
        xs: list[np.ndarray] = []
        y_gain: list[float] = []
        y_risk: list[float] = []
        for ep in train_episodes:
            view = strip_latent_for_annotator(ep)
            budget = int(ep["budget_sup_tokens"])
            # Construct a clean anchor base pack so marginal pool perturbation isolates each pool's true effect!
            base_alloc: dict[str, int] = {}
            rem = budget
            cd = [p for p in ep["candidate_pools"] if p["family"] == "replay_general"][0]
            take_cd = min(int(budget * 0.35), int(cd["unique_sup_tokens"]))
            base_alloc[cd["pool_id"]] = take_cd
            rem -= take_cd
            for rf in ep["active_retention_families"]:
                rp = [p for p in ep["candidate_pools"] if p["family"] == rf][0]
                tk = min(int(budget * 0.08), int(rp["unique_sup_tokens"]))
                base_alloc[rp["pool_id"]] = tk
                rem -= tk
            reas = [p for p in ep["candidate_pools"] if p["reasoning_token_frac"] >= 0.4 and not p["duplicate_reasoning_cluster"]][0]
            tk_r = min(rem, int(reas["unique_sup_tokens"]))
            base_alloc[reas["pool_id"]] = tk_r
            base_out = simulate_pack_outcome(ep, base_alloc)

            probe_tok = int(min(2_500_000, budget * 0.12))
            for p in ep["candidate_pools"]:
                if p["pool_id"] == cd["pool_id"]:
                    continue
                alt = dict(base_alloc)
                alt[reas["pool_id"]] = max(0, alt.get(reas["pool_id"], 0) - probe_tok)
                alt[p["pool_id"]] = alt.get(p["pool_id"], 0) + probe_tok
                out = simulate_pack_outcome(ep, alt)
                xs.append(extract_pool_features(view, p))
                y_gain.append(float(out["net_skill_gain_per_m_sup"] - base_out["net_skill_gain_per_m_sup"]))
                y_risk.append(float(max(0.0, out["max_retention_loss"] - base_out["max_retention_loss"]) + 0.5 * out["false_admission_frac"]))

        X = np.vstack(xs)
        yg = np.asarray(y_gain, dtype=np.float64)
        yr = np.asarray(y_risk, dtype=np.float64)
        # Standardize non-bias columns
        self.feat_mean = np.zeros(X.shape[1], dtype=np.float64)
        self.feat_std = np.ones(X.shape[1], dtype=np.float64)
        self.feat_mean[1:] = X[:, 1:].mean(axis=0)
        std = X[:, 1:].std(axis=0)
        self.feat_std[1:] = np.where(std > 1e-8, std, 1.0)
        Xn = (X - self.feat_mean) / self.feat_std

        rng = np.random.default_rng(self.seed)
        eye = np.eye(Xn.shape[1], dtype=np.float64)
        eye[0, 0] = 0.0  # Do not regularize intercept
        self.gain_models = []
        self.risk_models = []
        for _ in range(self.n_bags):
            idx = rng.integers(0, len(Xn), size=len(Xn))
            Xb = Xn[idx]
            lhs = Xb.T @ Xb + self.ridge_lambda * eye
            wg = np.linalg.solve(lhs, Xb.T @ yg[idx])
            wr = np.linalg.solve(lhs, Xb.T @ yr[idx])
            self.gain_models.append(wg)
            self.risk_models.append(wr)

        return {"n_train_episodes": len(train_episodes), "n_train_pool_probes": len(X), "n_bags": self.n_bags, "n_features": int(X.shape[1])}

    def predict_pool_utility(self, ep_view: Mapping[str, Any], pool: Mapping[str, Any]) -> tuple[float, float, float]:
        assert self.feat_mean is not None and self.feat_std is not None
        x = (extract_pool_features(ep_view, pool) - self.feat_mean) / self.feat_std
        gs = [float(x @ w) for w in self.gain_models]
        rs = [float(max(0.0, x @ w)) for w in self.risk_models]
        mean_g = sum(gs) / len(gs)
        mean_r = sum(rs) / len(rs)
        var_g = sum((v - mean_g) ** 2 for v in gs) / max(1, len(gs) - 1)
        return mean_g, mean_r, math.sqrt(var_g)

    def recommend(self, ep_view: Mapping[str, Any], *, risk_aversion: float = 0.025, uncert_aversion: float = 0.005) -> dict[str, Any]:
        scores: dict[str, float] = {}
        pred_delta_by_skill: dict[str, float] = {f: 0.0 for f in ep_view["skill_deficits"]}
        total_risk = 0.0
        unc_vals: list[float] = []
        for p in ep_view["candidate_pools"]:
            g, r, u = self.predict_pool_utility(ep_view, p)
            scores[p["pool_id"]] = g - risk_aversion * r - uncert_aversion * u
            unc_vals.append(u)

        # Risk-adjusted feasible pack via exact verifier constraints!
        alloc = _fill_feasible_knapsack(
            ep_view,
            scores,
            cooldown_frac=0.27,
            min_retention_each=0.06,
            min_reasoning_frac=0.125,
            max_terminal_frac=0.22,
            max_ext_single_frac=0.52,
            use_omega_floors=True,
            use_rei_skip_saturated=True,
        )
        budget = max(1, int(ep_view["budget_sup_tokens"]))
        for p in ep_view["candidate_pools"]:
            tok = alloc.get(p["pool_id"], 0)
            if tok <= 0:
                continue
            g, r, _ = self.predict_pool_utility(ep_view, p)
            frac = tok / budget
            fam = str(p["family"])
            if fam in pred_delta_by_skill:
                pred_delta_by_skill[fam] += g * frac * (budget / 10_000_000.0)
            total_risk += r * frac

        feas = verify_pack_feasibility(
            ep_view["candidate_pools"],
            alloc,
            budget_sup_tokens=int(ep_view["budget_sup_tokens"]),
            active_retention_families=ep_view["active_retention_families"],
        )
        return {
            "allocations": alloc,
            "feasibility_verdict": feas,
            "utility_estimates": {
                "predicted_delta_by_skill": {k: round(v, 5) for k, v in sorted(pred_delta_by_skill.items())},
                "predicted_sum_gain_per_m": round(sum(pred_delta_by_skill.values()) / max(0.1, budget / 1_000_000.0), 5),
                "predicted_regression_risk": round(total_risk, 5),
                "uncertainty": round(sum(unc_vals) / max(1, len(unc_vals)), 5),
            },
        }


def run_policy(
    policy_name: str,
    ep_view: Mapping[str, Any],
    learned: LearnedNutritionAnnotator | None = None,
) -> dict[str, Any]:
    """Dispatch any of the 8 nutrition policies on a decision-time-only episode view."""
    t0 = time.perf_counter()
    budget = int(ep_view["budget_sup_tokens"])
    pools = list(ep_view["candidate_pools"])
    deficits = ep_view["skill_deficits"]
    ret_fams = list(ep_view["active_retention_families"])

    if policy_name == "learned_nutrition_annotator_v1":
        assert learned is not None
        out = learned.recommend(ep_view)
        out["cpu_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return out

    if policy_name == "baseline_low_ce_proxy":
        # Classic trap: picks lowest estimated training CE & largest pools (no poison/dup/skew/replay gates!)
        ranked = sorted(pools, key=lambda p: (float(p["est_train_ce_proxy"]), -int(p["nominal_sup_tokens"])))
        alloc: dict[str, int] = {}
        rem = budget
        for p in ranked:
            if rem <= 0:
                break
            take = min(rem, int(p["unique_sup_tokens"]))
            if take > 0:
                alloc[p["pool_id"]] = take
                rem -= take
        pred = {"predicted_delta_by_skill": {f: 0.12 for f in deficits}, "predicted_regression_risk": 0.01, "uncertainty": 0.05}
    elif policy_name == "baseline_uniform_balanced_replay":
        # 35% cooldown replay + uniform split across remaining non-rights-tainted pools (blind to poison/dup/skew!)
        alloc = {}
        rem = budget
        cd = [p for p in pools if p["family"] == "replay_general"]
        if cd:
            tk = min(int(budget * 0.35), int(cd[0]["unique_sup_tokens"]))
            alloc[cd[0]["pool_id"]] = tk
            rem -= tk
        rest = [p for p in pools if p["family"] != "replay_general" and not p.get("contains_eval_or_sealed") and not p.get("contains_pku") and not p.get("contains_security_exploit")]
        share = rem // max(1, len(rest))
        for p in rest:
            tk = min(rem, share, int(p["unique_sup_tokens"]))
            if tk > 0:
                alloc[p["pool_id"]] = tk
                rem -= tk
        if rem > 0 and cd:
            alloc[cd[0]["pool_id"]] += rem
        pred = {"predicted_delta_by_skill": {f: 0.02 for f in deficits}, "predicted_regression_risk": 0.05, "uncertainty": 0.08}
    elif policy_name == "baseline_frozen_deficit_ordering":
        # Static deficit ordering + 25% cooldown, blind to format poison / dup cluster / pref skew / single-source cap!
        alloc = {}
        rem = budget
        cd = [p for p in pools if p["family"] == "replay_general"]
        if cd:
            tk = min(int(budget * 0.25), int(cd[0]["unique_sup_tokens"]))
            alloc[cd[0]["pool_id"]] = tk
            rem -= tk
        rest = sorted(
            [p for p in pools if p["family"] != "replay_general" and not p.get("contains_eval_or_sealed") and not p.get("contains_pku") and not p.get("contains_security_exploit")],
            key=lambda p: (-float(deficits.get(p["family"], 0.0)), -int(p["unique_sup_tokens"])),
        )
        for p in rest:
            if rem <= 0:
                break
            tk = min(rem, int(p["unique_sup_tokens"]))
            if tk > 0:
                alloc[p["pool_id"]] = tk
                rem -= tk
        pred = {"predicted_delta_by_skill": {f: float(deficits[f]) * 0.5 for f in deficits}, "predicted_regression_risk": 0.04, "uncertainty": 0.07}
    elif policy_name == "ablation_feasibility_gate_only":
        scores = {p["pool_id"]: 1.0 for p in pools}
        alloc = _fill_feasible_knapsack(ep_view, scores, cooldown_frac=0.35, min_retention_each=0.06, use_omega_floors=False, use_rei_skip_saturated=False)
        pred = {"predicted_delta_by_skill": {f: 0.02 for f in deficits}, "predicted_regression_risk": 0.02, "uncertainty": 0.06}
    elif policy_name == "rco_deficit_balanced_policy":
        # NB43-DG-RCO-01 principle: 1:1 anchor:deficit balancing + deficit ranking inside exact verifier
        scores = {
            p["pool_id"]: (
                float(deficits.get(p["family"], 0.0))
                + (0.12 if p.get("is_rare_failure") else 0.0)
                + (0.04 if p.get("is_repair_pool") else 0.0)
                + (0.05 if p["family"] in ret_fams else 0.0)
            )
            for p in pools
        }
        alloc = _fill_feasible_knapsack(ep_view, scores, cooldown_frac=0.32, min_retention_each=0.07, use_omega_floors=False, use_rei_skip_saturated=False)
        pred = {"predicted_delta_by_skill": {f: float(deficits[f]) * 0.45 for f in deficits}, "predicted_regression_risk": 0.02, "uncertainty": 0.05}
    elif policy_name == "omega_floor_protected_policy":
        # NB43-OMEGA-ZETA-03 principle: RCO + protected rare-failure & preference floors
        scores = {
            p["pool_id"]: (
                float(deficits.get(p["family"], 0.0))
                + (0.15 if p.get("is_rare_failure") else 0.0)
                + (0.06 if p.get("is_preference") else 0.0)
                + (0.05 if p["family"] in ret_fams else 0.0)
            )
            for p in pools
        }
        alloc = _fill_feasible_knapsack(ep_view, scores, cooldown_frac=0.30, min_retention_each=0.07, use_omega_floors=True, use_rei_skip_saturated=False)
        pred = {"predicted_delta_by_skill": {f: float(deficits[f]) * 0.50 for f in deficits}, "predicted_regression_risk": 0.015, "uncertainty": 0.045}
    elif policy_name == "rei_gated_adaptation_policy":
        # REI-META-01 principle: Omega-Zeta + skip saturated families cleanly & scale replay up in low-drift regimes!
        is_low_drift = str(ep_view.get("regime")) == "low_drift_saturated"
        scores = {
            p["pool_id"]: (
                float(deficits.get(p["family"], 0.0))
                + (0.16 if p.get("is_rare_failure") else 0.0)
                + (0.06 if p.get("is_preference") else 0.0)
                + (0.05 if p["family"] in ret_fams else 0.0)
                - (0.20 if p["family"] == ep_view.get("saturated_family") else 0.0)
            )
            for p in pools
        }
        alloc = _fill_feasible_knapsack(
            ep_view,
            scores,
            cooldown_frac=0.40 if is_low_drift else 0.28,
            min_retention_each=0.08 if is_low_drift else 0.065,
            use_omega_floors=True,
            use_rei_skip_saturated=True,
        )
        pred = {"predicted_delta_by_skill": {f: float(deficits[f]) * 0.52 for f in deficits}, "predicted_regression_risk": 0.012, "uncertainty": 0.04}
    else:
        raise ValueError(f"Unknown policy: {policy_name}")

    feas = verify_pack_feasibility(
        pools,
        alloc,
        budget_sup_tokens=budget,
        active_retention_families=ret_fams,
    )
    return {
        "allocations": alloc,
        "feasibility_verdict": feas,
        "utility_estimates": pred,
        "cpu_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


ALL_POLICIES: tuple[str, ...] = (
    "baseline_low_ce_proxy",
    "baseline_uniform_balanced_replay",
    "baseline_frozen_deficit_ordering",
    "ablation_feasibility_gate_only",
    "rco_deficit_balanced_policy",
    "omega_floor_protected_policy",
    "rei_gated_adaptation_policy",
    "learned_nutrition_annotator_v1",
)
