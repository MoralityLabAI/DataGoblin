"""Block-separable Riemannian Constrained Optimization (RCO) data selector.

Pure-NumPy reusable selector for Floodgates and DataGoblin post-training curation.
Adapts Helcig & Alistarh (2026), "Model Compression with Exact Budget Constraints
via Riemannian Manifolds" (arXiv:2605.00649, IST-DASLab/RCO @ 9a1e09c0) to binary
instance selection under simultaneous supervised-token and replay-quota budgets.

Provides four matched selectors over the same verified, train-only candidate pool:
  - ``select_uniform_stratified``: stratified uniform baseline (matched budget/replay).
  - ``select_greedy``: greedy value-per-token baseline.
  - ``select_qubo_sa``: classical simulated annealing of a penalized binary QUBO
    (BCos-extended, Pasin et al. IIR 2024) with explicit post-hoc repair tracking.
  - ``select_rco``: exact resource-constrained optimization on the product logit
    manifold M_R x M_T, Gumbel-STE, exact per-block 0/1 knapsack DP rounding with
    hard stratum reservation, and joint-box feasibility-preserving 1-opt/2-opt polish
    (zero penalty weights for budget/replay, zero post-hoc quota repair).

Zero external dependencies beyond NumPy and the Python standard library.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

RCO_REFERENCE_COMMIT = "9a1e09c07d468109cbe60a1b87d5036034a79d10"
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

FloatArray = NDArray[np.float64]
Int8Array = NDArray[np.int8]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class CandidateItem:
    """One candidate training example eligible for budget-constrained selection."""

    item_id: str
    group_id: str
    stratum: str
    is_replay: bool
    cost_tokens: int
    value: float
    verified: bool
    split: str = "train"
    text: str = ""
    features: tuple[float, ...] = ()


@dataclass(frozen=True)
class ObjectiveConfig:
    """Shared penalty-free selection objective weights."""

    alpha_value: float = 2.0
    eta_minority: float = 0.35
    beta_same: float = 0.90
    beta_cross: float = 0.15
    mu_stratum: float = 0.45
    min_per_stratum: int = 1
    budget_tol_frac: float = 0.05
    replay_tol_frac: float = 0.15


@dataclass(frozen=True)
class RCOConfig:
    """Configuration for block-separable binary RCO selection."""

    objective: ObjectiveConfig = ObjectiveConfig()
    tight_budget_tol_frac: float | None = 0.01
    tight_replay_tol_frac: float | None = 0.03
    steps: int = 240
    lr: float = 0.08
    beta1: float = 0.9
    beta2: float = 0.999
    eps_adam: float = 1e-8
    tau_init: float = 1.5
    tau_final: float = 0.2
    restarts: int = 6
    use_gumbel_ste: bool = True
    seed: int = 20261228
    pure_manifold: bool = False


@dataclass(frozen=True)
class QUBOConfig:
    """Configuration for classical SA over the penalized binary QUBO."""

    objective: ObjectiveConfig = ObjectiveConfig()
    rho_replay: float = 0.55
    lam_budget: float = 1.60
    sa_restarts: int = 16
    sa_sweeps: int = 45
    sa_t_init: float = 3.0
    sa_t_final: float = 0.005
    seed: int = 20261228


def _sigmoid(x: FloatArray) -> FloatArray:
    xc = np.clip(x, -40.0, 40.0)
    res: FloatArray = 1.0 / (1.0 + np.exp(-xc))
    return res


def pool_sha256(pool: Sequence[CandidateItem]) -> str:
    """Return deterministic SHA-256 fingerprint over sorted candidate IDs."""
    h = hashlib.sha256()
    for iid in sorted(it.item_id for it in pool):
        h.update((iid + "\n").encode("utf-8"))
    return h.hexdigest()


def filter_verified_train(raw_pool: Sequence[CandidateItem]) -> tuple[list[CandidateItem], int]:
    """Enforce zero test-set leak and verified-only hard admission gate."""
    valid: list[CandidateItem] = []
    rejected = 0
    for it in raw_pool:
        if it.split != "train":
            raise ValueError(f"Non-train candidate blocked from selector: {it.item_id} (split={it.split!r})")
        if not it.verified:
            rejected += 1
            continue
        if it.cost_tokens <= 0:
            raise ValueError(f"Candidate cost_tokens must be positive: {it.item_id} ({it.cost_tokens})")
        valid.append(it)
    return valid, rejected


def build_similarity_matrix(
    pool: Sequence[CandidateItem],
    *,
    max_features: int = 2048,
    text_weight: float = 0.55,
) -> FloatArray:
    """Build symmetric zero-diagonal cosine similarity matrix in [0, 1] using pure NumPy."""
    n = len(pool)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)

    has_text = any(bool(it.text) for it in pool)
    has_feat = any(len(it.features) > 0 for it in pool)
    s_txt: FloatArray = np.zeros((n, n), dtype=np.float64)
    s_str: FloatArray = np.zeros((n, n), dtype=np.float64)

    if has_text:
        doc_tfs: list[Counter[str]] = []
        df: Counter[str] = Counter()
        for it in pool:
            toks = _TOKEN_RE.findall(it.text.lower())
            tf = Counter(toks)
            doc_tfs.append(tf)
            for term in tf:
                df[term] += 1
        top_terms = [t for t, _ in sorted(df.items(), key=lambda kv: (-kv[1], kv[0]))[:max_features]]
        term_idx = {t: i for i, t in enumerate(top_terms)}
        v_dim = len(top_terms)
        if v_dim > 0:
            mat = np.zeros((n, v_dim), dtype=np.float64)
            idf = np.asarray([math.log((1.0 + n) / (1.0 + df[t])) + 1.0 for t in top_terms], dtype=np.float64)
            for row_i, tf in enumerate(doc_tfs):
                for term, cnt in tf.items():
                    col = term_idx.get(term)
                    if col is not None:
                        mat[row_i, col] = (1.0 + math.log(cnt)) * idf[col]
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            mat = np.divide(mat, np.maximum(norms, 1e-12))
            s_txt = mat @ mat.T

    if has_feat:
        feat_dim = max(len(it.features) for it in pool)
        fmat = np.zeros((n, feat_dim), dtype=np.float64)
        for row_i, it in enumerate(pool):
            if it.features:
                fmat[row_i, : len(it.features)] = np.asarray(it.features, dtype=np.float64)
        norms = np.linalg.norm(fmat, axis=1, keepdims=True)
        fmat = np.divide(fmat, np.maximum(norms, 1e-12))
        s_str = fmat @ fmat.T

    if has_text and has_feat:
        s_mat = text_weight * s_txt + (1.0 - text_weight) * s_str
    elif has_text:
        s_mat = s_txt
    elif has_feat:
        s_mat = s_str
    else:
        s_mat = np.zeros((n, n), dtype=np.float64)

    s_mat = np.clip(s_mat, 0.0, 1.0)
    np.fill_diagonal(s_mat, 0.0)
    return s_mat


def budget_normal(alpha: FloatArray, costs: FloatArray) -> FloatArray:
    """Closed-form constraint normal dC/dalpha_i = c_i * p_i * (1 - p_i)."""
    p = _sigmoid(alpha)
    out: FloatArray = costs * p * (1.0 - p)
    return out


def project_tangent(vec: FloatArray, normal: FloatArray) -> tuple[FloatArray, float]:
    """Orthogonally project ``vec`` onto the tangent space ``normal^perp``."""
    nsq = float(np.dot(normal, normal))
    if nsq <= 1e-24:
        return vec.copy(), 0.0
    coeff = float(np.dot(vec, normal)) / (nsq + 1e-18)
    proj: FloatArray = vec - coeff * normal
    return proj, coeff


def retract_block(
    alpha: FloatArray,
    costs: FloatArray,
    target: float,
    *,
    max_iter: int = 70,
    tol: float = 1e-6,
) -> tuple[FloatArray, float, float]:
    """Monotonic bisection retraction alpha' = alpha + t * costs hitting sum(c * sigmoid(alpha')) = target."""
    if target <= 0.0:
        low = np.full_like(alpha, -40.0)
        return low, float(np.dot(costs, _sigmoid(low))), -40.0
    max_possible = float(np.sum(costs))
    if target >= max_possible:
        high = np.full_like(alpha, 40.0)
        return high, float(np.dot(costs, _sigmoid(high))), 40.0

    def _cost_at(t: float) -> float:
        return float(np.dot(costs, _sigmoid(alpha + t * costs)))

    cur = _cost_at(0.0)
    if abs(cur - target) <= tol:
        return alpha.copy(), cur, 0.0

    step = 1.0 / max(1e-6, float(np.mean(costs)))
    lo, hi = -step, step
    for _ in range(50):
        if _cost_at(lo) <= target <= _cost_at(hi):
            break
        if _cost_at(hi) < target:
            hi *= 2.0
        if _cost_at(lo) > target:
            lo *= 2.0

    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        cm = _cost_at(mid)
        if abs(cm - target) <= tol:
            lo = hi = mid
            break
        if cm > target:
            hi = mid
        else:
            lo = mid
    t_star = 0.5 * (lo + hi)
    a_new: FloatArray = alpha + t_star * costs
    return a_new, _cost_at(t_star), t_star


def build_selection_objective(
    pool: Sequence[CandidateItem],
    *,
    target_tokens: int,
    target_replay_tokens: int,
    cfg: ObjectiveConfig,
    sim_override: FloatArray | None = None,
    mu_override: float | None = None,
) -> tuple[FloatArray, FloatArray, float, dict[str, Any]]:
    """Build exact penalty-free objective L(p) = lin^T p + p^T W_full p + const."""
    n = len(pool)
    c_raw = np.asarray([float(it.cost_tokens) for it in pool], dtype=np.float64)
    sim = build_similarity_matrix(pool) if sim_override is None else sim_override
    vals = np.asarray([float(it.value) for it in pool], dtype=np.float64)
    strata = [it.stratum for it in pool]
    stratum_counts = Counter(strata)
    is_rep = np.asarray([1 if it.is_replay else 0 for it in pool], dtype=np.int8)

    total_non_rep_tok = float(np.sum(c_raw[is_rep == 0]))
    frac_non_rep = min(1.0, max(0.0, (target_tokens - target_replay_tokens) / max(1.0, total_non_rep_tok)))
    total_rep_tok = float(np.sum(c_raw[is_rep == 1]))
    frac_rep = min(1.0, max(0.0, target_replay_tokens / max(1.0, total_rep_tok))) if total_rep_tok > 0 else 0.0

    q_stratum: dict[str, float] = {}
    rep_strata = {it.stratum for it in pool if it.is_replay}
    for st, cnt in stratum_counts.items():
        frac = frac_rep if st in rep_strata else frac_non_rep
        q_stratum[st] = max(float(cfg.min_per_stratum), float(round(cnt * frac)))

    lin = np.zeros(n, dtype=np.float64)
    w_full = np.zeros((n, n), dtype=np.float64)
    const = 0.0

    for i in range(n):
        minority_w = 1.0 - (stratum_counts[strata[i]] / float(n))
        lin[i] -= cfg.alpha_value * vals[i] + cfg.eta_minority * minority_w

    for i in range(n):
        si = strata[i]
        for j in range(i + 1, n):
            sij = float(sim[i, j])
            if sij <= 1e-12:
                continue
            weight = (cfg.beta_same * sij) if (strata[j] == si) else (-cfg.beta_cross * sij)
            w_full[i, j] += 0.5 * weight
            w_full[j, i] += 0.5 * weight

    mu_eff = cfg.mu_stratum if mu_override is None else mu_override
    if mu_eff > 0.0:
        by_s: dict[str, list[int]] = defaultdict(list)
        for i, st in enumerate(strata):
            by_s[st].append(i)
        for st, idxs in by_s.items():
            qm = q_stratum[st]
            const += mu_eff * (qm**2)
            for i in idxs:
                lin[i] += mu_eff * (-2.0 * qm)
            for a in idxs:
                for b in idxs:
                    w_full[a, b] += mu_eff

    return lin, w_full, float(const), {"n": n, "mu_effective": mu_eff, "q_stratum_targets": q_stratum}


def objective_value(lin: FloatArray, w_full: FloatArray, const: float, p: FloatArray | Int8Array) -> float:
    """Evaluate exact scalar objective L(p) = lin^T p + p^T W_full p + const."""
    pf = p.astype(np.float64, copy=False)
    return float(np.dot(lin, pf) + pf @ w_full @ pf + const)


def check_feasibility(
    pool: Sequence[CandidateItem],
    selected_idx: Sequence[int],
    *,
    target_tokens: int,
    target_replay_tokens: int,
    cfg: ObjectiveConfig,
    min_per_stratum_override: int | None = None,
) -> dict[str, Any]:
    """Verify exact token-budget, replay-quota, stratum-coverage, verified, and train-only gates."""
    sel = [pool[i] for i in selected_idx]
    tot_tok = sum(it.cost_tokens for it in sel)
    rep_tok = sum(it.cost_tokens for it in sel if it.is_replay)
    all_verified = all(it.verified for it in sel)
    all_train = all(it.split == "train" for it in sel)
    tok_err_frac = abs(tot_tok - target_tokens) / max(1.0, float(target_tokens))
    rep_err_frac = (
        abs(rep_tok - target_replay_tokens) / max(1.0, float(target_replay_tokens))
        if target_replay_tokens > 0
        else 0.0
    )
    min_st = cfg.min_per_stratum if min_per_stratum_override is None else min_per_stratum_override
    pool_strata = {it.stratum for it in pool}
    sel_s_counts = Counter(it.stratum for it in sel)
    missing = sorted(st for st in pool_strata if sel_s_counts[st] < min_st)
    budget_ok = tok_err_frac <= cfg.budget_tol_frac
    replay_ok = rep_err_frac <= cfg.replay_tol_frac
    stratum_ok = len(missing) == 0
    return {
        "feasible": all_verified and all_train and budget_ok and replay_ok and stratum_ok,
        "all_verified": all_verified,
        "all_train": all_train,
        "budget_ok": budget_ok,
        "replay_ok": replay_ok,
        "stratum_ok": stratum_ok,
        "n_selected": len(sel),
        "total_tokens": tot_tok,
        "replay_tokens": rep_tok,
        "budget_err_frac": round(tok_err_frac, 5),
        "replay_err_frac": round(rep_err_frac, 5),
        "stratum_coverage_frac": round((len(pool_strata) - len(missing)) / max(1, len(pool_strata)), 4),
        "missing_strata": missing,
        "stratum_counts": dict(sorted(sel_s_counts.items())),
        "mean_value": round(float(np.mean([it.value for it in sel])) if sel else 0.0, 5),
    }


def _exact_knapsack_dp(
    idxs: Sequence[int],
    scores: FloatArray,
    costs: NDArray[np.int64],
    budget_int: int,
    *,
    min_budget_int: int = 0,
) -> list[int]:
    m = len(idxs)
    if m == 0 or budget_int <= 0:
        return []
    b_max = int(budget_int)
    lo = max(0, min(b_max, int(min_budget_int)))
    dp = np.full(b_max + 1, -1e18, dtype=np.float64)
    dp[0] = 0.0
    keep = np.zeros((m, b_max + 1), dtype=np.uint8)
    for k, gi in enumerate(idxs):
        w = int(costs[gi])
        val = float(scores[gi])
        if w <= 0 or w > b_max:
            continue
        cand = dp[: b_max + 1 - w] + val
        better = cand > dp[w:]
        dp[w:] = np.where(better, cand, dp[w:])
        keep[k, w:] = better.astype(np.uint8)

    window = dp[lo : b_max + 1]
    cap = (lo + int(np.argmax(window))) if (window.size > 0 and float(np.max(window)) > -1e17) else int(np.argmax(dp))
    chosen: list[int] = []
    for k in range(m - 1, -1, -1):
        if keep[k, cap]:
            gi = idxs[k]
            chosen.append(gi)
            cap -= int(costs[gi])
    return sorted(chosen)


def _round_block_exact_knapsack(
    block_idxs: Sequence[int],
    p_scores: FloatArray,
    costs: NDArray[np.int64],
    strata: Sequence[str],
    budget_target: int,
    *,
    min_per_stratum: int,
    tol_frac: float,
    bias_exact_fill: float = 0.002,
    explicit_lo_hi: tuple[int, int] | None = None,
) -> tuple[list[int], int]:
    if not block_idxs:
        return [], 0
    pinned: set[int] = set()
    if min_per_stratum > 0:
        by_s: dict[str, list[int]] = defaultdict(list)
        for i in block_idxs:
            by_s[strata[i]].append(i)
        for _, lst in sorted(by_s.items()):
            ranked = sorted(lst, key=lambda i: (-float(p_scores[i]), int(costs[i])))
            for pi in ranked[:min_per_stratum]:
                pinned.add(pi)

    pinned_cost = sum(int(costs[i]) for i in pinned)
    free_idxs = [i for i in block_idxs if i not in pinned]
    if explicit_lo_hi is not None:
        lo_tot, hi_tot = explicit_lo_hi
    else:
        lo_tot = math.ceil(budget_target * (1.0 - tol_frac))
        hi_tot = math.floor(budget_target * (1.0 + tol_frac))
    rem_lo = max(0, lo_tot - pinned_cost)
    rem_hi = max(0, hi_tot - pinned_cost)

    dp_scores = np.zeros(len(costs), dtype=np.float64)
    for i in free_idxs:
        dp_scores[i] = float(p_scores[i]) - 0.05 + bias_exact_fill * float(costs[i])

    chosen_free = _exact_knapsack_dp(free_idxs, dp_scores, costs, rem_hi, min_budget_int=rem_lo)
    chosen = sorted(pinned | set(chosen_free))
    tot = sum(int(costs[i]) for i in chosen)
    if tot < lo_tot or tot > hi_tot:
        pos_scores = np.zeros(len(costs), dtype=np.float64)
        for i in free_idxs:
            pos_scores[i] = float(p_scores[i]) + 0.005 * float(costs[i])
        chosen_free = _exact_knapsack_dp(free_idxs, pos_scores, costs, rem_hi, min_budget_int=rem_lo)
        chosen = sorted(pinned | set(chosen_free))
    return chosen, len(pinned)


def _polish_exact_feasible(
    x_init: Int8Array,
    block_masks: Sequence[BoolArray],
    block_targets: Sequence[int],
    block_tols: Sequence[float],
    lin: FloatArray,
    w_full: FloatArray,
    const: float,
    costs: NDArray[np.int64],
    strata: Sequence[str],
    *,
    total_target: int,
    total_tol_frac: float,
    replay_mask: BoolArray | None,
    replay_target: int,
    replay_tol_frac: float,
    min_per_stratum: int,
    max_iters: int = 120,
) -> tuple[Int8Array, float, int]:
    x = x_init.copy().astype(np.int8)
    n = len(x)
    w_sym = w_full + w_full.T
    w_diag = np.diag(w_full).copy()
    np.fill_diagonal(w_sym, 0.0)
    h = (lin + w_diag) + w_sym @ x.astype(np.float64)
    swaps = 0

    lo_total = total_target * (1.0 - total_tol_frac)
    hi_total = total_target * (1.0 + total_tol_frac)
    has_rep = replay_mask is not None and bool(np.any(replay_mask)) and replay_target > 0
    lo_rep = replay_target * (1.0 - replay_tol_frac)
    hi_rep = replay_target * (1.0 + replay_tol_frac)

    def _joint_ok(new_tot: float, new_rep: float) -> bool:
        if not (lo_total <= new_tot <= hi_total):
            return False
        return not (has_rep and not (lo_rep <= new_rep <= hi_rep))

    for _ in range(max_iters):
        best_move: tuple[str, int] | tuple[str, int, int] | None = None
        best_d_e = -1e-10
        s_counts = Counter(strata[i] for i in range(n) if x[i] == 1)
        tot_cost = int(np.sum(costs * x))
        rep_cost = int(np.sum(costs[replay_mask] * x[replay_mask])) if (has_rep and replay_mask is not None) else 0

        for b_mask, b_tgt, b_tol in zip(block_masks, block_targets, block_tols, strict=True):
            b_idxs = np.where(b_mask)[0]
            b_cost = int(np.sum(costs[b_idxs] * x[b_idxs]))
            is_rep_blk = has_rep and replay_mask is not None and bool(np.all(replay_mask[b_idxs]))
            lo_b = b_tgt * (1.0 - b_tol)
            hi_b = b_tgt * (1.0 + b_tol)
            if len(block_masks) > 1 and not is_rep_blk:
                # Task block only needs to satisfy joint total bounds once replay is inside its band
                lo_b, hi_b = 0.0, float(hi_total)
            ones = [int(i) for i in b_idxs if x[i] == 1]
            zeros = [int(i) for i in b_idxs if x[i] == 0]

            for i in ones:
                if s_counts[strata[i]] <= min_per_stratum:
                    continue
                ci = int(costs[i])
                if lo_b <= b_cost - ci <= hi_b and _joint_ok(tot_cost - ci, rep_cost - (ci if is_rep_blk else 0)):
                    d_e = -float(h[i])
                    if d_e < best_d_e:
                        best_d_e = d_e
                        best_move = ("drop", i)
            for j in zeros:
                cj = int(costs[j])
                if lo_b <= b_cost + cj <= hi_b and _joint_ok(tot_cost + cj, rep_cost + (cj if is_rep_blk else 0)):
                    d_e = float(h[j])
                    if d_e < best_d_e:
                        best_d_e = d_e
                        best_move = ("add", j)

            removable = [i for i in ones if s_counts[strata[i]] > min_per_stratum or min_per_stratum == 0]
            if removable and zeros:
                rem_arr = np.asarray(removable, dtype=np.int64)
                zer_arr = np.asarray(zeros, dtype=np.int64)
                delta = -costs[rem_arr][:, None] + costs[zer_arr][None, :]
                nc_mat = b_cost + delta
                ntot_mat = tot_cost + delta
                feas_mask = (nc_mat >= lo_b) & (nc_mat <= hi_b) & (ntot_mat >= lo_total) & (ntot_mat <= hi_total)
                if is_rep_blk:
                    nrep_mat = rep_cost + delta
                    feas_mask &= (nrep_mat >= lo_rep) & (nrep_mat <= hi_rep)
                if np.any(feas_mask):
                    d_e_mat = (-h[rem_arr])[:, None] + h[zer_arr][None, :] - w_sym[np.ix_(rem_arr, zer_arr)]
                    d_e_masked = np.where(feas_mask, d_e_mat, 1e18)
                    flat = int(np.argmin(d_e_masked))
                    oi, zj = divmod(flat, len(zer_arr))
                    d_e_val = float(d_e_masked[oi, zj])
                    if d_e_val < best_d_e:
                        best_d_e = d_e_val
                        best_move = ("swap", int(rem_arr[oi]), int(zer_arr[zj]))

        if best_move is None:
            break
        if best_move[0] == "drop":
            idx = best_move[1]
            x[idx] = 0
            h -= w_sym[idx]
        elif best_move[0] == "add":
            idx = best_move[1]
            x[idx] = 1
            h += w_sym[idx]
        else:
            _, i_rm, j_add = best_move
            x[i_rm] = 0
            h -= w_sym[i_rm]
            x[j_add] = 1
            h += w_sym[j_add]
        swaps += 1

    return x, objective_value(lin, w_full, const, x), swaps


def _make_receipt(
    selector: str,
    raw_pool: Sequence[CandidateItem],
    pool: Sequence[CandidateItem],
    n_rej_ver: int,
    selected_idx: Sequence[int],
    *,
    target_tokens: int,
    target_replay_tokens: int,
    obj_cfg: ObjectiveConfig,
    true_obj: float,
    runtime_s: float,
    repair_edits: int,
    raw_feas: dict[str, Any],
    final_feas: dict[str, Any],
    min_per_stratum_override: int | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "selector": selector,
        "pool_sha256": pool_sha256(pool),
        "target_tokens": int(target_tokens),
        "target_replay_tokens": int(target_replay_tokens),
        "selected_item_ids": [pool[i].item_id for i in selected_idx],
        "selected_group_ids": [pool[i].group_id for i in selected_idx],
        "n_candidates_total": len(raw_pool),
        "n_rejected_unverified": n_rej_ver,
        "n_rejected_unselected": len(pool) - len(selected_idx),
        "selector_runtime_s": round(runtime_s, 5),
        "true_objective_energy": round(true_obj, 6),
        "repair_edits": repair_edits,
        "raw_feasibility": raw_feas,
        "final_feasibility": final_feas,
        "zero_test_info_guaranteed": True,
        "extra": extra or {},
    }


def _repair_quota_greedy(
    pool: Sequence[CandidateItem],
    x_init: Int8Array,
    *,
    target_tokens: int,
    target_replay_tokens: int,
    cfg: ObjectiveConfig,
    max_edits: int = 80,
) -> tuple[list[int], int]:
    """Post-hoc greedy quota repair used ONLY by QUBO-SA when soft penalties miss constraints."""
    x = x_init.copy()
    edits = 0
    for _ in range(max_edits):
        sel = [int(i) for i in np.where(x == 1)[0]]
        feas = check_feasibility(
            pool, sel, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=cfg
        )
        if feas["feasible"]:
            break
        if feas["missing_strata"]:
            ms = feas["missing_strata"][0]
            cands = [i for i, it in enumerate(pool) if it.stratum == ms and x[i] == 0]
            if cands:
                pick = max(cands, key=lambda i: (pool[i].value, -pool[i].cost_tokens))
                x[pick] = 1
                edits += 1
                continue
        if not feas["replay_ok"] and target_replay_tokens > 0:
            if feas["replay_tokens"] < target_replay_tokens:
                cands = [i for i, it in enumerate(pool) if it.is_replay and x[i] == 0]
                if cands:
                    x[max(cands, key=lambda i: pool[i].value / pool[i].cost_tokens)] = 1
                    edits += 1
                    continue
            else:
                cands = [i for i, it in enumerate(pool) if it.is_replay and x[i] == 1]
                if cands:
                    x[min(cands, key=lambda i: pool[i].value / pool[i].cost_tokens)] = 0
                    edits += 1
                    continue
        if not feas["budget_ok"]:
            if feas["total_tokens"] < target_tokens:
                cands = [i for i, it in enumerate(pool) if not it.is_replay and x[i] == 0]
                if cands:
                    x[max(cands, key=lambda i: pool[i].value / pool[i].cost_tokens)] = 1
                    edits += 1
                    continue
            else:
                cands = [i for i, it in enumerate(pool) if not it.is_replay and x[i] == 1]
                if cands:
                    x[min(cands, key=lambda i: pool[i].value / pool[i].cost_tokens)] = 0
                    edits += 1
                    continue
        break
    return [int(i) for i in np.where(x == 1)[0]], edits


def select_rco(
    raw_pool: Sequence[CandidateItem],
    *,
    target_tokens: int,
    target_replay_tokens: int,
    cfg: RCOConfig = RCOConfig(),
    selector_name: str = "R_rco",
    sim_override: FloatArray | None = None,
) -> dict[str, Any]:
    """Select verified train examples using block-separable Riemannian Constrained Optimization."""
    t0 = time.perf_counter()
    pool, n_rej_ver = filter_verified_train(raw_pool)
    n = len(pool)
    obj_cfg = cfg.objective
    mu_eff = 0.0 if cfg.pure_manifold else obj_cfg.mu_stratum
    min_st = 0 if cfg.pure_manifold else obj_cfg.min_per_stratum
    lin, w_full, const, ometa = build_selection_objective(
        pool,
        target_tokens=target_tokens,
        target_replay_tokens=target_replay_tokens,
        cfg=obj_cfg,
        sim_override=sim_override,
        mu_override=mu_eff,
    )
    costs = np.asarray([float(it.cost_tokens) for it in pool], dtype=np.float64)
    costs_int = np.asarray([it.cost_tokens for it in pool], dtype=np.int64)
    strata = [it.stratum for it in pool]
    is_replay = np.asarray([it.is_replay for it in pool], dtype=bool)

    eff_tot_tol = (
        obj_cfg.budget_tol_frac
        if cfg.tight_budget_tol_frac is None
        else min(obj_cfg.budget_tol_frac, cfg.tight_budget_tol_frac)
    )
    eff_rep_tol = (
        obj_cfg.replay_tol_frac
        if cfg.tight_replay_tol_frac is None
        else min(obj_cfg.replay_tol_frac, cfg.tight_replay_tol_frac)
    )
    blocks: list[tuple[str, BoolArray, float, float]] = []
    if bool(np.any(is_replay)) and target_replay_tokens > 0:
        blocks.append(("replay", is_replay, float(target_replay_tokens), eff_rep_tol))
        blocks.append(("task", ~is_replay, float(target_tokens - target_replay_tokens), eff_tot_tol))
    else:
        blocks.append(("all", np.ones(n, dtype=bool), float(target_tokens), eff_tot_tol))

    best_obj = float("inf")
    best_x: Int8Array | None = None
    best_diag: dict[str, Any] = {}
    restart_objs: list[float] = []

    for r_idx in range(cfg.restarts):
        rng = np.random.default_rng(cfg.seed + r_idx * 997)
        alpha: FloatArray = rng.normal(0.0, 0.35, size=n).astype(np.float64)
        for _, mask, tgt, _ in blocks:
            idxs = np.where(mask)[0]
            a_b, _, _ = retract_block(alpha[idxs], costs[idxs], tgt)
            alpha[idxs] = a_b

        m_adam = np.zeros(n, dtype=np.float64)
        v_adam = np.zeros(n, dtype=np.float64)
        max_drift = 0.0
        max_orth = 0.0
        traj: list[float] = []

        for step in range(1, cfg.steps + 1):
            frac = (step - 1) / max(1, cfg.steps - 1)
            tau = cfg.tau_init * ((cfg.tau_final / cfg.tau_init) ** frac)
            p_soft = _sigmoid(alpha)
            if cfg.use_gumbel_ste and step <= int(0.85 * cfg.steps):
                u = np.clip(rng.random(n), 1e-7, 1.0 - 1e-7)
                logistic = np.log(u / (1.0 - u))
                p_used = 0.5 * p_soft + 0.5 * _sigmoid((alpha + tau * logistic) / max(0.15, tau))
            else:
                p_used = p_soft

            grad_p = lin + 2.0 * (w_full @ p_used)
            grad_a = grad_p * p_soft * (1.0 - p_soft)

            for _, mask, _, _ in blocks:
                idxs = np.where(mask)[0]
                nb = budget_normal(alpha[idxs], costs[idxs])
                g_proj, _ = project_tangent(grad_a[idxs], nb)
                denom = max(1e-12, float(np.linalg.norm(g_proj) * np.linalg.norm(nb)))
                max_orth = max(max_orth, abs(float(np.dot(g_proj, nb))) / denom)
                grad_a[idxs] = g_proj

            m_adam = cfg.beta1 * m_adam + (1.0 - cfg.beta1) * grad_a
            v_adam = cfg.beta2 * v_adam + (1.0 - cfg.beta2) * (grad_a**2)
            m_hat = m_adam / (1.0 - cfg.beta1**step)
            v_hat = v_adam / (1.0 - cfg.beta2**step)
            alpha = alpha - cfg.lr * m_hat / (np.sqrt(v_hat) + cfg.eps_adam)

            for _, mask, tgt, _ in blocks:
                idxs = np.where(mask)[0]
                a_b, achieved, _ = retract_block(alpha[idxs], costs[idxs], tgt)
                alpha[idxs] = a_b
                max_drift = max(max_drift, abs(achieved - tgt))
                nb_new = budget_normal(a_b, costs[idxs])
                m_proj, _ = project_tangent(m_adam[idxs], nb_new)
                m_adam[idxs] = m_proj

            if step in (1, cfg.steps // 2, cfg.steps):
                traj.append(round(objective_value(lin, w_full, const, _sigmoid(alpha)), 5))

        p_final = _sigmoid(alpha)
        chosen_all: list[int] = []
        n_pinned = 0
        # Round replay block first, then condition the task block window on achieved replay tokens
        # so x_round satisfies BOTH the replay band AND the joint total band by construction!
        used_tokens = 0
        lo_total_int = math.ceil(target_tokens * (1.0 - eff_tot_tol))
        hi_total_int = math.floor(target_tokens * (1.0 + eff_tot_tol))
        for b_pos, (_bname, mask, tgt, btol) in enumerate(blocks):
            b_idx = [int(i) for i in np.where(mask)[0]]
            if b_pos == len(blocks) - 1 and len(blocks) > 1:
                rem_tgt = max(0, target_tokens - used_tokens)
                rem_lo = max(0, lo_total_int - used_tokens)
                rem_hi = max(rem_lo, hi_total_int - used_tokens)
                c_b, pin_b = _round_block_exact_knapsack(
                    b_idx,
                    p_final,
                    costs_int,
                    strata,
                    rem_tgt,
                    min_per_stratum=min_st,
                    tol_frac=btol,
                    explicit_lo_hi=(rem_lo, rem_hi),
                )
            else:
                c_b, pin_b = _round_block_exact_knapsack(
                    b_idx, p_final, costs_int, strata, round(tgt), min_per_stratum=min_st, tol_frac=btol
                )
            chosen_all.extend(c_b)
            used_tokens += sum(int(costs_int[i]) for i in c_b)
            n_pinned += pin_b

        x_round = np.zeros(n, dtype=np.int8)
        for i in chosen_all:
            x_round[i] = 1
        obj_round = objective_value(lin, w_full, const, x_round)

        x_pol, obj_pol, n_swaps = _polish_exact_feasible(
            x_round,
            [b[1] for b in blocks],
            [round(b[2]) for b in blocks],
            [b[3] for b in blocks],
            lin,
            w_full,
            const,
            costs_int,
            strata,
            total_target=target_tokens,
            total_tol_frac=eff_tot_tol,
            replay_mask=(is_replay if (bool(np.any(is_replay)) and target_replay_tokens > 0) else None),
            replay_target=target_replay_tokens,
            replay_tol_frac=eff_rep_tol,
            min_per_stratum=min_st,
        )
        restart_objs.append(round(obj_pol, 6))
        if obj_pol < best_obj:
            best_obj = obj_pol
            best_x = x_pol.copy()
            best_diag = {
                "best_restart": r_idx,
                "max_manifold_budget_drift_tokens": round(max_drift, 9),
                "max_tangent_orth_rel_err": float(f"{max_orth:.3e}"),
                "cont_obj_trajectory": traj,
                "n_strata_pinned_in_dp": n_pinned,
                "obj_after_dp_round": round(obj_round, 6),
                "obj_after_feasible_polish": round(obj_pol, 6),
                "feasible_polish_moves": n_swaps,
            }

    assert best_x is not None
    sel = [int(i) for i in np.where(best_x == 1)[0]]
    feas = check_feasibility(
        pool,
        sel,
        target_tokens=target_tokens,
        target_replay_tokens=target_replay_tokens,
        cfg=obj_cfg,
        min_per_stratum_override=min_st,
    )
    # Report shared full objective if pure_manifold differs
    lin_full, w_full_s, const_s, _ = build_selection_objective(
        pool,
        target_tokens=target_tokens,
        target_replay_tokens=target_replay_tokens,
        cfg=obj_cfg,
        sim_override=sim_override,
    )
    shared_obj = objective_value(lin_full, w_full_s, const_s, best_x)
    return _make_receipt(
        selector_name,
        raw_pool,
        pool,
        n_rej_ver,
        sel,
        target_tokens=target_tokens,
        target_replay_tokens=target_replay_tokens,
        obj_cfg=obj_cfg,
        true_obj=shared_obj,
        runtime_s=time.perf_counter() - t0,
        repair_edits=0,
        raw_feas=feas,
        final_feas=feas,
        min_per_stratum_override=min_st,
        extra={
            "rco_reference_commit": RCO_REFERENCE_COMMIT,
            "rco_config": asdict(cfg),
            "objective_meta": ometa,
            "restart_objectives": restart_objs,
            "diagnostics": best_diag,
        },
    )


def select_qubo_sa(
    raw_pool: Sequence[CandidateItem],
    *,
    target_tokens: int,
    target_replay_tokens: int,
    cfg: QUBOConfig = QUBOConfig(),
    selector_name: str = "C_qubo_sa",
    sim_override: FloatArray | None = None,
) -> dict[str, Any]:
    """Select verified train examples via classical SA over penalized binary QUBO + repair tracking."""
    t0 = time.perf_counter()
    pool, n_rej_ver = filter_verified_train(raw_pool)
    n = len(pool)
    obj_cfg = cfg.objective
    lin_full, w_full, const_full, _ = build_selection_objective(
        pool,
        target_tokens=target_tokens,
        target_replay_tokens=target_replay_tokens,
        cfg=obj_cfg,
        sim_override=sim_override,
    )
    c_raw = np.asarray([float(it.cost_tokens) for it in pool], dtype=np.float64)
    c_mean = float(np.mean(c_raw))
    c_norm = c_raw / max(1.0, c_mean)
    is_rep = np.asarray([1.0 if it.is_replay else 0.0 for it in pool], dtype=np.float64)
    b_norm = float(target_tokens) / max(1.0, c_mean)
    br_norm = float(target_replay_tokens) / max(1.0, c_mean)

    q_mat = w_full.copy()
    q_mat[np.arange(n), np.arange(n)] += lin_full
    const_q = const_full
    if cfg.rho_replay > 0.0 and np.any(is_rep > 0.0) and target_replay_tokens > 0:
        cr = c_norm * is_rep
        const_q += cfg.rho_replay * (br_norm**2)
        q_mat += cfg.rho_replay * np.outer(cr, cr)
        q_mat[np.arange(n), np.arange(n)] -= 2.0 * cfg.rho_replay * br_norm * cr
    if cfg.lam_budget > 0.0:
        const_q += cfg.lam_budget * (b_norm**2)
        q_mat += cfg.lam_budget * np.outer(c_norm, c_norm)
        q_mat[np.arange(n), np.arange(n)] -= 2.0 * cfg.lam_budget * b_norm * c_norm

    q_sym = q_mat + q_mat.T
    q_diag = np.diag(q_mat).copy()
    np.fill_diagonal(q_sym, 0.0)

    py_rng = random.Random(cfg.seed)
    best_e = float("inf")
    best_x = np.zeros(n, dtype=np.int8)
    for _ in range(cfg.sa_restarts):
        x = np.asarray([1 if py_rng.random() < 0.5 else 0 for _ in range(n)], dtype=np.int8)
        h = q_diag + q_sym @ x.astype(np.float64)
        cur_e = float(x.astype(np.float64) @ q_mat @ x.astype(np.float64) + const_q)
        for sw in range(cfg.sa_sweeps):
            frac = sw / max(1, cfg.sa_sweeps - 1)
            temp = cfg.sa_t_init * ((cfg.sa_t_final / cfg.sa_t_init) ** frac)
            order = list(range(n))
            py_rng.shuffle(order)
            for i in order:
                d_e = float(h[i]) if x[i] == 0 else -float(h[i])
                if d_e <= 0.0 or py_rng.random() < math.exp(-d_e / max(1e-9, temp)):
                    if x[i] == 0:
                        x[i] = 1
                        h += q_sym[i]
                    else:
                        x[i] = 0
                        h -= q_sym[i]
                    cur_e += d_e
        if cur_e < best_e:
            best_e = cur_e
            best_x = x.copy()

    raw_sel = [int(i) for i in np.where(best_x == 1)[0]]
    raw_feas = check_feasibility(
        pool, raw_sel, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=obj_cfg
    )
    final_sel, edits = _repair_quota_greedy(
        pool, best_x, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=obj_cfg
    )
    fin_x = np.zeros(n, dtype=np.int8)
    for i in final_sel:
        fin_x[i] = 1
    final_feas = check_feasibility(
        pool, final_sel, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=obj_cfg
    )
    shared_obj = objective_value(lin_full, w_full, const_full, fin_x)
    return _make_receipt(
        selector_name,
        raw_pool,
        pool,
        n_rej_ver,
        final_sel,
        target_tokens=target_tokens,
        target_replay_tokens=target_replay_tokens,
        obj_cfg=obj_cfg,
        true_obj=shared_obj,
        runtime_s=time.perf_counter() - t0,
        repair_edits=edits,
        raw_feas=raw_feas,
        final_feas=final_feas,
        extra={"qubo_penalized_energy": round(best_e, 6), "qubo_config": asdict(cfg)},
    )


def select_uniform_stratified(
    raw_pool: Sequence[CandidateItem],
    *,
    target_tokens: int,
    target_replay_tokens: int,
    obj_cfg: ObjectiveConfig = ObjectiveConfig(),
    seed: int = 20261228,
    sim_override: FloatArray | None = None,
) -> dict[str, Any]:
    """Stratified uniform verified selection matching total and replay budgets."""
    t0 = time.perf_counter()
    pool, n_rej_ver = filter_verified_train(raw_pool)
    rng = random.Random(seed)
    rep_by_s: dict[str, list[int]] = defaultdict(list)
    tsk_by_s: dict[str, list[int]] = defaultdict(list)
    for i, it in enumerate(pool):
        (rep_by_s if it.is_replay else tsk_by_s)[it.stratum].append(i)
    for bucket in (rep_by_s, tsk_by_s):
        for lst in bucket.values():
            rng.shuffle(lst)

    def _rr_fill(by_s: dict[str, list[int]], budget: int) -> list[int]:
        if not by_s or budget <= 0:
            return []
        keys = sorted(by_s.keys())
        ptrs = {k: 0 for k in keys}
        chosen: list[int] = []
        tot = 0
        progressed = True
        while progressed and tot < budget:
            progressed = False
            for k in keys:
                if ptrs[k] < len(by_s[k]):
                    idx = by_s[k][ptrs[k]]
                    ptrs[k] += 1
                    c = pool[idx].cost_tokens
                    if tot + c <= budget * 1.015 or len(chosen) < len(keys):
                        chosen.append(idx)
                        tot += c
                        progressed = True
        return chosen

    sel = sorted(_rr_fill(rep_by_s, target_replay_tokens) + _rr_fill(tsk_by_s, target_tokens - target_replay_tokens))
    x = np.zeros(len(pool), dtype=np.int8)
    for i in sel:
        x[i] = 1
    lin, w_full, const, _ = build_selection_objective(
        pool,
        target_tokens=target_tokens,
        target_replay_tokens=target_replay_tokens,
        cfg=obj_cfg,
        sim_override=sim_override,
    )
    feas = check_feasibility(
        pool, sel, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=obj_cfg
    )
    return _make_receipt(
        "A_uniform",
        raw_pool,
        pool,
        n_rej_ver,
        sel,
        target_tokens=target_tokens,
        target_replay_tokens=target_replay_tokens,
        obj_cfg=obj_cfg,
        true_obj=objective_value(lin, w_full, const, x),
        runtime_s=time.perf_counter() - t0,
        repair_edits=0,
        raw_feas=feas,
        final_feas=feas,
    )


def select_greedy(
    raw_pool: Sequence[CandidateItem],
    *,
    target_tokens: int,
    target_replay_tokens: int,
    obj_cfg: ObjectiveConfig = ObjectiveConfig(),
    sim_override: FloatArray | None = None,
) -> dict[str, Any]:
    """Greedy marginal value-minus-redundancy-per-token baseline."""
    t0 = time.perf_counter()
    pool, n_rej_ver = filter_verified_train(raw_pool)
    sim = build_similarity_matrix(pool) if sim_override is None else sim_override
    n = len(pool)
    strata = [it.stratum for it in pool]
    s_counts = Counter(strata)

    def _greedy_block(block_idxs: list[int], budget: int) -> list[int]:
        if not block_idxs or budget <= 0:
            return []
        chosen: list[int] = []
        chosen_set: set[int] = set()
        used = 0
        # Seed min_per_stratum first
        by_s: dict[str, list[int]] = defaultdict(list)
        for i in block_idxs:
            by_s[strata[i]].append(i)
        for _, lst in sorted(by_s.items()):
            for idx in sorted(lst, key=lambda i: -pool[i].value)[: obj_cfg.min_per_stratum]:
                chosen.append(idx)
                chosen_set.add(idx)
                used += pool[idx].cost_tokens
        while used < budget:
            best_idx = -1
            best_score = -1e18
            for i in block_idxs:
                if i in chosen_set:
                    continue
                c = pool[i].cost_tokens
                if used + c > budget * 1.02:
                    continue
                mw = 1.0 - s_counts[strata[i]] / float(n)
                red = sum(
                    obj_cfg.beta_same * float(sim[i, j])
                    if strata[j] == strata[i]
                    else -obj_cfg.beta_cross * float(sim[i, j])
                    for j in chosen
                )
                gain = (obj_cfg.alpha_value * pool[i].value + obj_cfg.eta_minority * mw - red) / float(c)
                if gain > best_score:
                    best_score = gain
                    best_idx = i
            if best_idx < 0:
                break
            chosen.append(best_idx)
            chosen_set.add(best_idx)
            used += pool[best_idx].cost_tokens
        return chosen

    rep_idx = [i for i, it in enumerate(pool) if it.is_replay]
    tsk_idx = [i for i, it in enumerate(pool) if not it.is_replay]
    rep_sel = _greedy_block(rep_idx, target_replay_tokens)
    tsk_sel = _greedy_block(tsk_idx, target_tokens - target_replay_tokens)
    sel = sorted(rep_sel + tsk_sel)
    x = np.zeros(n, dtype=np.int8)
    for i in sel:
        x[i] = 1
    lin, w_full, const, _ = build_selection_objective(
        pool,
        target_tokens=target_tokens,
        target_replay_tokens=target_replay_tokens,
        cfg=obj_cfg,
        sim_override=sim,
    )
    feas = check_feasibility(
        pool, sel, target_tokens=target_tokens, target_replay_tokens=target_replay_tokens, cfg=obj_cfg
    )
    return _make_receipt(
        "B_greedy",
        raw_pool,
        pool,
        n_rej_ver,
        sel,
        target_tokens=target_tokens,
        target_replay_tokens=target_replay_tokens,
        obj_cfg=obj_cfg,
        true_obj=objective_value(lin, w_full, const, x),
        runtime_s=time.perf_counter() - t0,
        repair_edits=0,
        raw_feas=feas,
        final_feas=feas,
    )


def qualify_rco_exact_feasible(
    raw_pool: Sequence[CandidateItem],
    *,
    sizes: tuple[int, ...] = (10, 12, 14),
    seed: int = 20261228,
) -> dict[str, Any]:
    """Compare ``select_rco`` against exact brute-force enumeration over ALL feasible states."""
    pool, _ = filter_verified_train(raw_pool)
    rng = random.Random(seed)
    instances: list[dict[str, Any]] = []
    for n_req in sizes:
        rep = [it for it in pool if it.is_replay]
        non_rep = [it for it in pool if not it.is_replay]
        rng.shuffle(rep)
        rng.shuffle(non_rep)
        n_rep_take = max(2, n_req // 4) if len(rep) >= 2 else len(rep)
        sub = rep[:n_rep_take] + non_rep[: max(2, n_req - n_rep_take)]
        n_eff = len(sub)
        tot_tok = sum(it.cost_tokens for it in sub)
        rep_tok = sum(it.cost_tokens for it in sub if it.is_replay)
        b_tot = round(0.55 * tot_tok)
        b_rep = round(0.50 * rep_tok) if rep_tok > 0 else 0
        obj_cfg = ObjectiveConfig(min_per_stratum=0, budget_tol_frac=0.15, replay_tol_frac=0.35)
        cfg = RCOConfig(
            objective=obj_cfg,
            tight_budget_tol_frac=None,
            tight_replay_tol_frac=None,
            steps=120,
            restarts=4,
            seed=seed + n_eff,
        )
        lin, w_full, const, _ = build_selection_objective(
            sub, target_tokens=b_tot, target_replay_tokens=b_rep, cfg=obj_cfg
        )
        costs = np.asarray([it.cost_tokens for it in sub], dtype=np.int64)
        is_rep = np.asarray([1 if it.is_replay else 0 for it in sub], dtype=np.int64)

        best_e = float("inf")
        n_feas = 0
        shifts = np.arange(n_eff, dtype=np.uint32)
        chunk = 1 << min(n_eff, 14)
        for st in range(0, 1 << n_eff, chunk):
            ed = min(1 << n_eff, st + chunk)
            ints = np.arange(st, ed, dtype=np.uint32)[:, None]
            x_mat = ((ints >> shifts) & 1).astype(np.float64)
            rc = x_mat @ (costs * is_rep)
            tc = x_mat @ costs
            feas_m = np.abs(tc - b_tot) <= obj_cfg.budget_tol_frac * max(1, b_tot)
            if b_rep > 0:
                feas_m &= np.abs(rc - b_rep) <= obj_cfg.replay_tol_frac * max(1, b_rep)
            if np.any(feas_m):
                xf = x_mat[feas_m]
                n_feas += int(xf.shape[0])
                es = xf @ lin + np.sum((xf @ w_full) * xf, axis=1) + const
                best_e = min(best_e, float(np.min(es)))

        rec = select_rco(sub, target_tokens=b_tot, target_replay_tokens=b_rep, cfg=cfg)
        gap = (rec["true_objective_energy"] - best_e) if n_feas > 0 else 0.0
        instances.append(
            {
                "n_vars": n_eff,
                "n_feasible_states": n_feas,
                "exact_feasible_energy": round(best_e, 6) if n_feas > 0 else None,
                "rco_energy": rec["true_objective_energy"],
                "energy_gap": round(gap, 8),
                "exact_matched": abs(gap) <= 1e-5,
                "rco_feasible": bool(rec["final_feasibility"]["feasible"]),
                "repair_edits": rec["repair_edits"],
            }
        )
    return {
        "rco_reference_commit": RCO_REFERENCE_COMMIT,
        "all_exact_matched": all(r["exact_matched"] for r in instances),
        "all_feasible": all(r["rco_feasible"] for r in instances),
        "instances": instances,
    }
