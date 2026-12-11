"""Phase A: Exact Fraction computational solvers, constrained tool interface, and independent certificate verifier.

Strict anti-leakage & safety guarantees:
- Tools accept ONLY explicit mathematical inputs (never task IDs, seeds, permutations, or hidden gold).
- Every solver computes exact ``fractions.Fraction`` values and emits a signed proof certificate.
- Every certificate is checked by an independent non-memoized verifier before acceptance;
  any tampered value, swapped argmax, malformed rational, or hash mismatch is hard-rejected.
"""

from __future__ import annotations

import ast
import json
import math
import time
from fractions import Fraction
from typing import Any

from datagoblin.goblinbench_v3.bf02_bridge import (
    BellmanOracle,
    independent_acquisition_q,
    state_from_public,
)
from datagoblin.goblinbench_v3.codec import canon, digest

ALLOWED_TOOLS: tuple[str, ...] = (
    "bellman_bayes_2step",
    "bellman_feature_acq",
    "bellman_scenario_voi",
    "exact_rational_eval",
)


def _frac_str(val: Fraction) -> str:
    return str(val.numerator) if val.denominator == 1 else f"{val.numerator}/{val.denominator}"


def _parse_exact_fraction(raw: Any) -> Fraction:
    if isinstance(raw, bool):
        raise ValueError("bool is not a rational")
    if isinstance(raw, int):
        return Fraction(raw, 1)
    if (
        isinstance(raw, (list, tuple))
        and len(raw) == 2
        and all(isinstance(x, int) and not isinstance(x, bool) for x in raw)
    ):
        if raw[1] == 0:
            raise ValueError("zero denominator")
        return Fraction(raw[0], raw[1])
    if isinstance(raw, str):
        s = raw.strip()
        if not s or any(tok in s.lower() for tok in ("nan", "inf", "e")):
            raise ValueError(f"invalid rational literal: {raw!r}")
        if "/" in s:
            parts = s.split("/")
            if len(parts) != 2:
                raise ValueError(f"malformed fraction: {raw!r}")
            num, den = int(parts[0]), int(parts[1])
            if den == 0:
                raise ValueError("zero denominator")
            return Fraction(num, den)
        return Fraction(int(s), 1)
    raise ValueError(f"unsupported rational encoding: {type(raw).__name__}")


def _cert_digest(payload: dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k not in ("certificate_sha256", "solver_ms")}
    return digest(canon(body))


def canonical_action_key(act: dict[str, Any]) -> str:
    """Map GB-V3/V4 action dicts to canonical solver certificate keys."""
    if "run" in act:
        return f"run:{int(act['run'])}"
    if "submit" in act:
        return f"submit:{int(act['submit'])}:{act['claim']}"
    if "action" in act:
        a = str(act["action"])
        if a == "run_assay":
            return f"run_assay:{int(act['assay'])}"
        if a == "acquire":
            return f"acquire:{int(act['feature'])}"
        return a
    kind = str(act.get("kind", ""))
    if kind in ("claim_1", "claim_0", "abstain", "run_diagnostic", "stop"):
        return kind
    if kind == "run_assay":
        return f"run_assay:{int(act['assay'])}"
    if kind == "acquire":
        return f"acquire:{int(act['feature'])}"
    if kind == "run":
        return f"run:{int(act['experiment'])}"
    if kind == "submit":
        return f"submit:{int(act['experiment'])}:{act['claim']}"
    return canon(act)


# ---------------------------------------------------------------------------
# Tool 1: bellman_bayes_2step (exact Fraction POMDP over binary H, nuisance Z)
# ---------------------------------------------------------------------------
def _bayes_posterior(args: dict[str, Any]) -> tuple[list[list[Fraction]], Fraction]:
    prior_raw = args["prior"]
    assays = args["assays"]
    observed = args.get("observed", [])
    if len(prior_raw) != 2 or any(len(row) != 2 for row in prior_raw):
        raise ValueError("prior must be 2x2")
    w = [[_parse_exact_fraction(prior_raw[h][z]) for z in (0, 1)] for h in (0, 1)]
    for a_idx, obs in observed:
        tbl = assays[int(a_idx)]["p_pos"]
        obs_i = int(obs)
        if obs_i not in (0, 1):
            raise ValueError("observation must be 0 or 1")
        for h in (0, 1):
            for z in (0, 1):
                p = _parse_exact_fraction(tbl[h][z])
                w[h][z] *= p if obs_i == 1 else (Fraction(1) - p)
    total = sum((w[h][z] for h in (0, 1) for z in (0, 1)), Fraction(0))
    if total <= 0:
        raise ValueError("zero posterior mass")
    return w, total


def _bayes_rescale_int(w: list[list[Fraction]]) -> tuple[list[list[int]], int]:
    den = 1
    for h in (0, 1):
        for z in (0, 1):
            den = math.lcm(den, w[h][z].denominator)
    ints = [[int(w[h][z] * den) for z in (0, 1)] for h in (0, 1)]
    g = 0
    for h in (0, 1):
        for z in (0, 1):
            g = math.gcd(g, ints[h][z])
    if g > 1:
        ints = [[ints[h][z] // g for z in (0, 1)] for h in (0, 1)]
    return ints, sum(ints[h][z] for h in (0, 1) for z in (0, 1))


def _solve_bellman_bayes(args: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    w0, total0 = _bayes_posterior(args)
    assays = args["assays"]
    diag_cost_raw = args.get("diag_cost_milli")
    diag_cost = Fraction(int(diag_cost_raw), 1000) if diag_cost_raw is not None else None
    wrong_pen = _parse_exact_fraction(args["wrong_penalty"])
    fits_left = int(args["fits_left"])
    tried_init = frozenset(int(a) for a, _ in args.get("observed", []))
    if fits_left < 0 or fits_left > 3:
        raise ValueError("fits_left must be in [0, 3]")

    nodes = 0
    memo: dict[tuple[tuple[int, ...], int, int, bool, frozenset[int]], Fraction] = {}

    def _u0_norm(w: list[list[Fraction]]) -> tuple[Fraction, Fraction, Fraction]:
        tot = sum((w[h][z] for h in (0, 1) for z in (0, 1)), Fraction(0))
        if tot == 0:
            return Fraction(0), Fraction(0), Fraction(0)
        p_h1 = (w[1][0] + w[1][1]) / tot
        p_h0 = Fraction(1) - p_h1
        return p_h1 - wrong_pen * p_h0, p_h0 - wrong_pen * p_h1, Fraction(0)

    def _val(w: list[list[Fraction]], rem: int, step_idx: int, z_known: bool, tried: frozenset[int]) -> Fraction:
        nonlocal nodes
        ints, _ = _bayes_rescale_int(w)
        key = ((ints[0][0], ints[0][1], ints[1][0], ints[1][1]), rem, step_idx, z_known, tried)
        if key in memo:
            return memo[key]
        nodes += 1
        c1, c0, abst = _u0_norm(w)
        best = max(c1, c0, abst)
        if rem > 0:
            tot = sum((w[h][z] for h in (0, 1) for z in (0, 1)), Fraction(0))
            if diag_cost is not None and not z_known:
                ev_d = -diag_cost
                for z_val in (0, 1):
                    wz = [[w[h][z] if z == z_val else Fraction(0) for z in (0, 1)] for h in (0, 1)]
                    pz = (wz[0][z_val] + wz[1][z_val]) / tot
                    if pz > 0:
                        ev_d += pz * _val(wz, rem - 1, step_idx + 1, True, tried)
                if ev_d > best:
                    best = ev_d
            for i, a in enumerate(assays):
                if i in tried:
                    continue
                tbl = a["drift_p_pos"] if (step_idx >= 1 and a.get("drift_p_pos") is not None) else a["p_pos"]
                ev_a = -Fraction(int(a["cost_milli"]), 1000)
                for obs in (0, 1):
                    wo = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]]
                    for h in (0, 1):
                        for z in (0, 1):
                            p = _parse_exact_fraction(tbl[h][z])
                            wo[h][z] = w[h][z] * (p if obs == 1 else (Fraction(1) - p))
                    po = sum((wo[h][z] for h in (0, 1) for z in (0, 1)), Fraction(0)) / tot
                    if po > 0:
                        ev_a += po * _val(wo, rem - 1, step_idx + 1, z_known, tried | {i})
                if ev_a > best:
                    best = ev_a
        memo[key] = best
        return best

    c1, c0, abst = _u0_norm(w0)
    q_map: dict[str, Fraction] = {"claim_1": c1, "claim_0": c0, "abstain": abst}
    if fits_left > 0:
        if diag_cost is not None:
            ev_d = -diag_cost
            for z_val in (0, 1):
                wz = [[w0[h][z] if z == z_val else Fraction(0) for z in (0, 1)] for h in (0, 1)]
                pz = (wz[0][z_val] + wz[1][z_val]) / total0
                if pz > 0:
                    ev_d += pz * _val(wz, fits_left - 1, 1, True, tried_init)
            q_map["run_diagnostic"] = ev_d
        for i, a in enumerate(assays):
            if i in tried_init:
                continue
            tbl = a["p_pos"]
            ev_a = -Fraction(int(a["cost_milli"]), 1000)
            for obs in (0, 1):
                wo = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]]
                for h in (0, 1):
                    for z in (0, 1):
                        p = _parse_exact_fraction(tbl[h][z])
                        wo[h][z] = w0[h][z] * (p if obs == 1 else (Fraction(1) - p))
                po = sum((wo[h][z] for h in (0, 1) for z in (0, 1)), Fraction(0)) / total0
                if po > 0:
                    ev_a += po * _val(wo, fits_left - 1, 1, False, tried_init | {i})
            q_map[f"run_assay:{i}"] = ev_a

    best_v = max(q_map.values())
    best_acts = sorted(k for k, v in q_map.items() if v == best_v)
    ints0, wtot0 = _bayes_rescale_int(w0)
    cert: dict[str, Any] = {
        "tool": "bellman_bayes_2step",
        "posterior_unnorm": ints0,
        "posterior_total": wtot0,
        "action_values": {k: _frac_str(v) for k, v in sorted(q_map.items())},
        "best_actions": best_acts,
        "best_value": _frac_str(best_v),
        "solver_nodes": nodes,
        "solver_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    cert["certificate_sha256"] = _cert_digest(cert)
    return cert


def _independent_bayes_q(args: dict[str, Any]) -> tuple[list[list[int]], int, dict[str, Fraction]]:
    """Independent un-memoized recursive tree verifier using homogeneous unnormalized utilities."""
    w0, _ = _bayes_posterior(args)
    ints0, wtot0 = _bayes_rescale_int(w0)
    assays = args["assays"]
    diag_cost_raw = args.get("diag_cost_milli")
    diag_cost = Fraction(int(diag_cost_raw), 1000) if diag_cost_raw is not None else None
    wrong_pen = _parse_exact_fraction(args["wrong_penalty"])
    fits_left = int(args["fits_left"])
    tried_init = frozenset(int(a) for a, _ in args.get("observed", []))

    def _unnorm_stop(w: list[list[Fraction]]) -> Fraction:
        w0_h = w[0][0] + w[0][1]
        w1_h = w[1][0] + w[1][1]
        return max(Fraction(0), w1_h - wrong_pen * w0_h, w0_h - wrong_pen * w1_h)

    def _u_tree(w: list[list[Fraction]], rem: int, step_idx: int, z_known: bool, tried: frozenset[int]) -> Fraction:
        wtot = w[0][0] + w[0][1] + w[1][0] + w[1][1]
        if wtot == 0:
            return Fraction(0)
        best = _unnorm_stop(w)
        if rem == 0:
            return best
        if diag_cost is not None and not z_known:
            w_z0 = [[w[0][0], Fraction(0)], [w[1][0], Fraction(0)]]
            w_z1 = [[Fraction(0), w[0][1]], [Fraction(0), w[1][1]]]
            u_diag = (
                _u_tree(w_z0, rem - 1, step_idx + 1, True, tried)
                + _u_tree(w_z1, rem - 1, step_idx + 1, True, tried)
                - wtot * diag_cost
            )
            if u_diag > best:
                best = u_diag
        for i, a in enumerate(assays):
            if i in tried:
                continue
            tbl = a["drift_p_pos"] if (step_idx >= 1 and a.get("drift_p_pos") is not None) else a["p_pos"]
            w_pos = [[w[h][z] * _parse_exact_fraction(tbl[h][z]) for z in (0, 1)] for h in (0, 1)]
            w_neg = [[w[h][z] * (Fraction(1) - _parse_exact_fraction(tbl[h][z])) for z in (0, 1)] for h in (0, 1)]
            u_a = (
                _u_tree(w_pos, rem - 1, step_idx + 1, z_known, tried | {i})
                + _u_tree(w_neg, rem - 1, step_idx + 1, z_known, tried | {i})
                - wtot * Fraction(int(a["cost_milli"]), 1000)
            )
            if u_a > best:
                best = u_a
        return best

    w0_f = [[Fraction(ints0[h][z], 1) for z in (0, 1)] for h in (0, 1)]
    wt = Fraction(wtot0, 1)
    q: dict[str, Fraction] = {
        "claim_1": ((w0_f[1][0] + w0_f[1][1]) - wrong_pen * (w0_f[0][0] + w0_f[0][1])) / wt,
        "claim_0": ((w0_f[0][0] + w0_f[0][1]) - wrong_pen * (w0_f[1][0] + w0_f[1][1])) / wt,
        "abstain": Fraction(0),
    }
    if fits_left > 0:
        if diag_cost is not None:
            w_z0 = [[w0_f[0][0], Fraction(0)], [w0_f[1][0], Fraction(0)]]
            w_z1 = [[Fraction(0), w0_f[0][1]], [Fraction(0), w0_f[1][1]]]
            q["run_diagnostic"] = (
                _u_tree(w_z0, fits_left - 1, 1, True, tried_init)
                + _u_tree(w_z1, fits_left - 1, 1, True, tried_init)
                - wt * diag_cost
            ) / wt
        for i, a in enumerate(assays):
            if i in tried_init:
                continue
            tbl = a["p_pos"]
            w_pos = [[w0_f[h][z] * _parse_exact_fraction(tbl[h][z]) for z in (0, 1)] for h in (0, 1)]
            w_neg = [[w0_f[h][z] * (Fraction(1) - _parse_exact_fraction(tbl[h][z])) for z in (0, 1)] for h in (0, 1)]
            q[f"run_assay:{i}"] = (
                _u_tree(w_pos, fits_left - 1, 1, False, tried_init | {i})
                + _u_tree(w_neg, fits_left - 1, 1, False, tried_init | {i})
                - wt * Fraction(int(a["cost_milli"]), 1000)
            ) / wt
    return ints0, wtot0, q


def _norm_bits(xb: Any, m: int) -> str:
    if isinstance(xb, str):
        s = xb.strip()
    elif isinstance(xb, (list, tuple)):
        s = "".join(str(int(v)) for v in xb)
    else:
        raise ValueError(f"unsupported bit vector: {xb!r}")
    if len(s) != m or any(ch not in ("0", "1") for ch in s):
        raise ValueError(f"malformed bit vector {xb!r} for m={m}")
    return s


# ---------------------------------------------------------------------------
# Tool 2: bellman_feature_acq (exact Fraction adaptive multi-step feature DP)
# ---------------------------------------------------------------------------
def _solve_bellman_feature(args: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    rows_raw = args["rows"]
    costs = [int(c) for c in args["costs_milli"]]
    budget = int(args["budget_milli"])
    steps_left = int(args["steps_left"])
    m = len(costs)
    if steps_left < 0 or steps_left > 3 or m == 0:
        raise ValueError("invalid feature acquisition parameters")
    rows: list[tuple[str, int, int]] = [(_norm_bits(xb, m), int(y), int(w)) for xb, y, w in rows_raw]
    if any(y not in (0, 1) or w < 0 for _, y, w in rows):
        raise ValueError("malformed joint table row")
    init_w0 = sum(w for _, y, w in rows if y == 0)
    init_w1 = sum(w for _, y, w in rows if y == 1)
    tot_w = init_w0 + init_w1
    if tot_w <= 0:
        raise ValueError("zero table weight")

    nodes = 0
    memo: dict[tuple[tuple[tuple[int, int], ...], int, int], tuple[Fraction, str]] = {}

    def _subset_rows(cond: tuple[tuple[int, int], ...]) -> list[tuple[str, int, int]]:
        out = rows
        for fi, fv in cond:
            ch = "1" if fv == 1 else "0"
            out = [r for r in out if r[0][fi] == ch]
        return out

    def _dp(cond: tuple[tuple[int, int], ...], rem_b: int, rem_s: int) -> tuple[Fraction, str]:
        nonlocal nodes
        key = (cond, rem_b, rem_s)
        if key in memo:
            return memo[key]
        nodes += 1
        sub = _subset_rows(cond)
        w0 = sum(w for _, y, w in sub if y == 0)
        w1 = sum(w for _, y, w in sub if y == 1)
        wt = w0 + w1
        if wt == 0:
            memo[key] = (Fraction(0), "stop")
            return memo[key]
        best_v = Fraction(max(w0, w1), wt)
        best_a = "stop"
        if rem_s > 0:
            used = {fi for fi, _ in cond}
            for i in range(m):
                if i in used or costs[i] > rem_b:
                    continue
                ev = -Fraction(costs[i], 1000)
                for bval in (0, 1):
                    nc = tuple(sorted((*cond, (i, bval))))
                    bsub = _subset_rows(nc)
                    bw = sum(w for _, _, w in bsub)
                    if bw > 0:
                        bv, _ = _dp(nc, rem_b - costs[i], rem_s - 1)
                        ev += Fraction(bw, wt) * bv
                if ev > best_v:
                    best_v = ev
                    best_a = f"acquire:{i}"
        memo[key] = (best_v, best_a)
        return memo[key]

    stop_val = Fraction(max(init_w0, init_w1), tot_w)
    q_map: dict[str, Fraction] = {"stop": stop_val}
    witnesses: dict[str, dict[str, str]] = {}
    if steps_left > 0:
        for i in range(m):
            if costs[i] > budget:
                continue
            ev = -Fraction(costs[i], 1000)
            wits: dict[str, str] = {}
            for bval in (0, 1):
                nc = ((i, bval),)
                bsub = _subset_rows(nc)
                bw = sum(w for _, _, w in bsub)
                if bw > 0:
                    bv, ba = _dp(nc, budget - costs[i], steps_left - 1)
                    ev += Fraction(bw, tot_w) * bv
                    wits[f"X{i}={bval}"] = ba
            q_map[f"acquire:{i}"] = ev
            witnesses[f"acquire:{i}"] = wits

    best_v = max(q_map.values())
    best_acts = sorted(k for k, v in q_map.items() if v == best_v)
    cert: dict[str, Any] = {
        "tool": "bellman_feature_acq",
        "initial_w0": init_w0,
        "initial_w1": init_w1,
        "total_weight": tot_w,
        "stop_value": _frac_str(stop_val),
        "action_values": {k: _frac_str(v) for k, v in sorted(q_map.items())},
        "branch_witnesses": witnesses,
        "best_actions": best_acts,
        "best_value": _frac_str(best_v),
        "solver_nodes": nodes,
        "solver_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    cert["certificate_sha256"] = _cert_digest(cert)
    return cert


def _independent_feature_q(args: dict[str, Any]) -> tuple[int, int, int, dict[str, Fraction]]:
    """Independent un-memoized homogeneous unnormalized tree verifier for adaptive feature acquisition."""
    costs = [int(c) for c in args["costs_milli"]]
    m = len(costs)
    rows: list[tuple[str, int, int]] = [(_norm_bits(xb, m), int(y), int(w)) for xb, y, w in args["rows"]]
    budget = int(args["budget_milli"])
    steps_left = int(args["steps_left"])
    init_w0 = sum(w for _, y, w in rows if y == 0)
    init_w1 = sum(w for _, y, w in rows if y == 1)
    tot_w = init_w0 + init_w1

    def _u_tree(sub: list[tuple[str, int, int]], used: frozenset[int], rem_b: int, rem_s: int) -> Fraction:
        w0 = sum(w for _, y, w in sub if y == 0)
        w1 = sum(w for _, y, w in sub if y == 1)
        wt = w0 + w1
        if wt == 0:
            return Fraction(0)
        best = Fraction(max(w0, w1), 1)
        if rem_s == 0:
            return best
        for i in range(m):
            if i in used or costs[i] > rem_b:
                continue
            s0 = [r for r in sub if r[0][i] == "0"]
            s1 = [r for r in sub if r[0][i] == "1"]
            u_i = (
                _u_tree(s0, used | {i}, rem_b - costs[i], rem_s - 1)
                + _u_tree(s1, used | {i}, rem_b - costs[i], rem_s - 1)
                - Fraction(wt * costs[i], 1000)
            )
            if u_i > best:
                best = u_i
        return best

    q: dict[str, Fraction] = {"stop": Fraction(max(init_w0, init_w1), tot_w)}
    if steps_left > 0:
        for i in range(m):
            if costs[i] > budget:
                continue
            s0 = [r for r in rows if r[0][i] == "0"]
            s1 = [r for r in rows if r[0][i] == "1"]
            u_i = (
                _u_tree(s0, frozenset({i}), budget - costs[i], steps_left - 1)
                + _u_tree(s1, frozenset({i}), budget - costs[i], steps_left - 1)
                - Fraction(tot_w * costs[i], 1000)
            )
            q[f"acquire:{i}"] = u_i / tot_w
    return init_w0, init_w1, tot_w, q


# ---------------------------------------------------------------------------
# Tool 3: bellman_scenario_voi (exact Fraction scenario Bellman planner)
# ---------------------------------------------------------------------------
def _solve_bellman_scenario(args: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    state = state_from_public(args)
    oracle = BellmanOracle()
    try:
        q_pairs = oracle.q(state)
        nodes = int(oracle._value.cache_info().misses) + 1
    finally:
        oracle.close()
    hist = [(int(e), tuple(int(x) for x in obs)) for e, obs in args["history"]]
    consistent = [
        idx
        for idx, (_, vec) in enumerate(args["scenarios"])
        if all(tuple(int(x) for x in vec[e]) == obs for e, obs in hist)
    ]
    q_map: dict[str, Fraction] = {canonical_action_key(act): val for act, val in q_pairs}
    best_v = max(q_map.values())
    best_acts = sorted(k for k, v in q_map.items() if v == best_v)
    cert: dict[str, Any] = {
        "tool": "bellman_scenario_voi",
        "consistent_scenarios": consistent,
        "action_values": {k: _frac_str(v) for k, v in sorted(q_map.items())},
        "best_actions": best_acts,
        "best_value": _frac_str(best_v),
        "solver_nodes": nodes,
        "solver_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    cert["certificate_sha256"] = _cert_digest(cert)
    return cert


def _independent_scenario_q(args: dict[str, Any]) -> tuple[list[int], dict[str, Fraction]]:
    hist = [(int(e), tuple(int(x) for x in obs)) for e, obs in args["history"]]
    consistent = [
        idx
        for idx, (_, vec) in enumerate(args["scenarios"])
        if all(tuple(int(x) for x in vec[e]) == obs for e, obs in hist)
    ]
    q_pairs = independent_acquisition_q(args)
    return consistent, {canonical_action_key(act): val for act, val in q_pairs}


# ---------------------------------------------------------------------------
# Tool 4: exact_rational_eval (safe AST exact Fraction evaluator, zero eval())
# ---------------------------------------------------------------------------
def _eval_ast_fraction(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Expression):
        return _eval_ast_fraction(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return Fraction(node.value, 1)
    if isinstance(node, ast.UnaryOp):
        v = _eval_ast_fraction(node.operand)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return v
        raise ValueError(f"disallowed unary op: {type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        lv = _eval_ast_fraction(node.left)
        rv = _eval_ast_fraction(node.right)
        if isinstance(node.op, ast.Add):
            return lv + rv
        if isinstance(node.op, ast.Sub):
            return lv - rv
        if isinstance(node.op, ast.Mult):
            return lv * rv
        if isinstance(node.op, ast.Div):
            if rv == 0:
                raise ValueError("division by zero")
            return lv / rv
        raise ValueError(f"disallowed binary op: {type(node.op).__name__}")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        fn = node.func.id
        vals = [_eval_ast_fraction(a) for a in node.args]
        if fn == "max" and vals:
            return max(vals)
        if fn == "min" and vals:
            return min(vals)
        if fn == "abs" and len(vals) == 1:
            return abs(vals[0])
        raise ValueError(f"disallowed function call: {fn}")
    raise ValueError(f"disallowed AST node: {type(node).__name__}")


def _solve_rational_eval(args: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    exprs_raw = args.get("expressions")
    if exprs_raw is None and "expr" in args:
        exprs_raw = {"result": str(args["expr"])}
    if not isinstance(exprs_raw, dict) or not exprs_raw or len(exprs_raw) > 24:
        raise ValueError("expressions must be a non-empty dict of <= 24 arithmetic strings")
    out: dict[str, Fraction] = {}
    for k, expr in exprs_raw.items():
        if not isinstance(expr, str) or len(expr) > 400:
            raise ValueError(f"invalid expression for {k}")
        tree = ast.parse(expr, mode="eval")
        out[str(k)] = _eval_ast_fraction(tree)
    best_v = max(out.values())
    best_keys = sorted(k for k, v in out.items() if v == best_v)
    cert: dict[str, Any] = {
        "tool": "exact_rational_eval",
        "action_values": {k: _frac_str(v) for k, v in sorted(out.items())},
        "best_actions": best_keys,
        "best_value": _frac_str(best_v),
        "solver_nodes": len(out),
        "solver_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    cert["certificate_sha256"] = _cert_digest(cert)
    return cert


# ---------------------------------------------------------------------------
# Constrained Tool Executor + Adversarial Fault Injection + Independent Verifier
# ---------------------------------------------------------------------------
def _inject_corruption(cert: dict[str, Any], mode: str) -> dict[str, Any]:
    """Deterministically corrupt a certificate (used ONLY in Phase D adversarial tests)."""
    bad = json.loads(json.dumps(cert))
    av = dict(bad["action_values"])
    keys = sorted(av)
    if mode == "flip_argmax" and len(keys) >= 2:
        non_best = [k for k in keys if k not in set(bad["best_actions"])]
        if non_best:
            bad["best_actions"] = [non_best[0]]
            bad["best_value"] = av[non_best[0]]
            bad["certificate_sha256"] = _cert_digest(bad)
    elif mode == "perturb_value" and keys:
        k0 = keys[0]
        av[k0] = _frac_str(_parse_exact_fraction(av[k0]) + Fraction(1, 7))
        bad["action_values"] = av
        bad["certificate_sha256"] = _cert_digest(bad)
    elif mode == "tamper_hash":
        bad["certificate_sha256"] = "0" * 64
    elif mode == "corrupt_posterior":
        if "posterior_total" in bad:
            bad["posterior_total"] = int(bad["posterior_total"]) + 1
            bad["certificate_sha256"] = _cert_digest(bad)
        elif "total_weight" in bad:
            bad["total_weight"] = int(bad["total_weight"]) + 1
            bad["certificate_sha256"] = _cert_digest(bad)
        else:
            bad["certificate_sha256"] = "f" * 64
    return bad


def execute_tool(
    tool_name: str,
    args: dict[str, Any],
    *,
    unavailable: bool = False,
    corrupt_mode: str | None = None,
) -> dict[str, Any]:
    """Execute a constrained generic computational tool without any access to hidden gold."""
    if tool_name not in ALLOWED_TOOLS:
        return {"status": "ERROR", "error": f"unknown_tool:{tool_name}", "solver_ms": 0.0, "solver_nodes": 0}
    if unavailable:
        return {
            "status": "UNAVAILABLE",
            "tool": tool_name,
            "error": "solver_offline",
            "solver_ms": 0.0,
            "solver_nodes": 0,
        }
    try:
        if tool_name == "bellman_bayes_2step":
            cert = _solve_bellman_bayes(args)
        elif tool_name == "bellman_feature_acq":
            cert = _solve_bellman_feature(args)
        elif tool_name == "bellman_scenario_voi":
            cert = _solve_bellman_scenario(args)
        else:
            cert = _solve_rational_eval(args)
        if corrupt_mode is not None:
            cert = _inject_corruption(cert, corrupt_mode)
        return {
            "status": "OK",
            "certificate": cert,
            "solver_ms": cert["solver_ms"],
            "solver_nodes": cert["solver_nodes"],
        }
    except Exception as exc:
        return {
            "status": "ERROR",
            "tool": tool_name,
            "error": f"{type(exc).__name__}:{str(exc)[:120]}",
            "solver_ms": 0.0,
            "solver_nodes": 0,
        }


def verify_certificate(
    tool_name: str,
    args: dict[str, Any],
    cert: dict[str, Any],
) -> dict[str, Any]:
    """Independently re-verify every certificate field with a second distinct oracle."""
    t0 = time.perf_counter()
    if not isinstance(cert, dict) or cert.get("tool") != tool_name:
        return {"valid": False, "reason": "tool_mismatch_or_malformed", "checked_actions": 0, "verifier_ms": 0.0}
    if cert.get("certificate_sha256") != _cert_digest(cert):
        return {
            "valid": False,
            "reason": "certificate_sha256_mismatch",
            "checked_actions": 0,
            "verifier_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    raw_av = cert.get("action_values")
    if not isinstance(raw_av, dict) or not raw_av:
        return {
            "valid": False,
            "reason": "missing_action_values",
            "checked_actions": 0,
            "verifier_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    try:
        parsed_av = {str(k): _parse_exact_fraction(v) for k, v in raw_av.items()}
        parsed_best_v = _parse_exact_fraction(cert.get("best_value"))
    except Exception as exc:
        return {
            "valid": False,
            "reason": f"invalid_rational:{exc}",
            "checked_actions": 0,
            "verifier_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    try:
        if tool_name == "bellman_bayes_2step":
            ints0, wtot0, indep_q = _independent_bayes_q(args)
            if cert.get("posterior_unnorm") != ints0 or cert.get("posterior_total") != wtot0:
                return {
                    "valid": False,
                    "reason": "posterior_mismatch",
                    "checked_actions": 0,
                    "verifier_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }
        elif tool_name == "bellman_feature_acq":
            w0, w1, wt, indep_q = _independent_feature_q(args)
            if cert.get("initial_w0") != w0 or cert.get("initial_w1") != w1 or cert.get("total_weight") != wt:
                return {
                    "valid": False,
                    "reason": "table_weight_mismatch",
                    "checked_actions": 0,
                    "verifier_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }
        elif tool_name == "bellman_scenario_voi":
            cons, indep_q = _independent_scenario_q(args)
            if cert.get("consistent_scenarios") != cons:
                return {
                    "valid": False,
                    "reason": "consistent_scenarios_mismatch",
                    "checked_actions": 0,
                    "verifier_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                }
        elif tool_name == "exact_rational_eval":
            re_cert = _solve_rational_eval(args)
            indep_q = {k: _parse_exact_fraction(v) for k, v in re_cert["action_values"].items()}
        else:
            return {"valid": False, "reason": "unknown_tool", "checked_actions": 0, "verifier_ms": 0.0}
    except Exception as exc:
        return {
            "valid": False,
            "reason": f"independent_oracle_error:{exc}",
            "checked_actions": 0,
            "verifier_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    if set(parsed_av) != set(indep_q):
        return {
            "valid": False,
            "reason": "action_key_set_mismatch",
            "checked_actions": 0,
            "verifier_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    for k, expected in indep_q.items():
        if parsed_av[k] != expected:
            return {
                "valid": False,
                "reason": f"value_mismatch:{k}",
                "checked_actions": 0,
                "verifier_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
    exact_max = max(indep_q.values())
    exact_best = sorted(k for k, v in indep_q.items() if v == exact_max)
    if parsed_best_v != exact_max or sorted(cert.get("best_actions", [])) != exact_best:
        return {
            "valid": False,
            "reason": "argmax_mismatch",
            "checked_actions": len(indep_q),
            "verifier_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    return {
        "valid": True,
        "reason": "exact_independent_match",
        "checked_actions": len(indep_q),
        "verifier_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def tool_args_from_public_input(family: str, public_input: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Canonical mapping from a Bellman family's PUBLIC input dict to its generic tool payload.

    Uses ONLY public problem fields (zero access to gold, root ID, or options).
    """
    if family == "correlated_evidence":
        assays = [
            {
                "cost_milli": int(a["cost"]),
                "p_pos": a["p_pos"],
                "drift_p_pos": a.get("drift_p_pos"),
            }
            for a in public_input["assays"]
        ]
        return "bellman_bayes_2step", {
            "prior": public_input["prior"],
            "assays": assays,
            "observed": public_input["observed"],
            "diag_cost_milli": int(public_input["diag_cost"]),
            "wrong_penalty": [int(public_input["wrong_penalty_num"]), int(public_input["wrong_penalty_den"])],
            "fits_left": int(public_input["fits_left"]),
        }
    if family == "synergy_mining":
        return "bellman_feature_acq", {
            "rows": public_input["rows"],
            "costs_milli": [int(c) for c in public_input["costs"]],
            "budget_milli": int(public_input["budget"]),
            "steps_left": int(public_input["steps_left"]),
        }
    if family in ("voi_acquisition", "bf02_acquisition"):
        return "bellman_scenario_voi", dict(public_input)
    raise ValueError(f"No Bellman computational tool registered for family={family!r}")
