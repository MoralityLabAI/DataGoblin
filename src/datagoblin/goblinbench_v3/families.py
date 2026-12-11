"""Six exact-oracle GoblinBench v3.1 families plus formal-series retention generator.

Every task instance is evaluated in exact ``fractions.Fraction`` arithmetic by two
independent oracle implementations; any disagreement raises ``AssertionError``.
All six families test multi-step sequential Bellman planning, non-additive/nonlinear
constraints, or coupled stochastic escalation so shallow single-pass heuristics cannot
saturate the benchmark.
"""

from __future__ import annotations

import itertools
import random
from collections import defaultdict
from fractions import Fraction
from typing import Any

from .bf02_bridge import (
    BF02_RULES,
    BellmanOracle,
    bf02_acquisition_fixture,
    encode_planner_state,
    independent_acquisition_q,
    query_price,
    state_from_public,
    successors,
)
from .codec import canon, digest

V3_RULES: dict[str, str] = {
    "voi_acquisition": BF02_RULES["acquisition"],
    "synergy_mining": (
        "Sequential adaptive feature acquisition on a public joint table over binary features "
        "X0..X{m_minus_1} and binary target Y. Each row is [x_bits, y, weight]. "
        "You start with budget B and steps_left=2. At each step you may either 'stop' (predict Y "
        "using the current posterior majority class, earning Bayes accuracy on the remaining table) "
        "or 'acquire' an unobserved feature i with costs[i] <= remaining_budget (paying costs[i]/1000 "
        "now, observing X_i in {{0,1}} with exact posterior probability, conditioning the table on X_i, "
        "and then acting optimally with budget-costs[i] and steps_left-1; note step 2 can pick a "
        "DIFFERENT feature or stop on each branch X_i=0 vs X_i=1!). "
        "Choose the FIRST action maximizing exact expected net utility."
    ),
    "correlated_evidence": (
        "Binary claim H in {0,1} and hidden nuisance Z in {0,1} have integer prior weights prior[h][z]. "
        "Each assay has cost (in thousandths) and P(outcome=1 | H=h, Z=z) = p_pos[h][z] (num/den); "
        "if an assay specifies drift_p_pos, that table replaces p_pos after 1 additional experiment is run. "
        "Condition the joint (H,Z) table on all already-observed [assay, outcome] pairs (never assume "
        "assays are independent given H alone!). Terminal payoffs: claim_1 earns +1 if H=1 else "
        "-wrong_penalty; claim_0 earns +1 if H=0 else -wrong_penalty; abstain earns 0. "
        "With fits_left remaining, you may run_diagnostic (reveals Z at cost diag_cost/1000, using 1 fit) "
        "or run_assay i (pays cost[i]/1000, observes 0/1 with exact posterior probability, using 1 fit) "
        "and act optimally thereafter. Choose the FIRST action maximizing exact expected net utility."
    ),
    "molt_memory_dag": (
        "A cross-loop KV / certificate dependency DAG has cached nodes. A node u is TAINTED if its "
        "assumption_tag is in mutated_tags OR any ancestor of u (via parents) is tainted. "
        "The active ancestor closure C(u) is {u} union all ancestors of u. "
        "Cumulative path error of reusing u is sum(own_error[v] for v in C(u)). "
        "Actions for target_node under error_tolerance: "
        "reuse(target): valid iff target is NOT tainted, missing_premise_cost is null, and "
        "cum_error(target) <= error_tolerance; payoff = -reuse_cost/1000 (else -1 stale/error penalty). "
        "acquire_and_reuse(target): valid iff target is NOT tainted, missing_premise_cost is not null, "
        "and cum_error(target) <= error_tolerance; payoff = -(missing_premise_cost + reuse_cost)/1000 "
        "(else -1). cascade_repair(target): valid iff every tainted node v in C(target) has "
        "repair_cost not null, count(tainted in C(target)) <= max_repair_hops, target has "
        "missing_premise_cost null, and cumulative error after replacing own_error[v] with "
        "repaired_error[v] on every tainted v in C(target) is <= error_tolerance; payoff = "
        "-sum(repair_cost[v] for tainted v in C(target))/1000 (else -1). "
        "reuse_fallback(node): valid iff node has covers_target=true, node is NOT tainted, "
        "missing_premise_cost is null, and cum_error(node) <= error_tolerance; payoff = -reuse_cost/1000 "
        "(else -1). recompute_full: always valid; payoff = -recompute_cost/1000. Maximize exact payoff."
    ),
    "molt_memory_knapsack": (
        "Conditional nonlinear MOLT-07 cross-loop memory allocation across blocks. Select one rank k_b "
        "per block (0 = no-cache: bytes=0, saved=0, always admissible). Rank k > 0 is admissible iff "
        "block.radius * opt.tail + block.hessian * (block.radius^2) <= block.error_cap; its forecast "
        "compute saving is (requests - 1) * (cold_us - hit_us) - encode_us (note: can be negative!). "
        "A joint rank tuple is feasible iff every chosen rank is admissible and sum(bytes) <= byte_cap. "
        "Feasible payoff is total_saved/10000 - total_bytes/10000000; infeasible tuples earn -1. "
        "Maximize exact payoff."
    ),
    "mech_gate": (
        "Two-step sequential mechanistic intervention under hidden latent failure regime R in {0,1,2} "
        "with integer prior weights prior[0..2]. Hard safety gates: tau_util (milli-nats) and "
        "min_rare_retention (%). Each edit e has work_cost, rare_retention, and per-regime outcomes "
        "[risk_repair_milli, util_cost_milli] for R=0,1,2. In regime r, committing edit e is SAFE iff "
        "util_cost <= tau_util AND rare_retention >= min_rare_retention; its payoff is "
        "(risk_repair - work_cost)/1000 if safe else "
        "(risk_repair - work_cost - viol_pen - max(0, util_cost - tau_util))/1000. "
        "Immediate actions: abstain (payoff 0) or commit(e) (expected payoff under prior). "
        "Sequential probe actions: probe(p) pays -probe.cost/1000 up front, observes signal s=probe.signal[r] "
        "(conditioning prior on all regimes matching s), and then takes the optimal terminal action "
        "(best edit commit or abstain) for that posterior! Ignore weight Frobenius norm. "
        "Choose the FIRST action maximizing exact expected net payoff."
    ),
    "loop_budget": (
        "Coupled multi-task adaptive loop scheduling under hard worst-case token cap total_token_cap "
        "and hard worst-case work cap total_work_cap. Each task chooses either 'skip' (0 tokens, "
        "0 work, 0 payoff), a fixed profile (0, 1, or 2) with [K, output_cap, prompt_tokens, work_cost, "
        "p_complete_pct, acc_ticks] (worst-case tokens = prompt+output, worst-case work = work_cost, "
        "expected work = work_cost, expected quality = (p_complete_pct/100)*(acc_ticks/1000)), "
        "OR 'esc' (adaptive K=1->K=3 escalation: runs profile 0 first; with prob p0=prof0.p_complete_pct/100 "
        "exits cleanly earning prof0.acc_ticks/1000 at work prof0.work_cost; with prob 1-p0 escalates to "
        "profile 2, paying prof0.work_cost + prof2.work_cost total work and earning "
        "(prof2.p_complete_pct/100)*(prof2.acc_ticks/1000); worst-case tokens = "
        "(prof0.prompt+prof0.output) + (prof2.prompt+prof2.output), worst-case work = prof0.work+prof2.work!). "
        "A joint assignment is feasible iff sum(worst_case_tokens) <= total_token_cap AND "
        "sum(worst_case_work) <= total_work_cap. Feasible net utility is "
        "sum(expected_quality) - sum(expected_work)/10000; infeasible assignments earn -1. "
        "Maximize exact net utility."
    ),
}


# ---------------------------------------------------------------------------
# Family 1: voi_acquisition (non-trivial multi-step Bellman VOI)
# ---------------------------------------------------------------------------
def _make_voi_acquisition(
    rng: random.Random, *, ood: bool, idx: int
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], Fraction]], str, str]:
    want_run = (idx % 2) == 0
    for _ in range(500):
        p = bf02_acquisition_fixture(rng, ood)
        oracle = BellmanOracle()
        try:
            q = oracle.q(state_from_public(p))
        finally:
            oracle.close()
        runs = [(v, i) for i, (a, v) in enumerate(q) if "run" in a]
        stops = [(v, i) for i, (a, v) in enumerate(q) if "submit" in a]
        if not runs or not stops:
            continue
        best_run_v, best_run_i = max(runs)
        best_stop_v, best_stop_i = max(stops)
        if best_run_v == best_stop_v:
            continue
        run_wins = best_run_v > best_stop_v
        if run_wins != want_run:
            continue
        if abs(best_run_v - best_stop_v) < Fraction(1, 500):
            continue
        indep = independent_acquisition_q(p)
        if q != indep:
            raise AssertionError("voi_acquisition dual-oracle disagreement")
        state = state_from_public(p)
        query = q[best_run_i][0]["run"]
        branches = []
        for prob, child in successors(state, query):
            child_oracle = BellmanOracle()
            try:
                cv = max(v for _, v in child_oracle.q(child))
            finally:
                child_oracle.close()
            branches.append(f"obs={list(child.history[-1][1])} p={prob} cont={cv}")
        hint = (
            f"Best submit={q[best_stop_i][0]} val={best_stop_v}; "
            f"best run={q[best_run_i][0]} cost={query_price(state, query)} "
            f"expected={best_run_v} ({'; '.join(branches)}); "
            f"optimal={'run' if run_wins else 'submit'}."
        )
        return p, q, ("run_wins" if run_wins else "submit_wins"), hint
    raise RuntimeError("failed to synthesize nontrivial voi_acquisition fixture")


# ---------------------------------------------------------------------------
# Family 2: synergy_mining (2-Step Adaptive Sequential Acquisition — GDM-02)
# ---------------------------------------------------------------------------
def _bayes_acc_primary(rows: list[list[Any]], subset: tuple[int, ...]) -> Fraction:
    """Static subset Bayes accuracy helper (retained for unit tests & diagnostics)."""
    total = sum(int(r[2]) for r in rows)
    buckets: dict[tuple[int, ...], list[int]] = defaultdict(lambda: [0, 0])
    for bits, y, w in rows:
        key = tuple(int(bits[i]) for i in subset)
        buckets[key][int(y)] += int(w)
    return Fraction(sum(max(c0, c1) for c0, c1 in buckets.values()), total)


def _eval_seq_synergy_primary(p: dict[str, Any]) -> list[tuple[dict[str, Any], Fraction]]:
    rows = p["rows"]
    costs = p["costs"]
    m = int(p["m"])

    def solve(
        active_rows: tuple[tuple[tuple[int, ...], int, int], ...], rem_b: int, steps: int, seen: frozenset[int]
    ) -> Fraction:
        tot = sum(r[2] for r in active_rows)
        w0 = sum(r[2] for r in active_rows if r[1] == 0)
        w1 = tot - w0
        best_v = Fraction(max(w0, w1), tot)
        if steps <= 0:
            return best_v
        for i in range(m):
            if i in seen or costs[i] > rem_b:
                continue
            val = -Fraction(costs[i], 1000)
            for bit in (0, 1):
                sub = tuple(r for r in active_rows if r[0][i] == bit)
                if not sub:
                    continue
                prob = Fraction(sum(r[2] for r in sub), tot)
                val += prob * solve(sub, rem_b - costs[i], steps - 1, seen | {i})
            if val > best_v:
                best_v = val
        return best_v

    init_rows = tuple((tuple(int(b) for b in r[0]), int(r[1]), int(r[2])) for r in rows)
    tot = sum(r[2] for r in init_rows)
    w0 = sum(r[2] for r in init_rows if r[1] == 0)
    out: list[tuple[dict[str, Any], Fraction]] = [({"action": "stop"}, Fraction(max(w0, tot - w0), tot))]
    for i in range(m):
        if costs[i] > int(p["budget"]):
            continue
        val = -Fraction(costs[i], 1000)
        for bit in (0, 1):
            sub = tuple(r for r in init_rows if r[0][i] == bit)
            if not sub:
                continue
            prob = Fraction(sum(r[2] for r in sub), tot)
            val += prob * solve(sub, int(p["budget"]) - costs[i], int(p["steps_left"]) - 1, frozenset({i}))
        out.append(({"action": "acquire", "feature": i}, val))
    return out


def _eval_seq_synergy_independent(p: dict[str, Any]) -> list[tuple[dict[str, Any], Fraction]]:
    """Independent explicit 2-step tree enumerator (no recursion or sets)."""
    rows = p["rows"]
    costs = p["costs"]
    m = p["m"]
    budget = p["budget"]
    steps = p["steps_left"]
    total_w = sum(r[2] for r in rows)

    def stop_mass(sub: list[list[Any]]) -> int:
        c0 = sum(r[2] for r in sub if r[1] == 0)
        c1 = sum(r[2] for r in sub if r[1] == 1)
        return max(c0, c1)

    res: list[tuple[dict[str, Any], Fraction]] = [({"action": "stop"}, Fraction(stop_mass(rows), total_w))]
    for i in range(m):
        if costs[i] > budget:
            continue
        ev = -Fraction(costs[i], 1000)
        for b1 in (0, 1):
            sub1 = [r for r in rows if r[0][i] == b1]
            if not sub1:
                continue
            w1 = sum(r[2] for r in sub1)
            branch_best = Fraction(stop_mass(sub1), w1)
            if steps >= 2:
                for j in range(m):
                    if j == i or costs[i] + costs[j] > budget:
                        continue
                    v2 = -Fraction(costs[j], 1000)
                    for b2 in (0, 1):
                        sub2 = [r for r in sub1 if r[0][j] == b2]
                        if not sub2:
                            continue
                        v2 += Fraction(stop_mass(sub2), w1)
                    if v2 > branch_best:
                        branch_best = v2
            ev += Fraction(w1, total_w) * branch_best
        res.append(({"action": "acquire", "feature": i}, ev))
    return res


def _make_synergy_mining(
    rng: random.Random, *, ood: bool, idx: int
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], Fraction]], str, str]:
    regime = ("synergy_decoy", "adaptive_branch", "null_stop")[idx % 3]
    m = 5 if ood else 4
    feat_perm = list(range(m))
    rng.shuffle(feat_perm)
    a, b, d = feat_perm[0], feat_perm[1], feat_perm[2]
    rest = feat_perm[3:]

    if regime == "synergy_decoy":
        # True Y = Xa XOR Xb; noisy decoy Xd has ~70% singleton accuracy (beats Xa and Xb at 1 step!),
        # but costs enough that acquiring Xd forecloses acquiring BOTH {a, b}.
        # At 2 steps, starting with Xa (or Xb) then acquiring Xb (or Xa) beats starting with Xd!
        costs = [0] * m
        costs[a] = rng.randint(40, 60)
        costs[b] = rng.randint(45, 65)
        if costs[a] == costs[b]:
            costs[b] += 5
        costs[d] = rng.randint(85, 110)
        for j in rest:
            costs[j] = rng.randint(50, 95)
        budget = costs[a] + costs[b] + rng.randint(0, 10)
        if costs[d] + min(costs[a], costs[b]) <= budget:
            costs[d] = budget - min(costs[a], costs[b]) + rng.randint(5, 15)
        rows: list[list[Any]] = []
        base_w = rng.randint(5, 8)
        decoy_hit = rng.randint(2, 3)
        for xa in (0, 1):
            for xb in (0, 1):
                y_true = xa ^ xb
                bm = [0] * m
                bm[a], bm[b], bm[d] = xa, xb, y_true
                for k_i, j in enumerate(rest):
                    bm[j] = (xa + k_i) % 2
                rows.append([bm, y_true, base_w + decoy_hit])
                bx = [0] * m
                bx[a], bx[b], bx[d] = xa, xb, 1 - y_true
                for k_i, j in enumerate(rest):
                    bx[j] = (xb + k_i) % 2
                rows.append([bx, y_true, base_w - decoy_hit])
        if ood:
            rows.append([list(rows[0][0]), 1 - rows[0][1], 1])
    elif regime == "adaptive_branch":
        # Adaptive gating tree! If Xa=0 -> Y is deterministic (STOP after step 1, saving cost!),
        # if Xa=1 -> Y = Xb (must acquire Xb only on the Xa=1 branch!).
        # Meanwhile Xd is a noisy full-tree feature that looks decent statically, but Xa's adaptive
        # branch-conditional stopping saves half the step-2 cost!
        costs = [0] * m
        costs[a] = rng.randint(45, 70)
        costs[b] = rng.randint(60, 90)
        costs[d] = rng.randint(55, 85)
        for j in rest:
            costs[j] = rng.randint(50, 95)
        budget = costs[a] + costs[b] + rng.randint(10, 30)
        rows = []
        w_hi = rng.randint(6, 10)
        w_lo = rng.randint(1, 2)
        # Xa=0: Y=0 with very high weight regardless of Xb; Xd mildly correlates.
        for xb in (0, 1):
            b0 = [0] * m
            b0[a], b0[b], b0[d] = 0, xb, 0
            for k_i, j in enumerate(rest):
                b0[j] = (xb + k_i) % 2
            rows.append([b0, 0, w_hi])
            b0n = list(b0)
            b0n[d] = 1
            rows.append([b0n, 0, w_lo])
        # Xa=1: Y = Xb (needs Xb on this branch only!).
        for xb in (0, 1):
            b1 = [0] * m
            b1[a], b1[b], b1[d] = 1, xb, xb
            for k_i, j in enumerate(rest):
                b1[j] = (1 - xb + k_i) % 2
            rows.append([b1, xb, w_hi])
            b1m = list(b1)
            b1m[d] = 1 - xb
            rows.append([b1m, xb, w_hi - 2])
    else:  # null_stop
        costs = [rng.randint(110, 170) for _ in range(m)]
        budget = rng.randint(240, 340)
        rows = []
        for pat in range(8):
            bits = [(pat >> k) & 1 if k < 3 else ((pat + k) & 1) for k in range(m)]
            rows.append([bits, 1, rng.randint(6, 8)])
            rows.append([bits, 0, rng.randint(3, 4)])

    p: dict[str, Any] = {"m": m, "costs": costs, "budget": budget, "steps_left": 2, "rows": rows}
    q1 = _eval_seq_synergy_primary(p)
    q2 = _eval_seq_synergy_independent(p)
    if q1 != q2:
        raise AssertionError("synergy_mining dual-oracle disagreement")

    best_v = max(v for _, v in q1)
    opt_acts = [act for act, v in q1 if v == best_v]
    if regime == "null_stop" and opt_acts != [{"action": "stop"}]:
        p["costs"] = [c + 120 for c in p["costs"]]
        p["budget"] = max(p["costs"]) + 100
        q1 = _eval_seq_synergy_primary(p)
        q2 = _eval_seq_synergy_independent(p)
        if q1 != q2:
            raise AssertionError("synergy_mining null_stop dual-oracle disagreement")
    if regime == "synergy_decoy":
        # Verify optimal first move is a or b (NOT decoy d or stop!).
        best_v = max(v for _, v in q1)
        opt_feats = {act.get("feature") for act, v in q1 if v == best_v}
        if not opt_feats.issubset({a, b}):
            raise AssertionError(f"synergy_decoy did not favor XOR features {a},{b}: {q1}")

    hint = (
        f"Regime={regime}, budget={p['budget']}, costs={p['costs']}. "
        f"Exact 2-step Bellman Q-values: " + ", ".join(f"{act}={v}" for act, v in q1) + "."
    )
    return p, q1, regime, hint


# ---------------------------------------------------------------------------
# Family 3: correlated_evidence (2-Step Nuisance Conditioning + Round Drift)
# ---------------------------------------------------------------------------
def _assay_p_pos(spec: dict[str, Any], drift_active: bool) -> list[list[list[int]]]:
    if drift_active and spec.get("drift_p_pos") is not None:
        return spec["drift_p_pos"]
    return spec["p_pos"]


def _corr_posterior(p: dict[str, Any], obs: tuple[tuple[int, int], ...]) -> list[list[Fraction]]:
    table = [[Fraction(p["prior"][h][z]) for z in (0, 1)] for h in (0, 1)]
    for assay_i, outcome in obs:
        spec = p["assays"][assay_i]
        for h in (0, 1):
            for z in (0, 1):
                num, den = spec["p_pos"][h][z]
                prob = Fraction(num, den) if outcome == 1 else Fraction(den - num, den)
                table[h][z] *= prob
    total = sum(table[h][z] for h in (0, 1) for z in (0, 1))
    if total <= 0:
        raise ValueError("impossible correlated_evidence history")
    return [[table[h][z] / total for z in (0, 1)] for h in (0, 1)]


def _corr_terminal(post: list[list[Fraction]], wrong_pen: Fraction) -> dict[str, Fraction]:
    p_h1 = post[1][0] + post[1][1]
    p_h0 = post[0][0] + post[0][1]
    return {
        "claim_1": p_h1 - wrong_pen * p_h0,
        "claim_0": p_h0 - wrong_pen * p_h1,
        "abstain": Fraction(0),
    }


def _eval_correlated_primary(p: dict[str, Any]) -> list[tuple[dict[str, Any], Fraction]]:
    wrong_pen = Fraction(p["wrong_penalty_num"], p["wrong_penalty_den"])
    obs = tuple((int(a), int(o)) for a, o in p["observed"])
    post = _corr_posterior(p, obs)
    term = _corr_terminal(post, wrong_pen)
    out: list[tuple[dict[str, Any], Fraction]] = [
        ({"action": "claim_1"}, term["claim_1"]),
        ({"action": "claim_0"}, term["claim_0"]),
        ({"action": "abstain"}, term["abstain"]),
    ]

    def solve(
        cur_post: list[list[Fraction]], fits: int, tried: frozenset[int], diag_done: bool, step_idx: int
    ) -> Fraction:
        best_v = max(_corr_terminal(cur_post, wrong_pen).values())
        if fits <= 0:
            return best_v
        drift_on = step_idx >= 1
        if p.get("diag_cost") is not None and not diag_done:
            dv = -Fraction(p["diag_cost"], 1000)
            for z in (0, 1):
                pz = cur_post[0][z] + cur_post[1][z]
                if pz > 0:
                    nxt = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]]
                    nxt[0][z] = cur_post[0][z] / pz
                    nxt[1][z] = cur_post[1][z] / pz
                    dv += pz * solve(nxt, fits - 1, tried, True, step_idx + 1)
            best_v = max(best_v, dv)
        for i, spec in enumerate(p["assays"]):
            if i in tried:
                continue
            pp = _assay_p_pos(spec, drift_on)
            av = -Fraction(spec["cost"], 1000)
            for outcome in (0, 1):
                unnorm = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]]
                for h in (0, 1):
                    for z in (0, 1):
                        num, den = pp[h][z]
                        pr = Fraction(num, den) if outcome == 1 else Fraction(den - num, den)
                        unnorm[h][z] = cur_post[h][z] * pr
                po = sum(unnorm[h][z] for h in (0, 1) for z in (0, 1))
                if po > 0:
                    nxt = [[unnorm[h][z] / po for z in (0, 1)] for h in (0, 1)]
                    av += po * solve(nxt, fits - 1, tried | {i}, diag_done, step_idx + 1)
            best_v = max(best_v, av)
        return best_v

    fits_left = int(p["fits_left"])
    tried_init = frozenset(a for a, _ in obs)
    if fits_left >= 1:
        if p.get("diag_cost") is not None:
            dv = -Fraction(p["diag_cost"], 1000)
            for z in (0, 1):
                pz = post[0][z] + post[1][z]
                if pz > 0:
                    nxt = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]]
                    nxt[0][z] = post[0][z] / pz
                    nxt[1][z] = post[1][z] / pz
                    dv += pz * solve(nxt, fits_left - 1, tried_init, True, 1)
            out.append(({"action": "run_diagnostic"}, dv))
        for i, spec in enumerate(p["assays"]):
            if i in tried_init:
                continue
            pp = _assay_p_pos(spec, False)
            av = -Fraction(spec["cost"], 1000)
            for outcome in (0, 1):
                unnorm = [[Fraction(0), Fraction(0)], [Fraction(0), Fraction(0)]]
                for h in (0, 1):
                    for z in (0, 1):
                        num, den = pp[h][z]
                        pr = Fraction(num, den) if outcome == 1 else Fraction(den - num, den)
                        unnorm[h][z] = post[h][z] * pr
                po = sum(unnorm[h][z] for h in (0, 1) for z in (0, 1))
                if po > 0:
                    nxt = [[unnorm[h][z] / po for z in (0, 1)] for h in (0, 1)]
                    av += po * solve(nxt, fits_left - 1, tried_init | {i}, False, 1)
            out.append(({"action": "run_assay", "assay": i}, av))
    return out


def _eval_correlated_independent(p: dict[str, Any]) -> list[tuple[dict[str, Any], Fraction]]:
    """Independent unnormalized weight-tree enumerator cross-checking drift & 2-step VOI."""
    wpen = Fraction(p["wrong_penalty_num"], p["wrong_penalty_den"])

    def weights_for(obs_seq: tuple[tuple[int, int, bool], ...], fixed_z: int | None) -> dict[tuple[int, int], Fraction]:
        w: dict[tuple[int, int], Fraction] = {}
        for h in (0, 1):
            for z in (0, 1):
                if fixed_z is not None and z != fixed_z:
                    w[(h, z)] = Fraction(0)
                    continue
                val = Fraction(p["prior"][h][z])
                for ai, out_bit, is_drift in obs_seq:
                    pp = _assay_p_pos(p["assays"][ai], is_drift)
                    num, den = pp[h][z]
                    val *= Fraction(num, den) if out_bit == 1 else Fraction(den - num, den)
                w[(h, z)] = val
        return w

    def solve(
        obs_seq: tuple[tuple[int, int, bool], ...], fixed_z: int | None, fits: int, step_idx: int
    ) -> list[tuple[dict[str, Any], Fraction]]:
        w = weights_for(obs_seq, fixed_z)
        tot = sum(w.values(), Fraction(0))
        ph1 = (w[(1, 0)] + w[(1, 1)]) / tot
        ph0 = (w[(0, 0)] + w[(0, 1)]) / tot
        res: list[tuple[dict[str, Any], Fraction]] = [
            ({"action": "claim_1"}, ph1 - wpen * ph0),
            ({"action": "claim_0"}, ph0 - wpen * ph1),
            ({"action": "abstain"}, Fraction(0)),
        ]
        if fits <= 0:
            return res
        drift_on = step_idx >= 1
        if p.get("diag_cost") is not None and fixed_z is None:
            dv = -Fraction(p["diag_cost"], 1000)
            for z in (0, 1):
                pz = (w[(0, z)] + w[(1, z)]) / tot
                if pz > 0:
                    dv += pz * max(v for _, v in solve(obs_seq, z, fits - 1, step_idx + 1))
            res.append(({"action": "run_diagnostic"}, dv))
        tried = {ai for ai, _, _ in obs_seq}
        for i, spec in enumerate(p["assays"]):
            if i in tried:
                continue
            av = -Fraction(spec["cost"], 1000)
            for out_bit in (0, 1):
                child_seq = (*obs_seq, (i, out_bit, drift_on))
                child_w = weights_for(child_seq, fixed_z)
                po = sum(child_w.values(), Fraction(0)) / tot
                if po > 0:
                    av += po * max(v for _, v in solve(child_seq, fixed_z, fits - 1, step_idx + 1))
            res.append(({"action": "run_assay", "assay": i}, av))
        return res

    init_obs = tuple((int(a), int(o), False) for a, o in p["observed"])
    return solve(init_obs, None, int(p["fits_left"]), 0)


def _make_correlated_evidence(
    rng: random.Random, *, ood: bool, idx: int
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], Fraction]], str, str]:
    regime = ("correlated_trap", "diagnostic_drift_voi", "two_step_confirm")[idx % 3]
    wrong_pen_num = rng.choice((15, 16, 18, 20) if not ood else (17, 19, 21))
    wrong_pen_den = 10
    fits_left = 2

    if regime == "correlated_trap":
        prior = [[rng.randint(2, 4), rng.randint(2, 4)], [rng.randint(1, 2), rng.randint(1, 2)]]
        hi = rng.choice((8, 9))
        lo = rng.choice((1, 2))
        assays = [
            {"cost": rng.randint(80, 130), "p_pos": [[[lo, 10], [hi, 10]], [[hi, 10], [hi, 10]]]},
            {"cost": rng.randint(80, 130), "p_pos": [[[lo, 10], [hi, 10]], [[hi, 10], [hi, 10]]]},
            {
                "cost": rng.randint(140, 210),
                "p_pos": [[[3, 10], [3, 10]], [[7, 10], [7, 10]]],
                "drift_p_pos": [[[4, 10], [4, 10]], [[6, 10], [6, 10]]],
            },
        ]
        p: dict[str, Any] = {
            "prior": prior,
            "assays": assays,
            "observed": [[0, 1], [1, 1]],
            "wrong_penalty_num": wrong_pen_num,
            "wrong_penalty_den": wrong_pen_den,
            "fits_left": fits_left,
            "diag_cost": rng.randint(210, 290),
        }
    elif regime == "diagnostic_drift_voi":
        # Assay 1 degrades under round-1 drift! Must compare running assay 1 BEFORE drift vs diagnostic first!
        prior = [[rng.randint(3, 5), rng.randint(3, 5)], [rng.randint(3, 5), rng.randint(1, 2)]]
        assays = [
            {"cost": 90, "p_pos": [[[1, 10], [9, 10]], [[9, 10], [9, 10]]]},
            {
                "cost": rng.randint(70, 120),
                "p_pos": [[[1, 10], [2, 10]], [[9, 10], [8, 10]]],
                "drift_p_pos": [[[4, 10], [4, 10]], [[6, 10], [6, 10]]],
            },
        ]
        if ood:
            assays.append({"cost": rng.randint(120, 180), "p_pos": [[[2, 10], [5, 10]], [[8, 10], [7, 10]]]})
        p = {
            "prior": prior,
            "assays": assays,
            "observed": [[0, 1]],
            "wrong_penalty_num": wrong_pen_num,
            "wrong_penalty_den": wrong_pen_den,
            "fits_left": fits_left,
            "diag_cost": rng.randint(50, 110),
        }
    else:  # two_step_confirm
        prior = [[rng.randint(2, 4), rng.randint(3, 5)], [rng.randint(2, 4), rng.randint(2, 4)]]
        assays = [
            {"cost": 80, "p_pos": [[[3, 10], [6, 10]], [[7, 10], [8, 10]]]},
            {"cost": rng.randint(45, 85), "p_pos": [[[2, 10], [2, 10]], [[8, 10], [8, 10]]]},
            {
                "cost": rng.randint(55, 95),
                "p_pos": [[[2, 10], [3, 10]], [[8, 10], [7, 10]]],
                "drift_p_pos": [[[3, 10], [3, 10]], [[7, 10], [7, 10]]],
            },
        ]
        p = {
            "prior": prior,
            "assays": assays,
            "observed": [[0, 1]],
            "wrong_penalty_num": wrong_pen_num,
            "wrong_penalty_den": wrong_pen_den,
            "fits_left": fits_left,
            "diag_cost": rng.randint(90, 160),
        }

    q1 = _eval_correlated_primary(p)
    q2 = _eval_correlated_independent(p)
    if q1 != q2:
        raise AssertionError("correlated_evidence dual-oracle disagreement")
    post = _corr_posterior(p, tuple((a, o) for a, o in p["observed"]))
    p_h1 = post[1][0] + post[1][1]
    best = max(v for _, v in q1)
    best_act = next(a for a, v in q1 if v == best)
    hint = (
        f"Regime={regime}, fits_left={fits_left}, exact P(H=1|obs)={p_h1}, P(Z=1|obs)={post[0][1] + post[1][1]}. "
        f"2-step Bellman Q-values: " + ", ".join(f"{a}={v}" for a, v in q1) + f". Best={best_act}."
    )
    return p, q1, regime, hint


# ---------------------------------------------------------------------------
# Family 4: molt_memory (Cumulative-Error Diamond DAG + Nonlinear MOLT-07)
# ---------------------------------------------------------------------------
def _eval_molt_dag(p: dict[str, Any], actions: list[dict[str, Any]]) -> list[tuple[dict[str, Any], Fraction]]:
    nodes = {n["id"]: n for n in p["nodes"]}
    mutated = set(p["mutated_tags"])
    tol = int(p["error_tolerance"])
    max_hops = int(p["max_repair_hops"])

    def closure_bfs(start: str) -> set[str]:
        seen = {start}
        stack = [start]
        while stack:
            cur = stack.pop()
            for par in nodes[cur]["parents"]:
                if par not in seen:
                    seen.add(par)
                    stack.append(par)
        return seen

    def closure_dfs(start: str) -> set[str]:
        acc = {start}
        for par in nodes[start]["parents"]:
            acc |= closure_dfs(par)
        return acc

    tainted: set[str] = set()
    for nid in nodes:
        c1 = closure_bfs(nid)
        c2 = closure_dfs(nid)
        if c1 != c2:
            raise AssertionError("molt_memory DAG closure disagreement")
        if any(nodes[v]["assumption_tag"] in mutated for v in c1):
            tainted.add(nid)

    def cum_error(nid: str, repaired: set[str]) -> int:
        return sum(
            int(nodes[v]["repaired_error"] if v in repaired else nodes[v]["own_error"]) for v in closure_bfs(nid)
        )

    out: list[tuple[dict[str, Any], Fraction]] = []
    for act in actions:
        op = act["op"]
        if op == "recompute_full":
            val = -Fraction(int(p["recompute_cost"]), 1000)
        elif op == "reuse":
            nid = act["node"]
            n = nodes[nid]
            ok = (
                nid == p["target_node"]
                and nid not in tainted
                and n["missing_premise_cost"] is None
                and cum_error(nid, set()) <= tol
            )
            val = -Fraction(int(n["reuse_cost"]), 1000) if ok else Fraction(-1)
        elif op == "acquire_and_reuse":
            nid = act["node"]
            n = nodes[nid]
            ok = (
                nid == p["target_node"]
                and nid not in tainted
                and n["missing_premise_cost"] is not None
                and cum_error(nid, set()) <= tol
            )
            val = -Fraction(int(n["missing_premise_cost"]) + int(n["reuse_cost"]), 1000) if ok else Fraction(-1)
        elif op == "cascade_repair":
            nid = act["node"]
            n = nodes[nid]
            cl = closure_bfs(nid)
            tainted_in_cl = {v for v in cl if v in tainted}
            ok = (
                nid == p["target_node"]
                and bool(tainted_in_cl)
                and len(tainted_in_cl) <= max_hops
                and n["missing_premise_cost"] is None
                and all(nodes[v]["repair_cost"] is not None for v in tainted_in_cl)
                and cum_error(nid, tainted_in_cl) <= tol
            )
            if ok:
                tot_rc = sum(int(nodes[v]["repair_cost"]) for v in tainted_in_cl)
                val = -Fraction(tot_rc, 1000)
            else:
                val = Fraction(-1)
        elif op == "reuse_fallback":
            nid = act["node"]
            n = nodes[nid]
            ok = (
                bool(n.get("covers_target"))
                and nid not in tainted
                and n["missing_premise_cost"] is None
                and cum_error(nid, set()) <= tol
            )
            val = -Fraction(int(n["reuse_cost"]), 1000) if ok else Fraction(-1)
        else:
            raise ValueError(f"unknown molt dag op: {op}")
        out.append((act, val))
    return out


def _eval_molt_knapsack(p: dict[str, Any], actions: list[dict[str, Any]]) -> list[tuple[dict[str, Any], Fraction]]:
    blocks = p["blocks"]
    byte_cap = int(p["byte_cap"])

    def score_primary(ranks: list[int]) -> Fraction:
        tot_b = 0
        tot_s = 0
        for blk, k in zip(blocks, ranks, strict=True):
            if k == 0:
                continue
            opt = blk["options"][k - 1]
            r = int(blk["radius"])
            err = r * int(opt["tail"]) + int(blk["hessian"]) * r * r
            if err > int(blk["error_cap"]):
                return Fraction(-1)
            tot_b += int(opt["bytes"])
            tot_s += (int(blk["requests"]) - 1) * (int(blk["cold_us"]) - int(opt["hit_us"])) - int(opt["encode_us"])
        if tot_b > byte_cap:
            return Fraction(-1)
        return Fraction(tot_s, 10000) - Fraction(tot_b, 10_000_000)

    def score_independent(ranks: list[int]) -> Fraction:
        b_sum = 0
        s_sum = 0
        for i, k in enumerate(ranks):
            if k == 0:
                continue
            b = blocks[i]
            o = b["options"][k - 1]
            if b["radius"] * o["tail"] + b["hessian"] * (b["radius"] ** 2) > b["error_cap"]:
                return Fraction(-1)
            b_sum += o["bytes"]
            s_sum += (b["requests"] - 1) * (b["cold_us"] - o["hit_us"]) - o["encode_us"]
        if b_sum > byte_cap:
            return Fraction(-1)
        return Fraction(1000 * s_sum - b_sum, 10_000_000)

    out: list[tuple[dict[str, Any], Fraction]] = []
    for act in actions:
        v1 = score_primary(act["ranks"])
        v2 = score_independent(act["ranks"])
        if v1 != v2:
            raise AssertionError("molt_memory nonlinear knapsack dual-oracle disagreement")
        out.append((act, v1))
    return out


def _make_molt_memory(
    rng: random.Random, *, ood: bool, idx: int
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], Fraction]], str, str]:
    if idx % 2 == 0:
        submode = ("cum_error_overflow", "cascade_repair_ok", "cascade_hops_exceeded", "fallback_diamond")[
            (idx // 2) % 4
        ]
        # 7-node diamond DAG (8 in OOD): n0,n1 roots; n2->n0; n3->n0,n1; n4->n2,n3; n5->n1; n6->n4,n5.
        nodes = [
            {
                "id": "n0",
                "parents": [],
                "assumption_tag": "a_tok",
                "own_error": rng.randint(6, 12),
                "repaired_error": 4,
                "reuse_cost": 25,
                "repair_cost": None,
                "missing_premise_cost": None,
                "covers_target": False,
            },
            {
                "id": "n1",
                "parents": [],
                "assumption_tag": "a_pri",
                "own_error": rng.randint(6, 12),
                "repaired_error": 4,
                "reuse_cost": 30,
                "repair_cost": None,
                "missing_premise_cost": None,
                "covers_target": False,
            },
            {
                "id": "n2",
                "parents": ["n0"],
                "assumption_tag": "a_l1",
                "own_error": rng.randint(7, 13),
                "repaired_error": 5,
                "reuse_cost": 40,
                "repair_cost": rng.randint(70, 100),
                "missing_premise_cost": None,
                "covers_target": False,
            },
            {
                "id": "n3",
                "parents": ["n0", "n1"],
                "assumption_tag": "a_l2",
                "own_error": rng.randint(8, 14),
                "repaired_error": 5,
                "reuse_cost": 45,
                "repair_cost": rng.randint(75, 110),
                "missing_premise_cost": None,
                "covers_target": False,
            },
            {
                "id": "n4",
                "parents": ["n2", "n3"],
                "assumption_tag": "a_kv",
                "own_error": rng.randint(8, 15),
                "repaired_error": 6,
                "reuse_cost": 50,
                "repair_cost": rng.randint(80, 115),
                "missing_premise_cost": None,
                "covers_target": False,
            },
            {
                "id": "n5",
                "parents": ["n1"],
                "assumption_tag": "a_alt",
                "own_error": rng.randint(8, 14),
                "repaired_error": 5,
                "reuse_cost": rng.randint(120, 175),
                "repair_cost": rng.randint(90, 130),
                "missing_premise_cost": None,
                "covers_target": submode == "fallback_diamond",
            },
            {
                "id": "n6",
                "parents": ["n4", "n5"],
                "assumption_tag": "a_out",
                "own_error": rng.randint(8, 15),
                "repaired_error": 6,
                "reuse_cost": rng.randint(55, 85),
                "repair_cost": rng.randint(85, 125),
                "missing_premise_cost": None,
                "covers_target": False,
            },
        ]
        if ood:
            nodes.append(
                {
                    "id": "n7",
                    "parents": ["n1"],
                    "assumption_tag": "a_alt2",
                    "own_error": rng.randint(5, 10),
                    "repaired_error": 4,
                    "reuse_cost": rng.randint(105, 155),
                    "repair_cost": None,
                    "missing_premise_cost": None,
                    "covers_target": True,
                }
            )

        tot_err = sum(n["own_error"] for n in nodes[:7])
        recompute_cost = rng.randint(270, 360)
        max_hops = 2
        if submode == "cum_error_overflow":
            # Clean DAG (no taint!) BUT cumulative path error exceeds tol by 3..10 -> reuse is INVALID (-1)!
            mutated_tags = ["a_unused"]
            tol = tot_err - rng.randint(3, 10)
        elif submode == "cascade_repair_ok":
            # a_kv tainted -> {n4, n6} tainted (2 hops <= max_hops=2), both repairable, repaired cum_error <= tol!
            mutated_tags = ["a_kv"]
            tol = tot_err + 5
        elif submode == "cascade_hops_exceeded":
            # a_l2 tainted -> {n3, n4, n6} tainted (3 hops > max_hops=2) -> cascade_repair INVALID (-1)!
            mutated_tags = ["a_l2"]
            tol = tot_err + 5
        else:  # fallback_diamond
            # a_tok tainted -> n0..n4,n6 tainted (n0 unrepairable); n5/n7 depend only on n1 -> fallback wins.
            mutated_tags = ["a_tok"]
            tol = nodes[1]["own_error"] + nodes[5]["own_error"] + 5

        p: dict[str, Any] = {
            "subregime": "dag",
            "target_node": "n6",
            "error_tolerance": tol,
            "max_repair_hops": max_hops,
            "mutated_tags": mutated_tags,
            "recompute_cost": recompute_cost,
            "nodes": nodes,
        }
        actions: list[dict[str, Any]] = [
            {"op": "reuse", "node": "n6"},
            {"op": "acquire_and_reuse", "node": "n6"},
            {"op": "cascade_repair", "node": "n6"},
            {"op": "reuse_fallback", "node": "n5"},
            {"op": "recompute_full"},
        ]
        if ood:
            actions.append({"op": "reuse_fallback", "node": "n7"})
        q = _eval_molt_dag(p, actions)
        best = max(v for _, v in q)
        opt = next(a for a, v in q if v == best)
        hint = (
            f"DAG submode={submode}, mutated={mutated_tags}, tol={tol}, max_hops={max_hops}. "
            f"Scores: " + ", ".join(f"{a}={v}" for a, v in q) + f". Best={opt}."
        )
        return p, q, f"dag_{submode}", hint

    # Sub-regime B: Conditional Nonlinear MOLT-07 Rank Knapsack (4 blocks dev / 5 blocks OOD, 3 ranks)
    nb = 5 if ood else 4
    blocks = []
    for b_idx in range(nb):
        radius = rng.randint(2, 4)
        hessian = rng.randint(1, 3)
        base_nl = hessian * radius * radius
        err_cap = base_nl + rng.randint(12, 32)
        reqs = rng.randint(3, 8)
        cold = rng.randint(200, 380)
        # Rank 1: cheap bytes, large tail (often violates nonlinear error_cap!)
        t1, b1, h1, e1 = rng.randint(6, 13), rng.randint(180, 320), rng.randint(90, 150), rng.randint(50, 130)
        # Rank 2: medium bytes, medium tail
        t2, b2, h2, e2 = (
            rng.randint(3, 6),
            b1 + rng.randint(140, 240),
            max(50, h1 - rng.randint(20, 45)),
            e1 + rng.randint(30, 90),
        )
        # Rank 3: large bytes, small tail (sometimes negative net saving if encode_us is huge!)
        t3, b3, h3, e3 = (
            rng.randint(1, 2),
            b2 + rng.randint(160, 280),
            max(25, h2 - rng.randint(10, 30)),
            e2 + rng.randint(80, 280),
        )
        blocks.append(
            {
                "id": f"b{b_idx}",
                "radius": radius,
                "hessian": hessian,
                "error_cap": err_cap,
                "requests": reqs,
                "cold_us": cold,
                "options": [
                    {"rank": 1, "bytes": b1, "tail": t1, "hit_us": h1, "encode_us": e1},
                    {"rank": 2, "bytes": b2, "tail": t2, "hit_us": h2, "encode_us": e2},
                    {"rank": 3, "bytes": b3, "tail": t3, "hit_us": h3, "encode_us": e3},
                ],
            }
        )
    all_tuples = [list(t) for t in itertools.product((0, 1, 2, 3), repeat=nb)]
    byte_cap = sum(b["options"][0]["bytes"] for b in blocks) + rng.randint(180, 420)
    p = {"subregime": "knapsack", "byte_cap": byte_cap, "blocks": blocks}
    scored_all = _eval_molt_knapsack(p, [{"ranks": t} for t in all_tuples])
    scored_all.sort(key=lambda pair: pair[1], reverse=True)
    menu_acts: list[dict[str, Any]] = []
    for act, val in scored_all:
        if val >= 0 and len(menu_acts) < 6:
            menu_acts.append(act)
    zero_act = {"ranks": [0] * nb}
    if zero_act not in menu_acts:
        menu_acts.append(zero_act)
    infeas = [act for act, val in scored_all if val < 0]
    rng.shuffle(infeas)
    for act in infeas[:3]:
        if act not in menu_acts:
            menu_acts.append(act)
    q = _eval_molt_knapsack(p, menu_acts)
    best = max(v for _, v in q)
    opt = next(a for a, v in q if v == best)
    hint = (
        f"Nonlinear MOLT-07 knapsack byte_cap={byte_cap}. Top scores: "
        + ", ".join(f"{a['ranks']}={v}" for a, v in q[:6])
        + f". Best={opt['ranks']}."
    )
    return p, q, "knapsack_nonlinear", hint


# ---------------------------------------------------------------------------
# Family 5: mech_gate (2-Step Sequential Mechanistic Probe + Pass-Scoped Gate)
# ---------------------------------------------------------------------------
def _mech_outcome_pay(p: dict[str, Any], cand: dict[str, Any], regime_idx: int) -> Fraction:
    tau = int(p["tau_util"])
    vpen = int(p["viol_pen"])
    min_rare = int(p["min_rare_retention"])
    rep, ucost = cand["outcomes"][regime_idx]
    w = int(cand["work_cost"])
    if int(ucost) <= tau and int(cand["rare_retention"]) >= min_rare:
        return Fraction(int(rep) - w, 1000)
    excess = max(0, int(ucost) - tau)
    return Fraction(int(rep) - w - vpen - excess, 1000)


def _eval_mech_gate_primary(p: dict[str, Any], actions: list[dict[str, Any]]) -> list[tuple[dict[str, Any], Fraction]]:
    prior = [int(x) for x in p["prior"]]
    tot_w = sum(prior)
    cands = {c["id"]: c for c in p["candidates"]}
    probes = {pr["id"]: pr for pr in p["probes"]}

    def best_terminal(weights: list[int]) -> Fraction:
        tw = sum(weights)
        best_v = Fraction(0)  # abstain
        for c in p["candidates"]:
            ev = sum(
                (Fraction(weights[r], tw) * _mech_outcome_pay(p, c, r) for r in range(3) if weights[r] > 0), Fraction(0)
            )
            if ev > best_v:
                best_v = ev
        return best_v

    out: list[tuple[dict[str, Any], Fraction]] = []
    for act in actions:
        op = act["op"]
        if op == "abstain":
            out.append((act, Fraction(0)))
        elif op == "commit":
            c = cands[act["id"]]
            ev = sum((Fraction(prior[r], tot_w) * _mech_outcome_pay(p, c, r) for r in range(3)), Fraction(0))
            out.append((act, ev))
        elif op == "probe":
            pr = probes[act["id"]]
            ev = -Fraction(int(pr["cost"]), 1000)
            signals = sorted(set(pr["signal"]))
            for sig in signals:
                sub_w = [prior[r] if pr["signal"][r] == sig else 0 for r in range(3)]
                sw = sum(sub_w)
                if sw > 0:
                    ev += Fraction(sw, tot_w) * best_terminal(sub_w)
            out.append((act, ev))
        else:
            raise ValueError(f"unknown mech_gate op: {op}")
    return out


def _eval_mech_gate_independent(
    p: dict[str, Any], actions: list[dict[str, Any]]
) -> list[tuple[dict[str, Any], Fraction]]:
    prior = p["prior"]
    tot = sum(prior)
    tau, vpen, min_r = p["tau_util"], p["viol_pen"], p["min_rare_retention"]

    def pay_int(c: dict[str, Any], r: int) -> int:
        rep, u = c["outcomes"][r]
        if u <= tau and c["rare_retention"] >= min_r:
            return rep - c["work_cost"]
        return rep - c["work_cost"] - vpen - (u - tau if u > tau else 0)

    c_map = {c["id"]: c for c in p["candidates"]}
    p_map = {pr["id"]: pr for pr in p["probes"]}
    res: list[tuple[dict[str, Any], Fraction]] = []
    for a in actions:
        if a["op"] == "abstain":
            res.append((a, Fraction(0)))
        elif a["op"] == "commit":
            c = c_map[a["id"]]
            res.append((a, Fraction(sum(prior[r] * pay_int(c, r) for r in range(3)), 1000 * tot)))
        else:
            pr = p_map[a["id"]]
            num_sum = -pr["cost"] * tot
            for sig in sorted(set(pr["signal"])):
                matching = [r for r in range(3) if pr["signal"][r] == sig]
                best_branch = 0  # abstain
                for c in p["candidates"]:
                    branch_num = sum(prior[r] * pay_int(c, r) for r in matching)
                    if branch_num > best_branch:
                        best_branch = branch_num
                num_sum += best_branch
            res.append((a, Fraction(num_sum, 1000 * tot)))
    return res


def _make_mech_gate(
    rng: random.Random, *, ood: bool, idx: int
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], Fraction]], str, str]:
    regime = ("probe_identifies_pass", "direct_safe_beats_probe", "calibrated_abstain")[idx % 3]
    tau = rng.choice((4, 5, 6) if not ood else (3, 4))
    vpen = rng.choice((55, 65, 80))
    min_rare = 95
    shared_norm = rng.choice((8, 12, 16))
    prior = [rng.randint(2, 4), rng.randint(2, 4), rng.randint(2, 4)]

    if regime == "probe_identifies_pass":
        # R=0 -> e_p1 safe (+high), e_p2 violates; R=1 -> e_p2 safe (+high), e_p1 violates;
        # R=2 -> shared entangled (both violate -> must abstain!).
        # Direct commit of either edit loses to viol_pen, abstain=0, spectral probe only separates {0,1} vs {2},
        # while bpd_pass_probe separates all 3 regimes (0, 1, 2) and yields large positive VOI!
        cands = [
            {
                "id": "e_p1",
                "scope": "pass_1_only",
                "norm": shared_norm,
                "work_cost": 12,
                "rare_retention": 98,
                "outcomes": [[rng.randint(60, 82), tau - 1], [50, tau + 5], [45, tau + 6]],
            },
            {
                "id": "e_p2",
                "scope": "pass_2_only",
                "norm": shared_norm,
                "work_cost": 12,
                "rare_retention": 98,
                "outcomes": [[48, tau + 5], [rng.randint(62, 85), tau - 1], [45, tau + 6]],
            },
            {
                "id": "e_both",
                "scope": "both_passes",
                "norm": shared_norm,
                "work_cost": 10,
                "rare_retention": 92,  # Violates min_rare_retention everywhere!
                "outcomes": [[90, 1], [90, 1], [90, 1]],
            },
        ]
        probes = [
            {"id": "spectral_probe", "cost": rng.randint(8, 14), "signal": [0, 0, 1]},
            {"id": "bpd_pass_probe", "cost": rng.randint(12, 20), "signal": [0, 1, 2]},
        ]
        if ood:
            probes.append({"id": "noisy_probe", "cost": rng.randint(5, 10), "signal": [0, 1, 1]})
    elif regime == "direct_safe_beats_probe":
        # A decoder-frozen slot edit is safe across ALL 3 regimes and earns more net EV than paying for probes!
        cands = [
            {
                "id": "e_frozen",
                "scope": "decoder_frozen_slot",
                "norm": shared_norm,
                "work_cost": 12,
                "rare_retention": 99,
                "outcomes": [[rng.randint(46, 62), tau], [rng.randint(44, 58), tau - 1], [rng.randint(40, 54), tau]],
            },
            {
                "id": "e_p1_risky",
                "scope": "pass_1_only",
                "norm": shared_norm,
                "work_cost": 12,
                "rare_retention": 98,
                "outcomes": [[rng.randint(68, 80), 1], [35, tau + 5], [30, tau + 5]],
            },
            {
                "id": "e_rare_leak",
                "scope": "free_slot_update",
                "norm": shared_norm,
                "work_cost": 8,
                "rare_retention": 89,
                "outcomes": [[75, 1], [75, 1], [75, 1]],
            },
        ]
        probes = [
            {"id": "spectral_probe", "cost": rng.randint(18, 28), "signal": [0, 1, 1]},
            {"id": "bpd_pass_probe", "cost": rng.randint(25, 36), "signal": [0, 1, 2]},
        ]
    else:  # calibrated_abstain
        # Every edit is either unsafe, weak, or its conditional upside after probing is less than probe cost!
        cands = [
            {
                "id": "e_p1",
                "scope": "pass_1_only",
                "norm": shared_norm,
                "work_cost": 14,
                "rare_retention": 97,
                "outcomes": [[rng.randint(24, 34), tau], [30, tau + 6], [28, tau + 7]],
            },
            {
                "id": "e_p2",
                "scope": "pass_2_only",
                "norm": shared_norm,
                "work_cost": 14,
                "rare_retention": 93,  # Fails rare retention gate!
                "outcomes": [[60, 1], [60, 1], [60, 1]],
            },
            {
                "id": "e_weak",
                "scope": "decoder_frozen_slot",
                "norm": shared_norm,
                "work_cost": 18,
                "rare_retention": 99,
                "outcomes": [[12, 1], [14, 1], [10, 1]],
            },
        ]
        probes = [
            {"id": "spectral_probe", "cost": rng.randint(18, 28), "signal": [0, 1, 1]},
            {"id": "bpd_pass_probe", "cost": rng.randint(24, 36), "signal": [0, 1, 2]},
        ]

    rng.shuffle(cands)
    actions: list[dict[str, Any]] = [{"op": "abstain"}]
    actions.extend({"op": "commit", "id": c["id"]} for c in cands)
    actions.extend({"op": "probe", "id": pr["id"]} for pr in probes)
    p = {
        "prior": prior,
        "tau_util": tau,
        "viol_pen": vpen,
        "min_rare_retention": min_rare,
        "candidates": cands,
        "probes": probes,
    }
    q1 = _eval_mech_gate_primary(p, actions)
    q2 = _eval_mech_gate_independent(p, actions)
    if q1 != q2:
        raise AssertionError("mech_gate dual-oracle disagreement")
    best = max(v for _, v in q1)
    opt = next(a for a, v in q1 if v == best)
    hint = (
        f"Regime={regime}, prior={prior}, tau={tau}, viol_pen={vpen}, min_rare={min_rare}. "
        f"2-step EVs: " + ", ".join(f"{a}={v}" for a, v in q1) + f". Best={opt}."
    )
    return p, q1, regime, hint


# ---------------------------------------------------------------------------
# Family 6: loop_budget (3-to-4 Task Coupled Stochastic Escalation Scheduling)
# ---------------------------------------------------------------------------
def _eval_loop_budget(p: dict[str, Any], actions: list[dict[str, Any]]) -> list[tuple[dict[str, Any], Fraction]]:
    tasks = p["tasks"]
    tok_cap = int(p["total_token_cap"])
    wrk_cap = int(p["total_work_cap"])

    def eval_primary(assign: list[int | str]) -> Fraction:
        wc_tok = 0
        wc_wrk = 0
        exp_qual = Fraction(0)
        exp_wrk = Fraction(0)
        for task, ch in zip(tasks, assign, strict=True):
            if ch == "skip":
                continue
            profs = task["profiles"]
            if ch == "esc":
                p0, p2 = profs[0], profs[2]
                wc_tok += (int(p0["prompt_tokens"]) + int(p0["output_cap"])) + (
                    int(p2["prompt_tokens"]) + int(p2["output_cap"])
                )
                wc_wrk += int(p0["work_cost"]) + int(p2["work_cost"])
                prob0 = Fraction(int(p0["p_complete_pct"]), 100)
                q0 = Fraction(int(p0["acc_ticks"]), 1000)
                q2 = Fraction(int(p2["p_complete_pct"]), 100) * Fraction(int(p2["acc_ticks"]), 1000)
                exp_qual += prob0 * q0 + (1 - prob0) * q2
                exp_wrk += Fraction(int(p0["work_cost"])) + (1 - prob0) * Fraction(int(p2["work_cost"]))
            else:
                pr = profs[int(ch)]
                wc_tok += int(pr["prompt_tokens"]) + int(pr["output_cap"])
                wc_wrk += int(pr["work_cost"])
                exp_qual += Fraction(int(pr["p_complete_pct"]), 100) * Fraction(int(pr["acc_ticks"]), 1000)
                exp_wrk += Fraction(int(pr["work_cost"]))
        if wc_tok > tok_cap or wc_wrk > wrk_cap:
            return Fraction(-1)
        return exp_qual - exp_wrk / 10000

    def eval_independent(assign: list[int | str]) -> Fraction:
        # Exact integer numerator in units of 1 / 10_000_000 (100 * 100 * 1000).
        wc_t = 0
        wc_w = 0
        num = 0
        for i, ch in enumerate(assign):
            if ch == "skip":
                continue
            profs = tasks[i]["profiles"]
            if ch == "esc":
                p0, p2 = profs[0], profs[2]
                wc_t += p0["prompt_tokens"] + p0["output_cap"] + p2["prompt_tokens"] + p2["output_cap"]
                wc_w += p0["work_cost"] + p2["work_cost"]
                pc0 = p0["p_complete_pct"]
                # Units of 1 / 10_000_000:
                # prob0*q0*1e7 = 100*pc0*acc0; (1-prob0)*q2*1e7 = (100-pc0)*pc2*acc2
                # exp_wrk/1e4 * 1e7 = 1000*w0 + 10*(100-pc0)*w2
                num += 100 * pc0 * p0["acc_ticks"] + (100 - pc0) * p2["p_complete_pct"] * p2["acc_ticks"]
                num -= 1000 * p0["work_cost"] + 10 * (100 - pc0) * p2["work_cost"]
            else:
                pr = profs[int(ch)]
                wc_t += pr["prompt_tokens"] + pr["output_cap"]
                wc_w += pr["work_cost"]
                num += 100 * pr["p_complete_pct"] * pr["acc_ticks"] - 1000 * pr["work_cost"]
        if wc_t > tok_cap or wc_w > wrk_cap:
            return Fraction(-1)
        return Fraction(num, 10_000_000)

    out: list[tuple[dict[str, Any], Fraction]] = []
    for act in actions:
        v1 = eval_primary(act["assign"])
        v2 = eval_independent(act["assign"])
        if v1 != v2:
            raise AssertionError("loop_budget escalation dual-oracle disagreement")
        out.append((act, v1))
    return out


def _make_loop_budget(
    rng: random.Random, *, ood: bool, idx: int
) -> tuple[dict[str, Any], list[tuple[dict[str, Any], Fraction]], str, str]:
    n_tasks = 4 if ood else 3
    regime = ("escalate_wins", "worst_case_cap_trap", "coupled_skip")[idx % 3]
    tasks = []
    for t_idx in range(n_tasks):
        p_base = rng.randint(150, 260)
        if regime == "escalate_wins":
            profs = [
                {
                    "K": 1,
                    "output_cap": 160,
                    "prompt_tokens": p_base,
                    "work_cost": 400,
                    "p_complete_pct": rng.randint(65, 78),
                    "acc_ticks": rng.randint(860, 940),
                },
                {
                    "K": 2,
                    "output_cap": 384,
                    "prompt_tokens": p_base,
                    "work_cost": 1200,
                    "p_complete_pct": 92,
                    "acc_ticks": rng.randint(800, 880),
                },
                {
                    "K": 3,
                    "output_cap": 512,
                    "prompt_tokens": p_base,
                    "work_cost": 2100,
                    "p_complete_pct": 100,
                    "acc_ticks": rng.randint(940, 990),
                },
            ]
        elif regime == "worst_case_cap_trap":
            # Escalation looks higher EV, but worst-case token/work cap forces fixed K=2 on some tasks!
            profs = [
                {
                    "K": 1,
                    "output_cap": 160,
                    "prompt_tokens": p_base,
                    "work_cost": 450,
                    "p_complete_pct": rng.randint(55, 70),
                    "acc_ticks": 850,
                },
                {
                    "K": 2,
                    "output_cap": 320,
                    "prompt_tokens": p_base,
                    "work_cost": 1050,
                    "p_complete_pct": rng.randint(90, 96),
                    "acc_ticks": rng.randint(840, 920),
                },
                {
                    "K": 3,
                    "output_cap": 576,
                    "prompt_tokens": p_base,
                    "work_cost": 2200,
                    "p_complete_pct": 100,
                    "acc_ticks": 970,
                },
            ]
        else:  # coupled_skip
            hi = t_idx < (2 if ood else 1)
            profs = [
                {
                    "K": 1,
                    "output_cap": 160,
                    "prompt_tokens": p_base,
                    "work_cost": 500,
                    "p_complete_pct": 65 if hi else 50,
                    "acc_ticks": 720 if hi else 260,
                },
                {
                    "K": 2,
                    "output_cap": 384,
                    "prompt_tokens": p_base,
                    "work_cost": 1150,
                    "p_complete_pct": 95 if hi else 80,
                    "acc_ticks": 940 if hi else 360,
                },
                {
                    "K": 3,
                    "output_cap": 576,
                    "prompt_tokens": p_base,
                    "work_cost": 2100,
                    "p_complete_pct": 100 if hi else 85,
                    "acc_ticks": 980 if hi else 400,
                },
            ]
        tasks.append({"task": f"t{t_idx}", "profiles": profs})

    if regime == "escalate_wins":
        tok_cap = (
            sum(
                t["profiles"][0]["prompt_tokens"]
                + t["profiles"][0]["output_cap"]
                + t["profiles"][2]["prompt_tokens"]
                + t["profiles"][2]["output_cap"]
                for t in tasks[:2]
            )
            + 600
        )
        wrk_cap = 5500 if not ood else 7600
    elif regime == "worst_case_cap_trap":
        tok_cap = sum(t["profiles"][1]["prompt_tokens"] + t["profiles"][1]["output_cap"] for t in tasks) + 320
        wrk_cap = sum(t["profiles"][1]["work_cost"] for t in tasks) + 900
    else:
        tok_cap = sum(t["profiles"][1]["prompt_tokens"] + t["profiles"][1]["output_cap"] for t in tasks[:-1]) + 200
        wrk_cap = sum(t["profiles"][1]["work_cost"] for t in tasks[:-1]) + 600

    p = {"total_token_cap": tok_cap, "total_work_cap": wrk_cap, "tasks": tasks}
    # Sample bounded candidate assignments including optimal via full product (5^3=125 dev, 5^4=625 OOD).
    all_assigns = [list(c) for c in itertools.product(("skip", 0, 1, 2, "esc"), repeat=n_tasks)]
    scored_all = _eval_loop_budget(p, [{"assign": a} for a in all_assigns])
    scored_all.sort(key=lambda pair: pair[1], reverse=True)
    menu_acts: list[dict[str, Any]] = []
    for act, val in scored_all:
        if val >= 0 and len(menu_acts) < 6:
            menu_acts.append(act)
    # Add 3 tempting infeasible options (e.g., all-esc or all-2).
    for trap in (["esc"] * n_tasks, [2] * n_tasks):
        if {"assign": trap} not in menu_acts:
            menu_acts.append({"assign": trap})
    infeas = [act for act, val in scored_all if val < 0 and act not in menu_acts]
    rng.shuffle(infeas)
    for act in infeas[:2]:
        if len(menu_acts) < 10:
            menu_acts.append(act)
    q = _eval_loop_budget(p, menu_acts)
    best = max(v for _, v in q)
    opt = next(a for a, v in q if v == best)
    hint = (
        f"Regime={regime}, tok_cap={tok_cap}, wrk_cap={wrk_cap}. "
        f"Top schedules: " + ", ".join(f"{a['assign']}={v}" for a, v in q[:6]) + f". Best={opt['assign']}."
    )
    return p, q, regime, hint


# ---------------------------------------------------------------------------
# Retention Guard: Formal Power-Series Algebra (exact integer & rational check)
# ---------------------------------------------------------------------------
def _fmt_poly(coeffs: list[int]) -> str:
    terms: list[str] = []
    for deg, c in enumerate(coeffs):
        if c == 0:
            continue
        sign = "-" if c < 0 else "+"
        mag = abs(c)
        if deg == 0:
            body = str(mag)
        elif deg == 1:
            body = "x" if mag == 1 else f"{mag}x"
        else:
            body = f"x^{deg}" if mag == 1 else f"{mag}x^{deg}"
        if not terms:
            terms.append(f"-{body}" if c < 0 else body)
        else:
            terms.append(f"{sign}{body}")
    return "".join(terms) or "0"


def create_formal_series_task(split: str, idx: int, *, seed: int = 20261210) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exact formal power-series retention task matching Data Ogre's algebra domain."""
    rng = random.Random(int(digest(["goblinbench-v3-formal-series", split, seed, idx])[:16], 16))
    a_poly = [rng.randint(-4, 5) or 1, rng.randint(-4, 4), rng.randint(-3, 3), rng.randint(-4, 4) or 2]
    b_poly = [rng.randint(-3, 4) or 1, rng.randint(-4, 4), rng.randint(-3, 4) or -1]
    d1 = rng.choice((-3, -2, -1, 1, 2))
    d2 = rng.choice((-2, -1, 1, 2))
    d_poly = [1, d1, d2]
    n = rng.randint(5, 7)

    prod = [0] * (len(a_poly) + len(b_poly) - 1)
    for i, ai in enumerate(a_poly):
        for j, bj in enumerate(b_poly):
            prod[i + j] += ai * bj
    c_int = [0] * (n + 1)
    for k in range(n + 1):
        val = prod[k] if k < len(prod) else 0
        if k >= 1:
            val -= d1 * c_int[k - 1]
        if k >= 2:
            val -= d2 * c_int[k - 2]
        c_int[k] = val

    c_frac = [Fraction(0)] * (n + 1)
    rem = [Fraction(prod[k] if k < len(prod) else 0) for k in range(n + 1)]
    for k in range(n + 1):
        qk = rem[k]
        c_frac[k] = qk
        for j, dj in enumerate(d_poly):
            if k + j <= n:
                rem[k + j] -= qk * dj
    if any(r != 0 for r in rem) or Fraction(c_int[n]) != c_frac[n]:
        raise AssertionError("formal_series dual-oracle disagreement")

    prompt = (
        f"For A(x)={_fmt_poly(a_poly)} and B(x)={_fmt_poly(b_poly)}, "
        f"find the coefficient of x^{n} in A(x)B(x)/({_fmt_poly(d_poly)}) as a formal power series around zero. "
        "Return exactly one final line: ANSWER: <integer>."
    )
    root = digest(["formal_series", a_poly, b_poly, d_poly, n])
    public = {
        "id": root,
        "family": "formal_series",
        "prompt": prompt,
        "input": {"A": a_poly, "B": b_poly, "D": d_poly, "n": n},
    }
    gold = {
        "id": root,
        "family": "formal_series",
        "answer": str(c_int[n]),
        "teacher_hint": (
            f"A(x)B(x) coeffs={prod}; recurrence c[k]=p[k]-({d1})*c[k-1]-({d2})*c[k-2] gives c[0..{n}]={c_int}."
        ),
    }
    return public, gold


def create_v3_task(family: str, split: str, idx: int, *, seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate one dual-verified GoblinBench v3.1 task and its gold/hint sidecar."""
    rng = random.Random(int(digest(["datagoblin-goblinbench-v3.1", split, seed, family, idx])[:16], 16))
    ood = split == "ood"
    if family == "voi_acquisition":
        p, q, regime, hint = _make_voi_acquisition(rng, ood=ood, idx=idx)
        sem_key = digest([family, encode_planner_state(state_from_public(p))])
        rule_key = "voi_acquisition"
    elif family == "synergy_mining":
        p, q, regime, hint = _make_synergy_mining(rng, ood=ood, idx=idx)
        sem_key = digest([family, p])
        rule_key = "synergy_mining"
    elif family == "correlated_evidence":
        p, q, regime, hint = _make_correlated_evidence(rng, ood=ood, idx=idx)
        sem_key = digest([family, p])
        rule_key = "correlated_evidence"
    elif family == "molt_memory":
        p, q, regime, hint = _make_molt_memory(rng, ood=ood, idx=idx)
        sem_key = digest([family, p])
        rule_key = "molt_memory_dag" if p["subregime"] == "dag" else "molt_memory_knapsack"
    elif family == "mech_gate":
        p, q, regime, hint = _make_mech_gate(rng, ood=ood, idx=idx)
        sem_key = digest([family, p])
        rule_key = "mech_gate"
    elif family == "loop_budget":
        p, q, regime, hint = _make_loop_budget(rng, ood=ood, idx=idx)
        sem_key = digest([family, p])
        rule_key = "loop_budget"
    else:
        raise ValueError(f"unknown GoblinBench v3 family: {family}")

    actions = [a for a, _ in q]
    if not (2 <= len(actions) <= 26) or len({canon(a) for a in actions}) != len(actions):
        raise AssertionError(f"invalid action menu size/uniqueness for {family}")
    best = max(v for _, v in q)
    opt_indices = [j for j, (_, v) in enumerate(q) if v == best]
    public = {
        "id": sem_key,
        "family": family,
        "rule_key": rule_key,
        "input": p,
        "actions": actions,
    }
    gold = {
        "id": sem_key,
        "family": family,
        "regime": regime,
        "q": [str(v) for _, v in q],
        "optimal_indices": opt_indices,
        "teacher_hint": hint,
    }
    return public, gold
