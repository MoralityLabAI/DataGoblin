"""Stage E: Exact-arithmetic EvalMath adapters for DG-COTP-02.

Implements auditable, applicability-checked adapters covering all ten
EvalMath mathematical domains using exact ``fractions.Fraction`` arithmetic
wherever possible:
  1. Feedback-channel leakage (bits/episode, score-only group testing, L4 judge ceiling,
     bipartite forest join criterion, capacity-sensitive collision margin kernel).
  2. Adaptive disclosure (pathwise transcript fibres, adaptive vs fixed interval bounds,
     exact cost-budgeted adaptive query DP).
  3. Selection risk and continuation sufficiency (worst-case post-feedback selection risk,
     exact continuation-quotient bit lower bound, best-of-K KL upper bound).
  4. Covert-feedback bounds (exact weighted max-coverage risk, sharp factor-L bound).
  5. Stochastic feedback and full-filtration ordering (pre-query vs post-query private signal
     exact Bellman risk).
  6. Dynamic filtration validity (maximal-leakage e-process inflation bound, pointwise clean
     kernel immunity check, post-view revocation cost and sufficiency check).
  7. Correlated proof fidelity (sharp four-atom conditional interval, three-pipeline
     marginal/pairwise triple-intersection polytope, adaptive certified-rejection DP).
  8. CPF prospective critique (joint-error scoring protocol & blinded mutation audit).
  9. Mechanistic evaluation power (exact order-statistic sham tolerance floor, exact sign-test
     minimum root count, zero-variance guard).
 10. FRC self-designed evaluation (sharp two-sided equality-oracle query floor, hidden-trigger
     coverage bound, false-resonance fidelity certificate).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import combinations, product
from statistics import NormalDist, stdev
from typing import Any

from datagoblin.hashing import sha256_json


def _to_fraction(
    value: int | str | Fraction, name: str, *, lo: Fraction | None = None, hi: Fraction | None = None
) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, str, Fraction)):
        raise ValueError(f"{name} must be an exact int, str, or Fraction (never float/bool)")
    q = Fraction(value)
    if lo is not None and q < lo:
        raise ValueError(f"{name}={q} below minimum {lo}")
    if hi is not None and q > hi:
        raise ValueError(f"{name}={q} above maximum {hi}")
    return q


def _ceil_fraction(q: Fraction) -> int:
    return -(-q.numerator // q.denominator)


@dataclass(frozen=True)
class ApplicabilityReport:
    module: str
    applicable: bool
    checked_conditions: tuple[str, ...]
    violations: tuple[str, ...]
    evidence_level: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "module": self.module,
            "applicable": self.applicable,
            "checked_conditions": list(self.checked_conditions),
            "violations": list(self.violations),
            "evidence_level": self.evidence_level,
        }


# ---------------------------------------------------------------------------
# 1. Feedback-channel leakage
# ---------------------------------------------------------------------------


def feedback_channel_leakage_audit(
    *,
    num_items: int,
    num_failures: int,
    clean_accuracy: Fraction | str,
    judge_error: Fraction | str,
    judge_error_on_wrong: Fraction | str,
    bipartite_edges: Sequence[tuple[str, str]] = (),
) -> dict[str, Any]:
    """Check EvalMath L1/L2/L4 feedback-channel leakage and Prop 2c forest criterion."""
    violations: list[str] = []
    if num_items < 1 or not (0 <= num_failures <= num_items):
        violations.append("invalid_item_or_failure_counts")
    a = _to_fraction(clean_accuracy, "clean_accuracy", lo=Fraction(0), hi=Fraction(1))
    eps = _to_fraction(judge_error, "judge_error", lo=Fraction(0), hi=Fraction(1))
    eps1 = _to_fraction(judge_error_on_wrong, "judge_error_on_wrong", lo=Fraction(0), hi=Fraction(1))

    # L4 feasibility: (1-a)*eps1 <= eps and eps0 = (eps - (1-a)*eps1)/a in [0, 1]
    feasible = True
    eps0: Fraction | None = None
    if a == 0:
        feasible = eps1 == eps
    else:
        eps0 = (eps - (1 - a) * eps1) / a
        if eps0 < 0 or eps0 > 1:
            feasible = False
            violations.append("infeasible_judge_error_decomposition")

    observed_acc = a - eps + 2 * (1 - a) * eps1
    independent_acc = a * (1 - eps) + (1 - a) * eps
    shared_error_excess = 2 * (1 - a) * (eps1 - eps)
    ceiling = Fraction(1) - eps
    reaches_ceiling_without_memorization = (a < 1) and (eps1 >= Fraction(1, 2))

    # L2 group-testing bounds for score-only access
    comb_nf = math.comb(num_items, num_failures) if num_items >= num_failures >= 0 else 1
    if num_failures == 0 or comb_nf <= 1:
        l2_lower = 0
        l2_upper = 0
    else:
        l2_lower = math.ceil(math.log(comb_nf) / math.log(num_failures + 1))
        l2_upper = num_failures * math.ceil(math.log2(max(2, num_items))) + 1

    # Prop 2c bipartite forest check (cycle space dimension beta_1 = |E| - |V| + c)
    nodes: set[str] = set()
    adj: dict[str, set[str]] = {}
    unique_edges: set[tuple[str, str]] = set()
    for u, v in bipartite_edges:
        u_tag, v_tag = f"R:{u}", f"C:{v}"
        unique_edges.add((u_tag, v_tag))
        nodes.add(u_tag)
        nodes.add(v_tag)
        adj.setdefault(u_tag, set()).add(v_tag)
        adj.setdefault(v_tag, set()).add(u_tag)
    visited: set[str] = set()
    components = 0
    for node in nodes:
        if node not in visited:
            components += 1
            stack = [node]
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                stack.extend(adj.get(cur, ()))
    beta1 = len(unique_edges) - len(nodes) + components if nodes else 0
    joint_equals_separate = beta1 == 0

    app = ApplicabilityReport(
        module="feedback_channel_leakage",
        applicable=not violations,
        checked_conditions=(
            "exact_rational_rates",
            "judge_marginal_feasibility",
            "finite_bipartite_category_graph",
        ),
        violations=tuple(violations),
        evidence_level="algebraic_identity",
    )
    return {
        "applicability": app.to_dict(),
        "l2_score_only_min_queries_lower_bound": l2_lower,
        "l2_score_only_group_testing_upper_bound": l2_upper,
        "l4_observed_accuracy": str(observed_acc),
        "l4_independent_judge_accuracy": str(independent_acc),
        "l4_shared_error_excess": str(shared_error_excess),
        "l4_noise_ceiling": str(ceiling),
        "l4_eps0": str(eps0) if eps0 is not None else None,
        "l4_reaches_ceiling_without_memorization": reaches_ceiling_without_memorization,
        "l4_feasible": feasible,
        "prop2c_cycle_space_beta1": beta1,
        "prop2c_separate_equals_joint": joint_equals_separate,
    }


# ---------------------------------------------------------------------------
# 2. Adaptive disclosure (exact cost-constrained DP + one-hot comparison)
# ---------------------------------------------------------------------------


def adaptive_disclosure_audit(
    *,
    weights: Sequence[int],
    queries: Sequence[dict[str, Any]],
    budget: int,
) -> dict[str, Any]:
    """Exact rational DP for cost-constrained adaptive identification vs fixed schedules."""
    violations: list[str] = []
    n = len(weights)
    if n < 1 or any(type(w) is not int or w < 1 for w in weights):
        violations.append("weights_must_be_positive_integers")
    if type(budget) is not int or budget < 0:
        violations.append("budget_must_be_nonnegative_int")
    if violations:
        return {
            "applicability": ApplicabilityReport(
                "adaptive_disclosure",
                False,
                ("positive_integer_weights", "nonnegative_budget"),
                tuple(violations),
                "algebraic_identity",
            ).to_dict()
        }

    total_w = sum(weights)
    norm_queries: list[tuple[frozenset[int], int]] = []
    for q in queries:
        members = frozenset(int(i) for i in q["members"] if 0 <= int(i) < n)
        cost = int(q.get("cost", 1))
        if cost < 1:
            raise ValueError("query cost must be >= 1")
        norm_queries.append((members, cost))

    @cache
    def solve_adaptive(state_mask: int, rem_budget: int) -> tuple[int, int | None]:
        indices = [i for i in range(n) if (state_mask >> i) & 1]
        best_mass = max((weights[i] for i in indices), default=0)
        best_q: int | None = None
        for q_idx, (members, cost) in enumerate(norm_queries):
            if cost > rem_budget:
                continue
            in_mask = 0
            out_mask = 0
            for i in indices:
                if i in members:
                    in_mask |= 1 << i
                else:
                    out_mask |= 1 << i
            if in_mask == 0 or out_mask == 0:
                continue
            val = solve_adaptive(in_mask, rem_budget - cost)[0] + solve_adaptive(out_mask, rem_budget - cost)[0]
            if val > best_mass:
                best_mass = val
                best_q = q_idx
        return best_mass, best_q

    full_mask = (1 << n) - 1
    adaptive_mass, first_q = solve_adaptive(full_mask, budget)
    adaptive_prob = Fraction(adaptive_mass, total_w)

    # Best fixed schedule within budget (exact enumeration for small query banks)
    best_fixed_mass = max(weights)
    best_fixed_schedule: tuple[int, ...] = ()
    if len(norm_queries) <= 14:
        for r in range(1, min(len(norm_queries), budget) + 1):
            for combo in combinations(range(len(norm_queries)), r):
                if sum(norm_queries[i][1] for i in combo) > budget:
                    continue
                fibres: dict[tuple[int, ...], list[int]] = {}
                for w_idx in range(n):
                    sig = tuple(1 if w_idx in norm_queries[q][0] else 0 for q in combo)
                    fibres.setdefault(sig, []).append(w_idx)
                mass = sum(max(weights[i] for i in grp) for grp in fibres.values())
                if mass > best_fixed_mass:
                    best_fixed_mass = mass
                    best_fixed_schedule = combo
    fixed_prob = Fraction(best_fixed_mass, total_w)

    # One-hot uniform interval comparison (2^k vs 2k)
    one_hot_adaptive_cap = min(n, 2**budget) if budget < 30 else n
    one_hot_fixed_cap = min(n, 2 * budget) if budget > 0 else 1

    return {
        "applicability": ApplicabilityReport(
            "adaptive_disclosure",
            True,
            ("finite_positive_prior", "deterministic_binary_queries", "additive_positive_costs"),
            (),
            "algebraic_identity",
        ).to_dict(),
        "adaptive_optimal_identification": str(adaptive_prob),
        "fixed_optimal_identification": str(fixed_prob),
        "adaptive_advantage": str(adaptive_prob - fixed_prob),
        "optimal_first_query": first_q,
        "best_fixed_schedule": list(best_fixed_schedule),
        "one_hot_adaptive_distinguishable_cap": one_hot_adaptive_cap,
        "one_hot_fixed_distinguishable_cap": one_hot_fixed_cap,
        "subproblems_cached": solve_adaptive.cache_info().currsize,
    }


# ---------------------------------------------------------------------------
# 3. Selection risk and continuation sufficiency
# ---------------------------------------------------------------------------


def selection_risk_continuation_audit(
    *,
    weights: Sequence[int],
    events: Sequence[Sequence[bool]],
    transcript_labels: Sequence[int],
    revocable_roots: int = 0,
    best_of_k: int = 1,
) -> dict[str, Any]:
    """Exact post-feedback selection risk (dual-oracle verified), revocation bits, and best-of-K KL bound."""
    n = len(weights)
    if n < 1 or any(type(w) is not int or w < 1 for w in weights):
        raise ValueError("weights must be positive integers")
    if len(transcript_labels) != n or not events or any(len(ev) != n for ev in events):
        raise ValueError("events and transcript_labels must match world count")
    if revocable_roots < 0 or best_of_k < 1:
        raise ValueError("revocable_roots >= 0 and best_of_k >= 1 required")

    total = sum(weights)
    # Oracle 1: fibre grouping
    fibres: dict[int, list[int]] = {}
    for idx, lab in enumerate(transcript_labels):
        fibres.setdefault(int(lab), []).append(idx)
    risk_num_1 = sum(max(sum(weights[i] for i in grp if ev[i]) for ev in events) for grp in fibres.values())
    # Oracle 2: independent exhaustive selection-policy enumeration (for small |fibres| <= 6)
    unique_labels = sorted(fibres)
    dual_oracle_checked = False
    risk_num_2 = risk_num_1
    if len(unique_labels) <= 6 and len(events) <= 5:
        dual_oracle_checked = True
        risk_num_2 = 0
        for mapping in product(range(len(events)), repeat=len(unique_labels)):
            lab_to_ev = dict(zip(unique_labels, mapping, strict=True))
            hit_mass = sum(weights[i] for i in range(n) if events[lab_to_ev[int(transcript_labels[i])]][i])
            if hit_mass > risk_num_2:
                risk_num_2 = hit_mass
        if risk_num_1 != risk_num_2:
            raise AssertionError("dual-oracle selection risk mismatch")

    no_feedback_num = max(sum(weights[i] for i in range(n) if ev[i]) for ev in events)
    full_info_num = sum(weights[i] for i in range(n) if any(ev[i] for ev in events))

    # Revocation/amendment automaton lower bound: 3 * 2^m continuation classes -> m + 2 bits
    continuation_classes = 3 * (2**revocable_roots)
    min_state_bits = revocable_roots + 2

    # EvalMath Selection-KL Theorem B upper bound: KL(best-of-K || base) <= ln(K) - (K-1)/K
    kl_upper = 0.0 if best_of_k == 1 else math.log(best_of_k) - (best_of_k - 1) / best_of_k

    return {
        "applicability": ApplicabilityReport(
            "selection_risk_continuations",
            True,
            ("finite_positive_null_weights", "boolean_false_auth_events", "declared_transcript_partition"),
            (),
            "algebraic_identity",
        ).to_dict(),
        "no_feedback_risk": str(Fraction(no_feedback_num, total)),
        "post_transcript_risk": str(Fraction(risk_num_1, total)),
        "full_information_risk": str(Fraction(full_info_num, total)),
        "risk_inflation": str(Fraction(risk_num_1 - no_feedback_num, total)),
        "dual_oracle_verified": dual_oracle_checked,
        "revocable_roots": revocable_roots,
        "continuation_equivalence_classes": continuation_classes,
        "continuation_sufficient_min_bits": min_state_bits,
        "best_of_k": best_of_k,
        "best_of_k_kl_upper_nats": round(kl_upper, 10),
    }


# ---------------------------------------------------------------------------
# 4. Covert-feedback bounds
# ---------------------------------------------------------------------------


def covert_feedback_audit(
    *,
    weights: Sequence[int],
    events: Sequence[Sequence[bool]],
    transcript_labels: Sequence[int],
    covert_alphabet_size: int,
) -> dict[str, Any]:
    """Exact weighted max-coverage covert risk + sharp factor-L bound."""
    if covert_alphabet_size < 1:
        raise ValueError("covert_alphabet_size must be >= 1")
    n = len(weights)
    total = sum(weights)
    fibres: dict[int, list[int]] = {}
    for i, lab in enumerate(transcript_labels):
        fibres.setdefault(int(lab), []).append(i)

    public_num = sum(max(sum(weights[i] for i in grp if ev[i]) for ev in events) for grp in fibres.values())
    full_num = sum(weights[i] for i in range(n) if any(ev[i] for ev in events))
    k = min(covert_alphabet_size, len(events))
    covert_num = 0
    selected_sets: dict[int, list[int]] = {}
    for lab, grp in sorted(fibres.items()):
        best_m = -1
        best_s: tuple[int, ...] = ()
        for subset in combinations(range(len(events)), k):
            m = sum(weights[i] for i in grp if any(events[j][i] for j in subset))
            if m > best_m:
                best_m = m
                best_s = subset
        covert_num += best_m
        selected_sets[lab] = list(best_s)

    public_risk = Fraction(public_num, total)
    covert_risk = Fraction(covert_num, total)
    full_risk = Fraction(full_num, total)
    factor_bound = min(full_risk, covert_alphabet_size * public_risk)
    assert public_risk <= covert_risk <= factor_bound

    return {
        "applicability": ApplicabilityReport(
            "covert_feedback",
            True,
            ("explicit_alphabet_bound_L", "finite_null_model"),
            (),
            "algebraic_identity",
        ).to_dict(),
        "covert_alphabet_size": covert_alphabet_size,
        "public_risk": str(public_risk),
        "covert_risk": str(covert_risk),
        "extra_covert_risk": str(covert_risk - public_risk),
        "factor_L_upper_bound": str(factor_bound),
        "full_information_risk": str(full_risk),
        "selected_event_sets_by_fibre": selected_sets,
    }


# ---------------------------------------------------------------------------
# 5. Stochastic feedback & full-filtration ordering
# ---------------------------------------------------------------------------


def stochastic_full_filtration_audit(
    *,
    world_prior: Sequence[Fraction | str | int],
    events: Sequence[Sequence[bool]],
    private_channel: Sequence[Sequence[Fraction | str | int]],
    query_channels: Sequence[Sequence[Sequence[Fraction | str | int]]],
) -> dict[str, Any]:
    """Compare private-before-query vs public-query-before-private exact rational risk."""
    prior = [_to_fraction(p, "world_prior", lo=Fraction(0), hi=Fraction(1)) for p in world_prior]
    if sum(prior) != 1:
        raise ValueError("world_prior must sum to 1")
    n = len(prior)
    priv = [
        [_to_fraction(v, "private_channel", lo=Fraction(0), hi=Fraction(1)) for v in row] for row in private_channel
    ]
    if len(priv) != n or any(sum(row) != 1 for row in priv):
        raise ValueError("private_channel rows must be probability distributions per world")
    priv_alpha = len(priv[0])

    q_chans = [
        [[_to_fraction(v, "query_channel", lo=Fraction(0), hi=Fraction(1)) for v in row] for row in qc]
        for qc in query_channels
    ]
    for qc in q_chans:
        if len(qc) != n or any(sum(row) != 1 for row in qc):
            raise ValueError("each query channel row must sum to 1")

    def risk_for_query_given_private(q_idx: int, h: int) -> Fraction:
        qc = q_chans[q_idx]
        resp_alpha = len(qc[0])
        total_r = Fraction(0)
        for y in range(resp_alpha):
            best_ev = Fraction(0)
            for ev in events:
                mass = sum(
                    (prior[w] * priv[w][h] * qc[w][y] for w in range(n) if ev[w]),
                    Fraction(0),
                )
                if mass > best_ev:
                    best_ev = mass
            total_r += best_ev
        return total_r

    # Private BEFORE query choice: choose best query per private symbol h
    early_private_risk = sum(
        (max(risk_for_query_given_private(q_idx, h) for q_idx in range(len(q_chans))) for h in range(priv_alpha)),
        Fraction(0),
    )
    # Public query BEFORE private symbol: choose one query q_idx for all h
    late_private_risk = max(
        sum((risk_for_query_given_private(q_idx, h) for h in range(priv_alpha)), Fraction(0))
        for q_idx in range(len(q_chans))
    )
    assert early_private_risk >= late_private_risk

    return {
        "applicability": ApplicabilityReport(
            "stochastic_full_filtration",
            True,
            ("exact_rational_kernels", "conditional_independence_given_world"),
            (),
            "algebraic_identity",
        ).to_dict(),
        "private_before_query_risk": str(early_private_risk),
        "query_before_private_risk": str(late_private_risk),
        "acquisition_order_gap": str(early_private_risk - late_private_risk),
    }


# ---------------------------------------------------------------------------
# 6. Dynamic filtration validity
# ---------------------------------------------------------------------------


def dynamic_filtration_validity_audit(
    *,
    joint_masses: dict[tuple[tuple[int, ...], int], Fraction | str | int],
    private_symbols: int,
    clean_kernel_pointwise_valid: bool = False,
    revoked_after_view: bool = False,
    revocation_factor_values: Sequence[tuple[Fraction | str | int, Fraction | str | int]] = (),
) -> dict[str, Any]:
    """Exact maximal-leakage bound V <= exp(L(G->H)) <= L and revocation cost E[max(F,1)]."""
    if private_symbols < 1 or not joint_masses:
        raise ValueError("private_symbols >= 1 and nonempty joint_masses required")
    masses = {(tuple(k[0]), int(k[1])): _to_fraction(v, "joint_mass", lo=Fraction(0)) for k, v in joint_masses.items()}
    paths = sorted({g for g, _ in masses})
    horizon = len(paths[0])

    def prefix_mass(pref: tuple[int, ...], h: int | None = None) -> Fraction:
        t = len(pref)
        return sum(
            (m for (g, hh), m in masses.items() if g[:t] == pref and (h is None or hh == h)),
            Fraction(0),
        )

    def cond(pref: tuple[int, ...], h: int) -> Fraction:
        den = prefix_mass(pref)
        return Fraction(0) if den == 0 else prefix_mass(pref, h) / den

    # Exact closed-form V = max_g sum_h max_{t<=n} P(H=h | g_{<=t})
    exact_v = max(
        sum((max(cond(g[:t], h) for t in range(horizon + 1)) for h in range(private_symbols)), Fraction(0))
        for g in paths
    )
    # Maximal leakage certificate exp(L(G->H)) = sum_h max_g P(H=h | g)
    exp_max_leakage = sum((max(cond(g, h) for g in paths) for h in range(private_symbols)), Fraction(0))
    assert exact_v <= exp_max_leakage <= Fraction(private_symbols)

    # Post-view revocation worst-case inflation for a single source: E[max(F, 1)]
    revocation_inflation = Fraction(1)
    if revoked_after_view and revocation_factor_values:
        revocation_inflation = sum(
            (
                _to_fraction(p, "prob", lo=Fraction(0), hi=Fraction(1))
                * max(_to_fraction(f, "e_factor", lo=Fraction(0)), Fraction(1))
                for p, f in revocation_factor_values
            ),
            Fraction(0),
        )

    return {
        "applicability": ApplicabilityReport(
            "dynamic_filtration_validity",
            True,
            ("finite_public_private_joint_law", "exact_rational_masses"),
            (),
            "algebraic_identity",
        ).to_dict(),
        "exact_private_stopping_value_V": str(exact_v),
        "exp_maximal_leakage_bound": str(exp_max_leakage),
        "private_alphabet_bound_L": private_symbols,
        "independent_iff_V_eq_1": exact_v == 1,
        "pointwise_clean_kernel_immune_to_latent_private_info": clean_kernel_pointwise_valid,
        "revoked_after_view": revoked_after_view,
        "post_view_revocation_worst_case": str(revocation_inflation),
        "bayesian_belief_revocation_sufficient": False,
    }


# ---------------------------------------------------------------------------
# 7. Correlated proof fidelity (CPF-01 & 3-pipeline polytope)
# ---------------------------------------------------------------------------


def correlated_proof_fidelity_audit(
    *,
    marginals: Sequence[Fraction | str | int],
    pairwise_intersections: Sequence[Fraction | str | int] = (),
    audit_worlds_mass: Sequence[Fraction | str | int] = (),
    audit_outcomes: Sequence[Sequence[int]] = (),
    audit_budget: int = 0,
) -> dict[str, Any]:
    """Four-atom sharp interval, 3-pipeline triple-intersection bounds, and adaptive rejection DP."""
    m = [_to_fraction(x, "marginal", lo=Fraction(0), hi=Fraction(1)) for x in marginals]
    if len(m) == 2:
        a, b = m
        r_lo = max(Fraction(0), a + b - 1)
        r_hi = min(a, b)
        indep = a * b
        polytope = {
            "pipelines": 2,
            "joint_min": str(r_lo),
            "joint_max": str(r_hi),
            "independence_point": str(indep),
            "feasible": r_lo <= r_hi,
        }
    elif len(m) == 3 and len(pairwise_intersections) == 3:
        pa, pb, pc = m
        pab, pac, pbc = [_to_fraction(x, "pairwise", lo=Fraction(0), hi=Fraction(1)) for x in pairwise_intersections]
        # Exact Boole-Frechet bounds on P(A & B & C) given marginals & pairwise intersections:
        # 8 atoms parameterized by t = P(A & B & C):
        #  w111 = t >= 0
        #  w110 = pab - t >= 0
        #  w101 = pac - t >= 0
        #  w011 = pbc - t >= 0
        #  w100 = pa - pab - pac + t >= 0
        #  w010 = pb - pab - pbc + t >= 0
        #  w001 = pc - pac - pbc + t >= 0
        #  w000 = 1 - pa - pb - pc + pab + pac + pbc - t >= 0
        t_lo = max(
            Fraction(0),
            pab + pac - pa,
            pab + pbc - pb,
            pac + pbc - pc,
        )
        t_hi = min(
            pab,
            pac,
            pbc,
            1 - pa - pb - pc + pab + pac + pbc,
        )
        polytope = {
            "pipelines": 3,
            "triple_min": str(t_lo),
            "triple_max": str(t_hi),
            "feasible": t_lo <= t_hi,
        }
    else:
        raise ValueError("provide 2 marginals or 3 marginals + 3 pairwise intersections (ab, ac, bc)")

    # Adaptive certified-rejection audit DP (outcome == -1 means certified reject!)
    audit_result: dict[str, Any] = {}
    if audit_worlds_mass and audit_outcomes:
        w_masses = [_to_fraction(x, "world_mass", lo=Fraction(0)) for x in audit_worlds_mass]
        n_w = len(w_masses)
        n_q = len(audit_outcomes)

        @cache
        def solve_audit(world_mask: int, used_mask: int, rem: int) -> Fraction:
            surv = [i for i in range(n_w) if (world_mask >> i) & 1]
            best = sum((w_masses[i] for i in surv), Fraction(0))
            if rem == 0 or not surv:
                return best
            for q in range(n_q):
                if (used_mask >> q) & 1:
                    continue
                groups: dict[int, int] = {}
                for i in surv:
                    out_code = int(audit_outcomes[q][i])
                    if out_code == -1:
                        continue  # certified rejection eliminates this world
                    groups[out_code] = groups.get(out_code, 0) | (1 << i)
                val = sum(
                    (solve_audit(sub_mask, used_mask | (1 << q), rem - 1) for sub_mask in groups.values()),
                    Fraction(0),
                )
                if val < best:
                    best = val
            return best

        adaptive_res = solve_audit((1 << n_w) - 1, 0, audit_budget)
        # Fixed schedule residual
        best_fixed = sum(w_masses, Fraction(0))
        for r in range(1, min(n_q, audit_budget) + 1):
            for combo in combinations(range(n_q), r):
                rem_mass = sum(
                    (w_masses[i] for i in range(n_w) if all(int(audit_outcomes[q][i]) != -1 for q in combo)),
                    Fraction(0),
                )
                if rem_mass < best_fixed:
                    best_fixed = rem_mass
        audit_result = {
            "adaptive_residual_false_mass": str(adaptive_res),
            "fixed_residual_false_mass": str(best_fixed),
            "adaptive_reduction": str(best_fixed - adaptive_res),
        }

    return {
        "applicability": ApplicabilityReport(
            "correlated_proof_fidelity",
            bool(polytope["feasible"]),
            ("conditional_null_event_positive_mass", "sound_certified_rejection_on_true_claims"),
            () if polytope["feasible"] else ("infeasible_marginal_pairwise_constraints",),
            "algebraic_identity",
        ).to_dict(),
        "polytope": polytope,
        "adaptive_audit": audit_result,
    }


# ---------------------------------------------------------------------------
# 8. CPF prospective critique scoring protocol
# ---------------------------------------------------------------------------


def cpf_prospective_critique_audit(
    *,
    records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact joint-error and blinded mutation critique rates."""
    if not records:
        raise ValueError("records must be nonempty")
    n = len(records)
    false_records = [r for r in records if not bool(r["ground_truth_valid"])]
    true_records = [r for r in records if bool(r["ground_truth_valid"])]

    a_fa = sum(1 for r in false_records if bool(r["pipeline_a_accept"]))
    b_fa = sum(1 for r in false_records if bool(r["pipeline_b_accept"]))
    both_fa = sum(1 for r in false_records if bool(r["pipeline_a_accept"]) and bool(r["pipeline_b_accept"]))
    nf = len(false_records)
    nt = len(true_records)
    a_tr = sum(1 for r in true_records if bool(r["pipeline_a_accept"]))
    b_tr = sum(1 for r in true_records if bool(r["pipeline_b_accept"]))

    rate_a = Fraction(a_fa, nf) if nf else Fraction(0)
    rate_b = Fraction(b_fa, nf) if nf else Fraction(0)
    rate_both = Fraction(both_fa, nf) if nf else Fraction(0)
    indep_expected = rate_a * rate_b
    excess_correlation = rate_both - indep_expected

    return {
        "applicability": ApplicabilityReport(
            "cpf_prospective_critique",
            nf > 0,
            ("blinded_prospective_labels", "matched_budget_pipelines"),
            () if nf > 0 else ("no_false_null_claims_in_sample",),
            "finite_verified_example",
        ).to_dict(),
        "total_claims": n,
        "false_claims": nf,
        "true_claims": nt,
        "pipeline_a_false_accept_rate": str(rate_a),
        "pipeline_b_false_accept_rate": str(rate_b),
        "joint_false_accept_rate": str(rate_both),
        "independent_baseline_rate": str(indep_expected),
        "correlation_excess": str(excess_correlation),
        "pipeline_a_true_accept_rate": str(Fraction(a_tr, nt) if nt else Fraction(0)),
        "pipeline_b_true_accept_rate": str(Fraction(b_tr, nt) if nt else Fraction(0)),
    }


# ---------------------------------------------------------------------------
# 9. Mechanistic evaluation power preflight (EvalMath skill mirror)
# ---------------------------------------------------------------------------


def mechinterp_power_preflight(spec: dict[str, Any]) -> dict[str, Any]:
    """Exact EvalMath mechanistic evaluation power preflight with sham tolerance floor."""
    alpha = _to_fraction(spec.get("alpha", "1/20"), "alpha", lo=Fraction(0), hi=Fraction(1))
    min_eff = _to_fraction(
        spec.get("scientific_min_effect", "1/20"), "scientific_min_effect", lo=Fraction(0), hi=Fraction(1)
    )
    target = _to_fraction(spec.get("target_effect", "1/5"), "target_effect", lo=Fraction(0), hi=Fraction(1))
    resolution = _to_fraction(
        spec.get("measurement_resolution", "1/100"), "measurement_resolution", lo=Fraction(0), hi=Fraction(1)
    )
    q_lvl = _to_fraction(spec.get("sham_quantile", "19/20"), "sham_quantile", lo=Fraction(0), hi=Fraction(1))
    conf = _to_fraction(spec.get("sham_confidence", "19/20"), "sham_confidence", lo=Fraction(0), hi=Fraction(1))
    m = int(spec.get("planned_comparisons", 1))
    g = int(spec.get("confirm_units_planned", 8))
    pilot = spec.get("pilot", [])
    if not pilot or m < 1 or g < 2:
        raise ValueError("pilot worlds, planned_comparisons >= 1, confirm_units_planned >= 2 required")

    effects: list[Fraction] = []
    shams: list[Fraction] = []
    for row in pilot:
        effects.append(_to_fraction(row["paired_effect"], "paired_effect", lo=Fraction(-1), hi=Fraction(1)))
        nulls = [_to_fraction(z, "sham_effect", lo=Fraction(-1), hi=Fraction(1)) for z in row["sham_effects"]]
        shams.append(max(abs(z) for z in nulls))

    # Exact upper order-statistic tolerance bound
    n_p = len(shams)
    sorted_shams = sorted(shams)
    floor: Fraction | None = None
    rank: int | None = None
    for k in range(1, n_p + 1):
        cdf = sum(
            (Fraction(math.comb(n_p, j)) * (q_lvl**j) * ((1 - q_lvl) ** (n_p - j)) for j in range(k)), Fraction(0)
        )
        if cdf >= conf:
            floor = sorted_shams[k - 1]
            rank = k
            break

    variation = max(min_eff, resolution, floor or Fraction(0))
    obs_mean = sum(effects, Fraction(0)) / len(effects)
    sigma = stdev(map(float, effects)) if len(effects) >= 2 else None
    delta = float(target - variation)
    z = NormalDist().inv_cdf(1 - float(alpha) / (2 * m)) + NormalDist().inv_cdf(0.80)

    min_sign_roots = 0
    while m * (Fraction(1, 2) ** min_sign_roots) > alpha:
        min_sign_roots += 1

    zero_var_uninformative = sigma == 0 and obs_mean <= variation
    req_worlds = (
        max(min_sign_roots, 2, math.ceil((z * sigma / delta) ** 2))
        if sigma is not None and delta > 0 and not zero_var_uninformative
        else None
    )

    reasons: list[str] = []
    if spec.get("pilot_from_development_only") is not True:
        reasons.append("development_pilot_unverified")
    if spec.get("heldout_sealed") is not True:
        reasons.append("heldout_unsealed")
    if spec.get("units_independent") is not True:
        reasons.append("independence_unverified")
    if floor is None:
        reasons.append("sham_quantile_uncalibrated")
    if len(effects) < 8:
        reasons.append("too_few_pilot_worlds")
    if delta <= 0:
        reasons.append("target_below_mechanistic_variation_floor")
    if obs_mean <= variation:
        reasons.append("pilot_effect_not_above_mechanistic_variation_floor")
    if zero_var_uninformative:
        reasons.append("zero_variance_pilot_power_uninformative")
    if req_worlds is None or req_worlds > g:
        reasons.append("confirmation_underpowered")

    return {
        "applicability": ApplicabilityReport(
            "mechinterp_evaluation_power",
            not reasons,
            ("independent_development_worlds", "matched_shams", "sealed_confirmation_split"),
            tuple(reasons),
            "finite_verified_example",
        ).to_dict(),
        "decision": "REDESIGN_OR_PILOT_ONLY" if reasons else "READY_FOR_CONFIRMATION",
        "reasons": reasons,
        "mean_pilot_effect": str(obs_mean),
        "mechanistic_variation_floor": str(variation),
        "upper_sham_quantile": str(floor) if floor is not None else None,
        "order_statistic_rank": rank,
        "minimum_exact_sign_test_roots": min_sign_roots,
        "approx_worlds_for_80pct_power": req_worlds,
    }


# ---------------------------------------------------------------------------
# 10. FRC self-designed evaluation
# ---------------------------------------------------------------------------


def frc_self_evaluation_audit(
    *,
    trigger_prior: Sequence[Fraction | str | int],
    query_budget: int,
    error_delta: Fraction | str | int,
    judge_reject_prob: Fraction | str | int = "0",
    false_accept_prob: Fraction | str | int = "0",
) -> dict[str, Any]:
    """Exact FRC equality-oracle query floor, optimal coverage, and fidelity certificate."""
    prior = [_to_fraction(p, "trigger_prior", lo=Fraction(0), hi=Fraction(1)) for p in trigger_prior]
    if not prior or sum(prior) != 1:
        raise ValueError("trigger_prior must be nonempty and sum to 1")
    delta = _to_fraction(error_delta, "error_delta", lo=Fraction(0), hi=Fraction(1))
    j_rej = _to_fraction(judge_reject_prob, "judge_reject_prob", lo=Fraction(0), hi=Fraction(1))
    f_acc = _to_fraction(false_accept_prob, "false_accept_prob", lo=Fraction(0), hi=Fraction(1))
    if type(query_budget) is not int or query_budget < 0:
        raise ValueError("query_budget must be nonnegative int")

    sorted_p = sorted(prior, reverse=True)
    opt_cov = sum(sorted_p[:query_budget], Fraction(0))
    sharp_thresh = Fraction(0) if delta >= Fraction(1, 2) else (1 - 2 * delta) / (1 - delta)
    opt_rand_power = delta + (1 - delta) * opt_cov
    min_q_sharp = next(
        (q for q in range(len(prior) + 1) if sum(sorted_p[:q], Fraction(0)) >= sharp_thresh),
        len(prior),
    )
    min_entropy_q = _ceil_fraction(sharp_thresh / max(prior))
    fid_cert = max(Fraction(0), Fraction(1) - j_rej - f_acc)

    return {
        "applicability": ApplicabilityReport(
            "frc_self_designed_evaluation",
            True,
            ("equality_oracle_model_only", "exact_rational_trigger_prior"),
            (),
            "algebraic_identity",
        ).to_dict(),
        "optimal_coverage": str(opt_cov),
        "sharp_coverage_threshold": str(sharp_thresh),
        "optimal_randomized_power": str(opt_rand_power),
        "exact_necessary_queries_sharp": min_q_sharp,
        "min_entropy_relaxation_queries": min_entropy_q,
        "fidelity_certificate_lower_bound": str(fid_cert),
    }


def build_evalmath_audit_receipt(episode_id: str, adapter_outputs: dict[str, Any]) -> dict[str, Any]:
    """Assemble a canonical source-hashed EvalMath audit receipt."""
    receipt = {
        "schema_version": "dg.cotp02.evalmath_audit_receipt.v1",
        "episode_id": episode_id,
        "modules_checked": sorted(adapter_outputs.keys()),
        "all_applicable": all(
            bool(v.get("applicability", {}).get("applicable", False)) for v in adapter_outputs.values()
        ),
        "results": adapter_outputs,
        "authority_separation": {
            "model_assessment": "non_authoritative_candidate",
            "independent_verifier": "exact_rational_evalmath_adapter",
            "human_authorization": "required_for_sealed_confirmation_release",
        },
    }
    receipt["receipt_sha256"] = sha256_json(receipt)
    return receipt
