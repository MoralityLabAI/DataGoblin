# ATG-13: certified affine softmax policy line search

2026-12-14 (Asia/Manila). Verdict: EXACT_RATIONAL_INTERVAL_REFERENCE_PASS; AFFINE_STEP_BRACKETING_PASS; NONLINEAR_POLICY_AND_TRAINING_UNQUALIFIED.
Continuation of c072d87d7f2b20b0ddd41b66617d5e2ead139b48. AGENTS.md read. No model download, accelerator allocation, training run, checkpoint change, or training-lane mutation.

## Problem

For a finite categorical policy, let z_s be rational old logits and d_s a rational candidate logit displacement. Exact rational inputs can represent finite floating-point logits and directions without a rounding conversion. Define p_s=softmax(z_s), q_s(a)=softmax(z_s+a d_s), with a in [0,A]. The softmax probabilities are generally transcendental; they are never assumed rational. Each constraint has nonnegative rational weights w_js summing to one and rational budget delta_j>=0:

    K_j(a) = sum_s w_js KL(p_s || q_s(a)) <= delta_j.

This includes mean KL, each observed recurrent prefix separately, and worst observed-state KL by adding one constraint per state. The objective of the search is the largest feasible nonnegative scalar a, not the largest reward along the line. Let L_s(a)=log sum_i exp(z_si+a*d_si). Then

    K_s(a)=L_s(a)-L_s(0)-a L_s'(0),
    K_s'(0)=0,
    K_s''(a)=Var_qs(a)(d_s)>=0.

Thus every K_j is continuous and nondecreasing on [0,A]. A constraint with positive weight on a nonconstant direction is strictly increasing for a>0 (finite logits imply full support). A zero-budget constraint of this kind makes a=0 the unique feasible step. A constant action-independent displacement has KL exactly zero.

The feasible set is a closed initial interval, so a verified feasible lower endpoint and a verified infeasible upper endpoint bracket its maximum. If the cap is feasible it is the exact maximum. A cap that cannot be classified is still a valid domain upper bound. Precision and iteration caps produce a partial bracket instead of inventing a feasibility decision. The search also tries quarter points if an equality or an insufficient precision budget obstructs midpoint classification. Each returned certificate consists of rational endpoints, precisions and status; verify() rechecks endpoint inequalities from scratch using the same rational arithmetic primitives. This is a reference checker rather than an independently formalized Lean checker. The requested bracket width is checked on bracket certificates.

## Exact elementary-function enclosures

Python Fraction provides exact integer/rational arithmetic. For exp(x), x<=0, repeatedly halve x until it is in [-1/2,0]. Alternating Taylor terms decrease in magnitude; consecutive partial sums bracket the result. Round outward to a dyadic grid, square the nonnegative endpoints repeatedly with outward rounding, then round outward to the requested precision. There is no floating-point transcendental calculation in this path.

For log(x), x>0, use powers of two to reduce to [1,2], and put y=(x-1)/(x+1). The expansion

    log(x)=2 sum_(k>=0) y^(2k+1)/(2k+1)

has positive terms. After truncation, bound the omitted sum by 2*y^j/[j*(1-y^2)], where j is the first omitted odd power. The same method bounds log(2). Every log partition uses exact rational max-shifting before exponentiation, ensuring that the shifted sum has lower endpoint >=1. Expectations are computed by interval division with positive denominator. Bounds for weighted sums are exact rational bounds. These arguments certify the real-valued expressions at the supplied rational logits and directions, subject to the correctness of the implementation and arithmetic runtime.

## Cancellation-free small-step bound

Direct subtraction of log partitions can require high precision when KL is close to zero. Let V=Var_p(d), r=max(d)-min(d), rho=a*r. For 0<=t<=a, the exponential tilt satisfies

    exp(-rho) <= q_t(i)/p(i) <= exp(rho).

Variance has the variational characterization Var_q(d)=min_c E_q[(d-c)^2]. Applying the density-ratio bounds before minimizing gives

    exp(-rho) V <= Var_qt(d) <= exp(rho) V.

Since K(0)=K'(0)=0, integrate the second derivative:

    K(a) = integral_0^a (a-t) Var_qt(d) dt,

and hence

    a^2 exp(-rho) V/2 <= K(a) <= a^2 exp(rho) V/2.

This bound contracts relatively as rho->0 and avoids subtracting nearly equal log partitions. Compute V via the positive sum sum_(i<j) p_i p_j (d_i-d_j)^2, with exp enclosures and a shared positive partition denominator. The reference uses this path when every rho<=1/16 and falls back to log-partition intervals if the classification is unresolved. The threshold is an author-selected engineering rule. Pairwise variance is quadratic in action count, so a vocabulary-scale implementation needs a more efficient positive-sum scheme or another validated bound. A 32-bit outward interval precision here does not mean that the arithmetic is IEEE FP32: it uses arbitrary-size exact rational intermediates.

## Numerical stress audit

Python 3.13.5, mpmath 1.3.0, local CPU. Six public roots per regime (same roots reused for paired regime comparisons), three states, four actions per state. Old logits and displacement entries are quarter-integers from [-3,3]. Constraint 1 is mean KL over all three states; constraint 2 bounds the second state's KL by twice the mean budget. Step cap 1. Search precision ladder 32/64/96/128/192, at most 80 iterations; requested width 2^-20 except tiny-budget cases (2^-55). Saturated logits are (0,-30,-40,-50). Offset stress adds the exact integer 10^20 to both base logits and each state's direction; mathematically this leaves the KL unchanged.

Comparison is a deliberately simple float64 log-partition-difference implementation and 64 bisection iterations. Its input conversion occurs before centering, so the offset stress specifically demonstrates lost input distinctions. It is not a comparison against an optimized stable log1p/expm1 or production TRPO implementation. Independent numerical endpoint cross-check uses mpmath with 120 decimal digits, not a second formal proof. All 24 rational brackets passed the exact endpoint checker and numerical cross-check; every upper endpoint was certified outside. The report's intervals and feasibility statements pertain only to the finite affine policy problem.

| Regime | Mean KL budget | Verified brackets | Endpoint precision | Median search ms | Float64 feasible / 6 | Float64 beyond certified upper / 6 |
|---|---:|---:|---:|---:|---:|---:|
| Normal | 1e-2 | 6/6 | 32 | 45.04 | 2 | 0 |
| Tiny | 1e-24 | 6/6 | 32 | 23.30 | 0 | 6 |
| Saturated | 1e-14 | 6/6 | 96 | 103.28 | 6 | 0 |
| Large offset | 1e-2 | 6/6 | 32 | 55.85 | 0 | 6 |

All tiny-case certified lower steps lie between 9.9520e-13 and 2.0086e-12. The naive steps lie between 3.8999e-9 and 1.1176e-8; their ratios to the certified lower endpoints are 2337-11230x. These are deliberately extreme budgets and not a claim of ordinary RL instability. In normal cases the four infeasible floating endpoints differ only near the boundary; none exceeds the certified upper endpoint. Saturated-case float endpoints are conservative on this panel. Offset-stress float64 converts distinct inputs to the same values and accepts the cap; rational centering exactly preserves the normal-case bracket. Center before any lossy conversion in a real implementation. Timings are single CPU runs with cache reuse, reference scale only; no throughput or acceleration claim.

Additional tests: 40 scalar exp/log interval comparisons, 120 randomized state/step pairs each compared with both partition and curvature bounds, two certified search cases (including tiny budget), zero-budget/constant direction/partial budget logic, fabricated infeasible certificate rejection, action-independent shift invariance, and a certified positive immediate categorical reward gain. The independent mpmath test permits absolute 1e-100 numerical slack for interval checks. Four test functions passed (latest rerun 0.81 s); py_compile passed for all three files. Panel executed and parsed, all 24 endpoint checks passed. No generated outputs tracked.

## Transfer to Tensor Trust / AC-Muon / RB-Muon

Given a candidate weight direction from any optimizer, obtain affine logit displacements by JVP, then enforce any number of weighted KL budgets using the common scalar certificate. The present solver only guarantees KL of the affine surrogate. For nonlinear weights->logits, if actual new logits differ from affine prediction by e_i, logsumexp changes by a value in [min e,max e]. Subtracting E_p[e] gives

    |KL_actual-KL_affine| <= max e-min e <= 2||e||infinity.

An independently verified logit remainder bound can therefore consume part of the KL budget. Alternatively certify the KL of an observed nonlinear endpoint directly by treating actual logit differences as d with a=1. Such an endpoint check does not establish global monotonicity or a largest feasible nonlinear parameter step. For actual floating model evaluation the claim is about represented logits unless model-computation error is separately bounded. Neither a finite batch constraint nor an immediate categorical reward interval guarantees policy improvement under a changing state distribution. No such model replay, JVP integration, or training claim in this turn.

## Relation to Schanuel and next experiments

The one-dimensional affine maximum problem admits this practical reference because monotonicity and explicit rational enclosures give strict-inequality witnesses. Exact equality can remain unresolved under a finite precision budget; the algorithm returns valid brackets instead. No invocation of Schanuel or general real-exponential decision procedure is needed here. A real-exponential decision procedure under the relevant verified theorem would cover more general finite quantified synthesis questions, e.g. whether there exists a bounded optimizer coefficient vector that satisfies all exponential-policy constraints over a definable continuum of inputs. It does not by itself supply an efficient implementation. The next experiment should construct a two-parameter update family (step and direction-mixture coefficient), develop interval branch-and-bound with rational witness boxes and explicit unresolved regions, and compare certified finite-grid selection against numerical optimization. Distinguish existence, maximality, and optimization over changing state distributions. Use independent synthetic roots first, then small recurrent policies under the operator's resource cap. Retain the existing production optimizer.

## Reproduction and integrity

From research/dg-atg-rl/atg13 with Python, pytest and mpmath already installed:

    python -m pytest -q
    python panel.py

The reference itself uses only Python standard library. Tested local Git blobs:
- policy_cert.py bd314403dde8fd8297bc5dac6a8c4a2c2c7f92e1
- test_policy_cert.py f65063fb47f1cfa28a6d4c45a9bb06c6fc510223
- panel.py 9526aed61c53edd51d26ffedec423b4b40a5ca9b

Connector readback at 2821e10d3332e887becf5993724b240283681d9d matched all three blobs. Full repository pytest cannot run: git ls-remote failed with "Could not resolve host: github.com". Ruff is absent ("No module named ruff"), so lint is unqualified. Author selected synthetic roots, budgets, precision ladder, curvature cutoff, and comparison algorithm. No Lean verification, independent formal checker, production integration, accelerator benchmark, reward/compute gain or Schanuel-dependent result claimed.
