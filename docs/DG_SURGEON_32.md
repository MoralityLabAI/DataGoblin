# DG-SURGEON-32: anytime certified utility search

Public finite weighted recovery development fixture. No external model calls, actual
kernel actions, or privileged operations. Extends SURGEON-26's scalar utility objective.

## Bounds and algorithm

Let S be a positive-mass support, M its mass, R the union of all recovery predicates,
h the remaining observation horizon, and lambda=a/b a nonnegative rational query
penalty in lowest terms. Use integer utility units: b times recovered mass minus a
times mass-weighted query count.

A certified terminal has exact value b*M; a nonrecoverable or exhausted terminal has
exact value zero. At any other unexpanded state use

    L = 0
    U = max(0, b*M(S intersect R) - a*M(S)).

The lower witness halts. Any policy that recovers must recover within R, and any
nonhalt policy must issue a first query on the entire current support. Remaining
query costs are nonnegative. Thus the unexpanded upper bound is valid, including
the case U=0. This uses no product approximation or support deletion.

For every legal query partition with children S0,S1, compute

    Lq = L0 + L1 - a*M
    Uq = U0 + U1 - a*M.

Expanded states take the maximum lower and upper values over queries and halt;
intersect the upper value with the original unexpanded upper bound. The selected
lower alternative supplies a concrete feasible policy, using deterministic ties.
The checker reconstructs all legal alternatives from the original support, so a
proposal cannot remove a competing query to manufacture a false upper bound.
By induction on h, every recorded interval contains the exact optimal scalar value.

Refinement follows an optimistic query (highest upper value), then chooses the
unresolved child with the largest absolute utility-mass gap. Every expansion
creates all legal child alternatives, and the shared DAG propagates interval
changes to ancestors in increasing horizon order. Lower values cannot decrease
and upper values cannot increase. Each iteration expands a previously unexpanded
positive-gap state in a finite graph. With no work limit, eventually the root gap
falls within the requested tolerance (zero gives the exact scalar optimum).
At a hard expansion limit, return the actual interval; tolerance may remain unmet.

Root gap certification allows unequal per-branch uncertainty: if query child
gaps are d0 and d1, their contribution to its gap is d0+d1. There is no need to
give every child the same normalized regret budget. The root bound is

    normalized regret <= (U-L)/(b*M).

The optional proposer receives immutable branch summaries, including local query,
outcome, remaining horizon, mass and integer bounds. It can choose an unresolved
child of the optimistic query, changing refinement order only. Invalid indices,
booleans and callback exceptions fall back to the gap heuristic. This callback is
an interface for an externally bounded Baby Goblin/BPD controller, not a sandbox
for arbitrary Python code. No real-weight controller is exercised here.

## Certificate and replay

Export every expanded or frontier record reachable from the root. A fresh checker
reconstructs base bounds, all query alternatives, child closure, maximum interval
and witness. It does not call the search or proposer. It shares trusted domain
arithmetic with the planner, so this is an independently executed checker rather
than an independent implementation of all semantic primitives. It rejects
tampered records, missing children and unreachable surplus records. Independently
replay the lower policy against original support with SURGEON-26's replay function.
The memo, reverse dependency graph and certificate are unbounded. A work cap is
not a whole-process memory or time cap.

## Campaign

Twelve public models: widths six/seven, proxy strengths 1/4/16, two predicate
variants. Horizons 2/3/4 give 36 roots. Penalty 1/20. For each root, progressively
refine a single search at tolerances 1/4, 1/10, 1/20 and zero; compare the absolute
gap heuristic with an alternative that chooses the smaller-mass unresolved child.
The resulting 288 interval audits all contain the exact optimum and replay to
the lower value. A separate original Fraction planner and a matched integer
full-DP planner (same base bounds) agree on the scalar optimum at each root.

Cumulative results, summed across the 36 roots for each tolerance and mode:

| Epsilon | Scheduler | States | Expansions | Edges created | Edge updates | Max observed regret | Max certified gap |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.25 | Gap | 1158 | 102 | 597 | 1026 | 0.193750 | 0.243750 |
| 0.25 | Small mass | 2496 | 279 | 1546 | 3331 | 0.216912 | 0.243750 |
| 0.10 | Gap | 2668 | 325 | 1792 | 4071 | 0.079412 | 0.100000 |
| 0.10 | Small mass | 4336 | 605 | 3122 | 9478 | 0.043750 | 0.062500 |
| 0.05 | Gap | 3934 | 556 | 2946 | 8121 | 0.043750 | 0.050000 |
| 0.05 | Small mass | 6081 | 949 | 4684 | 18042 | 0.043750 | 0.050000 |
| 0 | Gap | 6235 | 1056 | 5235 | 19201 | 0 | 0 |
| 0 | Small mass | 8392 | 1604 | 7531 | 35802 | 0 | 0 |

Matched integer DP: 13,130 states and 17,057 edge backups; original Fraction DP:
17,400 backups. Edge updates measure all recomputations of a local alternative,
including ancestor propagation; edges created measure unique expanded alternatives.
The count excludes frontier selection comparisons and checker work.

| Epsilon | Gap search ms | Gap certificate extraction+check ms | Small-mass search ms | Small-mass certificate extraction+check ms |
|---:|---:|---:|---:|---:|
| 0.25 | 6.775 | 5.434 | 16.326 | 10.977 |
| 0.10 | 18.204 | 12.700 | 36.544 | 19.280 |
| 0.05 | 32.079 | 17.770 | 62.051 | 28.014 |
| 0 | 108.892 | 29.609 | 106.555 | 43.880 |

Matched integer DP: 47.924 ms. Search time is cumulative across refinements;
certificate extraction/check time measures the final certificate at that tolerance,
not the sum of all intermediate checks. Independent policy replay and oracle auditing
are excluded from timed rows. In this single run, the gap scheduler at epsilon=0.10
takes 30.904 ms including the final certificate check (1.55x faster than full DP,
76.1% fewer planning edge evaluations). Exact convergence has more edge updates than
full DP, despite constructing fewer states. The small-mass policy generally uses
more updates; its realized regret is smaller at epsilon=0.10. These are public
development fixtures, not general performance or distributional guarantees.

## Receipt and limits

Five focused pytest tests passed locally in 0.72 s. Tests include 720 randomized
interval/check/replay comparisons (24 priors, 5 horizons, 2 penalties, 3 tolerances),
including zero-weight worlds, hard work cap and continuation, corrupted certificates,
invalid/failed controller proposals and the full 288-row campaign. The campaign
took 1.42 s process elapsed, 97,804 KiB peak RSS. Python 3.13.5; one BLAS thread.
Source blob 84160e61295812ee228737e1ff3622458920551d and test blob
94c2ed510f601c4945692fc2c7dadb5c496747f5 match the locally tested files.
Dependency blobs surgeon_adaptive.py 5cb62ae8017b8e421301576c3ed169d12b1520cf
and surgeon_approx.py 92b9ab85ee4d5684bd991d01211f7cd4ba0bd6bb also match.
Previous SURGEON-26/28 CI run 46348967164 succeeded. New repository-wide CI is separate.

Run:
```sh
OPENBLAS_NUM_THREADS=1 python -m datagoblin.environments.surgeon_anytime
python -m pytest tests/unit/test_surgeon_anytime.py
```

This result proves a scalar utility bound conditional on exact support and recovery
semantics. No real Baby Goblin or BPD inference, factor-graph higher-horizon integration,
bounded-memory anytime DAG, or Lean compiler check was performed. Next: a bounded
best-first factor-domain adapter and trained scheduling against matched exact work
budgets, followed by mechanical refinement of the interval certificate.
