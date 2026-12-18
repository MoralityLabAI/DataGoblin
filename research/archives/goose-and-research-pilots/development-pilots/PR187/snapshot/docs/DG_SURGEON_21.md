# DG-SURGEON-21: exact factor-graph recovery planning

CPU-only public development fixture. Extends SURGEON-16/18 and 19/20/23; no real kernel execution,
model checkpoint or privileged action. The model specifies a finite nonnegative integer prior.

## Weighted factorization and certification

For binary assignment w, the unnormalized mass is the product of nonnegative integer factors.
Evidence fixes a subset of coordinates. Weighted model count Z(E) sums the product over assignments
consistent with evidence E. For a recovery action given as a disjunction of conjunctions,
its violation indicator is the product of indicators that each conjunctive clause is false.
Compute the violation-weighted count Z_bad(E,a) by adding these factors.

If Z(E)>0, then a is certified exactly when Z_bad(E,a)=0. Nonnegative integer weights make this
equivalent to the absence of any violating positive-mass world; no probability threshold or
floating-point underflow is involved. A zero-mass evidence state is rejected. The planner
returns recovered mass, negative mass-weighted query cost and local query index, not an
executable recovery action. Recovering requires the stipulated factor model to faithfully
represent all possible worlds.

Exact variable elimination conditions each factor on the evidence, multiplies factors incident
to the selected variable and sums its two values. Distributivity proves the result equals the
original count, by induction on the eliminated variables. Choose the variable with minimum
incident-union scope size; reject if that size exceeds the configured cap (default 12). Free
coordinates absent from all factors are summed in one power-of-two multiplier. The planner and
its count cache must be scoped to a fixed graph. Each cache separately retains at most 4096
entries by default; the limit is not a process RSS guarantee.

## Component-pruning theorem

Build the prior-factor hypergraph, and retain every connected component intersecting the
recovery predicate variables. The union of the omitted components is independent of the retained
assignment, since the factor product separates into disjoint coordinate sets. Conditioning on
positive-mass coordinate evidence maintains that factorization. Recovery predicates do not
depend on omitted components, so querying them cannot improve the optimal finite-horizon
recovery/cost pair, by the conditional-independence result in SURGEON-16/18. It may only supply
independent randomization and consume query budget. This suffices to remove their query
alternatives without eliminating their multiplicative mass from counts. It does not justify
dropping weakly coupled components or ignoring factors linking a proxy to a predicate.

The planner uses integer mass Bellman backups, optimizing recovered mass first and then
negative weighted query count. It retains deterministic or noisy proxies connected to predicate
variables, even when those proxies do not appear in the predicates themselves.

## Executed results

Two predicate conjunctions on four coordinates, two correlated proxy coordinates, and optional
independent nuisance variables (one biased). Deterministic proxy prior excludes inconsistent
assignments; noisy prior assigns weight 4 to matching values and 1 to mismatching values.
Widths 8/16/32/64, horizons 1..3. Sparse models have six active coordinates. The unpruned arm
is run only at width eight. Each timed arm starts with new planner and count caches.
Normalized values compared exactly against a six-field factor oracle; selected query witnesses
checked against the local Bellman backup. Small fixtures also have an independent explicit-world
oracle in the test suite.

| Prior | Width | Query pruning | Backups | Count calls | Max elimination scope | Online ms |
|---|---:|---|---:|---:|---:|---:|
| Deterministic | 8 | No | 622 | 1572 | 3 | 75.10 |
| Deterministic | 8 | Yes | 212 | 584 | 3 | 25.83 |
| Deterministic | 16 | Yes | 212 | 584 | 3 | 25.32 |
| Deterministic | 32 | Yes | 212 | 584 | 3 | 25.69 |
| Deterministic | 64 | Yes | 212 | 584 | 3 | 26.53 |
| Noisy | 8 | No | 884 | 1731 | 3 | 125.31 |
| Noisy | 8 | Yes | 354 | 699 | 3 | 32.32 |
| Noisy | 16 | Yes | 354 | 699 | 3 | 32.06 |
| Noisy | 32 | Yes | 354 | 699 | 3 | 32.26 |
| Noisy | 64 | Yes | 354 | 699 | 3 | 32.72 |

All 30 wide root comparisons preserve normalized optimal value, with valid local query
witnesses when a query is chosen. Largest incident factor scope is three (eight possible
assignments before summing). Deterministic and noisy 64-field models respectively retain
269/319 policy entries and 584/699 count entries. A 64-field universe contains 2^64
assignments, but deterministic factor zeros restrict actual positive support. The algorithm
does not enumerate the universe. This fixture has only six relevant/connected fields and
does not demonstrate tractability on arbitrary 64-field correlated problems. Elimination
cost depends exponentially on induced scope, and search still depends on the active field
count and horizon.

| Horizon | Deterministic recovery probability | Expected queries | Noisy recovery probability | Expected queries |
|---:|---:|---:|---:|---:|
| 1 | 1/4 | 1 | 0 | 0 |
| 2 | 7/16 | 7/4 | 1/4 | 3/2 |
| 3 | 7/16 | 7/4 | 3/8 | 9/4 |

A noisy proxy alone cannot certify recovery because conflicting worlds have positive
mass. The deterministic proxy may certify it exactly.

## Verification receipt

Five focused Python tests passed (0.87 s after the closure-binding-only edit).
2,916 exact count comparisons against direct enumeration: twelve random positive-mass
four-field graphs, all 81 partial assignments, prior mass and both action-violation counts.
48 exact planning comparisons against the previous explicit-weighted planner across
three proxy strengths, four evidence roots and four horizons; checked query witnesses.
Tests cover deterministic/noisy proxies, impossible evidence, free 64-bit coordinates,
and failure on an elimination scope cap. The timed local campaign took 1.08 s process
elapsed and 96,652 KiB peak RSS. Single run, no throughput generalization claim.

Tested implementation blob 711ea67a86f545ebd4e12df8a77b30127d44eaff; test blob
6ec75dfb2f2e5a2bf05975462fac049151322a5f; dependency surgeon_approx.py blob
92b9ab85ee4d5684bd991d01211f7cd4ba0bd6bb. Timing was collected before an equivalent
explicit closure binding. Previous SURGEON-19/20/23 CI succeeded (run 46343208103).
Latest full repository CI, Ruff, Lean and sealed families remain separate gates.

Run:
```sh
python -m datagoblin.environments.surgeon_factor
python -m pytest tests/unit/test_surgeon_factor.py
```

Next: SURGEON-22 learned eviction, variable-elimination ordering and connected low-treewidth
controls with many genuinely active coordinates. Retain exact weighted counting and exact
fallback. Real Baby Goblin and BPD experiments, Lean refinement, and assurance of external
priors remain outstanding.
