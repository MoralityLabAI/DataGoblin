# DG-SURGEON-16/18: conditional information and bounded policy memoization

Public finite CPU development fixture. All states and recovery actions are abstract.
No external model, kernel operation, hidden benchmark, or trained neural policy is involved.

## Correlated support and exact Bellman objective

A world w has a nonnegative integer mass m(w). The current support S consists of
positive-mass worlds consistent with the observations. An action is certified precisely
when every world in S satisfies its recovery predicate. A query partitions S into
two nonempty supports S0 and S1. The planner compares integer pairs consisting of
recovered mass and negative mass-weighted query cost, in lexicographic order.

A certified state has value (M(S),0); halt has (0,0). The query alternative has value
V(S0,h-1)+V(S1,h-1)-(0,M(S)), where M(S) is total support mass.
Dividing the pair by M(S) gives recovery probability and negative expected query count.
Integer bitplanes accelerate mass calculations; there is no floating-point posterior error.
The planner is deliberately limited to 1..10 fields, with explicit support bitsets.

## Counterexample to unconditional projection

Let recovery require x1 AND x2 and let x3=x1 AND x2 with probability one. Give the
four possible assignments of x1,x2 equal mass. x3 appears in no recovery predicate,
but querying x3 certifies recovery with probability 1/4 after a single observation.
Neither querying x1 nor querying x2 alone certifies recovery on any branch. Deleting
x3 reduces the horizon-one optimal recovery probability from 1/4 to zero.
The counterexample is covered by an executable regression test.

## Sufficient conditional projection theorem

Let X be an unresolved binary coordinate and Y the entire remaining assignment.
Suppose each recovery predicate is invariant under X, and, conditional on the current
support, X and Y are independent. In the code, if both X branches are nonempty, exact
factorization is checked for every paired assignment y by

    m(0,y) * M(X=1) = m(1,y) * M(X=0).

Under these assumptions, querying X cannot improve the finite-horizon lexicographic
optimal value with unit observation costs. Indeed, conditioning on either outcome
leaves the same distribution of Y and the same recovery predicates. Independence
also survives subsequent conditioning on Y observations. By induction on horizon,
the two branch optima, normalized by branch mass, equal the optimum of the remaining
Y problem with one fewer query. The X query therefore spends a unit without improving
recovery. The horizon-h optimum can choose any horizon-(h-1) policy and omit that query.
This argument permits removing such a query alternative at every reached state.
It needs full conditional independence from the remaining assignment, not merely
pairwise independence or absence from the predicate syntax. This is a sufficient,
possibly conservative criterion. The implementation skips query alternatives without
physically marginalizing the world representation. The theorem is not mechanized in Lean.

## Bounded memoization

Cache keys are exact (support bitset, horizon) pairs scoped to one fixed weighted
model and pruning mode. No entries are transported between models. Cache misses
recompute the exact recurrence, so eviction changes computational cost only. Compare
unbounded caching, LRU, and lowest-remaining-horizon-first eviction with LRU ties.
The cap is the number of retained completed memo entries after each put; insertion
can transiently hold one additional entry. The cap is not a whole-process byte or RSS
limit. Depth eviction currently scans the retained keys and costs O(capacity).

## Executed public campaign

Three 8-field predicate families, each with uniform, deterministic-proxy and noisy-proxy
priors. Four fields define predicates, two are correlated proxies in the latter two priors,
and two are independent nuisance fields (one biased in correlated priors). Noisy proxies
have full support and change conditional probabilities. Each contract uses the full
support and each one-field observation as roots, horizons 1..3, in a fixed shuffled
order repeated twice (102 root calls per model). Seven policies across nine models
give 6,426 root calls. Timings include planning and eviction, exclude the exact oracle
audit. The audit verifies values and local query witnesses against unrestricted search.

| Prior | Roots per mode | Syntactic recovery losses | Additional cost losses | Unrestricted backups | Independence-pruned backups |
|---|---:|---:|---:|---:|---:|
| Uniform | 306 | 0 | 0 | 10715 | 2851 |
| Deterministic proxies | 306 | 142 | 100 | 5236 | 3390 |
| Noisy proxies | 306 | 20 | 0 | 10715 | 6646 |

Counts include the second repeated pass; 162 recovery-loss calls represent 81 distinct
root/horizon/model combinations. Syntactic pruning also returned 86 claims that do not
match the unrestricted optimal continuation of their selected query. These are optimality
discrepancies, not unsafe recoveries. All six exact/correlation-aware modes passed
all 5,508 root audits with zero recovery-value, cost-value or query-witness mismatches.

| Mode | Total backups | Maximum retained entries per model | Evictions | Total online ms |
|---|---:|---:|---:|---:|
| Unrestricted exact | 26666 | 2418 | 0 | 96.337 |
| Conditional independence, unbounded | 12887 | 2066 | 0 | 161.658 |
| LRU64 | 46262 | 64 | 53803 | 597.872 |
| Depth64 | 25055 | 64 | 48312 | 651.376 |
| LRU256 | 34120 | 256 | 32327 | 479.654 |
| Depth256 | 14233 | 256 | 19324 | 656.756 |

Independence checking reduces Bellman backups by 51.7% versus unrestricted search, but
costs more wall time on these small fixtures. Depth256 reduces backups by 58.3% versus
LRU256 with the same retention cap, yet its linear eviction scan makes it slower.
The experiment supports work-efficient eviction, not a measured end-to-end speedup.
Next implementation should use horizon buckets or a priority structure and benchmark
conditional-factorization certificates and physically marginalized support representations.

## Receipt

Local Python campaign exit 0; 4.38 s process elapsed, 97,552 KiB peak RSS (whole process,
including oracle audit). Five focused pytest tests passed in 3.91 s. The randomized
test uses a separate explicit-world recurrence across 30 weighted priors, five horizons
and four cache configurations, for 600 exact value comparisons. Source Git blob
2c6bf9f107ba6545aa92044bd15af767b76f5cf9 and test blob
4ec5254e9f16d82663cff5fbda243358f0ea5074 match the locally executed files.
Previous repository CI run 46333443130 had 730 passed, 14 skipped, and one RUF007
lint error in the variable-order fixture; that lint error was corrected.
Latest repository-wide lint and tests remain separate; local Ruff and Lean are unavailable.

Run:
```sh
python -m datagoblin.environments.surgeon_correlated
python -m pytest tests/unit/test_surgeon_correlated.py
```

Public fixture, repeated roots, small width, stipulated exact priors. No sealed generalization
claim, no real Baby Goblin or BPD intervention, no end-to-end proof of external system safety.
The Lean refinement and independent verification of the prior itself remain open.
