# DG-SURGEON-19/20/23: bucket eviction, exact marginalization, and bounded approximation

Public finite symbolic recovery development fixture. CPU only. No external model, real kernel, or privileged operations.

## 1. Horizon-bucket cache

Replace the scan-based depth-priority eviction in the earlier experiment with an array of ordered dictionaries indexed by remaining horizon. An occupancy bitmask identifies the lowest nonempty bucket using its lowest set bit; evict its least recently used key. Reads and replacements maintain the same within-horizon recency order as the scan policy. For the bounded horizons in this implementation (0..10), this takes a constant number of dictionary and integer operations. The retained-entry bound is not an RSS or byte cap; insertion can briefly exceed the cap by one. This is a separate experimental planner, not yet a replacement for the previous correlated planner.

A randomized differential trace covers 12,000 iterations (lookup and optional insertion) across four capacities: 0, 1, 16, 64. Every lookup, retained key/value set, capacity and eviction count agrees with the scan implementation.

The planning benchmark uses one eight-field weighted problem with one known independent nuisance field omitted from queries. Seventeen observation roots times three horizons, shuffled and repeated twice, yield 102 calls per cache configuration. All six configurations return exactly the same answers within each capacity. Scan and bucket modes have identical work counters.

| Capacity | Policy | Bellman backups | Evictions | Online ms |
|---:|---|---:|---:|---:|
| 64 | Scan | 9399 | 18572 | 162.657 |
| 64 | Bucket | 9399 | 18572 | 76.177 |
| 64 | LRU | 19854 | 24302 | 161.081 |
| 256 | Scan | 3708 | 5714 | 119.718 |
| 256 | Bucket | 3708 | 5714 | 29.475 |
| 256 | LRU | 13402 | 12386 | 97.585 |

At 256 entries the bucket implementation is about 4.06x faster than scan and 3.31x faster than LRU, and uses 72.3% fewer backups than LRU. Single-run local timing, same problem and query restrictions; no claim about broader performance.

## 2. Exact marginalization of restricted policies

Let X be a block of dropped fields, Y all retained fields, and let every recovery predicate be invariant in X. The planner is restricted to observing Y coordinates. Replace the original probability measure P(X,Y) with the exact marginal P_Y(Y); use the projected positive-mass support and project each recovery predicate.

For any retained-coordinate observation history, the supported Y assignments are precisely the projection of the original support restricted by that history. Certification of an action depends only on those Y assignments, by predicate invariance. Each Y-only policy therefore has the same recovery outcome and number of queries on every supported lift of a retained assignment. Summing over lifts preserves both recovered mass and mass-weighted query cost. The original restricted optimum and the smaller unrestricted optimum agree, with a local coordinate witness. No independence assumption is necessary for this restricted-policy equivalence; it does not establish equality to the original unrestricted optimum.

Implemented exact marginalization by integer aggregation and predicate projection. The eight-field fixture projects to four fields (256 versus 16 possible assignments). Both representations use 172 backups and return identical mass/cost pairs across four horizons. Projection costs 0.220 ms; original restricted planning takes 1.231 ms and projected planning 1.347 ms in this run. There is no measured end-to-end speedup on this tiny fixture. Thirty random four-field priors with possible zero weights, five horizons and two scalar objectives add 300 differential checks.

## 3. Approximate compactification with a support-preserving bound

Fix horizon h and a nonnegative rational query penalty lambda. A certified policy has utility

    u(w) = 1{recovered}(w) - lambda * queries(w),

which lies in [-lambda*h, 1]. Denote the optimum over certified policies by V(P), and the optimum restricted to querying Y by V_Y(P). Set Q = P_X times P_Y. Require that support(Q) = support(P) and that all action predicates are invariant in X.

Proof:
1. Equal support gives exactly the same feasible certified policies under P and Q, including every branch reachable by observations. For each fixed policy the utility difference in expectation is at most (1+lambda*h) TV(P,Q), since utility has that range.
2. Under Q, X is independent of all retained fields. Observing X can only provide external randomization for Y decisions and consumes budget; an optimal deterministic Y-only policy is sufficient. Consequently V(Q)=V_Y(Q).
3. A Y-only policy's utility depends solely on Y. Because P and Q share P_Y, V_Y(P)=V_Y(Q).
4. Taking the optimum in step 1 and substituting steps 2 and 3 gives

    0 <= V(P)-V_Y(P) <= (1+lambda*h) TV(P,Q).

Only one TV term is needed. The same bound applies to the utility of a Q-optimal restricted policy deployed under P, because its expected utility is unchanged by the marginal-preserving transformation. For lambda=0 the bound applies to recovery probability; it does not bound the lexicographic secondary cost among policies tied in recovery probability. By Pinsker, the TV term is at most sqrt(I_P(X;Y)/2) for mutual information in nats. The proof assumes exact priors, finite horizon and unit-cost deterministic field queries; it is not a Lean-checked proof.

Support equality is essential. Example: a one-bit predicate requires x=1, P(x=0)=10^-6, Q(x=0)=0. TV=10^-6, but at horizon zero the certified recovery optimum changes from zero to one. Therefore this implementation rejects product approximations that introduce or delete positive-mass worlds. The exact marginal representation remains valid for restricted policies even for nonrectangular supports. Real execution would still require a support certificate based on trusted observations and predicates.

## 4. Executed bound audits

24 structured cases (four proxy strengths, three horizons, lambda in {0,1/20}) and 240 randomized positive-mass four-field cases. All 264 bound checks passed using exact Fraction arithmetic. In each case the product prior and original have the same support, and the marginal optimum equals the full-dimensional restricted optimum. Structured cases with nonzero observed utility regret:

| Proxy strength | Horizon | Lambda | TV | Regret | Certified upper bound |
|---:|---:|---:|---:|---:|---:|
| 8 | 3 | 0 | 0.435475 | 0.020833 | 0.435475 |
| 8 | 3 | 1/20 | 0.435475 | 0.003472 | 0.500796 |

All other structured cases have zero regret. This illustrates the bound can be loose; it is a sufficient guarantee, not a calibrated estimate of regret. The randomized cases use public seeds and small supports, not a sealed test suite.

## Receipt

Python 3.13.5 local campaign elapsed 1.52 s, peak RSS 96408 KiB, exit 0. Five focused pytest tests passed (0.93 s via package import path). Implementation blob 92b9ab85ee4d5684bd991d01211f7cd4ba0bd6bb and test blob 9ea7802a61ba28364b52090510cce30718626cac. The full checkout could not be retrieved locally; tests used matching standalone source. Previous repository CI for 3771efd7124bdac1228a896f6815aeec4dee1336 succeeded (run 46338390041). New full-repository CI and Ruff remain separate.

Run:
```sh
python -m datagoblin.environments.surgeon_approx
python -m pytest tests/unit/test_surgeon_approx.py
```

Next: SURGEON-21 factor graph representation and SURGEON-22 learned eviction under matched cache and time budgets; use the TV bound to select safe marginalization candidates. The current module explicitly enumerates worlds up to width 10. Factor graphs, learned eviction, Lean refinement, real Baby Goblin/BPD and external system safety are outstanding.
