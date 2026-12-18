# DG-SURGEON-14/15: variable ordering, learned ranking and exact policy transport

Public CPU development experiment. The new controller proposes a permutation only; the original
symbolic predicates are rebuilt in the proposed coordinate frame. No model controls authorization.

## Method

Train a nine-coefficient ridge regressor on log(1 + unique internal BDD node count). The inputs are
width, clause count, maximum and mean crossing clauses, maximum and mean active graph frontier,
and quadratic width terms (plus intercept). Training uses matching, chain and hub graph families:
three widths (8, 12, 16), four seeds per family/width, ten candidate orders per contract,
360 labeled examples. The ridge penalty is fixed at 0.1 after feature scaling. This is a small
statistical model, not Baby Goblin or a recurrent neural network.

Evaluation uses cycle, ladder and bipartite graph families, widths 8/12/16, three distinct seeds
per family/width. Every edge defines a signed two-literal clause; clauses alternate between two
action predicates. Ten proposals: natural and reversed order, DFS and reversed DFS, ascending
and descending degree, and four seeded random orders. Compare natural, DFS, smallest maximum
frontier (mean clause crossings then index as tie-breaks), learned ranker, and minimum node count
over all ten proposals. The best-of-ten arm requires constructing all candidate diagrams.

The semantic invariant is the set of recovery predicates after removing false and duplicate
predicates and treating a true predicate as terminal recovery. Each ordering is checked as a
bijection of original coordinate labels before applying the inverse permutation to every literal.
This syntactic transformation preserves the action truth functions under corresponding assignments.
The existing symbolic planner optimizes the exact rational recovery/cost pair; returned query
coordinates are mapped back and checked against the original-coordinate Bellman alternatives.
The model can affect cost and tie selection, not the optimization objective or predicate semantics.

## Results

27 public evaluation contracts, 135 selected-order evaluations, 45 full exact planning comparisons
at width eight and horizon three. Semantic checks compare sets of individual action truth-table
signatures, exhaustive at width eight and using 128 seeded assignments per selected wider order.
23,040 assignment checks (11,520 exhaustive at width eight and 11,520 sampled at widths 12/16).
No mismatches in the predicate-set audit, exact value comparisons or query-witness checks.

| Method | Cycle nodes | Ladder nodes | Bipartite nodes | Total nodes |
|---|---:|---:|---:|---:|
| Natural | 854 | 980 | 785 | 2619 |
| DFS | 304 | 615 | 653 | 1572 |
| Minimum frontier | 304 | 591 | 585 | 1480 |
| Learned ridge | 384 | 776 | 618 | 1778 |
| Best of ten | 299 | 556 | 541 | 1396 |

Node counts sum unique reachable nonterminal diagram nodes per contract; they are not measurements
of Python object memory. Frontier ordering reduces this count by 43.5% relative to natural ordering,
and is within 6.0% of the best-of-ten candidate result. The learned ranker reduces the count by 32.1%
relative to natural ordering and is worse than the frontier heuristic on each held-out family.

| Method | All-width selection + final build ms | Width-8 Bellman backups | Width-8 selection + build + plan ms |
|---|---:|---:|---:|
| Natural | 9.329 | 6020 | 339.994 |
| DFS | 7.104 | 5953 | 220.195 |
| Minimum frontier | 24.168 | 5953 | 181.949 |
| Learned ridge | 25.828 | 5949 | 182.557 |
| Best of ten | 108.814 | 5948 | 180.929 |

Wall times are one local run, aggregated across contracts, excluding the common fixture generation
and semantic audit. Each selected-order build starts with fresh symbolic caches. The candidate
generation cost is charged to every non-natural arm; feature computation is charged to frontier
and learned arms; the ten-candidate construction and size measurement is charged to best-of-ten.
All selected-order builds are charged separately, even where an implementation could reuse the
candidate diagram. Planning times are for width eight only. Learning fit (including example
generation and label construction) adds 65.27 ms and is excluded from online rows. The small
reduction in backup counts indicates that smaller BDDs chiefly reduce representation-related
work in this benchmark. Timing noise and cache effects remain important; no general throughput
claim is made. The learned model does not justify its extra complexity on these public families.

## Receipt

Local Python 3.13.5, NumPy 2.3.5, OPENBLAS_NUM_THREADS=1. Campaign 2.24 s elapsed,
99,472 KiB peak RSS, exit 0. Four focused pytest tests passed in 1.78 s. Tested source blob
88d0e481bfdda8a513d65aeabdf59c986eaad760, test blob
5d62359b1376e8b5b4a09dc5b61509c347e7a44c, symbolic dependency blob
56f9a77a59bbf112725ce7ea562081ab51b75303. Previous symbolic CI run 46332214893 had
726 passing tests and 14 skips; the single SIM109 lint finding was corrected before this experiment.
The latest full-repository CI has not been verified. The local sandbox cannot resolve github.com;
focused tests used byte-matched source files rather than a complete checkout.

Run:
```sh
OPENBLAS_NUM_THREADS=1 python -m datagoblin.environments.surgeon_order
python -m pytest tests/unit/test_surgeon_order.py
```

Next: establish a bounded-memory cache policy and compare exact search with eviction, then support
correlated observations with explicit conditional probability mass. The Lean compiler remains
unavailable in the local sandbox; the semantic scaffold is still uncompiled. A sealed structural
holdout, real model weights and action-identity-aware execution remain separate gates.
