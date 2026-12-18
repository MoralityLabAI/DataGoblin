# DG-SURGEON-12/13: verified symbolic planning and Lean semantic scaffold

Public CPU development fixture. The environment is a finite uniform independent binary cube,
with symbolic action predicates and unit observation costs. No real kernel or model execution.

## Representation and correctness argument

Encode each action predicate as a reduced ordered binary decision diagram (ROBDD),
represented by immutable structural tuples. Memoized disjunction combines clauses for
an action. Restriction evaluates a queried coordinate, reduces equal branches, and
retains increasing variable order. Remove false predicates and duplicate predicates;
a true predicate immediately certifies recovery. The local environment must retain
the original action identities for actual execution: this planner returns recovery
value and query index, not a concrete recovery action.

The support of the predicate set is the union of its diagram variable sets.
Variables outside that support are irrelevant under the independent cube model.
An order-preserving relabeling of active coordinates onto consecutive integers,
together with a sorted set of reduced predicates, defines an exact residual key.
Equal keys give a bijection of relevant assignments, preserve certification and
preserve all relevant observation partitions. The horizon can be truncated to the
number of relevant coordinates. This key is sufficient but not complete for all
permutation/polarity symmetries; no minimality claim.

For a state with remaining budget h, score is the exact rational pair
(recovery probability, negative expected observation count). A certified terminal
is (1,0); halt is (0,0). A relevant query contributes the average of its two child
scores minus (0,1). The planner maximizes the lexicographic pair. Equal canonical
keys preserve value by induction on h. The canonical maximizing query is mapped
back through the local active-coordinate list. Irrelevant-coordinate deletion
uses the SURGEON-10 argument and cannot be applied directly to correlated supports.

## Proof-carrying library

The offline solver records a finite table of canonical state/horizon keys and claims.
The independent checker never calls the planner. It checks ordered reduced diagram
structure, canonical keys, terminal claims, child closure, all alternative query
backups, and the witness attaining the lexicographic maximum (ties allowed).
Horizon strictly decreases, so induction establishes exactness of every admitted
entry relative to the shared symbolic semantics. The admitted mapping is immutable.
The online planner reuses an entry only on exact key equality and otherwise runs
exact recursive search. The checker and planner share trusted BDD primitives;
this is not a cryptographic trust boundary or a verified parser for external files.
Callers must obtain the library from admit(), not supply arbitrary mappings.

## Executed benchmark

Four TRAIN structures form the library. Four coordinate-spread variants of TRAIN
and four separate public TEST structures are embedded at widths 16, 32, 64 and
budgets 1..6, yielding 72 roots per cohort. Each mode uses fresh helper caches and
a fresh planner, with memoization shared across its roots. All values and positive
query witnesses checked against raw-coordinate exact search outside the timed
section; 432 comparisons, zero mismatches. These sparse contracts contain at most
eight relevant coordinates. A separate fully relevant 64-coordinate conjunction
at budget two is a sanity test, not a dense 64-coordinate full-depth benchmark.

| Cohort | Planner | Expanded nodes | Edge backups | Online ms |
|---|---|---:|---:|---:|
| Renamed | Raw ordered BDD | 2916 | 9960 | 136.934 |
| Renamed | Canonical | 493 | 1883 | 20.969 |
| Renamed | Verified library | 0 | 0 | 0.772 |
| Structural | Raw ordered BDD | 4915 | 19081 | 164.566 |
| Structural | Canonical | 1043 | 4450 | 51.733 |
| Structural | Verified library | 895 | 4006 | 48.694 |

Library: 631 entries, 1883 offline backups, 23.106 ms build. Independent admission
checks 631 states and 1883 backups, 17.553 ms. Renamed online hits 72/72. Structural
online library hits 3598 (includes recursive subproblems). Including offline build
and verification, renamed cohort total 41.43 ms vs 136.93 ms raw, about 3.3x.
On structural contracts the canonical-only arm is faster than building, admitting
and using the library once. This shows most structural benefit comes from canonical
memoization; reuse yields a smaller marginal benefit. All timing is a single local
run, not a general throughput estimate. Nested structural tuples and caches can
still grow exponentially for difficult diagrams. No general 64-variable tractability
or asymptotic memory guarantee follows.

Five local pytest tests passed: 60 randomized small contracts, 180 value comparisons
against the earlier bitset solver, exhaustive cofactor checks within those contracts,
bad values/queries/missing child and nonordered-diagram rejection, immutable mapping,
wide transport and full-relevance control, and full campaign replay. Python 3.13.5,
campaign 1.38 s process time, 99096 KiB peak RSS, CPU only. Test run 1.30 s.
Committed source blob 4c0e50e915855aca00b861a2b37760006699b0c0 and test blob
bae68a9d43b34bd5dfbdf217d22995a6e001cf0e match the executed local files. Repo checkout
unavailable in the local sandbox; focused tests used a local copy of surgeon_wide.py
from the preceding campaign. Full-repository CI is a separate gate.

## Lean status

docs/lean/SurgeonTransport.lean is a standalone Lean 4 draft with proofs for reduced
branch evaluation, cofactor semantics, irrelevant-coordinate predicate projection,
certificate cover and transport, and uniqueness of total tables satisfying a finite
horizon recurrence. No Lean executable is installed locally. The source is uncompiled
and must not be counted as a checked theorem. Remaining obligations: ordered BDD
refinement, finite uniform assignment measure, optimal-policy projection,
canonical-key witness transport, exact rational lexicographic recurrence, and
finite certificate DAG closure linked to the executable checker.

Run:
```sh
python -m datagoblin.environments.surgeon_symbolic
python -m pytest tests/unit/test_surgeon_symbolic.py
lean docs/lean/SurgeonTransport.lean
```

Next: independently stewarded structural families, BDD variable ordering controls,
bounded-memory caches and honest end-to-end amortization; Lean compile and refinement
before making formal assurance claims. No real Baby Goblin or BPD weights were used.
