# DG-SURGEON-09/10/11: bit-parallel cofactors and irrelevant-coordinate elimination

Public finite development fixture, CPU only. No model checkpoints or actual kernel operations.
This extends the abstract recovery planner from SURGEON-08. It does not benchmark the original
transport library end to end or claim an improvement to an actual kernel.

## Exact cofactor

For n free binary coordinates, encode a predicate as an integer with 2^n bits; bit w gives
its truth value at assignment w. To condition coordinate i on b, select alternate blocks of
length 2^i, shift the b=1 blocks into the b=0 positions, and compact the selected blocks.
At each stage, OR with a right shift by the current block length and mask away the redundant
upper half of each double-sized block. After n-i-1 stages the rows are contiguous in the
original order with coordinate i deleted. This is a sequence of big-integer operations,
not O(n) bit complexity: truth-table storage remains exponential in n.

Compare against the independently implemented scalar assignment-index formula.
4,608 randomized tests at widths 1..8 and 36 additional full-width comparisons at
8, 12 and 16 fields all agreed exactly. Single-run timings for the 36 comparisons:

| Fields | Cases | Scalar seconds | Bit-parallel seconds |
|---:|---:|---:|---:|
| 8 | 8 | 0.0001820 | 0.0000151 |
| 12 | 12 | 0.0059898 | 0.0000648 |
| 16 | 16 | 0.5096079 | 0.0029894 |

Both methods receive the same random truth tables, with the extraction cache initially
empty. These small microbenchmarks include mask construction but exclude random input
generation. The width-16 extraction batch is about 170x faster than the Python scalar
reference. This is not a claim against a native optimized implementation.

## Irrelevant-coordinate theorem

Suppose a complete binary cube has uniform conditional world mass and every residual
recovery predicate f satisfies f(x,i=0)=f(x,i=1). Let V_h be the lexicographic pair
(recovery probability, negative expected number of queries) with a unit query cost.
Deleting coordinate i preserves V_h for all h.

Proof: project a policy that never queries i into the smaller cube and lift it back with
the same distribution of outcomes and costs. If a policy queries i, its two conditional
problems have identical residual predicates on the other coordinates and equal mass.
By induction on remaining budget, the value of such a query is the optimal reduced-cube
value with h-1 queries minus the unit query cost. The reduced optimal value is monotone
in budget (an unused query is allowed), so the query cannot improve the lexicographic
optimum. The same argument applies after any observations of relevant coordinates.
Remove irrelevant axes repeatedly. A maximizing reduced query has an original-coordinate
witness. If r axes were removed, multiply recovered-world counts and summed query
costs by 2^r; normalized values are unchanged. The environment still determines the
certified local action. This proof assumes uniform complete cubes, independent axes,
unit query costs and action predicates that do not depend on the omitted coordinates;
it does not apply directly to correlated supports or information with external value.

## Executed width campaign

Three sparse contract structures embedded in dispersed coordinates, with 4 or 6 relevant
fields; two separate dense controls have every initial coordinate relevant. Both planners
use identical bit-parallel cofactors and memoization of residual action masks; the only
difference is the irrelevant-axis pruning. Each arm starts with fresh cofactor and low-mask
caches and a new planner. The full-mask helper cache is shared. Timed sections include
building predicates and solving the roots, exclude subsequent independent value/witness
checks. A root is one contract/horizon combination, not a sampled trajectory.

| Cohort | Width | Max budget | Roots | Baseline backups | Pruned backups | Baseline ms | Pruned ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sparse | 8 | 4 | 12 | 4381 | 1011 | 12.86 | 4.28 |
| Sparse | 10 | 4 | 12 | 7910 | 935 | 25.29 | 4.01 |
| Sparse | 12 | 4 | 12 | 13130 | 801 | 88.74 | 3.64 |
| Sparse | 16 | 6 | 18 | not run | 1400 | not run | 7.62 |
| Dense | 8 | 4 | 4 | 2443 | 1868 | 8.26 | 8.15 |
| Dense | 10 | 3 | 3 | 1582 | 1295 | 6.65 | 7.53 |

61 pruned roots audited; 43 directly paired with unreduced exact planning, and all 54 sparse
roots independently compared with their embedded core oracle after scaling. All selected
query witnesses checked against the original-coordinate planner when available and the
core oracle for sparse roots. Zero value or witness mismatches. Four focused tests passed,
including 360 exact-value comparisons across 72 random truth-table instances and budgets.
The 16-field baseline was intentionally omitted to bound resources; no 16-field speedup
ratio is claimed. Sparse width-12 pruning removes 93.9% of backups and takes about 24x
less wall time in this run. Dense controls show that pruning overhead can outweigh
saved backups. This is public development evidence, not a sealed independent holdout.

## Receipt

Python 3.13.5 local campaign exit 0, 1.46 s elapsed, 98,312 KiB peak RSS, CPU only.
Four focused tests passed in 0.90 s using the package import path.
Implementation Git blob 2fb3bc08d9feb768f50a330d8c2a6490ecfb1f60 matches the locally tested
source; the timed source differs only in equivalent tuple construction for dispersed
coordinates. Full-repository CI is separate; no generated runs or weights committed.

Run:
```sh
python -m datagoblin.environments.surgeon_wide
python -m pytest tests/unit/test_surgeon_wide.py
```

Next: combine the reduced cofactor representation with verified residual transport and
charge all library construction and verifier costs. Explore symbolic DNF/BDD alternatives
before increasing width beyond 16, since the bitset itself remains exponential.
Proof-carrying policy entries and a Lean mechanization remain open. No real Baby Goblin
weights or BPD intervention were used.
