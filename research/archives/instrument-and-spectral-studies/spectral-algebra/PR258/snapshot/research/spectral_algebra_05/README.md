# SPECTRAL-ALGEBRA-05

Bounded structural optimization of mixed-basis arithmetic graphs. CPU only; run from repository root:

```sh
(ulimit -v 1048576; ulimit -t 90; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; python -m research.spectral_algebra_05.structural --out /tmp/sa05.json)
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s research/spectral_algebra_05 -v
```

The inherited arithmetic verifier checks every local input pair and all external assignments. Every vertex retains the additive SA-02 cost model and SA-03 three-class gauge quotient. Graph families are synthetic paths, trees, ladders, grids, sparse pair graphs and complete pair graphs on an initial separator. Moduli vary by gate. The benchmark contains 27 public qualification graphs plus three public stress grids of size 8, 9 and 10. There are three policies per graph and at most 16 expanded cutset nodes per policy. Exact reference elimination is performed on 24 graphs with predicted scope at most 10; the other six use certified intervals. Timing includes planning, search and circuit verification, but excludes reference solving and certificate replay. The process-wide virtual-address-space limit is 1 GiB, CPU limit 90 seconds; RSS is observed, not separately hard-capped. These are equal branch budgets, not matched CPU budgets.

## Certificate

Each bucket collects factors containing a variable. If its union scope exceeds the cap, split into bounded sub-buckets; minimize each separately. The sum of independent minima is a lower bound for the jointly minimized sum. No split gives an exact solve with argmin reconstruction. A feasible incumbent is initialized by deterministic coordinate descent. Branch on a split variable, condition all three values, and inherit the parent bound. The maximum of available valid lower bounds is also valid; first-fit mini-bucket partitions at different caps need not be nested. The certificate records the fixed assignments, elimination order, acquired levels, inherited lower bound and expanded variable at each node. The replay checker recomputes each bound, checks complete ternary coverage and verifies the incumbent independently by arithmetic replay. The lower-bound replay shares the mini-bucket implementation; exhaustive small instances and the independent frontier DP test provide additional checks. This is a certificate for the declared finite cost model, not a Lean proof or a measured ZK backend result.

## Qualification results

| Policy | Certified optima / 30 | Sum of final gaps | Expanded nodes | Strong calls | Solver CPU s |
|---|---:|---:|---:|---:|---:|
| Cheap (scope 5) | 24 | 22 | 118 | 0 | 8.858 |
| Strong (scope 7) | 28 | 8 | 66 | 228 | 7.130 |
| Adaptive | 28 | 10 | 66 | 167 | 7.235 |

All 90 circuits and 840 branch records passed replay. The adaptive threshold requests scope 7 only if a split occurred and the incumbent gap is between one and eight inclusive. It uses fewer strong acquisitions but has a worse aggregate gap than always-strong. Grid 10 (100 vertices, predicted elimination scope 15): cheap interval [1271,1278], strong [1273,1278], adaptive [1271,1278]. The full benchmark and proof replay took 27.10 CPU seconds, peak RSS 100620 KiB. CPU timings are single-run measurements. Five new dedicated tests and seven inherited SA-04 tests pass. Both SA-04 receipts reproduced after removing CPU timing fields. The final source adds validation restricting the cheap scope to 3–5; the benchmark uses 5 throughout, and the cap guard was tested after that change.

Generated receipts remain outside Git. Public roots are qualification data, not blinded evaluation. The compiler omits cross-gate shared expressions, layout and backend-specific costs. No model calls or training, GDK recipe, Lean replay, full repository CI or Ruff verification were performed. `RUN_PROMPT.md` describes the next controller qualification.
