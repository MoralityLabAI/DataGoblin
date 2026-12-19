# SPECTRAL-ALGEBRA-08

CPU-only qualification, inherited three-class basis quotient and additive GF(2) quadratic arithmetic cost model. Run from repository root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s research/spectral_algebra_08 -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m research.spectral_algebra_08.run --out /tmp/sa08.json
```

## Transactional coverage ledger

Each ledger belongs to one problem and constructs its factors locally; there is no cross-problem numeric proof reuse. The root is replayed once. A transaction replaces one verified leaf by all three conditioned children, checking each lower bound and the incumbent if changed before mutating the tree. An invalid transaction leaves the ledger unchanged. A lazy minimum heap over the verified leaf bounds supplies the global lower bound, capped by the verified feasible upper bound. Snapshots copy all records; `atomic_write` inherited from SA-07 publishes them atomically on one filesystem. The final cold verifier recomputes the bounds and checks coverage from scratch, including each recorded reparameterization. The bound checker shares the original mini-bucket algorithm, separately implemented from the compiled executor. Independent small frontier-oracle tests check the intervals. This is not a formally verified ledger or a process-crash durability guarantee. SA-08 tests in-memory transaction failure and atomic publication in the benchmark; new interrupted-worker qualification is pending.

## Integer reparameterization

For variable x, collect factors that contain x and their min-marginals m_i(x). Write the sum at each coordinate as k*q+r, 0<=r<k. Give the first r factors target q+1 and the others q. Shifts t_i(x)-m_i(x) sum to zero pointwise, preserving the complete objective. Each target is monotone in the summed min-marginal, so the sum of independent factor minima becomes the minimum of that sum, which is at least the previous sum of minima. This proves monotonicity of the independent-factor lower bound for every move; mini-bucket bounds across reparameterizations need not be monotone, so retain the maximum. The replay checks exact integer shifts and zero sums, then re-evaluates the shifted factors. Signed integer arithmetic is limited to the tiny declared cost domain, with guards on shifts and affected input values. This is a coordinate update, not a global dual optimum claim.

## Public qualification

14 graphs (two public roots for each of seven cases: grids 7–10, dense 10/13, sparse 15). Five maximum expanded branches per arm; alternating arm order. Equal branch caps, not equal CPU budgets. The first benchmark includes publication of each checkpoint to a temporary file (flush, fsync, rename); both final snapshots are cold-replayed outside the solver timers. The separate shifted search comparison does not publish intermediate files.

| Replay | Nodes checked | Expansions | Factor-add entries | Audit CPU s | Solver CPU s |
|---|---:|---:|---:|---:|---:|
| Full | 448 | 44 | 17124237 | 1.3631 | 3.0538 |
| Incremental | 146 | 44 | 17124237 | 0.4404 | 2.0938 |

All fourteen pairs have identical bounds, paths, proof records, and numerical work. Both certify 6/14 optima; total gap 27. Two sweeps at the root improve independent-factor bounds on 14/14 roots (+63 total), scope-seven bounds on 8/14 (+19), tie 6/14. All eight improved roots are grids. One-sweep acquisition at unresolved nodes improves 51/97 attempted additional bounds.

| Search | Certified / 14 | Sum gap | Expansions | Solver CPU s |
|---|---:|---:|---:|---:|
| Direct incremental | 6 | 27 | 44 | 2.0630 |
| Shifted incremental | 7 | 22 | 40 | 3.2438 |

56 returned circuits and 572 final proof records cold-replayed. Peak process RSS 104200 KiB. Single-thread BLAS; no new hard CPU or RSS cap in this run. Seven new tests and 32 inherited SA-02 through SA-07 tests passed. Pointwise objective preservation checked on 810 assignments of 30 signed random factor networks; tests reject nonzero, malformed and excessive shifts, missing/duplicate children, altered evidence, wrong incumbent and cross-problem fixture reuse. No model training, hidden-root evaluation, Ruff, full repository CI, Lean replay or actual ZK backend measurements. Generated receipts excluded from Git. Timing is a single local observation.
