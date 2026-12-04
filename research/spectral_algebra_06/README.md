# SPECTRAL-ALGEBRA-06

CPU-only evidence-acquisition qualification, based on SA-05. Run from the repository root; generated outputs stay outside Git (or run in a temporary checkout).

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest discover -s research/spectral_algebra_06 -v
(ulimit -v 1048576; ulimit -t 90; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; python -m research.spectral_algebra_06.acquire)
OPENBLAS_NUM_THREADS=1 python -m research.spectral_algebra_06.benchmark_cache
```

## Counterfactuals

Every unresolved training state is probed at scope 5, then all three additional actions run on identical residual factors: scope 7 with the selected order, scope 5 with reversed order, and scope 7 with reversed order. Local gap reduction is measured relative to the incumbent; an exact subproblem is resolved even if it lies above the incumbent. This is local evidence value, not exact long-horizon action regret. Twenty-one public training roots attempted, 12 contributed nonterminal states, 57 states and 171 action measurements. Ten features, three ridge fits with two outputs each (local gain and log CPU milliseconds). The learned ordering is outside trusted pruning. Numeric cache keys include exact factor scope, dtype, shape, bytes, order and cap. The cache is bounded to 128 entries per solve.

14 distinct public evaluation roots, four policies, 56 verified circuits and 236 replayed branch records. Nominal 150 ms soft CPU deadline between complete branch transactions; initialization and replay can overshoot (maximum observed 364 ms). The maximum branch cap is 32. Solver time includes circuit verification, excludes separate proof replay and serialization. Strong means always acquire scope 7 after the scope-5 probe when unresolved; it differs from the SA-05 direct scope-7 baseline. Training uses public roots and measured CPU labels; fitted parameters and timed results may vary across runs. No independently custodied final evaluation.

| Policy | Certified / 14 | Sum gap | Solver CPU s | Extra acquisitions |
|---|---:|---:|---:|---:|
| Cheap | 6 | 38 | 2.020 | 0 |
| Probe + strong | 8 | 22 | 1.934 | 47 |
| Threshold | 8 | 19 | 1.981 | 45 |
| Fitted | 7 | 24 | 2.046 | 29 |

Full run including training, audit and receipt serialization used 14.10 CPU seconds; peak RSS 99088 KiB, hard 1 GiB virtual address-space limit and 90 s CPU limit. Fitted controller is not promoted. The receipt was produced before the optional symbolic cache was added (default disabled; cache addition leaves the prior control flow unchanged). Timing differences are single-run observations.

## Structural compactification

The symbolic planner only uses factor scopes and remaining variable IDs. Exact-key reuse across sibling assignments is therefore safe. Numerical reuse additionally requires identical factor bytes, dtype, shape, scope, cap and order. The optional symbolic cache is local to a solve. Eight paired public grid roots with four branch expansions each, alternating arm order, gave 4.255325 CPU s without caching vs 2.041274 s with it, 68 symbolic cache hits. All 16 circuits and 208 branch records replayed; identical lower/upper bounds, path, proof, expansions and numeric work per pair. Each pair receives a generous 10 s soft limit and the same four-branch cap. This is an equal-work ablation, not a hard per-root CPU budget claim. The test suite contains five new tests (exact cache key, sibling reuse, zero-budget interval, tamper rejection, cache equivalence). Five inherited SA-05 tests also passed. Both experiment receipts are kept outside Git.

## Limits

Synthetic GF(2) quadratic-kernel additive cost model, no measured ZK backend. Proof replay recomputes the same mini-bucket implementation; the small independent frontier oracle test checks interval validity. Full CPU budget matching, process RSS caps per root, independent blind roots, full GDK lane, live model rollouts, Lean replay, Ruff, and full repository CI remain pending. The next gate is to use the cache for all policies, add a direct-strong baseline and acquire longer-horizon counterfactual values including branch choice and incumbent improvement.
