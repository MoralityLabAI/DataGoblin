# SPECTRAL-ALGEBRA-07

CPU-only structural program compilation and interruption-safe certified search. Linux/POSIX, Python 3.10+, NumPy. Run from the repository root with one BLAS thread:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s research/spectral_algebra_07 -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m research.spectral_algebra_07.bounded --budget 0.25 --out /tmp/sa07-budget.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m research.spectral_algebra_07.benchmark --out /tmp/sa07-ablation.json
```

## Structural program

The mini-bucket interpreter determines its ordered factor groups, scopes, shapes and elimination axes solely from ordered input scopes, elimination order and cap. Compile that deterministic structure once, with distinct intermediate table IDs. Every evaluation builds fresh numeric outputs and discards dead tables. The cache contains only symbolic objects and has separate 128-entry LRU limits for orders and programs; there is no numerical memoization here. Reuse is restricted to the exact ordered scope signature, order and cap. Shape and integer dtype are checked; arithmetic assumes the small nonnegative integer cost model inherited from SA-01–06, not arbitrary unbounded integer inputs. The evaluator skips argmin tables for split programs. Tests compare the full lower bound, recovered assignment, split list and factor-add count against the uncompiled reference on 36 conditioned cases and check mutated input values and rejected scopes.

## Interruption-safe search

Four policies: direct scope 7, direct scope 7 without structural caches, scope 5 followed by scope 7 when the unresolved gap is at most eight, and scope 7 followed by reversed-order scope 7 when the unresolved gap is at most eight. Inherited lower bounds and maxima of independently valid bounds preserve soundness. All complete ternary branches are checked by the SA-06 certificate replay using the original mini-bucket interpreter, including independent arithmetic circuit replay. Only after successful replay is a complete snapshot written to a temporary file, flushed, fsynced and atomically renamed. A kill before publication preserves the preceding snapshot. No published file means explicit unresolved status. This is process-interruption atomicity on one filesystem, not a power-loss durability claim; directory fsync is omitted. The parent replays the last snapshot again. Full repeated proof replay is expensive; incremental certificate checking is a next-stage target.

The qualification forks isolated workers after warming the identical arithmetic index for the three weights in a single-threaded parent. Each worker sets a 1 GiB hard virtual-address-space limit, a nominal 250 ms ITIMER_PROF CPU timer and a one-second hard RLIMIT_CPU backstop. Timer granularity and accounting can overshoot the nominal target. The parent waits for child termination and records wait4 CPU and peak RSS, with a wall-clock kill fallback. RSS is measured, not hard-capped. Worker CPU includes problem construction, search, replay and checkpoint serialization, plus termination overhead. Warmup and final parent verification are outside the per-worker allowance. Do not describe this as a precise 250 ms end-to-end budget or a Windows-compatible worker.

## Public qualification

14 graphs (two roots for each of seven cases), four policies in alternating order; max 32 branches. All 56 final snapshots and 260 branch records replayed. 23 workers received SIGPROF; all retained verified snapshots. A separate short-timer unit test exercises the unresolved path. One run, no independent blind roots.

| Policy | Certified / 14 | Total gap | Child CPU s | Expansions | Program hits |
|---|---:|---:|---:|---:|---:|
| Direct uncached | 8 | 23 | 2.2372 | 12 | 0 |
| Direct cached | 8 | 22 | 2.4947 | 22 | 48 |
| Threshold | 8 | 24 | 2.5607 | 18 | 67 |
| Order portfolio | 9 | 22 | 2.2758 | 16 | 57 |

Total child CPU 9.568456 s, final parent audits 1.237967 s (excluding parent problem construction), maximum child CPU 0.364138 s, peak worker RSS 83192 KiB. No policy promotion on these public roots.

## Equal-work ablation

Eight separate public grid roots, four maximum branch expansions, alternate arm order. All 16 schedules and 184 proof records replayed. Direct cached vs direct uncached: 1.646212 vs 3.150017 process CPU seconds (1.91x), identical bounds, schedules, proof records, 28 branch expansions per arm, and 11,291,001 factor-add entries per arm. Cached arm has 60 program hits. In a separate numeric-only paired microbenchmark of 72 conditioned residuals with fixed orders, compiled/reference CPU is 0.074289/0.145942 seconds (1.96x), with identical results and 10,539,612 factor-add entries per arm. These are single-run timing observations. The full ablation includes complete checkpoint audit calls but does not serialize checkpoints to disk.

## Status

Seven new tests and five inherited SA-06 tests passed locally. Full repository tests, Ruff, Lean, independently custodied evaluation, hard end-to-end RSS/CPU budgets, GDK integration, multi-step learned control and real ZK compilation remain pending. No new model calls or training. Generated receipts stay outside Git per AGENTS.md. No measured ZK performance claim. See RUN_PROMPT.md for the next stage.
