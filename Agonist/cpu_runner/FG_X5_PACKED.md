# FG-X5.9: packed linear frontier reranking

Stacked on #169. The previous scorer reconstructs one-hot metadata, path
hashes and a rank-by-hash interaction tensor at every call. For normalized
frontier z and candidate hash h, the fitted score has form

    score = b(c, known) + w_z^T z + z^T W h
          = b(c, known) + (w_z + W h)^T z.

Fold candidate-specific coefficients into a bounded LRU cache keyed by
the immutable candidate set. The known-token hash and first-token equality
term remain dynamic. Use a fresh cache per timed request. No future target
labels, hidden-state caching, network requests, new fitting or target changes.
Floating-point regrouping can change near ties; score agreement and all
greedy outputs must be checked. The reference scorer is unchanged.

Local CPU microbenchmark (isolated arithmetic reconstruction of the
reference feature layout; 2048-wide delta, 4/8/16/32 candidates,
512 synthetic queries per rank, four repetitions, single-thread OpenBLAS):

| rank | original us | warm folded us | uncached folded us | warm ratio |
|---:|---:|---:|---:|---:|
| 0 | 109.15 | 8.72 | 59.56 | 12.51 |
| 4 | 153.67 | 16.38 | 93.16 | 9.38 |
| 12 | 159.89 | 23.47 | 94.68 | 6.81 |

Max score error 2.23e-15 and zero argmax disagreements over 1536 synthetic
queries. These are isolated scoring timings, not native inference speed.
Repeated candidate sets intentionally favor the warm cache; uncached
results measure compilation cost. The real request cache-hit rate,
frontier extraction overhead and verifier costs remain unknown.

The matched native fixture includes packed context and packed supervised
arms alongside the existing unpacked versions. It freezes their calibrated
thresholds for the first comparison, reports cache hits and misses, and
retains end-to-end ordinary decoding and greedy parity gates. The next
experiment may recalibrate thresholds only after the matched comparison.
No claim of native checkpoint or production speedup.

    python -m pytest Agonist/cpu_runner/test_fg_x5_packed.py
    python -m Agonist.cpu_runner.fg_x5_context --frontier-rerank --packed-rerank --fixture-kind carry --dtype q4 --steps 24 --repeats 2 --out runs/fg-x5/packed.json
