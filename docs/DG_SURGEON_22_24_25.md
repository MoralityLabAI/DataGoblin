# DG-SURGEON-22/24/25: connected factor graphs, cached elimination schedules and learned eviction

CPU-only public development campaign. No actual kernel operations, external model calls, or privileged actions.

## 1. Reusing an exact elimination schedule

Variable elimination depends on the nonempty factor scopes, not on their numeric entries. At each step,
the incident factors are multiplied, one variable is summed out, and the incident union minus that
variable becomes the scope of the new factor. The scope evolution is determined solely by the initial
scope set and variable order. Duplicate scopes can be omitted from scheduling because they do not
change incident unions; numerical evaluation still multiplies every actual factor.

The implementation caches this structural schedule by the sorted set of conditioned scopes. Each
subsequent weighted count conditions the original factors and executes the cached schedule on the
actual integer entries. It checks the incident scope at each step. A zero constant may terminate
counting early. No count or recovery certificate is inferred from a scope match. The maximum induced
scope is checked before table construction; an order exceeding the cap is rejected. The schedule cache
is LRU bounded by retained entries (default 256), not total allocated bytes.

Ordering arms: natural variable order, minimum incident scope (minscope), and minimum fill edges
(minfill). The underlying multiplication/summation routine is shared with SURGEON-21. The reference
is its uncached-schedule minimum-scope counter. On trees, independent exact sum-product messages
also audit the reference. Small zero-weight DNF fixtures have a direct enumeration test.

## 2. Connected graph campaign

Chain, star and two-row ladder graphs at widths 8, 16, 32 and 64. Every variable belongs to a prior
factor component touching a recovery predicate; all coordinates are retained by the component
pruning rule. The two recovery actions require the first or last coordinate, respectively. Pair
factors have seeded positive integer entries from 1..4. These are connected structurally, but
the action predicates themselves are deliberately simple.

Each graph has 19 weighted-count jobs (including prior and action-violation counts under evidence),
repeated twice. Compare all three orders. 31 of 36 configurations completed, giving 1,178 exact
count comparisons. Five natural-order configurations exceeded the induced-scope cap: stars at
16/32/64 and ladders at 32/64. All completed comparisons matched. Tree sum-product independently
audited 304 reference counts. All minscope/minfill configurations have peak incident scope at
most three. At width 64:

| Family | Minscope table rows | Minfill table rows | Minscope ms | Minfill ms |
|---|---:|---:|---:|---:|
| Chain | 9484 | 9484 | 55.02 | 62.90 |
| Star | 8020 | 8020 | 45.07 | 56.84 |
| Ladder | 18644 | 18644 | 83.88 | 89.72 |

At width 16 the natural ladder order processes 46,820 table rows vs 4,052 under minscope.
At width eight the natural star order processes 7,284 rows vs 852 under minscope.
Minfill finds the same table-row counts as minscope on every fixture; its extra graph work
does not justify itself here. The scope cap bounds intermediate table dimensions, not all
memory or arithmetic bit complexity.

## 3. End-to-end planning

All three planners solve the identical exact Bellman objective. Each arm starts with a new
planner and empty count cache; scheduled arms also start with empty schedule caches.
Timings include scope compilation and all counting.

| Graph | Width | Horizon | Backups | Original ms | Cached minscope ms | Cached minfill ms |
|---|---:|---:|---:|---:|---:|---:|
| Chain | 8 | 2 | 106 | 28.82 | 27.08 | 27.04 |
| Star | 16 | 1 | 16 | 27.71 | 20.40 | 22.22 |
| Ladder | 32 | 1 | 32 | 249.54 | 190.91 | 217.38 |
| Chain | 64 | 1 | 64 | 1578.08 | 945.40 | 1123.42 |

All 12 root solves match the original value pair and chosen query (eight scheduled-vs-baseline
comparisons). At 64 fields, minscope schedule reuse saves 40.1% online wall time, with 196
schedule hits in 387 count calls. This is a genuinely connected 64-field fixture, but planning
horizon one and unary recovery predicates limit its difficulty. No high-depth 64-field
tractability claim. The timings are from one local run.

## 4. Learned cache eviction

A seven-coefficient ridge regressor predicts log(1 + cold recursive call count) from
horizon, unresolved-coordinate count, their product, viable action count, terminal flag,
horizon times terminal flag, and intercept. The target is exact no-memo tree work, computed
by an offline memoized label recurrence. Fit on two seven-field public proxy priors with
strengths 1 and 2: 986 labeled state-budget examples, 4.62 ms total fit and label generation.
Evaluation uses strengths 4 and 8, with a changed first recovery predicate requiring a
three-coordinate conjunction. This is a structural variant of the same public generator,
not a sealed independent family holdout.

Predicted work is quantized into 64 priority buckets; eviction removes the lowest-priority
least-recently-used entry. Cache keys retain exact support and horizon, with deterministic
priority. On miss the exact weighted planner recomputes the value. Each capacity/mode has
two models, 15 initial/one-coordinate supports times three horizons, shuffled then repeated,
for 180 root calls per capacity/mode and 1,080 total root calls.

| Capacity | Eviction | Backups | Evictions | Online ms |
|---:|---|---:|---:|---:|
| 64 | LRU | 27780 | 34684 | 187.42 |
| 64 | Horizon bucket | 10120 | 19736 | 77.32 |
| 64 | Learned bucket | 8838 | 17130 | 166.84 |
| 256 | LRU | 17500 | 17434 | 120.40 |
| 256 | Horizon bucket | 4706 | 6932 | 33.77 |
| 256 | Learned bucket | 4186 | 5674 | 72.14 |

All calls return the exact same claim as the unbounded reference. Learned eviction reduces
backups by 12.7% at capacity 64 and 11.0% at 256 relative to horizon buckets. Nevertheless,
feature computation and repeated ranking on cache get/put make it about twice as slow.
The current recommendation is horizon-bucket eviction. A future learned implementation
should use a bounded direct key-to-bucket index, scoring new entries only, and distinguish
cold recomputation cost from expected reuse. No claim of an end-to-end learned speedup.

## 5. Execution and verification

Local Python 3.13.5, NumPy 2.3.5, OPENBLAS_NUM_THREADS=1. Full campaign completed in 7.67 s
process time at 99,352 KiB peak RSS. Four focused pytest tests passed in 1.59 s, including
243 additional direct enumeration comparisons across three orders with zero-mass factors,
schedule cap and eviction limits, connected-width regression, and learned cache exactness.
Local tests used the byte-matched standalone modules because the sandbox cannot resolve
github.com. Source blob b42246cf683266db4a4c64822a576c60670d2cf4 and test blob
d9826a633f06d66db7ba72adff15dfe9185ce516. Dependencies surgeon_factor.py blob
711ea67a86f545ebd4e12df8a77b30127d44eaff and surgeon_approx.py blob
92b9ab85ee4d5684bd991d01211f7cd4ba0bd6bb. Previous CI run 46344509348 completed successfully.
Latest repository CI and Ruff remain separate checks.

Run:
```sh
OPENBLAS_NUM_THREADS=1 python -m datagoblin.environments.surgeon_connected
python -m pytest tests/unit/test_surgeon_connected.py
```

Next: adaptively certified approximation using the support-preserving TV bound, and Lean-checked
weighted-count semantics. Real Baby Goblin and BPD, external prior validation, and high-horizon
connected graph tests remain outstanding.
