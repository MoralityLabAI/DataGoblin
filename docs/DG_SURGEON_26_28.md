# DG-SURGEON-26/28: adaptive regret intervals and indexed learned eviction

CPU-only development campaign extending SURGEON-19/20/23 and SURGEON-22.
No privileged operations, real kernel execution, or external model inference.

## 1. Conditional projection certificate

At a positive-mass observation support S, let P be the exact conditional distribution.
For an unresolved predicate-irrelevant block X and remaining coordinates Y, compute
Q=P_X P_Y using integer marginal masses. Reject if support(P) differs from support(Q).
The implementation obtains total variation exactly, without creating a second Problem:

    TV(P,Q) = sum_w |m(w) M - m_X(x) m_Y(y)| / (2 M^2).

Here M is the support mass. The previous SURGEON-23 argument gives a certified
regret bound for restricting queries to Y of TV(P,Q)*(1+lambda*h), where h is
the remaining horizon and lambda is the nonnegative query penalty.

At each search state, try eligible dropped blocks in decreasing cardinality and
accept the first support-preserving block within the specified tolerance epsilon.
Solve its exact marginal problem; lift the resulting policy back to original
coordinates. This produces a feasible lower value L and upper value

    U = min(M, L + M*TV(P,Q)*(1+lambda*h)).

All scores here are unnormalized utility mass. A failed projection check
falls back to considering every legal query and recursively constructing child
intervals. For a query with children S0 and S1, the interval is

    [L0 + L1 - lambda*M, U0 + U1 - lambda*M].

Include the halt alternative and maximize lower and upper values separately;
retain the feasible policy attaining the lower value. The intervals compose:
if each child has width at most epsilon times its support mass, each query
interval has width at most epsilon*M. Taking maxima preserves this bound.
Terminal states have zero interval width. Induction therefore establishes
L <= optimal utility mass <= U with U-L <= epsilon*M, under the exact prior,
predicate and support assumptions. This is a scalar utility guarantee;
at lambda=0 it does not guarantee the secondary lexicographic query cost.

An independent replay checks every reachable leaf and query on the original
support and recomputes the claimed recovered mass and query cost. Projected
authorization is never sufficient on its own. The upper bound is established
by the implemented recurrence and projection checks, not by policy replay
alone. The benchmark additionally compares every interval against the exact
unrestricted planner. This remains an executable research proof sketch,
not a mechanically checked Lean certificate.

## 2. Adaptive planning results

Ten public weighted models: widths 6/7 and proxy strengths 1/2/4/16/64.
Three observation supports and two horizons per model, four tolerance settings.
Query penalty lambda=1/20; 240 total root audits. Each tolerance cohort has
60 root calls; each model/tolerance starts fresh adaptive and exact planners,
sharing memoization only among its six root calls. Backups include the
marginal subplanner backups. Timings include TV checks and policy lifting,
exclude independent oracle auditing and original-support replay.

| Epsilon | Exact backups | Adaptive total backups | Maximum observed regret | Maximum certified gap | Exact ms | Adaptive ms |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8300 | 5862 | 0 | 0 | 65.29 | 158.04 |
| 0.05 | 8300 | 5862 | 0 | 0 | 60.61 | 197.19 |
| 0.20 | 8300 | 5032 | 0 | 0.194661 | 58.58 | 116.59 |
| 0.80 | 8300 | 2150 | 0.038173 | 0.671181 | 59.29 | 33.97 |

All intervals contain the exact optimal scalar value. Every returned policy
replays exactly on the original support. At epsilon=0.8 the adaptive arm uses
74.1% fewer backups and approximately 1.75x less online time in this run.
The tolerance is deliberately loose, and the observed regret is far smaller
than the certified bound. Tighter settings reduce work counts but are slower
because block enumeration, conditional TV computation and marginalization
dominate on these small models. The adaptive memo and certificate tables
are unbounded; the eviction experiment below is separate.

## 3. Indexed learned eviction

Retain the previous seven-coefficient fitted work predictor (986 training
examples) and its 64 quantized priority buckets. Maintain a direct mapping
from each retained key to its bucket. A cache hit now updates recency
without recomputing features. A newly inserted key is scored once.
Eviction removes both its bucket entry and index entry. This reproduces the
previous deterministic priority policy, with an additional bounded index.

Two held-out proxy-strength variants (4 and 8), changed first predicate,
90 repeated root calls per model/capacity/mode, 1080 total. Same exact
unbounded reference and root order for each arm. Fit time excluded.

| Capacity | Policy | Backups | Evictions | Online ms |
|---:|---|---:|---:|---:|
| 64 | Horizon | 10120 | 19736 | 78.87 |
| 64 | Old learned | 8838 | 17130 | 175.52 |
| 64 | Indexed learned | 8838 | 17130 | 125.54 |
| 256 | Horizon | 4706 | 6932 | 36.34 |
| 256 | Old learned | 4186 | 5674 | 75.35 |
| 256 | Indexed learned | 4186 | 5674 | 52.56 |

Indexed learned priority reduces old learned runtime by approximately 28.5%
at capacity 64 and 30.2% at capacity 256, with identical work counters.
Horizon buckets remain faster in wall time on these fixtures. Equal entry
limits are not equal total byte budgets because the indexed policy adds a
key-to-bucket map. No learned-eviction end-to-end superiority is established.

## 4. Verification

Five focused pytest tests pass (last local rerun: 1.51 s). In addition to the
campaign, tests include 27 exact conditional TV cross-checks, support-changing
product rejection, 240 random interval/oracle/replay comparisons with zero
weights allowed, malformed and unsafe policy rejection, and 6000 randomized
cache trace iterations across capacities 0/1/16/64. The indexed cache matches
the previous learned cache's contents, lookups and evictions throughout.

Locally tested blobs match repository source
5cb62ae8017b8e421301576c3ed169d12b1520cf and tests
724f809d2430c0eed7f018e6cc9fe2a4730af1a3. Timings are single local runs;
the sandbox cannot resolve github.com, so focused tests use byte-matched
standalone modules. Prior repository CI had 749 passes and 14 skips before
one Ruff warning; the warning was corrected separately. Full CI for this
new commit remains a separate check.

Run:

```sh
OPENBLAS_NUM_THREADS=1 python -m datagoblin.environments.surgeon_adaptive
python -m pytest tests/unit/test_surgeon_adaptive.py
```

Next: cheaper sufficient TV bounds and budget scheduling, bounded adaptive
memoization, Lean formalization, higher-horizon factor-graph integration,
and a real Baby Goblin controller that proposes marginalizations without
authority to certify them.
