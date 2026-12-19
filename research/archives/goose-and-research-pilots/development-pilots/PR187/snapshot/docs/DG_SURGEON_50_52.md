# DG-SURGEON-50/52: delayed scheduling rewards and potential shaping

Public CPU-only weighted-recovery scheduling experiment. The exact support,
certificate-admission engine and verification-inclusive operation ledger remain
unchanged from SURGEON-47/48. No external model calls or kernel actions.

## Objective

A root certificate has width W=U-L, and each query alternative has a local
interval width W_i (unseen alternatives receive the original base width U0
at the nonterminal training states). All are in integer utility-mass units.

For training only, define the potential

    F_beta = W + beta * mean_i(W_i).

Each successfully admitted depth increment monotonically tightens its
local interval. The root width cannot increase. Therefore the potential
is nonincreasing for beta>=0. Along a sequence of refinements, the sum of
un-normalized potential decreases telescopes to its endpoint difference.
This gives dense credit for local progress even while the maximum upper
bound at the root is unchanged.

Train three ridge regressors (15 coefficients, penalty 0.01), on identical
features and trajectories:
- Immediate: decrease in W per cold transaction cost.
- Delayed: best W decrease per total cold cost over a fixed first
  refinement and at most one further legal refinement.
- Shaped: same two-step return with F_0.5 replacing W.

All labels divide by the original root utility-mass scale. The offline
cost denominator includes search, independent admission, positive-witness
replay and one aggregation charge; it does not include scoring, candidate
inspection or online cache effects. The online shared ledger does charge
these phases, under the same coarse work units as SURGEON-47/48.
Maximizing a rate of potential decrease at a truncated work budget is
not a policy-invariance theorem. The shaped target can change rankings
and may favor local progress that never closes the root certificate.

Train on the same eight width-five pair-predicate problems, horizons
two and three, and four random refinement trajectories per problem/horizon
as SURGEON-48. The immediate regressor reproduces the prior coefficients
within floating-point tolerance. Offline labels precompute exact candidate
receipts and cold costs for training problems only.

| Target | Training examples | Positive examples |
|---|---:|---:|
| Immediate | 2903 | 1008 |
| Two-step | 2903 | 2594 |
| Shaped two-step | 2903 | 2903 |

Two-step credits 1586 formerly zero-immediate-reward candidates. Shaping
credits all 1895. Dense labels alone do not establish better decisions.

## Evaluation design

Initial cohort: 24 models, three public families, widths six/seven, seeds
20/21, strengths 2/8, horizon three. Triple family revisits the earlier
changed-predicate benchmark. Overlap introduces disjunctive predicates
with shared relevant fields. Hard proxy uses the same disjunctive
predicates with a deterministic final-coordinate proxy for the first
predicate; inconsistent worlds have zero mass in the exact original
prior. The latter two families are structurally distinct from training.

Compare optimistic priority, previous eight-feature learned priority,
the three new/replicated fifteen-feature rankers and a fixed witness-first
breadth heuristic. Witness-first is a linear score on the previous eight
features: base-child certified recovery lower sum minus ten times
normalized backup depth, with the previous tie-breaks. It uses no trained
weights or test oracle. Added as an exploratory baseline after the first
720-run campaign. Follow-up uses eight new public models (seed 30,
overlap/hard proxy families, same widths and strengths); no further model
fit or heuristic tuning after adding this arm. This is a new-seed public
follow-up, not a blinded stewarded holdout.

Initial: 24 models * 2 per-engine cache capacities (8/32) * 3 work
budgets (256/1024/4096) * 6 schedulers = 864 audits. Follow-up:
8 models * capacity 8 * 3 budgets * 6 schedulers = 144 audits.
Every run uses the retained independent verifier from SURGEON-47,
reconstructs its final receipts with cache capacity zero, replays its
lower witness on original support, and compares the interval with exact
full-depth DP. Every run consumes its entire charged work budget.
Final external auditing and offline training are outside the online
ledger. The capacity is per engine, not a total memory limit.

## Results

Initial cohort means across all 24 models, capacity 8. Online time summed
across models, measured in a single local run.

| Budget | Scheduler | Mean gap | Mean regret | Online ms |
|---:|---|---:|---:|---:|
| 256 | Optimistic | .286577 | .222661 | 16.43 |
| 256 | Prior learned | .301577 | .231609 | 15.61 |
| 256 | Immediate | .343020 | .276131 | 14.93 |
| 256 | Delayed | .343020 | .276131 | 14.29 |
| 256 | Shaped | .343020 | .276131 | 14.75 |
| 256 | Witness-first | .311278 | .247363 | 15.13 |
| 1024 | Optimistic | .088406 | .045171 | 59.16 |
| 1024 | Prior learned | .098176 | .045171 | 56.82 |
| 1024 | Immediate | .190478 | .126563 | 52.79 |
| 1024 | Delayed | .123093 | .066446 | 56.99 |
| 1024 | Shaped | .119920 | .064380 | 56.50 |
| 1024 | Witness-first | .095202 | .045171 | 57.99 |
| 4096 | Optimistic | .045569 | .017008 | 246.32 |
| 4096 | Prior learned | .068395 | .025796 | 206.09 |
| 4096 | Immediate | .052195 | .012058 | 201.09 |
| 4096 | Delayed | .051279 | .018133 | 205.40 |
| 4096 | Shaped | .048767 | .020030 | 202.57 |
| 4096 | Witness-first | .045690 | .017008 | 201.30 |

At 1024, delayed and shaped targets improve mean gap relative to immediate
by 35.4% and 37.0%, respectively, but remain worse than optimistic.
At 256 the prior learned scheduler retains its advantage on the earlier
triple family (.207635 vs .259953), but loses on overlap (.456581 vs
.377420) and hard proxy (.240515 vs .222356). This broader evaluation
shows the earlier low-budget learned advantage is family-dependent.
At 4096 immediate learning has the smallest initial mean actual regret,
while optimistic has the tightest mean certificate. Gap and regret
measure different properties and need not rank policies identically.

Follow-up cohort means at capacity 8:

| Budget | Optimistic | Prior learned | Immediate | Delayed | Shaped | Witness-first |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | .288016 | .319407 | .392706 | .392706 | .392706 | .338178 |
| 1024 | .071938 | .085073 | .259904 | .083506 | .162197 | .080073 |
| 4096 | .042095 | .058536 | .071417 | .058225 | .057724 | .050262 |

At follow-up budget 1024 the delayed arm reduces mean gap 67.9% relative
to immediate. Its mean actual regret is .017694 vs optimistic .022048.
The optimistic mean gap remains lower. Shaping is much less consistent
than unshaped lookahead on new seeds: the hard-proxy subset at 1024 has
mean gap .207635 for shaped vs .044449 for delayed. The fixed witness-first
arm offers no overall improvement on optimistic priority. Single-run
wall times are noisy; no learned throughput advantage is established.

Recommendation: retain optimistic priority as the default on heterogeneous
families. Keep delayed-reward training as a research arm. Next test a
cost-aware slate/sequence policy with training on diverse predicate
structures and support topologies, a frozen evaluation steward, and
calibration against the optimistic fallback. No real recurrent controller
was trained or run.

## Verification receipt

Local Python 3.13.5, NumPy 2.3.5, one BLAS thread. Final campaign exit zero,
5.74 s process elapsed, peak RSS 99896 KiB. Fit time (three 15-coefficient
models plus previous 8-coefficient model) 0.303 s. All 1008 interval,
budget, certificate and original-support replay audits passed.
Four focused pytest tests passed in 5.89 s, covering an explicit delayed
credit example and potential telescoping, coefficient reproduction,
hard-proxy support and 24 tiny/large budget and cache configurations,
and full campaign replay. No GPU used.

Source Git blob cb0ae969ff226d8ab6bdaeeb1381b1adf2db3984 and test blob
87477fc81c71833437ec7694ea1ea3b5af1bc70e match locally executed files.
Local dependency blobs matched repository recipes
6f30d31acd087140bb229651f8810f2e41e2bdbd, total
128f0088a00c7b5fd1dbfdb35df0fdfa955c4560, reuse
1d1789e89ded4a7562089407160ffd78e34a14ac. Full repository checkout was
unavailable locally due to GitHub DNS. Local Ruff and Lean unavailable.
Prior CI for bea490bbfe5d67ae512f41718e7e7c3001d07c0e succeeded
(run 46362697219). Latest full repository CI is a separate check.
PR was reported non-mergeable at the start of this campaign; base
branch and existing conflict state were left untouched.

Run:

```sh
OPENBLAS_NUM_THREADS=1 python -m datagoblin.environments.surgeon_multistep
python -m pytest tests/unit/test_surgeon_multistep.py
```
