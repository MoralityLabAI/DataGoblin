# ISP-01: polynomial reach and precision

ISP-01 measures the cost of reaching a vector through polynomials in a bounded
finite operator. A source-faithful 30-dimensional construction sits beside a
parameterized family of weighted shifts. Exact arithmetic checks every submitted
polynomial, including its degree and coefficient budget.

The study draws on Anthropic's [pinned invariant-subspace paper][paper].
[MATH_AUDIT.md](MATH_AUDIT.md) gives the mathematical scope and an explicit
counterexample to inferring quasinilpotence from nilpotent norm approximants.

## Run

From the DataGoblin root, using Python 3.10 or later:

```bash
python -m pip install -e ".[dev,isp01]"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m research.isp01.run --with-paper-step --plot --output artifacts/isp01-local
python -m research.isp01.intake --output artifacts/isp01-local/research_taste.train.jsonl
python -m pytest tests/test_isp01.py tests/test_isp01_sources.py
ruff check .
```

The output directory must be new or empty. Each run writes `summary.json`,
`cases.jsonl`, `train_tasks.jsonl`, and a manifest of their hashes. `--plot` adds
`precision_and_reach.png`. The optional intake export is a separate file with its
own hash receipt. Generated runs stay outside version control. CI retains the
outputs as downloadable artifacts and applies a 25-second wall-time cap to the
numerical replay.

On Windows, set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` in the environment
before invoking Python. The runner reports peak RSS on Linux and macOS; the
Windows field is null. All experiment paths use CPU arithmetic. They download
no model and make no network requests.

## What a task asks

For the public shift family,

\[
T e_i=2^{-a_i}e_{i+1}.
\]

A missing edge has weight zero. Given a source basis vector and a target, a
proposer supplies a polynomial with

\[
\deg q\le d_{\max},\qquad \max_k|c_k|\le2^B.
\]

An accepted positive answer must satisfy `q(T) source = target` exactly under
`Fraction` arithmetic. Coefficients use bounded ASCII integer or fraction
strings. The verifier rejects scientific notation, nonfinite values, malformed
submissions, and coefficients outside the stated cap.

For an unreachable target, the verifier checks the full exact Krylov system.
Otherwise it checks the degree cap before the coefficient cap. Thus the status
priority is `unreachable`, `degree_limited`, `coefficient_limited`, `reachable`.
The analytic proposer computes a path product; the verifier independently builds
the Krylov columns by exact matrix-vector multiplication. Tests compare its
answers with independently constructed symbolic linear systems.

Numerical rank uses the explicit tolerance
`max(K.shape) * eps(dtype) * sigma_max(K)`. A numerical method's claimed solution
passes through the same exact polynomial verifier. Rescaled methods normalize
each Krylov column as it is formed and keep the removed dyadic exponents. Their
coefficient representation uses arbitrary-size integers, which remains subject
to the coefficient cap. This is a specialized algorithm for this shift family.

## Public development recipe

The recipe contains 60 roots and 300 tasks. Every root has an open chain, a
coefficient cap, a degree cap, a terminal source, and a broken bridge. Replicas
of a root remain together.

| Public split | Dimensions | Tasks |
| --- | --- | ---: |
| train | 8, 12 | 100 |
| dev | 16, 24 | 100 |
| stress | 32, 48 | 100 |

Each dimension uses block sizes 2 and 4 and weak-edge exponents
2, 8, 24, 80, 160. The entire recipe is public. Its dev and stress rows test
implementation behavior across dimensions; a claim about learned generalization
would require a separate evaluation protocol and fresh instance families.

The training exporter accepts only train roots. Administrative IDs are hashed,
and `prompt` is the sole model input. Answers and verifier output are supervision.
They must remain outside inference inputs. An eigenvalue-only observer receives
the exact spectrum and dimension alone. Each open-chain/broken-bridge pair has
the same characteristic polynomial, so such an observer has a 50% ceiling on
balanced pairwise reachability classification.

## Observed baseline run

The reference CPU run on December 3, 2026 used Python 3.12 and NumPy 2.3.5.
Its 300 tasks completed with the following exact acceptance counts:

| Method | Accepted | Rate |
| --- | ---: | ---: |
| Constant unreachable, using only spectrum | 120/300 | 40% |
| Raw FP32 SVD | 138/300 | 46% |
| Raw FP64 SVD | 168/300 | 56% |
| Rescaled FP32 with integer exponents | 264/300 | 88% |
| Rescaled FP64 with integer exponents | 300/300 | 100% |
| Exact rational analytic baseline | 300/300 | 100% |

Each count includes correct obstruction answers as well as verified positive
polynomials. These are deterministic numerical and analytic baselines. Learned
models evaluated: zero. Training updates: zero.

For dimension 16, block size 4, and weak exponent 24, exact Krylov rank is 16.
Raw numerical rank is 4 in FP32 and 8 in FP64. Rescaling recovers rank 16 in both,
while reaching the last vector still requires degree 15 and coefficient
`2^84 = 19342813113834066795298816`. At weak exponent 160, an individual edge
rounds to zero in FP32 before any rescaling can operate on it.

## Reproduction of the paper's finite step

`paper_step.py` uses Gaussian rational arithmetic for one instance of Lemma 3.2:
`d=3`, `D=10`, `tau=1/2`, `epsilon=1/21`. The exact checks include the multiplier
identity, a basis determinant, nilpotency, the carry relation, and polynomial
membership for the Split operators. It certifies `norm(S) <= 20/21`.

All 24 exact checks pass. The distinguished seed has rank 30; the FP64 diagnostic
reports rank 27 at the stated threshold. An exact degree-29 polynomial reaches
the final basis vector with coefficient `1626685535397888`, and the resulting
operator is a unit-norm rank-one transfer.

The five Split examples have observed error near 0.96 on unit targets. The
paper's bound at these small parameters is 48. This instance checks the algebra
and supplies a weak quantitative bound. It leaves useful small-error Split
control and a computable uniform Reach margin as further research tasks.

## Lean and source evidence

[lean/FiniteReach.lean](lean/FiniteReach.lean) proves twelve facts about rational
weighted shifts in Lean 4.34.1. Its statements cover nilpotency, exact polynomial
reach, the invariant terminal line, and a zero-bridge obstruction. The local
kernel check passed, with only `propext`, `Classical.choice`, and `Quot.sound` in
the dependency reports. Replay with the pinned binary on `PATH`:

```bash
python research/isp01/lean/check.py
```

Anthropic's full infinite-dimensional proof has a separate evidence record:
the [upstream hosted verification job][upstream-ci] passed. This project inspects
its statement and source files; a local rebuild of that full development remains
unperformed. The 30-dimensional symbolic check and the finite Lean statements
have their own scopes.

The [paper intake](../../papers/2026/isp-hilbert-spaces/README.md) contains eight
original editorial records and sixteen source entries. Source files are pinned
and hashed. Claims about Claude's reading chronology retain attribution to the
paper. The intake distinguishes source text, derived mathematics, and proposals.
All eight records remain in one training family.

## Research questions supported by this gym

The current fixtures support experiments on choosing an informative diagnostic,
recognizing input rounding, and accounting for coefficient growth after
rescaling. A looped model can submit a polynomial or an obstruction and receive
an exact verdict. The exported corpus can teach the source-to-theorem boundary
and the cost of transferring a mathematical construction to finite computation.

The task family exposes its solution through a short path-product formula. A
student result must therefore be compared with that analytic baseline. Extension
to dense changes of basis, noisy operator access, or genuinely independent
boundary actions would create a harder scientific benchmark.

[paper]: https://github.com/anthropics/formal-math/blob/6bb031d7ecd6f25331359cd20e5d4333f389da9b/isp-hilbert-spaces/paper.tex
[upstream-ci]: https://github.com/anthropics/formal-math/actions/runs/46938503872/job/143666838606
