# ISP-07: mathematical instrument transfer

ISP-07 turns polynomial reach into a certificate gym with four finite rational
problem types. The implementation lives in DataGoblin's existing
`datagoblin.training_gym` package. It also registers `isp07_replay` and
`isp07_score` in the GDK `research_loop` lane. That lane has no promotion metric.

| Problem | Instrument | Coefficient meaning |
| --- | --- | --- |
| Polynomial reach | Krylov columns | Degree order, starting at degree zero |
| Constant linear control | Finite-horizon controllability | Controls in chronological order |
| Changing linear control | Ordered transition products | Controls applied along the changing dynamics |
| Captured state readout | Captured state span | Coefficients on the supplied states |

The experiment transfers a finite linear-algebra instrument across these
interfaces. The motivating [ISP-01 source intake](../../papers/2026/isp-hilbert-spaces/README.md)
retains the pinned manuscript and its evidence status. A successful finite
certificate here addresses the supplied matrices and budget.

## Companion implementations

| Track | Repository and review | Executable application |
| --- | --- | --- |
| ISP-02 | [LoopedTransformers #450](https://github.com/MoralityLabAI/LoopedTransformers/pull/450) | Local Krylov atlas and captured JVP diagnostics |
| ISP-03 | [HybridTRMLDT #61](https://github.com/MoralityLabAI/HybridTRMLDT/pull/61) | Signed learned loop-state readout with native FP32/BF16 interface checks |
| ISP-04 | [BPD #224](https://github.com/MoralityLabAI/BPD/pull/224) | Protected recovery with physical update-norm verification |
| ISP-05 | [SelfModels #22](https://github.com/MoralityLabAI/SelfModels/pull/22) | Finite-horizon energy-bounded steering and ledger receipts |
| ISP-06 | [Compactification-Theory #328](https://github.com/MoralityLabAI/Compactification-Theory/pull/328) | Exact support observations and audited finite quotient dynamics |
| ISP-08 | [MathCan #316](https://github.com/patrickdugan/MathCan/pull/316) | Quantitative finite Reach, Split arithmetic, and eleven Lean declarations |

ISP-07 supplies the cross-domain certificate and curation interfaces. Its branch
builds on [DataGoblin ISP-01 #280](https://github.com/MoralityLabAI/DataGoblin/pull/280).
Each companion preserves its declared budget norm and evidence class. Capture
files and generated run receipts remain external to these source branches.

## Exact contract

Every problem has an operator or captured states, a target, a finite horizon,
and the coefficient budget `max(abs(c)) <= cap`. This is an **infinity norm**
budget. The companion ISP-06 reachable-set experiment uses an **l1** budget;
the two values must remain distinct in downstream reports.

The analytic proposer constructs the relevant column matrix and reduces it
over rational numbers. The verifier performs forward evaluation of the
original recurrence. It checks positive certificates by replay. For a negative
certificate it independently probes each coefficient basis vector, forms the
resulting displacement columns `K`, and computes the target displacement `r`
relative to the zero-control baseline.

An unreachable certificate gives a vector `w` with `w.K = 0` and `w.r != 0`.
A budget obstruction satisfies

\[
|w^T r| > C\,\|K^T w\|_1.
\]

For every coefficient vector with `||c||_infinity <= C`, the triangle
inequality gives `|w^T Kc| <= C ||K^T w||_1`, so that inequality certifies the
obstruction. Rational equality and strict inequalities are checked exactly.

The proposer supports all public fixtures. On arbitrary rank-deficient systems,
its free-variables-zero solution may miss a feasible coefficient box. It then
raises an explicit unresolved-solver error unless its dual bound certifies an
obstruction. The verifier accepts any valid supplied certificate, including
solutions that this proposer cannot discover.

Problem dimensions and horizons are capped at eight. Canonical rational inputs
use bounded ASCII numerator and denominator strings. Proposal fields cannot
supply a verifier identity or authoritative evidence status. Accepted receipts
use the native `EvidenceClaim` schema and identify the finite certificate scope.

## Public experiment

There are 24 roots and 288 cases. Each root supplies four domains and reachable,
budget-obstructed, and broken-bridge variants. All variants of a root stay in
one split. The train roots use dimensions 3 and 4, dev uses 4 and 5, and stress
uses 6 and 7. Denser rational changes of basis and weaker bridges appear in the
later splits. The entire recipe is public development material.
Changing-control fixtures use noncommuting coordinate transitions whose ordered
products telescope. Their input vectors follow the same coordinate changes.

The runner checks all exact candidates, an instrument-label ablation, and forged
evidence fields. That label ablation measures protocol enforcement. It provides
no learned-model baseline. Every candidate and verdict is retained outside git.
`prompts.jsonl` contains the model-facing inputs. The training export holds 96
verified examples from eight train roots and passes the native curator's custody
checks. `messages` contains the model input and supervised response; roots and
receipts are administrative metadata.

## Run on CPU

From the repository root:

```bash
python -m pip install -e ".[dev,isp01]"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  timeout --signal=TERM --kill-after=5s 45s \
  python -m research.isp07.run --output artifacts/isp07
python -m pytest tests/test_isp07.py
ruff check .
```

CI applies a 1 GiB address-space limit and a 45-second wall-time cap. The GDK
recipes declare 1 GiB RAM and a 45-second timeout; its existing resource service
reports whether the platform's RAM wrapper is present. The numerical fixture
does no network I/O and downloads no weights.

To score externally captured local Inky Mini candidates, create a JSONL file
whose rows have exactly `problem_sha256` and `proposal`. The hash comes from
`prompts.jsonl`. The scorer looks up the problem from its own recipe and rejects
unknown hashes, duplicate answers, or caller-supplied receipts.

```bash
python -m research.isp07.run --proposals artifacts/inky-candidates.jsonl \
  --output artifacts/isp07-inky-score
```

This command evaluates supplied answers. Model identity and inference resource
receipts belong to the caller's capture record. The bundled experiment makes
zero model calls and performs zero training updates. Train-only output can enter
the existing curation lane, for example with `max_per_root=12` to retain all
domain and obstruction variants.

## Scope of transfer

The changing-control branch uses products in temporal order. Tests include
noncommuting matrices and nonzero initial drift. A captured nonlinear trajectory
supplies a finite state span; calling that span a polynomial in one fixed
transition would require a separate linearity hypothesis.

This gym contributes an executable verifier and training interface to the ISP
application queue. Neural performance, control of a physical system, and the
paper's infinite-dimensional uniform Reach statement need evidence from their
own experiments or proofs.
