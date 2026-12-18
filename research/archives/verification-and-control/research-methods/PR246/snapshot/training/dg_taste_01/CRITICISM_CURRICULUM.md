# DG-TASTE-08: prospective theory replacement and criticism

Levels 16–18 extend the shared Boolean world. Each context has its own
feature vocabulary but not its own causal simulator. 216 distinct
context/difficulty cells span levels 1–18. Stages 06 and 07 revisit
levels 13–15 under separate generators.

| Level | Features | Base arity | Initial observations | Query pool | Targets | Budget |
|---|---:|---:|---:|---:|---:|---:|
| 16 | 5 | 2 | 4 | 12 | 10 | 4 |
| 17 | 6 | 3 | 6 | 18 | 14 | 5 |
| 18 | 7 | 3 | 8 | 24 | 20 | 6 |

Core and compound base functions follow the prior stage's grammar.
The policy can register up to two genuinely new semantic functions from
a recursive DSL: signed literal, AND/OR/XOR, conditional multiplexer,
threshold, parity, exact count. The compiler bounds depth at four and
node count at fifteen. It computes a truth mask and a fixed-width
description length. Duplicate semantic theories and base functions are
rejected. The reference search is restricted to shallow multiplexers,
parities and thresholds (313, 612, 1258 semantic candidates respectively).
The fourth hidden mechanism class is an exact-count family absent from
the reference search and base, but expressible in the submitted DSL.
This is restricted-reference generalization, not OOD with respect to
the full DSL. Classes are root-keyed and stratified. Roots and class
labels remain evaluator-private during prospective evaluation.

## Evidence and cost

A new theory's odds against the base start at 2^(-ceil(bits/8)).
This is a tempered code-length penalty, not an untempered MDL optimum.
Retrospective mismatches are reported separately. Likelihood credit begins
after registration. Each subsequent query multiplies its prospective
likelihood ratio by p_theory(y)/p_base(y) under the fixed noise rate.
Registered theories cannot be changed; a new theory must be separately
registered. A mixture uses relative weights 1 for base and prior odds
times prospective likelihood ratio for each registered theory. This
online weighting rule permits late additions and is not a claim of a
single fixed global Bayesian prior across all possible registration paths.

Four predictive likelihood ratios criticize the base: fair coin,
halfway-to-fair, reversed base forecast, and a broader reference-library
posterior weighted by the tempered description penalty. They start at
one after the free observations. The average is a conditional e-process
under the declared base Bayesian predictive null for predictable queries
and alternative forecasts. Its maximum is tracked; crossing 4 triggers
the descriptive alarm. This is not a guarantee under each fixed hidden
function, and the benchmark's balanced generator differs from the base
prior. The threshold is heuristic, with a weak conditional Ville bound.
A separate diagnostic records per-theory prospective support.

## Required show-your-work receipts

register: program, semantic truth mask, description length, fit mismatch
rows, starting odds, history length, prospective LR exactly 1.

query: row and preregistered rational forecast; complete receipt includes
base class evidence, every frozen theory, current odds-derived weights,
four critic e-values and peak, best individual model, and the experimental
frontier. For each available experiment supply base and mixture forecast,
component predictions, between-model predictive variance, broader-search
forecast and squared disagreement with base, exact one-step Brier-risk
gain under base and under the online mixture, and positive/negative
likelihood-ratio factors for registered theories. For each target report
all component predictions and mixture prediction. Outcomes are disclosed
only after receipt validation. The query forecast is validated and recorded
but not yet separately scored. The acquisition gain uses the current
mixture, assuming fixed registration status for the one-step calculation.

finish: adopt=-1 base, -2 mixture, or registered theory index, and one
matching rational forecast per held-out target. Submit an abstention bit
per target, the remaining frontier/evidence receipt and research notes
(assumption, limitation, next_test). Notes receive structural checks only.
Scores are full Brier, selective loss with abstention cost 0.2, coverage,
accepted-target Brier and selective loss plus 0.0005 per registered
description bit. This complexity cost and abstention price are chosen
research hyperparameters, not calibrated real-world utility. No hidden
outcome labels or final scores occur in train exports.

## Eight-arm paired benchmark

base: target-aware acquisition and base prediction.
base_selective: base with abstention at modeled Brier risk > 0.2.
random: random queries, two constructed theories, mixture prediction.
replacement: target-aware mixture acquisition and mixture prediction.
criticism: mixture gain + between-model variance/4 + search disagreement/8.
hard_replace: same acquisition as replacement, then adopt largest-weight
individual component (base wins ties). Gated uses criticism acquisition
but registers only when retrospective mismatch count beats the best base
function or peak e >= 2. Selective uses criticism and the abstention rule.
All reference arms spend the full unit-cost experiment budget. The
registration schedules are fixed heuristics; no global optimality claim.

## Final local diagnostic

Public root public-taste08-diagnostic-20261201, split dev, count 1, all
three levels, 36 worlds (9 per hidden mechanism class). All 288 transcripts
verified. All arms spend mean 5, exactly matched within each world.
Fifteen focused tests passed, including malformed theory, transactional
rejection, prospective LR calculation, critic update, adoption validation,
train-only labels and stdio receipt withholding. Earlier prototype metrics
were superseded by the final eight-arm run.

| Arm | Full Brier | Selective loss | Penalized loss | Coverage | Mean theories |
|---|---:|---:|---:|---:|---:|
| base | .243950 | .243950 | .243950 | 1 | 0 |
| base_selective | .243950 | .216802 | .216802 | .581944 | 0 |
| random | .232599 | .232599 | .256099 | 1 | 2 |
| replacement | .232695 | .232695 | .256264 | 1 | 2 |
| criticism | .242449 | .242449 | .265991 | 1 | 2 |
| hard_replace | .237134 | .237134 | .260704 | 1 | 2 |
| gated | .238127 | .238127 | .244391 | 1 | .527778 |
| selective | .242449 | .217154 | .240696 | .592063 | 2 |

The full-Brier improvements against base have exploratory paired 95%
bootstrap intervals containing zero. Gated minus base: -.005823
[-.028378,.017082]. Random minus base: -.011351 [-.041016,.017565].
Selective minus base_selective: +.000353 [-.029252,.030162].
Hard replacement adopts a new theory in 6/36. Criticism alarms in 6/36:
0/9 core, 1/9 compound, 2/9 constructed, 3/9 heldout_search. The base
arm never alarms; detector power depends on acquisition. This is weak
misspecification sensitivity. Gated mean serialized transcript 60,568
bytes; criticism 71,594 bytes (not tokenizer counts).

## Execution

Use a fresh private evaluator-only DG_TASTE_ROOT. The public diagnostic
root above is only for reproduction.

    python -m pytest tests/unit/test_taste_criticism.py
    python -m datagoblin.training_gym.taste_criticism_cli bench --workers 4 --output runs/taste08-bench.json
    python -m datagoblin.training_gym.taste_criticism_cli labels --split train --difficulty 16 --count 32 --arm gated --output runs/taste08-train16.jsonl
    python -m datagoblin.training_gym.taste_criticism_cli serve --split dev --difficulty 16 --task 1 --index 0 --output runs/private-grade.jsonl

Serve reads newline-delimited requests on stdin and emits public observation
and accepted query/registration result on stdout. After accepted finish it
writes the final grade/transcript only to the evaluator-owned output file
and emits a completion acknowledgement. The caller must isolate the
evaluator filesystem, environment, root, and scoring output from the policy.
The adapter has no resource sandbox or model runner of its own. Enforce
message size, time, memory and retry budgets externally for untrusted agents.
The stdio test uses a recorded public-reference transcript, not actual model
inference. Do not treat it as neural or BPD qualification.

Next: learn a theory-registration gate from prospective net utility,
compare richer search against a fixed reference library with equal compute,
use sealed generator-family holdouts, calibrate misspecification detection,
and test real model activation-based selection. The programmatic reference
and receipt checker share implementation; further independent scoring
checks and actual scientific transfer remain unverified.
