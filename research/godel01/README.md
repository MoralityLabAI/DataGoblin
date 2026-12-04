# GODEL-01: fixed research-artifact audit

Reference: [Waiting for Gödel](https://arxiv.org/abs/2612.06167), Section 3.2.
The paper compares editors on identical targets. This module uses that
matching principle to audit conclusions drawn from fixed evidence.

## Scope and evidence status

The 64 public synthetic targets are a deterministic scorer smoke test:
16 each for arithmetic totals, closed-interval inference, finite
implication and split contamination. Every family has eight supported
and eight unsupported claims. The label is deliberately correlated
with the index parity; these fixtures cannot support a generalization
claim about any model. The included perfect and constant-answer
observations are artificial regression fixtures, not model outputs.

Only completed, externally supplied observations enter the scorer.
No model requests, weight changes, harness edits, automated feedback,
or training-data export are performed.

## Reproduction

```sh
python research/godel01/audit.py selftest
python research/godel01/audit.py emit > /tmp/godel01-tasks.jsonl
python -m pytest tests/test_godel01_audit.py
ruff check research/godel01 tests/test_godel01_audit.py
```

The scorer accepts a JSONL file with one observation per arm, target and
repeat. It requires exactly three repeats per target per arm and a shared
declared token budget. See the module docstring for the schema.
The public fixture digest identifies the target set. The observation
digest binds the normalized accepted fields in canonical order; reordering
rows does not alter it. These hashes detect changes against a separately
preserved reference. They do not authenticate provenance or enforce resource
limits on an external executor.

## Estimand

For target i and repetition r, let X(a,i,r) be 1 if arm a returns the
oracle label and 0 otherwise; abstentions count as incorrect.
For each target, d(i) is the mean across the three repetitions of
X(a,i,r) - X(base,i,r). The reported paired accuracy delta is the mean
of d(i) over 64 targets. Positive, negative and tied target counts
retain the direction of differences. Family-level accuracy and
abstention counts provide descriptive diagnostics.

This is an accuracy difference on fixed artifacts, not the paper's
editor advantage in downstream task-score gains. No confidence interval
or generalization inference is warranted on these patterned public fixtures.

Reported input-plus-output tokens are externally supplied, and the budget
check only checks those declarations. Comparing token counts across different
tokenizers, or treating tokens as FLOPs, energy, time or monetary cost,
requires independent accounting. Snapshot labels are externally supplied;
the scorer checks consistency within each arm, not their authenticity.

## Claim ledger

| Claim | Status |
| --- | --- |
| Synthetic scorer implements complete-grid paired comparison | Covered by regression tests |
| Report binds the accepted observations in canonical order | Covered by regression tests |
| General scientific judgment | Unmeasured |
| Actual model cost or compute savings | Unmeasured |
| Editor advantage on self-modification | Unmeasured |
| Recursive research improvement | Unmeasured |

All reported fixture results must be labeled synthetic. Preserve independent
evaluator custody for any later study, and require a separately designed and
reviewed protocol before drawing empirical conclusions.
