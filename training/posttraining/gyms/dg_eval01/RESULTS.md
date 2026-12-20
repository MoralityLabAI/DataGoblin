# DG-EVAL-01 · Why lower loss did not buy WikiSearch passes

**GRADER_REVIEW_REQUIRED. Keep the incumbent.** No adapter cleared a task-success
gate. Preserve all three adapters for study. Use plain top-k as a required
baseline in the next run. The strongest evidence for changing the workflow
is that the original meter rewarded echoed questions, the selection code
excluded both baselines and the short-answer reader exhausted its budget on
every replayed writer trajectory.

## What changed overnight

DISTILLFALL-OVERNIGHT-ALEPH-SFT-01 ran one epoch of 460 rows and 98,132
supervised tokens (28,018 Wiki, 70,114 SmolData). The frozen base was
Aleph-A-1B shard 104 at 11.309B positions, native BF16, 24 visits. It trained
rank-32 visit-specific adapters (alpha 64) plus 16 embedding deltas.
The frozen Aleph **reader** had its adapter disabled for every historical
arm. The adapter changed the **writer**. Retrieval was question-only BM25.
The model had no query action to improve or regress.

| Writer | Step | TPU Wiki dev | Citation check | Mean note tokens | SmolData dev NLL | CUDA Wiki replay | CUDA SmolData NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain excerpts | — | 4/36 | 15 hits | 160.0 | — | 3/36 | — |
| Frozen | 0 | 3/36 | 15 | 160.0 | 1.0705 | 3/36 | 1.07002 |
| Early | 14 | 2/36 | 13 | 70.1 | 0.7205 | 1/36 | 0.72055 |
| Mid | 32 | 1/36 | 15 | 102.9 | 0.6132 | 1/36 | 0.61320 |
| Final | 58 | 1/36 | 15 | 106.8 | 0.5630 | 1/36 | 0.56286 |

The reported decrease of **0.5075 nats/token** was on 16,960 shifted assistant
labels from 40 **SmolData** trajectories spanning 33 datasets. Evaluation
sums natural-log cross-entropy over all scored positions and divides by the
number of those positions. Smaller is better. Training instead averaged
per-row normalized losses during accumulation. Neither number is a Wiki
reader score. In the later SmolData free-generation test every arm failed
all 24 tasks. Frozen had 14 truncations and eight tool failures. Final had
zero truncations and 19 tool failures. The bash-style training traces and
the test's read-table/Python protocol differ. This is a plausible confound.

The overnight selector maximized dev answer successes, then citations, then
negative SmolData NLL **among adapters only**. It selected step 14. In the
existing one-shot holdout receipt, frozen and step 14 both scored 1/36,
plain 5/36. SmolData NLL fell from 1.0473 to 0.6169 on 14,074 tokens.
There is no original step-58 holdout measurement. The holdout and its later
reader replay are spent for confirmation. No new inference used those roots.

## What can be paired

Each row below compares the specified incumbent to a challenger on the
same questions. PP, PF, FP, FF mean both pass, regression, rescue and both
fail. Intervals are paired page-bootstrap percentiles, in percentage points.
They describe variation across pages conditional on these trained models.

| Population and change | PP | PF | FP | FF | Discordant | Δ pp | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---|
| Original TPU dev, frozen → 58, possibility 1 | 0 | 3 | 1 | 32 | 4 | −5.56 | unknown |
| Original TPU dev, frozen → 58, possibility 2 | 1 | 2 | 0 | 33 | 2 | −5.56 | unknown |
| CUDA dev, frozen → 14 | 0 | 3 | 1 | 32 | 4 | −5.56 | [−15.15, +4.88] |
| CUDA dev, frozen → 32 | 1 | 2 | 0 | 33 | 2 | −5.56 | [−12.50, 0] |
| CUDA dev, frozen → 58 | 0 | 3 | 1 | 32 | 4 | −5.56 | [−14.29, +6.25] |
| Archived Dory, frozen → 14 | 2 | 10 | 0 | 24 | 10 | −27.78 | [−40.54, −13.89] |
| Archived Dory, frozen → 58 | 9 | 3 | 2 | 22 | 5 | −2.78 | [−14.29, +9.68] |
| Archived Dory, plain → 58 | 11 | 4 | 0 | 21 | 4 | −11.11 | [−20.00, −2.86] |

The original scorer stored four clipped samples per arm. All four original
dev checkpoint verdict prefixes match the new replay. The historical final
matrix remains unidentified. Enumerating all 1,386 feasible pairs of success
allocations to pages consistent with the prefix and totals gives an envelope
of **[−21.62, +7.69] pp** over the bootstrapped endpoints. This sensitivity
range is not a single estimated interval. Matching totals cannot recover
missing IDs. The new 36-question dev prefix covers **15 pages**, despite
36 pages in the full split. The archived Dory rows cover 18 pages.

Dory was a different reader with a different prompt, writer runtime and
more permissive matcher. Regrading the stored answers reproduced every
saved verdict, subject to 100-character storage truncation. Its gold-excerpt
control scored 30/36. Plain, frozen, early, mid and final scored 15, 12, 2,
6 and 11. Among 14 logged hits those arms scored 13, 10, 2, 5 and 9.
Nine of ten early regressions and two of three final regressions lost the
literal answer in the note. One of two final rescues gained it. Other
discordances lacked that signal. Historical decisions have no saved logits.

## Loss and decisions

New dev replay, nats per scored token. Positive gain means frozen minus final.
The [full decomposition](evidence/decomp.json) includes counts, sums and all arms.

| Segment | SmolData tokens | Frozen → 58 | Wiki tokens | Frozen → 58 |
|---|---:|---:|---:|---:|
| Tool command | 8,849 | .866 → .544 | 0 | — |
| Retrieved evidence or tool output | 0 | — | 0 | — |
| Assistant prose outside commands and answers | 2,985 | 1.598 → 1.124 | 0 | — |
| Format | 4,776 | .763 → .263 | 1,013 | 2.686 → .763 |
| Literal answer | 175 | .470 → .352 | 173 | 1.892 → 1.622 |
| Stop | 175 | 11.347 → .350 | 36 | 20.334 → .002 |
| Other Wiki note content | 0 | — | 2,219 | 1.574 → 1.121 |
| All | 16,960 | 1.070 → .563 | 3,441 | 2.114 → 1.029 |

Mean gains were .507 [ .464, .559 ] on SmolData and 1.085 [ .948, 1.233 ]
on Wiki. Format and stops accounted for 50.14% and 71.80% of net gain.
But the registered intersection with already predictable tokens (frozen
probability ≥ .9) accounted for **0.106% and 0.089%** respectively. The
upper bounds on gain above half were negative in both lanes. The narrow
hypothesis failed. In particular, termination was initially very surprising.
Format and stops can themselves be consequential.

The original page appeared in the top three for 35/36 questions. Only 15/36
had a logged answer-bearing excerpt on that page. Literal note coverage
dropped from 13 to 8. A separate blinded note screen required both the literal
reference and text supporting the requested relationship. It rejected title
or citation matches, wrong numeric context, truncated predicates and captions
that did not establish the relation. This conservative measure dropped from
10 to 5. It cannot count paraphrases without the string.

### Crossed replay

Each cell uses identical cached questions and upstream passages. The row
factor is the downstream evidence actually presented to the reader. Switching
the reader is a diagnostic intervention. Historical comparisons use column one.

| Note source | Frozen reader | Step-58 reader |
|---|---:|---:|
| Frozen writer | A 3/36 | B 3/36 |
| Step-58 writer | C 1/36 | D 0/36 |

C−A was −5.56 pp [−14.29, +6.25], B−A was 0 [−12.12, +14.81] and
D−C−B+A was −2.78 [−22.86, +11.63]. No interaction is resolved. Crossing
the raw BM25 traces with the two writers and fixed reader gives 3, 1, 3, 1.
The zero upstream difference follows from identical traces. A better
retriever could still matter. The plain-versus-final note cross gives 3, 2, 1, 0.

All four primary flips first diverged at writer token 1 and reader token 1.
Mean top-two logit gaps were 1.141 → 8.875 and .453 → .219 respectively.
Those are divergence markers, not proof of token causality. The private
ledger records positions, runner-up comparisons and support changes for each
of the ten checkpoint flips. In the primary contrast one regression lost a
supported fact. Two removed spurious passes from a question echo and an age
embedded in a year. The apparent rescue reproduced a party name in an
unfinished quotation. Neither note length nor repeated text implies success.

### Grader audit

A single blinded agent reviewed randomized frozen/final answer pairs in both
orders under the [rubric](PROTOCOL.md). Among 72 unique answers there were
four original passes, no exact whole-string matches and one rubric pass
(frozen). Three original positives lacked a direct answer. The rubric kept
the complete factual paraphrase. No order reversals changed a grade. The
same reviewer saw both presentations, so this does not establish independent
human agreement. No historical result was replaced. Review is required before
using this grader for promotion.

## Selection frontier

The reader's conditional NLL uses 147 forced gold short-answer tokens after
generated notes. Margin is the mean first gold token probability minus its
best competitor. Confidence is mean emitted-token probability as a proxy for
pass probability. Its high ten-bin ECE shows poor calibration. Selective
accuracy uses confidence ≥ .80. ARC uses one forced label per item on a frozen
40-item ARC-Challenge panel. Cost counts writer and reader input plus generated
tokens. It is neither time nor FLOPs.

| Writer | Reader NLL | Margin | Literal / supported | ECE | Selective passes / accepted | ARC | Generated | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 5.113 | −.222 | 13 / 10 | .707 | 1/20 | 11 | 192.0 | 903.7 |
| 14 | 5.547 | −.166 | 5 / 5 | .686 | 0/4 | 16 | 102.1 | 723.0 |
| 32 | 5.493 | −.152 | 4 / 3 | .685 | 0/6 | 15 | 135.4 | 789.6 |
| 58 | 5.131 | −.143 | 8 / 5 | .664 | 1/3 | 17 | 138.4 | 795.6 |

Frozen, 14 and 58 are nondominated on pass, retention and token cost. Step 14
dominates 32. Final ARC improved 15 pp [5, 27.5] on this small probe.
All 144 frozen-reader trajectories reached 32 tokens without a stop. The
frontier is descriptive given the grader audit.

## Prospective diagnostic and negative result

The [registered intervention](INTERVENTION.md) used 291 training prompts
(142,949 prompt tokens) and 1,844 sentence candidates including 308 positives.
Each arm ran 100 identical-shape full-batch updates on seven features.
Positive weight 4 versus 1 was the sole recipe change. Frozen ARC choices
were unchanged. The zero-training plain comparator is separate.

On 28 unused dev questions from 21 other pages, weighted scored **2/28**
versus **3/28** unweighted (one loss, no rescues, −3.57 pp [−11.54, 0])
and **2/28** plain (identical passes). Note hits were 7, 7 and 9. The
intervention failed the five-point threshold. A zero-width empirical
interval with no flips provides no guarantee on future pages.

Frozen, 14, 32 and 58 scored 1, 2, 1 and 3 respectively on those pages.
Only prefix note survival predicted both adjacent changes. Loss, answer
NLL, margin and ECE predicted gains twice and missed the step-32 decline.
The two task changes were −3.57 pp [−12.5, 0] and +7.14 pp [0, +17.24].
These are two dependent comparisons from one run on held-back **pages**.
They do not validate a predictor on independent training runs or genuinely
unseen checkpoint identities. No metric merits automatic selection.

**Next run.** Keep the current checkpoint and plain control. First qualify
a short-answer reader on independently sourced evidence-present, missing and
misleading notes. Freeze an adjudicated grader that rejects echoes and
numeric substring errors in a new version. Require full paired records,
source-level confirmation, retention and decode cost before promoting.
Do not scale the sentence weighting or choose an adapter solely from NLL.
