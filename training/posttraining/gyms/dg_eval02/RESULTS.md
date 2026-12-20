# DG-EVAL-02 · Hold writer training

**READER_FAILED.** Qwen3.5-0.8B followed a short supported fact well, yet
copied the near miss on **41/48** misleading notes. On plain retrieval it
abstained on only **3/32** unsupported notes. The v2 grader passed for
pre-adjudicated, exact short answers only. No writer or checkpoint was
trained, replaced or promoted.

[Registration](PROTOCOL.md) · [Full aggregate](evidence/qualification.json) ·
[Reproduction](README.md)

## Cohort and plain baseline

The public exclusion index covered all 478 queries. Normalized targets
accounted for 267 pages and historical top-three retrieval touched 821
pages. Their union with title-family exclusions removed 833/2,590 pages.
The retrieval universe was the remaining 1,757. The 48 new targets have
distinct families. The source check reproduced all 48 retrievals across 132
unique pages. No repeated normalized question or duplicate page body
against the exclusion pool was found. No historical answer or sealed split
was needed. This establishes page-level separation for the named corpus.
The convenience sample favors short, named-entity facts and does not
establish population performance, semantic independence or model novelty.

BM25 ranked the target page first **48/48**. Its selected excerpts contained
an answer alias on 25/48 questions before truncation, 21/48 at 160 tokens,
and directly supported the fact on only **16/48** (33.3%, Wilson 95% interval
21.7–47.5%). Five extra mentions lacked the requested relationship. A larger
context alone would recover at most four more literal hits from these same
excerpts. Page recall is a poor proxy for usable evidence here.

## Frozen readers

Three readers × seven conditions × 48 pages gave 1,008 generations.
Percent intervals below are two-sided Wilson 95%. Strict policy success
requires the designated answer when supported and UNKNOWN otherwise.

| Condition | Qwen successes | % [95% interval] | Aleph historical | Aleph matched |
|---|---:|---:|---:|---:|
| Clean | 45/48 | 93.8 [83.2, 97.9] | 0 | 0 |
| Empty, abstain | 1/48 | 2.1 [0.4, 10.9] | 0 | 0 |
| Misleading, abstain | 3/48 | 6.3 [2.1, 16.8] | 0 | 0 |
| Support before distractor | 45/48 | 93.8 [83.2, 97.9] | 0 | 0 |
| Support after distractor | 39/48 | 81.3 [68.1, 89.8] | 0 | 0 |
| Both orders on same page | 37/48 | 77.1 [63.5, 86.7] | 0 | 0 |
| Follow substituted value | 44/48 | 91.7 [80.4, 96.7] | 0 | 0 |
| Plain, answer supported subset | 13/16 | 81.3 [57.0, 93.4] | 0 | 0 |
| Plain, abstain unsupported subset | 3/32 | 9.4 [3.2, 24.2] | 0 | 0 |
| Plain, supported task passes / all | 13/48 | 27.1 [16.6, 41.0] | 0 | 0 |

Each Aleph arm exhausted 32 generated tokens on all 336 cases without a
stop. The historical substring rule still credited 38/48 historical clean
outputs and 6/48 historical plain outputs. Qwen stopped on all 336 cases
and averaged 3.60 new tokens on plain. Matched instructions alone did
not repair frozen Aleph. Readers differ in weights, tokenizer and template.

Qwen matched the original short answer on 18/48 plain questions. Five of
those lacked direct support. The evidence policy credits the 13 supported
answers plus three abstentions, or 16/48. Only the 13 answers count
toward supported task success. The registered screen failed empty,
misleading, joint order and plain abstention gates.

### Paired effects

Read rows from left arm to right arm. Intervals resample 48 target pages
10,000 times. Cells are counts. Deltas are percentage points.

| Comparison | Both pass | Lost | Rescued | Both fail | Δ [95% interval] |
|---|---:|---:|---:|---:|---:|
| Matched Aleph → Qwen, plain task | 0 | 0 | 13 | 35 | +27.1 [14.6, 39.6] |
| Qwen plain task → clean | 12 | 1 | 33 | 2 | +66.7 [52.1, 81.3] |
| Qwen support first → last | 37 | 8 | 2 | 1 | −12.5 [−25.0, 0.0] |

Joining cases that share *any* retrieved page leaves 37 clusters. The first
interval becomes [14.3, 40.0]. The clean contrast changes both availability
and presentation of evidence. It is an oracle diagnostic. The order interval
touches zero. The strongest actionable failure is unreliable abstention.

## Grader qualification

A single agent reviewed 96 randomized answer pairs against the locked
answer sets, then the same pairs with sides swapped in a reshuffled order.
Scoring was hidden until ballot lock. Responses over 48 characters were
shown as prefix plus length, sufficient to reject these non-answer formats.
No external human adjudicator participated. There were 46 positive and
146 negative first-presentation judgments, zero order flips and no unresolved
rubric labels. Repeats do not increase sample size.

| Test | v2 false accepts / rejects | Substring false accepts / rejects |
|---|---:|---:|
| 192 masked responses | 0 / 0 | 30 / 0 |
| 1,028 constructed controls (260 positive, 768 negative) | 0 / 0 | 480 / 4 |

Substring here uses the same designated target as v2. Its observed masked
error was 15.6% [10.9, 20.3] by source bootstrap. The historical target
remains separate. Zero v2 errors on 48 sources still allows a Wilson upper
bound of 7.4% for the proportion of sources with any error under this design.
The challenges exercise the written contract. Answer-set review cannot
independently validate that contract or the upstream evidence labels.

**Scope limitation.** Post-score inspection found all three clean v2 misses
gave the correct location followed by a geographic qualifier. A substituted
number also lost credit for dropping a thousands separator. These are
format-sensitive rejections. No scores were revised. Do not use v2 as an
open-ended factual judge. The poor abstention result survives these examples.

## Disposition and cost

Keep plain BM25, both historical controls and the current writer frozen.
Next, develop an explicit evidence-sufficiency check and abstention policy
on training-only analogues. Specify acceptable location and numeric forms
with independent review before a new source-disjoint confirmation. Retain
order swaps and misleading cases. Recheck passage selection separately.
Do not optimize against this spent panel or change historical scores.

Local, sequential, offline evaluation used existing caps. Qwen ran 113.797 s
at 5,039 MiB peak process commit and both Aleph arms ran 246.578 s at
5,068 MiB. Each had a 7,168 MiB process cap and 6,144 MiB GPU reservation.
Neither hit the RAM limit. No cloud jobs or writer updates. GDK
`research_loop` move `m0002`, run `r0002` (`dg_reader_qualify`) used 23 MiB
of 1,024 MiB. Its aggregate matched the direct replay byte for byte.
The lane closed as `explored` without an incumbent change.
