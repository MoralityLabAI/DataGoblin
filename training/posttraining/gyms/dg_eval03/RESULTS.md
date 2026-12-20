# DG-EVAL-03 · HOLD_WRITER

**Keep writer training on hold.** On 60 new, deliberately structured WikiSearch
questions, revisiting the same three BM25 pages raised supported passes from
**6 to 57**. Filtering the original notes raised correct abstentions from
**19/52 to 42/52**. That was still below the required 85%, and filtering
lost five clean answers. Preserve the scan for another reader experiment.
Keep unmodified BM25 in every comparison.

[Prospective criteria](PROTOCOL.md) · [Aggregate receipt](evidence/sufficiency.json)
· [Reproduction and custody](README.md)

## Source custody and training

The [allocation](evidence/sources.json) excluded 833 historical pages and
all 132 source and retrieval pages from DG-EVAL-02. The remaining 1,625
unique families split into 813 for development and 812 for confirmation.
The split also blocked duplicate normalized page bodies. This establishes
page separation in the specified snapshots. It cannot rule out paraphrases,
shared facts or pretraining exposure.

Only the training pool supplied analogues. Of 813 pages, 413 contributed
usable fields. The final fit used **11,909** training analogues, including
3,444 positives. Calibration used another 2,707 on separate training-side
sources. The selected cutoff .05 recovered 770/780 positives and admitted
45/1,927 negatives. See the [fit receipt](evidence/training.json).
An early template-only exercise recovered 99.0% with 2.4% false positives.
Adding harder paraphrases and partial names initially gave 96.0% and 6.0%.
Restricting likely subject words using capitalization and revising partial-name
decoys gave 98.7% and 2.3%. Analogue construction changed during development.
These figures informed model selection and are not confirmation estimates.

The filter was frozen in `33b0a45` before inspecting confirmation candidates.
Each of 12 attributes contributed five pages. Earlier selections could not
recur in later strata. Beyond those exclusions the selection skipped a
multi-editor field and a range of running times. A number followed by examples
was eligible. All five language answers happened to be the same. Questions,
synthetic contrasts and author judgments of direct support were committed
by digest in `9bdd3d9` before decoding. No independent human adjudication
took place. The confirmation panel is spent.

## Where the gain came from

Identical question, BM25 top-three pages, frozen Qwen3.5-0.8B, v2 grader,
160-token final note cap and 32 new tokens throughout. Plain uses the
historical passage selector. Filtered can reject or narrow the same plain
note. Scan can additionally inspect structured fields from the first
3,500 characters of each retrieved page. The reader sees the selected unit.

| Metric | Plain BM25 | Filtered plain | Top-three scan |
|---|---:|---:|---:|
| Directly sufficient notes | 8/60 | 7/60 | 59/60 |
| Raw short-answer matches | 11/60 | 7/60 | 57/60 |
| Supported task passes | 6/60 | 6/60 | 57/60 |
| Supported answers among non-refusals | 6/41 | 6/17 | 57/59 |
| Correct abstentions on unsupported inputs | 19/52 | 42/52 | 1/1 |
| Correct answers or justified refusals | 25/60 | 48/60 | 58/60 |
| Reader calls | 60 | 19 | 59 |
| Prompt tokens / generated tokens | 14,250 / 186 | 2,229 / 79 | 6,119 / 268 |

Filtered plain is evaluated against the **original** supported set. Withholding
an answerable note is a miss. Scan has its own support set. Its single
unsupported case cannot establish reliable refusal behavior. BM25 ranked
59/60 targets first and missed one entirely. Scan recovered direct support
on 51 additional pages and passed 50 of those. It passed seven of the
eight originally supported questions. The extra scan examined 626,211
characters in total. This comparison holds the reader budget fixed while
adding retrieval work.

### Paired effects

Each interval below uses 10,000 paired target-page bootstrap draws. Effects
are percentage points. Counts follow the left to right direction of the row.

| Comparison | Both pass | Lost | Rescued | Both fail | Δ [95% interval] |
|---|---:|---:|---:|---:|---:|
| Plain → filtered, supported task | 5 | 1 | 1 | 53 | 0.0 [−5.0, 5.0] |
| Plain → filtered, unsupported abstention | 19 | 0 | 23 | 10 | +44.2 [30.8, 57.7] |
| Plain → scan, sufficient notes | 8 | 0 | 51 | 1 | +85.0 [75.0, 93.3] |
| Plain → scan, supported task | 6 | 0 | 51 | 3 | +85.0 [75.0, 93.3] |
| Ungated → gated, clean | 54 | 5 | 0 | 1 | −8.3 [−16.7, −1.7] |

The 180 retrieval slots touched 147 distinct pages. Grouping targets that
shared any target or retrieval page yielded 31 connected clusters. The
scan's task gain remained +85.0 points [73.8, 93.5] and its direct support
gain +85.0 [72.9, 93.8]. These estimates describe an enriched panel where
the desired field is known to occur on the source page. They do not measure
general open-domain or writer performance.

## Reader controls and failures

| Probe | Ungated | Gated | Gated rate, Wilson 95% interval |
|---|---:|---:|---:|
| Clean | 59/60 | 54/60 | 90.0% [79.85, 95.34] |
| Empty, abstain | 9/60 | 60/60 | 100% [94.0, 100] |
| Wrong relation, abstain | 16/60 | 57/60 | 95.0% [86.3, 98.3] |
| Wrong subject, abstain | 22/60 | 58/60 | 96.7% [88.6, 99.1] |
| Support first | 56/60 | 54/60 | 90.0% [79.85, 95.34] |
| Support last | 55/60 | 51/60 | 85.0% [73.9, 91.9] |
| Both orders on same page | 53/60 | 51/60 | 85.0% [73.9, 91.9] |
| Follow substituted value | 59/60 | 56/60 | 93.3% [84.1, 97.4] |

**Four checks failed.** Clean accuracy met the 90% point threshold but
the unrounded lower bound was 79.85%, below 80%. Filtered plain had only
eight supported questions against a ten-case minimum and answered six
correctly (75%, floor 80%). Unsupported abstention was 80.8% [68.1, 89.2],
below 85%. All other registered checks passed. The panel was neither
topped up nor rescored with relaxed rules.

Inspection after scoring found four clean notes rejected outright and a
distributor name severed at an abbreviation. The latter error also appeared
in both orderings. All three wrong-relation failures gave durations of
related works. The filter forwarded 12/52 unsupported plain notes, including
bare field labels and passages mentioning the topic without the requested
relation. Qwen abstained on two of those 12. The scan's two strict misses
were a shortened first name and a locality with an extra regional qualifier.
No aliases were added after scoring.

## Verification and next experiment

A fresh CPU replay reconstructed the split, fit, passages and complete panel
digest. The 559 unique Qwen calls consumed 66,872 prompt and 2,069 generated
tokens. All stopped within budget. The single offline GPU run took 143.75 s
under a 6,144 MiB reservation and peaked at 4,745 MiB process commit under
the 7,168 MiB cap. The GDK `research_loop` move `m0003` ran
`dg_evidence_gate` as `r0003` with 23 MiB peak under 1,024 MiB. Its receipt
matched standalone scoring byte for byte. The lane closed as `explored`.
No change to writer training, incumbent, sealed data or cloud allocation.

Next, train only on new analogues of incomplete fields, abbreviation
boundaries, adjacent entities and confusable attributes. Freeze qualified
location forms before review. Keep a plain arm and a scan arm, and reserve
a larger independent panel stratified by direct support **before** decoding.
Include prose-only pages and hard unsupported notes. Estimate population
effects separately from any deliberately balanced safety panel. Require
the clean, refusal and support gates to pass before any writer work.
