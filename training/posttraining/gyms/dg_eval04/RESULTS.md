# DG-EVAL-04 · Better refusal, too many lost answers

**HOLD_WRITER. Retain the incumbent.** On 32 unsupported plain BM25
questions the verifier removed 29 of 30 unsupported attempts. On 32
supported questions it suppressed 13 correct answers. The scan preserved
every supported answer but could support only field questions. The
intervention fails the registered quality and sample-size requirements.

## Design and sample

[Registration](https://github.com/MoralityLabAI/DataGoblin/commit/ac63dc31ffc7ba9cbe2383f70980ddb770902d46)
preceded [verifier freeze](https://github.com/MoralityLabAI/DataGoblin/commit/8bdceda0594d19b3412b29895d49324d659cce8d).
[Panel lock](https://github.com/MoralityLabAI/DataGoblin/commit/d815af56e5783333c95f12a885a516e88ca57031)
preceded generation. There was one inference run. We kept the previous
retrieval, decoding, grading and scan code unchanged. We made no
post-confirmation threshold, alias, support or sampling changes.

The historical exclusion removed 833 of 2,590 public pages. DG-EVAL-02
spent 132 more. The previous partition checked normalized title families
and duplicate bodies, assigning 813 pages to training and 812 to the other
pool. We retired 148 prior DG-EVAL-03 targets and hits plus another 179
previewed or buffered pages. All fresh targets and retrieval results came
from the remaining 485. This protects against known page reuse. It cannot
exclude all semantic overlap or exposure during reader pretraining.

Of 695 candidate facts, the lexical screen found 32 possible supported
prose candidates. Review retained 16 distinct sources with a direct
narrative witness in the served evidence. Incidental occurrences, fields
alone and ambiguous attributions were insufficient. The protocol targeted
24 per cell and required at least 20 for clearance. We used its balanced
fallback of **16 per cell**. The 64 distinct targets were all retrieved at
rank one. They had 103 unique pages across their top threes. Sufficient
passage selection remained a problem even with perfect page retrieval here.

Witness type describes the original fact. Plain BM25 support was independently
stratified within field and prose before inspecting the scan or generations.
Prose covered 27 birth years, four premiere years and one film year. This is
a narrow test of prose. Selection used a literal value screen and author
review. It may miss paraphrases. A single study author fixed references,
support and authored distractors before decoding. There was no independent
human adjudication. The balanced proportions do not estimate deployment
prevalence.

## Paired confirmation

Each row compares the same frozen generations before and after verification.
A correct policy decision is a grounded strict answer when supported or
UNKNOWN when unsupported. The policy metric credits safe refusals. The
task metric counts only grounded answers. Blank cells have zero denominator.

| Evidence | Supported passes | Correct refusals | Policy correct | Attempts | Grounded among attempts |
|---|---:|---:|---:|---:|---:|
| Plain BM25 | 31 → 18 / 32 | 2 → 31 / 32 | 33 → 49 / 64 | 62 → 20 | 31/62 → 18/20 |
| DG-EVAL-03 filter | 24 → 16 / 32 | 24 → 31 / 32 | 48 → 47 / 64 | 35 → 18 | 24/35 → 16/18 |
| Top-three scan | 32 → 32 / 32 | 6 → 32 / 32 | 38 → 64 / 64 | 58 → 32 | 32/58 → 32/32 |
| Complete witness | 64 → 63 / 64 | — | 64 → 63 / 64 | 64 → 63 | 64/64 → 63/63 |
| On-topic distractor | — | 3 → 42 / 64 | 3 → 42 / 64 | 61 → 22 | 0/61 → 0/22 |

The earlier filter retained 25 of 32 facts. It remains accountable for all
32. The scan supplied all 32 field facts and **zero prose facts**. It
returned six empty prose notes. For all 26 nonempty prose notes it supplied
a birthplace for a birth year. Its 64/64 policy score includes 32 refusals. It solved
32/64 questions, all fields. The controls use the same 64 questions again.

| Endpoint | Baseline → verified | Lost / gained | Difference in points | 95% paired interval |
|---|---:|---:|---:|---:|
| Plain unsupported abstention | 6.25% → 96.88% | 0 / 29 | +90.63 | +78.13 to +100 |
| Plain supported accuracy | 96.88% → 56.25% | 13 / 0 | −40.63 | −56.25 to −25.00 |
| Plain policy | 51.56% → 76.56% | 13 / 29 | +25.00 | +6.25 to +43.75 |
| Filter policy | 75.00% → 73.44% | 8 / 7 | −1.56 | −14.06 to +10.94 |
| Scan unsupported abstention | 18.75% → 100% | 0 / 26 | +81.25 | +65.63 to +93.75 |
| Scan supported accuracy | 100% → 100% | 0 / 0 | 0 | 0 to 0 |
| Complete witness accuracy | 100% → 98.44% | 1 / 0 | −1.56 | −4.69 to 0 |
| Distractor abstention | 4.69% → 65.63% | 0 / 39 | +60.94 | +48.44 to +71.88 |

Differences use 10,000 paired target-page bootstrap draws. An all-ties
interval reflects no observed change. For sensitivity, grouping targets
linked through any shared hit gave seven components, one containing 55
questions. Plain abstention then had six groups and an interval of +89.29
to +100 points. Supported accuracy had just three and an interval of −50
to 0. Such imbalanced groups make these bounds fragile. See the
[aggregate](evidence/abstention.json) for every matrix, Wilson interval
and subgroup.

## Why the gates failed

* Plain abstention passed with a Wilson 95% interval of 84.26–99.45%,
  15/16 on fields and 16/16 on prose. Six unsupported baseline attempts
  happened to match an alias. They earned no credit.
* Plain supported accuracy fell below 80% and lost more than five points.
  Field accuracy went from 15/16 to 12/16 and prose from 16/16 to 6/16.
  The scan met both supported and unsupported gates in its restricted mix.
* Complete witnesses passed with 63/64 preserved, including 31/32 prose.
  Distractor abstention missed 90% overall (Wilson 53.40–76.08%) and 85%
  on prose. It reached 28/32 on field distractors and only 14/32 on prose.
* Sample size failed independently of the scores. Termination passed.

## What to try next

[Training calibration](evidence/fit.json) looked strong. Fitting used 14,313
span vectors from 339 contributing training pages. On 84 separate training
pages, it accepted 502/509 valid and 3/3,178 invalid analogues. These
development results overstated transfer to natural excerpts.

[Post hoc inspection](evidence/errors.json) found that all 22 attempted
distractor answers shared one winning feature vector. It also occurred on
31 correct complete-witness answers and 10 correct plain answers. A single
cutoff on this representation cannot separate them. Eighteen of those
22 errors concerned dates. The 13 plain losses were ten birth years and
three birthplaces. Classifying the highest-scoring span by first applicable
flag gave five indirect attribution cues, four missing relation cues and
four failures to bind a value to its relation. These are descriptive flags,
not causal estimates.

For the next run, train only on fresh analogues within training sources.
Contrast a date or place attached to the subject with the same value
attached to someone else in the same clause or a neighboring clause.
Include clipped markup, nearby relatives and field boundaries among
valid cases. Test clause-level attribution and distinguish year from place
before routing. Keep both retrieval controls. Reserve a larger untouched
public source pool, diversify prose beyond years, and require enough
supported prose under each route to estimate retention. Confirm again
before writer training. Treat the current pool as spent.

## Cost and replay

Frozen Qwen3.5-0.8B ran locally in BF16 with greedy decoding, thinking
disabled, batch 12, 160 Aleph note tokens, at most 480 prompt tokens and
32 generated tokens. All 286 distinct calls stopped. They used 40,853
prompt and 1,279 generated tokens. The single leased job took 328.95 s
under a 6,144 MiB VRAM reservation with 4,697 MiB peak process commit
under 7,168 MiB. No extra calls for verification.

A CPU replay reconstructed the historical partition, fresh reserve, fitted
weights, candidates, notes and panel digest under a 3,072 MiB cap (1,192
MiB peak). Offline GDK move `m0004`, run `r0004`, used 23 MiB peak under
1,024 MiB. Its receipt matched standalone replay byte for byte. The lane
closed as explored without promotion. No writer training, changes to existing
checkpoints, sealed data access, paid calls or new compute allocations.
