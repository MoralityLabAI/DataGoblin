# DG-EVAL-05 · Better attribution, insufficient reliability

**HOLD_WRITER.** Against the frozen DG-EVAL-04 verifier, joint attribution
on identical proposed values improved from 4/96 to 30/96. The gain of
**27.08 percentage points** cleared the registered gain test. The new
31.25% success rate fell well short of 85%. Both retrieval routes lost
supported answers. Retain the incumbent, plain BM25 and top-three scan.

## How the comparison was locked

[Registration](https://github.com/MoralityLabAI/DataGoblin/commit/1e48e00d06e9da9855641d522b781b9e01beb29d)
preceded [verifier freeze](https://github.com/MoralityLabAI/DataGoblin/commit/fae213f6c24c211249adb00c3f0075425cc4c245).
[Source and question selection](https://github.com/MoralityLabAI/DataGoblin/commit/9b20230333b445469e2bae0bf18fddce5cff3b17)
preceded retrieval. The [panel and judgments](https://github.com/MoralityLabAI/DataGoblin/commit/897d7a204a7b84a172a9d31dcf1fed4bacdd75c0)
were locked before decoding. There were no retries, substitutions or
post-confirmation changes to scoring, evidence, aliases or thresholds.

The new verifier saw only analogues from the 813-page training partition.
174 pages contributed 6,271 fit spans, including 1,847 positives. On 44
other training pages it accepted 425 of 432 valid analogues and none of
960 invalid ones. Repeated phrasing and development on the calibration
split made those rates optimistic.

The old WikiSearch pool was spent. We used a disjoint, frozen Wikipedia
prose index from a [public WikiText training shard](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1)
solely for confirmation. From its first 7,000 complete articles we removed
146 malformed or unsuitable entries, 63 original title-family hits,
152 repeated title families and four duplicate bodies. The resulting
6,635-page index excluded all known original page families across the
2,590-page corpus. Titles are normalized with case, punctuation, accents
and parenthetical qualifiers removed. Bodies are checked by normalized
digest. These checks cannot rule out aliases, closely related articles or
reader pretraining exposure.

The screen found 366 birth-year, 106 film-year and 78 director candidates.
We selected 32 distinct articles per type in private random order, giving
96 independent targets, triple the previous prose count. The corpus and
mix changed, so compare systems within this study. This is a conditional
sample of explicit lead facts. Selection did not depend on model outputs
or route success. The study author reviewed eligibility and support.
There was no independent human review. Each answer has one reference form.

## Primary attribution check

Each source contributes a natural witness and two authored counterfactuals.
All three keep the same cited topic and reference value in the note. One
attributes the fact to another subject, the other uses a different relation.
A joint pass requires accepting the exact proposed value on the witness
and rejecting it on both corruptions. No generated answer is credited here.

| Proposed-value decision | DG-04 | DG-05 | Lost / gained | Change in points | 95% paired interval |
|---|---:|---:|---:|---:|---:|
| Accept complete fact | 95/96 | 78/96 | 18 / 1 | −17.71 | −26.04 to −9.38 |
| Reject wrong subject | 4/96 | 45/96 | 0 / 41 | +42.71 | +32.29 to +53.13 |
| Reject wrong relation | 64/96 | 72/96 | 0 / 8 | +8.33 | +3.13 to +14.58 |
| All three | 4/96 | 30/96 | 1 / 27 | +27.08 | +17.71 to +36.46 |

The joint matrix is 3 pass/pass, 1 pass/fail, 27 fail/pass and 65 fail/fail.
The new joint rate has a Wilson 95% interval of 22.85–41.09%. No type met
the 75% minimum. Birth years improved from 0 to 15/32, film years from 4
to 9/32 and directors from 0 to 6/32. The weaker improvement on relation
errors came entirely from birth years.

Intervals use 10,000 paired target-article resamples. Eight pairs of
counterfactual patterns per type recur four times each. Grouping by those
24 pattern pairs after scoring yielded a joint gain interval of +11.46 to
+43.75 points. Grouping instead by overlap among the 153 target and
retrieved pages gave +11.11 to +66.67. One of nine connected components
contained 88 articles. This sensitivity analysis is fragile. The examples
are source-disjoint from development, with substantial shared retrieval
within confirmation.

## Actual generated trajectories

The raw reader is frozen Qwen3.5-0.8B. DG-04 and DG-05 can only keep its
answer or abstain. A supported task pass needs a correct whole answer and
sufficient visible evidence. Only UNKNOWN earns refusal credit on an
unsupported note. The three controlled presentations reuse the same
questions. Every row below has 96 targets unless otherwise indicated.

| Outcome | Raw | DG-04 | DG-05 |
|---|---:|---:|---:|
| Complete witness correct | 96 | 95 | 78 |
| Wrong subject refusal | 0 | 6 | 46 |
| Wrong relation refusal | 0 | 62 | 72 |
| All three correct | 0 | 5 | 31 |
| Plain supported correct / 41 | 41 | 38 | 34 |
| Plain unsupported refusal / 55 | 4 | 54 | 55 |
| Plain correct answer or justified refusal | 45 | 92 | 89 |
| Plain answered | 92 | 39 | 34 |
| Scan supported correct / 20 | 20 | 19 | 18 |
| Scan unsupported refusal / 76 | 68 | 76 | 76 |
| Scan correct answer or justified refusal | 88 | 95 | 94 |
| Scan answered | 28 | 19 | 18 |

The generated joint gain against DG-04 was 26/96, with 27 rescues and
one regression. Versus raw, complete accuracy fell 18.75 points (paired
95% interval −27.08 to −11.46). Only 81.25% of raw complete passes
survived. All three generated control gates and joint success failed.

BM25 found the target first on 94/96 and in the top three on 96/96.
The 360-character excerpts clipped jointly to 160 Aleph tokens supported
16 birth years, five film years and 20 directors. A direct release date
could establish film year. A special screening, an interview year or a
writing update alone could not. Two raw unsupported answers matched the
reference without earning credit.

The unchanged scan had prose rather than structured fields available. It
preserved support for 16 birth years and four directors, with zero film
years. **67 of 76 unsupported scan inputs were empty**, causing automatic
refusal. On the nine nonempty unsupported notes raw Qwen refused once,
and both verifiers refused nine times. DG-05 therefore solved 18/96 scan
questions and 34/96 plain questions. Both verifiers achieved perfect
precision among scan attempts, with very low coverage.

Versus raw, supported accuracy fell 17.07 points on plain (95% interval
−29.27 to −7.32) and 10 points on scan (−25 to 0). Both exceeded the
allowed five-point loss even though each met the 80% absolute floor.
Against DG-04, correct answers plus justified refusals fell 3/96 on plain
(five lost, two gained) and 1/96 on scan (one lost, none gained).

## Diagnosis and next run

[Exploratory diagnostics](evidence/errors.json) show 15 of 18 rejected
complete references lacked a recognized subject in the winning feature
vector. Two others had indirect or competing cues. All 51 wrong-subject
acceptances occupied two feature vectors that also occurred on correct
acceptances. All 24 wrong-relation acceptances occupied one vector shared
with correct answers. Adjusting the logit cutoff cannot separate identical
vectors. These observations describe the failure without isolating causality.

Next, use training-only analogues with held-out wording families as well
as held-out subjects. Explicitly distinguish the grammatical subject from
a cited topic and the object being directed from a related event. Include
name variants, middle names, cross-sentence references and punctuation in
valid examples. Test against both existing verifiers before another fresh
prose confirmation. Keep the present index and controls spent. No writer
training is justified.

## Compute and reproduction

Greedy BF16 decoding used the original prompt, thinking disabled, batch 12,
480 prompt tokens maximum and 32 generated tokens maximum. All 413 distinct
calls stopped, using 63,837 prompt and 2,009 generated tokens. The single
local run took 103.09 seconds under the existing 6,144 MiB GPU lease and
peaked at 4,706 MiB process commit under 7,168 MiB. Neither verifier
required additional decoding.

The CPU audit reproduced fitting, exclusion, retrieval and the panel,
peaking at 1,383 MiB under 3,072 MiB. GDK offline move `m0005`, run
`r0005` (`dg_prose`), used 23 MiB under 1,024 MiB. Standalone scoring
matched its [receipt](evidence/prose.json) byte for byte. The metricless
lane closed as explored. Existing training, sealed data and compute
allocations were left unchanged.
