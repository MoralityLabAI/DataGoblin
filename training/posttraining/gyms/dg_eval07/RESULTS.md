# DG-EVAL-07 · A gain on work swaps with poor absolute accuracy

**HOLD_WRITER.** Retain the comparator and both retrieval baselines.
The new verifier recovered 30 matched pairs, yet half of all pairs
still failed. It kept only 8 of 14 correct BM25 answers on supported
notes. The scan had just three supported notes. No writer training ran.

## What changed

We registered the [protocol](PROTOCOL.md) at `ebaeef9`, froze the
verifier and fit at `1361294`, committed article and wording locks at
`7eeb52d`, and pinned judgments and prompts at `a936f6a` before decoding.
The first development pass kept 388/391 valid cases and rejected 544/544
invalid cases. Additional invented examples exposed failures on titles
inside complements, adjacent proper names and ungrounded pronouns. We
expanded the training-only contrasts and changed attachment checks.
The final fit used 12,007 spans from 64 train pages. At cutoff zero
it kept 615/621 valid and refused 924/924 invalid cases on 13 development
pages. The development set changed during iteration. Its performance
overstates transfer.

The second WikiText-103 raw training shard supplied 6,500 complete
articles. The exclusion set covered 2,590 rare-wiki pages and all 14,899
complete first-shard articles. Removing 135 unsuitable entries, 375
retired families, 59 repeated families and two duplicate bodies left
5,929 articles. The fact screen found 88 director and 123 year candidates.
We took the first eligible 40 of each in private random order, directors
first, skipping multiple or partial director matches and a song referring
to a different work. Sources were unique. No conditioning on retrieval
or model outputs was used.

All 80 questions parsed. The 16 questions, 16 paired frames in two
orientations and 16 wrong-role forms yielded 64 distinct normalized
patterns with zero matches among 426 blocked patterns. The positive
and negative swap which work receives the same predicate. They preserve
the citation and word counts. The natural witness is article prose.
The two matched notes and wrong-role note are authored controls.

## Matched pair outcome

The forced test gives both verifiers the same reference value. A pass
requires keeping it for the film and refusing it for the related work.
The rate rose from 10/80 (12.5%) to **40/80 (50.0%)**, a gain of
**37.5 percentage points**. The 95% Wilson interval for the new rate
is 39.3–60.7%. The gain cleared the registered 10-point threshold and
positive lower bound. The 85% absolute threshold failed.

| Prior outcome | New pass | New fail |
|---|---:|---:|
| Pass | 10 | 0 |
| Fail | 30 | 40 |

| Paired resampling unit | Clusters | 95% gain interval in points |
|---|---:|---:|
| Target article | 80 | +27.5 to +47.5 |
| Question wording | 16 | +26.25 to +50.0 |
| Work-swap wording | 16 | +12.5 to +62.5 |
| Shared retrieval component | 14 | +21.43 to +56.52 |

Each calculation uses 10,000 draws. One component holds 63 targets,
making the last sensitivity check unstable. Only six components have
discordance. Both relations and both mention orders missed 75%.
Directors rose from 0 to 20 of 40 and years from 10 to 20 of 40.
Each order rose from 5 to 20 of 40.

## Controlled notes

Every count is out of 80. The generated columns use actual frozen
reader answers with the original strict grader. They were evaluated
independently of the forced proposals.

| Success | Forced prior | Forced new | Raw reader | Generated prior | Generated new |
|---|---:|---:|---:|---:|---:|
| Natural witness | 63 | 68 | 80 | 63 | 68 |
| Film assignment | 35 | 50 | 80 | 35 | 50 |
| Other work refused | 55 | 70 | 0 | 55 | 70 |
| Wrong role refused | 75 | 70 | 3 | 75 | 70 |
| Matched pair | 10 | 40 | 0 | 10 | 40 |
| Natural and both refusals | 40 | 51 | 0 | 40 | 51 |
| All four | 6 | 27 | 0 | 6 | 27 |

No single control met its gate. Correct natural retention was 85%
against 95% required. The three-way forced rate missed 85% and the
four-way generated rate was 33.75% against 80%. Wrong-role refusal
lost five with no rescues (−6.25 points, article interval −12.5 to
−1.25). Those five errors came from a single directing construction
involving a documentary about a production.

Post hoc inspection found six frames accounting for all 30 positive
refusals, including indirect credit language, a negation elsewhere
in the sentence and modified dates. Two other frames account for
all ten false accepts on swaps, involving a companion work and a
source novel. Repetition of five examples per form limits generalization.
Questions use a quoted title and explicit cues. Vocabulary, natural
syntax and pretraining exposure can overlap. The author reviewed
support without independent human adjudication. A full personal name
was required for director support. A surname alone was insufficient.

## Actual retrieval

The target ranked first 76/80 and within three 79/80. The routes
used the same 360-character passages, original questions and 160-token
note cap. Rank alone did not ensure the fact appeared in the note.

| Measure | Raw | DG-EVAL-06 | DG-EVAL-07 |
|---|---:|---:|---:|
| BM25 supported accuracy | 14/14 | 7/14 | 8/14 |
| BM25 unsupported refusals | 9/66 | 66/66 | 66/66 |
| BM25 attempts | 71/80 | 7/80 | 8/80 |
| BM25 policy successes | 23/80 | 73/80 | 74/80 |
| Scan supported accuracy | 3/3 | 3/3 | 3/3 |
| Scan unsupported refusals | 72/77 | 77/77 | 77/77 |
| Scan attempts | 8/80 | 3/80 | 3/80 |
| Scan policy successes | 75/80 | 80/80 | 80/80 |

The scan automatically refused 68 empty notes. On the nine nonempty
unsupported notes the counts were 4, 9 and 9. Policy credits justified
refusal. **New task passes were 8/80 for BM25 and 3/80 for scan.**
BM25 rescued one supported answer over the prior, but lost six
against raw (−42.86 points, article interval −71.43 to −21.43).
The scan's 3/3 Wilson lower bound is 43.85%. Neither route reached
20 supported notes. Both unsupported refusal gates passed.

## Reproduction and next experiment

All 412 nonempty calls terminated, using 64,957 prompt and 2,031
generated tokens. The leased offline reader job ran 76.297 seconds,
peaking at 4,948 MiB process commit under 7,168 MiB with 6 GiB GPU
reserved. CPU replay reproduced the fit, source and wording exclusions,
routes and panel under 3 GiB. The research_loop move m0007, run r0007
(dg_work_credit), matched standalone scoring byte for byte, peaking at
24 MiB under 1 GiB. The lane closed as explored without promotion.
[All gates and transitions](evidence/work.json) are available.

Retire this panel. Next isolate selection of evidence inside correctly
ranked pages using training-only analogues and keep both retrieval
controls. Test nested work references, indirect credits and time modifiers
on independent wording. Require another fresh panel with adequate support
for both routes before any writer decision.
