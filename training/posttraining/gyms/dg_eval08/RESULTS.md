# DG-EVAL-08 · Evidence gains over BM25 and scan, no gain over the lead

**HOLD_WRITER.** Keep the first passage as a low-cost comparator.
The selector recovered support on 20 questions relative to plain BM25
and 23 relative to the scan. It lost one relative to the first passage.
The panel strongly favors opening facts.

## What was frozen

The [protocol](https://github.com/MoralityLabAI/DataGoblin/commit/e39db8d3d7070540fac4654319434e1d296982e5)
precedes the [training-only fit](https://github.com/MoralityLabAI/DataGoblin/commit/ffda35176032a40375865e7ff37cf1bf6ff8efbd).
An early development version selected 40 of 44 witnesses. We revised
name handling and distractors and excluded answer collisions before
freezing. The final development set differs, so those rates do not
measure a paired improvement. The final selector recovered 41/41
witnesses both at the opening and after displacing them, with no
acceptances after witness removal. Taking the opening of the known
target page got 41 and 0 respectively. These are repeated synthetic
layouts of 41 examples on 38 pages used for calibration.

[Source and wording reservation](https://github.com/MoralityLabAI/DataGoblin/commit/0e33e935cdabf8d5a653a984e53a89cef7890b86)
excluded 23,095 earlier title families and 23,902 bodies. Of 6,500
complete WikiText training articles screened, 5,874 remained. After
withholding 12 targets, all routes shared a 5,862-page index. All 36
new normalized patterns cleared the 512-pattern exclusion bank. This
controls exact normalized overlaps. Related works, paraphrases and
pretraining overlap remain possible.

[Enrollment](https://github.com/MoralityLabAI/DataGoblin/commit/967d9003beefda80782162a15e1853c0bbaa4d1e)
preceded inspection of the new routes. The 582 eligible facts yielded
562 screened questions after removing 14 year and six director
questions on already allocated sources.
The primary 28 were fixed before retrieval. Another 12 probed withheld
sources. The 20 additions with support under both original baselines
included one director, two film years and 17 birth years. Three potential
additions lacked adequate visible attribution. Eligibility, visible
support and controls were reviewed by the study author before generation,
without independent human adjudication. The
[Distillfall freeze](https://github.com/MoralityLabAI/DataGoblin/commit/9f6abc09abfab9e2491f3fedead56daf0bca7b08)
binds the grader, plan, exclusions, panel and systems.

## Primary sample

BM25 ranked the target first on 28/28. The fact screen looks for
opening facts. Questions identify the topic in quotes with an explicit
relation cue. “Natural” here means sampled before retrieval within
that screen. It does not represent unrestricted WikiSearch.

| Sufficient note | Director | Film year | Birth year | Total |
|---|---:|---:|---:|---:|
| Plain BM25 | 2/10 | 1/10 | 4/8 | 7/28 |
| Top-three scan | 0/10 | 1/10 | 3/8 | 4/28 |
| First passage | 10/10 | 10/10 | 8/8 | 28/28 |
| Selector | 9/10 | 10/10 | 8/8 | 27/28 |

Differences are selector minus comparator in percentage points. Intervals
use 10,000 paired bootstrap draws. Resampling 12 question patterns or
16 connected groups sharing retrieved pages tests sensitivity to
dependence. The largest such group contains seven questions.

| Support vs | Rescued / lost | Difference | 95% by article | By question form | By retrieved group |
|---|---:|---:|---:|---:|---:|
| Plain BM25 | 20 / 0 | +71.4 | +53.6 to +85.7 | +51.9 to +88.9 | +45.0 to +87.5 |
| Top-three scan | 23 / 0 | +82.1 | +67.9 to +96.4 | +68.0 to +93.5 | +61.1 to +94.7 |
| First passage | 0 / 1 | −3.6 | −10.7 to 0 | −11.5 to 0 | −13.6 to 0 |

The selector returned exactly the first passage 27 times. In the other
case a genuine director credit used an adaptation construction. The
competing-work indicator fired and the lead scored −2.48 against a
cutoff of zero. The selector returned an empty note. This observed
loss fails the registered rule even though the interval includes zero.
Only two of the 20 enriched cases had different selected and lead notes,
both for birth years. All 20 were supported on both routes. None of
the 12 withheld targets had sufficient evidence on any route.

## Grounded success on the same 28

Count a pass only for a correct answer with sufficient visible evidence.
A policy success also credits abstention on an unsupported note. Hold
the DG-EVAL-06 verifier fixed for the registered task comparisons.

| Route | Raw passes | Fixed verifier | DG-EVAL-07 film checks | Fixed policy | Fixed passes by director / film year / birth year |
|---|---:|---:|---:|---:|---:|
| Plain BM25 | 7 | 6 | 6 | 27 | 2 / 1 / 3 |
| Top-three scan | 4 | 4 | 4 | 28 | 0 / 1 / 3 |
| First passage | 27 | 21 | 22 | 21 | 7 / 6 / 8 |
| Selector | 26 | 21 | 22 | 22 | 7 / 6 / 8 |

| Selector vs | Both pass | Lost | Rescued | Both fail | Difference (95% article interval), points |
|---|---:|---:|---:|---:|---:|
| Plain BM25 | 4 | 2 | 17 | 5 | +53.6 (+28.6 to +75.0) |
| Top-three scan | 3 | 1 | 18 | 6 | +60.7 (+39.3 to +78.6) |
| First passage | 21 | 0 | 0 | 7 | 0 (0 to 0) |

The lower bounds against plain and scan stay positive by question form
and retrieval group. Identical paired outcomes against the lead give a
degenerate bootstrap interval. That does not establish equivalence.
The scan earned 28 policy successes with only four task passes.

[Post hoc attribution](evidence/flow.json) shows that 16 of 17 rescues
over plain and all 18 over scan gained missing evidence. In the other
rescue the verifier stopped rejecting a correct answer. Both losses
against plain and the single loss against scan were correct raw answers
filtered out on the selected note. The missing director passage cost
one raw pass against the lead. The fixed verifier had already rejected
that answer on the lead.

## Distillfall confirmation

All four routes cleared the 20 supported and 10 unsupported family
minimums on the combined panel. The denominators are adequate for
the registered pooled check only. The panel has 15 directors, 16 film
years and 29 birth years, with 27 connected retrieval groups and a
largest group of ten. Deliberate enrichment changes the mix. These
pooled estimates must stay separate from the primary comparison.

In this table the alternative verifier uses DG-EVAL-07 for films and
DG-EVAL-06 for biographies. Raw, fixed and alternative share each
generated answer. Each verifier may keep or refuse it.

| Route | Supported correct, raw / fixed / alternative | Unsupported | Empty | Unsupported refusals, raw / fixed / alternative |
|---|---:|---:|---:|---:|
| Plain BM25 | 26 / 21 / 21 of 27 | 33 | 0 | 8 / 33 / 33 |
| Top-three scan | 23 / 16 / 16 of 24 | 36 | 30 | 32 / 36 / 36 |
| First passage | 47 / 38 / 39 of 48 | 12 | 0 | 5 / 12 / 12 |
| Selector | 46 / 38 / 39 of 47 | 13 | 13 | 13 / 13 / 13 |

All routes passed the refusal gates and failed the supported accuracy
gates. The alternative on selected evidence achieved 39/47 (83.0%,
Wilson 69.9% to 91.1%). Its loss against raw was 14.9 points (paired
95% interval −25.5 to −6.4), exceeding the five-point tolerance.
It discarded four correct film years, two birth years and one director.
All 13 unsupported selector notes were empty, so there is no evidence
here for its ability to refuse misleading **visible** prose. The two
verifiers rejected all unsupported attempts, including seven on each
of the plain and lead routes when the target was withheld.

Each of 60 families also contributed four controls. Forced trials use
a common answer proposal to isolate verifier behavior. Generated trials
use the actual reader. The witness is source prose, while the matched
positive, swap and wrong-role cases are authored.

| Correct controls out of 60 | Forced fixed | Forced alternative | Generated raw | Generated fixed | Generated alternative |
|---|---:|---:|---:|---:|---:|
| Witness | 48 | 49 | 58 | 46 | 47 |
| Positive | 44 | 48 | 60 | 44 | 48 |
| Swap refusal | 60 | 60 | 0 | 60 | 60 |
| Wrong-role refusal | 60 | 60 | 0 | 60 | 60 |
| Positive and swap | 44 | 48 | 0 | 44 | 48 |
| All four | 35 | 40 | 0 | 33 | 38 |

Forced pair performance reached 80% against an 85% floor. The gain
was 6.7 points (95% by article +1.7 to +13.3) against a ten-point
minimum. All four gains shared one matched frame. The lower bound fell
to zero under frame, question or retrieval grouping. The alternative
passed 11/15 director pairs and 19/30 first-position pairs. It retained
47/58 correct generated witnesses (81.0% against 95%) and achieved
38/60 generated joint successes against 80%. See the
[full gate report](evidence/qualification.json) and
[paired results](evidence/passage.json). No aligned teacher-forced
loss or confidence scores were collected in this passage experiment.

## Cost, verification and recommendation

Of 480 cells, 43 empty notes required no decode and 48 duplicate
inputs shared a response. All 389 greedy offline Qwen3.5-0.8B calls
terminated, with 61,112 prompt and 1,878 generated tokens. The reader
ran 58.484 seconds under a 6 GiB GPU reservation and peaked at
4,914 MiB process commit under 7,168 MiB. CPU replay reproduced
training, retrieval and the panel lock under 3 GiB. GDK research_loop
move m0008, run r0008 (dg_passage), peaked at 35 MiB under 1 GiB and
matched standalone scoring byte for byte. Distillfall's verify command
recomputed the same report. The move closed as explored without a
promotion. No sealed data, validation or test splits, paid inference
or writer training were used.

Keep plain BM25, the top-three scan and the simple lead. Retire this
pool. Before another writer decision, develop on training-only cases
with a truthful competing-work reference, a supported fact deeper in
the article, and a visible misleading note. On a fresh source and
wording split, stratify by actual location of the fact independently
of the selector. Include enough nonempty unsupported passages per
route to measure refusal on visible distractors. Require preservation
of raw correct answers and a gain over the lead on deeper evidence.
