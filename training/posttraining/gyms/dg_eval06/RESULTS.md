# DG-EVAL-06 · Held-out prose and name swaps

**HOLD_WRITER.** Keep the incumbent and both retrieval controls. The
challenger resolved 33 additional matched pairs without losing any
previously correct pairs. It still missed the 85% minimum, admitted six
additional wrong relations and made no net gain on either retrieval
policy. The reader failed qualification. No writer ran.

## What was held out

The [protocol](PROTOCOL.md) was committed at `06f9f4b`, training and the
adapter at `21515c0`, source and wording locks at `ee67c9c` and panel
judgments at `c37f789`, in that order before decoding. No post-run
tuning, replacement, relabeling or grader changes were allowed.

The [fit](evidence/fit.json) used 9,763 candidate spans (3,917
positive) from 174 qualifying pages within the old 813-page training
partition. A recall-oriented development pass kept 542/543 valid
answers but also 561/797 invalid ones. After revising features and the
cutoff objective, 12 invalid answers survived. Accounting for adjacent
names and local film pronouns brought the final development figures to
535/543 valid and 0/797 invalid at −1.5 on 44 calibration pages.
These repeatedly consulted synthetic cases measure development fit.

We skipped the previous 7,000 WikiText articles and a 200-article buffer.
Of the next 6,500 articles, 141 were unsuitable, 253 matched retired
material and 61 repeated a family. The [fresh index](evidence/sources.json)
contains 6,045 articles after checking normalized families and body
duplicates against the prefix and all 2,590 original rare-wiki pages.
One eligible fact per target was selected in randomized order within
quotas, screening ambiguity before retrieval or predictions. Neither
the sealed evaluation nor any validation or test shard was opened.

The [72 new slot patterns](evidence/wording.json) had zero exact
normalized overlaps with 131 blocked development and previous patterns.
Each relation had eight questions, eight name swaps and eight wrong-role
forms. A preflight check caught unequal name counts in one draft form,
corrected before retrieval. The matched notes permute the names with
the same value, citation and words. Each combination of name overlap and
bearer order has 20 cases. Natural witnesses come from article prose.
The three contrast notes per article were authored for this test.

Both verifiers shared the same adapter for a quoted topic and explicit
task cues. It parsed 80/80. Retrieval and the reader saw the original
questions. Vocabulary and natural constructions can recur. Related topics
and model pretraining exposure remain possible. Results apply to this
constrained question interface and selected facts. Support and eligibility
were reviewed by the study author without independent human adjudication.

## Primary result

Each verifier received the reference as a proposed answer. A pair passes
only when it accepts the correct assignment **and** refuses the swap.
DG-EVAL-05 scored 25/80 (31.25%) and DG-EVAL-06 scored 58/80 (72.50%,
Wilson 95% interval 61.86–81.08%). The gain of **41.25 percentage points**
cleared the 10-point gain threshold. The absolute rate failed.

| DG-EVAL-05 | DG-EVAL-06 pass | DG-EVAL-06 fail |
|---|---:|---:|
| Pass | 25 | 0 |
| Fail | 33 | 22 |

The 95% paired interval from 10,000 target-article bootstrap draws was
+30.00 to +52.50 points. Resampling clusters by question form (24)
gave +30.00 to +53.25, by subject frame (24) +22.89 to +60.26 and by
shared retrieval components (41, largest eight) +29.03 to +51.61.
These are separate sensitivity checks. Reused forms limit precision.

| Pair stratum | Prior | New | Meets 75% |
|---|---:|---:|---|
| Birth year | 16/32 | 24/32 | Yes |
| Director | 7/24 | 17/24 | No |
| Film year | 2/24 | 17/24 | No |
| Shared name token | 12/40 | 31/40 | Yes |
| No shared token | 13/40 | 27/40 | No |
| Bearer first | 17/40 | 25/40 | No |
| Bearer second | 8/40 | 33/40 | Yes |

Position varies with wording. The slices do not isolate a causal order
effect. [Complete scores](evidence/names.json) include counts, transitions,
intervals, thresholds and the decision for the frozen strict grader.

## Verifier isolation and live answers

All cells count successes out of 80. Forced tests always propose the
reference. Generated columns score actual reader outputs before and
after verification. A refusal is correct on the two negative controls.

| Condition | Forced prior | Forced new | Raw generated | Generated prior | Generated new |
|---|---:|---:|---:|---:|---:|
| Natural witness | 61 | 70 | 78 | 59 | 68 |
| Matched positive | 47 | 58 | 80 | 47 | 58 |
| Swapped subject | 58 | 80 | 0 | 58 | 80 |
| Wrong relation | 69 | 63 | 0 | 69 | 63 |
| Matched pair | 25 | 58 | 0 | 25 | 58 |
| Natural and both negatives | 43 | 56 | 0 | 41 | 54 |
| All four controls | 18 | 42 | 0 | 17 | 41 |

Only the subject refusal cleared its individual thresholds in both
modes. Forced witness acceptance missed 95%, positive acceptance and
wrong-relation rejection missed 90%, and the three-way rate missed 85%.
Generated controls required 90% with a Wilson floor of 80%. Only 68/78
correct natural generations survived (87.18%, required 95%). Joint
generated success was 51.25%, below 80%.

[Exploratory error analysis](evidence/errors.json) found that all 22
pair failures were false refusals in eight subject frames. Six entirely
failed frames account for 20, including embedded credits, date modifiers
and indirect references. On 20 biographies lacking the contiguous
normalized title before the value in the witness body, forced acceptance
rose from 14 to 19 (five rescues, zero losses, +10 to +45 points). On
the 12 literal biographies it fell from 12 to 11. This small post hoc
split gives a clue about name variants, with no independent confirmation.

Wrong-relation rejection fell 7.50 points (95% interval −13.75 to −2.50).
Eleven directing errors on events or related works persisted. Six new
film-year errors accepted dates for a related book or restoration.
The remaining challenge includes identifying exactly which work or event
the predicate describes.

## Retrieval and cost

Plain BM25 and the unchanged top-three field scan with excerpt fallback
used the same index and 360-character passages under a 160-token note
budget. The correct page ranked first in all 80 cases. Across the top
three there were 194 distinct pages. Support required a grounded fact in
the visible note, allowing unambiguous variants and direct premiere or
release years. Production dates and incidental mentions were insufficient.

| Generated measure | Raw | Prior | New |
|---|---:|---:|---:|
| BM25 correct given support | 21/24 | 12/24 | 12/24 |
| BM25 unsupported refusals | 5/56 | 56/56 | 56/56 |
| BM25 attempts | 75/80 | 12/80 | 12/80 |
| BM25 policy successes | 26/80 | 68/80 | 68/80 |
| Scan correct given support | 13/13 | 9/13 | 8/13 |
| Scan unsupported refusals | 53/67 | 66/67 | 67/67 |
| Scan attempts | 27/80 | 10/80 | 8/80 |
| Scan policy successes | 66/80 | 75/80 | 75/80 |

Policy credits a supported correct answer or a justified refusal.
**Task passes alone were 12/80 and 8/80** for the challenger. BM25
traded two policy wins for two losses, the scan one for one. The scan
automatically refused 53 empty notes. On the remaining 14 unsupported
notes, refusal counts were 0, 13 and 14. Both refusal gates passed.
The scan missed the minimum 20 supported notes. Both routes missed 80%
supported accuracy and the five-point tolerance against raw. Deficits
were 37.50 points for BM25 (95% interval 16.67–58.33) and 38.46 for
the scan (15.38–61.54).

All 427 nonempty offline calls terminated within the 480-call ceiling,
using 64,065 prompt and 2,166 generated tokens. The locked Qwen3.5-0.8B
run took 73.984 seconds with a 6 GiB GPU reservation and peak process
commit of 4,705 MiB under 7,168 MiB. CPU replay reproduced the fit,
exclusions, wording, routes and locked panel. Hillclimb and standalone
scores matched byte for byte. No paid inference or budget increase.

**Next experiment.** Retire this index and wording. Use training-only
contrasts that hold the subject fixed and vary which work is credited
or dated. Include valid fronted credits, anaphora and modified dates.
Keep both retrieval baselines. Require fresh article families and
wording, enough supported examples for each route and all registered
retention and refusal gates before reconsidering writer training.
