# DG-EVAL-08 · Selecting a passage before the writer

## Intervention and isolation

Fit a passage ranker from the existing 813-page DG-EVAL-03 training
partition alone. Hold every fifth sorted page for development. Include
training-only tests with evidence displaced from the lead. Freeze the fit,
code and cutoff before inspecting fresh facts or authoring questions.
No confirmation text or results enter development.

Use the same BM25 page ranking and top three for every route. Preserve
plain BM25, the unmodified DG-EVAL-03 field scan with excerpt fallback,
a simple first-passage baseline and the new selector. The latter two
may inspect only the same three pages. Use only the visible question and
page text to rank. No oracle source, alias or support flag. Each passage
is at most 360 characters before citation, the whole note at most 160
Aleph tokens. Keep original wording for retrieval and decoding. Cap the
reader at 480 input tokens and 32 output tokens per call, batch 12,
offline greedy BF16 Qwen3.5-0.8B with thinking disabled and the pinned
DG-EVAL-02 grader. One leased run up to 480 calls, 6 GiB GPU reservation
and 7 GiB process cap. No paid inference or writer training.

## Prospective sample

Use the same pinned public WikiText-103 raw train data. Retire all prior
rare-wiki families and bodies, complete articles from shard one and the
first 6,500 articles of shard two. Skip 200 more. Screen up to the next
6,500 complete articles, excluding repeated families and duplicate bodies.
Use the same lead fact screen. Restrict to unambiguous single film
directors, film years and personal birth years. Reject truncated,
multiple, incidental or title-revealed facts. Draw in a private random
order without repeating a source. Selection is completed before decoding.

* **Natural** is the primary comparison. Take 10 directors, 10 film
  years and eight birth years, in that order, before retrieval, without
  conditioning on rank, support, proposed passages or reader outcomes.
* **Missing** uses the next four eligible targets per relation. Withhold
  these 12 pages from the common index before retrieval. Do not change
  any article text. Check whether another page supplies the fact.
* **Supported** adds 20 distinct sources, screened in reserved order for
  direct visible support under both unchanged baselines. Prefer film
  facts, then birth years. Where a baseline already has support in the
  natural cohort, count it toward the floor. If fewer than 20 joint
  positives exist, fill remaining slots with scan-supported then
  plain-supported then eligible cases in order. Never condition inclusion
  on the proposed selector, first passage, verifier or reader. Report
  actual counts, including shortcomings. Never pool enriched cases into
  the estimate of ordinary retrieval improvement.

Author at least four new questions, matched pairs and wrong-role forms
per relation after development. Rotate independently within relation.
Ensure no normalized slot-pattern overlap with fit, calibration or the
retired DG-EVAL-05 through 07 bank. Each question has one quoted topic
and explicit cues. Include a real witness, a positive, a word-count
matched swap, and a separate wrong-role note. Balance bearer order overall.
The three contrasts are authored. Freeze these and the route judgments
before any generation. Use complete visible names for directing credits.
Accept unambiguous name variants for the subject, explicit birth years
and film years, original releases and premieres. Reject other works,
other people, production dates, incidental numbers and unsourced guesses.
A passage containing the reference alone is insufficient.

## Endpoints and decisions

Primary endpoint is the fraction of natural questions with sufficient
visible evidence. Require the new selector to gain at least ten percentage
points over **each** frozen retrieval baseline with strictly positive
lower 95% paired article bounds. Require at least 80% support and no
loss against the simple lead on that cohort. Claim superiority to the
lead only on a strictly positive lower bound. The screen itself favors
leads. Report the failure to beat that shortcut if observed.

Also require a positive lower bound for grounded task passes against
both frozen baselines holding the DG-EVAL-06 verifier fixed, and no loss
against the lead. Separately report raw and alternative verifier results,
coverage, policy successes and ungrounded attempts. Bootstrap paired
differences 10,000 times by independent target. Report transitions,
Wilson rates and sensitivity to reused wording and shared retrieval.
Treat estimates on the small, dependent slices as exploratory.

Use [Distillfall qualification](https://github.com/patrickdugan/Distillfall/tree/0a189948c1dcc0cbdc9c191dca1012d37212c149)
prospectively. Freeze the exact plan, exclusions, panel, grader and
system digests before decoding. Use DG-EVAL-06 as prior on all questions
and DG-EVAL-07 for the alternative film checks, preserving DG-EVAL-06
on biographies. This diagnostic does not change the fixed-verifier
passage comparison. Keep all default Distillfall gates including at
least 20 independent supported and 10 unsupported families **per route**,
80% accuracy under support within five points of raw, and 85% refusal
without regression. Count empty responses separately. Require all
registered checks and all Distillfall gates for independent review.
Otherwise HOLD_WRITER. Never authorize training from these scores.

Keep the private order, templates, cases, models and outputs local.
Retire the full index, pool and wording. No sealed, validation or test
split access. Publish only code, protocol and aggregate receipts.
