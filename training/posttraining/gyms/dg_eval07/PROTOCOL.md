# DG-EVAL-07 · Work attribution before writer training

## Design lock

Change only the pass-through or UNKNOWN verifier. Fit and develop on
training-only analogues from the pinned 813-page DG-EVAL-03 train
partition. Keep every fifth sorted page for calibration within that
partition. Do not reuse any previous confirmation examples for fitting
or design prompts from those examples. Commit the implementation,
development wording, weights digest and threshold before reading fresh
prose or creating fresh confirmation wording. Compare with frozen
DG-EVAL-06 using the same visible-question adapter. Keep the strict
DG-EVAL-02 grader frozen.

Reserve the first 6,500 complete articles of the second public
[WikiText-103 raw training shard](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1)
for confirmation only. Skip boundary fragments. Exclude normalized title
families and body duplicates from the original 2,590 rare-wiki pages,
the first shard's complete articles and within this index. Use the
DG-EVAL-05 fact screen and a private random order. First take 40 eligible
directors then 40 film years without repeating sources. Exclude ambiguous,
partial, multiple, malformed or title-revealed answers. No selection
on retrieval, support, verifier decisions or predictions. Retire the
whole index and all confirmation forms after one run.

For each relation use eight new questions, eight matched work frames and
eight other-role frames, each used five times. Randomize their assignment
separately. Check normalized slot templates against training, calibration,
DG-EVAL-05 and DG-EVAL-06 questions and authored controls, and each
other. Word and syntax overlap can remain. Require a single quoted topic
and explicit cue. Report adapter accuracy. No inference to unconstrained
paraphrases. Commit sources and stimuli before retrieval.

Use six arms per article.

* Natural lead witness for the original fact.
* Authored matched positive assigning the value to the film.
* Authored matched negative moving the same predicate and value to
  a related work or event. Hold the title, citation and word counts
  fixed. Balance which work comes first in the positive within relation.
* Separate wrong-role negative mentioning the title and value without
  asserting the requested fact.
* Plain BM25 and unchanged DG-EVAL-03 top-three scan with fallback.
  Use original questions in both and the reader. Preserve 360-character
  passages and 160 Aleph note tokens. Empty scans are automatic refusals.

Lock aliases, inputs and visible support before decoding. Require
unambiguous credit for the queried film, its film year, original
release or premiere. Allow clear local references and title variants
grounded in text or citation. Exclude production, restorations,
subsequent releases, related works, events, proximity alone and
unaccepted offers. No changes or additions after confirmation.

## Decision

Primary unit is a target article. With the identical reference proposed
on both matched notes require accepting the film and refusing the
other work. Require at least 85% joint, gain at least 10 percentage
points over DG-EVAL-06, positive lower paired 95% bound, 75% per
relation and position, and 90% per side. Require forced natural
acceptance at least 95%, other-role rejection at least 90% and joint
natural plus both refusals at least 85%. Report all four together.

Separately score actual generations before and after each verifier.
Keep DG-EVAL-06 gates of 90% per control with Wilson lower bound
at least 80%, 95% retention of correct raw witnesses, 80% all four,
and 95% full termination. Each route needs at least 20 supported
and 10 unsupported examples, supported accuracy at least 80% within
five points of raw or better, refusal at least 85% without regression
against raw. Separate task passes, justified refusals, coverage and
empty scans. Require all quotas, adapter, source and wording checks.
Report transitions, Wilson 95% intervals and 10,000 paired bootstrap
draws by article with sensitivity to reused question, matched wording
and shared retrieval clusters. Any miss means HOLD_WRITER. Passing
allows independent review only.

## Cost and custody

One offline leased Qwen3.5-0.8B run, greedy BF16, thinking disabled,
batch 12, 480 prompt tokens and 32 generated tokens per input. At most
480 nonempty calls, no retries. Keep 6 GiB GPU reservation, 7 GiB
process cap. No writer training, paid services, budget changes or
access to sealed, validation or test splits. Publish code, protocols and
aggregate receipts only. Keep private forms, examples, weights, order,
judgments and predictions local.
