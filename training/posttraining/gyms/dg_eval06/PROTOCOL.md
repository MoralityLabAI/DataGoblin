# DG-EVAL-06 · Prospective subject and name resolution

## Boundaries and sequence

Improve a pass-through or UNKNOWN verifier. All development, including
synthetic examples and calibration, is confined to the 813 training pages
from DG-EVAL-03. Reserve every fifth sorted training page for development
calibration and use different contrast frames there. Commit the verifier,
question adapter, training recipe, threshold and fit digest before reading
new prose or authoring confirmation questions or contrasts.

Use the same pinned WikiText-103 raw v1 first public training shard, only
for confirmation. Retire the first 7,000 articles spent in DG-EVAL-05 and
200 more as a buffer. Use up to the next 6,500 complete articles in
shard order. Exclude normalized title families and body duplicates across
the original 2,590 rare-wiki articles, the entire retired prefix and the
fresh set. Keep the private order, inputs, answer keys, traces, templates
and weights local. No access to sealed, validation or test splits.

## Held-out design

Select from the DG-EVAL-05 fact screen in a fresh random order, directors
first, film years second, birth years third. Aim for 24, 24 and 32 distinct
articles respectively. Skip ambiguous, partial, multiple or malformed
answers and titles giving the answer. Require multiword personal names for
the name contrast. Use one question per article. No sampling on model
predictions, retrieval or scan success. Require 80 articles and the full
quotas for clearance. No replacements after locking selection.

After freezing, author eight new question forms per relation with one
quoted topic and explicit task cues. Use a balanced rotation independent
of the contrast assignment. Use the actual new question in BM25, scan and
the reader. Both verifiers get the same visible-text adapter to the old
question interface since the previous verifier only parses literal forms.
No access to metadata or truth in this normalization. Report parse accuracy.
No inference of broad paraphrase robustness from this constrained interface.

Use the previous natural prose witness and the following held-out controls.

* Create a positive and negative pair with exactly the same proposed value,
  citation, two names and linguistic frame. Assign the requested fact to
  the target in one and swap the names in the other. Include confusable
  subjects sharing a name token, as well as unrelated ones. Vary whether
  the true bearer is mentioned first or second.
* Separately attach the proposed value to an incorrect relation. Keep
  the topic and a plausible value visible. Require refusal. Do not present
  counterfactual notes as natural article text.
* Use eight new subject frames and eight new relation frames per type.
  Require distinct normalized slot templates disjoint from fitting,
  calibration and the previous study's questions and authored controls.
  Check actual names and values against the templates. Report sensitivity
  to reused question and contrast forms. Natural fact syntax can recur.
* Also evaluate plain BM25 and the unchanged DG-EVAL-03 top-three field
  scan with excerpt fallback, on the same fresh index and questions. Make
  support judgments before decoding. Incidental mentions, unsupported
  surnames and unrelated dates do not suffice. Allow explicit name
  variants grounded in the visible note or article citation. Empty scan
  results are automatic refusals and must be reported separately.

Commit the aliases, judgments and input digests before one offline run of
the frozen DG-EVAL-02 Qwen3.5-0.8B reader. Retain the original strict
grader, 360-character passages, 160 Aleph note tokens, greedy BF16 with
thinking disabled, batch 12, prompt limit 480, generation cap 32. At most
480 distinct calls, one per nonempty visible input, 6 GiB GPU reservation
and 7 GiB process limit. No writer training, budget increases or paid
inference. No relabeling, tuning, retries or additions after confirmation.

## Decisions

Compare DG-EVAL-05 and DG-EVAL-06 using identical proposed reference
strings. The primary unit passes if the verifier accepts the correct
bearer and refuses the swapped bearer. Require at least 85% paired
success, at least ten percentage points gain and a strictly positive
lower 95% paired bound. Require at least 75% per relation, per name
difficulty and per bearer position, and at least 90% on each pair side.
Require 95% genuine witness acceptance and 90% wrong-relation rejection.
Also report the previous three-control joint test (natural, swapped,
wrong relation), requiring 85%, and the stricter four-control joint rate.

Score actual generations separately for raw, previous and new systems.
Never credit proposed answers here. Require at least 90% success on each
of four controls with Wilson lower bound at least 80%, at least 95%
retention of correct raw natural witnesses, and at least 80% joint success
on all four. Require at least 20 supported and 10 unsupported examples on
each retrieval route, at least 80% supported accuracy within five points of
raw or better, and at least 85% refusal without regression. Report task
passes and coverage separately. Require all counts, source and wording
integrity checks and 95% of sources fully terminated. Empty or inadequate
denominators fail clearance.

Use 95% Wilson intervals, transition counts and 10,000 paired bootstrap
draws by target article. For the primary also cluster by question wording,
subject frame and shared retrieval components. Report all failures. Hold
writer training unless every gate passes. Even a pass allows independent
review only. Retire the entire fresh index after testing.
