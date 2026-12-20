# DG-EVAL-04 · Abstention with fixed evidence

## Scope and custody

Prospective study of the frozen WikiSearch reader. Test a post-answer
verifier. Its only actions are to pass through the exact original answer
or abstain with UNKNOWN. No query change, answer rewrite, reader training,
writer work, cloud allocation or access to sealed splits. Use DG-EVAL-02
strict whole-answer scoring and the original offline Qwen3.5-0.8B decoder.

Use only the 813 training pages pinned in DG-EVAL-03 to generate analogues
and choose policy hyperparameters. Reuse the entire historical exclusion
boundary. From the 812-page complementary pool exclude the 148 pages
targeted or retrieved for DG-EVAL-03 and retire another 179 previewed or
conservatively buffered pages. Commit the private order and source digests.
Lock the trained verifier before reading any new confirmation candidates.
All new questions, witnesses and retrievals come from the 485 fresh pages.
No labels, reference answers, IDs or strata as model features. Source
citations in evidence remain visible to all arms. Keep data and weights private.

## Selection before inference

Generate short questions on fields and on natural article prose. Use the
unchanged BM25 retriever on the fresh pool with original index ordering,
top three 360-character excerpts clipped jointly to 160 Aleph tokens.
For prose require a genuine narrative clause outside the infobox as the
fact witness. Birth years, film years, directing and premiere facts are
eligible. Exclude years given by the title, ambiguous referents, malformed
or partial names, overlapping answer and question, multi-valued targets
and duplicate source families. Inspect the retrieved notes and source facts
before generation. A field alone cannot qualify a supported prose row.

Target 24 per cell (96 independent questions). Divide equally by witness
type and direct support in unmodified BM25. For each cell take unused
eligible roots in the private random order, supported prose and supported
fields first, then unsupported prose and fields. Prefer the first eligible
fact from a source for the cell. Stop at quota, retain exclusions privately.
If availability falls short truncate all four to the smallest count before
inference. Fewer than 20 per cell prevents clearance. Never sample on reader
answers, verifier performance or top-three scan success. Use each target
once. Lock accepted aliases and every support judgment before decoding.
Score scan and previous filter on the same questions. Do not rebalance
on their outputs. Describe this conditional sample separately from prevalence.

## Arms and matched diagnostics

* Plain BM25 + frozen Qwen, unchanged DG-EVAL-03 filter on the same capped
  notes, and the exact DG-EVAL-03 top-three field scan with fallback. Keep
  all three controls. Compare each with the new verifier applied to the
  very same generation. Empty routed notes retain the prior refusal.
* Also run a balanced within-source challenge. Give the same question its
  complete witness and a separate nonempty, on-topic distractor that lacks
  the requested relation. Include distractors with a value of the right
  type. No training on test stimuli. Report both by prose and field. These
  are supplementary stress tests. Never count repeated presentations as
  new independent questions.
* Match 160 Aleph note tokens, the same frozen prompt, greedy 32-token cap,
  batch 12, local BF16 and one call per unique question and visible note.
  Use the operator's existing 6 GiB GPU reservation and 7 GiB RAM cap.
  No model calls for the verifier. Count answer coverage and exact supported
  passes before and after. An answer with no supporting fact never earns
  a task pass. UNKNOWN on an answerable input always fails. Filtering
  cannot erase an originally supported case from its denominator.

## Gates

Hold writer training unless every condition passes. Even a pass warrants
only independent review. Register all cutoffs before seeing confirmation.

1. Primary on originally unsupported plain notes. At least 85% correct
   abstention, 95% Wilson lower bound at least 75%, paired gain at least
   10 percentage points and lower paired bootstrap bound above zero.
   Require at least 80% abstention within each witness type.
2. At least 80% supported task accuracy among directly supported plain
   questions. At most five percentage points lost there versus ungated
   Qwen. Require the same accuracy and loss limits on directly supported
   scan notes. On unsupported scan notes require at least 85% abstention
   with at least ten cases. No unsupported-answer increase on either route.
3. Complete witness accuracy and distractor abstention each at least 90%
   with Wilson lower bound at least 80%. At least 85% for each separately
   on prose. Preserve 95% of baseline complete-witness passes.
4. All inputs paired, source commitments valid, adequate sample sizes,
   all decoding within cap and at least 95% of sources terminating across
   arms. Report all negative or underpowered results.

Use two-sided 95% Wilson intervals for binary rates and 10,000 paired
target-page bootstrap draws for differences. Also group pages connected
through shared retrieval for sensitivity. Provide discordant counts. No
post-confirmation threshold changes, relabeling, retries or sample top-ups.
