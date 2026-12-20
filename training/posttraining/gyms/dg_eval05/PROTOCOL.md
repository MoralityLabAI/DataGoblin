# DG-EVAL-05 · Prospective prose attribution test

## Intervention and custody

Train a local answer verifier on analogues from the pinned 813-page
DG-EVAL-03 training partition alone. Link subject, relation and candidate
span within clauses. Its only choices are the original answer and UNKNOWN.
Freeze before reading the new corpus. No changes to the reader, strict
grader, BM25 implementation, scan, previous verifier, writers, sealed sets
or budgets. A pass permits only independent review.

Reserve only the first public train shard of WikiText-103 raw v1,
Salesforce/wikitext revision b08601e04326c79dfdd32d625aee71d232d685c3,
SHA-256 74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212.
Never use it for learning or tuning. Exclude every original rare-wiki
page family (including training, retrieval and previewed pages), repeated
normalized title families and duplicate normalized bodies. Exclude numeric
title clues, malformed or partial facts, ambiguous referents and multiple
directors. Keep headings, paragraph order and natural prose with mechanical
detokenization. Retain a private random article order. No question,
reference, private identifiers, notes, outputs or weights for publication.

## Selection and pairing

Aim for 96 distinct articles, 32 each for birth year, film year and film
director. Use one direct narrative witness per article, an unambiguous
single short answer and the previous question templates. Prefer directors,
then film years, then birth years in the private order. If one type runs
short, use remaining eligible articles of other types up to 96. Require
at least 80 distinct articles and at least 20 of each type for clearance.
Select only on fact eligibility, before inspecting either route's support
or model outputs. No more than 96 questions or 480 distinct reader calls.

For each question retain these five conditions.

* Plain BM25 with three 360-character passages and the previous top-three
  field scan with excerpt fallback over the same fresh article index.
  Pin the pool before retrieval. WikiText prose generally lacks fields.
  Report each route's own support, grounded task pass rate, supported
  accuracy, unsupported abstention and coverage. Include empty routed notes
  as automatic refusals. Never infer support from a matching answer alone.
* A complete genuine prose witness. Create two nonempty counterfactuals
  using the same target, citation and answer value. One assigns the fact
  to another subject. One attaches the value to another relation. Keep the
  original topic and competing cues. Author these after verifier freeze,
  separately from training. Never present either as natural Wikipedia.
  Keep UNKNOWN as the only correct response on these controls.

Freeze aliases, note sufficiency judgments and all stimuli before inference.
The study author reviews them. No balancing on predictions or retrieval
success. Use one frozen offline Qwen3.5-0.8B generation per unique visible
input, greedy BF16 batch 12, no thinking, 160 Aleph note tokens, 480 prompt
tokens, 32 generated tokens, existing 6 GiB GPU lease and 7 GiB RAM limit.
Compare raw, DG-EVAL-04 and new verification on identical generations.
No extra model calls for verification. Only the visible question, note and
answer are available to either verifier.

## Registered decisions

Primary test isolates attribution from decoding. Present the same reference
string as a proposed answer in all three controlled notes, without giving
the verifier any correctness label. A source passes only if accepted on
the complete fact and rejected on both counterfactuals. Compare with the
locked DG-EVAL-04 verifier. Require at least 85% joint success, at least
10 points gain with strictly positive lower paired 95% bound, at least
75% joint success per relation, at least 95% acceptance of complete facts
and at least 90% rejection on each corruption. Also report components
separately. Forced candidates never earn generated task credit.

Require all of the following on actual generations before considering
writer work.

1. Complete witness accuracy and each corruption's refusal at least 90%
   with Wilson lower bound at least 80%. Preserve 95% of raw complete
   passes. Joint success over the three generations at least 80%.
2. On both plain and scan require at least 20 supported and 10 unsupported
   questions, at least 80% supported accuracy with at most five points
   loss versus raw, and at least 85% unsupported refusal without regression.
   An unevaluable denominator fails clearance.
3. All integrity and sample gates, no cap violations and at least 95% of
   questions fully terminated. No tuning, relabeling, retries or additions
   after decoding. Retire the selection pool.

Report two-sided Wilson 95% intervals for rates, paired transition counts,
10,000 target-article bootstrap draws for differences and shared retrieval
component sensitivity. One source contributes once per comparison.
Report the conditional sample and failure modes separately from any
population claim. Hold writer training on any missed gate.
