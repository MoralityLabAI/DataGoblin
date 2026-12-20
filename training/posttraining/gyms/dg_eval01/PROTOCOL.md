# DG-EVAL-01 · Analysis plan

The historical aggregates and the four logged sample verdicts per arm are already known.
This registration precedes the new crossed decoding, analysis of token scores, blinded
audit and intervention. Neither the old selection split nor an already scored holdout
is fresh confirmation.

## Comparisons

* Reconstruct DISTILLFALL-OVERNIGHT-ALEPH-SFT-01. The primary descriptive contrast is
  step 58 minus frozen (largest reported SmolData gain). Also report steps 14 and 32,
  plain top-k and the historical step-14 selection. Use the original answer checker.
  Never reassign a CPU or CUDA prediction to a missing TPU cell. Bound the possible
  paired counts conditional on the known prefix and marginals.
* Analyze completed Dory outputs separately, using their stored verdicts. Consume no
  raw held-out split and make no new requests against it. Derive page families from
  verified section prefixes. A source hit is a logged answer-containing excerpt on
  the correct page, not proof that a compressed note entails an answer.
* Recompute supervised loss for the fixed dev prefixes only. Count shifted unmasked
  tokens once, including supervised stops. Assign each to one exclusive span. The
  low-consequence proxy is punctuation/template/format plus termination, and we
  separately report tokens already predictable at frozen probability >= .9.
  Call the concentration hypothesis supported only if the intersection accounts
  for more than half the **net** loss reduction with a positive lower 95% bound
  on its excess over half. This proxy cannot prove causal irrelevance.
* Re-decode dev independently. Cross frozen and final notes with frozen and
  final short-answer readers, holding prompts, 160/32 token caps and greedy policy
  fixed. The historical answerer never changed. This cross tests a hypothetical
  reader change. Original query and BM25 evidence are fixed by construction.
  Record A, B, C, D and C-A, B-A, D-C-B+A. Use the two remaining writers with
  frozen reader for the checkpoint series. Evaluate plain excerpts too.
  Compare answer-string survival and reader errors before attributing effects.
  Report earliest observed decision differences with margins without claiming
  that the first differing token caused the outcome.
* Keep the new dev audit blind to arm, identity, historical verdict and pair order.
  Randomize sides, repeat reversed, score answers separately. Accept an unambiguous
  direct equivalent with correct units and qualifiers. Reject nonanswers, conflicting
  alternatives, false substring hits, unsupported guesses and wrong specificity.
  Flag aliases, additional claims and partially correct answers for independent
  evidence-based review. Unresolved cases block promotion. Never patch old grades.
* Report question-weighted deltas with whole-page paired bootstrap percentile
  intervals (95%, 10,000 draws) conditional on these checkpoints. Resample source
  datasets for SmolData. Treat very few pages and sparse flips as weak evidence.
  No inference across training seeds. Do not pool tasks, graders or readers.
* Test prospective signs at steps 32 and 58 versus the previous checkpoint using
  lower aggregate and answer NLL, higher answer margins, higher evidence survival
  and lower calibration error. Compare to frozen-reader success on distinct
  pages. Ties abstain. Report coverage and misses, no fitted model on four points.
  Freeze the first 40 local ARC-Challenge items (four-way where applicable) as
  unrelated retention via forced label choice. Report choice accuracy, not free response.

## Selection and intervention

The decision unit is **one** prespecified comparison on new data. Require positive
lower 95% paired task difference, observed lift >= 5 percentage points, retention
lower bound >= -2 points, no unresolved grader issue and at least 20 independent
clusters on each endpoint. Do not promote on tiny or degenerate evidence of gains.
These are study choices. Frontier membership alone has no promotion authority.
Use independently frozen evidence, labels, grader and registered thresholds.
All other analyses are descriptive. Log failed gates.

Only if the diagnosis supports evidence attrition, test one training-only repair
to the evidence policy. Match supervised exposures, work and decoding. Compare
with an unweighted control and the strongest existing plain-excerpt recipe.
Reserve the unused Wiki dev suffix excluding **every** page represented in the
first 36 for one prospective diagnostic. Its sources are separate but it is
development data and cannot authorize production promotion. Do not train on
evaluation outputs or use fresh sealed roots. Register exact intervention and
comparisons before generating suffix results. No paid calls or production changes.
