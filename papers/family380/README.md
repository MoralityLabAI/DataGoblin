# Family 380 certificate-oriented reasoning data

Canonical executable suite: [EvalMath family 380 branch](https://github.com/MoralityLabAI/EvalMath/tree/research/family380-certificate-first-20261129/gyms/Family380). Use its exact verifier as environment-owned truth. No protected roots or model rollouts have been used.

## Sources and scope

- [Kalai, 2026-11-28](https://gilkalai.wordpress.com/2026/11/28/the-polynomial-hirsch-conjecture-is-false-and-other-big-news-on-linear-programming/)
- [OpenAI LP manuscript and source](https://github.com/openai/math/tree/main/preprints/Strongly-polynomial-linear-programming-November-24-2026)
- [Extremal prices theorem and proof overview](https://github.com/openai/math/blob/main/preprints/Strongly-polynomial-linear-programming-November-24-2026/build/overview.tex)
- [OpenAI Hirsch manuscript and source](https://github.com/openai/math/tree/main/preprints/Superpolynomial-graph-diameter-of-simple-polytopes-November-24-2026)
- [Lean formalization scope/comparators](https://github.com/openai/math/blob/main/lean/docs/380.md)

The upstream rational RAM formalization covers feasibility and optimization certificates, polynomial instruction count and polynomial intermediate bit lengths. The paper also claims real-coefficient LP and convex QP, deterministic mean-payoff games in strongly polynomial time, and rational stochastic games in polynomial bit time. The latter extensions are not listed as formalized in the scope document. Hirsch is formalized for bounded simple rational polytopes, including low-dimensional face moves and objective-gap-separated vertices. A long path under one pivot rule does not establish a large graph diameter. A strongly polynomial algorithm need not be a practically fast solver. We reviewed statements/scope and selected proof primitives, not the entire upstream proof or a Lean replay.

Curriculum (no model-generated data committed): HIRSCH-01 path versus global certificate and counterexamples; COMP-LP-01 positive row scaling, primal/dual transport, arithmetic non-preservation; EXTREMAL-01 query/answer traces with adversarial legal labels; FIXPOINT-01 exact bracket and residual certificate; STOCH-GAME-01 rational Bellman policy certificates, including forged negative examples. Train public fixtures only; retain immutable world lineage, solver version, exact answer and verifier status. Split by underlying generator/world family before augmentation; never use evaluation roots for distillation. Use separate proposer reasoning and environment-verifier receipt; accept only verified answers. For research rollouts, require choice rationale, failed hypotheses, exact verification and explicit uncertainty; reward certificate-valid completion and debit calls/tokens/bit cost.

Post-training arms: direct answer, teacher verified trace, compressed certificate trace, and adversarial repair under matched tokens. Report verifier acceptance, transfer to new world families, calibration and cost. Register root-level preflight before any causal claim. No generated corpus, paid calls, weights or hidden seeds in this PR. Local source-only Node reference exists upstream; adapt into the existing GDK recipe rather than a parallel hillclimb driver. Repository-wide pytest/ruff not run from this connector environment.

## Public curriculum export

The EvalMath PR now includes two deterministic source-only exporters. In a checkout of its research branch run:

```sh
node gyms/Family380/extended.mjs --jsonl > family380-public.jsonl
node gyms/Family380/extremal_public.mjs --jsonl >> family380-public.jsonl
```

Expected 101 public-only packets (82 broad certificate tasks after source deduplication + 19 two-coordinate extremal transcript-prefix tasks). Includes 32 cyclic discounted stochastic games, 32 coupled affine fixed points, exact row/cube exercises, 11 minimax query decisions and eight terminal extremal certificates from the two-coordinate family. The data is a starter corpus, not a new benchmark or 101 independent worlds. Do not count the 19 prefixes as independent roots; group by shared generator and underlying world. Preserve rational values as strings; keep input, answer, explanation and verifier provenance separate. Run both exporters, check JSONL uniqueness and verification, then import through existing public-data curation. No generated JSONL is committed, no paid model calls. The final deduplication needs CLI replay before ingestion.


## EXTREMAL-14 resource-allocation distillation

EvalMath PR #122 `gyms/Family380/frontier_control.mjs --jsonl` now exports 72 public training packets from 24 workload roots, three correlated epochs each, with exact costs for all four candidate frontier actions and an environment-owned least-current-batch-cost label. Public input: current transcript, requested focus queries, cache receipt, size/node limits, observable features. Candidate receipts preserve correctness, logical operations, serialization cost, failed builds and fallback. Never include explicit environment hypothesis sets or the separate public development seeds. A per-batch minimum is not a globally optimal future policy. All 72 inputs unique, all 288 candidate action labels exact. Import via existing public-data curation; keep root grouping and do not count epochs as independent. No generated JSONL committed here. Native CLI replay pending. The fitted cost model is a symbolic pilot, not student-model efficacy; fixed transport beats it at 4096-byte cap.


## EXTREMAL-15 admission curriculum direction

EvalMath PR #122 adds a public cap-conditioned controller with exact current-batch action-cost and serialized-size training labels (288 training states, 1152 action costs and 576 size labels across four caps). Training sources and fresh development roots are distinct. The hard byte lower bound and actual complete frontier admission provide verifier-owned labels; learned estimates are advisory. A future curriculum export should include training-only construction success, exact byte bounds, candidate costs and action alternatives, grouped by root and cap. No new JSONL export for these 288 states is yet implemented; the existing 72-packet EXTREMAL-14 exporter is unchanged. Avoid teaching current-batch minima as optimal long-horizon policies.


## EXTREMAL-16 finite-horizon curriculum

EvalMath PR #122 `node gyms/Family380/frontier_horizon.mjs --jsonl` exports 931 unique public training packets from 24 roots across four cache caps. Each packet contains current public state, action menu, exact immediate action costs, clairvoyant realized-trajectory cost-to-go labels, ties and verifier/cap checks. 3724 action-cost pairs, all verified. Group by world_id across epochs/caps. Exclude the separate 12 public development roots. These labels use future information offline, so should not be represented as online certainty or globally Bayes-optimal decisions. The matched horizon regressor loses to immediate fit overall (223938 vs 190649 proxy work), despite a modest exact teacher advantage over myopic. The negative result is useful for research judgment and for a follow-up advantage-target curriculum. No generated JSONL committed; source exporter and CI assertions supplied.


## EXTREMAL-17 advantage-centered public distillation

EvalMath #122 `node gyms/Family380/frontier_advantage.mjs --jsonl` exports 936 unique training-only inputs, 24 new workload roots grouped across four caps and three epochs. Contains 3744 action-cost pairs, exact regret Q-min Q, denominator 1+min Q for relative regret, six signed pairwise gaps, ties and exact cap/classification checks. Do not export the 16 public development roots. The offline teacher sees the realized future, student does not; this is a realized trajectory label. Relative/signed-pair targets do not materially improve over raw Q regression in the matched public pilot, and common centered-log target is an algebraic null for shared ridge fitting. Saturated cap features provide a conditional invariance control. Preserve negative results and root grouping; source exporter added, native CI assertions pending for this pass.


## EXTREMAL-18 gated horizon training export

EvalMath #122 `node gyms/Family380/frontier_gated_horizon.mjs --jsonl` emits 934 unique training-only packets from 24 public roots across four caps; 3736 exact action-cost pairs, 1868 actual candidate byte labels, sound lower bounds, admitted/rejected outcomes and exact certificate/cap checks. Group all epochs/caps by world_id. Offline Q labels use realized future; actual size estimates are advisory. Retain the negative result: lazy gating lowers rejected constructions but the strongest fixed policy wins both raw aggregate and overhead-inclusive proxy. No public development roots exported, no generated corpus committed. Native CLI assertion workflow added; source replay verified.


## EXTREMAL-19 compact representation result

EvalMath #122 provides a self-contained canonical binary frontier encoding and exact incremental size accounting. In public finite development fixtures, 98 distinct receipts compress 73424 -> 3749 bytes; all 25344 selected policy classifications verify. This changes resource constraints substantially: binary transport fits the entire tested 128-byte retained cap, so the prior JSON-size prediction labels are encoding-specific and must not be treated as byte labels for the compact format. No new generated training packets in this pass. Future resource-action exports should name encoding/version and charge codec/lookup work separately. Preserve exact witness checks and the prior negative learned admission results. Native timing harness added; no measured performance claim.


## EXTREMAL-20 executable packed memory reference

EvalMath #122 now includes direct sparse witness lookup using the existing F3/v1 binary encoding, with exact prefix validation, suffix witness checks, and safe-integer Number/BigInt dispatch. 3527 exact reference lookup cases and 25344 matched policy classifications pass; transport avoids expanded record decodes, repair still expands prior solver state. No new training packets in this pass. Prior native codec microbenchmark is completed but does not establish robust speedup (binary median wall lower and process CPU higher than pointwise; unrestricted JSON transport faster). The new packed timing harness remains pending. Future labels for resource allocation should distinguish retained payload bytes, transient workspace, actual lookup cost and repair expansion.


## EXTREMAL-21 packed selective repair reference

EvalMath #122 adds exact same-scope packed incremental repair, preserving raw clean witness rows and expanding only dirty surviving seeds. 771 byte/status parity tests, 576 matched epochs, 25344 exact classifications. No new training corpus in this pass. Prior native streaming lookup is slower than expanded execution on the public repeated-lookup workload (74.80 vs 31.91ms median); avoid treating a smaller retained encoding as a guarantee of lower compute cost. New repair timing harness pending. Future cost labels should include decoding/validation and scope-change costs, and keep serialized cap distinct from process memory.


## EXTREMAL-22 transient execution reference

EvalMath #122 adds sparse typed execution indices and lazy exact suffix-validity memoization on immutable history views. 38016 matched policy decisions exact, repeated audit actual suffix checks 8176 -> 489, logical counts and retained bytes unchanged. At cap128 transport peak retained 42 bytes, peak typed index 120 bytes (other transient allocations excluded). Previous native repair-only benchmark favors expanded execution (89.34 vs 92.74ms median wall). New timing pending. No new generated curriculum; resource labels must distinguish serialized memory, transient index workspace, actual memoized work and logical reference costs.


## EXTREMAL-23 prepared expanded execution control

EvalMath #122 adds a prepared expanded exact view with optional suffix memo. 25344 matched policy classifications, unchanged retained bytes and logical work; audit suffix scans 8408 -> 515. Transport cap128 prepared/sparse memo each 188 checks vs 842 no memo. Native prior indexed result favors expanded execution despite fewer scans; new matched representation benchmark pending. No new corpus. Resource labels should distinguish preparation, actual suffix reuse, execution representation and transient workspace.
