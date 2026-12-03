# DG-RLT-02: adaptive inference repair

Protocol extension of *Hill climbing with frozen Bonsai models*, 3 Dec 2026.
The paper's 9B OOD cohort recovered 10/44 failures by fresh resampling versus
4/44 by full verifier feedback (paired discordance 7:1, exact p=0.0703125).
Its 4B instruction-search planning gain was reproduced by repeating the public
instruction and by replacing three public split-name fields.

## Stage A: paired repair panel

Use the existing seven RLT families and environment-owned verifier. Create a
new private suite (at least 16 worlds per family per split for a pilot; use
independent larger suites for confirmation). The paper's local revision
c35e30d and raw records were unavailable on the remote when drafting this
extension, so this is a new replication using the current generator, not an
exact reproduction. Record operator model hash, server build, context, CPU
threads, external process-tree cap, suite digest, and decoder settings.

Reserve one verified training root per family as a demonstration; exclude it
from router fitting and SFT. Greedy direct and demonstrated first attempts
use seed 17 and 192 output tokens. Retain verified first attempts. On each
demonstrated failure collect:

- fresh: independent resampling of original demonstrated prompt.
- request: generic retry instruction.
- code: retry instruction plus verifier code.
- prior: retry instruction plus failed output.
- feedback: retry instruction plus both.
- repeat: original public instruction repeated in system prompt.
- schema: deterministic copying of the three explicitly public split names.
- stop: keep failed answer.

The six model retry arms use the same temperature (0.7), seed and token cap.
Input token counts differ. All forks run once per failure for diagnostic
coverage; their collection cost is distinct from the simulated deployed
policy cost. Transport failures abort the run; preserve partial logs and
label the cohort incomplete. Never silently count missing replies as wrong
answers. The parser removes complete think blocks, then extracts the first
decodable object; report divergence from the original paper's parser.

Primary scientific contrast: fresh vs feedback on OOD demonstrated failures.
Use exact paired McNemar with discordance counts, family-stratified root
bootstrap, and multiple decoder seeds clustered by root in a later
replication. Also compare request vs code/prior/feedback to isolate anchoring.
Report exact and normalized solves, new/lost solves, per-family rates, and
input/output tokens and time; normalized outcomes apply only the three
public split-name substitutions. The runner reports paired raw records, exact McNemar tests and 20,000
family-stratified bootstrap draws conditional on the observed failure cohort.
Multi-seed clustered inference and family transfer remain follow-up work.

## Stage B: controller

Train-only smoothed conditional action utility table over family and error
code; pooled fallback for unseen categories. Utility = verified success
minus total tokens / 4096; report seconds and calls separately. Price and
shrinkage are protocol defaults. Fit on train roots only, choose among
fixed policies and the learned controller on calibration, require >=0.03
utility improvement over direct, and write the frozen decision before
capturing ordinary/OOD tests. Report all fixed controls as diagnostics.
The replay chooses an action without observing its counterfactual result.
Use root-disjoint suite seeds and eventually genuinely novel task families.
No claim of transfer to novel families from shifted generators alone.

## Stage C: persistent learning (operator run, not implemented here)

The runner exports only train-root independently verified semantic recovery
candidates (direct and example both fail even after schema normalization);
student input is the unaided public prompt. Apply the GDK curation gate.
Create a separate schema-only lane and a matched direct-success SFT control.
For Aleph-400M, hold model initialization, optimizer, tokens, steps and root
counts fixed across baseline, direct SFT, schema SFT, semantic SFT, and
anchored-distillation arms. Evaluate without demonstrations, feedback,
router or repair. A fresh blinded confirmation suite with independent
verifiers must separate structural transfer from schema improvements.
Report confidence intervals across multiple fit seeds; do not claim
persistent gains until weights have been trained and independently tested.

## GDK execution

Use research_loop (diagnostic only) with the allowlisted
`dg_rlt02_capture` recipe on a frozen `rlt_make_suite` output from a prior
looped_modules move. The recipe
reserves 1 GiB for the evaluator; the already-running inference server must
have its own external resource cap. Use an operator-owned loopback /v1
endpoint; no automatic checkpoint download. Start on the CPU 2B, replicate
with 4B and 9B; use different output directories for each checkpoint/seed.
Do not commit generated runs, private suite seeds or model weights.
Fixture tests only validate wiring, not model efficacy.

The [campaign qualification](DG_RLT_02_CAMPAIGN.md) and [evidence ledger](DG_RLT_02_EVIDENCE.json)
record live capture progress, source recovery, resource receipts and remaining confirmation work.
