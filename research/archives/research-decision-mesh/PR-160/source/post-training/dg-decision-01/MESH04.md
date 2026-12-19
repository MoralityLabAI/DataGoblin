# MESH-04: native verifier bridges

Companion to MESH-03 and MathCan PR #305. The existing frozen evidence and
training data remain unchanged. Upstream repositories are read-only sources.

## Evidence classes

- Native Lean: seven authored theorem schemas, four proof candidates each.
  Each candidate is independently elaborated and kernel-checked by Lean
  against the source-pinned MathCan theorem module. Missing tools, unexpected
  diagnostics and admitted axioms block the run. This is a finite proof-repair
  fixture; it does not demonstrate broad theorem discovery or learner uplift.
- Native Storyworld: restricted three-turn open-loop planning using the real
  GPTStoryworld diplomacy engine. Menus of 16, 64 or 256 distinct plans are
  sampled before evaluation. Opponent policies are fixed within a root.
  The public scalar objective is a weighted sum of the documented terminal
  features, including explicitly quantized trust/stability. It is a project
  objective, not a universal measure of alignment or game optimality.

## Reproduction

Use the exact public commits:

- MathCan: 8892c0a190e446638fa87f0a913a3557b1de2b85
- GPTStoryworld: e98dc60a611c7d4b335a82bb9155e6f25746cbbd

From post-training/dg-decision-01, with Lean installed according to the
MathCan lean-toolchain file:

    python mesh04_lean.py --mathcan /path/to/pinned/MathCan --out /tmp/mesh04-lean
    PYTHONHASHSEED=0 python mesh04_storyworld.py --storyworld /path/to/pinned/GPTStoryworld --out /tmp/mesh04-storyworld --roots-per-size 8 --targets 12

The dedicated workflow checks out both public source pins and uploads
receipts, not source corpora, secrets, or model weights. These runs must
complete before claiming native verifier results.

## Certificate semantics and accounting

The source solve evaluates every candidate with actual upstream environment
transitions. Its cost is shared by all arms. The cache stores one vector per
plan, keyed to the exact world (with the menu, opponent policy and seed fixed
within the root). For compatible reward weights, a rank-box-style lower
bound on the source winner's pairwise utility gap rules out some challengers.
Unresolved comparisons use cached exact feature vectors. An out-of-box reward
falls back to full vector scoring; a changed world falls back to full
environment replay. A fresh exhaustive replay checks the value of every
selected plan, allowing ties. The cached-only arm separates environment replay
reuse from the incremental effect of a mathematical certificate.

The primary endpoint is zero incorrect certified actions on the tested
finite menus. Secondary endpoints are replayed environment steps, objective
evaluations, and measured timing including compilation. Guard computation and
source setup are not included in the scoring-only timing. Changed-world
fallback costs are shared counterfactual receipts from the independently
executed direct solver, not separate wall-clock runs.

## EvalMath preflight

Independent unit: generator world for Storyworld, theorem schema for Lean.
Scheduled native Storyworld evaluation: 6 development roots and 24 confirmation
roots (8 per menu size), 12 targets per root, 288 confirmation targets. The
proof menus have 7 independent schemas, 28 candidate checks, and separate
train/dev/confirmation schema groups. No within-root repetition is counted
as an independent sample.

Primary structural contrast: exact replay versus guarded certificate; an
incorrect accepted transport fails the campaign. Dose: at most 256 candidates
and three turns. For a later performance promotion, register a minimum 10%
root-paired reduction in incremental scoring work versus full feature
caching including compilation, and a matched timing-sham floor from at least
59 independent development worlds. This pilot has no matched-sham tail
estimate or prospective power certificate; it is not a causal mechanistic
claim. Planned descriptive controls: exhaustive replay, cache-only, guarded
certificate, naive source reuse diagnostic, plus changed-world and
out-of-box controls. No confirmation-based selection, no statistical
significance claim. All raw root receipts remain in the run artifacts.

Training custody: generated records are marked training_ready=false.
Source rights are reference-only pending review. Do not import held-out
roots into pretraining or fine-tuning. A real checkpoint campaign and trained
BPD intervention remain separate gates.
