# DG-TASTE unified candidate release

The stage-1-to-12 smoke at commit 080e67be18e966068725ec533edbb84157c7eb08
passed 1012 tests (14 skipped) and repository-wide Ruff. The context-safe
turn workflow 46576497063 produced 235 complete requests from 48
interactive parent documents; 506293 reference o200k_base text tokens,
zero oversized parts. The original 48 documents counted 422863 tokens.
Replacing them in the 618716-token smoke gives an arithmetic reconciliation
of 702146 tokens (343 documents), not a measured combined release.

The taste_release assembler consumes trusted source packages and, for
interactive stages, their context-safe segment packages. It recomputes
each shard hash, each exact text token count, and shard totals. It checks
segment-parent identity and manifest binding, contiguous turns and complete
part numbering. If any part is missing, fail the release. If a parent
has an oversized part, quarantine the entire original; do not use the
other parts as an incomplete replacement. Replaced parents never enter
the output mixture. Unsegmented source documents are admitted as candidates
only if they were fitting originally and fit the release cap. Exact
output duplicates are removed. No semantic deduplication, cross-corpus
deduplication, actual chat-template accounting, or authorization to
train on other data is implied.

The complete release requires every stage/level configuration exactly
once, one source revision, and matching generation settings. The output
manifest records parent manifests, source record count, original and
replaced token counts, candidate/quarantine counts by lane, SHA256 for
each output shard, and the exact reference tokenizer metadata.
The segments are structured input/target examples; use a target-only
loss mask for SFT. Stage 09 and stage 12 decision_supervision shards
contain retrospective labels and must not be copied into predecision
policy inputs. Full noninteractive research transcripts remain candidate
pretraining text; this package is not yet a packed tensor dataset.

## Full-difficulty hosted generation

The workflow dg-taste-release.yml runs all 36 stage/level configurations
with 12 stage jobs and at most four concurrent jobs. The PR run requests
two source records per context/level: 864 source rows, including 72
stage-12 streams of length 24 (1728 proof problems). This is a new public
training fixture root, not evaluation. Per-stage generation is capped
at 1200 seconds per level and a 45-minute job limit. The assembler only
runs if all stage jobs succeed; partial artifacts are not a full release.
The manual workflow accepts counts from 1 to 32. Token counts will be
measured by tiktoken 0.12.0/o200k_base; context cap 10000 text tokens.
Actual Aleph tokenizer and model-specific packing are downstream tasks.
No full-scale token volume should be claimed before reading the manifest.

Local reproduction: generate each stage into parts/stage-N/source using
taste_corpus export --profile all --stages N --count 2 --length 24
--encoding o200k_base --max-tokens 10000 with a dedicated train root.
For stages 5-8 generate parts/stage-N/segments with taste_segments
--all-interactive --max-tokens 10000. Then run:

    python -m datagoblin.training_gym.taste_release --parts parts --output runs/taste-full-release --max-tokens 10000 --require-all

Keep the original source artifacts for auditing. Do not mix those
parent transcripts into the replacement corpus.

## First full-difficulty release (measured)

Run 46579311376 succeeded with source commit
d33e8954a2137443a342156bc34d485e0426f665 (PR merge snapshot). Artifact
15455156193 contains 864 source rows, 936 pre-segmentation documents,
288 replaced interactive parents, 3490 fitting research documents
(10936098 reference tokens), 144 fitting decision-supervision documents
(483662 reference tokens), and 33 quarantined parents (389469 tokens).
Total fitting 11419760 o200k_base text tokens. All stages completed.
Stage 07 accounts for 5159854 fitting tokens, so naive token-proportional
sampling heavily favors robust acquisition. No Aleph-tokenizer or packed
position count is claimed.

## Recovery and balancing

taste_recover checks the original release shard hashes, every text count,
and totals. It recovers stage 04 by verifying both normal and stress
policy certificates with the public planner, then factoring the two
requests through the existing exact reconstruction checker. It recovers
stage 12 by replaying the indexed policy over the entire public stream
and comparing every proof and work receipt, including premise-removal
stress proofs. Each proof training example receives only the current
problem and the previous verified certificate memory (capacity 4).
Source labels from stage 12 decision_supervision are unchanged.
No hidden regime, final outcomes, or future proof enters an input.
If any recovery segment remains oversized, the whole source stays
quarantined. The package is a replacement release, not an addition to
the original.

    python -m datagoblin.training_gym.taste_recover --input runs/taste-full-release --output runs/taste-recovered

The sampling.json plan caps the *expected* contribution of any research
stage at 20% of sampled research tokens, retaining small stages and
downweighting larger ones without upsampling. For each parent group,
select the entire group with the stated stage probability, preserving
all fragments together. This is a sampling plan, not an executed
balanced subset. Decision supervision stays in its own lane; no mixing
ratio is assumed. Use --max-stage-share to change the bound. Exact
sample counts and model-token weights need the actual data loader.

A separate CI workflow recovers the existing count-2 artifact. The full
release workflow now requests count 8, with a new public training root
(public-taste-corpus-scale-train-v2), 3456 source rows and 288
24-problem certificate streams (6912 problems). It runs recovery after
assembly. Count 8 is a throughput choice, not a measured final corpus
size. The earlier artifact and new release have different roots but
cross-corpus semantic duplication remains untested. Prefer the larger
complete release after its manifest is available; do not add token
estimates from partial jobs. All outputs remain candidate-only.
