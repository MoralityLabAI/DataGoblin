# DG-MEM-02: trainable persistent memory over frozen activation packets

Development only; stacked on DG-MEM-01 (#162). Optional PyTorch CPU dependency.
No checkpoint downloaded, no provider calls, no promotion, no edits to Aleph.
The synthetic generator creates correlated entity features and value-bearing
write activations through a fixed random nonlinear mapping. Queries omit
values. Each root contains 12 facts, an overwrite of the first, and queries
for the overwritten, early, latest and unknown entity. Training and
development draws use separate public seeds. Unknown is class 8.

## Mechanism

Project write activations to normalized keys and learned values; project
query activations independently. Learn a sigmoid write gate from the
write activation, current read norm and residual norm. Delta-write once
per valid event. One-pass and three-pass reads share all parameter shapes
and initialization, but the refinement projection is inactive at one pass.
The gate parameters are inactive in ungated arms. The three-pass arm uses
bounded anchored residual refinement. Each arm receives the same training
roots, minibatch plan and 160 AdamW updates per seed. This matches update
count, not FLOPs or active parameters. There is no learned block router,
teacher-logit distillation, BPD implementation, semantic retrieval or
end-to-end LM decoding in this stage.

Rank 32, eight value channels: 1,024 mutable state bytes per root. This
excludes adapter weights, activations, temporary work and persistence
header. Cross entropy supervises exact class labels, never writes the
query labels to memory. Final reports keep all root scores, weight hashes
and zero-state ablations. The public-development pilot is not confirmation.

## Run

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q tests/unit/test_dg_mem02.py
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m datagoblin.training_gym.dg_mem02 --steps 160 --seeds 31 37 --out /tmp/mem02.json

Optional --weights-dir stores NumPy arrays of fitted weights outside git.
The four local tests include gradients, actual updates, packet digest/
identity validation, and subprocess restore of an authenticated state.
HMAC binds a caller-supplied manifest and float32 state. The caller must
use an independent secret of at least 32 bytes and supply a binding with
checkpoint SHA, tokenizer SHA, adapter SHA, schedule, tap, namespace and
schema identity. Atomic replacement and file fsync are implemented;
directory fsync, encryption, anti-rollback, concurrency, key management,
deletion policy and production service isolation remain outside this
prototype. The separate-process test restores tensor bytes, not a whole
live language-model server.

## Operator checkpoint handoff

Use the existing hard resource cap and a separate worktree for the CPU
engine PR #129, pinned at 7017ba397f8f4ab04581fb4023a23094f35fcb09
or explicitly requalified successor. Do not interrupt the pretrain.
Load an operator-provided immutable checkpoint using AlephCPU.load with
verified SHA-256 and backend="torch"; verify tokenizer and engine digests.
Freeze the backbone. In the reference path, the normalized final hidden
state is computed as rms(x, model.norm) immediately before the tied
embedding output projection. Since rms directly accesses norm.weight,
a forward hook on the norm module will not capture this tap. Use an
explicit reference replay of embed, rotary_table, and model.make_schedule
with model.blocks[p], then rms; verify reconstructed logits against
model.reference before exporting features. Use the last token of each
separately encoded public fact or query. A fact packet includes its value;
a query packet must exclude both the value and earlier conversation
history. No cache or hidden state carries between independent inputs.
Record schedule, tap, precision and checkpoint identities. This extraction
procedure is a handoff, not a tested real-weight exporter.

Export independent TRAIN and development NPZ files, with exactly:
identity (scalar string binding checkpoint, tokenizer, engine, schedule,
tap and episode contract), roots (unique integer vector), writes
(float32 [roots, events, width]), valid (float32 0/1 [roots, events]),
queries (float32 [roots, questions, width]), targets (int64
[roots, questions], 0..7 facts and 8 unknown). Use globally unique
root IDs and stewarded splits. The loader checks identity, complete
file digest, shape, dtype, finite data, archive size and disjoint root IDs;
the operator remains responsible for verifying the origin, split lineage,
absence of leakage and truth labels. Use only trusted operator-generated
packets. Store transient features outside git. No model weights or
hidden evaluation roots should enter a commit.

    python -m datagoblin.training_gym.dg_mem02 --identity "$IDENTITY" \
      --train-packet "$TRAIN" --train-sha "$TRAIN_SHA" \
      --dev-packet "$DEV" --dev-sha "$DEV_SHA" \
      --steps 160 --seeds 31 37 41 43 --out /private/mem02.json

Report all failures, calibration, root-level confidence and overwrite/
early/latest/unknown breakdown. A 2,048-wide activation packet can
require materially more RAM than the fixture; profile before running.
Stage C must include a matched full-context frozen-model baseline,
semantic retrieval with equal bytes/information, actual output-token
distillation and exact answer decoding, MOLT freshness and Storyworld
downstream verified decisions. Do not promote a synthetic winner.

## Next experiment

Compare direct delta against a residual gate centered at eta=1 and
regularized against collapse. Track gate histograms by time, gradient
norms, value/key norm and spectral interference. Freeze the initial
proposal and test fresh roots with eight matched seeds; no seed dropping.
Before adding loops, test anchored refinement with a compute-matched
ungated one-pass reinvestment arm.
