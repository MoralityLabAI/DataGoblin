# AFG-04: draft depth, readout and initialization for native drafting (registered, not run)

Prospective follow-up to AFG-03 (RTX 5080, actual native 10M checkpoint;
see the AFG-03 result in the README). The verifier is the same frozen
native target, bit-identical weights and the same 24-visit word; nothing
here trains or edits it. Serial decoding stays an eligible fallback.

## Why the draft depth is the first question

A draft call runs the 14-visit word `0, 1..10, 11, 12, 13` over k+1
positions; a verifier call runs the 24-visit target word over k+1
positions. At batch one on the 5080 each call is bound by reading the
block weights, so wall time tracks visits per call far more than token
positions. One speculative round therefore costs about 14 + 24 = 38
visit-reads and emits 1 + a tokens (a = accepted draft tokens); serial
costs 24 per token. Break-even needs a > 38/24 - 1 = 0.583 accepted
tokens per round before any controller cost, and a full k = 4 acceptance
gives at most 5 x 24 / 38 = 3.16x. A drafter with d visits breaks even at
a > d/24. Shallower drafters lower the bar; the question is how much
acceptance they keep.

## Arms (one matched comparison)

All arms share the AFG-03 token panel or a fresh panel built by the same
builder and split rule, the AFG-03 teacher streams (exact cached/cold
greedy agreement), 64 updates, batch one, the same mask/LoRA seed and the
same (prefix, cut) draw sequence, rank four, CAL-selected k in {1, 2, 4}
and three measured repeats.

Draft schedules (visits read, KV source per visit as in AFG-03):

| arm | draft word | visits |
|---|---|---|
| D14 (AFG-03 control) | 0, 1..10, 11, 12, 13 | 14 |
| D8 | 0, 1..5, 11, 13 | 8 |
| D6 | 0, 1..4, 13 | 6 |
| D2 | 0, 13 | 2 |

Intermediate readout arms: run 0 then the first-pass core to visit j
(j = 5 or 10), then the answer block 13 and the tied head through the
final norm, with first-pass KV. Report each j separately.

Initialization arms (each on D14 and on the best shallow schedule by
CAL):

- Zero-B LoRA with seeded A (AFG-03 control).
- BPD-guided: rank-four Q/V/O factors from the leading Behavioral
  Parameter Decomposition components (MoralityLabAI/BPD) of each shared
  core block, ranked by attributed effect on next-token logits over the
  train teacher streams only, scaled to the control's initial update norm.
- Matched-norm random orthogonal factors (control for "any nonzero start").

Mask-block objectives (each on the best schedule x initialization by CAL):

- Cross-entropy on the k target tokens from mask positions (control).
- Survival-weighted cross-entropy, weights 1, 1/2, 1/4, 1/8 by position.
- Distribution matching: KL to the frozen target's full next-token
  distribution at each teacher-forced position.
- Teacher-forced block: mask position j sees teacher tokens before j
  (parallel teacher forcing) instead of pure masks.

## Measurements and decision rule

Same receipts as AFG-03: actual development tokens/s and speedup over
serial (median of three, all three must agree on IDs and work), accepted
prefix survival by draft position, tokens per verifier call, draft and
verifier block-token visits, peak allocated/reserved VRAM, peak host RAM,
teacher-cache transfer bytes and seconds, training and decoding time,
exact greedy mismatches (must be zero) and the CAL-selected policy.

Primary endpoint: development tokens/s relative to serial at the
CAL-selected length, on the RTX 5080 at the precision that passed AFG-03
qualification. An arm repays its draft only if every one of its three
measured repeats beats the serial median by more than 5 percent. Report
every arm, including the ones that lose to serial and to suffix
repetition. The 10M checkpoint is close to unigram noise; repeat the
comparison on a later, more competent native checkpoint before drawing
conclusions about language drafting.

## Amendment after the AFG-03 result (before any AFG-04 run)

AFG-03 on the 5080 ([report](receipts/afg03_5080_20261128/REPORT.md)):
BF16 failed exact parity, FP32 passed; both rank-four fits diverged at
lr 0.01 (mean loss of the first eight vs last eight updates rose 4.69 →
9.56 and 5.64 → 7.21); trained drafters ran at 0.66x and 0.63x serial
while their untrained controls ran at 1.11x and 0.99x and suffix
repetition at 2.08x. A post-hoc fit put a 14-visit draft call at 65.1 ms
against 78.6 ms for a 24-visit verifier call (break-even 0.83 accepted
tokens per round). Changes to the comparison above:

- Precision: FP32 cells. BF16 only as a separate, separately reported cell.
- Optimizer: AdamW lr 1e-3 for every arm (the AFG-03 lr 0.01 kept as one
  replication arm on D14), per-update loss recorded. An arm whose mean
  loss over its last eight updates is not below its first eight is
  reported as a failed fit and still evaluated.
- Every schedule and readout arm gets its own untrained (zero-B) control.
- Draft-call cost is measured directly for each schedule: 64 draft calls
  on CAL prefixes, synchronized, outside decode timing, with the implied
  break-even acceptance per round. The post-hoc AFG-03 fit is not reused.
- Target: the native 10M checkpoint is the engineering target; its greedy
  output is a single repeated token. The same arms are repeated on the
  next native checkpoint with a lower training loss before any statement
  about language drafting.
- Run as up to three FP32 cells (schedules and readouts; initializations;
  objectives), each under the AFG-03 thermal gate, watchdog and a 3,600 s
  cap; AFG-03's FP32 cell took 540 s for two trained arms.

## Bounds

RTX 5080 only, no paid compute: 10 GiB PyTorch allocator cap, at least
10.5 GiB free VRAM at start under a vramorama lease, 12 GiB process-tree
RAM, 256 MiB host teacher KV bank, two CPU threads, external watchdog for
RAM, VRAM, shared (WDDM) GPU memory, temperature and wall time, 1,800 s
initial wall cap per cell. Keep the checkpoint and panel local.

## Amendment 2 (2026-11-28, before any AFG-04 run): executed design

This section supersedes the arm tables above; they stay as the record of
what was registered first. Implementation: `afg04_lib.py`,
`afg04_depth.py` (cells A and B), `afg04_panel.py`, `afg04_local.py`.

**Panel.** 48 source documents, 12 per category (general prose, Python
standard-library code, worked mathematics, protocol text). Documents 1–8
reproduce the AFG-03 windows exactly (same groups and seeds); 9–12 are
new. Per category: 1–4 train, 5–6 CAL, 7–9 development, 10–12 **sealed
test**; two windows per document: 32 train, 16 CAL, 24 development rows,
24 sealed rows. The sealed rows live in a separate file that no runner
reads; the open panel carries only their root and group digests, and the
runner rejects any open row whose root or group matches one.

**Target and precision.** Native 10M checkpoint, FP32 dense compute
(BF16 failed exact parity in AFG-03), TF32 off. Before anything else:
the AFG-01 cache qualification on two CAL prompts, the instrumented
append bit-exact against `Decoder.append`, and the generalized draft
bit-exact against `Decoder.draft` for the 14-visit word in both KV
modes. Teacher streams: 8 greedy tokens per prompt with cached/cold
exact parity; all three host KV banks together within 256 MiB.

**Readout depths.** Answer-block readout schedules of 2, 4, 6, 8, 12 and
14 visits: `0,13`; `0,1,2,13`; `0,1..4,13`; `0,1..6,13`; `0,1..10,13`;
`0,1..10,11,12,13` (AFG-03's word). Core visits read second-pass K/V
("deep"); every native block appears at most once. Depth 2 has no core
block and trains only the mask vector.

**Cell A (learning rate x depth).** Identity-compatible start (seeded
mask and A, zero B) at every depth and every learning rate in {1e-5,
3e-5, 1e-4, 3e-4, 1e-3}: AdamW, gradient clipping at 1.0, 64 updates,
batch one, the AFG-03 (prefix, cut) draw sequence, loss and pre-clip
gradient norm logged at every update. Held-out measurement on every
legal CAL cut at updates 0, 32 and 64: mean accepted prefix (k = 4,
teacher-forced against the verified stream, which equals verified
acceptance for that round), survival by position and cross-entropy. A
fit is flagged failed when its mean loss over the last min(8, n/2)
updates is not below the first. Per depth, the selected learning rate
maximizes final held-out mean acceptance (ties: lower rate).

Decoded policies: serial; suffix repetition; per depth the untrained
drafter and the trained drafter at its selected rate (fixed-depth
drafting controls). CAL picks k in {1, 2, 4} per policy by the AFG-03
tariff rule and the overall CAL policy by tariff. Development: one CAL
warm-up, three timed repeats with per-row synchronized timing, identical
IDs and work required. Also: synchronized per-call costs (verifier by
width, each draft schedule by k, cache crop), a router dataset (every
legal cut of every train/CAL/dev stream: decode-time features and each
drafter's verified acceptance at k = 4) for AFG-05, and a profiled
decode of serial, repetition and the trained 2/6/14-visit drafters on
two CAL prompts with labelled regions: embedding, prelude visit, core
pass 1, core pass 2, coda, head, cache concatenation, validation, crop,
draft and host decisions; per region CPU and device time, kernel
launches, launch-API time and host synchronizations.

**Cell B (initialization x depth).** At each depth's cell-A rate:
identity-compatible, random (Gaussian A and B), SVD (top-r singular
directions of each frozen Q/V/O) and BPD-guided (the r singular
components of W with the largest first-order effect on the draft loss,
|u_c^T G v_c| with G = dL/dW over 32 train cuts, signed for descent).
Random, SVD and BPD starts share ||delta W||_F = 0.01 ||W||_F per module.
Held-out measurement as in cell A. Decoded: serial, repetition, and at
depth 14 plus the CAL-best trained depth other than 14, the untrained
drafter and all four initializations. Cell B also runs the AFG-07
quality baseline.

**Statistics.** Development speedup over serial (ratio of summed
median-over-repeat row walls), tokens per ms, accepted per drafted token
and tokens per verifier call, and held-out acceptance per fit, each with
a 95% percentile interval from 10,000 resamples of source-document
groups (12 development documents, 8 CAL documents).

**Bounds.** One 11 GiB vramorama lease, guard 300 s, pause exit 75,
three restarts; per cell an external watchdog (3,600 s wall, 12 GiB
process-tree RAM, 1 GiB available floor, 10.5 GiB free VRAM at start,
11.5 GiB dedicated and 1 GiB shared GPU memory, 95 C) and a 3,540 s
runner deadline; the AFG-03 thermal gate between bounded operations;
10 GiB allocator cap; two CPU threads; failure receipts.
