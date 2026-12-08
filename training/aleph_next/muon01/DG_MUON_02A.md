# DG-MUON-02A — Prime-RL polynomial schedule CPU screen

## Decision

Advance the Prime-RL default five-step polynomial to a small, separately bounded
backend parity and gradient-spectrum qualification. Keep the incumbent production
optimizer and the DG-MUON-02 checkpoint migration plan unchanged. The remaining
schedules are useful diagnostic controls; their low-rank errors merit investigation
before any real continuation. No accelerator allocation, checkpoint access, corpus
access, production pointer mutation, or upstream write occurred.

## Pins and reproduction

- DataGoblin parent: f701ce8330a1f6d9fcd1e8c00640666c71b39673 (PR #310).
- Upstream: https://github.com/PrimeIntellect-ai/prime-rl/blob/0c846e03b025a65b3c9a62a439f547a48ecc938a/src/prime_rl/trainer/optim/muon.py
  (v0.12.0, Apache-2.0; source blob 2765af2357a9413b338de5391b80ee4966d39720).
  The mathematical coefficients are attributed to that release; the probe is a
  standalone implementation, not the distributed optimizer.
- DataGoblin incumbent reference: muon01/probe.py blob
  81b5df2235e83b3efb06f991db2b9cd6877d7ff4.
- Tested schedule_probe.py blob: fb7fc1853da52a2400474adc5b48d26b8586cf20.
  The remote content hash matches the locally executed source.

From the repository root:

    python training/aleph_next/muon01/schedule_probe.py
    python -m pytest
    ruff check .

Keep generated stdout/receipts outside Git, as AGENTS.md requires.

## Experimental design

Five schedules, five small matrix shapes (square and aspect ratios approximating
attention and FFN matrices), three known spectra (flat, geometric decay to 1e-3,
and truncated rank four). Each arm uses the same 15 matrices. The exact analytical
target is the partial polar factor of the prequantization construction, with
FP32 arithmetic in fixture generation. Compare the low-precision direction to
that target by cosine, and also to the same polynomial in FP32 by relative L2.
Input normalization begins in BF16 for all low-precision arms, including Step3p5,
whose polynomial uses FP16. The incumbent uses its own clamped norm convention.
The probe uses batched smaller-Gram GEMMs and is not a byte-for-byte replay of
the incumbent's transpose implementation or the upstream CUDA path.

A separate tiny full-batch linear regression uses three paired seeds
(17, 29, 43), 64 updates each, identical starting weights/data and momentum,
and actual direction RMS normalized to a fixed update magnitude. Decay is
common. This is a direction-only control, not the native update scaling,
a language-model loss, a held-out evaluation or a checkpoint migration.

## Aggregate CPU result

Torch 2.10.0+cpu, one thread, two invocations of the standalone probe passed;
Python compilation passed. No raw run files are committed.

| Arm | Steps | Flat polar cosine | Decay polar cosine | Rank-4 polar cosine | Max relative L2 vs own FP32 | Mean final training MSE | Paired wins vs incumbent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Incumbent | 5 | 0.99994 | 0.95830 | 0.87321 | 0.55798 | 3.662253 | -- |
| Default | 5 | 0.99999 | 0.97004 | 0.88907 | 0.55791 | 3.634071 | 2/3 |
| DeepSeek V4 | 10 | 0.99999 | 0.98173 | 0.41351 | 2.64570 | 3.632862 | 2/3 |
| Polar Express | 5 | 0.99989 | 0.97846 | 0.73763 | 1.00983 | 3.621558 | 2/3 |
| Step3p5 | 6 | 1.00000 | 0.98523 | 0.58206 | 1.60369 | 3.632771 | 2/3 |

75 finite direction comparisons, plus per-arm zero, transpose, batch
independence and fit checks; 15 reported fits. All challengers win two paired
seeds and lose one. Mean training MSE improvement is 0.77% for default and
1.11% for Polar Express; these are descriptive, with three seeds and no
held-out inference. No measured accelerator speedup is claimed. The
default retains five polynomial steps and leads this low-rank diagnostic.
Its max precision error is still substantial; none is production-qualified.

The low-rank result is consistent with BF16 input rounding introducing
small nonzero singular values which aggressive polynomials can magnify.
This experiment does not isolate input quantization from rounding during
iteration, or establish how often such spectra occur in actual Aleph
gradients.

## Next gate

1. Independently compare against the exact pinned upstream function and exact
   incumbent on a matched CPU fixture; isolate FP32 vs BF16 normalization
   and per-iteration rounding, include controlled ranks, scales and spectral
   tails. Repeat on independent fixture seeds with a prespecified error metric.
2. On a separately authorized and hard-capped device session, use the existing
   matrix-probe guards, full representative attention/FFN sizes, synchronized
   timings, peak memory and actual device dtype. Preserve full physical
   placement and one update per unique tensor. FP16 Step3p5 is an optional
   backend-dependent diagnostic, never silently substituted with BF16.
3. Only after exact backend parity and finite checks, compare incumbent/default
   on matched synthetic native-scale updates. No checkpoint migration or
   production promotion without the existing DG-MUON-02 gates and independent
   held-out confirmation.

## Handoff limitations

Full checkout unavailable: direct Git access failed with "Could not resolve
host: github.com". Ruff executable absent. Full repository pytest and Ruff
checks are UNRUN; run both from the operator's checkout before merge.
Standalone self-test and py_compile PASS; hosted CI status must be checked
on the exact head. The research branch was created separately from PR #310
to avoid concurrent edits. No GPU or TPU results, throughput claims, or
convergence conclusions follow from this CPU-only screen.
