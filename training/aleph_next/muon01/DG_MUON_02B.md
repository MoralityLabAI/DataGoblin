# DG-MUON-02B — isolate Muon precision loss

## Decision

Qualify the default five-step schedule with FP32 normalization and FP16
polynomial arithmetic on CUDA. Retain FP32 normalization + BF16 iterations
as a backend-compatible challenger and the original native incumbent as
control. Keep FP16 Polar Express as a secondary candidate: it has higher
mean partial-polar cosine but greater error relative to its own FP64
polynomial. No production optimizer change, TPU spend or migration.

## Source pins and reproduction

- DG-MUON-02A parent e4d3225629ac6ed03d3094bab585d76aadcabc71.
- schedule_probe.py blob fb7fc1853da52a2400474adc5b48d26b8586cf20
  defines coefficients attributed to Prime-RL v0.12.0, upstream commit
  0c846e03b025a65b3c9a62a439f547a48ecc938a.
- precision_probe.py tested blob 056c57d07b6a19a53741734d6be6a780ec8fb88b.
- From root: python training/aleph_next/muon01/precision_probe.py
- Full repository checks: python -m pytest; ruff check .
- Keep generated receipts outside Git (AGENTS.md).

## Design

Four fresh public fixture seeds, five matrix shapes, six spectra, three
scales (1e-4, 1, 1e4): 360 synthetic gradients, including 180 low-rank
fixtures (rank one, rank four, half rank). Construct orthonormal singular
coordinates and singular values in FP64, then supply a canonical FP32
gradient. The analytical FP64 oracle applies each schedule's scalar
quintic to the known singular values, with its own normalization.
No SVD approximation or learned verifier is required for this oracle.
The FP32 input itself has a finite rounding floor relative to construction.

Normalization modes:
- fp32: preserve input, norm, division in FP32.
- cast_bf16_then_fp32: cast raw gradient to BF16, convert to FP32, then normalize.
- bf16: cast raw gradient and normalize in BF16 (native convention).

Iteration modes: FP32 directly; round normalized matrix to native iteration
dtype then iterate in FP32; iterate in native dtype. Native is BF16 except
Step3p5, which uses FP16. This 3x3 design has 16,200 comparisons across
five schedules. A supplementary crossover switches iteration dtype and
includes both round-only and full iteration modes after FP32 normalization
for another 3,600 comparisons. The crossover was added after inspecting
the primary screen, so it is exploratory.

Metrics: relative Frobenius/L2 error to each schedule's own FP64 polynomial,
cosine to the intended partial polar factor, fraction of output squared
norm outside the joint active left/right singular subspace
(1 - ||U_r^T Z V_r||_F^2 / ||Z||_F^2).
Mean per-matrix ratios are equally weighted. Error to the schedule-specific
oracle is a numerical fidelity metric, not proof of optimal update quality.
CPU Torch operations may use higher internal accumulator precision.

## Results

Torch 2.10.0+cpu, one thread. Two final standalone runs took about 8.68 and
8.81 s; all emitted metrics except wall time were exactly equal. 19,800
finite comparisons passed plus standalone self-tests (zero, shape,
finiteness, exact native parity with DG-MUON-02A on three batched shapes
per arm, scalar diagonal oracle). Python compilation passed.

Mean low-rank relative L2 (180 matrices per row; columns use native iteration
dtype unless specified):

| Arm | FP32 norm, FP32 iter | BF16 raw cast, FP32 norm/iter | BF16 norm, FP32 iter | FP32 norm, round then FP32 iter | FP32 norm, native iter | BF16 norm, native iter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Incumbent | 0.000023 | 0.578324 | 0.758500 | 0.583620 | 0.603256 | 0.773891 |
| Default | 0.000020 | 0.431406 | 0.566046 | 0.435585 | 0.441425 | 0.570647 |
| DeepSeek V4 | 0.002623 | 2.425094 | 2.438384 | 2.424585 | 2.430462 | 2.442525 |
| Polar Express | 0.000038 | 0.853484 | 1.139293 | 0.854548 | 0.872111 | 1.150947 |
| Step3p5 | 0.000064 | 1.211607 | 1.455316 | 0.187995 | 0.192525 | 1.455534 |

The small differences between round-only and full low-precision iteration
under FP32 normalization show that input representation is a major source
of the error for these fixtures. BF16 normalization alone versus FP32
normalization after a raw BF16 cast adds a distinct error contribution.
The stages interact; the differences are not an additive causal decomposition.

FP32 normalization, native and alternate iteration dtype:

| Arm | BF16 mean relative L2 | FP16 mean relative L2 | FP16 partial-polar cosine | FP16 outside energy |
| --- | ---: | ---: | ---: | ---: |
| Incumbent | 0.603256 | 0.076757 | 0.981670 | 0.007827 |
| Default | 0.441425 | 0.056192 | 0.980606 | 0.004047 |
| DeepSeek V4 | 2.430462 | 2.171920 | 0.489433 | 0.724223 |
| Polar Express | 0.872111 | 0.115152 | 0.987570 | 0.017714 |
| Step3p5 | 1.230103 | 0.192525 | 0.976609 | 0.045673 |

Default FP16 max low-rank relative L2: 0.102943. Native incumbent
mean outside energy 0.346758, mean cosine 0.780818. Native default mean
outside energy 0.245100. Default FP16 yields a 92.74% descriptive
reduction in mean relative L2 compared with the native incumbent, using
each schedule's own reference; no claim of equivalent updates or better
training convergence. Step3p5 gains 86.77% in error reduction from
changing BF16 input normalization to FP32 while retaining its FP16
iterations. On these fixtures, DeepSeek V4 remains high-error even in FP16.
FP32 normalization + FP32 iteration is an oracle-parity control.

The product of linear coefficients is the derivative of the composed
scalar polynomial at zero: incumbent 484.876, default 492.750, DeepSeek
V4 79262.817, Polar Express 976.265, Step3p5 1828.131. This explains
sensitivity to sufficiently small singular-value perturbations but is
a local derivative, not a global perturbation bound.

## Next gate (DG-MUON-02C)

- Audit exact pinned upstream and incumbent eager functions independently;
  verify baseline parity, including epsilon, transpose and shape behavior.
- Pre-register independent larger gradients and actual spectrum diagnostics
  using a fresh synthetic Aleph-compatible model, no production checkpoint.
  Compare default FP16, default BF16, native incumbent, and optional Polar
  FP16; preserve optimizer state, parameter routing and update scaling.
  Include an FP32 normalization + FP32 iteration control.
- Require finite directions, zero preservation, low-rank mean and worst
  error plus active-energy retention at representative shapes. Measure
  normalized update RMS, actual parameter change and held-out loss in
  matched small training runs with independent seeds.
- CUDA/TPU qualification is a separate authorized capped job. Probe real
  dtype/compiler support, especially FP16 on TorchTPU, measure peak
  memory, synchronized time and host-device traffic. Never silently
  substitute BF16 for FP16. FP32 normalization must occur before any
  irreversible gradient cast in the existing transport path.
- No checkpoint migration or production promotion from this CPU screen.

## Limitations and handoff

Direct Git checkout failed: Could not resolve host: github.com. The local
directory contains only the isolated probe files. Running pytest there
collected zero tests (exit 5), so full repository pytest remains UNRUN.
Ruff executable absent (exit 127). Standalone self-tests and py_compile
PASS. Exact upstream installed optimizer/compiled path and exact incumbent
transpose implementation have not been executed in this environment;
parity above is with the preceding research probe and analytical oracle.
No hardware speed or language-model convergence evidence. No real
checkpoint access, accelerator allocation, or generated run files in Git.
