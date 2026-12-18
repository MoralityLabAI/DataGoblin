# DG-MUON-02C — larger matrices, shared-core training and RMS crossover

## Decision

Advance default FP32 host normalization + FP16 iterations to a separately
authorized, bounded CUDA matrix qualification. Keep default BF16 as a TPU
compatibility candidate; preserve the incumbent and production checkpoint.
Calibrate update magnitude before interpreting a convergence advantage.

## Reproduction and provenance

Parent b98638365461c9be967326c42cb51cc0c65671ce (DG-MUON-02B).
Upstream mathematical coefficient pin:
https://github.com/PrimeIntellect-ai/prime-rl/blob/0c846e03b025a65b3c9a62a439f547a48ecc938a/src/prime_rl/trainer/optim/muon.py
Dependencies: schedule_probe.py blob fb7fc1853da52a2400474adc5b48d26b8586cf20,
precision_probe.py blob 056c57d07b6a19a53741734d6be6a780ec8fb88b.
Tested shared_core_probe.py blob 32185baeb25cafcbc7c4e967fa0ad67676045bb8;
update_rms_ablation.py blob a2e0f3403ac5f707458d5cfa4192395eee424b63.

From repository root, CPU-only:
    python training/aleph_next/muon01/shared_core_probe.py
    python training/aleph_next/muon01/update_rms_ablation.py
    python -m py_compile training/aleph_next/muon01/shared_core_probe.py training/aleph_next/muon01/update_rms_ablation.py
    python -m pytest
    ruff check .

Torch 2.10.0+cpu, one thread, deterministic algorithms enabled. Main
run completed in 106.71 s; crossover 23.35 s. No generated runs committed,
in accordance with AGENTS.md. No real weights, corpus, accelerator or
production pointers accessed. Zero accelerator CU spent.

## Matrix screen

84 new synthetic gradients (3 public seeds, 7 shapes, 4 spectra), with
shapes through 1152x256 and transpose. 504 finite comparisons across six
arms against their schedule-specific analytical FP64 polynomial reference.
All at unit maximum singular value. 42 low-rank matrices per arm.
Relative L2 measures numerical fidelity to each schedule's oracle, not
equivalence of update direction across schedules. All standalone checks
passed (zero, finiteness, shape, input dtype guard, element count,
bounded parity with DG-MUON-02B). The incumbent formula is reproduced
eagerly; this does not exercise the installed upstream or compiled device path.

| Arm | Mean low-rank error | Max low-rank error | Low-rank outside energy | Mean full-rank error |
| --- | ---: | ---: | ---: | ---: |
| Native incumbent BF16 | 0.48256 | 0.83439 | 0.21088 | 0.04222 |
| Incumbent FP32 norm + FP16 | 0.04632 | 0.07900 | 0.00310 | 0.00458 |
| Default FP32 norm + FP16 | 0.03453 | 0.05645 | 0.00162 | 0.00393 |
| Default FP32 norm + BF16 | 0.27545 | 0.45084 | 0.08750 | 0.03035 |
| Polar FP32 norm + FP16 | 0.06603 | 0.11039 | 0.00610 | 0.00646 |
| Default FP32 norm + FP32 | 0.00003 | 0.00006 | <0.00001 | <0.00001 |

Default FP16 mean low-rank error is about 92.8% lower than native;
the incumbent FP16 arm isolates much of the precision effect. Sizes
are scaled proxies, not native Aleph-1B/2B tensor sizes.

## Synthetic shared-core training

47,712 parameters, 3 physical blocks, middle block reused twice,
tied embedding/output weights, grouped attention, SwiGLU, RMSNorm,
learned positional embeddings. This is an Aleph-inspired toy, not
the production architecture. 21 hidden matrices use the tested
Muon direction; tied embedding, positions and norms use AdamW.
FP32 masters and gradients, common LR 0.003, decay and Nesterov
momentum convention, gradient clipping. One update per unique
physical tensor. 64 steps x 8 sequences x 11 scored positions per fit.
Four matched initialization/data seeds. Each train set comprises
512 distinct initial pairs; dev has 256 disjoint pairs. The task is
a modular recurrence; trajectories can share suffixes, so root
disjointness does not establish independence of all token windows.
All model selection and evaluation remain synthetic and exploratory.

24 fits, mean initial loss 3.635304. Final dev cross-entropy:

| Arm | Mean final | Paired wins vs native | Mean sampled direction error | Mean update RMS (excluding decay) |
| --- | ---: | ---: | ---: | ---: |
| Native | 1.69469328 | -- | 0.02961678 | 0.000539272 |
| Incumbent FP16 | 1.69468805 | 2/4 | 0.00305534 | 0.000539103 |
| Default FP16 | 1.62576220 | 4/4 | 0.00243531 | 0.000592436 |
| Default BF16 | 1.62573058 | 4/4 | 0.01924949 | 0.000592532 |
| Polar FP16 | 1.62584716 | 4/4 | 0.00344169 | 0.000594700 |
| Default FP32 | 1.62576237 | 4/4 | 0.00000090 | 0.000592438 |

1008 actual Nesterov-input diagnostics (21 matrices at first/last
step, 24 fits). FP64 SVD oracle for sampled directions. Native core
mean stable rank 2.633; mean fraction of singular values above
1e-3 times maximum 0.9838. Low stable rank does not imply exact
algebraic low rank. Default FP16 core mean relative error 0.001989
versus native 0.024714. Precision error falls while loss of incumbent
FP16 barely changes. Default update RMS is about 9.9% larger, a
material confound for training conclusions.

## Exploratory per-gradient magnitude crossover

Added after viewing the primary screen. Same four seeds; 8 extra
fits. For each current momentum direction, evaluate both native
and default FP16 on the identical input and rescale the selected
direction to the other direction's RMS. This preserves the chosen
direction while equalizing the specified RMS on that input.
RMS assertion runs at every crossover. The trajectories differ,
so this is a dynamic intervention, not an exact matched sequence
of scalar learning rates. Report only final loss from crossover
script, not its inherited unscaled numerical oracle diagnostics.

| Seed | Native dir/native RMS | Native dir/default RMS | Default dir/native RMS | Default dir/default RMS |
| --- | ---: | ---: | ---: | ---: |
| 911 | 1.610247 | 1.561496 | 1.594510 | 1.544154 |
| 1013 | 1.775502 | 1.725859 | 1.754789 | 1.704954 |
| 1103 | 1.785204 | 1.730510 | 1.767470 | 1.713649 |
| 1213 | 1.607821 | 1.556934 | 1.592745 | 1.540291 |
| Mean | 1.694693 | 1.643700 | 1.677379 | 1.625762 |

At incumbent RMS, changing direction reduces loss by 0.017315;
at default RMS, by 0.017938. At incumbent direction, changing
magnitude reduces loss by 0.050993; at default direction, by
0.051616. Descriptive average marginal magnitude effect accounts
for about 74.4% of total observed loss reduction. Direction improves
loss at fixed RMS in all four paired seeds, but no independent
confirmation or tuned LR comparison yet. Four seeds are insufficient
for a definitive generalization claim.

## Transport audit

Pinned streamed_cuda.py blob 51f0e993fc570b96384ae54b4ee2d58e98c628ae:
FP32 gradient accumulator (line 64), FP32 host g copy (134), then
Nesterov raw input cast to BF16 before device transfer (139).
To preserve the new precision path, split normalization and
polynomial. Host normalize FP32 Nesterov vector with schedule
epsilon and safety, then cast the normalized matrix to FP16
or BF16; device consumes already normalized tensor. Avoid second
normalization. The transfer remains 2 bytes per element (CPU
contract tested); reference FP32 arm needs 4 bytes. No measured
device time or peak memory. Additional host FP32 scratch and
norm/division cost require measurement. No production optimizer
or checkpoint schema edited.

## DG-MUON-02D next gate

1. Independently run the exact pinned eager upstream and incumbent
   functions on CPU and verify all precision/normalization conventions.
2. Register bounded CUDA matrix qualification with full representative
   shapes, warmup and synchronized timing; compare native, incumbent
   FP16, default FP16, default BF16; measure host normalization,
   transfer, GEMM time and memory separately. Enforce hard resource
   caps and reject unsupported dtypes. TPU compatibility separate.
3. Run matched LR/magnitude controls with fresh seeds and tasks;
   retain the magnitude-crossover control as diagnostic. Compare
   same processed positions and held-out loss before production
   continuation. Use the existing DG-MUON-02 migration and rollback
   gates. No paid allocation authorized by this screen.

## Verification limitations

Local direct Git failed (Could not resolve host: github.com);
only the isolated probe directory is available. Local pytest
collected zero tests (exit 5); full repo pytest UNRUN. Ruff missing
(exit 127). Both standalone scripts completed successfully;
py_compile passed. No second full replay this round. No CUDA/TPU
runtime, exact upstream compiled-path execution, real gradient
spectrum, full-shape timing or checkpoint convergence evidence.
Hosted CI must be checked at the exact final head.
