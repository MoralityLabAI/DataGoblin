# DG-TPU-MUON-03: shape buckets and restarted Gram polynomials

Status: CPU_SYNTHETIC_ONLY. No TPU allocated; no trainer or production state changed.

Parent: 5dd19b76d00aacfa7fca1d556727a31df906e880 (PR 310). The inspected TPU hybrid path moves accumulated gradients to the CPU, updates host optimizer state, then synchronizes a device Newton-Schulz round trip for each physical Muon matrix. The current live runtime and its optimizer timing were not independently verified. This is a proposed research branch, not a deployment.

## Proposed order

1. Baseline the current Prime v0.12 five-coefficient path on TPU v5e; measure actual group wall time, gradient D2H, host optimizer, orthogonalization transfers and execution, weight H2D, compilation, valid positions and HBM. Preserve the live run and v2 checkpoints.
2. Compile shape buckets of independent matrices (B=2/4 initially). Normalize each separately; preserve orientations, coefficient sequence, BF16 rounding, per-matrix RMS scaling, FP32 momentum and master update, AdamW shell, clipping and group clocks. No concatenation across the matrix dimensions. Keep static shapes and use a smaller tail bucket. Transfer/synchronize once per bucket. Test the actual native shapes and both orientations; no native speed or numerical parity is claimed by this probe.
3. If HBM permits, keep selected FP32 Muon momentum on device and compute global gradient norm on device in FP32. Send the orthogonalized BF16 directions to host masters, while AdamW gradients still travel to host. Serialize canonical FP32 moments at checkpoint. Stage this as a separate arm; validate clipping reduction, numerical order, restart, memory guard and failure semantics before use. Keep the host-state fallback.
4. As an experimental alternative, evaluate short Gram segments with full refreshes: 1+2+2 and 1+1+1+2. Square matrices should stay direct. Reject unrefreshed five-step Gram and 2+3 on the synthetic evidence. No change to the Prime coefficients or number of iterations.

## Cost ledger

For an oriented r x c matrix (r <= c), one direct quintic step costs 4*r^2*c+2*r^3 FLOPs, counting multiply-add as two FLOPs. A Gram segment of length s costs 4*r^2*c+(8*s-6)*r^3 FLOPs with the simple two-product Gram recurrence; singleton uses the direct step. In exact arithmetic, A=X X^T, Q=aI+bA+cA^2, A'=Q A Q^T, P'=Q P, X'=P X0. Roundoff is not equivalent to the original BF16 path. Counts exclude pointwise work, padding, layout conversion, communication and launch cost.

The pinned physical matrix ledger is 28 x (2048,2048), 28 x (512,2048), 30 x (2048,8960), 12 x (2048,8192), or 898,629,632 Muon parameters. At 999,352,320 total parameters the modeled per-group host/device payload is 3.997 GB FP32 gradients + 1.999 GB BF16 weights + 3.595 GB BF16 NS inputs and outputs = 9.591 GB (decimal). If all Muon momentum could reside on device (extra 3.348 GiB), the modeled payload becomes 4.198 GB, excluding checkpoint traffic, assuming the host no longer requires Muon gradients and norm/clipping happens on device. Actual transfer accounting and HBM fit are unverified.

Direct five steps: 41.956 TFLOP per group. Rectangular-only Gram 1+2+2: 33.893 TFLOP (19.2% less). Last-two-only Gram 1+1+1+2: 37.925 TFLOP (9.6% less). Full five-step Gram: 25.829 TFLOP, rejected. These are operation counts, not TPU speed measurements.

## Reproduce

From this directory, with CPU PyTorch 2.10.0:

    python cpu_probe.py
    python -m pytest -q cpu_probe.py

45 deterministic fixtures (three matrix shapes, five seeds, three spectrum regimes). The input is already normalized BF16. Batched direct matches per-matrix direct exactly on the tested CPU fixtures. FP64 Gram identity max relative L2 2.92e-13. Mixed Gram simulates BF16 multiplicands with FP32 output, and is not an actual MXU execution or a training result.

Worst relative L2 versus direct BF16:

| Schedule | Dense | Rank 8 | Ill-conditioned |
| --- | ---: | ---: | ---: |
| 5 | 1.19% | 1072.37 (ratio) | 836.30 (ratio) |
| 2+3 | 1.10% | 20.38% | 10.49% |
| 1+2+2 | 1.14% | 4.37% | 3.55% |
| 1+1+1+2 | 0.91% | 1.40% | 1.22% |

Zero batch output tested. Local targeted pytest: 1 passed (2.17 s). Full repository tests and Ruff not run: git ls-remote failed DNS resolution, and Ruff is absent in the local runtime. The GitHub connector is used for the source bundle and readback. No production checkpoint, protected corpus, or credentials are in this bundle.

## Native continuation gate

Use matched scratch forks from the same immutable v2 parent, same packed position groups, momentum convention and LR. Prewarm and report compile separately. Profile baseline vs buckets vs device momentum if HBM permits, and only then the short Gram candidate. Check exact group/cursor/clock identity, restart, finite state, update direction and norm versus direct, and matched dev NLL and positions/CU. A suggested first target is >=5% sustained positions/s improvement with no material matched-loss degradation. Set thresholds before running; do not promote on a microbenchmark. The actual optimizer fraction determines whether this gain is achievable. No CU expenditure authorized by this bundle.

## Inspiration and limits

Gram Newton-Schulz is already published (Dion3, arXiv:2608.11612); this is a TPU-specific implementation and scheduling proposal using the pinned Prime schedule. The tensor-geometry motivation is to contract a large object through a smaller sufficient intermediate and reduce information movement. No implication from a number-theory, quantum or complexity lower-bound result is needed or claimed. References: OpenAI math family 379 (2026-11-24), TorchTPU numerical precision documentation, Google Cloud TPU v5e hardware documentation.
