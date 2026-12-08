# DG-MUON-02D — bounded CUDA transport qualification

## Decision

Ready for a separately supervised RTX 5080 matrix-only execution, pending
full-checkout lint/test verification. The CPU host preparation penalty is
material; compare host FP32 normalization + FP16 payload against raw FP32
transfer + GPU normalization before choosing a transport path. No optimizer
promotion, checkpoint migration, or accelerator allocation was made here.

## Pins and reproduction

Parent: 88ab5b89208b42cf55351f719aed81f75b860d18 (DG-MUON-02C).
Upstream coefficients pinned to Prime-RL v0.12.0 commit
0c846e03b025a65b3c9a62a439f547a48ecc938a. Dependencies:
schedule_probe.py fb7fc1853da52a2400474adc5b48d26b8586cf20,
precision_probe.py 056c57d07b6a19a53741734d6be6a780ec8fb88b,
shared_core_probe.py 32185baeb25cafcbc7c4e967fa0ad67676045bb8.
Tested blobs: cuda_schedule_probe.py b9f7c92cdb9bdd6fa4ce631fd9d907d4de89bdf1;
test_cuda_schedule_probe.py 4b5949172f61e1f9911407cf6f110ad52f5c4ffb.

From repository root (keep generated output outside the checkout):

    python training/aleph_next/muon01/cuda_schedule_probe.py --self-test
    python training/aleph_next/muon01/cuda_schedule_probe.py --host-screen --width 2048
    python training/aleph_next/muon01/cuda_schedule_probe.py --host-screen --width 3072
    python -m pytest -q training/aleph_next/muon01/test_cuda_schedule_probe.py
    python -m pytest
    ruff check .

## CPU host preparation result

PyTorch 2.10.0+cpu, Linux x86_64, Xeon Platinum 8573C, one Torch CPU thread.
Each width: six representative unique matrix geometries, four host arms,
one warmup and three measured repetitions, dense synthetic FP32 input.
48 case medians across widths, 144 measured repetitions and 48 warmups
(all 192 payloads finite, correct shape and two bytes per element).
Separate processes for width 2048 and 3072. Peak host RSS 469100 and
692960 KiB respectively. Host timings collected before the fifth device
arm and qualification-summary code were added; the four-arm host
preparation operations, fixtures and repetition protocol are unchanged.

Median CPU preparation in milliseconds:

| Width | Shape | Native | Incumbent FP16 | Default FP16 | Default BF16 |
| --- | --- | ---: | ---: | ---: | ---: |
| 2048 | 2048x2048 | 5.34 | 11.79 | 12.08 | 16.52 |
| 2048 | 512x2048 | 0.25 | 1.03 | 0.75 | 1.03 |
| 2048 | 8960x2048 | 22.09 | 62.12 | 57.62 | 64.34 |
| 2048 | 2048x8960 | 25.12 | 64.49 | 60.87 | 68.47 |
| 2048 | 8192x2048 | 20.12 | 54.02 | 55.97 | 62.29 |
| 2048 | 2048x8192 | 21.81 | 59.00 | 54.75 | 58.54 |
| 3072 | 3072x3072 | 5.99 | 26.68 | 24.89 | 29.17 |
| 3072 | 768x3072 | 1.12 | 3.07 | 2.56 | 2.52 |
| 3072 | 11520x3072 | 42.86 | 131.13 | 119.18 | 123.21 |
| 3072 | 3072x11520 | 43.48 | 115.33 | 124.09 | 128.73 |
| 3072 | 12288x3072 | 44.95 | 123.72 | 128.20 | 129.19 |
| 3072 | 3072x12288 | 47.36 | 122.33 | 124.84 | 138.05 |

Count-weighted sum of unrounded medians using the 98 physical hidden
matrices, multiplicities 28,28,20,10,8,4 from DG-MUON-01/probe.py:

| Width | Native (s) | Inc FP16 (s) | Default FP16 (s) | Default BF16 (s) |
| --- | ---: | ---: | ---: | ---: |
| 2048 | 1.0977 | 2.9145 | 2.7872 | 3.1957 |
| 3072 | 2.0401 | 6.0882 | 5.9180 | 6.2247 |

These are one-thread CPU preparation projections, not end-to-end optimizer
times. The native arm pays for normalization on device, and this screen
excludes it. It also excludes Nesterov construction, weight updates,
gradient copying and all PCIe or GPU work. Host timings are machine- and
allocator-dependent, not a measurement on the RTX 5080 host. Default FP16
host preparation adds 1.6894 s and 3.8778 s in these projections.

Host-normalized paths transfer two bytes/element H2D (1.6738 GiB at 1B,
3.4365 GiB at 2B for the hidden matrices); the device-normalized path
uses four (3.3477 GiB and 6.8730 GiB). D2H remains two bytes/element.
Measure total synchronized roundtrip and peak memory to choose a path.

## Frozen CUDA experiment

Five arms:
- native: existing BF16 cast, BF16 normalization and incumbent polynomial on device;
- inc_fp16: host FP32 normalization, incumbent FP16 polynomial;
- default_fp16: host FP32 normalization, default FP16 polynomial;
- default_bf16: host FP32 normalization, default BF16 polynomial;
- default_fp16_device: raw FP32 H2D, default FP32 normalization on device,
  cast to FP16 there, default FP16 polynomial.

No second normalization on challengers. Each width has six exact full
matrix sizes, dense and known rank-four spectra, five arms: 60 cases,
one warmup each, three measured repetitions (180 measured roundtrips).
Arm order rotates by fixture. Rank-four fixtures use FP64 QR factors
and singular values 1, 0.1, 0.01, 0.001, converted to FP32 inputs.
Dense fixtures are for timing and finiteness; they have no independent
full-size numerical oracle. The chunked FP64 rank-four reference computes
the scalar schedule on the known singular values, then measures output
energy and projected inner products without allocating a dense FP64 target.
CPU tests compare this algebra against the dense oracle at small shapes.

Small dense CPU/device relative L2 <=0.15, zero preservation, dtype and
finiteness required before full cases. Candidate rank-four qualification
requires mean relative L2 <=0.10, maximum <=0.15 and maximum outside
active energy <=0.02 over the full rank-four inventory. These screening
thresholds were chosen from preceding synthetic results before CUDA
execution. A complete case inventory and repeat count are mandatory.
Report every arm's projected roundtrip time relative to native; choose
the fastest accuracy-qualified route, and explicitly disclose any
slowdown. No speed or production promotion threshold is implied by
accuracy alone. Native baseline failure of the rank gate is informative.
Dense timing projection uses physical matrix counts, not measured
end-to-end model throughput. This benchmark uses synchronous pageable
copies and extra synchronization for timing separation, not a fused
pinned-memory or asynchronous production transfer.

## Operator execution envelope

Run only after full checkout checks, a verified VRAMorama lease and
independent process termination and memory supervision. No Colab or TPU
allocation. Use the existing 5080 host, Linux/WSL2, exactly one visible
CUDA device, actual RTX 5080 identity and at least 3 GiB free for the
2 GiB allocator limit plus context/headroom. The allocator fraction and
sampled allocator/RSS caps do not bound all driver allocations or
instantaneous RSS, so the external controller is mandatory.
Hard outer wall 330 s including startup, inner wall 300 s, allocator
limit 2048 MiB and externally enforced host cap 4096 MiB. Abort if
lease or independent resource monitoring is unavailable. No retries
after failure without a new explicit review. Example, with verified
external lease and host cap already active and a fresh external output:

    timeout --signal=TERM --kill-after=5s 330s python training/aleph_next/muon01/cuda_schedule_probe.py \
      --execute --lease-confirmed --outer-watchdog-confirmed --host-cap-confirmed \
      --width 2048 --wall-seconds 300 --vram-cap-mib 2048 --host-cap-mib 4096 \
      --repeats 3 --out "$RECEIPT_DIR/muon02d_1b.jsonl"

These flags attest to external controls; they do not create a lease or
hard host cap. The 2B width is a separate optional run with new receipt
and explicit review after 1B. Stop the actual job by the outer limit
and preserve partial fsynced JSONL. CUDA availability, dtype support,
math-mode flags, CUDA timing and numerical gates are still untested on
hardware. TF32 and reduced-precision reduction are disabled for the
controlled device comparison; incumbent production defaults may differ.
No production checkpoint, data stream, pointer or optimizer changed.

## Subsequent training experiment

After device qualification, register DG-MUON-02E with independently
selected synthetic tasks/seeds, a tuned incumbent LR grid centered on
the approximately 1.099x RMS ratio from DG-MUON-02C, separate held-out
confirmation roots, and matched updates/processed positions. Use a
separate development split to pick LR multipliers, freeze selection
before confirmation, and report paired differences against the tuned
incumbent. Do not infer convergence from schedule-specific direction
fidelity. Retain DG-MUON-02 migration/rollback gates.

## Verification

Final source standalone CPU self-test PASS (15 matrix/arm comparisons,
chunked/dense oracle agreement, zero preservation, timing and payload
contracts; host/device-normalization CPU parity bit-exact).
Eight targeted pytest tests PASS, including complete-inventory and
invalid-launch checks; python -m pytest in isolated probe directory
also passes 8. Python compilation PASS. Direct git ls-remote fails with
"Could not resolve host: github.com". Full repository pytest is UNRUN;
Ruff unavailable. The exact installed upstream/compiled CUDA path is
unrun. No actual CUDA/TPU execution, no accelerator CU, no generated
runs, secrets or model payloads committed. Hosted CI must be checked at
the final head.
