# DG-TPU-MUON-03 independent verification (2026-12-13)

Verdict: CPU_REPLAY_PASS; BUCKET_KERNEL_PARTIAL_CPU_PASS; NATIVE_TPU_UNQUALIFIED.
The production trainer has not been changed or connected to the new kernel.

## Evidence

Read repository AGENTS.md at the research branch. Retrieved pinned probe source
c4ecd2ad350013b46db93929948a65600f293723, reproduced it locally and verified its
Git blob hash. CPU PyTorch 2.10.0+cpu, Python 3.13.5. The JSON output has Git blob
hash 82f78053dfe705d154343d2fd77b48cff7e208c7, identical to the previous committed
RESULTS.json. Thus every reported number in the original 45-fixture probe reproduces
byte-for-byte in this environment. Original targeted pytest: 1 passed in 2.51 s.

Independently reconstructed the pinned muon_variants.py, Git blob
e3e18dccbb273228794bc8e58e57939715c70953, using a fail-closed shim for its unused
vanilla ns import (any call raises). New prime_buckets.py uses the original
coefficient constants, preserves tall vs wide orientation, raw BF16 input and
independent per-matrix BF16 normalization. It is a standalone opt-in kernel for
prime_v012 only. It does not implement the other variant or update optimizer
state.

- 9/9 mixed-spectrum CPU cases passed (2.21 s), batches 1, 2, 4, square/wide/tall,
  rank-8, zero, dense, mixed scales. Outputs matched scalar prime_default exactly.
- Full-size batch-2 square (2048,2048) and wide (512,2048) cases passed with
  observed relative L2 zero. The combined full-size pytest invocation exceeded
  its 200-second container timeout at the next shape; the four large MLP
  orientations remain unverified on CPU. No claim of full-shape completion.
- torch.compile backend=eager, fullgraph=True, dynamic=False executed three
  small bucket shapes (2,64,256), (2,256,64), (4,64,64) with exact scalar parity.
  This checks graph capture only, not TPU lowering or execution.
- py_compile passed for both new files.
- Full-repository pytest and Ruff remain blocked: git ls-remote failed with
  Could not resolve host: github.com; Ruff executable absent. Connector commits
  contain source and this sanitized receipt, not protected data or generated runs.

Re-run from training/aleph_next/muon01:
    python -m pytest -q tpu_gram03/cpu_probe.py
    python -m pytest -q prime_bucket_checks.py -k mixed_norm
    python -m pytest -q -s prime_bucket_checks.py -k full_size

The last suite is intentionally explicit and expensive on this CPU. Run it under
a separate resource cap. No native TPU, CUs or production data used.

## Independently recomputed cost ledger

Physical shapes and counts: 28 x (2048,2048), 28 x (512,2048),
20 x (8960,2048), 10 x (2048,8960), 8 x (8192,2048), 4 x (2048,8192).
898629632 Muon parameters; 999352320 total. Payload model 9590632448 bytes
baseline; 4198854656 bytes with all FP32 Muon momentum on device and the revised
transfer boundary. Direct 41.9564617728 TFLOP; rectangular Gram 1+2+2
33.89266067456; last-two only 37.92456122368; full Gram 25.82885957632.
All counts agree with README. They are not bandwidth or throughput measurements.
Exact-shape batching reduces 98 per-matrix dispatches to 49 with B=2, or 25
with B=4 and a two-matrix tail. It preserves the modeled payload volume and
may increase peak temporary HBM. Speedup is unknown.

## First native qualification, before real training

Use the existing operator-owned single-chip v5e native TorchTPU runtime.
Do not interrupt an active training process, allocate a competing TPU or touch
canonical checkpoint/corpus pointers. Operator authorizes budget separately.
Suggested cumulative smoke cap 2 CU with independent disconnect watchdog,
actual bill rate, 120 s reserve, and no auto-retry. Apply existing
run_tpu_continuation.py budget and 85% HBM guards, record peak telemetry and
report sampled-only peaks as such.

1. Check actual production optimizer variant, exact runtime/repo/source pins,
   live group timings, and available HBM. Only prime_v012 is in scope.
2. Import prime_default and prime_bucket from the pinned modules; compile each
   with backend="tpu", fullgraph=True, dynamic=False. Check scalar against CPU
   on small dense/rank-deficient/zero and mixed-scale fixtures before comparing
   bucket against native scalar. Both must be finite and preserve zero exactly.
   Suggested native bucket gate: per-matrix relative L2 <=0.005 against native
   scalar, cosine >=0.999 for nonzero outputs, and no unexpected normalization
   coupling. Separate each candidate result; do not average away failures.
3. Prewarm all six physical shapes for B=2, then B=4 only if memory permits;
   keep tall/wide separate and record tail dispatch. Test scale diversity and
   low-rank input. Time synchronized H2D+kernel+D2H for scalar and bucket on
   identical pre-generated payloads, alternating order, repeated warm timings.
   Record compile separately. Stop at unsupported operators, budget, numerical
   failure or memory guard. Preserve negative receipts.
4. If kernel gate passes, implement a guarded optional dispatch path in the
   existing TPUHybridOptimizer, keeping the original scalar path as default.
   Batch independent host Nesterov payloads only; preserve clipping, host FP32
   master/momentum updates, AdamW order, per-matrix scaling and clocks. Prove
   each matrix is updated exactly once; check restart and injected failure.
   The current driver includes optimizer and driver hashes in checkpoint
   identity; do not bypass these checks. Explicitly qualify a compatible v2
   continuation lineage from the actual current checkpoint before switching
   kernel or code identities. No zeroing live Prime momentum.
5. Run matched scratch continuations with the exact same upcoming data and
   immutable parent. Measure synchronized group wall time, NLL, positions/s,
   positions/CU, host state, HBM and restart. Suggested promotion gate:
   >=5% sustained positions/s gain, no material matched NLL degradation,
   exact cursor/clocks, independently verified restart and user approval.
   Keep momentum residency and Gram changes separate; full Gram stays rejected.

This branch is ready for a bounded native kernel trial only, after the operator
preflight. It is not a production training release.
