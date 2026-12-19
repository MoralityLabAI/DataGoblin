# DG-CUDA-02 — RTX 5080 full-size streamed training gate

Status: standalone CPU reference and CLI guards PASS; actual CUDA execution and production checkpoint qualification HOLD. No GPU, Colab session, real checkpoint, data download or production pointer was used in preparation. This is an isolated synthetic pilot.

## Design

DG-MUON-01 CUDA at abdee3c14ce423e0cbb86a1a0f139ebaf9a36614 reported full Aleph 1B forward/remat backward and FP32 gradient accumulation at 8.88 GB allocated / 9.38 GB reserved but failed to complete the optimizer due to Windows commit headroom (~13.28 GB free). Width-1024 Muon was 19.8% faster per optimizer step and 0.74% faster end to end. No full-size throughput claim follows. RTX 5080 Laptop GPU: 16 GiB (17.09 decimal GB), sm_120; previously verified PyTorch 2.11.0+cu128.

The old probe copies all FP32 gradient accumulators to CPU (3,997,409,280 bytes). The new adapter reduces the global FP32 norm on device, then streams complete physical hidden matrices for Muon and flat slices for AdamW. Largest single gradient copy at 1B: 73,400,320 bytes for 8960x2048; AdamW default slice 4,194,304 bytes. These bounds exclude temporary optimizer workspace, runtime and allocator reservations. No BF16 gradient compression, arbitrary matrix sharding or resident optimizer state. FP32 host master storage is retained before casting working weights; avoids a full initialization copy and BF16-to-FP32 reconstruction. AdamW master+moments 11.992 GB, hybrid Muon 8.398 GB. AdamW may still fail preflight at previous commit headroom; hold it if so.

The pilot uses the existing eager CUDA forward/remat adapter, 14 physical blocks, 24 executed blocks, tied 49152-token embedding, 2048 context, BF16 dense work, FP32 accumulation/loss, document isolation and global valid-label normalization. Default 128 microbatches = 262144 positions, 261632 labels. Fixed synthetic seed/inputs/LR. GPU norm reduction has a different order from the legacy CPU square/sum; test tolerance, do not claim bitwise cross-backend parity. Same AdamW betas (.9,.95), Muon Nesterov .95, five BF16 NS steps, Moonshot RMS scale .2*sqrt(max(rows,cols)), matrix decay .1, norm decay zero. Failed partial update invalidates instance. Canonical production runner untouched.

## Execute locally

From a clean detached checkout, in the actual CUDA environment:

    python training/aleph_next/muon01/streamed_cuda.py
    python -m pytest
    ruff check .

Check installed torch, CUDA BF16, 5080 sm_120, available physical RAM, Windows commit, VRAM, disk, power and temperature. No concurrent GPU benchmark. Set an independent process-tree watchdog and monitor host commit, physical RAM and total GPU use. On WSL enforce VM/cgroup bounds externally. PyTorch allocator cap is not a total GPU/device-memory cap. Internal sampled guards are not the independent watchdog. Do not reduce reserves or change the pagefile without operator approval. If dependencies, telemetry, watchdog or headroom fail, HOLD. Keep raw JSONL, stdout/stderr, exit codes outside Git; no blind retries.

1. Full width 2048 Muon, 2 microbatches, 1 group: optimizer completion smoke, not production-group throughput.
2. Full width 2048 Muon, 128 microbatches, 1 group; then 2 groups if safe; then 10 groups under an explicit local thermal/time cap.
3. Full width AdamW only if physical/commit preflight passes. Otherwise use matched width-1024 controls. Fresh process and distinct receipt for each arm.
4. Add a matched streamed vs bulk-gradient width-1024 control with same original FP32 masters. Compare clipping, weights/moments after >=3 updates, and scratch checkpoint interrupt/resume. Record update magnitude, finite state, loss, per-step norm, device allocated/reserved peaks, process RSS, minimum host headroom, synchronized phase timings.

Example invocation (replace external receipt path; arm independent watchdog before launch):

    python training/aleph_next/muon01/run_cuda02.py --execute --outer-watchdog-confirmed --arm muon --width 2048 --groups 1 --microbatches 2 --gpu-cap-gib 12.5 --host-reserve-gib 1.5 --wall-seconds 600 --out /external/receipt/cuda02_smoke.jsonl

Use --microbatches 128 for full groups; --groups 10 and wall cap up to 3600 only after safe one-group success. On Windows use an absolute external path and separately armed process-tree watchdog. No Colab spend authorized.

## Acceptance

FULL_UPDATE_PASS: full 128-microbatch 1B group completes with finite loss/state, exact positions/labels, no guard violation, recorded peaks and gradient-copy bound. Warmup only is HOLD. LOCAL_SUSTAINED_CANDIDATE: 10 full groups complete within cap with stable resource use, matched full AdamW if fit permits. Synthetic groups are not real training positions and do not establish convergence or a comparative accelerator speed claim.

LOCAL_CONTINUATION_HOLD: adapter exposes named FP32 masters/moments, but no checkpoint I/O or production runner integration. After hardware qualification, prepare AdamW v1 shard compatibility in scratch, verify all names/shapes/dtypes/hashes, explicit backend identity, RNG, cursor, records, step and absolute position clock. Test same-backend restart separately from cross-backend numerical parity. Muon needs a new explicit schema, distinct Muon clock, preserved fallback AdamW clocks, named zero vs mapped momentum migration. Never fabricate variance or reinterpret v1. Test atomic publication, corrupt/partial state, exact cursor and rollback on tiny fixtures before real checkpoint access. Inspect latest checkpoint read-only under approved cap and retain immutable prior generations; avoid duplicate cursor advancement. No live pretraining or optimizer switch in this pilot.

## Later Floodgates/BPD/VPD

Keep this qualification isolated. After the backend and checkpoint pass, stage read-only hooks on a separate branch, keyed by physical block, executed visit, pass, token position and mask. Preserve shared recurrent weights, distinguish fixed-depth shells and answer sites, and retain native Floodgates KV semantics at the verified topology. No persistent full activation capture by default. Design capped streaming BPD/VPD summaries on disjoint verified task roots and compare matched-rank random/ordinary adapter controls, held-out task accuracy and retention. No Floodgates or steering behavior changed by this pilot.

## Preparation receipt

Read AGENTS.md, pinned CUDA probe, TPU adapter and operator report. Local PyTorch 2.10.0+cpu: standalone streamed optimizer self-test PASS (6 reference updates, 24 parameter comparisons, working copy and moment tolerance, 2 accumulation microbatches per step, gradient payload bounds, NaN rejection before any master mutation, instance invalidation). Both files py_compile PASS. CLI checks missing watchdog, full2B, >13 GiB allocator cap, >3600s wall cap all exit 2 without creating receipts. Local Git checkout blocked by DNS (Could not resolve host: github.com); Ruff unavailable. Full repository pytest/Ruff UNRUN in this preparation. No actual CUDA, native model meta instantiation, Windows telemetry or checkpoint restart tested here. Exact tested blobs: streamed_cuda.py 45c787e64dcb831f4cd77fecfbfcaf595db207d0; run_cuda02.py d803d5a19b426500c0be5f6ed9a58f23da9bca6a. Operator must rerun full tests/lint in actual checkout before live pilot. Prior operator tests belong to prior commits. Commit sanitized aggregate results/reproduction commands, preserve raw generated runs outside Git and verify remote before updating PR #310.
