# DG-TPU-MUON-02 — Colab v5e-1 native pretraining continuation smoke

**Status:** implementation staged; isolated CPU direct-reference check PASS. Native TPU, full repository/integration tests, real current checkpoint access, CU spend and production continuation remain unqualified. No paid allocation was made in this preparation.

## Why this configuration

Phase D (a6b1611b7894c9b3d72cacb7d29263b3a62ca469) used the 400M experimental fork. On the same four admitted groups, the zero-momentum all-hidden-matrix hybrid Muon improved gold dev NLL 2.586917 -> 2.573065, compared with mapped momentum 2.583836 and inherited AdamW 2.632772. This is a four-update, one-transition pilot; the result does not establish general learning efficiency or TPU speed. Use fresh Muon momentum as the first candidate, inherited FP32 AdamW m/v and bias clock on the tied embedding and 29 RMSNorms. Keep the 98 hidden physical matrices on Muon, R=2/S=1, global valid-label denominator and original end-of-group position LR. No Floodgates capture or steering during pretrain.

**Use the operator's newly pinned production checkpoint**, not the 400M research fork. Its exact current HF revision/directory/manifest/index/replay and live runtime status could not be established from the available research-branch metadata; resolve them from the operator's independently pinned pretrain handoff. Do not infer a checkpoint from a stage name, mutable LATEST, or the old experimental receipt. Verify immutable source v1 manifest and all 128 shards + state; verify official prior-stage terminal handoff if a new index is required, current recipe/tokenizer and exact unconsumed admitted stream. Copy to scratch outside Git and keep production pointer/cursor untouched. Verify enough local disk for staged parent, corpus, three full hybrid scratch generations and extra reserve (at least 40 GB free after input staging for this smoke). Never upload weights, private records, hidden roots or credentials to Git.

## Implementation

- tpu_hybrid.py: TPU-specific optimizer with the incumbent native TorchTPU PrivateUse1 foreach FP32 accumulation, 4-byte execution barrier and synchronized full-tensor host/device copies. Does not use CUDA data pointers/allocator calls or generic torch_xla assumptions. Preserves FP32 masters/moments and global/AdamW/Muon/token clocks. Compiled BF16 five-step Newton-Schulz operates one physical matrix at a time; no persistent TPU momentum. Full group D2H FP32 payload remains 3,997,409,280 bytes plus separate NS roundtrips; host gradient scratch is deliberately bulk because historical host had ample RAM. Hybrid masters + optimizer payload 8,397,709,312 bytes (vs 11,992,227,840 AdamW); working HBM payload unchanged except transient compiled NS workspace. Do not claim TPU speedup or reduced HBM from host-state savings.
- run_tpu_continuation.py: separate bounded driver reusing actual StageMixedStream/REPLAY/tensors/native group math, native TorchTPU compile/remat, v1->v2 migration and independently pinned v2 restore. One-chip v5e only. Optional matched dev eval. Scratch-only saves, no canonical pointer promotion. Group cap 40, run cap 3600s, CU cap <=5 for bounded pilots; external controller must bound cumulative billed time. Each invocation writes to a new dedicated scratch root. v2 restore currently supports same-stage only; next release needs explicit v2 stage-handoff qualification before production use.
- compare_tpu_v2.py: independent CPU streaming comparison of actual FP32 tensor differences, exact manifest identities, group/cursor/clocks. Trusted pinned checkpoint only. Report aggregate and worst individual relative L2 differences; do not substitute difference of tensor norms.

## Zero-CU preflight

Read AGENTS.md. In the existing operator checkout, run:
```
python -m pytest -q training/aleph_next/muon01/test_tpu_adapter_reference.py training/aleph_next/muon01/test_tpu_hybrid.py
python -m pytest -q training/aleph_next/muon01/test_continuation_checkpoint.py training/aleph_next/muon01/test_optimizer_placement.py training/aleph_next/muon01/test_dg_cuda_04.py tests/unit/test_aleph_continuation10b.py
python -m pytest
ruff check .
```
Check native TorchTPU runtime compatibility and exact pretrain code version. Resolve all test/lint failures before paying for a TPU. Keep existing Windows CRLF issue distinct. Use actual pretrain staging/sync tooling for trusted checkpoint and data revision. No blind downloads or competing TPU assignments; never stop another workload.

## Smoke execution (2 CU cumulative hard cap)

Use existing Colab operator tooling; no allocation or disconnect API is implemented here. Read actual bill rate/balance and start timer at billable assignment; independent controller must disconnect the named pilot with at least 120s reserve even if process is stuck. At historical 3.43 CU/h, 2 CU = 2099s total billed time; allocate ~1979s before reserve. Count imports, compile, transfers, save/restore, idle and failed provisioning if billed. Use current rate and actual prior spend, never reset the cap between subprocesses. Stage inputs ahead of paid assignment where possible. If allocation fails, telemetry unavailable or budget cannot accommodate a safe run, HOLD and preserve receipt; no automatic retry.

First run two complete upcoming groups, saving each to a new scratch root. Example Colab shell command (substitute verified values, all paths absolute external scratch, create scratch parent directories):
```bash
python training/aleph_next/muon01/run_tpu_continuation.py \
  --execute --outer-watchdog-confirmed \
  --rate-cu-hour "$RATE" --session-elapsed-seconds "$ELAPSED" --prior-cu "$PRIOR_CU" \
  --cu-cap 2 --wall-seconds "$BOUNDED_WALL" \
  --parent-v1 "$PARENT" --expected-parent-sha256 "$PARENT_SHA" \
  --expected-recipe-sha256 "$RECIPE_SHA" \
  --stage-base "$STAGE" --stage-index "$STAGE/index.json" --expected-index-sha256 "$INDEX_SHA" \
  --stage-replay "$STAGE/REPLAY.json" --expected-replay-sha256 "$REPLAY_SHA" \
  --arm muon --migration-policy zero --groups 2 --checkpoint-every 1 \
  --scratch-root "$SCRATCH/uninterrupted" --out "$SCRATCH/first.jsonl"
```
Add --allow-stage-transition only for an independently verified registered handoff where stage_start == parent absolute positions. Same-stage resume uses the pinned parent cursor. Require >=2 remaining groups in this release; if fewer, stage a different explicitly pinned eligible release/parent rather than crossing silently. Driver compiles small NS parity fixtures (relative L2 <=.05, zero exactly zero), prewarms actual hidden shapes, enforces <=85% of conservative HBM limit (14.373 GB at 16.909 GB limit), host reserve >=3 GiB and safe initial host payload + bulk grads + 5 GiB. Capture true peak HBM if runtime exposes it; sampled memory alone is not a peak certificate. Record compilation overhead, loss, global norm/clip, positions/labels and group/cursor digests, CPU norm/D2H/NS/H2D timings, host and HBM peaks.

Fresh process in same runtime: repeat command with updated measured elapsed/prior CU, same pins/arm/policy, remove stage-transition flag, use --resume-v2-dir pointing to the first saved group and --expected-v2-sha256 from the independent first-save receipt, --groups 1, distinct --scratch-root and --out. Preserve all 3 checkpoints externally. Compare its group result with uninterrupted group 2. Require exact positions, labels, LR, group/cursor digest, all clocks, identity and lineage. Run compare_tpu_v2.py offline CPU with both second-group checkpoint directories and independent manifest pins:
```bash
python training/aleph_next/muon01/compare_tpu_v2.py \
  --left "$UNINTERRUPTED_G2" --left-sha256 "$UNINTERRUPTED_G2_SHA" \
  --right "$RESTORED_G2" --right-sha256 "$RESTORED_G2_SHA"
```
Predeclared same-backend relative differences: loss <=1e-4, grad norm <=1e-3, actual FP32 master vector L2 diff / reference norm <=1e-5; actual Muon/AdamW moment differences <=1e-3 by group; inspect worst per-tensor ratios, zero/small norms, all nonfinite failures. No promotion if parity or resource guard fails. Existing v1 parent and production cursor remain immutable. Save/disconnect within CU cap; preserve failed receipts.

## Learning and CU decision

A two-group smoke qualifies execution/restart, not optimizer quality. If smoke passes, from the **same current production parent** run matched four-group (1,048,576 positions, subject to native boundary) zero-Muon vs inherited AdamW control under equal data/recipe/LR and pinned new dev panel, with old gold retention separately. Both arms start fresh from v1 parent, not the smoke child. Use --groups 4, --checkpoint-every 4 and --dev-base/--dev-index/--expected-dev-index-sha256 with an operator-pinned panel and equal --dev-positions-per-lane. Use exact full panel if budget allows; label subsets and roots. Measure loss, actual billed CU, positions/CU, checkpoint overhead, held-out NLL before/after and verified task retention. Do not infer throughput from CUDA or compare sequential thermally/power-confounded runs as matched. Keep a reset-hidden-AdamW control (explicit moments/clock policy, implement separately) for causal migration interpretation. Calibrate LR with equal search budget before independent confirmation. Only if resource/parity and matched learning are favorable advance to a bounded 10M-position continuation; compare compute-to-loss and retention. No production switch on the four-update result alone. Report actual remaining CU and estimated positions from measured aggregate rate, reserve cost for reconnect/eval/verification.

Historical sensitivity only: at 5184.3 pos/s, 3.43 CU/h -> 5.441M pos/CU; 150 CU -> 816M before overhead. 2 CU smoke leaves ~148 CU only if starting balance 150, no other charges. Continue in independently verified durable chunks, publish v2 lineage explicitly if separately approved. Need multi-stage v2 handoff, durable remote upload/readback, recovery/rollback qualification and runtime-specific watchdog before spending the full budget. No fake v1 variance, no duplicate accounting for experimental forks, no automatic spend of remaining balance. Phase E read-only Floodgates can be moved to TPU later; keep separate from paid pretraining smoke, do not retain full activations or use extra HBM during training.

## Preparation receipt

Read AGENTS.md and inspected native tpu_backend.py, CUDA migration/checkpoint implementation, Phase D report and old TPU probe. Local isolated PyTorch 2.10.0+cpu: exact remote tpu_hybrid.py blob a89679dc6268fdbad92f6487395a4437124a2a97 and exact optimizer_placement.py blob 6deab93deaf83ca4a5ede43c3675e8ccc9b32e60, with the existing probe.ns function copied verbatim into an isolated dependency shim. Independent pytest test_tpu_adapter_reference.py blob f06742299ba262491d0a19ea33092ec5ce6c035d: **4 passed (1.98s)**; 12 updates, 96 weight/moment comparisons with torch.optim.Muon/AdamW, inherited nonzero AdamW moments at step 1528, two accumulations/update, clipping, all placements and four nonfinite invalidation checks. Adapter/ledger/shim py_compile passed. This is not full native stream/checkpoint integration or TPU validation. New test_tpu_hybrid.py fixtures, driver and comparator require operator test execution. Git clone in local environment blocked by DNS (Could not resolve host: github.com); Ruff unavailable. Prior CUDA tests belong to prior commits. Commit sanitized execution report and actual test/CI results, preserve negative outcomes, verify remote branch and PR #310.
