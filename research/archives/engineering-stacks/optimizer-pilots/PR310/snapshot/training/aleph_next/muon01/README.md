# DG-MUON-01 — one-CU Aleph optimizer engineering gate

Status: prepared; CPU reference checks PASS; TPU execution UNRUN; production migration HOLD. No live allocation or spend was made during preparation. Run this only in a separately authorized, bounded Colab allocation. No model checkpoints, corpus downloads, training cursor, HF access tokens or production pointers are needed.

## What this answers

The incumbent is native TorchTPU per-block BF16 SDPA with full rematerialization, on-device FP32 gradient accumulation, host FP32 master parameters and AdamW moments (continuation branch pin 63e79f3b877ec9368db0b312f17ea38a92cfe34e). The prior 100M run measured 5,238 positions/s median and 3.26 CU/h; full-group mean was 5,184.3 positions/s. The earlier synthetic optimizer overhead was ~10.8 s. Revalidate all rates and runtime behavior.

The candidate retains host FP32 master weights and first moments, applies five BF16 Newton–Schulz iterations on TPU with smaller Gram dimension, and transfers the direction back to host. Tied embed.weight and 29 RMSNorm tensors keep FP32 AdamW. There are 98 unique Muon matrices across 14 physical blocks; repeated core visits share one update. Moonshot-compatible scale 0.2*sqrt(max(rows,cols)), momentum 0.95 with Nesterov, frozen AdamW beta1/beta2 0.9/0.95, same 0.1 matrix decay and global label normalization/clipping. Fixed synthetic LR 2.5e-4. Extra host-device round trips may outweigh MXU savings; measure them. This is a conservative offloaded candidate, not a fully resident TPU optimizer. A useful negative result is HOLD or REDESIGN.

The 2B mode streams individual representative matrices, including 3072x11520 FFN and shell shapes. It never allocates a 2B model. 1B full mode uses fresh deterministic synthetic initialization and packed 2K contexts (128 microbatches, 262144 positions, 261632 labels per group), actual incumbent forward, backward and accumulator, synthetic data only, separate fresh process per arm. The synthetic master initialization follows the incumbent working-cast constructor; both arms reset the seed after prewarming. This does not validate production checkpoint initialization or convergence.

## Zero-CU preflight

From clean checkout of the verified research branch/commit:
    
    python training/aleph_next/muon01/probe.py --self-test
    python -m pytest
    ruff check .

The standalone self-test compares three steps for each of wide, tall and square Muon matrices against torch.optim.Muon (weights within rtol 1e-6/atol 1e-7, momentum bit-exact), and three steps for both AdamW matrix and vector against torch.optim.AdamW. Checks zero input, approximate transpose parity, named partition rejection, parameter count and physical matrix count. Python compile and CPU torch.compile with backend=eager fullgraph=True dynamic=False for three shapes passed locally. Guards for excessive budget, missing outer watchdog, and prohibited full2B each exit 2. Local torch 2.10.0+cpu. Exact tested source Git blob 2126b0d6bbdbe1f544ea7119ad68422edf868c4c. Full checkout unavailable locally (GitHub DNS blocked), Ruff missing; full repo tests and Ruff UNRUN. Repeat in operator checkout. CPU compile is not TorchTPU compilation.

Stage the source, known dependencies, CPU checks and receipt destination before accelerator assignment. Verify one TPU v5e and native TorchTPU runtime, torch.compile backend=tpu, memory telemetry, host RAM, actual rate and operator-approved independent termination path. Do not install a new framework or attempt a large data/weight download while billing. No live job if CPU gates, runtime import, HBM telemetry or watchdog cannot be verified. If TorchTPU memory key naming differs, inspect on CPU/small probe and patch explicitly with new tests rather than pretending the guard measured something. Current HBM guard samples known keys (not a hard allocation cap); use external peak allocated/reserved monitoring, host RSS cap and termination. Full1b refuses missing current telemetry. Fail on compiler graph breaks; no fallback.

## Hard spend envelope

1 CU total for this campaign, including assignment, idle, imports, compilation, execution, receipt transfer and disconnect. Verify actual billed rate R CU/hr. Set a monotonic timer at first billable allocation. Session budget seconds = floor(3600/R). Historical 3.26 gives 1104 s. Use a separate controller outside the TPU VM to stop/disconnect by that deadline, with at least 120 s for cleanup (target <=0.9 CU if possible). A process timeout alone does not stop billing. No retries, no second allocation, no unbounded job. Record elapsed time and before/after CU, ensure unrelated active runtimes remain untouched. The script checks reported elapsed + requested wall + 120 <= budget; the external controller is authoritative. Pass real elapsed at each invocation, do not reuse a stale age. Set GNU timeout (or equivalent) at the actual chosen wall limit, and force termination if stalled. Never run TPU and CPU tests simultaneously.

Priority, conditional on remaining measured budget:
1. 1B matrix mode: budget up to 180–240 s, tiny direction parity then full representative shapes with synchronized timings. If parity/compilation/finite/telemetry fails, stop and retain partial receipt.
2. If safe headroom and remaining session time allow both matched full1b arms: AdamW first, Muon second, one group each (up to 2 only if clearly within budget); separate processes, same seed, shapes and packs. Proposed 180 s control / 300 s challenger caps. Include all warmups and startup in billed time. If only one arm completes, report unmatched and HOLD; prioritize 1B over 2B.
3. Optional 2B matrix mode width=3072 with remaining budget only; never full2B. Abort further work well before hard disconnect.

Example invocation from root, replace all variables with actual values. Every receipt path must be outside checkout and fresh:

    timeout --signal=TERM --kill-after=5s "${WALL}s" python training/aleph_next/muon01/probe.py \
      --execute --outer-watchdog-confirmed --mode matrix --width 2048 \
      --rate-cu-hour "$RATE" --session-elapsed-seconds "$ELAPSED" \
      --wall-seconds "$WALL" --out "$RECEIPT_DIR/1b_matrix.jsonl"

Then only as budget allows, use the same flags with --mode full1b --arm adamw --groups 1 --width 2048 and --out "$RECEIPT_DIR/1b_adamw.jsonl"; repeat with --arm muon and unique path. Optional --mode matrix --width 3072. Recompute elapsed and permitted wall before each command. Do not set outer-watchdog-confirmed unless independently verified. The command writes fsynced JSONL and stdout per case; if a process is killed keep earlier rows and capture stderr/exit code.

## Decision and reporting

Report measured per-shape times, compile times, small-direction relative L2 (screening limit <=0.15, zero case exact), all finite checks, HBM and host peaks, exact runtime/device identity, full group loss/grad norm/positions/labels, actual billed CU and timestamps. Estimate streamed group optimizer time only as sum(count*median per-shape seconds), including AdamW embedding/norm once; projection is not incumbent measured end-to-end time because per-tensor transfer scheduling differs. Report full-group throughput directly if both arms complete. Compare same first-group pre-update loss/grad norms within observed backend repeatability; if mismatch investigate. A one-group synthetic comparison cannot show token efficiency or establish statistical confidence. Candidate prewarming excludes NS first compile from steady-state group timing; count it in session total. If full1b telemetry or peak headroom is unknown, or incomplete/failed arms, HOLD. Candidate may be slower because host offload still needs D2H gradients and H2D weights plus NS input/output copies. Require >=10% improvement in matched steady-state positions/sec with finite results and adequate HBM headroom for a tentative SPEED_CANDIDATE, otherwise MEMORY_ONLY / REDESIGN / HOLD. No automatic optimizer promotion. Report negative results and do not retry.

## DG-MUON-02: separate midstream migration design

Only after the engineering result is reviewed, prepare a separately approved checkpoint experiment. Locate and verify the actual latest completed AdamW checkpoint (not necessarily 100M), freeze its manifest/position/step/corpus and retain immutable rollback. Branch identical data/cursor and FP32 weights into A incumbent; B hybrid Muon with zero hidden momentum; C hidden momentum initialized from old AdamW first moment (record raw mapping, beta change and optional bias correction as a separately named choice). Optionally D 16–32-update blended parameter update with both states retained temporarily; use explicit decay once and predeclare schedule. Keep AdamW embed/norm moments and their bias-correction step, global absolute processed-position LR clock, separate Muon step and multiplier, correct global masked-label normalization. Maintain one update per physical parameter. Never substitute moments in old v1 schema or label it exact AdamW resume. Introduce explicit hybrid checkpoint schema with optimizer/group/clock/RNG/cursor/code pins, verify per-shard payloads before restore, atomic pointer and two durable generations. CPU exact restart and corruption tests, actual backend restart parity, and independent rollback test precede any live checkpoint run. Match same upcoming admitted packs across experimental arms without advancing the production stream; same count and held-out panels. Sweep multiplier only on dev then freeze, assess independent confirmation loss and verified task/stability retention, CU per same positions and CU to same loss. No original checkpoint modification or automatic launch. This pilot does not implement or authorize migration.

Keep raw receipts and generated runs outside Git as required by AGENTS.md. Commit a sanitized aggregate engineering report, exact source/recipe pins, reproduction commands and test status to the research branch, verify remote and report commit-pinned URI. Do not commit credentials, model weights or private data. 
