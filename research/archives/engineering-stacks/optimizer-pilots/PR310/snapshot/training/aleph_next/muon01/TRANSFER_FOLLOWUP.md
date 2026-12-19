# DG-MUON-01B: transfer break-even and retry plan

Status: analytical follow-up, TPU HOLD. Prior attempt evidence pinned at bff207fa04a24dd69a25c187530e6f75deeb521b. Remote branch verified. No new allocation, spend, model access, or production change.

## What the attempt established

The CPU reference check, Ruff, CLI guards, and Aleph tests passed per the operator report. Full suite had one reported Windows CRLF failure. The v5e-1 allocation timed out without provisioning; another assignment was active. The provider's exact reason is unknown. Zero pilot CU charged. All TPU benchmark arms remain unrun. The host orchestrator run_dg_muon01_pilot.py is not present in the pinned repository tree, so watchdog implementation could not be independently reviewed; the report records its observed arm/disarm times. Retain this attempt as a distinct negative allocation receipt. Do not touch the existing assignment or automatically retry.

## Analytical bound for equal-token savings

Historical selected matrix/optimizer benchmark: ~5.9 s D2H FP32 accumulated gradients, ~1.8 s host AdamW, ~3.1 s H2D weights (10.8 s total). Its projected group time was 42.05 s; historical completed Stage-1 full-group mean of 5184.3 positions/s corresponds to 50.564975 s per 262144 positions. Combining the two historical receipts is a sensitivity calculation, not an observed phase decomposition of the sustained run.

Assuming unchanged forward/backward and transfers, removing all host optimizer computation would yield at most 50.565/(50.565-1.8) = 1.03691x (3.7%) on the sustained reference, or 1.04472x on the projected group. A 10% throughput gain needs savings of 4.5968 s or 3.8227 s respectively. The replacement optimizer phase would need to fit within 6.2032 s or 6.9773 s, starting from the 10.8 s historical phase. The 9.0 s of old transfers alone exceed either target. Current DG-MUON-01 candidate retains those transfers and additionally sends BF16 Newton-Schulz input and returns BF16 direction, so a 10% same-token throughput win should not be assumed. Keep the original arm for empirical falsification; focus further engineering on transfers. A quality win at equal tokens is a separate hypothesis.

Arithmetic replay:
```python
p, m = 999352320, 898629632
o = p-m
t = 262144/5184.3
assert round(100*(t/(t-1.8)-1), 2) == 3.69
assert round(10.8-(t-t/1.1), 3) == 6.203
assert 4*p == 3997409280
assert 2*m+4*o == 2200150016
assert round((1-(2*m+4*o)/(4*p))*100, 2) == 44.96
assert round((16_909_336_064*.85-13.5e9)/1e9, 3) == .873
```

## Zero-CU work and candidate ladder

A. Retain host FP32 AdamW as baseline; separately time D2H, norm/clip, CPU elementwise update and H2D including sync. B. Retain existing offloaded Muon with FP32 host momentum and additional NS transfers. C. Add transfer-only AdamW experiment: accumulate gradients in existing FP32 device buffers, transmit BF16 copies of eligible hidden matrix gradients, retain FP32 fallback gradients and master/moments. Compute global norm on original FP32 gradients or explicitly track the numerical effect of the altered path. Quantized transmission is a new numerical arm; no production promotion based on bandwidth alone. D. Explore device-resident BF16 hidden momentum and FP32 accumulated grads, global norm/clip before momentum, BF16 NS direction D2H, host FP32 master applies decoupled decay and update, then sends working weights back. Keep embed/norm AdamW on host. Record explicit BF16 momentum quantization and checkpoint dtype. This avoids hidden FP32 gradient D2H and extra NS H2D. A mixed resident subset or separately qualified lower-memory accumulation could be required.

For D the nominal D2H payload becomes 2*m+4*o = 2.200 GB vs 3.997 GB, 45% lower; proportional transfer-only estimate 3.247 s rather than 5.9 s, not a measurement. Full BF16 momentum adds 1.797 GB persistent HBM, while the previous 13.5 GB peak leaves only 0.873 GB beneath the 85% guard using 16,909,336,064-byte conservative limit. Full residence is therefore HOLD; even that arithmetic ignores workspace, reservations and allocator behavior. Start per-matrix and small selected resident sets, not full allocation. Explore reduced accumulator footprint only as a distinct precision/layout change with matched stability/restart checks. Never substitute BF16 for FP32 silently. A production speed candidate requires measured total group time, compilation amortization, actual billed CU, and safe peak memory. Avoid extrapolating CUDA bandwidth or throughput to TPU.

If the RTX 5080 is available and explicitly approved for local testing, run a zero-Colab-CU synthetic shape-streaming sweep (2048 shapes, optionally 3072 shapes) of CPU vs CUDA AdamW and Muon math, pageable vs pinned copies, transfer-only BF16 and resident-momentum candidates. Measure synchronized phases, exact FP32/FP32 control agreement and quantization error on representative correlated, rank-deficient, zero and anisotropic matrices; cap local memory and wall, no full2B, no real checkpoint. Use separate process and keep raw receipts outside Git. It only selects candidate designs, never qualifies TPU.

CPU migration fixtures may be prepared in parallel as a separate gated research change (no checkpoint download). Preserve old schema and immutable checkpoint, explicitly separate global clock/AdamW fallback bias-correction and new Muon step; zero vs raw old first-moment mapping distinct, test interruption, malformed schema/group/dtype and rollback. No production switch until separate measured engineering and quality qualification.

## Next allocation gate

Wait for a clean zero-active-assignment window or explicit authorization from existing runtime owner for a safe, bounded idle window. Never interrupt a running training job or allocate a second TPU automatically. The previous allocation attempt is closed; any new paid attempt needs explicit approval. Verify live balance/rate and independent controller capable of stopping only the named pilot. At last observed rate 3.43 CU/h, 1 CU covers 1049.56 s; floor to 1049 s and reserve 120 s. Target <=900 s from billable assignment (0.8575 CU at that rate), including import, compilation, timing and teardown; separate external deadline from process timeouts. If allocation fails, no retry. Prioritize width-2048 shape phase decomposition and matched incumbent/offloaded Muon full1b if budget covers both, optional width-3072 shapes last. New arms C/D need implementation and CPU guards before launch. One group is screening only. Verify peak telemetry, do not confuse current sampled HBM with peak. Publish sanitized timings/negative results and commit-pinned tests, no raw generated runs or credentials.

## Validation / limitations

Scalar calculations evaluated in JavaScript and matched the arithmetic above. This is a design report, not an implementation of C/D or migration, nor a new benchmark result. Prior operator tests are reported from the pinned report, not rerun here. No full checkout or repository test rerun for this documentation-only change. No production files changed.
