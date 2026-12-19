# DG-MUON-LOOP: optimizer placement on Aleph's physical blocks

Status: CPU placement and reference parity PASS; CUDA comparison and checkpoint qualification HOLD. No accelerator allocation or production training performed.

Parent CUDA02 preparation: 1c61f081315e87033d1fa047bd983caa0aa6d521. CUDA01 empirical report: abdee3c14ce423e0cbb86a1a0f139ebaf9a36614. Read AGENTS.md and CUDA02.md before execution.

## Frozen geometry and placement

The experiment is restricted to the existing Direct-A schedule R=2, S=1, with 14 physical blocks and 24 executed blocks. The core comprises physical blocks 1-10. The fixed-depth arm comprises input block 0, answer blocks 11-12, and output block 13. The answer blocks are only non-recurrent under this pinned S=1 schedule; changing answer depth requires a new placement contract. Tied embedding/head and all RMSNorms always use AdamW. Every physical parameter has one owner and one optimizer update after all recurrent visits and microbatches. No changes to the forward schedule, recurrence sharing, gradient normalization/clipping, Muon direction, or base learning rates.

| arm | Muon physical matrices | Muon parameters | AdamW parameters | FP32 optimizer bytes | masters + optimizer bytes |
|---|---:|---:|---:|---:|---:|
| adamw | 0 | 0 | 999352320 | 7994818560 | 11992227840 |
| muon | 98 | 898629632 | 100722688 | 4400300032 | 8397709312 |
| muon_core | 70 | 655360000 | 343992320 | 5373378560 | 9370787840 |
| muon_shell | 28 | 243269632 | 756082688 | 7021740032 | 11019149312 |

These are exact payloads, excluding allocator overhead, temporary workspace, activations and copies. At width 1024, total parameters = 275018752. Core-only Muon saves 2.62144 GB of optimizer state vs AdamW at full width and costs 0.97308 GB more than the existing all-hidden-matrix hybrid. Shell-only Muon saves 0.97308 GB vs AdamW. Never lower the host reserve to force a fit.

optimizer_placement.py provides an independent exact shape ledger and a sorted name/shape/site/algorithm SHA-256 assignment. run_cuda02.py verifies actual meta-model shapes against that ledger before allocating full weights. The actual optimizer must match the ledger and actual FP32 moment bytes. Preflight and group receipts include placement identity. Existing adamw and muon semantics remain unchanged; tests verify prior behavior. Invalid names, invalid shapes, duplicate names, unknown arms and incomplete native layouts fail closed. The new module is a qualification dependency; no production checkpoint format change.

## CPU test receipt

Local isolated files, PyTorch 2.10.0+cpu:
- python -m pytest -q test_optimizer_placement.py: 13 passed (2.04 s). Four exact layout tests, one invalid-layout/map test, four matched 3-step reference-optimizer tests (12 total updates, 96 parameter comparisons plus moment checks), four shared core autograd/one-update tests.
- python streamed_cuda.py: previous standalone 6-reference-update / 24-parameter test PASS, including chunk bound and nonfinite invalidation.
- python -m py_compile *.py: PASS.
- run_cuda02.py --help in correct repository-relative scratch layout: all four arms accepted by parser. Missing execute/watchdog guard: exit 2 for all four arms, no receipt created.
- Full repository pytest and Ruff UNRUN: local GitHub clone/ls-remote fails DNS (Could not resolve host: github.com); Ruff unavailable in this environment. Isolated checkout only. Actual native model meta instantiation, CUDA, full model update, checkpoint restart and real-data learning not tested. Rerun full checks in operator checkout.

Locally tested source Git blob pins:
optimizer_placement.py 6deab93deaf83ca4a5ede43c3675e8ccc9b32e60
streamed_cuda.py 20988592648cc6f4b8d7e13c0f171005f4806714
run_cuda02.py 6cb6878b0215956b626366bdb80162a1ce25ad1d
test_optimizer_placement.py d079a90ef6c55540ea1584664d47ecde9ffffe29

## Next 5080 agent run

Use the existing CUDA02 resource and thermal gates, independent process watchdog, distinct external receipts and clean pinned checkout. Zero Colab CU. Do not run concurrently with ongoing GPU work; do not kill another task. No active checkpoint access or production optimizer switch.

1. Rerun CPU tests and full repo lint/test. Complete the original full-width CUDA02 muon update smoke and full 128-microbatch group if not already verified; preserve any previous results.
2. Screen all four arms at width 1024 using identical initial seed, same synthetic 128 microbatches, three full groups each, separate fresh processes. Match width, group count, dtype, remat, learning rate, data, GPU/host limits and receipt contract. This is a throughput/memory/numerical screening, not learning quality. Compare first pre-update loss and norm; report group time, D2H, NS roundtrip, sync, peak GPU memory, host RSS/commit, allocation digest and state bytes. Confirm all finite. If hardware guards prevent an arm, retain its HOLD instead of changing the cap.
3. If safe, compare full-width muon and muon_core, two-microbatch smoke first, then one full 128-pack group each, then sustained groups as authorized. Full-width adamw/muon_shell only if real host preflight passes. For example:
   
   python training/aleph_next/muon01/run_cuda02.py --execute --outer-watchdog-confirmed --arm muon_core --width 2048 --groups 1 --microbatches 2 --gpu-cap-gib 12.5 --host-reserve-gib 1.5 --wall-seconds 600 --out /external/receipt/loop_core_smoke.jsonl

   Replace the receipt path with an actual external path and use --outer-watchdog-confirmed only when armed. Do not silently reuse synthetic positions as real tokens.
4. Once checkpoint compatibility is independently qualified, prepare a real matched continuation experiment from a verified common immutable checkpoint. Use identical admitted packs, masks, labels, token clock, fixed schedule and independent held-out evaluation. Preserve fallback AdamW moments/counters; record Muon momentum initialization and separate clock by physical group. Any change of optimizer family or placement requires a new schema and explicit migration; no reusing fake variance, silent state reset or advancing production cursor. A/B/C/D learning comparisons need matched LR-selection budgets on dev and independent confirmation; compare NLL and verified task success per position and per measured compute. Synthetic results cannot select a production optimizer. No real run authorized by this preparation.

## Later signal extraction

Do not add Floodgates or BPD/VPD interventions during CUDA02. After the training/checkpoint path passes, keep core visits separately keyed and aggregate gradient-direction alignment across visits, per-group update RMS and spectral rank, hidden-state stability at R=1,2,4,8 with fixed S=1, and verifier-conditioned BPD/VPD intervention effects. Use matched-rank random and ordinary LoRA controls, independent roots and capped streaming statistics. Preserve native Floodgates KV semantics. Orthogonalization of an update is not a proof of better recurrent Jacobian conditioning or stability. Record gains and negative results separately. Future answer-depth experiments must treat blocks 11-12 as their own potentially recurrent group.

Commit code and sanitized summary/test status to the existing research branch; verify the exact remote head and PR #310. Never publish generated runs, private checkpoints, credentials or hidden evaluation roots.
