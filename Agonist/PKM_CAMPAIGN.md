# DG-PKM-05 through DG-PKM-14: bounded CPU campaign

## Receipt

This executes development probes of all ten follow-on directions in PKM_RESEARCH.md. It does not constitute a full scaling-law fit, a sealed confirmation campaign, or a Baby Goblin checkpoint evaluation.

- 61 trained endpoints: 21 router fits, nine sequential-memory endpoints, 16 scaling cells/seeds, 15 frozen-backbone adapter fits. Together with the prior 75, the cumulative campaign contains 136 trained endpoints.
- Seeds 41, 53, 67, except the scaling diagnostic, which uses 41 and 53.
- CPU-only PyTorch 2.10.0+cpu, NumPy 2.3.5, one PyTorch thread; 14.11058363 process CPU seconds for the new campaign.
- 20/20 targeted tests passed (13 original plus seven new).
- No model endpoint, paid API, GPU, live checkpoint, or corpus mutation.
- Tested source Git blob: Agonist/pkm_campaign.py = 0a01d6c8401e64c2e61d74343552e797e03543bd; tests/test_pkm_campaign.py = 00a9215dbcc52d572f67327dda042e6b9cdd5416. Both remote blob hashes matched.
- Source SHA-256: 012192b9d375827cd7c7bdeb8284850f0c63ce1338417d07e1924c76158959da.
- Raw campaign.json SHA-256: e0efa762436b10c9491367f3bdbe44e9c4a65f090a3c96b2fb6cbf837bf93230. Archive SHA-256: ea466a1439294978557458ac32e419e81e044a4cb16b7fdd8a429ac2620a5290. Raw generated runs are kept outside Git per Agonist's custody guidance. Timings depend on host and are not byte-reproducible.

From repository root:

```sh
python -m pytest -q tests/test_pkm01.py tests/test_pkm_campaign.py
python -m Agonist.pkm_campaign --out runs/pkm05-14/campaign.json
```

Use a fresh path. The JSON includes each seed, endpoint, timing, task spec, intervention, and quantization measurement.

## 05–06: discovery and routing stability

All arms receive 300 AdamW updates of batch size 64. The metadata loss uses equivalence classes of visible entity/relation labels, not a prescribed address. A fully shuffled equivalence-class control uses the same auxiliary loss. Canonical supervision supplies explicit target addresses and is an oracle-like positive control.

| Arm | Mean fact accuracy | Mean two-hop accuracy | Effective rows | Occupied rows |
|---|---:|---:|---:|---:|
| cold | .32292 | .11411 | 146.66 | 215.67 |
| metadata | .49805 | .26847 | 276.06 | 357.00 |
| shuffled | .56836 | .30350 | 244.69 | 327.67 |
| anneal | .48438 | .25142 | 230.50 | 312.33 |
| balance | .48242 | .23532 | 297.95 | 400.67 |
| soft_warmup | .28451 | .09706 | 119.08 | 165.67 |
| canonical | 1.00000 | 1.00000 | 453.11 | 512.00 |

The shuffled control outperforms structured metadata. These data support an auxiliary diversification hypothesis, with insufficient evidence for semantic factor discovery. Load balancing helps; this particular dense-to-hard warmup does not. Dense warmup touches more value rows than its logged top-k coverage, which is explicitly recorded as train_top_rows.

## 07: discrete recurrent handoff and interventions

Canonical router: 100% one-, two-, three- and four-hop path accuracy on each seed. Mean novelty fraction .992306. Replacing novel retrieved values reduces two-hop accuracy to .017992; replacing count-matched random retrieved values gives .019886. Only 39 of 2,112 examples contain both repeated and novel addresses. All 39 were correct in the clean run; the three per-root mixed-stratum counts are 13, 11, 15. Replacement preserves weights at selected positions, while random masks match count and merely record mass (not exact mass matching). Near-universal novelty prevents attribution of a distinctive novel-row effect. This is explicit discrete handoff, not a latent recurrent Transformer.

## 08: memory interference

| Arm | Old accuracy before | Old accuracy after | New accuracy after | Bank bytes | Examples |
|---|---:|---:|---:|---:|---:|
| shared | 1 | .25521 | .88086 | 131072 | 20480 |
| disjoint | 1 | 1 | 1 | 262144 | 20480 |
| replay | 1 | .91211 | .22396 | 131072 | 30720 |

AdamW optimizer tensor bytes: 262148, 524292, 262148 respectively. Shared and replay banks lack a domain identifier; independent worlds can assign different answers to the same address, so simultaneous exact retrieval is impossible for conflicting facts. The disjoint arm receives an explicit domain offset and twice the bank storage. Replay also receives extra examples. This is an interference diagnostic, not a matched-resource win.

## 09: scaling diagnostic

Eight width/key/pass configurations (width 16/32, keys 8/16, passes 2/4) on two seeds, 60 updates per cell, one PKM mechanism. Hold out (32,16,4) from a log-linear fit. Predicted loss 4.280191; observed 4.275708 and 4.322599. Overall test accuracy range .005682–.024148; chance .015625. A near-chance loss plateau can fit well without predictive value about scaling. No architecture ranking or exponent claim. Equal-CPU, equal-active-FLOP and equal-total-storage comparisons remain separate gates.

## 10: verified curriculum wiring

72 root records, 48 train and 24 development, with deterministic task specs and independent formulation checks for modular arithmetic, two-step graph traversal, symbolic rewrite and game-state decisions. All agree with the verifier and training_ready=false. This is root-disjoint within the same generator families; proof repair, family-level confirmation, learner transfer, and rights/corpus admission remain separate gates.

## 11: CPU mmap read microbenchmark

16,384 rows x 64 dimensions; 256 queries x 16 rows; 25 warm repetitions per seed. Mean of three seed medians; storage includes row scales for INT8.

| Format | Stored bytes | Logical gathered bytes | p50 ms | p95 ms | Argmax agreement |
|---|---:|---:|---:|---:|---:|
| FP32 | 4194304 | 1048576 | .180159 | .214380 | 1 |
| FP16 | 2097152 | 524288 | .687624 | .790700 | 1 |
| INT8 | 1114112 | 278528 | .235652 | .335797 | .998698 |

INT8 saves 73.44% of bank storage relative to FP32, including scales, but this NumPy gather/dequantization path is slower than FP32. FP16 also pays conversion overhead. This is a host microbenchmark; first-read timings are not certified cold-cache timings, and no physical bandwidth or RSS claim is made. Row scales are in RAM, not themselves mmap-backed.

## 12: frozen toy-backbone adapter

| Adapter | Parameters | Held-out accuracy |
|---|---:|---:|
| frozen baseline | 0 | .12891 |
| dense | 408 | .79688 |
| rank-four linear | 96 | .59896 |
| four-expert proxy | 544 | .66667 |
| product-key proxy | 264 | .32943 |
| hash lookup | 128 | .17839 |

All trained arms receive 150 updates. Labels are produced by a seeded linear teacher. The dense and low-rank adapters have a structural advantage on this task, and sizes differ. The actual Baby Goblin checkpoint and corpus are unavailable in this execution environment. No checkpoint performance or LM loss claim.

## 13: adaptive retrieval depth

Confidence-only calibrated threshold: .277344 accuracy, four passes. Fixed depths 1/2/3/4: .303385/.250000/.229167/.277344. Visible-length scheduler: 1.000000 at 2.449219 mean passes. Shuffled length: .261719 at 2.450521 passes. The confidence thresholds all exceed the typical confidence of these logits and select four passes. Confidence alone omits task length, so this is a negative control about task semantics and calibration, not a fair adaptive policy frontier.

## 14: quantization

Per-row symmetric INT8 quantize/dequantize of learned keys and/or values. Keys only and joint key/value quantization preserve every top-1 prediction and every two-hop answer on the 2,112 development examples, although full ordered top-k rank agreement is .914299. Values only preserves all row ranks. Mean maximum logit error: keys .000206, values .004909, joint .004908. Quantization is simulated by dequantizing into FP32; integer execution and export manifest parity are untested.

## Local operator handoff

Use this branch on the user's CPU machine. Preserve the current pretraining run. First reproduce the campaign in a fresh output directory, pin the exact torch/NumPy versions and compare accuracy/count receipts. Then allocate a separate checkpoint copy and run the smallest verified residual-adapter trial only after the checkpoint format, tokenizer, architecture, free disk and allowed RAM are confirmed. Compare a no-adapter baseline, equal-parameter dense and low-rank adapters, MoE and PKM. Evaluate held-out language loss and verified research tasks. Keep all run outputs and weights outside Git. Do not start a paid provider or displace an active GPU/TPU run.

Promotion remains blocked by the shuffled-address control, lack of exact mass-matched recurrent intervention power, conflicting-domain resource mismatch, near-chance scaling cells, untested generator-family transfer and live checkpoint evaluation, CPU gather slowdown, and inadequate adaptive-halting calibration. Quantization is the positive implementation lead. Preserve all negative results.
