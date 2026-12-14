# DG-CODESIGN-01B: causal transformer CPU prequalification

Status: CPU_DIAGNOSTIC_PASS; POSITIVE_PUBLIC_DEV_SIGNAL; TRANSFER_AND_SCALE_PENDING.

The offline PyTorch implementation is a standalone research diagnostic, not a GDK hillclimb driver. It implements the schedule-only A/B/C comparison from REPORT.md. Source blob 10df9bf11ff6bb144dda55dda98d0c1c488cf9b6 matches the tested local git hash-object. CPU PyTorch 2.10.0+cpu; CUDA unavailable. The self-test passed (schedule permutation and common suffix, train/dev exclusion, shape and supervised counts, state transition oracles, causal prefix invariance, finite loss and normalization identity). Six 14,840-parameter smoke runs completed; strict accuracy was zero in all six.

## Public dev exploratory experiment

Command from repository root:
```sh
python research/dg_codesign_01/transformer.py --self-test
python research/dg_codesign_01/transformer.py --width 64 --layers 2 --steps 600 --batch 16 --roots 11 23 37 --normalization processed
```

104,216 parameters, AdamW, 600 updates, 96,000 processed positions and 76,800 supervised positions per arm/root. Each root has the same initial model and batch multiset across arms; fixed batch denominator, no dropout, 50 identical final instruction batches. Three task families: modular addition, running max and bounded inventory. Dev problems are hash-disjoint from training and shared across roots (96 public examples); greedy generation scores all intermediate states and EOS. Macro averages weight families equally.

| Arm | Before suffix macro strict | Final macro strict | Final micro strict | Terminal acc | Plain CE | Response CE |
|---|---:|---:|---:|---:|---:|---:|
| A | 28.7955% | 37.9430% | 37.1528% | 52.4306% | 3.141972 | 0.834143 |
| B | 37.5301% | 41.7026% | 40.6250% | 54.5139% | 1.232199 | 0.754173 |
| C | 39.3083% | 47.5937% | 46.1806% | 57.9861% | 1.216518 | 0.672473 |

Final macro strict per root (11,23,37): A 0.362787/0.427443/0.348060; B 0.395115/0.428520/0.427443; C 0.485991/0.481866/0.459955. C improves over A on every root, by +9.6507 pp on average, and reduces plain CE by 1.925454 nats. This is a public exploratory result from a small transformer with a narrow synthetic vocabulary. There are only three training roots and a shared dev set. No confidence or transfer promotion is warranted. The large plain CE difference is consistent with forgetting but requires direct measurement over the instruction-only stage; do not infer mechanism from the endpoint alone.

The supervised-denominator run was interrupted by the container execution timeout after A/root11 (macro strict 0.396193, plain CE 3.359921, response CE 0.781867); no paired comparison is available. Complete it before claiming robustness to loss normalization. An untrained four-step public shape smoke passed; no trained transfer run or protected seed was used. The current learned absolute position table has untrained positions at the longer four-step evaluation length, a confound for length extrapolation. Separate same-length held transfer from length extrapolation and train/equalize positional coverage or use fixed position encoding before the next qualification.

## Operator-capped local next gate

Width 256, 7 layers: 5,545,240 parameters (CPU construction verified). Run the self-test first, then a short CUDA parity/VRAM smoke under the operator's hard resource cap; set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python. CUDA has not been tested. Freeze roots and data manifest; keep protected evaluation roots in environment custody, run evaluator separately and never commit seeds or generated runs. The current optional transfer-seed CLI is for public shape diagnostics until a separate evaluator is in place. Freeze a primary training budget based on capped throughput, not on dev outcomes. Run 12 paired roots for A/B/C and complete both normalization arms. Record actual wall time, estimated FLOPs and peak VRAM. Add an identical held same-length split and separately report four-step extrapolation, with positional coverage controlled. Use the prior REPORT.md promotion criterion only on the independently held evaluation. Add per-family pre/post-suffix CE and accuracy at fixed intermediate stages to distinguish retention from acquisition. Do not launch paid resources.

Full repository pytest and Ruff remain blocked: git ls-remote failed with 'Could not resolve host: github.com' in the execution container; Ruff not installed. The standalone self-test and CPU runs passed as reported. No model weights or generated run logs committed.
