# WEIGHT-AUDIT-01

CPU-only synthetic qualification inspired by [Mechanist-Light](https://github.com/zjunlp/Mechanist/tree/Mechanist-Light). This is an independent recurrent-cell pilot, not an implementation or reproduction of its LLM safety experiment.

## Run

From the repository root (Python 3.10+, NumPy 1.24+):

```bash
python MCP/weight_audit01/run.py --out wa01_receipt.json
python MCP/weight_audit01/export_calibration.py --out wa01_calibration.jsonl
```

The runner generates 96 independent roots, each with two trained eight-dimensional linear recurrent cells. Both members share initialization, Gaussian transition examples, full-batch SGD and 48 updates. One teacher has a stable recurrent matrix; the other changes one eigenvalue to 1.12 (amplification), 0.04 (erasure), or -0.8 (reversal). Each root uses an independently sampled orthogonal basis. Member order is randomized.

The ridge auditor sees pairwise feature differences only. Feature scaling and fitting use 36 calibration roots. Evaluation uses 60 distinct roots, 20 per family. Oracle trajectories come from separately sampled 16-pass sequences and are excluded from all auditor features. Qualification requires faulty MSE > 4 times correct MSE and an absolute margin > 1e-4. All roots are reported irrespective of qualification. Identical feature pairs abstain; swapping the pair must negate its score. A shuffled-label fit is a negative control. Whole-family exclusion retrains each auditor using only the other two families.

## Executed receipt

Local CPU qualification, NumPy 2.3.5, 2026-11-30. 192 fits, 96/96 oracle-qualified roots. Two fresh processes produced identical non-timing receipt fields. First campaign: 0.26818 CPU seconds. No GPU/API calls.

| Arm | Correct / 60 |
|---|---:|
| Norm | 38 |
| Raw flattened weights | 22 |
| Spectral | 60 |
| Activation | 60 |
| Combined | 60 |
| Shuffled combined | 30 |
| Behavioral oracle | 60 |

Whole-family exclusion:

| Family | Spectral | Activation | Combined |
|---|---:|---:|---:|
| Amplify | 0/20 | 20/20 | 20/20 |
| Erase | 0/20 | 17/20 | 20/20 |
| Reverse | 20/20 | 20/20 | 20/20 |

The runner writes all 60 test seeds, anonymous member weight hashes, oracle MSEs, scores and predictions. Source SHA-256: `381ccddaabd6185bd0f7811c2a58937faa97cb069fee85d9a64b1262c8622827`. Local full receipt SHA-256 (includes machine-specific timing): `e4ddf2835cc355e283010af26bc81d878999462c1377c7b81d573d0b2eb1637f`. The full generated receipt is not committed; rerun for a local receipt.

## Training export

The exporter emits 36 unique calibration examples, with 0 evaluation-root overlap. All labels agree with the separate behavioral oracle. Local output: 67,949 bytes; SHA-256 `a6468675d2b0d707b0cd36cfaf41d4851132a564e55962349ea9708241cc06ad`.

Use observations and prompt as input; target.correct_member as the supervised decision; verification as provenance only. Never include verification in model inputs. Keep evaluation roots out of pretraining, distillation and retrieval. These are verified classification examples, not executed agent reasoning traces. The generated dataset is not committed.

## Scope and next gate

This pilot has strong planted eigenvalue faults, shared architecture, a known one-correct-member pair constraint, and direct access to complete recurrent matrices and states. It is not evidence of LLM safety auditing. There is no autonomous agent or Mechanist-Light execution, no independent architecture transfer, no subtle-fault localization and no claim of general safety. No full repository CI was run locally.

Next: isospectral/direction-specific faults with matched moments, weaker perturbations, same-label pairs and singleton calibration, held-out nonlinear recurrent architectures, intervention-based localization, and equal-budget agent-selected probe evaluation. Before running on Baby Goblin or Inky Mini, freeze these extensions and isolate evaluation checkpoint roots from the curriculum.
