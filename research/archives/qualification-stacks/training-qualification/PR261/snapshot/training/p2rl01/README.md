# P2RL-01: pretraining-to-RL proxy

Motivation: https://arxiv.org/abs/2607.16097. This standalone pilot uses masked synthetic answer prediction as a proxy for pretraining, then matched SFT and a contextual bandit with exact reward. It is not a replication of chess or language-model scaling, nor a validated BPD or LDT implementation.

## Protocol

Operand triples are grouped before splitting, so all four operation variants remain together. Fixed split seed 1729, disjoint pre/SFT/RL/dev/confirm pools (384/128/384/128/307 roots, respectively). Four model seeds, shared root split. Completion objective predicts ((a op1 b) op2 c) mod 11 with + and multiplication. GRU state is recurrent; evaluate at depths 1, 2, 3. Adaptive arm sends half of each batch to depth 3 based on first-loop entropy, the rest to depth 1. All active arms use 64 GRU cell-example calls per batch. This is a recurrence budget, not exact FLOP parity (adaptive routing adds overhead). All four RL arms sample four actions per root, use leave-one-out reward advantages, and share data seeds; shuffle has its own RNG. The SFT arm uses oracle labels and is a privileged comparator. Frozen is a zero-update reference. Drift is detached cosine distance from initial state to first loop, with normalized weights. Shuffled drift controls weighting effects. It is a proxy hypothesis, not BPD integration.

Pretraining snapshots share a lineage (0, 16, 64 updates, 32 target positions per update). Each receives identical SFT recipe (16 updates). Post-training snapshots at 0, 8, 32, 128 updates. Evaluation includes pass@1, expected IID pass@16, NLL, bottom-three correct-action recovery and wrong baseline-argmax amplification (>0.05 absolute probability increase). The dev pool is used for pretrain NLL and smoke tests. No confirmation-driven tuning in this pilot. Report per-seed metrics; do not treat shared roots across model seeds as independent observations.

## Execute

From the repository root with the neural extra installed:

    python training/p2rl01/p2rl.py --smoke --seeds 1 --out /tmp/p2rl-smoke.json
    python training/p2rl01/p2rl.py --seeds 4 --out /tmp/p2rl-pilot.json

No providers, credentials, or GPUs are used. CLI constrains seeds and uses one Torch thread. CPU-only PyTorch recommended. Receipts include source SHA256, device, timing and per-cell records. Run qualification checks before promotion. Report missing artifacts as blocked, never synthesize receipt evidence.

## Pilot observation

Executed locally with torch 2.10.0+cpu, 4 seeds, 912 rows, 1228 confirmation expressions per row, 19.392 seconds. Source SHA256 e2c5e8abf5ee27f8d94deba6c92d7ab853784a6d61e9369c45105be8a9326435. Mean depth-two pass@1 in percent:

| Pre target positions | Post-SFT | Ordinary RL | Drift RL | Shuffled drift | Adaptive trained, depth 2 |
|---:|---:|---:|---:|---:|---:|
| 0 | 14.68 | 15.37 | 15.09 | 15.29 | 15.31 |
| 512 | 15.74 | 15.55 | 15.35 | 15.66 | 15.37 |
| 2048 | 15.80 | 16.37 | 16.98 | 16.00 | 16.27 |

The strongest exposure's drift arm is promising; low accuracy, four seeds, shared root split and non-monotonic slopes prevent any scaling or mechanistic claim. This receipt summary is transcribed from local execution; the full JSON can be reproduced by running the command.

## Next experiment: P2RL-02

Freeze this pilot and fresh confirmation roots before changing hyperparameters. Replace modular data with independently verified multi-action Boolean or proof-repair tasks. Calibrate candidate features on development roots only. Compare drift against entropy, uniform and shuffled signal. Match optimizer steps, sampled actions, recurrent cell calls and instrumented forward/backward FLOPs. Use 8+ paired model seeds and paired root/seed bootstrap, report adverse cases and negative controls. Test exposure-by-log-compute and recurrence-by-log-compute interactions; require prospective confirmation before any Aleph training. If actual checkpoints are accessible, read pinned lineage hashes, tokenizer, actual nonpadding target counts, architecture and optimizer metadata, and run a CPU-only evaluation first. Do not download or train paid models automatically. No GPU spend authorized by this pilot.
