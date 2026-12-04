# DG-RSI-01: finite-kernel recursive distillation

Source inspiration: [arXiv:2611.30965](https://arxiv.org/abs/2611.30965). This is a discrete-action, frozen-teacher operator-distillation proxy, not a reproduction of test-time on-policy token-level self-distillation. No paid calls or Baby Goblin weights were used.

## Reproduce

From the repository root, with the optional neural dependencies:

```sh
python training/rlt_gym/rsi01/pilot.py --out /tmp/dg-rsi-01.json
python training/rlt_gym/rsi01/diagnostics.py > /tmp/dg-rsi-01-diagnostics.json
python -m pytest training/rlt_gym/rsi01/test_pilot.py -q
```

Four seeds (11, 23, 37, 53), 4,615 trainable parameters, Torch 2.10.0+cpu, one CPU thread. Three tests passed locally. The timed campaign itself consumed 7.819 CPU seconds; timing is machine-specific. Pilot source SHA-256: a6a65e1c8fa78501faac0f2494fa7d0f27b7c8b4384984acc015c8a7c70a08af. Full output from the local run SHA-256: 7af130e0f73ca1fcf93410071d1f32db6df811e3b1a0b4d9759a0507590908ec. Diagnostic output SHA-256: 17a54dd5fabdb71e0559fb44c92180e2e86e7800bb2a865f797f593188d9cc7d. The full JSON outputs are regenerable via the commands above; timing fields will differ.

## Protocol

The teacher is fitted on 768 warm-up roots. Adaptation uses 768 disjoint full input tuples, each evaluated at all eight prior-answer states (seven possible answers and the null state). Ordinary and distribution-shifted test sets each have 384 roots; no evaluation label enters the fitting routines. The OOD split holds out a feature conjunction within the same families; it is not family-held-out or semantic-equivalence-group-held-out. Split ID hashes are recorded in the run output.

For each root, let P be the frozen policy's 8-by-7 row-stochastic matrix, with K its 7-by-7 answer-to-answer submatrix. C targets PK, D targets PK². B uses a plurality of five independent samples from the initial-answer distribution with randomized tie-breaking. E replaces C's soft target with a verified correct one-hot target if any of five independently sampled proposals passes the environment check. Otherwise it uses C. F applies the same E targets to a weight-tied two-pass network. G uses C targets and the same two-pass architecture as F. A uses the exact supervised target and is a positive-control oracle-label baseline.

All students start from the same warm-up checkpoint within a seed and use 384 AdamW steps, 49,152 row presentations per arm. F and G use twice as many recurrent row-passes (98,304 versus 49,152); they match each other, not the other arms. Shared target construction uses 6,144 frozen-teacher forward rows per seed; E/F additionally use 30,720 verifier proposal checks, shared by the two arms. A/B/C/D/G cannot receive the E verifier targets. An automated test checks that B/C/D/G targets are invariant to changes in labels. This matches update and row budgets but does not establish equal FLOPs, token budgets, or per-arm end-to-end wall cost.

Evaluation uses a greedy initial readout plus five free-running sampled attempts (common random draws per seed/split across arms). Repair/break counts are pooled across transitions. An ever-correct metric is logged separately as an oracle upper bound, never used to select free-running answers.

## Results

Percentages below: average across the four seeds, except conditional repair/break rates which pool transition numerators and denominators.

| Arm | Ordinary greedy first | Ordinary sampled first | Ordinary sampled final | Repair | Break | OOD greedy first | OOD sampled final |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen teacher | 40.430 | 32.812 | 34.701 | 23.602 | 44.556 | 43.099 | 36.523 |
| A SFT | 49.089 | 41.016 | 40.560 | 29.015 | 42.543 | 35.156 | 30.794 |
| B vote | 41.146 | 37.240 | 38.672 | 17.181 | 26.709 | 46.354 | 42.578 |
| C adjacent | 40.299 | 32.096 | 33.919 | 22.849 | 44.201 | 44.987 | 36.393 |
| D power3 | 40.234 | 32.487 | 33.529 | 23.047 | 44.455 | 44.466 | 36.849 |
| E checked | 44.531 | 39.518 | 40.495 | 23.488 | 35.452 | 39.063 | 34.049 |
| F checked loop | 43.815 | 39.583 | 40.365 | 23.108 | 35.112 | 40.885 | 34.115 |
| G adjacent loop | 40.169 | 32.357 | 34.180 | 22.776 | 44.055 | 44.987 | 36.328 |

C/D do not improve ordinary accuracy; E improves over C, but falls below supervised A. B is the strongest measured OOD control, although this split is exploratory and no independent confirmation set has been used. A and E/F improve ordinary greedy accuracy but reduce OOD greedy accuracy versus the frozen teacher. Avoid choosing a post-training recipe on this experiment.

### Why recursive compression stalls

Exact frozen-teacher expected correctness on ordinary roots over five attempts: 34.7210%, 34.4053%, 34.4484%, 34.4504%, 34.4550%. Corresponding successive mean total variation distances (including transition from fifth to sixth): 0.089536, 0.013291, 0.002275, 0.000466, 0.000112.

OOD expected correctness: 36.7964%, 36.5058%, 36.6465%, 36.6635%, 36.6726%. The teacher has no meaningful accuracy gain to distill through exact powers here. In this finite setting, the difference in expected correctness of any fixed bounded correctness indicator between two answer distributions is bounded by their total variation distance. Exact backup may faithfully compress an unproductive kernel. Approximate neural projection need not preserve this bound relative to the original teacher unless its own approximation error is accounted for.

## Next gate: DG-RSI-02

1. Qualify a productive repair teacher before fitting: measure exact or sampled paired improvement, conditional repair and regression, and transition saturation at 1/2/4/8 attempts. Include a constructive positive-control kernel with known multi-step gains.
2. Use existing RLT train-only verified traces or a locally available Baby Goblin checkpoint with a separately frozen evaluation manifest. Match oracle-label access, generated tokens, training steps, and measured compute as distinct budgets. For two-pass latent controls include a compute-matched one-pass control.
3. Add on-policy reference regeneration and token-level response-only KL/CE, preserving the original RLT environment verifier and replay provenance. Compare frozen, moving-reference, and verifier-selected teachers.
4. Evaluate on genuinely fresh lineage groups and family-held-out problems. Report per-root paired effects and seed variability; freeze thresholds on calibration only. Keep verifier-free accuracy and verifier-assisted selection separate.

Promotion requires demonstrated positive teacher repair headroom, student recovery of that headroom at lower inference cost, and a separately confirmed fresh-root transfer benefit. Current evidence is a negative pilot for unconstrained operator powers, with a useful verifier and plurality baseline. Full repository CI has not been run locally.
