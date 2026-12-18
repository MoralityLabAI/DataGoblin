# P2RL-02: sequential Boolean reasoning

Follow-up to P2RL-01 and arXiv:2607.16097. Frozen CPU-only eight-seed exploratory pilot. The primary outcome is exact four-action trace accuracy, not final-bit accuracy. A terminal reward is awarded only when every action matches the independent Boolean oracle.

## Design

Five input bits and four operators (AND, OR, XOR), evaluated left to right. All 2,592 circuits are enumerated. Operand patterns and their complements share a split group; operator variants never cross that group's split. Five groups pretrain, two SFT, four RL, two development, three confirmation (486 circuits). Fixed split seed 260716097. Only 16 total groups; inference beyond the sampled partition is limited. The GRU sees the entire circuit, last emitted bit and action index; it is not constrained to use the current operator and operand. This permits memorization. The pretraining proxy is supervised trace prediction on disjoint inputs; positions count presentations, not unique tokens.

Paired nested pretrain exposures 0, 512, 2048 positions; eight matched SFT updates before six post-training arms. Ordinary RL, drift, shuffled drift, entropy, adaptive recurrent RL, oracle SFT comparator. Four sampled rollouts per RL root; fixed 16 roots per optimizer update. Leave-one-out group reward advantage. The adaptive arm assigns depth 3 to half the batch and depth 1 to the rest using first-loop entropy. Other arms use depth 2. Each active update uses 512 recurrent cell-example calls. Oracle SFT is a privileged comparator with repeated teacher traces. Step 0 serves as the frozen reference. No paid inference or model access. Fixed budgets were chosen for inexpensive CPU qualification; 32 updates instead of a large scaling sweep.

Development at 0,8,16,32 updates; confirmation at start and end, depths 1,2,3 and adaptive routing where relevant. Pass@16 is analytic IID expected trace success at fixed depth; adaptive route depends on other batch members, so no IID likelihood is reported for it. Compare paired seeds and paired seed/operand-group bootstrap with 10,000 resamples. Treat the crossed interval as descriptive given only three held-out groups. No post-result hyperparameter selection.

## Local execution

    python training/p2rl02/gym.py --smoke --seeds 1 --out smoke.json
    python training/p2rl02/gym.py --seeds 8 --out pilot.json
    python training/p2rl02/analyze.py pilot.json summary.json
    python -m pytest -q tests/test_p2rl02.py

PyTorch 2.10.0+cpu. Eight seeds, 1,488 metric records, 26.1428 seconds. Four tests passed. SHA256 of executed gym: e4f2b727b2cc8f35e409e7d23c9c7eb068da6c00f8363e7269479db8e47a2a2b. Full raw pilot receipt SHA256: 2bd3d5118dcf6d7f3e37ef2f597be441855a132636c5689736a0ac73b26a5552. Raw receipt includes runtime, so a new run's file hash differs.

| Pre positions | Start | RL | Drift | Shuffle | Entropy | Adaptive trained, depth 2 | SFT |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 19.676 | 13.735 | 13.735 | 13.606 | 13.735 | 14.146 | 16.692 |
| 512 | 20.499 | 14.789 | 15.098 | 14.789 | 14.943 | 14.892 | 16.075 |
| 2048 | 19.573 | 14.120 | 14.120 | 14.017 | 14.120 | 14.043 | 15.586 |

Paired drift-minus-RL at 512 positions: +0.309 pp, seed bootstrap [-0.334,0.926], crossed bootstrap [-0.566,1.620]. At 2048 positions, zero mean difference. Ordinary RL dev slopes per doubling: -1.138,-0.829,-1.042 pp. No arm improves over baseline at any exposure. All arms have identical profiler-counted matrix multiplication FLOPs: 9,191,424 per update, from a single profiled step per arm. Total supported profiler counts RL 9,263,706, drift/entropy/shuffle 9,263,834, adaptive 9,266,778, SFT 9,263,578. This omits unsupported operations, not hardware-level FLOP parity.

The negative result does not refute the source paper. It identifies a failure of this tiny policy under a severe operand-family holdout. No evidence for a beneficial drift selector or monotone exposure-dependent RL slope.

## P2RL-03: structural transfer and failure diagnosis

Preserve these receipts and open a new experiment. Freeze new splits of longer Boolean circuits (at least 32 disjoint structural groups). Compare full-context GRU with a local-gate shared-cell model receiving the previous emitted bit, current operand, and operator only; include a width-matched full-context arm and an exact interpreter as ceiling. A teacher-forced next-bit policy should not be evaluated as a complete-trace policy. Separate training accuracy, IID new combinations, operand-held-out, and length transfer. Use supervised learning to verify the local gate transition first; include uniform RL and terminal versus stepwise verified rewards; only consider drift/entropy feature weighting after positive held-out RL slope. Match sampled action budget and report measured arithmetic, wall time and memory. Use eight paired seeds and crossed cluster bootstrap. Freeze all thresholds on dev, run new confirmation once. No Aleph checkpoint training or paid GPU use before this gate. A positive result would establish a usable synthetic instrument, not the paper's scaling law. 
