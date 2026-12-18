# P2RL-03 through P2RL-09

Motivation: arXiv:2607.16097 and P2RL-01/02. CPU-only finite-state policy experiments. 3,768 evaluation records across seven stages, 122.695 recorded wall seconds for final source-matched runs, six local qualification tests passed, zero paid spend. The full reproducibility archive is distributed separately; receipt digests are recorded below. All counts refer to synthetic target presentations, not real language-model corpus tokens.

## Run

From repo root with CPU PyTorch and pytest installed:

    python -m training.p2rl_tail.campaign --stage 3 --out p2rl03.json
    python -m training.p2rl_tail.campaign --stage 4 --out p2rl04.json
    python -m training.p2rl_tail.repair --out p2rl05.json
    python -m training.p2rl_tail.support --out p2rl06.json
    python -m training.p2rl_tail.guard --out p2rl07.json
    python -m training.p2rl_tail.modular --out p2rl08.json
    python -m training.p2rl_tail.constrained --out p2rl09.json
    python -m pytest -q tests/test_p2rl_tail.py

## Frozen outcomes

| Stage | Result |
|---|---|
| 03 | Local gate policy 100% on 32-step traces at 64 updates, global-context 69.59%; both 100% at 128. All eight local policies pass 12/12 gate states at 64. |
| 04 | Zero-exposure baseline 19.26%, terminal RL 49.07%, prefix RL 60.43%, shuffled prefix 13.85%, SFT 47.93%. At 1536 positions both RL arms stall at 11/12 states; at 6144 already exact before RL. |
| 05 | All eight fresh initializations miss 1 XOR 1 = 0, mean correct probability 0.277%. Targeted root sampling and ordinary RL fail to recover. |
| 06 | Fully correct tables after local queries: on-policy 0/8, epsilon importance sampling 2/8, verified-success replay 7/8, shuffled replay 1/8, oracle CE 2/8. |
| 07 | Fresh seeds: unguarded replay 8/8 with 150 unsafe accepted steps; guard alone 0/8; anchor plus replay 8/8 with no observed regressions; anchor plus guard 8/8. |
| 08 | Transfer to 75 modular-5 gate states with ten omitted during initial training: replay 8/8 with 72 unsafe accepted steps, anchored replay 8/8 with 3 unsafe steps, anchored guard 7/8 with zero unsafe steps. |
| 09 | Margin penalty rescues retrospective stalled seed; fresh seeds: anchor guard 7/8, line search 7/8, margin guard 2/8, margin line search 6/8. Reject promotion of margin penalty. |

Prefix reward-to-go scores successive verified stages. Local oracle queries are privileged diagnostics. Verified replay is a deliberately biased success-conditioned fitting objective, not an unbiased policy gradient. Guard rolls back weights and optimizer; protection grows monotonically within a run. Anchor is 0.5 times mean CE on previously correct transitions. Guard probes and backtracking are additional compute; action counts match but exact FLOP parity is unclaimed. Fractional AdamW steps keep updated moments, corresponding to scaling the parameter step. Stage 09 separates retrospective from fresh seeds.

Root partitions are disjoint within relevant runs, not across the entire finite universe of motifs. All results exploratory; eight seeds have limited power. Finite deterministic transition certificates do not prove arbitrary model capability preservation. Exact lookup solves these finite tasks without a neural model. The synthetic exposure ceiling prevents a useful real-model scaling inference.

Stop further synthetic scaling work pending actual checkpoint access. See RUN_PROMPT.md. Actual Aleph checkpoint gate is blocked by absent inventory. No paid compute authorized.

## Final receipt SHA256

```
1814152a2aa82b3fd35036af231f5fce5918fe5a92afed9c5651e7273899f922  p2rl03.json
34b8f19e6f6e7f75305b76e51db6ff446d95ac37e2b1bb0bde89d7ca6f5b77ef  p2rl04.json
b63b09a1fb19739102956e342695b6857830221c4bc467edccaf8c6fcc442059  p2rl05.json
71b3173960b9746ccc2dc679c3a7d502b250e4e3d1c22029677233af4c20ecf3  p2rl06.json
b242052a8447ec097abdc64cb7cc84d1b431228382771a9c756729831d53a19b  p2rl07.json
5fba8e49b7914e2b657c2a78520ff26ea0a0f3b3b40354122d6c0e4d9085700a  p2rl08.json
75e1bcc07b736df83766c7166e893c5469ea0278e13fa8131e4a2d510b3259e0  p2rl09.json
f939b9fe005411629b24816b185a53d8686418ae84aeeb25968b279b19c7f63a  checkpoint_gate.json
```

The P2RL-02 lint-only fixes are separate from the source-pinned earlier P2RL-02 execution receipt at f661d42.
