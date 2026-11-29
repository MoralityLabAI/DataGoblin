# FG-X5 initial qualification (2026-11-29)

PyTorch: cdb33deaa8cee952e4c283d329580077f7d3b25a;
[CI 46266817066](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46266817066), 2 unit tests passed, 55/55 held-root greedy output comparisons passed.
Random-weight width 32, 12 generated tokens, five evaluation roots, one timed repeat. End-to-end TPS (tapped serial 110.88): full 86.28, supervised compact packed 86.23, unpacked 85.99, PCA 86.22, random 84.69, shuffled 86.03, logit gate 109.47, geometry gate 108.03, shuffled gate 108.11, Bellman 107.74. Each fixed speculative arm proposed 170 guesses and accepted zero; all four adaptive gates chose zero speculation. Packed head total draft time 3.482 ms vs unpacked 5.961 ms (1.71x microbenchmark; no end-to-end benefit). This fixture is not a competence test.

Rust: 433510f51f96561909b7ba3b18795e65f6d94fb6;
[CI 46267111863](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46267111863), native FP32/Q4 frontier/rollback tests 2/2 passed, Q4 tournament 65/65 greedy output comparisons passed.
Random-weight width 64, 12 tokens, five test roots, one repeat. Ordinary 5634.07 TPS; causal lookup 6271.95 (25/25 accepted), tapped serial 4522.72; compact packed 2534.54, unpacked 2426.48, logit gate 3868.72, geometry gate 3191.94, Bellman 3266.93. All fixed neural arms had 0/170 accepts; all adaptive arms chose zero speculation. These tiny fixture timings cannot be extrapolated to the 1B model. The existing native fused decoder remains the baseline.

Known limitations: test root counts are small; initial CI timed one repeat. The draft head learns a train-only shortlist and current frontier, with no extra known-next token feature. Rank can be bounded by available supervised directions; compare actual fitted rank in scientific studies. The first result is negative for neural speculation. Real checkpoint measurements, learned acceptance on competent continuations, matched rank, multiple seeds, FUSE recurrent kernel optimization, calibrated rollback cost, root-level uncertainty, causal BPD and distribution-preserving sampled verification are unresolved. The first general CI runs failed on Torch optional-dependency collection and lint; subsequent hygiene-only corrections are separate from the measured commits.

Both workflows uploaded raw fixture receipts. No paid calls, GPU, actual Aleph checkpoint, or deployed runtime changes.
