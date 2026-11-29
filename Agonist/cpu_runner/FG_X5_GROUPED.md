# FG-X5.12: grouped speculative readouts and accepted-frontier return

Parent #177 dedicated qualification passed (one Rust test, 17 Python
tests, all native output parity). Its width-64, vocab-49152 fixture
measured 2.049x/2.105x/1.492x/1.285x prefill speedup at prompt lengths
32/33/128/240. In the small-vocabulary carry tournament last-prefill
supervised reached 1.2321x ordinary vs 1.2379x compact supervised, both
98.35% acceptance. Receipt: https://github.com/MoralityLabAI/DataGoblin/actions/runs/46274731317/artifacts/15315940665

The next experiment keeps the causal backbone unchanged. For a block of
n tokens (one known token followed by guesses), the verifier needs
logits only up to and including the last committed token. If a is the
number of committed rows, and g the head group size, the number of
computed vocabulary rows is min(n,g*ceil(a/g)). Group 32 computes
all rows for the bounded suffix. Each group has the full vocabulary;
there is no approximate shortlist. The native ABI reduces the final
accepted frontier to the fixed fitted rank and returns one next token,
one projected vector and accepted/head row counts. Native rewind
invalidates rejected history. The caller always supplies the known
current greedy token as the first block token.

For a nine-row block:

| committed rows | group 1 | group 2 | group 4 | group 8 | all |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 2 | 4 | 8 | 9 |
| 3 | 3 | 4 | 4 | 8 | 9 |
| 5 | 5 | 6 | 8 | 8 | 9 |
| 9 | 9 | 9 | 9 | 9 | 9 |

These are head rows, not whole-model FLOPs. Smaller groups may reread
weights and lose batching efficiency. The final backbone residuals
and frontier rows are checked for finiteness; computed logits are
checked for finiteness, omitted logits are not computed. Group changes
can change numerical results due to GEMM shape; same-precision empirical
parity is mandatory. The original full compact path remains a control.
No service or model changes.

Qualification: eight parameterized native tests (FP32/Q4, scalar/auto,
rank 0/4); forced rejection at each listed position and subsequent
cache append; large-vocabulary randomized-order engineering benchmark
with matching block, prompt and head-row accounting; and same fitted
ranker/threshold carry tournament with group 1/2/4/8/32. Every timing
ratio is gated on parity. Group selection remains fixed in this first
test. A calibration-only adaptive group policy is justified only if
there is a measurable latency frontier. Native 1B checkpoint still
required for deployment evidence.

    cargo build --release --manifest-path Agonist/cpu_runner/native_kernels/Cargo.toml
    python -m pytest Agonist/cpu_runner/test_fg_x5_grouped.py
    python -m Agonist.cpu_runner.bench_fg_x5_grouped --out runs/fg-x5/grouped-head.json
    python -m Agonist.cpu_runner.fg_x5_context --frontier-rerank --packed-rerank --compact-rerank --last-prefill --grouped-verify --fixture-kind carry --dtype q4 --steps 24 --repeats 2 --out runs/fg-x5/grouped-carry.json
