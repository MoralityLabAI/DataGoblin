# FG-X5.13: calibration-only grouped verifier routing

Parent #179 (6f9b39f4b90de88d4e868f39295f5c8b518005ec) was 11/11 CI
green, including eight grouped parity tests. Raw receipt:
https://github.com/MoralityLabAI/DataGoblin/actions/runs/46275237168/artifacts/15315648956

Large-vocabulary width-64 Q4 forced rejection, paired speedup over
original compact full-head verification:

| accepted rows / 9 | g=1 | g=2 | g=4 | g=8 | g=32 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.7749 | 1.7058 | 1.5933 | 1.3738 | 1.3353 |
| 3 | 1.4402 | 1.4015 | 1.4228 | 1.2689 | 1.2130 |
| 5 | 1.2470 | 1.2590 | 1.1885 | 1.1844 | 1.1359 |
| 9 | .9701 | .9917 | 1.0022 | .9938 | 1.0012 |

All carry output comparisons passed; g=8 reached 1.6023x ordinary,
vs 1.5824x last-prefill supervised. Each group accepted 956/972 guesses.
Small differences on this high-acceptance task require host calibration.

Use the frozen supervised ranker, packed coefficients and threshold.
On calibration roots only, generate actual causal proposals with
group-32. Time every group on the same committed session and block
in randomized order. Rewind after each alternative, then commit
group-32. Compare accepted count, next ID and projected frontier.
Require group-32 calibration greedy trajectory parity with ordinary.
No forced rejection or oracle proposal enters routing fit.

Compare length-only and length plus predicted acceptance fraction
(<.5, [.5,.85), >=.85) buckets. Aggregate timing pairs by root.
Select smaller groups only with four or more complete roots, all
parity checks and a one-sided paired-root bootstrap lower 95% speed
ratio >=1.03 against group-32. Unknown or unsupported cells use
group-32. The margin and support are design defaults, and bootstrap
intervals are descriptive rather than simultaneous guarantees.

Evaluate both routers on held-out roots against fixed groups and
ordinary, including routing overhead and group/head-row accounting.
The extra calibration replay is not part of serving latency.
Retain negative results; do not tune on test.

## Branch coordination

PR #159 independently advanced to cad70cda0e861dbcdd072e1f04f6719584810cdf
with compiled survival curves, a compact greedy transaction, host
routing, AVX2 P16 and a real-checkpoint worker. Its native
aleph_session_verify_greedy ABI is distinct from the grouped-frontier
ABI, but both modify the speculative runtime. Keep this branch on the
verified #179 lineage; reconcile overlapping changes and reuse #159's
source-bound 63-root panel before an integrated real-weight study.
No new Rust kernel, target change, deployment or real-weight result.

    python -m pytest Agonist/cpu_runner/test_fg_x5_group_route.py
    cargo build --release --manifest-path Agonist/cpu_runner/native_kernels/Cargo.toml
    python -m Agonist.cpu_runner.fg_x5_context --frontier-rerank --packed-rerank --compact-rerank --last-prefill --grouped-verify --group-route --fixture-kind carry --dtype q4 --steps 24 --repeats 2 --out runs/fg-x5/routed-carry.json
