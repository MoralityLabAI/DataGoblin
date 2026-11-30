# FG-X5.10 decode economics

Independent recomputation from the immutable real-checkpoint receipt commit
535dae9b88cc14dc6b891398c8fb0513977d5f7d. No inference rerun, no new
teacher or checkpoint access.

All 2,128 held cells pass exact accounting: 2,052 speculative cells with
explicit round/target counts and 76 ordinary cells (including host-gate
fallbacks). For these X5.10 receipts, each request emits N tokens and
feeds N-1 decode rows. Define R = verification/serial rounds,
A = accepted guesses, P = proposed guesses, C = committed rows, and
T = target rows. Then C = R + A, T = R + P and T - C = P - A.
The X6 serial-burst experiment has different round semantics; do not
apply these X5.10 identities to it without adjustment.

For the matched ordinary baseline, let d0 be total decode seconds and
d1 the arm's total decode seconds. The exact observed decode speedup
factors as

    d0/d1 = (C/R) / ((d1/R)/(d0/C)).

C/R measures useful progress per verification round. The denominator is
the observed per-round cost relative to a serial fed-token step.
This is a descriptive identity, not a causal model. Target rows are a
work proxy; batched rows share weight reads and have different costs.

## Real 400M standard results

| Budget | Arm | Committed / round | Target rows / committed | Round cost / serial | Decode speedup |
|---|---|---:|---:|---:|---:|
| 32 | Fused adaptive | 1.539 | 1.569 | 0.991 | 1.553x |
| 32 | Compiled local | 1.550 | 1.495 | 1.131 | 1.371x |
| 32 | Fixed neural known-token | 1.226 | 3.811 | 1.470 | 0.834x |
| 64 | Lookup block 2 | 1.349 | 1.037 | 0.977 | 1.381x |
| 64 | Lookup block 17 | 1.760 | 1.467 | 1.044 | 1.686x |
| 64 | Lookup block 32 | 1.760 | 1.559 | 1.128 | 1.560x |
| 64 | Fused adaptive | 1.877 | 1.435 | 1.052 | 1.783x |
| 64 | Fused compiled local | 1.889 | 1.407 | 1.063 | 1.777x |
| 64 | Fixed neural known-token | 1.178 | 4.104 | 1.584 | 0.743x |
| 64 | Neural logit gate | 1.141 | 1.770 | 0.944 | 1.209x |
| 64 | Perfect-draft block 32 | 31.500 | 1.000 | 4.015 | 7.846x |

Decode-only ratios above differ from end-to-end request ratios: prefill
and session costs remain charged in the request measurement. The perfect
draft receives future reference IDs and is diagnostic only.

The 64-token fused adaptive arm committed 1,764 rows in 940 rounds,
saving 824 serial feed calls (46.7%). It verified 2,532 target rows,
of which 768 were rejected. Its draft computation took 0.07981 s across
the 28 requests, 0.108% of decode time. Even eliminating that measured
draft computation completely would produce only about 1.0011x extra
decode speedup with all other costs fixed.

The fixed neural known-token arm proposed 5,742 guesses and accepted
266 (4.63%). It executed 7,240 target rows for the same 1,764 committed
rows, wasting 5,476. Its draft overhead was 0.275% of decode time.
The main measured failure is insufficient useful verification progress
and increased verification work, not expensive Python head execution.

At 64 tokens, increasing prompt lookup's block cap from 17 to 32 did
not increase accepted guesses or progress: both accepted 762 guesses
and used 1,002 rounds. The larger cap caused 162 additional rejected
target rows and lower throughput. Long speculative proposals should be
calibrated on prefix survival and marginal cost rather than on token
acceptance alone.

## Engineering decision

Keep FG-X6.4 qualified and let its real-confirmation results determine
whether longer context proposals, adapter training, online feedback,
MLP changes and serial bursts are worthwhile. Use X6.5 timing brackets
for an idle-host follow-up when qualified. Avoid further synthetic-only
kernel churn before the actual checkpoint/thread sweep arrives.

All reported ratios retain the timing-order limitations in the
independent receipt audit. No claim of production readiness follows
from the oracle, the microbenchmarks or the receipt decomposition.

The receipt audit script emits these economics for every arm/budget
and fails on inconsistent integer counts.
