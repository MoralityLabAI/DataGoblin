# FG-X5.10 independent raw-receipt audit

Source: `535dae9b88cc14dc6b891398c8fb0513977d5f7d`, the actual Hydrogen
100M and 400M operation receipts. No inference was rerun for this audit.

All **2,128 held measurement cells** were checked directly against their
planned denominators, paired ordinary baseline, output/reference hash and
saved aggregate speedup. No mismatch found. The 400M standard campaign
contains 896 cells at each generation budget (32 arms, 14 roots, two
repeats). These repeats are not independent roots.

## Paired real-model measurements

| Checkpoint/budget | Ordinary TPS | Fused adaptive TPS | Aggregate speedup | Median paired speedup | Faster pairs |
|---|---:|---:|---:|---:|---:|
| 100M / 16 | 26.21 | 34.56 | 1.318x | 1.562x | 6/7 |
| 400M / 16 | 22.31 | 23.72 | 1.063x | 1.098x | 4/7 |
| 400M / 32 | 20.58 | 30.30 | 1.472x | 1.463x | 27/28 |
| 400M / 64 | 13.04 | 22.43 | 1.720x | 1.848x | 26/28 |

For the 400M standard campaign, fused adaptive saves total time at all
14 roots at both budgets when the two repeats are summed. The 64-token
gain is still present in both execution-order strata: median pair
speedup 1.951x when the speculative arm precedes its ordinary baseline
(15 pairs), 1.823x when it follows (13 pairs). At 32 tokens the
corresponding medians are 1.478x (13 pairs) and 1.414x (15 pairs).

## Timing-order sensitivity

| 400M budget | Slice | Ordinary TPS | Fused adaptive TPS | Speedup |
|---|---|---:|---:|---:|
| 32 | First 14 matched groups | 21.79 | 29.66 | 1.361x |
| 32 | Last 14 matched groups | 19.49 | 30.96 | 1.588x |
| 64 | First 14 matched groups | 21.70 | 30.85 | 1.421x |
| 64 | Last 14 matched groups | 9.32 | 17.62 | 1.890x |

There is substantial timing nonstationarity across the 64-token run.
Root mix also changes with order, so its cause cannot be inferred from
these receipts. The aggregate 1.72x is a valid matched-panel statistic;
it does not establish that increasing generation length causes a higher
speedup or that the same absolute TPS will reproduce on another host.

The first half of the 64-token run is a useful conservative operating
reference: 30.85 speculative request TPS versus 21.70 ordinary TPS.
The latter half is retained, not discarded. This is sensitivity analysis,
not a replacement primary endpoint.

## Implications for X6

* Keep the cheap fused adaptive arm as the primary real-model comparator.
* Preserve absolute request TPS, paired speedup, root-level wins and
  arm execution order. Randomized within-root order helps but does not
  eliminate temporal host effects.
* Requalify on X6 confirmation roots and a sequential thread sweep.
  No hardware-specific speed claim follows from the tiny fixture.
* The 400M standard 64-token oracle reaches 78.61 TPS. It receives
  future target IDs, so it measures diagnostic headroom only.
* The learned X5 known-token neural head is slower than serial at both
  standard budgets (0.838x and 0.747x). It is inappropriate to promote
  a more complex neural head on the basis of synthetic acceptance alone.

The independent verifier is `Agonist/cpu_runner/fg_x5_10_receipt_audit.py`.
Run it directly from the repository without model dependencies:

```bash
python Agonist/cpu_runner/fg_x5_10_receipt_audit.py --out audit.json
```

The script additionally verifies the saved request TPS, frozen reference
hashes across repeats, and accepted/proposed totals.
