# AFG-07: language-quality qualification (registered)

A drafting result says something about language drafting only if the
target produces language. AFG-03 found the 10M checkpoint's greedy
continuation is one token repeated on every prompt. AFG-07 defines the
qualification every checkpoint must pass before AFG-04..06 results on it
are read as language results.

## Measurements

On the AFG-04 open panel (CAL + development real-text windows for the
loss; development prompts for generation), FP32:

| measure | definition | gate |
|---|---|---|
| held-out teacher-forced loss | mean cross-entropy in nats per token of each real-text window given its own prefix | at most 5.0 |
| adjacent repeat rate | share of continuation positions equal to the previous token (32-token greedy continuations) | at most 0.5 |
| repeated 4-gram rate, longest run | 4-grams already seen in the same continuation; longest single-token run | reported |
| distinct-2 | unique bigrams / bigrams across all continuations | at least 0.3 |
| identical continuation pairs | share of prompt pairs with identical continuations | at most 0.2 |
| prompt sensitivity | mean pairwise Jensen-Shannon divergence (nats) of next-token distributions at the end of different prompts | at least 0.1 |

Greedy continuations use the cached decoder with every step checked
against the independent cold forward (exact argmax parity). Each measure
has a 95% interval resampling source documents (2,000 resamples). A
checkpoint is qualified only if every gate passes. The thresholds are
registered here before any checkpoint beyond 10M exists and do not move
with results.

## Final qualification

The sealed AFG-04 test documents (12 documents, 24 rows, separate file,
hash-committed) are opened once per checkpoint at the end of AFG-08 for
the final qualification and drafting report; development measurement
never reads them.

## Runs

`afg07_quality.py --execute` standalone, or inside AFG-04 cell B
(`--quality`) so the 10M baseline shares the cell's checkpoint load.
FP32, vramorama lease, thermal gate, watchdog and failure receipts as in
AFG-04. CPU fixture with replay audit.
