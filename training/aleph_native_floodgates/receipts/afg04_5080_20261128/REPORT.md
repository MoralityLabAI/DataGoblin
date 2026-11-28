# AFG-04 on the RTX 5080: readout depth, learning rate and initialization

Native 10M checkpoint (999,352,320 parameters, 14 physical blocks, 24
visits), FP32, TF32 off, commit 96f9183 for both cells (the registered
design is amendment 2 of [AFG04_PROTOCOL.md](../../AFG04_PROTOCOL.md)).
Panel: 32 train, 16 CAL, 24 development rows from 36 open documents; the
24 sealed test rows (12 documents) were never read. Both cells passed the
AFG-01 cache qualification, the instrumented append matched
`Decoder.append` bit for bit, the generalized draft matched
`Decoder.draft` in both KV modes, and teacher streams agreed cached vs
cold on every position. Every decoded output (336 rollouts in cell A, 288
in cell B) equals the independent greedy reference; target weights hash
`1cb2f0fa…` unchanged. Intervals are 95% percentile intervals from
10,000 resamples of source documents (12 development, 8 CAL).

The checkpoint is close to unigram noise (AFG-07 below): every greedy
continuation is one token repeated. These are engineering measurements
of drafting cost and acceptance, not language drafting.

## Per-call cost (cell A, synchronized medians)

| call | ms |
|---|---|
| verifier, width 1 / 2 / 3 / 5 | 59.3 / 56.1 / 57.7 / 57.0 |
| draft at 2 / 4 / 6 / 8 / 12 / 14 visits (k = 1..4) | 6.6–7.4 / 11.7–13.0 / 17.7–18.8 / 22.5–24.2 / 35.7–40.5 / 39.2–45.9 |
| cache crop | 1.3 |

The verifier costs the same at every width up to 5: decoding at batch one
is bound by per-call work, not by tokens. Draft cost grows with the
visits it runs; a round pays for itself only if its accepted tokens
exceed draft cost / verifier cost: about 0.12 at 2 visits, 0.21 at 4,
0.32 at 6, 0.41 at 8, 0.65 at 12 and 0.69 at 14.

## Cell A: learning rate x depth (identity-compatible start)

Final held-out CAL mean accepted prefix (k = 4, of 4), 64 updates, clip 1.0:

| visits | untrained | 1e-5 | 3e-5 | 1e-4 | 3e-4 | 1e-3 | selected |
|---|---|---|---|---|---|---|---|
| 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.65 | 1.50 | 1e-3 |
| 4 | 0.00 | 0.10 | 0.40 | 0.99 | 1.50 | 1.50 | 3e-4 |
| 6 | 0.60 | 0.65 | 0.80 | 1.10 | 1.50 | 1.50 | 3e-4 |
| 8 | 1.25 | 1.25 | 1.25 | 1.50 | 1.50 | 1.50 | 1e-4 |
| 12 | 1.15 | 1.20 | 1.28 | 1.50 | 1.50 | 1.50 | 1e-4 |
| 14 | 1.85 | 1.90 | 2.10 | **2.25** | 1.50 | 1.50 | 1e-4 |

Many arms converge to exactly 1.50: the drafter learns the panel's most
common loop token. Only 14 visits at 1e-4 beats that (2.25, interval
[1.25, 3.25] over 8 CAL documents). The registered failed-fit rule (last
window mean loss not below the first) flags every fit at 1e-5 to 1e-4 and
several at 3e-4: the shared draw sequence ends on harder cuts, so loss
rises even when parameters barely move. The rule is confounded by draw
order; held-out acceptance is the usable signal.

Development decoding, CAL-selected k (every drafter picked k = 1):

| policy | tok/s | speedup [95% CI] | accepted / drafted [CI] | tokens per verifier call |
|---|---|---|---|---|
| serial | 13.62 | 1 | – | 1.000 |
| suffix repetition (k = 4) | 29.97 | **2.18 [2.11, 2.26]** | 0.61 [0.60, 0.64] | 2.704 |
| 2 visits untrained / trained | 12.78 / 13.11 | 0.92 [0.90, 0.95] / 0.96 [0.88, 1.06] | 0.00 / 0.17 [0.07, 0.30] | 1.000 / 1.171 |
| 4 visits untrained / trained | 11.71 / 12.72 | 0.82 [0.74, 0.91] / 0.91 [0.84, 1.01] | 0.12 / 0.17 | 1.110 / 1.171 |
| 6 visits untrained / trained | 12.74 / 11.21 | 0.91 [0.82, 1.02] / 0.82 [0.75, 0.91] | 0.21 / 0.18 | 1.193 / 1.178 |
| 8 visits untrained / trained | 12.53 / 12.56 | 0.89 [0.79, 1.03] / 0.93 [0.83, 1.06] | 0.40 / 0.36 | 1.391 / 1.343 |
| 12 visits untrained / trained | 12.85 / 10.63 | 1.01 [0.86, 1.18] / 0.82 [0.71, 0.96] | 0.62 / 0.41 | 1.600 / 1.401 |
| 14 visits untrained / trained | 9.04 / 9.21 | 0.62 [0.55, 0.71] / 0.64 [0.56, 0.75] | 0.71 / 0.50 | 1.684 / 1.488 |

Suffix repetition is the CAL-selected policy and the only clear win.
Acceptance rises with depth (0 to 0.71 for untrained drafters) while draft
cost rises with it, and no fixed-depth drafter beats serial with
confidence. Training at the CAL-selected rate lowers decoded acceptance
at 6–14 visits relative to the untrained drafter.

## Cell B: initialization x depth (cell A rates)

Final held-out CAL mean accepted prefix:

| visits | identity | random | SVD | BPD-guided |
|---|---|---|---|---|
| 2 | 1.50 | 1.50 | 1.50 | 1.50 |
| 4 | 1.50 | **1.76** | 1.50 | 1.50 |
| 6 | 1.50 | **1.79** | 1.50 | 1.50 |
| 8 | 1.50 | 1.59 | 1.25 | 1.49 |
| 12 | 1.50 | 1.70 | 1.50 | 1.38 |
| 14 | **2.25** | 1.65 | **2.25** | 1.51 |

The 2-visit schedule has no core block, so all four starts are the same
drafter (only the mask trains). The random start fits the training
stream best (lowest loss) and leads at 4–12 visits on CAL; at 14 visits
identity and SVD lead and random and BPD-guided lose. BPD-guided starts
(gradient-ranked singular components) never beat identity after training.

Decoded at 2 and 14 visits (accepted per drafted token, exact): 14 visits
untrained 0.711, SVD 0.684, identity 0.504, BPD 0.381, random 0.263.

**Cell B timing is not comparable with cell A.** It ran under heavy host
contention: serial reached 6.90 tok/s (13.62 in cell A) and per-call
costs varied up to tenfold (one draft call median 525 ms). The four
2-visit arms make identical decisions and work yet measured 1.00x to
1.17x serial, which is the timing noise floor of that cell; the cell B
speedups (for example SVD at 14 visits, 1.25x [1.03, 1.52]) are within
it. Acceptance and work counts in cell B are exact.

## Profile (cell A, two CAL prompts, profiler overhead included)

Share of device time by region:

| policy | prelude | core pass 1 | core pass 2 | coda | head | cache concat | crop | draft |
|---|---|---|---|---|---|---|---|---|
| serial | 4.2% | 41.9% | 39.5% | 13.0% | 0.7% | 0.7% | – | – |
| suffix repetition | 3.4% | 42.4% | 41.2% | 11.0% | 0.5% | 0.7% | 0.6% | – |
| 2 visits trained | 4.3% | 38.8% | 33.9% | 12.3% | 0.7% | 1.2% | 1.0% | 7.6% |
| 14 visits trained | 2.9% | 26.6% | 27.8% | 7.5% | 0.6% | 0.7% | 0.6% | 33.0% |

The two recurrent core passes take about 81% of a verifier call, the
coda 13%; cache concatenation, validation, crop and host decisions are
each about 1% or less. Each block visit issues about 35 kernel launches;
serial decoding issues 1,906 launches per emitted token, repetition 870,
the trained 14-visit drafter 1,635. The "host sync" columns in the raw
profile count `cudaMemcpy*` calls including device-to-device copies in
cache crops, plus explicit synchronizations.

## AFG-05 router (offline, on cell A's router dataset)

Per-round utility on development cuts (accepted tokens per modelled ms,
not decoded speed): learned router 0.0757 [0.0735, 0.0782], best fixed
arm on CAL (repetition at k = 4) 0.0743, ratio 1.02 [0.98, 1.06]; per-cut
oracle 0.0813; serial 0.0169. The router uses repetition in 102 of 120
rounds and the trained 2-visit drafter at k = 4 in the other 18 (mostly
the first round, before repetition has a period to copy).

## AFG-07 baseline (cell B)

| measure | value [95% CI] | gate | pass |
|---|---|---|---|
| held-out teacher-forced loss (nats/token) | 9.72 [9.36, 10.09] | <= 5.0 | no |
| adjacent repeat rate | 1.000 [1.000, 1.000] | <= 0.5 | no |
| distinct-2 | 0.011 [0.006, 0.014] | >= 0.3 | no |
| identical continuation pairs | 0.159 [0.126, 0.287] | <= 0.2 | yes |
| next-token Jensen-Shannon (nats) | 0.118 [0.085, 0.135] | >= 0.1 | yes |

Not qualified. The two passing gates pass because different prompts loop
on different tokens; they are weak against a degenerate model, and the
loss, repetition and diversity gates carry the decision.

## Failed gates, limit events and attempts

- Attempt 1 (lease 54ae13cb): cell A complete in 2,089 s, two thermal
  waits (94 s). Cell B not launched: once cell A exited the lease held no
  memory, the next queued lease took the card, and the preflight found
  792 MB free (10.5 GiB required). The driver now renews its lease the
  moment a cell exits.
- Attempt 2 (lease 4c4106ab): cell B killed by the watchdog at 2,046 s
  when system available memory fell to 881 MiB (1 GiB floor). Cell B's own
  tree held 644 MB resident; the memory went to another agent's
  `export_100m_to_hf.py` (11.4 GB resident) exporting the continuation
  run's 100M checkpoint. A watchdog kill bypasses the runner's failure
  handler, so the 24 completed fits of that attempt left no receipt.
- Attempt 3 (lease f61f97fd), started only after that export exited:
  cell B complete in 3,156 s, no violations, no thermal waits.
- Completed cells: no watchdog violation; peak 5,588,997,632 B allocated
  and 6,000,988,160 B dedicated (cell B, SVD cache included), 845,152,256 B
  shared GPU memory, runner working set at most 5,473,124,352 B, peak
  private commit 11,416,190,976 B (commit, not resident memory).
- The failed-fit rule is confounded by draw order (above).

## Files

`cell_a/`, `cell_b/`: report (prompt token IDs redacted), progress,
development trace (byte-identical to its bound digest), watchdog log and
summary; `cell_a/router_dataset.redacted.jsonl` drops `last_token` (the
original stays local, its digest is in the report). `afg05_offline/`:
router report. `attempt1_*`, `attempt2_cell_b_killed/`, `attempt*_vramorama.log`,
`campaign_state.json`: the failed attempts. `panel_inventory.json`:
hash-only panel inventory. Checkpoint, panel, sealed test file, adapters
and unredacted receipts stay local.
