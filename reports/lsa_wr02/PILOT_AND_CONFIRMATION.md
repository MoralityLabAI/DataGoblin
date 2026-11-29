# LSA-WR-02 pilot results and locked confirmation

Source: [eight-family hosted pilot](https://github.com/MoralityLabAI/DataGoblin/actions/runs/46189238681), commit e119a842993b0c003a79550d47649d34267c2ed3. All eight jobs succeeded: 320 fitted CPU models, 640 checkpoint receipts. The companion pilot_log_summary.json records every rounded mean and paired sign count printed in the job logs. Full root-level receipts remain in the eight Actions artifacts; these pooled summaries do not establish gradient causality or statistical independence across architectures/families.

## Pooled effects (percentage points)

Equal weighting across eight target families and both architectures, four paired model seeds each (64 contrasts per condition/checkpoint). Conditions share seeds, datasets, and controls. Treat these means as descriptive.

| Contrast | Macro at 100 | Macro at 300 | Target at 100 | Target at 300 |
|---|---:|---:|---:|---:|
| T25 - T0 | -0.71 | +0.44 | -0.49 | -1.07 |
| T50 - T0 | -1.29 | +0.10 | -0.59 | -0.59 |
| T100 - T0 | -2.27 | +0.32 | -0.29 | -2.54 |
| S25 - T0 | -0.59 | +0.08 | -1.95 | -2.25 |
| T25 - S25 | -0.12 | +0.35 | +1.46 | +1.17 |

The early macro penalty grows with the auxiliary coefficient; pooled macro effects are small after 300 steps. Target-family effects do not follow the same pattern. A loss-weight schedule is a follow-up hypothesis, not an established improvement.

## Candidate architecture at 300 updates

| Architecture family | T25-T0 macro | T25-T0 target | T25-S25 target |
|---|---:|---:|---:|
| pointer | -0.59 | +4.69 | -3.12 |
| modular | 0.00 | -3.12 | -4.69 |
| xor | -0.98 | -3.12 | 0.00 |
| horn | -0.78 | -4.69 | +9.38 |
| dag_peak | +0.59 | +3.12 | +3.12 |
| retention | +2.54 | +3.12 | -3.12 |
| belief | +4.88 | +4.69 | +10.94 |
| revocation | -1.17 | -3.12 | 0.00 |

Retention and DAG lack their own trace labels, so these are mixed-task transfer effects. At 100 steps, Horn candidate T25-T0 target was -20.31 points (0 wins, 2 ties, 2 losses); its T25-S25 target contrast at that checkpoint was -1.56 points. Belief candidate T25-T0 macro at 300 was positive in all four seeds, and T25-S25 target was positive in all four seeds. These exploratory signals define the confirmation endpoints below.

## Locked confirmation

Two shared data panels (P1=270201, P2=270202) generated sequentially, rejecting exact roots in all reconstructed WR01 panels, actor probes, all eight pilot panels and the earlier confirmation panel. Fresh paired initialization seeds 307,331,367,401,433,461,503,541. Both candidate and cyclic architectures, all five conditions, identical uniform sample order, 100/300/1000 checkpoints. Each panel contains 256 training, 256 dev and 256 OOD roots. Shared panels across target architectures are intentional.

Primary directional hypotheses (candidate A only):

| ID | Endpoint | Direction | Minimum mean effect on each panel |
|---|---|---|---:|
| B1 | belief macro at 300 | T25 - T0 | +0.02 |
| B2 | belief target at 300 | T25 - S25 | +0.05 |
| H1 | horn target at 100 | T0 - T25 | +0.05 |

For each endpoint average the two panel-specific differences within each of the eight common model seeds. Apply an exact one-sided binomial sign test to the eight seed blocks, excluding exact zero ties, with Holm step-down correction over the three primary hypotheses (familywise alpha 0.05). Require both panel means to meet their minimum and at least 6/8 seed blocks to have the specified sign. Report adjusted p-values, individual panel means, seed signs and all failed gates. This tests directional consistency conditional on two registered panels; only two panels are available, so inference over a population of data panels remains weak. Other weights, architecture interactions, 1000-step effects and gradient diagnostics are exploratory. No automatic production promotion.

A prior WR01 matched historical forecast supplies absolute accuracy bins. For benefit events, the prospective reference uses the corresponding pilot win count with Beta(1,1) smoothing, (wins+1)/6, and persists the 300-step estimate to 1000. The pilot log summary hash binds that forecast. Fable is not called. Any external-model calibration experiment must use fresh panels and freeze its forecasts before seeing outcomes.

The workflow is CPU-only and uses hosted Actions compute, which may count toward the repository's Actions quota. No provider API expenditure, GPU allocation, Aleph changes or corpus admission. Keep hosts private to each job; upload only hashed protocol, forecast and research receipts. The public registered seeds permit reproduction; this is fresh-root confirmation rather than a cryptographically secret benchmark.
