# DG-META-01: bounded recurrence research policy

Development proxy, not a neural architecture comparison or a checkpoint-training run.
Promotion authority remains disabled. This adds a standalone offline fixture beside
MOLT-GOBLIN-01 and MOLT-GOBLIN-02 without changing their existing contracts.

## Mechanism and experiment contract

The manager chooses two distinct candidate recurrence schedules from five available
arms: synchronous snapshot, forward sweep, reverse sweep, alternating sweep and
FIFO frontier. All arms use positive-weight min-plus relaxation and have the same
per-trial cap on charged edge visits. A host Dijkstra oracle scores exact distances
on reachable non-root vertices. The final score is the highest verified accuracy
among the tried arms. Edge visits exclude adjacency construction, policy computation,
oracle overhead, copying and storage; this is a proxy dose, not measured FLOPs.

A nonparametric fitted policy uses five graph features and the 16 nearest training
roots to estimate expected improvement. The adaptive variant includes observed
trial scores in the neighbor metric. The static variant uses the same feature
metric without receipt conditioning, but still uses the observed incumbent in its
improvement objective. The policies receive no evaluation ceiling or untried
outcomes. Host and policy are in the same process, so this is not a security
boundary. The direction heuristic chooses a traversal from the proportion of
forward edges, then tries frontier. Fixed tries frontier then forward.

Training uses chain and branching graphs; evaluation uses fresh roots from those
families plus layered and cyclic graph families. This is a graph-family holdout,
not a held-out semantic task or architecture family. The generator shares the
shortest-path semantics across all families. Seeds below are deliberately public
development seeds; no confirmation release is implied.

## Replay

```sh
python -m datagoblin.training_gym.meta_loop --train-seed 71 --eval-seed 92 --roots 128
python -m pytest tests/test_meta_loop.py
```

The replay constructs 256 training and 512 evaluation roots, with 128 roots per
family and two experiment requests per policy and root. Exact candidate enumeration
provides an environment-only ceiling. Results below are equal-weight means over the
256 held-out-family roots, not observations from independent model fits.

| Policy | Quality | Ceiling hits | Mean edge visits |
|---|---:|---:|---:|
| Random | 0.727878 | 148/256 | 140.535 |
| Fixed | 0.904643 | 242/256 | 128.625 |
| Direction | 0.915852 | 256/256 | 128.625 |
| Static | 0.914274 | 254/256 | 134.508 |
| Adaptive | 0.915852 | 256/256 | 134.508 |

Primary descriptive contrast: adaptive versus direction heuristic on identical
roots and equal per-trial edge-visit caps. Difference in final accuracy is exactly
zero on every held-out root; the adaptive policy spends more mean charged visits.
Adaptive versus static recovers two extra ceiling hits, an exploratory comparison.
No preregistered scientific effect floor, matched-sham floor, uncertainty estimate,
power calculation, or confirmation sample exists. The direction control saturates
the candidate ceiling. Verdict: REDESIGN_OR_PILOT_ONLY. No checkpoint post-training,
neural architecture benchmark, or architecture promotion is justified by this run.

Local isolated tests passed (2 tests covering caps, full-budget convergence on
64 roots x 5 arms, distinct experiment requests and deterministic replay). The
full repository suite and Ruff were unavailable in the isolated environment.
No generated run artifacts or protected seed material are committed.

## DG-META-02 proposed

Construct a bounded executable architecture space whose candidate winner varies
with hidden failure mechanisms, with separate diagnostic and execution actions.
Include tasks with deceptive probe accuracy, state corruption, delayed memory,
training instability and competing compute budgets. Keep the environment's
verifier separate from the model-facing observation. Require a baseline ceiling
gap before spending on neural post-training. Add TRAIN-only public action/receipt
exports, a matched nonadaptive policy, random and evolutionary search, and a
frozen held-out semantic task family. Use the existing GDK hillclimb skill when
moving to actual driver adapters, with explicit operator-approved resource caps.
