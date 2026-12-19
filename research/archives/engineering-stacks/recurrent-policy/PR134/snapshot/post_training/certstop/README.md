# DG-CERTSTOP-01: certificate-controlled recurrent stopping

Status: CPU reference gym, not a trained halting head. All records are procedural and contain zero teacher tokens. Do not add them to active pretraining automatically.

Run from this directory:
```sh
python rh_comp_08_12.py
python gym.py
python gym.py --generate 100 --split train > train.jsonl
python gym.py --generate 100 --split calibration > calibration.jsonl
python gym.py --generate 100 --split test > test.jsonl
```

The model-facing input is only `input`; `target` is a verifier label for supervised routing. Root hashes group variants of the same instance, including sink-policy variants. The default test checks distinct IDs and disjoint structural root hashes across all three splits. Exact duplicate detection does not establish graph-isomorphism disjointness; require structural family holdouts for generalization claims.

Certificate families:
- scheduling: replay dependencies and live allocations, star-bound attainment or threshold-closed ideal cut; a feasible schedule with positive uncertified gap returns continue.
- retention: check occupancy, time-point cover and matching integral upper bound.
- continuation: each basis row has an observation/pullback word provenance; check independence, observation inclusion and closure under every action.
- factoring: replay helper and root caps and check a cardinality-relaxed rational Lagrangian upper bound. An optimal candidate can remain uncertified where a dual gap persists.
- uniform: verify independent row indices spanning every twist and compute kernel size.

Actions: halt, continue, clarify, invalid. Clarify here denotes an explicitly missing sink policy, not a calibrated inference of ambiguity from neural confidence.

Local self-test of exact committed gym.py blob f95fc8cfc83da45d1f12cc93371876a6399b7c1a:
300 roots (100 per split), 1020 decisions: halt 353, continue 307, clarify 60, invalid 300; zero paid API calls, zero GPU requirement. Includes positive-gap and forged-cut tests. Reference oracle: 3456 randomized comparisons.

Next: evaluate Aleph/Baby Goblin checkpoints with 1/2/4/8/10 visits (or native supported depth), paired on held-out roots. Compare fixed loops, learned router, verified router, verified router plus clarification; report accuracy, unsafe stops, certified stops, unresolved-at-budget, verifier calls, total recurrent visits and wall time. Avoid hidden optimum exposure. Calibrate separately from test. No threshold is inferred from the Fable pilot, and no model weights or training mix changed.
