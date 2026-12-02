# DG-APG-01: defensive attack-path inference

CPU-only synthetic benchmark, inspired by a conference slide labelled “Overview: Attack Path Hypothesis”. All network zones, receipts and actions are fictional. No network I/O or executable attack behavior. The binary chain is an abstraction of correlated compromise, not a reconstruction of the incident or of the slide's temporal transitions.

## Reproduce

    python research/dg_apg01/gym.py --self-test
    python research/dg_apg01/gym.py --roots 128

Frozen pilot: seed ranges 1000–1127 (dev), 2000–2127 (nominal confirm), 3000–3127 (sensor shift). These are disjoint random seeds in a common generator, not independent incident families or preregistered holdouts. Each of four policies sees the same initial telemetry, hidden truth, forged receipts and potential query answers. Each query policy has four additional reads. The no-query policy has zero. The synthetic ground truth is never available to the policy.

Sum-product computes exact chain marginals; brute-force enumeration checks small graphs. Additional reads are chosen greedily by expected reduction in weighted classification loss. The penalty is 4 for missed compromised zones and 1 for unnecessary containment. Revoked zones are excluded from recommendation, including cached delegations revalidated against the live root policy. The trust flag is a synthetic oracle, not a cryptographic receipt check. No real action is taken. Authorization.lean states three small scope/revocation lemmas; Lean has not been run here. The Python test exhaustively checks 4096 combinations of scope, revoked set and requested delegation for four zones.

## Pilot findings

Mean loss by policy (lower is better):

| Split | No query | Fixed | Random | Greedy VOI |
|---|---:|---:|---:|---:|
| dev | 4.1484 | 3.9141 | 3.7500 | 3.3906 |
| nominal confirm | 4.0391 | 3.6328 | 3.5625 | 3.0547 |
| shift | 7.7109 | 7.1953 | 7.2734 | 6.8438 |

All 80 oracle comparisons agreed to 1e-12. Every policy emitted zero out-of-scope recommendations. Shift is sensor accuracy 0.65 while the posterior assumes 0.82. VOI has worse Brier score than fixed and random on shift, despite lower weighted loss. These are pilot point estimates; no significance or generalization claim.

## Next gates

Freeze a new independently generated confirm manifest before tuning; evaluate non-chain topologies, dependence and missingness in evidence, delayed revocation and signed receipts. Separate authorization from the policy and check current revocation atomically at the effect boundary; add a distributed race test. Compile Lean in pinned CI and export train-only traces with verifier receipts and split IDs through the existing DataGoblin GDK/CAS contract. No training or integration is claimed by this standalone prototype.
