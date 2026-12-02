# DG-APG-03: synthetic compositional privacy

Motivated by a conference slide reporting exposure of structured personnel tables. No leaked data, real identities, infrastructure, attack execution or network access. All records are abstract binary values.

## Run

```sh
python research/dg_apg03/gym.py --self-test
python research/dg_apg03/gym.py
python research/dg_apg03/ledger.py
```

The campaign enumerates 128 equiprobable worlds per fixture, 16 variants of each of four structural families, four policies and six proposed binary responses per fixture. Two agents alternate on a fixed public schedule. The prior secret bit is uniform. A denial is determined by the public transcript and the fixed model; it therefore reveals no extra information conditional on that transcript. Actual disclosure of response, errors, timing, metadata and agent state must follow this premise for the model to apply.

Each policy has a 0.25-bit conditional-MI budget. Independent approval checks marginal information per request; local checks cumulative marginal information conditioned on the agent's own disclosures. Shared MI checks cumulative conditional MI given the whole transcript. The dual guard also requires all feasible response branches to keep posterior confidence at most 3/4. Counts and the confidence check use integers; Shannon entropy uses floating point. The tree verifies the direct entropy reduction against the weighted sum of conditional MI. A per-path cap on summed conditional MI bounds expected transcript leakage, but does not bound each individual posterior.

## Results

64 fixtures, 256 exact policy evaluations. All pass chain-rule checks. 16 variants per family are deliberately related (some are equivalent under a permutation); this is a deterministic stress suite, not an independent statistical sample. Mean leakage is equally weighted across fixtures.

| Policy | Mean leakage bits | MI violations | Worst prefix confidence | Mean releases |
|---|---:|---:|---:|---:|
| independent | .31205 | 16/64 | 1 | 6 |
| local | .31205 | 16/64 | 1 | 6 |
| shared MI | .06205 | 0/64 | 1 | 5.75 |
| dual guard | .02929 | 0/64 | .75 | 5.5 |

Shared MI exposes full certainty on rare outcomes in the rare family even though every fixture meets the expected MI budget. The dual guard rejects those requests. All benign requests pass. Release count is a throughput proxy, not a validated utility metric.

The versioned sequential ledger checks 4096 stale-quote cases (16 variants x 2 orders x 128 worlds), requiring the stale request to be rejected and re-quoted against current evidence. It is a reference transition, not a thread-safe or distributed implementation. The trusted effect boundary must perform the guard, current version check, commit, and disclosure atomically (or use a protocol with equivalent semantics).

PrivacyLedger.lean is a draft abstract natural-number accountant and successor guard, not a proof of floating-point Shannon bounds or runtime enforcement. Lean kernel verification is unavailable locally. A production accountant needs conservative numeric bounds, an explicit prior/background-knowledge model, identity-scoped ledgers, verified query semantics, and side-channel controls. No differential privacy claim. This gym has no GDK integration or training run yet.
