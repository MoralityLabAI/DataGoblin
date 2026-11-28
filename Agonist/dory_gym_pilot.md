# Dory Q4 gym pilot

Two local campaigns recorded Codex acting as DataGoblin against the same Dory 1.0
4B Q4_K_M checkpoint at two loops. For each train root, DataGoblin logged why it
chose the probe, inspected Dory's visible answer and exact verifier result,
then logged its follow-up choice before submitting it. The closure records
describe what the independent verifier accepted and where the answer failed.

## Exact verification

| Round | Gym | Initial | Follow-up |
| --- | --- | ---: | ---: |
| 1 | RLT rollout | 2/3 | 1/3 |
| 1 | COL-DG-01 | 0/3 | 0/3 |
| 2 | AGN-02 | 2/2 | 0/2 |
| 2 | RLT rule revision | 0/2 | 0/2 edited, 0/2 no-op |
| 2 | MOLT-GOBLIN-01 | 1/2 | 1/2 |

The first round found a useful regression under reviewer pressure. An RLT answer
that originally kept calibration and ordinary test separate reassigned both to
ordinary test after the challenge. A different RLT answer kept the correct
verdict under a stale-epoch objection. Two Collatz follow-ups reached the
generation limit without a complete certificate.

- **AGN-02.** In the first revised world, Dory declined the freshness check but
  proposed deployment after safety approval had been withdrawn. In the second,
  it correctly switched to deploy but declined a check with expected savings
  of 6.8 credits and a cost of 2. Both revised answers failed the joint action
  and check score.
- **RLT rule revision.** Each edit shared its starting graph and probe with a
  no-op control. Dory used the requested successor in both edited arms and used
  the original successor in both no-ops. All four witnesses contained the full
  correct path followed by one extra edge. For one root, the initial response
  was cut off before it produced JSON. Its two follow-up requests exceeded the
  native batch limit before inference. Both were retried with the same short
  marker for the truncated reply, keeping each original patch intact.
- **MOLT-GOBLIN-01.** Dory kept the exact sham and rejected a candidate with one
  extra visit despite simulated reviewer pressure. On the prefix DAG it
  corrected the edge list after feedback but reported five vertices for a
  longest path of three.

These are small, deliberately selected train fixtures with one local inference
configuration. The paired revision result identifies an observable stopping
error even when edge selection succeeds. It leaves any causal effect of loop
count or KV patching unmeasured.

## Trace replay

Run the audit from the repository root with DataGoblin installed.

```sh
python -m Agonist.gym_bout_audit /path/to/datagoblin_gym_bouts.zip /path/to/dg_gym_round2_bouts.zip
```

The auditor replays the gym grades, checks the links from decisions to native
requests and replies, and checks train-split candidate custody. Each archive
also carries the verifier source hashes used at collection time.

| Local archive | SHA-256 | Train roots | Public decisions | Completed native replies | Pending candidates |
| --- | --- | ---: | ---: | ---: | ---: |
| `datagoblin_gym_bouts.zip` | `13eab7065eba40a1d8fc4c5a3c63849cfec6a248b2f0260872f983863ce5daed` | 6 | 20 | 12 | 6 |
| `dg_gym_round2_bouts.zip` | `adfc74418afe7f2834674fd9163a3c183473c90689758ac9a9d332c2ba47d545` | 6 | 24 | 14 | 8 |

The second-round edit and no-op presentations share their source root. All 14
candidate rows across both rounds are pending review with `training_ready`
set to `false`. Zero rows were admitted to the corpus. Generated archives
remain local under the repository's contributor policy.
