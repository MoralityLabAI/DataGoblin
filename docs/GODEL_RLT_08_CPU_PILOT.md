# GODEL-RLT-08: generation-budget-matched weak-label comparison

Date 2026-12-05 Asia/Taipei. Synthetic finite Horn deduction on CPU.
Five teacher fits and 25 student fits, plus a full byte-identical replay.
No V3 corpus, Lean replay, pretrained-model training, or paid inference.

## Frozen protocol and cohorts

PROTOCOL08.md SHA-256:
6111be4b9d8afee64edf712d28bd095c43d9e4b759c0d563fadfe577bf5bfc28
48 teacher TRAIN roots, 64 disjoint student TRAIN roots, 16 DEV roots,
48 HELD roots (24 three-branch joins and 24 random ancestor trees).
Seed starts 175000/185000/195000/205000/215000. Distinct labeled core
topology signatures across the 176 roots and RLT-06/07. This is not
canonical graph-isomorphism deduplication. Exact distance agrees with
independently implemented unpruned BFS at all 176 roots and 24 sampled
TRAIN states. The held families use two new generator constructions.
Teacher TRAIN 653 states; student TRAIN 352 demonstration states;
DEV 220; HELD 976 states with 4,459 productive successors.
64 initial successful shortest proof paths are independently replayed.
The initial demonstration generator and teacher receive privileged exact
labels, which are withheld from weak student objectives.

Five seeds 131/149/173/191/211; teacher seed offset +10000.
Teacher and student ValueModel architecture as RLT-07, 10,594 parameters.
CPU torch 2.10.0+cpu, one thread, deterministic algorithms.
Teacher trains/freeze as RLT-07 (90 updates, AdamW .002, batch 12,
balanced V1/2/3; exact policy, distance anchors, Bellman consistency).
Soft labels evaluate all productive successor graphs at V3, temperature
one step, on baseline demonstration states. Extra-proof acquisition uses
the same frozen model, V3 and temperature, samples an action from those
successor value probabilities, and cycles shuffled student roots.
Cap 12 productive actions per attempt. Stop before a candidate batch
would exceed the fixed budget (1,525 successor examples per seed).
Charge unsuccessful and incomplete attempts. Only a goal-reaching
trajectory replayed with a separate set-based verifier enters training.
Extra demonstrations may be suboptimal. No oracle ranking is used in
extra generation. The generation budget counts graph-example forwards;
it does not match verifier operations, CPU time or FLOPs exactly.
The sample-based trajectory acquisition strategy is one comparator,
not an optimized proof acquisition algorithm.

Student arms: single, soft, shuffled (within-state productive action
permutation), extra_demo, full_exact (privileged reference).
Same initial weights, first-half demonstration samples, 120 AdamW
updates, batch 24, LR .002 and 40 each of V1/2/3 within seed.
First 12 examples per batch imitate baseline demonstrated actions.
Second 12 use respective targets on base states, except extra_demo
which samples accepted extra states/actions independently. This matches
nominal graph-example visits (5,760 per fit) and expected half/half
objective mixture; the extra arm sees different second-half states.
The explicit productive-action mask is shared. Fallback to base
if no successful extra proofs; not needed in these runs.

Frozen primary metric: direct greedy policy V3 completion within
shortest proof length +2, one graph forward per action. Point gate
requires soft beats single, shuffled and extra_demo. Confirmation gate
also requires positive lower endpoints of paired root-resampling
95% intervals versus single and extra_demo. No held-depth tuning.

## Held results

Counts /240 seed-root trials (five repeated seeds on same 48 roots).
Exact length is the minimum number of productive steps.
Graph-forward counts refer to V3.

| Arm | V3 completion | Exact V3 | V3 forwards | V6 completion |
|---|---:|---:|---:|---:|
| Value-search teacher | 201 | 72 | 11291 | 197 |
| Single demonstration | 168 | 45 | 2099 | 153 |
| Soft ranking | 170 | 45 | 2095 | 165 |
| Shuffled ranking | 167 | 48 | 2106 | 151 |
| Additional verified proofs | 140 | 37 | 2141 | 144 |
| Full exact reference | 182 | 58 | 2071 | 157 |

V3 per-seed counts:
teacher 40/40/41/39/41; single 37/25/37/36/33;
soft 39/27/35/36/33; shuffled 38/30/36/26/37;
extra 28/30/20/26/36; full exact 38/31/38/37/38.
Three-branch/ancestor-tree group totals (/120 each):
teacher 99/102, single 97/71, soft 97/73, shuffled 97/70,
extra 80/60, full exact 100/82.
Shared held-bank optimal-action choices (/4880 repeated observations)
teacher 4561, single 4208, soft 4193, shuffled 4149,
extra 4097, full exact 4218. Teacher training-state optimal top-one
1656/1760, mean exact-optimal probability mass .55484.

Paired root bootstrap (20,000 draws, NumPy RNG 97, 48 roots resampled
with replacement, seed effects fixed):

| Soft minus | Wins | Losses | Difference pp | 95% descriptive interval pp |
|---|---:|---:|---:|---|
| Single | 20 | 18 | +0.83 | [-5.00,7.50] |
| Shuffled | 26 | 23 | +1.25 | [-5.00,7.50] |
| Extra | 45 | 15 | +12.50 | [7.08,18.33] |
| Full exact | 12 | 24 | -5.00 | [-10.83,1.25] |

Point gate passes; stricter confirmation gate fails. Soft is competitive
with single-path imitation but its increment is unresolved. It beats
the budget-matched stochastic extra-proof acquisition arm. The root
bootstrap does not account for an independently sampled population of
teacher/student seeds or graph generator families.

## Acquisition ledger

Soft labels cost 7,625 successor graph forwards over five seeds.
Extra paths cost 7,618, leaving 7 unused (all at V3).
Teacher training common cost 27,128 graph forwards / 54,228 example-visits.
Held evaluation cost excluded from acquisition budget.

| Seed | Spent | Accepted proofs | Unsuccessful attempts | Verified steps | New states | Shortest paths |
|---|---:|---:|---:|---:|---:|---:|
| 131 | 1523 | 38 | 9 | 325 | 230 | 3 |
| 149 | 1525 | 45 | 3 | 368 | 247 | 6 |
| 173 | 1525 | 34 | 11 | 292 | 203 | 2 |
| 191 | 1522 | 43 | 5 | 357 | 249 | 3 |
| 211 | 1523 | 43 | 6 | 363 | 247 | 3 |
| Total | 7618 | 203 | 34 | 1705 | 1176 | 17 |

237 attempts, four incomplete budget-truncated attempts included among
the 34 unsuccessful ones. Nine exact duplicates of original base paths
among accepted extra proofs. All 203 accepted independently replayed;
1,705 accepted action checks (plus 352 base action checks).
Unique state counts are summed within seed; they are not cross-seed
deduplicated. Only 17/203 extra trajectories are shortest, despite
all being valid. The comparison mixes label format, state distribution
and demonstration quality; it cannot identify the causal contribution
of soft probabilities alone. Greedy value acquisition, length-filtered
acceptance, and more diverse exploration could improve the comparator.
Such changes require a fresh frozen cohort.

## Implication and next step

Retain exact and single-path imitation as default baselines. Soft labels
may be useful where complete labels are unavailable, but this run does
not support spending extra acquisition compute versus single demonstrations.
The RLT-07 gain remains unconfirmed on the new graph families. Compare
quality-matched greedy / stochastic / length-filtered extra-proof selection
at equal budgets on another fresh cohort before promoting a ranking
strategy. Account separately for certificate validity, optimality, novelty,
verification cost and generation cost. Do not equate graph forwards with
FLOPs or infer Lean/V3 performance.

## Reproduction custody

Archive GODEL-RLT-08-cpu-pilot.zip contains base.py, distance.py,
bellman.py, distill.py, weak.py, budget.py, prior06.json, prior07.json,
frozen PROTOCOL08.md, raw receipt08.json and both execution logs.
Extract to an isolated directory and run:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python budget.py > replay08.json
Second full execution gave byte-identical receipt. The raw receipt is
retained in the chat artifact rather than committed to GitHub.
Runner at research/goedel_rlt_08/budget.py.txt has exact Git blob
097b79740c1d230cc7c2cc98112cdf3658e3237c.

SHA-256:
- budget.py: 06129a5df904f0d45c56d3d4521a85a352fbcc47ff8ee52eafc26932dfe1c85d
- receipt08.json/replay08.json: 6b1007b04fdf548a1fc01edd5daba1a105ff4fb0dd1740d839a56a4d60c3974e
- prior06.json: 2de286ab88a55b29d92fa32bd358841e6f96e4e47aec978550c1a204494191d6
- prior07.json: d7eb0e43a4a37187424513b80e3446568b89c07bf11e8764341dee19dcbd7ba4
- GODEL-RLT-08-cpu-pilot.zip: dce5329e690cf6e2961a0bcb25ec91a8e7c1bc622d40c85a11e2c51cd12668ab

Previous revision 5344085f8f7cdc92d7b77a87893d543734e7949d passed hosted CI
(run 47444615406). New head needs separate CI verification.
The V3 project URL and candidate dataset URL remained inaccessible
in the latest source lookup; no acquisition authorization or source pin.
