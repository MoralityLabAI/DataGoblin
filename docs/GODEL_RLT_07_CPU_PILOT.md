# GODEL-RLT-07: value ranking under single-proof weak supervision

Date: 2026-12-05 Asia/Taipei. Exploratory CPU-only synthetic Horn deduction.
Three teacher fits and fifteen matched student fits; full deterministic replay.
No V3 corpus, Lean replay, pretrained-model fit or paid inference.

## Frozen protocol

PROTOCOL.md was written before the first fit (SHA-256
b9fac794c705267acb3dd5346d97f5a4f8012cc574c7e223f8fa7578dd43560d).
48 teacher TRAIN roots, 64 disjoint student TRAIN roots, 16 DEV roots,
32 HELD roots from the prior independent layered generator (16 binary,
16 ternary). Starts 125000/135000/145000/155000/165000. All 160 labeled
core topology signatures distinct, also disjoint from all 144 RLT-06
signatures. This is not canonical graph-isomorphism deduplication.
All 160 root distances and 24 sampled training intermediate distances
agree with the separate unpruned BFS implementation.

Student corpus: exactly one successful shortest proof per root, sampled
by uniform choice among optimal actions at each state (not a uniform
distribution over complete paths). 346 student states; 94 have multiple
optimal actions. No noise trajectories in student TRAIN. The generator
uses exact labels to select the demonstrator; those full labels are
withheld from the weak student losses. The teacher uses privileged
exact distance/optimal-action supervision on disjoint teacher roots
(584 states), matching RLT-06 teacher training. This is simulated weak
student supervision, not an experiment with a teacher lacking oracle
access. Teacher-generated targets evaluate 1558 productive successors
per seed. DEV bank 220 states; HELD bank 646 states, 2445 productive
successor examples. The analytic productive-action mask is common to
all student arms. The exact oracle solves all roots optimally.

Architecture: same 10,594-parameter ValueModel as RLT-05/06.
Three seeds 131/149/173; CPU torch 2.10.0+cpu, one thread, deterministic
algorithms. Teachers use 90 AdamW steps, LR .002, batch 12, balanced
depth 1/2/3 and Bellman-anchored distance supervision. Teachers freeze.
Students use 120 AdamW steps, batch 24, LR .002, 40 batches each of
depths 1/2/3; same initialization, batch order and depth schedule within
seed. Every student uses one CE loss with a normalized target distribution:
- single: demonstrated action one-hot
- soft: half demonstration, half frozen teacher softmax(-distance),
  temperature one step
- hard: half demonstration, half teacher top-one
- shuffled: half demonstration, half within-state permuted teacher soft
  distribution over productive actions, preserving probability multiset
- full_exact: half demonstration, half uniform over all exact optimal
  actions (privileged reference, not a universal performance ceiling)

All students use 5760 graph-example visits per fit. No full-optimal-label
policy loss is added to weak arms. Teacher search and target generation
costs are accounted for separately. The primary metric was fixed at V3
direct policy proof completion within shortest length+2, one graph
forward per action; promotion requires a point-estimate improvement
over both single and shuffled. No tuning on held metrics.

## Results

Counts out of 96 seed-root trials; same 32 roots reused across three seeds.
Exact length means completion in the oracle minimum number of actions.
All graph-forward counts refer to V3.

| Arm | V3 completion | V3 exact length | V3 forwards | V6 completion | V6 exact length |
|---|---:|---:|---:|---:|---:|
| Value-search teacher | 87 | 38 | 3583 | 79 | 28 |
| Single demonstration | 75 | 26 | 885 | 60 | 10 |
| Soft ranking | 79 | 33 | 868 | 58 | 11 |
| Hard top-one | 75 | 28 | 883 | 58 | 4 |
| Shuffled ranking | 70 | 32 | 878 | 55 | 12 |
| Full exact reference | 78 | 27 | 880 | 62 | 12 |

V3 per-seed completion:
teacher 29/29/29; single 23/26/26; soft 24/28/27; hard 20/27/28;
shuffled 18/24/28; full exact 26/26/26.
V3 binary/ternary totals (each /48):
teacher 42/45, single 36/39, soft 35/44, hard 33/42, shuffled
27/43, full exact 39/39. Soft gain over single concentrates in
ternary graphs; binary falls one trial. V6 soft trails single and full
exact. Held fixed-bank optimal action choices (/1938 repeated states):
teacher V3 1763; single V3/V6 1670/1519; soft 1692/1521; hard
1632/1476; shuffled 1660/1502; full exact 1666/1491.

Teacher optimal top-one on student TRAIN: 990/1038 (95.38%).
Mean teacher probability mass on exact optimal choices is .51312.
Teacher agrees with the demonstrated action in 840/1038 repeated
training-state trials. On HELD bank, teacher top-one 1763/1938 (90.97%)
and mean exact-optimal probability mass .65667.

Descriptive paired root-resampling intervals (20,000 draws, NumPy RNG
seed 97, seeds fixed, 32 roots resampled):
| Soft minus | Wins | Losses | Difference pp | 95% percentile interval pp |
|---|---:|---:|---:|---|
| Single | 7 | 3 | +4.17 | [-2.08,11.46] |
| Shuffled | 11 | 2 | +9.38 | [2.08,17.71] |
| Hard | 6 | 2 | +4.17 | [-1.04,9.38] |
| Full exact | 5 | 4 | +1.04 | [-5.21,8.33] |

The prespecified point-estimate gate passes. This is a candidate positive
signal for weak-label distillation, not statistical confirmation over
single demonstration or full exact supervision. Root bootstrap treats
seed effects as fixed; limited generator family diversity and multiple
secondary metrics constrain interpretation. The full exact reference
uses a demonstration mixture and is not an upper bound on neural
performance.

## Cost and consequence

Soft student uses 868 V3 graph forwards vs 3583 for value-search teacher
(75.77% fewer), but completes 79 vs 87 trials. These are evaluated graph
examples, not measured FLOPs or wall-clock time. Teacher fitting costs
15235 additional graph forwards / 30442 example-visits across seeds;
target generation adds 4674 successor graph forwards at V3, separately
from held evaluation. The teacher has privileged supervision and extra
cost. A point-estimate gain under weak student labels cannot justify
assuming that those labels are always cheaply obtainable.

The next confirmation should vary independent teacher and student
training seeds and graph generator families, preserve the frozen
temperature and loss mix, and test the gain against the single-path
baseline with a prespecified positive root-level interval. Include
ordinary successful (not necessarily shortest) demonstrations, and
compare against equal-cost extra independently verified demonstrations.
Do not promote the intervention to Lean or pretrained RLT training
without that evidence and source custody.

## Reproduction

The exact executed weak.py is archived at
research/goedel_rlt_07/weak.py.txt. Copy previous archived runners to
base.py, distance.py, bellman.py, distill.py; use the RLT-06 receipt as
prior_receipt.json. The complete archive contains all dependencies,
frozen protocol, prior receipt, raw receipt and both execution logs.
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python weak.py > receipt.json

Second full execution returned byte-identical JSON.
Git blob SHA-1: 6e657e47b10021f824afa609b443d950940ebb02.
SHA-256:
- weak.py: e844be23bc5ce6000fc475fe006baaae0e72c000ec310a08f8750eb100830d32
- prior_receipt.json: 2de286ab88a55b29d92fa32bd358841e6f96e4e47aec978550c1a204494191d6
- receipt.json/replay.json: d7eb0e43a4a37187424513b80e3446568b89c07bf11e8764341dee19dcbd7ba4
- GODEL-RLT-07-cpu-pilot.zip: fb6f8675fecd188ff51f7c3c8009efa2d4ede47bc4bbc9fb20fb4a247faef785

Previous head b96e5e0b42edbde3f80ad94be725ff3078162eef passed hosted CI
(run 47443867263). New head has a separate CI verdict. V3 custody remains
unresolved.
