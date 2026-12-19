# GODEL-RLT-06: single-forward student distillation from value search

Date: 2026-12-05 Asia/Taipei. Exploratory synthetic finite Horn deduction.
Three teacher fits plus 12 matched student fits. A full deterministic
replay completed. No V3 corpus access, Lean replay, pretrained model
training or paid inference.

## Protocol

Frozen before fits: PROTOCOL.md, SHA-256
6729f02c1e1cbcd4d242e8aea41000843ac31aecf95a4fa0b7299e068b6b5ac2.
48 teacher TRAIN roots, disjoint 48 student TRAIN roots, 16 DEV roots,
32 HELD roots from a separate layered generator (16 binary, 16 ternary).
Seed starts 75000/85000/95000/105000/115000. All 144 labeled core
topology signatures distinct across cohorts; this is not canonical
graph isomorphism or statistical independence of generator families.
Every root distance agrees with an independently implemented unpruned
BFS. Twenty-four sampled intermediate TRAIN states also pass BFS
distance comparison. The shared reference semantics are monotone Horn
rules, not arbitrary Lean proofs.

619 teacher training states, 612 student training states, 220 DEV
states, 652 fixed HELD states. Student targets evaluate 2,582 productive
successor examples per teacher; held bank 2,618 successor examples.
Both teacher and student use the prior 10,594-parameter ValueModel
architecture. Student value head remains unused in the loss. Teachers
train as in GODEL-RLT-05 (90 steps, batch 12, AdamW .002, balanced
depths 1/2/3, current and successor distance anchors plus detached
Bellman target). Teachers freeze before student target generation.
Teacher seeds offset by 10,000; student seeds 131/149/173.
Targets are softmax(-predicted successor distance in steps) over
productive candidates, at teacher depth 3, temperature one step.
Shuffled control permutes the probabilities within each state's
productive-action set, preserving its multiset and invalid-action mask.
All students receive exact optimal-action-set policy loss, analytic
productive mask, 120 AdamW updates, batch 24, LR .002, 40 each of
depths 1/2/3. Each seed shares initialization, batch draws and schedule
across student arms. Auxiliary coefficient one for exact uniform
optimal-action cross entropy, teacher soft CE, or shuffled teacher CE;
zero for base. All arms compute CE. 5,760 student graph-example visits
per fit. This matches student training work nominally, not teacher
generation cost or hardware FLOPs. The learned ranking is not extra
oracle truth; the exact shortest-action set is already available.

Frozen primary outcome: direct greedy policy completion within shortest
length +2, at depth 3, one evaluated graph per action. Secondary metrics
include exact-length completion, fixed-bank ranking, depth 6 and
value-search teacher reference cost. Promotion requires paired gain over
base, exact, shuffled. No depth or temperature selection from held data.

## Results

Counts out of 96 seed-root trials (three seeds, same 32 held roots).
These are repeated measurements, not 96 independent theorem lineages.

| Arm | Completion V3 | Exact length V3 | Graph forwards V3 | Completion V6 | Exact length V6 |
|---|---:|---:|---:|---:|---:|
| Value-search teacher | 96 | 47 | 3838 | 68 | 21 |
| Base student | 85 | 30 | 854 | 75 | 21 |
| Exact uniform optimal-action student | 91 | 36 | 834 | 78 | 26 |
| Distilled ranking student | 84 | 32 | 851 | 56 | 15 |
| Shuffled ranking student | 83 | 35 | 846 | 76 | 25 |

V3 per-seed completions: teacher 32/32/32, base 31/24/30, exact
32/27/32, distilled 28/27/29, shuffled 28/27/28.
V6 per-seed completions: teacher 31/16/21, base 25/26/24, exact
24/24/30, distilled 29/10/17, shuffled 29/22/25.
V3 binary/ternary root-group totals (each /48): teacher 48/48, base
43/42, exact 45/46, distilled 40/44, shuffled 37/46.

V3 fixed-bank optimal-action choices (/1956 repeated state observations):
teacher 1867, base 1755, exact 1822, distilled 1794, shuffled 1788.
V6 students: base 1621, exact 1725, distilled 1393, shuffled 1721.
Teacher bank ranking is measured at V3 only.
Teacher optimal top1 on student train states: 1760/1836 (95.86%);
mean total teacher target probability on exact optimal actions 55.85%.
On held states: 1867/1956 (95.45%); mean optimal mass 63.88%.
A high top1 ranking does not imply a concentrated distribution on
correct actions. Distillation may transfer the teacher's probability
mass on suboptimal actions; causal attribution is untested. Temperature
and objective were fixed. No broader conclusion about all distillation
methods is justified.

Paired distilled-minus-comparator wins/losses and descriptive root
bootstrap intervals (20,000 root resamples, NumPy seed 97, seeds held
fixed):
- Base: 6/7, -1.04 pp, interval [-8.33, 5.21].
- Exact: 2/9, -7.29 pp, interval [-15.63, 0].
- Shuffled: 4/3, +1.04 pp, interval [-6.25, 7.32].
The primary promotion gate fails. Exact supervision achieves the best
direct result. Both learned and exact student policies retain part of
the teacher's search performance with lower graph-forward cost.
Teacher V3 spends 3838 graph forwards vs exact student 834 (~4.60x)
and distilled student 851 (~4.51x). Teacher training additionally
requires 15,907 graph forwards (31,826 graph-example visits) across
three seeds, plus 7,746 successor forwards to generate student targets.
Graph forwards are example counts, not measured runtime or FLOPs.
Teacher labels are generated once per seed and reused. Teacher and
student training costs differ; the direct-policy arms match each other.
Teacher reference is an empirical model search, not the exact symbolic
oracle, which solves all 32 roots optimally.

## Interpretation and next experiment

The six pilots suggest exact certificate/state supervision is a strong
baseline in a finite domain where the verifier supplies rich labels.
Learned value targets should be tested where the available supervision
is weaker, such as a single successful trajectory per problem rather
than the complete set of optimal actions. Use a fresh frozen cohort.
Compare single-path imitation, teacher value ranking, teacher top-one,
shuffled ranking, and a full exact-label ceiling. Keep direct inference
compute matched and charge teacher generation separately. The restricted
label regime should be explicit; it must not be used to claim a gain
over full exact supervision unless demonstrated. Consider an
oracle-filtered teacher distribution as an additional control if
exact labels are available; it cannot be used in a weak-label setting.

## Reproduction custody

Copy archived source snapshots to base.py, distance.py, bellman.py,
distill.py:
- research/goedel_rlt_02/depth.py.txt
- research/goedel_rlt_03/distance.py.txt
- research/goedel_rlt_05/bellman.py.txt
- research/goedel_rlt_06/distill.py.txt

Run with CPU torch:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python distill.py > receipt.json

Full second run produced byte-identical JSON. The runner matches the
Git blob f95fba3a7d319bf67fbf6239b59523a54cca43e6.
The archive contains the exact sources, frozen protocol, receipt, and
both run logs. Raw receipt is retained in the chat artifact rather
than committed to the repo.

SHA-256:
- distill.py: 3394437207925e3f0a4ce8acf98eb1b20c3c4f01eaa4c62761bf500a2d3c2f11
- receipt.json/replay.json: 2de286ab88a55b29d92fa32bd358841e6f96e4e47aec978550c1a204494191d6
- GODEL-RLT-06-cpu-pilot.zip: b4e406dd2c0e0799d78a3863859198cbbb535a533111d392c8d25fe8bd07f4e1

Previous PR head fdc5d52f14380a67e78fed59cb1965a82f66ce1c passed
hosted CI (run 47443160819). New head CI is separate.
Goedel-V3 corpus source custody remains unresolved.
