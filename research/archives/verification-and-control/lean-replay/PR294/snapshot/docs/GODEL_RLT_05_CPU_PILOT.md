# GODEL-RLT-05: anchored Bellman consistency on random proof DAGs

Date: 2026-12-05 Asia/Taipei. CPU-only exploratory synthetic Horn experiment.
Nine fits and a full deterministic replay. No paid API, pretrained-model fit,
Lean replay or Goedel-V3 corpus access.

## Frozen protocol

Before fitting, wrote PROTOCOL.md (SHA-256
bef79334d780b51da4e332070f9ffaea344509f59aa0e70ff1557ad2a9fd3b91).
48 TRAIN, 16 DEV random core DAGs with one- and two-premise rules,
16 HELD longer core DAGs, 16 HELD longer core DAGs with ternary rules.
Seed ranges start at 35000/45000/55000/65000 respectively. Reject insufficient
minimum distance and duplicate labeled core topology signatures.
All 96 accepted signatures are distinct across splits. This is not a
canonical graph-isomorphism test. The random generator shares a backbone
design across families; longer graphs and ternary rules are explicit shifts.
18 facts, 24 rules; extra distractors cannot produce core facts.
Shortest initial lengths 4-8 for train/dev and 6-10 for held.
All 96 root distances agree with separately implemented unpruned BFS,
plus 24 sampled TRAIN intermediate states. Exact oracle is the ceiling:
32/32 held roots solvable at the minimum action count. The oracle shares
the finite Horn problem semantics; it does not certify arbitrary Lean proofs.
Construct two oracle/noise rollouts per root, with 40% probability of a
productive nonoptimal action when available. Deduplicate sampled states per
root. State banks: 644 TRAIN, 219 DEV, 562 HELD; 1,910 productive successor
examples in the held bank (including duplicates where actions reach the
same state). Every sampled nonterminal satisfies the exact Bellman equation.

Common architecture: 10,594 parameters, relational tied residual cell,
goal-rule and global mean pooling, scalar positive distance head.
Hard-code terminal distance zero. Normalize distances by four.
All arms receive the same shortest-action-set policy cross-entropy and
.5*(current distance MSE + successor distance MSE). All have the analytic
productive-action mask. Bellman arm adds MSE of current estimate against
detached (1/4 + minimum predicted productive successor value). Shuffled arm
permutes those targets within batch (same values/marginals and coefficient).
All arms compute every successor forward; gradients from the added
residual change the current estimate and shared representation, not the
detached target on that step. Labels already include exact current and
successor distances, so Bellman consistency is an inductive bias rather
than extra oracle information. The loss coefficient is 1.

Seeds 131/149/173, identical initialization, batches, within-seed depth
schedule and shuffling permutations. CPU torch 2.10.0+cpu, deterministic
algorithms, one thread. 90 AdamW steps, batch 12 current states with all
productive successors, LR .002. 30 batches each at depth 1/2/3.
Matched training graph forwards and cell visits across arms; not measured
hardware FLOPs or wall-clock equivalence. Primary metric frozen before
fitting: direct greedy productive-mask policy at depth 3 within each root's
shortest proof length +2. Secondary: depth 6, exact-length completion,
greedy value lookahead, fixed-bank distance and ranking metrics.
Value rollout evaluates all productive successor graphs per action; this
is an additional inference-time search cost.

## Results

Counts /96, three seeds over the same 32 held-out roots (repeated measures).
Exact length = minimum number of productive rule applications.

| Arm | Policy V3 | Exact length | Value V3 | Exact length | Policy V6 | Value V6 |
|---|---:|---:|---:|---:|---:|---:|
| Anchored | 85 | 48 | 87 | 46 | 80 | 75 |
| Bellman | 83 | 48 | 90 | 45 | 82 | 78 |
| Shuffled | 89 | 51 | 82 | 35 | 82 | 51 |

Per-seed V3 direct policy: anchored 28/31/26; Bellman 29/28/26;
shuffled 31/31/27. Value rollout: anchored 29/29/29; Bellman 30/30/30;
shuffled 28/28/26. Bellman vs anchored paired policy wins/losses 3/5;
value wins/losses 3/0. Bellman vs shuffled policy wins/losses 0/6;
value wins/losses 8/0. Stratification by held family (long/ternary, /48):
policy anchored 41/44, Bellman 40/43, shuffled 44/45.
Value anchored 43/44, Bellman 45/45, shuffled 40/42.
Descriptive percentile root-resampling intervals with seeds held fixed
(20,000 bootstrap resamples of 32 roots, NumPy RNG seed 94):
Bellman-minus-anchored policy difference -2.08 pp, interval [-8.33,3.13];
value difference +3.13 pp, interval [0,7.29]. No confirmatory inference
or independent-seed population guarantee.

| V3 shared held bank (MAE in steps) | Anchored | Bellman | Shuffled |
|---|---:|---:|---:|
| Current distance | 1.40259 | 1.17994 | 1.42195 |
| Successor distance | 1.21258 | 1.02906 | 1.12225 |
| Bellman residual | .50599 | .50182 | .70136 |
| Policy chooses optimal action /1686 | 1542 | 1536 | 1557 |
| Value chooses optimal action /1686 | 1572 | 1567 | 1528 |

Depth-6 current distance MAE 2.00389 / 2.33578 / 2.90600.
Depth-6 Bellman residual MAE .88553 / .97523 / 1.10508.
Dev V3 current MAE .68721 / .74248 / .97279.
The Bellman arm improves held distance estimation at depth 3 but fails
to improve the frozen primary policy metric. Exact optimal-length value
completion falls by one despite +3 budgeted completions. Value ranking
on the fixed state bank also does not improve relative to anchored.
Depth extrapolation of distance predictions remains unstable.

Inference graph-forwards V3:
anchored policy 818, value 3242;
Bellman policy 820, value 3279;
shuffled policy 811, value 3390.
Bellman value search spends 3.999x graph-forwards relative to Bellman
direct policy for 90 vs 83 budgeted completions. These are graph examples
evaluated, not elapsed time or measured FLOPs. All V3 forwards use
three cell visits. Value search gains cannot be treated as compactified
inference. Comparisons across value-search arms also have differing
realized rollout work because they take different paths.

## Mathematical interpretation

In a finite monotone reachable state graph, each productive action adds
a fact. Thus the graph is acyclic when restricted to productive actions,
and distance is the unique solution of the terminal condition d=0 at
goal states and d(s)=1+min_a d(T(s,a)) elsewhere.

If a predictor has exact terminal values and *uniform* absolute Bellman
residual at most epsilon, and L(s) is the maximum number of productive
steps before goal termination, reverse induction gives

    |dhat(s)-d(s)| <= L(s) epsilon.

Proof: subtract the two equations and use that min is 1-Lipschitz in
sup norm; bound each successor error by induction. The maximum residual
path length is bounded by the number of absent facts. Here goal
reachability is preserved under monotone additions. If every successor
distance estimate differs from truth by strictly less than 1/2, then
greedy value ranking cannot choose a suboptimal action, because the
integer distance gap is at least one. Empirical mean residual/MAE do
not establish either uniform premise. This argument is a finite-graph
mathematical observation, not a Lean-formalized theorem or a general
convergence result for neural Bellman training.

## Next experiment

Freeze a new random graph cohort. Distill the value-ranked action
distribution into the direct policy at matched training compute.
Because the optimal-action labels are already available, compare exact
optimal-set imitation, predicted value ranking, and shuffled rankings.
Evaluate one direct forward per action for all arms; reserve multi-
successor value search as a compute-reported teacher/reference. Include
an explicitly independent held-graph generator and a root-level
promotion gate requiring an improvement in verified proof completion.
Retain negative outcomes. Avoid assuming this transfers to Lean or
pretrained recurrent transformers.

## Reproduction custody

Copy archived runners to base.py, distance.py and bellman.py:
- research/goedel_rlt_02/depth.py.txt
- research/goedel_rlt_03/distance.py.txt
- research/goedel_rlt_05/bellman.py.txt

Run with CPU torch:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python bellman.py > receipt.json

Full second replay completed with byte-identical JSON receipt.
The runner's Git blob matches local source exactly
(63bc15bca8c90cbc6a427b6910fc6343c2e33089).
Archive contains source, frozen protocol, raw receipt and both logs.
Receipt remains in the chat artifact rather than committed to the repo.

SHA-256:
- base.py: 96e5d0d096ea52a3126f51652cbf75995aa2447f084332a4e7f69d3a73e7766e
- distance.py: 8c15b3c71298127bdff3ff4336a4988bc3db8fd3add833594b29d612ceb6a20a
- bellman.py: 0c8629031f40d26f062a8b698490b0273ebfa4ecee76ea17efde1effce0156c5
- receipt.json/replay.json: fd3e169f2c0bca2f0412a06072fd2555a151ab8f6175ee47881d32bad211cf2b
- GODEL-RLT-05-cpu-pilot.zip: bc89f2aba399d8c5447cb1b71c0fbb12a78b94a2cc0372158b935a2ed12b9096

Prior PR head 1921d23218a63e21df82677c180b3a96e66fe720 passed hosted CI
(run 47435121121). The current head requires its own CI verdict.
Goedel-V3 source custody remains unresolved.
