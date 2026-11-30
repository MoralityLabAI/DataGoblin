# HOL-01: Design dynamics as research curricula

## Original extension, not source-text ingestion

Inspired by Patrick Holleman's public analyses of challenge sequences in [Super Mario World](https://thegamedesignforum.com/features/RD_SMW_4.html), the [composition of recurring skill demands](https://thegamedesignforum.com/features/RD_SMW_5.html), [procedural variation and progression rate](https://thegamedesignforum.com/features/RD_D2_6.html), [quest structure](https://thegamedesignforum.com/features/reverse_design_CT_1.html), and [party mechanics](https://thegamedesignforum.com/features/reverse_design_ff6_1.html). Those are motivating references; the mathematical statements, invented environments, prompts and solutions below are original extensions. No original game level, narrative, character or source passage is reproduced.

## 1. Task morphisms

Represent a task by T=(S,A,P,R,G,B), a state space, available actions, transition kernel, reward, goal predicate and resource budget. An intervention modifies one or more components. A curriculum is a directed graph of such interventions rather than a sorted list of difficulty scores.

An expansion changes the magnitude of a resource demand while preserving the operation set and rule schema. A structural variant can change a transition rule or alter the relation between existing operations. An accumulation composes multiple skill requirements so that the agent must satisfy them jointly or manage interactions between them.

For nested feasible sets F_0 ⊇ F_1 ⊇ ... under a fixed action budget and objective, the optimal attainable reward is nonincreasing. This gives a clean expansion certificate. It does not establish monotonic learning difficulty: an expanded instance can admit a simpler proof or expose a shortcut. Difficulty must be measured under a specified policy class and compute budget.

**Example.** A route with costs [2,4,6,8] needs 20 energy. Increasing the slope from two to three changes the sequence to [2,5,8,11], requiring 26. A budget of 23 therefore admits the initial course and rejects the second. Replacing a cost threshold with a timed gate is a structural change, requiring new information even when both instances have the same minimum cost. The current pilot's evolution family varies an edge weight; it is a preliminary graph perturbation rather than a full structural evolution test.

For model curricula, generate parent/child pairs from explicit interventions and record which invariants survive. Train on a mixture of operations, reserve unseen intervention sequences, and ask a student both to solve an instance and predict which evidence from the parent solution remains valid. This makes curriculum transfer a measurable property.

## 2. Interaction and the failure of independent skill scores

A student can solve individual requirements A and B with high reliability and still fail when they interact. For a fixed horizon, independent feasibility of each requirement only establishes that their sets of admissible trajectories are nonempty. Composition requires their intersection to be nonempty.

**Example.** Two gates open at t=1 mod 4 and t=2 mod 6. Each opens many times in a horizon of 100 ticks. The first requires odd t; the second requires even t. Joint feasibility is impossible. Changing the second offset to 3 makes tick 9 feasible, and subsequent simultaneous openings occur every 12 ticks. A curriculum that only expands the horizon cannot fix the first instance. A structural repair must change a constraint.

For looped models, estimate single-rule accuracy, pairwise accuracy and joint accuracy under fixed maximum passes. A useful interaction residual is joint success minus the product of the corresponding single-rule success rates. This is a descriptive statistic, sensitive to shared difficulty and correlated errors. Stratify by root family and difficulty before interpreting it. Compare adaptive recurrence with fixed recurrence at matched executed passes, and include a simple modular solver where available.

The same design applies to proof goals. Establishing two lemmas separately can fail to support the desired conclusion if their assumptions refer to different witnesses. An exact verifier can distinguish coherent witness reuse from two independently valid but incompatible certificates.

## 3. Safe practice and transfer of a certificate

A checkpoint can restore a resource or reset an irrelevant state component. Consider a deterministic course with positive costs c_1,...,c_n, one checkpoint and capacity C. Placing the checkpoint after station k makes the course feasible exactly when both segment sums are at most C. Thus the minimum capacity is min_k max(prefix_k, total-prefix_k).

In a model, a related intervention is to allow a fresh scratch state between subproblems while preserving a compact verified certificate. Its benefit is empirical. A reset can erase relevant dependencies as well as irrelevant computation. Design tests in which the certificate is sufficient and tests in which it is deliberately insufficient.

**Example.** Costs [4,9,2,7] sum to 22. Candidate checkpoints require capacities 18,13,15. The best choice is after the second station, capacity 13. If checkpoint use itself costs an additional two energy on the first segment, the minimum changes to 15. A previously optimal certificate must be rechecked when the reset has a cost.

This connects to policy-relative compactification: merging states is safe for a specified policy or goal when the retained signature preserves relevant future decisions and their values. Current-resource signatures are insufficient when an earlier action changes a future gate. Use constructive counterexamples to train the boundary of a compression theorem rather than treating compression as a universally beneficial heuristic.

## 4. Progression as investment under a budget

The pilot acceleration model is a small optimal-control problem. A baseline earns r points per tick; an upgrade consumes k ticks and subsequently earns R>r points per tick. With a fixed target H and no other constraints, optimal completion time is min(ceil(H/r), k+ceil(H/R)). Moving baseline earning time after the upgrade weakly increases progress at fixed elapsed time; delaying purchase cannot beat an immediate purchase under these assumptions.

**Example.** H=90, r=3, R=6, k=8. Baseline completion takes 30 ticks; immediate investment takes 23. For H=24 the analogous costs are 8 and 12, so purchasing is wasteful. The horizon changes whether investment is rational.

A research agent has related decisions: whether to spend compute on a reusable lemma, to index a repository, or to build a verifier. These costs should be charged to a common budget. A realistic extension introduces uncertain later workload, resource prerequisites and a choice among upgrades. The simple threshold theorem becomes a baseline against which learned adaptive policies can be compared. It does not prove that an actual learning curve follows the toy progression model.

## 5. Design degrees of freedom and constrained generation

A generator produces meaningful variation when its choices change a task's causal structure or solution, while the rules remain interpretable. A large number of distinct strings can represent a single equivalence class of problems. For instance, relabeling all nodes in a prerequisite DAG preserves its set of legal orders up to relabeling. Count distinct structural roots separately from text presentations.

A second issue is rejection bias. A generator that proposes tiles independently and rejects illegal combinations samples from a conditional distribution. Changing the proposal inventory alters the accepted distribution even if the legality rules stay fixed. A benchmark claiming balanced structural coverage must inspect accepted families, not just proposal quotas.

**Example.** An inventory of 3,5,2,4 distinct tiles of types A,B,C,D produces 91 possible two-tile pairs. Requiring different types and forbidding A-D accepts 15+6+10+20+8=59 pairs. Acceptance probability is 59/91. If the inventory of D doubles, every allowed pair containing D gains probability mass relative to an allowed A-B pair. A rejection sampler is not uniform over legal type combinations.

For Aleph, compare raw variants, canonical structural roots, and admitted text after custody filtering. Use matched-token ablations between a broad set of mechanics and repeated paraphrases of a narrow set. A policy that selects a new mechanic can yield more transfer even when a narrow mechanic supplies cheaper correct labels. This is a hypothesis to test rather than a numerical estimate of token value.

## 6. Curriculum assembly and diagnostic repairs

Represent prerequisites by a DAG. The count of legal course orders equals the number of topological sorts. A course with fewer orders constrains scheduling more strongly, though it may make learning easier by reducing choice.

For four skills with prerequisites C<-A, D<-B, all valid orders interleave the two chains. There are six. Adding C<-B leaves A and B in either order before C, while D only requires B, resulting in five legal orders. Adding D<-C leaves two. A designer can use this count as a coarse measure of freedom while preserving the same inventory of tasks.

A next-stage task should ask the model to repair a course rather than just evaluate it: require that the target remains reachable, that no single skill can be bypassed, and that the number of legal orders falls inside a requested range. Exhaustive enumeration at small n provides an exact checker. Larger n is an extrapolation test, since counting arbitrary topological orders is computationally hard.

For asymmetric roles, evaluate multiple objectives under common constraints. With additive skill vectors, feasible pairs can be enumerated and cost minima checked. A more difficult extension forbids some synergistic interactions, introduces conditional skills, or asks for a minimal mechanic change that makes every role participate in at least one optimal solution. This tests constructive design, sensitivity, and fairness criteria rather than arithmetic alone.

## 7. Prioritized continuation

| ID | Extension | Exact evaluation |
|---|---|---|
| HOL-02A | Structural mutation and repair | paired shortest-path or reachability witnesses |
| HOL-02B | Compositional gates with state, memory and resets | BFS over product state; independent bounded trace enumeration |
| HOL-02C | Construct a cadence under skill and difficulty constraints | enumerate candidate schedules and compare feasibility / objective |
| HOL-02D | Inverse mechanics from observed outcomes | enumerate consistent rule hypotheses; test held-out traces |
| HOL-02E | Reusable proof or policy certificates across variants | replay certificate; measure transfer at equal compute |
| HOL-02F | Minimal counterexample to a proposed state quotient | distinguish states by goal or reachable observation traces |
| HOL-02G | Constrained randomized generation | exact conditional distribution; distribution shift checks |
| HOL-02H | Adaptive-depth learning curriculum | matched-pass control, unseen structural templates, independent verification |

A good production corpus contains diagnostic failures, proposed repairs and verified witnesses. It should vary the operation vocabulary, graph structure and intervention composition; merely increasing numeric parameters can create vast quantities of near-repeated traces.

## 8. Pilot and operational boundary

Run with Node 18+:

    node pre-train/data-sets/game-design/hol-01/generate.mjs --per-family 64 --eval-per-family 8 --out hol01-out

The committed pilot has 512 training examples, 64 development and 64 test examples checked but not committed, 52,775 whitespace-delimited words in the train text field and 354,222 train text characters. The original generator was exercised in a JavaScript runtime; the standalone Node wrapper needs a fresh CLI smoke test after its word-count correction. Numeric answer checking compares two algorithms (three for the acceleration family). The prose itself has not been independently verified. Train on the text field alone; metadata is for provenance, custody and evaluation.

Start with 512 roots per family for the next qualification; use the frozen Aleph tokenizer and all existing corpus custody indexes including the nine continuation shards. Keep eval data separate and reserve entire structural families or intervention sequences for genuine extrapolation tests. The current public hash partition prevents identical parameter roots within a run, not semantic near-duplicates or benchmark contamination. Recheck against HOL-01 and all previously staged releases before scaling or packing. Stop on low novelty or low retention; no need for any teacher model or paid annotation calls.

The corpus is candidate-only. It has no measured Aleph token count yet, and no HF upload or new scheduled positions have been claimed. The goal of a larger HOL series is original, verified design reasoning, not a numerical multiplier on copyrighted essays.
