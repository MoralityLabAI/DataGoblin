# When a courier export hides the next move

**A finite test for ambiguity in verified action labels**

DataGoblin research yellowpaper · 2 December 2026 · [PDF edition](../output/pdf/courier-observation-ambiguity.pdf)

## Abstract

A shortest action can be correct for a simulator state and impossible to infer from the record exported to a learner. We audited 826 verified courier decisions from 64 synthetic worlds by grouping exactly equal learner inputs and intersecting their acceptable first actions in MeTTa. With five sensors, 301 of 337 held-out decisions belonged to groups with no shared shortest action. Adding the legal-action menu reduced that count to five. On the original input every observation was unique, so exact grouping found no conflict. Training a learner to abstain on conflicting inputs preserved rare, answerable cases but reduced actual-world shortest-action accuracy from 26.4% under exact deduplication to 15.1%. The clearest use of the audit is to identify a field worth preserving in an export.

### A conflict at the first decision

Two held-out couriers start at site 0. Neither has a permit, cargo, or evidence from either source. Both have an empty action history and the full move allowance. A learner given the five sensor values receives exactly the same input in both worlds.

| Held-out world | Visible sensors | Only shortest first action |
| --- | --- | --- |
| A | Site 0, no permit, no cargo, no evidence | Move to site 4 |
| B | Site 0, no permit, no cargo, no evidence | Move to site 1 |

Native transition enumeration checked each complete set of shortest actions. The native verifier also accepted a complete route and final STOP beginning with each indicated move. A post-hoc search found 26 such pairs of starting worlds among the 24 evaluation worlds. Giving the learner the legal menu distinguished every one of these pairs. Five held-out decisions still had conflicts later in their trajectories under that interface. [Witness audit and experimental record](COURIER_AMBIGUITY_RESULTS.md)

---

## 1. A finite test for an answerable label

Let an exported decision have an observation $v_i$ and a nonempty set $A_i$ of actions that begin a shortest successful continuation in its actual world. A continuation must fit the remaining move and verification allowances, including the final STOP. For an observation $v$, collect all archive rows with that value and intersect their acceptable actions.

$$
G(v)=\{i:v_i=v\}, \qquad J(v)=\bigcap_{i\in G(v)} A_i.
$$

**Criterion.** A deterministic policy using only $v$ can answer every row in its group correctly exactly when $J(v)$ contains an action. Any such action works in every member. Conversely, the policy must return the same action on identical inputs, so a universally correct answer must belong to every member's set.

Adding a visible field subdivides an existing group. Each subgroup intersects fewer action sets and retains every action that the parent group shared. A measured conflict can therefore disappear when an export includes more information. A singleton also passes this test automatically. Observing only singletons provides no evidence about how the policy handles a future collision.

**Witness construction.** Hyperon 0.2.10 evaluates the intersection over the distinct action sets in each group. Python independently checks the result. For an empty intersection, the auditor first looks for two disjoint sets. Otherwise it removes redundant members while retaining an empty intersection. This matters for a group such as {1, 2}, {2, 3}, {1, 3}, where every pair overlaps. Every conflict actually observed in the courier study had a disjoint pair.

### How much actual-world accuracy is still possible?

A conflicting group can still have an action that works for most of its members. For a finite population of $N$ rows, the best hindsight accuracy of a policy that always chooses one action per visible input is

$$
U=\frac{1}{N}\sum_v\max_a\sum_{i\in G(v)}\mathbf{1}[a\in A_i].
$$

Each input can be optimized independently by choosing its most frequently acceptable action. Counting those maxima gives the following **post-hoc, label-informed ceilings**. They measure the information lost on the recorded rows. An unseen world can change the counts.

| View | Best correct / 826 archive rows | Best correct / 337 held-out rows alone |
| --- | ---: | ---: |
| Original tokens and legal menu | 826 | 337 |
| Five sensors and legal menu | 819 | 336 |
| Five sensors | 423 | 206 |

With sensors alone, a hindsight lookup could satisfy 206/337 held-out decisions (61.1%) even though most of those decisions belonged to a conflicting group. The ceiling uses held-out labels and is unavailable to a trained policy at prediction time.

---

## 2. Experimental design

**Worlds and target.** The DG-METTA-13 courier must deliver cargo and attest two independent evidence sources. The original interface exposes the map, local state, available actions and remaining budgets. Each archived frame comes from one of two certified shortest traversals per world. An independent finite-state calculation reproduced the legal menus and target sets for all 826 frames. We used the actual input to the original decision model, which resets between decisions. The five-sensor interface retains location, permit, cargo and two evidence flags. Its menu variant additionally reveals the legal-action mask. [Source experiment](../metta_research_bench/courier_hybrid/PAPER.md)

**Allocation.** The source export contained 16 worlds in each of four topology families. Within each family we sorted the physical world hashes, assigned ten worlds to fitting and six to evaluation, and checked for disjoint world and semantic identities. This yielded 489 fit decisions and 337 evaluation decisions. The unit of statistical resampling was a world. The primary comparison used the original interface. Both reduced interfaces were prespecified sensitivity tests. [Registered protocol](COURIER_AMBIGUITY_PROTOCOL.md)

**Three equal-budget arms.** Random sampling takes raw decision rows. Exact deduplication takes one row per distinct observation and acceptable-action set. Ambiguity-aware curation takes one row per observation and teaches its shared actions, or explicit abstention if their intersection is empty. All arms used the same row permutation within each seed and 121 training examples. This was the smallest available pool across all combinations. The sensors-only aware arm therefore saw every distinct training observation.

**Learner and lock.** Each fit used a 64-tree ExtraTrees regressor with unit target mass spread equally over acceptable outputs. Each view used five paired sampling and model seeds. The learner selected the highest-scoring visible candidate and abstained when abstention won or the largest score was below 0.50. Only interfaces exposing a menu masked illegal outputs. The 45 fits produced 34 distinct model files because some training selections were identical. Selections, models and held-out predictions were frozen before held-out target grading.

**Three outcome measures.** Coverage is the fraction of decisions answered. Actual-world accuracy counts a response as correct when it is a shortest action for that individual frame. Its denominator includes abstentions. The combined score rewards a shared action on an empirically answerable group or abstention on a group with an empty intersection. The primary grade uses all observed evidence after the prediction lock. Grading with held-out evidence alone measures sensitivity to the reference population.

---

## 3. What the learner gained and lost

Across the archive, the original interface produced 826 distinct inputs, the sensors with menu produced 749, and the sensors alone produced 124. Among the 337 held-out rows, the numbers in conflicting groups were 0, 5 and 301, respectively. Using only held-out evidence to establish a conflict gave 0, 2 and 255. Four sensors-only held-out rows had an observation never seen during fitting. For the original interface, all 337 did.

| Learner input and curation | Combined score | Actual-world accuracy | Coverage |
| --- | ---: | ---: | ---: |
| Original, all three arms | 61.6% | 61.6% | 78.3% |
| Sensors + menu, random | 65.2% | 65.2% | 84.7% |
| Sensors + menu, exact deduplication | 64.9% | 64.7% | 85.6% |
| Sensors + menu, ambiguity-aware | 63.9% | 63.7% | 83.2% |
| Sensors only, random | 30.7% | 27.1% | 78.8% |
| Sensors only, exact deduplication | 32.6% | 26.4% | 76.6% |
| Sensors only, ambiguity-aware | 83.5% | 15.1% | 26.1% |

Each row pools 1,685 predictions on the same 337 frames across five fits. In the sensors-only view, ambiguity-aware curation increased the world-weighted combined score by **51.92 percentage points** versus deduplication (95% interval 47.66 to 56.15), while actual-world accuracy fell by **12.34 points** (95% interval for the change −14.47 to −10.07). With the menu, both outcomes fell by 1.10 points versus deduplication (95% interval −2.06 to −0.19). Intervals use 10,000 paired world resamples within topology, conditional on the fitted selections and the observed group labels.

**Why the combined score rose.** The sensors-only aware arm abstained on 1,237 of 1,505 ambiguous evaluations and chose a shared action in 170 of 180 answerable evaluations. Always abstaining would score 89.3% overall with zero coverage. Reporting coverage and actual-world accuracy makes that incentive visible.

**Rare cases.** The aware arm retained all 28 answerable sensor inputs observed in only one or two training worlds. Exact deduplication retained 7 to 10 per fit. On the 20 held-out decisions whose input was rare in fitting and still answerable in the combined archive, the aware arm chose a shared action on 100/100 evaluations, versus 88/100 for exact deduplication. Those 100 evaluations represent five fits on 20 decisions. The sampling budget gave the aware arm full coverage of the sensors-only training inputs.

---

## 4. Implications and reproduction

**A use for the audit.** When a courier export is intended for next-action supervision, retain the smallest verified conflict and inspect which fields distinguish its worlds. The legal menu resolved most conflicts here. A residual case had the same sensors and menu in both worlds, but one shortest route required issuing a permit and the other required moving to site 6. That pair is a concrete test for the next proposed export schema. A curator could also retain it as an abstention example if the deployed system has a way to acquire the missing information.

**Scope.** The criterion concerns shortest actions for a memoryless learner on observed frames. A longer route can still succeed, and a learner with access to history may distinguish more cases. The starting-world witness rules out history as an explanation for that pair. This experiment used synthetic shortest traversals, a small fixed learner and exact observation equality. Live delivery, the cost of asking for information, and accuracy on novel observation classes remain open questions.

**Relation to earlier work.** Partial-observability research formalizes why the controller's information changes what it can infer about a world. Selective classification studies accuracy together with the fraction of inputs answered. Here the environment supplies sets of acceptable actions, which lets a curator exhibit a finite conflict and vary the export before fitting a policy. [Kaelbling, Littman & Cassandra, 1998](https://www.sciencedirect.com/science/article/pii/S000437029800023X) · [Geifman & El-Yaniv, 2017](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html)

### Reproduce the measurements

Install the DataGoblin package in an isolated Python environment. Place the original confirmation ZIP and the pinned Storyworld and LoopedTransformers checkouts beside the repository. Put the LoopedTransformers checkout on the Python module path. The measured CPU environment used Python 3.12, Hyperon 0.2.10, PyTorch 2.15.0+cpu, NumPy 2.5.4, scikit-learn 1.9.1 and joblib 1.6.0. Use an unused output directory for fitting. [Archived workflow and input artifact](https://github.com/MoralityLabAI/DataGoblin/actions/runs/45212967243) · [Storyworld revision](https://github.com/MoralityLabAI/metta-storyworld/commit/4cfe1713d73b4e508833b668477921adfbe570a6) · [LoopedTransformers revision](https://github.com/MoralityLabAI/LoopedTransformers/commit/950d4d594d87a1f74c6139a928a9b6cb4ab70617)

```sh
module=metta_research_bench.courier_hybrid.ambiguity_curation
export PYTHONPATH="$(cd ../LoopedTransformers && pwd)${PYTHONPATH:+:$PYTHONPATH}"
python -m "$module" fit ../courier-confirmation.zip ../metta-storyworld ../audit
python -m "$module" score ../courier-confirmation.zip ../metta-storyworld ../audit
```

The fit phase writes the prediction lock. Scoring emits the group memberships, conflict witnesses, start-state audit and graded report. To reproduce the hindsight ceiling, count each acceptable action once per member of each group, take the largest count per group and sum. Use the held-out-only groups for the last column of the ceiling table. The registered analysis and supplementary starting-world check are documented with their artifact identifiers. [Source archive receipt](../metta_research_bench/courier_hybrid/CONFIRMATION_RECEIPT.json) · [Experiment results and SHA-256 digests](COURIER_AMBIGUITY_RESULTS.md)
