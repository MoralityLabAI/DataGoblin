# Filtering courier decisions for ambiguity

**Use the filter to audit what a learner can see.** On the original courier export, every one of the 826 full inputs was distinct. Exact grouping found no conflicting labels and made no change to training or predictions. In a deliberately reduced interface with five sensors, 301 of 337 held-out decisions had no action that was shortest in every matching case in the archive. Restoring the legal-action menu reduced that count to five. [Preregistered protocol](COURIER_AMBIGUITY_PROTOCOL.md)

## A verified example

Two held-out couriers both started at site 0 with no permit, cargo or evidence. Both had an empty action history and the full move allowance. Their five sensor readings were identical. In one world the only shortest first action was **move to site 4**. In the other it was **move to site 1**. Independent live native transition enumeration checked both optimal-action sets, and native MeTTa certified a complete route and final STOP for each. This post-hoc check found 26 pairs of held-out starting worlds with identical sensors and disjoint shortest-action sets. Including the legal menu distinguished all of those starting pairs.

The registered witness audit also found a conflict with the menu present later in a trajectory. At site 0, with the first evidence item and no permit or cargo, the available menu contained moves to 4 and 6, issuing a permit and STOP. One world required issuing the permit as the shortest first action. The other required moving to site 6. The public map and budgets had been withheld from this interface. The registered witnesses across both reduced views took 416 live native calls, including verification of the state graphs and five complete route/STOP replays.

## What was compared

The source comprised 826 decision frames from 64 worlds, with two archived, certified shortest traversals per world. An independent graph calculation reproduced the legal actions and all five stored target-weight dictionaries in every frame. We used 40 worlds (489 decisions) for fitting and 24 different worlds (337 decisions) for evaluation. Physical and semantic world identities were disjoint. This is an internal reanalysis of an existing synthetic export.

For the original view we grouped the exact model tokens and legal mask. For the other two, each learner saw place, permit, cargo and two evidence flags, with or without the legal menu. There was no preceding trajectory in any learner input. Hyperon computed the intersection of the shortest-action sets for each group, checked independently with Python. A nonempty intersection establishes consistency within the observed examples. A singleton cannot show whether an unseen example could contradict it.

| Learner input | Different inputs across all 826 frames | Inputs with a witnessed conflict | Held-out decisions with a conflict, using all evidence / 337 | Using held-out evidence alone / 337 |
| --- | ---: | ---: | ---: | ---: |
| Original tokens and legal menu | 826 | 0 | 0 | 0 |
| Five sensors and legal menu | 749 | 7 | 5 | 2 |
| Five sensors | 124 | 101 | 301 | 255 |

Every observed conflict had a disjoint pair. Of the held-out decisions, 337, 297 and 4 respectively had an input never seen during fitting. The sensors-only result chiefly measures recognizing a familiar input in a different world.

Random sampling drew raw rows. Exact deduplication removed repeated input and target-set combinations. Ambiguity-aware curation selected distinct inputs, using their shared actions as targets or teaching abstention when no action was shared. All three trained on 121 examples for each of five paired seeds. The budget equaled the number of different sensors-only training inputs, so the aware arm included all 121 there. All arms used identical 64-tree learner settings. The 45 runs persisted 34 distinct fitted models because some conditions had identical training data. Models, selections and predictions were locked before held-out targets were graded.

## Held-out decisions

The combined score credits an action that works across all observed matches or an abstention where no shared shortest action exists. Actual-world accuracy credits an action only if it is shortest for the individual world. Coverage is the percentage of decisions where the learner gave an action. The percentages below pool predictions on the same 337 held-out frames across five fits (1,685 predictions per row).

| Input | Curation | Combined score | Actual-world action accuracy | Coverage | Appropriate abstentions | Unnecessary abstentions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original | All three arms, identical | 61.6% | 61.6% | 78.3% | 0 | 366 |
| Sensors + menu | Random | 65.2% | 65.2% | 84.7% | 4 | 253 |
| Sensors + menu | Exact deduplication | 64.9% | 64.7% | 85.6% | 6 | 237 |
| Sensors + menu | Ambiguity-aware | 63.9% | 63.7% | 83.2% | 6 | 277 |
| Sensors only | Random | 30.7% | 27.1% | 78.8% | 354 | 4 |
| Sensors only | Exact deduplication | 32.6% | 26.4% | 76.6% | 389 | 5 |
| Sensors only | Ambiguity-aware | 83.5% | 15.1% | 26.1% | 1,237 | 9 |

In the sensors-only view, the aware arm chose a shared shortest action in **170/180** answerable evaluations, against 160/180 for exact deduplication. It also abstained in **1,237/1,505** ambiguous evaluations, against 389/1,505. Always abstaining would score **89.3%** on this combined metric and give zero useful actions. This post-hoc reference shows how strongly the metric rewards abstention when the input hides the map. None of these measurements tests whether requesting additional information resolves the ambiguity or increases live delivery.

### Paired changes

Differences below are percentage points, with a 95% stratified world-bootstrap interval. They weight each of the 24 worlds equally after averaging the five paired seeds, which can yield slightly different differences from the pooled table.

| Input | Ambiguity-aware minus | Combined change [95% interval] | Actual-world action change [95% interval] |
| --- | --- | ---: | ---: |
| Original | Either baseline | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| Sensors + menu | Random | −1.16 [−2.25, −0.14] | −1.31 [−2.39, −0.27] |
| Sensors + menu | Exact deduplication | −1.10 [−2.06, −0.19] | −1.10 [−2.06, −0.19] |
| Sensors only | Random | +53.67 [+49.38, +57.73] | −13.05 [−15.15, −10.99] |
| Sensors only | Exact deduplication | +51.92 [+47.66, +56.15] | −12.34 [−14.47, −10.07] |

### Rare cases and sensitivity checks

A rare training input occurred in one or two training worlds and had a shared acceptable action there. The sensors-only aware arm retained **28/28** such inputs in every fit. Random retained 7–9 and exact deduplication 7–10. On the 20 held-out decisions whose input was rare in training and still answerable in the combined cohort, the aware arm gave a correct shared action on 100/100 evaluations across five fits, versus 90/100 for random and 88/100 for exact deduplication. The aware arm's complete coverage of the 121 training inputs explains the retention advantage at this sample budget.

With the menu, 441 rare training inputs existed. The aware arm retained 112–116, random 106–113 and exact deduplication 111–116. The corresponding held-out correct shared-action counts were 106, 106 and 108 out of 115. All 489 original training inputs qualified as rare. Each original arm retained 121, and none recurred on a held-out world.

Using held-out evidence alone to determine shared actions, the sensors-only combined scores were 33.1% for random, 34.1% for deduplication and 72.5% for the aware arm. The always-abstain reference there was 75.7%. On the original view, removing the common 0.50 confidence threshold raised all three arms from 61.6% to 75.3% actual-world accuracy. With sensors only, removing that threshold gave combined scores of 9.8%, 9.6% and 83.5% respectively. Explicit abstention targets account for most of the aware arm's behavior.

## Reproduce

Use Hyperon 0.2.10 and the original pinned Storyworld and LoopedTransformers checkouts. Put the LoopedTransformers checkout on the Python module path. The experiment uses NumPy, scikit-learn and joblib on CPU. From the DataGoblin root run the two phases into a fresh directory. The [original archive receipt](../metta_research_bench/courier_hybrid/CONFIRMATION_RECEIPT.json) identifies the source artifact.

```text
python -m metta_research_bench.courier_hybrid.ambiguity_curation fit ../courier-confirmation.zip ../metta-storyworld ../courier-ambiguity
python -m metta_research_bench.courier_hybrid.ambiguity_curation score ../courier-confirmation.zip ../metta-storyworld ../courier-ambiguity
```

| Artifact | SHA-256 |
| --- | --- |
| Fit, selections and held-out predictions | `56cadd374839d8900b8fcf84063e778f320c811ba84148840a0e493335362d44` |
| Graded report file | `151c6ddd7b8b16b81f1dde9728f13f94078bd88052bd269b701ae972dfe09bdf` |
| Canonical group ledger | `a8d9aa559894ce1df19b67bf1c6bb4e418d951ab7f1ea938b9df566dc9578cbb` |
| Canonical registered witness ledger | `ca50a997a4d7767483e4015135d7f49641f7de340dff6d523750d3d27aa905b8` |

An independent audit rebuilt all 45 selections, loaded the hashed fitted models and reproduced all 15,165 held-out predictions under both decision rules. It reconciled the main scores and all 12 world-weighted estimates and intervals. The additional start-state audit used only the held-out worlds and made 215 live native calls for the example above. The scoring command saves that supplementary result in `starts.json`.
