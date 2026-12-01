# DG-TASTE-10: cost-aware metacontrol, levels 19–21

Twelve context labels share a finite latent-regime decision simulator. This adds
36 context/level cells (252 distinct cells through level 21). It is independent
of the earlier Boolean-theory Session, and does not perform actual model
inference, mechanism invention, or physical experiments.

Each public world describes a prior over 3–5 latent regimes, observation rates
for four abstract operations, and 3–5 binary target prediction problems.
The controller observes an outcome from a paid probe only after it selects the
probe. Reason and search represent computational information probes; search
also unlocks use of the expanded forecast. Experiment and replication share
likelihoods, with independent samples conditional on the latent regime.
Replication requires a completed experiment. Search is limited to one call.
The full generative model is public to the controller even before expanded
forecasting is unlocked: this is a planning proxy, not real open-world research.
No out-of-model latent regime is present.

| Action | Budget ticks | Base loss surcharge |
|---|---:|---:|
| reason | 1 | .0015 |
| search | 2 | .005 |
| experiment | 2 | .004 |
| replicate | 1 | .002 |

Context-dependent price multipliers range from 1 to 1.75. Levels 19, 20 and 21
have budgets 4, 6 and 8. All arms use the same maximum budget and the same
sampled world and outcome tape, but can spend different amounts. The
surcharges are chosen utility weights, not measured inference prices.
The full expected Brier risk of a target with posterior mean q and legal
forecast f is q(1-q)+(q-f)^2. Before search, f is the posterior forecast
restricted to the first two regimes; afterward f=q. For each target, stop
chooses prediction or abstention using the specified abstention price
(.19, .22 or .25). Oracle value is the minimum of stop loss and action price
plus the probability-weighted values of both child states. Integer likelihood
mass and double-precision Bellman arithmetic are used.

## Learned controller and work receipts

Enumerate reachable public sufficient-statistic states and legal actions.
The target is stop loss minus the action's price and expected optimal
continuation loss. Fit ridge regression with fixed alpha 10 and train-only
feature standardization. Seventeen features include action type, budget,
search status, counts, terminal loss, expanded-class mass, forecast
disagreement, uncertainty, posterior entropy, price, one-step improvement,
improvement per tick, abstention price and level. Select the best predicted
advantage if above a threshold tuned only on dev using expected policy loss.
There is no neural activation capture in this implementation.

Compare immediate stopping, a fixed action order, exact one-step planning,
seeded random selection including stop, ridge learned selection, shuffled
training labels and full Bellman planning. The shuffled control tunes its own
threshold on dev and is not spend-matched. Report expected cost-inclusive
loss and regret from the declared model, realized selective loss, full Brier,
coverage, resource spend, and actual CPU selector time. Timing excludes
terminal forecasting, certificate generation, training, and scoring.
Posthoc sensitivity adds 0.01 or 0.1 loss per CPU second to realized loss.
Those coefficients are illustrative, not an economic calibration.

Each train trace includes integer posterior mass, legal action frontier,
both counterfactual stop values, resource and utility costs, expected
myopic and optimal-continuation losses, selected action, oracle value,
decision regret, revealed result and terminal forecasts/abstentions.
Replay checks the entire receipt and evaluator-owned tape. It is an offline
verification API, not secure live IPC; the oracle frontier must be treated
as supervision, not an input to an independently evaluated selector.
State-action labels contain features and Bellman advantage; split by world,
never by state. Neither export includes private held-out target outcomes.

## Public local benchmark (2026-12-01)

An initial generator pilot had almost universal stopping. It was discarded;
signal strengths, prices and abstention distribution were revised before
rerunning on fresh public diagnostic roots. Final public roots:
public-meta-train-v2, public-meta-dev-v2, public-meta-test-v2. These are
reproducibility fixtures, never sealed confirmation roots.

144 worlds per split, count 4 across levels 19–21; 33,696 train
state-action labels. Both fitted gates selected dev threshold .005.
Seven focused tests passed locally, including explicit small-tree enumeration,
a hand-computed Bayesian update, budget/replication checks, deterministic
generation, receipt corruption rejection, and real fit controls. Export
smoke: 12 replay-verified trajectories and 540 state-action records, level 19.
No generated datasets or roots for private evaluation are committed.

| Arm | Expected loss | Realized selective + cost | Coverage | Spend | Selector CPU ms |
|---|---:|---:|---:|---:|---:|
| stop | .20183716 | .20032868 | .320370 | 0 | .00565 |
| fixed | .18269042 | .18585815 | .815046 | 6 | .01972 |
| myopic | .17765938 | .17201094 | .697569 | 3.180556 | .40709 |
| random | .19272679 | .18409968 | .544792 | 2.729167 | .03661 |
| learned | .17755083 | .17310577 | .769444 | 4.319444 | .73117 |
| shuffled | .18180931 | .18105617 | .828125 | 6 | .73087 |
| oracle | .17483452 | .17207317 | .785648 | 4.173611 | 5.57108 |

Learned minus myopic expected loss: -.00010855; paired world bootstrap
95% percentile interval [-.00105411,.00074750], 2000 resamples. Learned
minus shuffled -.00425849 [-.00515549,-.00332425]; learned minus stop
-.02428634 [-.02770768,-.02084066]. Learned recovers about 89.9% of the
oracle improvement over stop but has no established advantage over the
cheaper myopic selector. Results are exploratory, model-relative and
from public roots. Timing is one local measurement, not a robust speed
benchmark. Actual neural compute, BPD activation guidance, theory-search
transfer and new generator-family confirmation are outstanding.

## Reproduce / generate

Set distinct evaluator-only DG_TASTE10_TRAIN_ROOT, DG_TASTE10_DEV_ROOT and
DG_TASTE10_TEST_ROOT. For labels or states, only the train root is required.
Use fresh private roots for confirmation. No hidden evaluation labels in
training, no model access to oracle receipt fields during independent tests.

    python -m pytest tests/unit/test_taste_meta.py
    python -m datagoblin.training_gym.taste_meta bench --count 4 --output runs/taste10-bench.json
    python -m datagoblin.training_gym.taste_meta labels --count 32 --output runs/taste10-traces.jsonl
    python -m datagoblin.training_gym.taste_meta states --count 32 --output runs/taste10-states.jsonl

Next, introduce genuinely nonmyopic action synergies and preregister an
independent generator family. Couple the controller to a live looped model
with measured token, wall and CPU/GPU cost; compare myopic, learned,
activation-augmented and shuffled-activation selectors under matched
budgets. Reuse the stage-nine predecision feature-custody protocol.
