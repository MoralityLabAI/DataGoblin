# DG-TASTE-11: delayed utility and reusable research certificates

Levels 22–24 add 36 context/difficulty cells to the existing 252.
The twelve context IDs share a generator, rather than twelve scientifically
distinct domains. Each world comprises two research phases with a common
hidden bit g and independent local bits x0,y0,x1,y1. Their Bernoulli priors
are public and all 32 latent states have positive mass. Targets in each
phase are x XOR y, g XOR x XOR y, and g, with public positive weights.
Prediction loss is the average across phases of the weighted per-target
minimum of Bayes Brier risk and the abstention price, plus action prices.
Observations are deterministic conditional on the latent state.

| Action | Resource ticks | Utility surcharge | Evidence |
|---|---:|---:|---|
| inspect_x | 1 | .004 | Local x |
| inspect_y | 1 | .004 | Local y |
| compile | 1 | .003 | None, advances compilation |
| certify | 1 | .004 | Shared g after required compilation |
| direct_parity | 3 | .018 | Local parity |
| submit | 0 | 0 | Locks forecast and advances phase |

Levels 22,23,24 require 1,2,3 compilation steps, with shared budgets
5,7,9. Compilation progress and evidence persist across phases. There
is no retroactive improvement of phase-one predictions. For fair local
bits, a single inspection leaves parity probability exactly one half;
the second inspection makes parity known. A complete certificate is
reusable for the second phase without further certification. The hidden
bit is a deliberately small proxy for a learned scientific abstraction,
not an independently verified theorem or real discovered mechanism.

## Bellman supervision

A public state contains phase, remaining budget, compilation progress,
local action mask and posterior-support bitmask. Integer mass over the
32 latent worlds is filtered by each observed result. For a nonterminal
action, Q(s,a)=price(a)+sum_y p(y|s,a)V(s'). Submission adds the current
phase risk and transfers to the next phase with the remaining budget and
evidence. V minimizes over legal actions. Arithmetic uses integer mass
and floating-point expected values. The learner's label is the optimal
cost of submitting now minus Q(s,a), so delayed improvements and future
opportunity cost enter the supervision.

Enumerate reachable states and fit standardized ridge regression
(alpha 10) on 26 public features: action ID, phase, budget, progress,
local use flags, support size, risk, current target variances, one- and
two-step local gains, costs and target/abstention weights. Tune the
action threshold on dev only. Feature computation includes local
two-step analytical lookahead; this is not a raw neural controller.
The learned policy chooses the highest predicted advantage, or submits
when its score is below threshold.

Eight arms: stop, strictly one-step greedy, two-step within-phase
lookahead, full within-phase planning (local_full), seeded random
state policy, learned ridge, shuffled-label ridge and joint oracle.
Local_full accounts for all available actions within the current phase
but ignores future-phase losses when choosing. All arms share the same
budget cap and prices; actual spending is not matched. Expected loss
and action counts integrate over the model's latent distribution,
rather than relying on a sampled realized trajectory.

## Research certificates

Every training decision records state, posterior integer mass, forecasts,
per-target risk, abstention, current weighted loss, legal action frontier,
action price and resource cost, outcome probabilities, successor states
and their optimal continuation values, local gain, selected action,
oracle value and regret. Replay checks the entire receipt and actual
evaluator-owned observation, with two submissions required.
The frontier contains supervision targets; do not give it to a learned
policy at independent evaluation. No final hidden target labels are exported
directly. The replay API is not a live sandbox.

## Local diagnostic and qualification

Separate public fixture roots:
public-delayed-train-v1, public-delayed-dev-v1, public-delayed-test-v1.
Count 1, levels 22–24; 36 worlds/split and 68,640 train state-action
labels. The learned and shuffled gates select thresholds .01 and .02.
Six focused tests passed locally, including independent fair-XOR and
compile-and-reuse hand calculations and receipt-corruption rejection.
Export smoke produced 12 verified traces and 7,560 state-action rows
at level 22. No generated datasets are committed.

| Arm | Expected loss | Expected spend | First submit certified |
|---|---:|---:|---:|
| stop | .2356162894 | 0 | 0 |
| greedy | .1954747940 | 4.75 | 0 |
| lookahead2 | .1505846310 | 4.277778 | .333333 |
| local_full | .0523063823 | 6.472222 | 1 |
| random | .1987380893 | 5.237439 | .151389 |
| learned | .0525164793 | 6.388889 | 1 |
| shuffled | .1097317609 | 7 | 1 |
| oracle | .0468081409 | 6.472222 | 1 |

Learned minus greedy -.142958315, paired percentile bootstrap interval
[-.155612405,-.130429694], 2000 resamples. Learned minus two-step
-.098068152 [-.120188342,-.074626423]; learned minus shuffled
-.057215282 [-.070191604,-.043384866]. Learned minus full local planner
+.000210097 [approximately 0,.000613095]. The complete local planner
slightly outperforms learned, so the large gain over short-horizon
controls does not establish superiority to full within-episode planning.
Both certify before the first submission in all test worlds, permitting
reuse. Joint planning improves on local_full by approximately .00550.
These are small public-root, model-relative comparisons; no real
research or neural transfer claim. The shuffled learner also discovers
some useful structure and is not a rate-matched null.

## Reproduce and export

Use distinct private evaluator-only DG_TASTE11_TRAIN_ROOT,
DG_TASTE11_DEV_ROOT, DG_TASTE11_TEST_ROOT for confirmation; public
roots above reproduce the diagnostic. Only the train root is needed
for label exports.

    python -m pytest tests/unit/test_taste_delayed.py
    python -m datagoblin.training_gym.taste_delayed bench --count 1 --output runs/taste11-bench.json
    python -m datagoblin.training_gym.taste_delayed labels --count 32 --output runs/taste11-traces.jsonl
    python -m datagoblin.training_gym.taste_delayed states --count 32 --output runs/taste11-states.jsonl

Next: test certificate transfer when the shared mechanism changes,
when reusable abstractions have uncertain scope, and when querying
later episodes may invalidate a cached certificate. Compare learned
metacontrol against complete local planning and a joint planning oracle.
A real BPD experiment must measure frozen model activation features
and actual inference costs; this implementation has neither.
