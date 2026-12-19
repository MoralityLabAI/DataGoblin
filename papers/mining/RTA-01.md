# RTA-01: Prospective research taste and certified stopping

2026-12-03. Implementation of the finite decision-gym portion of [GDM-TASTE-01](GDM-TASTE-01.md), continuing GDM-02. Tested source blobs:
- rta01.py: 41a53c1c2327d87ee441219925b6a54dffc92712
- rta01_confirm.py: 9f8bdd4ca56eec6813bd58c77b8af63725459e6c

## Hypothesis and design

A model that sees only realized scientific success will learn some lucky but costly choices. Supervision based on prospective expected net value can improve action selection given the same public information. A mathematical upper bound can screen economically dominated investigations before they consume resources.

Each root specifies 32 mutually exclusive hypotheses, a public prior, a binary terminal claim per hypothesis, seven deterministic tests with known conditional outcomes, costs, a resource budget 3–5, and wrong-claim penalty 1.2–2.4. Correct claim reward is 1 and abstention reward is 0. Every acquisition unit costs 0.06 reward units, in addition to the hard budget. The unknown state is never supplied to the policy. Test outcomes reveal which hypotheses remain; policies see the posterior and tests. Evaluation integrates over all hidden states via belief-state dynamic programming; no realized confirmation reward is used for action choice.

Training families: parity2, parity3, nuisance and null. Structural transfer families: parity4, and3 and mux. Null roots have high prior confidence and affordable tests independent of the claim, making it rational to stop. Here null means absence of actionable evidence, not absence of a true underlying state. Roots randomize feature identity, prior, costs, test order and reward penalty. There are only seven symbolic test templates; transfer to unrestricted scientific problems remains untested.

For posterior state s and budget b, define T(s) as the maximum expected payoff of making a terminal claim or abstaining. V(s,b) = max(T(s), max_a[-0.06*c(a) + E[V(s', b-c(a))]]). Because all costs are positive and integer, recursion terminates. Exact labels are Q(s,a)-T(s). For each visited state, all affordable informative candidate actions are labeled. For realized-return labels, draw one common hidden state from the current posterior for all candidates, execute each candidate followed by the same belief-optimal continuation, and subtract T(s) from its realized payoff including costs. Outcome labels use the same sampled terminal payoff without acquisition charges. Thus realized labels are unbiased but noisy under this model; outcome labels intentionally change the objective. All three share the same training states, 17 public features and ridge penalty. Two-step lookahead features are explicitly provided; this is a learned value estimator, not an end-to-end language model or a demonstration of cheaper inference than depth-two search.

The certified guard for candidate a uses U(s,a) = -0.06*c(a) + E[F(s')], where F(s') is the expected terminal value after revealing all remaining currently affordable tests for free. For any feasible continuation, its observation partition is coarser than the complete-test partition. Given the same terminal utility and posterior, additional free information cannot reduce optimal expected terminal payoff, while all omitted future costs are nonnegative. Therefore Q(s,a) <= U(s,a). If U(s,a) <= T(s), pruning a cannot eliminate a strictly better-than-stop action under the specified model. The proof relies on static deterministic tests, correctly specified priors and costs, and no acquisition-induced change in the world. The code uses a floating-point tolerance, not a formal Lean proof.

## Reproduce

    python papers/mining/rta01.py --self-test --records --export /tmp/rta01-data > /tmp/rta01-pilot.json
    python papers/mining/rta01_confirm.py > /tmp/rta01-confirm.json

Local exit 0 for both commands. Python 3.13.5, standard library only, Linux CPU. Pilot including self-tests and data export: 2.26 seconds wall, 102440 KiB peak RSS. Fresh confirmation: 6.17 seconds wall, 102152 KiB peak RSS. Timing is for the complete runs, not policy-specific search cost. The self-test compares integrated sampled continuation returns against exact Q and checks the optimistic bound on root fixtures across seven families. Export verification also checked matching state/label hashes, absence of family and expected-gain fields from the state objects, and terminal events in every transcript. This is a cooperative policy API; it is not an adversarial sandbox or a comprehensive leakage audit.

## Exploratory pilot (guard devised after examining unguarded null behavior)

Three training seeds, 48 roots per seed, 1,383 / 1,529 / 1,374 candidate examples. Evaluation: 84 distinct roots, 36 from unseen structural families, shared across three training seeds. Metric: exact expected decision regret, lower is better. Root repetition across seeds does not increase the count of independent roots.

| Arm | All roots mean regret | Structural transfer regret |
|---|---:|---:|
| Greedy | .083517 | .121553 |
| Information gain | .071849 | .093586 |
| Outcome supervision | .063026 | .049162 |
| Realized-return supervision | .036787 | .028628 |
| Expected-value supervision | .019553 | .012760 |
| Guarded expected-value | .010939 | .010994 |
| Depth 2 | .006455 | .012567 |

The unguarded expected-value head stopped on 16/36 null root-seed evaluations; the guard stopped on 36/36. The guard was constructed in response to those results, so do not treat this first comparison as independent confirmation.

## Fresh confirmation

Freeze all policies above, with the same three training seeds. New root namespace offset 20,000,000; 32 fresh roots per family = 224 distinct roots, 96 distinct structural-transfer roots. Six arms, three training seeds, 4,032 root-policy-seed evaluations. Each reported regret and utility integrates over hidden state. The fresh run was performed after freezing guard and features; the confirmation harness reproduces it.

| Arm | All mean net utility | All mean regret | Transfer mean regret |
|---|---:|---:|---:|
| Greedy | .595806 | .125472 | .157859 |
| Outcome supervision | .659171 | .062107 | .049252 |
| Realized-return supervision | .685005 | .036273 | .029005 |
| Expected-value supervision | .698771 | .022507 | .018060 |
| Guarded expected-value | .709610 | .011668 | .014595 |
| Depth 2 | .716414 | .004864 | .007344 |

On transfer roots, expected-value supervision reduces regret by about 63.3% relative to outcome-only and 37.7% relative to realized-return supervision. Guarded expected-value reduces overall regret by about 48.2% relative to the unguarded head. Null stops: guarded 96/96, unguarded expected-value 32/96, realized-return 17/96, outcome 1/96; depth-two and greedy also 96/96. These are root-seed evaluations on 32 distinct null roots, not independent trials of size 96.

Paired bootstrap on per-root differences averaged across training seeds (5,000 resamples, seed 12345, percentile indices 125 and 4874). Net utility of arm A minus B; higher is better.

| A - B | All roots mean [interval] | Transfer mean [interval] |
|---|---|---|
| Expected - realized | +.013766 [.011073, .016614] | +.010945 [.007149, .014476] |
| Expected - outcome | +.039600 [.034575, .044820] | +.031192 [.024715, .037550] |
| Guarded - expected | +.010840 [.007617, .014340] | +.003465 [.001679, .005559] |
| Guarded - greedy | +.113804 [.089524, .139734] | +.143264 [.111533, .175956] |
| Guarded - depth2 | -.006803 [-.010262, -.003078] | -.007250 [-.014297, .000791] |

These intervals are descriptive, unadjusted for multiple comparisons and conditional on the three trained heads and synthetic family mixture. The guard helps the learned head, but depth-two remains better overall. The transfer comparison with depth-two is unresolved. A compute-matched comparison is required because the learned features include exact depth-two quantities and the guard adds computations. The confirmation strengthens the narrow label-quality result; it does not establish broader model research taste.

## Data export and training contract

The default pilot export (training seed 17, training roots only) produced 377 hashed visible states, 377 matching oracle sidecar records, 1,383 scored acquisition candidates, 2,954 ordered action preference pairs with expected-gain margin > .03 including STOP=-1, and 96 chronological episodes (one oracle and one exploratory transcript per root). Raw JSONL total 2,008,861 bytes. Generated data is reproducible and is not committed as a binary corpus. Exact label and state joins use SHA-256 of sorted canonical JSON. The exported labels include repeated features/state masks for audit; they must not be concatenated into policy prompts.

- states.jsonl: posterior over explicit hypotheses, conditional test predictions, costs, budget, shallow public features and STOP claim/value.
- labels.jsonl: state ID, source family/seed/root, exact prospective gains, sampled returns, ordered preferences. Keep this sidecar separate from model inputs.
- episodes.jsonl: policy provenance and ordered decision/observation events. An observed bit follows the action; include only earlier events and current state when making an action prediction. Random exploration transcripts are research-context data, not expert demonstrations. Source metadata belongs in audit records, not policy prompts.

For pretraining, serialize the episodes in natural research language only after verifying each stated prediction, action cost and updated belief against the simulator. Use compact evidence tables as well as prose. Preserve a mix of negative outcomes, irrelevant experiments and efficient decisions; mask action-prediction targets on exploratory trajectories or use them for observation/prediction modeling only. A pure world-model objective can predict the outcome distribution and posterior update given a candidate experiment.

For post-training, use the same decision-time state with multiple candidate actions and STOP. Teach expected-gain regression or pairwise preferences with identical state and budget; preserve uncertain/tied comparisons. An SFT target may state the selected action and the verified reason (e.g. a valid upper bound). Do not generate rationales claiming unknown future outcomes. Compare oracle labels to single-outcome and sampled-net targets at equal candidate counts and token budgets. This test supplies synthetic labels, not audited human research judgment.

## RTA-02: next preregistered experiment

Move beyond public exact hypothesis tables. Use a generator of compositional research programs with unknown parameters, noisy test outcomes, competing reward models and a budget to acquire information about which hypotheses/tests are even relevant. Add candidate-generation and stopping tasks in which primitive test descriptions can be combined into diagnostic bundles. Freeze the finite simulator's task semantics and evaluator before generating natural-language renderings.

A. World-model pretraining: generate paired chronological transcripts with oracle and exploratory policies, match length and source structures, and train prediction of observation distributions and belief changes. Compare chronological versus shuffled event bundles with matched tokens. Ensure future observations cannot appear in the prefix used to predict an action.

B. Post-training: distill exact expected value on tiny worlds, calibrated Monte Carlo on larger worlds; compare sampled-outcome, sampled-net and expected labels. Include STOP and abstention. Evaluate policy transfer on latent structure and language-rendering holdouts, not random paraphrases.

C. Joint data mining: represent each research episode as a typed graph (hypothesis, observation, experiment, resource cost, update, decision, provenance). Mine pairs of episodes that share transferable operators yet differ in domain. Compare corpus bundles chosen by predicted downstream learning interaction against single-document quality, diversity and random paired baselines. Fixed-token proxy updates must establish that bundle complementarity predicts transfer. Treat mining cost as part of the acquisition budget.

D. Compute allocation: teach a lightweight controller to request a deeper loop only when its public certificate cannot resolve action ordering. Measure policy-specific inference cost, regret, calibration, false claims, and when certificates fail under misspecification. For real research logs, the true posterior and test model are unknown; the certificate is then an assumption-dependent bound, not a general guarantee. Use forward-dated, rights-cleared data and keep human experimental rationale distinct from synthetic labels.

Suggested starting run: 100k synthetic decisions with several rendering styles and a 1M–5M-token proxy pretrain ablation; then a compact LLM adapter with held-out structural families and a matched SFT/preference ablation. These are proposed budgets, not completed experiments. No model checkpoint, pretraining or LLM post-training has been run in RTA-01. Only the small ridge value heads were fitted. No research logs have been imported or licensed here.
