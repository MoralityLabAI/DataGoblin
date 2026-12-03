# RTA-02: Auxiliary research-data complementarity and compressed decision kernels

2026-12-03. Continuation of RTA-01 and GDM-TASTE-01. Two completed CPU experiments. Both programs are standalone JavaScript; all training and evaluation were executed in the JS runtime before committing. The pair kernel was rerun from its committed blob to verify the results.

## Reproduction

From repository root (Node.js 18+; no external packages):

    node papers/mining/rta02.js > /tmp/rta02.json
    node papers/mining/rta02_pair.js > /tmp/rta02-pair.json

Optional numeric arguments use --roots=24 --seeds=3 --steps=480 --offset=31000000. Default self-tests run before training. These scripts emit per-root records; the checked-in JSON files contain the compact reports and training metadata. The experiment was executed using a JS runtime, not Node or repository CI specifically. No language-model checkpoint was trained.

## World and evaluation

Four latent binary variables, 16 hypotheses, conditionally independent binary measurements with error rates .03–.24, seven candidate tests, costs 1–4 (special null tests cost 5), budget 3–5, incorrect claim penalty 1.2–2.4, correct claim payoff 1, abstention payoff 0. Each acquisition unit also incurs .055 payoff cost. The policy has the public prior, conditional likelihoods, claim table, costs and observed history. No sampled latent state or future observation is supplied. A test can be purchased once. Bayesian posterior and exact expected terminal payoff are computed by finite summation. Full dynamic programming gives the exact prospective oracle under this model, not a world-omniscient comparator. Transfer families (parity4, and3, mux) were excluded from training (parity2, parity3, majority, null). Root seeds and templates are synthetic; real-world priors/test models may be misspecified. The null family is high-prior-confidence, not a strict no-action theorem.

## Experiment 1: Fixed-size auxiliary pretraining factorial

A = primitive measurements and repetitions; B = higher-order Boolean measurements; C = random Boolean measurement functions. All sources use the same training claim families. Construct two reference tranches C1/C2, and compare CC, AC, CB, AB by replacing exactly one equal-sized tranche at a time. Rows are shuffled before truncation. This matches row counts and steps across the four mixture arms; it does not match every statistical distribution (e.g. test correlations) or identical latent root counts after truncation.

A shared 24-unit tanh encoder with 18 engineered public features has a three-output auxiliary head predicting test outcome probability and posterior claim probabilities conditional on both outcomes. Post-training uses a separate scalar head predicting exact prospective gain relative to stopping. All mixture arms have 240 auxiliary SGD steps and 240 value steps, batch size 16, identical post-training rows within seed. The scratch control uses 240 value steps; scratch2x uses 480 value steps, matching the number of updates (not exact FLOPs, since auxiliary head has three outputs). The auxiliary labels are conditional expectations computed from the simulator rather than observed text or next-token targets. The input moments already contain enough information to derive these auxiliary targets algebraically, which limits the proxy's relevance to representation learning from raw research text.

Three train seeds, 24 post-training roots per seed, 40 auxiliary roots per source tranche, 84 distinct evaluation roots (36 transfer), 2,016 policy-root-seed evaluations. Pretraining examples per mixture arm/seed: 1320/1356/1352; post-training rows: 352/373/378. Results (mean regret, lower better):

| Arm | All roots | Transfer |
|---|---:|---:|
| greedy | .013684 | .020895 |
| depth2 | .000198 | .000462 |
| scratch | .291567 | .308215 |
| scratch2x | .268899 | .287852 |
| CC | .285807 | .303689 |
| AC | .285149 | .303736 |
| CB | .281215 | .303317 |
| AB | .281215 | .303317 |

Transfer interaction J = U(AB)-U(AC)-U(CB)+U(CC): +.0000471, root-cluster bootstrap percentile interval [0,.0001412]. AB - scratch2x: -.015465 [-.038304,.010279]. AB - depth2: -.302855 [-.371073,-.240686]. Intervals are descriptive and conditional on the small set of trained models, unadjusted for multiplicity. AB and CB had identical decision utilities. The mixture effect is negligible, and learned heads generally overinvestigate. No evidence of practically useful complementary pretraining or superiority to greedy. Do not spend substantial pretraining compute on this proxy design. The sampled training states and small model/SGD schedule could also explain failure; no optimizer sweep was attempted.

## Experiment 2: Compile the depth-two computation

The observation model admits an exact pair-moment kernel. Let posterior weights p(h) sum to one, Y(h) be the binary terminal claim, and L_i(h)=P(test i returns 1|h). Compute:

- z=E[Y], u_i=E[L_i], a_i=E[Y L_i].
- v_ij=E[L_i L_j], b_ij=E[Y L_i L_j].

Conditional independence makes the joint outcome (1,1) mass v_ij and claim-positive mass b_ij. The other three cells follow by subtraction. For an unnormalized event with mass p and positive claim mass m, terminal payoff contribution is T(m,p)=max(0,m-lambda*(p-m),p-m-lambda*m). This avoids constructing hypothetical posterior vectors. A first test i has two possible branches. In each branch e, choose the maximum of stopping and every affordable second test j, evaluating T over its two outcome cells and subtracting p_e * .055 * cost(j). Sum the independently maximized branch contributions and subtract .055*cost(i). Maximizing over first tests and STOP gives exactly the receding depth-two Bellman value, because the second test may depend on the first outcome. Cache each unordered pair once. The derivation assumes distinct tests, conditional independence given h, known likelihoods, a fixed terminal utility and additive nonnegative acquisition costs. Correlated measurement noise requires joint likelihoods or an augmented latent state.

The kernel is a sufficient-statistic representation of shallow research search. The two-step oracle is still used to produce a residual label Q2-Q1 for training the neural shortlist. The shortlist retains the best immediate candidate and one or two neural-ranked candidates, then evaluates exact pair values for those first tests; all affordable second tests remain available. The heuristic comparison uses top-two by exact one-step value. Residual-only estimates use the analytic one-step value plus the nonnegative predicted residual. No recursive hypothetical calls are used by these inference arms.

Fresh evaluation uses offset 31,000,000, 24 roots per family (168 roots, 72 transfer), three training seeds, 48 training worlds per seed and 480 residual training steps, 3,528 root-policy-seed records. Training rows: 795/800/812.

| Arm | All regret | Transfer regret | Mean recursive Q calls (all) | Mean distinct pair tables (all) |
|---|---:|---:|---:|---:|
| greedy | .016900 | .019253 | 9.46 | 0 |
| depth2 | .000536 | .001101 | 59.51 | 0 |
| pair | .000536 | .001101 | 0 | 12.11 |
| residual | .032707 | .031135 | 0 | 0 |
| greedy_top2 | .007338 | .006694 | 0 | 6.65 |
| learned_top2 | .006533 | .006642 | 0 | 6.80 |
| learned_top3 | .005167 | .006070 | 0 | 9.52 |

The full pair kernel additionally computes 11.06 distinct single-test tables on average. Learned top-two computes 10.59 public feature vectors on average, including other pairwise moments, so the pair-count reduction alone does not imply lower total cost. All counts refer to the full evaluation tree traversed by the selected policy across possible observed outcomes, not a single sampled episode. Recursive Q calls and moment tables are different operations; no wall-time or FLOP speedup is claimed. Root fixtures check exact one-step and pair-Q equality with recursive search, posterior normalization and the posterior martingale, absence of recursive Q calls in the features, and exact oracle policy value. Rerun of committed pair blob 99f34675b226133f1d74c5ceb13a0d065bbf7956: 504 matched root-seed comparisons, maximum absolute difference 0, 3528 records. The learned top-two vs heuristic top-two transfer improvement is .0000523, interval [0,.0001568]; too small to justify model compute. Pair - depth2 is exactly zero on the sampled roots.

## Research-taste implications

1. Mine transferable *operators* as well as document content: here sufficient statistics, conditional independence, Bellman factorization and stopping. A pretraining episode should include the conditions that justify a reduction, a counterexample when they fail, the derivation, a verification fixture, and an independently measured compute comparison.
2. Post-train a compact controller to propose an operator or to ask for deeper inference when a certificate cannot settle action ordering. Retain exact cheap computations instead of asking a network to rediscover them. Labels should measure residual value of costly reasoning and policy regret under a resource constraint.
3. Keep the corpus selection claim falsifiable. The first auxiliary factorial did not show useful complementarity; future text-corpus bundles need same-token controls, several seeds and independent transfer. Use the exact kernel as a baseline; require a trained operator selector to beat a cost-matched heuristic before scaling.

### RTA-03 preregistration

Generate a mixture of research decision problems with hidden **model adequacy**: independent noise, shared latent nuisance, correlated measurements, wrong priors, and expensive tests that diagnose misspecification. Public marginal tables alone can then be insufficient. Teach a controller to choose among one-step, pair-moment, augmented-latent inference, full search and abstention. Separate validity conditions from empirical confidence. Measure invalid-certificate rate, false claim rate, utility, cost, measured CPU, and regret to a belief-state oracle with access to the same model uncertainty. Include false or inapplicable reductions as hard negatives, with independently verified counterexamples. Test operator selection on unseen structural families and leave the evaluation namespace untouched. A matched-token pretraining trial should contrast raw trajectories, derivation/counterexample bundles and randomized pairings. Post-training targets should use prospective value and explicit certificate checks. This is a plan, not a completed run.

## Files

- rta02.js and rta02-pilot.json: auxiliary mixture pilot.
- rta02_pair.js and rta02-pair-pilot.json: pair kernel, residual training and second pilot.
- No external source or real research log was imported. No model weight artifact, text corpus, neural language-model training or CI success is claimed.
