# FILT-LDT-01: adaptive filtration qualification

This is a small offline synthetic benchmark for allocating verification, repair, and acquisition work across research candidates. It is a diagnostic experiment, not a trained LDT or a claim of physical equivalence.

## Reproduction

```sh
python -m datagoblin.hillclimb.filtration --split train --roots 8 --out /tmp/filt-train
python -m datagoblin.hillclimb.filtration --split test --roots 8 --out /tmp/filt-test
python -m pytest tests/test_filtration.py
```

The GDK research_loop recipe is filtration_bench. It produces no promotion metric. Do not commit generated runs. Only train-split counterfactuals may be used for fitting. Public deterministic test roots are qualification fixtures; prospective confirmation requires independent sealed root custody.

Each of the ten synthetic families has 48 candidates per root. Eleven policies receive 64 work credits: certification costs 3, a probe costs 1, repair costs 2. Admission is possible only through an environment-owned certificate that checks validity and safety. Public scores are noisy. Probes can be correlated. Rejected cases may be repaired and re-certified. Utility is verified admissions plus 0.5 times the number of covered groups, divided by allocated budget. The uniform and greedy arms are essential controls. The FK and diversity arms are lightweight proxies, not full particle or determinantal algorithms. Some named families share a generator; this fixture does not instantiate every physical mechanism in full.

The initial v1 design saturated the candidate pool for several selectors. v2 uses the scarce-budget model above. Local v2 qualification (880 test trials): greedy 0.26796875, osmotic 0.26767578125, salvage 0.2650390625, combined 0.244921875 utility per credit. No hand-designed membrane beat greedy on the primary point estimate. Osmotic group coverage was 317/320 vs greedy 306/320. Salvage recovered 67 certified cases. Zero unsafe admissions follows from the exact simulated gate, not measured real-world safety. Three dedicated tests passed locally. Full repository CI and Ruff are outstanding. Counterfactual export contains 3,840 train cases with realized returns for four fixed intervention policies, not Bayes-optimal labels.

## Mathematical contract

Let Q(x,dy)=G(x)K(x,dy), with G in [0,1], and F(mu)=mu Q/(mu Q 1). If the potential is constant on quotient blocks and K is strongly lumpable, filtering commutes with the quotient pushforward whenever surviving mass is positive. The code checks one exact rational instance, not a Lean theorem.

For approximate aggregation let the potential error be at most epsilon and the pushed-forward kernel L1 error be at most delta. The unnormalized L1 error is at most epsilon+delta (assuming bounded potentials); normalization amplifies it by at most 2/m when both masses are at least m>0. This follows by splitting the potential and kernel errors, then applying the triangle inequality to normalized finite measures.

## Next experiment: FILT-LDT-02

Fit calibrated action-value heads using train-only state/return pairs and generate additional matched counterfactuals at reachable post-probe and post-rejection states. Use a common continuation policy or multi-step replay with common random numbers. Compare greedy, calibrated greedy, learned repair, learned probe/abstain, explicit SMC, and learned composite policies at matched work budgets. Freeze on dev and use unseen sealed roots for confirmation. Include verifier correlation, asynchronous queue state, recurrent depth, cost sensitivity, group coverage and marginal downstream student uplift. Test the exact and approximate quotient results separately. Route any later LLM rollouts to the operator-provided local Inkling-2-Mini endpoint; keep this fixture CPU-only. Do not promote on a synthetic proxy alone.
