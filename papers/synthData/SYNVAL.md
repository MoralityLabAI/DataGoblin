# SYNVAL: Synthetic Token Valuation

Protocol draft 2026-11-29. Status: public CPU proxy executed; Baby Goblin training, formal held-out evaluation and mixture optimization pending. No paid compute, private roots or active checkpoint changes.

## Estimands

For student parameters θ, training corpus D, evaluator J on an independently held-out distribution, Vθ(D) = E[J(Train(θ,D)) - J(θ)] / processed_tokens(D). Also measure per supervised label, unique root, recurrent visit, elapsed training time and total cost (generation + verification + training, in common units). A fixed processed-token budget and fixed target-label budget answer different questions. Never compare ratios without reporting denominators, baseline, uncertainty and root coverage.

Local gradient alignment: ΔL_eval ≈ -η ⟨∇L_eval, ∇L_example⟩ for a small SGD step; the proxy is optimizer- and checkpoint-dependent. Fit learning curves only after collecting pilot observations. Candidate saturation G_i(n)=a_i log(1+n/b_i), a_i,b_i>0, interaction γ_ij G_i G_j. Compare against a power-law alternative and reserve mixture cells for validation. No monotonicity or universal ranking assumed.

For depth r, measure R_D(r)=A_D(r)-A_D(1) and the difference relative to the baseline, paired by root; report visits and FLOPs. Longer generated traces and latent recurrence are distinct axes.

Compactification: minimize size of a compression K subject to downstream J(Train(θ,K(D))) ≥ J(Train(θ,D)) - ε. Specify the tested student, distribution and tolerance; replay equivalence of a trace is insufficient to prove learning equivalence. Preserve decisions, evidence, available actions, constraints, belief changes, costs, checked consequences.

## Campaign arms

| ID | Treatment |
| --- | --- |
| SYNVAL-00 | high-quality ordinary text baseline; public state-supervision proxy is a preliminary subexperiment only |
| SYNVAL-01 | context and checked endpoint |
| SYNVAL-02 | concise verified derivation |
| SYNVAL-03 | full teacher trace with outcome |
| SYNVAL-04 | compact decision-bearing trace |
| SYNVAL-05 | failed attempt, diagnosis, verified repair |
| SYNVAL-06 | raw game trajectory |
| SYNVAL-07 | game state/action/grounded counterfactual labels |
| SYNVAL-08 | procedural math and logic |
| SYNVAL-09 | formal proof and tactic states |
| SYNVAL-10 | research budget, planning and experiment decisions |
| SYNVAL-11 | mixture fit on development results, then frozen |

### Stage 0: offline fixture and CPU proxy
Use public synthetic development roots only. Independently check every claimed transition, prevent skeleton overlap, and include shuffled intermediate labels as a negative control. See [proxy](../../training/synval/README.md). This is temporal recurrent state supervision rather than latent-depth LM training.

### Stage 1: representation ablation
Use identical source root pools for arms 01–05. Each has a common prompt and canonical target; only the designated training representation differs. Preserve teacher raw trace and evidence separately when licensed. Compare fixed root exposure (same roots and repeat counts), fixed processed-token budget (longer arms see fewer roots) and fixed supervised-label budget (context cost can differ). Count root repeats, effective tokens, masks, padding, FLOPs and recurrent visits. Add a length-matched sham with irrelevant/reordered intermediate text and unchanged final answer. Keep incorrect attempts tagged and verify repaired outputs.

### Stage 2: domain transfer
At equal compute and tokenizer, compare raw/annotated gameplay, procedural logic, Lean, research decisions, natural language. Include game-rule and mathematical-generator holdouts, not just novel seeds. Report an entire transfer matrix and repeated-seed uncertainty. Development proxies first; small Aleph branches from one frozen checkpoint after operator approval and resource preflight. Use held-out evaluation only once after hyperparameter selection.

### Stage 3: scaling and mixtures
Suggested development budgets: 50k, 200k, 1M processed tokens per arm; three paired model/training seeds. Treat these as proposed caps, not reservations. Fit diminishing returns and pairwise interaction priors to development data; use held-out mixtures before proposing larger custom allocation. Keep a general-language loss guard and compare against ordinary-text continuation.

### Stage 4: recurrent-depth diagnostics
Compare 1, 2, 4, 8 and architecture-supported native depths, holding prompt and decoding settings fixed; record actual recurrent visits. Test change in depth-accuracy curve, stopping calibration, state tracking, matched causal ablations and shuffled controls. No implication that recurrent visits equal generated reasoning tokens.

## Root custody, records, and admission

Record source ID/version/license, underlying problem family, parent episode, split, representation ID, source/teacher/checkpoint, prompt, completion, independently produced verifier result, optional evidence/counterfactual/repair, processed/label/padding counts and generation/verification/training costs. A public fixture is development only. Real test roots and seeds live with a separate evaluator; reserve entire rule families, dependency groups, and generator versions. Canonical fingerprints, near-duplicate scans and semantic overlap audits precede split freeze. Never train on benchmark solutions or privileged state unavailable at inference.

Independent checks: Lean kernel and assumption audit; executable tests with adversarial inputs; environment-owned state transition and replay; claim-specific research evidence. Teacher confidence or judge agreement alone cannot hard-promote a claim. Keep failed traces explicitly labeled; never conflate a correct endpoint with proof of all intermediate claims.

## Outcomes and decision rules

Primary: held-out task correctness and improvement per processed token at fixed compute, by family. Secondary: accuracy at recurrent depth, general-language NLL on clean source holdout, calibration, repair success, counterfactual action quality, cost, verifier calls, root diversity and latency. Use paired root bootstrap clustered by family, and report between-seed dispersion; do not treat steps from the same trace as independent samples. Freeze primary metrics and acceptable general-language regression before model training; adjust for multiple planned comparisons, report null results.

Promote a lane only after it clears correctness, contamination and rights gates and improves the relevant held-out target at comparable cost without unacceptable general-language degradation. Rank by uncertainty-aware marginal gains; if confidence intervals span zero or results reverse under matched labels/context, keep the ranking provisional. Proxy results guide experiments, not pretrain admission.

Existing integrations to inspect before live use: training/data catalogs, Agonist/SKILL.md and Agonist/gym.py, gdk/skills/datagoblin-hillclimb/SKILL.md and configs/hillclimb/lanes.json, RLT and Research Verifiers. Use the existing hillclimb recipe path for live student runs; the public proxy does not load or alter any checkpoint.
