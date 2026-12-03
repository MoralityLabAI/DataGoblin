# GDM-TASTE-01: Learning the value of a research direction

Research proposal, 2026-12-03. Companion to GDM-01 and GDM-02. No training or performance result is asserted.

## Problem

Distinguish four tasks: choosing what to read, choosing what to investigate, choosing a training-data mixture, and choosing when to stop. A successful investigation is an outcome; taste is the expected decision value of an action given the information available when it was selected. Good experimental choices can have negative outcomes. Avoid rewarding confident prose, retrospective rationalizations, novelty alone, eventual popularity, or an agent's own self-rated success.

Related work:
- [rTaste](https://arxiv.org/abs/2610.40488), [repository](https://github.com/ArtKanke/rTaste): preregisters and ranks minimum viable experiments, then attempts all proposals; 415 proposals, limited evidence for ranking advantage over first-proposal baseline. Audits are model judgments. Check licenses before intake.
- [IdeaTaste](https://cxcscmu.github.io/IdeaTaste/): frozen literature snapshot and future community proposal/citation agreement. Useful external transfer probe; popularity or anticipated publications are imperfect proxies for epistemic utility.
- [Knowledge-gradient policy](https://doi.org/10.1137/070693424): expected improvement in terminal decision value.
- [DoReMi](https://arxiv.org/abs/2305.10429), [RegMix](https://arxiv.org/abs/2407.01492), [RegMix-D](https://arxiv.org/abs/2606.18663): proxy training and mixture optimization.
- [LESS](https://arxiv.org/abs/2402.04333): gradient-based instruction data selection.
- GDM-02 provides an exact-population evaluation of heuristic adaptive search; it is not evidence that a learned language model has research taste.

## A decision-theoretic target

Let s be the information state, B the remaining budget, a an experiment or information acquisition, and y its observed result. Let V(s,B) denote maximal expected future verified utility net of costs, including stopping with the best current validated decision. The value of taking a is E[V(update(s,a,y), B-c(a)) | s,a] - V_stop(s) (additional direct costs should be subtracted only if not already included in V). Costs, risk bounds and objectives must be specified before outcomes; enforce hard resource constraints separately. Entropy reduction is an auxiliary diagnostic, since many uncertainties have little bearing on terminal value. In the exact synthetic gym compute a belief-state dynamic-programming oracle with only the policy's information. A world-omniscient oracle may be reported as an upper bound but cannot supply policy targets.

Define interaction for a pair of candidate acquisitions under a fixed terminal policy and budget convention:
J_s(A,B) = U_s(A union B)-U_s(A)-U_s(B)+U_s(empty).
Here U_s is prospective expected utility, estimated from repeated branches or computed exactly in finite worlds. This generalizes to candidate documents and to fixed-token training mixtures via factorial experiments; the latter have a separate utility definition. Positive interaction is evidence for joint acquisition under that specific objective, not automatically proof of scientific novelty.

## Pretraining lane: learn research grammar

Mine temporal motifs from authorized research logs, issues, PRs, lab notebooks, experiment registries and dated literature. Preserve decision-time source boundaries. A useful unit is a coherent episode: prior state and budget, competing hypotheses, proposed diagnostic experiment, measured outcome, revised belief, next decision, and provenance. Include well-designed negative experiments, corrections, null findings, reused methods across domains, counterexamples, and honest unresolved threads. Distinguish observed author rationale from inferred or synthetic annotation. Separate rights-cleared verbatim material from original derived summaries and synthetic traces; do not ingest unlicensed text.

Construct contrastive *corpus bundles* using the GDM pattern miner. For example, a failed proof and a structurally related proof repair; an empirical anomaly and an independent theoretical tool; a benchmark failure and its controlled ablation. Rank bundles by estimated transfer and complementarity, not merely average document score. Hold duplicate, topical similarity, citation popularity and length as baselines. Never use future outcome text in a pre-decision prompt.

Proposed first pilot: 1–5M tokens of cleared research episodes, with matched-token arms:
A ordinary research prose, B chronological decision/outcome episodes, C mined complementary bundles, D matched randomly paired bundles. Keep source/topic/length distributions and number of optimizer steps comparable; use several paired seeds and the same frozen proxy base. Control for concatenation and document-boundary effects; shuffle within identical token inventories as a separate ablation. Evaluate a locked decision benchmark, cross-domain transfer, general language loss, and knowledge retention; choose the next corpus allocation on development only. Do not divert a large pretraining run until the pilot gives replicated benefit. Token numbers are proposed starting budgets.

## Post-training lane: learn the policy

Use independently verified counterfactual action branches from a finite gym. At each information state expose the same affordable actions and public costs; sample outcome branches from the belief distribution or enumerate exactly. Pair actions by expected net return, require a preregistered margin and uncertainty criterion, and retain ties. Include stop, request a missing control, replicate, deepen, read a distant source, combine two partial ideas, pursue a risky high-value experiment, and defer. Separate forecasts (probability of each outcome) from action utility. An outcome-conditioned success label alone is biased for decision quality.

SFT: learn concise actions, evidence prerequisites and calibrated forecasts from valid trajectories. Preference training: choose between actions at identical visible states using verified expected return or suitably bounded estimates. Offline value fitting: train a scalar/action-distribution head on exact belief-state Q or repeated outcome estimates. Online RL: optimize externally checked terminal utility minus realized costs with constrained budget and no judge-generated bonus for eloquence. For compact/looped models, evaluate a controller with an early-stop decision and an optional deeper inference pass; charge inference compute. Train policy-only inputs and keep oracle labels/outcomes in a separate sidecar.

Historical episodes with only one observed action are observational data. Use them for language/SFT or forecast calibration when appropriate, and label unexecuted actions as censored. They do not supply verified counterfactual preferences without further evidence. Do not run counterfactual branches against external systems; use safe local simulators and authorized compute.

## Benchmark: RTA-01 (research taste acquisition)

Build finite environments: hypothesis discrimination, complementary evidence bundles, competing proof approaches, proxy-model learning curves, confounded benchmarks, cross-domain reusable lemma discovery, and matched nulls. Some pairs or sequences have positive value only jointly. Include cases where a cheap decisive negative result saves a costly downstream attempt, and where deep search is unjustified. Distinguish candidate generation from action selection (give all policies the same candidate pool in the selection comparison); later add open-ended generation with independently verified candidate semantics. Use immutable research states and separate deterministic evaluator. For null and parity worlds with indistinguishable observations, benchmark regret against the belief oracle rather than demanding hidden-state clairvoyance.

Primary metrics: verified terminal value per equal budget; regret to belief-state oracle; calibration (Brier/log loss); valid stop/continue decisions; false discovery and invalid-claim rates; transfer to held-out hypothesis graph structures and domains; compute/tokens per decision. Report value/cost curves and paired uncertainty intervals. Compare random, first-generated, shortest/cheapest, greedy immediate gain, expected information gain, knowledge-gradient, fixed lookahead, GDM adaptive, and exact dynamic programming. Separate policy evaluation from data mixture evaluation. Train/dev/confirm disjoint by source, latent rule structure, project lineage and time; test for accidental future leakage and dedup. Use held-out policy ranking, not training objective alone.

## Second-order research taste: choose training data

Let U(M) be score on a fixed development suite after a controlled, fixed-token update using mixture M. Estimate pair interactions by a factorial design with a common background distribution: baseline, replace tranche with A, replace equal tranche with B, replace two tranches with A+B, with equal token budgets and controlled seeds. Avoid interpreting a raw union with twice as many tokens as synergy. Use repeated seeds, transfer suite and held-out confirmation; pay the cost of proxy updates. Fit a small acquisition predictor to forecast which corpus candidate or bundle warrants a proxy run. Compare uniform, document-level quality, diversity/coverage, RegMix-like additive or nonlinear mixture regression, and a joint-bundle-aware policy. If utility varies with training stage, use observed learning curves rather than only endpoints (cf. RegMix-D).

## Deliverables and kill criteria

1. Local standard-library RTA-01 finite generator, exact partial-information oracle and tests, machine-readable traces with label sidecar.
2. Corpus episode schema and source/rights/temporal audit, with an initial reviewed sample from existing research-log mining. No unreviewed raw intake.
3. Proxy pretrain and posttrain manifests, matched budgets, model checkpoints, fixed eval seeds and independent confirmation report.
4. Ablations: outcome-only vs expected-decision training, greedy vs joint-mined corpus, pretrain only vs posttrain only vs both, fixed depth vs learned escalation.

Kill or revise a candidate approach if it fails to beat cheapest/first-proposal baselines on fresh structures under matched budgets, gains disappear when outcome leakage is removed, or it degrades calibration or verified claim rates. No claim of novelty relative to all prior work; the proposed integration of complementary bundle mining, belief-state labels and closed-loop corpus utility requires empirical comparison.
