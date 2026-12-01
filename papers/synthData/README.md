# Synthetic data and marginal training-token value

29 November 2026 · DataGoblin / Aleph research library.

Question: how much transferable research competence does a token purchase at a fixed student checkpoint, architecture, optimizer and training budget? Measure marginal improvement per processed token, per supervised target and per total resource cost. Distinguish continual pretraining, from-scratch pretraining, SFT, reward-model training and RL: evidence does not automatically transfer among them.

- [Bibliography and evidence ledger](BIBLIOGRAPHY.md): reading list from the synthetic-token research review, including negative findings and evaluation design.
- [Rankings and 20M-token recipe](RANKINGS.md): explicit experimental priors; the numbers are not measured effect sizes.
- [SYNVAL preregistration](SYNVAL.md): staged comparisons, matched budgets, root custody, learning curves, loop-depth effects and decision criteria.
- [SYNVAL-00 public CPU proxy](../../training/synval/README.md): first experiment on state supervision, with aggregate results and reproducible code.

## Working conclusions

1. Preserve original sources and diverse tails. Synthetic rewrites can make a good source more teachable; recursive replacement can erase information. For web rewriting, the generator size alone is an unreliable measure of utility.
2. A correct answer, a valid derivation, a useful explanation and a learned policy are different training targets. Record verifier provenance and use correct intermediate states only when the independent oracle can validate them.
3. Gameplay can teach state estimation and planning. Transfer to mathematics or research must be measured with held-out cross-domain tasks and matched controls.
4. Procedural warm-up and selective token loss have evidence at scales near 1B. The warm-up effect at initialization may differ from injecting procedural data into an existing checkpoint.
5. A useful research trace captures information acquisition, decisions, evidence, costs, and consequences. Test its compressed forms against complete traces before paying to distill at scale.

This collection contains original reading notes and source links, not copies of third-party papers or admission receipts. Check licenses, source versions, source rights and model-output terms before any corpus release. No private user chats or proprietary teacher transcripts belong in this public index. A reading priority is not a training-data value estimate.

[Library](../README.md)
