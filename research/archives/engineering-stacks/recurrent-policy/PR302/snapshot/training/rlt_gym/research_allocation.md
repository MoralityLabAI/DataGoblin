# RDA-01 research allocation gym

Companion to [EvalMath RDA-01 draft PR #133](https://github.com/MoralityLabAI/EvalMath/pull/133). Uses the declared exact public packet contract, with separate terminal-plan enumeration and incremental recursion in DataGoblin. The scorer returns exact first-action opportunity regret, or an illegal-action result if an evidence gate/prerequisite/budget is violated. The finite utility belongs to this synthetic task; it is not a general model reward or evidence that the research is worthwhile in the real world.

Six procedural train families: unlocking a high-value construction, scouting among correlated possible outcomes, duplicate artifact credit, closed confirmation gate, stopping after a null, and producing a reusable counterexample. Artifact IDs are deduplicated; weights/costs and valid gates come from the generated environment. The model observes the public possible-world distribution, not a realized future world. Each candidate contains exact values and the complete set of optimal first actions. The independent reference enumerates full contingent plans rather than maximizing local utility/cost. All ties are accepted.

Generate train-only review candidates offline:

`python -m datagoblin.training_gym.rlt_gym.research_allocation --count 96 --out /tmp/rda01-train`

No generated data or model weights are committed. Exports are candidate records, review required, no automatic promotion or policy reward. The active pretraining and RTA-03 exports remain unchanged. Keep lineage/family groups together when designing future evaluation; distinct parameter packets do not constitute independent structural families. This module intentionally has no dev/confirmation generator and never reads EvalMath's development receipts.

Before using this to train a research planner, establish independent utility calibration, provenance of unique artifacts, a prospective evaluation on distinct structural families, and a strict budget wrapper. A closed external gate is not a tunable preference. Empirical value and actual research productivity are open.

Tests: `python -m pytest tests/unit/test_research_allocation.py`.
