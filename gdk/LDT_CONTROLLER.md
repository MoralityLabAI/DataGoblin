# LDT-CONTROL-01: cost-conditioned controller options

Run on CPU, operator-local:

    python -m datagoblin.ldt.controller_bench --count 32 --out /tmp/ldt-controller-dev

CI also runs a bounded 12-root, two-budget, two-price subset.
The panel forks the same empty or one-batch cold prefix by replaying all charged
calls into independent workers. Options: cold, proposal, repair, local edit,
existing adaptive, one novel shortlex acquisition batch followed by adaptive,
and explicit abstention. Each option commits to its continuation until a proof,
stop, or budget limit. This is a fixed-prefix option comparison, not sequential
learned switching, an optimal controller or a causal claim about a native model.

Utility: 1000 for independently verified termination, minus query costs of
1/4/16 units at worker price scenarios 0/100/1000 microseconds, one per queried
symbol and two per charged tool call. Unverified termination receives no reward.
Costs are incremental after the common prefix, including explicit abstention.
Absolute worker costs remain separately counted. The units are illustrative,
not measured wall time; change the utility in a new frozen experiment rather
than tune it on held-out groups.

Generated dev roots use fresh seeds 46001 onward. All budgets, prices and
prefixes of equivalent target behavior are grouped together by canonical
semantic fingerprint. The frozen held-out partition contains every fourth
sorted unique fingerprint; the remainder fits a group-balanced hierarchical
mean utility table. Only public contract and ledger-derived features enter
the table. Family, seed, fingerprint and counterfactual outcomes never enter
policy features. Evaluate on held-out groups with equal semantic-group weights.
Compare every fixed option, the current adaptive heuristic, fitted table
and hindsight oracle. Oracle regret is an upper-bound diagnostic for this
specific set of options, not a deployable labeler. No sealed roots, model calls,
SFT corpus, native mechanism, or promotion. Prefix replays are counted as
additional offline work; snapshot reads use the public status/evidence contract.

Next experiment: acquire one batch and re-enter a learned controller at each
decision; compare against the frozen option-level controller with independently
custodied train/calibration/test groups. Cross-fit continuation values and
evaluate actual closed-loop policies rather than repeatedly selecting hindsight
actions. A native GDK agent remains outside this offline benchmark.
