# Research stack archive

This archive preserves 34 draft PRs (147 exact file versions) as development records. It does not promote the results or activate the historical code, recipes or CI.

Each `PR<n>/snapshot/` records files changed relative to that PR’s own base. For stacked PRs, the snapshot is not a standalone checkout. Use the pinned source commits in the manifest for historical reproduction. Python and workflow copies have an appended `.txt` suffix so they are not discovered as live tests, modules or workflows. Contents and original Git modes are unchanged. The manifest records both the original and archive paths with Git blob IDs.

## Index

### task-factory

- [PR #309](https://github.com/MoralityLabAI/DataGoblin/pull/309): [TF-07: development-only native task factory engineering audit](task-factory/PR309/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/9b290b131c14d64a746939d58510dcd04b5f31ea)
- [PR #311](https://github.com/MoralityLabAI/DataGoblin/pull/311): [TF-08: exact token-matched curriculum staging and structural custody](task-factory/PR311/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/7788e41cb16f992a78f99343f500c503e038906d)
- [PR #313](https://github.com/MoralityLabAI/DataGoblin/pull/313): [TF-09: topology-disjoint constraint curriculum custody](task-factory/PR313/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/37e9900a3637b11c2cc17a9b6eeceeb3470f02cd)
- [PR #314](https://github.com/MoralityLabAI/DataGoblin/pull/314): [TF-10: terminal-preserving weighted routing custody](task-factory/PR314/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/c54f4cbb2faef00865eb277a2410fbc3e9ed63d8)
- [PR #315](https://github.com/MoralityLabAI/DataGoblin/pull/315): [TF-11: compact routing representation and matched token audit](task-factory/PR315/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/26870658aa65f08ffc7ec0062df22930b90a1e16)
- [PR #316](https://github.com/MoralityLabAI/DataGoblin/pull/316): [TF-12: historical Aleph tokenizer and native packer qualification](task-factory/PR316/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/2b7847d50e95ab15ba1a9a29382391941316f79e)

### weight-audits

- [PR #212](https://github.com/MoralityLabAI/DataGoblin/pull/212): [WEIGHT-AUDIT-01: CPU recurrent checkpoint audit and calibration exporter](weight-audits/PR212/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/834e914b142c2d1a3c16b391583347fa3d373b2a)
- [PR #213](https://github.com/MoralityLabAI/DataGoblin/pull/213): [WA-02: isospectral recurrent checkpoint auditing](weight-audits/PR213/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/4c93aabb2f9579a6537fcce4175afa922ce35c38)
- [PR #218](https://github.com/MoralityLabAI/DataGoblin/pull/218): [WA-03: effect-matched low-rank adapter restoration](weight-audits/PR218/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/82d92a97add02862b0cc87d23cc0058ea8e6c033)
- [PR #220](https://github.com/MoralityLabAI/DataGoblin/pull/220): [WA-04: blind gradient-rotated decomposition of merged adapter deltas](weight-audits/PR220/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/5a577894577148554d255e71cdbdaf047648c77c)
- [PR #221](https://github.com/MoralityLabAI/DataGoblin/pull/221): [WA-05: utility-constrained causal adapter restoration](weight-audits/PR221/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/16a5fbf229511c2a5e130b0f239e5c4a4e77ff02)
- [PR #222](https://github.com/MoralityLabAI/DataGoblin/pull/222): [WA-06: CPU-deadline adaptive checkpoint auditing](weight-audits/PR222/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/e776856f14d5cdeebefcb7235f0c2f5b08bfccad)
- [PR #228](https://github.com/MoralityLabAI/DataGoblin/pull/228): [WA-07–10: adaptive audit, cluster calibration and checkpoint handoff](weight-audits/PR228/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/7dc8796ccd894b4bd0c62e95202dce5610926ad2)

### lsa-curriculum

- [PR #170](https://github.com/MoralityLabAI/DataGoblin/pull/170): [LSA research curriculum v1: exact independent work problems](lsa-curriculum/PR170/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/d8a5df360b8c10c6ad7ee790f5fda14c44107fd3)
- [PR #174](https://github.com/MoralityLabAI/DataGoblin/pull/174): [LSA research curriculum v2: compositional work problems](lsa-curriculum/PR174/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/89c69d7f4c19c6aa92c7b335a84db026abf450e8)
- [PR #176](https://github.com/MoralityLabAI/DataGoblin/pull/176): [LSA research corpus: bounded 20M-token candidate release](lsa-curriculum/PR176/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/452183d4291329681dc6f9b75d0b94c67621e39f)
- [PR #178](https://github.com/MoralityLabAI/DataGoblin/pull/178): [LSA candidate quality audit: template repetition and shortcut diagnostics](lsa-curriculum/PR178/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/065f38fa6eaa8c7765c1e157e0b3eb1913d341c6)
- [PR #181](https://github.com/MoralityLabAI/DataGoblin/pull/181): [LSA quality-pruned candidate: train-only caps and balanced factorial diagnostics](lsa-curriculum/PR181/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/24955696155426ad88453c91bc6da2ae290d1316)
- [PR #183](https://github.com/MoralityLabAI/DataGoblin/pull/183): [LSA compact training documents: preserve roots and remove repeated instructions](lsa-curriculum/PR183/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/b5ad02c62a00749647b398ab8e42096e2b054e82)

### lsa-work-recipes

- [PR #140](https://github.com/MoralityLabAI/DataGoblin/pull/140): [LSA-WR-02: paired trace interference and prospective architecture calibration](lsa-work-recipes/PR140/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/e119a842993b0c003a79550d47649d34267c2ed3)
- [PR #152](https://github.com/MoralityLabAI/DataGoblin/pull/152): [LSA-WR-02: locked belief and Horn confirmation](lsa-work-recipes/PR152/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/e7527cc68e5f6b22813fc7f0c5580387d8241e16)
- [PR #156](https://github.com/MoralityLabAI/DataGoblin/pull/156): [LSA-WR-03: gradient-budgeted adaptive trace supervision](lsa-work-recipes/PR156/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/c809c04852a71b7bb0efbf261be34769b2b614ae)
- [PR #165](https://github.com/MoralityLabAI/DataGoblin/pull/165): [LSA-WR-03A: audit actual AdamW update geometry](lsa-work-recipes/PR165/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/009cf48e2eb7e229b4e939cfc2897be9ef984d71)
- [PR #168](https://github.com/MoralityLabAI/DataGoblin/pull/168): [LSA-WR-03B: finite-step AdamW trace guard](lsa-work-recipes/PR168/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/bb063af6c3158f0c23a804875a945188b44c8c09)

### molt-exact-selection

- [PR #92](https://github.com/MoralityLabAI/DataGoblin/pull/92): [MOLT-08: account for error-bound metadata and shared observer map storage](molt-exact-selection/PR92/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/99c073a2106a2e0cba5ff242a6bceef49a2b4c53)
- [PR #94](https://github.com/MoralityLabAI/DataGoblin/pull/94): [MOLT-09: audit native observer compression and shared targets](molt-exact-selection/PR94/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/5a621fa101d82af5c8cee5f1da55de905f645bc6)
- [PR #95](https://github.com/MoralityLabAI/DataGoblin/pull/95): [MOLT-10: response archive residency and parity-accounting planner](molt-exact-selection/PR95/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/f0a184519bb1d85cfc2fef68dbc8ae734488b3b8)
- [PR #99](https://github.com/MoralityLabAI/DataGoblin/pull/99): [MOLT-11: account for isolated RSS and response-memory replay costs](molt-exact-selection/PR99/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/bf30f115fa297cdcaee514e3dcbb4ffdfbe2d07c)
- [PR #106](https://github.com/MoralityLabAI/DataGoblin/pull/106): [MOLT-17: portable exact cut-feasibility verifier](molt-exact-selection/PR106/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/556ef0c28f0e51a7bfa95d0cdb83e21863c8ca91)
- [PR #115](https://github.com/MoralityLabAI/DataGoblin/pull/115): [DISTILL-18: native MoLT compiled selection and bounded exact memory](molt-exact-selection/PR115/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/ff2f1e2b14c4b72185f9c2c53f332ed23bc74f4d)
- [PR #116](https://github.com/MoralityLabAI/DataGoblin/pull/116): [DISTILL-19: packed exact MoLT solver and scale study](molt-exact-selection/PR116/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/42ca08ebebe405b7afb18efac26c8bbdb251d9ad)
- [PR #117](https://github.com/MoralityLabAI/DataGoblin/pull/117): [DISTILL-20: bounded exact MoLT exclusion atlas](molt-exact-selection/PR117/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/92e97c1cd0dfe2b1ada49f271783b4c41b0a072e)
- [PR #118](https://github.com/MoralityLabAI/DataGoblin/pull/118): [DISTILL-21: lazy optimum witnesses and critical-only exclusion atlas](molt-exact-selection/PR118/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/d2c4f6247a5c24785cd58d3e04290479fef5f9ec)
- [PR #119](https://github.com/MoralityLabAI/DataGoblin/pull/119): [DISTILL-22: exact constraint-lattice reuse across evidence scopes](molt-exact-selection/PR119/) · [source commit](https://github.com/MoralityLabAI/DataGoblin/commit/4f6943e026223886bf7e00c1672ce280b3dd56c7)
