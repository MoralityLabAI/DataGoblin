# From research controllers to research operators

Working synthesis, 11 December 2026. Updated with **GB-V5-03 live model qualification, Goose MCP apprenticeship, research economics, and BPD local-student mechanisms** — see the full empirical manuscript in [`PAPER_GB_V5_03.md`](PAPER_GB_V5_03.md) and campaign report in [`../../reports/goblinbench_v5_03/REPORT.md`](../../reports/goblinbench_v5_03/REPORT.md).

> [!NOTE]
> The sections below preserve the original GB-V5 pre-qualification release synthesis (`e1446e01`). For live 7-arm qualification (`inkymini_base`, `V4-02`, `V4-03` ordinary & spectral, live Goose `1.53.0`, 24-task Repo Gym, 8 Terra-style goals, 5-architecture economics, Phase 5 BPD trajectory protection, and Phases 7–8 native-tool apprenticeship achieving `27/32 = 84.4%` fresh GB-V5 + `32/32` `loop_budget` + `24/24` `retention`), read [`PAPER_GB_V5_03.md`](PAPER_GB_V5_03.md).

## Abstract

The recent BPD and DataGoblin work spans recurrent computation, causal interventions, data selection, model training and agent control. Its research records expose a recurring operational requirement: an agent must preserve the link between its proposed change, the computation that executed and the claim it reports. We collate the experiment records and their papers, then introduce GoblinBench v5 as a test of that link. The initial tasks require an agent to repair a small research program, measure its behavior and submit a report tied to the executed source. The API and Goose paths share the evaluator. This release validates the workflow machinery with scripted controls and local transport fixtures; it supplies no new native-model capability estimate.

## Research record and scope

The DataGoblin inventory covers all 321 visible PRs at the snapshot, including 195 open PRs and 126 merged PRs. It links the documents at their captured heads and keeps the branch-only GoblinBench v3, v4 and v4-02 lineage. The companion [BPD inventory](https://github.com/MoralityLabAI/BPD/tree/2c43f053e69e463390e7868f48528c4a3ba0fb48/research/workstreams/20261211_inventory) covers 326 visible PRs. A stage name in a heading can identify a proposal, dependency or completed experiment. The inventories preserve that ambiguity until a report establishes the execution state. Sources and coverage are recorded in [the audit directory](../../docs/research_inventory/).

The corpus contains several kinds of evidence. A mathematical certificate establishes a statement under its assumptions. Synthetic CPU studies can test an algorithm and its counterexamples. Native interventions require measured model states and matching controls. Training or inference results depend on the exact model, data custody and evaluation budget. A source retrieval verifies that an authored report exists at a commit; it cannot independently establish every reported number. The paper indices keep source bibliographies separate from inferred connections to a campaign.

## What the GoblinBench lineage establishes

The [v3 report](https://github.com/MoralityLabAI/DataGoblin/blob/85510deb913d1c8951477309e5a1f82906a39779/reports/goblinbench_v3/REPORT.md) reports a small accuracy increase and reasoning compression for Data Ogre across exact procedural tasks. Its channel-transplant ablation motivated a hypothesis about reasoning-channel fidelity. The [v4 report](https://github.com/MoralityLabAI/DataGoblin/blob/8d72b8bf50595f13b236831ceb6657fc0dd734cd/reports/goblinbench_v4/REPORT.md) reports that the original stopping collapse did not persist under better-matched training conditions. The surviving result concerns protocol sensitivity and motivates controlled comparisons of rendering, token budget and supervision.

V4 introduced exact computational tools. Its selected SFT controller reached 52/54 Bellman OOD presentations and 14/24 research-loop presentations in the authored report. This gap motivated explicit recovery training. In [v4-02](https://github.com/MoralityLabAI/DataGoblin/blob/791eeb425ca4911f9eead2ee4f325b3166f2729f/reports/goblinbench_v4_02/REPORT.md), two learned seeds reached 71/72 and 70/72 Bellman presentations, with 190/192 and 191/192 recovery presentations. Deterministic fallback reached 61/72 Bellman presentations and 192/192 recovery presentations. The report attributes positive utility changes to more economical routing across the tested cost regimes.

Capability retention remains a measured constraint in that report. Both trained seeds scored 26/32 on the loop-budget guard. Direct BF-02 scores were 8/16 and 5/16. A model that succeeds at delegation can still need work on unassisted computation. V5 therefore treats workflow quality as an additional axis and retains the historical no-tool guards for model selection.

The report evaluates two fits on the same 132 held-out task roots, each with counterbalanced presentations. A pooled count across fits does not increase the count of independent task roots. Further inferential summaries should preserve both task-root clustering and training-seed uncertainty. This release records the reported counts and leaves historical pooled significance claims for a dedicated receipt reanalysis.

## Existing evidence for research execution

The [LDT Goblin work](https://github.com/MoralityLabAI/DataGoblin/pull/229) supplies a typed acquisition loop with an independent verifier. [FILT-LDT-18/19](https://github.com/MoralityLabAI/DataGoblin/pull/269) documents a narrow hosted Inkling investigation campaign, including successful verification, abstention and trace filtering. The [research desk](https://github.com/MoralityLabAI/DataGoblin/pull/285) records a hosted Inky condition with 29 capped generations and one timeout among 30 probes, yielding zero scoreable attempts under that setup. The report's compact-bundle teacher conditions differ, so a model ranking from those counts would conflate interface and budget effects.

These records support a prospective matched evaluation. The controller must receive the same files, tools and compute opportunity, with exact serving identity and every failure retained. A source-pinned campaign task can then ask the agent to reproduce a baseline, diagnose its failure and complete the handoff expected from a human-directed research worker.

## GoblinBench v5 design

Eight public task families convert concrete research lessons into executable programs. Root statistics exercise the unit of inference. The LoRA task tests the effective scaled matrix product. Recurrent-state tasks test synchronous updates. Corpus filtering requires root-wide split custody, and discrete budget tasks require joint optimization. Certificate selection tests an available valid backup. Restoration tasks keep evaluated-checkpoint error separate from baseline drift. Retention tasks enforce each capability floor.

Every task contains a short program with a deliberate error. A complete episode reads the specification, measures the original program, edits its source and executes the fixed public checks. An independent parent process owns reference results. Hidden cases within this public generator are evaluated after accepted submission. The submitted report binds its verdict to a check receipt, source hash and source citation. Resource limits and a restricted program language make small CPU repairs practical without exposing a general shell.

The score contains the workflow components, public and private correctness, failed calls, retained failed checks and model cost fields where the provider supplies them. A task root is the independent unit. The number of assertions or recurrent visits never becomes an additional sample count. A suite preserves all planned roots, including those the controller never attempts because it exhausts its budget.

The source links are motivational associations. The small programs are newly written probes, and their success does not replay the original neural campaign. Full repository tasks require an isolated worktree and the source campaign's evaluator, together with its original resource limits and data policy. The [native campaign catalogue](../../docs/research_inventory/OPERATOR_CAMPAIGNS.md) provides that next trial's starting points.

## Model path and training use

The first candidate is Inkling Mini or a restored Data Ogre sampler, reached through an explicit API profile. A native-tool readiness probe checks tool rendering and the return of a fresh result. Dory has an upstream tool-serving recipe, whose checkpoint revision and recurrence settings still need recording. Basil's custom inference runtime requires a demonstrated tool bridge. A post-trained DataGoblin checkpoint can use the same interface once the served model passes the readiness probe.

Verified training-split episodes can become candidate demonstrations. Export checks the evaluator pin and re-executes the tool trace. The conversation is checked against the environment ledger before it becomes a row. A candidate retains its root, source and provider declaration, with corpus admission still pending. Future adaptation should include matched direct-reasoning tasks and retention measurements because the v4-02 results show interference during specialization.

## Limits and next experiment

The initial generator is public, including reference repairs. Fresh seeds supply fresh inputs within the documented task families. A genuine out-of-distribution research trial needs independently prepared campaign tasks and a frozen evaluation contract. The current public checks measure a useful component of research work; broad shell autonomy, native training quality and open-ended scientific judgment remain separate outcomes.

The next run should freeze one model identity and decoding configuration after a small development pilot, then evaluate the same staged pack across the candidate models. A reference teacher and a deterministic workflow control establish the achievable ceiling and orchestration overhead. The strongest development-selected model should then execute an existing CPU campaign through the Goose GDK lane, preserving the baseline, all attempted changes and the gate's verdict. Native mechanism claims stay subject to the source campaign's controls and any protected-cohort authorization.

## Reproducibility

The [specification](../../docs/goblinbench_v5/SPEC.md) defines the protocol. [Launch instructions](../../docs/goblinbench_v5/README.md) cover the CPU self-check, provider probe, frozen pack, API run, Goose recipe and replay. The [release report](../../reports/goblinbench_v5/REPORT.md) records exact validation results. Third-party papers remain linked at their primary sources; source text and protected data are excluded from the inventory artifacts.
